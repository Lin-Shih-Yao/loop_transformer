"""
Unified CLI Entrypoint for Zero-Shot Looped Transformer Diagnostics (Phase 1).
Evaluates FP16/BF16 loop topologies & Damped Euler / U-shape update schedules,
records per-step numerical trajectories + exit cosine_sim, and persists CSV reports.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs import DEFAULT_CONFIG_PATH, get_baseline_ppl, get_damping_preset, get_model_spec, load_experiment_config
from src.architecture import (
    BackboneAdapter,
    VALID_DAMPING_MODES,
    VALID_LOOP_MODES,
    build_execution_schedule,
    infer_segment_period,
    load_model_and_tokenizer,
    resolve_damping_alphas,
)
from src.data import evaluate_sliding_ppl, load_eval_corpus
from src.quant import StepObserver
from src.runtime import LoopForwardEngine, RuntimeContext, StepIndexedCache
from src.utils import get_optimal_device, reclaim_memory, resolve_output_dir

DEFAULT_DAMPING_MODES = ["naive", "uniform", "decreasing", "increasing", "u_shape"]


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments with YAML defaults."""
    parser = argparse.ArgumentParser(description="Zero-Shot Looped Transformer Diagnostic Pipeline")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to experiments.yaml")
    parser.add_argument("--model_id", "--models", dest="models", nargs="+", default=None, help="Target model IDs or short names")
    parser.add_argument("--modes", nargs="+", choices=VALID_LOOP_MODES, default=["monolithic"], help="Loop modes to run")
    parser.add_argument("--damping_modes", nargs="+", choices=VALID_DAMPING_MODES, default=DEFAULT_DAMPING_MODES)
    parser.add_argument("--custom_alphas", nargs="+", type=float, default=None, help="Custom alpha weights for damping_mode=custom")
    parser.add_argument("--head_keep", type=int, default=None, help="Initial unlooped layers (default: 4)")
    parser.add_argument("--tail_keep", type=int, default=None, help="Final unlooped layers (default: 4)")
    parser.add_argument("--repeat_factor", type=int, default=3, help="Loop repetitions K (default: 3)")
    parser.add_argument("--num_samples", "--max_steps", dest="max_steps", type=int, default=None, help="Sliding-window step cap for fast screening")
    parser.add_argument("--dtype", type=str, default=None, choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default=None, help="Target device (cuda / mps / cpu)")
    parser.add_argument("--output_dir", type=str, default=None, help="CSV output directory")
    return parser.parse_args()


def _resolve_model_ids(requested: list[str] | None, cfg: dict) -> list[str]:
    """Maps short aliases (e.g. Qwen3.5-2B, Llama-3.2-3B) to full HF IDs registered in YAML."""
    registered = list(cfg.get("models", {}).keys())
    if not requested:
        return registered
    resolved: list[str] = []
    for name in requested:
        if name in registered:
            resolved.append(name)
            continue
        match = next((k for k in registered if k.lower().endswith(name.lower())), None)
        resolved.append(match or name)
    return resolved


def _run_single_config(
    adapter: BackboneAdapter,
    tokenizer,
    corpus_ids,
    model_id: str,
    mode: str,
    damping_mode: str,
    custom_alphas: list[float] | None,
    cfg: dict,
    head_keep: int,
    tail_keep: int,
    repeat_factor: int,
    segment_size: int,
    baseline_ppl: float | None,
    eval_cfg: dict,
    device: str,
    output_dir: str,
    max_steps: int | None,
) -> None:
    """Runs one (mode, damping_mode) configuration, persists CSVs, and cleans VRAM."""
    preset = get_damping_preset(cfg, damping_mode, repeat_factor)
    alphas = resolve_damping_alphas(damping_mode, repeat_factor, custom_alphas=custom_alphas, preset_alphas=preset)
    schedule = build_execution_schedule(
        layer_types=adapter.layer_types,
        mode=mode,
        head_keep=head_keep,
        tail_keep=tail_keep,
        repeat_factor=repeat_factor,
        segment_size=segment_size,
        damping_mode=damping_mode,
        custom_alphas=custom_alphas,
        preset_alphas=preset,
    )
    num_layers = len(adapter.layers)
    exit_layer_idx = (num_layers - tail_keep - 1) if (head_keep + tail_keep < num_layers) else None
    observer = StepObserver(exit_layer_idx=exit_layer_idx)
    engine = LoopForwardEngine(
        adapter=adapter,
        schedule=schedule,
        context=RuntimeContext(mode=mode),
        cache=StepIndexedCache(enabled=False),
        observer=observer,
    )

    print(f"\n🔄 [{model_id}] Mode={mode} | Damping={damping_mode} {alphas} | steps={len(schedule)} | exit_L={exit_layer_idx}")
    ppl_res = evaluate_sliding_ppl(
        forward_fn=engine,
        tokenizer=tokenizer,
        corpus_ids=corpus_ids,
        device=device,
        max_length=int(eval_cfg.get("max_length", 2048)),
        stride=int(eval_cfg.get("stride", 512)),
        max_steps=max_steps,
    )

    run_tag = f"h{head_keep}_t{tail_keep}_r{repeat_factor}_{damping_mode}"
    traj_path = observer.export_trajectory_csv(output_dir, model_id, mode, tag=run_tag)
    sum_path = observer.append_summary_csv(
        output_dir=output_dir,
        model_id=model_id,
        mode=mode,
        head_keep=head_keep,
        tail_keep=tail_keep,
        repeat_factor=repeat_factor,
        ppl_result=ppl_res,
        baseline_t1_ppl=baseline_ppl,
        damping_mode=damping_mode,
        alphas=alphas,
    )
    delta_str = f" (Δ={ppl_res['ppl'] - baseline_ppl:+.4f})" if baseline_ppl is not None else ""
    exit_cos = observer.get_exit_cosine_sim()
    cos_str = f" | cos_sim={exit_cos:.4f}" if exit_cos is not None else ""
    print(f"✅ PPL={ppl_res['ppl']:.4f}{delta_str}{cos_str} | traj -> {traj_path} | sum -> {sum_path}")

    del engine, observer, schedule
    reclaim_memory(device)


def run_model_suite(model_id: str, args: argparse.Namespace, cfg: dict, head_keep: int, tail_keep: int, dtype: str, device: str, output_dir: str) -> None:
    """Loads one model, evaluates all requested (mode x damping_mode) pairs, then frees VRAM."""
    print(f"\n{'=' * 72}\n🚀 Loading {model_id} on {device.upper()} ({dtype})\n{'=' * 72}")
    model, tokenizer = load_model_and_tokenizer(model_id, device=device, dtype=dtype)
    adapter = BackboneAdapter(model)
    spec = get_model_spec(cfg, model_id)
    seg = int(spec.get("segment_size") or infer_segment_period(adapter.text_config, adapter.layer_types))
    baseline_ppl = get_baseline_ppl(cfg, model_id)
    eval_cfg = cfg.get("defaults", {}).get("eval", {})

    corpus_ids = load_eval_corpus(
        tokenizer=tokenizer,
        dataset_name=eval_cfg.get("dataset_name", "Salesforce/wikitext"),
        dataset_config=eval_cfg.get("dataset_config", "wikitext-2-raw-v1"),
        dataset_split=eval_cfg.get("dataset_split", "test"),
    )

    for mode in args.modes:
        for damping_mode in args.damping_modes:
            _run_single_config(
                adapter, tokenizer, corpus_ids, model_id, mode, damping_mode, args.custom_alphas, cfg,
                head_keep, tail_keep, args.repeat_factor, seg, baseline_ppl, eval_cfg, device, output_dir, args.max_steps,
            )

    del corpus_ids, adapter, model, tokenizer
    reclaim_memory(device)


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    defaults = cfg.get("defaults", {})

    models = _resolve_model_ids(args.models, cfg)
    head_keep = args.head_keep if args.head_keep is not None else int(defaults.get("head_keep", 4))
    tail_keep = args.tail_keep if args.tail_keep is not None else int(defaults.get("tail_keep", 4))
    dtype = args.dtype or defaults.get("eval", {}).get("dtype", "bfloat16")
    device = args.device or get_optimal_device()
    output_dir = resolve_output_dir(args.output_dir or defaults.get("output_dir", "results"))

    print(f"📊 Output: {output_dir} | Models: {models} | Modes: {args.modes} | Damping: {args.damping_modes} | K={args.repeat_factor}")
    for model_id in models:
        run_model_suite(model_id, args, cfg, head_keep, tail_keep, dtype, device, output_dir)


if __name__ == "__main__":
    main()
