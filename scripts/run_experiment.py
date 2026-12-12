"""
Unified CLI Entrypoint for Zero-Shot Looped Transformer Diagnostics (Phase 1).
Evaluates pure FP16/BF16 loop topologies (monolithic / segmented / local_only),
records per-step numerical trajectories, and persists crash-resilient CSV reports.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs import DEFAULT_CONFIG_PATH, get_baseline_ppl, get_model_spec, load_experiment_config
from src.architecture import (
    BackboneAdapter,
    VALID_LOOP_MODES,
    build_execution_schedule,
    infer_segment_period,
    load_model_and_tokenizer,
)
from src.data import evaluate_sliding_ppl, load_eval_corpus
from src.quant import StepObserver
from src.runtime import LoopForwardEngine, RuntimeContext, StepIndexedCache
from src.utils import get_optimal_device, reclaim_memory, resolve_output_dir


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments with YAML defaults."""
    parser = argparse.ArgumentParser(description="Zero-Shot Looped Transformer Diagnostic Pipeline")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH, help="Path to experiments.yaml")
    parser.add_argument("--models", nargs="+", default=None, help="Override target model IDs")
    parser.add_argument("--modes", nargs="+", choices=VALID_LOOP_MODES, default=None, help="Loop modes to run")
    parser.add_argument("--head_keep", type=int, default=None, help="Initial unlooped layers (default: 4)")
    parser.add_argument("--tail_keep", type=int, default=None, help="Final unlooped layers (default: 4)")
    parser.add_argument("--repeat_factor", type=int, default=None, help="Loop repetitions T (default: 2)")
    parser.add_argument("--max_steps", type=int, default=None, help="Optional sliding-window step cap for fast test")
    parser.add_argument("--dtype", type=str, default=None, choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default=None, help="Target device (cuda / mps / cpu)")
    parser.add_argument("--output_dir", type=str, default=None, help="CSV output directory")
    return parser.parse_args()


def _run_single_mode(
    adapter: BackboneAdapter,
    tokenizer,
    corpus_ids,
    model_id: str,
    mode: str,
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
    """Runs one loop topology mode, persists trajectory + summary CSV, and cleans memory."""
    schedule = build_execution_schedule(
        layer_types=adapter.layer_types,
        mode=mode,
        head_keep=head_keep,
        tail_keep=tail_keep,
        repeat_factor=repeat_factor,
        segment_size=segment_size,
    )
    observer = StepObserver()
    engine = LoopForwardEngine(
        adapter=adapter,
        schedule=schedule,
        context=RuntimeContext(mode=mode),
        cache=StepIndexedCache(enabled=False),
        observer=observer,
    )

    print(f"\n🔄 [{model_id}] Mode={mode} | steps={len(schedule)} | seg={segment_size}")
    ppl_res = evaluate_sliding_ppl(
        forward_fn=engine,
        tokenizer=tokenizer,
        corpus_ids=corpus_ids,
        device=device,
        max_length=int(eval_cfg.get("max_length", 2048)),
        stride=int(eval_cfg.get("stride", 512)),
        max_steps=max_steps,
    )

    run_tag = f"h{head_keep}_t{tail_keep}_r{repeat_factor}"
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
    )
    delta_str = f" (Δ={ppl_res['ppl'] - baseline_ppl:+.4f})" if baseline_ppl is not None else ""
    print(f"✅ PPL={ppl_res['ppl']:.4f}{delta_str} | trajectory -> {traj_path} | summary -> {sum_path}")

    del engine, observer, schedule
    reclaim_memory(device)


def run_model_suite(
    model_id: str,
    modes: list[str],
    config: dict,
    head_keep: int,
    tail_keep: int,
    repeat_factor: int,
    dtype: str,
    device: str,
    output_dir: str,
    max_steps: int | None,
) -> None:
    """Loads one model, evaluates all requested loop modes, then tears down VRAM completely."""
    print(f"\n{'=' * 72}\n🚀 Loading {model_id} on {device.upper()} ({dtype})\n{'=' * 72}")
    model, tokenizer = load_model_and_tokenizer(model_id, device=device, dtype=dtype)
    adapter = BackboneAdapter(model)

    spec = get_model_spec(config, model_id)
    segment_size = int(spec.get("segment_size") or infer_segment_period(adapter.text_config, adapter.layer_types))
    baseline_ppl = get_baseline_ppl(config, model_id)
    eval_cfg = config.get("defaults", {}).get("eval", {})

    corpus_ids = load_eval_corpus(
        tokenizer=tokenizer,
        dataset_name=eval_cfg.get("dataset_name", "Salesforce/wikitext"),
        dataset_config=eval_cfg.get("dataset_config", "wikitext-2-raw-v1"),
        dataset_split=eval_cfg.get("dataset_split", "test"),
    )

    for mode in modes:
        _run_single_mode(
            adapter=adapter,
            tokenizer=tokenizer,
            corpus_ids=corpus_ids,
            model_id=model_id,
            mode=mode,
            head_keep=head_keep,
            tail_keep=tail_keep,
            repeat_factor=repeat_factor,
            segment_size=segment_size,
            baseline_ppl=baseline_ppl,
            eval_cfg=eval_cfg,
            device=device,
            output_dir=output_dir,
            max_steps=max_steps,
        )

    del corpus_ids, adapter, model, tokenizer
    reclaim_memory(device)


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    defaults = cfg.get("defaults", {})

    models = args.models or list(cfg.get("models", {}).keys())
    modes = args.modes or defaults.get("modes", list(VALID_LOOP_MODES))
    head_keep = args.head_keep if args.head_keep is not None else int(defaults.get("head_keep", 4))
    tail_keep = args.tail_keep if args.tail_keep is not None else int(defaults.get("tail_keep", 4))
    repeat_factor = args.repeat_factor if args.repeat_factor is not None else int(defaults.get("repeat_factor", 2))
    dtype = args.dtype or defaults.get("eval", {}).get("dtype", "bfloat16")
    device = args.device or get_optimal_device()
    output_dir = resolve_output_dir(args.output_dir or defaults.get("output_dir", "results"))

    print(f"📊 Output dir: {output_dir} | Models: {models} | Modes: {modes}")
    for model_id in models:
        run_model_suite(
            model_id=model_id,
            modes=modes,
            config=cfg,
            head_keep=head_keep,
            tail_keep=tail_keep,
            repeat_factor=repeat_factor,
            dtype=dtype,
            device=device,
            output_dir=output_dir,
            max_steps=args.max_steps,
        )


if __name__ == "__main__":
    main()
