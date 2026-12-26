"""
CLI Entrypoint for Lightweight Autoregressive Inference Evaluation (GSM8K & HumanEval).
Evaluates LoopForwardEngine via cache-free greedy generation, appends accuracy summary CSV,
and saves per-sample JSONL completions for qualitative side-by-side inspection.
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs import DEFAULT_CONFIG_PATH, get_damping_preset, get_model_spec, load_experiment_config
from src.architecture import (
    BackboneAdapter,
    VALID_DAMPING_MODES,
    VALID_LOOP_MODES,
    build_execution_schedule,
    infer_segment_period,
    load_model_and_tokenizer,
    resolve_damping_alphas,
)
from src.data import evaluate_gsm8k, evaluate_humaneval, score_samples
from src.runtime import LoopForwardEngine, RuntimeContext, StepIndexedCache
from src.utils import append_csv_row, get_optimal_device, model_slug, reclaim_memory, resolve_output_dir

VALID_TASKS = ("gsm8k", "humaneval")
SUMMARY_FIELDS = [
    "model_id", "task", "mode", "damping_mode", "alphas",
    "head_keep", "tail_keep", "repeat_factor",
    "accuracy_pct", "correct", "total", "elapsed_sec",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Looped Transformer Inference Eval (GSM8K & HumanEval)")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model_id", "--models", dest="models", nargs="+", default=None)
    parser.add_argument("--modes", nargs="+", choices=VALID_LOOP_MODES, default=["monolithic"])
    parser.add_argument("--damping_modes", nargs="+", choices=VALID_DAMPING_MODES, default=["naive"])
    parser.add_argument("--custom_alphas", nargs="+", type=float, default=None)
    parser.add_argument("--tasks", nargs="+", choices=VALID_TASKS, default=list(VALID_TASKS))
    parser.add_argument("--head_keep", type=int, default=None)
    parser.add_argument("--tail_keep", type=int, default=None)
    parser.add_argument("--repeat_factor", type=int, default=3)
    parser.add_argument("--max_samples", type=int, default=30, help="Number of test problems per task")
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--dtype", type=str, default=None, choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--generate_only", action="store_true", help="Save JSONL completions only (skip local scoring)")
    parser.add_argument("--score_dir", type=str, default=None, help="Offline local scoring directory of JSONL files")
    return parser.parse_args()


def _resolve_model_ids(requested: list[str] | None, cfg: dict) -> list[str]:
    registered = list(cfg.get("models", {}).keys())
    if not requested:
        return registered
    return [n if n in registered else next((k for k in registered if k.lower().endswith(n.lower())), n) for n in requested]


def _write_samples_jsonl(path: str, samples: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in samples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _score_directory_offline(score_dir: str) -> None:
    """Scores all saved inference_samples_*.jsonl files locally without loading any model."""
    files = sorted(glob.glob(os.path.join(score_dir, "inference_samples_*.jsonl")))
    if not files:
        print(f"⚠️ No inference_samples_*.jsonl found in {score_dir}")
        return
    for path in files:
        base = os.path.basename(path)
        task = "gsm8k" if base.endswith("_gsm8k.jsonl") else "humaneval"
        with open(path, encoding="utf-8") as handle:
            samples = [json.loads(line) for line in handle if line.strip()]
        res = score_samples(samples, task=task)
        _write_samples_jsonl(path, samples)
        print(f"📊 {base}: {res['correct']}/{res['total']} ({res['accuracy_pct']:.2f}%)")


def _run_mode_tasks(
    adapter: BackboneAdapter,
    tokenizer,
    model_id: str,
    mode: str,
    damping_mode: str,
    custom_alphas: list[float] | None,
    cfg: dict,
    tasks: list[str],
    head_keep: int,
    tail_keep: int,
    repeat_factor: int,
    segment_size: int,
    max_samples: int,
    max_new_tokens: int,
    device: str,
    output_dir: str,
    generate_only: bool = False,
) -> None:
    preset = get_damping_preset(cfg, damping_mode, repeat_factor)
    alphas = resolve_damping_alphas(damping_mode, repeat_factor, custom_alphas=custom_alphas, preset_alphas=preset)
    schedule = build_execution_schedule(
        layer_types=adapter.layer_types, mode=mode, head_keep=head_keep, tail_keep=tail_keep,
        repeat_factor=repeat_factor, segment_size=segment_size,
        damping_mode=damping_mode, custom_alphas=custom_alphas, preset_alphas=preset,
    )
    engine = LoopForwardEngine(adapter, schedule, RuntimeContext(mode), StepIndexedCache(False), observer=None)
    tag = f"h{head_keep}_t{tail_keep}_r{repeat_factor}_{damping_mode}"
    slug = model_slug(model_id)
    alphas_str = ",".join(f"{float(a):.4g}" for a in alphas)

    for task in tasks:
        print(f"\n🧪 [{model_id}] Task={task} | Mode={mode} | Damping={damping_mode} {alphas} | {tag} | n={max_samples}")
        if task == "gsm8k":
            res = evaluate_gsm8k(engine, tokenizer, device=device, max_samples=max_samples, max_new_tokens=max_new_tokens, generate_only=generate_only)
        else:
            res = evaluate_humaneval(engine, tokenizer, device=device, max_samples=max_samples, max_new_tokens=max_new_tokens, generate_only=generate_only)

        samples_path = os.path.join(output_dir, f"inference_samples_{slug}_{mode}_{tag}_{task}.jsonl")
        _write_samples_jsonl(samples_path, res["samples"])
        if generate_only:
            print(f"💾 [{task}] Saved {res['total']} completions ({res['elapsed_sec']:.1f}s) -> {samples_path}")
            continue

        sum_path = os.path.join(output_dir, f"inference_summary_{slug}.csv")
        append_csv_row(
            sum_path,
            SUMMARY_FIELDS,
            {
                "model_id": model_id, "task": task, "mode": mode,
                "damping_mode": damping_mode, "alphas": alphas_str,
                "head_keep": head_keep, "tail_keep": tail_keep, "repeat_factor": repeat_factor,
                "accuracy_pct": f"{res['accuracy_pct']:.2f}", "correct": res["correct"],
                "total": res["total"], "elapsed_sec": f"{res['elapsed_sec']:.2f}",
            },
        )
        print(f"✅ [{task}] {res['correct']}/{res['total']} ({res['accuracy_pct']:.2f}%) | samples -> {samples_path}")

    del engine, schedule
    reclaim_memory(device)


def main() -> None:
    args = parse_args()
    if args.score_dir:
        _score_directory_offline(args.score_dir)
        return
    cfg = load_experiment_config(args.config)
    defaults = cfg.get("defaults", {})

    models = _resolve_model_ids(args.models, cfg)
    head_keep = args.head_keep if args.head_keep is not None else int(defaults.get("head_keep", 4))
    tail_keep = args.tail_keep if args.tail_keep is not None else int(defaults.get("tail_keep", 4))
    dtype = args.dtype or defaults.get("eval", {}).get("dtype", "bfloat16")
    device = args.device or get_optimal_device()
    output_dir = resolve_output_dir(args.output_dir or defaults.get("output_dir", "results"))

    print(f"📊 Inference Eval | Output: {output_dir} | Models: {models} | Tasks: {args.tasks} | Damping: {args.damping_modes}")
    for model_id in models:
        print(f"\n{'=' * 72}\n🚀 Loading {model_id} on {device.upper()} ({dtype})\n{'=' * 72}")
        model, tokenizer = load_model_and_tokenizer(model_id, device=device, dtype=dtype)
        adapter = BackboneAdapter(model)
        spec = get_model_spec(cfg, model_id)
        seg = int(spec.get("segment_size") or infer_segment_period(adapter.text_config, adapter.layer_types))

        for mode in args.modes:
            for damping_mode in args.damping_modes:
                _run_mode_tasks(
                    adapter, tokenizer, model_id, mode, damping_mode, args.custom_alphas, cfg,
                    args.tasks, head_keep, tail_keep, args.repeat_factor, seg,
                    args.max_samples, args.max_new_tokens, device, output_dir, generate_only=args.generate_only,
                )

        del adapter, model, tokenizer
        reclaim_memory(device)


if __name__ == "__main__":
    main()
