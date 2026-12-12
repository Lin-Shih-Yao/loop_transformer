"""
CLI Entrypoint for Lightweight Autoregressive Inference Evaluation (GSM8K & HumanEval).
Evaluates LoopForwardEngine via cache-free greedy generation, appends accuracy summary CSV,
and saves per-sample JSONL completions for qualitative side-by-side inspection.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs import DEFAULT_CONFIG_PATH, get_model_spec, load_experiment_config
from src.architecture import (
    BackboneAdapter,
    VALID_LOOP_MODES,
    build_execution_schedule,
    infer_segment_period,
    load_model_and_tokenizer,
)
from src.data import evaluate_gsm8k, evaluate_humaneval
from src.runtime import LoopForwardEngine, RuntimeContext, StepIndexedCache
from src.utils import append_csv_row, get_optimal_device, model_slug, reclaim_memory, resolve_output_dir

VALID_TASKS = ("gsm8k", "humaneval")
SUMMARY_FIELDS = [
    "model_id",
    "task",
    "mode",
    "head_keep",
    "tail_keep",
    "repeat_factor",
    "accuracy_pct",
    "correct",
    "total",
    "elapsed_sec",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Looped Transformer Inference Eval (GSM8K & HumanEval)")
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--modes", nargs="+", choices=VALID_LOOP_MODES, default=["monolithic"])
    parser.add_argument("--tasks", nargs="+", choices=VALID_TASKS, default=list(VALID_TASKS))
    parser.add_argument("--head_keep", type=int, default=None)
    parser.add_argument("--tail_keep", type=int, default=None)
    parser.add_argument("--repeat_factor", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=30, help="Number of test problems per task")
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--dtype", type=str, default=None, choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def _write_samples_jsonl(path: str, samples: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in samples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _run_mode_tasks(
    adapter: BackboneAdapter,
    tokenizer,
    model_id: str,
    mode: str,
    tasks: list[str],
    head_keep: int,
    tail_keep: int,
    repeat_factor: int,
    segment_size: int,
    max_samples: int,
    max_new_tokens: int,
    device: str,
    output_dir: str,
) -> None:
    schedule = build_execution_schedule(
        layer_types=adapter.layer_types,
        mode=mode,
        head_keep=head_keep,
        tail_keep=tail_keep,
        repeat_factor=repeat_factor,
        segment_size=segment_size,
    )
    engine = LoopForwardEngine(
        adapter=adapter,
        schedule=schedule,
        context=RuntimeContext(mode=mode),
        cache=StepIndexedCache(enabled=False),
        observer=None,
    )
    tag = f"h{head_keep}_t{tail_keep}_r{repeat_factor}"
    slug = model_slug(model_id)

    for task in tasks:
        print(f"\n🧪 [{model_id}] Task={task} | Mode={mode} | {tag} | steps={len(schedule)} | n={max_samples}")
        if task == "gsm8k":
            res = evaluate_gsm8k(engine, tokenizer, device=device, max_samples=max_samples, max_new_tokens=max_new_tokens)
        else:
            res = evaluate_humaneval(engine, tokenizer, device=device, max_samples=max_samples, max_new_tokens=max_new_tokens)

        samples_path = os.path.join(output_dir, f"inference_samples_{slug}_{mode}_{tag}_{task}.jsonl")
        _write_samples_jsonl(samples_path, res["samples"])

        sum_path = os.path.join(output_dir, f"inference_summary_{slug}.csv")
        append_csv_row(
            sum_path,
            SUMMARY_FIELDS,
            {
                "model_id": model_id,
                "task": task,
                "mode": mode,
                "head_keep": head_keep,
                "tail_keep": tail_keep,
                "repeat_factor": repeat_factor,
                "accuracy_pct": f"{res['accuracy_pct']:.2f}",
                "correct": res["correct"],
                "total": res["total"],
                "elapsed_sec": f"{res['elapsed_sec']:.2f}",
            },
        )
        print(f"✅ [{task}] {res['correct']}/{res['total']} ({res['accuracy_pct']:.2f}%) | samples -> {samples_path}")

    del engine, schedule
    reclaim_memory(device)


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    defaults = cfg.get("defaults", {})

    models = args.models or list(cfg.get("models", {}).keys())
    head_keep = args.head_keep if args.head_keep is not None else int(defaults.get("head_keep", 4))
    tail_keep = args.tail_keep if args.tail_keep is not None else int(defaults.get("tail_keep", 4))
    repeat_factor = args.repeat_factor if args.repeat_factor is not None else int(defaults.get("repeat_factor", 2))
    dtype = args.dtype or defaults.get("eval", {}).get("dtype", "bfloat16")
    device = args.device or get_optimal_device()
    output_dir = resolve_output_dir(args.output_dir or defaults.get("output_dir", "results"))

    print(f"📊 Inference Eval | Output: {output_dir} | Models: {models} | Tasks: {args.tasks}")
    for model_id in models:
        print(f"\n{'=' * 72}\n🚀 Loading {model_id} on {device.upper()} ({dtype})\n{'=' * 72}")
        model, tokenizer = load_model_and_tokenizer(model_id, device=device, dtype=dtype)
        adapter = BackboneAdapter(model)
        spec = get_model_spec(cfg, model_id)
        seg = int(spec.get("segment_size") or infer_segment_period(adapter.text_config, adapter.layer_types))

        for mode in args.modes:
            _run_mode_tasks(
                adapter=adapter,
                tokenizer=tokenizer,
                model_id=model_id,
                mode=mode,
                tasks=args.tasks,
                head_keep=head_keep,
                tail_keep=tail_keep,
                repeat_factor=repeat_factor,
                segment_size=seg,
                max_samples=args.max_samples,
                max_new_tokens=args.max_new_tokens,
                device=device,
                output_dir=output_dir,
            )

        del adapter, model, tokenizer
        reclaim_memory(device)


if __name__ == "__main__":
    main()
