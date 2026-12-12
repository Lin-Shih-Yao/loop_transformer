"""
Per-Step Numerical Stability Observer (Phase 1).
Records residual_l2_norm, act_par (absmax / (mean_abs + 1e-8)), and act_absmax
after every step_idx, and exports loop_trajectory & loop_summary CSV reports.
"""

from dataclasses import dataclass
import os
import torch
from src.architecture.inspector import OP_FULL, is_local_or_linear_op
from src.architecture.scheduler import ExecutionStep
from src.utils.lifecycle import append_csv_row, model_slug, write_csv_rows

TRAJECTORY_FIELDS = [
    "step_idx",
    "layer_idx",
    "loop_idx",
    "op_type",
    "residual_l2_norm",
    "act_par",
    "act_absmax",
]

SUMMARY_FIELDS = [
    "model_id",
    "mode",
    "head_keep",
    "tail_keep",
    "repeat_factor",
    "ppl",
    "baseline_t1_ppl",
    "delta_ppl",
    "rel_delta_pct",
    "loop1_full_mean_par",
    "loop1_full_max_l2",
    "loop1_local_mean_par",
    "loop1_local_max_l2",
    "total_tokens",
    "elapsed_sec",
]


@dataclass
class _StepAccumulator:
    """Running statistics accumulator for a single step_idx across sliding windows."""

    step: ExecutionStep
    count: int = 0
    l2_sum: float = 0.0
    par_sum: float = 0.0
    absmax_sum: float = 0.0
    max_l2: float = 0.0

    def update(self, l2_norm: float, par: float, absmax: float) -> None:
        self.count += 1
        self.l2_sum += l2_norm
        self.par_sum += par
        self.absmax_sum += absmax
        self.max_l2 = max(self.max_l2, l2_norm)

    def to_row(self) -> dict[str, object]:
        denom = max(self.count, 1)
        return {
            "step_idx": self.step.step_idx,
            "layer_idx": self.step.layer_idx,
            "loop_idx": self.step.loop_idx,
            "op_type": self.step.op_type,
            "residual_l2_norm": f"{self.l2_sum / denom:.6f}",
            "act_par": f"{self.par_sum / denom:.6f}",
            "act_absmax": f"{self.absmax_sum / denom:.6f}",
        }


def compute_tensor_metrics(hidden_states: torch.Tensor) -> tuple[float, float, float]:
    """Computes (residual_l2_norm, act_par, act_absmax) on detached float32 activations."""
    x = hidden_states.detach().float()
    abs_x = x.abs()
    act_absmax = float(abs_x.max().item())
    mean_abs = float(abs_x.mean().item())
    act_par = act_absmax / (mean_abs + 1e-8)
    residual_l2_norm = float(x.norm(p=2, dim=-1).mean().item())
    return residual_l2_norm, act_par, act_absmax


def _fmt_opt(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else ""


class StepObserver:
    """Collects per-step hidden-state metrics and exports trajectory/summary CSVs."""

    def __init__(self):
        self._records: dict[int, _StepAccumulator] = {}

    def record(self, step: ExecutionStep, hidden_states: torch.Tensor) -> None:
        """Records metrics for step_idx right after its decoder layer finishes."""
        l2_norm, par, absmax = compute_tensor_metrics(hidden_states)
        acc = self._records.get(step.step_idx)
        if acc is None:
            acc = _StepAccumulator(step=step)
            self._records[step.step_idx] = acc
        acc.update(l2_norm, par, absmax)

    def get_trajectory_rows(self) -> list[dict[str, object]]:
        """Returns sorted per-step trajectory rows ready for CSV serialization."""
        return [self._records[k].to_row() for k in sorted(self._records)]

    def summarize_loop1(self) -> dict[str, float | None]:
        """Aggregates Loop 1 (loop_idx==1) mean PAR and max L2 Norm by operator class."""
        full_pars, full_l2s, local_pars, local_l2s = [], [], [], []
        for acc in self._records.values():
            if acc.step.loop_idx != 1 or acc.count == 0:
                continue
            mean_par = acc.par_sum / acc.count
            if acc.step.op_type == OP_FULL:
                full_pars.append(mean_par)
                full_l2s.append(acc.max_l2)
            elif is_local_or_linear_op(acc.step.op_type):
                local_pars.append(mean_par)
                local_l2s.append(acc.max_l2)

        return {
            "loop1_full_mean_par": (sum(full_pars) / len(full_pars)) if full_pars else None,
            "loop1_full_max_l2": max(full_l2s) if full_l2s else None,
            "loop1_local_mean_par": (sum(local_pars) / len(local_pars)) if local_pars else None,
            "loop1_local_max_l2": max(local_l2s) if local_l2s else None,
        }

    def export_trajectory_csv(
        self,
        output_dir: str,
        model_id: str,
        mode: str,
        tag: str | None = None,
    ) -> str:
        """Writes loop_trajectory_{model}_{mode}[_{tag}].csv atomically and returns its path."""
        suffix = f"_{tag}" if tag else ""
        path = os.path.join(output_dir, f"loop_trajectory_{model_slug(model_id)}_{mode}{suffix}.csv")
        write_csv_rows(path, TRAJECTORY_FIELDS, self.get_trajectory_rows())
        return path

    def append_summary_csv(
        self,
        output_dir: str,
        model_id: str,
        mode: str,
        head_keep: int,
        tail_keep: int,
        repeat_factor: int,
        ppl_result: dict[str, float | int],
        baseline_t1_ppl: float | None,
    ) -> str:
        """Appends one mode summary row to loop_summary_{model}.csv and returns its path."""
        ppl = float(ppl_result["ppl"])
        delta = (ppl - baseline_t1_ppl) if baseline_t1_ppl is not None else None
        rel_pct = ((delta / baseline_t1_ppl) * 100.0) if (delta is not None and baseline_t1_ppl) else None
        loop1 = self.summarize_loop1()

        row = {
            "model_id": model_id,
            "mode": mode,
            "head_keep": head_keep,
            "tail_keep": tail_keep,
            "repeat_factor": repeat_factor,
            "ppl": f"{ppl:.4f}",
            "baseline_t1_ppl": _fmt_opt(baseline_t1_ppl),
            "delta_ppl": _fmt_opt(delta),
            "rel_delta_pct": _fmt_opt(rel_pct),
            "loop1_full_mean_par": _fmt_opt(loop1["loop1_full_mean_par"]),
            "loop1_full_max_l2": _fmt_opt(loop1["loop1_full_max_l2"]),
            "loop1_local_mean_par": _fmt_opt(loop1["loop1_local_mean_par"]),
            "loop1_local_max_l2": _fmt_opt(loop1["loop1_local_max_l2"]),
            "total_tokens": int(ppl_result.get("total_tokens", 0)),
            "elapsed_sec": f"{float(ppl_result.get('elapsed_sec', 0.0)):.2f}",
        }
        path = os.path.join(output_dir, f"loop_summary_{model_slug(model_id)}.csv")
        append_csv_row(path, SUMMARY_FIELDS, row)
        return path
