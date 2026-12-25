"""
Decoupled Loop Execution Scheduler.
Compiles topology ('monolithic', 'segmented', 'local_only'), damping update schedules
('naive', 'uniform', 'decreasing', 'increasing', 'u_shape', 'custom'), and reserved
Phase 2 mixed-precision bit metadata into an ordered List[ExecutionStep].
"""

from dataclasses import dataclass
from typing import Sequence
from src.architecture.inspector import OP_LINEAR, OP_SLIDING

VALID_LOOP_MODES = ("monolithic", "segmented", "local_only")
VALID_DAMPING_MODES = ("naive", "uniform", "decreasing", "increasing", "u_shape", "custom")
LOCAL_OP_TYPES = (OP_SLIDING, OP_LINEAR)


@dataclass(frozen=True)
class ExecutionStep:
    """One logical decoder-layer execution step inside a looped forward pass."""

    step_idx: int
    layer_idx: int
    loop_idx: int
    op_type: str
    # Damped Euler block-boundary metadata (alpha=1.0 preserves exact naive behavior)
    alpha: float = 1.0
    is_block_start: bool = False
    is_block_end: bool = False
    # Reserved for Phase 2 spatial/temporal mixed-precision PTQ (unused in Phase 1)
    weight_bits: int = 16
    act_bits: int = 16
    act_clipped: bool = False


def resolve_damping_alphas(
    damping_mode: str = "naive",
    repeat_factor: int = 2,
    custom_alphas: Sequence[float] | None = None,
    preset_alphas: Sequence[float] | None = None,
) -> list[float]:
    """Resolves per-iteration damping weights alpha in (0, 1] for repeat_factor iterations."""
    if repeat_factor < 1:
        raise ValueError(f"repeat_factor must be >= 1, got {repeat_factor}")
    if damping_mode not in VALID_DAMPING_MODES:
        raise ValueError(f"Unsupported damping_mode '{damping_mode}'. Choose from {VALID_DAMPING_MODES}.")

    if custom_alphas is not None and len(custom_alphas) > 0:
        vals = [float(a) for a in custom_alphas]
    elif preset_alphas is not None and len(preset_alphas) == repeat_factor:
        vals = [float(a) for a in preset_alphas]
    elif damping_mode == "custom":
        raise ValueError("damping_mode='custom' requires non-empty custom_alphas.")
    elif damping_mode == "naive" or repeat_factor == 1:
        vals = [1.0] * repeat_factor
    elif damping_mode == "uniform":
        vals = [round(1.0 / repeat_factor, 6)] * repeat_factor
    elif damping_mode == "decreasing":
        if repeat_factor in (2, 3):
            vals = [0.65, 0.35] if repeat_factor == 2 else [0.50, 0.30, 0.20]
        else:
            raw = [float(repeat_factor - i) for i in range(repeat_factor)]
            vals = [round(v / sum(raw), 6) for v in raw]
    elif damping_mode == "increasing":
        vals = list(reversed(resolve_damping_alphas("decreasing", repeat_factor)))
    else:  # u_shape
        if repeat_factor in (2, 3):
            vals = [0.50, 0.50] if repeat_factor == 2 else [0.40, 0.20, 0.40]
        else:
            mid = (repeat_factor - 1) / 2.0
            raw = [abs(i - mid) + 1.0 for i in range(repeat_factor)]
            vals = [round(v / sum(raw), 6) for v in raw]

    if len(vals) != repeat_factor:
        raise ValueError(f"Expected {repeat_factor} damping alphas, got {len(vals)}: {vals}")
    if any(not (0.0 < a <= 1.0) for a in vals):
        raise ValueError(f"All damping alphas must be in (0, 1], got {vals}")
    return vals


def _validate_args(num_layers: int, mode: str, head_keep: int, tail_keep: int, repeat_factor: int) -> None:
    if mode not in VALID_LOOP_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_LOOP_MODES}.")
    if repeat_factor < 1:
        raise ValueError(f"repeat_factor must be >= 1, got {repeat_factor}")
    if head_keep < 0 or tail_keep < 0 or (head_keep + tail_keep) > num_layers:
        raise ValueError(f"Invalid head_keep={head_keep}, tail_keep={tail_keep} for {num_layers} layers.")


def _emit_block(chunk: list[int], loop_i: int, alpha: float) -> list[tuple[int, int, float, bool, bool]]:
    """Emits (layer_idx, loop_idx, alpha, is_block_start, is_block_end) for one loop block."""
    last = len(chunk) - 1
    return [(idx, loop_i, alpha, pos == 0, pos == last) for pos, idx in enumerate(chunk)]


def _schedule_monolithic(middle: list[int], alphas: list[float]) -> list[tuple[int, int, float, bool, bool]]:
    """Repeats the entire middle block len(alphas) times with per-iteration damping alpha."""
    if not middle:
        return []
    entries: list[tuple[int, int, float, bool, bool]] = []
    for loop_i, alpha in enumerate(alphas):
        entries.extend(_emit_block(middle, loop_i, alpha))
    return entries


def _schedule_segmented(
    middle: list[int],
    alphas: list[float],
    segment_size: int,
) -> list[tuple[int, int, float, bool, bool]]:
    """Repeats each native-period segment of the middle block in place."""
    if segment_size < 1:
        raise ValueError(f"segment_size must be >= 1, got {segment_size}")
    entries: list[tuple[int, int, float, bool, bool]] = []
    for start in range(0, len(middle), segment_size):
        chunk = middle[start : start + segment_size]
        for loop_i, alpha in enumerate(alphas):
            entries.extend(_emit_block(chunk, loop_i, alpha))
    return entries


def _schedule_local_only(
    middle: list[int],
    layer_types: list[str],
    alphas: list[float],
) -> list[tuple[int, int, float, bool, bool]]:
    """Repeats contiguous sliding/linear runs in middle; full_attention runs once (alpha=1.0)."""
    entries: list[tuple[int, int, float, bool, bool]] = []
    local_run: list[int] = []

    def _flush() -> None:
        if not local_run:
            return
        for loop_i, alpha in enumerate(alphas):
            entries.extend(_emit_block(local_run, loop_i, alpha))
        local_run.clear()

    for idx in middle:
        if layer_types[idx] in LOCAL_OP_TYPES:
            local_run.append(idx)
        else:
            _flush()
            entries.append((idx, 0, 1.0, False, False))
    _flush()
    return entries


def build_execution_schedule(
    layer_types: list[str],
    mode: str = "monolithic",
    head_keep: int = 4,
    tail_keep: int = 4,
    repeat_factor: int = 2,
    segment_size: int = 4,
    damping_mode: str = "naive",
    custom_alphas: Sequence[float] | None = None,
    preset_alphas: Sequence[float] | None = None,
) -> list[ExecutionStep]:
    """Compiles a zero-shot loop topology & damping schedule into ordered ExecutionStep items."""
    num_layers = len(layer_types)
    _validate_args(num_layers, mode, head_keep, tail_keep, repeat_factor)
    alphas = resolve_damping_alphas(damping_mode, repeat_factor, custom_alphas, preset_alphas)

    head = list(range(0, head_keep))
    middle = list(range(head_keep, num_layers - tail_keep))
    tail = list(range(num_layers - tail_keep, num_layers))

    raw: list[tuple[int, int, float, bool, bool]] = [(idx, 0, 1.0, False, False) for idx in head]
    if mode == "monolithic":
        raw.extend(_schedule_monolithic(middle, alphas))
    elif mode == "segmented":
        raw.extend(_schedule_segmented(middle, alphas, segment_size))
    else:
        raw.extend(_schedule_local_only(middle, layer_types, alphas))
    raw.extend((idx, 0, 1.0, False, False) for idx in tail)

    return [
        ExecutionStep(
            step_idx=s_i,
            layer_idx=l_i,
            loop_idx=lp_i,
            op_type=layer_types[l_i],
            alpha=alpha,
            is_block_start=is_start,
            is_block_end=is_end,
        )
        for s_i, (l_i, lp_i, alpha, is_start, is_end) in enumerate(raw)
    ]
