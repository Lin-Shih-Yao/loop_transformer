"""
Decoupled Loop Execution Scheduler.
Compiles topology ('monolithic', 'segmented', 'local_only') and reserved Phase 2
mixed-precision bit metadata into an ordered List[ExecutionStep] without mutating weights.
"""

from dataclasses import dataclass
from src.architecture.inspector import OP_LINEAR, OP_SLIDING

VALID_LOOP_MODES = ("monolithic", "segmented", "local_only")
LOCAL_OP_TYPES = (OP_SLIDING, OP_LINEAR)


@dataclass(frozen=True)
class ExecutionStep:
    """One logical decoder-layer execution step inside a looped forward pass."""

    step_idx: int
    layer_idx: int
    loop_idx: int
    op_type: str
    # Reserved for Phase 2 spatial/temporal mixed-precision PTQ (unused in Phase 1)
    weight_bits: int = 16
    act_bits: int = 16
    act_clipped: bool = False


def _validate_args(
    num_layers: int,
    mode: str,
    head_keep: int,
    tail_keep: int,
    repeat_factor: int,
) -> None:
    if mode not in VALID_LOOP_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_LOOP_MODES}.")
    if repeat_factor < 1:
        raise ValueError(f"repeat_factor must be >= 1, got {repeat_factor}")
    if head_keep < 0 or tail_keep < 0 or (head_keep + tail_keep) > num_layers:
        raise ValueError(f"Invalid head_keep={head_keep}, tail_keep={tail_keep} for {num_layers} layers.")


def _schedule_monolithic(middle: list[int], repeat_factor: int) -> list[tuple[int, int]]:
    """Repeats the entire middle block repeat_factor times."""
    return [(idx, loop_i) for loop_i in range(repeat_factor) for idx in middle]


def _schedule_segmented(
    middle: list[int],
    repeat_factor: int,
    segment_size: int,
) -> list[tuple[int, int]]:
    """Repeats each native-period segment of the middle block in place."""
    if segment_size < 1:
        raise ValueError(f"segment_size must be >= 1, got {segment_size}")
    pairs: list[tuple[int, int]] = []
    for start in range(0, len(middle), segment_size):
        chunk = middle[start : start + segment_size]
        for loop_i in range(repeat_factor):
            pairs.extend((idx, loop_i) for idx in chunk)
    return pairs


def _schedule_local_only(
    middle: list[int],
    layer_types: list[str],
    repeat_factor: int,
) -> list[tuple[int, int]]:
    """Repeats contiguous sliding/linear runs in middle; full_attention runs once (loop_idx=0)."""
    pairs: list[tuple[int, int]] = []
    local_run: list[int] = []

    def _flush() -> None:
        if not local_run:
            return
        for loop_i in range(repeat_factor):
            pairs.extend((idx, loop_i) for idx in local_run)
        local_run.clear()

    for idx in middle:
        if layer_types[idx] in LOCAL_OP_TYPES:
            local_run.append(idx)
        else:
            _flush()
            pairs.append((idx, 0))
    _flush()
    return pairs


def build_execution_schedule(
    layer_types: list[str],
    mode: str = "monolithic",
    head_keep: int = 4,
    tail_keep: int = 4,
    repeat_factor: int = 2,
    segment_size: int = 4,
) -> list[ExecutionStep]:
    """Compiles a zero-shot loop topology into an ordered list of ExecutionStep items."""
    num_layers = len(layer_types)
    _validate_args(num_layers, mode, head_keep, tail_keep, repeat_factor)

    head = list(range(0, head_keep))
    middle = list(range(head_keep, num_layers - tail_keep))
    tail = list(range(num_layers - tail_keep, num_layers))

    raw_pairs: list[tuple[int, int]] = [(idx, 0) for idx in head]
    if mode == "monolithic":
        raw_pairs.extend(_schedule_monolithic(middle, repeat_factor))
    elif mode == "segmented":
        raw_pairs.extend(_schedule_segmented(middle, repeat_factor, segment_size))
    else:
        raw_pairs.extend(_schedule_local_only(middle, layer_types, repeat_factor))
    raw_pairs.extend((idx, 0) for idx in tail)

    return [
        ExecutionStep(step_idx=s_i, layer_idx=l_i, loop_idx=lp_i, op_type=layer_types[l_i])
        for s_i, (l_i, lp_i) in enumerate(raw_pairs)
    ]
