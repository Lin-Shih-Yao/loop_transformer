"""
Global Runtime Execution Context.
Tracks the active ExecutionStep (step_idx, layer_idx, loop_idx, op_type, target bits)
so observers and future Phase 2 hooks can query execution state without invasive args.
"""

from contextlib import contextmanager
from typing import Iterator
from src.architecture.scheduler import ExecutionStep


class RuntimeContext:
    """Lightweight state machine exposing the currently executing schedule step."""

    def __init__(self, mode: str = "monolithic"):
        self.mode: str = mode
        self.current_step: ExecutionStep | None = None

    @property
    def step_idx(self) -> int | None:
        return self.current_step.step_idx if self.current_step is not None else None

    @property
    def layer_idx(self) -> int | None:
        return self.current_step.layer_idx if self.current_step is not None else None

    @property
    def loop_idx(self) -> int | None:
        return self.current_step.loop_idx if self.current_step is not None else None

    @property
    def op_type(self) -> str | None:
        return self.current_step.op_type if self.current_step is not None else None

    def enter_step(self, step: ExecutionStep) -> None:
        """Sets the active execution step."""
        self.current_step = step

    def reset(self) -> None:
        """Clears the active execution step after a forward pass completes."""
        self.current_step = None

    @contextmanager
    def step_scope(self, step: ExecutionStep) -> Iterator[ExecutionStep]:
        """Context manager ensuring current_step is always updated and cleanly exited."""
        self.current_step = step
        try:
            yield step
        finally:
            self.current_step = None
