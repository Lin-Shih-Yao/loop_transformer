"""
Step-Indexed KV / Recurrent State Manager.
- During Phase 1 PPL evaluation (enabled=False): strictly enforces use_cache=False
  so repeated layer passes never overwrite Qwen3.5 Gated DeltaNet or Gemma-2 Hybrid Cache.
- During future Phase 2 generate() (enabled=True): isolates state by step_idx rather than layer_idx.
"""

from typing import Any


class StepIndexedCache:
    """Manages per-step_idx cache slots to prevent cross-loop state collision."""

    def __init__(self, enabled: bool = False):
        self.enabled: bool = enabled
        self._slots: dict[int, Any] = {}
        self._seq_length: int = 0

    def get_slot(self, step_idx: int) -> Any:
        """Returns isolated cache state for step_idx, or None when caching is disabled."""
        if not self.enabled:
            return None
        return self._slots.get(step_idx, None)

    def set_slot(self, step_idx: int, state: Any) -> None:
        """Stores updated cache state for step_idx when caching is enabled."""
        if self.enabled and state is not None:
            self._slots[step_idx] = state

    def advance_seq_length(self, delta: int) -> None:
        """Advances tracked cached token length during autoregressive generation."""
        if self.enabled:
            self._seq_length += int(delta)

    def get_seq_length(self) -> int:
        """Returns number of cached prefix tokens (always 0 when disabled)."""
        return self._seq_length if self.enabled else 0

    def clear(self) -> None:
        """Releases all cached tensors and resets sequence length."""
        self._slots.clear()
        self._seq_length = 0
