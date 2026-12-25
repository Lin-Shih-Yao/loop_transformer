"""
Cross-Architecture Manual Loop Forward Engine.
Drives BackboneAdapter over a compiled List[ExecutionStep] with RuntimeContext,
StepIndexedCache (forcing use_cache=False during PPL), and per-step observer hooks.
"""

import inspect
from types import SimpleNamespace
from typing import Any
import torch
import torch.nn as nn
from src.architecture.inspector import BackboneAdapter
from src.architecture.scheduler import ExecutionStep
from src.runtime.cache import StepIndexedCache
from src.runtime.context import RuntimeContext


def _extract_hidden_and_state(layer_output: Any) -> tuple[torch.Tensor, Any]:
    """Unpacks decoder layer return value whether it is a Tensor or a tuple."""
    if isinstance(layer_output, tuple):
        hidden = layer_output[0]
        present = layer_output[1] if len(layer_output) > 1 else None
        return hidden, present
    return layer_output, None


def _get_layer_param_names(layer: nn.Module, cache: dict[type, tuple[set[str], bool]]) -> tuple[set[str], bool]:
    """Caches forward parameter names per layer class to avoid per-step reflection."""
    cls = type(layer)
    if cls not in cache:
        params = inspect.signature(layer.forward).parameters
        has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        cache[cls] = (set(params.keys()), has_kw)
    return cache[cls]


class LoopForwardEngine:
    """Manual zero-shot looped forward engine compatible with Llama, Gemma-2, and Qwen3.5."""

    def __init__(
        self,
        adapter: BackboneAdapter,
        schedule: list[ExecutionStep],
        context: RuntimeContext | None = None,
        cache: StepIndexedCache | None = None,
        observer: Any = None,
    ):
        self.adapter = adapter
        self.schedule = schedule
        self.context = context or RuntimeContext()
        self.cache = cache or StepIndexedCache(enabled=False)
        self.observer = observer
        self._sig_cache: dict[type, tuple[set[str], bool]] = {}

    def _build_layer_kwargs(
        self,
        layer: nn.Module,
        attention_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        position_embeddings: Any,
        cache_position: torch.Tensor,
        cache_slot: Any,
        use_cache: bool,
    ) -> dict[str, Any]:
        """Constructs model-compatible kwargs while strictly isolating recurrent/KV caches."""
        names, has_kw = _get_layer_param_names(layer, self._sig_cache)
        kwargs: dict[str, Any] = {}

        def _put(key: str, val: Any) -> None:
            if key in names or has_kw:
                kwargs[key] = val

        _put("attention_mask", attention_mask)
        _put("position_ids", position_ids)
        if position_embeddings is not None:
            _put("position_embeddings", position_embeddings)
        if "cache_position" in names:
            kwargs["cache_position"] = cache_position
        if "use_cache" in names or has_kw:
            kwargs["use_cache"] = use_cache
        if "past_key_value" in names:
            kwargs["past_key_value"] = cache_slot if use_cache else None
        if "past_key_values" in names:
            kwargs["past_key_values"] = cache_slot if use_cache else None
        return kwargs

    def _compute_t1_prefix(
        self,
        hidden_states: torch.Tensor,
        masks: dict[str, torch.Tensor | None],
        position_ids: torch.Tensor,
        position_embeddings: Any,
        cache_position: torch.Tensor,
        exit_layer_idx: int,
    ) -> torch.Tensor:
        """Runs an undamped T=1 prefix pass (layers 0..exit_layer_idx) for reference h_t1_out."""
        h = hidden_states
        for l_idx in range(exit_layer_idx + 1):
            layer = self.adapter.layers[l_idx]
            op_type = self.adapter.layer_types[l_idx]
            kw = self._build_layer_kwargs(layer, masks.get(op_type), position_ids, position_embeddings, cache_position, None, False)
            h, _ = _extract_hidden_and_state(layer(h, **kw))
        return h

    def _run_step(
        self,
        step: ExecutionStep,
        hidden_states: torch.Tensor,
        masks: dict[str, torch.Tensor | None],
        position_ids: torch.Tensor,
        position_embeddings: Any,
        cache_position: torch.Tensor,
        use_cache: bool,
        block_input: torch.Tensor | None = None,
        ref_exit_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Executes a single scheduled layer step inside RuntimeContext and notifies observer."""
        layer = self.adapter.layers[step.layer_idx]
        cache_slot = self.cache.get_slot(step.step_idx) if use_cache else None
        kwargs = self._build_layer_kwargs(
            layer=layer,
            attention_mask=masks.get(step.op_type),
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            cache_position=cache_position,
            cache_slot=cache_slot,
            use_cache=use_cache,
        )
        with self.context.step_scope(step):
            out = layer(hidden_states, **kwargs)
            hidden_states, present = _extract_hidden_and_state(out)
            exit_idx = getattr(self.observer, "exit_layer_idx", None) if self.observer is not None else None
            if ref_exit_hidden is None and exit_idx is not None and step.layer_idx == exit_idx and step.loop_idx == 0:
                ref_exit_hidden = hidden_states
            if step.is_block_end and block_input is not None and step.alpha < 1.0:
                hidden_states = (1.0 - step.alpha) * block_input + step.alpha * hidden_states
            if use_cache:
                self.cache.set_slot(step.step_idx, present)
            if self.observer is not None:
                self.observer.record(step, hidden_states, ref_hidden=ref_exit_hidden)
        return hidden_states, ref_exit_hidden

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
    ) -> SimpleNamespace:
        """Runs the full zero-shot looped forward pass and returns SimpleNamespace(logits=...)."""
        effective_cache = bool(use_cache and self.cache.enabled)
        past_len = self.cache.get_seq_length() if effective_cache else 0

        hidden_states = self.adapter.embed(input_ids)
        position_ids = self.adapter.build_position_ids(input_ids, past_len=past_len)
        cache_position = position_ids[0]
        position_embeddings = self.adapter.compute_position_embeddings(hidden_states, position_ids)
        masks = self.adapter.build_attention_masks(hidden_states)

        exit_idx = getattr(self.observer, "exit_layer_idx", None) if self.observer is not None else None
        ref_exit_hidden: torch.Tensor | None = None
        if exit_idx is not None and self.context.mode != "monolithic":
            ref_exit_hidden = self._compute_t1_prefix(
                hidden_states, masks, position_ids, position_embeddings, cache_position, exit_idx
            )

        block_input: torch.Tensor | None = None
        for step in self.schedule:
            if step.is_block_start:
                block_input = hidden_states if step.alpha < 1.0 else None
            hidden_states, ref_exit_hidden = self._run_step(
                step=step,
                hidden_states=hidden_states,
                masks=masks,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                cache_position=cache_position,
                use_cache=effective_cache,
                block_input=block_input,
                ref_exit_hidden=ref_exit_hidden,
            )
            if step.is_block_end:
                block_input = None

        if effective_cache:
            self.cache.advance_seq_length(input_ids.shape[1])

        hidden_states = self.adapter.apply_final_norm(hidden_states)
        logits = self.adapter.compute_logits(hidden_states, logits_to_keep=logits_to_keep)
        return SimpleNamespace(logits=logits)

    def __call__(self, *args, **kwargs) -> SimpleNamespace:
        return self.forward(*args, **kwargs)
