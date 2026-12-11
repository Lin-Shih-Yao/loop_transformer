"""
Dynamic Architecture Inspector & Cross-Architecture Backbone Adapter.
Parses AutoConfig (top-level or text_config) into canonical operator tags and
unifies model.model / model.model.language_model forward primitives.
"""

import math
from typing import Any
import torch
import torch.nn as nn
from transformers import AutoConfig

OP_FULL = "full_attention"
OP_SLIDING = "sliding_attention"
OP_LINEAR = "linear_attention"


def is_local_or_linear_op(op_type: str) -> bool:
    """Returns True for sliding-window or linear-attention (DeltaNet) layers."""
    return op_type in (OP_SLIDING, OP_LINEAR)


def get_text_config(model_or_config: Any) -> Any:
    """Extracts the text backbone config from a model, config, or HF model ID."""
    if isinstance(model_or_config, str):
        cfg = AutoConfig.from_pretrained(model_or_config, trust_remote_code=True)
    else:
        cfg = getattr(model_or_config, "config", model_or_config)

    if hasattr(cfg, "get_text_config") and callable(cfg.get_text_config):
        try:
            return cfg.get_text_config()
        except Exception:
            pass
    return getattr(cfg, "text_config", None) or cfg


def _normalize_op_type(raw_type: str) -> str:
    """Maps vendor layer labels to full_attention / sliding_attention / linear_attention."""
    token = str(raw_type).strip().lower()
    if "linear" in token or "delta" in token or "ssm" in token or "mamba" in token:
        return OP_LINEAR
    if "sliding" in token or "local" in token:
        return OP_SLIDING
    return OP_FULL


def _infer_from_family_rules(text_cfg: Any, num_layers: int) -> list[str]:
    """Fallback operator tagging when config.layer_types is absent."""
    model_type = str(getattr(text_cfg, "model_type", "")).lower()
    full_interval = getattr(text_cfg, "full_attention_interval", None)

    if full_interval and int(full_interval) > 1:
        interval = int(full_interval)
        return [OP_FULL if (i + 1) % interval == 0 else OP_LINEAR for i in range(num_layers)]
    if "qwen3_5" in model_type or "qwen3.5" in model_type:
        return [OP_FULL if (i + 1) % 4 == 0 else OP_LINEAR for i in range(num_layers)]
    if "gemma2" in model_type or ("gemma" in model_type and getattr(text_cfg, "sliding_window", None)):
        return [OP_SLIDING if i % 2 == 0 else OP_FULL for i in range(num_layers)]
    return [OP_FULL] * num_layers


def inspect_model_layer_types(model_or_config: Any) -> list[str]:
    """Returns canonical operator type for every decoder layer in order."""
    text_cfg = get_text_config(model_or_config)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    if num_layers <= 0:
        raise ValueError(f"Invalid num_hidden_layers={num_layers} in {type(text_cfg).__name__}")
    explicit = getattr(text_cfg, "layer_types", None)
    if explicit and len(explicit) == num_layers:
        return [_normalize_op_type(t) for t in explicit]
    return _infer_from_family_rules(text_cfg, num_layers)


def infer_segment_period(model_or_config: Any, layer_types: list[str] | None = None) -> int:
    """Infers native cycle period for segmented looping (Qwen3.5=4, Gemma-2=2, Llama=4)."""
    text_cfg = get_text_config(model_or_config)
    full_interval = getattr(text_cfg, "full_attention_interval", None)
    if full_interval and int(full_interval) > 1:
        return int(full_interval)
    types = layer_types if layer_types is not None else inspect_model_layer_types(text_cfg)
    if OP_SLIDING in types and OP_FULL in types:
        return 2
    if OP_LINEAR in types and OP_FULL in types:
        full_ids = [i for i, op in enumerate(types) if op == OP_FULL]
        return (full_ids[1] - full_ids[0]) if len(full_ids) >= 2 else 4
    return 4


def _build_4d_causal_mask(
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Builds an additive [1, 1, seq_len, seq_len] causal or sliding-window mask."""
    min_val = torch.finfo(dtype).min
    rows = torch.arange(seq_len, device=device)[:, None]
    cols = torch.arange(seq_len, device=device)[None, :]
    allowed = cols <= rows
    if sliding_window is not None and sliding_window > 0:
        allowed = allowed & ((rows - cols) < sliding_window)
    mask = torch.full((1, 1, seq_len, seq_len), min_val, dtype=dtype, device=device)
    return mask.masked_fill(allowed.unsqueeze(0).unsqueeze(0), 0.0)


class BackboneAdapter:
    """Unified adapter over model.model and model.model.language_model decoder stacks."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.text_config = get_text_config(model)
        self.backbone = self._unwrap_backbone(model)
        self.lm_head = getattr(model, "lm_head", None)
        self.layers = self.backbone.layers
        self.layer_types = inspect_model_layer_types(self.text_config)

    @staticmethod
    def _unwrap_backbone(model: nn.Module) -> nn.Module:
        inner = getattr(model, "model", model)
        lang = getattr(inner, "language_model", None)
        if lang is not None and hasattr(lang, "layers"):
            return lang
        if hasattr(inner, "layers"):
            return inner
        raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embeds token IDs, applying Gemma-2 sqrt(hidden_size) scaling only if unscaled."""
        hidden = self.backbone.embed_tokens(input_ids)
        model_type = str(getattr(self.text_config, "model_type", "")).lower()
        if "gemma2" in model_type and not hasattr(self.backbone.embed_tokens, "embed_scale"):
            hidden = hidden * math.sqrt(self.text_config.hidden_size)
        return hidden

    def build_position_ids(self, input_ids: torch.Tensor, past_len: int = 0) -> torch.Tensor:
        """Creates [batch, seq_len] position IDs offset by past_len."""
        bsz, seq_len = input_ids.shape
        pos = torch.arange(past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long)
        return pos.unsqueeze(0).expand(bsz, -1)

    def compute_position_embeddings(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
    ):
        """Computes shared RoPE (cos, sin) tuple when backbone exposes rotary_emb."""
        rotary = getattr(self.backbone, "rotary_emb", None)
        return rotary(hidden_states, position_ids) if rotary is not None else None

    def build_attention_masks(self, hidden_states: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """Builds per-operator-type attention masks for one forward pass."""
        seq_len, dtype, device = hidden_states.shape[1], hidden_states.dtype, hidden_states.device
        masks: dict[str, torch.Tensor | None] = {OP_LINEAR: None}
        if OP_FULL in self.layer_types:
            masks[OP_FULL] = _build_4d_causal_mask(seq_len, dtype, device, sliding_window=None)
        if OP_SLIDING in self.layer_types:
            win = getattr(self.text_config, "sliding_window", None)
            masks[OP_SLIDING] = _build_4d_causal_mask(seq_len, dtype, device, sliding_window=win)
        return masks

    def apply_final_norm(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Applies final RMSNorm/LayerNorm when present on the backbone."""
        norm = getattr(self.backbone, "norm", None)
        return norm(hidden_states) if norm is not None else hidden_states

    def compute_logits(self, hidden_states: torch.Tensor, logits_to_keep: int | None = None) -> torch.Tensor:
        """Projects hidden states to vocab logits and applies Gemma-2 final_logit_softcapping."""
        if logits_to_keep is not None and logits_to_keep < hidden_states.shape[1]:
            hidden_states = hidden_states[:, -logits_to_keep:, :]
        logits = self.lm_head(hidden_states) if self.lm_head is not None else hidden_states
        softcap = getattr(self.text_config, "final_logit_softcapping", None)
        if softcap is not None and float(softcap) > 0:
            logits = torch.tanh(logits / float(softcap)) * float(softcap)
        return logits
