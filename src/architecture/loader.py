"""
Unified Model & Tokenizer Loader (Ported from ../model_quantization).
Reuses local weights in ./models or ../model_quantization/models when available.
"""

import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)
from src.utils.lifecycle import get_optimal_device

DEFAULT_SEARCH_DIRS = ("./models", "../model_quantization/models")


def resolve_model_path(
    model_id: str,
    search_dirs: tuple[str, ...] = DEFAULT_SEARCH_DIRS,
) -> str:
    """Resolves a model ID to a local cached directory if present, else returns model_id."""
    if os.path.exists(model_id):
        return os.path.abspath(model_id)
    short_name = model_id.replace("/", "_")
    for base_dir in search_dirs:
        candidate = os.path.abspath(os.path.join(base_dir, short_name))
        if os.path.exists(candidate):
            return candidate
    return model_id


def parse_dtype(dtype: str | torch.dtype | None) -> torch.dtype:
    """Normalizes string or torch.dtype input into a concrete torch.dtype."""
    if isinstance(dtype, torch.dtype):
        return dtype
    mapping = {
        None: torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[dtype]


def load_tokenizer(model_id_or_path: str, **kwargs) -> PreTrainedTokenizerBase:
    """Loads tokenizer with AutoProcessor fallback and ensures pad_token is set."""
    resolved = resolve_model_path(model_id_or_path)
    tok_kwargs = {"trust_remote_code": True, **kwargs}
    try:
        tokenizer = AutoTokenizer.from_pretrained(resolved, **tok_kwargs)
    except (ValueError, KeyError, AttributeError):
        processor = AutoProcessor.from_pretrained(resolved, **tok_kwargs)
        tokenizer = getattr(processor, "tokenizer", processor)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_model(
    model_id_or_path: str,
    device: str | None = None,
    dtype: str | torch.dtype | None = None,
    device_map: str | dict | None = None,
    **kwargs,
) -> torch.nn.Module:
    """Loads Causal LM (or ImageTextToText wrapper) cleanly onto CUDA / MPS / CPU."""
    resolved = resolve_model_path(model_id_or_path)
    actual_device = device or get_optimal_device()
    actual_dtype = parse_dtype(dtype)
    resolved_map = "cuda" if (device_map is None and actual_device == "cuda") else device_map

    load_kwargs = {
        "torch_dtype": actual_dtype,
        "low_cpu_mem_usage": True,
        "device_map": resolved_map,
        "trust_remote_code": True,
        **kwargs,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(resolved, **load_kwargs)
    except (ValueError, KeyError, AttributeError):
        model = AutoModelForImageTextToText.from_pretrained(resolved, **load_kwargs)

    if resolved_map is None and actual_device:
        model = model.to(actual_device)
    model.eval()
    return model


def load_model_and_tokenizer(
    model_id_or_path: str,
    device: str | None = None,
    dtype: str | torch.dtype | None = None,
    **kwargs,
) -> tuple[torch.nn.Module, PreTrainedTokenizerBase]:
    """Sequentially loads tokenizer and model onto the target device."""
    target_device = device or get_optimal_device()
    tokenizer = load_tokenizer(model_id_or_path)
    model = load_causal_model(model_id_or_path, device=target_device, dtype=dtype, **kwargs)
    return model, tokenizer
