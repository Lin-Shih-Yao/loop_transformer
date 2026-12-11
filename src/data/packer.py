"""
Token Streaming Packing Buffer (N, 2048) & Official Strided Sliding-Window PPL Engine.
Ported from ../model_quantization: zero-padding-free packing, 2048/512 sliding window,
-100 context masking, Gemma BOS retention, chunked NLL, and per-step VRAM reclamation.
"""

import inspect
import math
import random
import time
from typing import Callable
import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
from src.utils.lifecycle import is_ram_over_limit, reclaim_memory

DATASET_REGISTRY = {
    "wikitext2": (
        [("wikitext", "wikitext-2-raw-v1", "train", {}), ("Salesforce/wikitext", "wikitext-2-raw-v1", "train", {})],
        lambda x: x.get("text", ""),
    ),
    "c4": ([("allenai/c4", "en", "train", {"streaming": True})], lambda x: x.get("text", "")),
    "humaneval": (
        [("openai_humaneval", None, "test", {}), ("openai/openai_humaneval", None, "test", {})],
        lambda x: x.get("prompt", ""),
    ),
    "gsm8k": (
        [("openai/gsm8k", "main", "train", {}), ("gsm8k", "main", "train", {})],
        lambda x: f"{x.get('question', '').strip()}\n{x.get('answer', '').strip()}" if (x.get("question") or x.get("answer")) else "",
    ),
}


def _fetch_dataset(dataset_name: str):
    """Loads dataset from the first reachable source in DATASET_REGISTRY."""
    sources, _ = DATASET_REGISTRY[dataset_name]
    for path, cfg, split, kwargs in sources:
        try:
            return load_dataset(path, cfg, split=split, **kwargs)
        except Exception:
            continue
    raise RuntimeError(f"Failed to load dataset '{dataset_name}'.")


def pack_token_stream(
    tokenizer,
    dataset_name: str = "wikitext2",
    n_samples: int = 128,
    seq_len: int = 2048,
    seed: int = 42,
) -> torch.Tensor:
    """Packs continuous token streams into a strict [n_samples, seq_len] tensor without padding."""
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    random.seed(seed)
    torch.manual_seed(seed)
    _, extractor = DATASET_REGISTRY[dataset_name]
    dataset = _fetch_dataset(dataset_name)

    samples, buf, it = [], [], iter(dataset)
    for _ in range(n_samples * 250):
        if len(samples) >= n_samples:
            break
        try:
            item = next(it)
        except StopIteration:
            it = iter(dataset)
            item = next(it)
        text = extractor(item)
        if not text or not text.strip():
            continue
        buf.extend(tokenizer.encode(text, add_special_tokens=False))
        while len(buf) >= seq_len and len(samples) < n_samples:
            samples.append(torch.tensor([buf[:seq_len]], dtype=torch.long))
            buf = buf[seq_len:]

    if len(samples) < n_samples:
        raise RuntimeError(f"Insufficient samples harvested: {len(samples)}/{n_samples}.")
    return torch.cat(samples, dim=0)


def load_eval_corpus(
    tokenizer,
    dataset_name: str = "Salesforce/wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    dataset_split: str = "test",
) -> torch.Tensor:
    """Loads and tokenizes evaluation text into a [1, seq_len] token ID tensor."""
    dataset = load_dataset(dataset_name, dataset_config, split=dataset_split)
    full_text = "\n\n".join(t for t in dataset["text"] if t.strip())
    return tokenizer(full_text, return_tensors="pt").input_ids


def compute_chunked_nll(
    shift_logits: torch.Tensor,
    shift_labels: torch.Tensor,
    chunk_size: int = 256,
) -> float:
    """Computes exact summed NLL in token chunks to prevent fp32 memory spikes."""
    flat_logits = shift_logits.reshape(-1, shift_logits.size(-1))
    flat_labels = shift_labels.reshape(-1)
    total_nll = 0.0
    for start in range(0, flat_labels.numel(), chunk_size):
        end = min(start + chunk_size, flat_labels.numel())
        c_labels = flat_labels[start:end]
        if torch.any(c_labels != -100):
            loss = F.cross_entropy(flat_logits[start:end].float(), c_labels, ignore_index=-100, reduction="sum")
            total_nll += float(loss.item())
    return total_nll


def _prepare_window(
    corpus_ids: torch.Tensor,
    begin_loc: int,
    prev_end: int,
    max_length: int,
    stride: int,
    bos_id: int | None,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Builds one sliding window with -100 context masking and Gemma-safe BOS retention."""
    seq_len = corpus_ids.size(1)
    needs_bos = bos_id is not None and corpus_ids[0, begin_loc].item() != bos_id
    cap = max_length - 1 if (needs_bos and stride == max_length and max_length > 1) else max_length
    end_loc = min(begin_loc + cap, seq_len)
    trg_len = end_loc - prev_end

    raw = corpus_ids[:, begin_loc:end_loc].to(device)
    targets = raw.clone()
    targets[:, :-trg_len] = -100

    if needs_bos and (raw.shape[1] < max_length or raw.shape[1] > trg_len):
        if raw.shape[1] >= max_length:
            raw, targets = raw[:, 1:], targets[:, 1:]
        bos = torch.full((1, 1), bos_id, dtype=raw.dtype, device=device)
        mask = torch.full((1, 1), -100, dtype=targets.dtype, device=device)
        raw, targets = torch.cat([bos, raw], dim=1), torch.cat([mask, targets], dim=1)
    return raw, targets, end_loc


def _score_window(forward_fn: Callable, input_ids: torch.Tensor, target_ids: torch.Tensor, valid_tokens: int) -> float:
    """Runs one no-grad forward pass with use_cache=False and optional logits_to_keep."""
    fn = forward_fn.forward if hasattr(forward_fn, "forward") else forward_fn
    params = inspect.signature(fn).parameters
    keep_len = min(input_ids.shape[1], valid_tokens + 1)
    use_keep = "logits_to_keep" in params and keep_len < input_ids.shape[1]

    kwargs: dict = {"input_ids": input_ids, "use_cache": False}
    if use_keep:
        kwargs["logits_to_keep"] = keep_len

    with torch.no_grad():
        logits = forward_fn(**kwargs).logits
        shift_logits = logits[:, -keep_len:-1, :] if use_keep else logits[:, :-1, :]
        shift_labels = target_ids[:, -(keep_len - 1):] if use_keep else target_ids[:, 1:]
        return compute_chunked_nll(shift_logits, shift_labels)


def evaluate_sliding_ppl(
    forward_fn: Callable,
    tokenizer,
    corpus_ids: torch.Tensor | None = None,
    device: str = "mps",
    max_length: int = 2048,
    stride: int = 512,
    max_steps: int | None = None,
) -> dict[str, float | int]:
    """Evaluates official Strided Sliding-Window PPL (2048 window, 512 stride)."""
    ids = corpus_ids if corpus_ids is not None else load_eval_corpus(tokenizer)
    seq_len, bos_id = ids.size(1), getattr(tokenizer, "bos_token_id", None)
    total_steps = min((seq_len + stride - 1) // stride, max_steps) if max_steps else (seq_len + stride - 1) // stride

    nll_sum, total_tokens, step_count, prev_end, begin_loc = 0.0, 0, 0, 0, 0
    start_time = time.time()
    bar = tqdm(total=total_steps, desc="Sliding-Window PPL")

    while begin_loc < seq_len:
        input_ids, target_ids, end_loc = _prepare_window(ids, begin_loc, prev_end, max_length, stride, bos_id, device)
        valid_tokens = int((target_ids[:, 1:] != -100).sum().item())
        if valid_tokens > 0:
            nll_sum += _score_window(forward_fn, input_ids, target_ids, valid_tokens)
            total_tokens += valid_tokens

        prev_end, step_count = end_loc, step_count + 1
        bar.update(1)
        del input_ids, target_ids
        reclaim_memory(device)

        over_limit, mem_pct = is_ram_over_limit(85.0)
        if over_limit or end_loc == seq_len or (max_steps and step_count >= max_steps):
            if over_limit:
                print(f"\n⚠️ Host RAM reached {mem_pct:.1f}% (>85%). Aborting safely.")
            break
        begin_loc = max(0, end_loc - (max_length - stride))

    bar.close()
    elapsed = time.time() - start_time
    ppl = math.exp(nll_sum / total_tokens) if total_tokens > 0 else float("nan")
    return {"ppl": ppl, "total_tokens": total_tokens, "elapsed_sec": elapsed, "total_steps": step_count}
