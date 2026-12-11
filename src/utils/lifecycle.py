"""
Hardware Lifecycle Management & Crash-Resilient CSV Persistence.
Ported from ../model_quantization: proactive VRAM cleanup, RAM circuit breaker, and atomic CSV I/O.
"""

import csv
import gc
import os
from typing import Iterable, Mapping
import psutil
import torch

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")


def get_optimal_device() -> str:
    """Returns 'cuda' if available, 'mps' on Apple Silicon, otherwise 'cpu'."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def reclaim_memory(device: str | None = None) -> None:
    """Reclaims Python cyclic objects and releases CUDA / MPS caching allocator pools."""
    gc.collect()
    dev = str(device or get_optimal_device())
    if dev.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif dev.startswith("mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def is_ram_over_limit(threshold_percent: float = 85.0) -> tuple[bool, float]:
    """Checks host RAM usage against a safety circuit-breaker threshold."""
    usage = float(psutil.virtual_memory().percent)
    return usage > threshold_percent, usage


def model_slug(model_id: str) -> str:
    """Converts a HuggingFace model ID or local path into a clean filename slug."""
    cleaned = model_id.rstrip("/")
    if os.path.exists(cleaned):
        cleaned = os.path.basename(cleaned)
    return cleaned.replace("/", "_").replace(" ", "_")


def resolve_output_dir(default_dir: str = "results") -> str:
    """Resolves persistent output directory (supports Kaggle, Colab Drive, or local folder)."""
    if default_dir == "results":
        if os.path.exists("/kaggle/working"):
            out = "/kaggle/working/results"
            os.makedirs(out, exist_ok=True)
            return out
        if os.path.exists("/content/drive/MyDrive"):
            out = "/content/drive/MyDrive/loop_transformer_results"
            os.makedirs(out, exist_ok=True)
            return out
    os.makedirs(default_dir, exist_ok=True)
    return default_dir


def append_csv_row(path: str, fieldnames: list[str], row: Mapping[str, object]) -> None:
    """Appends one row to CSV (creating header if empty) and flushes immediately."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    needs_header = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, mode="a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if needs_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def write_csv_rows(path: str, fieldnames: list[str], rows: Iterable[Mapping[str, object]]) -> None:
    """Atomically writes a complete CSV file via temporary swap."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, mode="w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        handle.flush()
    os.replace(tmp_path, path)
