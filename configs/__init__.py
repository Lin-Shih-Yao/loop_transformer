"""
Configuration Loader for configs/experiments.yaml.
"""

import os
from typing import Any
import yaml

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "experiments.yaml")


def load_experiment_config(path: str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Loads the centralized experiment YAML configuration."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def get_model_spec(config: dict[str, Any], model_id: str) -> dict[str, Any]:
    """Looks up model metadata and T=1 golden baseline by exact or suffix match."""
    models = config.get("models", {})
    if model_id in models:
        return models[model_id]
    norm = model_id.rstrip("/").replace("_", "/").lower()
    for key, spec in models.items():
        if norm.endswith(key.lower()) or norm.endswith(key.split("/")[-1].lower()):
            return spec
    return {}


def get_baseline_ppl(config: dict[str, Any], model_id: str) -> float | None:
    """Returns verified T=1 golden baseline PPL if registered, else None."""
    spec = get_model_spec(config, model_id)
    ppl = spec.get("baseline_t1", {}).get("ppl")
    return float(ppl) if ppl is not None else None


def get_damping_preset(config: dict[str, Any], damping_mode: str, repeat_factor: int) -> list[float] | None:
    """Returns configured alpha list for (damping_mode, repeat_factor) if present in YAML."""
    schedules = config.get("damping_schedules", {})
    entry = schedules.get(damping_mode, {})
    alphas_map = entry.get("alphas")
    if isinstance(alphas_map, dict):
        vals = alphas_map.get(repeat_factor) or alphas_map.get(str(repeat_factor))
        return [float(v) for v in vals] if vals else None
    if isinstance(alphas_map, list) and len(alphas_map) == repeat_factor:
        return [float(v) for v in alphas_map]
    return None


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "load_experiment_config",
    "get_model_spec",
    "get_baseline_ppl",
    "get_damping_preset",
]
