"""YAML config loading and CLI merge utilities."""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Dict, List, Optional

import yaml


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file into a plain dict."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return cfg


def save_config(cfg: Dict[str, Any], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)


def load_backbones(path: str, keys: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """
    Load backbone definitions from configs/backbones.yaml.

    If keys is provided, only those backbone keys are returned (in keys order).
    If keys is None/empty, all backbones are returned.
    """
    data = load_config(path)
    backbones = data.get("backbones", data if isinstance(data, list) else [])
    if not backbones:
        raise ValueError(f"No backbones found in {path}")

    by_key = {b["key"]: b for b in backbones}
    if keys:
        missing = [k for k in keys if k not in by_key]
        if missing:
            raise KeyError(
                f"Unknown backbone key(s): {missing}. "
                f"Available: {sorted(by_key.keys())}"
            )
        return [deepcopy(by_key[k]) for k in keys]
    return [deepcopy(b) for b in backbones]


def _parse_list_arg(value: Any) -> Any:
    """Parse comma-separated CLI strings into lists of ints or strings."""
    if value is None:
        return None
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return value
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        return []
    # Try int list (seeds, batch sizes)
    try:
        return [int(p) for p in parts]
    except ValueError:
        pass
    # Try float list
    try:
        return [float(p) for p in parts]
    except ValueError:
        pass
    return parts


def merge_cli_overrides(cfg: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge non-None CLI overrides into a config dict.

    Keys whose values are None are ignored (YAML defaults preserved).
    """
    out = deepcopy(cfg)
    list_keys = {
        "seeds",
        "finetune_seeds",
        "finetune_backbones",
        "backbones",
        "dnn_hidden",
        "benchmark_batch_sizes",
        "ensemble_ablation_backbones",
    }
    for key, value in overrides.items():
        if value is None:
            continue
        if key in list_keys and isinstance(value, str):
            value = _parse_list_arg(value)
        out[key] = value
    return out
