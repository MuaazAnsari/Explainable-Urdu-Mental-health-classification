"""Optional Weights & Biases helpers (no-op when use_wandb is False)."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

try:
    import wandb

    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False
    wandb = None  # type: ignore


def init_wandb(cfg: Dict[str, Any]):
    if not cfg.get("use_wandb", False):
        return None
    if not HAS_WANDB:
        print("[wandb] package not installed; continuing without logging")
        return None
    api_key = cfg.get("wandb_api_key") or os.environ.get("WANDB_API_KEY", "")
    if api_key:
        wandb.login(key=api_key)
    run = wandb.init(
        project=cfg.get("wandb_project", "urdu-mental-health"),
        entity=cfg.get("wandb_entity"),
        name=cfg.get("wandb_run_name"),
        config=cfg,
        reinit=True,
    )
    return run


def _clean_for_wandb_table(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    for col in clean.columns:
        s = clean[col]
        non_null = s.dropna()
        looks_numeric = len(non_null) > 0 and non_null.apply(
            lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
        ).all()
        if looks_numeric:
            clean[col] = pd.to_numeric(s, errors="coerce")
        else:
            clean[col] = s.apply(
                lambda v: None if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v)
            )
    return clean


def log_wandb_table(run, name: str, df: Optional[pd.DataFrame]) -> None:
    if run is None or df is None or len(df) == 0 or not HAS_WANDB:
        return
    try:
        run.log({name: wandb.Table(dataframe=_clean_for_wandb_table(df))})
    except Exception as e:
        print(f"[wandb] could not log table '{name}': {e}")


def finish_wandb(run) -> None:
    if run is not None and HAS_WANDB:
        run.finish()
