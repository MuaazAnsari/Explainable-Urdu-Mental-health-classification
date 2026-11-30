"""Dataset loading utilities."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from .preprocessing import clean_urdu_text


def load_dataset(cfg: Dict[str, Any]) -> pd.DataFrame:
    """
    Load CSV, detect/rename text & label columns, clean Urdu text.

    Returns a DataFrame with columns: text, label, clean_text.
    """
    path = cfg["data_path"]
    df = pd.read_csv(path)
    print(f"[data] loaded {len(df)} rows, columns: {list(df.columns)}")

    text_col = cfg.get("text_col") if cfg.get("text_col") in df.columns else None
    label_col = cfg.get("label_col") if cfg.get("label_col") in df.columns else None

    if text_col is None:
        for c in ["text", "tweet", "Tweet", "Text", "sentence", "Sentence", "content", "Content", "urdu_tweet"]:
            if c in df.columns:
                text_col = c
                break
    if label_col is None:
        for c in ["label", "Label", "class", "Class", "category", "Category", "target"]:
            if c in df.columns:
                label_col = c
                break

    if text_col is None or label_col is None:
        raise ValueError(
            f"Could not auto-detect text/label columns. Found: {list(df.columns)}. "
            f"Set --text_col / --label_col (or YAML text_col / label_col) explicitly."
        )

    print(f"[data] using text_col='{text_col}', label_col='{label_col}'")
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["clean_text"] = df["text"].apply(clean_urdu_text)
    before = len(df)
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)
    print(f"[data] dropped {before - len(df)} empty-after-cleaning rows; {len(df)} remain")
    return df
