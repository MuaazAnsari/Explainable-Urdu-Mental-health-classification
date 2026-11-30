"""Classification metrics, multi-seed aggregation, and statistical tests."""

from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

FULL_METRIC_NAMES = [
    "accuracy",
    "balanced_accuracy",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_micro",
    "recall_micro",
    "f1_micro",
    "mcc",
    "cohen_kappa",
    "auc_macro",
    "auc_weighted",
    "auc_micro",
]


def full_metric_suite(y_true, y_pred, y_proba, num_classes: int) -> Dict[str, Optional[float]]:
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    p_ma, r_ma, f1_ma, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_mi, r_mi, f1_mi, _ = precision_recall_fscore_support(
        y_true, y_pred, average="micro", zero_division=0
    )
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)

    auc_macro = auc_weighted = auc_micro = None
    if y_proba is not None:
        try:
            y_oh = label_binarize(y_true, classes=list(range(num_classes)))
            auc_macro = float(roc_auc_score(y_oh, y_proba, average="macro", multi_class="ovr"))
            auc_weighted = float(
                roc_auc_score(y_oh, y_proba, average="weighted", multi_class="ovr")
            )
            auc_micro = float(roc_auc_score(y_oh.ravel(), np.asarray(y_proba).ravel()))
        except Exception as e:
            print(f"[metrics] AUROC skipped: {e}")

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f1_w),
        "precision_macro": float(p_ma),
        "recall_macro": float(r_ma),
        "f1_macro": float(f1_ma),
        "precision_micro": float(p_mi),
        "recall_micro": float(r_mi),
        "f1_micro": float(f1_mi),
        "mcc": float(mcc),
        "cohen_kappa": float(kappa),
        "auc_macro": auc_macro,
        "auc_weighted": auc_weighted,
        "auc_micro": auc_micro,
    }


def quick_metrics(y_true, y_pred, y_proba, num_classes: int) -> Dict[str, Optional[float]]:
    return full_metric_suite(y_true, y_pred, y_proba, num_classes)


def mcnemar_test(y_true, pred1, pred2):
    """McNemar's test comparing two classifiers on the same labels."""
    c1, c2 = (pred1 == y_true), (pred2 == y_true)
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    if b + c == 0:
        return 0.0, 1.0, b, c
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = 1 - chi2.cdf(stat, df=1)
    return float(stat), float(p), b, c


def bootstrap_ci(
    y_true,
    y_pred,
    metric_fn: Callable,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
):
    """Bootstrap confidence interval for a scalar metric."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    scores = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        scores[i] = metric_fn(y_true[idx], y_pred[idx])
    lo, hi = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(scores.mean()), float(lo), float(hi)


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size between two proportions."""
    phi1 = 2 * np.arcsin(np.sqrt(np.clip(p1, 0.0, 1.0)))
    phi2 = 2 * np.arcsin(np.sqrt(np.clip(p2, 0.0, 1.0)))
    return float(abs(phi1 - phi2))


def mean_std(values):
    """Simple mean / std over multi-seed values."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(values.mean()), float(values.std(ddof=1))


def build_backbone_comparison_table(seed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed rows into mean/std per backbone."""
    metric_cols = [f"dnn_only_test_{m}" for m in FULL_METRIC_NAMES] + [
        f"ensemble_test_{m}" for m in FULL_METRIC_NAMES
    ] + ["cohens_h_ensemble_vs_dnn"]
    rows = []
    for key, grp in seed_df.groupby("backbone"):
        row = {
            "Backbone": grp["display_name"].iloc[0],
            "HF Model": grp["hf_name"].iloc[0],
            "backbone_key": key,
            "N seeds": len(grp),
        }
        for m in metric_cols:
            if m not in grp.columns:
                row[f"{m}_mean"] = row[f"{m}_std"] = None
                continue
            vals = grp[m].dropna().values
            if len(vals) == 0:
                row[f"{m}_mean"] = row[f"{m}_std"] = None
                continue
            mean, sd = mean_std(vals)
            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = sd
        rows.append(row)
    return pd.DataFrame(rows)
