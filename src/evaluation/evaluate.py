"""Evaluation helpers: metric reporting, prediction dumps, and confusion-matrix CSVs."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from .metrics import full_metric_suite


def save_predictions(y_true, y_pred, y_proba, class_names, prefix: str, cfg: Dict[str, Any]) -> None:
    """Save raw prediction arrays as NPZ."""
    pred_dir = os.path.join(cfg["output_dir"], "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(pred_dir, f"{prefix}_predictions.npz"),
        y_true=y_true,
        y_pred=y_pred,
        y_proba=(y_proba if y_proba is not None else np.array([])),
        class_names=np.array(class_names),
    )


def save_confusion_matrix(
    y_true, y_pred, class_names, prefix: str, cfg: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Write count and row-normalized confusion matrices as CSV
    (no plots — numerical tables only).
    """
    cm_dir = os.path.join(cfg["output_dir"], "confusion_matrices")
    os.makedirs(cm_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(np.float64) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        os.path.join(cm_dir, f"{prefix}_cm_counts.csv")
    )
    pd.DataFrame(cm_norm, index=class_names, columns=class_names).to_csv(
        os.path.join(cm_dir, f"{prefix}_cm_normalized.csv")
    )
    return cm, cm_norm


def save_predictions_and_cm(
    y_true, y_pred, y_proba, class_names, prefix: str, cfg: Dict[str, Any]
) -> Tuple[np.ndarray, np.ndarray]:
    """Save NPZ predictions plus count/normalized confusion-matrix CSVs."""
    save_predictions(y_true, y_pred, y_proba, class_names, prefix, cfg)
    return save_confusion_matrix(y_true, y_pred, class_names, prefix, cfg)


def evaluate_predictions(
    y_true,
    y_pred,
    y_proba,
    class_names: List[str],
    split_name: str,
    run=None,
    log_prefix: str = "",
    cfg: Optional[Dict[str, Any]] = None,
    save_arrays: bool = True,
    array_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    num_classes = len(class_names)
    ms = full_metric_suite(y_true, y_pred, y_proba, num_classes)

    report = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    print(f"\n===== {split_name} =====\n{report}")
    print(
        f"Accuracy {ms['accuracy']:.4f} | Balanced Acc {ms['balanced_accuracy']:.4f} | "
        f"F1(weighted) {ms['f1_weighted']:.4f} | F1(macro) {ms['f1_macro']:.4f} | "
        f"F1(micro) {ms['f1_micro']:.4f} | MCC {ms['mcc']:.4f} | Kappa {ms['cohen_kappa']:.4f} | "
        f"AUROC(macro) {ms['auc_macro']} | AUROC(weighted) {ms['auc_weighted']} | "
        f"AUROC(micro) {ms['auc_micro']}"
    )

    metrics = {f"{log_prefix}{split_name}_{k}": v for k, v in ms.items()}

    if cfg is not None and save_arrays:
        prefix = array_prefix or f"{log_prefix}{split_name}"
        save_predictions_and_cm(y_true, y_pred, y_proba, class_names, prefix, cfg)

    if run is not None:
        run.log(metrics)
    return metrics


def run_tfidf_baseline(
    train_texts,
    train_y,
    test_texts,
    test_y,
    class_names,
    run=None,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
    Xtr = vec.fit_transform(train_texts)
    Xte = vec.transform(test_texts)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xtr, train_y)
    preds = clf.predict(Xte)
    proba = clf.predict_proba(Xte)
    metrics = evaluate_predictions(
        test_y,
        preds,
        proba,
        class_names,
        "tfidf_lr_test",
        run=run,
        log_prefix="baseline_",
        cfg=cfg,
        save_arrays=True,
        array_prefix="tfidf_lr_baseline_test",
    )
    return metrics
