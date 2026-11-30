"""ML ensemble: four base classifiers + 15-subset soft-voting ablation."""

from __future__ import annotations

import gc
import itertools
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.evaluation.metrics import quick_metrics

try:
    import lightgbm as lgb

    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

ABLATION_KEYS = ["lsvc", "lr", "rf", "gbm"]
ALL_COMBOS: List[Tuple[str, ...]] = []
for r in range(1, len(ABLATION_KEYS) + 1):
    for combo in itertools.combinations(ABLATION_KEYS, r):
        ALL_COMBOS.append(combo)
FULL_COMBO = tuple(ABLATION_KEYS)
assert len(ALL_COMBOS) == 15


def combo_key(subset: Sequence[str]) -> str:
    return "+".join(subset)


def build_individual_classifier(name: str, cfg: Dict[str, Any], seed: int):
    if name == "lsvc":
        return CalibratedClassifierCV(
            LinearSVC(
                max_iter=cfg.get("svc_max_iter", 3000),
                class_weight="balanced",
                dual=True,
                random_state=seed,
            ),
            cv=3,
        )
    if name == "lr":
        return LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, random_state=seed)
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=400, class_weight="balanced", random_state=seed, n_jobs=-1
        )
    if name == "gbm":
        if HAS_LGBM:
            return lgb.LGBMClassifier(
                n_estimators=400, class_weight="balanced", random_state=seed, verbose=-1
            )
        return GradientBoostingClassifier(n_estimators=300, random_state=seed)
    raise ValueError(f"unknown classifier name: {name}")


def fit_individual_classifiers(cfg: Dict[str, Any], seed: int, Xtr_scaled, ytr):
    clfs, fit_times = {}, {}
    for name in ABLATION_KEYS:
        clf = build_individual_classifier(name, cfg, seed)
        t0 = time.time()
        clf.fit(Xtr_scaled, ytr)
        fit_times[name] = time.time() - t0
        clfs[name] = clf
        print(f"[ensemble] fit {name}: {fit_times[name]:.1f}s")
    return clfs, fit_times


def get_probas(clfs: Dict[str, Any], X_scaled) -> Dict[str, np.ndarray]:
    return {name: clf.predict_proba(X_scaled) for name, clf in clfs.items()}


def evaluate_all_combos(
    probas_val,
    probas_test,
    y_val,
    y_test,
    num_classes: int,
    backbone_key: str,
    seed: int,
    cfg: Optional[Dict[str, Any]] = None,
    combos_to_run: Optional[List[Tuple[str, ...]]] = None,
) -> List[Dict[str, Any]]:
    combos_to_run = combos_to_run if combos_to_run is not None else ALL_COMBOS
    rows = []
    all_probas_val, all_probas_test = {}, {}
    all_preds_val, all_preds_test = {}, {}

    for combo in combos_to_run:
        ck = combo_key(combo)
        pv = np.mean([probas_val[k] for k in combo], axis=0)
        pt = np.mean([probas_test[k] for k in combo], axis=0)
        pred_v, pred_t = pv.argmax(1), pt.argmax(1)
        mv = quick_metrics(y_val, pred_v, pv, num_classes)
        mt = quick_metrics(y_test, pred_t, pt, num_classes)
        rows.append(
            {
                "backbone": backbone_key,
                "seed": seed,
                "combo": ck,
                "n_classifiers": len(combo),
                "split": "val",
                **mv,
            }
        )
        rows.append(
            {
                "backbone": backbone_key,
                "seed": seed,
                "combo": ck,
                "n_classifiers": len(combo),
                "split": "test",
                **mt,
            }
        )
        all_probas_val[ck] = pv
        all_probas_test[ck] = pt
        all_preds_val[ck] = pred_v
        all_preds_test[ck] = pred_t

    if cfg is not None:
        prob_dir = os.path.join(cfg["output_dir"], "ablation_predictions")
        os.makedirs(prob_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(prob_dir, f"{backbone_key}_seed{seed}_all_combos.npz"),
            y_val=y_val,
            y_test=y_test,
            **{f"val_proba__{k}": v for k, v in all_probas_val.items()},
            **{f"test_proba__{k}": v for k, v in all_probas_test.items()},
            **{f"val_pred__{k}": v for k, v in all_preds_val.items()},
            **{f"test_pred__{k}": v for k, v in all_preds_test.items()},
        )

    return rows


def verify_voting_equivalence(
    cfg, seed, Xtr_scaled, ytr, Xte_scaled, clfs, manual_test_proba, tol=1e-8, tag="run"
):
    from sklearn.ensemble import VotingClassifier

    estimators = [(name, build_individual_classifier(name, cfg, seed)) for name in ABLATION_KEYS]
    vc = VotingClassifier(estimators=estimators, voting="soft")
    vc.fit(Xtr_scaled, ytr)
    vc_proba = vc.predict_proba(Xte_scaled)
    max_abs_diff = float(np.max(np.abs(vc_proba - manual_test_proba)))
    identical_predictions = bool(np.array_equal(vc_proba.argmax(1), manual_test_proba.argmax(1)))
    result = {
        "max_abs_probability_diff": max_abs_diff,
        "within_tolerance": bool(max_abs_diff < tol),
        "identical_hard_predictions": identical_predictions,
    }
    print(
        f"[verify] {tag}: manual-average vs. VotingClassifier(voting='soft'): "
        f"max|delta_proba|={max_abs_diff:.2e}, identical predictions={identical_predictions}"
    )
    verify_dir = os.path.join(cfg["output_dir"], "voting_equivalence_checks")
    os.makedirs(verify_dir, exist_ok=True)
    with open(os.path.join(verify_dir, f"{tag}_voting_equivalence.json"), "w") as f:
        json.dump(result, f, indent=2)
    del vc
    gc.collect()
    return result
