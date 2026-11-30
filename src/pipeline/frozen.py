"""Frozen-backbone arm: extract embeddings once, train DNN head, fit ML ensemble."""

from __future__ import annotations

import gc
import json
import os
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from src.data.dataset import EmbeddingDataset
from src.efficiency.profiling import clear_cuda, profile_efficiency, write_efficiency_matrix
from src.embeddings.backbone import check_tokenizer_coverage, extract_embeddings, load_backbone
from src.ensemble.classifiers import (
    ALL_COMBOS,
    FULL_COMBO,
    combo_key,
    evaluate_all_combos,
    fit_individual_classifiers,
    get_probas,
    verify_voting_equivalence,
)
from src.evaluation.evaluate import evaluate_predictions, run_tfidf_baseline, save_predictions_and_cm
from src.evaluation.metrics import (
    FULL_METRIC_NAMES,
    bootstrap_ci,
    build_backbone_comparison_table,
    cohens_h,
    mcnemar_test,
    mean_std,
    quick_metrics,
)
from src.models.hybrid_dnn import HybridAttentionDNN
from src.models.linear_head import FrozenLinearMeanHead
from src.training.frozen_trainer import extract_dnn_outputs, train_dnn
from src.training.linear_trainer import extract_linear_outputs, train_frozen_linear
from src.utils.device import current_device
from src.utils.seed import set_seed
from src.utils.wandb_utils import log_wandb_table


def _build_seed_row(
    key,
    display_name,
    backbone_name,
    seed,
    n_params,
    embed_dim,
    best_val_f1,
    dnn_metrics,
    full_row_test,
    p_mcnemar,
    b,
    c,
    boot_mean,
    boot_lo,
    boot_hi,
    h_effect,
    fit_times,
):
    row = {
        "backbone": key,
        "display_name": display_name,
        "hf_name": backbone_name,
        "seed": seed,
        "trainable_head_params": n_params,
        "embed_dim": embed_dim,
        "best_val_f1_macro": best_val_f1,
        "mcnemar_p_dnn_vs_ensemble": p_mcnemar,
        "mcnemar_b": b,
        "mcnemar_c": c,
        "bootstrap_f1w_mean": boot_mean,
        "bootstrap_f1w_lo": boot_lo,
        "bootstrap_f1w_hi": boot_hi,
        "cohens_h_ensemble_vs_dnn": h_effect,
        "ensemble_fit_time_sec_total": float(sum(fit_times.values())),
    }
    for m in FULL_METRIC_NAMES:
        row[f"dnn_only_test_{m}"] = dnn_metrics.get(f"{key}_seed{seed}_dnn_only_test_{m}")
        row[f"ensemble_test_{m}"] = full_row_test.get(m)
    return row


def run_one_frozen_seed(
    backbone_cfg: Dict[str, Any],
    seed: int,
    df: pd.DataFrame,
    tok_emb_all,
    mask_all,
    sent_emb_all,
    class_names: List[str],
    num_classes: int,
    cfg: Dict[str, Any],
    run=None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """
    Returns seed_row, ablation_rows, artifacts, efficiency_records.
    efficiency_records follow the compute-efficiency matrix schema.
    """
    set_seed(seed)
    device = current_device()
    key = backbone_cfg["key"]
    display_name = backbone_cfg["display_name"]
    log_prefix = f"{key}_seed{seed}_"

    train_df, temp_df = train_test_split(
        df, test_size=(1 - cfg["train_frac"]), stratify=df["y"], random_state=seed
    )
    rel_val = cfg["val_frac"] / (cfg["val_frac"] + cfg["test_frac"])
    val_df, test_df = train_test_split(
        temp_df, test_size=(1 - rel_val), stratify=temp_df["y"], random_state=seed
    )

    tr_idx = train_df.index.values
    va_idx = val_df.index.values
    te_idx = test_df.index.values
    y_train = train_df["y"].values
    y_val = val_df["y"].values
    y_test = test_df["y"].values

    train_loader = DataLoader(
        EmbeddingDataset(tok_emb_all, mask_all, sent_emb_all, y_train, tr_idx),
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    val_loader = DataLoader(
        EmbeddingDataset(tok_emb_all, mask_all, sent_emb_all, y_val, va_idx),
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        EmbeddingDataset(tok_emb_all, mask_all, sent_emb_all, y_test, te_idx),
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    embed_dim = tok_emb_all.shape[-1]
    class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32)

    # Mean-pooled linear baseline: same split and loss protocol, with no
    # attention/DNN layers. It is reported for every backbone.
    linear_train_loader = DataLoader(
        EmbeddingDataset(tok_emb_all, mask_all, sent_emb_all, y_train, tr_idx),
        batch_size=cfg["batch_size"], shuffle=True, num_workers=0, pin_memory=False,
    )
    linear_val_loader = DataLoader(
        EmbeddingDataset(tok_emb_all, mask_all, sent_emb_all, y_val, va_idx),
        batch_size=cfg["batch_size"], shuffle=False, num_workers=0, pin_memory=False,
    )
    linear_test_loader = DataLoader(
        EmbeddingDataset(tok_emb_all, mask_all, sent_emb_all, y_test, te_idx),
        batch_size=cfg["batch_size"], shuffle=False, num_workers=0, pin_memory=False,
    )
    linear_model = FrozenLinearMeanHead(embed_dim, num_classes=num_classes).to(device)
    linear_model, linear_best_val_f1 = train_frozen_linear(
        linear_model, linear_train_loader, linear_val_loader, cfg, class_weights_t
    )
    _, linear_test_proba, linear_y_test = extract_linear_outputs(linear_model, linear_test_loader)
    linear_test_preds = linear_test_proba.argmax(1)
    linear_test_metrics = quick_metrics(y_test, linear_test_preds, linear_test_proba, num_classes)

    model = HybridAttentionDNN(
        embed_dim=embed_dim,
        num_classes=num_classes,
        dnn_hidden=cfg["dnn_hidden"],
        num_heads=cfg["attn_heads"],
        attn_layers=cfg["attn_layers"],
        dropout=cfg["dropout"],
        attn_dropout=cfg["attn_dropout"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Strict training-time tracking (minutes), as in the efficiency benchmark
    t0_train = time.time()
    model, best_val_f1, epochs_run = train_dnn(
        model, train_loader, val_loader, cfg, class_weights_t, run=run, log_prefix=log_prefix
    )
    train_time_minutes = (time.time() - t0_train) / 60.0
    print(
        f"[efficiency] {display_name} seed={seed}: DNN training took "
        f"{train_time_minutes:.2f} min over {epochs_run} epochs"
    )

    feats_train, probs_train, y_train_a = extract_dnn_outputs(model, train_loader)
    feats_val, probs_val, y_val_a = extract_dnn_outputs(model, val_loader)
    feats_test, probs_test, y_test_a = extract_dnn_outputs(model, test_loader)

    dnn_only_test_preds = probs_test.argmax(1)
    dnn_metrics = evaluate_predictions(
        y_test_a,
        dnn_only_test_preds,
        probs_test,
        class_names,
        "dnn_only_test",
        run=run,
        log_prefix=f"{key}_seed{seed}_",
        cfg=cfg,
        save_arrays=True,
        array_prefix=f"{key}_seed{seed}_dnn_only_test",
    )

    scaler = StandardScaler().fit(feats_train)
    Xtr_s = scaler.transform(feats_train)
    Xva_s = scaler.transform(feats_val)
    Xte_s = scaler.transform(feats_test)
    clfs, fit_times = fit_individual_classifiers(cfg, seed, Xtr_s, y_train_a)

    probas_val = get_probas(clfs, Xva_s)
    probas_test = get_probas(clfs, Xte_s)
    ablation_backbones = set(cfg.get("ensemble_ablation_backbones", ["labse", "dunbaa_bert_32k"]))
    combos_to_run = (
        ALL_COMBOS
        if cfg.get("run_ensemble_ablation", True) and key in ablation_backbones
        else [FULL_COMBO]
    )
    ablation_rows = evaluate_all_combos(
        probas_val,
        probas_test,
        y_val_a,
        y_test_a,
        num_classes,
        key,
        seed,
        cfg=cfg,
        combos_to_run=combos_to_run,
    )

    full_row_test = next(
        r for r in ablation_rows if r["combo"] == combo_key(FULL_COMBO) and r["split"] == "test"
    )
    full_proba_test = np.mean([probas_test[k] for k in FULL_COMBO], axis=0)
    full_preds_test = full_proba_test.argmax(1)

    save_predictions_and_cm(
        y_test_a,
        full_preds_test,
        full_proba_test,
        class_names,
        f"{key}_seed{seed}_full_ensemble_test",
        cfg,
    )

    if cfg.get("verify_voting_every_seed", True):
        verify_res = verify_voting_equivalence(
            cfg, seed, Xtr_s, y_train_a, Xte_s, clfs, full_proba_test, tag=f"{key}_seed{seed}"
        )
        if run is not None:
            run.log(
                {
                    f"{log_prefix}voting_equivalence_max_abs_diff": verify_res[
                        "max_abs_probability_diff"
                    ]
                }
            )

    # ---- McNemar + bootstrap (DNN-only vs full ensemble) ----
    _, p_mcnemar, b, c = mcnemar_test(y_test_a, dnn_only_test_preds, full_preds_test)
    boot_mean, boot_lo, boot_hi = bootstrap_ci(
        y_test_a,
        full_preds_test,
        lambda yt, yp: f1_score(yt, yp, average="weighted", zero_division=0),
        n_boot=cfg.get("n_bootstrap", 1000),
        seed=seed,
    )
    h_effect = cohens_h(
        full_row_test["accuracy"],
        dnn_metrics[f"{key}_seed{seed}_dnn_only_test_accuracy"],
    )
    print(
        f"[stats] {display_name} seed={seed}: McNemar p={p_mcnemar:.4f} (b={b},c={c}) | "
        f"bootstrap F1w=[{boot_lo:.4f},{boot_hi:.4f}] | Cohen's h={h_effect:.4f}"
    )

    seed_row = _build_seed_row(
        key,
        display_name,
        backbone_cfg["name"],
        seed,
        n_params,
        embed_dim,
        best_val_f1,
        dnn_metrics,
        full_row_test,
        p_mcnemar,
        b,
        c,
        boot_mean,
        boot_lo,
        boot_hi,
        h_effect,
        fit_times,
    )
    seed_row["training_time_minutes"] = round(train_time_minutes, 2)
    seed_row["dnn_train_epochs_run"] = epochs_run
    seed_row["linear_only_best_val_f1_macro"] = linear_best_val_f1
    for metric_name, metric_value in linear_test_metrics.items():
        seed_row[f"linear_only_test_{metric_name}"] = metric_value

    ckpt_path = os.path.join(cfg["output_dir"], "checkpoints", f"{key}_seed{seed}_dnn_head.pt")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    seed_row["dnn_head_checkpoint_mb"] = os.path.getsize(ckpt_path) / 1e6

    # ---- Dummy-batch latency / throughput (efficiency benchmark style) ----
    efficiency_records: List[Dict[str, Any]] = []
    if cfg.get("profile_efficiency", True):
        eff_metrics = profile_efficiency(
            model, cfg, mode="frozen", embed_dim=embed_dim, max_len=cfg.get("max_len", 65)
        )
        for em in eff_metrics:
            efficiency_records.append(
                {
                    "backbone": key.upper(),
                    "mode": "frozen",
                    "classifier": "ensemble",
                    "seed": seed,
                    "training_time_minutes": round(train_time_minutes, 2),
                    "batch_size": em["batch_size"],
                    "latency_ms": em["latency_ms"],
                    "throughput_instances_sec": em["throughput_instances_sec"],
                    "accuracy": round(full_row_test["accuracy"], 4),
                    "f1_weighted": round(full_row_test["f1_weighted"], 4),
                    "mcc": round(full_row_test["mcc"], 4),
                }
            )

    artifacts = {
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "scaler": scaler,
        "clfs": clfs,
        "feats_test": feats_test,
        "y_test": y_test_a,
        "test_df": test_df,
        "embed_dim": embed_dim,
        "training_time_minutes": train_time_minutes,
    }

    del model, linear_model, feats_train, feats_val, probs_train, probs_val
    del train_loader, val_loader, test_loader
    del linear_train_loader, linear_val_loader, linear_test_loader
    clear_cuda()

    return seed_row, ablation_rows, artifacts, efficiency_records


def run_frozen_arm(
    df: pd.DataFrame,
    class_names: List[str],
    le: LabelEncoder,
    backbones: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    run=None,
) -> Dict[str, Any]:
    """Full frozen multi-backbone multi-seed experiment."""
    device = current_device()
    num_classes = len(class_names)
    os.makedirs(cfg["output_dir"], exist_ok=True)

    active_seeds = list(cfg["seeds"]) if cfg.get("run_multiseed", True) else [cfg["seeds"][0]]
    cfg = dict(cfg)
    cfg["seeds"] = active_seeds
    print(f"[frozen] active seeds: {active_seeds}")
    print(f"[frozen] backbones: {[b['key'] for b in backbones]}")

    # TF-IDF baseline once on seed[0] split
    base_seed = active_seeds[0]
    train_df_base, temp_df_base = train_test_split(
        df, test_size=(1 - cfg["train_frac"]), stratify=df["y"], random_state=base_seed
    )
    rel_val = cfg["val_frac"] / (cfg["val_frac"] + cfg["test_frac"])
    _, test_df_base = train_test_split(
        temp_df_base, test_size=(1 - rel_val), stratify=temp_df_base["y"], random_state=base_seed
    )
    base_metrics = run_tfidf_baseline(
        train_df_base["clean_text"].tolist(),
        train_df_base["y"].values,
        test_df_base["clean_text"].tolist(),
        test_df_base["y"].values,
        class_names,
        run=run,
        cfg=cfg,
    )

    all_seed_rows = []
    all_ablation_rows = []
    all_efficiency_records: List[Dict[str, Any]] = []
    statistical_records = []
    winning_artifacts_by_backbone = {}

    for backbone_cfg in backbones:
        key = backbone_cfg["key"]
        display_name = backbone_cfg["display_name"]
        print(f"\n{'=' * 80}\n[backbone] === {display_name} ({backbone_cfg['name']}) ===\n{'=' * 80}")

        tokenizer, backbone, hidden_size = load_backbone(
            backbone_cfg["name"],
            trainable=False,
            trust_remote_code=cfg.get("trust_remote_code", True),
        )
        embed_dim = hidden_size or backbone_cfg["embed_dim"]

        rng = np.random.RandomState(active_seeds[0])
        sample_idx = rng.choice(
            len(df), size=min(cfg.get("coverage_sample_size", 500), len(df)), replace=False
        )
        check_tokenizer_coverage(df["clean_text"].values[sample_idx], tokenizer, display_name)

        tok_emb_all, mask_all, sent_emb_all = extract_embeddings(
            df["clean_text"].tolist(),
            tokenizer,
            backbone,
            cfg["max_len"],
            cfg["embed_batch_size"],
            f"{key}-full-embed",
        )

        del backbone
        clear_cuda()

        best_seed_f1 = -1.0
        best_seed_artifacts = None
        best_seed_val = None

        for seed in active_seeds:
            print(f"\n----- {display_name} | seed={seed} -----")
            seed_row, ablation_rows, artifacts, eff_recs = run_one_frozen_seed(
                backbone_cfg,
                seed,
                df,
                tok_emb_all,
                mask_all,
                sent_emb_all,
                class_names,
                num_classes,
                cfg,
                run=run,
            )
            all_seed_rows.append(seed_row)
            all_ablation_rows.extend(ablation_rows)
            all_efficiency_records.extend(eff_recs)
            statistical_records.append(
                {
                    "backbone": key,
                    "seed": seed,
                    "mcnemar_p_value": seed_row["mcnemar_p_dnn_vs_ensemble"],
                    "mcnemar_b": seed_row["mcnemar_b"],
                    "mcnemar_c": seed_row["mcnemar_c"],
                    "bootstrap_f1_mean": seed_row["bootstrap_f1w_mean"],
                    "bootstrap_f1_lo_95": seed_row["bootstrap_f1w_lo"],
                    "bootstrap_f1_hi_95": seed_row["bootstrap_f1w_hi"],
                    "cohens_h_effect_size": seed_row["cohens_h_ensemble_vs_dnn"],
                }
            )

            if seed_row["ensemble_test_f1_weighted"] > best_seed_f1:
                best_seed_f1 = seed_row["ensemble_test_f1_weighted"]
                best_seed_artifacts = artifacts
                best_seed_val = seed

        winning_artifacts_by_backbone[key] = {
            "seed": best_seed_val,
            "f1_weighted": best_seed_f1,
            "embed_dim": embed_dim,
            "tokenizer_name": backbone_cfg["name"],
            **best_seed_artifacts,
        }

        del tok_emb_all, mask_all, sent_emb_all, tokenizer
        clear_cuda()

    # ---- aggregation ----
    seed_df = pd.DataFrame(all_seed_rows)
    seed_df.to_csv(os.path.join(cfg["output_dir"], "per_seed_results.csv"), index=False)
    linear_cols = [
        c for c in ["backbone", "display_name", "seed", "embed_dim",
                    "linear_only_best_val_f1_macro", "linear_only_test_accuracy",
                    "linear_only_test_f1_weighted", "linear_only_test_f1_macro",
                    "linear_only_test_mcc"] if c in seed_df.columns
    ]
    seed_df[linear_cols].to_csv(
        os.path.join(cfg["output_dir"], "linear_baseline_per_seed.csv"), index=False
    )
    log_wandb_table(run, "per_seed_results", seed_df)

    ablation_df = pd.DataFrame(all_ablation_rows)
    ablation_df.to_csv(os.path.join(cfg["output_dir"], "ensemble_ablation_per_seed.csv"), index=False)
    log_wandb_table(run, "ensemble_ablation_per_seed", ablation_df)

    stats_df = pd.DataFrame(statistical_records)
    stats_df.to_csv(os.path.join(cfg["output_dir"], "statistical_validation_matrix.csv"), index=False)
    log_wandb_table(run, "statistical_validation_matrix", stats_df)

    comparison_df = build_backbone_comparison_table(seed_df)
    baseline_row = {
        "Backbone": "TF-IDF + Logistic Regression (naive baseline)",
        "HF Model": None,
        "backbone_key": "tfidf_baseline",
        "N seeds": 1,
    }
    for col in comparison_df.columns:
        if col not in baseline_row:
            baseline_row[col] = None
    for m in FULL_METRIC_NAMES:
        baseline_row[f"ensemble_test_{m}_mean"] = base_metrics.get(f"baseline_tfidf_lr_test_{m}")
    comparison_df = pd.concat([pd.DataFrame([baseline_row]), comparison_df], ignore_index=True)
    comparison_df.to_csv(
        os.path.join(cfg["output_dir"], "backbone_comparison_mean_std.csv"), index=False
    )
    print("\n" + "=" * 100)
    print("BACKBONE COMPARISON -- FROZEN ARM (mean +/- std over seeds, full 4-way ensemble)")
    print("=" * 100)
    print_cols = [
        "Backbone",
        "N seeds",
        "ensemble_test_accuracy_mean",
        "ensemble_test_f1_weighted_mean",
        "ensemble_test_f1_macro_mean",
        "ensemble_test_mcc_mean",
        "ensemble_test_cohen_kappa_mean",
        "ensemble_test_auc_macro_mean",
    ]
    print(comparison_df[[c for c in print_cols if c in comparison_df.columns]].to_string(index=False))
    log_wandb_table(run, "backbone_comparison_mean_std", comparison_df)

    ablation_summary_rows = []
    for (bk, combo, split), grp in ablation_df.groupby(["backbone", "combo", "split"]):
        row = {
            "backbone": bk,
            "combo": combo,
            "n_classifiers": grp["n_classifiers"].iloc[0],
            "split": split,
            "n_seeds": len(grp),
        }
        for m in FULL_METRIC_NAMES:
            vals = grp[m].dropna().values if m in grp.columns else []
            if len(vals) == 0:
                row[f"{m}_mean"], row[f"{m}_std"] = None, None
                continue
            mean, sd = mean_std(vals)
            row[f"{m}_mean"] = mean
            row[f"{m}_std"] = sd
        ablation_summary_rows.append(row)
    ablation_summary_df = pd.DataFrame(ablation_summary_rows)
    ablation_summary_df.to_csv(
        os.path.join(cfg["output_dir"], "ensemble_ablation_summary.csv"), index=False
    )
    log_wandb_table(run, "ensemble_ablation_summary", ablation_summary_df)

    # Save winner checkpoints
    frozen_only = comparison_df[comparison_df["backbone_key"] != "tfidf_baseline"]
    if len(frozen_only):
        overall_best = frozen_only.sort_values(
            "ensemble_test_f1_weighted_mean", ascending=False
        ).iloc[0]
        winner_key = overall_best["backbone_key"]
        winner_display = overall_best["Backbone"]
        win = winning_artifacts_by_backbone[winner_key]
        print(
            f"\n[select] overall winning FROZEN backbone: {winner_display} "
            f"(seed={win['seed']}, F1w={win['f1_weighted']:.4f})"
        )

        model = HybridAttentionDNN(
            embed_dim=win["embed_dim"],
            num_classes=num_classes,
            dnn_hidden=cfg["dnn_hidden"],
            num_heads=cfg["attn_heads"],
            attn_layers=cfg["attn_layers"],
            dropout=cfg["dropout"],
            attn_dropout=cfg["attn_dropout"],
        ).to(device)
        model.load_state_dict(win["model_state"])
        torch.save(
            model.state_dict(),
            os.path.join(cfg["output_dir"], f"hybrid_attention_dnn_{winner_key}_WINNER.pt"),
        )
        joblib.dump(
            win["scaler"],
            os.path.join(cfg["output_dir"], f"feature_scaler_{winner_key}_WINNER.joblib"),
        )
        for cname, clf in win["clfs"].items():
            joblib.dump(
                clf,
                os.path.join(cfg["output_dir"], f"classifier_{winner_key}_{cname}_WINNER.joblib"),
            )
        joblib.dump(le, os.path.join(cfg["output_dir"], "label_encoder.joblib"))
        del model
        clear_cuda()

    eff_df = write_efficiency_matrix(
        all_efficiency_records,
        cfg["output_dir"],
        filename="compute_efficiency_matrix.csv",
    )
    if run is not None and len(eff_df):
        log_wandb_table(run, "hardware_efficiency_matrix", eff_df)

    with open(os.path.join(cfg["output_dir"], "run_summary.json"), "w") as f:
        json.dump(
            {
                "arm": "frozen",
                "class_names": class_names,
                "n_total": len(df),
                "seeds": active_seeds,
                "backbones": [b["key"] for b in backbones],
                "baseline_tfidf": base_metrics,
            },
            f,
            indent=2,
            default=str,
        )

    print(f"\n[frozen] done. outputs -> {cfg['output_dir']}")
    return {
        "seed_df": seed_df,
        "ablation_df": ablation_df,
        "comparison_df": comparison_df,
        "stats_df": stats_df,
        "efficiency_df": eff_df,
    }
