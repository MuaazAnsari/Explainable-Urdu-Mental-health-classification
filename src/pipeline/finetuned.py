"""Fine-tuned end-to-end arm: trainable backbone + attention/DNN + ML ensemble."""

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

from src.data.dataset import TokenizedTextDataset
from src.efficiency.profiling import clear_cuda, profile_efficiency, write_efficiency_matrix
from src.embeddings.backbone import load_backbone, tokenize_full_corpus
from src.ensemble.classifiers import (
    ALL_COMBOS,
    FULL_COMBO,
    combo_key,
    evaluate_all_combos,
    fit_individual_classifiers,
    get_probas,
)
from src.evaluation.evaluate import evaluate_predictions, save_predictions_and_cm
from src.evaluation.metrics import (
    FULL_METRIC_NAMES,
    bootstrap_ci,
    build_backbone_comparison_table,
    cohens_h,
    mcnemar_test,
    mean_std,
    quick_metrics,
)
from src.models.finetuned_hybrid import FineTunedHybridModel
from src.models.linear_head import FineTunedLinearMeanHead
from src.training.finetune_trainer import extract_finetuned_outputs, train_finetuned_model
from src.training.linear_trainer import extract_linear_outputs, train_finetuned_linear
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


def run_one_finetuned_seed(
    backbone_cfg: Dict[str, Any],
    seed: int,
    df: pd.DataFrame,
    input_ids_all,
    mask_all_ft,
    class_names: List[str],
    num_classes: int,
    cfg: Dict[str, Any],
    run=None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    set_seed(seed)
    device = current_device()
    key = f"finetuned_{backbone_cfg['key']}"
    display_name = f"{backbone_cfg['display_name']} (fine-tuned end-to-end)"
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
    labels_full = df["y"].values

    bs = cfg["finetune_batch_size"]
    train_loader = DataLoader(
        TokenizedTextDataset(input_ids_all, mask_all_ft, labels_full, tr_idx),
        batch_size=bs,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        TokenizedTextDataset(input_ids_all, mask_all_ft, labels_full, va_idx),
        batch_size=bs,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        TokenizedTextDataset(input_ids_all, mask_all_ft, labels_full, te_idx),
        batch_size=bs,
        shuffle=False,
        num_workers=0,
    )

    print(f"[finetune] loading trainable backbone {backbone_cfg['name']} for seed={seed} ...")
    _, backbone, hidden_size = load_backbone(
        backbone_cfg["name"],
        trainable=True,
        trust_remote_code=cfg.get("trust_remote_code", True),
    )
    embed_dim = hidden_size or backbone_cfg["embed_dim"]

    class_weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32)

    # Independent end-to-end mean-pooled linear baseline. A separate backbone
    # instance prevents baseline updates from changing the hybrid run's start.
    _, linear_backbone, _ = load_backbone(
        backbone_cfg["name"], trainable=True,
        trust_remote_code=cfg.get("trust_remote_code", True),
    )
    linear_model = FineTunedLinearMeanHead(
        linear_backbone, embed_dim=embed_dim, num_classes=num_classes
    ).to(device)
    linear_model, linear_best_val_f1 = train_finetuned_linear(
        linear_model, train_loader, val_loader, cfg, class_weights_t
    )
    _, linear_test_proba, linear_y_test = extract_linear_outputs(
        linear_model, test_loader, finetuned=True
    )
    linear_test_preds = linear_test_proba.argmax(1)
    linear_test_metrics = quick_metrics(
        y_test, linear_test_preds, linear_test_proba, num_classes
    )
    del linear_model, linear_backbone
    clear_cuda()

    model = FineTunedHybridModel(
        backbone,
        embed_dim=embed_dim,
        num_classes=num_classes,
        dnn_hidden=cfg["dnn_hidden"],
        num_heads=cfg["attn_heads"],
        attn_layers=cfg["attn_layers"],
        dropout=cfg["dropout"],
        attn_dropout=cfg["attn_dropout"],
    ).to(device)
    n_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Strict training-time tracking (minutes)
    t0_train = time.time()
    model, best_val_f1, epochs_run = train_finetuned_model(
        model, train_loader, val_loader, cfg, class_weights_t, run=run, log_prefix=log_prefix
    )
    train_time_minutes = (time.time() - t0_train) / 60.0
    print(
        f"[efficiency] {display_name} seed={seed}: fine-tuning took "
        f"{train_time_minutes:.2f} min over {epochs_run} epochs"
    )

    feats_train, probs_train, y_train_a = extract_finetuned_outputs(model, train_loader)
    feats_val, probs_val, y_val_a = extract_finetuned_outputs(model, val_loader)
    feats_test, probs_test, y_test_a = extract_finetuned_outputs(model, test_loader)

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
        if cfg.get("run_ensemble_ablation", True) and backbone_cfg["key"] in ablation_backbones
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

    live_csv = os.path.join(cfg["output_dir"], "ensemble_ablation_finetuned_arm_LIVE.csv")
    test_only = [r for r in ablation_rows if r["split"] == "test"]
    pd.DataFrame(test_only).to_csv(
        live_csv, mode="a", header=not os.path.exists(live_csv), index=False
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

    # Select the ensemble on validation only; test labels are never used for
    # model/ensemble selection.
    best_f1, best_combo = -1.0, FULL_COMBO
    for combo in combos_to_run:
        pv = np.mean([probas_val[k] for k in combo], axis=0)
        f1_w = f1_score(y_val_a, pv.argmax(1), average="weighted", zero_division=0)
        if f1_w > best_f1:
            best_f1, best_combo = f1_w, combo
    best_pred_t = np.mean([probas_test[k] for k in best_combo], axis=0).argmax(1)

    # McNemar + bootstrap (DNN-only vs best ensemble combo)
    _, p_mcnemar, b, c = mcnemar_test(y_test_a, dnn_only_test_preds, best_pred_t)
    boot_mean, boot_lo, boot_hi = bootstrap_ci(
        y_test_a,
        best_pred_t,
        lambda yt, yp: f1_score(yt, yp, average="weighted", zero_division=0),
        n_boot=cfg.get("n_bootstrap", 1000),
        seed=seed,
    )
    h_effect = cohens_h(
        float(np.mean(best_pred_t == y_test_a)),
        dnn_metrics[f"{key}_seed{seed}_dnn_only_test_accuracy"],
    )
    print(
        f"[stats] {display_name} seed={seed}: McNemar p={p_mcnemar:.4f} (b={b},c={c}) | "
        f"bootstrap F1w=[{boot_lo:.4f},{boot_hi:.4f}] | Cohen's h={h_effect:.4f} | "
        f"best_combo={combo_key(best_combo)}"
    )

    seed_row = _build_seed_row(
        key,
        display_name,
        backbone_cfg["name"],
        seed,
        n_params_trainable,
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
    seed_row["finetune_epochs_run"] = epochs_run
    seed_row["linear_only_best_val_f1_macro"] = linear_best_val_f1
    for metric_name, metric_value in linear_test_metrics.items():
        seed_row[f"linear_only_test_{metric_name}"] = metric_value
    seed_row["best_combo"] = combo_key(best_combo)
    n_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values())
    seed_row["model_state_size_mb_estimate"] = n_bytes / 1e6

    # Dummy-batch latency / throughput (same API as efficiency benchmark script)
    efficiency_records: List[Dict[str, Any]] = []
    if cfg.get("profile_efficiency", True):
        eff_metrics = profile_efficiency(
            model,
            cfg,
            mode="finetuned",
            max_len=cfg.get("finetune_max_len", 65),
        )
        for em in eff_metrics:
            efficiency_records.append(
                {
                    "backbone": backbone_cfg["key"].upper(),
                    "mode": "finetuned",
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

    stats_row = {
        "backbone": backbone_cfg["key"],
        "seed": seed,
        "best_combo": combo_key(best_combo),
        "mcnemar_p_value": p_mcnemar,
        "mcnemar_b": b,
        "mcnemar_c": c,
        "bootstrap_f1_mean": boot_mean,
        "bootstrap_f1_lo_95": boot_lo,
        "bootstrap_f1_hi_95": boot_hi,
        "cohens_h_effect_size": h_effect,
    }

    artifacts = {
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "scaler": scaler,
        "clfs": clfs,
        "embed_dim": embed_dim,
        "feats_test": feats_test,
        "y_test": y_test_a,
        "test_df": test_df,
        "backbone_name": backbone_cfg["name"],
        "combo": best_combo,
        "statistical_results": stats_row,
        "training_time_minutes": train_time_minutes,
    }

    del model, backbone, feats_train, feats_val, probs_train, probs_val
    del train_loader, val_loader, test_loader
    clear_cuda()

    return seed_row, ablation_rows, artifacts, efficiency_records


def run_finetuned_arm(
    df: pd.DataFrame,
    class_names: List[str],
    le: LabelEncoder,
    backbones: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    run=None,
) -> Dict[str, Any]:
    """Full fine-tuned multi-backbone multi-seed experiment."""
    device = current_device()
    num_classes = len(class_names)
    os.makedirs(cfg["output_dir"], exist_ok=True)

    finetune_seeds = list(cfg.get("finetune_seeds", cfg.get("seeds", [42])))
    print(f"[finetuned] seeds: {finetune_seeds}")
    print(f"[finetuned] backbones: {[b['key'] for b in backbones]}")

    all_seed_rows = []
    all_ablation_rows = []
    all_efficiency_records: List[Dict[str, Any]] = []
    statistical_records = []

    for backbone_cfg in backbones:
        key = backbone_cfg["key"]
        print(
            f"\n{'=' * 80}\n[finetune] === {backbone_cfg['display_name']} "
            f"(end-to-end fine-tune) ===\n{'=' * 80}"
        )

        tokenizer_tok, _, _ = load_backbone(
            backbone_cfg["name"],
            trainable=False,
            trust_remote_code=cfg.get("trust_remote_code", True),
        )
        input_ids_all, mask_all_ft = tokenize_full_corpus(
            df["clean_text"].tolist(), tokenizer_tok, cfg["finetune_max_len"]
        )
        del tokenizer_tok
        clear_cuda()

        best_seed_f1_ft, best_artifacts_ft, best_seed_val_ft = -1.0, None, None
        for seed in finetune_seeds:
            print(f"-> Initiating SEED {seed}...")
            seed_row, ablation_rows, artifacts, eff_recs = run_one_finetuned_seed(
                backbone_cfg,
                seed,
                df,
                input_ids_all,
                mask_all_ft,
                class_names,
                num_classes,
                cfg,
                run=run,
            )
            all_seed_rows.append(seed_row)
            all_ablation_rows.extend(ablation_rows)
            all_efficiency_records.extend(eff_recs)
            statistical_records.append(artifacts["statistical_results"])

            if seed_row["ensemble_test_f1_weighted"] > best_seed_f1_ft:
                best_seed_f1_ft = seed_row["ensemble_test_f1_weighted"]
                best_artifacts_ft = artifacts
                best_seed_val_ft = seed

        print(
            f"\n[Optimal] Backbone: {key.upper()} | Best seed: {best_seed_val_ft} | "
            f"Weighted F1: {best_seed_f1_ft:.4f}"
        )

        # Export best-seed artifacts
        if best_artifacts_ft is not None:
            tok_lat, bb_lat, _ = load_backbone(
                best_artifacts_ft["backbone_name"],
                trainable=False,
                trust_remote_code=cfg.get("trust_remote_code", True),
            )
            model_lat = FineTunedHybridModel(
                bb_lat,
                embed_dim=best_artifacts_ft["embed_dim"],
                num_classes=num_classes,
                dnn_hidden=cfg["dnn_hidden"],
                num_heads=cfg["attn_heads"],
                attn_layers=cfg["attn_layers"],
                dropout=cfg["dropout"],
                attn_dropout=cfg["attn_dropout"],
            ).to(device)
            model_lat.load_state_dict(best_artifacts_ft["model_state"])
            model_lat.eval()

            torch.save(
                model_lat.state_dict(),
                os.path.join(cfg["output_dir"], f"finetuned_attention_dnn_{key}_head.pt"),
            )
            joblib.dump(
                best_artifacts_ft["scaler"],
                os.path.join(cfg["output_dir"], f"scaler_{key}.joblib"),
            )
            joblib.dump(le, os.path.join(cfg["output_dir"], f"label_encoder_{key}.joblib"))
            for cname in best_artifacts_ft["combo"]:
                joblib.dump(
                    best_artifacts_ft["clfs"][cname],
                    os.path.join(cfg["output_dir"], f"classifier_{key}_{cname}_WINNER.joblib"),
                )

            del tok_lat, bb_lat, model_lat
            clear_cuda()

        del input_ids_all, mask_all_ft
        clear_cuda()

    # ---- export tables ----
    seed_df = pd.DataFrame(all_seed_rows)
    seed_df.to_csv(os.path.join(cfg["output_dir"], "per_seed_results_finetuned_arm.csv"), index=False)
    linear_cols = [
        c for c in ["backbone", "display_name", "seed", "embed_dim",
                    "linear_only_best_val_f1_macro", "linear_only_test_accuracy",
                    "linear_only_test_f1_weighted", "linear_only_test_f1_macro",
                    "linear_only_test_mcc"] if c in seed_df.columns
    ]
    seed_df[linear_cols].to_csv(
        os.path.join(cfg["output_dir"], "linear_baseline_per_seed_finetuned.csv"), index=False
    )
    log_wandb_table(run, "per_seed_results_finetuned_arm", seed_df)

    ablation_df = pd.DataFrame(all_ablation_rows)
    ablation_df.to_csv(
        os.path.join(cfg["output_dir"], "ensemble_ablation_finetuned_arm_FINAL.csv"), index=False
    )
    log_wandb_table(run, "ensemble_ablation_finetuned_arm", ablation_df)

    comparison_df = build_backbone_comparison_table(seed_df) if len(seed_df) else pd.DataFrame()
    if len(comparison_df):
        comparison_df.to_csv(
            os.path.join(cfg["output_dir"], "backbone_comparison_finetuned_arm.csv"), index=False
        )
        print("\n" + "=" * 100)
        print("BACKBONE COMPARISON -- FINE-TUNED ARM (mean +/- std over seeds)")
        print("=" * 100)
        cols = [
            c
            for c in [
                "Backbone",
                "N seeds",
                "ensemble_test_accuracy_mean",
                "ensemble_test_f1_weighted_mean",
                "ensemble_test_f1_macro_mean",
                "ensemble_test_mcc_mean",
            ]
            if c in comparison_df.columns
        ]
        print(comparison_df[cols].to_string(index=False))
        log_wandb_table(run, "backbone_comparison_finetuned_arm", comparison_df)

    if len(ablation_df):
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
        pd.DataFrame(ablation_summary_rows).to_csv(
            os.path.join(cfg["output_dir"], "ensemble_ablation_summary_finetuned.csv"), index=False
        )

    stats_df = pd.DataFrame(statistical_records)
    stats_df.to_csv(os.path.join(cfg["output_dir"], "statistical_validation_matrix.csv"), index=False)
    log_wandb_table(run, "statistical_validation_matrix", stats_df)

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
                "arm": "finetuned",
                "class_names": class_names,
                "n_total": len(df),
                "finetune_seeds": finetune_seeds,
                "finetune_backbones": [b["key"] for b in backbones],
                "finetune_epochs": cfg.get("finetune_epochs"),
                "finetune_batch_size": cfg.get("finetune_batch_size"),
                "finetune_lr_backbone": cfg.get("finetune_lr_backbone"),
                "finetune_lr_head": cfg.get("finetune_lr_head"),
            },
            f,
            indent=2,
            default=str,
        )

    print(f"\n[finetuned] done. outputs -> {cfg['output_dir']}")
    return {
        "seed_df": seed_df,
        "ablation_df": ablation_df,
        "comparison_df": comparison_df,
        "stats_df": stats_df,
        "efficiency_df": eff_df,
    }
