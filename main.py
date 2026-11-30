#!/usr/bin/env python
"""
Urdu Mental Health Classification Pipeline
==========================================

Attention-fused dual-embedding hybrid DNN + explainable ML ensemble
for multi-class Urdu mental-health classification (anxiety / depression / normal).

Modes
-----
  frozen    : frozen transformer backbones + trainable attention/DNN head + ML ensemble
  finetuned : end-to-end fine-tuned backbone + same head + ML ensemble
  both      : run frozen then finetuned (separate output subdirs)

Examples
--------
  python main.py --mode frozen --data_path ./data/mental_health.csv
  python main.py --mode finetuned --config ./configs/finetuned_config.yaml
  python main.py --mode frozen --backbones labse,bge_m3 --seeds 42,43 --epochs 20
  python main.py --mode finetuned --finetune_backbones mpnet_multilingual --finetune_epochs 10
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure project root is on sys.path when launched as `python main.py`
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Urdu mental-health hybrid attention DNN + ML ensemble pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- high-level ----
    p.add_argument(
        "--mode",
        type=str,
        choices=["frozen", "finetuned", "both"],
        default="frozen",
        help="Which experimental arm(s) to run",
    )
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config. Defaults to configs/frozen_config.yaml or "
        "configs/finetuned_config.yaml depending on --mode",
    )
    p.add_argument(
        "--backbones_config",
        type=str,
        default="./configs/backbones.yaml",
        help="YAML listing candidate HuggingFace backbones",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Compute device",
    )

    # ---- data ----
    p.add_argument("--data_path", type=str, default=None, help="Path to CSV dataset")
    p.add_argument("--text_col", type=str, default=None, help="Text column name")
    p.add_argument("--label_col", type=str, default=None, help="Label column name")
    p.add_argument("--output_dir", type=str, default=None, help="Directory for metrics, CSVs, checkpoints")

    # ---- frozen arm ----
    p.add_argument(
        "--backbones",
        type=str,
        default=None,
        help="Comma-separated backbone keys for frozen arm (default: all in backbones.yaml)",
    )
    p.add_argument("--seeds", type=str, default=None, help="Comma-separated seeds for frozen arm")
    p.add_argument("--run_multiseed", type=str, default=None, choices=["true", "false"])
    p.add_argument("--run_ensemble_ablation", type=str, default=None, choices=["true", "false"])
    p.add_argument("--max_len", type=int, default=None)
    p.add_argument("--embed_batch_size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None, help="Frozen DNN head epochs")
    p.add_argument("--batch_size", type=int, default=None, help="Frozen DNN head batch size")
    p.add_argument("--lr", type=float, default=None, help="Frozen DNN head learning rate")
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--early_stop_patience", type=int, default=None)
    p.add_argument("--train_noise_std", type=float, default=None)

    # ---- shared architecture ----
    p.add_argument("--attn_heads", type=int, default=None)
    p.add_argument("--attn_layers", type=int, default=None)
    p.add_argument("--dnn_hidden", type=str, default=None, help="Comma-separated hidden dims, e.g. 384,128")
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--attn_dropout", type=float, default=None)
    p.add_argument("--focal_gamma", type=float, default=None)

    # ---- splits ----
    p.add_argument("--train_frac", type=float, default=None)
    p.add_argument("--val_frac", type=float, default=None)
    p.add_argument("--test_frac", type=float, default=None)

    # ---- finetuned arm ----
    p.add_argument(
        "--finetune_backbones",
        type=str,
        default=None,
        help="Comma-separated backbone keys to fine-tune end-to-end",
    )
    p.add_argument("--finetune_seeds", type=str, default=None)
    p.add_argument("--finetune_epochs", type=int, default=None)
    p.add_argument("--finetune_batch_size", type=int, default=None)
    p.add_argument("--finetune_lr_backbone", type=float, default=None)
    p.add_argument("--finetune_lr_head", type=float, default=None)
    p.add_argument("--finetune_weight_decay", type=float, default=None)
    p.add_argument("--finetune_early_stop_patience", type=int, default=None)
    p.add_argument("--finetune_max_len", type=int, default=None)
    p.add_argument("--use_amp", type=str, default=None, choices=["true", "false"])

    # ---- ensemble / stats / efficiency ----
    p.add_argument("--svc_max_iter", type=int, default=None)
    p.add_argument("--n_bootstrap", type=int, default=None, help="Bootstrap resamples for F1 CI")
    p.add_argument("--profile_efficiency", type=str, default=None, choices=["true", "false"])
    p.add_argument(
        "--latency_trials",
        type=int,
        default=None,
        help="Timed forward-pass trials per batch size (efficiency profiling)",
    )
    p.add_argument("--benchmark_batch_sizes", type=str, default=None, help="e.g. 1,8,32")
    p.add_argument("--verify_voting_every_seed", type=str, default=None, choices=["true", "false"])
    p.add_argument("--trust_remote_code", type=str, default=None, choices=["true", "false"])

    # ---- wandb ----
    p.add_argument("--use_wandb", type=str, default=None, choices=["true", "false"])
    p.add_argument("--wandb_project", type=str, default=None)
    p.add_argument("--wandb_entity", type=str, default=None)
    p.add_argument("--wandb_run_name", type=str, default=None)
    p.add_argument("--wandb_api_key", type=str, default=None)

    return p


def _str_bool(v):
    if v is None:
        return None
    return str(v).lower() in ("1", "true", "yes", "y")


def args_to_overrides(args: argparse.Namespace) -> dict:
    """Map argparse namespace to config keys (None = leave YAML default)."""
    return {
        "data_path": args.data_path,
        "text_col": args.text_col,
        "label_col": args.label_col,
        "output_dir": args.output_dir,
        "seeds": args.seeds,
        "run_multiseed": _str_bool(args.run_multiseed),
        "run_ensemble_ablation": _str_bool(args.run_ensemble_ablation),
        "backbones": args.backbones,
        "max_len": args.max_len,
        "embed_batch_size": args.embed_batch_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "early_stop_patience": args.early_stop_patience,
        "train_noise_std": args.train_noise_std,
        "attn_heads": args.attn_heads,
        "attn_layers": args.attn_layers,
        "dnn_hidden": args.dnn_hidden,
        "dropout": args.dropout,
        "attn_dropout": args.attn_dropout,
        "focal_gamma": args.focal_gamma,
        "train_frac": args.train_frac,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "finetune_backbones": args.finetune_backbones,
        "finetune_seeds": args.finetune_seeds,
        "finetune_epochs": args.finetune_epochs,
        "finetune_batch_size": args.finetune_batch_size,
        "finetune_lr_backbone": args.finetune_lr_backbone,
        "finetune_lr_head": args.finetune_lr_head,
        "finetune_weight_decay": args.finetune_weight_decay,
        "finetune_early_stop_patience": args.finetune_early_stop_patience,
        "finetune_max_len": args.finetune_max_len,
        "use_amp": _str_bool(args.use_amp),
        "svc_max_iter": args.svc_max_iter,
        "n_bootstrap": args.n_bootstrap,
        "profile_efficiency": _str_bool(args.profile_efficiency),
        "latency_trials": args.latency_trials,
        "benchmark_batch_sizes": args.benchmark_batch_sizes,
        "verify_voting_every_seed": _str_bool(args.verify_voting_every_seed),
        "trust_remote_code": _str_bool(args.trust_remote_code),
        "use_wandb": _str_bool(args.use_wandb),
        "wandb_project": args.wandb_project,
        "wandb_entity": args.wandb_entity,
        "wandb_run_name": args.wandb_run_name,
        "wandb_api_key": args.wandb_api_key,
    }


def resolve_config_path(mode: str, config_arg: str | None) -> str:
    if config_arg is not None:
        return config_arg
    if mode == "finetuned":
        return str(ROOT / "configs" / "finetuned_config.yaml")
    return str(ROOT / "configs" / "frozen_config.yaml")


def prepare_dataframe(cfg: dict):
    from sklearn.preprocessing import LabelEncoder

    from src.data.loader import load_dataset

    df = load_dataset(cfg)
    le = LabelEncoder()
    df["y"] = le.fit_transform(df["label"])
    class_names = list(le.classes_)
    print(f"[data] classes: {class_names}")
    return df, class_names, le


def run_mode(mode: str, args: argparse.Namespace) -> None:
    if mode == "both":
        frozen_path = str(ROOT / "configs" / "frozen_config.yaml")
        finetuned_path = str(ROOT / "configs" / "finetuned_config.yaml")
        if args.config:
            frozen_path = args.config
            finetuned_path = args.config
        _run_single("frozen", frozen_path, args)
        _run_single("finetuned", finetuned_path, args)
        return

    config_path = resolve_config_path(mode, args.config)
    _run_single(mode, config_path, args)


def _run_single(mode: str, config_path: str, args: argparse.Namespace) -> None:
    # Heavy imports only when actually running an experiment
    from src.pipeline.finetuned import run_finetuned_arm
    from src.pipeline.frozen import run_frozen_arm
    from src.utils.config import load_backbones, load_config, merge_cli_overrides, save_config
    from src.utils.device import get_device
    from src.utils.seed import set_seed
    from src.utils.wandb_utils import finish_wandb, init_wandb

    print(f"\n{'#' * 80}\n# MODE = {mode.upper()} | config = {config_path}\n{'#' * 80}")
    cfg = load_config(config_path)
    cfg = merge_cli_overrides(cfg, args_to_overrides(args))

    if not cfg.get("output_dir"):
        cfg["output_dir"] = f"./outputs/{mode}"
    if args.mode == "both" and args.output_dir:
        cfg["output_dir"] = os.path.join(args.output_dir, mode)

    os.makedirs(cfg["output_dir"], exist_ok=True)
    save_config(cfg, os.path.join(cfg["output_dir"], "resolved_config.yaml"))

    device = get_device(args.device)
    print(f"[setup] device = {device}")

    seeds_for_init = cfg.get("seeds") or cfg.get("finetune_seeds") or [42]
    if isinstance(seeds_for_init, str):
        seeds_for_init = [int(x) for x in seeds_for_init.split(",")]
    set_seed(int(seeds_for_init[0]))

    run = init_wandb(cfg)

    if not cfg.get("data_path") or not os.path.isfile(cfg["data_path"]):
        raise FileNotFoundError(
            f"Dataset not found at data_path='{cfg.get('data_path')}'. "
            f"Pass --data_path /path/to/Mental_health_dataset.csv"
        )

    df, class_names, le = prepare_dataframe(cfg)
    bb_cfg_path = args.backbones_config

    if mode == "frozen":
        bb_keys = cfg.get("backbones")
        if isinstance(bb_keys, str):
            bb_keys = [k.strip() for k in bb_keys.split(",") if k.strip()]
        backbones = load_backbones(bb_cfg_path, keys=bb_keys or None)
        run_frozen_arm(df, class_names, le, backbones, cfg, run=run)
    elif mode == "finetuned":
        ft_keys = cfg.get("finetune_backbones")
        if isinstance(ft_keys, str):
            ft_keys = [k.strip() for k in ft_keys.split(",") if k.strip()]
        if not ft_keys:
            raise ValueError("finetune_backbones is empty; set in YAML or via --finetune_backbones")
        backbones = load_backbones(bb_cfg_path, keys=ft_keys)
        run_finetuned_arm(df, class_names, le, backbones, cfg, run=run)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    finish_wandb(run)


def main():
    parser = build_parser()
    args = parser.parse_args()
    run_mode(args.mode, args)


if __name__ == "__main__":
    main()
