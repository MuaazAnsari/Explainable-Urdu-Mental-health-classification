"""End-to-end fine-tuning loop (trainable backbone + attention/DNN head)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.models.losses import MultiClassFocalLoss
from src.utils.device import current_device


def train_finetuned_model(
    model,
    train_loader,
    val_loader,
    cfg: Dict[str, Any],
    class_weights,
    run=None,
    log_prefix: str = "",
) -> Tuple[Any, float, int]:
    """
    Discriminative LRs: small for backbone, larger for head.
    Optional AMP (cfg['use_amp'], default True when CUDA available).
    Returns (model, best_val_f1_macro, epochs_run).
    """
    device = current_device()
    backbone_params = list(model.backbone.parameters())
    head_params = (
        list(model.attn_pool.parameters())
        + list(model.dnn.parameters())
        + list(model.classifier.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg["finetune_lr_backbone"]},
            {"params": head_params, "lr": cfg["finetune_lr_head"]},
        ],
        weight_decay=cfg["finetune_weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-7
    )
    loss_fn = MultiClassFocalLoss(alpha=class_weights, gamma=cfg["focal_gamma"])

    use_amp = bool(cfg.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_val_loss, patience_counter, best_state, best_val_f1 = float("inf"), 0, None, -1.0
    epochs_run = 0
    min_delta = cfg.get("early_stop_min_delta", 1e-4)
    patience_limit = cfg.get("finetune_early_stop_patience", 5)

    for epoch in range(1, cfg["finetune_epochs"] + 1):
        epochs_run = epoch
        model.train()
        tr_losses = []
        for input_ids, attn_mask, labels in train_loader:
            input_ids = input_ids.to(device)
            attn_mask = attn_mask.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(input_ids, attn_mask)
                    loss = loss_fn(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(input_ids, attn_mask)
                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            tr_losses.append(loss.item())

        model.eval()
        va_losses, va_preds, va_labels = [], [], []
        with torch.no_grad():
            for input_ids, attn_mask, labels in val_loader:
                input_ids = input_ids.to(device)
                attn_mask = attn_mask.to(device)
                labels = labels.to(device)
                logits = model(input_ids, attn_mask)
                loss = loss_fn(logits, labels)
                va_losses.append(loss.item())
                va_preds.append(logits.argmax(1).cpu().numpy())
                va_labels.append(labels.cpu().numpy())
        va_preds = np.concatenate(va_preds)
        va_labels = np.concatenate(va_labels)
        va_loss_mean = float(np.mean(va_losses))
        va_f1 = f1_score(va_labels, va_preds, average="macro", zero_division=0)
        scheduler.step(va_f1)

        print(
            f"[finetune:{log_prefix or 'main'}] epoch {epoch:02d} | "
            f"train loss {np.mean(tr_losses):.4f} | "
            f"val loss {va_loss_mean:.4f} | val f1_macro {va_f1:.4f}"
        )
        if run is not None:
            run.log(
                {
                    f"{log_prefix}ft_epoch": epoch,
                    f"{log_prefix}ft_train_loss": float(np.mean(tr_losses)),
                    f"{log_prefix}ft_val_loss": va_loss_mean,
                    f"{log_prefix}ft_val_f1_macro": va_f1,
                }
            )

        if va_loss_mean < (best_val_loss - min_delta):
            best_val_loss, best_val_f1, patience_counter = va_loss_mean, va_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience_limit:
                print(f"[finetune:{log_prefix or 'main'}] early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_f1, epochs_run


@torch.no_grad()
def extract_finetuned_outputs(model, loader):
    device = current_device()
    model.eval()
    feats_list, probs_list, labels_list = [], [], []
    for input_ids, attn_mask, labels in loader:
        input_ids = input_ids.to(device)
        attn_mask = attn_mask.to(device)
        logits, feats, _ = model(input_ids, attn_mask, return_features=True)
        probs = torch.softmax(logits, dim=-1)
        feats_list.append(feats.cpu().numpy())
        probs_list.append(probs.cpu().numpy())
        labels_list.append(labels.numpy())
    return np.concatenate(feats_list), np.concatenate(probs_list), np.concatenate(labels_list)
