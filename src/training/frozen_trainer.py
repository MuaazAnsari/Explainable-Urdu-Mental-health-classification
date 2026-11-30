"""Frozen-arm DNN head training (embeddings precomputed; backbone not in graph)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.models.losses import MultiClassFocalLoss
from src.utils.device import current_device


def train_dnn(
    model,
    train_loader,
    val_loader,
    cfg: Dict[str, Any],
    class_weights,
    run=None,
    epochs: Optional[int] = None,
    log_prefix: str = "",
) -> Tuple[Any, float, int]:
    """Train HybridAttentionDNN. Returns (model, best_val_f1_macro, epochs_run)."""
    device = current_device()
    epochs = epochs or cfg["epochs"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6
    )
    loss_fn = MultiClassFocalLoss(alpha=class_weights, gamma=cfg["focal_gamma"])

    monitor = cfg.get("early_stop_monitor", "val_loss")
    min_delta = cfg.get("early_stop_min_delta", 1e-4)
    noise_std = cfg.get("train_noise_std", 0.0)

    best_val_f1, best_val_loss, patience_counter, best_state = -1.0, float("inf"), 0, None
    epochs_run = 0

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        model.train()
        tr_losses, tr_preds, tr_labels = [], [], []
        for token_emb, attn_mask, sent_emb, labels in train_loader:
            token_emb = token_emb.to(device)
            attn_mask = attn_mask.to(device)
            sent_emb = sent_emb.to(device)
            labels = labels.to(device)
            if noise_std > 0:
                token_emb = token_emb + torch.randn_like(token_emb) * noise_std
            optimizer.zero_grad()
            logits = model(token_emb, attn_mask, sent_emb)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_losses.append(loss.item())
            tr_preds.append(logits.argmax(1).detach().cpu().numpy())
            tr_labels.append(labels.cpu().numpy())

        tr_preds = np.concatenate(tr_preds)
        tr_labels = np.concatenate(tr_labels)
        tr_acc = accuracy_score(tr_labels, tr_preds)
        tr_f1 = f1_score(tr_labels, tr_preds, average="macro", zero_division=0)

        model.eval()
        va_losses, va_preds, va_labels = [], [], []
        with torch.no_grad():
            for token_emb, attn_mask, sent_emb, labels in val_loader:
                token_emb = token_emb.to(device)
                attn_mask = attn_mask.to(device)
                sent_emb = sent_emb.to(device)
                labels = labels.to(device)
                logits = model(token_emb, attn_mask, sent_emb)
                loss = loss_fn(logits, labels)
                va_losses.append(loss.item())
                va_preds.append(logits.argmax(1).cpu().numpy())
                va_labels.append(labels.cpu().numpy())
        va_preds = np.concatenate(va_preds)
        va_labels = np.concatenate(va_labels)
        va_acc = accuracy_score(va_labels, va_preds)
        va_f1 = f1_score(va_labels, va_preds, average="macro", zero_division=0)
        va_loss_mean = float(np.mean(va_losses))
        scheduler.step(va_f1)

        cur_lr = optimizer.param_groups[0]["lr"]
        log_dict = {
            f"{log_prefix}epoch": epoch,
            f"{log_prefix}train_loss": float(np.mean(tr_losses)),
            f"{log_prefix}train_acc": tr_acc,
            f"{log_prefix}train_f1_macro": tr_f1,
            f"{log_prefix}val_loss": va_loss_mean,
            f"{log_prefix}val_acc": va_acc,
            f"{log_prefix}val_f1_macro": va_f1,
            f"{log_prefix}lr": cur_lr,
        }
        if run is not None:
            run.log(log_dict)
        print(
            f"[{log_prefix or 'main'}] epoch {epoch:03d} | "
            f"train loss {log_dict[f'{log_prefix}train_loss']:.4f} acc {tr_acc:.4f} f1 {tr_f1:.4f} | "
            f"val loss {va_loss_mean:.4f} acc {va_acc:.4f} f1 {va_f1:.4f} | lr {cur_lr:.2e}"
        )

        if monitor == "val_loss":
            improved = va_loss_mean < (best_val_loss - min_delta)
        else:
            improved = va_f1 > (best_val_f1 + min_delta)

        if improved:
            best_val_loss = va_loss_mean
            best_val_f1 = va_f1
            patience_counter = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= cfg["early_stop_patience"]:
                print(
                    f"[{log_prefix or 'main'}] early stopping at epoch {epoch} "
                    f"(best val_loss={best_val_loss:.4f}, val_f1_macro at checkpoint={best_val_f1:.4f})"
                )
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_val_f1, epochs_run


@torch.no_grad()
def extract_dnn_outputs(model, loader):
    device = current_device()
    model.eval()
    feats_list, probs_list, labels_list = [], [], []
    for token_emb, attn_mask, sent_emb, labels in loader:
        token_emb = token_emb.to(device)
        attn_mask = attn_mask.to(device)
        sent_emb = sent_emb.to(device)
        logits, feats, _ = model(token_emb, attn_mask, sent_emb, return_features=True)
        probs = torch.softmax(logits, dim=-1)
        feats_list.append(feats.cpu().numpy())
        probs_list.append(probs.cpu().numpy())
        labels_list.append(labels.numpy())
    return np.concatenate(feats_list), np.concatenate(probs_list), np.concatenate(labels_list)
