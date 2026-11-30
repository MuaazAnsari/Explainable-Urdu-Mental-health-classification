"""Training and output extraction for mean-pooled linear baselines."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch
from sklearn.metrics import f1_score

from src.models.losses import MultiClassFocalLoss
from src.utils.device import current_device


def _fit(model, train_loader, val_loader, cfg: Dict[str, Any], class_weights, finetuned=False):
    device = current_device()
    model.to(device)
    if finetuned:
        backbone = list(model.backbone.parameters())
        backbone_ids = {id(p) for p in backbone}
        head = [p for p in model.parameters() if id(p) not in backbone_ids]
        optimizer = torch.optim.AdamW(
            [{"params": backbone, "lr": cfg["finetune_lr_backbone"]},
             {"params": head, "lr": cfg["finetune_lr_head"]}],
            weight_decay=cfg["finetune_weight_decay"],
        )
        epochs = cfg["finetune_epochs"]
        patience_limit = cfg.get("finetune_early_stop_patience", 5)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        epochs = cfg["epochs"]
        patience_limit = cfg["early_stop_patience"]
    loss_fn = MultiClassFocalLoss(alpha=class_weights, gamma=cfg["focal_gamma"])
    best_loss, best_f1, best_state, patience = float("inf"), -1.0, None, 0

    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            if finetuned:
                ids, mask, labels = [x.to(device) for x in batch]
                logits = model(ids, mask)
            else:
                sentence_emb, labels = [x.to(device) for x in batch]
                noise_std = cfg.get("train_noise_std", 0.0)
                if noise_std > 0:
                    sentence_emb = sentence_emb + torch.randn_like(sentence_emb) * noise_std
                logits = model(sentence_emb)
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        losses, preds, labels_all = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                if finetuned:
                    ids, mask, labels = [x.to(device) for x in batch]
                    logits = model(ids, mask)
                else:
                    sentence_emb, labels = [x.to(device) for x in batch]
                    logits = model(sentence_emb)
                losses.append(loss_fn(logits, labels).item())
                preds.extend(logits.argmax(1).cpu().numpy())
                labels_all.extend(labels.cpu().numpy())
        val_loss = float(np.mean(losses))
        val_f1 = f1_score(labels_all, preds, average="macro", zero_division=0)
        if val_loss < best_loss - cfg.get("early_stop_min_delta", 1e-4):
            best_loss, best_f1, patience = val_loss, val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= patience_limit:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_f1


def train_frozen_linear(model, train_loader, val_loader, cfg, class_weights):
    return _fit(model, train_loader, val_loader, cfg, class_weights, finetuned=False)


def train_finetuned_linear(model, train_loader, val_loader, cfg, class_weights):
    return _fit(model, train_loader, val_loader, cfg, class_weights, finetuned=True)


@torch.no_grad()
def extract_linear_outputs(model, loader, finetuned=False):
    device = current_device()
    model.eval()
    feats, probas, labels_all = [], [], []
    for batch in loader:
        if finetuned:
            ids, mask, labels = [x.to(device) for x in batch]
            logits, sentence_emb = model(ids, mask, return_features=True)
        else:
            sentence_emb, labels = batch[0].to(device), batch[1]
            logits, sentence_emb = model(sentence_emb, return_features=True)
        feats.append(sentence_emb.cpu().numpy())
        probas.append(torch.softmax(logits, -1).cpu().numpy())
        labels_all.append(labels.numpy())
    probas = np.concatenate(probas)
    return np.concatenate(feats), probas, np.concatenate(labels_all)
