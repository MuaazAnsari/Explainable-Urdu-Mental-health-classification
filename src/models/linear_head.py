"""Linear mean-pooling baselines used by the controlled ablation."""

import torch
import torch.nn as nn


class FrozenLinearMeanHead(nn.Module):
    """Classifier trained on a frozen backbone's masked mean-pooled vector."""

    def __init__(self, embed_dim: int, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.penultimate_dim = embed_dim

    def forward(self, sentence_emb, return_features: bool = False):
        logits = self.classifier(self.dropout(sentence_emb))
        if return_features:
            return logits, sentence_emb
        return logits


class FineTunedLinearMeanHead(nn.Module):
    """End-to-end backbone + masked mean pooling + linear classifier."""

    def __init__(self, backbone, embed_dim: int, num_classes: int = 3, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.penultimate_dim = embed_dim

    def forward(self, input_ids, attention_mask, return_features: bool = False):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        sentence_emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        logits = self.classifier(self.dropout(sentence_emb))
        if return_features:
            return logits, sentence_emb
        return logits
