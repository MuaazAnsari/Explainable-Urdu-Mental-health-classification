"""Fine-tuned-arm hybrid model: trainable backbone + same attention/DNN head."""

from typing import Sequence

import torch
import torch.nn as nn

from .attention import MultiHeadAttentionPool


class FineTunedHybridModel(nn.Module):
    """
    End-to-end fine-tunable stack:

      backbone(input_ids, attention_mask) -> last_hidden_state
      mean-pool sentence emb + MultiHeadAttentionPool
      fuse -> DNN -> classifier

    Same head architecture as HybridAttentionDNN for controlled comparison.
    """

    def __init__(
        self,
        backbone,
        embed_dim: int,
        num_classes: int = 3,
        dnn_hidden: Sequence[int] = (384, 128),
        num_heads: int = 4,
        attn_layers: int = 2,
        dropout: float = 0.45,
        attn_dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = backbone
        self.attn_pool = MultiHeadAttentionPool(embed_dim, num_heads, attn_layers, attn_dropout)
        fused_dim = embed_dim * 2
        layers = []
        in_dim = fused_dim
        for h in dnn_hidden:
            layers += [nn.Linear(in_dim, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = h
        self.dnn = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, num_classes)
        self.penultimate_dim = in_dim

    def forward(self, input_ids, attention_mask, return_features: bool = False):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        tok_emb = out.last_hidden_state
        mask_f = attention_mask.unsqueeze(-1).float()
        sent_emb = (tok_emb * mask_f).sum(1) / mask_f.sum(1).clamp(min=1e-9)
        attn_pooled, attn_weights = self.attn_pool(tok_emb, attention_mask)
        fused = torch.cat([attn_pooled, sent_emb], dim=-1)
        feats = self.dnn(fused)
        logits = self.classifier(feats)
        if return_features:
            return logits, feats, attn_weights
        return logits
