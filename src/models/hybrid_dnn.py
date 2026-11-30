"""Frozen-arm hybrid model: attention pool + mean sentence emb fused into a DNN."""

from typing import Sequence

import torch
import torch.nn as nn

from .attention import MultiHeadAttentionPool


class HybridAttentionDNN(nn.Module):
    """
    Consumes PRECOMPUTED token embeddings, attention masks, and mean-pooled
    sentence embeddings (frozen backbone). Architecture:

      token_emb  -> MultiHeadAttentionPool -> attn_pooled
      masked mean pool from the same token embeddings
      fuse = cat(attn_pooled, mean_pooled)  # 2 * embed_dim
      DNN(Linear-BN-ReLU-Dropout stacks) -> classifier logits
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 3,
        dnn_hidden: Sequence[int] = (384, 128),
        num_heads: int = 4,
        attn_layers: int = 2,
        dropout: float = 0.45,
        attn_dropout: float = 0.2,
    ):
        super().__init__()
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

    def forward(self, token_emb, attention_mask, sentence_emb=None, return_features: bool = False):
        # Compute the mean pool from the same token tensor used by attention.
        # ``sentence_emb`` remains an accepted argument for dataset/API
        # compatibility, but is intentionally ignored so frozen and
        # fine-tuned arms implement the identical pooling definition.
        mask_f = attention_mask.unsqueeze(-1).to(token_emb.dtype)
        sentence_emb = (token_emb * mask_f).sum(1) / mask_f.sum(1).clamp(min=1e-9)
        attn_pooled, attn_weights = self.attn_pool(token_emb, attention_mask)
        fused = torch.cat([attn_pooled, sentence_emb], dim=-1)
        feats = self.dnn(fused)
        logits = self.classifier(feats)
        if return_features:
            return logits, feats, attn_weights
        return logits
