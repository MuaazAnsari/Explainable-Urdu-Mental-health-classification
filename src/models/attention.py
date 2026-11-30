"""Multi-head self-attention pooling over token embeddings."""

import torch
import torch.nn as nn


class MultiHeadAttentionPool(nn.Module):
    """
    Transformer-encoder contextualisation + learned attention scores,
    producing a single pooled vector per sequence.
    """

    def __init__(self, embed_dim: int = 768, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attn_score = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, token_emb, attention_mask):
        key_padding_mask = attention_mask == 0
        contextual = self.encoder(token_emb, src_key_padding_mask=key_padding_mask)
        scores = self.attn_score(contextual).squeeze(-1)
        scores = scores.masked_fill(key_padding_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), contextual).squeeze(1)
        return pooled, weights
