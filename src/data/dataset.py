"""PyTorch datasets for frozen and fine-tuned arms."""

import numpy as np
import torch
from torch.utils.data import Dataset


class EmbeddingDataset(Dataset):
    """
    Frozen arm: precomputed token/sentence embeddings + labels.

    `labels` must be aligned with `indices` (same length). Embedding arrays are
    full-corpus; `indices[i]` maps split position i to the full-corpus row.
    """

    def __init__(self, token_emb, attn_mask, sent_emb, labels, indices=None):
        self.token_emb = token_emb
        self.attn_mask = attn_mask
        self.sent_emb = sent_emb
        self.labels = labels
        self.indices = indices if indices is not None else np.arange(len(labels))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        real_idx = self.indices[i]
        return (
            torch.from_numpy(self.token_emb[real_idx].astype(np.float32)),
            torch.from_numpy(self.attn_mask[real_idx].astype(np.float32)),
            torch.from_numpy(self.sent_emb[real_idx].astype(np.float32)),
            torch.tensor(int(self.labels[i]), dtype=torch.long),
        )


class TokenizedTextDataset(Dataset):
    """
    Fine-tuned arm: pre-tokenized input_ids / attention_mask + full-corpus labels.

    input_ids / attention_mask / labels_full are full-corpus arrays;
    indices selects the train/val/test split.
    """

    def __init__(self, input_ids, attention_mask, labels_full, indices):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels_full = labels_full
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        real_idx = self.indices[i]
        return (
            torch.tensor(self.input_ids[real_idx], dtype=torch.long),
            torch.tensor(self.attention_mask[real_idx], dtype=torch.long),
            torch.tensor(int(self.labels_full[real_idx]), dtype=torch.long),
        )
