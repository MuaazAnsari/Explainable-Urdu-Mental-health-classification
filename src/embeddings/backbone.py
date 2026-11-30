"""HuggingFace backbone loading and embedding / tokenization extraction."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.utils.device import current_device


def load_backbone(backbone_name: str, trainable: bool = False, trust_remote_code: bool = True):
    """
    Load tokenizer + AutoModel.

    trainable=False freezes weights (frozen arm).
    trainable=True enables gradients (fine-tuned arm).
    Returns (tokenizer, backbone, hidden_size).
    """
    device = current_device()
    print(f"[backbone] loading {backbone_name} (trainable={trainable}) ...")
    tokenizer = AutoTokenizer.from_pretrained(backbone_name, trust_remote_code=trust_remote_code)
    backbone = AutoModel.from_pretrained(backbone_name, trust_remote_code=trust_remote_code).to(device)
    if trainable:
        backbone.train()
        for p in backbone.parameters():
            p.requires_grad_(True)
    else:
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)
    hidden_size = getattr(backbone.config, "hidden_size", None)
    return tokenizer, backbone, hidden_size


@torch.no_grad()
def extract_embeddings(
    texts: Sequence[str],
    tokenizer,
    backbone,
    max_len: int,
    batch_size: int,
    desc: str = "embedding",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract token embeddings, attention masks, and mean-pooled sentence embeddings
    for a list of texts. Used by the frozen arm (single full-corpus pass).
    """
    device = current_device()
    n = len(texts)
    tok_emb_all = None
    mask_all = None
    sent_emb_all = None

    for i in range(0, n, batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(
            batch, padding="max_length", truncation=True, max_length=max_len, return_tensors="pt"
        )
        enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
        out = backbone(**enc)
        tok_emb = out.last_hidden_state
        mask = enc["attention_mask"]
        mask_f = mask.unsqueeze(-1).float()
        sent_emb = (tok_emb * mask_f).sum(1) / mask_f.sum(1).clamp(min=1e-9)

        if tok_emb_all is None:
            hidden_size = tok_emb.shape[-1]
            tok_emb_all = np.empty((n, max_len, hidden_size), dtype=np.float16)
            mask_all = np.empty((n, max_len), dtype=np.uint8)
            sent_emb_all = np.empty((n, hidden_size), dtype=np.float32)

        batch_len = len(batch)
        tok_emb_all[i : i + batch_len] = tok_emb.to(torch.float16).cpu().numpy()
        mask_all[i : i + batch_len] = mask.cpu().numpy().astype(np.uint8)
        sent_emb_all[i : i + batch_len] = sent_emb.float().cpu().numpy().astype(np.float32)

        if (i // batch_size) % 40 == 0:
            print(f"[{desc}] {min(i + batch_len, n)}/{n}")

    return tok_emb_all, mask_all, sent_emb_all


def tokenize_full_corpus(texts: Sequence[str], tokenizer, max_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """Tokenize once per fine-tune backbone; reuse across seeds."""
    enc = tokenizer(list(texts), padding="max_length", truncation=True, max_length=max_len)
    return np.asarray(enc["input_ids"]), np.asarray(enc["attention_mask"])


def check_tokenizer_coverage(texts_sample: Sequence[str], tokenizer, backbone_display_name: str) -> dict:
    n_words_total, n_subtokens_total, n_unk_total = 0, 0, 0
    unk_id = tokenizer.unk_token_id
    for txt in texts_sample:
        words = txt.split()
        if not words:
            continue
        n_words_total += len(words)
        ids = tokenizer(txt, add_special_tokens=False)["input_ids"]
        n_subtokens_total += len(ids)
        if unk_id is not None:
            n_unk_total += sum(1 for i in ids if i == unk_id)

    ratio = n_subtokens_total / max(1, n_words_total)
    unk_pct = 100.0 * n_unk_total / max(1, n_subtokens_total)
    print(
        f"[coverage] {backbone_display_name}: "
        f"{ratio:.2f} subword-tokens/word, {unk_pct:.3f}% UNK tokens "
        f"(over {n_words_total} words in {len(texts_sample)} sampled texts)"
    )
    return {"subwords_per_word": ratio, "unk_pct": unk_pct}
