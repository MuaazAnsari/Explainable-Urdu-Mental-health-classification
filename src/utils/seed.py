"""Reproducibility helpers."""

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Allow non-deterministic cuDNN for speed; seeds still fix most randomness.
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
