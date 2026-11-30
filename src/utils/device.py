"""Device selection."""

import torch

_DEVICE = None


def get_device(prefer: str = "auto") -> torch.device:
    """
    Return a torch.device.

    prefer: "auto" | "cuda" | "cpu"
    """
    global _DEVICE
    if prefer == "cpu":
        _DEVICE = torch.device("cpu")
    elif prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        _DEVICE = torch.device("cuda")
    else:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEVICE


def current_device() -> torch.device:
    if _DEVICE is None:
        return get_device("auto")
    return _DEVICE
