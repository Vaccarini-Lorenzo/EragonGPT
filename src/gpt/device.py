import torch
from src.shared.env import require_env


def get_device() -> torch.device:
    name = require_env("DEVICE").lower()
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"DEVICE={name} requested, but CUDA is not available.")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("DEVICE=mps requested, but MPS is not available.")
    return torch.device(name)
