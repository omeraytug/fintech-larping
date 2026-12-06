"""Helpers shared by the torch-based models (TimesFM-3, Kronos, ...).

torch is optional (installed by the model's dependency group), so it is
imported inside the functions, never at module level.
"""


def require_torch(group: str):
    """Import torch, or explain which dependency group installs it."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            f"this model needs torch; install it with `uv sync --group {group}`"
        ) from exc
    return torch


def default_device(group: str) -> str:
    torch = require_torch(group)
    return "cuda" if torch.cuda.is_available() else "cpu"


def accelerator(group: str) -> str:
    """GPU, CUDA and torch versions (or "CPU") for the run record."""
    torch = require_torch(group)
    if torch.cuda.is_available():
        device = f"GPU {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}"
    else:
        device = "CPU (no CUDA)"
    return f"{device} | torch {torch.__version__}"
