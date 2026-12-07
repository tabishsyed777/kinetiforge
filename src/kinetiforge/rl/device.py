"""PyTorch device selection following strict priority: cuda -> mps -> cpu."""

from __future__ import annotations

import torch


def resolve_device(preferred: str | None = None) -> torch.device:
    """Select computation device strictly in order cuda -> mps -> cpu unless overridden."""
    if preferred is not None:
        req = preferred.lower().strip()
        if req == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            raise RuntimeError("CUDA requested explicitly but torch.cuda.is_available() is False")
        if req == "mps":
            if torch.backends.mps.is_available():
                return torch.device("mps")
            raise RuntimeError("MPS requested explicitly but torch.backends.mps.is_available() is False")
        if req == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unknown device preference '{preferred}'; expected 'cuda', 'mps', or 'cpu'")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_capabilities() -> dict[str, bool | str]:
    """Report available acceleration backends honestly."""
    selected = resolve_device()
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "selected_device": str(selected),
    }
