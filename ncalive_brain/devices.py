"""Device resolution and reporting for CPU, CUDA, and Apple MPS."""

from __future__ import annotations

import platform
from typing import Any

import torch

from ncalive_brain.config import BrainConfig


def resolve_device(requested: str, strict: bool = True) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if strict:
            raise RuntimeError("CUDA was requested but is not available on this machine")
        return torch.device("cpu")
    if requested == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if strict:
            raise RuntimeError("MPS was requested but is not available on this machine")
        return torch.device("cpu")
    raise ValueError(f"Unknown device request {requested!r}")


def resolve_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported dtype {name!r}")


def report_devices(cfg: BrainConfig | None = None) -> dict[str, Any]:
    mps_built = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built())
    mps_avail = bool(torch.backends.mps.is_available())
    cuda_avail = bool(torch.cuda.is_available())
    report = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cpu": {
            "available": True,
            "count": __import__("os").cpu_count(),
            "deterministic_scatter_add": True,
        },
        "cuda": {
            "built": bool(torch.backends.cuda.is_built()),
            "available": cuda_avail,
            "device_count": torch.cuda.device_count() if cuda_avail else 0,
            "devices": (
                [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                if cuda_avail
                else []
            ),
        },
        "mps": {
            "built": mps_built,
            "available": mps_avail,
        },
        "notes": [
            "All correctness tests run on CPU.",
            "index_add_ uses atomic float accumulation on CUDA/MPS, which can vary in last-bit rounding order; bitwise reproducibility guarantees apply to CPU.",
        ],
    }
    if cfg is not None:
        dev = resolve_device(cfg.device, strict=False)
        report["requested"] = cfg.device
        report["resolved"] = str(dev)
    return report
