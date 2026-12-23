"""Complete lifetime checkpoint serialization and atomic storage."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from ncalive_brain import __version__
from ncalive_brain.config import BrainConfig
from ncalive_brain.state import CellState, SynapseState

CHECKPOINT_FORMAT_VERSION = 1


def code_version() -> str:
    try:
        root = Path(__file__).resolve().parent.parent
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).stdout.strip()
        return f"{sha}{'+dirty' if dirty else ''}"
    except Exception:
        return f"ncalive-brain-{__version__}"


def save_checkpoint_file(payload: dict[str, Any], path: str | Path) -> float:
    """Atomically write checkpoint payload via temp file + os.replace. Returns ms."""
    t0 = time.perf_counter()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    return (time.perf_counter() - t0) * 1000.0


def load_checkpoint_file(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    # weights_only=False required because we store numpy/python RNG tuples and config dicts
    return torch.load(path, map_location=map_location, weights_only=False)


def scaffold_state_to_payload(
    cells: CellState,
    synapses: SynapseState,
    cfg: BrainConfig,
    step: int = 0,
    phase: str | None = None,
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "kind": "scaffold",
        "config": cfg.to_dict(),
        "code_version": code_version(),
        "lifetime_step": int(step),
        "phase": phase or "mature",
        "cells": cells.state_dict(),
        "synapses": synapses.state_dict(),
    }


def scaffold_state_from_payload(
    payload: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[CellState, SynapseState, dict[str, Any]]:
    cfg = BrainConfig.from_dict(payload["config"])
    cells = CellState.from_state_dict(payload["cells"], device, dtype)
    synapses = SynapseState.from_state_dict(payload["synapses"], device, dtype)
    meta = {
        "lifetime_step": int(payload["lifetime_step"]),
        "phase": payload.get("phase", "mature"),
        "config": cfg,
    }
    return cells, synapses, meta
