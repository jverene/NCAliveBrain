"""Deterministic, checkpointable random number generator bundle.

All random draws flow through dedicated generators owned by the runtime (never the
process-global RNG state) so checkpoints capture complete RNG state and evaluation
clones cannot perturb canonical randomness. Torch draws are made on CPU generators
and moved to the target device for cross-device consistency.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


class RngBundle:
    def __init__(self, seed: int):
        self.seed = int(seed)
        self.py = random.Random(self.seed)
        self.np = np.random.default_rng(self.seed)
        self.torch = torch.Generator(device="cpu")
        self.torch.manual_seed(self.seed)

    def fork(self, label: str) -> "RngBundle":
        offset = sum((i + 1) * ord(c) for i, c in enumerate(label))
        return RngBundle(self.py.getrandbits(64) ^ offset)

    def randn(self, shape: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.randn(shape, generator=self.torch, dtype=dtype).to(device=device)

    def uniform(
        self,
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
        low: float = 0.0,
        high: float = 1.0,
    ) -> torch.Tensor:
        return torch.rand(shape, generator=self.torch, dtype=dtype).to(device=device) * (high - low) + low

    def state_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "py_state": self.py.getstate(),
            "np_state": self.np.bit_generator.state,
            "torch_state": self.torch.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.seed = int(state["seed"])
        self.py.setstate(state["py_state"])
        self.np.bit_generator.state = state["np_state"]
        self.torch.set_state(state["torch_state"])

    def clone(self) -> "RngBundle":
        other = RngBundle(self.seed)
        other.load_state_dict(self.state_dict())
        return other
