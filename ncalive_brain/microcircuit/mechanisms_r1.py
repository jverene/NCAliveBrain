"""Local spatial diffusion index/weights helpers for R1 field mechanisms (neuromod, K_ext)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch


def get_local_diffusion_index(
    state: Any,
    radius_um: float,
    sigma_um: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic row-normalized neighbour weights `(dst_idx, src_idx, w_norm)` cached on state.

    Cached tensors depend only on fixed soma positions, radius_um, and sigma_um (deterministic
    from positions — never RNG, never saved in checkpoint tensors so rebuild is exact after load).
    Isolated cells with no neighbours get self-weight 1.0 so neighbour mean equals cell value.
    """
    r = float(radius_um)
    sig = float(sigma_um) if sigma_um is not None else (0.4 * r)
    key = ("local_diff", round(r, 6), round(sig, 6), int(state.N), int(state.device.index) if state.device.index is not None else -1)
    cache = getattr(state, "_diff_cache", None)
    if cache is None:
        state._diff_cache = {}
        cache = state._diff_cache
    if key in cache:
        return cache[key]

    pos = state.topo.positions.detach().cpu().numpy().astype(np.float64)
    tree = cKDTree(pos)
    sig2 = sig * sig
    dst_list: list[int] = []
    src_list: list[int] = []
    w_list: list[float] = []
    for j in range(state.N):
        nb = np.asarray(tree.query_ball_point(pos[j], r), dtype=np.int64)
        nb = nb[nb != j]
        if nb.size == 0:
            dst_list.append(j)
            src_list.append(j)
            w_list.append(1.0)
            continue
        d2 = np.sum((pos[nb] - pos[j][None, :]) ** 2, axis=1)
        w = np.exp(-d2 / (2.0 * sig2))
        w = w / max(float(w.sum()), 1e-30)
        dst_list.extend([j] * int(nb.size))
        src_list.extend(nb.tolist())
        w_list.extend(w.tolist())

    out = (
        torch.tensor(dst_list, dtype=torch.long, device=state.device),
        torch.tensor(src_list, dtype=torch.long, device=state.device),
        torch.tensor(w_list, dtype=state.dtype, device=state.device),
    )
    cache[key] = out
    return out


def neighbor_mean_field(state: Any, x: torch.Tensor, radius_um: float, sigma_um: float | None = None) -> torch.Tensor:
    """Convex row-weighted neighbour average for x of shape [B, N] (autograd-safe out-of-place index_add)."""
    dst_t, src_t, w_t = get_local_diffusion_index(state, radius_um, sigma_um)
    contrib = x[:, src_t] * w_t.unsqueeze(0)
    base = x.new_zeros(x.shape)
    return base.index_add(1, dst_t, contrib)
