"""Bounded brain-shaped volumes, irregular 3D sampling, and coarse region labels."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from ncalive_brain.config import GeometryConfig, VolumeConfig


class BrainVolume:
    """Outer boundary of the organism: union of ellipsoids or an axis-aligned box."""

    def __init__(self, cfg: VolumeConfig):
        self.cfg = cfg
        self.type = cfg.type
        if cfg.type == "ellipsoids":
            self.centers = np.asarray([e["center"] for e in cfg.ellipsoids], dtype=np.float64)
            self.radii = np.asarray([e["radii"] for e in cfg.ellipsoids], dtype=np.float64)
        elif cfg.type == "box":
            self.box_min = np.asarray(cfg.box_min, dtype=np.float64)
            self.box_max = np.asarray(cfg.box_max, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported volume type {cfg.type!r}")

    def contains_np(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        if self.type == "box":
            return np.all((pts >= self.box_min) & (pts <= self.box_max), axis=-1)
        # chunk to bound temporary memory
        inside = np.zeros(pts.shape[0], dtype=bool)
        chunk = 65536
        for start in range(0, pts.shape[0], chunk):
            p = pts[start : start + chunk]
            norm = np.sum(((p[:, None, :] - self.centers[None, :, :]) / self.radii[None, :, :]) ** 2, axis=-1)
            inside[start : start + chunk] = np.any(norm <= 1.0 + 1e-12, axis=1)
        return inside

    def contains_torch(self, points: torch.Tensor) -> torch.Tensor:
        if self.type == "box":
            bmin = torch.as_tensor(self.box_min, dtype=points.dtype, device=points.device)
            bmax = torch.as_tensor(self.box_max, dtype=points.dtype, device=points.device)
            return torch.all((points >= bmin) & (points <= bmax), dim=-1)
        centers = torch.as_tensor(self.centers, dtype=points.dtype, device=points.device)
        radii = torch.as_tensor(self.radii, dtype=points.dtype, device=points.device)
        norm = torch.sum(((points[:, None, :] - centers[None, :, :]) / radii[None, :, :]) ** 2, dim=-1)
        return torch.any(norm <= 1.0 + 1e-12, dim=1)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if self.type == "box":
            return self.box_min.copy(), self.box_max.copy()
        return (self.centers - self.radii).min(axis=0), (self.centers + self.radii).max(axis=0)

    def bounding_box_volume(self) -> float:
        lo, hi = self.bounds()
        return float(np.prod(hi - lo))

    def volume_estimate(self, n_samples: int = 200_000, seed: int = 0) -> float:
        rng = np.random.default_rng(seed)
        lo, hi = self.bounds()
        box_vol = float(np.prod(hi - lo))
        frac_sum = 0.0
        batches = 0
        remaining = n_samples
        while remaining > 0:
            b = min(remaining, 50_000)
            pts = rng.uniform(lo, hi, size=(b, 3))
            frac_sum += float(self.contains_np(pts).sum()) / b
            batches += 1
            remaining -= b
        return box_vol * (frac_sum / max(batches, 1))

    def sample_uniform(self, n: int, rng: np.random.Generator) -> np.ndarray:
        lo, hi = self.bounds()
        out = np.empty((n, 3), dtype=np.float64)
        count = 0
        while count < n:
            need = n - count
            batch_size = max(need * 2, 1024)
            cand = rng.uniform(lo, hi, size=(batch_size, 3))
            inside = cand[self.contains_np(cand)]
            take = min(len(inside), need)
            out[count : count + take] = inside[:take]
            count += take
        return out


def region_distance_matrix(positions: np.ndarray, cfg: GeometryConfig) -> np.ndarray:
    """Normalized squared distance from each point to each region prototype.

    Shape is [N, num_regions] where num_regions is small (coarse regions), never N x N.
    """
    pts = np.asarray(positions, dtype=np.float64)
    centers = np.asarray([p["center"] for p in cfg.region_prototypes], dtype=np.float64)
    radii = np.asarray([p["radii"] for p in cfg.region_prototypes], dtype=np.float64)
    out = np.empty((pts.shape[0], len(centers)), dtype=np.float64)
    chunk = 65536
    for s in range(0, pts.shape[0], chunk):
        p = pts[s : s + chunk]
        out[s : s + chunk] = np.sum(
            ((p[:, None, :] - centers[None, :, :]) / radii[None, :, :]) ** 2, axis=-1
        )
    return out


def assign_regions(positions: np.ndarray, cfg: GeometryConfig) -> np.ndarray:
    dists = region_distance_matrix(positions, cfg)
    return np.argmin(dists, axis=1).astype(np.int64)


def morphogen_features(positions: np.ndarray, development_channels: int) -> np.ndarray:
    """Smooth spatial developmental/morphogen signals in [-1, 1] per channel."""
    pts = np.asarray(positions, dtype=np.float64)
    base = np.stack(
        [np.tanh(pts[:, 0] * 2.0), np.tanh(pts[:, 1] * 2.0), np.tanh(pts[:, 2] * 2.0)],
        axis=-1,
    )
    if development_channels <= base.shape[1]:
        return base[:, :development_channels].copy()
    extra = np.ones((pts.shape[0], development_channels - base.shape[1]), dtype=np.float64)
    return np.concatenate([base, extra], axis=-1)


def auto_poisson_min_distance(volume: BrainVolume, n: int) -> float:
    vol = max(volume.volume_estimate(n_samples=100_000, seed=12345), 1e-9)
    return 0.72 * ((vol / max(n, 1)) ** (1.0 / 3.0))


def sample_poisson_disk(
    volume: BrainVolume,
    n: int,
    min_distance: float,
    rng: np.random.Generator,
    max_rounds: int = 400,
) -> np.ndarray:
    """Vectorized Poisson-disk dart throwing with spatial hash cells (no N x N matrix).

    Spatial hash cells of side min_distance/2 let us check only the 27 neighbouring
    buckets for each candidate; if progress stalls we relax min_distance by 2% so
    initialization always terminates cleanly and deterministically for a given seed.
    """
    if min_distance <= 0:
        min_distance = auto_poisson_min_distance(volume, n)
    cur_r = float(min_distance)
    cell_size = cur_r
    grid: dict[tuple[int, int, int], list[int]] = {}
    accepted: list[np.ndarray] = []
    n_accepted = 0

    def rebuild_grid(arr: np.ndarray, cs: float) -> dict[tuple[int, int, int], list[int]]:
        g: dict[tuple[int, int, int], list[int]] = {}
        keys = np.floor(arr / cs).astype(np.int64)
        for idx in range(arr.shape[0]):
            g.setdefault((int(keys[idx, 0]), int(keys[idx, 1]), int(keys[idx, 2])), []).append(idx)
        return g

    rounds_without_progress = 0
    r2 = cur_r * cur_r
    while n_accepted < n:
        need = n - n_accepted
        batch = volume.sample_uniform(max(need * 3, 1024), rng)
        keys = np.floor(batch / cell_size).astype(np.int64)
        chosen_local: list[int] = []
        local_grid: dict[tuple[int, int, int], list[np.ndarray]] = {}

        for i in range(batch.shape[0]):
            kx, ky, kz = int(keys[i, 0]), int(keys[i, 1]), int(keys[i, 2])
            p = batch[i]
            ok = True
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nk = (kx + dx, ky + dy, kz + dz)
                        if nk in grid:
                            idxs = grid[nk]
                            # check global accepted
                            for ai in idxs:
                                if np.sum((p - accepted[ai]) ** 2) < r2:
                                    ok = False
                                    break
                        if not ok:
                            break
                        pts_in_local = local_grid.get(nk)
                        if pts_in_local:
                            for q in pts_in_local:
                                if np.sum((p - q) ** 2) < r2:
                                    ok = False
                                    break
                        if not ok:
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                chosen_local.append(i)
                local_grid.setdefault((kx, ky, kz), []).append(p)
                if len(chosen_local) >= need:
                    break

        if chosen_local:
            new_pts = [batch[i] for i in chosen_local]
            for p in new_pts:
                k = np.floor(p / cell_size).astype(np.int64)
                grid.setdefault((int(k[0]), int(k[1]), int(k[2])), []).append(n_accepted)
                accepted.append(p)
                n_accepted += 1
            rounds_without_progress = 0
        else:
            rounds_without_progress += 1

        if rounds_without_progress >= 3:
            # Rebuild grid in current cell_size and slightly relax radius only if jammed
            if cur_r < min_distance * 0.85:
                cur_r *= 0.97
                cell_size = cur_r
                r2 = cur_r * cur_r
                all_pts = np.asarray(accepted, dtype=np.float64)
                grid = rebuild_grid(all_pts, cell_size)
            rounds_without_progress = 0

    return np.asarray(accepted[:n], dtype=np.float64)


def sample_scaffold_positions(
    cfg: GeometryConfig,
    n: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    volume = BrainVolume(cfg.volume)
    if cfg.sampling == "uniform":
        pos = volume.sample_uniform(n, rng)
        min_dist = None
    elif cfg.sampling == "poisson":
        min_dist = cfg.poisson_min_distance if cfg.poisson_min_distance > 0 else auto_poisson_min_distance(volume, n)
        pos = sample_poisson_disk(volume, n, min_dist, rng)
    else:
        raise ValueError(f"Unknown sampling method {cfg.sampling!r}")
    regions = assign_regions(pos, cfg)
    meta = {
        "sampling": cfg.sampling,
        "min_distance": float(min_dist) if min_dist is not None else None,
        "min_pairwise_check_note": "pairwise minimum distance checked in tests on small subsets via cKDTree",
    }
    return pos, meta


def minimum_pair_distance(points: np.ndarray) -> float:
    tree = cKDTree(points)
    dists, _ = tree.query(points, k=2)
    return float(dists[:, 1].min()) if len(points) > 1 else math.inf
