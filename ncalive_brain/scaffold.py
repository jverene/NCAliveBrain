"""Scaffold construction: initial cells, sparse geometric graph, initial synapses."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.geometry import (
    BrainVolume,
    assign_regions,
    morphogen_features,
    sample_poisson_disk,
    sample_scaffold_positions,
)
from ncalive_brain.rng import RngBundle
from ncalive_brain.spatial_index import SpatialIndex
from ncalive_brain.state import CellState, OrganismState, SynapseState


def build_initial_cells(
    cfg: BrainConfig,
    device: torch.device,
    dtype: torch.dtype,
    rng: RngBundle,
    positions_np: np.ndarray | None = None,
) -> tuple[CellState, dict[str, Any]]:
    g = cfg.geometry
    dev_cfg = cfg.development
    max_cells = cfg.budgets.max_cells
    if positions_np is None:
        if dev_cfg.mode == "grown":
            n_init = dev_cfg.seed_cells
            positions_np = _sample_seed_positions(g, n_init, dev_cfg.seed_mode, dev_cfg.seed_spread, rng.np)
        else:
            n_init = g.num_cells
            positions_np, _ = sample_scaffold_positions(g, n_init, rng.np)
    else:
        positions_np = np.asarray(positions_np, dtype=np.float64)
        n_init = positions_np.shape[0]
        if dev_cfg.mode == "grown" and n_init != dev_cfg.seed_cells:
            n_init = positions_np.shape[0]
    assert n_init <= max_cells, "initial cells exceed max_cells capacity"

    h = cfg.state.hidden_channels
    ds = cfg.state.development_channels
    region_ids = assign_regions(positions_np, g)

    pos = torch.zeros((max_cells, 3), dtype=dtype, device=device)
    pos[:n_init] = torch.as_tensor(positions_np, dtype=dtype, device=device)
    reg = torch.zeros(max_cells, dtype=torch.long, device=device)
    reg[:n_init] = torch.as_tensor(region_ids, dtype=torch.long, device=device)
    ctype = torch.zeros(max_cells, dtype=torch.long, device=device)
    ctype[:n_init] = reg[:n_init] % 8

    alpha = torch.zeros(max_cells, dtype=dtype, device=device)
    alpha[:n_init] = 1.0
    hidden = torch.zeros((max_cells, h), dtype=dtype, device=device)
    hidden[:n_init] = rng.randn((n_init, h), device, dtype) * 0.1
    activation = torch.zeros(max_cells, dtype=dtype, device=device)
    activation[:n_init] = rng.randn((n_init,), device, dtype) * 0.05

    # Per-cell heterogeneous bias thresholds plus regional bias offsets break network symmetry
    reg_bias = rng.randn((len(g.region_names), h), device, dtype) * 0.05
    cell_scalar_bias = rng.randn((n_init, 1), device, dtype) * 0.4
    input_bias = torch.zeros((max_cells, h), dtype=dtype, device=device)
    input_bias[:n_init] = cell_scalar_bias + rng.randn((n_init, h), device, dtype) * 0.35 + reg_bias[reg[:n_init]]

    resources = torch.zeros(max_cells, dtype=dtype, device=device)
    resources[:n_init] = 1.0
    dev_signal = torch.zeros((max_cells, ds), dtype=dtype, device=device)
    if dev_cfg.mode == "grown":
        # Channels 0..2 store each cell's developmental target position (bounded positioning goal);
        # channels 3+ store spatial morphogen features. Updated by DevelopmentEngine during growth.
        vol = BrainVolume(g.volume)
        targets_np = sample_target_positions(vol, n_init, 0.03, rng.np)
        dev_signal[:n_init, :3] = torch.as_tensor(targets_np, dtype=dtype, device=device)
        if ds > 3:
            mf = morphogen_features(positions_np, ds - 3)
            dev_signal[:n_init, 3:] = torch.as_tensor(mf, dtype=dtype, device=device)
    else:
        dev_signal[:n_init] = torch.as_tensor(
            morphogen_features(positions_np, ds), dtype=dtype, device=device
        )

    age = torch.zeros(max_cells, dtype=torch.long, device=device)
    last_active = torch.zeros(max_cells, dtype=dtype, device=device)
    alive = torch.zeros(max_cells, dtype=torch.bool, device=device)
    alive[:n_init] = True
    lesioned = torch.zeros(max_cells, dtype=torch.bool, device=device)
    birth_step = torch.full((max_cells,), -1, dtype=torch.long, device=device)
    birth_step[:n_init] = 0

    cells = CellState(
        position=pos,
        region_id=reg,
        cell_type=ctype,
        alpha=alpha,
        hidden=hidden,
        activation=activation,
        input_bias=input_bias,
        resources=resources,
        development_signal=dev_signal,
        age=age,
        last_active=last_active,
        alive=alive,
        lesioned=lesioned,
        birth_step=birth_step,
        n_allocated=n_init,
        max_cells=max_cells,
    )
    phase = "developing" if dev_cfg.mode == "grown" else "mature"
    meta = {"initial_cells": n_init, "phase": phase}
    return cells, meta


def sample_target_positions(
    vol: BrainVolume, n: int, min_sep: float, np_rng: np.random.Generator
) -> np.ndarray:
    """Sample n well-spaced target positions strictly inside outer volume."""
    pts: list[np.ndarray] = []
    min_sp2 = min_sep * min_sep
    guard = 0
    while len(pts) < n and guard < 20000:
        guard += 1
        batch = vol.sample_uniform(max(n * 2, 64), np_rng)
        for p in batch:
            if pts:
                arr = np.asarray(pts)
                if float(np.sum((arr - p) ** 2, axis=1).min()) < min_sp2:
                    continue
            pts.append(p)
            if len(pts) >= n:
                break
    while len(pts) < n:
        pts.append(vol.sample_uniform(1, np_rng)[0])
    return np.asarray(pts[:n], dtype=np.float64)


def _sample_seed_positions(g, n: int, mode: str, spread: float, np_rng: np.random.Generator) -> np.ndarray:
    volume = BrainVolume(g.volume)
    if mode == "spread":
        return volume.sample_uniform(n, np_rng)
    # center cluster inside a small ball, rejection-sampled to stay inside the outer volume
    center = np.array([0.0, 0.1, 0.15], dtype=np.float64)
    pts = []
    while len(pts) < n:
        cand = center + np_rng.uniform(-spread, spread, size=(max(n * 4, 64), 3))
        cand = cand[volume.contains_np(cand)]
        for p in cand:
            pts.append(p)
            if len(pts) >= n:
                break
    return np.asarray(pts[:n], dtype=np.float64)


def build_initial_synapses(
    cfg: BrainConfig,
    cells: CellState,
    spatial_index: SpatialIndex,
    rng: RngBundle,
    device: torch.device,
    dtype: torch.dtype,
) -> SynapseState:
    """Build sparse directed synapses under local/long-range, degree and budget rules.

    Candidates are sampled from spatial index radius queries and sparse regional
    projection lists; no node-by-node pair matrix is ever formed.
    """
    g = cfg.geometry
    b = cfg.budgets
    sc = cfg.structural
    n_alloc = cells.n_allocated
    k_out_target = min(g.initial_synapses_per_cell, b.max_out_degree)
    if k_out_target <= 0 or n_alloc == 0:
        return SynapseState.empty(device, dtype)

    pos_np = cells.position[:n_alloc].detach().cpu().numpy()
    reg_np = cells.region_id[:n_alloc].detach().cpu().numpy()
    alive_np = cells.alive[:n_alloc].detach().cpu().numpy()
    proj = np.asarray(g.projection_weights, dtype=np.float64)
    r_count = proj.shape[0]
    # Off-diagonal zero entries forbid that directed cross-region pair everywhere (initial local
    # and long-range, and structural rewiring). Diagonal entries weight only long-range self pool.
    forbid_cross = (proj <= 0.0) & (~np.eye(r_count, dtype=bool))
    proj_cum = np.cumsum(proj, axis=1)
    row_totals = proj_cum[:, -1]

    alive_ids = np.nonzero(alive_np)[0]
    region_members: list[np.ndarray] = []
    for r in range(r_count):
        members = alive_ids[reg_np[alive_ids] == r]
        region_members.append(members)

    max_total_len = b.max_total_wiring_length
    total_len = 0.0
    in_deg = np.zeros(n_alloc, dtype=np.int64)
    out_deg = np.zeros(n_alloc, dtype=np.int64)
    existing: set[int] = set()

    src_out: list[int] = []
    dst_out: list[int] = []

    def try_add(s: int, d: int) -> None:
        nonlocal total_len
        if s == d or s < 0 or d < 0 or not alive_np[s] or not alive_np[d]:
            return
        if forbid_cross[reg_np[s], reg_np[d]]:
            return
        key = s * max_cells_key + d
        if key in existing:
            return
        if in_deg[d] >= b.max_in_degree or out_deg[s] >= b.max_out_degree or len(src_out) >= b.max_synapses:
            return
        length = float(np.linalg.norm(pos_np[s] - pos_np[d]))
        if max_total_len > 0 and total_len + length > max_total_len:
            return
        existing.add(key)
        src_out.append(s)
        dst_out.append(d)
        in_deg[d] += 1
        out_deg[s] += 1
        total_len += length

    max_cells_key = max(n_alloc, cells.max_cells, 1)
    np_rng = rng.np

    # Process source cells in chunks so candidate evaluations per chunk stay bounded
    chunk_size = max(1, min(n_alloc, b.max_candidates_per_update // max(k_out_target * 4, 1)))
    local_radius = max(g.local_synaptic_radius, g.geometric_radius)
    pool_cap = min(b.max_out_degree, max(k_out_target * 3, k_out_target + 4))

    for start in range(0, n_alloc, chunk_size):
        batch_src = np.arange(start, min(start + chunk_size, n_alloc), dtype=np.int64)
        batch_src = batch_src[alive_np[batch_src]]
        if len(batch_src) == 0:
            continue

        # Local candidates from spatial index (bounded per source)
        l_src, l_dst, _ = spatial_index.query_radius_for_cells(
            batch_src, radius=local_radius, max_neighbors=pool_cap
        )
        local_map: dict[int, np.ndarray] = {}
        if len(l_src):
            order = np.lexsort((l_dst, l_src))
            ls, ld = l_src[order], l_dst[order]
            uniq_s, starts, counts = np.unique(ls, return_index=True, return_counts=True)
            for u, st, ct in zip(uniq_s, starts, counts):
                local_map[int(u)] = ld[st : st + ct]

        # Per-source desired local and long-range counts
        perm_order = np_rng.permutation(len(batch_src))
        for bi in perm_order:
            s = int(batch_src[bi])
            if out_deg[s] >= k_out_target or len(src_out) >= b.max_synapses:
                continue
            want_total = min(k_out_target, b.max_out_degree - int(out_deg[s]))
            n_local_want = int(round(want_total * g.initial_local_fraction))
            added_local = 0

            pool = local_map.get(s)
            if pool is not None and len(pool) and n_local_want > 0:
                shuffled = np_rng.permutation(pool)
                for d in shuffled:
                    if added_local >= n_local_want:
                        break
                    before = len(src_out)
                    try_add(s, int(d))
                    if len(src_out) > before:
                        added_local += 1

            # Long-range candidates sampled from permitted regional projections
            r_s = int(reg_np[s])
            n_long_want = max(0, int(want_total - out_deg[s]))
            attempts = 0
            added_long = 0
            max_attempts = max(n_long_want * 8, 8)
            while added_long < n_long_want and attempts < max_attempts and out_deg[s] < want_total:
                attempts += 1
                if row_totals[r_s] <= 0:
                    break
                u = np_rng.uniform(0, row_totals[r_s])
                r_d = int(np.searchsorted(proj_cum[r_s], u, side="right"))
                r_d = min(max(r_d, 0), r_count - 1)
                members = region_members[r_d]
                if len(members) == 0:
                    continue
                d = int(members[np_rng.integers(0, len(members))])
                before = len(src_out)
                try_add(s, d)
                if len(src_out) > before:
                    added_long += 1

    syn = SynapseState(
        source=torch.as_tensor(src_out, dtype=torch.long, device=device),
        target=torch.as_tensor(dst_out, dtype=torch.long, device=device),
        weight=rng.randn((len(src_out),), device, dtype) * cfg.plasticity.weight_init_std
        + cfg.plasticity.weight_init_mean,
        delay=torch.zeros(len(src_out), dtype=torch.long, device=device),
        age=torch.zeros(len(src_out), dtype=torch.long, device=device),
        eligibility=torch.zeros(len(src_out), dtype=dtype, device=device),
        last_active=torch.zeros(len(src_out), dtype=dtype, device=device),
        structural_strength=torch.full(
            (len(src_out),), sc.structural_strength_init, dtype=dtype, device=device
        ),
        birth_step=torch.zeros(len(src_out), dtype=torch.long, device=device),
    )
    # Canonical deterministic edge order (source, target) for reproducible scatter-add on CPU
    if len(syn):
        keys = syn.source * cells.max_cells + syn.target
        order = torch.argsort(keys)
        syn = syn.index_select(order)
    return syn


def compute_geometric_graph(
    cfg: BrainConfig,
    cells: CellState,
    spatial_index: SpatialIndex,
    geometry_version: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sparse geometric sensing graph (radius-capped neighbourhood among active cells).

    Returns (edge_index [2, E_g] with source->target orientation where dst senses src,
    edge_features [E_g, 4] = [dx, dy, dz, dist] = pos[src] - pos[dst] relative to target).
    Cached by caller until geometry_version or alive membership changes.
    """
    alive_np = cells.alive[: cells.n_allocated].detach().cpu().numpy()
    spatial_index.rebuild_if_needed(
        cells.position[: cells.n_allocated].detach().cpu().numpy(),
        alive_np,
        geometry_version,
    )
    src_np, dst_np, dist_np = spatial_index.query_radius_pairs(
        radius=cfg.geometry.geometric_radius, max_neighbors=cfg.geometry.max_geometric_neighbors
    )
    if len(src_np) == 0:
        return (
            torch.zeros((2, 0), dtype=torch.long, device=device),
            torch.zeros((0, 4), dtype=dtype, device=device),
        )
    src = torch.as_tensor(src_np, dtype=torch.long, device=device)
    dst = torch.as_tensor(dst_np, dtype=torch.long, device=device)
    # Message flows src -> dst: gather neighbour src hidden for target dst
    edge_index = torch.stack([src, dst], dim=0)
    rel = pos_rel(dst, src, cells.position, dtype, device)
    edge_feat = torch.cat([rel, torch.as_tensor(dist_np, dtype=dtype, device=device)[:, None]], dim=-1)
    return edge_index, edge_feat


def pos_rel(dst: torch.Tensor, src: torch.Tensor, pos: torch.Tensor, dtype: torch.dtype, device: torch.device):
    return pos[src] - pos[dst]


def build_fixed_organism_state(
    cfg: BrainConfig,
    device: torch.device,
    dtype: torch.dtype,
    rng: RngBundle,
) -> tuple[OrganismState, SpatialIndex, dict[str, Any]]:
    t0 = time.perf_counter()
    cells, meta = build_initial_cells(cfg, device, dtype, rng)
    t1 = time.perf_counter()
    spatial = SpatialIndex(cfg.geometry.geometric_radius, cfg.geometry.max_geometric_neighbors)
    spatial.rebuild_if_needed(
        cells.position[: cells.n_allocated].detach().cpu().numpy(),
        cells.alive[: cells.n_allocated].detach().cpu().numpy(),
        geometry_version=0,
    )
    synapses = build_initial_synapses(cfg, cells, spatial, rng, device, dtype)
    t2 = time.perf_counter()
    state = OrganismState(
        cells=cells,
        synapses=synapses,
        lifetime_step=0,
        phase=meta["phase"],
        geometry_version=1,
        dev_ticks=0,
    )
    state.validate(cfg)
    build_info = {
        "cell_init_ms": (t1 - t0) * 1000.0,
        "spatial_index_and_syn_init_ms": (t2 - t1) * 1000.0,
        "initial_synapses": len(synapses),
    }
    return state, spatial, build_info
