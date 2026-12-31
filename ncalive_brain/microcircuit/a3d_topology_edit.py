"""Permutation-exact sparse topology reassembly helpers for fixed-soma arm A organisms.

Single canonical ordering key `(delay_ticks * N + src)` with ONE stable permutation applied
identically to topology arrays, `edge_ch`, `edge_ch_init_cpu`, and all auxiliary per-edge
arrays (`edge_birth_step`, `edge_last_active`). Never forms `N x N` structures. Soma positions,
cell channels, `spike_ring`, and `ring_L` are never modified by edge reassembly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit.state import Topology, compute_delay_ticks


def pair_keys(src: np.ndarray, dst: np.ndarray, n_cells: int) -> np.ndarray:
    return np.asarray(src, dtype=np.int64) * np.int64(int(n_cells)) + np.asarray(dst, dtype=np.int64)


def is_present_in_sorted_keys(query_keys: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    q = np.asarray(query_keys, dtype=np.int64)
    s = np.asarray(sorted_keys, dtype=np.int64)
    if q.size == 0:
        return np.zeros(0, dtype=bool)
    if s.size == 0:
        return np.zeros(q.shape, dtype=bool)
    pos = np.searchsorted(s, q, side="left")
    ok = pos < s.size
    out = np.zeros(q.shape, dtype=bool)
    out[ok] = s[pos[ok]] == q[ok]
    return out


def existing_key_sorted_set(src: np.ndarray, dst: np.ndarray, n_cells: int) -> np.ndarray:
    k = pair_keys(src, dst, n_cells)
    return np.sort(np.unique(k))


def transmitter_effective_strength(
    edge_ch: np.ndarray | torch.Tensor,
    src_is_exc: np.ndarray | torch.Tensor,
    sa_idx: int,
    sg_idx: int,
) -> np.ndarray:
    ec = edge_ch.detach().cpu().numpy() if isinstance(edge_ch, torch.Tensor) else np.asarray(edge_ch)
    se = src_is_exc.detach().cpu().numpy() if isinstance(src_is_exc, torch.Tensor) else np.asarray(src_is_exc)
    ec2 = ec[0] if ec.ndim == 3 else ec
    se1 = se.reshape(-1)
    return np.where(se1 > 0.5, ec2[:, sa_idx], ec2[:, sg_idx]).astype(np.float64)


def compute_delay_ticks_exact(
    mc_cfg: Any,
    src_is_exc: np.ndarray,
    len_um: np.ndarray,
) -> np.ndarray:
    """Delay ticks from shared `compute_delay_ticks` (exact at delay_jitter_ms == 0)."""
    dummy_rng = np.random.default_rng(0)
    d = compute_delay_ticks(mc_cfg, np.asarray(src_is_exc, dtype=np.float64), np.asarray(len_um, dtype=np.float64), dummy_rng)
    return np.asarray(d, dtype=np.int64)


def make_new_edge_ch_rows(
    mc_cfg: Any,
    n_new: int,
    src_is_exc_new: np.ndarray,
    sa_idx: int,
    sn_idx: int,
    sg_idx: int,
    n_edge_channels: int,
    s_ampa_init: float,
    s_gaba_init: float,
    nmda_ratio: float,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Transmitter-gated initial edge channel rows [n_new, C_edge] for new synapses (Dale's law)."""
    n_new = int(n_new)
    rows = torch.zeros((n_new, int(n_edge_channels)), dtype=dtype)
    se = torch.as_tensor(np.asarray(src_is_exc_new, dtype=np.float64) > 0.5, dtype=torch.bool)
    s_a = torch.full((n_new,), float(s_ampa_init), dtype=dtype)
    s_g = torch.full((n_new,), float(s_gaba_init), dtype=dtype)
    rows[:, sa_idx] = torch.where(se, s_a, torch.zeros_like(s_a))
    rows[:, sn_idx] = torch.where(se, s_a * float(nmda_ratio), torch.zeros_like(s_a))
    rows[:, sg_idx] = torch.where(~se, s_g, torch.zeros_like(s_g))
    _ = mc_cfg
    return rows


def reassemble_edges(
    engine: Any,
    new_src: np.ndarray,
    new_dst: np.ndarray,
    new_delay: np.ndarray,
    new_len_um: np.ndarray,
    new_edge_ch_rows: torch.Tensor | np.ndarray,
    new_edge_birth_step: np.ndarray,
    new_edge_last_active: np.ndarray,
    new_edge_ch_init_rows: torch.Tensor | np.ndarray | None = None,
    t: int | None = None,
) -> dict[str, Any]:
    """Replace topology & edge state with provided rows under ONE canonical stable sort.

    Caller is responsible for having materialized surviving lazy channels to tick `t`
    before constructing `new_edge_ch_rows` (or passing freshly initialized rows). Sets
    `edge_last_t = t` for all rows (exact because all rows are materialized at `t`).
    Never mutates `cell_ch`, `spike_ring`, `positions`, or `L`.
    """
    st = engine.state
    topo = engine.topo
    n = int(topo.N)
    e_before = int(topo.E)
    l_ring = int(st.spike_ring.shape[1])
    t_now = int(st.tick if t is None else t)

    src = np.asarray(new_src, dtype=np.int64)
    dst = np.asarray(new_dst, dtype=np.int64)
    delay = np.asarray(new_delay, dtype=np.int64)
    length = np.asarray(new_len_um, dtype=np.float64)
    ebs = np.asarray(new_edge_birth_step, dtype=np.int64)
    ela = np.asarray(new_edge_last_active, dtype=np.int64)

    if not (len(src) == len(dst) == len(delay) == len(length) == len(ebs) == len(ela)):
        raise ValueError("all per-edge arrays must have identical length")
    e_after = len(src)
    if e_after < 1:
        raise ValueError("cannot reassemble to zero edges (plant requires >=1 edge)")
    if len(src) != len(np.unique(pair_keys(src, dst, n))):
        raise ValueError("duplicate (src, dst) pairs in reassembly input")
    if np.any(src == dst):
        raise ValueError("autapse (src == dst) in reassembly input")
    if np.any(src < 0) or np.any(src >= n) or np.any(dst < 0) or np.any(dst >= n):
        raise ValueError("edge endpoint out of cell range")
    if int(delay.min()) < 1 or int(delay.max()) >= l_ring:
        raise ValueError(f"delay range [{int(delay.min())}, {int(delay.max())}] incompatible with ring L={l_ring}")

    ec = new_edge_ch_rows.detach().cpu().numpy() if isinstance(new_edge_ch_rows, torch.Tensor) else np.asarray(new_edge_ch_rows)
    if ec.ndim == 3:
        ec = ec[0]
    if ec.shape[0] != e_after or ec.shape[1] != st.edge_ch.shape[2]:
        raise ValueError(f"edge_ch rows shape {ec.shape} mismatch E={e_after}, C={st.edge_ch.shape[2]}")
    if new_edge_ch_init_rows is None:
        init_np = ec.copy()
    else:
        init_np = (
            new_edge_ch_init_rows.detach().cpu().numpy()
            if isinstance(new_edge_ch_init_rows, torch.Tensor)
            else np.asarray(new_edge_ch_init_rows)
        )
        if init_np.ndim == 3:
            init_np = init_np[0]
        if init_np.shape != ec.shape:
            raise ValueError(f"edge_ch_init rows shape {init_np.shape} mismatch {ec.shape}")

    old_src = topo.edge_src.detach().cpu().numpy().astype(np.int64)
    old_dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    old_delay = topo.edge_delay.detach().cpu().numpy().astype(np.int64)

    perm = np.argsort(delay * np.int64(n) + src, kind="stable")
    src_s = src[perm]
    dst_s = dst[perm]
    delay_s = delay[perm]
    len_s = length[perm]
    ebs_s = ebs[perm]
    ela_s = ela[perm]
    ec_s = np.ascontiguousarray(ec[perm])
    init_s = np.ascontiguousarray(init_np[perm])

    positions_np = topo.positions.detach().cpu().numpy().astype(np.float64)
    is_exc_cell = np.asarray(topo.phenotype_cell["is_exc"], dtype=np.float64)
    src_exc_s = is_exc_cell[src_s]

    new_topo = Topology.from_arrays(
        positions_np,
        src_s,
        dst_s,
        delay_s,
        len_s,
        src_exc_s,
        topo.phenotype_cell,
        engine.device,
        st.dtype,
        sort_canonically=False,
        ring_L=l_ring,
    )

    with torch.no_grad():
        st.edge_ch = torch.tensor(ec_s, dtype=st.dtype, device=engine.device).unsqueeze(0)
        st.edge_last_t = torch.full((st.B, e_after), t_now, dtype=torch.long, device=engine.device)
        st.topo = new_topo
        st.N = int(new_topo.N)
        st.E = int(new_topo.E)
        st.edge_ch_init_cpu = torch.tensor(init_s, dtype=st.dtype, device=torch.device("cpu")).unsqueeze(0)
        engine.topo = new_topo

    topology_changed = not (
        e_before == e_after
        and np.array_equal(old_src, src_s)
        and np.array_equal(old_dst, dst_s)
        and np.array_equal(old_delay, delay_s)
    )
    if topology_changed:
        engine.synapses_revision = int(engine.synapses_revision) + 1

    return {
        "tick": t_now,
        "E_before": int(e_before),
        "E_after": int(e_after),
        "L_ring_unchanged": int(new_topo.L) == l_ring,
        "synapses_revision": int(engine.synapses_revision),
        "topology_changed": bool(topology_changed),
        "edge_birth_step": torch.tensor(ebs_s, dtype=torch.long, device=engine.device),
        "edge_last_active": torch.tensor(ela_s, dtype=torch.long, device=engine.device),
        "src_sorted": src_s,
        "dst_sorted": dst_s,
    }
