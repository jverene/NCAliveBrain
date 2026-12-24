"""Causal axonal-delay ring buffer and Dale's-law conductance delivery.

Ring convention: spikes emitted during tick t are written to slot (t % L) at the
end of tick t. At the start of tick t (before writing slot t % L), delay bucket d
reads slot (t - d) % L, which holds spikes emitted at tick t - d. Thus a spike
emitted at tick t_emit arrives at target conductance at exactly tick t_emit + d.

Hot-path design avoids repeat_interleave (which on MPS internally calls .item()
repeatedly and blocks on command-buffer completion) and per-bucket .any().item()
checks. It uses static-shape gathers from precomputed padded tables and a single
boolean compaction on linear pair ids.
"""

from __future__ import annotations

import torch

from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.rng import RngBundle


def compute_arriving_pairs(
    state: MicrocircuitState, tick: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (b_flat [M], e_flat [M]) unique per-organism arriving edge pairs at tick `tick`."""
    t = state.tick if tick is None else int(tick)
    ring = state.spike_ring
    L = int(ring.shape[1])
    topo = state.topo
    E = int(state.E)
    ds = topo.nonempty_delays
    if not ds:
        z = torch.zeros(0, dtype=torch.long, device=ring.device)
        return z, z.clone()

    slots = [(t - int(d)) % L for d in ds]
    spk_stack = torch.stack([ring[:, s, :] for s in slots], dim=1) > 0.5  # [B, D_non, N]
    b_all, d_pos, s_all = torch.nonzero(spk_stack, as_tuple=True)  # one data-dependent op

    cand = topo.group_pad[d_pos, s_all, :]  # [M_spk, F_max] static-shape gather, -1 padded
    b_grid = b_all.unsqueeze(1).expand_as(cand)
    p_lin = torch.where(cand >= 0, b_grid * E + cand, -1).reshape(-1)
    p_valid = p_lin[p_lin >= 0]  # one 1-D compaction, also sorted unique by construction
    b_flat = torch.div(p_valid, E, rounding_mode="floor")
    e_flat = p_valid - b_flat * E
    return b_flat, e_flat


def compute_arriving_edges(
    state: MicrocircuitState, tick: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    return compute_arriving_pairs(state, tick=tick)


def compute_synaptic_delivery(
    state: MicrocircuitState,
    tick: int | None = None,
    release_rng: RngBundle | None = None,
    release_prob: float = 1.0,
    arrival_pairs: tuple[torch.Tensor, torch.Tensor] | None = None,
    release_factor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure delivery delta computation: does not mutate cell_ch or edge_ch.

    Dale's law enforced by presynaptic transmitter identity: excitatory sources drive
    only AMPA/NMDA, GABAergic sources drive only GABA_A, regardless of non-transmitter
    s_* numeric values.
    """
    t = state.tick if tick is None else int(tick)
    if arrival_pairs is None:
        b_flat, e_flat = compute_arriving_pairs(state, t)
    else:
        b_flat, e_flat = arrival_pairs
    device = state.device
    dt_shape = (state.B, state.N)
    if e_flat.numel() == 0:
        z = torch.zeros(dt_shape, device=device, dtype=state.dtype)
        return z, z.clone(), z.clone(), b_flat, e_flat

    reg = state.reg
    topo = state.topo
    s_ampa = state.edge_ch[b_flat, e_flat, reg.e_idx("s_ampa")]
    s_nmda = state.edge_ch[b_flat, e_flat, reg.e_idx("s_nmda")]
    s_gaba = state.edge_ch[b_flat, e_flat, reg.e_idx("s_gaba")]
    is_exc = topo.edge_src_is_exc[e_flat]

    keep = torch.ones_like(s_ampa)
    if release_prob < 1.0:
        if release_rng is None:
            raise ValueError("release_prob < 1 requires an RngBundle for stochastic release")
        u = release_rng.uniform((e_flat.numel(),), torch.device("cpu"), torch.float64, 0.0, 1.0)
        keep = (u.to(device=device, dtype=state.dtype) < float(release_prob)).to(state.dtype)
    if release_factor is not None:
        keep = keep * release_factor.to(device=device, dtype=state.dtype)

    p = state.cfg.plant
    c_ampa = p.q_ampa * s_ampa * keep * is_exc
    c_nmda = p.q_nmda * s_nmda * keep * is_exc
    c_gaba = p.q_gaba * s_gaba * keep * (1.0 - is_exc)

    dst_lin = b_flat * state.N + topo.edge_dst[e_flat]
    d_ampa = torch.zeros(state.B * state.N, device=device, dtype=state.dtype)
    d_nmda = torch.zeros(state.B * state.N, device=device, dtype=state.dtype)
    d_gaba = torch.zeros(state.B * state.N, device=device, dtype=state.dtype)
    d_ampa.index_add_(0, dst_lin, c_ampa)
    d_nmda.index_add_(0, dst_lin, c_nmda)
    d_gaba.index_add_(0, dst_lin, c_gaba)
    return (
        d_ampa.view(dt_shape),
        d_nmda.view(dt_shape),
        d_gaba.view(dt_shape),
        b_flat,
        e_flat,
    )


def apply_stp_plant_at_tick(
    state: MicrocircuitState,
    tick: int,
    b_flat: torch.Tensor,
    e_flat: torch.Tensor,
    dense_in_place: bool = False,
) -> torch.Tensor | None:
    """Apply Tsodyks-Markram short-term synaptic dynamics on arriving synaptic pairs only.

    Whole-row lazy touch on arriving (b, e) pairs ONLY (O(arrivals), never O(E)):
    - Materialize all edge channels of arriving rows to tick t (affine target for stp_x = 1,
      exponential decay to 0 for stp_u, zero rate for s_*).
    - TM spike jump: u_post = u_prev + U0*(1 - u_prev); release uses u_post*x_prev BEFORE depletion;
      x_new = x_prev*(1 - u_new); depletion and facilitation committed at tick t.
    - Returns normalized release factor rel_norm = (u_post * x_prev) / U0 per arriving pair
      (first spike after rest -> 1.0 nominal quantum), or None if no arrivals.
    With dense_in_place=True used only by explicit dense reference harness on already-decayed rows.
    """
    M_arr = int(e_flat.numel())
    if M_arr == 0 or not state.cfg.mechanisms.stp:
        return None
    reg = state.reg
    u_idx = reg.e_idx("stp_u")
    x_idx = reg.e_idx("stp_x")
    U0 = float(state.cfg.mech.stp_U0)
    device, dtype = state.device, state.dtype
    E = int(state.E)
    b_lin = b_flat * E + e_flat

    if dense_in_place:
        mat = state.edge_ch[b_flat, e_flat, :]
        u_prev = mat[:, u_idx]
        x_prev = mat[:, x_idx]
        u_new = u_prev + U0 * (1.0 - u_prev)
        rel_norm = (u_new * x_prev) / U0
        x_new = x_prev * (1.0 - u_new)
        new_rows = torch.cat(
            [
                (u_new if j == u_idx else (x_new if j == x_idx else mat[:, j])).unsqueeze(-1)
                for j in range(reg.n_edge)
            ],
            dim=-1,
        )
        ec_flat = state.edge_ch.reshape(state.B * E, reg.n_edge)
        ec_flat[b_lin] = new_rows
        state.counters["stp_release_updates"] += M_arr
        return rel_norm

    stored = state.edge_ch.reshape(state.B * E, reg.n_edge)[b_lin]
    last_t = state.edge_last_t.reshape(state.B * E)[b_lin]
    elapsed_ms = (int(tick) - last_t).to(dtype) * state.dt_ms
    rates = state.effective_decay_rates()
    fac = torch.exp(-elapsed_ms.unsqueeze(-1) * rates.unsqueeze(0))
    if state._has_affine:
        tgt = state.equilibrium_target.unsqueeze(0)
        mat = tgt + (stored - tgt) * fac
    else:
        mat = stored * fac

    u_prev = mat[:, u_idx]
    x_prev = mat[:, x_idx]
    u_new = u_prev + U0 * (1.0 - u_prev)
    rel_norm = (u_new * x_prev) / U0
    x_new = x_prev * (1.0 - u_new)
    new_rows = torch.cat(
        [
            (u_new if j == u_idx else (x_new if j == x_idx else mat[:, j])).unsqueeze(-1)
            for j in range(reg.n_edge)
        ],
        dim=-1,
    )
    state.commit_compacted_pairs(b_lin, new_rows, int(tick))
    state.counters["stp_release_updates"] += M_arr
    return rel_norm


def compute_extended_delivery(
    state: MicrocircuitState,
    tick: int,
    release_rng: RngBundle | None,
    release_prob: float,
    arrival_pairs: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Delivery helper used when STP and/or GABA_B flags enabled; default flags False do not call it.

    Runs lazy STP plant update on arriving pairs first (if stp=True) to obtain per-arrival release
    factor rel_norm, draws one shared stochastic release mask `keep` for transmitter co-release,
    applies Dale's law on AMPA/NMDA/GABA_A and optional GABA_B (GABA_B gated by GABAergic source).
    """
    cfg = state.cfg
    b_flat, e_flat = arrival_pairs
    B, N = state.B, state.N
    device, dtype = state.device, state.dtype
    reg = state.reg
    topo = state.topo
    shape = (B, N)
    stp_on = bool(cfg.mechanisms.stp)
    gb_on = bool(cfg.mechanisms.gabab)

    rel_norm = None
    if stp_on and e_flat.numel() > 0:
        rel_norm = apply_stp_plant_at_tick(state, tick, b_flat, e_flat, dense_in_place=False)

    if e_flat.numel() == 0:
        z = torch.zeros(shape, device=device, dtype=dtype)
        return z, z.clone(), z.clone(), (z.clone() if gb_on else None)

    s_ampa = state.edge_ch[b_flat, e_flat, reg.e_idx("s_ampa")]
    s_nmda = state.edge_ch[b_flat, e_flat, reg.e_idx("s_nmda")]
    s_gaba = state.edge_ch[b_flat, e_flat, reg.e_idx("s_gaba")]
    is_exc = topo.edge_src_is_exc[e_flat]

    keep = torch.ones_like(s_ampa)
    if release_prob < 1.0:
        if release_rng is None:
            raise ValueError("release_prob < 1 requires an RngBundle for stochastic release")
        u = release_rng.uniform((e_flat.numel(),), torch.device("cpu"), torch.float64, 0.0, 1.0)
        keep = (u.to(device=device, dtype=dtype) < float(release_prob)).to(dtype)
    if rel_norm is not None:
        mult = keep * rel_norm
        c_ampa = cfg.plant.q_ampa * s_ampa * mult * is_exc
        c_nmda = cfg.plant.q_nmda * s_nmda * mult * is_exc
        c_gaba = cfg.plant.q_gaba * s_gaba * mult * (1.0 - is_exc)
    else:
        mult = keep
        c_ampa = cfg.plant.q_ampa * s_ampa * keep * is_exc
        c_nmda = cfg.plant.q_nmda * s_nmda * keep * is_exc
        c_gaba = cfg.plant.q_gaba * s_gaba * keep * (1.0 - is_exc)

    dst_lin = b_flat * N + topo.edge_dst[e_flat]
    d_ampa = torch.zeros(B * N, device=device, dtype=dtype)
    d_nmda = torch.zeros(B * N, device=device, dtype=dtype)
    d_gaba = torch.zeros(B * N, device=device, dtype=dtype)
    d_ampa.index_add_(0, dst_lin, c_ampa)
    d_nmda.index_add_(0, dst_lin, c_nmda)
    d_gaba.index_add_(0, dst_lin, c_gaba)

    d_gb = None
    if gb_on:
        s_gabab = state.edge_ch[b_flat, e_flat, reg.e_idx("s_gabab")]
        c_gb = cfg.mech.q_gabab * s_gabab * mult * (1.0 - is_exc)
        d_gb_flat = torch.zeros(B * N, device=device, dtype=dtype)
        d_gb_flat.index_add_(0, dst_lin, c_gb)
        d_gb = d_gb_flat.view(shape)

    return d_ampa.view(shape), d_nmda.view(shape), d_gaba.view(shape), d_gb
