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
