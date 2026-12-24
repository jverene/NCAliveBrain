"""Causal axonal-delay ring buffer and Dale's-law conductance delivery.

Ring convention: spikes emitted during tick t are written to slot (t % L) at the
end of tick t. At the start of tick t (before writing slot t % L), delay bucket d
reads slot (t - d) % L, which holds spikes emitted at tick t - d. Thus a spike
emitted at tick t_emit arrives at target conductance at exactly tick t_emit + d.
"""

from __future__ import annotations

import torch

from ncalive_brain.microcircuit.state import MicrocircuitState, expand_index_ranges
from ncalive_brain.rng import RngBundle


def compute_arriving_edges(
    state: MicrocircuitState, tick: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (batch_indices, global_edge_ids) for all synaptic arrivals at tick `tick`.

    Complexity is O(spiking (batch, neuron) pairs + resulting arrivals), never O(E).
    """
    t = state.tick if tick is None else int(tick)
    ring = state.spike_ring
    L = ring.shape[1]
    device = ring.device
    b_parts: list[torch.Tensor] = []
    e_parts: list[torch.Tensor] = []
    ptr_all = state.topo.group_ptr
    for d in state.topo.nonempty_delays:
        if d <= 0 or d >= L:
            continue
        slot = (t - d) % L
        spk_d = ring[:, slot, :] > 0.5
        if not bool(spk_d.any().item()):
            continue
        b_idx, src_ids = torch.nonzero(spk_d, as_tuple=True)
        ptr_d = ptr_all[d]
        starts = ptr_d[src_ids]
        lens = ptr_d[src_ids + 1] - starts
        flat_idx, _ = expand_index_ranges(starts, lens)
        e_parts.append(flat_idx)
        b_parts.append(torch.repeat_interleave(b_idx, lens))
    if not e_parts:
        return (
            torch.zeros(0, dtype=torch.long, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
        )
    return torch.cat(b_parts, dim=0), torch.cat(e_parts, dim=0)


def compute_synaptic_delivery(
    state: MicrocircuitState,
    tick: int | None = None,
    release_rng: RngBundle | None = None,
    release_prob: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure delivery delta computation: does not mutate cell_ch or edge_ch.

    Returns (d_g_ampa [B,N], d_g_nmda [B,N], d_g_gaba [B,N], b_flat [M], e_flat [M]).
    Dale's law is enforced structurally by presynaptic transmitter channels:
    excitatory sources drive only AMPA/NMDA, GABAergic sources drive only GABA_A,
    regardless of numeric values stored in non-transmitter s_* channels.
    """
    t = state.tick if tick is None else int(tick)
    b_flat, e_flat = compute_arriving_edges(state, t)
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
    c_ampa = (p.q_ampa * s_ampa * keep * is_exc)
    c_nmda = (p.q_nmda * s_nmda * keep * is_exc)
    c_gaba = (p.q_gaba * s_gaba * keep * (1.0 - is_exc))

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
