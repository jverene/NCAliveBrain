"""Fixed conductance-based membrane and receptor physics (shared by all arms).

Units: voltage mV, time ms, conductance normalized to leak conductance g_leak.
Integration over dt_ms is the exact exponential solution for fixed effective
conductance G_tot with interval-averaged exponentially decaying synaptic
conductances and voltage-dependent Mg2+ block evaluated at start-of-step v.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.state import MicrocircuitState


def mg_block(v_mv: torch.Tensor, mg_mM: float) -> torch.Tensor:
    expo = torch.clamp(-0.062 * v_mv, max=60.0)
    return 1.0 / (1.0 + (float(mg_mM) / 3.57) * torch.exp(expo))


def conductance_avg_factor(tau_ms: float, dt_ms: float) -> float:
    if dt_ms <= 0 or tau_ms <= 0:
        raise ValueError("tau_ms and dt_ms must be positive")
    x = dt_ms / tau_ms
    if x < 1e-6:
        return 1.0 - 0.5 * x + x * x / 6.0
    return (1.0 - math.exp(-x)) / x


def spike_step(
    v: torch.Tensor,
    theta: float,
    in_ref: torch.Tensor,
    surrogate: bool = False,
    surrogate_temp: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (spike_out, spike_hard). spike_hard is exact 0/1; spike_out has STE gradient if enabled."""
    not_ref = (~in_ref).to(v.dtype)
    hard = torch.where((v >= theta) & (~in_ref), torch.ones_like(v), torch.zeros_like(v))
    if not surrogate:
        return hard, hard
    soft = torch.sigmoid((v - theta) / float(surrogate_temp)) * not_ref
    return soft + (hard - soft).detach(), hard


def membrane_substep(
    cfg: MicrocircuitConfig,
    v: torch.Tensor,
    g_ampa: torch.Tensor,
    g_nmda: torch.Tensor,
    g_gaba: torch.Tensor,
    refrac: torch.Tensor,
    surrogate: bool = False,
    surrogate_temp: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure one-tick membrane step. Returns (v_next, refrac_next, spike_out, spike_hard, v_pre_reset)."""
    p = cfg.plant
    dt = float(p.dt_ms)
    gl = float(p.leak_conductance)

    refrac_next = torch.clamp(refrac - dt, min=0.0)
    in_ref = refrac_next > 1e-9

    m = mg_block(v, p.mg_mM)
    ga = g_ampa * conductance_avg_factor(p.tau_ampa_ms, dt)
    gn = g_nmda * conductance_avg_factor(p.tau_nmda_ms, dt)
    gg = g_gaba * conductance_avg_factor(p.tau_gaba_ms, dt)

    ge_nmda = m * gn
    G_tot = gl + ga + ge_nmda + gg
    numerator = gl * float(p.v_leak) + ga * float(p.e_ampa) + ge_nmda * float(p.e_nmda) + gg * float(p.e_gaba)
    v_inf = numerator / G_tot
    c_m = float(p.tau_m_ms) * gl
    tau_eff = c_m / G_tot
    v_int = v_inf + (v - v_inf) * torch.exp(-dt / tau_eff)

    v_hold = torch.where(
        in_ref & (not bool(p.integrate_during_refractory)),
        torch.full_like(v_int, float(p.v_reset)),
        v_int,
    )
    spike_out, spike_hard = spike_step(
        v_hold, float(p.v_theta), in_ref, surrogate=surrogate, surrogate_temp=surrogate_temp
    )
    v_next = torch.where(spike_hard > 0.5, torch.full_like(v_hold, float(p.v_reset)), v_hold)
    refrac_next = torch.where(spike_hard > 0.5, torch.full_like(refrac_next, float(p.tau_ref_ms)), refrac_next)
    return v_next, refrac_next, spike_out, spike_hard, v_hold


def step_plant_physics(
    state: MicrocircuitState,
    syn_d_ampa: torch.Tensor,
    syn_d_nmda: torch.Tensor,
    syn_d_gaba: torch.Tensor,
    ext_d_ampa: torch.Tensor,
    ext_d_nmda: torch.Tensor,
    ext_d_gaba: torch.Tensor,
    sensory_d_ampa: torch.Tensor | None = None,
    m_local_inject: torch.Tensor | None = None,
    surrogate: bool = False,
    surrogate_temp: float = 2.0,
) -> torch.Tensor:
    """Mutate state.cell_ch / spike_ring / spike_now for one tick and return spike_out [B, N]."""
    cfg = state.cfg
    p = cfg.plant
    dt = float(p.dt_ms)
    reg = state.reg
    cc = state.cell_ch

    ga0 = cc[..., reg.c_idx("g_ampa")] + syn_d_ampa + ext_d_ampa + (sensory_d_ampa if sensory_d_ampa is not None else 0.0)
    gn0 = cc[..., reg.c_idx("g_nmda")] + syn_d_nmda + ext_d_nmda
    gg0 = cc[..., reg.c_idx("g_gaba")] + syn_d_gaba + ext_d_gaba

    v0 = cc[..., reg.c_idx("v")]
    r0 = cc[..., reg.c_idx("refrac")]
    v1, r1, spike_out, spike_hard, _ = membrane_substep(
        cfg, v0, ga0, gn0, gg0, r0, surrogate=surrogate, surrogate_temp=surrogate_temp
    )

    ga1 = ga0 * math.exp(-dt / float(p.tau_ampa_ms))
    gn1 = gn0 * math.exp(-dt / float(p.tau_nmda_ms))
    gg1 = gg0 * math.exp(-dt / float(p.tau_gaba_ms))

    ca0 = cc[..., reg.c_idx("ca")]
    rf0 = cc[..., reg.c_idx("rate_fast")]
    ml0 = cc[..., reg.c_idx("m_local")]
    ca1 = ca0 * math.exp(-dt / float(p.tau_ca_ms)) + float(p.ca_jump) * spike_out
    rf1 = rf0 * math.exp(-dt / float(p.tau_rate_fast_ms)) + spike_out
    ml1 = ml0 * math.exp(-dt / float(p.tau_m_local_ms))
    if m_local_inject is not None:
        ml1 = ml1 + m_local_inject

    updates: dict[int, torch.Tensor] = {
        reg.c_idx("v"): v1,
        reg.c_idx("refrac"): r1,
        reg.c_idx("g_ampa"): ga1,
        reg.c_idx("g_nmda"): gn1,
        reg.c_idx("g_gaba"): gg1,
        reg.c_idx("ca"): ca1,
        reg.c_idx("rate_fast"): rf1,
        reg.c_idx("m_local"): ml1,
    }
    h_taus = p.hidden_cell_tau_ms
    drive = float(p.hidden_cell_drive_gain) * (ga1 - gg1)
    for k in range(int(cfg.channels.cell_hidden)):
        idx = reg.c_idx(f"cell_h_{k}")
        hk0 = cc[..., idx]
        tau_h = float(h_taus[k])
        updates[idx] = hk0 * math.exp(-dt / tau_h) + drive

    cols = [updates.get(i, cc[..., i]).unsqueeze(-1) for i in range(reg.n_cell)]
    state.cell_ch = torch.cat(cols, dim=-1)

    slot = int(state.tick) % int(state.spike_ring.shape[1])
    if torch.is_grad_enabled() and spike_out.requires_grad:
        slot_t = torch.tensor([slot], dtype=torch.long, device=state.device)
        state.spike_ring = state.spike_ring.index_copy(1, slot_t, spike_out.unsqueeze(1))
    else:
        state.spike_ring[:, slot, :] = spike_out
    state.spike_now = spike_out
    return spike_out


def sample_background_conductances(
    cfg: MicrocircuitConfig, B: int, N: int, device: torch.device, dtype: torch.dtype, rng: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    """External Poisson bombardment representing unmodeled cortex outside the slice.

    Drawn on CPU with owned generator (checkpointable, device-consistent) and moved to device.
    """
    bg = cfg.background
    if not bg.enabled:
        z = torch.zeros((B, N), device=device, dtype=dtype)
        return z, z.clone()
    dt = float(cfg.plant.dt_ms)
    lam_e = float(bg.ext_e_hz) * dt / 1000.0
    lam_i = float(bg.ext_i_hz) * dt / 1000.0
    shape = (B, N)
    rate_e = torch.full(shape, lam_e, dtype=torch.float32)
    rate_i = torch.full(shape, lam_i, dtype=torch.float32)
    k_e = torch.poisson(rate_e, generator=rng.torch).to(device=device, dtype=dtype)
    k_i = torch.poisson(rate_i, generator=rng.torch).to(device=device, dtype=dtype)
    return k_e * float(bg.q_bg_e), k_i * float(bg.q_bg_i)
