"""Differentiable BPTT meta-training helpers and high-level functional objectives.

Training and runtime share MicrocircuitEngine.step_one. During BPTT we install a
differentiable decay-rate vector computed from f_theta's log_tau parameter and let
materialize_rows + commit_lazy_rows operate on touched rows via out-of-place index_copy.
At frozen tau this executes the exact runtime lazy materialization formula, while
dL/d(log_tau) flows through exp(-elapsed_ms * rate) and saved activations per tick scale
as O(B * K_touched * C_edge) rather than O(B * E * C_edge).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.nn.functional as F

from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.plasticity import LocalRuleInterface
from ncalive_brain.microcircuit.state import MicrocircuitState


def _find_log_tau_param(rule: LocalRuleInterface) -> torch.Tensor | None:
    net = None
    if hasattr(rule, "model"):
        net = getattr(rule, "model")
    elif hasattr(rule, "residual") and hasattr(rule.residual, "model"):
        net = rule.residual.model
    if net is not None and hasattr(net, "log_tau"):
        return net.log_tau
    return None


def build_differentiable_decay_rates(rule: LocalRuleInterface, state: MicrocircuitState) -> torch.Tensor:
    rates = state.fixed_decay_rate.to(device=state.device, dtype=state.dtype).clone()
    log_tau = _find_log_tau_param(rule)
    lat_idx = state.reg.latent_indices
    if log_tau is not None and len(lat_idx) > 0 and log_tau.numel() == len(lat_idx):
        eff_tau = log_tau.exp().to(device=state.device, dtype=state.dtype) * state.tau_factor.to(
            device=state.device, dtype=state.dtype
        )
        lat_rates = 1.0 / eff_tau
        idx_t = torch.tensor(lat_idx, dtype=torch.long, device=state.device)
        rates = rates.index_copy(0, idx_t, lat_rates)
    return rates


@contextmanager
def differentiable_tau_rates(engine: MicrocircuitEngine) -> Iterator[torch.Tensor]:
    st = engine.state
    rates = build_differentiable_decay_rates(engine.rule, st)
    prev = st._decay_rates_override
    st._decay_rates_override = rates
    try:
        yield rates
    finally:
        st._decay_rates_override = prev


def tbptt_detach(engine: MicrocircuitEngine) -> None:
    st = engine.state
    st.cell_ch = st.cell_ch.detach()
    st.edge_ch = st.edge_ch.detach()
    st.edge_last_t = st.edge_last_t.detach()
    st.spike_ring = st.spike_ring.detach()
    st.spike_now = st.spike_now.detach()
    st.m_env = st.m_env.detach()
    engine.stim_buffer = engine.stim_buffer.detach()


def rollout_window(
    engine: MicrocircuitEngine,
    n_ticks: int,
    surrogate: bool = True,
    surrogate_temp: float = 2.0,
    readout_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run n_ticks under differentiable lazy dynamics and stack (spikes [T,B,N], v [T,B,N]).

    Engine tensor attributes are rebound functionally across ticks; caller decides when
    to call tbptt_detach(engine) between windows.
    """
    spk_list = []
    v_list = []
    v_idx = engine.reg.c_idx("v")
    with differentiable_tau_rates(engine):
        for _ in range(int(n_ticks)):
            spk = engine.step_one(surrogate=surrogate, surrogate_temp=surrogate_temp)
            spk_list.append(spk)
            v_list.append(engine.state.cell_ch[..., v_idx])
    return torch.stack(spk_list, dim=0), torch.stack(v_list, dim=0)


def functional_objective_loss(
    spike_stack: torch.Tensor,
    v_stack: torch.Tensor,
    state: MicrocircuitState,
    target_rate_hz: torch.Tensor,
    readout_mask: torch.Tensor,
    w_task: float = 1.0,
    w_rate: float = 0.1,
    w_energy: float = 0.01,
    min_mean_rate_hz: float = 0.5,
    max_mean_rate_hz: float = 20.0,
    task_loss_mask: torch.Tensor | None = None,
    bin_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """High-level functional objective ONLY (never teacher Delta-s or eligibility targets).

    - loss_task: MSE in Hz^2 between readout population mean firing rate (Hz) and
      target_rate_hz ([T_win, B] in Hz). If task_loss_mask ([T_win] or [T_win, B]) is given,
      squared error is averaged over masked entries only (e.g. pre-outcome anticipation
      ticks of scored trials), so target outside scored windows never forces silence.
    - loss_rate: hinge penalty keeping mean population rate inside
      [min_mean_rate_hz, max_mean_rate_hz] (bounded stable activity).
    - loss_energy: mean squared synaptic strength channels (bounded energy/resource use;
      s_* do not decay between touches so stored value equals materialized value).
    """
    dt_ms = float(state.cfg.plant.dt_ms)
    pred_rate_hz = spike_stack[:, :, readout_mask].mean(dim=-1) * (1000.0 / dt_ms)
    tgt = target_rate_hz.to(device=pred_rate_hz.device, dtype=pred_rate_hz.dtype)
    if bin_ids is not None:
        # Segment mean-rate MSE: average firing rate (Hz) over each segment of ticks labelled by
        # bin_ids [T_win] (non-negative integer segment ids; -1 = ignore), compared to segment mean target rate.
        # Avoids 1-ms Bernoulli spike quantization noise dominating objective variance.
        bids = bin_ids.to(device=pred_rate_hz.device, dtype=torch.long).reshape(-1)
        if bids.numel() != pred_rate_hz.shape[0]:
            raise ValueError("bin_ids length must match T_win")
        valid = bids >= 0
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if v_idx.numel() == 0:
            loss_task = (pred_rate_hz * 0.0).mean()
        else:
            seg_t = bids[v_idx]
            Bn = int(pred_rate_hz.shape[1])
            n_seg = int(seg_t.max().detach().item()) + 1
            vals_p = pred_rate_hz[v_idx, :]  # [Nv, B]
            vals_t = tgt[v_idx, :]
            b_grid = torch.arange(Bn, device=pred_rate_hz.device, dtype=torch.long).unsqueeze(0).expand(len(v_idx), -1)
            flat_idx = (seg_t.unsqueeze(1) * Bn + b_grid).reshape(-1)
            sum_p = pred_rate_hz.new_zeros(n_seg * Bn).index_add(0, flat_idx, vals_p.reshape(-1)).view(n_seg, Bn)
            sum_t = pred_rate_hz.new_zeros(n_seg * Bn).index_add(0, flat_idx, vals_t.reshape(-1)).view(n_seg, Bn)
            cnt = pred_rate_hz.new_zeros(n_seg * Bn).index_add(0, flat_idx, torch.ones_like(vals_p).reshape(-1)).view(n_seg, Bn).clamp(min=1.0)
            loss_task = ((sum_p - sum_t) / cnt).pow(2).mean()
    else:
        sq = (pred_rate_hz - tgt).pow(2)
        if task_loss_mask is None:
            loss_task = sq.mean()
        else:
            m = task_loss_mask.to(device=sq.device, dtype=sq.dtype)
            if m.dim() == 1:
                m = m.unsqueeze(1).expand_as(sq)
            loss_task = (sq * m).sum() / m.sum().clamp(min=1.0)

    rate_hz = spike_stack.mean(dim=(0, 2)) * (1000.0 / dt_ms)
    loss_rate = (
        F.relu(rate_hz - float(max_mean_rate_hz)).pow(2)
        + F.relu(float(min_mean_rate_hz) - rate_hz).pow(2)
    ).mean()

    s_vals = state.edge_ch[..., state.reg.strength_indices]
    loss_energy = (s_vals * s_vals).mean()

    total = float(w_task) * loss_task + float(w_rate) * loss_rate + float(w_energy) * loss_energy
    parts = {
        "loss_total": float(total.detach().item()),
        "loss_task": float(loss_task.detach().item()),
        "loss_rate": float(loss_rate.detach().item()),
        "loss_energy": float(loss_energy.detach().item()),
        "mean_rate_hz": float(rate_hz.mean().detach().item()),
    }
    return total, parts


def training_signal_description(w_task: float, w_rate: float, w_energy: float, min_hz: float, max_hz: float) -> str:
    return (
        f"functional_objective: {w_task}*MSE_hz2(readout_mean_rate_hz, target_rate_hz, optional mask) "
        f"+ {w_rate}*hinge(rate_hz outside [{min_hz}, {max_hz}])^2 + {w_energy}*mean(s_*^2); "
        "f_theta frozen at test, no teacher Delta-s or trace targets"
    )
