"""Synaptic weight plasticity: local RLS readout learning and three-factor traces.

Cadence and scope (documented in docs/STEP_ORDER.md and docs/DESIGN_DECISIONS.md):
- Every fast step (regardless of plasticity toggle, pure bookkeeping): synapse `age`
  and `last_active` update in `update_bookkeeping`.
- Every `plasticity_interval` fast steps WHEN plasticity is enabled (stage 5, after
  environment feedback of step s):
  * Eligibility traces update on all synapses: `e <- gamma_e * e + (1 - gamma_e) * trace`.
  * Readout synapses (those targeting an output port cell) use local per-neuron
    Recursive Least Squares (RLS / FORCE-style) when `readout_rls_enabled` and task
    feedback has targets and `loss_active` is True. Each output neuron j keeps a small
    local covariance `P_j` over its own incoming synapses (+1 bias coordinate), never
    an N x N matrix. `rls_P` has shape [J, max_in_degree + 1, max_in_degree + 1] where
    J = total output port neurons (bounded by output channels * ports_per_channel).
    If structural rewiring changes the incoming edge set of neuron j, row P_j is reset
    to a diagonal prior (`rls_prior_p`) and `P` adapts to the new input set.
  * Non-output synapses use three-factor updates `lr * e * M_target - decay * w`.
  * Optional homeostatic L1 incoming weight cap applies when `max_in_weight_sum > 0`.

When plasticity is disabled, `weight` and `eligibility` remain bit-identical (and RLS
covariance/bias do not update). `structural_strength` is owned by structural engine.
"""

from __future__ import annotations

from typing import Any

import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.state import SynapseState


class PlasticityEngine:
    def __init__(self, cfg: BrainConfig):
        self.cfg = cfg
        # RLS local readout state (lazily initialized for a given task port layout)
        self.rls_initialized = False
        self.rls_P: torch.Tensor | None = None
        self.rls_bias: torch.Tensor | None = None
        self.rls_edge_ids: torch.Tensor | None = None
        self.rls_out_cells: torch.Tensor | None = None
        self.rls_out_channel: torch.Tensor | None = None
        self._sort_tgt_ref: torch.Tensor | None = None
        self._sort_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    # ------------------------------------------------------------ RLS readout state

    def reset_rls_state(self) -> None:
        self.rls_initialized = False
        self.rls_P = None
        self.rls_bias = None
        self.rls_edge_ids = None
        self.rls_out_cells = None
        self.rls_out_channel = None

    def _ensure_rls_layout(self, out_port_groups: torch.Tensor, device: torch.device, dtype: torch.dtype) -> None:
        c_out, p = int(out_port_groups.shape[0]), int(out_port_groups.shape[1])
        flat_cells = out_port_groups.reshape(-1).to(device=device, dtype=torch.long)
        flat_ch = torch.arange(c_out, device=device, dtype=torch.long).repeat_interleave(p)
        if (
            self.rls_initialized
            and self.rls_out_cells is not None
            and self.rls_out_cells.shape == flat_cells.shape
            and bool(torch.equal(self.rls_out_cells, flat_cells))
        ):
            return
        J = int(flat_cells.numel())
        D = int(self.cfg.budgets.max_in_degree) + 1
        self.rls_out_cells = flat_cells
        self.rls_out_channel = flat_ch
        self.rls_P = torch.eye(D, dtype=dtype, device=device).unsqueeze(0).repeat(J, 1, 1) * self.cfg.plasticity.rls_prior_p
        self.rls_bias = torch.zeros(J, dtype=dtype, device=device)
        self.rls_edge_ids = torch.full((J, D - 1), -1, dtype=torch.long, device=device)
        self.rls_initialized = True

    def _sync_rls_edges(self, synapses: SynapseState, n_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized incoming edge index lookup per output neuron; resets P on edge-set changes."""
        tgt = synapses.target
        E = len(synapses)
        max_in = int(self.cfg.budgets.max_in_degree)
        # Topology targets tensor is replaced (never mutated in place) on structural edits;
        # cache sort order by holding a strong reference to the tensor object.
        if self._sort_tgt_ref is not tgt or self._sort_cache is None:
            t_sorted, order = torch.sort(tgt, stable=True)
            starts = torch.searchsorted(t_sorted, self.rls_out_cells)
            ends = torch.searchsorted(t_sorted, self.rls_out_cells + 1)
            self._sort_tgt_ref = tgt
            self._sort_cache = (t_sorted, order, starts, ends)
        _, order, starts, ends = self._sort_cache
        counts = (ends - starts).clamp(min=0, max=max_in)
        slots = torch.arange(max_in, device=tgt.device, dtype=torch.long).unsqueeze(0)
        valid_slots = slots < counts.unsqueeze(1)
        if E > 0:
            gather_idx = (starts.unsqueeze(1) + slots).clamp(min=0, max=E - 1)
            new_eids = torch.where(valid_slots, order[gather_idx], torch.full_like(gather_idx, -1))
        else:
            new_eids = torch.full((len(self.rls_out_cells), max_in), -1, dtype=torch.long, device=tgt.device)

        changed = (new_eids != self.rls_edge_ids).any(dim=1)
        if bool(changed.any()):
            J = int(self.rls_out_cells.numel())
            D = max_in + 1
            eye = torch.eye(D, dtype=self.rls_P.dtype, device=tgt.device) * self.cfg.plasticity.rls_prior_p
            self.rls_P = torch.where(changed.view(J, 1, 1), eye.unsqueeze(0).expand(J, D, D), self.rls_P)
        self.rls_edge_ids = new_eids
        return new_eids, valid_slots

    def _rls_update(
        self,
        synapses: SynapseState,
        pre_act: torch.Tensor,
        channel_targets: torch.Tensor,
        out_port_groups: torch.Tensor,
        readout_scale: float,
        n_slots: int,
    ) -> torch.Tensor:
        """One batched local RLS update on output neurons. Returns new weight tensor."""
        dtype, device = synapses.weight.dtype, synapses.weight.device
        self._ensure_rls_layout(out_port_groups, device, dtype)
        eids, valid = self._sync_rls_edges(synapses, n_slots)
        J, max_in = eids.shape
        mask_f = valid.to(dtype)
        clamped_eids = eids.clamp(min=0)

        # Features: x[:,0]=1 bias, x[:,1:] = readout_scale * a_pre(source of incoming edge)
        w_slots = synapses.weight[clamped_eids] * mask_f
        src_slots = synapses.source[clamped_eids]
        x_in = (pre_act[src_slots] * float(readout_scale)) * mask_f
        x = torch.cat([torch.ones((J, 1), dtype=dtype, device=device), x_in], dim=1)

        pred = self.rls_bias + (w_slots * x_in).sum(dim=1)
        tgt_per_row = channel_targets.to(device=device, dtype=dtype)[self.rls_out_channel]
        err = tgt_per_row - pred

        P = self.rls_P
        Px = torch.bmm(P, x.unsqueeze(-1)).squeeze(-1)
        denom = (x * Px).sum(dim=1) + self.cfg.plasticity.rls_alpha
        gain = Px / denom.clamp(min=1e-8).unsqueeze(1)

        dw_w = (gain[:, 1:] * err.unsqueeze(1)).clamp(-self.cfg.plasticity.max_weight_delta, self.cfg.plasticity.max_weight_delta) * mask_f
        dw_b = (gain[:, 0] * err).clamp(-self.cfg.plasticity.max_weight_delta, self.cfg.plasticity.max_weight_delta)
        self.rls_bias = (self.rls_bias + dw_b).clamp(self.cfg.plasticity.w_min, self.cfg.plasticity.w_max)

        # Update P = (P - gain outer Px) / alpha, masked to valid slots (including bias coordinate)
        outer = torch.bmm(gain.unsqueeze(-1), Px.unsqueeze(1))
        P_new = (P - outer) / max(float(self.cfg.plasticity.rls_alpha), 1e-8)
        row_mask = torch.cat([torch.ones((J, 1), dtype=dtype, device=device), mask_f], dim=1)
        m2 = row_mask.unsqueeze(1) * row_mask.unsqueeze(2)
        self.rls_P = P_new * m2

        # Write updated weights back to unique synapse slots (each edge has one target -> disjoint)
        flat_idx = eids[valid]
        w_new = synapses.weight.clone()
        if flat_idx.numel() > 0:
            cur_vals = w_new[flat_idx]
            new_vals = (cur_vals + dw_w[valid]).clamp(self.cfg.plasticity.w_min, self.cfg.plasticity.w_max)
            w_new[flat_idx] = new_vals
        return w_new

    # ------------------------------------------------------------ public API

    def update_bookkeeping(
        self,
        synapses: SynapseState,
        activation: torch.Tensor,
        alpha: torch.Tensor,
        lifetime_step: int,
    ) -> SynapseState:
        if len(synapses) == 0:
            return synapses
        a = activation * alpha
        pre = a[synapses.source]
        post = a[synapses.target]
        thr = self.cfg.structural.active_edge_threshold
        active_now = (pre.abs() > thr) | ((pre * post).abs() > thr)
        step_t = torch.full_like(synapses.last_active, float(lifetime_step))
        last_active = torch.where(active_now, step_t, synapses.last_active)
        age = synapses.age + 1
        return synapses.replace(age=age, last_active=last_active)

    def update_eligibility(
        self,
        synapses: SynapseState,
        activation: torch.Tensor,
        alpha: torch.Tensor,
    ) -> SynapseState:
        if len(synapses) == 0:
            return synapses
        p = self.cfg.plasticity
        a = activation * alpha
        pre = a[synapses.source]
        post = a[synapses.target]
        gamma = p.eligibility_decay
        inst = pre if p.trace_form == "pre" else (pre * post)
        e_new = gamma * synapses.eligibility + (1.0 - gamma) * inst
        return synapses.replace(eligibility=e_new)

    def apply_weight_update(
        self,
        synapses: SynapseState,
        modulator: torch.Tensor,
        lifetime_step: int,
        events: EventBus | None = None,
        global_signal: float | None = None,
        rls_context: dict[str, Any] | None = None,
    ) -> tuple[SynapseState, dict[str, Any]]:
        """Apply three-factor internal updates and (when given) local RLS readout updates.

        rls_context keys: targets [C_out], pre_act [max_cells], out_port_groups [C_out, P],
        readout_scale float (synaptic_gain * in_degree_scale), n_slots int.
        """
        p = self.cfg.plasticity
        if len(synapses) == 0:
            return synapses, {"weight_delta_mean": 0.0, "weight_delta_abs_max": 0.0, "weights_changed": 0}

        src = synapses.source
        tgt = synapses.target
        n_slots = int(rls_context["n_slots"]) if rls_context is not None else int(max(int(src.max()), int(tgt.max())) + 1)

        # Output-port synapses belong to RLS (never moved by three-factor rule or weight decay);
        # non-output synapses use the three-factor trace rule. Disjoint sets of edges.
        out_edge_mask = torch.zeros(len(synapses), dtype=torch.bool, device=synapses.weight.device)
        if p.readout_rls_enabled and rls_context is not None:
            occ = rls_context.get("output_cell_channel")
            if occ is not None:
                out_edge_mask = occ[tgt] >= 0
        elif p.readout_rls_enabled and self.rls_out_cells is not None:
            out_edge_mask = torch.isin(tgt, self.rls_out_cells)

        if p.modulator == "global":
            g_val = float(global_signal) if global_signal is not None else float(modulator.flatten()[0].item())
            m_edge = torch.full_like(synapses.weight, g_val)
        else:
            m_edge = modulator[tgt]

        decay_vec = torch.where(out_edge_mask, torch.zeros_like(synapses.weight), p.decay * synapses.weight)
        raw_internal = (p.lr * synapses.eligibility * m_edge - decay_vec).clamp(
            -p.max_weight_delta, p.max_weight_delta
        )
        delta_internal = torch.where(out_edge_mask, torch.zeros_like(raw_internal), raw_internal)
        w_internal = (synapses.weight + delta_internal).clamp(p.w_min, p.w_max)

        syn_base = synapses.replace(weight=w_internal)

        did_rls = False
        if rls_context is not None and p.readout_rls_enabled and out_edge_mask.any():
            w_rls = self._rls_update(
                syn_base,
                rls_context["pre_act"],
                rls_context["targets"],
                rls_context["out_port_groups"],
                float(rls_context["readout_scale"]),
                int(rls_context["n_slots"]),
            )
            syn_base = syn_base.replace(weight=w_rls)
            did_rls = True

        w_new = syn_base.weight
        if p.max_in_weight_sum > 0:
            min_target = int(tgt.max().item()) + 1
            abs_sum = torch.zeros(min_target, dtype=w_new.dtype, device=w_new.device)
            abs_sum = torch.index_add(abs_sum, 0, tgt, w_new.abs())
            target_sum = abs_sum[tgt]
            scale = torch.where(
                target_sum > p.max_in_weight_sum,
                p.max_in_weight_sum / target_sum.clamp(min=1e-8),
                torch.ones_like(target_sum),
            )
            w_new = (w_new * scale).clamp(p.w_min, p.w_max)

        actual_delta = w_new - synapses.weight
        abs_d = actual_delta.abs()
        mean_abs = float(abs_d.mean().item())
        max_abs = float(abs_d.max().item())
        changed = int((abs_d > 1e-12).sum().item())
        new_syn = syn_base.replace(weight=w_new)

        if events is not None and max_abs >= p.large_weight_change_threshold:
            big_idx = torch.nonzero(abs_d >= p.large_weight_change_threshold, as_tuple=False).squeeze(-1)
            n_big = int(big_idx.numel())
            sample = big_idx[: events.sample_limit]
            src_s = new_syn.source[sample].tolist()
            tgt_s = new_syn.target[sample].tolist()
            old_w = synapses.weight[sample].tolist()
            new_w_s = new_syn.weight[sample].tolist()
            events.emit(
                lifetime_step,
                "weight_change",
                "large_weight_change",
                ids={
                    "count": n_big,
                    "edges": [[int(s), int(d)] for s, d in zip(src_s, tgt_s)],
                    "cell_ids_sample": sorted(set(src_s[:32] + tgt_s[:32]))[:32],
                },
                values={
                    "n_above_threshold": n_big,
                    "threshold": p.large_weight_change_threshold,
                    "mean_abs_delta_all": mean_abs,
                    "max_abs_delta": max_abs,
                    "old_weights_sample": [round(float(x), 5) for x in old_w],
                    "new_weights_sample": [round(float(x), 5) for x in new_w_s],
                    "rls_used": did_rls,
                },
            )

        return new_syn, {
            "weight_delta_mean": mean_abs,
            "weight_delta_abs_max": max_abs,
            "weights_changed": changed,
            "mean_abs_delta": mean_abs,
            "rls_used": did_rls,
        }

    # ------------------------------------------------------------ persistence

    def state_dict(self) -> dict[str, Any]:
        if not self.rls_initialized:
            return {"rls_initialized": False}
        return {
            "rls_initialized": True,
            "rls_P": self.rls_P.detach().cpu().clone(),
            "rls_bias": self.rls_bias.detach().cpu().clone(),
            "rls_edge_ids": self.rls_edge_ids.detach().cpu().clone(),
            "rls_out_cells": self.rls_out_cells.detach().cpu().clone(),
            "rls_out_channel": self.rls_out_channel.detach().cpu().clone(),
        }

    def load_state_dict(self, state: dict[str, Any] | None, device: torch.device, dtype: torch.dtype) -> None:
        self.reset_rls_state()
        if not state or not state.get("rls_initialized", False):
            return
        self.rls_initialized = True
        self.rls_P = state["rls_P"].to(device=device, dtype=dtype).clone()
        self.rls_bias = state["rls_bias"].to(device=device, dtype=dtype).clone()
        self.rls_edge_ids = state["rls_edge_ids"].to(device=device, dtype=torch.long).clone()
        self.rls_out_cells = state["rls_out_cells"].to(device=device, dtype=torch.long).clone()
        self.rls_out_channel = state["rls_out_channel"].to(device=device, dtype=torch.long).clone()
