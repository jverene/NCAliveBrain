"""Local synaptic weight plasticity, eligibility traces, and homeostatic bounds.

Time-scale split (matches PRD §8.4 medium cadence; documented in docs/STEP_ORDER.md):
- Every fast step (regardless of plasticity toggle, pure bookkeeping): synapse `age`,
  and `last_active` when presynaptic/postsynaptic activity exceeds threshold.
- Every `plasticity_interval` fast steps WHEN plasticity is enabled (stage 5, after
  environment feedback of that step is available): first update eligibility trace
  `e <- gamma_e * e + (1 - gamma_e) * trace` with `gamma_e = eligibility_decay` per
  plasticity tick, then update weights `w <- clamp(w + lr * e * M_target - decay * w)`
  with per-update delta clamp, weight bounds, and per-postsynaptic L1 homeostatic cap.
When plasticity is disabled, `weight`, `eligibility`, and `structural_strength` are
bit-identical before and after stepping (`structural_strength` is owned by structural
engine and only updates when structural plasticity is enabled).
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
        if p.trace_form == "pre":
            inst = pre
        else:
            inst = pre * post
        e_new = gamma * synapses.eligibility + (1.0 - gamma) * inst
        return synapses.replace(eligibility=e_new)

    def apply_weight_update(
        self,
        synapses: SynapseState,
        modulator: torch.Tensor,
        lifetime_step: int,
        events: EventBus | None = None,
        global_signal: float | None = None,
    ) -> tuple[SynapseState, dict[str, Any]]:
        """modulator is a per-target-cell tensor [n_slots] (or scalar tensor)."""
        p = self.cfg.plasticity
        if len(synapses) == 0:
            return synapses, {"weight_delta_mean": 0.0, "weight_delta_abs_max": 0.0, "weights_changed": 0}

        if p.modulator == "global":
            g_val = float(global_signal) if global_signal is not None else float(modulator.flatten()[0].item())
            m_edge = torch.full_like(synapses.weight, g_val)
        else:
            m_edge = modulator[synapses.target]

        delta = (p.lr * synapses.eligibility * m_edge - p.decay * synapses.weight).clamp(
            -p.max_weight_delta, p.max_weight_delta
        )
        w_new = (synapses.weight + delta).clamp(p.w_min, p.w_max)

        if p.max_in_weight_sum > 0:
            # Per-postsynaptic target L1 norm cap, computed sparsely via index_add
            min_target = int(synapses.target.max().item()) + 1
            abs_sum = torch.zeros(min_target, dtype=w_new.dtype, device=w_new.device)
            abs_sum = torch.index_add(abs_sum, 0, synapses.target, w_new.abs())
            target_sum = abs_sum[synapses.target]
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

        new_syn = synapses.replace(weight=w_new)

        if events is not None and max_abs >= p.large_weight_change_threshold:
            big_idx = torch.nonzero(abs_d >= p.large_weight_change_threshold, as_tuple=False).squeeze(-1)
            n_big = int(big_idx.numel())
            sample = big_idx[: events.sample_limit]
            src_s = new_syn.source[sample].tolist()
            tgt_s = new_syn.target[sample].tolist()
            old_w = new_syn.weight[sample].sub(actual_delta[sample]).tolist()
            new_w = new_syn.weight[sample].tolist()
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
                    "new_weights_sample": [round(float(x), 5) for x in new_w],
                    "lr": p.lr,
                    "decay": p.decay,
                },
            )

        stats = {
            "weight_delta_mean": mean_abs,
            "weight_delta_abs_max": max_abs,
            "weights_changed": changed,
            "mean_abs_delta": mean_abs,
        }
        return new_syn, stats
