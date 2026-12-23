"""Online gradient updates to shared NCA parameters via truncated BPTT.

Runs ONLY on the canonical organism when `learner.enabled` is true (and toggle
`online_learning_enabled` is on). Never resets organism state. Windows truncate at
`tbptt_steps` fast steps and are force-flushed before topology changes (structural
rewiring / development / lesions) and before checkpoint serialization, so a
checkpoint always contains a clean detached state with an empty pending window.
Detaching at a boundary preserves exact tensor values.
"""

from __future__ import annotations

from typing import Any

import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.state import CellState, SynapseState


class OnlineLearner:
    def __init__(self, cfg: BrainConfig, rule: torch.nn.Module, device: torch.device):
        self.cfg = cfg
        self.rule = rule
        self.device = device
        self.params = list(self.rule.parameters())
        self.optimizer = torch.optim.Adam(
            self.params,
            lr=cfg.learner.lr,
            weight_decay=cfg.learner.weight_decay,
        )
        self.anchor_params = [p.detach().clone() for p in self.params]
        self.window_losses: list[torch.Tensor] = []
        self.steps_in_window = 0
        self.updates_total = 0
        self.last_grad_norm = 0.0
        self.last_window_loss = 0.0
        self.last_retention_loss = 0.0

    def reset_window(self) -> None:
        self.window_losses = []
        self.steps_in_window = 0

    def step_window(
        self,
        loss_tensor: torch.Tensor | None,
        lifetime_step: int,
        cells: CellState,
        synapses: SynapseState,
        events: EventBus | None = None,
        force_flush: bool = False,
    ) -> dict[str, Any]:
        """Record this step's loss (if any) and flush/backward if window boundary reached.

        Must be called within the autograd-enabled context of the canonical step (not
        inside torch.no_grad()). Returns summary info; `flushed` indicates whether
        detach happened this step (runtime relies on that).
        """
        self.steps_in_window += 1
        if loss_tensor is not None:
            self.window_losses.append(loss_tensor)

        should_flush = force_flush or (self.steps_in_window >= int(self.cfg.learner.tbptt_steps))
        info: dict[str, Any] = {"flushed": False, "did_update": False}
        if not should_flush:
            return info

        info.update(self.flush(lifetime_step, cells, synapses, events))
        return info

    def flush(
        self,
        lifetime_step: int,
        cells: CellState,
        synapses: SynapseState,
        events: EventBus | None = None,
    ) -> dict[str, Any]:
        l_cfg = self.cfg.learner
        did_update = False
        mean_loss = 0.0
        grad_norm = 0.0
        ret_val = 0.0

        if self.steps_in_window > 0 and len(self.window_losses) > 0:
            scalars = [l.mean() for l in self.window_losses]
            mean_loss_t = torch.stack(scalars).mean()

            ret_loss = torch.zeros((), dtype=mean_loss_t.dtype, device=mean_loss_t.device)
            if l_cfg.retention_lambda > 0:
                for p, a in zip(self.params, self.anchor_params):
                    ret_loss = ret_loss + (p - a).pow(2).sum()
                ret_loss = ret_loss * l_cfg.retention_lambda

            total = mean_loss_t + ret_loss
            ret_val = float(ret_loss.detach().item())
            mean_loss = float(mean_loss_t.detach().item())

            self.optimizer.zero_grad(set_to_none=True)
            if bool(torch.isfinite(total).item()):
                total.backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, l_cfg.grad_clip).detach().item())
                if bool(torch.isfinite(torch.tensor(grad_norm))):
                    self.optimizer.step()
                    did_update = True
                    self.updates_total += 1
                    with torch.no_grad():
                        for a, p in zip(self.anchor_params, self.params):
                            a.mul_(l_cfg.anchor_decay).add_(p.detach(), alpha=1.0 - l_cfg.anchor_decay)
                else:
                    self.optimizer.zero_grad(set_to_none=True)
                    if events is not None:
                        events.emit(lifetime_step, "numerical_warning", "non_finite_gradient", values={"grad_norm": grad_norm})
            else:
                self.optimizer.zero_grad(set_to_none=True)
                if events is not None:
                    events.emit(lifetime_step, "numerical_warning", "non_finite_loss", values={"window_loss": mean_loss})

        # Always detach organism tensors at window truncation, preserving values exactly
        cells.detach()
        synapses.detach()
        self.reset_window()
        self.last_grad_norm = grad_norm if did_update else self.last_grad_norm
        self.last_window_loss = mean_loss
        self.last_retention_loss = ret_val
        return {
            "flushed": True,
            "did_update": did_update,
            "mean_window_loss": mean_loss,
            "grad_norm": grad_norm,
            "retention_loss": ret_val,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "optimizer": self.optimizer.state_dict(),
            "anchor_params": [a.detach().cpu() for a in self.anchor_params],
            "steps_in_window": self.steps_in_window,
            "updates_total": self.updates_total,
            "last_grad_norm": self.last_grad_norm,
            "last_window_loss": self.last_window_loss,
            "last_retention_loss": self.last_retention_loss,
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
        import copy

        # Deep-copy so restored runtime never aliases tensors inside a saved snapshot payload
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
        for st in self.optimizer.state.values():
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(device)
        self.anchor_params = [a.to(device=device).clone() for a in state["anchor_params"]]
        self.steps_in_window = int(state["steps_in_window"])
        self.updates_total = int(state["updates_total"])
        self.last_grad_norm = float(state["last_grad_norm"])
        self.last_window_loss = float(state["last_window_loss"])
        self.last_retention_loss = float(state["last_retention_loss"])
        self.window_losses = []
        self.steps_in_window = 0  # checkpoint boundary is a truncation boundary
