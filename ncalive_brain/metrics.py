"""Quantitative activity, structure, learning, perturbation, and health metrics."""

from __future__ import annotations

import time
from collections import deque
from typing import Any

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ncalive_brain.state import CellState, SynapseState


class MetricsCollector:
    def __init__(self, num_regions: int, max_cells: int, history_size: int = 2000, window_steps: int = 1000):
        self.num_regions = num_regions
        self.max_cells = max_cells
        self.history: deque[dict[str, Any]] = deque(maxlen=history_size)
        self.window_steps = window_steps
        self._task_window: deque[tuple[int, float, float, int]] = deque()
        self._loss_sum = 0.0
        self._correct_sum = 0.0
        self._task_samples = 0
        self._task_steps_counted = 0
        self._ema_act: torch.Tensor | None = None
        self._ema_mean_act = 0.0
        self.cumulative_created = 0
        self.cumulative_pruned = 0
        self._last_struct_created = 0
        self._last_struct_pruned = 0
        self._last_struct_step = 0
        self.last_weight_delta_mean = 0.0
        self.last_weight_delta_abs_max = 0.0
        self.last_step_timings_ms: dict[str, float] = {}
        self.steps_per_second_ema = 0.0
        self.checkpoint_duration_ms = 0.0
        self.latest: dict[str, Any] = {}
        self.latest_task_eval: dict[str, Any] | None = None

    def update_ema_activity(self, activation: torch.Tensor, alive: torch.Tensor, decay: float = 0.95) -> None:
        a = torch.where(alive, activation, torch.zeros_like(activation))
        if self._ema_act is None or self._ema_act.shape[0] != a.shape[0]:
            self._ema_act = a.clone()
        else:
            self._ema_act = self._ema_act * decay + a * (1.0 - decay)

    def record_task_sample(self, step: int, loss: float, correct: float, counted: bool = True) -> None:
        if not counted:
            return
        self._task_window.append((int(step), float(loss), float(correct), 1))
        cutoff = int(step) - self.window_steps
        while self._task_window and self._task_window[0][0] < cutoff:
            self._task_window.popleft()
        self._loss_sum += float(loss)
        self._correct_sum += float(correct)
        self._task_samples += 1

    def task_metrics(self, chance_level: float = 0.5) -> dict[str, float]:
        n = len(self._task_window)
        if n == 0:
            return {
                "task_loss_rolling": 0.0,
                "task_accuracy_rolling": 0.0,
                "task_reward_rolling": 0.0,
                "task_samples": 0,
                "task_accuracy_lifetime": 0.0,
                "task_loss_lifetime": 0.0,
                "chance_level": chance_level,
            }
        losses = [x[1] for x in self._task_window]
        corr = [x[2] for x in self._task_window]
        acc = sum(corr) / n
        mean_loss = sum(losses) / n
        return {
            "task_loss_rolling": mean_loss,
            "task_accuracy_rolling": acc,
            "task_reward_rolling": 1.0 - mean_loss,
            "task_samples": n,
            "task_accuracy_lifetime": self._correct_sum / max(self._task_samples, 1),
            "task_loss_lifetime": self._loss_sum / max(self._task_samples, 1),
            "chance_level": chance_level,
        }

    def activity_metrics(self, cells: CellState, activation_threshold: float = 0.2) -> dict[str, Any]:
        n = cells.n_allocated
        alive = cells.alive[:n]
        act = cells.activation[:n]
        alpha = cells.alpha[:n]
        hid = cells.hidden[:n]
        n_alive = int(alive.sum().item())
        nonfinite = int((~torch.isfinite(act)).sum().item() + (~torch.isfinite(hid)).sum().item())
        if n_alive == 0:
            return {
                "mean_activation": 0.0,
                "var_activation": 0.0,
                "mean_abs_activation": 0.0,
                "frac_active": 0.0,
                "alpha_mean": 0.0,
                "hidden_l2": 0.0,
                "nonfinite_values": nonfinite,
                "regional_activity": [0.0] * self.num_regions,
                "regional_activity_abs": [0.0] * self.num_regions,
                "synchrony": 0.0,
                "alive_cells": 0,
                "active_cells": 0,
            }
        act_alive = act[alive]
        mean_a = float(act_alive.mean().item())
        var_a = float(act_alive.var(unbiased=False).item()) if n_alive > 1 else 0.0
        abs_act = act_alive.abs()
        reg_act = torch.zeros(self.num_regions, dtype=act.dtype, device=act.device)
        reg_cnt = torch.zeros(self.num_regions, dtype=act.dtype, device=act.device)
        reg_abs = torch.zeros(self.num_regions, dtype=act.dtype, device=act.device)
        reg_ids = cells.region_id[:n][alive].clamp(0, self.num_regions - 1)
        reg_act.index_add_(0, reg_ids, act_alive)
        reg_abs.index_add_(0, reg_ids, act_alive.abs())
        reg_cnt.index_add_(0, reg_ids, torch.ones_like(act_alive))
        reg_mean = torch.where(reg_cnt > 0, reg_act / reg_cnt.clamp(min=1), torch.zeros_like(reg_act))
        reg_abs_mean = torch.where(reg_cnt > 0, reg_abs / reg_cnt.clamp(min=1), torch.zeros_like(reg_abs))
        if self._ema_act is not None:
            ema_alive = self._ema_act[:n][alive]
            mean_ema = ema_alive.mean()
            # Bounded mean-field synchrony: fraction of total variance explained by common mode
            total_var = float(ema_alive.var(unbiased=False).item())
            common_var = float(mean_ema * mean_ema)
            synchrony = common_var / (common_var + total_var + 1e-8)
        else:
            synchrony = 0.0
        return {
            "mean_activation": mean_a,
            "var_activation": var_a,
            "mean_abs_activation": float(abs_act.mean().item()),
            "frac_active": float((act_alive.abs() > activation_threshold).float().mean().item()),
            "alpha_mean": float(alpha[alive].mean().item()),
            "hidden_l2": float(hid[alive].norm(dim=-1).mean().item()),
            "nonfinite_values": nonfinite,
            "regional_activity": [round(float(x), 5) for x in reg_mean.tolist()],
            "regional_activity_abs": [round(float(x), 5) for x in reg_abs_mean.tolist()],
            "synchrony": round(synchrony, 5),
            "alive_cells": n_alive,
            "active_cells": int((act_alive.abs() > activation_threshold).sum().item()),
        }

    def structure_metrics(
        self,
        cells: CellState,
        synapses: SynapseState,
        step: int,
        compute_components: bool = True,
    ) -> dict[str, Any]:
        n = cells.n_allocated
        r = self.num_regions
        alive = cells.alive[:n]
        reg_counts = torch.bincount(cells.region_id[:n][alive], minlength=r).tolist()
        out: dict[str, Any] = {
            "cells_by_region": [int(x) for x in reg_counts],
            "synapse_count": int(len(synapses)),
        }
        if len(synapses) == 0:
            out.update(
                {
                    "synapses_by_region_pair": [0] * (r * r),
                    "in_degree_mean": 0.0,
                    "in_degree_std": 0.0,
                    "in_degree_max": 0,
                    "out_degree_mean": 0.0,
                    "out_degree_std": 0.0,
                    "out_degree_max": 0,
                    "connected_components": int(alive.sum().item()),
                    "total_wiring_length": 0.0,
                    "mean_wiring_length": 0.0,
                    "weight_mean": 0.0,
                    "weight_std": 0.0,
                    "weight_abs_mean": 0.0,
                    "weight_min": 0.0,
                    "weight_max": 0.0,
                    "regional_projection_strength": [0.0] * (r * r),
                }
            )
        else:
            src = synapses.source
            tgt = synapses.target
            w = synapses.weight
            in_deg = torch.bincount(tgt, minlength=n).float()
            out_deg = torch.bincount(src, minlength=n).float()
            alive_in = in_deg[alive]
            alive_out = out_deg[alive]
            s_reg = cells.region_id[src].clamp(0, r - 1)
            t_reg = cells.region_id[tgt].clamp(0, r - 1)
            pair_idx = s_reg * r + t_reg
            pair_counts = torch.bincount(pair_idx, minlength=r * r)
            pair_wsum = torch.zeros(r * r, dtype=w.dtype, device=w.device).index_add_(0, pair_idx, w)
            pos = cells.position
            lengths = (pos[tgt] - pos[src]).norm(dim=-1)
            out.update(
                {
                    "synapses_by_region_pair": [int(x) for x in pair_counts.tolist()],
                    "in_degree_mean": float(alive_in.mean().item()),
                    "in_degree_std": float(alive_in.std(unbiased=False).item()),
                    "in_degree_max": int(alive_in.max().item()),
                    "out_degree_mean": float(alive_out.mean().item()),
                    "out_degree_std": float(alive_out.std(unbiased=False).item()),
                    "out_degree_max": int(alive_out.max().item()),
                    "total_wiring_length": float(lengths.sum().item()),
                    "mean_wiring_length": float(lengths.mean().item()),
                    "weight_mean": float(w.mean().item()),
                    "weight_std": float(w.std(unbiased=False).item()),
                    "weight_abs_mean": float(w.abs().mean().item()),
                    "weight_min": float(w.min().item()),
                    "weight_max": float(w.max().item()),
                    "regional_projection_strength": [round(float(x), 4) for x in pair_wsum.tolist()],
                }
            )
            if compute_components:
                n_alloc = int(n)
                src_np = src.detach().cpu().numpy()
                tgt_np = tgt.detach().cpu().numpy()
                data = np.ones(len(src_np), dtype=np.int8)
                # Sparse CSR (O(N + E) storage), never a dense adjacency matrix
                mat = csr_matrix((data, (src_np, tgt_np)), shape=(n_alloc, n_alloc))
                n_comp, _ = connected_components(mat, directed=False)
                dead_count = n_alloc - int(alive.sum().item())
                out["connected_components"] = int(n_comp - dead_count)
            else:
                out["connected_components"] = -1

        dt = max(int(step) - self._last_struct_step, 1)
        out["synapse_creation_rate_per_1k_steps"] = (
            (self.cumulative_created - self._last_struct_created) / dt * 1000.0
        )
        out["synapse_pruning_rate_per_1k_steps"] = (
            (self.cumulative_pruned - self._last_struct_pruned) / dt * 1000.0
        )
        self._last_struct_step = int(step)
        self._last_struct_created = self.cumulative_created
        self._last_struct_pruned = self.cumulative_pruned
        out["synapses_created_total"] = self.cumulative_created
        out["synapses_pruned_total"] = self.cumulative_pruned
        out["weight_delta_mean"] = self.last_weight_delta_mean
        out["weight_delta_abs_max"] = self.last_weight_delta_abs_max
        return out

    def tensor_memory_mb(self, tensors: list[torch.Tensor]) -> float:
        total = sum(t.numel() * t.element_size() for t in tensors if t is not None)
        return total / (1024.0 * 1024.0)

    def state_dict(self) -> dict[str, Any]:
        return {
            "cumulative_created": self.cumulative_created,
            "cumulative_pruned": self.cumulative_pruned,
            "loss_sum": self._loss_sum,
            "correct_sum": self._correct_sum,
            "task_samples": self._task_samples,
            "task_window": list(self._task_window)[-2000:],
            "latest_task_eval": self.latest_task_eval,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cumulative_created = int(state["cumulative_created"])
        self.cumulative_pruned = int(state["cumulative_pruned"])
        self._loss_sum = float(state["loss_sum"])
        self._correct_sum = float(state["correct_sum"])
        self._task_samples = int(state["task_samples"])
        self._task_window = deque(state["task_window"], maxlen=10000)
        self.latest_task_eval = state.get("latest_task_eval")
