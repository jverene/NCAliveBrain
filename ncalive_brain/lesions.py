"""Cell and synapse lesions plus separate anatomical/functional recovery tracking."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.rng import RngBundle
from ncalive_brain.state import CellState, SynapseState


def resolve_region_id(region: str | int, region_names: list[str]) -> int:
    if isinstance(region, str):
        if region.isdigit():
            return int(region)
        if region not in region_names:
            raise ValueError(f"Unknown region {region!r}; expected one of {region_names}")
        return region_names.index(region)
    rid = int(region)
    if rid < 0 or rid >= len(region_names):
        raise ValueError(f"Region id {rid} out of range")
    return rid


def resolve_lesion_cells(
    cells: CellState, spec: dict[str, Any], region_names: list[str]
) -> torch.Tensor:
    n = cells.n_allocated
    alive = cells.alive[:n]
    mode = spec.get("mode", "sphere")
    device = cells.position.device
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    if mode == "sphere":
        center = spec.get("center")
        radius = spec.get("radius")
        if center is None or radius is None or float(radius) <= 0:
            raise ValueError("sphere lesion requires center [x,y,z] and radius > 0")
        c = torch.as_tensor(center, dtype=cells.position.dtype, device=device)
        dist = (cells.position[:n] - c).norm(dim=-1)
        mask = (dist <= float(radius)) & alive
    elif mode == "region":
        rid = resolve_region_id(spec["region"], region_names)
        mask = (cells.region_id[:n] == rid) & alive
    elif mode == "random":
        mask = alive.clone()
    else:
        raise ValueError(f"Unknown lesion mode {mode!r} for cells")
    return mask


def select_subset(indices: torch.Tensor, fraction: float, rng: RngBundle) -> torch.Tensor:
    idx_np = indices.detach().cpu().numpy()
    if len(idx_np) == 0:
        return indices
    if fraction >= 1.0:
        return indices
    k = max(1, int(round(len(idx_np) * float(fraction))))
    chosen = rng.np.choice(idx_np, size=min(k, len(idx_np)), replace=False)
    chosen.sort()
    return torch.as_tensor(chosen, dtype=indices.dtype, device=indices.device)


def apply_lesion(
    cells: CellState,
    synapses: SynapseState,
    spec: dict[str, Any],
    lifetime_step: int,
    rng: RngBundle,
    events: EventBus | None,
    cfg: BrainConfig,
) -> tuple[CellState, SynapseState, dict[str, Any]]:
    """Apply a lesion and return NEW cell/synapse containers (out-of-place).

    Caller must increment geometry_version if target == 'cells' (alive membership changed).
    Never restores any checkpoint.
    """
    region_names = cfg.geometry.region_names
    target = spec.get("target", "cells")
    mode = spec.get("mode", "sphere")
    fraction = float(spec.get("fraction", 1.0))
    if not (0.0 < fraction <= 1.0):
        raise ValueError("lesion fraction must be in (0, 1]")
    kind = spec.get("kind", "ablate")
    if kind not in ("ablate", "silence"):
        raise ValueError("lesion kind must be 'ablate' or 'silence'")

    n = cells.n_allocated
    device = cells.position.device

    if target == "cells":
        c = cells.clone(device)
        sel_mask = resolve_lesion_cells(c, spec, region_names)
        sel_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(-1)
        sel_idx = select_subset(sel_idx, fraction, rng)

        pre_edge_keys = edge_keys_sorted(synapses, cells.max_cells)
        pre_alive = int(c.alive[:n].sum().item())

        if kind == "ablate":
            c.alive[sel_idx] = False
            c.lesioned[sel_idx] = True
            c.alpha[sel_idx] = 0.0
            c.activation[sel_idx] = 0.0
            c.hidden[sel_idx] = 0.0
            c.resources[sel_idx] = 0.0
        else:
            c.lesioned[sel_idx] = True
            c.alpha[sel_idx] = 0.0

        # Remove all synapses touching ablated cells (and touching silenced cells? No:
        # silencing keeps anatomical wiring intact but presynaptic output is alpha=0).
        if kind == "ablate" and len(sel_idx) > 0 and len(synapses) > 0:
            incident = torch.isin(synapses.source, sel_idx) | torch.isin(synapses.target, sel_idx)
        else:
            incident = torch.zeros(len(synapses), dtype=torch.bool, device=device)

        lost_syn = int(incident.sum().item())
        lost_keys = np.array([], dtype=np.int64)
        syn_out = synapses
        if lost_syn > 0:
            pruned_edges = synapses.mask_select(incident)
            ps = pruned_edges.source.tolist()
            pd = pruned_edges.target.tolist()
            lost_keys = np.sort(
                (pruned_edges.source * cells.max_cells + pruned_edges.target).detach().cpu().numpy()
            )
            syn_out = synapses.mask_select(~incident)
            if events is not None:
                events.emit(
                    lifetime_step,
                    "synapse_pruning",
                    "prune_lesion",
                    ids={
                        "count": lost_syn,
                        "edges": [[int(a), int(b)] for a, b in zip(ps[:64], pd[:64])],
                    },
                    values={"pruned": lost_syn, "reason_note": "synapses incident to ablated cells"},
                )
        lost_cells = int(sel_idx.numel())
        if events is not None:
            events.emit(
                lifetime_step,
                "lesion",
                f"lesion_{kind}_cells",
                ids={"cells": sel_idx.tolist()[:256], "count": lost_cells},
                values={
                    "target": "cells",
                    "kind": kind,
                    "mode": mode,
                    "lost_cells": lost_cells,
                    "lost_synapses": lost_syn,
                    "radius": spec.get("radius"),
                    "center": spec.get("center"),
                    "region": spec.get("region"),
                    "fraction": fraction,
                },
            )

        cur_keys = edge_keys_sorted(syn_out, cells.max_cells)
        remaining_lost_keys = set_difference_sorted(pre_edge_keys, cur_keys)
        return (
            c,
            syn_out,
            {
                "target": "cells",
                "kind": kind,
                "mode": mode,
                "center": spec.get("center"),
                "radius": spec.get("radius"),
                "region": spec.get("region"),
                "fraction": fraction,
                "lost_cells": 0 if kind == "silence" else lost_cells,
                "silenced_cells": lost_cells if kind == "silence" else 0,
                "affected_cell_count": lost_cells,
                "lost_synapses": lost_syn,
                "pre_alive_cells": pre_alive,
                "post_alive_cells": int(c.alive[:n].sum().item()),
                "synapses_after_lesion": len(syn_out),
                "affected_cell_ids": sel_idx.tolist()[:5000],
            },
            remaining_lost_keys,
        )

    elif target == "synapses":
        mask = torch.zeros(len(synapses), dtype=torch.bool, device=device)
        if mode == "sphere":
            center = spec.get("center")
            radius = spec.get("radius")
            if center is None or radius is None or float(radius) <= 0:
                raise ValueError("sphere synapse lesion requires center and radius > 0")
            c_pos = torch.as_tensor(center, dtype=cells.position.dtype, device=device)
            mid = 0.5 * (cells.position[synapses.source] + cells.position[synapses.target])
            mask = (mid - c_pos).norm(dim=-1) <= float(radius)
        elif mode == "region":
            rid = resolve_region_id(spec["region"], region_names)
            mask = (cells.region_id[synapses.source] == rid) | (cells.region_id[synapses.target] == rid)
        elif mode == "between":
            if "src_region" not in spec:
                raise ValueError("between-region synapse lesion requires src_region")
            sr = resolve_region_id(spec["src_region"], region_names)
            dr = resolve_region_id(spec["dst_region"], region_names) if "dst_region" in spec and spec["dst_region"] is not None else None
            rs = cells.region_id[synapses.source]
            rt = cells.region_id[synapses.target]
            mask = (rs == sr)
            if dr is not None:
                mask = mask & (rt == dr)
        elif mode == "random":
            mask[:] = True
        else:
            raise ValueError(f"Unknown synapse lesion mode {mode!r}")

        sel = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        sel = select_subset(sel, fraction, rng)
        keep = torch.ones(len(synapses), dtype=torch.bool, device=device)
        keep[sel] = False
        lost_syn = int(sel.numel())
        syn_out = synapses.mask_select(keep)
        ps = synapses.source[sel].tolist() if lost_syn else []
        pd = synapses.target[sel].tolist() if lost_syn else []
        lost_keys = np.sort(
            (synapses.source[sel] * cells.max_cells + synapses.target[sel]).detach().cpu().numpy()
        ) if lost_syn else np.array([], dtype=np.int64)

        if events is not None:
            events.emit(
                lifetime_step,
                "lesion",
                "lesion_synapses_cut",
                ids={"count": lost_syn, "edges": [[int(a), int(b)] for a, b in zip(ps[:128], pd[:128])]},
                values={
                    "target": "synapses",
                    "mode": mode,
                    "lost_synapses": lost_syn,
                    "lost_cells": 0,
                    "radius": spec.get("radius"),
                    "center": spec.get("center"),
                    "region": spec.get("region"),
                    "src_region": spec.get("src_region"),
                    "dst_region": spec.get("dst_region"),
                    "fraction": fraction,
                },
            )
            # Also emit a synapse_pruning summary so pruning timelines include lesion cuts
            events.emit(
                lifetime_step,
                "synapse_pruning",
                "prune_lesion_cut",
                ids={
                    "count": lost_syn,
                    "edges": [[int(a), int(b)] for a, b in zip(ps[:64], pd[:64])],
                },
                values={"pruned": lost_syn, "note": "direct synaptic lesion"},
            )

        return (
            cells,
            syn_out,
            {
                "target": "synapses",
                "kind": "cut",
                "mode": mode,
                "center": spec.get("center"),
                "radius": spec.get("radius"),
                "region": spec.get("region"),
                "src_region": spec.get("src_region"),
                "dst_region": spec.get("dst_region"),
                "fraction": fraction,
                "lost_cells": 0,
                "silenced_cells": 0,
                "lost_synapses": lost_syn,
                "affected_cell_count": 0,
                "affected_cell_ids": [],
                "pre_alive_cells": int(cells.alive[:n].sum().item()),
                "post_alive_cells": int(cells.alive[:n].sum().item()),
                "synapses_after_lesion": len(syn_out),
            },
            lost_keys,
        )
    else:
        raise ValueError(f"Unknown lesion target {target!r}")


class LesionTracker:
    """Tracks pre/post-lesion structure, activity, regrowth, and functional recovery.

    Definitions (documented in docs/DESIGN_DECISIONS.md):
    - initial_post_accuracy: mean task accuracy over the first `deficit_window_steps`
      after lesion (fallback to rolling accuracy until enough samples exist).
    - immediate_functional_deficit: pre_task_accuracy - initial_post_accuracy.
    - functional recovery begins at the first step where rolling accuracy reaches
      `recovery_threshold` and stays there continuously for `sustain_steps`.
      Once observed, `functional_recovery_time_steps` stays fixed; `currently_recovered`
      keeps updating.
    - anatomical cell regrowth and synaptic reconnection are reported SEPARATELY from
      functional recovery. Checkpoints are never restored.
    """

    def __init__(
        self,
        deficit_window_steps: int = 300,
        sustain_steps: int = 100,
        recovery_fraction: float = 0.9,
    ):
        self.deficit_window_steps = int(deficit_window_steps)
        self.sustain_steps = int(sustain_steps)
        self.recovery_fraction = float(recovery_fraction)
        self.cases: list[dict[str, Any]] = []
        self._next_id = 1

    def record_lesion(
        self,
        lifetime_step: int,
        info: dict[str, Any],
        lost_keys_np: np.ndarray,
        pre_keys_np: np.ndarray,
        cells: CellState,
        synapses: SynapseState,
        task_acc: float,
        task_loss: float,
        chance_level: float,
        structural_created_total: int = 0,
    ) -> None:
        pre_keys_t = torch.as_tensor(pre_keys_np, dtype=torch.long) if len(pre_keys_np) else torch.empty(0, dtype=torch.long)
        lost_keys_t = torch.as_tensor(lost_keys_np, dtype=torch.long) if len(lost_keys_np) else torch.empty(0, dtype=torch.long)
        case = {
            "id": self._next_id,
            "applied_step": int(lifetime_step),
            "info": dict(info),
            "pre_task_accuracy": float(task_acc),
            "pre_task_loss": float(task_loss),
            "pre_mean_abs_activation": float(cells.activation[: cells.n_allocated][cells.alive[: cells.n_allocated]].abs().mean().item())
            if int(cells.alive[: cells.n_allocated].sum().item()) > 0
            else 0.0,
            "chance_level": float(chance_level),
            "pre_synapse_count": int(len(synapses)) + int(info.get("lost_synapses", 0)),  # synapses arg is post-lesion
            "pre_edge_keys": pre_keys_t,
            "lost_edge_keys": lost_keys_t,
            "window_acc_sum": 0.0,
            "window_samples": 0,
            "first_good_step": None,
            "functional_recovery_step": None,
            "currently_recovered": False,
            "recovery_threshold": max(float(chance_level), float(task_acc) * self.recovery_fraction),
            "created_at_lesion": int(structural_created_total),
        }
        cur_keys_t = torch.as_tensor(edge_keys_sorted(synapses, cells.max_cells), dtype=torch.long)
        case["_cur_keys_cache"] = cur_keys_t
        self._next_id += 1
        self.cases.append(case)

    def update_from_sample(
        self,
        lifetime_step: int,
        cells: CellState,
        synapses: SynapseState,
        recent_samples: list[tuple[int, float, float]],
        rolling_acc: float,
        rolling_loss: float,
        mean_abs_activation: float,
        structural_created_total: int,
    ) -> None:
        """recent_samples: NEW (step, loss, correct) samples since previous call (not cumulative)."""
        cur_keys_np = edge_keys_sorted(synapses, cells.max_cells)
        cur_keys_t = torch.as_tensor(cur_keys_np, dtype=torch.long) if len(cur_keys_np) else torch.empty(0, dtype=torch.long)
        n = cells.n_allocated
        alive_n = int(cells.alive[:n].sum().item())

        for case in self.cases:
            dt = int(lifetime_step) - case["applied_step"]
            if dt <= 0:
                continue
            for s_step, loss_v, corr_v in recent_samples:
                s_dt = s_step - case["applied_step"]
                if 1 <= s_dt <= self.deficit_window_steps:
                    case["window_acc_sum"] += float(corr_v)
                    case["window_samples"] += 1
            case["last_update_step"] = int(lifetime_step)
            case["current_task_accuracy"] = float(rolling_acc)
            case["current_task_loss"] = float(rolling_loss)
            case["current_mean_abs_activation"] = float(mean_abs_activation)
            case["current_alive_cells"] = alive_n
            case["current_synapse_count"] = int(len(synapses))
            case["structural_created_total_now"] = int(structural_created_total)

            threshold = case["recovery_threshold"]
            good = rolling_acc >= threshold
            case["currently_recovered"] = bool(good)
            if good:
                if case["first_good_step"] is None:
                    case["first_good_step"] = int(lifetime_step)
                sustained = int(lifetime_step) - int(case["first_good_step"])
                if sustained >= self.sustain_steps and case["functional_recovery_step"] is None:
                    case["functional_recovery_step"] = int(case["first_good_step"])
            else:
                case["first_good_step"] = None

            # Expensive exact set comparisons only on demand in summary() with cache refresh
            case["_cur_keys_cache"] = cur_keys_t

    def summary(self, lifetime_step: int, compute_connectivity: bool = True) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for case in self.cases:
            info = case["info"]
            dt = max(0, int(lifetime_step) - case["applied_step"])
            init_acc = (
                case["window_acc_sum"] / case["window_samples"]
                if case["window_samples"] > 0
                else case.get("current_task_accuracy", case["pre_task_accuracy"])
            )
            pre_acc = case["pre_task_accuracy"]
            cur_acc = case.get("current_task_accuracy", pre_acc)
            pre_abs = case["pre_mean_abs_activation"]
            cur_abs = case.get("current_mean_abs_activation", pre_abs)
            conn = {}
            if compute_connectivity and "_cur_keys_cache" in case:
                cur_keys = case["_cur_keys_cache"].numpy()
                pre_keys = case["pre_edge_keys"].numpy()
                lost_keys = case["lost_edge_keys"].numpy()
                inter_pre_cur = int(np.intersect1d(pre_keys, cur_keys, assume_unique=True).size) if len(pre_keys) and len(cur_keys) else 0
                union = (
                    len(pre_keys) + len(cur_keys) - inter_pre_cur
                )
                reformed_original = int(np.intersect1d(lost_keys, cur_keys, assume_unique=True).size) if len(lost_keys) and len(cur_keys) else 0
                lost_n = int(info.get("lost_synapses", 0))
                conn = {
                    "jaccard_with_pre_lesion": (inter_pre_cur / union) if union > 0 else 1.0,
                    "edges_shared_with_pre_lesion": inter_pre_cur,
                    "pre_lesion_edges_no_longer_present": len(pre_keys) - inter_pre_cur,
                    "original_lost_edges_reformed": reformed_original,
                    "still_missing_lesion_edges": max(0, lost_n - reformed_original),
                    "synaptic_regrowth_fraction_of_lost": (reformed_original / lost_n) if lost_n > 0 else None,
                }
            if conn:
                case["_last_exact_reformation_frac"] = conn.get("synaptic_regrowth_fraction_of_lost")
            frs = case["functional_recovery_step"]
            out.append(
                {
                    "id": case["id"],
                    "applied_step": case["applied_step"],
                    "steps_since_lesion": dt,
                    "lesion_size": {
                        "lost_cells": info.get("lost_cells", 0),
                        "silenced_cells": info.get("silenced_cells", 0),
                        "lost_synapses": info.get("lost_synapses", 0),
                        "radius": info.get("radius"),
                        "region": info.get("region"),
                        "center": info.get("center"),
                    },
                    "pre_task_accuracy": pre_acc,
                    "initial_post_task_accuracy": init_acc,
                    "immediate_functional_deficit": pre_acc - init_acc,
                    "current_task_accuracy": cur_acc,
                    "current_functional_deficit": pre_acc - cur_acc,
                    "task_loss_current": case.get("current_task_loss", 0.0),
                    "pre_mean_abs_activation": pre_abs,
                    "current_mean_abs_activation": cur_abs,
                    "activity_compensation_delta": cur_abs - pre_abs,
                    "activity_recovery_ratio": (cur_abs / pre_abs) if pre_abs > 1e-8 else None,
                    "anatomical": {
                        "alive_cells_now": case.get("current_alive_cells"),
                        "alive_cells_change_vs_post_lesion": (
                            case.get("current_alive_cells", 0) - info.get("post_alive_cells", 0)
                            if "current_alive_cells" in case
                            else 0
                        ),
                        "anatomical_cell_regrowth": max(
                            0, case.get("current_alive_cells", 0) - info.get("post_alive_cells", 0)
                        ),
                        "synapses_now": case.get("current_synapse_count"),
                        "synapses_immediately_after_lesion": info.get("synapses_after_lesion", 0),
                        "net_synapses_added_since_lesion": case.get("current_synapse_count", 0) - info.get("synapses_after_lesion", 0),
                        "gross_synapses_created_since_lesion": max(
                            0,
                            int(case.get("structural_created_total_now", case.get("created_at_lesion", 0)))
                            - int(case.get("created_at_lesion", 0)),
                        ),
                        "exact_lost_edge_reformation_fraction": (conn.get("synaptic_regrowth_fraction_of_lost") if conn else case.get("_last_exact_reformation_frac")),
                    },
                    "functional_recovery_step": frs,
                    "functional_recovery_time_steps": (frs - case["applied_step"]) if frs is not None else None,
                    "currently_recovered": case["currently_recovered"],
                    "recovery_threshold": threshold_safe(case),
                    **conn,
                }
            )
        return out

    def state_dict(self) -> dict[str, Any]:
        cases_cpu = []
        for case in self.cases:
            c = {k: v for k, v in case.items() if not k.startswith("_")}
            c["pre_edge_keys"] = case["pre_edge_keys"].cpu()
            c["lost_edge_keys"] = case["lost_edge_keys"].cpu()
            cases_cpu.append(c)
        return {
            "deficit_window_steps": self.deficit_window_steps,
            "sustain_steps": self.sustain_steps,
            "recovery_fraction": self.recovery_fraction,
            "cases": cases_cpu,
            "next_id": self._next_id,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.deficit_window_steps = int(state["deficit_window_steps"])
        self.sustain_steps = int(state["sustain_steps"])
        self.recovery_fraction = float(state["recovery_fraction"])
        self.cases = []
        for c in state["cases"]:
            cc = dict(c)
            cc["pre_edge_keys"] = c["pre_edge_keys"]
            cc["lost_edge_keys"] = c["lost_edge_keys"]
            self.cases.append(cc)
        self._next_id = int(state["next_id"])


def threshold_safe(case: dict[str, Any]) -> float:
    return float(case["recovery_threshold"])


def edge_keys_sorted(synapses: SynapseState, stride: int) -> np.ndarray:
    if len(synapses) == 0:
        return np.empty(0, dtype=np.int64)
    keys = (synapses.source.to(torch.int64) * int(stride) + synapses.target.to(torch.int64)).detach().cpu().numpy()
    return np.sort(keys)


def set_difference_sorted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0:
        return a
    return np.setdiff1d(a, b, assume_unique=True)
