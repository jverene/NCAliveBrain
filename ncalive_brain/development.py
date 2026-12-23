"""Mode B developmental morphogenesis: seed growth, bounded positioning, division, maturation.

Convention (also set in scaffold.build_initial_cells for grown mode and checkpointed):
`cells.development_signal[:, 0:3]` holds each cell's developmental target position in
coordinate units (strictly inside outer volume). Channels `3:` hold morphogen signals.

During the `developing` phase only:
- Cells execute bounded positioning: each developmental tick they move a bounded step
  (`max_migration_step`) toward their developmental target position, keeping inside
  the outer BrainVolume. Region labels follow position via assign_regions.
- Cells divide when age, resource, and local crowding criteria hold and total alive
  population is below target_cells. Each daughter receives a fresh target position in
  an under-filled region (sampled by regional morphogen deficit) and a birth position
  near its parent inside the outer volume; it migrates to its target over later ticks.
- Apoptosis prunes cells under severe persistent overcrowding; dead slot IDs are never
  reused and incident synapses are removed with cause `prune_cell_death`.

Maturation freezes positions and cell count and continues the SAME lifetime without
reinitialization. In mature phase this engine is a no-op unless experimental
`regeneration_enabled` is True (which only adds cells near lesioned sites up to max_cells,
never moving pre-existing cells).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.geometry import BrainVolume, assign_regions, morphogen_features
from ncalive_brain.rng import RngBundle
from ncalive_brain.spatial_index import SpatialIndex
from ncalive_brain.state import OrganismState
from ncalive_brain.structural import add_specific_synapses


class DevelopmentEngine:
    def __init__(self, cfg: BrainConfig, device: torch.device, dtype: torch.dtype):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.volume = BrainVolume(cfg.geometry.volume)
        rng_local = np.random.default_rng(cfg.seed + 55)
        cloud = self.volume.sample_uniform(20000, rng_local)
        regs = assign_regions(cloud, cfg.geometry)
        counts = np.bincount(regs, minlength=len(cfg.geometry.region_names)).astype(np.float64)
        self.region_target_shares = counts / max(counts.sum(), 1.0)
        centers = np.asarray([p["center"] for p in cfg.geometry.region_prototypes], dtype=np.float64)
        self.region_centers = centers

    def _morphogen_extra(self, pos_np: np.ndarray, ds: int) -> np.ndarray:
        if ds <= 3:
            return np.zeros((pos_np.shape[0], 0), dtype=np.float32)
        return morphogen_features(pos_np, ds - 3).astype(np.float32)

    def _sample_regional_target(
        self,
        r_goal: int,
        existing_targets_np: np.ndarray,
        min_sep: float,
        np_rng: np.random.Generator,
    ) -> np.ndarray:
        min_sp2 = min_sep * min_sep
        for _ in range(4):
            cand = self.volume.sample_uniform(128, np_rng)
            reg_c = assign_regions(cand, self.cfg.geometry)
            cand = cand[reg_c == r_goal]
            if len(cand) == 0:
                continue
            for p in cand:
                if len(existing_targets_np) > 0:
                    if float(np.sum((existing_targets_np - p) ** 2, axis=1).min()) < min_sp2:
                        continue
                return p
        # fallback: jitter near prototype center, still strictly inside volume
        for _ in range(50):
            p = self.region_centers[r_goal] + np_rng.normal(0, 0.1, size=3)
            if bool(self.volume.contains_np(p[None, :])[0]):
                return p
        return self.volume.sample_uniform(1, np_rng)[0]

    def step(
        self,
        state: OrganismState,
        spatial: SpatialIndex,
        rng: RngBundle,
        events: EventBus | None = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        d_cfg = cfg.development
        in_dev = state.phase == "developing"
        regen = (not in_dev) and d_cfg.regeneration_enabled
        if not in_dev and not regen:
            return {
                "active": False,
                "births": 0,
                "deaths": 0,
                "synapses_added": 0,
                "synapses_removed_with_dead": 0,
                "matured": False,
            }

        lifetime_step = int(state.lifetime_step)
        g = cfg.geometry
        b = cfg.budgets
        r_count = len(g.region_names)
        ds = cfg.state.development_channels

        c = state.cells.clone(self.device)
        syn = state.synapses.clone(self.device).to(device=self.device, dtype=self.dtype)
        n_alloc0 = c.n_allocated

        report: dict[str, Any] = {
            "active": True,
            "births": 0,
            "deaths": 0,
            "synapses_added": 0,
            "synapses_removed_with_dead": 0,
            "matured": False,
        }
        topology_changed = False

        # 1. Bounded positioning toward developmental target positions (development only)
        # In regeneration pre-existing positions never move; only new cells migrate to their target.
        if in_dev and n_alloc0 > 0:
            pos_cur = c.position[:n_alloc0]
            tpos = c.development_signal[:n_alloc0, :3].to(dtype=self.dtype)
            delta = tpos - pos_cur
            dist = delta.norm(dim=-1, keepdim=True)
            step_len = torch.minimum(dist * float(d_cfg.migration_rate), torch.tensor(float(d_cfg.max_migration_step), dtype=self.dtype, device=self.device))
            dir_v = delta / dist.clamp(min=1e-8)
            cand_pos = pos_cur + dir_v * step_len
            cand_np = cand_pos.detach().cpu().numpy()
            inside = self.volume.contains_np(cand_np)
            cur_np = pos_cur.detach().cpu().numpy()
            chosen_np = np.where(inside[:, None], cand_np, cur_np)
            moved = np.linalg.norm(chosen_np - cur_np, axis=1).max() > 1e-9
            if moved:
                c.position[:n_alloc0] = torch.as_tensor(chosen_np, dtype=self.dtype, device=self.device)
                c.region_id[:n_alloc0] = torch.as_tensor(
                    assign_regions(chosen_np, g), dtype=torch.long, device=self.device
                )
                if ds > 3:
                    c.development_signal[:n_alloc0, 3:] = torch.as_tensor(
                        self._morphogen_extra(chosen_np, ds), dtype=self.dtype, device=self.device
                    )
                state.geometry_version += 1
                topology_changed = True

        # Ensure spatial index matches current positions and alive membership
        pos_np = c.position[:n_alloc0].detach().cpu().numpy()
        alive_np = c.alive[:n_alloc0].detach().cpu().numpy()
        spatial.rebuild_if_needed(pos_np, alive_np, state.geometry_version)

        # 2. Resource replenishment
        c.resources = torch.where(
            c.alive, (c.resources + d_cfg.resource_replenish).clamp(0.0, 1.0), torch.zeros_like(c.resources)
        )

        # 3. Apoptosis from severe overcrowding (development phase only)
        cs_np, cd_np, _ = spatial.query_radius_pairs(radius=d_cfg.crowding_radius, max_neighbors=64)
        crowd_by_global = np.zeros(n_alloc0, dtype=np.int64)
        if len(cs_np):
            crowd_by_global = np.bincount(cs_np, minlength=n_alloc0)[:n_alloc0]

        if d_cfg.apoptosis_enabled and in_dev and d_cfg.crowding_apoptosis_count > 0:
            age_np0 = c.age[:n_alloc0].detach().cpu().numpy()
            over = (crowd_by_global > d_cfg.crowding_apoptosis_count) & alive_np & (
                age_np0 >= d_cfg.apoptosis_min_age_steps
            )
            cand_die = np.nonzero(over)[0]
            if len(cand_die) > d_cfg.max_apoptosis_per_tick:
                order_die = np.argsort(-crowd_by_global[cand_die], kind="stable")[: d_cfg.max_apoptosis_per_tick]
                cand_die = cand_die[order_die]
            n_deaths = int(len(cand_die))
            if n_deaths > 0:
                die_t = torch.as_tensor(cand_die, dtype=torch.long, device=self.device)
                c.alive[die_t] = False
                c.alpha[die_t] = 0.0
                c.activation[die_t] = 0.0
                c.resources[die_t] = 0.0
                alive_after = c.alive[:n_alloc0]
                lost_n = 0
                if len(syn) > 0:
                    keep_edges = alive_after[syn.source] & alive_after[syn.target]
                    lost_n = int((~keep_edges).sum().item())
                    if lost_n > 0 and events is not None:
                        dropped = syn.mask_select(~keep_edges)
                        s_l = dropped.source.tolist()
                        d_l = dropped.target.tolist()
                        events.emit(
                            lifetime_step,
                            "synapse_pruning",
                            "prune_cell_death",
                            ids={"count": lost_n, "edges": [[int(a), int(b_)] for a, b_ in list(zip(s_l, d_l))[:64]]},
                            values={"pruned": lost_n, "reason": "synapses incident to apoptotic cells"},
                        )
                    syn = syn.mask_select(keep_edges)
                if events is not None:
                    events.emit(
                        lifetime_step,
                        "cell_death",
                        "development_apoptosis_crowding",
                        ids={"count": n_deaths, "cells": cand_die.tolist()[:64]},
                        values={"deaths": n_deaths, "mean_crowding_of_dead": float(crowd_by_global[cand_die].mean())},
                    )
                state.geometry_version += 1
                topology_changed = True
                report["deaths"] = n_deaths
                report["synapses_removed_with_dead"] = lost_n
                pos_np = c.position[:n_alloc0].detach().cpu().numpy()
                alive_np = c.alive[:n_alloc0].detach().cpu().numpy()
                spatial.rebuild_if_needed(pos_np, alive_np, state.geometry_version, force=True)

        # 4. Division bounded by global target, local crowding, resources, volume and placement
        n_alive = int(c.alive[:n_alloc0].sum().item())
        if in_dev:
            headroom = min(max(0, d_cfg.target_cells - n_alive), max(0, b.max_cells - n_alloc0))
        else:
            # regeneration only near lesioned sites, bounded by max_cells
            headroom = max(0, b.max_cells - n_alloc0)

        daughter_records: list[tuple[int, np.ndarray, np.ndarray]] = []
        new_pairs: list[tuple[int, int]] = []

        if headroom > 0 and spatial.tree is not None:
            max_div_this = min(d_cfg.max_divisions_per_tick, headroom)
            reg_np = c.region_id[:n_alloc0].detach().cpu().numpy()
            age_np = c.age[:n_alloc0].detach().cpu().numpy()
            res_np = c.resources[:n_alloc0].detach().cpu().numpy()
            reg_counts = np.bincount(reg_np[alive_np], minlength=r_count)

            # Under-occupied region morphogen deficits for daughter target sampling
            expected_shares = np.array(
                [float(self._region_share(r)) for r in range(r_count)], dtype=np.float64
            )
            expected_alive = np.maximum(expected_shares * max(d_cfg.target_cells, 1), 2 * d_cfg.min_region_count)
            deficits = np.maximum(expected_alive - reg_counts, 0.0)
            if deficits.sum() <= 0:
                deficits = np.ones(r_count, dtype=np.float64)
            deficit_probs = deficits / deficits.sum()

            if regen:
                # regeneration: only parents near lesioned cells can divide
                les = c.lesioned[:n_alloc0].detach().cpu().numpy() & (~alive_np)
                near_les = np.zeros(n_alloc0, dtype=bool)
                if les.any():
                    les_pos = c.position[:n_alloc0][torch.as_tensor(les, device=self.device)].detach().cpu().numpy()
                    from scipy.spatial import cKDTree

                    ltree = cKDTree(les_pos)
                    near_les = np.array([len(x) > 0 for x in ltree.query_ball_point(pos_np, d_cfg.crowding_radius * 4)])
                base_elig = (
                    alive_np & (age_np >= d_cfg.min_division_age_steps)
                    & (res_np >= d_cfg.division_resource_cost)
                    & (crowd_by_global < d_cfg.max_local_density) & near_les
                )
            else:
                base_elig = (
                    alive_np & (age_np >= d_cfg.min_division_age_steps)
                    & (res_np >= d_cfg.division_resource_cost)
                    & (crowd_by_global < d_cfg.max_local_density)
                )

            cand_parents = np.nonzero(base_elig)[0]
            if len(cand_parents) > 0:
                weights = np.ones(len(cand_parents), dtype=np.float64) / len(cand_parents)
                k_draw = min(len(cand_parents), max(max_div_this * 2, max_div_this))
                chosen_parents = rng.np.choice(cand_parents, size=k_draw, replace=False, p=weights)

                min_spacing = max(d_cfg.daughter_distance * d_cfg.min_spacing_factor, 1e-4)
                min_sp2 = min_spacing * min_spacing
                target_sep = max(min_spacing * 0.8, 0.025)
                local_r = max(g.local_synaptic_radius, d_cfg.crowding_radius)
                k_loc = min(d_cfg.synapses_per_daughter_local + 2, max(len(spatial.active_cell_ids), 1))

                for p_idx in chosen_parents.tolist():
                    if len(daughter_records) >= max_div_this:
                        break
                    p_idx = int(p_idx)
                    p_pos = pos_np[p_idx]

                    d_loc, i_loc = spatial.tree.query(
                        p_pos[None, :], k=max(min(k_loc, len(spatial.active_cell_ids)), 1), distance_upper_bound=local_r
                    )
                    nbr_local = np.atleast_1d(i_loc[0])
                    nbr_valid = nbr_local[nbr_local < len(spatial.active_cell_ids)]
                    nbr_global = spatial.active_cell_ids[nbr_valid]
                    nbr_global = nbr_global[nbr_global != p_idx]

                    # Daughter target position in an under-filled region (morphogen signal)
                    r_goal = int(rng.np.choice(r_count, p=deficit_probs)) if in_dev else int(reg_np[p_idx])
                    existing_tpos = c.development_signal[:n_alloc0, :3].detach().cpu().numpy()[alive_np]
                    if daughter_records:
                        extra_t = np.asarray([r[2] for r in daughter_records])
                        existing_tpos = np.concatenate([existing_tpos, extra_t], axis=0)
                    t_pos_daughter = self._sample_regional_target(
                        r_goal, existing_tpos, target_sep, rng.np
                    )

                    # Birth position near parent, strictly inside volume and non-overlapping
                    rand_vec = rng.np.normal(size=3)
                    rand_vec = rand_vec / max(np.linalg.norm(rand_vec), 1e-9)
                    to_goal = t_pos_daughter - p_pos
                    gn = np.linalg.norm(to_goal)
                    goal_dir = to_goal / gn if gn > 1e-6 else rand_vec

                    placed = None
                    for try_i in range(d_cfg.max_placement_tries):
                        blend = 0.5 if try_i < 3 else 0.2
                        step_dir = blend * goal_dir + (1.0 - blend) * rand_vec
                        step_dir = step_dir / max(np.linalg.norm(step_dir), 1e-9)
                        cand_pos = p_pos + step_dir * d_cfg.daughter_distance * float(rng.np.uniform(0.8, 1.2))
                        if not bool(self.volume.contains_np(cand_pos[None, :])[0]):
                            rand_vec = rng.np.normal(size=3)
                            rand_vec = rand_vec / max(np.linalg.norm(rand_vec), 1e-9)
                            continue
                        # check spacing vs current alive positions
                        cur_alive_pos = pos_np[alive_np]
                        if len(cur_alive_pos) and float(np.sum((cur_alive_pos - cand_pos[None, :]) ** 2, axis=1).min()) < min_sp2:
                            continue
                        if daughter_records:
                            dp = np.asarray([rec[1] for rec in daughter_records])
                            if float(np.sum((dp - cand_pos[None, :]) ** 2, axis=1).min()) < min_sp2:
                                continue
                        placed = cand_pos
                        break

                    if placed is None:
                        # fallback: birth at target position itself if strictly inside and spaced
                        if bool(self.volume.contains_np(t_pos_daughter[None, :])[0]):
                            cur_alive_pos = pos_np[alive_np]
                            if not len(cur_alive_pos) or float(np.sum((cur_alive_pos - t_pos_daughter[None, :]) ** 2, axis=1).min()) >= min_sp2 * 0.5:
                                placed = t_pos_daughter

                    if placed is None:
                        continue
                    daughter_records.append((p_idx, placed, t_pos_daughter))
                    slot = n_alloc0 + len(daughter_records) - 1
                    if d_cfg.connect_parent_daughter:
                        new_pairs.append((p_idx, slot))
                        new_pairs.append((slot, p_idx))
                    if nbr_global.size > 0 and d_cfg.synapses_per_daughter_local > 0:
                        perm = rng.np.permutation(nbr_global)[: d_cfg.synapses_per_daughter_local]
                        for nb in perm.tolist():
                            nb = int(nb)
                            if rng.np.random() < 0.5:
                                new_pairs.append((nb, slot))
                            else:
                                new_pairs.append((slot, nb))

        n_daughters = len(daughter_records)
        if n_daughters > 0:
            slots = torch.arange(n_alloc0, n_alloc0 + n_daughters, dtype=torch.long, device=self.device)
            parents_np = np.asarray([r[0] for r in daughter_records], dtype=np.int64)
            dpos_np = np.asarray([r[1] for r in daughter_records], dtype=np.float64)
            dtpos_np = np.asarray([r[2] for r in daughter_records], dtype=np.float64)
            parents_t = torch.as_tensor(parents_np, dtype=torch.long, device=self.device)
            dpos_t = torch.as_tensor(dpos_np, dtype=self.dtype, device=self.device)
            dreg_np = assign_regions(dpos_np, g)
            dreg_t = torch.as_tensor(dreg_np, dtype=torch.long, device=self.device)

            c.position[slots] = dpos_t
            c.region_id[slots] = dreg_t
            c.cell_type[slots] = dreg_t % 8
            c.alpha[slots] = 0.85
            c.activation[slots] = c.activation[parents_t] * 0.6
            c.hidden[slots] = c.hidden[parents_t] + rng.randn((n_daughters, c.hidden.shape[1]), self.device, self.dtype) * d_cfg.inherit_weight_noise
            c.input_bias[slots] = c.input_bias[parents_t]
            c.resources[slots] = 0.5
            dev_sig_new = np.zeros((n_daughters, ds), dtype=np.float32)
            dev_sig_new[:, :3] = dtpos_np
            if ds > 3:
                dev_sig_new[:, 3:] = self._morphogen_extra(dpos_np, ds)
            c.development_signal[slots] = torch.as_tensor(dev_sig_new, dtype=self.dtype, device=self.device)
            c.age[slots] = 0
            c.last_active[slots] = float(lifetime_step)
            c.alive[slots] = True
            c.lesioned[slots] = False
            c.birth_step[slots] = int(lifetime_step)
            c.resources[parents_t] = (c.resources[parents_t] - d_cfg.division_resource_cost).clamp(min=0.0)
            c.n_allocated = n_alloc0 + n_daughters

            report["births"] = n_daughters
            topology_changed = True
            state.geometry_version += 1

            if events is not None:
                events.emit(
                    lifetime_step,
                    "cell_birth",
                    "development_division",
                    ids={"count": n_daughters, "cells": slots.tolist()[:64], "parents": parents_np.tolist()[:64]},
                    values={
                        "births": n_daughters,
                        "alive_cells": int(c.alive[: c.n_allocated].sum().item()),
                        "max_cells": b.max_cells,
                        "target_cells": d_cfg.target_cells,
                    },
                )

        if new_pairs:
            syn, added = add_specific_synapses(c, syn, new_pairs, lifetime_step, rng, cfg)
            report["synapses_added"] = added
            if added > 0:
                topology_changed = True

        state.cells = c
        state.synapses = syn
        state.dev_ticks += 1
        if topology_changed:
            alive_final = c.alive[: c.n_allocated]
            spatial.rebuild_if_needed(
                c.position[: c.n_allocated].detach().cpu().numpy(),
                alive_final.detach().cpu().numpy(),
                state.geometry_version,
                force=True,
            )

        if state.phase == "developing":
            alive_count = int(c.alive[: c.n_allocated].sum().item())
            alive_reg = c.region_id[: c.n_allocated][c.alive[: c.n_allocated]]
            reg_counts = torch.bincount(alive_reg, minlength=r_count) if alive_count > 0 else torch.zeros(r_count, dtype=torch.long)
            need_alive = int(np.ceil(d_cfg.maturation_target_fraction * d_cfg.target_cells))
            if (
                lifetime_step >= d_cfg.min_development_steps
                and alive_count >= need_alive
                and int(reg_counts.min().item()) >= d_cfg.min_region_count
            ):
                state.phase = "mature"
                report["matured"] = True
                if events is not None:
                    events.emit(
                        lifetime_step,
                        "phase_transition",
                        "development_matured",
                        ids={"phase": "mature"},
                        values={
                            "alive_cells": alive_count,
                            "synapses": len(syn),
                            "dev_ticks": state.dev_ticks,
                            "cells_by_region": [int(x) for x in reg_counts.tolist()],
                            "positions_frozen": True,
                            "cell_count_frozen": True,
                            "reinitialized": False,
                        },
                    )
        return report

    def _region_share(self, r: int) -> float:
        return float(self.region_target_shares[r])
