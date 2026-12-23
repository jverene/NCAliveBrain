"""Structural synaptic rewiring: bounded synapse creation and pruning with reasons.

Every pruned edge receives exactly ONE primary reason via a disjoint reason table,
so `sum(report["pruned_by_reason"].values()) == report["pruned"]` always holds.
Creation provenance (local spatial pool vs. long-range regional projection pool)
is tracked per candidate from sampling through acceptance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.rng import RngBundle
from ncalive_brain.spatial_index import SpatialIndex
from ncalive_brain.state import CellState, SynapseState

PRUNE_REASONS = (
    "prune_external_criterion",
    "prune_dead_endpoint",
    "prune_weak_strength",
    "prune_negligible_weight",
    "prune_prolonged_inactivity",
    "prune_degree_budget",
    "prune_synapse_budget",
    "prune_wiring_budget",
)


class StructuralEngine:
    def __init__(self, cfg: BrainConfig):
        self.cfg = cfg

    def structural_step(
        self,
        cells: CellState,
        synapses: SynapseState,
        spatial: SpatialIndex,
        lifetime_step: int,
        rng: RngBundle,
        events: EventBus | None = None,
        extra_prune: list[tuple[str, torch.Tensor]] | None = None,
    ) -> tuple[SynapseState, dict[str, Any]]:
        cfg = self.cfg
        sc = cfg.structural
        b = cfg.budgets
        device = synapses.weight.device
        dtype = synapses.weight.dtype
        n_alloc = cells.n_allocated
        alive = cells.alive[:n_alloc]

        # 1. Structural strength consolidation from co-activity and weight use
        if len(synapses) > 0:
            a = (cells.activation[:n_alloc] * cells.alpha[:n_alloc]).detach()
            coact = (a[synapses.source].abs() * a[synapses.target].abs()).clamp(0.0, 1.0)
            w_use = (synapses.weight.abs() / 0.5).clamp(0.0, 1.0)
            drive = (0.5 * coact + 0.5 * w_use).to(dtype)
            ss_new = (synapses.structural_strength + sc.ss_grow * drive - sc.ss_decay).clamp(0.0, sc.ss_max)
        else:
            ss_new = synapses.structural_strength
        syn = synapses.replace(structural_strength=ss_new)

        n_edges0 = len(syn)
        keep = torch.ones(n_edges0, dtype=torch.bool, device=device)
        # code 0..len(PRUNE_REASONS)-1; -1 = still kept
        reason_idx = torch.full((n_edges0,), -1, dtype=torch.long, device=device)
        reason_strings: list[str] = []

        def code_for(name: str) -> int:
            if name not in reason_strings:
                reason_strings.append(name)
            return reason_strings.index(name)

        def mark(cond: torch.Tensor, name: str) -> None:
            m = cond & keep
            if bool(m.any()):
                reason_idx[m] = code_for(name)
                keep[m] = False

        # Natural pruning criteria in priority order (grace period protects young synapses
        # from weight/strength/inactivity pruning, never from dead-endpoint removal).
        if n_edges0 > 0:
            if extra_prune:
                for name, m_ext in extra_prune:
                    mark(m_ext.to(device=device, dtype=torch.bool), name)

            mark(~(alive[syn.source] & alive[syn.target]), "prune_dead_endpoint")

            proj_np = np.asarray(cfg.geometry.projection_weights, dtype=np.float64)
            forbid_cross_np = (proj_np <= 0.0) & (~np.eye(proj_np.shape[0], dtype=bool))
            if bool(forbid_cross_np.any()):
                forbid_t = torch.as_tensor(forbid_cross_np, dtype=torch.bool, device=device)
                reg_t = cells.region_id
                mark(forbid_t[reg_t[syn.source], reg_t[syn.target]], "prune_forbidden_projection")

            age_steps = int(lifetime_step) - syn.birth_step
            past_grace = age_steps >= int(sc.maturity_grace_steps)
            mark((syn.structural_strength < sc.prune_min_strength) & past_grace, "prune_weak_strength")
            mark((syn.weight.abs() < sc.prune_weight_threshold) & past_grace, "prune_negligible_weight")
            if sc.prune_inactive_steps > 0:
                mark(((float(lifetime_step) - syn.last_active) > float(sc.prune_inactive_steps)) & past_grace,
                     "prune_prolonged_inactivity")

            natural_cap_truncated = False
            if sc.max_pruned_per_step > 0 and int((~keep).sum().item()) > sc.max_pruned_per_step:
                natural_cap_truncated = True
                marked_idx = torch.nonzero(~keep, as_tuple=False).squeeze(-1)
                survival_m = syn.structural_strength[marked_idx] + 0.5 * syn.weight[marked_idx].abs()
                sel_local = torch.topk(survival_m, k=sc.max_pruned_per_step, largest=False).indices
                chosen = marked_idx[sel_local]
                chosen_mask = torch.zeros(n_edges0, dtype=torch.bool, device=device)
                chosen_mask.scatter_(0, chosen, True)
                unmark = (~keep) & (~chosen_mask)
                reason_idx[unmark] = -1
                keep[unmark] = True
            else:
                natural_cap_truncated = False

            # Budget pruning 1: in-degree and out-degree caps (vectorized rank-within-group)
            pos = cells.position[:n_alloc]
            lengths = (pos[syn.target] - pos[syn.source]).norm(dim=-1)
            survival = syn.structural_strength + 0.5 * syn.weight.abs() - 0.02 * lengths

            for _ in range(3):
                kept_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
                if kept_idx.numel() == 0:
                    break
                changed_deg = False
                for dim_ids, cap in ((syn.target[kept_idx], b.max_in_degree), (syn.source[kept_idx], b.max_out_degree)):
                    # stable lexsort by (cell_id, survival): rank 0 within group = lowest survival
                    o1 = torch.argsort(survival[kept_idx], stable=True)
                    o2 = torch.argsort(dim_ids[o1], stable=True)
                    sorted_ids = dim_ids[o1][o2]
                    sorted_kept_idx = kept_idx[o1][o2]
                    uniq, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
                    over = counts > cap
                    if bool(over.any()):
                        starts = torch.cumsum(counts, dim=0) - counts
                        group_start_per_elem = torch.repeat_interleave(starts, counts)
                        ranks = torch.arange(len(sorted_ids), device=device) - group_start_per_elem
                        drop_mask_sorted = ranks < torch.repeat_interleave((counts - cap).clamp(min=0), counts)
                        drop_idx = sorted_kept_idx[drop_mask_sorted]
                        # only mark ones still kept and update reason
                        m = torch.zeros(n_edges0, dtype=torch.bool, device=device)
                        m[drop_idx] = True
                        m = m & keep
                        reason_idx[m] = code_for("prune_degree_budget")
                        keep[m] = False
                        changed_deg = True
                if not changed_deg:
                    break

            # Budget pruning 2: total synapse cap
            kept_count = int(keep.sum().item())
            if kept_count > b.max_synapses:
                need_drop = kept_count - b.max_synapses
                kept_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
                lowest = torch.topk(survival[kept_idx], k=need_drop, largest=False).indices
                drop_idx = kept_idx[lowest]
                reason_idx[drop_idx] = code_for("prune_synapse_budget")
                keep[drop_idx] = False

            # Budget pruning 3: total wiring length cap (exact minimal prefix of sorted ratios)
            if b.max_total_wiring_length > 0 and int(keep.sum().item()) > 0:
                kept_idx = torch.nonzero(keep, as_tuple=False).squeeze(-1)
                cur_total = float(lengths[kept_idx].sum().item())
                if cur_total > b.max_total_wiring_length:
                    ratio = survival[kept_idx] / (lengths[kept_idx] + 0.05)
                    order = torch.argsort(ratio, stable=True)
                    sorted_idx = kept_idx[order]
                    sorted_len = lengths[sorted_idx]
                    cum_removed = torch.cumsum(sorted_len, dim=0)
                    target_remove = cur_total - b.max_total_wiring_length
                    k_drop = int(torch.searchsorted(cum_removed, torch.tensor(target_remove, dtype=cum_removed.dtype, device=device), right=False).item()) + 1
                    k_drop = min(max(k_drop, 1), int(sorted_idx.numel()))
                    drop_idx = sorted_idx[:k_drop]
                    reason_idx[drop_idx] = code_for("prune_wiring_budget")
                    keep[drop_idx] = False

        # Emit exact disjoint pruning summaries and build pruned pair list for deltas
        pruned_by_reason: dict[str, int] = {}
        pruned_pairs_delta: list[list[int]] = []
        n_pruned_total = int((~keep).sum().item()) if n_edges0 else 0
        if n_edges0 > 0 and n_pruned_total > 0:
            for code in range(len(reason_strings)):
                r_idx = torch.nonzero(reason_idx == code, as_tuple=False).squeeze(-1)
                cnt = int(r_idx.numel())
                if cnt == 0:
                    continue
                reason = reason_strings[code]
                pruned_by_reason[reason] = cnt
                s_l = syn.source[r_idx].tolist()
                d_l = syn.target[r_idx].tolist()
                for s_i, d_i in zip(s_l, d_l):
                    if len(pruned_pairs_delta) < 10000:
                        pruned_pairs_delta.append([int(s_i), int(d_i)])
                if events is not None:
                    events.emit(
                        lifetime_step,
                        "synapse_pruning",
                        reason,
                        ids={"count": cnt, "edges": [[int(a), int(b_)] for a, b_ in zip(s_l[:64], d_l[:64])]},
                        values={
                            "pruned": cnt,
                            "prune_min_strength": sc.prune_min_strength,
                            "prune_weight_threshold": sc.prune_weight_threshold,
                            "prune_inactive_steps": sc.prune_inactive_steps,
                            "natural_cap_truncated": natural_cap_truncated,
                        },
                    )
            syn = syn.mask_select(keep)

        n_after_prune = len(syn)

        # 4. Creation under all budgets from local spatial and long-range regional pools
        created_count = 0
        n_created_local = 0
        n_created_long = 0
        created_pairs: list[list[int]] = []

        if sc.max_created_per_step > 0 and n_after_prune < b.max_synapses:
            pos_np = cells.position[:n_alloc].detach().cpu().numpy()
            alive_np = cells.alive[:n_alloc].detach().cpu().numpy()
            reg_np = cells.region_id[:n_alloc].detach().cpu().numpy()
            r_count = len(cfg.geometry.region_names)

            in_deg_np = torch.bincount(syn.target, minlength=n_alloc).detach().cpu().numpy()
            out_deg_np = torch.bincount(syn.source, minlength=n_alloc).detach().cpu().numpy()

            eligible_src = np.nonzero(alive_np & (out_deg_np < b.max_out_degree))[0]
            if len(eligible_src) > 0:
                pool_size = max(1, min(sc.candidate_pool_size, b.max_candidates_per_update))
                np_rng = rng.np
                n_local_pool = int(round(pool_size * sc.local_fraction))
                n_long_pool = pool_size - n_local_pool

                cand_s: list[int] = []
                cand_d: list[int] = []
                cand_dist: list[float] = []
                cand_is_local: list[bool] = []

                if n_local_pool > 0 and spatial.tree is not None:
                    src_samples = np_rng.choice(eligible_src, size=n_local_pool, replace=True).astype(np.int64)
                    uniq_src = np.unique(src_samples)
                    ls, ld, _ = spatial.query_radius_for_cells(
                        uniq_src, radius=sc.local_radius, max_neighbors=min(b.max_out_degree, 32)
                    )
                    neighbor_map: dict[int, np.ndarray] = {}
                    if len(ls):
                        order = np.argsort(ls, kind="stable")
                        ls_s, ld_s = ls[order], ld[order]
                        u_s, st, ct = np.unique(ls_s, return_index=True, return_counts=True)
                        for u, s0, c0 in zip(u_s, st, ct):
                            neighbor_map[int(u)] = ld_s[s0 : s0 + c0]
                    for s in src_samples.tolist():
                        nb = neighbor_map.get(int(s))
                        if nb is not None and len(nb):
                            d = int(nb[np_rng.integers(0, len(nb))])
                            cand_s.append(int(s))
                            cand_d.append(d)
                            cand_dist.append(float(np.linalg.norm(pos_np[s] - pos_np[d])))
                            cand_is_local.append(True)

                if n_long_pool > 0:
                    proj = np.asarray(cfg.geometry.projection_weights, dtype=np.float64)
                    proj_cum = np.cumsum(proj, axis=1)
                    row_tot = proj_cum[:, -1]
                    alive_ids = np.nonzero(alive_np)[0]
                    region_members = [alive_ids[reg_np[alive_ids] == r] for r in range(r_count)]
                    src_l = np_rng.choice(eligible_src, size=n_long_pool, replace=True).astype(np.int64)
                    for s in src_l.tolist():
                        r_s = int(reg_np[s])
                        if row_tot[r_s] <= 0:
                            continue
                        u = np_rng.uniform(0.0, row_tot[r_s])
                        r_d = min(int(np.searchsorted(proj_cum[r_s], u, side="right")), r_count - 1)
                        guard = 0
                        while proj[r_s, r_d] <= 0 and guard < r_count:
                            r_d = (r_d + 1) % r_count
                            guard += 1
                        if proj[r_s, r_d] <= 0:
                            continue
                        members = region_members[r_d]
                        if len(members) == 0:
                            continue
                        d = int(members[np_rng.integers(0, len(members))])
                        cand_s.append(int(s))
                        cand_d.append(d)
                        cand_dist.append(float(np.linalg.norm(pos_np[s] - pos_np[d])))
                        cand_is_local.append(False)

                if cand_s:
                    cs = np.asarray(cand_s, dtype=np.int64)
                    cd = np.asarray(cand_d, dtype=np.int64)
                    c_dist = np.asarray(cand_dist, dtype=np.float64)
                    c_loc = np.asarray(cand_is_local, dtype=bool)

                    existing_keys_np = (
                        np.sort((syn.source * n_alloc + syn.target).detach().cpu().numpy())
                        if len(syn)
                        else np.empty(0, dtype=np.int64)
                    )
                    ckeys = cs * n_alloc + cd
                    if len(existing_keys_np):
                        pos_e = np.clip(np.searchsorted(existing_keys_np, ckeys), 0, len(existing_keys_np) - 1)
                        already = existing_keys_np[pos_e] == ckeys
                    else:
                        already = np.zeros(len(cs), dtype=bool)

                    cs_c = np.clip(cs, 0, n_alloc - 1)
                    cd_c = np.clip(cd, 0, n_alloc - 1)
                    proj_np_local = np.asarray(cfg.geometry.projection_weights, dtype=np.float64)
                    forbid_cross_np = (proj_np_local <= 0.0) & (~np.eye(proj_np_local.shape[0], dtype=bool))
                    reg_c = reg_np
                    not_forbidden = ~forbid_cross_np[reg_c[cs_c], reg_c[cd_c]]
                    pre_ok = (
                        (cs >= 0) & (cd >= 0) & (cs < n_alloc) & (cd < n_alloc)
                        & (cs != cd)
                        & alive_np[cs_c] & alive_np[cd_c]
                        & (out_deg_np[cs_c] < b.max_out_degree)
                        & (in_deg_np[cd_c] < b.max_in_degree)
                        & ~already
                        & not_forbidden
                    )
                    cs, cd, c_dist, c_loc, ckeys = cs[pre_ok], cd[pre_ok], c_dist[pre_ok], c_loc[pre_ok], ckeys[pre_ok]

                    if len(cs):
                        _, first_idx = np.unique(ckeys, return_index=True)
                        first_idx = np.sort(first_idx)
                        cs, cd, c_dist, c_loc = cs[first_idx], cd[first_idx], c_dist[first_idx], c_loc[first_idx]

                        a_np = (cells.activation[:n_alloc] * cells.alpha[:n_alloc]).detach().cpu().numpy()
                        coact = np.abs(a_np[cs] * a_np[cd])
                        score = coact - sc.wiring_length_penalty * c_dist
                        if sc.selection_temperature > 0:
                            u_g = np.clip(np_rng.uniform(size=len(score)), 1e-6, 1.0 - 1e-6)
                            score = score + sc.selection_temperature * (-np.log(-np.log(u_g)))

                        order = np.argsort(-score, kind="stable")
                        if len(syn):
                            pos_t = cells.position[:n_alloc]
                            cur_total_len = float((pos_t[syn.target] - pos_t[syn.source]).norm(dim=-1).sum().item())
                        else:
                            cur_total_len = 0.0
                        max_len_budget = b.max_total_wiring_length

                        acc_s: list[int] = []
                        acc_d: list[int] = []
                        acc_loc: list[bool] = []
                        max_scan = min(len(order), max(sc.max_created_per_step * 20, 64))
                        scanned = 0
                        for oi in order.tolist():
                            if len(acc_s) >= sc.max_created_per_step or scanned >= max_scan:
                                break
                            scanned += 1
                            s_i, d_i = int(cs[oi]), int(cd[oi])
                            dist_i = float(c_dist[oi])
                            if out_deg_np[s_i] >= b.max_out_degree or in_deg_np[d_i] >= b.max_in_degree:
                                continue
                            if max_len_budget > 0 and cur_total_len + dist_i > max_len_budget:
                                continue
                            acc_s.append(s_i)
                            acc_d.append(d_i)
                            acc_loc.append(bool(c_loc[oi]))
                            out_deg_np[s_i] += 1
                            in_deg_np[d_i] += 1
                            cur_total_len += dist_i

                        created_count = len(acc_s)
                        if created_count > 0:
                            n_created_local = int(sum(1 for x in acc_loc if x))
                            n_created_long = created_count - n_created_local
                            cs_t = torch.as_tensor(acc_s, dtype=torch.long, device=device)
                            cd_t = torch.as_tensor(acc_d, dtype=torch.long, device=device)
                            w_new = (
                                rng.randn((created_count,), device, dtype) * sc.init_weight_std
                                + sc.init_weight_mean
                            )
                            if cfg.activity.max_delay > 0:
                                d_np = np_rng.integers(0, cfg.activity.max_delay + 1, size=created_count)
                                delay_t = torch.as_tensor(d_np, dtype=torch.long, device=device)
                            else:
                                delay_t = torch.zeros(created_count, dtype=torch.long, device=device)
                            new_edges = SynapseState(
                                source=cs_t,
                                target=cd_t,
                                weight=w_new,
                                delay=delay_t,
                                age=torch.zeros(created_count, dtype=torch.long, device=device),
                                eligibility=torch.zeros(created_count, dtype=dtype, device=device),
                                last_active=torch.full((created_count,), float(lifetime_step), dtype=dtype, device=device),
                                structural_strength=torch.full(
                                    (created_count,), sc.structural_strength_init, dtype=dtype, device=device
                                ),
                                birth_step=torch.full((created_count,), int(lifetime_step), dtype=torch.long, device=device),
                            )
                            syn = SynapseState.concatenate([syn, new_edges], device=device, dtype=dtype)
                            sort_keys = syn.source * n_alloc + syn.target
                            syn = syn.index_select(torch.argsort(sort_keys, stable=True))
                            created_pairs = [[int(s), int(d)] for s, d in zip(acc_s, acc_d)]

                            if events is not None:
                                for want_local, cause_name, prov_note in (
                                    (True, "create_local_activity", "sampled from spatial index radius pool"),
                                    (False, "create_long_range_projection", "sampled from permitted region-pair projection weights"),
                                ):
                                    sel = [i for i, x in enumerate(acc_loc) if x == want_local]
                                    c_cnt = len(sel)
                                    if c_cnt == 0:
                                        continue
                                    pairs_sub = [created_pairs[i] for i in sel[:64]]
                                    sample_w = [round(float(w_new[i].item()), 5) for i in sel[:16]]
                                    events.emit(
                                        lifetime_step,
                                        "synapse_creation",
                                        cause_name,
                                        ids={"count": c_cnt, "edges": pairs_sub},
                                        values={
                                            "created": c_cnt,
                                            "provenance": prov_note,
                                            "local_radius": sc.local_radius,
                                            "wiring_length_penalty": sc.wiring_length_penalty,
                                            "weight_sample": sample_w,
                                        },
                                    )

        report = {
            "created": created_count,
            "pruned": n_pruned_total,
            "created_local": n_created_local,
            "created_long_range": n_created_long,
            "pruned_by_reason": pruned_by_reason,
            "created_pairs": created_pairs[:10000],
            "pruned_pairs": pruned_pairs_delta[:10000],
            "synapses_after": len(syn),
            "topology_changed": n_pruned_total > 0 or created_count > 0,
        }
        return syn, report


def add_specific_synapses(
    cells: CellState,
    synapses: SynapseState,
    pairs: list[tuple[int, int]],
    lifetime_step: int,
    rng: RngBundle,
    cfg: BrainConfig,
) -> tuple[SynapseState, int]:
    """Add specific candidate (source, target) pairs under all budgets and invariants.

    Used at developmental cell birth (parent-daughter + local neighbours) so the
    developed synaptic graph is wired continuously without any reinitialization at
    maturation. Returns (new_synapses, n_added).
    """
    if not pairs:
        return synapses, 0
    b = cfg.budgets
    sc = cfg.structural
    device = synapses.weight.device
    dtype = synapses.weight.dtype
    n_alloc = cells.n_allocated

    in_deg = torch.bincount(synapses.target, minlength=max(n_alloc, 1)).detach().cpu().numpy()
    out_deg = torch.bincount(synapses.source, minlength=max(n_alloc, 1)).detach().cpu().numpy()
    alive_np = cells.alive.detach().cpu().numpy()
    pos_np = cells.position.detach().cpu().numpy()
    if len(synapses):
        exist = set((synapses.source.detach().cpu().numpy() * cells.max_cells + synapses.target.detach().cpu().numpy()).tolist())
    else:
        exist = set()

    cur_len = float((cells.position[synapses.target] - cells.position[synapses.source]).norm(dim=-1).sum().item()) if len(synapses) else 0.0
    proj_np_a = np.asarray(cfg.geometry.projection_weights, dtype=np.float64)
    forbid_cross_a = (proj_np_a <= 0.0) & (~np.eye(proj_np_a.shape[0], dtype=bool))
    reg_np_a = cells.region_id.detach().cpu().numpy()

    acc_s: list[int] = []
    acc_d: list[int] = []
    seen_batch: set[int] = set()
    for s, d in pairs:
        s, d = int(s), int(d)
        if s == d or s < 0 or d < 0 or s >= n_alloc or d >= n_alloc:
            continue
        if not alive_np[s] or not alive_np[d]:
            continue
        if forbid_cross_a[reg_np_a[s], reg_np_a[d]]:
            continue
        key = s * cells.max_cells + d
        if key in exist or key in seen_batch:
            continue
        if in_deg[d] >= b.max_in_degree or out_deg[s] >= b.max_out_degree:
            continue
        if len(synapses) + len(acc_s) >= b.max_synapses:
            break
        dist = float(np.linalg.norm(pos_np[s] - pos_np[d]))
        if b.max_total_wiring_length > 0 and cur_len + dist > b.max_total_wiring_length:
            continue
        seen_batch.add(key)
        acc_s.append(s)
        acc_d.append(d)
        in_deg[d] += 1
        out_deg[s] += 1
        cur_len += dist

    if not acc_s:
        return synapses, 0
    n_new = len(acc_s)
    cs_t = torch.as_tensor(acc_s, dtype=torch.long, device=device)
    cd_t = torch.as_tensor(acc_d, dtype=torch.long, device=device)
    new_edges = SynapseState(
        source=cs_t,
        target=cd_t,
        weight=rng.randn((n_new,), device, dtype) * sc.init_weight_std + sc.init_weight_mean,
        delay=torch.zeros(n_new, dtype=torch.long, device=device),
        age=torch.zeros(n_new, dtype=torch.long, device=device),
        eligibility=torch.zeros(n_new, dtype=dtype, device=device),
        last_active=torch.full((n_new,), float(lifetime_step), dtype=dtype, device=device),
        structural_strength=torch.full((n_new,), sc.structural_strength_init, dtype=dtype, device=device),
        birth_step=torch.full((n_new,), int(lifetime_step), dtype=torch.long, device=device),
    )
    merged = SynapseState.concatenate([synapses, new_edges], device=device, dtype=dtype)
    order = torch.argsort(merged.source * cells.max_cells + merged.target, stable=True)
    return merged.index_select(order), n_new
