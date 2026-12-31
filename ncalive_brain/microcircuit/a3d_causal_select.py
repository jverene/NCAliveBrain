"""Deterministic pre-declared causal target/control selection rules for A3D Steps 5-6.

Pure numpy selection functions never touch organism state or global RNG; callers pass
explicit seeded `np.random.default_rng(...)` generators. Every count target is exact integer.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def det_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def select_assembly_c(
    comm_labels: np.ndarray,
    min_size: int = 8,
    max_size: int = 64,
    u_csr: Any | None = None,
) -> dict[str, Any]:
    """Select candidate assembly C from synaptic undirected communities.

    Rule: among communities with size >= min_size pick largest size (tie-break smallest community label).
    If its size > max_size, keep the max_size members with highest internal degree within that community
    (ties -> smaller cell ID). If no community has size >= min_size, return empty (caller records fallback).
    Returns sorted cell IDs (as list[int]).
    """
    lbl = np.asarray(comm_labels, dtype=np.int64).reshape(-1)
    if lbl.size == 0:
        return {"cell_ids": [], "source_community_label": None, "source_community_size": 0, "rule": "empty_labels"}
    sizes = np.bincount(lbl)
    eligible = np.where(sizes >= int(min_size))[0].astype(np.int64)
    if eligible.size == 0:
        return {"cell_ids": [], "source_community_label": None, "source_community_size": 0, "rule": "no_community_ge_min_size"}
    max_s = int(sizes[eligible].max())
    best_label = int(eligible[sizes[eligible] == max_s].min())
    members = np.where(lbl == best_label)[0].astype(np.int64)
    orig_size = int(members.size)
    if members.size > int(max_size):
        if u_csr is not None:
            u = u_csr.tocsr()
            internal_deg = np.zeros(members.size, dtype=np.float64)
            member_mask = lbl == best_label
            for idx_m, cell in enumerate(members.tolist()):
                nb = u.indices[u.indptr[cell]: u.indptr[cell + 1]]
                internal_deg[idx_m] = float(np.sum(member_mask[nb]))
        else:
            internal_deg = np.zeros(members.size, dtype=np.float64)
        # Sort by (-internal_deg, cell_id) ascending lexsort -> deterministic.
        order = np.lexsort((members, -internal_deg))[: int(max_size)]
        members = np.sort(members[order].astype(np.int64))
        rule_used = "largest_eligible_community_capped_top_internal_degree"
    else:
        members = np.sort(members)
        rule_used = "largest_eligible_community_full"
    return {
        "cell_ids": [int(x) for x in members.tolist()],
        "source_community_label": int(best_label),
        "source_community_size": int(orig_size),
        "selected_size": int(members.size),
        "rule": rule_used,
    }


def select_region_matched_control_cells(
    target_cell_ids: list[int] | np.ndarray,
    region_idx: np.ndarray,
    n_cells: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Control cell set outside target set with exact per-region counts matching target set."""
    t = np.unique(np.asarray(target_cell_ids, dtype=np.int64).reshape(-1))
    ri = np.asarray(region_idx, dtype=np.int64).reshape(-1)
    n_reg = int(ri.max()) + 1 if ri.size else 0
    t_reg_counts = np.bincount(ri[t], minlength=n_reg) if t.size else np.zeros(n_reg, dtype=np.int64)
    in_t = np.zeros(int(n_cells), dtype=bool)
    in_t[t] = True
    chosen: list[int] = []
    for r in range(n_reg):
        need = int(t_reg_counts[r])
        if need <= 0:
            continue
        cand = np.where((ri == r) & (~in_t))[0].astype(np.int64)
        if cand.size < need:
            raise ValueError(f"region {r} has only {cand.size} outside cells for need {need}")
        pick = rng.choice(cand, size=need, replace=False).astype(np.int64)
        chosen.extend(int(x) for x in pick.tolist())
    out = np.sort(np.asarray(chosen, dtype=np.int64))
    exact = bool(out.size == t.size and np.unique(out).size == out.size and not np.any(np.isin(out, t)))
    out_reg_counts = np.bincount(ri[out], minlength=n_reg) if out.size else np.zeros(n_reg, dtype=np.int64)
    return {
        "cell_ids": [int(x) for x in out.tolist()],
        "n_cells": int(out.size),
        "exact_n_match": exact,
        "per_region_counts_matched_exact": bool(np.array_equal(out_reg_counts, t_reg_counts)),
        "disjoint_from_target": bool(not np.any(np.isin(out, t))),
    }


def internal_edges_mask(src: np.ndarray, dst: np.ndarray, cell_ids: list[int] | np.ndarray, n: int) -> np.ndarray:
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    mask_c = np.zeros(int(n), dtype=bool)
    ids = np.asarray(cell_ids, dtype=np.int64).reshape(-1)
    mask_c[ids] = True
    return mask_c[s] & mask_c[d]


def select_random_edges_exact(pool_eids: np.ndarray, n_cut: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform without-replacement exact `n_cut` distinct edge IDs from `pool_eids` (sorted return)."""
    pool = np.unique(np.asarray(pool_eids, dtype=np.int64).reshape(-1))
    n_c = int(n_cut)
    if n_c < 0 or n_c > pool.size:
        raise ValueError(f"n_cut {n_c} outside [0, {pool.size}]")
    if n_c == 0:
        return np.zeros(0, dtype=np.int64)
    return np.sort(rng.choice(pool, size=n_c, replace=False).astype(np.int64))


def select_central_into_pool_edges(
    metric_vals_per_edge: np.ndarray,
    pool_eids: np.ndarray,
    n_cut: int,
) -> np.ndarray:
    """Top `n_cut` edges in `pool_eids` by metric descending (ties -> smaller original edge index)."""
    vals = np.asarray(metric_vals_per_edge, dtype=np.float64).reshape(-1)
    pool = np.unique(np.asarray(pool_eids, dtype=np.int64).reshape(-1))
    n_c = int(n_cut)
    if n_c < 0 or n_c > pool.size:
        raise ValueError(f"n_cut {n_c} outside [0, {pool.size}]")
    v_pool = vals[pool]
    order = np.lexsort((pool, -v_pool))[:n_c]
    return np.sort(pool[order].astype(np.int64))


def region_pair_key(src: np.ndarray, dst: np.ndarray, region_idx: np.ndarray, n_reg: int = 6) -> np.ndarray:
    ri = np.asarray(region_idx, dtype=np.int64).reshape(-1)
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    return ri[s] * int(n_reg) + ri[d]


def select_region_pair_matched_control_edges(
    src: np.ndarray,
    dst: np.ndarray,
    region_idx: np.ndarray,
    target_eids: np.ndarray,
    rng: np.random.Generator,
    n_reg: int = 6,
    is_exc_edge_np: np.ndarray | None = None,
) -> dict[str, Any]:
    """Control edge set with EXACT same count and exact stratum counts as `target_eids`.

    Stratum key is `(region_pair, source_is_exc)` when `is_exc_edge_np` given (so exc/inh permutation
    counts also match exactly), else `region_pair`. Drawn uniformly without replacement from
    non-target edges of each matching stratum. Records any shortfall and fills globally so
    total `len == n_target` exact is preserved.
    """
    n = int(max(int(src.max(initial=-1)), int(dst.max(initial=-1)))) + 1
    t = np.unique(np.asarray(target_eids, dtype=np.int64).reshape(-1))
    n_t = int(t.size)
    t_keys = np.sort(np.asarray(src, dtype=np.int64)[t] * np.int64(n) + np.asarray(dst, dtype=np.int64)[t])
    all_e = np.arange(int(src.size), dtype=np.int64)
    rp_all = region_pair_key(src, dst, region_idx, n_reg)
    rp_t = region_pair_key(src[t], dst[t], region_idx, n_reg)
    if is_exc_edge_np is not None:
        ex = np.asarray(is_exc_edge_np, dtype=np.int64).reshape(-1) > 0
        strat_all = rp_all * 2 + ex.astype(np.int64)
        strat_t = rp_t * 2 + ex[t].astype(np.int64)
    else:
        strat_all = rp_all
        strat_t = rp_t
    if n_t == 0:
        return {"eids": [], "n_selected": 0, "exact_n_match": True, "stratum_counts_matched_exact": True, "region_pair_counts_matched_exact": True, "shortfall_fallback_n": 0, "disjoint_from_target": True}

    target_st, target_counts = np.unique(strat_t, return_counts=True)
    in_t_global = np.zeros(all_e.size, dtype=bool)
    in_t_global[t] = True
    picked: list[np.ndarray] = []
    already_picked = np.zeros(all_e.size, dtype=bool)
    shortfall_total = 0
    for st_k, cnt in zip(target_st.tolist(), target_counts.tolist()):
        cand = np.where((strat_all == int(st_k)) & (~in_t_global) & (~already_picked))[0].astype(np.int64)
        take = min(int(cnt), int(cand.size))
        if take > 0:
            p = np.sort(rng.choice(cand, size=take, replace=False).astype(np.int64))
            picked.append(p)
            already_picked[p] = True
        if take < int(cnt):
            shortfall_total += int(cnt - take)
    if shortfall_total > 0:
        rem = np.where((~in_t_global) & (~already_picked))[0].astype(np.int64)
        if rem.size < shortfall_total:
            raise ValueError("insufficient non-target edges to complete exact control count")
        p_rem = np.sort(rng.choice(rem, size=shortfall_total, replace=False).astype(np.int64))
        picked.append(p_rem)

    ctrl = np.sort(np.concatenate(picked).astype(np.int64)) if picked else np.zeros(0, dtype=np.int64)
    same_st_hist = True
    for st_k in np.unique(strat_t).tolist():
        if int(np.sum(strat_all[ctrl] == st_k)) != int(np.sum(strat_t == st_k)):
            same_st_hist = False
            break
    same_rp_hist = True
    for rp in np.unique(rp_t).tolist():
        if int(np.sum(rp_all[ctrl] == rp)) != int(np.sum(rp_t == rp)):
            same_rp_hist = False
            break
    all_keys_ctrl = np.asarray(src, dtype=np.int64)[ctrl] * np.int64(n) + np.asarray(dst, dtype=np.int64)[ctrl]
    keys_disjoint = bool(np.unique(np.concatenate([t_keys, all_keys_ctrl])).size == t_keys.size + all_keys_ctrl.size)
    return {
        "eids": ctrl.astype(np.int64).tolist(),
        "n_selected": int(ctrl.size),
        "exact_n_match": bool(ctrl.size == n_t),
        "stratum_counts_matched_exact": bool(same_st_hist and shortfall_total == 0),
        "region_pair_counts_matched_exact": bool(same_rp_hist and shortfall_total == 0),
        "shortfall_fallback_n": int(shortfall_total),
        "disjoint_from_target": keys_disjoint and bool(np.unique(np.concatenate([t, ctrl])).size == n_t + ctrl.size),
    }


def pathway_eids_rule(
    src: np.ndarray,
    dst: np.ndarray,
    n: int,
    patch_a_ids: np.ndarray,
    o_ids: np.ndarray,
    sens_region_cell_mask: np.ndarray,
    min_pool: int = 100,
) -> dict[str, Any]:
    """Target pathway pool = patch-A -> O edges; deterministic fallback to sens-region -> O if < min_pool."""
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    pa = np.zeros(int(n), dtype=bool)
    om = np.zeros(int(n), dtype=bool)
    pa[np.asarray(patch_a_ids, dtype=np.int64).reshape(-1)] = True
    om[np.asarray(o_ids, dtype=np.int64).reshape(-1)] = True
    m1 = pa[s] & om[d]
    e1 = np.where(m1)[0].astype(np.int64)
    if e1.size >= int(min_pool):
        return {"eids": e1.tolist(), "pool_rule": "patch_A_to_O_direct_synapses", "n_pool": int(e1.size), "fallback_used": False}
    sm = np.asarray(sens_region_cell_mask, dtype=bool)
    if sm.shape != (int(n),):
        raise ValueError("sens_region_cell_mask must have length n")
    m2 = sm[s] & om[d]
    e2 = np.where(m2)[0].astype(np.int64)
    return {"eids": e2.tolist(), "pool_rule": "fallback_sens_region_to_O_direct_synapses", "n_pool": int(e2.size), "fallback_used": True}


def sustained_recovery_from_checkpoints(
    checkpoints: list[dict[str, Any]],
    pre_score_777: float,
    pre_score_ind: float,
    sustain_frac_of_pre: float,
    floor_777: float,
    floor_ind: float,
) -> dict[str, Any]:
    """Functional recovery sustain & time on task-behaviour scores (never raw rate).

    A checkpoint passes iff s_777 >= max(floor_777, sustain_frac*pre_777) AND
    s_ind >= max(floor_ind, sustain_frac*pre_ind).
    Sustain requires TWO consecutive passing checkpoints; recovery time = recovery_ticks of the
    FIRST of that consecutive pair. If never sustained, censored at last checkpoint's recovery_ticks
    (`functional_recovery_time_ticks = None`, `functional_recovery_censored = True`) — never dropped.
    """
    cps = sorted(checkpoints, key=lambda c: int(c["recovery_ticks"]))
    flags: list[bool] = []
    for c in cps:
        ok = (
            float(c["score_777"]) >= max(float(floor_777), float(sustain_frac_of_pre) * float(pre_score_777))
            and float(c["score_ind"]) >= max(float(floor_ind), float(sustain_frac_of_pre) * float(pre_score_ind))
        )
        flags.append(bool(ok))
    first_pair_i = None
    for i in range(len(cps) - 1):
        if flags[i] and flags[i + 1]:
            first_pair_i = i
            break
    last_tick = int(cps[-1]["recovery_ticks"]) if cps else 0
    if first_pair_i is not None:
        return {
            "functional_recovery_time_ticks": int(cps[first_pair_i]["recovery_ticks"]),
            "functional_recovery_censored": False,
            "ever_reached_sustain_single_checkpoint": bool(any(flags)),
            "ever_sustained_two_consecutive": True,
            "checkpoint_recovery_ticks": [int(c["recovery_ticks"]) for c in cps],
            "checkpoint_sustain_flags": flags,
            "censor_time_ticks_if_censored": None,
            "sustain_rule": "score_777>=max(floor_777, frac*pre_777) and score_ind>=max(floor_ind, frac*pre_ind) at 2 consecutive checkpoints; time = first tick of pair",
        }
    return {
        "functional_recovery_time_ticks": None,
        "functional_recovery_censored": True,
        "ever_reached_sustain_single_checkpoint": bool(any(flags)),
        "ever_sustained_two_consecutive": False,
        "checkpoint_recovery_ticks": [int(c["recovery_ticks"]) for c in cps],
        "checkpoint_sustain_flags": flags,
        "censor_time_ticks_if_censored": int(last_tick),
        "sustain_rule": "score_777>=max(floor_777, frac*pre_777) and score_ind>=max(floor_ind, frac*pre_ind) at 2 consecutive checkpoints; time = first tick of pair",
    }
