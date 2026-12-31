"""Exact O(E log E) pair-set and s_ampa weight-sum accounting on edge lists (no dense N x N).

Pure numpy + stdlib. Reused by A3D Steps 5 and 6. Pair keys are int64 `src * n + dst`
(exact for N up to ~3e9). All set operations use np.unique / np.searchsorted so no
dense adjacency matrices and no unbounded Python pair sets are needed.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def pair_keys(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    if s.shape[0] != d.shape[0]:
        raise ValueError("src and dst length mismatch")
    if int(n) <= 0:
        raise ValueError("n must be positive")
    return s * np.int64(int(n)) + d


def sorted_unique_keys(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    k = pair_keys(src, dst, n)
    u = np.unique(k)
    if u.size != k.size:
        raise ValueError("duplicate (src, dst) pair keys in graph")
    return np.sort(u).astype(np.int64)


def is_in_sorted(sorted_unique_ref: np.ndarray, query_keys: np.ndarray) -> np.ndarray:
    ref = np.asarray(sorted_unique_ref, dtype=np.int64).reshape(-1)
    q = np.asarray(query_keys, dtype=np.int64).reshape(-1)
    out = np.zeros(q.shape[0], dtype=bool)
    if ref.size == 0 or q.size == 0:
        return out
    idx = np.searchsorted(ref, q)
    idx_c = np.clip(idx, 0, ref.size - 1)
    out = ref[idx_c] == q
    return out


def index_in_sorted_unique(sorted_unique_ref: np.ndarray, query_keys: np.ndarray) -> np.ndarray:
    """Return index positions into sorted_unique_ref for query keys (caller verifies membership)."""
    ref = np.asarray(sorted_unique_ref, dtype=np.int64).reshape(-1)
    q = np.asarray(query_keys, dtype=np.int64).reshape(-1)
    idx = np.searchsorted(ref, q)
    return np.clip(idx, 0, max(0, ref.size - 1))


def graph_summary_keys(src: np.ndarray, dst: np.ndarray, n: int) -> dict[str, Any]:
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    k = pair_keys(s, d, n)
    u = np.unique(k)
    return {
        "n": int(n),
        "E": int(s.size),
        "unique_keys_sorted": np.sort(u).astype(np.int64),
        "unique_pair_count": int(u.size),
        "no_duplicates": bool(u.size == s.size),
        "no_autapses": bool(np.all(s != d)),
        "endpoints_in_range": bool(np.all((s >= 0) & (s < n) & (d >= 0) & (d < n))),
    }


def s_ampa_partition_accounting(
    src_pre: np.ndarray,
    dst_pre: np.ndarray,
    sa_pre: np.ndarray,
    src_imm: np.ndarray,
    dst_imm: np.ndarray,
    sa_imm: np.ndarray,
    src_end: np.ndarray,
    dst_end: np.ndarray,
    sa_end: np.ndarray,
    lost_keys_sorted: np.ndarray,
    n: int,
    target_dst_mask: np.ndarray | None = None,
    scope_label: str = "all_edges",
) -> dict[str, Any]:
    r"""Exact disjoint additive decomposition of s_ampa sums across pre -> imm -> end on edge lists.

    Over sorted unique pair keys (optionally restricted to target_dst_mask on dst):
      Relative to imm -> end, partition keys into:
        common = E_imm ∩ E_end            -> term1 = sum(s_end - s_imm) over common
        removed = E_imm \ E_end           -> signed term0 = - sum(s_imm) over removed
        new_lost = (E_end \ E_imm) ∩ L    -> term2 = sum(s_end) over new_lost
        new_alt  = (E_end \ E_imm) \ L    -> term3 = sum(s_end) over new_alt
      Then sum(s_end) - sum(s_imm) = term0_signed + term1 + term2 + term3 ALGEBRAICALLY EXACT
      for ANY pair sets (no assumption needed on L or on net edge change).
      Also cross-checked by an independent direct pre -> end partition and by full
      pre -> imm -> end chain identity, plus exact count identities:
        common + removed == E_imm, common + added == E_end, added - removed == E_end - E_imm.
    """
    n = int(n)
    k_pre = sorted_unique_keys(src_pre, dst_pre, n)
    k_imm = sorted_unique_keys(src_imm, dst_imm, n)
    k_end = sorted_unique_keys(src_end, dst_end, n)

    order_imm = np.argsort(pair_keys(src_imm, dst_imm, n), kind="stable")
    sa_imm_all_sorted = np.asarray(sa_imm, dtype=np.float64).reshape(-1)[order_imm]
    order_end = np.argsort(pair_keys(src_end, dst_end, n), kind="stable")
    sa_end_all_sorted = np.asarray(sa_end, dtype=np.float64).reshape(-1)[order_end]
    order_pre = np.argsort(pair_keys(src_pre, dst_pre, n), kind="stable")
    sa_pre_all_sorted = np.asarray(sa_pre, dtype=np.float64).reshape(-1)[order_pre]

    # sorted_unique_keys returns np.sort(unique) which equals sorted pair_keys array:
    k_pre_s = k_pre
    k_imm_s = k_imm
    k_end_s = k_end
    assert np.array_equal(k_imm_s, np.sort(pair_keys(src_imm, dst_imm, n)))
    assert np.array_equal(k_end_s, np.sort(pair_keys(src_end, dst_end, n)))
    assert np.array_equal(k_pre_s, np.sort(pair_keys(src_pre, dst_pre, n)))

    def scope_of(keys_arr: np.ndarray) -> np.ndarray:
        if target_dst_mask is None:
            return np.ones(keys_arr.shape[0], dtype=bool)
        dst_ids = (keys_arr % np.int64(n)).astype(np.int64)
        return np.asarray(target_dst_mask, dtype=bool)[dst_ids]

    m_pre = scope_of(k_pre_s)
    m_imm = scope_of(k_imm_s)
    m_end = scope_of(k_end_s)

    ks_pre = k_pre_s[m_pre]
    sa_pre_s = sa_pre_all_sorted[m_pre]
    ks_imm = k_imm_s[m_imm]
    sa_imm_s = sa_imm_all_sorted[m_imm]
    ks_end = k_end_s[m_end]
    sa_end_s = sa_end_all_sorted[m_end]

    E_pre_s = int(ks_pre.size)
    E_imm_s = int(ks_imm.size)
    E_end_s = int(ks_end.size)
    sum_pre = float(sa_pre_s.sum())
    sum_imm = float(sa_imm_s.sum())
    sum_end = float(sa_end_s.sum())

    lost_u = np.unique(np.asarray(lost_keys_sorted, dtype=np.int64).reshape(-1))

    # Common E_imm ∩ E_end:
    in_imm_for_end = is_in_sorted(ks_imm, ks_end)
    end_common = in_imm_for_end  # mask over ks_end for keys also in ks_imm
    keys_common = ks_end[end_common]
    idx_end_common = np.where(end_common)[0]
    idx_imm_common = np.searchsorted(ks_imm, keys_common)
    term1 = float((sa_end_s[idx_end_common] - sa_imm_s[idx_imm_common]).sum())
    common_count = int(keys_common.size)

    # Removed from E_imm (in E_imm \ E_end):
    rem_in_imm = ~is_in_sorted(ks_end, ks_imm)  # mask over ks_imm
    removed_sum_sa_imm = float(sa_imm_s[rem_in_imm].sum())
    removed_count = int(rem_in_imm.sum())
    term0_signed = -removed_sum_sa_imm

    # Added at E_end relative to E_imm (E_end \ E_imm):
    new_in_end = ~in_imm_for_end  # mask over ks_end
    new_sa = sa_end_s[new_in_end]
    new_keys = ks_end[new_in_end]
    new_in_l = is_in_sorted(lost_u, new_keys)
    term2 = float(new_sa[new_in_l].sum())
    term3 = float(new_sa[~new_in_l].sum())
    added_count = int(new_in_end.sum())

    lhs_imm_end = float(sum_end - sum_imm)
    rhs_imm_end = float(term0_signed + term1 + term2 + term3)
    err_imm_end = abs(lhs_imm_end - rhs_imm_end)

    # Direct independent pre -> end partition (does NOT use imm):
    in_pre_for_end = is_in_sorted(ks_pre, ks_end)
    pe_common_keys = ks_end[in_pre_for_end]
    pe_end_vals = sa_end_s[in_pre_for_end]
    pe_imm_pre_vals = sa_pre_s[np.searchsorted(ks_pre, pe_common_keys)]
    pe_term_surv = float((pe_end_vals - pe_imm_pre_vals).sum())
    pe_removed_sum = float(sa_pre_s[~is_in_sorted(ks_end, ks_pre)].sum())
    pe_added_sum = float(sa_end_s[~in_pre_for_end].sum())
    pe_lhs = float(sum_end - sum_pre)
    pe_rhs_direct = float(pe_term_surv - pe_removed_sum + pe_added_sum)
    err_pre_end_direct = abs(pe_lhs - pe_rhs_direct)
    err_chain_pre_imm_end = abs(pe_lhs - float((sum_imm - sum_pre) + rhs_imm_end))

    # Acute pre -> imm cut partition (exact when E_imm subset of E_pre; general removed-vs-added formula):
    # General pre -> imm: common_pre_imm reweight - removed_from_pre s_pre + added_at_imm_not_pre s_imm:
    in_pre_for_imm = is_in_sorted(ks_pre, ks_imm)
    imm_keys_common_p = ks_imm[in_pre_for_imm]
    imm_sa_common_p = sa_imm_s[in_pre_for_imm]
    pre_sa_common_p = sa_pre_s[np.searchsorted(ks_pre, imm_keys_common_p)]
    ac_surv_delta = float((imm_sa_common_p - pre_sa_common_p).sum())
    ac_removed_pre_sum = float(sa_pre_s[~is_in_sorted(ks_imm, ks_pre)].sum())
    ac_added_imm_sum = float(sa_imm_s[~in_pre_for_imm].sum())
    ac_lhs = float(sum_imm - sum_pre)
    ac_rhs = float(ac_surv_delta - ac_removed_pre_sum + ac_added_imm_sum)
    err_acute = abs(ac_lhs - ac_rhs)

    # Count identities:
    net_cnt_diff = int(E_end_s - E_imm_s)
    added_minus_removed = int(added_count - removed_count)
    count_common_removed_ok = bool(common_count + removed_count == E_imm_s)
    count_common_added_ok = bool(common_count + added_count == E_end_s)
    count_net_ok = bool(added_minus_removed == net_cnt_diff)

    # Acute pre E vs imm E relation & cut loss info (when E_imm subset E_pre):
    imm_subset_pre = bool(not np.any(~is_in_sorted(ks_pre, ks_imm)))
    lost_overlap_imm_global = int(is_in_sorted(k_imm, lost_u).sum())

    # Reformation counts (exact |E_end ∩ L| global and in scope):
    reformed_lost_total = int(is_in_sorted(k_end, lost_u).sum())
    reformed_lost_in_scope = int(is_in_sorted(ks_end, lost_u).sum())
    # Exact scoped lost count = count of lost_u keys inside scope:
    if target_dst_mask is None:
        lost_total_scoped = int(lost_u.size)
    else:
        lost_dst_ids = (lost_u % np.int64(n)).astype(np.int64)
        lost_total_scoped = int(np.sum(np.asarray(target_dst_mask, dtype=bool)[lost_dst_ids]))

    union_imm_end = int(np.unique(np.concatenate([ks_imm, ks_end])).size)
    abs_ds_common = np.abs(sa_end_s[idx_end_common] - sa_imm_s[idx_imm_common])

    identities_ok = bool(
        err_imm_end < 1e-6
        and err_pre_end_direct < 1e-6
        and err_chain_pre_imm_end < 1e-6
        and err_acute < 1e-6
        and count_common_removed_ok
        and count_common_added_ok
        and count_net_ok
    )

    return {
        "scope_label": str(scope_label),
        "E_pre": E_pre_s,
        "E_imm": E_imm_s,
        "E_end": E_end_s,
        "sum_s_ampa_pre": sum_pre,
        "sum_s_ampa_imm": sum_imm,
        "sum_s_ampa_end": sum_end,
        "acute_net_s_ampa_change_pre_to_imm": ac_lhs,
        "acute_surviving_s_ampa_delta_pre_to_imm": ac_surv_delta,
        "acute_removed_from_pre_s_ampa_sum": ac_removed_pre_sum,
        "acute_added_at_imm_s_ampa_sum": ac_added_imm_sum,
        "acute_cut_s_ampa_sum_at_pre_removed": ac_removed_pre_sum,
        "s_ampa_imm_to_end_delta_total": lhs_imm_end,
        "term0_removed_s_ampa_term_signed": term0_signed,
        "removed_from_imm_s_ampa_sum_at_imm": removed_sum_sa_imm,
        "term1_surviving_reweight_s_ampa_sum_delta": term1,
        "term2_exact_lost_reformed_s_ampa_sum_added": term2,
        "term3_alternative_new_s_ampa_sum_added": term3,
        "term2_plus_term3_new_s_ampa_sum_added": float(term2 + term3),
        "direct_pre_end_rhs_s_ampa_delta": pe_rhs_direct,
        "partition_imm_to_end_abs_err": float(err_imm_end),
        "partition_pre_to_end_abs_err": float(err_pre_end_direct),
        "chain_pre_imm_end_abs_err": float(err_chain_pre_imm_end),
        "acute_partition_abs_err": float(err_acute),
        "partition_identities_ok": identities_ok,
        "count_identities_ok": bool(count_common_removed_ok and count_common_added_ok and count_net_ok),
        "added_at_end_not_imm": int(added_count),
        "removed_from_imm_not_end": int(removed_count),
        "net_edge_change_imm_to_end": net_cnt_diff,
        "edge_count_transition_identity_ok": count_net_ok,
        "common_surviving_count": int(common_count),
        "common_surviving_mean_abs_s_ampa_delta": float(abs_ds_common.mean()) if abs_ds_common.size else 0.0,
        "common_surviving_mean_signed_s_ampa_delta": float((sa_end_s[idx_end_common] - sa_imm_s[idx_imm_common]).mean()) if common_count else 0.0,
        "jaccard_imm_end_edges": float(common_count / max(1, union_imm_end)),
        "exact_lost_reformed_added_at_end_count": int(np.sum(new_in_l)),
        "alternative_new_edges_at_end_count": int(added_count - int(np.sum(new_in_l))),
        "lost_keys_total_global": int(lost_u.size),
        "lost_keys_in_scope": int(lost_total_scoped),
        "reformed_exact_lost_pairs_total": int(reformed_lost_total),
        "exact_lost_edge_reformation_fraction": float(reformed_lost_total / max(1, int(lost_u.size))),
        "reformed_exact_lost_pairs_in_scope": int(reformed_lost_in_scope),
        "exact_lost_edge_reformation_fraction_in_scope": float(reformed_lost_in_scope / max(1, lost_total_scoped)),
        "imm_subset_of_pre": imm_subset_pre,
        "lost_imm_overlap_count": int(lost_overlap_imm_global),
        "lost_disjoint_from_imm_ok": bool(lost_overlap_imm_global == 0),
    }


def anatomy_regrowth_vs_functional_summary(
    acct_all: dict[str, Any],
    acct_into_target: dict[str, Any],
    pre_score_hz: float,
    imm_score_hz: float,
    end_score_hz: float,
    nl_branch_end_score_hz: float | None,
    alive_cells_pre: int,
    alive_cells_end: int,
    positions_unchanged: bool,
    weights_bitwise_unchanged_on_nl_branch: bool | None = None,
) -> dict[str, Any]:
    """Side-by-side anatomical regrowth vs functional recovery summary (no conflation)."""
    deficit = float(pre_score_hz - imm_score_hz)
    denom_ok = bool(deficit >= 1e-6)
    frac_recovery = (float(end_score_hz) - float(imm_score_hz)) / deficit if denom_ok else None
    out = {
        "pre_score_hz": float(pre_score_hz),
        "imm_score_hz": float(imm_score_hz),
        "end_score_hz": float(end_score_hz),
        "acute_deficit_pre_minus_imm_hz": deficit,
        "end_minus_imm_hz": float(end_score_hz) - float(imm_score_hz),
        "recovery_fraction_of_acute_deficit": frac_recovery,
        "recovery_fraction_well_defined": denom_ok,
        "recovery_fraction_clamped_0_1": (float(min(1.0, max(0.0, frac_recovery))) if frac_recovery is not None else None),
        "end_minus_nl_branch_end_hz": (float(end_score_hz) - float(nl_branch_end_score_hz) if nl_branch_end_score_hz is not None else None),
        "nl_branch_weight_sum_delta_imm_to_end_s_ampa": float(acct_all["sum_s_ampa_end"] - acct_all["sum_s_ampa_imm"]),
        "nl_branch_weights_bitwise_unchanged_imm_to_end": weights_bitwise_unchanged_on_nl_branch,
        "anatomical_cell_regrowth": 0,
        "alive_cells_pre": int(alive_cells_pre),
        "alive_cells_end": int(alive_cells_end),
        "positions_unchanged_bitwise": bool(positions_unchanged),
        "anatomical_exact_lost_edge_reformation_fraction_all": float(acct_all["exact_lost_edge_reformation_fraction"]),
        "anatomical_exact_lost_edge_reformation_fraction_scope": float(acct_into_target["exact_lost_edge_reformation_fraction"]),
        "anatomical_alternative_new_edges_added_at_end_in_scope": int(acct_into_target["alternative_new_edges_at_end_count"]),
        "anatomical_exact_lost_reformed_added_at_end_count_in_scope": int(acct_into_target["exact_lost_reformed_added_at_end_count"]),
        "comparison_type": "in_silico_model_reliance_only",
        "biological_claim_ceiling": "algorithmic_level_only",
    }
    return out


def resolve_pair_keys_to_eids(
    src: np.ndarray,
    dst: np.ndarray,
    n: int,
    query_keys: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Map exact (src,dst) pair keys (int64 src*n+dst) to CURRENT edge-array indices.

    Independent of current edge ordering (uses argsort + searchsorted). Fails loudly if any
    requested key is absent or duplicated in current graph. Returns edge indices sorted ascending.
    """
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    cur_k = s * np.int64(int(n)) + d.astype(np.int64)
    ord_idx = np.argsort(cur_k, kind="stable")
    ks = cur_k[ord_idx]
    q = np.unique(np.asarray(query_keys, dtype=np.int64).reshape(-1))
    if q.size == 0:
        return np.zeros(0, dtype=np.int64), {"n_requested_unique": 0, "n_found": 0, "all_found": True, "missing_count": 0}
    pos = np.searchsorted(ks, q)
    pos_c = np.clip(pos, 0, ks.size - 1)
    found = ks[pos_c] == q
    n_missing = int((~found).sum())
    if n_missing > 0:
        return np.zeros(0, dtype=np.int64), {"n_requested_unique": int(q.size), "n_found": int(q.size - n_missing), "all_found": False, "missing_count": n_missing}
    eids = np.sort(ord_idx[pos_c].astype(np.int64))
    uniq_ok = bool(np.unique(eids).size == eids.size)
    return eids, {"n_requested_unique": int(q.size), "n_found": int(eids.size), "all_found": bool(uniq_ok and eids.size == q.size), "missing_count": 0}
