"""Tests for A3D Step 5 emergent organization analysis and branch causal tests."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from ncalive_brain.checkpoint import load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit import metrics
from ncalive_brain.microcircuit.a3d_causal_select import (
    det_seed,
    internal_edges_mask,
    pathway_eids_rule,
    select_assembly_c,
    select_central_into_pool_edges,
    select_random_edges_exact,
    select_region_matched_control_cells,
    select_region_pair_matched_control_edges,
    sustained_recovery_from_checkpoints,
)
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config, scale_a3d_scaffold_size
from ncalive_brain.microcircuit.a3d_edge_accounting import (
    pair_keys,
    resolve_pair_keys_to_eids,
    s_ampa_partition_accounting,
)
from ncalive_brain.microcircuit.a3d_hashes import assert_no_dense_node_pair_tensors, sha256_file
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_sparse_graph import (
    ari_labels,
    coactivity_correlation_and_graph,
    label_propagation_undirected,
    modularity_undirected,
    sparse_motif_stats,
    undirected_binary_csr,
)
from ncalive_brain.microcircuit.a3d_step5_analysis import (
    ARMS_4,
    FAMILY_ROLE_MAP,
    MOTIF_STAT_KEYS,
    assemble_step5_summary,
    compute_snapshot_pair_change_from_arrays,
    eval_causal_hypotheses,
    exact_corr_perm_test,
    exact_group_diff_perm_p,
)
from ncalive_brain.microcircuit.a3d_step5_workers import (
    worker_step5_causal_perturb,
    worker_step5_causal_pre_probe,
    worker_step5_causal_recovery,
    worker_step5_dispatch,
    worker_step5_motif_nulls,
    worker_step5_snapshot_analysis,
)
from ncalive_brain.microcircuit.a3d_structural import DEFAULT_STRUCTURAL_CAPS
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
STEP4_YAML = ROOT / "configs/microcircuit/a3d_curriculum_4k.yaml"
STEP5_OFFICIAL_JSON = ROOT / "docs/data/mc_a3d_step5_organization.json"


# ------------------------------------------------------------------ sparse motifs vs metrics exact equivalence


def _rand_directed_pairs(rng: np.random.Generator, n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    s = rng.integers(0, n, size=m * 2 + 64)
    d = rng.integers(0, n, size=m * 2 + 64)
    seen = set()
    ss, dd = [], []
    for a, b in zip(s.tolist(), d.tolist()):
        if a == b or (a, b) in seen:
            continue
        seen.add((a, b))
        ss.append(a)
        dd.append(b)
        if len(ss) >= m:
            break
    return np.asarray(ss, dtype=np.int64), np.asarray(dd, dtype=np.int64)


@pytest.mark.parametrize("n,m,seed", [(40, 160, 11), (90, 500, 12), (150, 900, 13)])
def test_sparse_motif_stats_exact_equivalence_vs_metrics(n, m, seed):
    rng = np.random.default_rng(seed)
    src, dst = _rand_directed_pairs(rng, n, m)
    pos = rng.uniform(-300, 300, size=(n, 3))
    ref = metrics.structural_network_stats(src, dst, pos)
    sp_st = sparse_motif_stats(src, dst, pos, n)
    assert sp_st["E"] == ref["E"]
    for k in ("mutual_dyads", "transitive_triangles", "chain3_no_shortcut", "cycles_3"):
        assert abs(float(sp_st[k]) - float(ref[k])) < 1e-9, (k, sp_st[k], ref[k])
    for k in ("reciprocity_frac_edges", "mean_local_clustering_undirected", "mean_in_degree", "in_degree_std", "out_degree_std", "length_mean_um", "length_median_um", "length_p90_um", "lateral_length_mean_um"):
        assert abs(float(sp_st[k]) - float(ref[k])) < 1e-5, (k, sp_st[k], ref[k])


def test_sparse_motif_never_calls_dense_metrics_helpers(monkeypatch):
    def _boom(*a, **kw):
        raise AssertionError("dense metrics helper must not be called by Step 5 sparse path")

    monkeypatch.setattr(metrics, "adjacency_from_edges", _boom)
    monkeypatch.setattr(metrics, "structural_network_stats", _boom)
    monkeypatch.setattr(metrics, "erdos_renyi_adjacency", _boom)
    rng = np.random.default_rng(5)
    src, dst = _rand_directed_pairs(rng, 600, 4000)
    st = sparse_motif_stats(src, dst, None, 600)
    assert st["E"] == len(src) and st["N"] == 600 and np.isfinite(st["mean_local_clustering_undirected"])


def test_spatial_and_er_nulls_and_summarize_both_families():
    rng = np.random.default_rng(21)
    n = 120
    # Clustered positions so 50 um distance bins non-trivial.
    centers = np.asarray([[0, 0, 0], [400, 0, 0], [800, 0, 0]], dtype=np.float64)
    pos = centers[rng.integers(0, 3, size=n)] + rng.normal(0, 40, size=(n, 3))
    src, dst = _rand_directed_pairs(rng, n, 900)
    from ncalive_brain.microcircuit.a3d_sparse_graph import erdos_renyi_edges, spatial_degree_preserving_null_edges

    s_sp, d_sp, info_sp = spatial_degree_preserving_null_edges(src, dst, pos, 20_000, np.random.default_rng(77), bin_width_um=50.0)
    assert info_sp["all_null_invariants_ok"]
    assert info_sp["accepted_swaps"] > 0
    assert info_sp["out_degree_preserved_exact"] and info_sp["in_degree_preserved_exact"] and info_sp["edge_distance_bins_preserved_exact"]

    s_er, d_er, info_er = erdos_renyi_edges(n, 900, np.random.default_rng(78))
    assert info_er["exact_M"] and info_er["no_autapses"] and s_er.size == 900

    obs = sparse_motif_stats(src, dst, pos, n)
    from ncalive_brain.microcircuit.a3d_step5_analysis import summarize_motif_nulls

    null_rows = []
    for fam in ("spatial", "er"):
        stats_list = []
        invs = []
        for k in range(4):
            r = np.random.default_rng(100 + k + (0 if fam == "spatial" else 50))
            if fam == "spatial":
                sn, dn, ii = spatial_degree_preserving_null_edges(src, dst, pos, 20_000, r)
                invs.append(bool(ii["all_null_invariants_ok"]))
            else:
                sn, dn, ii = erdos_renyi_edges(n, 900, r)
                invs.append(bool(ii["exact_M"] and ii["no_autapses"]))
            stats_list.append(sparse_motif_stats(sn, dn, pos, n))
        null_rows.append({
            "graph_key": "g0|base", "family": fam, "ok": True, "n_null_returned": 4,
            "null_stats_list": stats_list, "null_invariants_ok_list": invs,
            "all_null_invariants_ok": all(invs), "accepted_swaps_values": [100.0] if fam == "spatial" else [],
        })
    out = summarize_motif_nulls({"g0|base": obs}, null_rows, 4)
    blk = out["per_graph"]["g0|base"]
    assert blk["ok"] and blk["spatial_null_invariants_all_ok"] and blk["er_null_invariants_all_ok"]
    assert blk["against_spatial_degree_preserving_nulls"] and blk["against_erdos_renyi_nulls"]
    for mk in MOTIF_STAT_KEYS:
        assert mk in blk["against_spatial_degree_preserving_nulls"] and mk in blk["against_erdos_renyi_nulls"]


# ------------------------------------------------------------------ communities, modularity, ARI


def _brute_modularity(a: np.ndarray, labels: np.ndarray) -> float:
    n = a.shape[0]
    k = a.sum(axis=1)
    two_m = float(a.sum())
    if two_m <= 0:
        return 0.0
    q = 0.0
    for i in range(n):
        for j in range(n):
            if labels[i] == labels[j]:
                q += a[i, j] / two_m - (k[i] * k[j]) / (two_m * two_m)
    return float(q)


def _brute_ari(a: list[int], b: list[int]) -> float:
    n = len(a)
    comb = lambda x: x * (x - 1) / 2.0
    s_nij = 0.0
    labels_a = sorted(set(a))
    labels_b = sorted(set(b))
    for la in labels_a:
        for lb in labels_b:
            s_nij += comb(sum(1 for x, y in zip(a, b) if x == la and y == lb))
    sum_a = sum(comb(sum(1 for x in a if x == la)) for la in labels_a)
    sum_b = sum(comb(sum(1 for x in b if x == lb)) for lb in labels_b)
    tot = comb(n)
    exp = sum_a * sum_b / tot
    mx = 0.5 * (sum_a + sum_b)
    return 1.0 if abs(mx - exp) < 1e-12 else (s_nij - exp) / (mx - exp)


def test_label_propagation_modularity_and_ari_exact():
    # Two well-separated planted blocks:
    rng = np.random.default_rng(31)
    n = 40
    adj = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j and ((i // 20) == (j // 20) and rng.random() < 0.5 or (i // 20) != (j // 20) and rng.random() < 0.01):
                adj[i, j] = 1.0
    u = np.maximum(adj, adj.T)
    np.fill_diagonal(u, 0.0)
    u_csr = sp.csr_matrix(u)
    lbl1, info1 = label_propagation_undirected(u_csr, max_iter=50, weighted=False)
    lbl2, _ = label_propagation_undirected(u_csr, max_iter=50, weighted=False)
    assert np.array_equal(lbl1, lbl2)
    assert info1["converged_no_change"] is True
    planted = np.asarray([0] * 20 + [1] * 20)
    assert ari_labels(lbl1, planted) > 0.9

    for seed in range(4):
        r = np.random.default_rng(100 + seed)
        a = (r.random((15, 15)) < 0.2).astype(np.float64)
        np.fill_diagonal(a, 0.0)
        uu = np.maximum(a, a.T)
        labels = r.integers(0, 4, size=15).astype(np.int64)
        q_sp = modularity_undirected(sp.csr_matrix(uu), labels)
        q_bf = _brute_modularity(uu, labels)
        assert abs(q_sp - q_bf) < 1e-12

    assert ari_labels([0, 0, 1, 1], [0, 0, 0, 0]) == pytest.approx(0.0, abs=1e-12)
    for seed in range(5):
        r = np.random.default_rng(200 + seed)
        la = r.integers(0, 5, size=50).tolist()
        lb = r.integers(0, 4, size=50).tolist()
        assert abs(ari_labels(la, lb) - _brute_ari(la, lb)) < 1e-12
        perm = [10 + int(x) * 3 for x in la]
        assert ari_labels(la, perm) == pytest.approx(1.0, abs=1e-12)


def test_coactivity_graph_determinism_and_structure():
    rng = np.random.default_rng(41)
    t = np.linspace(0, 8 * np.pi, 400)
    base1 = (np.sin(t) > 0).astype(np.float64) + 0.1 * rng.random(400)
    base2 = (np.cos(t) > 0).astype(np.float64) + 0.1 * rng.random(400)
    s = np.zeros((400, 24), dtype=np.float64)
    for c in range(6):
        s[:, c] = base1
        s[:, 6 + c] = base2
    for c in range(12, 24):
        s[:, c] = rng.poisson(0.2, size=400)
    s[:, 23] = 0.0  # zero variance cell
    r, w, meta = coactivity_correlation_and_graph(s, k_coact=4)
    assert np.all(np.isfinite(r))
    assert meta["n_zero_variance_cells"] == 1
    assert (w != w.T).nnz == 0
    assert w.nnz <= 2 * 24 * 4
    lbl, _ = label_propagation_undirected(w, max_iter=50, weighted=True)
    planted = np.asarray([0] * 6 + [1] * 6 + [2] * 12)
    assert ari_labels(lbl[:12], planted[:12]) > 0.5


# ------------------------------------------------------------------ edge-set accounting & pair-key resolution


def test_s_ampa_partition_accounting_exact_hand_and_fuzz():
    # N=10 hand case:
    # pre: (0->5 sa=1), (1->5 sa=2), (2->6 sa=3), (3->7 sa=4), (8->9 sa=1) sum_pre=11
    # cut L = {(0,5), (1,5)} removed pre sum = 3 -> imm: (2->6 sa=3), (3->7 sa=4), (8->9 sa=1.2) sum_imm=8.2
    # end: (2->6 sa=3.5), (3->7 sa=4.1), (0->5 sa=0.8), (4->5 sa=0.6) sum_end=9.0
    # common (2->6, 3->7): term1 = 0.5 + 0.1 = 0.6; removed from imm (8->9 sa=1.2): term0 = -1.2;
    # new & in L: (0->5) -> term2 = 0.8; new outside L: (4->5) -> term3 = 0.6 -> total = -1.2+0.6+0.8+0.6 = +0.8 = 9.0 - 8.2.
    src_pre = np.array([0, 1, 2, 3, 8]); dst_pre = np.array([5, 5, 6, 7, 9]); sa_pre = np.array([1.0, 2.0, 3.0, 4.0, 1.0])
    src_imm = np.array([2, 3, 8]); dst_imm = np.array([6, 7, 9]); sa_imm = np.array([3.0, 4.0, 1.2])
    src_end = np.array([2, 3, 0, 4]); dst_end = np.array([6, 7, 5, 5]); sa_end = np.array([3.5, 4.1, 0.8, 0.6])
    L = np.sort(np.array([5, 15], dtype=np.int64))
    r = s_ampa_partition_accounting(src_pre, dst_pre, sa_pre, src_imm, dst_imm, sa_imm, src_end, dst_end, sa_end, L, 10)
    assert r["partition_identities_ok"] and r["count_identities_ok"]
    assert abs(r["term0_removed_s_ampa_term_signed"] - (-1.2)) < 1e-12
    assert abs(r["term1_surviving_reweight_s_ampa_sum_delta"] - 0.6) < 1e-12
    assert abs(r["term2_exact_lost_reformed_s_ampa_sum_added"] - 0.8) < 1e-12
    assert abs(r["term3_alternative_new_s_ampa_sum_added"] - 0.6) < 1e-12
    assert abs(r["s_ampa_imm_to_end_delta_total"] - 0.8) < 1e-12
    assert abs(r["sum_s_ampa_imm"] - 8.2) < 1e-12 and abs(r["sum_s_ampa_end"] - 9.0) < 1e-12
    assert r["exact_lost_edge_reformation_fraction"] == pytest.approx(0.5)
    assert r["exact_lost_reformed_added_at_end_count"] == 1 and r["alternative_new_edges_at_end_count"] == 1
    assert r["added_at_end_not_imm"] == 2 and r["removed_from_imm_not_end"] == 1 and r["net_edge_change_imm_to_end"] == 1
    assert r["common_surviving_count"] == 2 and abs(r["common_surviving_mean_abs_s_ampa_delta"] - 0.3) < 1e-12
    assert r["lost_disjoint_from_imm_ok"] is True

    # Scoped into node 5 only:
    o5 = np.zeros(10, dtype=bool)
    o5[5] = True
    rs = s_ampa_partition_accounting(src_pre, dst_pre, sa_pre, src_imm, dst_imm, sa_imm, src_end, dst_end, sa_end, L, 10, o5, "into_5")
    assert rs["partition_identities_ok"] and rs["E_imm"] == 0 and rs["E_end"] == 2 and abs(rs["term2_exact_lost_reformed_s_ampa_sum_added"] - 0.8) < 1e-12 and abs(rs["term3_alternative_new_s_ampa_sum_added"] - 0.6) < 1e-12

    # L overlapping E_imm keeps algebra identities True but flags lost_disjoint_from_imm_ok False:
    L_bad = np.array([5, 26], dtype=np.int64)  # 26 = (2,6) is present in E_imm
    rb = s_ampa_partition_accounting(src_pre, dst_pre, sa_pre, src_imm, dst_imm, sa_imm, src_end, dst_end, sa_end, L_bad, 10)
    assert rb["partition_identities_ok"] is True and rb["lost_disjoint_from_imm_ok"] is False

    # 200 random fuzz graphs (arbitrary additions/removals):
    rng = np.random.default_rng(123)
    for _ in range(200):
        def mk(m):
            allk = rng.permutation(50 * 50)
            s = (allk // 50)[0 : m * 3]
            d = (allk % 50)[0 : m * 3]
            k = s != d
            s = s[k][:m]; d = d[k][:m]
            # unique pair keys:
            uk = np.unique(s * 50 + d)
            s = uk // 50; d = uk % 50
            return s, d, rng.uniform(0.05, 2.0, size=s.size)
        s0, d0, a0 = mk(40); s1, d1, a1 = mk(35); s2, d2, a2 = mk(42)
        Lr = rng.choice(2500, size=12, replace=False).astype(np.int64)
        rr = s_ampa_partition_accounting(s0, d0, a0, s1, d1, a1, s2, d2, a2, Lr, 50, np.arange(50) % 2 == 0)
        assert rr["partition_identities_ok"] and rr["count_identities_ok"]


def test_resolve_pair_keys_on_permuted_order():
    src = np.array([3, 1, 2, 0]); dst = np.array([2, 2, 0, 3]); n = 5
    q = np.array([1 * 5 + 2, 0 * 5 + 3], dtype=np.int64)
    eids, info = resolve_pair_keys_to_eids(src, dst, n, q)
    assert info["all_found"] and eids.size == 2
    assert sorted([(int(src[e]), int(dst[e])) for e in eids]) == [(0, 3), (1, 2)]
    _, info_m = resolve_pair_keys_to_eids(src, dst, n, np.array([4 * 5 + 4]))
    assert not info_m["all_found"] and info_m["missing_count"] == 1


def test_causal_selection_rules_and_sustain_pure():
    # Assembly selection capped & deterministic:
    labels = np.asarray([0] * 30 + [1] * 12 + [2] * 5)
    u = sp.csr_matrix(np.ones((47, 47)) - np.eye(47))
    a1 = select_assembly_c(labels, min_size=8, max_size=16, u_csr=u)
    a2 = select_assembly_c(labels, min_size=8, max_size=16, u_csr=u)
    assert a1 == a2 and a1["selected_size"] == 16 and a1["source_community_label"] == 0
    assert select_assembly_c(labels, min_size=50, max_size=16)["cell_ids"] == []

    # Region-matched control cells exact & disjoint & deterministic:
    ri = np.arange(60) % 6
    rng = np.random.default_rng(5)
    t_cells = [0, 6, 1, 7, 8]
    cm1 = select_region_matched_control_cells(t_cells, ri, 60, np.random.default_rng(99))
    cm2 = select_region_matched_control_cells(t_cells, ri, 60, np.random.default_rng(99))
    assert cm1 == cm2 and cm1["exact_n_match"] and cm1["per_region_counts_matched_exact"] and cm1["disjoint_from_target"]

    # Region-pair + transmitter matched control edges exact stratum counts:
    rng_g = np.random.default_rng(77)
    src, dst = _rand_directed_pairs(rng_g, 200, 3000)
    n = 200
    ri_n = np.arange(n) % 4
    edge_exc = (np.arange(len(src)) % 3) != 0
    t_eids = np.arange(0, 60, dtype=np.int64)
    cc = select_region_pair_matched_control_edges(src, dst, ri_n, t_eids, np.random.default_rng(12), n_reg=4, is_exc_edge_np=edge_exc)
    assert cc["exact_n_match"] and cc["stratum_counts_matched_exact"] and cc["region_pair_counts_matched_exact"] and cc["shortfall_fallback_n"] == 0 and cc["disjoint_from_target"]

    # Central vs random exact counts:
    vals = rng_g.uniform(0, 1, size=len(src))
    pool = np.where(dst % 10 == 0)[0]
    n_c = 25
    cen = select_central_into_pool_edges(vals, pool, n_c)
    ran = select_random_edges_exact(pool, n_c, np.random.default_rng(3))
    assert len(cen) == len(ran) == n_c
    top_ref = np.sort(pool[np.argsort(-vals[pool], kind="stable")[:n_c]])
    assert np.array_equal(cen, top_ref)

    # Pathway pool rule + fallback:
    pa_ids = np.array([0, 1]); o_ids = np.array([2, 3])
    sens_mask = np.zeros(n, dtype=bool); sens_mask[:50] = True
    pr1 = pathway_eids_rule(src, dst, n, pa_ids, o_ids, sens_mask, min_pool=5)
    assert pr1["n_pool"] > 0

    # Sustain two-consecutive rule & both-stream requirement:
    cps = [
        {"recovery_ticks": 100, "score_777": 9.0, "score_ind": 9.0},   # passes singly
        {"recovery_ticks": 200, "score_777": 2.0, "score_ind": 9.0},   # fails (ind high but 777 low)
        {"recovery_ticks": 300, "score_777": 9.0, "score_ind": 1.0},   # fails (ind low -> both-stream rule)
        {"recovery_ticks": 400, "score_777": 9.0, "score_ind": 9.0},   # passes 1 of pair
        {"recovery_ticks": 500, "score_777": 9.0, "score_ind": 9.0},   # passes 2 of pair -> time = 400
    ]
    sr = sustained_recovery_from_checkpoints(cps, 10.0, 10.0, 0.8, 2.0, 2.0)
    assert sr["functional_recovery_time_ticks"] == 400 and not sr["functional_recovery_censored"]
    sr_c = sustained_recovery_from_checkpoints(cps[:3], 10.0, 10.0, 0.8, 2.0, 2.0)
    assert sr_c["functional_recovery_time_ticks"] is None and sr_c["functional_recovery_censored"] and sr_c["censor_time_ticks_if_censored"] == 300

    assert det_seed("a", 1) == det_seed("a", 1) and det_seed("a", 1) != det_seed("b", 1) and 0 <= det_seed("a", 1) < 2**32

    # Exact corr and group diff helpers:
    c1 = exact_corr_perm_test([1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12])
    assert abs(c1["pearson_r"] - 1.0) < 1e-12 and c1["n_permutations_enumerated"] == 720 and c1["pearson_perm_p_two_sided"] <= (2.0 / 720.0) + 1e-12
    cdeg = exact_corr_perm_test([1, 1, 1], [2, 3, 4])
    assert cdeg["degenerate_constant_input"] and cdeg["pearson_perm_p_two_sided"] == 1.0
    g = exact_group_diff_perm_p([5.0, 6.0], [1.0, 2.0])
    assert abs(g["mean_diff_a_minus_b"] - 4.0) < 1e-12 and g["n_assignments_enumerated"] == 6


# ------------------------------------------------------------------ hypothesis branch logic pure tests


def _mock_bundle(a777, a_ind, b777, b_ind, r777=3.0):
    return {
        "A_o_ro_777": float(a777), "A_o_ant_777": float(a777), "A_o_ro_ind": float(a_ind), "A_o_ant_ind": float(a_ind),
        "B_o_ro_777": float(b777), "B_o_ant_777": float(b777), "B_o_ro_ind": float(b_ind), "B_o_ant_ind": float(b_ind),
        "R_o_ro_777": float(r777), "A_mean_o_ro_rate_hz_777": 5.0, "B_mean_o_ro_rate_hz_777": 4.0,
        "mean_e_rate_hz_probe_A": 12.0, "nonfinite_ok": True, "weights_frozen_bitwise_all": True,
    }


def test_hypotheses_branch_A_selective_and_branch_B_negative():
    seeds = list(range(6))
    pre_rows = [{"seed": s, "ok": True, "pre_bundle": _mock_bundle(8.0, 8.0, 2.0, 2.0)} for s in seeds]
    rule = {
        "delta_target_min_hz": 1.0, "frac_seeds_positive_required": 0.75, "signflip_one_sided_p_max": 0.05,
        "expected_n_seeds": 6, "seed_group_gain_threshold_hz": 2.0, "learning_verified_pre_A_min_hz": 2.0,
    }
    s4_ctx = {"step4_behavioral_gate_pass": True, "s1_gain_wps_minus_nl": 5.0}

    # Build perturb rows where ONLY H1 assembly is selective on target (target=A_orig, other=B_map):
    pert_rows = []
    for s in seeds:
        for fam, rm in FAMILY_ROLE_MAP.items():
            for kind, rname in rm.items():
                if fam == "assembly" and kind in ("perturb", "control", "sham"):
                    # ctrl A=10, sham A=10.2, pert A=5 -> def_ctrl=5, def_sham=5.2; B ctrl=6, pert=5.8 -> def_ctrl_o=0.2 -> sel=4.8
                    b = _mock_bundle(5.0 if kind == "perturb" else (10.0 if kind == "control" else 10.2), 5.0 if kind == "perturb" else 10.0, 5.8 if kind == "perturb" else 6.0, 5.8 if kind == "perturb" else 6.0)
                    b["B_o_ro_ind"] = 5.8 if kind == "perturb" else 6.0
                else:
                    b = _mock_bundle(8.0, 8.0, 4.0, 4.0)  # pert == ctrl == sham -> zero differential effect for H2/H3
                pert_rows.append({"seed": s, "family": fam, "role": rname, "target_map": "A_orig", "other_map": "B_map", "acute_bundle": b, "ok": True})

    for r in pert_rows:
        r["branch_base_id"] = f"{r['family']}_{r['role']}_{r['seed']}"
    rec_rows = []
    for r in pert_rows:
        for ra in ("weight_only", "weight_plus_structure"):
            rec_rows.append({"branch_base_id": f"{r['family']}_{r['role']}_{r['seed']}", "family": r["family"], "role": r["role"], "recovery_arm": ra, "seed": r["seed"], "checkpoints": [{"recovery_ticks_elapsed": 100, "bundle": r["acute_bundle"]}, {"recovery_ticks_elapsed": 200, "bundle": r["acute_bundle"]}], "ok": True})

    out_a = eval_causal_hypotheses(pre_rows, pert_rows, rec_rows, rule, s4_ctx, seeds)
    assert out_a["branch_A_reproducible_structure_function"] is True and out_a["branch_B_well_supported_negative_result"] is False
    assert out_a["passed_hypothesis_names"] == ["H1_assembly_selective_necessity"]
    assert out_a["task_learning_verified_for_branch_B"] is True

    # Now neutralize H1 too -> negative branch B requires task learning verified:
    for r in pert_rows:
        if r["family"] == "assembly":
            r["acute_bundle"] = _mock_bundle(8.0, 8.0, 4.0, 4.0)
    out_b = eval_causal_hypotheses(pre_rows, pert_rows, rec_rows, rule, s4_ctx, seeds)
    assert out_b["branch_A_reproducible_structure_function"] is False and out_b["branch_B_well_supported_negative_result"] is True

    out_b_notlearned = eval_causal_hypotheses(pre_rows, pert_rows, rec_rows, rule, {"step4_behavioral_gate_pass": False, "s1_gain_wps_minus_nl": 5.0}, seeds)
    assert out_b_notlearned["task_learning_verified_for_branch_B"] is False and out_b_notlearned["branch_B_well_supported_negative_result"] is False


# ------------------------------------------------------------------ real worker integration on small N=400 (in-process)


@pytest.fixture(scope="module")
def small_s5_snap(tmp_path_factory):
    base_tmp = tmp_path_factory.mktemp("s5_small_real")
    cfg4 = A3DConfig.from_yaml(str(STEP4_YAML))
    cs = scale_a3d_scaffold_size(cfg4, 400)
    cs_s = cs.with_structural_updates(
        {
            "interval_ticks": 100, "start_tick": 50, "grace_ticks": 50,
            "max_birth_per_event": 10, "max_prune_natural_per_event": 10,
            "max_candidates_per_update": 500, "candidate_pool_size": 16,
            "major_weight_ds_threshold": 0.5,
        }
    )
    cs_s.validate()
    topo, meta = build_scaffold_3d(cs_s, build_mc_config(cs_s, int(cs_s.scaffold.scaffold_seed)))
    E0 = int(topo.E)
    wl0 = float(meta["total_wiring_length_um"])
    caps = {
        "max_synapses_cap": int(1.25 * E0),
        "max_in_degree_cap": int(cs_s.scaffold.max_in_degree),
        "max_out_degree_cap": int(cs_s.scaffold.max_out_degree),
        "max_wiring_length_um_cap": float(1.3 * wl0),
    }
    org = A3DOrganism(cs_s, seed=int(A3D_LIFE_SEEDS[0]), topology=topo, condition="weight_plus_structure", enable_logging=False)
    c_A = int(org.task.rewarded_cue_in_block(0))
    from ncalive_brain.microcircuit.a3d_curriculum import default_step4_spec_params, set_step4_arm

    spec = default_step4_spec_params(variant="fallback_routing", c_A=c_A, stage_trials=4, episode_reset_ticks=480, n_stages=12)
    set_step4_arm(org, spec, "weight_plus_structure")
    org.record_life_trial_rates = False
    org.step_ticks(600)
    sd = org.state_dict()
    snap_p = base_tmp / "small_wps_snap.pt"
    save_checkpoint_file(sd, str(snap_p))
    org.close_logs()
    del org
    return {
        "snap_p": str(snap_p), "snap_sha": sha256_file(snap_p), "caps": caps,
        "stc": dict(cs_s.structural.__dict__), "cs": cs_s, "c_A": c_A, "c_B": int(1 - c_A),
        "variant": "fallback_routing", "seed": int(A3D_LIFE_SEEDS[0]), "spec": spec,
    }


def _tiny_prep_for_family(fam: str, src: np.ndarray, dst: np.ndarray, n: int, sa: np.ndarray, edge_exc: np.ndarray, ri: np.ndarray) -> dict:
    k_all = pair_keys(src, dst, n)
    in_deg = np.bincount(dst, minlength=n)
    c0 = int(np.argmax(in_deg))
    e_to_c0 = np.where(dst == c0)[0]
    srcs = sorted(set(int(src[e]) for e in e_to_c0[:12].tolist()) | {c0})
    m_int = internal_edges_mask(src, dst, srcs, n)
    pert_k = sorted(int(x) for x in k_all[m_int].tolist())
    loc_pool = np.where((np.isin(src, srcs) | np.isin(dst, srcs)) & (~m_int))[0]
    ctrl_e = select_random_edges_exact(loc_pool, len(pert_k), np.random.default_rng(7))
    ctrl_k = sorted(int(x) for x in k_all[ctrl_e].tolist())

    if fam == "assembly":
        core = {"family": fam, "perturb_cut_keys": pert_k, "control_cut_keys": ctrl_k, "target_map": "A_orig", "other_map": "B_map"}
    elif fam == "pathway_scramble":
        # Build disjoint target and control with exact same exc/inh counts:
        te = np.sort(e_to_c0[: min(20, len(e_to_c0))].astype(np.int64))
        te_exc_n = int(np.sum(edge_exc[te]))
        te_inh_n = int(te.size - te_exc_n)
        in_t = np.zeros(len(src), dtype=bool); in_t[te] = True
        ex_pool = np.where(edge_exc & (~in_t))[0]
        in_pool = np.where((~edge_exc) & (~in_t))[0]
        ce = np.concatenate([
            select_random_edges_exact(ex_pool, te_exc_n, np.random.default_rng(11)),
            select_random_edges_exact(in_pool, te_inh_n, np.random.default_rng(12)),
        ]).astype(np.int64)
        core = {"family": fam, "perturb_perm_keys": sorted(int(x) for x in k_all[te].tolist()), "control_perm_keys": sorted(int(x) for x in k_all[ce].tolist()), "target_map": "A_orig", "other_map": "B_map", "scramble_rng_seed": 77777}
    else:
        pool = np.where(dst % 7 == 0)[0]
        n_c = min(12, int(pool.size))
        ce_top = select_central_into_pool_edges(sa, pool, n_c)
        ce_ran = select_random_edges_exact(pool, n_c, np.random.default_rng(13))
        core = {"family": fam, "perturb_cut_keys": sorted(int(x) for x in k_all[ce_top].tolist()), "control_cut_keys": sorted(int(x) for x in k_all[ce_ran].tolist()), "target_map": "A_orig", "other_map": "B_map"}
    core["selection_sha256"] = "mock_sel_" + fam
    return core


def _dispatch_spawn_seq(jobs: list[dict], dispatch_fn) -> list[dict]:
    from ncalive_brain.microcircuit.pool_context import make_spawn_context

    ctx = make_spawn_context()
    with ctx.Pool(1) as pool:
        return list(pool.map(dispatch_fn, jobs, chunksize=1))


def test_real_step5_workers_small_N_end_to_end(small_s5_snap):
    import sys as _sys

    s = small_s5_snap
    seed = int(s["seed"])
    sample_ids = [int(x) for x in range(0, 400, 6)][:64]  # 64 cells
    job_snap = {
        "worker_kind": "s5_snapshot", "job_key": f"weight_plus_structure_{seed}_0",
        "snapshot_path": s["snap_p"], "expected_snapshot_file_sha256": s["snap_sha"],
        "arm_label": "weight_plus_structure", "seed": seed, "stage_index": 0,
        "c_A": s["c_A"], "c_B": s["c_B"], "variant": s["variant"], "caps": s["caps"],
        "sample_ids": sample_ids, "coact_n_trials": 3, "spont_ticks": 200, "bin_ticks": 10,
        "k_coact": 4, "coact_lp_max_iter": 20, "struct_lp_max_iter": 15, "stream_probe_trials": 4,
        "official_ref_probes": None, "num_threads": 1,
    }
    row_snap = _dispatch_spawn_seq([job_snap], worker_step5_dispatch)[0]
    assert row_snap.get("ok"), row_snap.get("traceback") or row_snap.get("error")
    assert row_snap.get("e_modules_imported_count", 0) == 0
    assert row_snap["graph_checks"]["all_graph_checks_ok"]
    assert row_snap["coact_cross"]["all_recordings_nonfinite_ok"] and row_snap["coact_cross"]["all_recordings_weights_frozen_bitwise"]
    assert row_snap["coact_cross"]["spont_m_env_abs_max"] == 0.0
    assert row_snap["canonical_engine_physics_unchanged_by_all_probes"]
    assert len(row_snap["raw_labels"]["coact_777"]) == 64 and len(row_snap["raw_labels"]["struct"]) == 400

    # Motif null workers (spatial + ER):
    null_jobs_s5 = [
        {
            "worker_kind": "s5_motif_nulls", "graph_key": "g_test", "family": fam, "chunk_index": 0,
            "snapshot_path": s["snap_p"], "null_seeds": [101, 102], "n_swap_attempts": 1500,
            "bin_width_um": 50.0, "enforce_each_edge_bin_preserved": True, "num_threads": 1,
        }
        for fam in ("spatial", "er")
    ]
    pre_job_s5 = {
        "worker_kind": "s5_causal_pre_probe", "seed": seed, "snapshot_path": s["snap_p"],
        "c_A": s["c_A"], "c_B": s["c_B"], "variant": s["variant"], "ind_stream_seed": seed + 10000,
        "stream_probe_trials": 4, "num_threads": 1,
    }
    null_and_pre = _dispatch_spawn_seq(null_jobs_s5 + [pre_job_s5], worker_step5_dispatch)
    for rn in null_and_pre[:2]:
        assert rn.get("ok") and rn["all_null_invariants_ok"] and rn["n_null_returned"] == 2
        assert rn.get("e_modules_imported_count", 0) == 0
    pre_row = null_and_pre[2]
    assert pre_row.get("ok") and pre_row["pre_bundle"]["nonfinite_ok"] and pre_row.get("e_modules_imported_count", 0) == 0

    sd_l = load_checkpoint_file(s["snap_p"], map_location="cpu")
    t_sd = sd_l["engine_sd"]["state"]
    topo_sd = t_sd["topology"]
    src = np.asarray(topo_sd["edge_src"], dtype=np.int64)
    dst = np.asarray(topo_sd["edge_dst"], dtype=np.int64)
    eng_t = build_engine_from_org_sd(sd_l, device="cpu")
    sa = eng_t.state.edge_ch[0, :, eng_t.reg.e_idx("s_ampa")].numpy()
    edge_exc = (eng_t.topo.edge_src_is_exc > 0.5).numpy()
    from ncalive_brain.microcircuit.a3d_step2_workers import _init_phys_state_sha
    phys_sha_late = _init_phys_state_sha(eng_t.state)
    ri = np.asarray(eng_t.topo.phenotype_cell["region_idx"], dtype=np.int64)
    del eng_t, sd_l

    families_roles = [
        ("assembly", "perturb_internal_cut", "prep_a"),
        ("assembly", "control_random_local_pool_cut", "prep_a"),
        ("assembly", "sham", "prep_a"),
        ("pathway_scramble", "perturb_target_pathway", "prep_p"),
        ("central_vs_random_lesion", "lesion_central_into_O", "prep_c"),
    ]
    preps = {
        "prep_a": _tiny_prep_for_family("assembly", src, dst, 400, sa, edge_exc, ri),
        "prep_p": _tiny_prep_for_family("pathway_scramble", src, dst, 400, sa, edge_exc, ri),
        "prep_c": _tiny_prep_for_family("central_vs_random_lesion", src, dst, 400, sa, edge_exc, ri),
    }
    work_root = str(Path(s["snap_p"]).parent / "s5_branch_work")
    pert_jobs = []
    for fam, role, pk in families_roles:
        bid = f"t_{fam}_{role}"
        pert_jobs.append({
            "worker_kind": "s5_causal_perturb", "branch_base_id": bid, "family": fam, "role": role, "seed": seed,
            "snapshot_path": s["snap_p"], "expected_snapshot_file_sha256": s["snap_sha"], "branch_start_tick": 600,
            "expected_init_phys_sha": phys_sha_late, "work_root": work_root, "prep": preps[pk],
            "c_A": s["c_A"], "c_B": s["c_B"], "variant": s["variant"], "ind_stream_seed": seed + 10000,
            "stream_probe_trials": 4, "num_threads": 1,
        })
    pert_rows = _dispatch_spawn_seq(pert_jobs, worker_step5_dispatch)
    for pr, (fam, role, _pk) in zip(pert_rows, families_roles):
        assert pr.get("ok"), (fam, role, pr.get("traceback") or pr.get("error"))
        assert pr["e_modules_imported_count"] == 0
        assert pr["init_phys_state_sha_matches_expected"] and pr["loaded_tick_matches_branch_start_tick"] and pr["lifetime_unchanged_by_perturb"]
        assert pr["acute_bundle"]["nonfinite_ok"] and pr["acute_bundle"]["weights_frozen_bitwise_all"]
        assert pr["logger_after_perturb"]["logger_window_identity_ok"] and pr["logger_after_perturb"]["logger_newline_conservation_ok"]

    # Check exact cut/permutation count matching on real worker outputs:
    assert pert_rows[0]["perturbation"]["n_cut"] == pert_rows[1]["perturbation"]["n_cut"] > 0
    p_scram = pert_rows[3]["perturbation"]
    assert p_scram["multiset_s_ampa_preserved"] and p_scram["multiset_s_nmda_preserved"] and p_scram["unselected_weights_unchanged_bitwise"] and p_scram["n_exc_edges_in_permutation"] >= 0

    # Recovery from assembly perturb post state on weight_only and weight_plus_structure:
    pr_base = pert_rows[0]
    eng_o = build_engine_from_org_sd(load_checkpoint_file(s["snap_p"], map_location="cpu"), device="cpu")
    o_ids = [int(x) for x in np.asarray(eng_o.task.readout_ids).tolist()]
    del eng_o
    rec_jobs = [
        {
            "worker_kind": "s5_causal_recovery", "branch_base_id": pr_base["branch_base_id"], "family": "assembly",
            "role": "perturb_internal_cut", "seed": seed, "recovery_arm": ra,
            "post_ckpt_path": pr_base["post_ckpt_path"], "post_ckpt_file_sha256": pr_base["post_ckpt_file_sha256"],
            "work_root": str(Path(work_root) / "rec"), "recovery_task": {"mode": "cue_response", "cue_set": 0, "c_plus": s["c_A"]},
            "T_rec_ticks": 200, "T_mid_ticks": 100, "caps": s["caps"], "stc_dict": s["stc"],
            "c_A": s["c_A"], "c_B": s["c_B"], "variant": s["variant"], "ind_stream_seed": seed + 10000,
            "stream_probe_trials": 4, "o_ids": o_ids, "n_cells": 400,
            "lost_keys_for_accounting": pr_base.get("lost_keys_for_accounting", []), "num_threads": 1,
        }
        for ra in ("weight_only", "weight_plus_structure")
    ]
    rec_rows_s5 = _dispatch_spawn_seq(rec_jobs, worker_step5_dispatch)
    for ra, rr in zip(("weight_only", "weight_plus_structure"), rec_rows_s5):
        assert rr["e_modules_imported_count"] == 0
        assert rr.get("ok"), (ra, rr.get("traceback") or rr.get("error"))
        assert rr["input_post_ckpt_sha_ok"] and rr["lifetime_step_exact_monotonic"] and rr["m_env_all_segments_match_pure_schedule"]
        assert rr["plasticity_flag_matches_arm"] and rr["structural_flag_matches_arm"] and rr["curriculum_controller_disabled_during_recovery"]
        assert rr["external_cut_prunes_window"] == 0
        assert rr["acct_imm_to_end_all"]["partition_identities_ok"] and rr["acct_imm_to_end_into_O"]["partition_identities_ok"]
        assert rr["logger_over_recovery"]["logger_window_identity_ok"] and rr["logger_over_recovery"]["logger_zero_drop_ok"]
        assert all(c["graph_invariants_all_ok"] and c["eng_bare_untouched_by_probe"] for c in rr["checkpoints"])


def test_step5_workers_subprocess_import_clean():
    import subprocess
    code = (
        "import sys; "
        "import ncalive_brain.microcircuit.a3d_step5_workers; "
        "bad = [m for m in ('ncalive_brain.microcircuit.meta', 'ncalive_brain.microcircuit.ladder', 'ncalive_brain.microcircuit.ladder_run', 'ncalive_brain.microcircuit.eng') if m in sys.modules]; "
        "assert not bad, bad; print('S5_IMPORTS_CLEAN')"
    )
    out = subprocess.run([_sys_executable(), "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "S5_IMPORTS_CLEAN" in out.stdout, out.stderr[-500:]


def _sys_executable() -> str:
    import sys
    return sys.executable


# ------------------------------------------------------------------ full-schema mock assemble tests


def _mock_s5_suite(selective_assembly: bool = True) -> tuple[list, list, list, list, list, list, dict, dict, dict, dict]:
    seeds = [int(s) for s in A3D_LIFE_SEEDS]
    stages = [0, 5, 11]
    mstats = {mk: 0.2 + 0.01 * i for i, mk in enumerate(MOTIF_STAT_KEYS)}
    mstats.update({"mean_in_degree": 32.0, "in_degree_std": 5.0, "out_degree_std": 5.0})

    path_d = {"min_hops": 1.0, "mean_hops_reachable": 2.0, "median_hops_reachable": 2.0, "frac_targets_within_1_hop": 0.5, "frac_targets_within_2_hops": 0.8, "frac_targets_within_3_hops": 0.9, "reachable_fraction": 1.0, "weighted_cost_median_finite": 4.0}
    reg_m = {"region_pair_edge_count": [[10] * 6 for _ in range(6)], "region_pair_s_ampa_sum": [[5.0] * 6 for _ in range(6)], "region_pair_s_drive_sum": [[5.0] * 6 for _ in range(6)]}

    wps_b_vals = {0: 3.0, 1: 4.0, 2: -1.0, 3: -2.0, 4: 5.0, 5: 0.5}
    snap_rows = []
    for arm in ARMS_4:
        for si, s in enumerate(seeds):
            for st in stages:
                a_ro = 8.0 if arm != "no_learning" else 0.3
                b_ro = (wps_b_vals[si] if st == 11 else 4.0) if arm == "weight_plus_structure" else ((4.0 if arm != "no_learning" else 0.2) if arm != "no_learning" else 0.2)
                if arm != "no_learning" and arm != "weight_plus_structure":
                    b_ro = 3.5
                row = {
                    "ok": True, "error": None, "code_version": "mock_cv", "arm_label": arm, "seed": int(s), "stage_index": int(st),
                    "step4_official_reprobe_max_abs_diff": 0.0,
                    "graph_checks": {"all_graph_checks_ok": True},
                    "coact_cross": {
                        "all_recordings_nonfinite_ok": True, "all_recordings_weights_frozen_bitwise": True, "all_recordings_topology_unchanged": True,
                        "spont_m_env_abs_max": 0.0, "sample_ids_sha256": "panel_sha_fixed", "n_sampled_cells": 512,
                        "ari_comm_777_vs_888": 0.25, "ari_comm_777_vs_spont": 0.15,
                    },
                    "coact_777": {"modularity_Q": 0.4, "n_communities": 8, "max_size": 40, "mean_size": 30.0, "within_minus_between_r": 0.15, "mean_r_within_communities": 0.2, "mean_r_between_communities": 0.05},
                    "canonical_engine_physics_unchanged_by_all_probes": True,
                    "rule_parameters_count": 0, "K_latent": 0, "mechanisms_all_false": True, "e_modules_imported_count": 0,
                    "topology_sha256": "topo_fixed_for_all_non_struct", "s_ampa_tensor_sha256": ("nl_fixed_sa" if arm == "no_learning" else f"sa_{arm}_{s}_{st}"),
                    "E": 1000 + (st * 2 if arm in ("weight_plus_structure", "episodic_reset") else 0), "total_wiring_length_um": 500000.0, "mean_s_ampa": 0.8,
                    "motif_stats": dict(mstats),
                    "struct_comm": {"modularity_Q_undirected_binary": 0.3, "n_communities": 6, "max_size": 50, "mean_size": 20.0, "mean_dominant_region_purity_size_ge_20": 0.4},
                    "path_sens_to_O": dict(path_d), "path_patchA_to_O": dict(path_d),
                    "direct_O_input_stats": {
                        "frac_incoming_edges_from_sens_region": 0.1, "frac_in_s_ampa_sum_from_sens_region": 0.12, "frac_in_s_drive_sum_from_sens_region": 0.11,
                        "frac_incoming_edges_from_patchA": 0.05, "frac_in_s_ampa_sum_from_patchA": 0.07,
                    },
                    "stream_probes_777": {m: {"o_ro_diff_hz": (a_ro if m == "A_orig" else (b_ro if m == "B_map" else 5.0))} for m in ("A_orig", "B_map", "seq_or_route")},
                    "region_matrices": reg_m,
                    "raw_labels": {"coact_777": [(i % 16) for i in range(512)], "coact_888": [(i % 16) for i in range(512)], "coact_spont": [(i % 16) for i in range(512)], "struct": [(i % 4) for i in range(64)]},
                }
                snap_rows.append(row)

    motif_graph_key_by_row = {}
    motif_specs_gk = []
    for gname, arm, st in (("init_topo", "no_learning", 0), ("wps_early", "weight_plus_structure", 0), ("wps_late", "weight_plus_structure", 11)):
        gks = []
        for s in ([seeds[0]] if gname == "init_topo" else seeds):
            gk = f"{gname}|{s}"
            motif_graph_key_by_row[f"{arm}|{s}|{st}"] = gk
            gks.append(gk)
        motif_specs_gk.extend(gks)

    null_rows = []
    for gk in motif_specs_gk:
        obs_for_g = next(r["motif_stats"] for r in snap_rows if f"{r['arm_label']}|{r['seed']}|{r['stage_index']}" in motif_graph_key_by_row and motif_graph_key_by_row[f"{r['arm_label']}|{r['seed']}|{r['stage_index']}"] == gk)
        for fam in ("spatial", "er"):
            for chunk in range(2):
                nsts = []
                for k in range(2):
                    d = {mk: float(obs_for_g[mk]) * (1.0 + 0.01 * (k + chunk + 1)) for mk in MOTIF_STAT_KEYS}
                    nsts.append(d)
                null_rows.append({
                    "graph_key": gk, "family": fam, "chunk_index": chunk, "ok": True, "error": None, "code_version": "mock_cv",
                    "all_null_invariants_ok": True, "n_null_returned": 2, "null_stats_list": nsts,
                    "null_invariants_ok_list": [True, True], "accepted_swaps_mean": (50.0 if fam == "spatial" else None),
                    "accepted_swaps_values": ([50.0, 50.0] if fam == "spatial" else []),
                })

    pre_rows = [{"seed": s, "ok": True, "error": None, "code_version": "mock_cv", "pre_init_phys_state_sha": f"init_phys_{s}", "pre_bundle": _mock_bundle(8.0, 8.0, 3.0, 3.0)} for s in seeds]

    pert_rows = []
    for s in seeds:
        for fam, rm in FAMILY_ROLE_MAP.items():
            for kind, rname in rm.items():
                bid = f"{fam}__{rname}__s{s}"
                if fam == "assembly":
                    if kind == "perturb":
                        n_cut = 100
                        b = _mock_bundle(6.0 if selective_assembly else 8.0, 6.0 if selective_assembly else 8.0, 5.8, 5.8)
                    elif kind == "control":
                        n_cut = 100
                        b = _mock_bundle(10.0 if selective_assembly else 8.0, 10.0 if selective_assembly else 8.0, 6.0, 6.0)
                    else:
                        n_cut = 0
                        b = _mock_bundle(10.2 if selective_assembly else 8.0, 10.2 if selective_assembly else 8.0, 6.0, 6.0)
                    p_d = {"n_cut": n_cut}
                elif fam == "pathway_scramble":
                    b = _mock_bundle(8.0, 8.0, 4.0, 4.0)
                    p_d = {"n_cut": 0, "n_selected": (0 if kind == "sham" else 80), "n_exc_edges_in_permutation": (0 if kind == "sham" else 60)}
                else:
                    b = _mock_bundle(8.0, 8.0, 4.0, 4.0)
                    p_d = {"n_cut": (0 if kind == "sham" else 150)}
                p_d.update({
                    "multiset_s_ampa_preserved": True, "multiset_s_nmda_preserved": True, "multiset_s_gaba_preserved": True,
                    "unselected_weights_unchanged_bitwise": True, "cause": ("noop" if kind == "sham" else "cut"),
                })
                pert_rows.append({
                    "ok": True, "error": None, "code_version": "mock_cv", "branch_base_id": bid, "family": fam, "role": rname, "seed": int(s),
                    "init_phys_state_sha": f"init_phys_{s}", "init_phys_state_sha_matches_expected": True, "loaded_tick_matches_branch_start_tick": True,
                    "lifetime_unchanged_by_perturb": True, "positions_unchanged_by_perturb": True, "nonfinite_ok_after_perturb": True,
                    "probe_bare_engine_untouched": True, "acute_bundle": b, "target_map": "A_orig", "other_map": "B_map",
                    "selection_sha256": f"sel_sha_{s}_{fam}", "rule_parameters_count": 0, "K_latent": 0, "mechanisms_all_false": True, "e_modules_imported_count": 0,
                    "comparison_type": "in_silico_model_reliance_only", "biological_claim_ceiling": "algorithmic_level_only",
                    "logger_after_perturb": {"logger_zero_drop_ok": True, "logger_newline_conservation_ok": True, "logger_window_identity_ok": True, "logger_retained_cap_ok": True},
                    "perturbation": p_d,
                })

    # Shared real partition dicts for mock recovery rows:
    s_p = np.array([0, 1]); d_p = np.array([2, 3]); sa_p = np.array([1.0, 2.0])
    s_i = np.array([0, 1]); d_i = np.array([2, 3]); sa_i = np.array([1.0, 2.0])
    s_e = np.array([0, 1]); d_e = np.array([2, 3]); sa_e = np.array([1.1, 2.2])
    acct_all_m = s_ampa_partition_accounting(s_p, d_p, sa_p, s_i, d_i, sa_i, s_e, d_e, sa_e, np.zeros(0, dtype=np.int64), 10)
    acct_o_m = s_ampa_partition_accounting(s_p, d_p, sa_p, s_i, d_i, sa_i, s_e, d_e, sa_e, np.zeros(0, dtype=np.int64), 10, np.array([False, False, True, True] + [False] * 6), "into")

    rec_rows = []
    for pr in pert_rows:
        for ra in ("weight_only", "weight_plus_structure"):
            cps = [
                {
                    "recovery_ticks_elapsed": rt, "bundle": _mock_bundle(8.0, 8.0, 4.0, 4.0), "graph_invariants_all_ok": True,
                    "eng_bare_untouched_by_probe": True, "nonfinite_ok": True, "positions_unchanged_bitwise": True, "spatial_index_rebuild_count": 1,
                }
                for rt in (2400, 4800)
            ]
            for c in cps:
                c["bundle"]["nonfinite_ok"] = True
                c["bundle"]["weights_frozen_bitwise_all"] = True
            rec_rows.append({
                "ok": True, "error": None, "code_version": "mock_cv", "branch_base_id": pr["branch_base_id"], "family": pr["family"],
                "role": pr["role"], "recovery_arm": ra, "seed": pr["seed"], "input_post_ckpt_sha_ok": True, "lifetime_step_exact_monotonic": True,
                "m_env_segment_shas": [f"menv_seg0_s{pr['seed']}", f"menv_seg1_s{pr['seed']}"], "m_env_all_segments_match_pure_schedule": True,
                "plasticity_flag_matches_arm": True, "structural_flag_matches_arm": True, "rule_parameters_count": 0, "K_latent": 0,
                "mechanisms_all_false": True, "e_modules_imported_count": 0, "curriculum_controller_disabled_during_recovery": True,
                "positions_unchanged_over_recovery": True, "spatial_index_rebuild_count_end": 1, "comparison_type": "in_silico_model_reliance_only",
                "external_cut_prunes_window": 0, "operator_births_window": 10, "operator_prunes_window": 10,
                "d_born_by_cause_window": {"create_local_activity": 10}, "d_pruned_by_cause_window": {"prune_weak_strength": 10},
                "acct_imm_to_end_all": acct_all_m, "acct_imm_to_end_into_O": acct_o_m,
                "logger_over_recovery": {"logger_zero_drop_ok": True, "logger_newline_conservation_ok": True, "logger_window_identity_ok": True, "logger_retained_cap_ok": True},
                "checkpoints": cps,
            })

    pair_rows = []
    for arm in ARMS_4:
        for s in seeds:
            pair_rows.append({
                "ok": True, "arm_label": arm, "seed": int(s), "delta_E_total": float(s % 3), "delta_s_ampa_sum_into_O": float(s) * 0.1,
                "common_surviving_mean_abs_ds_ampa": 0.2, "added_at_late_not_early_into_O": float(s % 4), "removed_from_early_not_late_into_O": 1.0,
                "delta_s_ampa_sum_patchA_to_O": float(s % 5) * 0.3, "added_at_late_patchA_to_O": 2.0, "removed_from_early_patchA_to_O": 1.0,
                "delta_A_o_ro_s0_s11": float(s % 3) * 1.2, "delta_B_o_ro_s0_s11": float(s % 2) * 0.5, "delta_A_ridge_acc_s0_s11": 0.05,
            })

    step4_context = {"step4_behavioral_gate_pass": True, "s1_gain_wps_minus_nl": 6.0}
    run_meta = {
        "smoke_mode": False, "is_official": True, "expected_seeds": seeds, "pool_code_versions": ["mock_cv"],
        "git_head_at_pool": "mock_cv", "clean_working_tree_at_pool": True, "pool_wall_time_sec": 100.0,
        "n_null_per_family_locked": 4, "motif_null_graph_keys_expected": list(motif_specs_gk),
        "motif_graph_key_by_row": motif_graph_key_by_row, "null_protocol_locked": {"n_null_per_family": 4},
        "freeze_all_pins_ok": True, "r1_admission_evidence_flag_false": True, "e_experiments_run_zero": True,
        "viewer_e2e_pass": True, "input_snapshot_shas_unchanged_after": True, "step4_raw_jsonl_sha_unchanged_after": True,
    }
    causal_rule = {
        "delta_target_min_hz": 1.0, "frac_seeds_positive_required": 0.75, "signflip_one_sided_p_max": 0.05,
        "expected_n_seeds": 6, "seed_group_gain_threshold_hz": 2.0, "learning_verified_pre_A_min_hz": 2.0,
    }
    return snap_rows, null_rows, pre_rows, pert_rows, rec_rows, pair_rows, step4_context, run_meta, causal_rule, {"all_audit_files_line_counts_exact": True}


def test_assemble_step5_full_mock_branch_A_branch_B_and_corruptions():
    args_a = _mock_s5_suite(selective_assembly=True)
    doc_a = assemble_step5_summary(*args_a)
    assert doc_a["step5_mechanical_gate_pass"] and doc_a["step5_advance_gate_pass"], (doc_a["step5_mechanical_gate_failed_checks"], doc_a["step5_advance_gate_failed_checks"])
    assert doc_a["step5_advance_gate_failed_checks"] == []
    assert doc_a["causal_branch_results"]["branch_A_reproducible_structure_function"] is True
    assert doc_a["causal_branch_results"]["branch_B_well_supported_negative_result"] is False
    assert doc_a["manifests_all_valid"] is True and doc_a["manifest_validation_errors"] == []
    assert all("raw_labels" not in r for r in doc_a["snapshot_compact_rows"])
    for m in doc_a["summary_manifests"]:
        validate_manifest(m)
    b_grp = doc_a["successful_vs_unsuccessful_seed_group_analyses"]["B_map_late_retention_gain_gt_2Hz"]
    assert b_grp["n_high"] == 3 and b_grp["n_low"] == 3 and b_grp["group_split_sufficient_both_ge_2"] is True
    assert "feature_comparisons_high_minus_low" in b_grp

    # Branch B (negative result with verified learning):
    args_b = _mock_s5_suite(selective_assembly=False)
    doc_b = assemble_step5_summary(*args_b)
    assert doc_b["step5_mechanical_gate_pass"] and doc_b["step5_advance_gate_pass"], doc_b["step5_advance_gate_failed_checks"]
    assert doc_b["causal_branch_results"]["branch_A_reproducible_structure_function"] is False
    assert doc_b["causal_branch_results"]["branch_B_well_supported_negative_result"] is True

    # Targeted corruptions each fail mechanical gate with expected named check:
    # 1) cross-branch m_env mismatch:
    c1 = copy.deepcopy(args_b)
    c1[4][0]["m_env_segment_shas"][0] = "corrupted_different_stream"
    d1 = assemble_step5_summary(*c1)
    assert not d1["step5_mechanical_gate_pass"] and "causal_recovery_rows_exact_set_and_schedule_paired_and_accounting_exact" in d1["step5_mechanical_gate_failed_checks"]

    # 2) count mismatch between assembly perturb and control cut:
    c2 = copy.deepcopy(args_a)
    next(r for r in c2[3] if r["family"] == "assembly" and r["role"] == "control_random_local_pool_cut")["perturbation"]["n_cut"] = 99
    d2 = assemble_step5_summary(*c2)
    assert not d2["step5_mechanical_gate_pass"] and "causal_counts_exact_matched_and_sham_noop" in d2["step5_mechanical_gate_failed_checks"]

    # 3) dirty code_version on rows:
    c3 = copy.deepcopy(args_a)
    c3[0][0]["code_version"] = "mock_cv+dirty"
    d3 = assemble_step5_summary(*c3)
    assert not d3["step5_mechanical_gate_pass"] and "single_clean_code_version_matching_git_head" in d3["step5_mechanical_gate_failed_checks"]

    # 4) missing spatial nulls:
    c4 = copy.deepcopy(args_a)
    c4[1][:] = [r for r in c4[1] if r["family"] != "spatial"]
    d4 = assemble_step5_summary(*c4)
    assert not d4["step5_mechanical_gate_pass"] and "motif_nulls_both_families_exact_counts_and_invariants" in d4["step5_mechanical_gate_failed_checks"]


def test_pair_change_features_hand_computed():
    src0 = np.array([0, 1, 2]); dst0 = np.array([10, 10, 11]); sa0 = np.array([1.0, 2.0, 3.0])
    src1 = np.array([1, 3, 4]); dst1 = np.array([10, 10, 11]); sa1 = np.array([2.5, 0.5, 1.5])
    o_ids = np.array([10]); pa_ids = np.array([0, 1])
    ch = compute_snapshot_pair_change_from_arrays(src0, dst0, sa0, src1, dst1, sa1, 20, o_ids, pa_ids)
    # E0=3, E1=3 -> delta 0; into O only dst==10: E0_O=2, E1_O=2; added into O: (3,10) -> 1, removed into O: (0,10) -> 1; common only (1,10) -> common_count 1.
    assert ch["delta_E_total"] == 0 and ch["added_at_late_not_early_into_O"] == 1 and ch["removed_from_early_not_late_into_O"] == 1
    assert ch["common_surviving_count"] == 1 and abs(ch["common_surviving_mean_abs_ds_ampa"] - 0.5) < 1e-12
    # patchA in {0,1} and O={10}: early has (0->10, 1->10) sum=3, late has (1->10 sa=2.5) plus (3->10 not in patchA, 4->11 not in O) -> patchA_O late sum=2.5 -> delta=-0.5
    assert abs(ch["sum_s_ampa_patchA_to_O_early"] - 3.0) < 1e-12 and abs(ch["sum_s_ampa_patchA_to_O_late"] - 2.5) < 1e-12
    assert abs(ch["delta_s_ampa_sum_patchA_to_O"] - (-0.5)) < 1e-12
    assert ch["added_at_late_patchA_to_O"] == 0 and ch["removed_from_early_patchA_to_O"] == 1



def test_step5_official_artifact_integrity():
    assert STEP5_OFFICIAL_JSON.exists(), "official Step 5 artifact must exist"
    doc = json.loads(STEP5_OFFICIAL_JSON.read_text(encoding="utf-8"))
    assert doc["is_official"] is True and doc["step5_advance_gate_pass"] is True
    assert doc["step5_mechanical_gate_pass"] is True
    assert all(doc["step5_advance_gate_checks"].values()) and doc["step5_advance_gate_failed_checks"] == []
    assert doc["manifests_all_valid"] is True and doc["manifest_validation_errors"] == []
    assert doc["freeze_all_pins_ok"] is True and doc["r1_structural_birth_admission_used_as_evidence"] is False
    assert doc["e_experiments_run"] == 0 and doc["new_biological_mechanisms_added_in_step5"] is False
    assert doc["dense_NxN_matrices_used_on_full_graph"] is False and doc["er_nulls_used_alone"] is False
    # Either reproducible structure-function OR well-supported negative result (with task learning verified):
    cr = doc["causal_branch_results"]
    assert (cr["branch_A_reproducible_structure_function"] or cr["branch_B_well_supported_negative_result"]) is True
    if cr["branch_B_well_supported_negative_result"]:
        assert cr["task_learning_verified_for_branch_B"] is True
    for m in doc["summary_manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(doc) is None
    assert verify_repo_freezes_step5()["all_pins_ok"] is True


def verify_repo_freezes_step5():
    from ncalive_brain.microcircuit.a3d_hashes import verify_repo_freezes
    return verify_repo_freezes()
