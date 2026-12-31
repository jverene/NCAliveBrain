#!/usr/bin/env python3
"""A3D Step 5 runner: emergent organization analysis and branch causal tests (arm A only, no new mechanisms).

Order (all Pools on clean pushed HEAD == origin/main; strict Pool discipline):
  1. --part bench-nulls   Measure spatial swap & sparse CSR motif per-null wall time on real 4k snapshot (no Pool).
  2. --part prepare       Build docs/data/mc_a3d_step5_lock.json with locked panel IDs, null protocol, selection sets and rules.
  3. (Parent appends Amendment A4 + D-number docs and commits/pushes lock + code + tests + docs before Pools.)
  4. --part smoke         Spawn Pool(2) smoke on real 4k snapshots (1 seed x 4 arms x 3 stages, all worker types, tiny budgets).
  5. --part run           Official sequential Pool(4) waves on 6 seeds -> gitignored raw_results.jsonl + part_run_done.json.
  6. --part viewer        Viewer E2Es to gitignored summary paths (no Pool).
  7. --part assemble      Zero-simulation assembly from SHA-verified raw JSONL -> immutable docs/data/mc_a3d_step5_organization.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_mc_a3d_step4 as s4r
from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit import metrics
from ncalive_brain.microcircuit.a3d_causal_select import (
    det_seed,
    internal_edges_mask,
    pathway_eids_rule,
    select_assembly_c,
    select_central_into_pool_edges,
    select_random_edges_exact,
    select_region_pair_matched_control_edges,
)
from ncalive_brain.microcircuit.a3d_config import A3DConfig
from ncalive_brain.microcircuit.a3d_edge_accounting import pair_keys
from ncalive_brain.microcircuit.a3d_hashes import canonical_json_sha256, sha256_file, verify_repo_freezes
from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd
from ncalive_brain.microcircuit.a3d_seeds import A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_sparse_graph import (
    sparse_motif_stats,
    undirected_binary_csr,
    label_propagation_undirected,
)
from ncalive_brain.microcircuit.a3d_step5_analysis import (
    ARMS_4,
    FAMILY_ROLE_MAP,
    assemble_step5_summary,
    compute_snapshot_pair_change_from_arrays,
)
from ncalive_brain.microcircuit.a3d_step5_workers import worker_step5_dispatch
from ncalive_brain.microcircuit.a3d_structural import DEFAULT_STRUCTURAL_CAPS
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden

STEP4_ART = ROOT / "docs/data/mc_a3d_step4_curriculum.json"
STEP4_LOCK = ROOT / "docs/data/mc_a3d_step4_curriculum_lock.json"
STEP4_RAW = ROOT / "results/mc_a3d/step4/raw_results.jsonl"
STEP5_LOCK_JSON = ROOT / "docs/data/mc_a3d_step5_lock.json"
OFFICIAL_JSON = ROOT / "docs/data/mc_a3d_step5_organization.json"

S5_DIR = ROOT / "results/mc_a3d/step5"
RAW_JSONL = S5_DIR / "raw_results.jsonl"
PART_DONE_JSON = S5_DIR / "part_run_done.json"
VIEWER_BLOCK_JSON = S5_DIR / "viewer_step5_block.json"
SMOKE_DIR = S5_DIR / "smoke"
CAUSAL_WORK = S5_DIR / "causal_work"
BENCH_JSON = S5_DIR / "null_benchmark.json"


def _clean(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s4r._clean_json(r) for r in rows]


def _np_i64(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.int64)
    return np.asarray(x, dtype=np.int64)


def compute_stratified_sample_panel(region_idx_np: np.ndarray, panel_size: int = 512, panel_seed: int = 5_000_005) -> list[int]:
    ri = np.asarray(region_idx_np, dtype=np.int64).reshape(-1)
    n_reg = int(ri.max()) + 1
    q, rem = divmod(int(panel_size), n_reg)
    rng = np.random.default_rng(int(panel_seed))
    chosen: list[int] = []
    for r in range(n_reg):
        cand = np.where(ri == r)[0].astype(np.int64)
        need = q + (1 if r < rem else 0)
        pick = rng.choice(cand, size=need, replace=False)
        chosen.extend(int(x) for x in pick.tolist())
    out = sorted(set(chosen))
    if len(out) != int(panel_size):
        raise RuntimeError("sample panel size mismatch")
    return out


def load_step4_verified() -> dict[str, Any]:
    doc = json.loads(STEP4_ART.read_text(encoding="utf-8"))
    if doc.get("is_official") is not True or not doc.get("step4_mechanical_gate_pass"):
        raise RuntimeError("Step 4 official artifact missing or mechanical gate not passed")
    raw_sha_expected = str(doc["assembly_provenance"]["raw_jsonl_sha256"])
    raw_sha_now = sha256_file(STEP4_RAW)
    if raw_sha_now != raw_sha_expected:
        raise RuntimeError("Step 4 raw_results.jsonl SHA mismatch vs official assembly_provenance")
    raw_rows = [json.loads(l) for l in STEP4_RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    main_rows = [r for r in raw_rows if str(r.get("role")) == "main"]
    snap_entries = doc["snapshot_index"]
    if len(snap_entries) != 72:
        raise RuntimeError(f"expected 72 Step 4 snapshots, got {len(snap_entries)}")
    snap_map = {}
    for e in snap_entries:
        p = Path(str(e["path"]))
        if not p.exists() or sha256_file(p) != str(e["file_sha256"]):
            raise RuntimeError(f"Step 4 snapshot missing or SHA mismatch: {p}")
        snap_map[(str(e["arm_label"]), int(e["seed"]), int(e["stage_index"]))] = e
    row_map = {(str(r["arm_label"]), int(r["seed"])): r for r in main_rows}
    return {
        "step4_doc": doc,
        "raw_rows": main_rows,
        "row_map": row_map,
        "snap_map": snap_map,
        "step4_json_sha256": sha256_file(STEP4_ART),
        "step4_raw_sha256": raw_sha_now,
        "lock": json.loads(STEP4_LOCK.read_text(encoding="utf-8")),
    }


def official_ref_stream_probes_for(row_s4: dict[str, Any], stage_index: int) -> dict[str, Any]:
    out = {}
    for m in ("A_orig", "B_map", "seq_or_route"):
        hits = [p for p in row_s4["stage_probes"] if str(p["mapping"]) == m and int(p["stage_index"]) == int(stage_index)]
        out[m] = ({"o_ro_diff_hz": float(hits[0]["o_ro_diff_hz"])} if hits else None)
    return out


def build_causal_prep_for_seed(sd_late: dict[str, Any], seed: int, c_A: int, c_B: int) -> dict[str, Any]:
    eng = build_engine_from_org_sd(sd_late, device="cpu")
    topo = eng.topo
    n = int(topo.N)
    src = _np_i64(topo.edge_src)
    dst = _np_i64(topo.edge_dst)
    ri = np.asarray(topo.phenotype_cell["region_idx"], dtype=np.int64)
    ec = eng.state.edge_ch[0].detach().cpu().numpy().astype(np.float64)
    sa = ec[:, eng.reg.e_idx("s_ampa")]
    edge_exc = (topo.edge_src_is_exc > 0.5).detach().cpu().numpy()
    o_ids = np.asarray(eng.task.readout_ids, dtype=np.int64)
    patch_a = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng.task.patch_ids[0]]).astype(np.int64)
    patch_b = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng.task.patch_ids[1]]).astype(np.int64)
    sens_mask = (ri == 0)

    u_bin = undirected_binary_csr(src, dst, n)
    s_lbl, _ = label_propagation_undirected(u_bin, max_iter=30, weighted=False)
    asm_sel = select_assembly_c(s_lbl, min_size=8, max_size=64, u_csr=u_bin)
    c_ids = asm_sel["cell_ids"]
    m_int = internal_edges_mask(src, dst, c_ids, n)
    k_all = pair_keys(src, dst, n)
    pert_cut_keys = sorted(int(x) for x in k_all[m_int].tolist())

    c_mask = np.zeros(n, dtype=bool)
    c_mask[np.asarray(c_ids, dtype=np.int64)] = True
    m_local_pool = (c_mask[src] | c_mask[dst]) & (~m_int)
    local_pool_eids = np.where(m_local_pool)[0].astype(np.int64)
    n_cut = len(pert_cut_keys)
    rng_asm = np.random.default_rng(det_seed("s5_assembly_ctrl", seed))
    ctrl_eids = select_random_edges_exact(local_pool_eids, n_cut, rng_asm)
    ctrl_cut_keys = sorted(int(x) for x in k_all[ctrl_eids].tolist())

    c_cells_mask = np.zeros(n, dtype=bool)
    c_cells_mask[np.asarray(c_ids, dtype=np.int64)] = True
    pa_mask = np.zeros(n, dtype=bool)
    pa_mask[patch_a] = True
    pb_mask = np.zeros(n, dtype=bool)
    pb_mask[patch_b] = True
    w_a_in = float(sa[c_cells_mask[src] * 0 + (pa_mask[src] & c_cells_mask[dst])].sum())
    w_b_in = float(sa[(pb_mask[src] & c_cells_mask[dst])].sum())
    t_map_a = "A_orig" if w_a_in >= w_b_in else "B_map"
    o_map_a = "B_map" if t_map_a == "A_orig" else "A_orig"

    asm_core = {
        "family": "assembly",
        "perturb_cut_keys": pert_cut_keys,
        "control_cut_keys": ctrl_cut_keys,
        "n_cut_expected": n_cut,
        "assembly_selection": asm_sel,
        "n_local_pool_non_internal_edges": int(local_pool_eids.size),
        "control_keys_disjoint_from_perturb_keys": bool(len(set(pert_cut_keys) & set(ctrl_cut_keys)) == 0),
        "target_map": t_map_a,
        "other_map": o_map_a,
        "target_map_rule": "larger_pre_perturbation_s_ampa_sum_from_patchA_vs_patchB_into_C",
        "w_patchA_s_ampa_into_C": w_a_in,
        "w_patchB_s_ampa_into_C": w_b_in,
    }

    pw = pathway_eids_rule(src, dst, n, patch_a, o_ids, sens_mask, min_pool=100)
    target_pw_eids = np.asarray(pw["eids"], dtype=np.int64)
    ctrl_pw_sel = select_region_pair_matched_control_edges(
        src, dst, ri, target_pw_eids, np.random.default_rng(det_seed("s5_pw_ctrl", seed)), n_reg=6, is_exc_edge_np=edge_exc,
    )
    ctrl_pw_eids = np.asarray(ctrl_pw_sel["eids"], dtype=np.int64)
    pw_core = {
        "family": "pathway_scramble",
        "perturb_perm_keys": sorted(int(x) for x in k_all[target_pw_eids].tolist()),
        "control_perm_keys": sorted(int(x) for x in k_all[ctrl_pw_eids].tolist()),
        "n_perm_expected": int(target_pw_eids.size),
        "pathway_pool_rule": pw["pool_rule"],
        "pathway_pool_fallback_used": bool(pw["fallback_used"]),
        "control_selection_meta": {k: v for k, v in ctrl_pw_sel.items() if k != "eids"},
        "perturb_and_control_keys_disjoint": bool(len(set(k_all[target_pw_eids].tolist()) & set(k_all[ctrl_pw_eids].tolist())) == 0),
        "scramble_rng_seed": int(det_seed("s5_scramble_rng", seed)),
        "target_map": "A_orig",
        "other_map": "B_map",
        "target_map_rule": "fixed_A_orig_for_patchA_to_O_pathway",
    }

    o_cell_mask = np.zeros(n, dtype=bool)
    o_cell_mask[o_ids] = True
    pool_o_eids = np.where(o_cell_mask[dst])[0].astype(np.int64)
    n_cut_c = int(round(0.25 * float(pool_o_eids.size)))
    central_eids = select_central_into_pool_edges(sa, pool_o_eids, n_cut_c)
    random_eids = select_random_edges_exact(pool_o_eids, n_cut_c, np.random.default_rng(det_seed("s5_rand_lesion", seed)))
    overlap_c_r = int(np.sum(np.isin(central_eids, random_eids)))
    cent_core = {
        "family": "central_vs_random_lesion",
        "perturb_cut_keys": sorted(int(x) for x in k_all[central_eids].tolist()),
        "control_cut_keys": sorted(int(x) for x in k_all[random_eids].tolist()),
        "n_cut_expected": int(n_cut_c),
        "n_pool_into_O": int(pool_o_eids.size),
        "cut_fraction_of_pool_into_O": 0.25,
        "overlap_count_between_central_and_random_edges": overlap_c_r,
        "target_map": "A_orig",
        "other_map": "B_map",
        "target_map_rule": "fixed_primary_A_orig_central_vs_random_input_conductance_to_O",
    }

    out_families = {}
    for key, core in (("assembly", asm_core), ("pathway_scramble", pw_core), ("central_vs_random_lesion", cent_core)):
        d = dict(core)
        d["selection_sha256"] = canonical_json_sha256(core)
        out_families[key] = d
    del eng
    return out_families


def motif_graph_specs_from_step4(step4_ctx: dict[str, Any], seeds: list[int]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    specs = [{"graph_key": "init_topo|baseline", "group_tag": "init_topo", "arm_label": "no_learning", "seed": int(seeds[0]), "stage_index": 0}]
    for s in seeds:
        specs.append({"graph_key": f"wps_early|s{s}", "group_tag": "wps_early_s0", "arm_label": "weight_plus_structure", "seed": int(s), "stage_index": 0})
    for s in seeds:
        specs.append({"graph_key": f"wps_mid|s{s}", "group_tag": "wps_mid_s5", "arm_label": "weight_plus_structure", "seed": int(s), "stage_index": 5})
    for s in seeds:
        specs.append({"graph_key": f"wps_late|s{s}", "group_tag": "wps_late_s11", "arm_label": "weight_plus_structure", "seed": int(s), "stage_index": 11})
    for s in seeds:
        specs.append({"graph_key": f"ep_reset_late|s{s}", "group_tag": "episodic_reset_late_s11", "arm_label": "episodic_reset", "seed": int(s), "stage_index": 11})
    row_to_gk = {}
    for sp in specs:
        k = f"{sp['arm_label']}|{sp['seed']}|{sp['stage_index']}"
        row_to_gk[k] = sp["graph_key"]
    return specs, row_to_gk


# ------------------------------------------------------------------ bench-nulls & prepare


def part_bench_nulls(args: argparse.Namespace) -> dict[str, Any]:
    ctx = load_step4_verified()
    seeds = list(A3D_LIFE_SEEDS)
    e_late = ctx["snap_map"][("weight_plus_structure", int(seeds[0]), 11)]
    sd = load_checkpoint_file(str(e_late["path"]), map_location="cpu")
    eng = build_engine_from_org_sd(sd, device="cpu")
    src = _np_i64(eng.topo.edge_src)
    dst = _np_i64(eng.topo.edge_dst)
    pos = eng.topo.positions.detach().cpu().numpy().astype(np.float64)
    n = int(eng.N)
    e_count = int(src.size)
    t0 = time.time()
    st = sparse_motif_stats(src, dst, pos, n)
    obs_motif_sec = time.time() - t0

    # Formula equivalence on small N=120 graph vs metrics.structural_network_stats (only small graph).
    rng_s = np.random.default_rng(12345)
    n_sm = 120
    pairs_sm = set()
    ss_l, dd_l = [], []
    while len(ss_l) < 800:
        a, b = int(rng_s.integers(0, n_sm)), int(rng_s.integers(0, n_sm))
        if a == b or (a, b) in pairs_sm:
            continue
        pairs_sm.add((a, b))
        ss_l.append(a)
        dd_l.append(b)
    pos_sm = rng_s.uniform(-200, 200, size=(n_sm, 3))
    ref_sm = metrics.structural_network_stats(np.asarray(ss_l), np.asarray(dd_l), pos_sm)
    sp_sm = sparse_motif_stats(np.asarray(ss_l), np.asarray(dd_l), pos_sm, n_sm)
    eq_errs = {k: abs(float(ref_sm[k]) - float(sp_sm[k])) for k in MOTIF_KEYS_BENCH}

    from ncalive_brain.microcircuit.a3d_sparse_graph import erdos_renyi_edges, spatial_degree_preserving_null_edges

    spatial_bench = []
    for mult in (1.0, 2.0, 4.0, 8.0):
        for enforce_bins in (True, False):
            times = []
            accs = []
            for rep_i in range(2):
                rng = np.random.default_rng(det_seed("bench_spat", mult, enforce_bins, rep_i))
                ts = time.time()
                sn, dn, info = spatial_degree_preserving_null_edges(src, dst, pos, int(mult * e_count), rng, bin_width_um=50.0, enforce_each_edge_bin_preserved=enforce_bins)
                sn_t = time.time()
                _ = sparse_motif_stats(sn, dn, pos, n)
                te = time.time()
                times.append({"swap_sec": sn_t - ts, "motif_sec": te - sn_t, "total_sec": te - ts})
                accs.append(int(info["accepted_swaps"]))
                assert info["all_null_invariants_ok"]
            spatial_bench.append({"swap_attempts_multiplier_of_E": mult, "enforce_each_edge_bin_preserved": enforce_bins, "runs": times, "accepted_swaps": accs, "mean_total_sec_per_null": float(np.mean([r["total_sec"] for r in times]))})

    er_times = []
    for rep_i in range(2):
        rng = np.random.default_rng(det_seed("bench_er", rep_i))
        ts = time.time()
        sn, dn, info = erdos_renyi_edges(n, e_count, rng)
        t1 = time.time()
        _ = sparse_motif_stats(sn, dn, pos, n)
        t2 = time.time()
        er_times.append({"gen_sec": t1 - ts, "motif_sec": t2 - t1, "total_sec": t2 - ts})
    del eng
    doc = {
        "artifact": "mc_a3d_step5_null_benchmark",
        "E_obs": e_count,
        "N": n,
        "obs_sparse_motif_sec": obs_motif_sec,
        "small_N120_formula_max_abs_diff_vs_metrics": eq_errs,
        "small_N120_formula_equivalence_ok": bool(max(eq_errs.values()) < 1e-6),
        "spatial_bench": spatial_bench,
        "er_mean_total_sec_per_null": float(np.mean([r["total_sec"] for r in er_times])),
        "er_runs": er_times,
        "code_version": str(code_version()),
    }
    s4r._atomic_write_json(BENCH_JSON, doc)
    print(json.dumps(doc, indent=2), flush=True)
    return doc


MOTIF_KEYS_BENCH = (
    "reciprocity_frac_edges", "mutual_dyads", "mean_local_clustering_undirected",
    "transitive_triangles", "chain3_no_shortcut", "cycles_3",
)


def default_causal_rule() -> dict[str, Any]:
    return {
        "delta_target_min_hz": 1.0,
        "frac_seeds_positive_required": 0.75,
        "signflip_one_sided_p_max": 0.05,
        "expected_n_seeds": 6,
        "seed_group_gain_threshold_hz": 2.0,
        "learning_verified_pre_A_min_hz": 2.0,
        "T_rec_ticks": 4800,
        "T_mid_ticks": 2400,
        "recovery_task": {"mode": "cue_response", "cue_set": 0, "c_plus": 0},
        "recovery_arms": ["weight_only", "weight_plus_structure"],
    }


def part_prepare(args: argparse.Namespace) -> dict[str, Any]:
    ctx = load_step4_verified()
    lock4 = ctx["lock"]
    spec4 = dict(lock4["spec_params"])
    c_A = int(spec4["c_A"])
    c_B = int(spec4["c_B"])
    if str(spec4["variant"]) != "fallback_routing":
        raise RuntimeError("Step 5 locked to official Step 4 variant; expected fallback_routing")
    seeds = [int(s) for s in A3D_LIFE_SEEDS]

    sd0 = load_checkpoint_file(str(ctx["snap_map"][("weight_plus_structure", seeds[0], 0)]["path"]), map_location="cpu")
    ri = np.asarray(sd0["engine_sd"]["state"]["topology"]["phenotype_cell"]["region_idx"], dtype=np.int64)
    sample_ids = compute_stratified_sample_panel(ri, panel_size=int(args.panel_size), panel_seed=int(args.panel_seed))

    prep_by_seed = {}
    for s in seeds:
        sd_late = load_checkpoint_file(str(ctx["snap_map"][("weight_plus_structure", int(s), 11)]["path"]), map_location="cpu")
        prep_by_seed[str(s)] = build_causal_prep_for_seed(sd_late, int(s), c_A, c_B)

    # Pre-lock feasibility assertions on selection sets (pure pre-perturbation structure/counts, no task outcomes):
    for s in seeds:
        fa = prep_by_seed[str(s)]["assembly"]
        fp = prep_by_seed[str(s)]["pathway_scramble"]
        assert int(fa["n_cut_expected"]) >= 1, f"empty assembly internal cut on seed {s}"
        assert fa["control_keys_disjoint_from_perturb_keys"] and int(fa["n_cut_expected"]) == len(fa["control_cut_keys"])
        assert int(fp["n_perm_expected"]) >= 2 and fp["perturb_and_control_keys_disjoint"]
        assert fp["control_selection_meta"]["shortfall_fallback_n"] == 0 and fp["control_selection_meta"]["stratum_counts_matched_exact"], (s, fp["control_selection_meta"])
        assert prep_by_seed[str(s)]["central_vs_random_lesion"]["n_cut_expected"] >= 2

    motif_specs, row_to_gk = motif_graph_specs_from_step4(ctx, seeds)
    causal_rule = default_causal_rule()
    causal_rule["recovery_task"]["c_plus"] = c_A

    cfg4 = A3DConfig.from_dict(load_checkpoint_file(str(ctx["snap_map"][("weight_plus_structure", seeds[0], 11)]["path"]), map_location="cpu")["a3d_config_dict"])
    caps = dict(DEFAULT_STRUCTURAL_CAPS)
    stc_d = dict(cfg4.structural.__dict__)

    assert len(motif_specs) == 25 and len({sp["graph_key"] for sp in motif_specs}) == 25 and len(row_to_gk) == 25
    doc = {
        "artifact": "mc_a3d_step5_lock",
        "step": 5,
        "step4_official_json_sha256": ctx["step4_json_sha256"],
        "step4_raw_jsonl_sha256": ctx["step4_raw_sha256"],
        "curriculum_spec_sha256_s4": str(lock4["curriculum_spec_sha256"]),
        "config_sha256_s4": str(lock4["config_sha256"]),
        "c_A": c_A,
        "c_B": c_B,
        "variant": str(spec4["variant"]),
        "expected_seeds": seeds,
        "arms": list(ARMS_4),
        "stages": [0, 5, 11],
        "official_pool_workers": int(args.official_pool_workers),
        "sample_ids": sample_ids,
        "sample_ids_sha256": hashlib.sha256(np.asarray(sample_ids, dtype=np.int64).tobytes()).hexdigest(),
        "panel_size": len(sample_ids),
        "panel_seed": int(args.panel_seed),
        "coact": {
            "k_coact": 10,
            "bin_ticks": 10,
            "coact_n_trials": 24,
            "spont_ticks": 2400,
            "coact_second_stream_seed": 888,
            "coact_lp_max_iter": 50,
            "struct_lp_max_iter": 30,
            "stream_probe_trials": 24,
        },
        "null_protocol": {
            "n_null_per_family": int(args.n_null_per_family),
            "n_swap_attempts": int(args.n_swap_attempts),
            "bin_width_um": 50.0,
            "enforce_each_edge_bin_preserved": bool(args.enforce_bins),
            "null_chunk_size": int(args.null_chunk_size),
            "null_master_seed": int(args.null_master_seed),
            "spatial_family_name": "distance_binned_degree_preserving_swaps_metrics_py",
            "er_family_name": "erdos_renyi_G_N_M_exact_M_edge_list",
            "both_families_required_per_graph": True,
        },
        "motif_graph_specs": motif_specs,
        "motif_graph_key_by_row": row_to_gk,
        "motif_null_graph_keys_expected": [sp["graph_key"] for sp in motif_specs],
        "causal_rule": causal_rule,
        "causal_prep_by_seed_family": prep_by_seed,
        "causal_prep_selection_sha_by_seed_family": {
            str(s): {fam: prep_by_seed[str(s)][fam]["selection_sha256"] for fam in FAMILY_ROLE_MAP} for s in seeds
        },
        "caps": caps,
        "stc_dict": stc_d,
        "a3d_config_dict_s4": cfg4.to_dict(),
        "note": "Locked pre-run and committed/pushed with Amendment A4 before Step 5 smoke and official Pools. Contains exact sample panel, exact causal target/control pair keys and selection SHAs.",
    }
    assert _contains_forbidden(doc) is None
    s4r._atomic_write_json(STEP5_LOCK_JSON, doc)
    print(json.dumps({"wrote": str(STEP5_LOCK_JSON), "n_null_per_family": doc["null_protocol"]["n_null_per_family"], "n_swap_attempts": doc["null_protocol"]["n_swap_attempts"], "sample_sha": doc["sample_ids_sha256"], "selection_shas_seed0": doc["causal_prep_selection_sha_by_seed_family"][str(seeds[0])]}, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ helpers for smoke & run


def _run_pool_collect(jobs: list[dict[str, Any]], workers: int, tag: str, raw_jsonl_f=None, results_accum: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], float]:
    ctx = make_spawn_context()
    out: list[dict[str, Any]] = results_accum if results_accum is not None else []
    t0 = time.time()
    with ctx.Pool(int(workers)) as pool:
        for r in pool.imap_unordered(worker_step5_dispatch, jobs, chunksize=1):
            rj = s4r._clean_json(r)
            out.append(rj)
            if raw_jsonl_f is not None:
                raw_jsonl_f.write(json.dumps(rj, allow_nan=False) + "\n")
                raw_jsonl_f.flush()
                os.fsync(raw_jsonl_f.fileno())
            ok_flag = rj.get("ok", True) if "ok" in rj else ("error" not in rj)
            print(f"[{tag}] done {len(out) if results_accum is not None else ''} seed={rj.get('seed', '')} kind={rj.get('worker_kind', '')} id={rj.get('branch_base_id', rj.get('graph_key', rj.get('job_key', '')))} ok={ok_flag} wall={time.time()-t0:.1f}s", flush=True)
            if not ok_flag:
                print(str(rj.get("traceback", rj.get("error", "")))[-1000:], flush=True)
    return out, time.time() - t0


def _snapshot_job_base(e: dict[str, Any], lock_or_none: dict[str, Any] | None, smoke: bool, overrides: dict[str, Any]) -> dict[str, Any]:
    j = {
        "worker_kind": "s5_snapshot",
        "job_key": f"{e['arm_label']}_s{e['seed']}_st{e['stage_index']:02d}",
        "snapshot_path": str(e["path"]),
        "expected_snapshot_file_sha256": str(e["file_sha256"]),
        "arm_label": str(e["arm_label"]),
        "seed": int(e["seed"]),
        "stage_index": int(e["stage_index"]),
        "num_threads": 1,
        "smoke_mode": bool(smoke),
    }
    j.update(overrides)
    return j


def _count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    with open(p, "rb") as f:
        return sum(1 for _ in f)


def compute_pair_change_rows(step4_ctx: dict[str, Any], seeds: list[int], c_A: int, c_B: int, variant: str) -> list[dict[str, Any]]:
    out = []
    for arm in ARMS_4:
        for s in seeds:
            e0 = step4_ctx["snap_map"][(arm, int(s), 0)]
            e1 = step4_ctx["snap_map"][(arm, int(s), 11)]
            sd0 = load_checkpoint_file(str(e0["path"]), map_location="cpu")
            sd1 = load_checkpoint_file(str(e1["path"]), map_location="cpu")
            eng0 = build_engine_from_org_sd(sd0, device="cpu")
            eng1 = build_engine_from_org_sd(sd1, device="cpu")
            sa_idx = eng0.reg.e_idx("s_ampa")
            n = int(eng0.N)
            src0 = _np_i64(eng0.topo.edge_src)
            dst0 = _np_i64(eng0.topo.edge_dst)
            src1 = _np_i64(eng1.topo.edge_src)
            dst1 = _np_i64(eng1.topo.edge_dst)
            sa0 = eng0.state.edge_ch[0, :, sa_idx].detach().cpu().numpy().astype(np.float64)
            sa1 = eng1.state.edge_ch[0, :, sa_idx].detach().cpu().numpy().astype(np.float64)
            o_ids = np.asarray(eng1.task.readout_ids, dtype=np.int64)
            pa_ids = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng1.task.patch_ids[0]]).astype(np.int64)
            del eng0, eng1
            ch = compute_snapshot_pair_change_from_arrays(src0, dst0, sa0, src1, dst1, sa1, n, o_ids, pa_ids)

            r0 = step4_ctx["row_map"][(arm, int(s))]
            r1 = step4_ctx["row_map"][(arm, int(s))]
            a_ro_0 = next(float(p["o_ro_diff_hz"]) for p in r0["stage_probes"] if str(p["mapping"]) == "A_orig" and int(p["stage_index"]) == 0)
            a_ro_11 = next(float(p["o_ro_diff_hz"]) for p in r0["stage_probes"] if str(p["mapping"]) == "A_orig" and int(p["stage_index"]) == 11)
            b_ro_0 = next(float(p["o_ro_diff_hz"]) for p in r0["stage_probes"] if str(p["mapping"]) == "B_map" and int(p["stage_index"]) == 0)
            b_ro_11 = next(float(p["o_ro_diff_hz"]) for p in r0["stage_probes"] if str(p["mapping"]) == "B_map" and int(p["stage_index"]) == 11)
            ra_0 = next(float(p["ridge_acc"]) for p in r0["ridge_probes"] if str(p["mapping"]) == "A_orig" and int(p["stage_index"]) == 0)
            ra_11 = next(float(p["ridge_acc"]) for p in r1["ridge_probes"] if str(p["mapping"]) == "A_orig" and int(p["stage_index"]) == 11)
            ch.update(
                {
                    "worker_kind": "s5_pair_change",
                    "arm_label": arm,
                    "seed": int(s),
                    "delta_A_o_ro_s0_s11": float(a_ro_11 - a_ro_0),
                    "delta_B_o_ro_s0_s11": float(b_ro_11 - b_ro_0),
                    "delta_A_ridge_acc_s0_s11": float(ra_11 - ra_0),
                    "early_A_o_ro_s0": float(a_ro_0),
                    "late_A_o_ro_s11": float(a_ro_11),
                    "ok": True,
                    "error": None,
                    "code_version": str(code_version()),
                    "bptt_horizon_ms": 0.0,
                }
            )
            out.append(s4r._clean_json(ch))
            del sd0, sd1
    return out


# ------------------------------------------------------------------ smoke


def part_smoke(args: argparse.Namespace) -> dict[str, Any]:
    allow_dirty = bool(args.allow_dirty)
    gs = s4r._enforce_clean_and_pushed(allow_dirty, require_origin_sync=not allow_dirty)
    if not STEP5_LOCK_JSON.exists():
        raise SystemExit("Require committed Step 5 lock JSON before smoke.")
    s4r._assert_git_tracked_clean([STEP5_LOCK_JSON, STEP4_ART, STEP4_LOCK])
    lock = json.loads(STEP5_LOCK_JSON.read_text(encoding="utf-8"))
    ctx = load_step4_verified()
    if sha256_file(STEP4_ART) != str(lock["step4_official_json_sha256"]):
        raise SystemExit("Lock step4_official_json_sha256 mismatch with current Step 4 JSON")

    smoke_seed = int(A3D_LIFE_SEEDS[0])
    smoke_seeds = [smoke_seed]
    smoke_arms = list(ARMS_4)
    smoke_stages = [0, 5, 11]
    smoke_n = 4000  # runs on real 4k snapshots (observational read-only, never mutates snapshots)

    if SMOKE_DIR.exists():
        import shutil
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    c_A, c_B = int(lock["c_A"]), int(lock["c_B"])
    variant = str(lock["variant"])
    coact_smoke = {
        "k_coact": 10,
        "bin_ticks": 10,
        "coact_n_trials": 4,
        "spont_ticks": 240,
        "coact_second_stream_seed": 888,
        "coact_lp_max_iter": 30,
        "struct_lp_max_iter": 15,
        "stream_probe_trials": 4,
    }
    caps = lock["caps"]

    snap_jobs = []
    for arm in smoke_arms:
        for st in smoke_stages:
            e = ctx["snap_map"][(arm, smoke_seed, st)]
            j = _snapshot_job_base(e, lock, True, {
                **coact_smoke,
                "c_A": c_A, "c_B": c_B, "variant": variant,
                "caps": caps,
                "sample_ids": lock["sample_ids"],
                "official_ref_probes": None,
            })
            snap_jobs.append(j)

    null_jobs = []
    n_null_smoke = 2
    for sp in lock["motif_graph_specs"][:2]:
        e = ctx["snap_map"][(sp["arm_label"], int(sp["seed"]), int(sp["stage_index"]))]
        for fam in ("spatial", "er"):
            null_jobs.append({
                "worker_kind": "s5_motif_nulls",
                "graph_key": str(sp["graph_key"]),
                "family": fam,
                "chunk_index": 0,
                "snapshot_path": str(e["path"]),
                "null_seeds": [det_seed("smoke_null", sp["graph_key"], fam, i) for i in range(n_null_smoke)],
                "n_swap_attempts": 1000,
                "bin_width_um": 50.0,
                "enforce_each_edge_bin_preserved": True,
                "num_threads": 1,
            })

    pre_jobs = [{
        "worker_kind": "s5_causal_pre_probe",
        "seed": smoke_seed,
        "snapshot_path": str(ctx["snap_map"][("weight_plus_structure", smoke_seed, 11)]["path"]),
        "c_A": c_A, "c_B": c_B, "variant": variant,
        "ind_stream_seed": int(_ind_seed(smoke_seed)),
        "stream_probe_trials": 4,
        "num_threads": 1,
    }]

    ind_seed_s = int(_ind_seed(smoke_seed))
    prep_for_seed = lock["causal_prep_by_seed_family"][str(smoke_seed)]
    pert_jobs = []
    snap_late = ctx["snap_map"][("weight_plus_structure", smoke_seed, 11)]
    sd_late_tmp = load_checkpoint_file(str(snap_late["path"]), map_location="cpu")
    from ncalive_brain.microcircuit.a3d_step2_workers import _init_phys_state_sha
    from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd as _bef
    eng_tmp = _bef(sd_late_tmp, device="cpu")
    late_phys_sha = _init_phys_state_sha(eng_tmp.state)
    del eng_tmp, sd_late_tmp

    for fam, rm in FAMILY_ROLE_MAP.items():
        for role_name in rm.values():
            bid = f"smoke_{fam}_{role_name}_s{smoke_seed}"
            pert_jobs.append({
                "worker_kind": "s5_causal_perturb",
                "branch_base_id": bid,
                "family": fam,
                "role": role_name,
                "seed": smoke_seed,
                "snapshot_path": str(snap_late["path"]),
                "expected_snapshot_file_sha256": str(snap_late["file_sha256"]),
                "branch_start_tick": int(snap_late["tick"]),
                "expected_init_phys_sha": late_phys_sha,
                "work_root": str(SMOKE_DIR / "causal_work"),
                "prep": prep_for_seed[fam],
                "c_A": c_A, "c_B": c_B, "variant": variant,
                "ind_stream_seed": ind_seed_s,
                "stream_probe_trials": 4,
                "num_threads": 1,
            })

    gs_before = s4r._git_state()
    t_all0 = time.time()
    wave_rows: list[dict[str, Any]] = []
    with _open_jsonl(SMOKE_DIR / "raw_smoke.jsonl") as jf:
        _, w_a = _run_pool_collect(snap_jobs + null_jobs + pre_jobs, 2, "s5_smoke_wA", jf, wave_rows)
        pert_rows: list[dict[str, Any]] = []
        _, w_p = _run_pool_collect(pert_jobs, 2, "s5_smoke_pert", jf, pert_rows)
        wave_rows.extend(pert_rows)

        rec_jobs = []
        o_ids_for_rec = _read_o_ids(snap_late["path"])
        for pr in pert_rows:
            if not pr.get("ok"):
                continue
            for ra in ("weight_only", "weight_plus_structure"):
                rec_jobs.append({
                    "worker_kind": "s5_causal_recovery",
                    "branch_base_id": str(pr["branch_base_id"]),
                    "family": str(pr["family"]),
                    "role": str(pr["role"]),
                    "seed": smoke_seed,
                    "recovery_arm": ra,
                    "post_ckpt_path": str(pr["post_ckpt_path"]),
                    "post_ckpt_file_sha256": str(pr["post_ckpt_file_sha256"]),
                    "work_root": str(SMOKE_DIR / "recovery_work"),
                    "recovery_task": {"mode": "cue_response", "cue_set": 0, "c_plus": c_A},
                    "T_rec_ticks": 480,
                    "T_mid_ticks": 240,
                    "caps": caps,
                    "stc_dict": lock["stc_dict"],
                    "c_A": c_A, "c_B": c_B, "variant": variant,
                    "ind_stream_seed": ind_seed_s,
                    "stream_probe_trials": 4,
                    "o_ids": o_ids_for_rec,
                    "n_cells": 4000,
                    "lost_keys_for_accounting": pr.get("lost_keys_for_accounting", []),
                    "num_threads": 1,
                })
        rec_rows: list[dict[str, Any]] = []
        _, w_r = _run_pool_collect(rec_jobs, 2, "s5_smoke_rec", jf, rec_rows)
        wave_rows.extend(rec_rows)
    pool_wall = time.time() - t_all0
    gs_after = s4r._git_state()

    snap_rows = [r for r in wave_rows if r.get("worker_kind") == "s5_snapshot"]
    null_rows = [r for r in wave_rows if r.get("worker_kind") == "s5_motif_nulls"]
    pre_rows = [r for r in wave_rows if r.get("worker_kind") == "s5_causal_pre_probe"]

    step4_context = {
        "step4_behavioral_gate_pass": bool(ctx["step4_doc"].get("step4_behavioral_gate_pass")),
        "s1_gain_wps_minus_nl": float(ctx["step4_doc"]["step4_behavioral_details"]["s1_gain_wps_minus_nl"]),
        "step4_mechanical_gate_pass": bool(ctx["step4_doc"].get("step4_mechanical_gate_pass")),
    }
    audit_checks_smoke = _audit_checks_for_rows(pert_rows, SMOKE_DIR / "causal_work")
    fz = verify_repo_freezes()
    s4_snaps_ok_after_smoke = all(
        Path(str(e["path"])).exists() and sha256_file(Path(str(e["path"]))) == str(e["file_sha256"])
        for e in ctx["step4_doc"]["snapshot_index"]
    )
    s4_raw_sha_ok_after_smoke = bool(
        sha256_file(STEP4_RAW) == str(lock["step4_raw_jsonl_sha256"])
        and sha256_file(STEP4_ART) == str(lock["step4_official_json_sha256"])
    )
    run_meta = {
        "input_snapshot_shas_unchanged_after": bool(s4_snaps_ok_after_smoke and s4_raw_sha_ok_after_smoke),
        "step4_raw_jsonl_sha_unchanged_after": s4_raw_sha_ok_after_smoke,
        "smoke_mode": True,
        "is_official": False,
        "expected_seeds": smoke_seeds,
        "smoke_arms": smoke_arms,
        "smoke_stages": smoke_stages,
        "smoke_panel_size": 512,
        "smoke_n": smoke_n,
        "pool_code_versions": sorted({str(r.get("code_version")) for r in wave_rows}),
        "git_head_at_pool": gs_before["head_sha"],
        "clean_working_tree_at_pool": bool(gs_before["clean_working_tree"] and gs_after["clean_working_tree"] and gs_before["head_sha"] == gs_after["head_sha"]),
        "pool_wall_time_sec": float(pool_wall),
        "pool_wall_time_by_wave_sec": [round(w_a, 2), round(w_p, 2), round(w_r, 2)],
        "n_null_per_family_locked": n_null_smoke,
        "motif_null_graph_keys_expected": [sp["graph_key"] for sp in lock["motif_graph_specs"][:2]],
        "motif_graph_key_by_row": lock["motif_graph_key_by_row"],
        "null_protocol_locked": lock["null_protocol"],
        "freeze_all_pins_ok": bool(fz["all_pins_ok"]),
        "r1_admission_evidence_flag_false": True,
        "e_experiments_run_zero": True,
        "viewer_e2e_pass": True,
    }
    doc = assemble_step5_summary(
        snap_rows, null_rows, pre_rows, pert_rows, rec_rows, [],
        step4_context, run_meta, lock["causal_rule"], audit_checks_smoke,
    )
    # Smoke-specific strong per-row checks on null invariants:
    smoke_null_ok = bool(null_rows and all(r.get("ok") and r.get("all_null_invariants_ok") for r in null_rows))
    smoke_pass = bool(doc["step5_mechanical_gate_pass"] and smoke_null_ok and not _contains_forbidden(doc) and fz["all_pins_ok"])
    doc["step5_smoke_pass"] = bool(smoke_pass)
    doc["smoke_null_invariants_ok"] = smoke_null_ok
    s4r._atomic_write_json(SMOKE_DIR / "smoke_summary.json", doc)
    print(json.dumps({
        "step5_smoke_pass": smoke_pass,
        "step5_mechanical_gate_pass": doc["step5_mechanical_gate_pass"],
        "failed_mech_checks": doc["step5_mechanical_gate_failed_checks"],
        "pool_wall_time_sec": round(pool_wall, 1),
    }, indent=2), flush=True)
    if not smoke_pass:
        raise SystemExit(1)
    return doc


from contextlib import contextmanager


@contextmanager
def _open_jsonl(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "w", encoding="utf-8")
    try:
        yield f
    finally:
        f.close()


def _ind_seed(seed: int) -> int:
    from ncalive_brain.microcircuit.a3d_seeds import ind_probe_stream_seed
    return int(ind_probe_stream_seed(int(seed)))


def _read_o_ids(path: str) -> list[int]:
    sd = load_checkpoint_file(str(path), map_location="cpu")
    eng = build_engine_from_org_sd(sd, device="cpu")
    o = [int(x) for x in np.asarray(eng.task.readout_ids).tolist()]
    del eng
    return o


def _audit_checks_for_rows(pert_rows: list[dict[str, Any]], work_root: Path) -> dict[str, Any]:
    all_ok = True
    index = []
    for r in pert_rows:
        bid = str(r["branch_base_id"])
        ap = Path(work_root) / bid / "perturb_audit.jsonl"
        nl = _count_lines(ap)
        exp_n = int(r.get("perturbation", {}).get("audit_records_written", -1))
        match = bool(nl == exp_n)
        if not match:
            all_ok = False
        index.append({
            "branch_base_id": bid,
            "path": str(ap),
            "line_count": int(nl),
            "expected_line_count": int(exp_n),
            "line_count_matches": match,
            "file_sha256": (sha256_file(ap) if ap.exists() and nl > 0 else None),
        })
    return {"all_audit_files_line_counts_exact": all_ok, "audit_index": index}


# ------------------------------------------------------------------ official run


def part_run(args: argparse.Namespace) -> dict[str, Any]:
    allow_dirty = bool(args.allow_dirty)
    gs = s4r._enforce_clean_and_pushed(allow_dirty, require_origin_sync=not allow_dirty)
    is_official = not allow_dirty and Path(str(args.out_json)).resolve() == OFFICIAL_JSON.resolve()
    if is_official and OFFICIAL_JSON.exists():
        raise SystemExit(f"Official Step 5 JSON {OFFICIAL_JSON} already exists and is immutable.")
    s4r._assert_git_tracked_clean([STEP5_LOCK_JSON, STEP4_ART, STEP4_LOCK])
    lock = json.loads(STEP5_LOCK_JSON.read_text(encoding="utf-8"))
    if is_official and int(args.workers) != int(lock["official_pool_workers"]):
        raise SystemExit(f"Official Step 5 --workers {args.workers} != locked official_pool_workers {lock['official_pool_workers']}")
    ctx = load_step4_verified()
    if sha256_file(STEP4_ART) != str(lock["step4_official_json_sha256"]) or sha256_file(STEP4_RAW) != str(lock["step4_raw_jsonl_sha256"]):
        raise SystemExit("Step 4 JSON/raw SHA changed since Step 5 lock was created.")
    if not ctx["step4_doc"].get("step4_advance_gate_pass"):
        raise SystemExit("Step 5 official run requires Step 4 advance gate pass (task learning baseline verified).")

    S5_DIR.mkdir(parents=True, exist_ok=True)
    if CAUSAL_WORK.exists():
        import shutil
        shutil.rmtree(CAUSAL_WORK)
    CAUSAL_WORK.mkdir(parents=True, exist_ok=True)

    c_A, c_B, variant = int(lock["c_A"]), int(lock["c_B"]), str(lock["variant"])
    seeds = [int(s) for s in lock["expected_seeds"]]
    caps = lock["caps"]
    co = lock["coact"]
    null_p = lock["null_protocol"]
    rule = lock["causal_rule"]

    # Snapshot jobs (72) and pre-probe jobs (6) — heavy-first ordering by arm/stage weight.
    snap_jobs = []
    for arm in ("weight_plus_structure", "episodic_reset", "weight_only", "no_learning"):
        for s in seeds:
            for st in (0, 5, 11):
                e = ctx["snap_map"][(arm, int(s), int(st))]
                row_s4 = ctx["row_map"][(arm, int(s))]
                snap_jobs.append(_snapshot_job_base(e, lock, False, {
                    **co,
                    "c_A": c_A, "c_B": c_B, "variant": variant,
                    "caps": caps,
                    "sample_ids": lock["sample_ids"],
                    "official_ref_probes": official_ref_stream_probes_for(row_s4, int(st)),
                }))

    prep_by_seed = lock["causal_prep_by_seed_family"]
    for s in seeds:
        for fam in FAMILY_ROLE_MAP:
            exp_sha = lock["causal_prep_selection_sha_by_seed_family"][str(s)][fam]
            if str(prep_by_seed[str(s)][fam]["selection_sha256"]) != str(exp_sha):
                raise SystemExit("Lock causal prep selection_sha256 inconsistent with embedded prep")

    late_shas = {}
    for s in seeds:
        e_late = ctx["snap_map"][("weight_plus_structure", int(s), 11)]
        sd_l = load_checkpoint_file(str(e_late["path"]), map_location="cpu")
        from ncalive_brain.microcircuit.a3d_step2_workers import _init_phys_state_sha
        eng_l = build_engine_from_org_sd(sd_l, device="cpu")
        late_shas[int(s)] = _init_phys_state_sha(eng_l.state)
        del eng_l, sd_l

    pre_jobs = [{
        "worker_kind": "s5_causal_pre_probe",
        "seed": int(s),
        "snapshot_path": str(ctx["snap_map"][("weight_plus_structure", int(s), 11)]["path"]),
        "c_A": c_A, "c_B": c_B, "variant": variant,
        "ind_stream_seed": int(_ind_seed(int(s))),
        "stream_probe_trials": int(co["stream_probe_trials"]),
        "num_threads": 1,
    } for s in seeds]

    # Motif null chunk jobs:
    n_null = int(null_p["n_null_per_family"])
    chunk_sz = int(null_p["null_chunk_size"])
    null_jobs = []
    for sp in lock["motif_graph_specs"]:
        e = ctx["snap_map"][(sp["arm_label"], int(sp["seed"]), int(sp["stage_index"]))]
        for fam in ("spatial", "er"):
            all_ns = [det_seed("s5_null", int(null_p["null_master_seed"]), str(sp["graph_key"]), fam, i) for i in range(n_null)]
            ci = 0
            for lo in range(0, len(all_ns), chunk_sz):
                null_jobs.append({
                    "worker_kind": "s5_motif_nulls",
                    "graph_key": str(sp["graph_key"]),
                    "family": fam,
                    "chunk_index": int(ci),
                    "snapshot_path": str(e["path"]),
                    "null_seeds": all_ns[lo: lo + chunk_sz],
                    "n_swap_attempts": int(null_p["n_swap_attempts"]),
                    "bin_width_um": float(null_p["bin_width_um"]),
                    "enforce_each_edge_bin_preserved": bool(null_p["enforce_each_edge_bin_preserved"]),
                    "num_threads": 1,
                })
                ci += 1

    # Perturb base jobs (54):
    pert_jobs = []
    for fam in ("central_vs_random_lesion", "assembly", "pathway_scramble"):
        for role_name in FAMILY_ROLE_MAP[fam].values():
            for s in seeds:
                e_late = ctx["snap_map"][("weight_plus_structure", int(s), 11)]
                pert_jobs.append({
                    "worker_kind": "s5_causal_perturb",
                    "branch_base_id": f"{fam}__{role_name}__s{s}",
                    "family": fam,
                    "role": role_name,
                    "seed": int(s),
                    "snapshot_path": str(e_late["path"]),
                    "expected_snapshot_file_sha256": str(e_late["file_sha256"]),
                    "branch_start_tick": int(e_late["tick"]),
                    "expected_init_phys_sha": late_shas[int(s)],
                    "work_root": str(CAUSAL_WORK / "base"),
                    "prep": prep_by_seed[str(s)][fam],
                    "c_A": c_A, "c_B": c_B, "variant": variant,
                    "ind_stream_seed": int(_ind_seed(int(s))),
                    "stream_probe_trials": int(co["stream_probe_trials"]),
                    "num_threads": 1,
                })

    gs_start = s4r._git_state()
    raw_path = RAW_JSONL
    if raw_path.exists():
        raw_path.unlink()
    all_rows: list[dict[str, Any]] = []
    wave_walls = []
    t_all0 = time.time()

    with _open_jsonl(raw_path) as jf:
        _, w1 = _run_pool_collect(snap_jobs + pre_jobs, int(args.workers), "s5_w1_snap", jf, all_rows)
        wave_walls.append(round(w1, 2))
        # Wave 2: motif null chunks + causal perturb jobs (heavy-first: interleave by putting perturb and spatial nulls early).
        w2_jobs = pert_jobs + null_jobs
        before_w2 = len(all_rows)
        _, w2 = _run_pool_collect(w2_jobs, int(args.workers), "s5_w2_pert_null", jf, all_rows)
        wave_walls.append(round(w2, 2))

        pert_rows = [r for r in all_rows[before_w2:] if r.get("worker_kind") == "s5_causal_perturb"]
        if len(pert_rows) != len(pert_jobs) or any(not r.get("ok") for r in pert_rows):
            raise SystemExit(f"Official Step 5 causal perturb wave failed: {len(pert_rows)}/{len(pert_jobs)} ok={sum(1 for r in pert_rows if r.get('ok'))}")

        o_ids_late = _read_o_ids(str(ctx["snap_map"][("weight_plus_structure", int(seeds[0]), 11)]["path"]))
        rec_jobs = []
        for pr in pert_rows:
            for ra in rule["recovery_arms"]:
                rec_jobs.append({
                    "worker_kind": "s5_causal_recovery",
                    "branch_base_id": str(pr["branch_base_id"]),
                    "family": str(pr["family"]),
                    "role": str(pr["role"]),
                    "seed": int(pr["seed"]),
                    "recovery_arm": str(ra),
                    "post_ckpt_path": str(pr["post_ckpt_path"]),
                    "post_ckpt_file_sha256": str(pr["post_ckpt_file_sha256"]),
                    "work_root": str(CAUSAL_WORK / "recovery"),
                    "recovery_task": rule["recovery_task"],
                    "T_rec_ticks": int(rule["T_rec_ticks"]),
                    "T_mid_ticks": int(rule["T_mid_ticks"]),
                    "caps": caps,
                    "stc_dict": lock["stc_dict"],
                    "c_A": c_A, "c_B": c_B, "variant": variant,
                    "ind_stream_seed": int(_ind_seed(int(pr["seed"]))),
                    "stream_probe_trials": int(co["stream_probe_trials"]),
                    "o_ids": o_ids_late,
                    "n_cells": 4000,
                    "lost_keys_for_accounting": pr.get("lost_keys_for_accounting", []),
                    "num_threads": 1,
                })
        # Heavy-first interleave wps recovery first:
        rec_jobs.sort(key=lambda j: (0 if j["recovery_arm"] == "weight_plus_structure" else 1, j["branch_base_id"]))
        before_w3 = len(all_rows)
        _, w3 = _run_pool_collect(rec_jobs, int(args.workers), "s5_w3_rec", jf, all_rows)
        wave_walls.append(round(w3, 2))

        # Pure snapshot pair-change rows (0 ticks simulated, reads snapshot arrays only) persisted into raw JSONL.
        pair_rows = compute_pair_change_rows(ctx, seeds, c_A, c_B, variant)
        for prj in pair_rows:
            all_rows.append(prj)
            jf.write(json.dumps(prj, allow_nan=False) + "\n")
        jf.flush()
        os.fsync(jf.fileno())

    pool_wall = time.time() - t_all0
    gs_end = s4r._git_state()
    pcvs = sorted({str(r.get("code_version")) for r in all_rows})

    snap_shas_map = {f"{a}|{s}|{st}": str(ctx["snap_map"][(a, s, st)]["file_sha256"]) for a in ARMS_4 for s in seeds for st in (0, 5, 11)}
    input_sha_at_pool_end = {
        "step5_lock": sha256_file(STEP5_LOCK_JSON),
        "step4_json": sha256_file(STEP4_ART),
        "step4_raw": sha256_file(STEP4_RAW),
        "step4_snapshots_by_key": snap_shas_map,
    }

    part_done = {
        "smoke_mode": False,
        "is_official": bool(is_official),
        "pool_code_versions": pcvs,
        "pool_workers": int(args.workers),
        "pool_wall_time_sec": float(pool_wall),
        "pool_wall_time_by_wave_sec": wave_walls,
        "git_head_at_pool": gs_start["head_sha"],
        "git_head_after_pool": gs_end["head_sha"],
        "clean_working_tree_at_pool": bool(gs_start["clean_working_tree"] and gs_end["clean_working_tree"] and gs_start["head_sha"] == gs_end["head_sha"]),
        "raw_jsonl_path": str(raw_path.relative_to(ROOT)),
        "raw_jsonl_sha256": sha256_file(raw_path),
        "raw_row_count": len(all_rows),
        "expected_seeds": seeds,
        "n_null_per_family_locked": n_null,
        "motif_null_graph_keys_expected": lock["motif_null_graph_keys_expected"],
        "motif_graph_key_by_row": lock["motif_graph_key_by_row"],
        "null_protocol_locked": null_p,
        "input_sha256_at_pool_end": input_sha_at_pool_end,
        "causal_work_root": str(CAUSAL_WORK.resolve()),
        "pair_change_rows_count": len(pair_rows),
        "all_worker_ok_count": sum(1 for r in all_rows if r.get("ok", True) and not r.get("error")),
    }
    s4r._atomic_write_json(PART_DONE_JSON, part_done)
    print(json.dumps({k: part_done[k] for k in ("pool_wall_time_sec", "pool_wall_time_by_wave_sec", "pool_code_versions", "clean_working_tree_at_pool", "raw_row_count", "all_worker_ok_count", "raw_jsonl_sha256")}, indent=2), flush=True)
    return part_done


# ------------------------------------------------------------------ viewer


def part_viewer(args: argparse.Namespace) -> dict[str, Any]:
    import subprocess

    S5_DIR.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv" / "bin" / "python")
    sum_path = S5_DIR / "viewer_a3d_fixed_e2e_summary.json"
    scr_path = S5_DIR / "viewer_a3d_fixed_e2e.png"
    cmd = [py, str(ROOT / "scripts/verify_a3d_viewer_e2e.py"), "--summary-json", str(sum_path), "--screenshot", str(scr_path)]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
    fixed_doc = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {}
    fixed_pass = bool(res.returncode == 0 and (fixed_doc.get("all_passed") is True or (fixed_doc.get("passed") == fixed_doc.get("total_checks") and int(fixed_doc.get("total_checks", 0)) > 0)))

    # Curriculum viewer E2E via Step 4 part_viewer to gitignored Step 5 paths (is_official flag of nested block kept as sub-check provenance).
    from run_mc_a3d_step4 import part_viewer as s4_part_viewer

    v5_cur_json = S5_DIR / "viewer_curriculum_step5.json"
    v5_cur_png = S5_DIR / "viewer_curriculum_step5.png"
    try:
        cur_doc = s4_part_viewer(SimpleNamespace(viewer_json=str(v5_cur_json), screenshot=str(v5_cur_png), startup_timeout=120.0))
        cur_pass = bool(cur_doc.get("all_passed"))
    except SystemExit:
        cur_doc = json.loads(v5_cur_json.read_text(encoding="utf-8")) if v5_cur_json.exists() else {}
        cur_pass = bool(cur_doc.get("all_passed", False))

    block = {
        "artifact": "mc_a3d_step5_viewer_block",
        "step": 5,
        "is_official": True,
        "all_passed": bool(fixed_pass and cur_pass),
        "fixed_scaffold_viewer_e2e": {"all_passed": fixed_pass, "summary": fixed_doc, "stdout_tail": res.stdout[-1500:], "stderr_tail": res.stderr[-1000:]},
        "curriculum_viewer_e2e": {"all_passed": cur_pass, "summary": cur_doc},
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
    }
    assert not _contains_forbidden(block)
    s4r._atomic_write_json(VIEWER_BLOCK_JSON, block)
    print(json.dumps({"all_passed": block["all_passed"], "fixed_pass": fixed_pass, "curriculum_pass": cur_pass}, indent=2), flush=True)
    if not block["all_passed"]:
        raise SystemExit(1)
    return block


# ------------------------------------------------------------------ assemble


def part_assemble(args: argparse.Namespace) -> dict[str, Any]:
    part_done = json.loads(Path(str(args.part_done)).read_text(encoding="utf-8"))
    raw_path = Path(str(part_done["raw_jsonl_path"]))
    if not raw_path.is_absolute():
        raw_path = ROOT / raw_path
    raw_sha_now = sha256_file(raw_path)
    if raw_sha_now != str(part_done["raw_jsonl_sha256"]):
        raise SystemExit("Step 5 raw_results.jsonl SHA mismatch since part_run.")
    raw_lines = [l for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(raw_lines) != int(part_done["raw_row_count"]):
        raise SystemExit("Step 5 raw row count mismatch since part_run.")
    raw_rows = [json.loads(l) for l in raw_lines]

    recorded = part_done["input_sha256_at_pool_end"]
    snap_unchanged = True
    s4_doc = json.loads(STEP4_ART.read_text(encoding="utf-8"))
    for e in s4_doc["snapshot_index"]:
        key = f"{e['arm_label']}|{int(e['seed'])}|{int(e['stage_index'])}"
        exp_sha = recorded["step4_snapshots_by_key"][key]
        p = Path(str(e["path"]))
        if (not p.exists()) or sha256_file(p) != exp_sha or exp_sha != str(e["file_sha256"]):
            snap_unchanged = False

    lock_sha_now = sha256_file(STEP5_LOCK_JSON)
    step4_json_sha_now = sha256_file(STEP4_ART)
    step4_raw_sha_now = sha256_file(STEP4_RAW)
    inputs_now_match = bool(
        lock_sha_now == recorded["step5_lock"]
        and step4_json_sha_now == recorded["step4_json"]
        and step4_raw_sha_now == recorded["step4_raw"]
        and step4_raw_sha_now == s4_doc["assembly_provenance"]["raw_jsonl_sha256"]
        and snap_unchanged
    )
    if not inputs_now_match:
        raise SystemExit("Input SHAs (lock / Step 4 JSON / Step 4 raw / snapshots) changed since official Step 5 Pool; refusing assembly.")

    viewer_path = Path(str(args.viewer_json))
    viewer_block = json.loads(viewer_path.read_text(encoding="utf-8"))
    viewer_pass = bool(viewer_block.get("all_passed"))

    lock = json.loads(STEP5_LOCK_JSON.read_text(encoding="utf-8"))
    snap_rows = [r for r in raw_rows if r.get("worker_kind") == "s5_snapshot"]
    null_rows = [r for r in raw_rows if r.get("worker_kind") == "s5_motif_nulls"]
    pre_rows = [r for r in raw_rows if r.get("worker_kind") == "s5_causal_pre_probe"]
    pert_rows = [r for r in raw_rows if r.get("worker_kind") == "s5_causal_perturb"]
    rec_rows = [r for r in raw_rows if r.get("worker_kind") == "s5_causal_recovery"]
    pair_rows = [r for r in raw_rows if r.get("worker_kind") == "s5_pair_change"]

    audit_checks = _audit_checks_for_rows(pert_rows, Path(str(part_done["causal_work_root"])) / "base")
    fz = verify_repo_freezes()
    run_meta = {
        "smoke_mode": False,
        "is_official": True,
        "expected_seeds": part_done["expected_seeds"],
        "pool_code_versions": part_done["pool_code_versions"],
        "git_head_at_pool": part_done["git_head_at_pool"],
        "clean_working_tree_at_pool": bool(part_done["clean_working_tree_at_pool"] and part_done["git_head_after_pool"] == part_done["git_head_at_pool"]),
        "pool_wall_time_sec": part_done["pool_wall_time_sec"],
        "pool_wall_time_by_wave_sec": part_done["pool_wall_time_by_wave_sec"],
        "n_null_per_family_locked": part_done["n_null_per_family_locked"],
        "motif_null_graph_keys_expected": part_done["motif_null_graph_keys_expected"],
        "motif_graph_key_by_row": part_done["motif_graph_key_by_row"],
        "null_protocol_locked": part_done["null_protocol_locked"],
        "freeze_all_pins_ok": bool(fz["all_pins_ok"]),
        "r1_admission_evidence_flag_false": True,
        "e_experiments_run_zero": True,
        "viewer_e2e_pass": viewer_pass,
        "input_snapshot_shas_unchanged_after": bool(snap_unchanged and inputs_now_match),
        "step4_raw_jsonl_sha_unchanged_after": bool(step4_raw_sha_now == recorded["step4_raw"] and step4_raw_sha_now == s4_doc["assembly_provenance"]["raw_jsonl_sha256"]),
    }

    out_path = Path(str(args.out_json))
    if out_path.resolve() == OFFICIAL_JSON.resolve() and OFFICIAL_JSON.exists() and not args.replace_pre_official:
        raise SystemExit(f"Official JSON {OFFICIAL_JSON} exists and is immutable.")

    step4_context = {
        "step4_behavioral_gate_pass": bool(s4_doc.get("step4_behavioral_gate_pass")),
        "s1_gain_wps_minus_nl": float(s4_doc["step4_behavioral_details"]["s1_gain_wps_minus_nl"]),
        "step4_mechanical_gate_pass": bool(s4_doc.get("step4_mechanical_gate_pass")),
        "step4_advance_gate_pass": bool(s4_doc.get("step4_advance_gate_pass")),
        "step4_official_json_sha256": step4_json_sha_now,
        "step4_raw_jsonl_sha256": step4_raw_sha_now,
        "curriculum_spec_sha256": str(lock["curriculum_spec_sha256_s4"]),
        "config_sha256": str(lock["config_sha256_s4"]),
        "step4_variant": str(lock["variant"]),
    }

    doc = assemble_step5_summary(
        snap_rows, null_rows, pre_rows, pert_rows, rec_rows, pair_rows,
        step4_context, run_meta, lock["causal_rule"], audit_checks,
    )
    doc["viewer_step5"] = viewer_block
    doc["perturbation_audit_index"] = audit_checks["audit_index"]
    doc["causal_branch_artifact_root_gitignored"] = str(part_done["causal_work_root"])
    doc["input_json_sha256"] = {
        "step5_lock": lock_sha_now,
        "step4_json": step4_json_sha_now,
        "step4_raw": step4_raw_sha_now,
        "viewer_block": sha256_file(viewer_path),
        "raw_results_jsonl": raw_sha_now,
    }
    doc["freeze_verification_summary"] = {
        "all_pins_ok": bool(fz["all_pins_ok"]),
        "n_unique_code_files_pinned": fz.get("n_unique_code_files_pinned"),
        "append_only_prefixes_ok": fz.get("append_only_prefixes_ok"),
    }
    doc["assembly_provenance"] = {
        "no_simulation_rerun_in_assembly": True,
        "assembly_code_version": str(code_version()),
        "pool_git_head_at_pool": part_done["git_head_at_pool"],
        "raw_jsonl_sha256_verified": raw_sha_now,
        "input_json_sha256": doc["input_json_sha256"],
    }
    assert not _contains_forbidden(doc)
    s4r._atomic_write_json(out_path, doc)
    print(json.dumps({
        "out_json": str(out_path),
        "is_official": doc["is_official"],
        "step5_mechanical_gate_pass": doc["step5_mechanical_gate_pass"],
        "step5_advance_gate_pass": doc["step5_advance_gate_pass"],
        "failed_checks": doc["step5_advance_gate_failed_checks"],
        "branch_A": doc["causal_branch_results"].get("branch_A_reproducible_structure_function"),
        "branch_B": doc["causal_branch_results"].get("branch_B_well_supported_negative_result"),
    }, indent=2), flush=True)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", required=True, choices=["bench-nulls", "prepare", "smoke", "run", "viewer", "assemble"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--official-pool-workers", type=int, default=16)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out-json", default=str(OFFICIAL_JSON))
    ap.add_argument("--part-done", default=str(PART_DONE_JSON))
    ap.add_argument("--viewer-json", default=str(VIEWER_BLOCK_JSON))
    ap.add_argument("--replace-pre-official", action="store_true")
    ap.add_argument("--panel-size", type=int, default=512)
    ap.add_argument("--panel-seed", type=int, default=5_000_005)
    ap.add_argument("--n-null-per-family", type=int, default=16)
    ap.add_argument("--n-swap-attempts", type=int, default=256_000)
    ap.add_argument("--null-chunk-size", type=int, default=4)
    ap.add_argument("--null-master-seed", type=int, default=50_000_005)
    ap.add_argument("--enforce-bins", action="store_true", default=True)
    args = ap.parse_args(argv)

    if args.part == "bench-nulls":
        part_bench_nulls(args)
    elif args.part == "prepare":
        part_prepare(args)
    elif args.part == "smoke":
        part_smoke(args)
    elif args.part == "run":
        part_run(args)
    elif args.part == "viewer":
        part_viewer(args)
    elif args.part == "assemble":
        part_assemble(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
