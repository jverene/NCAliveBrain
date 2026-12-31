"""Tests for A3D Step 6 valid 3-class synaptic lesions and recovery."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ncalive_brain.checkpoint import load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config, scale_a3d_scaffold_size
from ncalive_brain.microcircuit.a3d_causal_select import det_seed
from ncalive_brain.microcircuit.a3d_hashes import sha256_file
from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_step6_analysis import (
    LESION_CLASSES_3,
    RECOVERY_ARMS_3,
    assemble_step6_summary,
    build_lesion_target_sets,
    classify_anatomical_label,
    classify_functional_label,
    lesion_probe_bundle_from_ridge,
    pre_validity_and_deficit,
    propose_step6_thresholds_from_calib,
)
from ncalive_brain.microcircuit.a3d_step6_workers import (
    worker_step6_calib_lesion_one,
    worker_step6_calib_pre_life,
    worker_step6_canonical_life,
    worker_step6_dispatch,
    worker_step6_recovery_branch,
)
from ncalive_brain.microcircuit.a3d_structural import DEFAULT_STRUCTURAL_CAPS
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
STEP4_YAML = ROOT / "configs/microcircuit/a3d_curriculum_4k.yaml"
STEP6_OFFICIAL_JSON = ROOT / "docs/data/mc_a3d_step6_lesions_recovery.json"


def _fake_bundle(a_ro: float, a_ind: float, ridge: float, ridge_lo: float = 0.72, maj: float = 0.5, e_hz: float = 12.0, o_rate: float = 10.0) -> dict:
    return {
        "A_ro_777": float(a_ro), "A_ant_777": float(a_ro), "A_ridge_777": float(ridge), "A_ridge_ci95_low_777": float(ridge_lo),
        "A_ridge_majority_777": float(maj), "A_ro_ind": float(a_ind), "A_ant_ind": float(a_ind), "A_ridge_ind": float(ridge),
        "mean_o_ro_rate_hz": float(o_rate), "mean_e_rate_hz": float(e_hz), "nonfinite_ok": True,
        "weights_frozen_bitwise": True, "canonical_unchanged_all": True,
    }


def test_lesion_target_sets_exact_ncut_and_pools():
    rng = np.random.default_rng(7)
    n = 200
    pairs_set: set[tuple[int, int]] = set()
    while len(pairs_set) < 8000:
        a, b = int(rng.integers(0, n)), int(rng.integers(0, n))
        if a != b:
            pairs_set.add((a, b))
    ps = sorted(pairs_set)
    src = np.asarray([p[0] for p in ps], dtype=np.int64)
    dst = np.asarray([p[1] for p in ps], dtype=np.int64)
    ri = np.arange(n) % 6
    o_ids = np.arange(120, 140)  # 20 O cells -> pool P ~ 8000*20/200 ~ 800
    patch_a = np.arange(0, 30)
    # Ensure enough in specific pools by deterministic construction:
    extra_s = np.concatenate([np.arange(0, 30), np.arange(10, 40)])
    extra_d = np.concatenate([np.tile(o_ids[:1], 30), np.tile(o_ids[1:2], 30)])
    src = np.concatenate([src, extra_s])
    dst = np.concatenate([dst, extra_d])
    lt = build_lesion_target_sets(src, dst, n, ri, o_ids, patch_a, 20, seed=1_000_301, regional_src_region_index=0)
    assert lt["all_three_exact_same_n_cut"] and lt["n_cut_global_exact"] == 20
    assert lt["all_three_subsets_of_P"]
    for cls in LESION_CLASSES_3:
        les = lt["lesions"][cls]
        assert les["n_cut"] == 20 and len(les["keys"]) == 20 and len(set(les["keys"])) == 20
        assert all(int(k % n) in set(o_ids.tolist()) for k in les["keys"])  # all in common pool P (dst in O)
        if cls == "regional_or_assembly":
            assert all(int(ri[int(k) // n]) == 0 for k in les["keys"])  # regional pool P_reg src in regional_src_region_index
        if cls == "targeted_pathway":
            assert all(int(k) // n in set(patch_a.tolist()) for k in les["keys"])
    # Pool too small raises ValueError cleanly:
    with pytest.raises(ValueError):
        build_lesion_target_sets(src, dst, n, ri, o_ids, np.array([999 % n]), 10_000, seed=1)


def test_pre_validity_deficit_and_class_specific_thresholds_and_labels():
    rule = {
        "pre_min_A_ro_hz": 4.0, "pre_min_A_ro_ind_hz": 4.0, "pre_min_ridge_acc": 0.70, "pre_min_ridge_ci95_low": 0.5,
        "pre_ridge_above_majority_margin": 0.1, "min_acute_deficit_hz_by_class": {"A": 1.5, "B": 3.0},
        "min_acute_deficit_ind_hz": 0.0,
    }
    pre = _fake_bundle(9.0, 9.0, 0.85, 0.78, 0.5)
    imm = _fake_bundle(7.2, 8.6, 0.75, 0.65, 0.5)
    r_a = pre_validity_and_deficit(pre, imm, rule, cls="A")  # deficit 1.8 >= 1.5 and ind +0.4 >= 0 -> measurable
    r_b = pre_validity_and_deficit(pre, imm, rule, cls="B")  # 1.8 < 3.0 -> not measurable for B
    assert r_a["pre_valid"] and r_a["measurable_acute_deficit"] and r_a["in_recovery_denominator"]
    assert r_b["pre_valid"] and not r_b["measurable_acute_deficit"] and not r_b["in_recovery_denominator"]
    assert abs(r_a["acute_deficit_A_ro_777_hz"] - 1.8) < 1e-12 and abs(r_a["acute_deficit_A_ro_ind_hz"] - 0.4) < 1e-12

    # Pre invalid when ridge below majority margin or ci95 low <= 0.5:
    pre_bad = _fake_bundle(9.0, 9.0, 0.55, 0.40, 0.5)
    assert not pre_validity_and_deficit(pre_bad, imm, rule, cls="A")["pre_valid"]

    # Labels orthogonal axes:
    s_not_cens = {"functional_recovery_censored": False}
    s_cens = {"functional_recovery_censored": True}
    assert classify_functional_label(s_not_cens, 5.0, 5.0, 0.5) == "functional_recovery_sustained"
    assert classify_functional_label(s_cens, 5.0, 6.0, 0.5) == "partial_functional_recovery_below_sustain"
    assert classify_functional_label(s_cens, 5.0, 5.2, 0.5) == "no_functional_recovery_above_acute"
    assert classify_anatomical_label({"exact_lost_edge_reformation_fraction": 0.3}, 0.25) == "exact_lost_reformation_at_or_above_threshold"
    assert classify_anatomical_label({"exact_lost_edge_reformation_fraction": 0.1}, 0.25) == "exact_lost_reformation_below_threshold"


def test_propose_thresholds_formula_deterministic_and_pure():
    cal = {
        "n_cut_effective_used": 200,
        "pre_acute_summary_by_class": {
            c: {
                "pre_A_ro_777_min": 9.0, "pre_A_ro_ind_min": 8.0, "pre_A_ridge_777_min": 0.90, "pre_A_ridge_ci95_low_min": 0.80,
                "pre_ridge_above_majority_min_calib": 0.40,
                "acute_d_A_ro_777_min": 4.0, "acute_d_A_ro_ind_min": 2.0,
                "acute_d_A_ro_777_mean": 4.0, "acute_d_A_ro_ind_mean": 3.0,
            }
            for c in LESION_CLASSES_3
        },
    }
    r1 = propose_step6_thresholds_from_calib(cal, 0.3, 0.675, 57600, 0)
    r2 = propose_step6_thresholds_from_calib(cal, 0.3, 0.675, 57600, 0)
    assert r1 == r2 and r1["threshold_formula_id"] == "A5_calib_threshold_formula_v2_calib_min_based"
    assert r1["n_cut"] == 200 and r1["pre_min_A_ro_hz"] == pytest.approx(4.0) and r1["pre_min_A_ro_ind_hz"] == pytest.approx(4.0)
    assert r1["min_acute_deficit_hz_by_class"]["random_control"] == pytest.approx(2.0) and r1["min_acute_deficit_ind_hz_by_class"]["random_control"] == pytest.approx(0.5)
    assert r1["pre_min_ridge_acc"] == pytest.approx(0.85) and r1["pre_min_ridge_ci95_low"] == pytest.approx(0.4) and r1["pre_ridge_above_majority_margin"] == pytest.approx(0.2)
    assert r1["sustain_floor_777_hz"] == 2.0 and r1["ridge_sustain_floor_777"] > 0.675


# ------------------------------------------------------------------ real worker integration on small N=400


@pytest.fixture(scope="module")
def small_s6_pre(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("s6_small_real")
    cfg4 = A3DConfig.from_yaml(str(STEP4_YAML))
    cs = scale_a3d_scaffold_size(cfg4, 400)
    cs_s = cs.with_structural_updates(
        {
            "interval_ticks": 50, "start_tick": 50, "grace_ticks": 30,
            "max_birth_per_event": 8, "max_prune_natural_per_event": 8,
            "max_candidates_per_update": 400, "candidate_pool_size": 12,
            "major_weight_ds_threshold": 0.5,
        }
    )
    cs_s.validate()
    topo, meta = build_scaffold_3d(cs_s, build_mc_config(cs_s, int(cs_s.scaffold.scaffold_seed)))
    E0 = int(topo.E)
    wl0 = float(meta["total_wiring_length_um"])
    caps = {
        "max_synapses_cap": int(1.3 * E0),
        "max_in_degree_cap": int(cs_s.scaffold.max_in_degree),
        "max_out_degree_cap": int(cs_s.scaffold.max_out_degree),
        "max_wiring_length_um_cap": float(1.4 * wl0),
    }
    org = A3DOrganism(cs_s, seed=int(A3D_LIFE_SEEDS[0]), topology=topo, condition="weight_plus_structure", enable_logging=False)
    c_A = int(org.task.rewarded_cue_in_block(0))
    from ncalive_brain.microcircuit.a3d_curriculum import default_step4_spec_params, set_step4_arm

    spec = default_step4_spec_params(variant="fallback_routing", c_A=c_A, stage_trials=4, episode_reset_ticks=480, n_stages=12)
    set_step4_arm(org, spec, "weight_plus_structure")
    org.record_life_trial_rates = False
    org.step_ticks(200)
    sd_pre = org.state_dict()
    pre_p = tmp / "s6_pre_snap.pt"
    save_checkpoint_file(sd_pre, str(pre_p))
    org.close_logs()
    del org
    return {
        "pre_p": str(pre_p), "pre_sha": sha256_file(pre_p), "caps": caps, "stc": dict(cs_s.structural.__dict__),
        "cs_s": cs_s, "c_A": c_A, "c_B": int(1 - c_A), "variant": "fallback_routing",
        "seed": int(A3D_LIFE_SEEDS[0]), "tick_pre": 200, "work_root": str(tmp / "work"), "spec": spec,
        "cs_cfg": cs_s, "init_sd_path": None,
    }


def _dispatch_spawn_seq(jobs: list[dict], dispatch_fn) -> list[dict]:
    from ncalive_brain.microcircuit.pool_context import make_spawn_context

    ctx = make_spawn_context()
    with ctx.Pool(1) as pool:
        return list(pool.map(dispatch_fn, jobs, chunksize=1))


def test_real_step6_workers_and_assembly_gates_small_N(small_s6_pre):
    s = small_s6_pre
    seed = int(s["seed"])
    sd = load_checkpoint_file(s["pre_p"], map_location="cpu")
    eng = build_engine_from_org_sd(sd, device="cpu")
    src = eng.topo.edge_src.numpy().astype(np.int64)
    dst = eng.topo.edge_dst.numpy().astype(np.int64)
    ri = np.asarray(eng.topo.phenotype_cell["region_idx"], dtype=np.int64)
    o_ids = np.asarray(eng.task.readout_ids, dtype=np.int64)
    pa_ids = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng.task.patch_ids[0]]).astype(np.int64)
    n = int(eng.N)
    del eng

    classes_2 = ["random_control", "targeted_pathway"]
    # Find largest n_cut that works on all 3 pools for this tiny snapshot:
    lt_big = None
    n_cut_use = None
    for cand in (30, 20, 15, 10, 6, 4, 2):
        try:
            lt_big = build_lesion_target_sets(src, dst, n, ri, o_ids, pa_ids, cand, seed, regional_src_region_index=0)
            n_cut_use = int(cand)
            break
        except ValueError:
            continue
    assert n_cut_use is not None and n_cut_use >= 2

    rule = {
        "n_cut": n_cut_use,
        "pre_min_A_ro_hz": 0.5, "pre_min_A_ro_ind_hz": 0.5, "pre_min_ridge_acc": 0.4, "pre_min_ridge_ci95_low": 0.1,
        "pre_ridge_above_majority_margin": 0.0, "min_acute_deficit_hz": 0.01, "min_acute_deficit_ind_hz": -100.0,
        "sustain_frac_of_pre": 0.8, "sustain_floor_777_hz": 0.5, "sustain_floor_ind_hz": 0.5,
        "ridge_sustain_frac_of_pre": 0.8, "ridge_sustain_floor_777": 0.5, "ridge_sustain_floor_ind": 0.5,
        "min_improvement_hz": 0.1, "reformation_high_fraction": 0.25, "min_acute_ridge_deficit_for_frac": 0.01,
        "expected_tick_at_lesion": int(s["tick_pre"]), "T_recovery_ticks": 120, "checkpoint_recovery_ticks": [30, 60, 90, 120],
        "min_n_pre_valid_per_class": 1, "min_n_measurable_deficit_per_class": 1, "min_n_recovery_denominator_per_class": 1,
        "recovery_task": {"mode": "cue_response", "cue_set": 0, "c_plus": int(s["c_A"])},
    }

    # Test calib_pre_life worker quickly on small N with tiny life budget:
    # Use sd of fresh tick-0 organism from state_dict of pre? Use init from fresh small organism:
    fresh_o = A3DOrganism(s["cs_s"], seed=int(seed), topology=None, condition="weight_only", enable_logging=False)
    fresh_sd = fresh_o.state_dict()
    fresh_o.close_logs()
    init_p = Path(s["work_root"]) / "fresh_init_t0.pt"
    init_p.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint_file(fresh_sd, str(init_p))
    del fresh_o, fresh_sd
    # Fresh topology differs from topo cache seed? A3DOrganism default builds scaffold internally; valid checkpoint works:
    cp_res = _dispatch_spawn_seq([{
        "worker_kind": "s6_calib_pre_life", "seed": seed, "init_org_sd_path": str(init_p),
        "out_calib_late_path": str(Path(s["work_root"]) / "calib_late_small.pt"), "spec_params": s["spec"],
        "T_life_ticks": 120, "expected_tick_end": 120, "num_threads": 1,
    }], worker_step6_dispatch)[0]
    assert cp_res.get("ok"), cp_res.get("traceback") or cp_res.get("error")
    assert cp_res["tick_end"] == 120 and Path(cp_res["calib_late_path"]).exists()

    # Canonical jobs for 2 classes from ONE pre snapshot:
    can_jobs = []
    for cls in classes_2:
        keys_cls = lt_big["lesions"][cls]["keys"]
        can_jobs.append({
            "worker_kind": "s6_canonical_life", "lesion_class": cls, "seed": seed,
            "snapshot_path": s["pre_p"], "expected_snapshot_file_sha256": s["pre_sha"],
            "work_root": s["work_root"], "lesion_keys": keys_cls, "n_cut_expected_global": n_cut_use,
            "expected_tick_at_lesion": int(s["tick_pre"]), "T_recovery_ticks": 120, "checkpoint_recovery_ticks": [30, 60, 90, 120],
            "recovery_task": rule["recovery_task"], "c_A": s["c_A"], "c_B": s["c_B"], "variant": s["variant"],
            "n_trials": 6, "n_fit_trials": 8, "caps": s["caps"], "stc_dict": s["stc"], "num_threads": 1,
        })
    can_rows = _dispatch_spawn_seq(can_jobs, worker_step6_dispatch)
    for cj, cr in zip(can_jobs, can_rows):
        cls = cj["lesion_class"]
        assert cr.get("ok"), (cls, cr.get("traceback") or cr.get("error"))
        assert cr["e_modules_imported_count"] == 0

    br_jobs = []
    for cr in can_rows:
        cls = cr["lesion_class"]
        for ra in RECOVERY_ARMS_3:
            br_jobs.append({
                "worker_kind": "s6_recovery_branch", "lesion_class": cls, "seed": seed, "recovery_arm": ra,
                "imm_ckpt_path": cr["imm_ckpt_path"], "expected_imm_ckpt_file_sha256": cr["imm_ckpt_file_sha256"],
                "expected_imm_full_physics_sha256": cr["imm_full_physics_sha256"], "pre_snapshot_path": s["pre_p"],
                "lesion_keys": lt_big["lesions"][cls]["keys"], "work_root": str(Path(s["work_root"]) / "branches"), "expected_tick_at_lesion": int(s["tick_pre"]),
                "T_recovery_ticks": 120, "checkpoint_recovery_ticks": [30, 60, 90, 120], "recovery_task": rule["recovery_task"],
                "c_A": s["c_A"], "c_B": s["c_B"], "variant": s["variant"], "n_trials": 6, "n_fit_trials": 8,
                "caps": s["caps"], "stc_dict": s["stc"], "num_threads": 1,
            })
    br_rows = _dispatch_spawn_seq(br_jobs, worker_step6_dispatch)
    for bj, br in zip(br_jobs, br_rows):
        cls, ra = bj["lesion_class"], bj["recovery_arm"]
        assert br.get("ok"), (cls, ra, br.get("traceback") or br.get("error"))
        assert br["e_modules_imported_count"] == 0

    # Explicit strong bitwise canonical vs branch wps match & no_learning weights fixed on real worker outputs:
    for cr in can_rows:
        assert cr["lifetime_strictly_monotonic_no_restore"] and cr["n_checkpoint_restores_during_canonical"] == 0
        assert cr["tick_end"] == int(s["tick_pre"]) + 120 and cr["m_env_all_segments_match_pure_schedule"]
        assert cr["logger_stats"]["logger_window_identity_ok"] and cr["logger_stats"]["logger_zero_drop_ok"]
        assert cr["acct_pre_imm_end_all"]["partition_identities_ok"] and cr["acct_pre_imm_end_all"]["lost_disjoint_from_imm_ok"]
        assert cr["lesion_cut_audit_count_matches_n_cut"] and cr["lesion_cut_prunes_total_on_org_equals_n_cut"]
        w_br = next(b for b in br_rows if b["lesion_class"] == cr["lesion_class"] and b["recovery_arm"] == "weight_plus_structure")
        assert w_br["end_full_physics_sha256"] == cr["end_full_physics_sha256"], "Canonical non-restored wps continuation must equal branch wps from sd_imm bitwise"
        nl_br = next(b for b in br_rows if b["lesion_class"] == cr["lesion_class"] and b["recovery_arm"] == "no_learning")
        assert nl_br["weights_bitwise_unchanged_imm_to_end"] and nl_br["edges_src_dst_bitwise_unchanged_imm_to_end"]
        assert all(br["m_env_segment_shas"] == cr["m_env_segment_shas"] for br in br_rows if br["lesion_class"] == cr["lesion_class"])

    run_meta = {
        "smoke_mode": False, "is_official": False, "expected_seeds": [seed], "lesion_classes": classes_2,
        "recovery_arms": list(RECOVERY_ARMS_3), "git_head_at_pool": str(can_rows[0]["code_version"]),
        "clean_working_tree_at_pool": True, "pool_wall_time_sec": 1.0, "pool_wall_time_by_wave_sec": [0.5, 0.5],
        "a3d_config_dict": sd["a3d_config_dict"],
        "pre_lesion_snapshot_stage_label": "small_test_snap", "input_step4_shas_unchanged_after": True,
        "threshold_formula_and_calib_verified": True, "lesion_audit_all_line_counts_exact": True,
        "viewer_e2e_pass": True, "freeze_all_pins_ok": True, "e_experiments_run_zero": True, "r1_admission_evidence_flag_false": True,
    }
    doc = assemble_step6_summary(can_rows, br_rows, rule, {"test_small": True}, run_meta)
    assert _contains_forbidden(doc) is None
    for m in doc["summary_manifests"]:
        validate_manifest(m)
        assert m["comparison_type"] == "in_silico_model_reliance_only" and m["biological_claim_ceiling"] == "algorithmic_level_only"
    assert doc["step6_advance_gate_pass"], (doc["step6_advance_gate_failed_checks"], {k: v for k, v in doc["step6_advance_gate_checks"].items() if not v})
    for cls in classes_2:
        cs_sum = doc["lesion_class_summaries"][cls]
        assert cs_sum["n_recovery_denominator"] + len(cs_sum["excluded_from_denominator_seeds_and_reasons"]) == 1
        assert cs_sum["recovery_by_arm"]["no_learning"]["no_learning_weights_fixed_verified_count"] is not None

    # Corruptions flip gate cleanly:
    bad1 = copy.deepcopy(can_rows)
    bad1[0]["tick_end"] += 1  # breaks strict canonical lifetime end
    d1 = assemble_step6_summary(bad1, br_rows, rule, {"test_small": True}, run_meta)
    assert not d1["step6_advance_gate_pass"] and "canonical_lifetime_non_reset_no_checkpoint_restore_strictly_monotonic" in d1["step6_advance_gate_failed_checks"]

    bad2 = copy.deepcopy(br_rows)
    next(b for b in bad2 if b["recovery_arm"] == "no_learning")["weights_bitwise_unchanged_imm_to_end"] = False
    d2 = assemble_step6_summary(can_rows, bad2, rule, {"test_small": True}, run_meta)
    assert not d2["step6_advance_gate_pass"]

    bad3 = copy.deepcopy(br_rows)
    bad3[0]["m_env_segment_shas"][0] = "different_sha"
    d3 = assemble_step6_summary(can_rows, bad3, rule, {"test_small": True}, run_meta)
    assert not d3["step6_advance_gate_pass"] and "m_env_experience_streams_bitwise_paired_across_all_arms_and_classes" in d3["step6_advance_gate_failed_checks"]


def test_step6_workers_subprocess_import_clean():
    code = (
        "import sys; "
        "import ncalive_brain.microcircuit.a3d_step6_workers; "
        "bad = [m for m in ('ncalive_brain.microcircuit.meta', 'ncalive_brain.microcircuit.ladder', 'ncalive_brain.microcircuit.ladder_run', 'ncalive_brain.microcircuit.eng') if m in sys.modules]; "
        "assert not bad, bad; print('S6_IMPORTS_CLEAN')"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "S6_IMPORTS_CLEAN" in out.stdout, out.stderr[-500:]



def test_step6_official_artifact_integrity():
    from ncalive_brain.microcircuit.a3d_hashes import sha256_file, verify_repo_freezes
    assert STEP6_OFFICIAL_JSON.exists(), "official Step 6 artifact must exist"
    doc = json.loads(STEP6_OFFICIAL_JSON.read_text(encoding="utf-8"))
    assert doc["is_official"] is True and doc["smoke_mode"] is False
    # Gate truthfulness self-consistency (never mask a failed check or claim all True when False):
    checks = doc["step6_advance_gate_checks"]
    assert doc["step6_advance_gate_pass"] == all(checks.values())
    assert doc["step6_advance_gate_failed_checks"] == [k for k, v in checks.items() if not v]
    # Immutable official artifact records exact locked negative validity/denominator outcome (NOT advance pass):
    validity_key = "pre_lesion_well_above_chance_and_measurable_deficit_and_denominators_locked"
    assert doc["step6_advance_gate_pass"] is False
    assert doc["step6_advance_gate_failed_checks"] == [validity_key]
    assert all(v for k, v in checks.items() if k != validity_key) and sum(1 for v in checks.values() if v) == 20
    # Locked thresholds / minimums / n_cut / input SHAs never changed post hoc:
    rule_l = doc["validity_and_causal_rule_locked"]
    assert rule_l["min_n_pre_valid_per_class"] == 5 and rule_l["min_n_measurable_deficit_per_class"] == 5 and rule_l["min_n_recovery_denominator_per_class"] == 5
    assert rule_l["threshold_formula_id"] == "A5_calib_threshold_formula_v2_calib_min_based"
    assert doc["n_cut_locked"] == 200
    lock_p = ROOT / "docs/data/mc_a3d_step6_lock.json"
    assert sha256_file(lock_p) == "ea55985e68cfc2c4a54fbbffe7069d141bb57894ee0c45cdac6d51f2ae9f840c"
    assert doc["input_json_sha256"]["step6_lock"] == "ea55985e68cfc2c4a54fbbffe7069d141bb57894ee0c45cdac6d51f2ae9f840c"
    assert doc["input_json_sha256"]["raw_results_jsonl"] == "799ae73d1c7de083941cd7903e72ed3c4567029477086df6b99c4c326420f5b3"
    assert doc["git_head_at_pool"] == "d4fdb24bb12dd4133a680bf5b356893b74935076"
    assert doc["assembly_provenance"]["no_simulation_rerun_in_assembly"] is True
    # Exact measured per-class counts and internal arithmetic consistency with per-seed validity records:
    expected_counts = {"random_control": (4, 3, 2), "targeted_pathway": (4, 5, 4), "regional_or_assembly": (4, 5, 3)}
    assert doc["m_env_streams_paired_within_each_seed"] is True and doc["m_env_within_seed_paired_seed_count"] == 6
    assert doc["lesion_cut_audit_index"] and len(doc["lesion_cut_audit_index"]) == 18 and all(x["line_count_matches_n_cut"] for x in doc["lesion_cut_audit_index"])
    assert doc["viewer_step6"]["all_passed"] is True
    for cls in LESION_CLASSES_3:
        cs = doc["lesion_class_summaries"][cls]
        pv = list(cs["per_seed_pre_and_deficit_validity"].values())
        assert cs["n_pre_valid"] == sum(1 for v in pv if v["pre_valid"])
        assert cs["n_measurable_acute_deficit"] == sum(1 for v in pv if v["measurable_acute_deficit"])
        assert cs["n_recovery_denominator"] == sum(1 for v in pv if v["in_recovery_denominator"])
        assert (cs["n_pre_valid"], cs["n_measurable_acute_deficit"], cs["n_recovery_denominator"]) == expected_counts[cls]
    # Root cause pin: seeds 1000302 and 1000305 fail ONLY ridge_ro_bins_o majority margin (0.0 vs locked 0.03):
    pre_by_s = {int(r["seed"]): r["pre_bundle"] for r in doc["canonical_compact_rows"]}
    for s in (1000302, 1000305):
        b = pre_by_s[s]
        assert b["A_ro_777"] >= rule_l["pre_min_A_ro_hz"] and b["A_ro_ind"] >= rule_l["pre_min_A_ro_ind_hz"]
        assert b["A_ridge_777"] >= rule_l["pre_min_ridge_acc"] and b["A_ridge_ci95_low_777"] > rule_l["pre_min_ridge_ci95_low"]
        assert float(b["A_ridge_777"]) == float(b["A_ridge_majority_777"])
        assert float(b["A_ridge_777"]) < float(b["A_ridge_majority_777"]) + float(rule_l["pre_ridge_above_majority_margin"])
    assert doc["manifests_all_valid"] is True and doc["manifest_validation_errors"] == []
    assert doc["comparison_type"] == "in_silico_model_reliance_only" and doc["biological_claim_ceiling"] == "algorithmic_level_only"
    assert doc["freeze_all_pins_ok"] is True and doc["freeze_verification_summary"]["all_pins_ok"] is True
    assert doc["e_experiments_run"] == 0 and doc["r1_structural_birth_admission_used_as_evidence"] is False
    assert len(doc["canonical_vs_branch_wps_physics_sha_match_by_case"]) == 18 and all(doc["canonical_vs_branch_wps_physics_sha_match_by_case"].values())
    for m in doc["summary_manifests"]:
        validate_manifest(m)
        assert m["comparison_type"] == "in_silico_model_reliance_only"
        assert m["biological_claim_ceiling"] == "algorithmic_level_only"
    assert _contains_forbidden(doc) is None
    assert verify_repo_freezes()["all_pins_ok"] is True


def test_step6_m_env_within_seed_pairing_helper_unit_and_negative_controls():
    import copy
    from ncalive_brain.microcircuit.a3d_step6_analysis import compute_step6_m_env_within_seed_pairing

    classes = ["c0", "c1", "c2"]
    arms = ["no_learning", "weight_only", "weight_plus_structure"]
    rule = {"checkpoint_recovery_ticks": [100, 200, 300, 400]}
    seeds = [101, 202]

    def base_rows():
        can, br = [], []
        for s in seeds:
            shas = [f"seed{s}_seg{i}" for i in range(4)]
            for c in classes:
                can.append({"seed": s, "lesion_class": c, "m_env_segment_shas": list(shas), "m_env_all_segments_match_pure_schedule": True})
                for a in arms:
                    br.append({"seed": s, "lesion_class": c, "recovery_arm": a, "m_env_segment_shas": list(shas), "m_env_all_segments_match_pure_schedule": True})
        return can, br

    can0, br0 = base_rows()
    ok, det = compute_step6_m_env_within_seed_pairing(can0, br0, seeds, classes, arms, rule)
    assert ok is True and det["m_env_within_seed_paired_seed_count"] == 2 and det["m_env_distinct_seed_stream_tuple_count"] == 2

    # 1. One branch row mismatched on seed 2 only -> False:
    can1, br1 = copy.deepcopy(can0), copy.deepcopy(br0)
    br1[5]["m_env_segment_shas"][0] = "unpaired_other"
    ok1, det1 = compute_step6_m_env_within_seed_pairing(can1, br1, seeds, classes, arms, rule)
    assert ok1 is False and det1["m_env_within_seed_paired_seed_count"] == 1 and det1["m_env_streams_paired_within_each_seed"] is False

    # 2. One canonical row mismatched on seed 1 -> False:
    can2, br2 = copy.deepcopy(can0), copy.deepcopy(br0)
    can2[1]["m_env_segment_shas"][3] = "bad_can_seg"
    ok2, _ = compute_step6_m_env_within_seed_pairing(can2, br2, seeds, classes, arms, rule)
    assert ok2 is False

    # 3. Missing branch row on one seed -> False (row-count completeness fails even if remaining rows agree):
    can3, br3 = copy.deepcopy(can0), copy.deepcopy(br0)
    br3.pop(0)
    ok3, det3 = compute_step6_m_env_within_seed_pairing(can3, br3, seeds, classes, arms, rule)
    assert ok3 is False and det3["m_env_per_seed_row_counts_ok"] is False

    # 4. Pure schedule mismatch flag on any row -> False:
    can4, br4 = copy.deepcopy(can0), copy.deepcopy(br0)
    br4[2]["m_env_all_segments_match_pure_schedule"] = False
    ok4, det4 = compute_step6_m_env_within_seed_pairing(can4, br4, seeds, classes, arms, rule)
    assert ok4 is False and det4["m_env_pure_schedule_mismatch_row_count"] == 1

    # 5. Segment count shape mismatch -> False:
    can5, br5 = copy.deepcopy(can0), copy.deepcopy(br0)
    can5[0]["m_env_segment_shas"] = ["only_one"]
    ok5, det5 = compute_step6_m_env_within_seed_pairing(can5, br5, seeds, classes, arms, rule)
    assert ok5 is False and det5["m_env_segment_shape_bad_row_count"] == 1

    # 6. Unexpected extra seed row -> False:
    can6, br6 = copy.deepcopy(can0), copy.deepcopy(br0)
    can6.append({"seed": 999, "lesion_class": "c0", "m_env_segment_shas": [f"seed999_seg{i}" for i in range(4)], "m_env_all_segments_match_pure_schedule": True})
    ok6, det6 = compute_step6_m_env_within_seed_pairing(can6, br6, seeds, classes, arms, rule)
    assert ok6 is False and det6["m_env_unexpected_seed_row_count"] == 1



def test_step6_runner_dict_key_flows_static_consistency():
    import ast

    tree = ast.parse((ROOT / "scripts/run_mc_a3d_step6.py").read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}

    def sub_keys(fn_name: str, var_names: set[str]) -> set[str]:
        out: set[str] = set()
        for sub in ast.walk(funcs[fn_name]):
            if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name) and sub.value.id in var_names and isinstance(sub.slice, ast.Constant):
                if isinstance(sub.slice.value, str):
                    out.add(sub.slice.value)
        return out

    ret_keys: set[str] = set()
    for n in ast.walk(funcs["_load_step4_pre_lesion_snapshots"]):
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Dict):
            ret_keys |= {k.value for k in n.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    assert ret_keys
    for fn in ("part_prepare", "part_smoke", "part_run", "part_assemble"):
        assert sub_keys(fn, {"s4", "s4_now"}).issubset(ret_keys), fn

    lock_keys: set[str] = set()
    for n in ast.walk(funcs["part_prepare"]):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict):
            for tg in n.targets:
                if isinstance(tg, ast.Name) and tg.id == "doc":
                    lock_keys |= {k.value for k in n.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    for fn in ("part_prepare", "part_smoke", "part_run", "part_assemble"):
        assert sub_keys(fn, {"lock"}).issubset(lock_keys), fn

    pd_keys: set[str] = set()
    for n in ast.walk(funcs["part_run"]):
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Dict):
            for tg in n.targets:
                if isinstance(tg, ast.Name) and tg.id == "part_done":
                    pd_keys |= {k.value for k in n.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    assert sub_keys("part_assemble", {"part_done"}).issubset(pd_keys)


def test_step6_smoke_snap_map_tuple_key_and_static_pool_contract():
    import ast

    src_p = ROOT / "scripts/run_mc_a3d_step6.py"
    wsrc_p = ROOT / "ncalive_brain/microcircuit/a3d_step6_workers.py"
    tree = ast.parse(src_p.read_text(encoding="utf-8"))
    wtree = ast.parse(wsrc_p.read_text(encoding="utf-8"))
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    wfuncs = {n.name: n for n in wtree.body if isinstance(n, ast.FunctionDef)}

    # 1. part_smoke snap_map membership guard must use the (arm_label, seed, stage_index) tuple key, never bare int seed:
    smoke = funcs["part_smoke"]
    bad_membership = []
    good_tuple_membership = False
    for n in ast.walk(smoke):
        if isinstance(n, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn)) for op in n.ops):
            cmp_srcs = [ast.unparse(c) for c in n.comparators]
            is_snap_map_cmp = any("snap_map" in cs for cs in cmp_srcs)
            if is_snap_map_cmp and isinstance(n.left, ast.Name) and n.left.id == "smoke_seed":
                bad_membership.append(ast.unparse(n))
            if is_snap_map_cmp and isinstance(n.left, ast.Tuple) and len(n.left.elts) == 3:
                e0, e1, e2 = n.left.elts
                if (
                    isinstance(e0, ast.Constant) and e0.value == "weight_plus_structure"
                    and isinstance(e1, ast.Name) and e1.id == "smoke_seed"
                    and isinstance(e2, ast.Constant) and e2.value == 11
                ):
                    good_tuple_membership = True
    assert bad_membership == [], f"bare int seed membership on tuple-keyed snap_map: {bad_membership}"
    assert good_tuple_membership is True

    # 2. Production job builders emit every key read via job[...] or job.get(...) by target workers:
    def append_dict_keys(fn):
        ks = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "append" and n.args and isinstance(n.args[0], ast.Dict):
                ks |= {k.value for k in n.args[0].keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        return ks

    def job_keys_read(fn):
        ks = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "job" and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
                ks.add(n.slice.value)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and isinstance(n.func.value, ast.Name) and n.func.value.id == "job" and n.args and isinstance(n.args[0], ast.Constant):
                ks.add(n.args[0].value)
        return ks

    can_built = append_dict_keys(funcs["_build_s6_jobs_for_seeds"])
    br_built = append_dict_keys(funcs["_build_s6_branch_jobs"])
    assert can_built and br_built
    assert job_keys_read(wfuncs["worker_step6_canonical_life"]).issubset(can_built)
    assert job_keys_read(wfuncs["worker_step6_recovery_branch"]).issubset(br_built)

    # 3. branch job builder cr keys subset of keys read from cr in test small integration handoff (runtime-verified on worker rows):
    br_cr_keys = {n.slice.value for n in ast.walk(funcs["_build_s6_branch_jobs"]) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) and n.value.id == "cr" and isinstance(n.slice, ast.Constant)}
    assert br_cr_keys == {"lesion_class", "seed", "imm_ckpt_path", "imm_ckpt_file_sha256", "imm_full_physics_sha256"}
