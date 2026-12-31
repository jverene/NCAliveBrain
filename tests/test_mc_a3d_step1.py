from __future__ import annotations

import builtins
import glob
import json
import subprocess
import symtable
from pathlib import Path

import pytest
import torch

from ncalive_brain.microcircuit import a3d_bridge, a3d_hashes, a3d_seeds
from ncalive_brain.microcircuit.a3d_common import A_MECHANISTIC_GROUPS, PROTECTED_SEED_SETS
from ncalive_brain.microcircuit.a3d_hashes import (
    canonical_json_sha256,
    engine_sd_physics_sha256,
    state_tree_sha256,
    verify_repo_freezes,
)
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.plasticity import MechanisticRule
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
PRERUN_JSON = ROOT / "docs/data/mc_a3d_step1_prerun.json"
SUMMARY_JSON = ROOT / "docs/data/mc_a3d_step1_a_reference.json"


def _all_int_values_in_prior_jsons() -> set[int]:
    vals: set[int] = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, int) and not isinstance(o, bool):
            vals.add(int(o))

    for p in sorted(glob.glob(str(ROOT / "docs/data/*.json"))):
        if Path(p).name.startswith("mc_a3d_"):
            continue
        try:
            walk(json.loads(Path(p).read_text(encoding="utf-8")))
        except Exception:
            continue
    return vals


def _assert_symtable_module_globals(rel_path: str, module_obj) -> None:
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    top = symtable.symtable(src, rel_path, "exec")
    mod_names = set(vars(module_obj).keys()) | set(dir(builtins))

    def walk(tbl) -> None:
        for sym in tbl.get_symbols():
            if sym.is_referenced() and sym.is_global() and not sym.is_local():
                assert sym.get_name() in mod_names, f"undefined module global {sym.get_name()} in {rel_path}"
        for ch in tbl.get_children():
            walk(ch)

    walk(top)


def test_a3d_seed_plan_disjoint_locked_and_prior_clean():
    info = a3d_seeds.validate_a3d_seed_plan()
    assert info["n_organism_seeds"] == 39 and info["n_slot_integers"] == 507
    prior_ints = _all_int_values_in_prior_jsons()
    slots = a3d_seeds.all_a3d_slot_integers()
    assert len(slots) == len(set(slots))
    assert not (set(slots) & prior_ints), f"A3D slot integers overlap prior JSON ints: {set(slots) & prior_ints}"
    assert not (set(a3d_seeds.ORGANISM_SEEDS_ALL) & prior_ints), "A3D organism seeds overlap prior JSON ints"
    protected = {v for vals in PROTECTED_SEED_SETS.values() for v in vals}
    assert not (set(slots) & protected)
    assert not (set(a3d_seeds.ORGANISM_SEEDS_ALL) & protected)
    for s in a3d_seeds.ORGANISM_SEEDS_ALL:
        b = a3d_seeds.organism_slot_base(s)
        assert a3d_seeds.life_stream_seed(s) == b
        assert a3d_seeds.ind_probe_stream_seed(s) == b + 10
        assert a3d_seeds.structural_rng_seed(s) == b + 20
        assert a3d_seeds.scaffold_rng_seed(s) == b + 30
        assert a3d_seeds.contingency_seed(s) == b + 2
        for tgt in (0, 1):
            cs = a3d_seeds.contingency_seed(s, tgt)
            assert b + 2 <= cs < b + 10


def test_a3d_hashes_deterministic_and_physics_scope():
    a = {"x": [1.5, 2.0], "t": torch.tensor([1, 2, 3], dtype=torch.int64)}
    b = {"t": torch.tensor([1, 2, 3], dtype=torch.int64), "x": [1.5, 2.0]}
    assert state_tree_sha256(a) == state_tree_sha256(b)
    c = {"x": [1.5, 2.0], "t": torch.tensor([1, 2, 4], dtype=torch.int64)}
    assert state_tree_sha256(a) != state_tree_sha256(c)
    assert canonical_json_sha256({"b": 1, "a": 2}) == canonical_json_sha256({"a": 2, "b": 1})


def test_verify_repo_freezes_and_pinned_budgets_and_no_pt_tracked():
    fz = verify_repo_freezes(ROOT)
    assert fz["all_pins_ok"], fz["mismatches"]
    assert fz["expected_19_code_files_pinned"] and fz["append_only_prefixes_ok"]
    assert fz["default_mechanism_flags_all_false"]
    led = json.loads((ROOT / "docs/data/mc_of_eng_ledger.json").read_text(encoding="utf-8"))
    pilot_entries = [r for r in led["runs"] if r.get("kind") == "pilot_meta"]
    official_entries = [r for r in led["runs"] if r.get("kind") == "official_dev_acceptance"]
    assert len(pilot_entries) == 20 and all(r.get("status") == "completed" for r in pilot_entries)
    assert len(official_entries) == 0
    tracked_pt = subprocess.check_output(["git", "ls-files", "*.pt"], cwd=str(ROOT), text=True).strip()
    assert tracked_pt == ""


def test_a3d_bridge_config_and_topology_invariants():
    cfg = a3d_bridge.build_bridge_mc_config(seed=1_000_010)
    assert cfg.plasticity.rule_origin == "A" and cfg.input_diet.mode == "mechanistic"
    assert cfg.input_diet.K_latent == 0 and cfg.input_diet.allowed_groups == A_MECHANISTIC_GROUPS
    assert all(v is False for v in vars(cfg.mechanisms).values())
    topo, rnames = a3d_bridge.build_small_3d_bridge_topology(cfg, scaffold_seed=1_000_010)
    assert rnames == ["sens", "assc", "outp", "vis2", "subc", "cerb"]
    assert int(topo.L) == 32 and int(topo.edge_delay.min()) >= 1 and int(topo.edge_delay.max()) < int(topo.L)
    assert len(topo.reg.latent_indices) == 0 if hasattr(topo, "reg") else True
    eng = MicrocircuitEngine(cfg, B=1, topology=topo)
    assert isinstance(eng.rule, MechanisticRule) and len(eng.reg.latent_indices) == 0
    a3d_hashes.assert_no_dense_node_pair_tensors(
        {
            "positions": topo.positions,
            "group_ptr": topo.group_ptr,
            "group_pad": topo.group_pad,
            "dst_pad": topo.dst_pad,
            "edge_ch": eng.state.edge_ch,
        },
        n_cells=int(topo.N),
    )
    src = topo.edge_src.numpy()
    dst = topo.edge_dst.numpy()
    assert int((src == dst).sum()) == 0
    keys = src.astype("int64") * int(topo.N) + dst.astype("int64")
    assert len(set(keys.tolist())) == len(keys.tolist())


def test_a3d_bridge_A_life_controls_and_bitwise_resume_fast():
    r = a3d_bridge.run_a_bridge_experiment(seed=1_000_010, n_life_trials=10)
    assert r["is_mechanistic_A_rule"] and r["rule_parameter_count"] == 0
    assert r["K_latent"] == 0 and r["mechanisms_all_false"]
    cont = r["life_arms"]["contingent"]
    nl = r["life_arms"]["no_learning"]
    zm = r["life_arms"]["zero_modulator"]
    assert cont["s_ampa_changed_bitwise"] and cont["s_ampa_n_changed"] > 0 and cont["s_ampa_abs_delta_mean"] > 0.0
    assert not nl["s_ampa_changed_bitwise"] and nl["s_ampa_delta_mean"] == 0.0
    assert not zm["s_ampa_changed_bitwise"] and zm["s_ampa_delta_mean"] == 0.0
    assert r["mid_life_resume"]["bitwise_resume_all"] and r["mid_life_resume"]["resume_matches_main_life_s_ampa_bitwise"]
    assert r["mid_life_resume"]["lifetime_step_restored_not_zero"]
    assert r["m_env_non_plastic_bitwise_invariance"]
    assert r["no_duplicate_edges"] and r["no_autapses"] and r["forbidden_projection_edges_present"] == 0
    assert r["all_6_regions_populated"] and r["non_integer_position_fraction"] == 1.0
    assert r["dense_all_edge_passes"] == 0
    assert cont["max_abs_nmda_ratio_dev_unclamped"] < 1e-5


def test_a3d_bridge_subprocess_imports_no_E_modules_or_fastapi():
    from ncalive_brain.microcircuit.a3d_step1_regression import run_subprocess_no_e_import_check

    r = run_subprocess_no_e_import_check()
    assert r["ok"], r
    assert r["parsed"]["banned_modules_present"] == []


def test_diff_tree_and_prerun_spec_deterministic_and_symtable_clean():
    from ncalive_brain.microcircuit import a3d_step1_regression as s1

    assert s1.diff_tree_exact({"a": [1, {"b": True}]}, {"a": [1, {"b": True}]}) == []
    assert len(s1.diff_tree_exact({"a": [1, 2]}, {"a": [1, 3]})) == 1
    assert s1.diff_tree_exact({"a": 1, "wall_sec": 10}, {"a": 1, "wall_sec": 99}, exclude_keys=("wall_sec",)) == []
    assert len(s1.diff_tree_exact({"a": True}, {"a": 1})) == 1

    spec1 = s1.build_step1_prerun_spec(ROOT)
    spec2 = s1.build_step1_prerun_spec(ROOT)
    assert spec1 == spec2 and s1.verify_prerun_spec_hash(spec1)
    assert spec1["config_templates_all_exact"]
    assert spec1["verify_repo_freezes_before"]["all_pins_ok"]
    assert spec1["e_experiments_planned"] == 0 and spec1["e_meta_training_planned"] == 0

    _assert_symtable_module_globals("ncalive_brain/microcircuit/a3d_common.py", __import__("ncalive_brain.microcircuit.a3d_common", fromlist=["*"]))
    _assert_symtable_module_globals("ncalive_brain/microcircuit/a3d_seeds.py", a3d_seeds)
    _assert_symtable_module_globals("ncalive_brain/microcircuit/a3d_hashes.py", a3d_hashes)
    _assert_symtable_module_globals("ncalive_brain/microcircuit/a3d_bridge.py", a3d_bridge)
    _assert_symtable_module_globals("ncalive_brain/microcircuit/a3d_step1_regression.py", s1)

    import scripts.run_mc_a3d_step1 as runner

    _assert_symtable_module_globals("scripts/run_mc_a3d_step1.py", runner)


# ---------------- Committed-artifact tests (run after official Step 1 Pool completes) ----------------


def test_committed_step1_artifact_prerun_lock_and_deterministic_spec():
    from ncalive_brain.microcircuit import a3d_step1_regression as s1

    assert PRERUN_JSON.exists() and SUMMARY_JSON.exists()
    prerun = json.loads(PRERUN_JSON.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    assert s1.verify_prerun_spec_hash(prerun)
    assert prerun == s1.build_step1_prerun_spec(ROOT)
    assert summary["prerun_spec_sha256"] == prerun["prerun_spec_sha256"]
    assert summary["step1_advance_gate_pass"] is True
    assert all(summary["gate_checks"].values())


def test_committed_step1_artifact_exact_references_and_regen_hashes():
    from ncalive_brain.microcircuit.a3d_step1_regression import diff_tree_exact
    from ncalive_brain.microcircuit.ladder import build_ladder_topology
    from ncalive_brain.microcircuit.ladder_run import build_A_life_init

    prerun = json.loads(PRERUN_JSON.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    gates = json.loads((ROOT / "docs/data/mc_ladder_official_gates.json").read_text(encoding="utf-8"))
    r5 = json.loads((ROOT / "docs/data/mc_r5_continual_lesions.json").read_text(encoding="utf-8"))

    assert summary["p0"]["n_l0_mismatches"] == 0 and summary["p0"]["n_life_mismatches"] == 0
    assert summary["p1"]["n_l0_mismatches"] == 0 and summary["p1"]["n_life_mismatches"] == 0
    assert summary["p0"]["l1_summary_recomputed"] == gates["rungs"]["P0"]["l1_summary"]
    assert summary["p1"]["l1_summary_recomputed"] == gates["rungs"]["P1"]["l1_summary"]
    assert summary["p0"]["key_a_l1_metrics"]["cont_minus_nl_q_ro_777_mean_hz"] > 0
    assert summary["p0"]["key_a_l1_metrics"]["cont_minus_nl_q_ro_777_perm_p_one_sided"] < 0.05
    assert summary["p1"]["key_a_l1_metrics"]["cont_minus_nl_q_ro_777_perm_p_one_sided"] < 0.05

    assert summary["r5_reversal"]["n_r5_per_seed_mismatches_excluding_wall_sec"] == 0
    assert summary["r5_reversal"]["n_r5_aggregate_mismatches_excluding_manifests"] == 0
    assert summary["r5_reversal"]["n_r5_manifest_scientific_field_mismatches"] == 0
    agg = summary["r5_reversal"]["aggregate_recomputed_excluding_manifests"]
    assert diff_tree_exact(agg, {k: v for k, v in r5["continual"]["by_arm"]["A"].items() if k != "manifests"}) == []
    assert agg["frozen_rule_continual_learning_supported_preregistered"] is True

    for job in prerun["a_life_jobs"]:
        rung, s = job["rung"], int(job["seed"])
        cd = dict(job["cfg_dict"])
        cd["seed"] = s
        sd, _ = build_A_life_init(cd, rung, s, build_ladder_topology(rung))
        got = a3d_hashes.engine_sd_physics_sha256(sd)
        assert got == summary[rung.lower()]["life_init_physics_sha256_by_seed"][str(s)]


def test_committed_step1_artifact_manifests_freezes_hashes_and_zero_E():
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    prerun = json.loads(PRERUN_JSON.read_text(encoding="utf-8"))
    assert _contains_forbidden(summary) is None and summary["forbidden_phrase_scan_clean"] is True
    assert summary["n_manifests_validated"] == 31 and summary["manifest_errors"] == []
    assert summary["global_checks"]["all_manifests_valid"] is True
    assert summary["global_checks"]["all_manifests_forbidden_phrase_free"] is True
    validate_manifest(summary["bridge_3d"]["manifest"])
    assert summary["e_experiments_run"] == 0 and summary["e_meta_training_runs_executed"] == 0
    assert summary["budget_ledger_entries_added"] == 0 and summary["consumes_experimental_search_budget"] is False
    assert summary["bptt_horizon_ms"] == 0.0 and summary["f_theta_shared_rule_parameters_count"] == 0
    assert summary["controlled_perturbation_matched_count"] == 0
    assert summary["step1_organism_seed_fields_disjoint_from_a3d_fresh_gate_calib_life"] is True
    assert summary["inherited_summary_field_note"]
    for k in ("regen_life_init_hash_match_by_rung_seed", "regen_r5_life_init_hash_match_by_seed"):
        assert all(summary[k].values())
    for seed_map in (
        summary["p0"]["config_sha256_by_seed"],
        summary["p1"]["config_sha256_by_seed"],
        summary["p0"]["life_init_physics_sha256_by_seed"],
        summary["r5_reversal"]["life_init_physics_sha256_by_seed"],
    ):
        for h in seed_map.values():
            assert isinstance(h, str) and len(h) == 64
    fz = verify_repo_freezes(ROOT)
    assert fz["all_pins_ok"] and fz["budget_files_sha256"] == prerun["verify_repo_freezes_before"]["budget_files_sha256"]
