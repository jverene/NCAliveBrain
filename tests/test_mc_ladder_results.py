from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from ncalive_brain.microcircuit.config import STRICT_E_GROUPS
from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, flat_sha256, load_budget
from ncalive_brain.microcircuit.ladder import LOW_CONV_LABEL
from ncalive_brain.microcircuit.ladder_budget import (
    PURPOSE_PRIMARY,
    PURPOSE_REPA,
    PURPOSE_SEARCH,
    assert_within_caps,
    counts_by_purpose,
    load_ladder_budget,
)
from ncalive_brain.microcircuit.ladder_spec import REPA_SEEDS, ladder_spec_sha256
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
STRICT_SET = set(STRICT_E_GROUPS)


def test_ladder_budget_caps_purposes_snapshots_and_attempt_history():
    bdoc = load_ladder_budget(ROOT / "docs/data/mc_ladder_budget.json")
    assert_within_caps(bdoc)
    c = counts_by_purpose(bdoc)
    assert c[PURPOSE_PRIMARY] == 24 and c[PURPOSE_REPA] == 18 and c[PURPOSE_SEARCH] == 0
    assert len(bdoc["runs"]) == 42
    assert set(bdoc["frozen_rung_primaries"].keys()) == {"P0", "P1", "P2"}

    for r in bdoc["runs"]:
        assert r["rung"] in ("P0", "P1", "P2"), f"P3 must have zero ladder budget runs: {r['rung']}"
        assert set(r["input_diet_groups"]) == STRICT_SET and len(r["input_diet_groups"]) == 5
        fp = bdoc["frozen_rung_primaries"][r["rung"]]
        assert r["snapshot_sha256"] == fp["sha256"]
        assert r["pre_registration_ref"] == "docs/LADDER_PREREGISTRATION.md"
        if r["purpose"] == PURPOSE_PRIMARY:
            assert r["arm"] == "E-strict"
            assert r["distill_params"] is None and r["allowed_axis_overrides"] == [] and r["knobs_changed"] == {}
            assert r["seed"] in range(41, 49) and r["status"] == "completed"
        elif r["purpose"] == PURPOSE_REPA:
            assert r["arm"] == "REP-A"
            assert r["allowed_axis_overrides"] == [] and r["knobs_changed"] == {}
            assert r["distill_params"] == fp["distill_params"]
            assert r["seed"] in list(REPA_SEEDS) and r["status"] == "completed"

    for fp in bdoc["frozen_rung_primaries"].values():
        assert fp["ladder_pass"] and fp["l0_pass"] and fp["l1_pass"]
        assert flat_sha256(fp["flat"]) == fp["sha256"]

    first_eight = [r for r in bdoc["runs"] if r["rung"] == "P0" and r["purpose"] == PURPOSE_PRIMARY]
    assert len(first_eight) == 8
    for e in first_eight:
        assert e["status"] == "completed"
        statuses = [a["status"] for a in e["attempts"]]
        assert statuses[:2] == ["failed_or_aborted", "failed_or_aborted"] and statuses[-1] == "completed"

    micro_sha = hashlib.sha256((ROOT / "docs/data/mc_e_diagnostic_budget.json").read_bytes()).hexdigest()
    assert bdoc["microcircuit_diagnostic_budget_sha256_frozen"] == micro_sha
    mb = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    assert diagnostic_search_count(mb) == 12 and len(mb["runs"]) == 76


def test_official_ladder_gates_ladder_pass_and_p3_rate_skip_reason():
    g = json.loads((ROOT / "docs/data/mc_ladder_official_gates.json").read_text(encoding="utf-8"))
    assert g["ladder_spec_sha256"] == ladder_spec_sha256()
    for r in ("P0", "P1", "P2"):
        assert g["rungs"][r]["ladder_pass"] is True
        assert g["rungs"][r]["l0_pass"] is True and g["rungs"][r]["l1_pass"] is True
    p3 = g["rungs"]["P3"]
    assert p3["ladder_pass"] is False and p3["l0_pass"] is True and p3["l1_pass"] is False
    assert p3["l1_checks"]["mean_probe_e_rate_lt_45hz"] is False
    assert p3["l1_checks"]["perm_p_777_lt_0p05"] is True and p3["l1_checks"]["mean_gain_777_gt_0"] is True
    assert _contains_forbidden(g) is None
    for m in g["manifests"]:
        validate_manifest(m)


def test_ladder_summary_e_a_repa_labels_invariants_and_first_failure():
    s = json.loads((ROOT / "docs/data/mc_ladder_summary.json").read_text(encoding="utf-8"))
    assert s["ladder_spec_sha256"] == ladder_spec_sha256()
    assert s["measured_e_rungs_completed"] == ["P0", "P1", "P2"] and s["skipped_e_rungs"] == ["P3"]
    assert s["all_f_theta_bitwise_unchanged_during_life"] is True

    p3 = s["rungs"]["P3"]
    assert p3["status"] == "skipped_ladder_gate_failure" and p3["ladder_pass"] is False
    assert p3["e_strict"] is None and p3["a_ref"] is None and p3["rep_a"] is None
    assert p3["uninterpretable_due_to_ladder_failure"] is True

    expected_bptt = {"P0": 180.0, "P1": 320.0, "P2": 280.0}
    for r in ("P0", "P1", "P2"):
        rb = s["rungs"][r]
        es, aref, rep = rb["e_strict"], rb["a_ref"], rb["rep_a"]
        assert es["arm"] == "E-strict" and es["mechanism_origin"] == "meta_learned_functional_objective"
        assert es["n_seeds"] == 8 and es["n_seeds_converged"] == 0
        assert es["low_convergence_label"] == LOW_CONV_LABEL
        assert es["above_chance_vs_no_learning_preregistered"] is False and es["emergent_reward_gated_credit_assignment_supported"] is False
        assert es["f_theta_unchanged_all"] is True and es["life_init_bitwise_equal_all"] is True
        assert es["bptt_horizon_ms"] == expected_bptt[r]
        assert aref["above_chance_vs_no_learning_preregistered"] is True and aref["emergent_reward_gated_credit_assignment_supported"] is True
        assert aref["n_seeds"] == 8

        assert rep["arm"] == "REP-A" and rep["mechanism_origin"] == "distilled_from_teacher"
        assert rep["n_seeds"] == 6 and rep["f_theta_unchanged_all"] is True
        assert rep["low_convergence_label"] == LOW_CONV_LABEL
        assert rep["rep_a_closed_loop_functional_learning_supported"] is False
        assert rep["rep_a_reward_gating_controls_pass_descriptive"] is False

        for blk in (es, aref, rep):
            for rec in blk["life_records"]:
                assert all(d == 0.0 for d in rec["life_arms"]["no_learning"]["s_ampa_delta_vec"])
                assert rec["f_theta_unchanged_all_life_arms"] is True
                for m in ("contingent", "no_learning", "shuffled_M_env", "zero_modulator"):
                    assert rec["life_arms"][m]["f_theta_unchanged_during_life"] is True

    assert s["rungs"]["P0"]["rep_a"]["rep_a_potentiates_s_ampa_over_life_descriptive"] is True
    assert s["rungs"]["P0"]["rep_a"]["rep_a_above_chance_vs_nl_descriptive"] is True
    assert s["rungs"]["P1"]["rep_a"]["rep_a_potentiates_s_ampa_over_life_descriptive"] is True
    assert s["rungs"]["P1"]["rep_a"]["rep_a_above_chance_vs_nl_descriptive"] is True
    assert s["rungs"]["P2"]["rep_a"]["rep_a_above_chance_vs_nl_descriptive"] is False

    fp = s["first_point_of_failure"]
    assert fp["first_failure_found"] is True and fp["rung"] == "P0" and fp["kind"] == "E_strict_functional_existence_failure"
    assert fp["all_four_rungs_E_positive"] is False

    mans = s["manifests"]
    assert len(mans) >= 100
    rep_mans = [m for m in mans if m["arm"] == "REP-A"]
    assert len(rep_mans) >= 18
    for m in mans:
        validate_manifest(m)
        assert m["comparison_type"] != "controlled_perturbation_matched"
        assert m["biological_claim_ceiling"] == "algorithmic_level_only"
        if m["arm"] in ("E-strict", "REP-A"):
            assert set(m["input_diet"]["allowed_groups"]) == STRICT_SET
        if m["arm"] == "REP-A":
            assert m["mechanism_origin"] == "distilled_from_teacher"
        elif m["arm"] == "E-strict":
            assert m["mechanism_origin"] == "meta_learned_functional_objective"
        elif m["arm"] == "A":
            assert m["mechanism_origin"] == "mechanistic_teacher"
    assert _contains_forbidden(s) is None


def test_ladder_timing_diagnostic_control_and_mechanism_attribution():
    t = json.loads((ROOT / "docs/data/mc_ladder_update_timing.json").read_text(encoding="utf-8"))
    assert t["zero_meta_training_updates_spent"] is True and t["zero_budget_ledger_entries_spent"] is True
    assert t["a_positive_control_exact_zero_ds_on_menv_zero_ticks"] is True
    prs = t["per_rung_summary"]
    for r in ("P0", "P1", "P2"):
        a = prs[r]["A"]
        assert abs(a["signed_ds_per_edge_on_menv_zero_ticks"]) < 1e-9
        assert a["gross_abs_ds_fraction_on_menv_zero_ticks_mean"] == 0.0
        assert a["max_conservation_abs_error"] < 1e-3
    assert prs["P0"]["E-strict"]["signed_ds_per_edge_on_menv_zero_ticks"] < -0.5
    assert prs["P1"]["E-strict"]["signed_ds_per_edge_on_menv_zero_ticks"] < -0.5
    assert prs["P0"]["REP-A"]["signed_ds_per_edge_on_menv_zero_ticks"] > 0.2
    assert prs["P1"]["REP-A"]["signed_ds_per_edge_on_menv_zero_ticks"] > 0.2
    assert len(t["per_seed_records"]) == 54 and len(t["manifests"]) == 54
    for m in t["manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(t) is None


def test_calib_amendment_and_experiments_mc_ladder_block_present_and_clean():
    cal = json.loads((ROOT / "docs/data/mc_ladder_calib.json").read_text(encoding="utf-8"))
    am = json.loads((ROOT / "docs/data/mc_ladder_calib_amendment_a1.json").read_text(encoding="utf-8"))
    assert cal["ladder_spec_sha256"] == ladder_spec_sha256() == am["ladder_spec_sha256"]
    assert am["base_calib_json_sha256"] == hashlib.sha256((ROOT / "docs/data/mc_ladder_calib.json").read_bytes()).hexdigest()
    for r, mlr in (("P0", 0.004), ("P1", 0.007), ("P2", 0.001)):
        assert cal["per_rung"][r]["selected"]["mech_lr"] == mlr
    assert am["selected_overrides"]["P3"]["mech_lr"] == 0.0005
    for d in (cal, am):
        assert _contains_forbidden(d) is None
        for m in d["manifests"] if "manifests" in d else []:
            validate_manifest(m)

    exp = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    blocks = re.findall(r"<!-- (MC_[A-Z0-9_]+)_BEGIN -->(.*?)<!-- \1_END -->", exp, flags=re.S)
    d_mc = dict(blocks)
    assert "MC_LADDER" in d_mc
    assert LOW_CONV_LABEL in d_mc["MC_LADDER"] and "REP-A" in d_mc["MC_LADDER"]
    txt = (ROOT / "docs/LADDER_PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- LADDER_SPEC_SHA256: ([0-9a-f]{64}) -->", txt)
    assert m is not None and m.group(1) == ladder_spec_sha256()
