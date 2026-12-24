from __future__ import annotations

import json
from pathlib import Path

from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent


def test_r5_continual_and_lesion_summary_invariants_and_claim_tags():
    p = ROOT / "docs/data/mc_r5_continual_lesions.json"
    assert p.exists(), "R5 official summary must be written by run_mc_r5_continual_lesions.py summarize --write-docs after continual and lesions"
    s = json.loads(p.read_text(encoding="utf-8"))
    assert s["record_type"] == "measured_R5_continual_lesions_official"
    assert s["no_controlled_perturbation_matched_claimed"] is True
    assert s["biological_claim_ceiling"] == "algorithmic_level_only"

    c_obj = s["continual"]
    assert c_obj is not None and "by_arm" in c_obj and len(c_obj["by_arm"]) >= 2
    for arm, blk in c_obj["by_arm"].items():
        assert blk["n_seeds"] >= 5
        assert blk["f_theta_unchanged_all"] is True, f"f_theta changed in continual arm {arm}"
        assert blk["plastic_off_weights_untouched_all"] is True
        assert blk["lifetime_monotonic_and_no_resets_all"] is True
        assert blk["probe_canonical_step_untouched_all"] is True
        for m in blk["manifests"]:
            assert _contains_forbidden(m) is None
            validate_manifest(m)
            assert m["biological_claim_ceiling"] == "algorithmic_level_only"
        for ps in blk["per_seed"]:
            assert ps["lifetime_monotonic_both"] and ps["probe_canonical_step_untouched_all"] and ps["f_theta_unchanged"]
        if blk.get("convergence_fraction", 1.0) < 0.5:
            assert blk.get("low_convergence_label") is not None
        if blk["mechanism_origin"] != "mechanistic_teacher":
            assert blk["bptt_horizon_ms"] > 0

    l_obj = s["lesions"]
    assert l_obj is not None and "aggregate" in l_obj
    agg = l_obj["aggregate"]
    assert agg["n_seeds"] >= 5
    assert agg["comparison_type_lesions"] == "in_silico_model_reliance_only"
    assert agg["biological_claim_ceiling"] == "algorithmic_level_only"
    assert "relies on" in agg["claim_scope"]

    expected_arms = {
        "no_learning_fixed_edges", "synaptic_plasticity_only",
        "plasticity_plus_birth_low_budget", "plasticity_plus_birth_standard_budget", "plasticity_plus_birth_high_budget",
    }
    assert set(agg["recovery_arms"].keys()) == expected_arms
    for an, ab in agg["recovery_arms"].items():
        assert ab["accounting_identity_exact_all_seeds"] is True
        assert ab["post_o_anticip_mean_rate_hz"]["mean"] is not None
        assert ab["unique_exact_reformation_fraction"] is not None

    for ps in agg["per_seed"]:
        assert ps["recovery_arms"]["no_learning_fixed_edges"]["s_ampa_mean_abs_delta_over_recovery"] == 0.0
        for an in expected_arms:
            ra = ps["recovery_arms"][an]
            assert ra["rule_sd_unchanged_during_recovery"] is True
            assert ra["edge_accounting_identity_exact"] is True
            assert ra["gross_added_pairs_present_at_end_not_at_imm"] - ra["removed_during_recovery_pairs_from_imm"] == ra["net_edge_change"]

    for m in agg["manifests_lesion"] + agg["manifests_vip"]:
        assert _contains_forbidden(m) is None
        validate_manifest(m)
        assert m["comparison_type"] == "in_silico_model_reliance_only"

    vip = agg["vip_incoming_exc_lesion_model_reliance"]
    assert vip["comparison_type"] == "in_silico_model_reliance_only"
    assert vip["vip_n_cells_mean"] > 0
    for pl_lbl in ("plastic_on", "plastic_off"):
        assert vip[pl_lbl]["lesioned_minus_unperturbed_rate_hz"] is not None
        assert vip[pl_lbl]["perm_p_two_sided"] is not None
        assert vip[pl_lbl]["lifetime_matched_duration_all"] is True

    exp = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    assert "<!-- MC_R5_BEGIN -->" in exp and "<!-- MC_R5_END -->" in exp and "Claim scope" in exp
