from __future__ import annotations

import json
import sys
from pathlib import Path

from ncalive_brain.microcircuit.diagnostic_budget import load_budget, diagnostic_search_count
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_mc_d2_mechanism import sha256_file, verify_file_committed_in_head

LOW = "low-convergence / anecdotal — weak evidence for constraint-driven generality"
STRICT = {"edge_strength", "pre_event", "post_event", "edge_latent", "mod_env"}


def test_d2_official_summary_parts_and_prereg_git_binding():
    s = json.loads((ROOT / "docs/data/mc_d2_summary.json").read_text(encoding="utf-8"))
    assert s["record_type"] == "measured_D2_causal_mechanism_identification_summary"
    assert s["missing_parts_files"] == []
    assert set(s["present_parts"]) == {"lag", "tau", "scramble", "scale_sweep", "menv"}
    assert s["controlled_perturbation_matched_count"] == 0
    assert s["biological_claim_ceiling"] == "algorithmic_level_only"
    assert isinstance(s["baseline_above_chance_learning_for_trace_claims"], bool)
    if not s["baseline_above_chance_learning_for_trace_claims"]:
        assert s["emergent_strict_latent_mechanism_claim_licensed"] is False

    arm = s["arm"]
    assert arm in ("E-strict", "E-assisted")
    for m in s["manifests"]:
        validate_manifest(m)
        assert _contains_forbidden(m) is None

    # Lag
    lag = s["parts"]["lag"]
    assert len(lag["channels"]) > 0 and lag["arm"] == arm
    for ch in lag["channels"]:
        assert len(ch["sep10_lag_profile"]) == 7
        assert 0.0 <= ch["max_mean_auc"] <= 1.0 and 0.0 <= ch["mean_frac_syn_any_lag_above_null95"] <= 1.0

    # Tau
    tau = s["parts"]["tau"]
    assert len(tau["channels"]) > 0 and abs(sum(c["mean_abs_weight_share_for_ds"] for c in tau["channels"]) - 1.0) < 1e-3
    assert len(tau["top_weight_channel_per_seed"]) == len(tau["seeds"])

    # Scramble
    sc = s["parts"]["scramble"]
    assert sc["comparison_type"] == "in_silico_model_reliance_only"
    assert sc["random_channel_selection_null"]["n_null_draws"] == 2000
    assert len(sc["per_channel_summary"]) == 2 * len(tau["channels"])
    for row in sc["per_channel_summary"]:
        assert abs(row["S_sel_mean"] - (row["L_delay_mean"] - row["L_imm_mean"])) < 1e-6
        assert 0.0 <= row["frac_seeds_S_sel_positive"] <= 1.0
    validate_manifest(sc["manifest"])
    assert _contains_forbidden(sc["manifest"]) is None

    # Scale latent decay: cryptographic prereg verification still holds and matches recorded sha256
    sw = s["parts"]["scale_sweep"]
    assert sw["prereg_git_verification"]["matches_head_blob"] is True
    assert sw["prereg_strictly_precedes_sweep"] is True and sw["ckpt_rule_hash_verified_all"] is True
    prereg_p = ROOT / "docs/data/mc_d2_prereg_scale_latent_decay.json"
    ver_now = verify_file_committed_in_head(prereg_p, ROOT)
    assert ver_now["matches_head_blob"] is True, "scale_latent_decay prereg modified after being committed"
    assert sha256_file(prereg_p) == sw["prereg_sha256_at_run"]
    assert len(sw["evaluation"]) == 2
    assert sw["all_predictions_pass"] == all(bool(e["overall_pass"]) for e in sw["evaluation"])
    assert sw["point_band_and_direction_all_pass"] == all(bool(e["point_prediction_evaluation"]["pass"]) for e in sw["evaluation"])
    assert sw["direction_match_all"] == all(bool(e["direction_match_only"]) for e in sw["evaluation"])
    base_pf = sw["baseline_agg"]["period_ms_fixed"]
    assert base_pf is not None
    for g_res in sw["gammas_results"].values():
        assert g_res["agg"]["period_ms_fixed"] == base_pf

    # Menv timing
    menv = s["parts"]["menv"]
    assert len(menv["delay_reward_shift_curves_summary"]) > 0
    assert menv["outcome_window_mod_blocked"]["unblocked_0shift_mean_gain_delay_hz"] is not None
    assert menv["outcome_window_mod_blocked"]["paired_unblocked_minus_blocked_gain_drop_hz"] is not None
    validate_manifest(menv["manifest"])


def test_d2_tau_prior_ablation_integrity_and_diet_labels():
    p = ROOT / "docs/data/mc_d2_tau_prior_ablation.json"
    assert p.exists()
    t = json.loads(p.read_text(encoding="utf-8"))
    expected_conds = {"log_spaced_learn", "uniform_tau_learn", "random_loguniform_learn", "log_spaced_fixed", "uniform_tau_fixed"}
    assert set(t["conditions"].keys()) == expected_conds
    assert t["seeds"] == [21, 22, 23, 24]
    assert t["bptt_horizon_ms"] > 0
    assert t["all_f_theta_bitwise_unchanged_during_life"] is True
    assert t["claim_wording_generic_multiscale"] == "the network discovered how to use generic multiscale latent state for credit assignment"

    for ck, c in t["conditions"].items():
        spec = c["condition_spec"]
        assert c["fixed_tau_verified_unchanged"] is (True if not spec["learn_log_tau"] else None)
        if not spec["learn_log_tau"]:
            assert c["max_abs_tau_drift_from_init_ms_all_seeds"] < 1e-5
        if spec["prior"] == "uniform_tau":
            assert abs(c["tau_prior_mean_init_ms"] - 50.0) < 1e-3
        if c["convergence_fraction"] < 0.5:
            assert c["low_convergence_label"] == LOW
        else:
            assert c["low_convergence_label"] is None

    for pr in t["per_seed_records"]:
        m = pr["manifest"]
        assert _contains_forbidden(m) is None
        validate_manifest(m)
        assert m["latent_tau_prior"] in ("log_spaced", "uniform_tau", "random_loguniform")
        if t["case"] == 1 and t["reference_arm"] == "E-strict":
            assert set(m["input_diet"]["allowed_groups"]) == STRICT
        else:
            assert "pre_rate" in m["input_diet"]["allowed_groups"]  # E-assisted named arm never claimed strict

    bdoc = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    assert diagnostic_search_count(bdoc) <= 20

    exp = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    for beg, end in (("<!-- MC_D2_BEGIN -->", "<!-- MC_D2_END -->"), ("<!-- MC_D2_TAU_PRIOR_BEGIN -->", "<!-- MC_D2_TAU_PRIOR_END -->")):
        assert beg in exp and end in exp
    assert "the network discovered how to use generic multiscale latent state for credit assignment" in exp and "Claim scope" in exp
