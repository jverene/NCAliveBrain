from __future__ import annotations

import json
from pathlib import Path

from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, load_budget
from ncalive_brain.microcircuit.provenance import COMPARISON_TYPES, _contains_forbidden, claim_scope_label, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
LOW = "low-convergence / anecdotal — weak evidence for constraint-driven generality"
STRICT = {"edge_strength", "pre_event", "post_event", "edge_latent", "mod_env"}
D3B_KEYS = ["edge_hidden_narrow", "edge_hidden_wide", "edge_layers_contrast", "substrate_laminar_slab", "graph_sparser_more_local"]
D3C_KEYS = ["delay_plus30ms", "delayed_xor", "stochastic_release_0p7", "background_noise_plus25pct"]


def test_d3_convergence_all_sub_stages_labels_and_integrity():
    p = ROOT / "docs/data/mc_d3_convergence.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["verbatim_low_convergence_label"] == LOW
    assert "d3a" in d["sub_stages"] and d["sub_stages"]["d3a"]["status"].startswith("completed")
    assert d["sub_stages"].get("d3b", {}).get("status") == "completed"
    assert d["sub_stages"].get("d3c", {}).get("status") == "completed"

    for ck in D3B_KEYS + D3C_KEYS:
        assert ck in d["conditions"], f"missing D3 condition {ck}"
        c = d["conditions"][ck]
        if c.get("skipped_due_to_ladder_gate_failure"):
            assert ck == "delayed_xor" and c.get("n_seeds", 0) == 0
            assert c["status"].startswith("completed")
            assert c["ladder_gate"] and c["ladder_gate"].get("ladder_pass") is False
            continue
        assert c["status"] == "completed", f"condition {ck} status {c['status']} != completed"
        assert c["f_theta_unchanged_all"] is True and c["life_init_bitwise_equal_all"] is True
        assert c["bptt_horizon_ms"] > 0
        if c["convergence_fraction"] < 0.5:
            assert c["low_convergence_label"] == LOW
        else:
            assert c["low_convergence_label"] is None
        if c["uninterpretable_due_to_ladder_failure"]:
            lg = c["ladder_gate"]
            assert lg and (lg.get("ladder_pass") is False or lg.get("l0_pass") is False)
        if c["arm"] == "E-strict":
            assert c["input_diet"]["mode"] == "E-strict" and set(c["input_diet"]["allowed_groups"]) == STRICT
        elif c["arm"] == "E-assisted":
            assert c["input_diet"]["mode"] == "E-assisted" and "pre_rate" in c["input_diet"]["allowed_groups"]
        for m in c["manifests"]:
            assert _contains_forbidden(m) is None
            validate_manifest(m)

    for arm, a in d["sub_stages"]["d3a"]["arms"].items():
        if a["convergence_fraction"] < 0.5:
            assert a["low_convergence_label"] == LOW

    # XOR trained only if ladder passed
    xor_lad_p = ROOT / "docs/data/mc_d3_xor_ladder.json"
    assert xor_lad_p.exists()
    xor_lad = json.loads(xor_lad_p.read_text(encoding="utf-8"))
    if not xor_lad["ladder_pass"]:
        # delayed_xor condition may be recorded with not-run gate block, never with E trained runs claiming support
        if "delayed_xor" in d["conditions"]:
            assert d["conditions"]["delayed_xor"].get("uninterpretable_due_to_ladder_failure") is True or d["conditions"]["delayed_xor"].get("n_seeds", 0) == 0

    st = d["conditions"]["size_transfer_block"]
    assert st["budget_runs_spent"] == 0
    assert set(st["by_target_N"].keys()) == {"1000", "4000"}
    for n_k, blk in st["by_target_N"].items():
        assert blk["n_seeds"] == 5 and blk["rule_transfer_sha256_equal_all"] is True
        assert blk["f_theta_unchanged_all_life_arms"] is True
        if blk["convergence_fraction"] < 0.5:
            assert blk["low_convergence_label"] == LOW
        for m in blk["manifests"]:
            assert _contains_forbidden(m) is None
            validate_manifest(m)
            assert int(m["N_target"]) == int(n_k)

    bdoc = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    assert diagnostic_search_count(bdoc) <= 20
    forbidden_toks = ("elig", "pre_rate", "post_rate", "pre_trace", "post_trace", "post_v")
    for r in bdoc["runs"]:
        for k in r.get("knobs_changed", {}):
            assert not any(tok in k.lower() for tok in forbidden_toks), f"forbidden rescue knob in budget diff {k}"

    exp = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    assert "<!-- MC_D3_BEGIN -->" in exp and "<!-- MC_D3_END -->" in exp and LOW in exp and "Claim scope" in exp


def test_d4_predictions_have_falsifiers_claim_ceilings_and_manifests():
    p = ROOT / "docs/data/mc_d4_predictions.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["record_type"] == "measured_D4_biological_relevance_predictions"
    assert d["controlled_perturbation_matched_count"] == 0
    assert d["biological_claim_ceiling"] == "algorithmic_level_only"
    assert len(d["predictions"]) >= 3
    assert _contains_forbidden(d) is None

    for m in d["manifests"]:
        assert _contains_forbidden(m) is None
        validate_manifest(m)
        assert m["biological_claim_ceiling"] == "algorithmic_level_only"

    ids = set()
    for pred in d["predictions"]:
        pid = pred["id"]
        assert pid not in ids
        ids.add(pid)
        for k in ("title", "algorithmic_hypothesis", "distinctive_prediction", "alternative_explanation", "falsifier", "biological_test_sketch", "model_finding_reference", "arm", "mechanism_origin", "training_signal", "source_model_lane", "source_mechanism_origin"):
            assert isinstance(pred.get(k), str) and pred[k].strip(), f"{pid} missing non-empty string {k}"
        assert pred["comparison_type"] in COMPARISON_TYPES and pred["comparison_type"] != "controlled_perturbation_matched"
        assert pred["biological_claim_ceiling"] == "algorithmic_level_only"
        assert pred["claim_scope"] == claim_scope_label(pred["comparison_type"], pred["biological_claim_ceiling"])
        assert isinstance(pred["input_diet"]["allowed_groups"], list) and "K_latent" in pred["input_diet"]
        assert isinstance(pred["latent_tau_prior"], str) and pred["latent_tau_prior"]
        assert isinstance(pred["bptt_horizon_ms"], (int, float))
        rt = pred["real_data_test"]
        assert rt["status"] in ("tested_heldout_real_data", "tested_natural_condition", "model_only_untested_on_matched_biology")
        if rt["status"] != "model_only_untested_on_matched_biology":
            assert "measured_real_value" in rt and "measured_model_value" in rt
            assert isinstance(rt["passed_falsifier_test"], bool)
            assert "falsifier_rule" in rt
        # No emergence claim wording on non-E-strict or mechanistic/distilled arms
        if pred["arm"] in ("A", "B", "C"):
            assert pred["mechanism_origin"] != "emergent"

    exp = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    assert "<!-- MC_D4_BEGIN -->" in exp and "<!-- MC_D4_END -->" in exp and "Claim scope" in exp
    for pid in ids:
        assert pid in exp
