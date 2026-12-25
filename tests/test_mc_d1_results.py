from __future__ import annotations

import json
from pathlib import Path

from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, flat_sha256, load_budget
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
LOW = "low-convergence / anecdotal — weak evidence for constraint-driven generality"
STRICT = ["edge_strength", "pre_event", "post_event", "edge_latent", "mod_env"]


def test_d1_official_summary_controls_diets_budget_and_invariants():
    s = json.loads((ROOT / "docs/data/mc_d1_summary.json").read_text(encoding="utf-8"))
    assert s["record_type"] == "measured_D1_official_primary_and_controls"
    assert s["ladder"]["l0_pass"] is True and s["ladder"]["l1_pass"] is True and s["ladder"]["ladder_pass"] is True
    assert s["missing_checkpoints"] == [], f"missing D1 checkpoints: {s['missing_checkpoints']}"
    assert s["all_f_theta_bitwise_unchanged_during_life"] is True
    assert s["all_life_init_bitwise_equal"] is True
    assert s["budget_accounting"]["diagnostic_search_count"] == 12
    assert s["budget_accounting"]["diagnostic_search_count"] <= 20

    for arm in ("E-strict", "E-assisted", "E-noLatent", "A"):
        assert arm in s["arms"], f"missing D1 arm {arm}"
        b = s["arms"][arm]
        assert b["n_seeds"] == 8 and b["seeds"] == [21, 22, 23, 24, 25, 26, 27, 28]
        assert b["f_theta_unchanged_all"] is True and b["life_init_bitwise_equal_all"] is True
        if b["convergence_fraction"] < 0.5:
            assert b["low_convergence_label"] == LOW
        else:
            assert b["low_convergence_label"] is None
        if arm != "A":
            assert b["bptt_horizon_ms"] == 600.0

    assert s["arm_diets"]["E-assisted"]["allowed_groups"] == STRICT + ["pre_rate", "post_rate"]
    assert s["arm_diets"]["E-noLatent"]["K_latent"] == 0
    assert set(s["arm_diets"]["E-noLatent"]["allowed_groups"]) == {"edge_strength", "pre_event", "post_event", "mod_env"}

    strict_manifests = 0
    for m in s["manifests"]:
        assert _contains_forbidden(m) is None
        validate_manifest(m)
        if m.get("arm") == "E-strict":
            strict_manifests += 1
            assert set(m["input_diet"]["allowed_groups"]) == set(STRICT)
            assert "elig" not in m["input_diet"]["allowed_groups"]
            assert "pre_rate" not in m["input_diet"]["allowed_groups"] and "post_rate" not in m["input_diet"]["allowed_groups"]
            assert m["mechanism_origin"] == "meta_learned_functional_objective"
    assert strict_manifests >= 8

    bdoc = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    assert diagnostic_search_count(bdoc) == 12
    assert bdoc["frozen_primary_sha256"] is not None and flat_sha256(bdoc["frozen_primary_flat"]) == bdoc["frozen_primary_sha256"]
    primary_entries = [r for r in bdoc["runs"] if r.get("purpose") == "preregistered_convergence" and not r.get("knobs_changed")]
    assert len(primary_entries) == 8
    assert sorted(int(r["seed"]) for r in primary_entries) == [21, 22, 23, 24, 25, 26, 27, 28]
    for r in primary_entries:
        assert r["status"] == "completed"
        assert r["pre_registration_ref"] == "D37/D41"
        assert r["allowed_axis_overrides"] == []

    audit = json.loads((ROOT / "docs/data/mc_d1_screen_weight_channel_audit.json").read_text(encoding="utf-8"))
    assert len(audit["per_config"]) == 6 and audit["all_f_theta_unchanged"] is True
    for row in audit["per_config"]:
        for k in ("s_ampa_end_mean", "s_nmda_end_mean", "s_gaba_end_mean"):
            assert isinstance(row[k], float)

    exp = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    assert "<!-- MC_D1_BEGIN -->" in exp and "<!-- MC_D1_END -->" in exp and "Claim scope" in exp
