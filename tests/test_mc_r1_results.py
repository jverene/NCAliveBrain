from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.provenance import (
    MechanismAdmissionLedger,
    _contains_forbidden,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parent.parent

ORIGINAL_THRESHOLDS = {
    "adaptation": 0.05,
    "stp": 0.05,
    "gabab": 0.15,
    "neuromod_fields": 0.5,
    "extracellular_k": 0.05,
    "synaptic_tag": 0.5,
    "spine_turnover": 0.05,
    "structural_birth": 0.05,
}


def test_r1_admission_summary_and_ledger_consistency_and_threshold_integrity():
    s_path = ROOT / "docs/data/mc_r1_admissions_summary.json"
    l_path = ROOT / "docs/data/mechanism_admissions.json"
    assert s_path.exists() and l_path.exists()
    s = json.loads(s_path.read_text(encoding="utf-8"))
    assert s["record_type"] == "measured_R1_mechanism_admissions_summary"
    assert s["n_mechanisms_tested"] == 8
    assert s["seeds"] == [21, 22, 23, 24, 25]
    assert s["biological_claim_ceiling"] == "algorithmic_level_only"
    assert s["comparison_type"] == "unmatched_prediction"

    led = MechanismAdmissionLedger.load(l_path)
    led_json = json.loads(l_path.read_text(encoding="utf-8"))["mechanisms"]
    for e in led_json:
        assert isinstance(e.get("history"), list)
        assert e["expected_gain"]["threshold_vs_without"] == ORIGINAL_THRESHOLDS[e["mechanism"]], f"threshold drifted on {e['mechanism']}"

    for name, thr in ORIGINAL_THRESHOLDS.items():
        c = s["mechanisms"][name]
        e = led.entries[name]
        assert c["status"] == e["status"] and c["status"] in ("admitted", "rejected")
        assert c["threshold"] == thr
        assert c["kill_criterion"] == e["kill_criterion"]
        vals = c["per_seed_metric_values"]
        assert len(vals) == 5 and c["per_seed_kill_flags"] is not None and len(c["per_seed_kill_flags"]) == 5
        mean_v = float(np.mean(vals))
        expected_status = "admitted" if (mean_v >= thr and not any(c["per_seed_kill_flags"])) else "rejected"
        assert c["status"] == expected_status, f"{name} status {c['status']} != mechanical rule {expected_status} (mean={mean_v}, kill={c['per_seed_kill_flags']})"
        assert c["kill_any_seed_triggered"] == any(c["per_seed_kill_flags"])

    cfg_base = MicrocircuitConfig.for_arm("A", seed=1)
    assert all(v is False for v in vars(cfg_base.mechanisms).values())
    cfg_ref = MicrocircuitConfig.reference_profile(seed=1)
    ref_flags = s["reference_profile_mechanism_flags"]
    for k, v in vars(cfg_ref.mechanisms).items():
        assert bool(v) == bool(led.is_admitted(k)) == bool(ref_flags[k])

    sb = s["mechanisms"]["structural_birth"]
    if all(v == 0.0 for v in sb["per_seed_metric_values"]):
        assert sb["metric_validity_note"] and "METRIC VALIDITY WARNING" in sb["metric_validity_note"]

    assert "manifest" in s and _contains_forbidden(s["manifest"]) is None
    validate_manifest(s["manifest"])
    exp_txt = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    assert "<!-- MC_R1_BEGIN -->" in exp_txt and "<!-- MC_R1_END -->" in exp_txt and "Claim scope" in exp_txt
