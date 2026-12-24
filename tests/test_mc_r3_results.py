from __future__ import annotations

import json
from pathlib import Path

from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
ABC_LABEL = "distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"


def test_r3_abc_comparison_measured_fields_and_adoption_consistency():
    p = ROOT / "docs/data/mc_r3_summary.json"
    assert p.exists(), "R3 summary must be written by run_mc_r3_abc.py --part eval --write-docs after collect/train_b/train_c/throughput/calibration"
    s = json.loads(p.read_text(encoding="utf-8"))
    assert s["canonical_label"] == ABC_LABEL

    tb = s["train_b_distillation"]
    assert tb["val_eval"]["normalized_mse_by_channel_std"] is not None

    bc = s["B_closed_loop_by_regime"]
    for reg in ("matched", "narrow_M", "broad_M", "stoch_release"):
        assert reg in bc and bc[reg]["n_seeds"] >= 5
        assert bc[reg]["mean_abs_s_diff_summary"]["mean"] is not None
        assert bc[reg]["final_abs_rate_E_diff_hz_summary"]["mean"] is not None
        assert bc[reg].get("f_theta_unchanged_all") is True
        for m in bc[reg]["manifests"]:
            assert _contains_forbidden(m) is None
            validate_manifest(m)
    assert isinstance(s["B_horizon_drift_matched"], list) and len(s["B_horizon_drift_matched"]) >= 3

    cf = s["C_vs_A_functional_life"]
    assert cf["n_seeds"] >= 5
    assert cf.get("C_f_theta_unchanged_all") is True
    assert isinstance(cf["C_adopted_over_A"], bool)
    expected_c = bool(
        cf["n_seeds"] >= 5
        and cf["C_minus_A_perm_p_one_sided"] < 0.05
        and cf["C_minus_A_gain_summary_hz"]["mean"] > 0
        and cf["C_minus_A_ind_summary_hz"]["mean"] > 0
        and all(r["C"]["mean_e_rate_hz"] < 45.0 for r in cf["per_seed"])
    )
    assert cf["C_adopted_over_A"] == expected_c

    tps = s["runtime_throughput_cpu_threads4_N1000"]
    tp_map = s["throughput_ticks_per_sec"]
    labels = {t["label"] for t in tps}
    assert {"A_mechanistic", "B_distilled_frozen_f_theta"}.issubset(labels)
    assert all(tp > 0 for tp in tp_map.values())
    assert s["B_faster_than_A_runtime"] == bool(tp_map.get("B_distilled_frozen_f_theta", 0.0) > 1.2 * tp_map.get("A_mechanistic", 1e30))

    cal = s.get("differentiability_calibration")
    assert cal is not None, "D36 item 5 calibration comparison must be run before final R3 eval summary"
    assert "CEM_on_A_scalars" in cal and "gradient_on_B_surrogate" in cal
    for side in ("CEM_on_A_scalars", "gradient_on_B_surrogate"):
        assert cal[side]["best_target_loss"] is not None and cal[side]["mean_holdout_loss"] is not None
    b_benefit = bool((s["B_faster_than_A_runtime"] and s["B_drift_bounded_lt_2hz_final_matched"]) or (s["B_calibration_efficiency_benefit"] and s["B_drift_bounded_lt_2hz_final_matched"]))
    assert s["B_adopted_over_A_default"] == b_benefit
    assert isinstance(s["adoption_rationale"], str) and len(s["adoption_rationale"]) > 50

    assert (ROOT / "docs/data/mc_r3_throughput.json").exists()
    assert (ROOT / "docs/data/mc_r3_calibration.json").exists()
    exp = (ROOT / "docs/EXPERIMENTS.md").read_text(encoding="utf-8")
    b0 = exp.split("<!-- MC_R3_BEGIN -->")[1].split("<!-- MC_R3_END -->")[0]
    bl = b0.splitlines()
    header_lines = [bl[i] for i in range(len(bl) - 1) if bl[i].startswith("|") and bl[i + 1].startswith("|") and set(bl[i + 1].replace("|", "").strip()) <= set("-: ")]
    assert header_lines and all("Claim scope" in h for h in header_lines), "every R3 table header must contain Claim scope"
