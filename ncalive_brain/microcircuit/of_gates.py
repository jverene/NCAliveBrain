"""Pure mechanical gates for OF track engineering DoD and (when reached) pre-registered fresh science.

Thresholds match docs/OUTCOME_FEEDBACK_TRACK.md §6 and are never modified after a failed run to force a pass.
EG-3 and EG-4 are computed by unchanged eng_func.compute_eg3_gate / compute_eg4_gate.
"""

from __future__ import annotations

from typing import Any

from ncalive_brain.microcircuit.eng_func import compute_eg3_gate, compute_eg4_gate

OF_DOD_REQUIRED_GATES = ("EG3", "EG4", "CL_LONG", "EG5", "audit", "counterfactual")

OF_LONG_STABILITY_BOUNDS = {
    "mean_e_rate_hz": (1.0, 60.0),
    "e_rate_last_over_first": (0.4, 2.5),
    "s_ampa_end_mean": (0.4, 4.0),
}


def _in_bounds(val: float, b: tuple[float, float]) -> bool:
    return bool(b[0] <= float(val) <= b[1])


def row_stability_ok(m: dict[str, Any]) -> bool:
    return bool(
        _in_bounds(m["mean_e_rate_hz"], OF_LONG_STABILITY_BOUNDS["mean_e_rate_hz"])
        and _in_bounds(m["e_rate_last_over_first"], OF_LONG_STABILITY_BOUNDS["e_rate_last_over_first"])
        and _in_bounds(m["s_ampa_end_mean"], OF_LONG_STABILITY_BOUNDS["s_ampa_end_mean"])
        and m.get("nonfinite_ok", False)
    )


def compute_cl_long_pass(per_seed_rows: list[dict[str, Any]], expected_n_seeds: int = 8) -> tuple[bool, dict[str, bool], dict[str, Any]]:
    n = int(expected_n_seeds)
    n_e_stab = sum(1 for r in per_seed_rows if row_stability_ok(r["e_metrics"]))
    n_a_stab = sum(1 for r in per_seed_rows if row_stability_ok(r["a_metrics"]))
    n_e_ft = sum(1 for r in per_seed_rows if r["e_metrics"].get("f_theta_unchanged") and r["a_metrics"].get("f_theta_unchanged", True))
    n_len = sum(1 for r in per_seed_rows if int(r["e_metrics"].get("n_ticks", -1)) == 20000 and int(r["a_metrics"].get("n_ticks", -1)) == 20000)
    checks = {
        "n_seeds_equals_expected": len(per_seed_rows) == n and int(expected_n_seeds) == 8,
        "n_ticks_20000ms_all": n_len == n,
        "e_stability_bounds_all_seeds": n_e_stab == n,
        "e_nonfinite_all_seeds": all(r["e_metrics"].get("nonfinite_ok", False) for r in per_seed_rows) and len(per_seed_rows) == n,
        "e_f_theta_unchanged_all_seeds": n_e_ft == n,
        "paired_A_self_stable_all": n_a_stab == n,
    }
    metrics = {
        "n_e_stability_ok": n_e_stab,
        "n_A_stability_ok": n_a_stab,
        "mean_e_rate_hz_E_mean": float(sum(r["e_metrics"]["mean_e_rate_hz"] for r in per_seed_rows) / max(1, len(per_seed_rows))) if per_seed_rows else 0.0,
        "s_ampa_end_E_mean": float(sum(r["e_metrics"]["s_ampa_end_mean"] for r in per_seed_rows) / max(1, len(per_seed_rows))) if per_seed_rows else 0.0,
        "bounds": {k: list(v) for k, v in OF_LONG_STABILITY_BOUNDS.items()},
    }
    return bool(all(checks.values())), checks, metrics


def compute_of_dod(gates: dict[str, bool]) -> tuple[bool, str, dict[str, bool]]:
    if set(gates.keys()) != set(OF_DOD_REQUIRED_GATES):
        raise ValueError(f"OF DoD requires exact gate keys {OF_DOD_REQUIRED_GATES}, got {sorted(gates.keys())}")
    clean = {k: bool(gates[k]) for k in OF_DOD_REQUIRED_GATES}
    ok = all(clean.values())
    conc = "engineering_of_dod_passed_on_dev_seeds_not_a_scientific_emergence_result" if ok else "engineering_not_ready_or_in_progress"
    return bool(ok), conc, clean
