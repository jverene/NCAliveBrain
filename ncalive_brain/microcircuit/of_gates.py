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


PILOT_NON_PERM_EG4_KEYS_EXCLUDED = ("cont_minus_shuf_777_perm_p_lt_0p05", "cont_minus_zm_777_perm_p_lt_0p05")


def compute_of_pilot_advance(
    func_summary: dict[str, Any],
    train_summaries: list[dict[str, Any]],
    eg4_checks: dict[str, bool],
    precond_pass: bool,
) -> tuple[bool, dict[str, bool]]:
    """Pre-declared 4-seed pilot triage rule (OF-A2) — NEVER used for official acceptance or fresh science.

    Exact sign-flip permutation p < 0.05 is mathematically impossible at n=4 (minimum p = 0.0625 for all 4
    positive, or p = 0.125 for 3 positive + 1 zero tie). Pilot triage therefore requires:
    - precondition pass;
    - >= 75% of pilot seeds meta-converged (`>= ceil(0.75*n_pilot)`);
    - above-chance direction: cont-nl mean > 0 on 777 and ind and cont-nl 777 perm p <= 0.125;
    - all non-777-perm EG4 checks pass (from unchanged compute_eg4_gate) AND cont-shuf / cont-zm 777 perm p <= 0.125.
    Official dev acceptance on 3300-3307 and fresh science on 3700-3707 use UNCHANGED full EG3/EG4 gates.
    """
    n_p = len(train_summaries)
    min_meta_conv = int(-(-3 * n_p // 4))
    pl777 = func_summary["paired_vs_no_learning"]["777"]["contingent"]
    plind = func_summary["paired_vs_no_learning"]["ind"]["contingent"]
    cs777 = func_summary["contingent_contrasts"]["777"]["contingent_minus_shuffled_M_env"]
    cz777 = func_summary["contingent_contrasts"]["777"]["contingent_minus_zero_modulator"]
    non_perm_eg4_ok = all(
        bool(v) for k, v in eg4_checks.items() if k not in PILOT_NON_PERM_EG4_KEYS_EXCLUDED
    )
    checks = {
        "precond_pass": bool(precond_pass),
        "meta_converged_stop_ge_75pct": int(sum(1 for t in train_summaries if t["converged_stop"])) >= min_meta_conv,
        "cont_nl_777_and_ind_mean_pos": bool(pl777["diff_summary"]["mean"] > 0.0 and plind["diff_summary"]["mean"] > 0.0),
        "cont_nl_777_perm_p_le_0p125": bool(pl777["permutation_p_one_sided"] <= 0.125 + 1e-12),
        "eg4_all_non_perm_777_checks_pass": non_perm_eg4_ok,
        "cont_shuf_777_perm_p_le_0p125": bool(cs777["permutation_p_one_sided"] <= 0.125 + 1e-12),
        "cont_zm_777_perm_p_le_0p125": bool(cz777["permutation_p_one_sided"] <= 0.125 + 1e-12),
    }
    return bool(all(checks.values())), checks


def load_passing_pilot_hp(pilot_doc: dict[str, Any]) -> dict[str, Any]:
    """Return exact pilot `hp_common` ONLY if pre-declared pilot_advance_pass is True (hard gate for official)."""
    import copy
    if pilot_doc.get("pilot_advance_pass") is not True:
        raise ValueError("refusing official dev acceptance reservation: pilot_advance_pass is not True")
    if pilot_doc.get("is_scientific_result") is not False or pilot_doc.get("consumes_experimental_search_budget") is not False:
        raise ValueError("official dev acceptance requires an engineering pilot document with zero scientific budget")
    hp = pilot_doc.get("hp_common")
    if not isinstance(hp, dict) or not hp:
        raise ValueError("pilot document missing hp_common")
    return copy.deepcopy(hp)
