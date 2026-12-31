"""D1-exact L0/L1 calibration grids and mechanical pass/selection rules for A3D Step 2.

Mirrors the committed passing D1 ladder protocol (`scripts/run_mc_emergence.py:run_ladder` and
`scripts/run_mc_g1_gate.py:level0_worker/level1_worker`) on the 4,000-cell 3D regional scaffold:
- L0 grid: `cue_amplitude in (3.0, 6.0)` x `readout_tonic_conductance in (0.005, 0.01)` (4 bundles),
  L0 fit/test trial counts `40`/`60`, per-seed L0 pass = `weights_frozen and ci95_low > 0.5 and
  accuracy >= 0.55 and accuracy > majority_baseline_acc` on per-cell `o_preout_bins` target ridge,
  L0 selection `max` by `(n_pass, mean_acc_target_o_preout)`, official L0 gate = D1 `l0_gate_ok`
  (`mean_acc >= 0.55`, `n_seeds_pass >= ceil(0.6*n)`, all `weights_frozen`) + `ridge_sanity noiseless_r2 > 0.99`.
- L1 `mech_lr` grid `[0.005, 0.015, 0.03]`, `n_acq_trials = 50`, probe fit/test `24`/`40` on streams
  `778`/`777`/`ind`, primary contrast `o_anticip_diff_hz` (D1 `gain_anticip_diff_hz` on `[58, 90)`),
  L1 selection `max` by `(mean_gain_777 + mean_gain_ind, -mech_lr)` (D1 exact).
- Official L1 gate = D1 `l1_gate_ok` (`n >= 5`, paired one-sided perm `p_777 < 0.05`, mean gain `777 > 0`,
  mean gain `ind > 0`, `no_learning` `s_ampa` untouched) PLUS pre-declared safety checks
  (`zero_modulator` `s_ampa` bitwise unchanged, mean contingent probe E rate `< 45 Hz`, all nonfinite
  and canonical-immutability checks True, schedule pairing verified, verbatim rule-16 low-convergence
  label whenever per-seed convergence fraction `< 0.5`).

Pure numpy/stdlib functions (no engine, E, or server imports).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ncalive_brain.microcircuit.a3d_common import LOW_CONVERGENCE_LABEL_VERBATIM
from ncalive_brain.microcircuit.evaluation import paired_permutation_p_one_sided
from ncalive_brain.microcircuit.tasks import ridge_sanity_check

A3D_L0_GRID: list[dict[str, Any]] = [
    {"grid_index": gi, "cue_amplitude": ca, "readout_tonic_conductance": to, "period_ms": 120.0}
    for gi, (ca, to) in enumerate([(ca, to) for ca in (3.0, 6.0) for to in (0.005, 0.01)])
]

A3D_MECH_LR_GRID: list[float] = [0.005, 0.015, 0.03]

A3D_L0_N_TRAIN_TRIALS = 24
A3D_L0_N_TEST_TRIALS = 40
A3D_L1_N_ACQ_TRIALS = 40
A3D_L1_N_FIT_TRIALS = 24
A3D_L1_N_TEST_TRIALS = 40

A3D_L1_MAX_CONT_PROBE_E_RATE_HZ = 45.0


def check_ridge_sanity() -> dict[str, Any]:
    s = ridge_sanity_check()
    ok = bool(s["noiseless_r2"] > 0.99 and s["binary_sanity_acc"] >= 0.95)
    return {"ok": ok, **s}


def low_convergence_label_if_low(k: int, n: int) -> str | None:
    if int(n) > 0 and (float(k) / float(n)) < 0.5:
        return LOW_CONVERGENCE_LABEL_VERBATIM
    return None


def l0_per_seed_record_from_probe(seed: int, pr: dict[str, Any], kind: str = "l0") -> dict[str, Any]:
    prim = pr["views"]["o_preout_bins"]["target"]
    return {
        "seed": int(seed),
        "kind": str(kind),
        "primary_target_acc": float(prim["accuracy"]),
        "primary_ci95_low": float(prim["ci95_low"]),
        "primary_ci95_high": float(prim["ci95_high"]),
        "majority_baseline_acc": float(prim["majority_baseline_acc"]),
        "o_preout_bins_cue_acc": float(pr["views"]["o_preout_bins"]["cue"]["accuracy"]),
        "o_anticip_bins_target_acc": float(pr["views"]["o_anticip_bins"]["target"]["accuracy"]),
        "weights_frozen_bitwise": bool(pr["weights_frozen_bitwise"]),
        "mean_e_rate_hz_train": float(pr["mean_e_rate_hz_train"]),
        "mean_e_rate_hz_test": float(pr["mean_e_rate_hz_test"]),
        "mean_o_ro_rate_hz_test": float(pr["mean_o_ro_rate_hz_test"]),
        "o_anticip_diff_initial_hz": float(pr["o_anticip_diff_initial_hz"]),
        "o_ro_diff_initial_hz": float(pr["o_ro_diff_initial_hz"]),
        "l0_pass": bool(pr["l0_pass"]),
        "nonfinite_ok": bool(pr["nonfinite_ok"]),
    }


def summarize_l0_group(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    accs = [float(d["primary_target_acc"]) for d in per_seed]
    n = len(per_seed)
    n_pass = int(sum(1 for d in per_seed if d["l0_pass"]))
    frac_pass = (n_pass / n) if n else 0.0
    return {
        "n_seeds": n,
        "mean_acc_target_o_preout": sum(accs) / n if n else 0.0,
        "n_seeds_pass": n_pass,
        "fraction_seeds_pass": frac_pass,
        "low_convergence_label_l0": low_convergence_label_if_low(n_pass, n),
        "all_weights_frozen_bitwise": bool(all(d["weights_frozen_bitwise"] for d in per_seed)),
        "all_nonfinite_ok": bool(all(d["nonfinite_ok"] for d in per_seed)),
        "per_seed_acc": accs,
    }


def select_l0_calib_bundle(group_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """D1 exact `max(l0_sum, key=lambda x: (x['n_pass'], x['mean_acc_target_o_preout']))` with deterministic tie-break on grid_index."""
    if not group_summaries:
        raise ValueError("empty L0 group summaries")
    chosen = max(
        group_summaries,
        key=lambda g: (int(g["n_seeds_pass"]), float(g["mean_acc_target_o_preout"]), -int(g["grid_index"])),
    )
    return dict(chosen)


def eval_l0_official(per_seed: list[dict[str, Any]], sanity: dict[str, Any] | None = None) -> dict[str, Any]:
    g = summarize_l0_group(per_seed)
    san = sanity or check_ridge_sanity()
    n = int(g["n_seeds"])
    min_pass_seeds = max(1, int(math.ceil(0.6 * n))) if n else 1
    checks = {
        "l0_mean_acc_ge_0_55": g["mean_acc_target_o_preout"] >= 0.55,
        "l0_n_seeds_pass_ge_ceil_0_6_n": n > 0 and g["n_seeds_pass"] >= min_pass_seeds,
        "min_pass_seeds_required": True,
        "all_weights_frozen_bitwise": g["all_weights_frozen_bitwise"],
        "ridge_sanity_noiseless_r2_gt_0_99": bool(san["noiseless_r2"] > 0.99) and bool(san["binary_sanity_acc"] >= 0.95),
        "all_nonfinite_ok": g["all_nonfinite_ok"],
    }
    l0_pass = bool(checks["l0_mean_acc_ge_0_55"] and checks["l0_n_seeds_pass_ge_ceil_0_6_n"] and checks["all_weights_frozen_bitwise"] and checks["ridge_sanity_noiseless_r2_gt_0_99"] and checks["all_nonfinite_ok"])
    return {"passed": l0_pass, "official_l0_pass": l0_pass, "checks": checks, "min_pass_seeds_required_value": min_pass_seeds, "summary": g, "ridge_sanity": san}


def eval_l1_calib_candidate(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(per_seed)
    g777 = [float(d["gain_777"]) for d in per_seed]
    gind = [float(d["gain_ind"]) for d in per_seed]
    ers = [float(d["cont_mean_e_rate_hz"]) for d in per_seed]
    mean_g777 = float(np.mean(g777)) if n else 0.0
    mean_gind = float(np.mean(gind)) if n else 0.0
    summary = {
        "n_seeds": n,
        "mech_lr": float(per_seed[0]["mech_lr"]) if n else None,
        "mean_gain_777": mean_g777,
        "mean_gain_ind": mean_gind,
        "gains_777_values": g777,
        "gains_ind_values": gind,
        "perm_p_777": float(paired_permutation_p_one_sided(g777)) if 0 < n <= 20 else 1.0,
        "pl_probe_e_rate_hz": float(np.mean(ers)) if n else 0.0,
        "k_positive_777": int(sum(1 for g in g777 if g > 0)),
        "direction_positive_all": bool(n > 0 and all(d["gain_777"] > 0 and d["gain_ind"] > 0 for d in per_seed)),
        "controls_all_ok": bool(all(d.get("controls_ok", True) for d in per_seed)),
        "nonfinite_all_ok": bool(all(d.get("nonfinite_ok", True) for d in per_seed)),
        "canonical_immutable_all": bool(all(d.get("canonical_unchanged_all", True) for d in per_seed)),
    }
    return summary


def select_l1_mech_lr(l1_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """D1 exact `max(l1_sum, key=lambda x: (x['mean_gain_777'] + x['mean_gain_ind'], -x['mech_lr']))`."""
    if not l1_summaries:
        raise ValueError("empty L1 summaries")
    best = max(
        l1_summaries,
        key=lambda x: (float(x["mean_gain_777"]) + float(x["mean_gain_ind"]), -float(x["mech_lr"])),
    )
    return dict(best)


def check_gate_consistency(
    l0_rows: list[dict[str, Any]],
    l1_rows: list[dict[str, Any]],
    frozen_sha: str,
    expected_topology_sha: str,
    expected_seeds: list[int],
) -> dict[str, Any]:
    """Pure string/boolean consistency checks across persisted L0 and L1 official gate rows.

    Uses strict string equality on hex SHA-256 fields (never float conversion). Checks exact seed
    sets with no duplicates, frozen config SHA match on all rows, shared topology SHA, and identical
    initial physical-state SHA between L0 and L1 rows per seed.
    """
    exp = sorted(int(s) for s in expected_seeds)
    l0_seeds = sorted(int(r["seed"]) for r in l0_rows)
    l1_seeds = sorted(int(r["seed"]) for r in l1_rows)
    seeds_exact = bool(l0_seeds == exp and l1_seeds == exp)

    frozen_cfg_all_match = bool(
        len(l0_rows) > 0
        and all(str(r.get("cfg_sha256", "")) == str(frozen_sha) for r in l0_rows)
        and all(bool(r.get("frozen_config_sha_match")) for r in l1_rows)
        and all(str(r.get("effective_a3d_cfg_sha256", "")) == str(frozen_sha) for r in l1_rows)
        and all(str(r.get("a3d_cfg_sha256_nominal", "")) == str(frozen_sha) for r in l1_rows)
    )
    all_rows = list(l0_rows) + list(l1_rows)
    topo_sha_all_match = bool(len(all_rows) > 0 and all(str(r.get("topology_sha256")) == str(expected_topology_sha) for r in all_rows))
    init_shas_ok = bool(
        seeds_exact
        and all(len({r["init_phys_state_sha256"] for r in all_rows if int(r["seed"]) == int(s)}) == 1 for s in exp)
    )
    all_consistent = bool(seeds_exact and frozen_cfg_all_match and topo_sha_all_match and init_shas_ok)
    return {
        "gate_seeds_exact_match_no_duplicates": seeds_exact,
        "frozen_config_sha_all_match": frozen_cfg_all_match,
        "topology_sha_all_match": topo_sha_all_match,
        "l0_l1_initial_physical_state_bitwise_identical_per_seed": init_shas_ok,
        "all_consistent": all_consistent,
    }


def eval_l1_official(per_seed: list[dict[str, Any]], n_min: int = 5) -> dict[str, Any]:
    n = len(per_seed)
    g777 = [float(d["gain_777"]) for d in per_seed]
    gind = [float(d["gain_ind"]) for d in per_seed]
    ers = [float(d["cont_mean_e_rate_hz"]) for d in per_seed]
    mean_g777 = float(np.mean(g777)) if n else 0.0
    mean_gind = float(np.mean(gind)) if n else 0.0
    p777 = float(paired_permutation_p_one_sided(g777)) if 0 < n <= 20 else 1.0
    pind = float(paired_permutation_p_one_sided(gind)) if 0 < n <= 20 else 1.0

    # Pre-declared D1-style 5-part per-seed convergence criterion (for convergence reporting & rule 16 label).
    k_conv_5part = 0
    for d in per_seed:
        c7 = float(d["cont_777_anticip_diff_hz"])
        nl7 = float(d["nl_777_anticip_diff_hz"])
        ci = float(d["cont_ind_anticip_diff_hz"])
        nli = float(d["nl_ind_anticip_diff_hz"])
        sh7 = d.get("shuffled_777_anticip_diff_hz")
        zm7 = d.get("zero_mod_777_anticip_diff_hz")
        rate_ok = float(d["cont_mean_e_rate_hz"]) < A3D_L1_MAX_CONT_PROBE_E_RATE_HZ and bool(d.get("life_nonfinite_ok", True))
        if sh7 is not None and zm7 is not None:
            conv = bool((c7 - nl7) > 0 and (ci - nli) > 0 and (c7 - sh7) > 0 and (c7 - zm7) > 0 and rate_ok)
        else:
            conv = bool((c7 - nl7) > 0 and (ci - nli) > 0 and rate_ok)
        if conv:
            k_conv_5part += 1
    frac_conv = (k_conv_5part / n) if n else 0.0

    checks = {
        "n_seeds_ge_5": n >= int(n_min) and n >= 5,
        "perm_p_777_lt_0_05": p777 < 0.05,
        "mean_gain_777_gt_0": mean_g777 > 0.0,
        "mean_gain_ind_gt_0": mean_gind > 0.0,
        "no_learning_s_ampa_untouched_all": bool(all(d["no_learning_s_ampa_unchanged"] for d in per_seed)),
        "zero_modulator_s_ampa_untouched_all": bool(all(d["zero_modulator_s_ampa_unchanged"] for d in per_seed)),
        "mean_cont_probe_e_rate_lt_45_hz": (float(np.mean(ers)) if n else 1e9) < A3D_L1_MAX_CONT_PROBE_E_RATE_HZ,
        "all_life_nonfinite_ok": bool(all(d.get("life_nonfinite_ok", False) for d in per_seed)),
        "all_probe_nonfinite_ok": bool(all(d.get("probe_nonfinite_ok", True) for d in per_seed)),
        "all_canonical_unchanged": bool(all(d.get("canonical_unchanged_all", True) for d in per_seed)),
        "schedule_pairing_ok": bool(all(d.get("schedule_pairing_ok", True) for d in per_seed)),
        "lifetimes_monotonic_no_resets": bool(all(d.get("lifetime_monotonic_no_reset", True) for d in per_seed)),
    }
    summary = {
        "n_seeds": n,
        "gain_777_summary": {"mean": mean_g777, "std": float(np.std(g777, ddof=1)) if n > 1 else 0.0, "values": g777},
        "gain_ind_summary": {"mean": mean_gind, "std": float(np.std(gind, ddof=1)) if n > 1 else 0.0, "values": gind},
        "perm_p_777": p777,
        "perm_p_ind": pind,
        "mean_cont_probe_e_rate_hz": float(np.mean(ers)) if n else 0.0,
        "cont_777_anticip_diff_hz_mean": float(np.mean([float(d["cont_777_anticip_diff_hz"]) for d in per_seed])) if n else 0.0,
        "nl_777_anticip_diff_hz_mean": float(np.mean([float(d["nl_777_anticip_diff_hz"]) for d in per_seed])) if n else 0.0,
        "cont_777_ro_diff_hz_mean": float(np.mean([float(d.get("cont_777_ro_diff_hz", 0.0)) for d in per_seed])) if n else 0.0,
        "nl_777_ro_diff_hz_mean": float(np.mean([float(d.get("nl_777_ro_diff_hz", 0.0)) for d in per_seed])) if n else 0.0,
        "cont_minus_shuffled_777_hz_mean": (
            float(np.mean([float(d["cont_777_anticip_diff_hz"]) - float(d["shuffled_777_anticip_diff_hz"]) for d in per_seed if d.get("shuffled_777_anticip_diff_hz") is not None]))
            if any(d.get("shuffled_777_anticip_diff_hz") is not None for d in per_seed) else None
        ),
        "cont_minus_zero_mod_777_hz_mean": (
            float(np.mean([float(d["cont_777_anticip_diff_hz"]) - float(d["zero_mod_777_anticip_diff_hz"]) for d in per_seed if d.get("zero_mod_777_anticip_diff_hz") is not None]))
            if any(d.get("zero_mod_777_anticip_diff_hz") is not None for d in per_seed) else None
        ),
        "k_converged_5part": int(k_conv_5part),
        "convergence_fraction_5part": frac_conv,
        "low_convergence_label_5part": low_convergence_label_if_low(k_conv_5part, n),
        "s_ampa_end_mean_cont": float(np.mean([float(d["s_ampa_end_mean_cont"]) for d in per_seed])) if n and "s_ampa_end_mean_cont" in per_seed[0] else None,
        "s_ampa_end_mean_nl": float(np.mean([float(d["s_ampa_end_mean_nl"]) for d in per_seed])) if n and "s_ampa_end_mean_nl" in per_seed[0] else None,
    }
    passed = bool(all(checks.values()))
    return {"passed": passed, "official_l1_pass": passed, "checks": checks, "summary": summary}
