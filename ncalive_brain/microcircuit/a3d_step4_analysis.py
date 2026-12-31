"""Pure Step 4 curriculum metrics, sequence decision rule, gates, and summary assembly.

Pure functions over worker row dicts and injected metadata; no Pool creation, no git or
filesystem mutation, no E/meta imports, no FastAPI/server imports. Advance gate combines
mechanical criteria with four modest pre-declared behavioral/stability criteria and never
requires zero forgetting, positive transfer, or `wps > wo`.
"""

from __future__ import annotations

import copy
import math
import statistics
from typing import Any

import numpy as np

from ncalive_brain.microcircuit.a3d_common import CANONICAL_ABC_LABEL
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config
from ncalive_brain.microcircuit.a3d_curriculum import (
    STEP4_ARM_LABELS,
    STEP4_CONFIG_SHA256,
    curriculum_spec_sha256,
    curriculum_total_ticks,
    expected_episodic_resets,
    stage_cycle_index,
    stage_experience_k,
    stage_name,
)
from ncalive_brain.microcircuit.a3d_seeds import A3D_CALIB_SEEDS, A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_step3_analysis import (
    expected_rewire_ticks,
    exact_signflip_perm_p,
    mean_sd_summary,
)
from ncalive_brain.microcircuit.a3d_structural import BIRTH_CAUSES, PRUNE_CAUSES
from ncalive_brain.microcircuit.provenance import (
    _contains_forbidden,
    build_base_manifest,
    claim_scope_label,
    validate_manifest,
)

STEP4_ADAPT_THRESHOLD_HZ = 3.0
STEP4_EXPERIENCE_COUNT = 6
STEP4_SEQUENCE_L0_MIN_MEAN_ACC = 0.55
STEP4_SEQUENCE_L1_MIN_POS_SEEDS_FRAC = 2.0 / 3.0
CLAIM_SCOPE_UNMATCHED = claim_scope_label("unmatched_prediction").replace(" | ", " / ")

STREAM_PROBE_NUMERIC_KEYS = (
    "o_anticip_diff_hz",
    "o_ro_diff_hz",
    "o_postcue_diff_hz",
    "mean_e_rate_hz",
    "mean_o_ro_rate_hz",
    "mean_o_anticip_rate_hz",
)


def k_stage_indices(k_exp: int, n_stages: int, n_experiences: int = STEP4_EXPERIENCE_COUNT) -> list[int]:
    return [s for s in range(int(n_stages)) if (int(s) % int(n_experiences)) + 1 == int(k_exp)]


def assoc3rd_probe_stage_indices(spec_params: dict[str, Any]) -> list[int]:
    n_stages = int(spec_params["n_stages"])
    if n_stages < 5:
        raise ValueError("assoc3rd_probe_stage_indices requires n_stages >= 5")
    fracs = (0.0, 4.0 / 11.0, 5.0 / 11.0, 6.0 / 11.0, 1.0)
    out = sorted({int(round(f * (n_stages - 1))) for f in fracs})
    if len(out) != 5:
        raise ValueError(f"assoc3rd slot formula produced non-5 distinct indices for n_stages={n_stages}: {out}")
    return out


def altA_probe_stage_indices(spec_params: dict[str, Any]) -> list[int]:
    n_stages = int(spec_params["n_stages"])
    n_exp = int(spec_params.get("n_experiences", 6))
    return sorted(set(k_stage_indices(4, n_stages, n_exp) + k_stage_indices(5, n_stages, n_exp)))


def revA_probe_stage_indices(spec_params: dict[str, Any]) -> list[int]:
    n_stages = int(spec_params["n_stages"])
    n_exp = int(spec_params.get("n_experiences", 6))
    return k_stage_indices(2, n_stages, n_exp)


def expected_stream_probes_count(spec_params: dict[str, Any]) -> int:
    n_stages = int(spec_params["n_stages"])
    return int(
        2 * n_stages
        + len(altA_probe_stage_indices(spec_params))
        + len(assoc3rd_probe_stage_indices(spec_params))
    )


def rev_calib_stage_indices(spec_params: dict[str, Any]) -> list[int]:
    out: set[int] = set()
    for s_i in revA_probe_stage_indices(spec_params):
        if int(s_i) < 1:
            raise ValueError("reversal stage indices must be >= 1 for pre-reversal baseline stage")
        out.add(int(s_i) - 1)
        out.add(int(s_i))
    return sorted(out)


def window_class_diff(rates: list[float], ys: list[int]) -> tuple[float, int, int]:
    y1 = [float(r) for r, y in zip(rates, ys) if int(y) == 1]
    y0 = [float(r) for r, y in zip(rates, ys) if int(y) == 0]
    n1, n0 = len(y1), len(y0)
    if n1 == 0 or n0 == 0:
        return 0.0, n1, n0
    return float(np.mean(y1) - np.mean(y0)), n1, n0


def sliding_window_diffs(rates: list[float], ys: list[int], W: int) -> list[float | None]:
    n = len(rates)
    W_i = int(W)
    out: list[float | None] = []
    for j in range(max(0, n - W_i + 1)):
        seg_r = rates[j : j + W_i]
        seg_y = ys[j : j + W_i]
        d, n1, n0 = window_class_diff(seg_r, seg_y)
        out.append(float(d) if (n1 > 0 and n0 > 0) else None)
    return out


def trials_to_adapt_from_rates(rates: list[float], ys: list[int], W: int, threshold_hz: float) -> dict[str, Any]:
    n = len(rates)
    W_i = int(W)
    diffs = sliding_window_diffs(rates, ys, W_i)
    max_j = n - W_i - 1
    for j in range(max(0, max_j + 1)):
        d0 = diffs[j] if j < len(diffs) else None
        d1 = diffs[j + 1] if (j + 1) < len(diffs) else None
        if d0 is not None and d1 is not None and float(d0) >= float(threshold_hz) and float(d1) >= float(threshold_hz):
            return {"trials_to_adapt": int(j), "censored": False}
    return {"trials_to_adapt": int(n), "censored": True}


def decide_sequence_variant(l0_records: list[dict[str, Any]], l1_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pre-declared A3 sequence keep/fallback rule evaluated only on A3D_CALIB_SEEDS rows."""
    n = min(len(l0_records), len(l1_records))
    if n == 0:
        return {
            "sequence_variant_used": False,
            "variant": "fallback_routing",
            "l0_mean_acc": 0.0,
            "l1_mean_gain_ro_777": 0.0,
            "n_l1_seeds_gain_positive": 0,
            "n_calib_seeds": 0,
            "rule": "keep iff l0_mean_acc >= 0.55 and l1_mean_gain_ro_777 > 0 and n_l1_pos >= ceil(2/3*n)",
        }
    l0_accs = [float(r["primary_target_acc"]) for r in l0_records[:n]]
    gains = [float(r["gain_ro_diff_777"]) for r in l1_records[:n]]
    l0_mean = float(np.mean(l0_accs))
    l1_mean_gain = float(np.mean(gains))
    n_pos = int(sum(1 for g in gains if g > 0.0))
    n_pos_req = int(math.ceil(STEP4_SEQUENCE_L1_MIN_POS_SEEDS_FRAC * n))
    keep = bool(l0_mean >= STEP4_SEQUENCE_L0_MIN_MEAN_ACC and l1_mean_gain > 0.0 and n_pos >= n_pos_req)
    return {
        "sequence_variant_used": keep,
        "variant": "sequence" if keep else "fallback_routing",
        "l0_mean_acc": l0_mean,
        "l0_accs": l0_accs,
        "l1_mean_gain_ro_777": l1_mean_gain,
        "l1_gains_ro_777": gains,
        "n_l1_seeds_gain_positive": n_pos,
        "n_l1_pos_required": n_pos_req,
        "n_calib_seeds": int(n),
        "rule": "keep iff l0_mean_acc >= 0.55 and l1_mean_gain_ro_777 > 0 and n_l1_pos >= ceil(2/3*n)",
    }


def compute_stage_metrics_for_one_stage(
    s: int,
    spec_params: dict[str, Any],
    period_ticks: int,
    dt_ms: float,
    rates_ant: list[float],
    rates_ro: list[float],
    ys: list[int],
    active_all: list[int],
    active_ro: list[int],
    erows: list[int],
    plast: list[int],
    e_rate_hz: float,
    i_rate_hz: float,
    s_ampa_mean: float,
    E_end: int,
    n_born: int,
    n_pruned: int,
    syn_rev: int,
    total_wl_um: float,
    invariants_ok: bool,
) -> dict[str, Any]:
    stage_trials = int(spec_params["stage_trials"])
    t_lo = int(s * stage_trials)
    t_hi = t_lo + stage_trials
    first_n = min(10, max(2, stage_trials // 3))
    W = min(10, max(2, stage_trials // 3))
    last_lo = stage_trials - first_n

    ra = rates_ant[t_lo:t_hi]
    rr = rates_ro[t_lo:t_hi]
    yy = ys[t_lo:t_hi]
    a_all = active_all[t_lo:t_hi]
    a_ro = active_ro[t_lo:t_hi]
    er = erows[t_lo:t_hi]
    pl = plast[t_lo:t_hi]

    ant_f, ant_nf1, ant_nf0 = window_class_diff(ra[:first_n], yy[:first_n])
    ant_l, ant_nl1, ant_nl0 = window_class_diff(ra[last_lo:], yy[last_lo:])
    ro_f, _, _ = window_class_diff(rr[:first_n], yy[:first_n])
    ro_l, _, _ = window_class_diff(rr[last_lo:], yy[last_lo:])
    ant_all, _, _ = window_class_diff(ra, yy)
    ro_all, _, _ = window_class_diff(rr, yy)

    ad_ant = trials_to_adapt_from_rates(ra, yy, W, STEP4_ADAPT_THRESHOLD_HZ)
    ad_ro = trials_to_adapt_from_rates(rr, yy, W, STEP4_ADAPT_THRESHOLD_HZ)

    y1_mask = [int(y) == 1 for y in yy]
    er_y1 = [float(x) for x, m in zip(er, y1_mask) if m]
    er_y0 = [float(x) for x, m in zip(er, y1_mask) if not m]
    aro_y1 = [float(x) for x, m in zip(a_ro, y1_mask) if m]
    aro_y0 = [float(x) for x, m in zip(a_ro, y1_mask) if not m]

    start_tick = int(s * stage_trials * period_ticks)
    end_tick = int((s + 1) * stage_trials * period_ticks)
    ticks = int(end_tick - start_tick)
    _ = dt_ms

    return {
        "stage_index": int(s),
        "stage_name": stage_name(s, spec_params),
        "experience_k": int(stage_experience_k(s, spec_params)),
        "cycle_index": int(stage_cycle_index(s, spec_params)),
        "start_tick": start_tick,
        "end_tick": end_tick,
        "ticks": ticks,
        "stage_trials": int(stage_trials),
        "partial_stage": False,
        "first_window_trials": int(first_n),
        "last_window_trials": int(first_n),
        "criterion_window_W": int(W),
        "life_o_anticip_first10_diff_hz": float(ant_f),
        "life_o_anticip_last10_diff_hz": float(ant_l),
        "life_o_ro_first10_diff_hz": float(ro_f),
        "life_o_ro_last10_diff_hz": float(ro_l),
        "mean_o_anticip_all_stage_diff_hz": float(ant_all),
        "mean_o_ro_all_stage_diff_hz": float(ro_all),
        "first_slice_n_y1": int(ant_nf1),
        "first_slice_n_y0": int(ant_nf0),
        "last_slice_n_y1": int(ant_nl1),
        "last_slice_n_y0": int(ant_nl0),
        "slice_class_counts_positive": bool(ant_nf1 > 0 and ant_nf0 > 0 and ant_nl1 > 0 and ant_nl0 > 0),
        "adapt_o_anticip_trials_to_criterion": int(ad_ant["trials_to_adapt"]),
        "adapt_o_anticip_censored": bool(ad_ant["censored"]),
        "adapt_o_ro_trials_to_criterion": int(ad_ro["trials_to_adapt"]),
        "adapt_o_ro_censored": bool(ad_ro["censored"]),
        "mean_e_rate_hz_stage": float(e_rate_hz),
        "mean_i_rate_hz_stage": float(i_rate_hz),
        "s_ampa_mean_stage_end": float(s_ampa_mean),
        "E_stage_end": int(E_end),
        "n_born_stage": int(n_born),
        "n_pruned_stage": int(n_pruned),
        "born_per_1k_ticks": float(n_born * 1000.0 / max(1, ticks)),
        "pruned_per_1k_ticks": float(n_pruned * 1000.0 / max(1, ticks)),
        "synapses_revision_stage_end": int(syn_rev),
        "total_wiring_length_um_stage_end": float(total_wl_um),
        "active_cells_per_trial_mean": float(np.mean(a_all)) if a_all else 0.0,
        "ro_active_cells_per_trial_mean": float(np.mean(a_ro)) if a_ro else 0.0,
        "ro_active_y1_mean": float(np.mean(aro_y1)) if aro_y1 else 0.0,
        "ro_active_y0_mean": float(np.mean(aro_y0)) if aro_y0 else 0.0,
        "erows_materialized_per_trial_mean": float(np.mean(er)) if er else 0.0,
        "plast_rows_updated_per_trial_mean": float(np.mean(pl)) if pl else 0.0,
        "erows_y1_mean": float(np.mean(er_y1)) if er_y1 else 0.0,
        "erows_y0_mean": float(np.mean(er_y0)) if er_y0 else 0.0,
        "invariants_ok": bool(invariants_ok),
    }


def _mean_list(vals: list[float]) -> float:
    return float(np.mean(vals)) if vals else 0.0


def compute_step4_derived_metrics(
    stages: list[dict[str, Any]],
    stage_probes: list[dict[str, Any]],
    syn_created_total: int,
    syn_pruned_total: int,
    T_life: int,
    spec_params: dict[str, Any],
) -> dict[str, Any]:
    n_stages = int(spec_params["n_stages"])
    n_exp = int(spec_params.get("n_experiences", 6))
    stage_by_idx = {int(s["stage_index"]): s for s in stages}

    a_ro_by_s = {int(p["stage_index"]): float(p["o_ro_diff_hz"]) for p in stage_probes if p["mapping"] == "A_orig"}
    a_ant_by_s = {int(p["stage_index"]): float(p["o_anticip_diff_hz"]) for p in stage_probes if p["mapping"] == "A_orig"}
    b_ro_by_s = {int(p["stage_index"]): float(p["o_ro_diff_hz"]) for p in stage_probes if p["mapping"] == "B_map"}

    all_s = sorted(stage_by_idx.keys())
    s_first = all_s[0] if all_s else 0
    s_last = all_s[-1] if all_s else 0

    a_s0 = float(a_ro_by_s.get(s_first, 0.0))
    a_after_vals = [float(v) for s, v in a_ro_by_s.items() if s > s_first]
    a_min_after = min(a_after_vals) if a_after_vals else a_s0
    a_ant_s0 = float(a_ant_by_s.get(s_first, 0.0))
    a_ant_min_after = min([float(v) for s, v in a_ant_by_s.items() if s > s_first] or [a_ant_s0])

    k4 = k_stage_indices(4, n_stages, n_exp)
    k5 = k_stage_indices(5, n_stages, n_exp)
    k1 = k_stage_indices(1, n_stages, n_exp)
    k3 = k_stage_indices(3, n_stages, n_exp)
    k6 = k_stage_indices(6, n_stages, n_exp)

    a_pre_return_ro = _mean_list([float(a_ro_by_s[s]) for s in k4 if s in a_ro_by_s])
    a_return_stream_gains = [
        float(a_ro_by_s[s] - a_ro_by_s.get(s - 1, a_ro_by_s[s]))
        for s in k5
        if s in a_ro_by_s
    ]
    a_return_online_relearn = _mean_list(
        [
            float(stage_by_idx[s]["life_o_anticip_last10_diff_hz"]) - float(stage_by_idx[s]["life_o_anticip_first10_diff_hz"])
            for s in k5
            if s in stage_by_idx
        ]
    )

    b_intro_s = k3[0] if k3 else 0
    b_vals_after_intro = [float(v) for s, v in sorted(b_ro_by_s.items()) if s >= b_intro_s]
    b_peak = max(b_vals_after_intro) if b_vals_after_intro else 0.0
    b_post_min = min(b_vals_after_intro) if b_vals_after_intro else 0.0
    b_end = float(b_ro_by_s.get(s_last, b_post_min))

    cens_imputed = [float(s["adapt_o_anticip_trials_to_criterion"]) for s in stages]
    cens_flags = [float(1.0 if s["adapt_o_anticip_censored"] else 0.0) for s in stages]
    uncens_vals = [float(s["adapt_o_anticip_trials_to_criterion"]) for s in stages if not s["adapt_o_anticip_censored"]]

    ac_cells = [float(s["active_cells_per_trial_mean"]) for s in stages]
    ac_ro_cells = [float(s["ro_active_cells_per_trial_mean"]) for s in stages]
    erows = [float(s["erows_materialized_per_trial_mean"]) for s in stages]
    plast = [float(s["plast_rows_updated_per_trial_mean"]) for s in stages]
    born_1k = [float(s["born_per_1k_ticks"]) for s in stages]
    prun_1k = [float(s["pruned_per_1k_ticks"]) for s in stages]

    early_idx = [i for i, s in enumerate(stages) if int(s["cycle_index"]) == 0]
    late_idx = [i for i, s in enumerate(stages) if int(s["cycle_index"]) == 1]

    def mean_at(arr: list[float], idxs: list[int]) -> float:
        return _mean_list([arr[i] for i in idxs if 0 <= i < len(arr)])

    s0_st = stage_by_idx.get(s_first, stages[0] if stages else {})
    sl_st = stage_by_idx.get(s_last, stages[-1] if stages else {})
    er0_val = float(s0_st.get("erows_materialized_per_trial_mean", 0.0))
    er_last_val = float(sl_st.get("erows_materialized_per_trial_mean", 0.0))
    er_ratio = float(er_last_val / er0_val) if er0_val > 1e-9 else 0.0

    out = {
        "A_stage1_end_ro_diff": a_s0,
        "A_min_after_ro_diff": float(a_min_after),
        "A_forgetting_drop": float(a_s0 - a_min_after),
        "A_end_life_ro_diff": float(a_ro_by_s.get(s_last, 0.0)),
        "A_stage1_end_anticip_diff": a_ant_s0,
        "A_min_after_anticip_diff": float(a_ant_min_after),
        "A_forgetting_drop_anticip": float(a_ant_s0 - a_ant_min_after),
        "A_pre_return_ro_diff_mean_k4": a_pre_return_ro,
        "A_return_relearn_stream_gain_mean": _mean_list(a_return_stream_gains),
        "A_return_online_anticip_relearn_mean": a_return_online_relearn,
        "B_first_stage_end_ro_diff": float(b_ro_by_s.get(b_intro_s, 0.0)),
        "B_peak_ro_diff_after_intro": float(b_peak),
        "B_min_ro_diff_after_intro": float(b_post_min),
        "B_end_life_ro_diff": b_end,
        "B_forgetting_drop_peak_to_end": float(b_peak - b_end),
        "adapt_o_anticip_mean_censored_imputed_trials": _mean_list(cens_imputed),
        "adapt_o_anticip_overall_censoring_fraction": _mean_list(cens_flags),
        "adapt_o_anticip_uncensored_mean_trials_or_None": (float(np.mean(uncens_vals)) if uncens_vals else None),
        "adapt_o_anticip_n_uncensored_stages": len(uncens_vals),
        "adapt_o_anticip_trials_censored_imputed_by_stage": cens_imputed,
        "adapt_o_anticip_censored_by_stage": cens_flags,
        "criterion_attainment_fraction_overall": float(1.0 - _mean_list(cens_flags)),
        "ft_first10_A_initial_o_anticip": float(s0_st.get("life_o_anticip_first10_diff_hz", 0.0)),
        "ft_first10_B_exposure_o_anticip": float(stage_by_idx.get(k3[0], {}).get("life_o_anticip_first10_diff_hz", 0.0)) if k3 else 0.0,
        "ft_first10_altA_initial_o_anticip": float(stage_by_idx.get(k4[0], {}).get("life_o_anticip_first10_diff_hz", 0.0)) if k4 else 0.0,
        "ft_first10_A_cycle2_o_anticip": float(stage_by_idx.get(k1[1], {}).get("life_o_anticip_first10_diff_hz", 0.0)) if len(k1) > 1 else 0.0,
        "ft_first10_seq_or_route_initial_o_anticip": float(stage_by_idx.get(k6[0], {}).get("life_o_anticip_first10_diff_hz", 0.0)) if k6 else 0.0,
        "ft_B_exposure_minus_A_initial_first10": (
            (float(stage_by_idx[k3[0]]["life_o_anticip_first10_diff_hz"]) - float(s0_st.get("life_o_anticip_first10_diff_hz", 0.0)))
            if k3 and s_first in stage_by_idx else 0.0
        ),
        "ft_repeat_A_cycle2_minus_cycle1_first10": (
            (float(stage_by_idx[k1[1]]["life_o_anticip_first10_diff_hz"]) - float(stage_by_idx[k1[0]]["life_o_anticip_first10_diff_hz"]))
            if len(k1) > 1 and k1[1] in stage_by_idx and k1[0] in stage_by_idx else 0.0
        ),
        "mean_active_cells_per_trial": _mean_list(ac_cells),
        "mean_ro_active_cells_per_trial": _mean_list(ac_ro_cells),
        "active_cells_s0_mean": float(s0_st.get("active_cells_per_trial_mean", 0.0)),
        "active_cells_s_last_mean": float(sl_st.get("active_cells_per_trial_mean", 0.0)),
        "mean_erows_materialized_per_trial": _mean_list(erows),
        "mean_plast_rows_updated_per_trial": _mean_list(plast),
        "erows_s0_mean": float(s0_st.get("erows_materialized_per_trial_mean", 0.0)),
        "erows_s_last_mean": float(sl_st.get("erows_materialized_per_trial_mean", 0.0)),
        "erows_last_to_s0_ratio": er_ratio,
        "erows_y1_minus_y0_overall": float(
            _mean_list([float(s["erows_y1_mean"]) for s in stages]) - _mean_list([float(s["erows_y0_mean"]) for s in stages])
        ),
        "synapses_created_per_1k_ticks": float(syn_created_total * 1000.0 / max(1, int(T_life))),
        "synapses_pruned_per_1k_ticks": float(syn_pruned_total * 1000.0 / max(1, int(T_life))),
        "empty_class_slices_total": int(sum(0 if s.get("slice_class_counts_positive", True) else 1 for s in stages)),
        "born_per_1k_early_cycle_mean": mean_at(born_1k, early_idx),
        "born_per_1k_late_cycle_mean": mean_at(born_1k, late_idx),
        "pruned_per_1k_early_cycle_mean": mean_at(prun_1k, early_idx),
        "pruned_per_1k_late_cycle_mean": mean_at(prun_1k, late_idx),
    }
    return out


# Fields in `stages[s]` that are numeric and aggregated across seeds per stage.
STAGE_NUMERIC_KEYS = (
    "life_o_anticip_first10_diff_hz", "life_o_anticip_last10_diff_hz", "life_o_ro_first10_diff_hz", "life_o_ro_last10_diff_hz",
    "mean_o_anticip_all_stage_diff_hz", "mean_o_ro_all_stage_diff_hz",
    "adapt_o_anticip_trials_to_criterion", "adapt_o_anticip_censored", "adapt_o_ro_trials_to_criterion", "adapt_o_ro_censored",
    "mean_e_rate_hz_stage", "mean_i_rate_hz_stage", "s_ampa_mean_stage_end", "E_stage_end", "n_born_stage", "n_pruned_stage",
    "born_per_1k_ticks", "pruned_per_1k_ticks", "synapses_revision_stage_end", "total_wiring_length_um_stage_end",
    "active_cells_per_trial_mean", "ro_active_cells_per_trial_mean", "ro_active_y1_mean", "ro_active_y0_mean",
    "erows_materialized_per_trial_mean", "plast_rows_updated_per_trial_mean", "erows_y1_mean", "erows_y0_mean",
)


def summarize_step4_condition(arm_rows: list[dict[str, Any]], spec_params: dict[str, Any]) -> dict[str, Any]:
    n_stages = int(spec_params["n_stages"])
    ordered = sorted(arm_rows, key=lambda r: int(r["seed"]))
    out: dict[str, Any] = {"n_seeds": len(ordered), "seeds": [int(r["seed"]) for r in ordered], "derived": {}, "stage_means": []}

    if not ordered:
        return out

    # Derived scalar fields (mean/sd across seeds; skip per-stage list fields and None values).
    derived_keys = sorted(ordered[0]["derived"].keys())
    for k in derived_keys:
        vals = []
        for r in ordered:
            v = r["derived"].get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            vals.append(float(v))
        by_seed = {}
        for r in ordered:
            v = r["derived"].get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            by_seed[int(r["seed"])] = float(v)
        if vals and len(vals) == len(ordered):
            out["derived"][k] = mean_sd_summary(by_seed)
    # Mean of lists (per-stage arrays aggregated across seeds into list mean).
    for list_k in ("adapt_o_anticip_trials_censored_imputed_by_stage", "adapt_o_anticip_censored_by_stage"):
        out["derived"][list_k + "_mean_by_stage"] = [
            float(np.mean([float(r["derived"][list_k][i]) for r in ordered])) for i in range(n_stages)
        ]
    # Uncensored mean among seeds with uncensored value in that stage (or None).
    unc_by_stage = []
    unc_count_by_stage = []
    for s_i in range(n_stages):
        uvals = [float(r["stages"][s_i]["adapt_o_anticip_trials_to_criterion"]) for r in ordered if not r["stages"][s_i]["adapt_o_anticip_censored"]]
        unc_by_stage.append(float(np.mean(uvals)) if uvals else None)
        unc_count_by_stage.append(len(uvals))
    out["derived"]["adapt_o_anticip_uncensored_mean_trials_by_stage"] = unc_by_stage
    out["derived"]["adapt_o_anticip_n_uncensored_by_stage"] = unc_count_by_stage

    for s_i in range(n_stages):
        st_list = [r["stages"][s_i] for r in ordered]
        d_row = {
            "stage_index": int(s_i),
            "stage_name": str(st_list[0]["stage_name"]),
            "experience_k": int(st_list[0]["experience_k"]),
            "cycle_index": int(st_list[0]["cycle_index"]),
            "start_tick": int(st_list[0]["start_tick"]),
            "end_tick": int(st_list[0]["end_tick"]),
        }
        for k in STAGE_NUMERIC_KEYS:
            vals = [float(st.get(k, 0.0)) for st in st_list]
            d_row[k + "_mean"] = float(np.mean(vals))
            d_row[k + "_sd"] = float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0
        # Reversal improvement & learning slope (last - first) per stage.
        rev_impr = [float(st["life_o_anticip_last10_diff_hz"]) - float(st["life_o_anticip_first10_diff_hz"]) for st in st_list]
        d_row["online_anticip_last10_minus_first10_mean"] = float(np.mean(rev_impr))
        d_row["online_anticip_last10_minus_first10_sd"] = float(statistics.stdev(rev_impr)) if len(rev_impr) >= 2 else 0.0
        ro_impr = [float(st["life_o_ro_last10_diff_hz"]) - float(st["life_o_ro_first10_diff_hz"]) for st in st_list]
        d_row["online_ro_last10_minus_first10_mean"] = float(np.mean(ro_impr))
        out["stage_means"].append(d_row)

    # Probe curves per mapping (mean +/- sd across seeds where mapping present).
    all_mappings = sorted({str(p["mapping"]) for r in ordered for p in r["stage_probes"]})
    curves: dict[str, Any] = {}
    for mname in all_mappings:
        stage_ids = sorted({int(p["stage_index"]) for r in ordered for p in r["stage_probes"] if p["mapping"] == mname})
        pts = []
        for s_id in stage_ids:
            vals_by_metric: dict[str, list[float]] = {k: [] for k in STREAM_PROBE_NUMERIC_KEYS}
            s_end_tick = 0
            for r in ordered:
                for p in r["stage_probes"]:
                    if int(p["stage_index"]) == int(s_id) and str(p["mapping"]) == mname:
                        s_end_tick = int(p.get("stage_end_tick", 0))
                        for k in STREAM_PROBE_NUMERIC_KEYS:
                            vals_by_metric[k].append(float(p[k]))
                        break
            pt: dict[str, Any] = {
                "stage_index": int(s_id),
                "stage_end_tick": int(s_end_tick),
                "n_seeds_present": len(vals_by_metric["o_ro_diff_hz"]),
            }
            for k in STREAM_PROBE_NUMERIC_KEYS:
                arr = vals_by_metric[k]
                pt[k + "_mean"] = float(np.mean(arr)) if arr else 0.0
                pt[k + "_sd"] = float(statistics.stdev(arr)) if len(arr) >= 2 else 0.0
            # Paired arm minus no_learning handled in contrasts; store raw mean/sd.
            pts.append(pt)
        curves[mname] = pts
    out["stream_probe_curves"] = curves

    # Ridge probe summaries keyed by "stage_idx:mapping".
    ridge_keys = sorted({(int(rp["stage_index"]), str(rp["mapping"])) for r in ordered for rp in r["ridge_probes"]})
    r_out = []
    for s_id, mname in ridge_keys:
        sub = [rp for r in ordered for rp in r["ridge_probes"] if int(rp["stage_index"]) == s_id and str(rp["mapping"]) == mname]
        entry: dict[str, Any] = {"stage_index": int(s_id), "mapping": str(mname), "n_seeds": len(sub)}
        for k in ("o_anticip_diff_hz", "o_ro_diff_hz", "ridge_acc", "mean_e_rate_hz", "ind_o_anticip_diff_hz"):
            vals = [float(rp[k]) for rp in sub if rp.get(k) is not None]
            entry[k + "_mean"] = float(np.mean(vals)) if vals else None
            entry[k + "_sd"] = float(statistics.stdev(vals)) if len(vals) >= 2 else (0.0 if vals else None)
            entry[k + "_n"] = len(vals)
        r_out.append(entry)
    out["ridge_probe_summaries"] = r_out
    return out


DERIVED_CONTRAST_KEYS = (
    "A_stage1_end_ro_diff", "A_end_life_ro_diff", "A_forgetting_drop", "A_forgetting_drop_anticip",
    "A_return_relearn_stream_gain_mean", "A_return_online_anticip_relearn_mean",
    "B_first_stage_end_ro_diff", "B_end_life_ro_diff", "B_forgetting_drop_peak_to_end",
    "adapt_o_anticip_mean_censored_imputed_trials", "adapt_o_anticip_overall_censoring_fraction",
    "ft_B_exposure_minus_A_initial_first10", "ft_repeat_A_cycle2_minus_cycle1_first10",
    "mean_active_cells_per_trial", "mean_erows_materialized_per_trial", "mean_plast_rows_updated_per_trial",
    "erows_last_to_s0_ratio", "synapses_created_per_1k_ticks", "synapses_pruned_per_1k_ticks",
)


def _value_for_contrast(r: dict[str, Any], key: str) -> float:
    if key.startswith("derived:"):
        return float(r["derived"][key[len("derived:"):]])
    if key.startswith("stream:"):
        _, mname, metric, s_idx = key.split(":")
        s_i = int(s_idx)
        for p in r["stage_probes"]:
            if int(p["stage_index"]) == s_i and str(p["mapping"]) == mname:
                return float(p[metric])
        return 0.0
    if key.startswith("stage:"):
        _, s_idx, field = key.split(":")
        s_i = int(s_idx)
        for st in r["stages"]:
            if int(st["stage_index"]) == s_i:
                return float(st[field])
        return 0.0
    raise ValueError(f"unknown contrast key {key!r}")


def build_step4_paired_contrasts(main_rows: list[dict[str, Any]], seeds: list[int], spec_params: dict[str, Any]) -> dict[str, Any]:
    n_stages = int(spec_params["n_stages"])
    s_last = max(0, n_stages - 1)
    keys = [f"derived:{k}" for k in DERIVED_CONTRAST_KEYS]
    for s_pick in sorted({0, 2, 3, 4, 5, s_last} & set(range(n_stages))):
        keys.append(f"stream:A_orig:o_ro_diff_hz:{s_pick}")
        keys.append(f"stream:B_map:o_ro_diff_hz:{s_pick}")

    pairs = [
        ("weight_plus_structure", "weight_only"),
        ("episodic_reset", "weight_plus_structure"),
        ("weight_plus_structure", "no_learning"),
        ("weight_only", "no_learning"),
        ("episodic_reset", "no_learning"),
    ]
    by_pair = {(int(r["seed"]), str(r["arm_label"])): r for r in main_rows if not r.get("error")}
    out: dict[str, Any] = {}
    for ca, cb in pairs:
        use_seeds = [int(s) for s in sorted(seeds) if (int(s), ca) in by_pair and (int(s), cb) in by_pair]
        m_out = {}
        for key in keys:
            diffs = [_value_for_contrast(by_pair[(s, ca)], key) - _value_for_contrast(by_pair[(s, cb)], key) for s in use_seeds]
            m_out[key] = exact_signflip_perm_p(diffs)
        out[f"{ca} - {cb}"] = {"n_paired_seeds": len(use_seeds), "seeds": use_seeds, "metrics": m_out}
    out["note"] = "All contrasts descriptive with exact 2^6=64 sign-flip permutations; advance gate never requires wps>wo or zero forgetting."
    return out


def build_step4_cycle_early_late(main_rows: list[dict[str, Any]], seeds: list[int], spec_params: dict[str, Any]) -> dict[str, Any]:
    n_stages = int(spec_params["n_stages"])
    n_exp = int(spec_params.get("n_experiences", 6))
    by_pair = {(int(r["seed"]), str(r["arm_label"])): r for r in main_rows if not r.get("error")}
    out: dict[str, Any] = {}
    first_cyc_indices = [s for s in range(min(n_exp, n_stages)) if s + n_exp < n_stages]
    for arm in STEP4_ARM_LABELS:
        use_seeds = [int(s) for s in sorted(seeds) if (int(s), arm) in by_pair]
        fields = (
            "life_o_anticip_first10_diff_hz", "life_o_anticip_last10_diff_hz", "mean_o_anticip_all_stage_diff_hz",
            "adapt_o_anticip_trials_to_criterion", "active_cells_per_trial_mean", "erows_materialized_per_trial_mean",
            "born_per_1k_ticks",
        )
        summary: dict[str, Any] = {}
        for f in fields:
            per_seed_agg_diff = []
            slot_diffs_mean = []
            for s_early in first_cyc_indices:
                s_late = s_early + n_exp
                sd_diffs = [
                    float(by_pair[(sd, arm)]["stages"][s_late][f]) - float(by_pair[(sd, arm)]["stages"][s_early][f])
                    for sd in use_seeds
                ]
                slot_diffs_mean.append(float(np.mean(sd_diffs)) if sd_diffs else 0.0)
            for sd in use_seeds:
                r = by_pair[(sd, arm)]
                c1m = float(np.mean([float(r["stages"][s0][f]) for s0 in first_cyc_indices])) if first_cyc_indices else 0.0
                c2m = float(np.mean([float(r["stages"][s0 + n_exp][f]) for s0 in first_cyc_indices])) if first_cyc_indices else 0.0
                per_seed_agg_diff.append(c2m - c1m)
            summary[f] = {
                "aggregate_cycle2_minus_cycle1_perm": exact_signflip_perm_p(per_seed_agg_diff),
                "per_slot_mean_diff_list": slot_diffs_mean,
            }
        out[arm] = summary
    return out


def row_mechanical_checks_step4(row: dict[str, Any]) -> dict[str, bool]:
    if row.get("error"):
        return {"no_worker_error": False}
    arm = str(row["arm_label"])
    sp = row["spec_params"]
    stc = row["structural_cfg"]
    caps = row["structural_caps"]
    life = row["life"]
    env = row["env"]
    w = row["weights"]
    st = row["structure"]
    lg = row["logging"]
    pt = row["per_trial"]

    T_exp = int(row["expected_T_ticks"])
    period = int(row["task_period_ticks"])
    stage_trials = int(sp["stage_trials"])
    n_stages = int(sp["n_stages"])
    expected_resets = expected_episodic_resets(T_exp, int(sp["episode_reset_ticks"]))
    exp_rewire = len(expected_rewire_ticks(T_exp, int(stc["interval_ticks"]), int(stc["start_tick"])))
    is_st = arm in ("weight_plus_structure", "episodic_reset")
    exp_n_win = n_stages

    pr_all = list(row["stage_probes"]) + list(row["ridge_probes"])
    probe_flags_ok = bool(
        len(pr_all) > 0
        and len(row["ridge_probes"]) == 4
        and len(row["stage_probes"]) == expected_stream_probes_count(sp)
        and all(
            p.get("nonfinite_ok") and p.get("weights_frozen_bitwise") and p.get("canonical_unchanged_all")
            for p in pr_all
        )
    )

    pt_lists = (
        pt["o_anticip"], pt["o_ro"], pt["y_target"], pt["active_all"], pt["active_ro"], pt["erows"], pt["plast"],
    )
    pt_len_ok = all(len(x) == n_stages * stage_trials for x in pt_lists) and int(pt["n_trials"]) == n_stages * stage_trials

    stages_ok = (
        len(row["stages"]) == n_stages
        and all(
            int(row["stages"][i]["stage_index"]) == i
            and int(row["stages"][i]["ticks"]) == stage_ticks_for(sp, period)
            and row["stages"][i]["invariants_ok"]
            for i in range(n_stages)
        )
    )

    checks: dict[str, bool] = {
        "no_worker_error": True,
        "arm_label_valid": arm in STEP4_ARM_LABELS,
        "lifetime_step_exact_and_monotonic": bool(
            int(life["lifetime_step_end"]) == T_exp
            and int(life["lifetime_step_start"]) == 0
            and int(life["ticks_stepped_total"]) == T_exp
            and life["lifetime_monotonic"]
        ),
        "controller_completed_all_stages": bool(
            int(life["curriculum_stage_transitions"]) == n_stages - 1
            and int(life["curriculum_stage_index"]) == n_stages - 1
            and life["curriculum_stage_name"] == stage_name(n_stages - 1, sp)
        ),
        "task_origin_seeds_modulator_unchanged": bool(
            int(env["phase_origin_tick_end"]) == 0
            and env["stream_seed_unchanged"]
            and env["contingency_seed_unchanged"]
            and life["modulator_gain_is_one_all_checks"]
        ),
        "per_trial_lists_complete_and_stage_metrics_ok": bool(pt_len_ok and stages_ok),
        "nonfinite_and_probe_immutability_ok": bool(
            life["nonfinite_ok"] and not life["diverged"] and probe_flags_ok
            and row["canonical_physics_unchanged_by_probes"] and row["probe_bare_engine_untouched_all"]
        ),
        "rule_and_diet_A_clean_and_sparse_counters": bool(
            env["rule_class"] == "InstrumentedMechanisticRule"
            and int(env["rule_parameters_count"]) == 0
            and int(env["K_latent"]) == 0
            and env["mechanisms_all_false"]
            and float(env["bptt_horizon_ms"]) == 0.0
            and int(env["spatial_index_rebuild_count"]) == 1
            and int(env["dense_all_edge_passes_delta"]) == 0
        ),
        "logger_zero_drop_full_retention_and_identity": bool(
            lg["logger_enabled"]
            and int(lg["logger_segments_dropped_total"]) == 0
            and int(lg["logger_records_dropped_oldest_total"]) == 0
            and int(lg["logger_newline_count"]) == int(lg["logger_records_written_total"])
            and lg["logger_newline_accounting_exact"]
            and lg["logger_accounting_identity_ok"]
            and lg["logger_retained_file_cap_ok"]
            and lg["logger_byte_cap_bound_ok"]
            and int(lg["logger_n_retained_files"]) <= int(lg["logger_max_files"])
            and int(lg["logger_max_files"]) == int(row["a3d_config_dict"]["runtime"]["event_log_max_files"])
            and float(env["major_weight_ds_threshold_used"]) == float(row["a3d_config_dict"]["structural"]["major_weight_ds_threshold"])
        ),
        "life_window_invariants_all_ok": bool(life["all_window_invariants_ok"] and len(life["windows"]) == exp_n_win),
    }

    if arm == "no_learning":
        checks.update(
            {
                "no_learning_weights_and_edges_bitwise_unchanged": bool(
                    w["s_ampa_unchanged_bitwise"] and w["s_nmda_unchanged_bitwise"] and w["s_gaba_unchanged_bitwise"]
                    and w["edge_src_unchanged_bitwise"] and w["edge_dst_unchanged_bitwise"] and w["edge_delay_unchanged_bitwise"]
                    and env["topology_unchanged"]
                ),
                "no_learning_no_plastic_or_struct_events": bool(
                    st["synapses_created_total"] == 0 and st["synapses_pruned_total"] == 0
                    and st["n_structural_ticks_invoked"] == 0 and int(env["synapses_revision_delta"]) == 0
                    and int(lg["logger_records_written_total"]) == 0 and st["len_structural_event_history"] == 0
                ),
                "no_learning_zero_resets_and_rng_struct_fixed": bool(int(life["n_episodic_resets"]) == 0 and int(row["reset_eventbus_count"]) == 0 and row["rng"]["rng_struct_unchanged"]),
            }
        )
    elif arm == "weight_only":
        checks.update(
            {
                "weight_only_edges_and_topology_unchanged": bool(
                    w["edge_src_unchanged_bitwise"] and w["edge_dst_unchanged_bitwise"] and w["edge_delay_unchanged_bitwise"]
                    and w["edge_len_unchanged_bitwise"] and env["topology_unchanged"]
                ),
                "weight_only_weights_changed": bool(w["s_ampa_changed_bitwise"] and int(w["s_ampa_n_changed"]) > 0),
                "weight_only_no_struct_or_resets": bool(
                    st["synapses_created_total"] == 0 and st["synapses_pruned_total"] == 0
                    and st["n_structural_ticks_invoked"] == 0 and int(env["synapses_revision_delta"]) == 0
                    and st["len_structural_event_history"] == 0 and int(life["n_episodic_resets"]) == 0
                    and int(row["reset_eventbus_count"]) == 0
                ),
                "weight_only_rng_struct_untouched": bool(row["rng"]["rng_struct_unchanged"]),
            }
        )
    elif arm in ("weight_plus_structure", "episodic_reset"):
        hist = st["structural_history"]
        chain_ok = True
        per_ev_ok = True
        per_cap_ok = True
        prev_e_after = None
        for h in hist:
            e_before_h = int(h["E_before"])
            e_after_h = int(h["E_after"])
            sum_pr = int(sum(int(v) for v in h["pruned_by_cause"].values()))
            sum_bo = int(sum(int(v) for v in h["born_by_cause"].values()))
            if prev_e_after is not None and e_before_h != prev_e_after:
                chain_ok = False
            prev_e_after = e_after_h
            per_ev_ok = per_ev_ok and bool(
                h["post_event_invariants_ok"]
                and all(bool(v) for v in h["post_event_checks"].values())
                and h["accounting_identity_ok"] and h["removed_minus_added_net_check"]
                and sum_pr == int(h["n_pruned"]) and sum_bo == int(h["n_born"])
                and e_before_h - int(h["n_pruned"]) + int(h["n_born"]) == e_after_h
            )
            per_cap_ok = per_cap_ok and bool(
                int(h["candidates_evaluated"]) <= int(stc["max_candidates_per_update"])
                and int(h["n_born"]) <= int(stc["max_birth_per_event"])
                and int(h["born_candidates_accepted_pre_budget"]) <= int(stc["max_birth_per_event"])
                and int(h["n_pruned_natural"]) <= int(stc["max_prune_natural_per_event"])
                and e_after_h <= int(caps["max_synapses_cap"])
                and int(h["max_in_deg"]) <= int(caps["max_in_degree_cap"])
                and int(h["max_out_deg"]) <= int(caps["max_out_degree_cap"])
                and float(h["total_wiring_length_um"]) <= float(caps["max_wiring_length_um_cap"]) + 1e-6
            )
        chain_ok = chain_ok and bool(len(hist) == exp_rewire) and (not hist or (int(hist[0]["E_before"]) == int(st["E_init"]) and int(hist[-1]["E_after"]) == int(st["E_end"])))

        checks.update(
            {
                "st_rewiring_occurred_and_cause_tables_exact": bool(
                    int(st["synapses_created_total"]) > 0 and int(st["synapses_pruned_total"]) > 0 and int(env["synapses_revision_delta"]) > 0
                    and int(sum(int(v) for v in st["born_by_cause_total"].values())) == int(st["synapses_created_total"])
                    and int(sum(int(v) for v in st["pruned_by_cause_total"].values())) == int(st["synapses_pruned_total"])
                    and set(st["born_by_cause_total"].keys()) == set(BIRTH_CAUSES)
                    and set(st["pruned_by_cause_total"].keys()) == set(PRUNE_CAUSES)
                ),
                "st_expected_rewire_count_and_history_complete": bool(
                    st["n_structural_ticks_invoked"] == exp_rewire
                    and st["len_structural_event_history"] == exp_rewire
                    and st["history_entries_dropped_total"] == 0
                    and int(life["explicit_bulk_materializations_delta"]) == exp_rewire
                    and chain_ok
                ),
                "st_per_event_invariants_and_caps_ok": bool(per_ev_ok and per_cap_ok and st["all_post_event_invariants_ok_cum"]),
                "st_rng_struct_consumed": bool(not row["rng"]["rng_struct_unchanged"]),
                "st_resume_audit_all_bitwise": bool(
                    row["resume_audit"].get("applicable")
                    and row["resume_audit"].get("all_bitwise_and_extra_equal")
                    and row["resume_audit"].get("case1", {}).get("passed")
                    and row["resume_audit"].get("case2", {}).get("passed")
                ),
            }
        )
        if arm == "weight_plus_structure":
            checks["wps_zero_episodic_resets"] = bool(int(life["n_episodic_resets"]) == 0 and int(row["reset_eventbus_count"]) == 0)
        else:
            checks["episodic_reset_exact_resets_and_only_cell_state"] = bool(
                int(life["n_episodic_resets"]) == expected_resets
                and expected_resets > 0
                and int(row["reset_eventbus_count"]) == expected_resets
                and row["positions_unchanged_bitwise"]
                and row["runtime_toggles_condition"] == "weight_plus_structure"
                and bool(w["s_ampa_changed_bitwise"])
                and life["reset_events_flagged_control_only_all"]
            )

    return checks


def stage_ticks_for(sp: dict[str, Any], period: int) -> int:
    return int(sp["stage_trials"]) * int(period)


def eval_step4_mechanical_gate(main_rows: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    seeds = [int(s) for s in meta["expected_seeds"]]
    arms = list(meta["arm_labels"])
    exp_pairs = sorted((int(s), str(a)) for s in seeds for a in arms)
    got_pairs = sorted((int(r.get("seed", -1)), str(r.get("arm_label", ""))) for r in main_rows if str(r.get("role")) == "main" and not r.get("error"))
    exact_set = len(main_rows) == len(exp_pairs) and len(got_pairs) == len(set(got_pairs)) and got_pairs == exp_pairs

    per_row = {}
    for r in main_rows:
        key = f"{r.get('role')}_{r.get('arm_label')}_{r.get('seed')}"
        per_row[key] = row_mechanical_checks_step4(r)
    all_per_row_ok = bool(main_rows) and all(all(v.values()) for v in per_row.values())

    init_pair_ok = True
    sched_pair_ok = True
    rng_bg_pair_ok = True
    config_lock_match = True
    for s in seeds:
        sub = [r for r in main_rows if int(r.get("seed", -1)) == int(s) and not r.get("error")]
        if len(sub) != len(arms):
            init_pair_ok = False
            sched_pair_ok = False
            rng_bg_pair_ok = False
            continue
        if len({r["env"]["initial_physics_sha256"] for r in sub}) != 1 or len({r["env"]["topology_sha256_initial"] for r in sub}) != 1 or len({r["env"]["init_s_ampa_sha256"] for r in sub}) != 1:
            init_pair_ok = False
        if (
            len({r["env"]["m_env_per_tick_sha256"] for r in sub}) != 1
            or len({r["env"]["trial_schedule_sha256"] for r in sub}) != 1
            or not all(r["env"].get("schedule_shas_match_parent_expected", False) for r in sub)
        ):
            sched_pair_ok = False
        if len({r["env"]["rng_bg_state_sha_end"] for r in sub}) != 1:
            rng_bg_pair_ok = False
        if any(
            r.get("config_sha256") != str(meta.get("expected_cfg_sha"))
            or r.get("curriculum_spec_sha256") != str(meta.get("curriculum_spec_sha256_expected"))
            or bool(r.get("sequence_variant_used")) != bool(meta.get("sequence_variant_used_expected"))
            or int(r.get("expected_T_ticks", -1)) != int(meta.get("expected_T_ticks", -2))
            for r in sub
        ):
            config_lock_match = False

    pcvs = [str(v) for v in meta.get("pool_code_versions", [])]
    row_cvs = {str(r.get("code_version")) for r in main_rows if r.get("code_version") is not None}
    if bool(meta.get("smoke_mode", False)):
        code_git_ok = bool(len(pcvs) == 1 and len(row_cvs) == 1 and pcvs[0] == next(iter(row_cvs)))
    else:
        code_git_ok = bool(
            len(pcvs) == 1 and len(row_cvs) == 1 and pcvs[0] == next(iter(row_cvs)) == str(meta.get("git_head_at_pool"))
            and bool(meta.get("clean_working_tree_at_pool")) and bool(meta.get("is_official"))
        )

    resume_applicable = [r for r in main_rows if r.get("resume_audit", {}).get("applicable")]
    expected_resume_applicable = len(seeds) * 2 if not bool(meta.get("smoke_mode", False)) else len([r for r in main_rows if r.get("resume_audit", {}).get("applicable")])
    resume_ok = bool(
        len(resume_applicable) == expected_resume_applicable
        and all(r["resume_audit"]["all_bitwise_and_extra_equal"] for r in resume_applicable)
    )

    n_snap_expected = int(len(seeds) * len(arms) * 3)
    snap_ok = bool(meta.get("smoke_mode", False)) or (
        len({(int(e["seed"]), str(e["arm_label"]), int(e["stage_index"])) for e in meta.get("snapshot_index_flat", [])}) == n_snap_expected
        and len(meta.get("snapshot_index_flat", [])) == n_snap_expected
        and bool(meta.get("snapshots_verified_at_assemble"))
    )

    checks = {
        "main_rows_exact_set_no_duplicates_no_errors": bool(exact_set),
        "single_clean_code_version_official_and_clean_git": bool(code_git_ok),
        "rows_config_T_spec_and_sequence_match_lock": bool(config_lock_match),
        "all_per_row_mechanical_checks_true": bool(all_per_row_ok),
        "init_physics_topology_s_ampa_pairing_all_ok": bool(init_pair_ok),
        "schedule_SHAs_identical_and_match_parent_expected": bool(sched_pair_ok),
        "rng_bg_end_state_identical_across_4_arms_per_seed": bool(rng_bg_pair_ok),
        "resume_audit_applicable_rows_all_pass_and_expected_count": bool(resume_ok),
        "snapshots_exact_set_and_verified_at_assemble": bool(snap_ok),
        "curriculum_lock_and_sha_verified": bool(meta.get("curriculum_lock_verified", False)),
        "sequence_decision_rule_verified_against_persisted_calib": bool(meta.get("sequence_decision_rule_verified", False)),
        "calib_artifact_clean_and_valid": bool(meta.get("calib_artifact_clean_and_valid", False)),
        "viewer_curriculum_live_pass": bool(meta.get("viewer_pass", False)),
        "r1_structural_birth_admission_not_used_as_evidence": bool(meta.get("r1_admission_evidence_flag_false", False)),
        "freezes_all_pins_ok": bool(meta.get("freeze_all_pins_ok", False)),
        "manifests_all_valid": bool(meta.get("manifests_valid", False)),
        "forbidden_phrases_absent": bool(meta.get("contains_forbidden_is_none", False)),
    }
    failed = [k for k, v in checks.items() if not v]
    return {
        "step4_mechanical_gate_pass": bool(len(failed) == 0),
        "checks": checks,
        "failed_checks": failed,
        "per_row_check_failures": {k: [ck for ck, ok in v.items() if not ok] for k, v in per_row.items() if not all(v.values())},
    }


def eval_step4_behavioral_gate(main_rows: list[dict[str, Any]], spec_params: dict[str, Any]) -> dict[str, Any]:
    n_stages = int(spec_params["n_stages"])
    n_exp = int(spec_params.get("n_experiences", 6))

    def arm_rows(a: str) -> list[dict[str, Any]]:
        return [r for r in main_rows if str(r.get("arm_label")) == a and not r.get("error")]

    def mean_metric_at_stage(a: str, s_idx: int, field: str) -> float:
        vals = [float(r["stages"][s_idx][field]) for r in arm_rows(a)]
        return float(np.mean(vals)) if vals else 0.0

    def mean_probe_at_stage(a: str, mapping: str, s_idx: int, field: str) -> float:
        vals = []
        for r in arm_rows(a):
            for p in r["stage_probes"]:
                if int(p["stage_index"]) == int(s_idx) and str(p["mapping"]) == mapping:
                    vals.append(float(p[field]))
                    break
        return float(np.mean(vals)) if vals else 0.0

    stab_ok = all(0.5 <= float(r["life"]["mean_e_rate_overall"]) <= 45.0 for r in main_rows) and len(main_rows) > 0

    a1_wps = mean_probe_at_stage("weight_plus_structure", "A_orig", 0, "o_ro_diff_hz")
    a1_wo = mean_probe_at_stage("weight_only", "A_orig", 0, "o_ro_diff_hz")
    a1_nl = mean_probe_at_stage("no_learning", "A_orig", 0, "o_ro_diff_hz")
    s1_gain_wps = float(a1_wps - a1_nl)
    s1_gain_wo = float(a1_wo - a1_nl)
    s1_ok = bool(s1_gain_wps > 0.0 and s1_gain_wo > 0.0)

    late_means = [mean_metric_at_stage("weight_plus_structure", s_i, "life_o_anticip_last10_diff_hz") for s_i in range(n_stages)]
    n_pos_late = int(sum(1 for v in late_means if v > 0.0))
    legacy_n_pos_req = int(math.floor(0.5 * n_stages)) + 1
    legacy_rep_ok = bool(n_pos_late >= legacy_n_pos_req)

    rev_indices = k_stage_indices(2, n_stages, n_exp)
    rev_improvements = [
        float(mean_metric_at_stage("weight_plus_structure", s_i, "life_o_anticip_last10_diff_hz"))
        - float(mean_metric_at_stage("weight_plus_structure", s_i, "life_o_anticip_first10_diff_hz"))
        for s_i in rev_indices
    ]
    legacy_rev_ok = bool(len(rev_indices) > 0 and all(v > 0.0 for v in rev_improvements))

    # A3b pre-official rule-9 frozen-clone behavioral criteria (#1 and #2 above unchanged from A3.8).
    a_orig_ro_stage_means = [mean_probe_at_stage("weight_plus_structure", "A_orig", s_i, "o_ro_diff_hz") for s_i in range(n_stages)]
    n_pos_a_frozen = int(sum(1 for v in a_orig_ro_stage_means if v > 0.0))
    n_pos_a_req = int(math.ceil(0.75 * n_stages))
    persist_a_ok = bool(n_pos_a_frozen >= n_pos_a_req)

    # A3c reversal readout: non-redundant difference-in-differences drop of A_orig preference across
    # each reversal stage (s_i-1 is k=1 assoc_A, s_i is k=2 reverse_A) vs no_learning.
    # (`probe_c_plus_override` flips ONLY y_target labels -> mirrored c_rev probes are exact negatives.)
    rev_pre_gain_vs_nl = []
    rev_post_gain_vs_nl = []
    rev_drop_vs_nl = []
    for s_i in revA_probe_stage_indices(spec_params):
        if int(s_i) < 1:
            raise ValueError("reversal stage index must be >= 1 for pre-reversal baseline")
        g_pre = mean_probe_at_stage("weight_plus_structure", "A_orig", s_i - 1, "o_ro_diff_hz") - mean_probe_at_stage("no_learning", "A_orig", s_i - 1, "o_ro_diff_hz")
        g_post = mean_probe_at_stage("weight_plus_structure", "A_orig", s_i, "o_ro_diff_hz") - mean_probe_at_stage("no_learning", "A_orig", s_i, "o_ro_diff_hz")
        rev_pre_gain_vs_nl.append(float(g_pre))
        rev_post_gain_vs_nl.append(float(g_post))
        rev_drop_vs_nl.append(float(g_pre - g_post))
    rev_a_ok = bool(len(rev_drop_vs_nl) > 0 and all(d > 0.0 for d in rev_drop_vs_nl))

    k3_list = k_stage_indices(3, n_stages, n_exp)
    b_intro_s = int(k3_list[0]) if k3_list else 0
    b_diff_vs_nl = float(mean_probe_at_stage("weight_plus_structure", "B_map", b_intro_s, "o_ro_diff_hz") - mean_probe_at_stage("no_learning", "B_map", b_intro_s, "o_ro_diff_hz"))
    b_ok = bool(b_diff_vs_nl > 0.0)

    k6_indices = k_stage_indices(6, n_stages, n_exp)
    k6_diffs_vs_nl = [
        float(mean_probe_at_stage("weight_plus_structure", "seq_or_route", s_i, "o_ro_diff_hz") - mean_probe_at_stage("no_learning", "seq_or_route", s_i, "o_ro_diff_hz"))
        for s_i in k6_indices
    ]
    route_ok = bool(len(k6_diffs_vs_nl) > 0 and all(d > 0.0 for d in k6_diffs_vs_nl))

    frozen_adapt_ok = bool(rev_a_ok and b_ok and route_ok)

    checks = {
        "behav_stability_overall_e_rate_bounds_all_rows": bool(stab_ok),
        "behav_stage1_A_stream_learning_vs_no_learning_both_learners": bool(s1_ok),
        "behav_persistent_A_mapping_frozen_probes": bool(persist_a_ok),
        "behav_frozen_reversal_B_and_routing_adaptation_vs_no_learning": bool(frozen_adapt_ok),
    }
    failed = [k for k, v in checks.items() if not v]
    return {
        "step4_behavioral_gate_pass": bool(len(failed) == 0),
        "checks": checks,
        "failed_checks": failed,
        "details": {
            "s1_A_orig_o_ro_mean_wps": a1_wps,
            "s1_A_orig_o_ro_mean_wo": a1_wo,
            "s1_A_orig_o_ro_mean_nl": a1_nl,
            "s1_gain_wps_minus_nl": s1_gain_wps,
            "s1_gain_wo_minus_nl": s1_gain_wo,
            "wps_A_orig_frozen_stream_o_ro_stage_means_hz": a_orig_ro_stage_means,
            "wps_n_positive_A_orig_frozen_stages": n_pos_a_frozen,
            "wps_n_positive_A_orig_frozen_required": n_pos_a_req,
            "A_orig_gain_vs_nl_pre_reversal_hz": rev_pre_gain_vs_nl,
            "A_orig_gain_vs_nl_post_reversal_hz": rev_post_gain_vs_nl,
            "reversal_A_orig_gain_drop_vs_nl_hz": rev_drop_vs_nl,
            "revA_stage_indices": revA_probe_stage_indices(spec_params),
            "B_map_o_ro_gain_vs_nl_at_first_k3_end_hz": b_diff_vs_nl,
            "B_map_first_k3_stage_index": b_intro_s,
            "seq_or_route_o_ro_gain_vs_nl_at_k6_ends_hz": k6_diffs_vs_nl,
            "seq_or_route_k6_stage_indices": k6_indices,
            "original_A3_8_online_last10_diagnostic_NOT_gated": {
                "wps_late10_anticip_stage_means_hz": late_means,
                "wps_n_positive_late_stages": n_pos_late,
                "original_A3_8_n_positive_required": legacy_n_pos_req,
                "original_A3_8_repeated_late_window_check_would_be": legacy_rep_ok,
                "wps_reversal_stage_indices": rev_indices,
                "wps_reversal_last10_minus_first10_means_hz": rev_improvements,
                "original_A3_8_reversal_check_would_be": legacy_rev_ok,
            },
        },
    }


def build_step4_manifests(rows: list[dict[str, Any]], seeds: list[int], code_version_str: str, is_official: bool) -> list[dict[str, Any]]:
    from types import SimpleNamespace

    rule_stub = SimpleNamespace(
        arm="A",
        mechanism_origin="mechanistic_teacher",
        training_signal="none_mechanistic_local_equations",
    )
    manifests = []
    sample_cfg = A3DConfig.from_dict(rows[0]["a3d_config_dict"]) if rows and "a3d_config_dict" in rows[0] else A3DConfig()
    seed_list = [int(s) for s in seeds] if seeds else [int(A3D_LIFE_SEEDS[0])]
    m_all = build_base_manifest(
        build_mc_config(sample_cfg, organism_seed=seed_list[0]),
        rule_stub,
        seed=seed_list[0],
        code_version=str(code_version_str),
        comparison_type="unmatched_prediction",
        convergence_evidence={"step4_not_D3_convergence_gate": True, "curriculum_spec_locked_pre_run": True},
        causal_ablation_evidence={"matched_no_learning_episodic_reset_weight_only_controls": True, "episodic_reset_is_control_only_cell_state_reset": True},
        extra={
            "bptt_horizon_ms": 0.0,
            "step": 4,
            "is_official": bool(is_official),
            "r1_structural_birth_admission_used_as_evidence": False,
        },
    )
    manifests.append(validate_manifest(m_all))
    for s in seed_list:
        mc = build_mc_config(sample_cfg, organism_seed=int(s))
        m_s = build_base_manifest(
            mc,
            rule_stub,
            seed=int(s),
            code_version=str(code_version_str),
            comparison_type="unmatched_prediction",
            convergence_evidence={"per_seed_curriculum_life_present": True, "not_D3_convergence_label": True},
            causal_ablation_evidence={"paired_runtime_condition_controls": True},
            extra={
                "bptt_horizon_ms": 0.0,
                "step": 4,
                "is_official": bool(is_official),
                "r1_structural_birth_admission_used_as_evidence": False,
            },
        )
        manifests.append(validate_manifest(m_s))
    return manifests


def _compact_row_for_summary(r: dict[str, Any], mech_checks: dict[str, bool]) -> dict[str, Any]:
    st_copy = {k: copy_v for k, copy_v in r["structure"].items() if k != "structural_history"}
    life_copy = {k: v for k, v in r["life"].items() if k != "per_trial"}
    return {
        "arm_label": r["arm_label"],
        "runtime_toggles_condition": r["runtime_toggles_condition"],
        "seed": int(r["seed"]),
        "role": r["role"],
        "code_version": r["code_version"],
        "config_sha256": r["config_sha256"],
        "expected_T_ticks": int(r["expected_T_ticks"]),
        "curriculum_spec_sha256": r["curriculum_spec_sha256"],
        "sequence_variant_used": bool(r["sequence_variant_used"]),
        "life": life_copy,
        "env": r["env"],
        "weights": r["weights"],
        "structure": st_copy,
        "rng": r["rng"],
        "logging": r["logging"],
        "resume_audit": r["resume_audit"],
        "stages": r["stages"],
        "derived": r["derived"],
        "snapshot_index": r["snapshot_index"],
        "mechanical_checks_all_pass": bool(all(mech_checks.values())),
        "mechanical_check_failures": [k for k, v in mech_checks.items() if not v],
    }


def config_leaf_diff_paths(d0: dict[str, Any], d1: dict[str, Any], prefix: str = "") -> list[str]:
    """Pure recursive sorted list of leaf paths where two config dicts differ (type or value or presence)."""
    out: list[str] = []
    keys = sorted(set(d0.keys()) | set(d1.keys()))
    for k in keys:
        p = f"{prefix}.{k}" if prefix else str(k)
        in0, in1 = k in d0, k in d1
        if not in0 or not in1:
            out.append(p)
            continue
        v0, v1 = d0[k], d1[k]
        if isinstance(v0, dict) and isinstance(v1, dict):
            out.extend(config_leaf_diff_paths(v0, v1, p))
        elif isinstance(v0, list) and isinstance(v1, list):
            if len(v0) != len(v1):
                out.append(p)
            else:
                for i, (a, b) in enumerate(zip(v0, v1)):
                    if isinstance(a, dict) and isinstance(b, dict):
                        out.extend(config_leaf_diff_paths(a, b, f"{p}[{i}]"))
                    elif a != b or type(a) is not type(b):
                        out.append(f"{p}[{i}]")
        elif v0 != v1 or type(v0) is not type(v1):
            out.append(p)
    return out


def snapshot_physics_tensor_sha256(sd: dict[str, Any]) -> str:
    """Deterministic SHA-256 over physics tensors & clock inside an A3DOrganism state_dict (container-independent)."""
    from ncalive_brain.microcircuit.a3d_hashes import state_tree_sha256

    st = sd["engine_sd"]["state"]
    topo = st["topology"]
    return state_tree_sha256(
        {
            "tick": int(st["tick"]),
            "cell_ch": st["cell_ch"],
            "edge_ch": st["edge_ch"],
            "edge_last_t": st["edge_last_t"],
            "spike_ring": st["spike_ring"],
            "m_env": st["m_env"],
            "edge_src": topo["edge_src"],
            "edge_dst": topo["edge_dst"],
            "edge_delay": topo["edge_delay"],
        }
    )


def summarize_rev_calib_rows(
    raw: list[dict[str, Any]], cal_seeds: list[int], spec_params: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    st_indices = revA_probe_stage_indices(spec_params)
    calib_st = rev_calib_stage_indices(spec_params)
    by_sa = {(int(r["seed"]), str(r["arm_label"])): r for r in raw}
    if len(by_sa) != len(raw):
        raise ValueError("rev-calib duplicate (seed, arm) rows")
    expected_keys = {(int(s), a) for s in cal_seeds for a in ("weight_plus_structure", "no_learning")}
    if set(by_sa.keys()) != expected_keys:
        raise ValueError(f"rev-calib missing/extra (seed, arm) keys: {set(by_sa.keys()) ^ expected_keys}")
    per_seed = []
    for s in sorted(int(x) for x in cal_seeds):
        r_wps = by_sa[(s, "weight_plus_structure")]
        r_nl = by_sa[(s, "no_learning")]
        if r_wps.get("error") or r_nl.get("error"):
            raise ValueError(f"rev-calib worker error on seed {s}")
        did_drop: dict[str, float] = {}
        gain_by_stage: dict[str, float] = {}
        for c_i in calib_st:
            gain_by_stage[str(c_i)] = float(
                r_wps["per_stage"][str(c_i)]["A_orig_o_ro_diff_hz"] - r_nl["per_stage"][str(c_i)]["A_orig_o_ro_diff_hz"]
            )
        for s_i in st_indices:
            drop_wps = float(r_wps["per_stage"][str(s_i - 1)]["A_orig_o_ro_diff_hz"] - r_wps["per_stage"][str(s_i)]["A_orig_o_ro_diff_hz"])
            drop_nl = float(r_nl["per_stage"][str(s_i - 1)]["A_orig_o_ro_diff_hz"] - r_nl["per_stage"][str(s_i)]["A_orig_o_ro_diff_hz"])
            did_drop[str(s_i)] = float(drop_wps - drop_nl)
        per_seed.append(
            {
                "seed": int(s),
                "stages_probed": [int(c_i) for c_i in calib_st],
                "reversal_drop_vs_nl_by_stage": did_drop,
                "reversal_drop_all_positive": bool(did_drop and all(v > 0.0 for v in did_drop.values())),
                "A_orig_gain_wps_minus_nl_by_stage": gain_by_stage,
                "arms": {
                    arm: {
                        "per_stage": by_sa[(s, arm)]["per_stage"],
                        "lifetime_step_end": int(by_sa[(s, arm)]["lifetime_step_end"]),
                        "max_target_tick": int(by_sa[(s, arm)]["max_target_tick"]),
                    }
                    for arm in ("weight_plus_structure", "no_learning")
                },
            }
        )
    n_pos = sum(1 for r in per_seed if r["reversal_drop_all_positive"])
    all_st = sorted({str(s_i) for s_i in st_indices}, key=lambda x: int(x))
    mean_drop_by_stage = {
        s_k: float(np.mean([r["reversal_drop_vs_nl_by_stage"][s_k] for r in per_seed])) for s_k in all_st
    }
    integrity_all = bool(per_seed) and all(
        v["weights_frozen_bitwise"] and v["probe_engine_untouched"] and v["nonfinite_ok"] and v["life_nonfinite_ok"]
        and int(a["lifetime_step_end"]) == int(a["max_target_tick"])
        for r in per_seed for a in r["arms"].values() for v in a["per_stage"].values()
    )
    summary = {
        "rev_calib_metric": "A3c difference-in-differences reversal drop of A_orig o_ro_diff_hz vs no_learning (non-redundant; mirrored label probes proven identical physics)",
        "all_calib_seeds_reversal_drop_positive": bool(n_pos == len(per_seed)),
        "n_calib_seeds_reversal_drop_all_positive": int(n_pos),
        "n_calib_seeds": len(per_seed),
        "per_seed_reversal_drop_vs_nl_by_stage": {str(r["seed"]): r["reversal_drop_vs_nl_by_stage"] for r in per_seed},
        "mean_reversal_drop_vs_nl_by_stage": mean_drop_by_stage,
        "mean_reversal_drop_positive_at_both_stages": bool(mean_drop_by_stage and all(v > 0.0 for v in mean_drop_by_stage.values())),
        "probe_integrity_all_ok": bool(integrity_all),
    }
    return per_seed, summary


def make_curriculum_lock_doc(
    spec_params: dict[str, Any],
    sequence_variant_used: bool,
    config_sha256: str,
    expected_seeds: list[int],
    seq_calib_decision: dict[str, Any],
    calib_life_sanity: dict[str, Any] | None = None,
    calib_adjustments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    doc = {
        "artifact": "mc_a3d_step4_curriculum_lock",
        "step": 4,
        "config_sha256": str(config_sha256),
        "step4_config_sha256_constant": str(config_sha256),
        "curriculum_spec_sha256": curriculum_spec_sha256(spec_params),
        "spec_params": copy.deepcopy(dict(spec_params)),
        "sequence_variant_used": bool(sequence_variant_used),
        "expected_seeds": [int(s) for s in expected_seeds],
        "default_arm_label": "weight_plus_structure",
        "sequence_calib_decision": copy.deepcopy(seq_calib_decision),
        "calib_life_sanity": copy.deepcopy(calib_life_sanity),
        "calib_adjustments": copy.deepcopy(list(calib_adjustments or [])),
        "note": "Deterministic pure content fields only; committed and pushed before official Pool runs.",
    }
    assert _contains_forbidden(doc) is None
    return doc


def assemble_step4_summary(
    raw_rows: list[dict[str, Any]],
    viewer_block: dict[str, Any],
    run_meta: dict[str, Any],
    calib_doc: dict[str, Any],
    lock_doc: dict[str, Any],
    freeze_all_pins_ok: bool,
    assembly_code_version: str,
    snapshots_verified_at_assemble: bool,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    main_rows = [r for r in raw_rows if str(r.get("role")) == "main"]
    smoke = bool(run_meta.get("smoke_mode", False))
    spec_params = dict(lock_doc["spec_params"])
    seeds = [int(s) for s in run_meta.get("expected_seeds", lock_doc.get("expected_seeds", [int(s) for s in A3D_LIFE_SEEDS]))]
    exp_T = curriculum_total_ticks(spec_params, int(run_meta.get("period_ticks", 120)))

    # Pure re-verification of sequence decision from persisted calib records.
    seq_dec = decide_sequence_variant(calib_doc.get("l0_records", []), calib_doc.get("l1_records", []))
    seq_rule_ok = bool(
        bool(seq_dec["sequence_variant_used"]) == bool(lock_doc.get("sequence_variant_used"))
        and str(seq_dec["variant"]) == str(spec_params["variant"])
    )

    calib_man_errors = []
    for m in calib_doc.get("summary_manifests", []):
        try:
            validate_manifest(m)
        except Exception as exc:
            calib_man_errors.append(str(exc))
    calib_clean = bool(
        not calib_man_errors
        and _contains_forbidden(calib_doc) is None
        and (smoke or bool(calib_doc.get("calib_controls_all_ok", False)))
        and (smoke or list(calib_doc.get("seeds_used", [])) == list(A3D_CALIB_SEEDS))
        and (smoke or set(calib_doc.get("seeds_used", [])).isdisjoint(set(A3D_LIFE_SEEDS)))
    )

    lock_cfg_sha = str(lock_doc.get("config_sha256"))
    yaml_cfg_sha = str(run_meta.get("yaml_config_sha256_actual", lock_cfg_sha))
    lock_verified = bool(
        lock_cfg_sha == yaml_cfg_sha
        and str(lock_doc.get("curriculum_spec_sha256")) == curriculum_spec_sha256(spec_params)
        and str(lock_doc.get("step4_config_sha256_constant")) == lock_cfg_sha
    )

    per_row_mech = {f"{r.get('role')}_{r.get('arm_label')}_{r.get('seed')}": row_mechanical_checks_step4(r) for r in main_rows}

    summary_manifests = build_step4_manifests(
        main_rows,
        seeds,
        code_version_str=str(run_meta.get("git_head_at_pool") or (run_meta.get("pool_code_versions") or [assembly_code_version])[0]),
        is_official=bool(run_meta.get("is_official", True)),
    )
    man_errs = []
    for m in summary_manifests:
        try:
            validate_manifest(m)
        except Exception as exc:
            man_errs.append(str(exc))

    snap_flat = [e for r in main_rows for e in r.get("snapshot_index", [])]

    gate_meta = {
        "expected_seeds": seeds,
        "arm_labels": list(STEP4_ARM_LABELS),
        "expected_cfg_sha": str(lock_doc.get("config_sha256")) if not smoke else str(run_meta.get("expected_cfg_sha", lock_doc.get("config_sha256"))),
        "curriculum_spec_sha256_expected": str(lock_doc.get("curriculum_spec_sha256")),
        "sequence_variant_used_expected": bool(lock_doc.get("sequence_variant_used")),
        "expected_T_ticks": exp_T,
        "is_official": bool(run_meta.get("is_official", True)),
        "pool_code_versions": list(run_meta.get("pool_code_versions", [])),
        "git_head_at_pool": str(run_meta.get("git_head_at_pool", "")),
        "clean_working_tree_at_pool": bool(run_meta.get("clean_working_tree_at_pool", False)),
        "smoke_mode": smoke,
        "snapshot_index_flat": snap_flat,
        "snapshots_verified_at_assemble": bool(snapshots_verified_at_assemble),
        "curriculum_lock_verified": bool(lock_verified),
        "sequence_decision_rule_verified": bool(seq_rule_ok),
        "calib_artifact_clean_and_valid": bool(calib_clean),
        "viewer_pass": bool(viewer_block.get("all_passed")) and bool(viewer_block.get("checks")) and all(bool(c.get("passed")) for c in viewer_block.get("checks", [])),
        "r1_admission_evidence_flag_false": bool(run_meta.get("r1_admission_evidence_flag_false", True)),
        "freeze_all_pins_ok": bool(freeze_all_pins_ok),
        "manifests_valid": (len(man_errs) == 0),
        "contains_forbidden_is_none": True,
    }
    if extra_meta:
        gate_meta.update(extra_meta)

    mech = eval_step4_mechanical_gate(main_rows, gate_meta)
    behav = eval_step4_behavioral_gate(main_rows, spec_params)

    cond_summaries = {}
    for a in STEP4_ARM_LABELS:
        sub = [r for r in main_rows if str(r.get("arm_label")) == a and not r.get("error")]
        cond_summaries[a] = summarize_step4_condition(sub, spec_params)

    contrasts = build_step4_paired_contrasts(main_rows, seeds, spec_params)
    early_late = build_step4_cycle_early_late(main_rows, seeds, spec_params)

    row_views = [_compact_row_for_summary(r, per_row_mech.get(f"{r.get('role')}_{r.get('arm_label')}_{r.get('seed')}", {})) for r in main_rows]

    mc_for_meta = build_mc_config(
        A3DConfig.from_dict(main_rows[0]["a3d_config_dict"]) if main_rows and "a3d_config_dict" in main_rows[0] else A3DConfig(),
        organism_seed=int(seeds[0]) if seeds else int(A3D_LIFE_SEEDS[0]),
    )

    all_mech_checks = dict(mech["checks"])
    all_checks = {**all_mech_checks, **behav["checks"]}
    failed_all = [k for k, v in all_checks.items() if not v]

    doc = {
        "artifact": "mc_a3d_step4_smoke_summary" if smoke else "mc_a3d_step4_curriculum",
        "step": 4,
        "is_official": bool(run_meta.get("is_official", True)) and not smoke,
        "smoke_mode": bool(smoke),
        "training_signal": "none_mechanistic_local_equations",
        "mechanism_origin": "mechanistic_teacher",
        "arm": "A",
        "canonical_abc_label": CANONICAL_ABC_LABEL,
        "input_diet": {
            "mode": str(mc_for_meta.input_diet.mode),
            "allowed_groups": list(mc_for_meta.input_diet.allowed_groups),
            "K_latent": int(mc_for_meta.input_diet.K_latent),
        },
        "latent_tau_prior": mc_for_meta.input_diet.latent_tau_prior,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": CLAIM_SCOPE_UNMATCHED,
        "bptt_horizon_ms": 0.0,
        "e_experiments_run": 0,
        "e_meta_training_runs_executed": 0,
        "e_budget_entries_added": 0,
        "r1_structural_birth_admission_used_as_evidence": False,
        "seeds": seeds,
        "arm_labels": list(STEP4_ARM_LABELS),
        "expected_T_ticks": exp_T,
        "n_stages": int(spec_params["n_stages"]),
        "stage_trials": int(spec_params["stage_trials"]),
        "config_sha256": str(lock_doc.get("config_sha256")),
        "curriculum_spec_sha256": str(lock_doc.get("curriculum_spec_sha256")),
        "curriculum_spec_params": copy.deepcopy(spec_params),
        "sequence_variant_used": bool(lock_doc.get("sequence_variant_used")),
        "sequence_calib_decision": seq_dec,
        "calib_life_sanity_from_lock": copy.deepcopy(lock_doc.get("calib_life_sanity")),
        "rev_calib_pre_official_summary": copy.deepcopy(run_meta.get("rev_calib_summary")),
        "calib_adjustments": copy.deepcopy(lock_doc.get("calib_adjustments", [])),
        "condition_summaries": cond_summaries,
        "paired_contrasts_descriptive": contrasts,
        "cycle_early_late_contrasts": early_late,
        "viewer_curriculum": viewer_block,
        "snapshot_index": copy.deepcopy(snap_flat),
        "row_compact_records": row_views,
        "summary_manifests": summary_manifests,
        "manifest_validation_errors": man_errs,
        "calib_manifest_validation_errors": calib_man_errors,
        "manifests_all_valid": (len(man_errs) == 0 and len(calib_man_errors) == 0),
        "freeze_all_pins_ok": bool(freeze_all_pins_ok),
        "assembly_provenance": {
            "no_simulation_rerun_in_assembly": True,
            "assembly_code_version": str(assembly_code_version),
            "pool_code_versions": list(run_meta.get("pool_code_versions", [])),
            "pool_wall_time_sec": run_meta.get("pool_wall_time_sec"),
            "git_head_at_pool": run_meta.get("git_head_at_pool"),
            "raw_jsonl_sha256": run_meta.get("raw_jsonl_sha256"),
            "raw_row_count": len(raw_rows),
            "input_json_sha256": run_meta.get("input_json_sha256", {}),
            "viewer_json_source": run_meta.get("viewer_json_source"),
        },
        "step4_mechanical_gate_pass": bool(mech["step4_mechanical_gate_pass"]),
        "step4_behavioral_gate_pass": bool(behav["step4_behavioral_gate_pass"]),
        "step4_advance_gate_pass": bool(mech["step4_mechanical_gate_pass"] and behav["step4_behavioral_gate_pass"]),
        "step4_mechanical_gate_checks": mech["checks"],
        "step4_behavioral_gate_checks": behav["checks"],
        "step4_advance_gate_checks": all_checks,
        "step4_advance_gate_failed_checks": failed_all,
        "step4_per_row_check_failures": mech["per_row_check_failures"],
        "step4_behavioral_details": behav["details"],
        "step4_gate_requires_zero_forgetting_or_wps_superiority": False,
        "full_pytest_verification_note": (
            "Gate booleans cover mechanical + pre-declared behavioral/stability criteria from persisted rows, lock, calib, viewer, "
            "freeze, and manifest checks. Full combined pytest is run separately on clean committed code post-assembly with exact "
            "pass count recorded in docs and asserted by committed-artifact integrity test."
        ),
    }
    assert _contains_forbidden(doc) is None
    doc["forbidden_phrases_absent"] = True
    return doc
