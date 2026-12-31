"""Pure Step 3 statistics, pre-declared mechanical gate rules, and summary assembly helpers.

Pure functions: no Pool creation, no git/filesystem mutation, no FastAPI/server imports,
and never imports E training/meta modules. Advance gate is strictly mechanical/engineering
and never requires `weight_plus_structure` to outperform `weight_only`.
"""

from __future__ import annotations

import itertools
import math
import statistics
from typing import Any, Callable

import numpy as np

from ncalive_brain.microcircuit.a3d_common import CANONICAL_ABC_LABEL
from ncalive_brain.microcircuit.a3d_config import build_mc_config, A3DConfig
from ncalive_brain.microcircuit.a3d_seeds import A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_structural import (
    BIRTH_CAUSES,
    BUDGET_PRUNE_CAUSES,
    INVARIANT_PRUNE_CAUSES,
    NATURAL_PRUNE_CAUSES,
    PRUNE_CAUSES,
    DEFAULT_STRUCTURAL_CAPS,
)
from ncalive_brain.microcircuit.provenance import (
    _contains_forbidden,
    build_base_manifest,
    claim_scope_label,
    validate_manifest,
)

STEP3_CONFIG_SHA256 = "57461a97bf5125af639bb275f7566dca59494a196aa3952876963139fe64819b"
STEP2_FROZEN_CONFIG_SHA256 = "cd6b0d3423feaa4fc077f7dd20c485d5853404f874f3cf704c0a8a220c804c58"
STEP2_SCAFFOLD_TOPOLOGY_SHA256 = "e6945ada7ea22b0b1d92aa87c250fd0f8b338852826f7742f3cbb23466175aa8"

STEP3_CONDITIONS = ("no_learning", "weight_only", "weight_plus_structure")
STEP3_LIFE_SEEDS = [int(s) for s in A3D_LIFE_SEEDS]  # 1_000_301..1_000_306 (n = 6)

STEP3_MAIN_TICKS = 40_080
STEP3_MAIN_WINDOW_TICKS = 6_000
STEP3_EXT_TICKS = 100_000
STEP3_EXT_WINDOW_TICKS = 10_000
STEP3_INTERVAL_TICKS = 1000
STEP3_START_TICK = 2000

CLAIM_SCOPE_UNMATCHED = claim_scope_label("unmatched_prediction").replace(" | ", " / ")


def expected_rewire_ticks(t_life: int, interval_ticks: int, start_tick: int) -> list[int]:
    return [t for t in range(1, int(t_life)) if int(t) >= int(start_tick) and int(t) % int(interval_ticks) == 0]


def exact_signflip_perm_p(diffs: list[float] | np.ndarray) -> dict[str, Any]:
    """Exact sign-flip permutation over all 2^n assignments (requires n <= 16).

    `perm_p_one_sided_pos` is P(mean(s*d) >= obs_mean) under H1 mean > 0 (direction fixed a priori
    as positive; all-positive gives exact 1/2^n = 1/64 at n=6 and two-sided = 2/64).
    `perm_p_two_sided` is P(|mean(s*d)| >= |obs_mean|). std uses sample ddof=1.
    """
    vals = [float(x) for x in diffs]
    n = len(vals)
    if n == 0:
        return {
            "n": 0,
            "mean": 0.0,
            "std_ddof1": 0.0,
            "values": [],
            "perm_p_one_sided_pos": 1.0,
            "perm_p_two_sided": 1.0,
            "n_permutations": 0,
        }
    if n > 16:
        raise ValueError(f"exact sign-flip enumeration capped at n<=16, got {n}")
    arr = np.asarray(vals, dtype=np.float64)
    obs_mean = float(np.mean(arr))
    signs = np.asarray(list(itertools.product((1.0, -1.0), repeat=n)), dtype=np.float64)
    means = (signs * arr[None, :]).mean(axis=1)
    p_pos = float(np.mean(means >= obs_mean - 1e-15))
    p_two = float(np.mean(np.abs(means) >= abs(obs_mean) - 1e-15))
    return {
        "n": int(n),
        "mean": obs_mean,
        "std_ddof1": float(statistics.stdev(vals)) if n >= 2 else 0.0,
        "values": vals,
        "perm_p_one_sided_pos": p_pos,
        "perm_p_two_sided": p_two,
        "n_permutations": int(len(signs)),
    }


def mean_sd_summary(values_by_seed: dict[int, float]) -> dict[str, Any]:
    seeds = sorted(int(s) for s in values_by_seed.keys())
    vals = [float(values_by_seed[s]) for s in seeds]
    n = len(vals)
    mean = float(np.mean(vals)) if n else 0.0
    sd = float(statistics.stdev(vals)) if n >= 2 else 0.0
    return {
        "n_seeds": int(n),
        "seeds": seeds,
        "mean": mean,
        "std_ddof1": sd,
        "min": float(min(vals)) if vals else 0.0,
        "max": float(max(vals)) if vals else 0.0,
        "values_by_seed": {str(s): float(values_by_seed[s]) for s in seeds},
    }


def eval_step3_long_stability(life: dict[str, Any], condition: str, expected_ticks: int) -> dict[str, Any]:
    s_min = float(life["s_min_bound"])
    s_max = float(life["s_max_ampa"])
    sa_means = [float(x) for x in life["window_s_ampa_means"]]
    e_wins = [float(x) for x in life["window_e_rates_hz"]]
    checks = {
        "nonfinite_ok": bool(life["nonfinite_ok"]),
        "not_diverged": bool(not life["diverged"]),
        "lifetime_step_end_matches_target": bool(int(life["lifetime_step_end"]) == int(expected_ticks)),
        "zero_episodic_resets": bool(int(life["n_episodic_resets"]) == 0),
        "mean_e_rate_overall_in_0_5_to_45": bool(0.5 <= float(life["mean_e_rate_overall"]) <= 45.0),
        "last_window_e_rate_in_0_5_to_45": bool(0.5 <= float(life["last_10k_e_rate_hz"]) <= 45.0),
        "last_to_first_10k_ratio_in_bounds": bool(0.25 <= float(life["last_to_first_10k_e_rate_ratio"]) <= 4.0),
        "s_ampa_window_means_within_bounds_not_saturated": bool(
            len(sa_means) > 0 and all((s_min - 1e-9) <= m < 0.98 * s_max for m in sa_means)
        ),
        "spatial_index_rebuild_count_is_1": bool(int(life["spatial_index_rebuild_count"]) == 1),
        "zero_dense_all_edge_passes": bool(int(life["dense_all_edge_passes_delta"]) == 0),
        "all_window_boundary_invariants_ok": bool(life["all_window_invariants_ok"]),
        "topology_behavior_matches_condition": bool(
            (condition == "weight_only" and life["topology_unchanged"])
            or (condition == "weight_plus_structure" and life["topology_changed_during_life"])
        ),
    }
    return {
        "passed": bool(all(checks.values())),
        "checks": checks,
        "window_e_rate_min_hz": float(min(e_wins)) if e_wins else 0.0,
        "window_e_rate_max_hz": float(max(e_wins)) if e_wins else 0.0,
        "n_windows_above_45hz": int(sum(1 for r in e_wins if r > 45.0)),
    }


def row_mechanical_checks(row: dict[str, Any]) -> dict[str, bool]:
    """Pure per-row mechanical checks from worker row fields only."""
    if row.get("error"):
        return {"no_worker_error": False}
    cond = str(row["condition"])
    life = row["life"]
    env = row["env"]
    w = row["weights"]
    stc = row["structural_cfg"]
    caps = row["structural_caps"]
    st = row["structure"]
    lg = row["logging"]
    pr = row["probe"]
    ra = row["resume_audit"]
    T_exp = int(row["expected_T_ticks"])
    interval = int(stc["interval_ticks"])
    start_tick = int(stc["start_tick"])
    exp_invoked = len(expected_rewire_ticks(T_exp, interval, start_tick))

    checks: dict[str, bool] = {
        "no_worker_error": True,
        "condition_valid": cond in STEP3_CONDITIONS,
        "lifetime_step_exact_and_monotonic": bool(
            int(life["lifetime_step_end"]) == T_exp
            and int(life["lifetime_step_end"]) - int(life["lifetime_step_start"]) == T_exp
            and life["lifetime_monotonic"]
            and life["ticks_stepped_total"] == T_exp
        ),
        "zero_episodic_resets_and_not_diverged": bool(int(life["n_episodic_resets"]) == 0 and not life["diverged"]),
        "life_and_probe_nonfinite_ok": bool(life["nonfinite_ok"] and pr["nonfinite_ok"] and pr["weights_frozen_bitwise"] and pr["canonical_unchanged_all"]),
        "probe_leaves_canonical_organism_bitwise_untouched": bool(
            pr.get("canonical_organism_physics_sha_unchanged_by_probe") and row.get("canonical_physics_unchanged_by_probe")
        ),
        "rule_and_input_diet_A_clean": bool(
            env["rule_class"] == "InstrumentedMechanisticRule"
            and int(env["rule_parameters_count"]) == 0
            and int(env["K_latent"]) == 0
            and env["mechanisms_all_false"]
            and float(env["bptt_horizon_ms"]) == 0.0
        ),
        "spatial_index_rebuild_once": bool(int(env["spatial_index_rebuild_count"]) == 1),
        "zero_dense_all_edge_passes": bool(int(env["dense_all_edge_passes_delta"]) == 0),
        "logger_accounting_and_caps_ok": bool(
            lg["logger_accounting_identity_ok"]
            and lg["logger_newline_accounting_exact"]
            and lg["logger_retained_file_cap_ok"]
            and lg["logger_byte_cap_bound_ok"]
        ),
        "window_boundary_invariants_all_ok": bool(
            life["all_window_invariants_ok"]
            and len(life["windows"]) == int(math.ceil(float(row["expected_T_ticks"]) / float(row["window_ticks"])))
        ),
        "rng_bg_state_recorded": bool(len(env["rng_bg_state_sha_end"]) == 64),
    }

    if cond == "no_learning":
        checks.update(
            {
                "no_learning_weights_bitwise_unchanged": bool(
                    w["s_ampa_unchanged_bitwise"] and w["s_nmda_unchanged_bitwise"] and w["s_gaba_unchanged_bitwise"]
                ),
                "no_learning_edges_bitwise_unchanged": bool(
                    w["edge_src_unchanged_bitwise"] and w["edge_dst_unchanged_bitwise"] and w["edge_delay_unchanged_bitwise"]
                    and env["topology_unchanged"]
                ),
                "no_learning_no_structural_activity": bool(
                    st["synapses_created_total"] == 0
                    and st["synapses_pruned_total"] == 0
                    and st["n_structural_ticks_invoked"] == 0
                    and st["len_structural_event_history"] == 0
                    and int(env["synapses_revision_delta"]) == 0
                ),
                "rng_struct_untouched": bool(row["rng"]["rng_struct_unchanged"]),
            }
        )
    elif cond == "weight_only":
        checks.update(
            {
                "weight_only_edges_bitwise_unchanged": bool(
                    w["edge_src_unchanged_bitwise"] and w["edge_dst_unchanged_bitwise"] and w["edge_delay_unchanged_bitwise"]
                    and env["topology_unchanged"] and w["edge_len_unchanged_bitwise"]
                ),
                "weight_only_weights_changed": bool(w["s_ampa_changed_bitwise"] and int(w["s_ampa_n_changed"]) > 0 and not w["s_ampa_unchanged_bitwise"]),
                "weight_only_no_structural_activity": bool(
                    st["synapses_created_total"] == 0
                    and st["synapses_pruned_total"] == 0
                    and st["n_structural_ticks_invoked"] == 0
                    and st["len_structural_event_history"] == 0
                    and int(env["synapses_revision_delta"]) == 0
                    and int(life["explicit_bulk_materializations_delta"]) == 0
                ),
                "rng_struct_untouched": bool(row["rng"]["rng_struct_unchanged"]),
            }
        )
    elif cond == "weight_plus_structure":
        hist = st["structural_history"]
        per_ev_ok = True
        per_ev_cap_details_ok = True
        for h in hist:
            sum_pr = int(sum(int(v) for v in h["pruned_by_cause"].values()))
            sum_bo = int(sum(int(v) for v in h["born_by_cause"].values()))
            ev_local_ok = (
                h["post_event_invariants_ok"]
                and all(bool(v) for v in h["post_event_checks"].values())
                and h["accounting_identity_ok"]
                and h["removed_minus_added_net_check"]
                and sum_pr == int(h["n_pruned"])
                and sum_bo == int(h["n_born"])
                and int(h["E_before"]) - int(h["n_pruned"]) + int(h["n_born"]) == int(h["E_after"])
            )
            per_ev_ok = per_ev_ok and ev_local_ok
            cap_ok = (
                int(h["candidates_evaluated"]) <= int(stc["max_candidates_per_update"])
                and int(h["n_born"]) <= int(st_cfg_birth_cap(stc))
                and int(h["born_candidates_accepted_pre_budget"]) <= int(st_cfg_birth_cap(stc))
                and int(h["n_pruned_natural"]) <= int(stc["max_prune_natural_per_event"])
                and int(h["E_after"]) <= int(caps["max_synapses_cap"])
                and int(h["max_in_deg"]) <= int(caps["max_in_degree_cap"])
                and int(h["max_out_deg"]) <= int(caps["max_out_degree_cap"])
                and float(h["total_wiring_length_um"]) <= float(caps["max_wiring_length_um_cap"]) + 1e-6
            )
            per_ev_cap_details_ok = per_ev_cap_details_ok and cap_ok

        totals_cause_ok = (
            sum(int(v) for v in st["born_by_cause_total"].values()) == int(st["synapses_created_total"])
            and sum(int(v) for v in st["pruned_by_cause_total"].values()) == int(st["synapses_pruned_total"])
            and st["cause_sums_match_totals"]
            and all(int(v) >= 0 for v in st["born_by_cause_total"].values())
            and all(int(v) >= 0 for v in st["pruned_by_cause_total"].values())
        )

        checks.update(
            {
                "wps_rewired_gross_births_and_prunes": bool(
                    int(st["synapses_created_total"]) > 0
                    and int(st["synapses_pruned_total"]) > 0
                    and int(env["synapses_revision_delta"]) > 0
                    and life["topology_changed_during_life"]
                ),
                "wps_expected_rewire_ticks_all_invoked_no_drop": bool(
                    int(st["n_structural_ticks_invoked"]) == exp_invoked
                    and int(st["len_structural_event_history"]) == exp_invoked
                    and int(st["history_entries_dropped_total"]) == 0
                    and int(life["explicit_bulk_materializations_delta"]) == exp_invoked
                ),
                "wps_per_event_accounting_and_post_invariants_ok": bool(per_ev_ok and st["all_post_event_invariants_ok_cum"]),
                "wps_per_event_caps_never_exceeded": bool(
                    per_ev_cap_details_ok
                    and int(st["max_candidates_per_event_observed"]) <= int(stc["max_candidates_per_update"])
                    and int(st["max_born_per_event_observed"]) <= int(st_cfg_birth_cap(stc))
                    and int(st["max_natural_pruned_per_event_observed"]) <= int(stc["max_prune_natural_per_event"])
                ),
                "wps_cause_tables_complete_and_sum_exact": bool(
                    totals_cause_ok
                    and set(st["born_by_cause_total"].keys()) == set(BIRTH_CAUSES)
                    and set(st["pruned_by_cause_total"].keys()) == set(PRUNE_CAUSES)
                ),
                "wps_rng_struct_consumed": bool(not row["rng"]["rng_struct_unchanged"]),
                "wps_resume_audit_all_bitwise_and_extra_equal": bool(
                    ra.get("applicable") and ra.get("all_bitwise_and_extra_equal")
                ),
                "wps_common_pair_and_newborn_weight_stats_finite": bool(
                    np.isfinite(float(w["s_ampa_mean_abs_ds_common"]))
                    and float(w["s_ampa_mean_abs_ds_common"]) >= 0.0
                    and int(w["n_common_surviving"]) >= 0
                    and int(w["n_newborn_at_end"]) >= 0
                    and np.isfinite(float(w["s_ampa_end_mean"]))
                ),
            }
        )
        _ = (INVARIANT_PRUNE_CAUSES, NATURAL_PRUNE_CAUSES, BUDGET_PRUNE_CAUSES, DEFAULT_STRUCTURAL_CAPS)
    return checks


def st_cfg_birth_cap(stc: dict[str, Any]) -> int:
    return int(stc["max_birth_per_event"])


def summarize_main_condition(cond_rows: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    by_seed = {int(r["seed"]): r for r in cond_rows if str(r["role"]) == "main"}
    use_seeds = sorted(s for s in seeds if s in by_seed)
    ordered = [by_seed[s] for s in use_seeds]

    def col(path: str) -> dict[str, Any]:
        parts = path.split(".")

        def get1(d: Any) -> Any:
            cur = d
            for p in parts:
                cur = cur[p]
            return cur

        return mean_sd_summary({int(r["seed"]): float(get1(r)) for r in ordered})

    metrics = [
        "probe.o_anticip_diff_hz",
        "probe.o_ro_diff_hz",
        "probe.ridge_acc",
        "probe.ridge_ci95_low",
        "probe.mean_e_rate_hz",
        "probe.mean_o_ro_rate_hz",
        "probe.ind_o_anticip_diff_hz",
        "probe.ind_o_ro_diff_hz",
        "probe.ind_ridge_accuracy",
        "probe.s_ampa_mean",
        "life.mean_e_rate_overall",
        "weights.s_ampa_end_mean",
        "structure.synapses_created_total",
        "structure.synapses_pruned_total",
        "weights.total_wiring_length_um_end",
        "weights.mean_wiring_length_um_end",
        "weights.in_degree_mean_end",
        "weights.in_degree_std_end",
        "weights.in_degree_max_end",
        "weights.out_degree_mean_end",
        "weights.out_degree_std_end",
        "weights.out_degree_max_end",
        "weights.n_common_surviving",
        "weights.s_ampa_mean_abs_ds_common",
        "weights.s_ampa_mean_ds_common",
        "weights.s_gaba_mean_abs_ds_common",
        "weights.n_newborn_at_end",
        "weights.mean_s_ampa_newborn_at_end",
        "weights.n_initial_removed_by_end",
        "life.pure_ticks_per_wall_s",
        "life.rss_mb_max_observed",
        "life.structural_wall_ms_total",
        "life.structural_wall_ms_max",
        "life.edge_materialization_fraction_of_edge_ticks",
    ]
    out: dict[str, Any] = {"n_seeds": len(use_seeds), "seeds": use_seeds, "metrics": {}}
    for m in metrics:
        try:
            out["metrics"][m] = col(m)
        except KeyError:
            continue

    out["E_init_by_seed"] = {str(r["seed"]): int(r["structure"]["E_init"]) for r in ordered}
    out["E_end_by_seed"] = {str(r["seed"]): int(r["structure"]["E_end"]) for r in ordered}
    out["E_end_summary"] = mean_sd_summary({int(r["seed"]): float(r["structure"]["E_end"]) for r in ordered})
    out["E_init_value"] = int(ordered[0]["structure"]["E_init"]) if ordered and len({int(r["structure"]["E_init"]) for r in ordered}) == 1 else None

    out["born_by_cause"] = {}
    for c in BIRTH_CAUSES:
        out["born_by_cause"][c] = mean_sd_summary({int(r["seed"]): float(r["structure"]["born_by_cause_total"].get(c, 0)) for r in ordered})
    out["pruned_by_cause"] = {}
    for c in PRUNE_CAUSES:
        out["pruned_by_cause"][c] = mean_sd_summary({int(r["seed"]): float(r["structure"]["pruned_by_cause_total"].get(c, 0)) for r in ordered})

    # Window curves aligned by window index and exact (start_tick, end_tick).
    if ordered:
        n_win = len(ordered[0]["life"]["windows"])
        same_bounds = all(
            [ (int(w["start_tick"]), int(w["end_tick"])) for w in r["life"]["windows"] ]
            == [ (int(w["start_tick"]), int(w["end_tick"])) for w in ordered[0]["life"]["windows"] ]
            for r in ordered
        )
        curves: dict[str, Any] = {"same_window_bounds_all_seeds": bool(same_bounds), "windows": []}
        for wi in range(n_win):
            w0 = ordered[0]["life"]["windows"][wi]
            o_ant_vals = [float(r["life"]["windows"][wi]["o_anticip_diff_hz_online_complete_trials"]) for r in ordered]
            e_vals = [float(r["life"]["windows"][wi]["window_e_rate_hz"]) for r in ordered]
            o_ro_vals = [float(r["life"]["windows"][wi]["o_ro_diff_hz_online_window"]) for r in ordered]
            curves["windows"].append(
                {
                    "window_index": int(wi),
                    "start_tick": int(w0["start_tick"]),
                    "end_tick": int(w0["end_tick"]),
                    "partial_window": bool(w0["partial_window"]),
                    "o_anticip_diff_online_mean": float(np.mean(o_ant_vals)),
                    "o_anticip_diff_online_sd": float(statistics.stdev(o_ant_vals)) if len(o_ant_vals) >= 2 else 0.0,
                    "o_ro_diff_online_window_mean": float(np.mean(o_ro_vals)),
                    "e_rate_mean_hz": float(np.mean(e_vals)),
                    "e_rate_sd_hz": float(statistics.stdev(e_vals)) if len(e_vals) >= 2 else 0.0,
                    "E_mean": float(np.mean([float(r["life"]["windows"][wi]["E"]) for r in ordered])),
                    "mean_born_per_window": float(np.mean([float(r["life"]["windows"][wi]["n_born_in_window"]) for r in ordered])),
                    "mean_pruned_per_window": float(np.mean([float(r["life"]["windows"][wi]["n_pruned_in_window"]) for r in ordered])),
                }
            )
        out["online_window_curves"] = curves

    # Region-pair edge count matrices (mean across seeds) and top changes.
    r_cnt = 6
    init_mat = np.mean(
        np.asarray([np.asarray(r["weights"]["region_pair_edge_counts_init_6x6"], dtype=np.float64) for r in ordered], dtype=np.float64),
        axis=0,
    ) if ordered else np.zeros((r_cnt, r_cnt))
    end_mat = np.mean(
        np.asarray([np.asarray(r["weights"]["region_pair_edge_counts_end_6x6"], dtype=np.float64) for r in ordered], dtype=np.float64),
        axis=0,
    ) if ordered else np.zeros((r_cnt, r_cnt))
    d_mat = end_mat - init_mat
    flat_changes = []
    region_names = list(ordered[0]["region_names"]) if ordered and "region_names" in ordered[0] else ["sens", "assc", "outp", "vis2", "subc", "cerb"]
    for rs in range(r_cnt):
        for rd in range(r_cnt):
            flat_changes.append((float(d_mat[rs, rd]), int(rs), int(rd)))
    inc_sorted = sorted(flat_changes, key=lambda x: (-x[0], x[1], x[2]))
    dec_sorted = sorted(flat_changes, key=lambda x: (x[0], x[1], x[2]))
    out["region_pair_connectivity"] = {
        "region_names": region_names,
        "mean_edge_count_init_6x6": init_mat.tolist(),
        "mean_edge_count_end_6x6": end_mat.tolist(),
        "mean_edge_count_delta_6x6": d_mat.tolist(),
        "top5_increased": [
            {"src_region": region_names[rs], "dst_region": region_names[rd], "mean_delta_edges": d, "src_region_idx": rs, "dst_region_idx": rd}
            for d, rs, rd in inc_sorted[:5]
        ],
        "top5_decreased": [
            {"src_region": region_names[rs], "dst_region": region_names[rd], "mean_delta_edges": d, "src_region_idx": rs, "dst_region_idx": rd}
            for d, rs, rd in dec_sorted[:5]
            if d < 0
        ],
    }
    return out


def build_paired_contrasts(main_rows: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    by_pair = {(int(r["seed"]), str(r["condition"])): r for r in main_rows if str(r["role"]) == "main"}
    contrasts: dict[str, Any] = {}
    metric_getters: list[tuple[str, Callable[[dict[str, Any]], float]]] = [
        ("probe.o_anticip_diff_hz", lambda r: float(r["probe"]["o_anticip_diff_hz"])),
        ("probe.o_ro_diff_hz", lambda r: float(r["probe"]["o_ro_diff_hz"])),
        ("probe.ridge_acc", lambda r: float(r["probe"]["ridge_acc"])),
        ("probe.mean_e_rate_hz", lambda r: float(r["probe"]["mean_e_rate_hz"])),
        ("probe.mean_o_ro_rate_hz", lambda r: float(r["probe"]["mean_o_ro_rate_hz"])),
        ("probe.ind_o_anticip_diff_hz", lambda r: float(r["probe"]["ind_o_anticip_diff_hz"]) if r["probe"]["ind_o_anticip_diff_hz"] is not None else 0.0),
        ("probe.ind_o_ro_diff_hz", lambda r: float(r["probe"]["ind_o_ro_diff_hz"]) if r["probe"]["ind_o_ro_diff_hz"] is not None else 0.0),
        ("probe.ind_ridge_accuracy", lambda r: float(r["probe"]["ind_ridge_accuracy"]) if r["probe"]["ind_ridge_accuracy"] is not None else 0.0),
        ("weights.s_ampa_end_mean", lambda r: float(r["weights"]["s_ampa_end_mean"])),
        ("weights.s_ampa_mean_abs_ds_common", lambda r: float(r["weights"]["s_ampa_mean_abs_ds_common"])),
        ("structure.synapses_created_total", lambda r: float(r["structure"]["synapses_created_total"])),
        ("structure.synapses_pruned_total", lambda r: float(r["structure"]["synapses_pruned_total"])),
    ]
    pairs = [
        ("weight_plus_structure", "weight_only"),
        ("weight_plus_structure", "no_learning"),
        ("weight_only", "no_learning"),
    ]
    for ca, cb in pairs:
        label = f"{ca} - {cb}"
        use_seeds = [int(s) for s in sorted(seeds) if (int(s), ca) in by_pair and (int(s), cb) in by_pair]
        m_out = {}
        for mname, getter in metric_getters:
            diffs = [float(getter(by_pair[(s, ca)])) - float(getter(by_pair[(s, cb)])) for s in use_seeds]
            m_out[mname] = exact_signflip_perm_p(diffs)
        contrasts[label] = {"n_paired_seeds": len(use_seeds), "seeds": use_seeds, "metrics": m_out}
    contrasts["interpretation_note"] = (
        "All Step 3 contrasts are descriptive multi-seed comparisons with exact sign-flip permutation p "
        "(2^n enumerated; n=6 -> 64 assignments). Advancing Step 3 never requires weight_plus_structure to outperform weight_only."
    )
    return contrasts


def summarize_extensions(ext_rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in ext_rows:
        cond = str(r["condition"])
        life = r["life"]
        stab = eval_step3_long_stability(
            {
                **life,
                "spatial_index_rebuild_count": int(r["env"]["spatial_index_rebuild_count"]),
                "dense_all_edge_passes_delta": int(r["env"]["dense_all_edge_passes_delta"]),
            },
            cond,
            int(r["expected_T_ticks"]),
        )
        out[cond] = {
            "seed": int(r["seed"]),
            "lifetime_step_end": int(life["lifetime_step_end"]),
            "condition": cond,
            "long_stability": stab,
            "mean_e_rate_overall": float(life["mean_e_rate_overall"]),
            "first_10k_e_rate_hz": float(life["first_10k_e_rate_hz"]),
            "last_10k_e_rate_hz": float(life["last_10k_e_rate_hz"]),
            "last_to_first_10k_e_rate_ratio": float(life["last_to_first_10k_e_rate_ratio"]),
            "window_e_rates_hz": [float(x) for x in life["window_e_rates_hz"]],
            "window_s_ampa_means": [float(x) for x in life["window_s_ampa_means"]],
            "probe": r["probe"],
            "E_init": int(r["structure"]["E_init"]),
            "E_end": int(r["structure"]["E_end"]),
            "synapses_created_total": int(r["structure"]["synapses_created_total"]),
            "synapses_pruned_total": int(r["structure"]["synapses_pruned_total"]),
            "born_by_cause_total": r["structure"]["born_by_cause_total"],
            "pruned_by_cause_total": r["structure"]["pruned_by_cause_total"],
            "pruned_by_cause_totals_sum": int(sum(int(v) for v in r["structure"]["pruned_by_cause_total"].values())),
            "pure_ticks_per_wall_s": float(life["pure_ticks_per_wall_s"]),
            "rss_mb_max_observed": float(life["rss_mb_max_observed"]),
            "structural_wall_ms_mean": float(life["structural_wall_ms_mean"]),
            "structural_wall_ms_max": float(life["structural_wall_ms_max"]),
            "row_mechanical_pass": bool(all(row_mechanical_checks(r).values())),
        }
    return out


def eval_step3_engineering_gate(
    main_rows: list[dict[str, Any]],
    ext_rows: list[dict[str, Any]],
    viewer_block: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Pure mechanical Step 3 gate. Never requires wps > wo on any metric.

    `meta` required keys (all computed outside and passed explicitly so pure tests inject them):
      expected_seeds, expected_cfg_sha, expected_topology_sha_initial, smoke_mode, is_official,
      pool_code_versions (list), git_head_at_pool, clean_working_tree_at_pool,
      freeze_all_pins_ok, manifests_valid, contains_forbidden_is_none.
    """
    smoke = bool(meta["smoke_mode"])
    exp_seeds = [int(s) for s in meta["expected_seeds"]]
    conds = set(STEP3_CONDITIONS)

    got_main_pairs = [(int(r["seed"]), str(r["condition"])) for r in main_rows if str(r.get("role")) == "main" and not r.get("error")]
    exp_main_pairs = [(s, c) for s in exp_seeds for c in sorted(conds)]
    main_exact_set = sorted(got_main_pairs) == sorted(exp_main_pairs) and len(got_main_pairs) == len(set(got_main_pairs))

    got_ext_conds = sorted(str(r["condition"]) for r in ext_rows if str(r.get("role")) == "extension" and not r.get("error"))
    exp_ext_conds = sorted(["weight_only", "weight_plus_structure"])
    if smoke:
        ext_ok = (len(ext_rows) == 0) or (len(ext_rows) == 2 and got_ext_conds == exp_ext_conds)
    else:
        ext_ok = got_ext_conds == exp_ext_conds and len(ext_rows) == 2 and all(int(r["seed"]) == exp_seeds[0] for r in ext_rows)

    all_rows = list(main_rows) + list(ext_rows)
    per_row_checks = {f"{r.get('role')}_{r.get('condition')}_{r.get('seed')}": row_mechanical_checks(r) for r in all_rows}
    all_row_checks_true = bool(all_rows) and all(all(d.values()) for d in per_row_checks.values())

    init_pair_ok = True
    schedule_pair_ok = True
    rng_bg_pair_ok = True
    for s in exp_seeds:
        sub = [r for r in main_rows if int(r.get("seed", -1)) == int(s) and not r.get("error")]
        if len(sub) != len(STEP3_CONDITIONS):
            init_pair_ok = False
            schedule_pair_ok = False
            rng_bg_pair_ok = False
            continue
        if len({r["env"]["initial_physics_sha256"] for r in sub}) != 1:
            init_pair_ok = False
        if len({r["env"]["topology_sha256_initial"] for r in sub}) != 1:
            init_pair_ok = False
        if len({r["env"]["init_s_ampa_sha256"] for r in sub}) != 1:
            init_pair_ok = False
        if not (smoke or str(sub[0]["env"]["topology_sha256_initial"]) == str(meta["expected_topology_sha_initial"])):
            init_pair_ok = False
        if not (smoke or all(str(r.get("config_sha256")) == str(meta["expected_cfg_sha"]) for r in sub)):
            init_pair_ok = False
        if len({r["env"]["m_env_per_tick_sha256"] for r in sub}) != 1 or len({r["env"]["trial_schedule_sha256"] for r in sub}) != 1:
            schedule_pair_ok = False
        if len({r["env"]["rng_bg_state_sha_end"] for r in sub}) != 1:
            rng_bg_pair_ok = False

    pcvs = [str(v) for v in meta.get("pool_code_versions", [])]
    row_cv = [str(r.get("code_version")) for r in all_rows if r.get("code_version") is not None]
    code_ver_ok = bool(pcvs) and len(set(pcvs)) == 1 and len(set(row_cv)) == 1 and set(pcvs) == set(row_cv)
    if not smoke:
        code_ver_ok = code_ver_ok and all(cv == str(meta.get("git_head_at_pool")) for cv in row_cv)
        code_ver_ok = code_ver_ok and bool(meta.get("clean_working_tree_at_pool")) and bool(meta.get("is_official")) and bool(viewer_block.get("is_official", True))

    stab_ext_ok = True
    if smoke:
        stab_ext_ok = True
    else:
        ext_by_c = {str(r["condition"]): r for r in ext_rows}
        stab_ext_ok = all(
            c in ext_by_c and summarize_extensions([ext_by_c[c]])[c]["long_stability"]["passed"]
            for c in ("weight_only", "weight_plus_structure")
        )

    env_clean = all(
        r.get("env", {}).get("mechanisms_all_false")
        and int(r.get("env", {}).get("K_latent", -1)) == 0
        and int(r.get("env", {}).get("rule_parameters_count", -1)) == 0
        and float(r.get("env", {}).get("bptt_horizon_ms", -1.0)) == 0.0
        for r in all_rows
    )

    checks = {
        "main_rows_exact_condition_seed_set_no_duplicates_no_errors": bool(main_exact_set and all(not r.get("error") for r in all_rows)),
        "extension_rows_exact_for_mode": bool(ext_ok),
        "all_per_row_mechanical_checks_true": bool(all_row_checks_true),
        "initial_physics_and_topology_and_s_ampa_pairing_all_ok": bool(init_pair_ok),
        "task_m_env_and_trial_schedule_pairing_all_ok": bool(schedule_pair_ok),
        "rng_bg_end_state_identical_across_conditions_per_seed": bool(rng_bg_pair_ok),
        "single_clean_code_version_across_pool_and_git_head": bool(code_ver_ok),
        "longrun_extensions_stability_pass": bool(stab_ext_ok),
        "viewer_live_rewiring_pass": bool(viewer_block.get("all_passed") and viewer_block.get("checks") and all(bool(x.get("passed")) for x in viewer_block["checks"])),
        "a_only_mechanisms_false_K0_zero_rule_params_bptt0": bool(env_clean),
        "r1_structural_birth_admission_not_used_as_evidence": bool(meta.get("r1_admission_evidence_flag_false", True)),
        "freezes_all_pins_ok": bool(meta.get("freeze_all_pins_ok", False)),
        "manifests_all_valid": bool(meta.get("manifests_valid", False)),
        "forbidden_phrases_absent": bool(meta.get("contains_forbidden_is_none", False)),
    }
    failed = [k for k, v in checks.items() if not v]
    return {
        "step3_advance_gate_pass": bool(len(failed) == 0),
        "step3_engineering_gate_pass": bool(len(failed) == 0),
        "checks": checks,
        "failed_checks": failed,
        "per_row_check_failures": {
            k: [ck for ck, ok in v.items() if not ok] for k, v in per_row_checks.items() if not all(v.values())
        },
        "requires_wps_outperformance_of_wo": False,
        "full_pytest_verification_note": (
            "Gate booleans above cover all mechanical run/viewer/pairing/resume/logging/freeze/manifest criteria computed from "
            "persisted rows. Full combined pytest is run separately on clean committed code before and after official runs; "
            "exact pass counts and commit SHAs are recorded in docs/A3D_MAINLINE_STEP_RESULTS.md and Step 3 docs closeout, and "
            "asserted by committed-artifact integrity tests."
        ),
    }


def build_step3_manifests(
    summary_probe: dict[str, Any],
    rows: list[dict[str, Any]],
    seeds: list[int],
    code_version_str: str,
    is_official: bool,
    comparison_type: str = "unmatched_prediction",
) -> list[dict[str, Any]]:
    from types import SimpleNamespace

    rule_stub = SimpleNamespace(
        arm="A",
        mechanism_origin="mechanistic_teacher",
        training_signal="none_mechanistic_local_equations",
    )
    manifests: list[dict[str, Any]] = []
    sample_cfg = A3DConfig.from_dict(rows[0]["a3d_config_dict"]) if rows and "a3d_config_dict" in rows[0] else A3DConfig()
    conv = {
        "step3_advance_gate_scope": "mechanical_engineering_not_outperformance",
        "descriptive_summary_present": bool(summary_probe),
        "n_main_rows": sum(1 for r in rows if r.get("role") == "main"),
    }
    causal = {
        "paired_runtime_condition_controls": list(STEP3_CONDITIONS),
        "weight_plus_structure_vs_weight_only_toggle_pair": True,
        "branch_lesion_causal_claims_in_step3": False,
    }
    base_seed = int(seeds[0]) if seeds else int(STEP3_LIFE_SEEDS[0])
    m_all = build_base_manifest(
        build_mc_config(sample_cfg, organism_seed=base_seed),
        rule_stub,
        seed=base_seed,
        code_version=str(code_version_str),
        comparison_type=comparison_type,
        convergence_evidence=conv,
        causal_ablation_evidence=causal,
        extra={
            "bptt_horizon_ms": 0.0,
            "step": 3,
            "is_official": bool(is_official),
            "step3_seeds": [int(s) for s in seeds],
            "a_mechanistic_rule_note": "MechanisticRule via InstrumentedMechanisticRule; zero learned f_theta parameters; never emergent plasticity",
            "r1_structural_birth_admission_used_as_evidence": False,
        },
    )
    manifests.append(validate_manifest(m_all))
    for s in [int(x) for x in seeds]:
        mc = build_mc_config(sample_cfg, organism_seed=int(s))
        ms = build_base_manifest(
            mc,
            rule_stub,
            seed=int(s),
            code_version=str(code_version_str),
            comparison_type=comparison_type,
            convergence_evidence={"per_seed_rows_present": True, "armA_mechanistic_life": True},
            causal_ablation_evidence={"paired_no_learning_and_weight_only_controls": True, "no_lesion_intervention_claim_in_step3": True},
            extra={
                "bptt_horizon_ms": 0.0,
                "step": 3,
                "is_official": bool(is_official),
                "r1_structural_birth_admission_used_as_evidence": False,
            },
        )
        manifests.append(validate_manifest(ms))
    return manifests


def assemble_step3_summary(
    raw_rows: list[dict[str, Any]],
    viewer_block: dict[str, Any],
    run_meta: dict[str, Any],
    freeze_all_pins_ok: bool,
    assembly_code_version: str,
) -> dict[str, Any]:
    """Pure assembly of official (or smoke) summary dict from persisted worker rows + viewer JSON.

    Never simulates; caller verifies raw JSONL SHA against `part_run_done.json` before calling.
    """
    main_rows = [r for r in raw_rows if str(r.get("role")) == "main"]
    ext_rows = [r for r in raw_rows if str(r.get("role")) == "extension"]
    smoke = bool(run_meta.get("smoke_mode", False))
    expected_seeds = [int(s) for s in run_meta.get("expected_seeds", STEP3_LIFE_SEEDS)]
    exp_main_T = int(run_meta.get("main_T_ticks", STEP3_MAIN_TICKS))

    main_summaries = {}
    for c in STEP3_CONDITIONS:
        sub = [r for r in main_rows if str(r.get("condition")) == c and not r.get("error")]
        main_summaries[c] = summarize_main_condition(sub, expected_seeds) if sub else {"n_seeds": 0}

    contrasts = build_paired_contrasts(main_rows, expected_seeds)
    ext_summary = summarize_extensions(ext_rows) if ext_rows else {}

    valid_main_seeds = sorted(
        s for s in expected_seeds
        if all(any(int(r.get("seed", -1)) == s and str(r.get("condition")) == c and not r.get("error") for r in main_rows) for c in STEP3_CONDITIONS)
    )
    manifests = build_step3_manifests(
        {"main_conditions": list(main_summaries.keys())},
        raw_rows,
        valid_main_seeds if valid_main_seeds else expected_seeds,
        code_version_str=str(run_meta.get("git_head_at_pool") or (run_meta.get("pool_code_versions") or [assembly_code_version])[0]),
        is_official=bool(run_meta.get("is_official", True)),
    )
    manifest_errors: list[str] = []
    for m in manifests:
        try:
            validate_manifest(m)
        except Exception as exc:
            manifest_errors.append(str(exc))

    # Build gate meta preliminarily; contains_forbidden checked on assembled body below too.
    gate_meta = {
        "expected_seeds": expected_seeds,
        "expected_cfg_sha": str(run_meta.get("expected_cfg_sha", "")),
        "expected_topology_sha_initial": str(run_meta.get("expected_topology_sha_initial", "")),
        "smoke_mode": smoke,
        "is_official": bool(run_meta.get("is_official", True)),
        "pool_code_versions": list(run_meta.get("pool_code_versions", [])),
        "git_head_at_pool": str(run_meta.get("git_head_at_pool", "")),
        "clean_working_tree_at_pool": bool(run_meta.get("clean_working_tree_at_pool", False)),
        "freeze_all_pins_ok": bool(freeze_all_pins_ok),
        "manifests_valid": (len(manifest_errors) == 0),
        "contains_forbidden_is_none": True,  # verified on final doc below (recomputed and asserted)
        "r1_admission_evidence_flag_false": True,
    }

    mc_for_meta = build_mc_config(
        A3DConfig.from_dict(raw_rows[0]["a3d_config_dict"]) if raw_rows and "a3d_config_dict" in raw_rows[0] else A3DConfig(),
        organism_seed=int(expected_seeds[0]) if expected_seeds else int(STEP3_LIFE_SEEDS[0]),
    )
    body: dict[str, Any] = {
        "artifact": "mc_a3d_step3_rewiring" if not smoke else "mc_a3d_step3_smoke_summary",
        "step": 3,
        "is_official": bool(run_meta.get("is_official", True)),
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
        "seeds": [int(s) for s in expected_seeds],
        "main_T_ticks": exp_main_T,
        "structural_config_sha256_expected": run_meta.get("expected_cfg_sha"),
        "step3_frozen_yaml_path": run_meta.get("step3_yaml_path", "configs/microcircuit/a3d_structural_4k.yaml"),
        "topology_sha256_expected": run_meta.get("expected_topology_sha_initial"),
        "cap_defaults": dict(DEFAULT_STRUCTURAL_CAPS),
        "condition_summaries": main_summaries,
        "paired_contrasts_descriptive": contrasts,
        "longrun_extensions": ext_summary,
        "viewer_live_rewiring": viewer_block,
        "summary_manifests": manifests,
        "manifest_validation_errors": manifest_errors,
        "assembly_provenance": {
            "no_simulation_rerun_in_assembly": True,
            "assembly_code_version": str(assembly_code_version),
            "pool_code_versions": list(run_meta.get("pool_code_versions", [])),
            "pool_wall_time_sec": run_meta.get("pool_wall_time_sec"),
            "git_head_at_pool": run_meta.get("git_head_at_pool"),
            "raw_jsonl_sha256": run_meta.get("raw_jsonl_sha256"),
            "raw_row_count": len(raw_rows),
            "viewer_json_source": run_meta.get("viewer_json_source"),
        },
        "freeze_all_pins_ok": bool(freeze_all_pins_ok),
        "manifests_all_valid": (len(manifest_errors) == 0),
    }

    gate = eval_step3_engineering_gate(main_rows, ext_rows, viewer_block, gate_meta)
    body["step3_advance_gate_pass"] = bool(gate["step3_advance_gate_pass"])
    body["step3_engineering_gate_pass"] = bool(gate["step3_engineering_gate_pass"])
    body["step3_advance_gate_checks"] = gate["checks"]
    body["step3_advance_gate_failed_checks"] = gate["failed_checks"]
    body["step3_per_row_check_failures"] = gate["per_row_check_failures"]
    body["step3_gate_requires_wps_outperformance"] = False
    body["full_pytest_verification_note"] = gate["full_pytest_verification_note"]

    bad = _contains_forbidden(body)
    if bad is not None:
        raise ValueError(f"assembled Step 3 summary contains forbidden phrase: {bad!r}")
    body["forbidden_phrases_absent"] = True
    # Re-run pure gate with verified forbidden flag so all gate checks reflect verified state.
    gate_meta["contains_forbidden_is_none"] = True
    gate2 = eval_step3_engineering_gate(main_rows, ext_rows, viewer_block, gate_meta)
    body["step3_advance_gate_pass"] = bool(gate2["step3_advance_gate_pass"])
    body["step3_engineering_gate_pass"] = bool(gate2["step3_engineering_gate_pass"])
    body["step3_advance_gate_checks"] = gate2["checks"]
    body["step3_advance_gate_failed_checks"] = gate2["failed_checks"]
    assert _contains_forbidden(body) is None
    return body
