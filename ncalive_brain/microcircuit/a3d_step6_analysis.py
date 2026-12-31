"""Pure Step 6 lesion and recovery analysis, gates, and manifests (arm A, fixed somas).

No simulation here. Lesion/intervention claims are tagged in_silico_model_reliance_only with
ceiling algorithmic_level_only. Functional recovery uses ONLY frozen-clone task behaviour probes
(o_ro_diff_hz and ridge o_preout_bins accuracy on 777 and ind); raw firing rates reported alongside
but never used as the recovery criterion.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any

import numpy as np

from ncalive_brain.microcircuit.a3d_causal_select import (
    det_seed,
    select_random_edges_exact,
    sustained_recovery_from_checkpoints,
)
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config
from ncalive_brain.microcircuit.a3d_edge_accounting import pair_keys
from ncalive_brain.microcircuit.a3d_hashes import assert_no_dense_node_pair_tensors
from ncalive_brain.microcircuit.a3d_step3_analysis import exact_signflip_perm_p, mean_sd_summary
from ncalive_brain.microcircuit.provenance import _contains_forbidden, build_base_manifest, validate_manifest

LESION_CLASSES_3 = ("random_control", "targeted_pathway", "regional_or_assembly")
RECOVERY_ARMS_3 = ("no_learning", "weight_only", "weight_plus_structure")


def _f(x: Any) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"non-finite float in Step 6 summary: {v}")
    return v


def build_lesion_target_sets(
    src: np.ndarray,
    dst: np.ndarray,
    n: int,
    region_idx: np.ndarray,
    o_ids: np.ndarray,
    patch_a_ids: np.ndarray,
    n_cut: int,
    seed: int,
    regional_src_region_index: int = 0,
    master_seed: int = 60_000_006,
) -> dict[str, Any]:
    """Three exact-`n_cut` synaptic-edge lesion sets drawn uniformly from matched pools inside common pool P (dst in O).

    - random_control: uniform from P (all synapses into O).
    - targeted_pathway: uniform from P_path = synapses in P with src in patchA (A cue-set-0 sensory patches).
    - regional_or_assembly: uniform from P_reg = synapses in P with src in regional source region (`regional_src_region_index`, default 0 = `sens` sensory-input region).
    All three are subsets of P, exact integer `n_cut` identical across classes and seeds, fixed somas.
    """
    n = int(n)
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    ri = np.asarray(region_idx, dtype=np.int64).reshape(-1)
    nc = int(n_cut)
    if nc < 1:
        raise ValueError("n_cut must be >= 1")

    o_mask = np.zeros(n, dtype=bool)
    o_mask[np.asarray(o_ids, dtype=np.int64).reshape(-1)] = True
    pa_mask = np.zeros(n, dtype=bool)
    pa_mask[np.asarray(patch_a_ids, dtype=np.int64).reshape(-1)] = True

    in_o = o_mask[d]
    pool_P_eids = np.where(in_o)[0].astype(np.int64)
    pool_path_eids = np.where(in_o & pa_mask[s])[0].astype(np.int64)
    pool_reg_eids = np.where(in_o & (ri[s] == int(regional_src_region_index)))[0].astype(np.int64)

    for label, pool in (("P", pool_P_eids), ("P_path", pool_path_eids), ("P_reg", pool_reg_eids)):
        if pool.size < nc:
            raise ValueError(f"lesion pool {label} size {pool.size} < n_cut {nc} on seed {seed}")

    out = {}
    eid_sets = {}
    for cname, pool, rule_str in (
        ("random_control", pool_P_eids, "uniform_without_replacement_from_P_all_synapses_into_O"),
        ("targeted_pathway", pool_path_eids, "uniform_without_replacement_from_P_path_patchA_to_O_subset_of_P"),
        ("regional_or_assembly", pool_reg_eids, f"uniform_without_replacement_from_P_reg_region_{int(regional_src_region_index)}_to_O_subset_of_P"),
    ):
        eids = select_random_edges_exact(pool, nc, np.random.default_rng(det_seed("s6_lesion_keys", int(seed), cname, int(master_seed))))
        keys = sorted(int(x) for x in pair_keys(s[eids], d[eids], n).tolist())
        eid_sets[cname] = set(keys)
        out[cname] = {
            "lesion_class": cname,
            "keys": keys,
            "n_cut": int(len(keys)),
            "pool_size": int(pool.size),
            "pool_rule": rule_str,
            "selection_seed_used": int(det_seed("s6_lesion_keys", int(seed), cname, int(master_seed))),
        }
    overlaps = {}
    cls_list = list(LESION_CLASSES_3)
    for i in range(len(cls_list)):
        for j in range(i + 1, len(cls_list)):
            a, b = cls_list[i], cls_list[j]
            overlaps[f"overlap_{a}_x_{b}"] = int(len(eid_sets[a] & eid_sets[b]))
    return {
        "lesions": out,
        "n_cut_global_exact": nc,
        "all_three_exact_same_n_cut": bool(all(int(out[c]["n_cut"]) == nc for c in LESION_CLASSES_3)),
        "all_three_subsets_of_P": bool(all(out[c]["pool_size"] <= int(pool_P_eids.size) for c in LESION_CLASSES_3)),
        "pairwise_key_overlaps_descriptive": overlaps,
        "regional_src_region_index": int(regional_src_region_index),
        "fixed_somas_only": True,
    }


def lesion_probe_bundle_from_ridge(pr: dict[str, Any], b_stream_777: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {
        "A_ro_777": _f(pr["o_ro_diff_hz"]),
        "A_ant_777": _f(pr["o_anticip_diff_hz"]),
        "A_ridge_777": _f(pr["ridge_ro_bins_o"]["accuracy"]),
        "A_ridge_ci95_low_777": _f(pr["ridge_ro_bins_o"]["ci95_low"]),
        "A_ridge_majority_777": _f(pr["ridge_ro_bins_o"]["majority_baseline_acc"]),
        "A_ro_ind": _f(pr["ind_o_ro_diff_hz"]) if pr.get("ind_o_ro_diff_hz") is not None else None,
        "A_ant_ind": _f(pr["ind_o_anticip_diff_hz"]) if pr.get("ind_o_anticip_diff_hz") is not None else None,
        "A_ridge_ind": _f(pr["ind_ridge_accuracy"]) if pr.get("ind_ridge_accuracy") is not None else None,
        "mean_o_ro_rate_hz": _f(pr["mean_o_ro_rate_hz"]),
        "mean_e_rate_hz": _f(pr["mean_e_rate_hz"]),
        "nonfinite_ok": bool(pr["nonfinite_ok"]),
        "weights_frozen_bitwise": bool(pr["weights_frozen_bitwise"]),
        "canonical_unchanged_all": bool(pr["canonical_unchanged_all"]),
    }
    if b_stream_777 is not None:
        out["B_ro_777"] = _f(b_stream_777["o_ro_diff_hz"])
        out["B_mean_o_ro_rate_hz"] = _f(b_stream_777["mean_o_ro_rate_hz"])
    return out


def classify_functional_label(rec_sustain: dict[str, Any], imm_ro: float, end_ro: float, min_improvement_hz: float) -> str:
    if not bool(rec_sustain["functional_recovery_censored"]):
        return "functional_recovery_sustained"
    if float(end_ro) - float(imm_ro) >= float(min_improvement_hz):
        return "partial_functional_recovery_below_sustain"
    return "no_functional_recovery_above_acute"


def classify_anatomical_label(acct: dict[str, Any], reformation_high_frac: float) -> str:
    if float(acct["exact_lost_edge_reformation_fraction"]) >= float(reformation_high_frac):
        return "exact_lost_reformation_at_or_above_threshold"
    return "exact_lost_reformation_below_threshold"


def rule_num(rule: dict[str, Any], key: str, cls: str | None = None, default: float | None = None) -> float:
    if cls is not None and f"{key}_by_class" in rule and rule[f"{key}_by_class"] is not None and cls in rule[f"{key}_by_class"]:
        return float(rule[f"{key}_by_class"][cls])
    if key in rule and rule[key] is not None:
        return float(rule[key])
    if default is not None:
        return float(default)
    raise KeyError(key)


def pre_validity_and_deficit(pre_b: dict[str, Any], imm_b: dict[str, Any], rule: dict[str, Any], cls: str | None = None) -> dict[str, Any]:
    pre_valid = bool(
        float(pre_b["A_ro_777"]) >= float(rule["pre_min_A_ro_hz"])
        and float(pre_b["A_ro_ind"]) >= float(rule["pre_min_A_ro_ind_hz"])
        and float(pre_b["A_ridge_777"]) >= float(rule["pre_min_ridge_acc"])
        and float(pre_b["A_ridge_ci95_low_777"]) > float(rule["pre_min_ridge_ci95_low"])
        and float(pre_b["A_ridge_777"]) >= float(pre_b["A_ridge_majority_777"]) + float(rule["pre_ridge_above_majority_margin"])
        and 0.5 <= float(pre_b["mean_e_rate_hz"]) <= 45.0
    )
    d_777 = float(pre_b["A_ro_777"]) - float(imm_b["A_ro_777"])
    d_ind = float(pre_b["A_ro_ind"]) - float(imm_b["A_ro_ind"])
    d_ridge = float(pre_b["A_ridge_777"]) - float(imm_b["A_ridge_777"])
    d_ridge_ind = (float(pre_b["A_ridge_ind"]) - float(imm_b["A_ridge_ind"])) if (pre_b.get("A_ridge_ind") is not None and imm_b.get("A_ridge_ind") is not None) else None
    min_def_hz = rule_num(rule, "min_acute_deficit_hz", cls, 1.0)
    min_def_ind_hz = rule_num(rule, "min_acute_deficit_ind_hz", cls, 0.0)
    meas_def = bool(d_777 >= min_def_hz and d_ind >= min_def_ind_hz)
    reasons = []
    if not pre_valid:
        reasons.append("pre_lesion_validity_not_met")
    if not meas_def:
        reasons.append("acute_deficit_below_locked_threshold")
    return {
        "pre_valid": pre_valid,
        "measurable_acute_deficit": meas_def,
        "in_recovery_denominator": bool(pre_valid and meas_def),
        "exclusion_reasons_if_excluded": reasons,
        "acute_deficit_A_ro_777_hz": _f(d_777),
        "acute_deficit_A_ro_ind_hz": _f(d_ind),
        "acute_deficit_A_ridge_777": _f(d_ridge),
        "acute_deficit_A_ridge_ind": (_f(d_ridge_ind) if d_ridge_ind is not None else None),
        "acute_raw_mean_o_ro_rate_change_hz_NOT_used_for_deficit": _f(float(pre_b["mean_o_ro_rate_hz"]) - float(imm_b["mean_o_ro_rate_hz"])),
    }


def evaluate_recovery_branch_metrics(
    pre_b: dict[str, Any],
    imm_b: dict[str, Any],
    checkpoints: list[dict[str, Any]],
    acct_all: dict[str, Any],
    acct_scope: dict[str, Any],
    rule: dict[str, Any],
    cls: str | None = None,
) -> dict[str, Any]:
    """checkpoints = list of {recovery_ticks, bundle} sorted by recovery_ticks (post-lesion recovery only)."""
    cps = sorted(checkpoints, key=lambda c: int(c["recovery_ticks"]))
    sust_ro = sustained_recovery_from_checkpoints(
        [{"recovery_ticks": int(c["recovery_ticks"]), "score_777": float(c["bundle"]["A_ro_777"]), "score_ind": float(c["bundle"]["A_ro_ind"])} for c in cps],
        float(pre_b["A_ro_777"]), float(pre_b["A_ro_ind"]),
        float(rule["sustain_frac_of_pre"]), float(rule["sustain_floor_777_hz"]), float(rule["sustain_floor_ind_hz"]),
    )
    sust_ridge = sustained_recovery_from_checkpoints(
        [{"recovery_ticks": int(c["recovery_ticks"]), "score_777": float(c["bundle"]["A_ridge_777"]), "score_ind": float(c["bundle"]["A_ridge_ind"])} for c in cps],
        float(pre_b["A_ridge_777"]), float(pre_b["A_ridge_ind"]),
        float(rule["ridge_sustain_frac_of_pre"]), float(rule["ridge_sustain_floor_777"]), float(rule["ridge_sustain_floor_ind"]),
    )
    end_b = cps[-1]["bundle"]
    ac_ro = float(pre_b["A_ro_777"]) - float(imm_b["A_ro_777"])
    ac_ro_ind = float(pre_b["A_ro_ind"]) - float(imm_b["A_ro_ind"])
    ac_ridge = float(pre_b["A_ridge_777"]) - float(imm_b["A_ridge_777"])
    min_def_hz_c = max(1e-6, rule_num(rule, "min_acute_deficit_hz", cls, 1.0))
    frac_ro_777 = (float(end_b["A_ro_777"]) - float(imm_b["A_ro_777"])) / ac_ro if ac_ro >= min_def_hz_c else None
    frac_ro_ind = (float(end_b["A_ro_ind"]) - float(imm_b["A_ro_ind"])) / ac_ro_ind if ac_ro_ind >= max(1e-3, rule_num(rule, "min_acute_deficit_ind_hz", cls, 0.0)) else None
    frac_ridge = (float(end_b["A_ridge_777"]) - float(imm_b["A_ridge_777"])) / ac_ridge if ac_ridge >= float(rule.get("min_acute_ridge_deficit_for_frac", 0.05)) else None

    label_ro = classify_functional_label(sust_ro, float(imm_b["A_ro_777"]), float(end_b["A_ro_777"]), float(rule["min_improvement_hz"]))
    label_anat = classify_anatomical_label(acct_all, float(rule["reformation_high_fraction"]))
    acct_err_max = max(
        float(acct_all["partition_imm_to_end_abs_err"]), float(acct_all["partition_pre_to_end_abs_err"]), float(acct_all["acute_partition_abs_err"]),
        float(acct_scope["partition_imm_to_end_abs_err"]), float(acct_scope["partition_pre_to_end_abs_err"]), float(acct_scope["acute_partition_abs_err"]),
    )
    return {
        "pre_A_ro_777": float(pre_b["A_ro_777"]),
        "imm_A_ro_777": float(imm_b["A_ro_777"]),
        "end_A_ro_777": float(end_b["A_ro_777"]),
        "end_A_ro_ind": float(end_b["A_ro_ind"]),
        "end_A_ridge_777": float(end_b["A_ridge_777"]),
        "end_A_ridge_ind": float(end_b["A_ridge_ind"]),
        "end_B_ro_777": (float(end_b["B_ro_777"]) if end_b.get("B_ro_777") is not None else None),
        "end_mean_o_ro_rate_hz_NOT_recovery_criterion": float(end_b["mean_o_ro_rate_hz"]),
        "checkpoint_A_ro_777_by_tick": {str(int(c["recovery_ticks"])): float(c["bundle"]["A_ro_777"]) for c in cps},
        "checkpoint_A_ridge_777_by_tick": {str(int(c["recovery_ticks"])): float(c["bundle"]["A_ridge_777"]) for c in cps},
        "recovery_fraction_A_ro_777_vs_imm_to_pre": (_f(frac_ro_777) if frac_ro_777 is not None else None),
        "recovery_fraction_A_ro_ind_vs_imm_to_pre": (_f(frac_ro_ind) if frac_ro_ind is not None else None),
        "recovery_fraction_A_ridge_777_vs_imm_to_pre": (_f(frac_ridge) if frac_ridge is not None else None),
        "o_ro_sustain": sust_ro,
        "ridge_sustain_descriptive": sust_ridge,
        "functional_recovery_label_from_task_behaviour": label_ro,
        "anatomical_synaptic_regrowth_label": label_anat,
        "exact_lost_edge_reformation_fraction": float(acct_all["exact_lost_edge_reformation_fraction"]),
        "exact_lost_edge_reformation_fraction_into_O_scope": float(acct_scope["exact_lost_edge_reformation_fraction"]),
        "exact_lost_reformed_added_count_all": int(acct_all["exact_lost_reformed_added_at_end_count"]),
        "alternative_new_edges_at_end_count_all": int(acct_all["alternative_new_edges_at_end_count"]),
        "alternative_new_edges_at_end_count_scope": int(acct_scope["alternative_new_edges_at_end_count"]),
        "term1_surviving_reweight_s_ampa_all": float(acct_all["term1_surviving_reweight_s_ampa_sum_delta"]),
        "term2_exact_lost_reformed_s_ampa_sum_all": float(acct_all["term2_exact_lost_reformed_s_ampa_sum_added"]),
        "term3_alternative_new_s_ampa_sum_all": float(acct_all["term3_alternative_new_s_ampa_sum_added"]),
        "common_surviving_mean_abs_s_ampa_delta_imm_to_end": float(acct_all["common_surviving_mean_abs_s_ampa_delta"]),
        "net_edge_change_imm_to_end": int(acct_all["net_edge_change_imm_to_end"]),
        "accounting_max_abs_err": _f(acct_err_max),
        "accounting_identities_all_ok": bool(acct_all["partition_identities_ok"] and acct_scope["partition_identities_ok"] and float(acct_err_max) < 1e-6),
        "lost_disjoint_from_imm_ok": bool(acct_all["lost_disjoint_from_imm_ok"]),
        "comparison_type": "in_silico_model_reliance_only",
        "biological_claim_ceiling": "algorithmic_level_only",
    }


def build_step6_manifests(seeds: list[int], code_version_str: str, is_official: bool, a3d_cfg_sample: dict[str, Any] | None) -> list[dict[str, Any]]:
    rule_stub = SimpleNamespace(arm="A", mechanism_origin="mechanistic_teacher", training_signal="none_mechanistic_local_equations")
    sample_cfg = A3DConfig.from_dict(a3d_cfg_sample) if a3d_cfg_sample else A3DConfig()
    out = []
    for cls in LESION_CLASSES_3:
        for s in seeds:
            m = build_base_manifest(
                build_mc_config(sample_cfg, organism_seed=int(s)),
                rule_stub,
                seed=int(s),
                code_version=str(code_version_str),
                comparison_type="in_silico_model_reliance_only",
                convergence_evidence={"step6_lesion_recovery_experiment_not_D3_convergence_gate": True, "fixed_soma_synaptic_edge_lesion": True},
                causal_ablation_evidence={
                    "pre_lesion_and_acute_plasticity_off_deficit_measured": True,
                    "matched_no_learning_disabled_plasticity_compensation_branch": True,
                    "paired_weight_only_and_weight_plus_structure_branches_from_one_post_lesion_snapshot": True,
                    "canonical_lifetime_continued_without_checkpoint_restore": True,
                    "lesion_class": cls,
                    "lost_synapses_exact_n_cut": True,
                },
                extra={
                    "bptt_horizon_ms": 0.0,
                    "step": 6,
                    "is_official": bool(is_official),
                    "lesion_class": cls,
                    "r1_structural_birth_admission_used_as_evidence": False,
                    "anatomical_cell_regrowth": 0,
                },
            )
            out.append(validate_manifest(m))
    return out


def compute_step6_m_env_within_seed_pairing(
    can_ok: list[dict[str, Any]],
    br_ok: list[dict[str, Any]],
    seeds: list[int],
    classes: list[str],
    rec_arms: list[str],
    rule: dict[str, Any],
) -> tuple[bool, dict[str, Any]]:
    seed_ints = sorted(int(s) for s in seeds)
    expected_can = len(classes)
    expected_br = len(classes) * len(rec_arms)
    cp_ticks = rule.get("checkpoint_recovery_ticks")
    expected_seg_n = len(cp_ticks) if isinstance(cp_ticks, list) and cp_ticks else None

    can_counts = {s: 0 for s in seed_ints}
    br_counts = {s: 0 for s in seed_ints}
    streams_by_seed: dict[int, set[tuple[str, ...]]] = {s: set() for s in seed_ints}
    unexpected_seed_rows = 0
    seg_shape_bad_rows = 0
    pure_schedule_bad_rows = 0

    def _add_row(r: dict[str, Any], is_can: bool) -> None:
        nonlocal seg_shape_bad_rows, pure_schedule_bad_rows, unexpected_seed_rows
        s = int(r["seed"])
        shas = r.get("m_env_segment_shas")
        if not isinstance(shas, list) or not shas or (expected_seg_n is not None and len(shas) != expected_seg_n):
            seg_shape_bad_rows += 1
            shas_tuple = None
        else:
            shas_tuple = tuple(str(h) for h in shas)
        if r.get("m_env_all_segments_match_pure_schedule") is not True:
            pure_schedule_bad_rows += 1
        if s not in streams_by_seed:
            unexpected_seed_rows += 1
            return
        if is_can:
            can_counts[s] += 1
        else:
            br_counts[s] += 1
        if shas_tuple is not None:
            streams_by_seed[s].add(shas_tuple)

    for r in can_ok:
        _add_row(r, True)
    for r in br_ok:
        _add_row(r, False)

    per_seed_pairing = {str(s): (len(streams_by_seed[s]) == 1) for s in seed_ints}
    counts_ok = bool(
        set(can_counts.keys()) == set(seed_ints)
        and set(br_counts.keys()) == set(seed_ints)
        and all(can_counts[s] == expected_can and br_counts[s] == expected_br for s in seed_ints)
    )
    within_ok = bool(seed_ints) and all(per_seed_pairing.values()) and seg_shape_bad_rows == 0
    ok = bool(within_ok and counts_ok and pure_schedule_bad_rows == 0 and unexpected_seed_rows == 0)
    n_distinct = len({next(iter(streams_by_seed[s])) for s in seed_ints if len(streams_by_seed[s]) == 1})
    details = {
        "m_env_streams_paired_within_each_seed": bool(within_ok),
        "m_env_within_seed_paired_seed_count": int(sum(1 for v in per_seed_pairing.values() if v)),
        "m_env_expected_seed_count": int(len(seed_ints)),
        "m_env_per_seed_row_counts_ok": bool(counts_ok),
        "m_env_segment_shape_bad_row_count": int(seg_shape_bad_rows),
        "m_env_pure_schedule_mismatch_row_count": int(pure_schedule_bad_rows),
        "m_env_unexpected_seed_row_count": int(unexpected_seed_rows),
        "m_env_distinct_seed_stream_tuple_count": int(n_distinct),
        "m_env_pairing_scope_note": (
            "m_env_segment_shas compared WITHIN each seed across all canonical lesion classes and all branch recovery arms "
            "(matched experience streams per organism seed; different seeds legitimately have distinct per-seed streams). "
            "Also requires exact expected canonical/branch row counts per seed, expected segment count from checkpoint_recovery_ticks, "
            "and m_env_all_segments_match_pure_schedule True on every row. Fixed from attempt-1 assembly which pooled SHA sets across seeds without grouping by seed."
        ),
    }
    return ok, details


def assemble_step6_summary(
    canonical_rows: list[dict[str, Any]],
    branch_rows: list[dict[str, Any]],
    validity_and_causal_rule: dict[str, Any],
    step4_context: dict[str, Any],
    run_meta: dict[str, Any],
) -> dict[str, Any]:
    smoke = bool(run_meta.get("smoke_mode", False))
    is_official = bool(run_meta.get("is_official", not smoke)) and not smoke
    rule = validity_and_causal_rule
    classes = list(run_meta.get("lesion_classes", list(LESION_CLASSES_3)))
    rec_arms = list(run_meta.get("recovery_arms", list(RECOVERY_ARMS_3)))
    seeds = sorted(int(s) for s in run_meta.get("expected_seeds", sorted({int(r["seed"]) for r in canonical_rows})))
    n_cut_locked = int(rule["n_cut"])

    can_ok = [r for r in canonical_rows if r.get("ok") and not r.get("error")]
    br_ok = [r for r in branch_rows if r.get("ok") and not r.get("error")]

    can_keys = [(str(r.get("lesion_class")), int(r.get("seed", -1))) for r in canonical_rows]
    exp_can_keys = {(c, int(s)) for c in classes for s in seeds}
    can_exact = len(canonical_rows) == len(exp_can_keys) and set(can_keys) == exp_can_keys and len(set(can_keys)) == len(can_keys)

    br_keys = [(str(r.get("lesion_class")), int(r.get("seed", -1)), str(r.get("recovery_arm"))) for r in branch_rows]
    exp_br_keys = {(c, int(s), a) for c in classes for s in seeds for a in rec_arms}
    br_exact = len(branch_rows) == len(exp_br_keys) and set(br_keys) == exp_br_keys and len(set(br_keys)) == len(br_keys)

    all_cv = sorted({str(r.get("code_version")) for r in canonical_rows + branch_rows})
    single_cv_ok = bool(len(all_cv) == 1 and all_cv[0] == str(run_meta.get("git_head_at_pool")) and run_meta.get("clean_working_tree_at_pool"))

    can_map = {(str(r["lesion_class"]), int(r["seed"])): r for r in can_ok}
    br_map = {(str(r["lesion_class"]), int(r["seed"]), str(r["recovery_arm"])): r for r in br_ok}

    # Validity and per-case tables (computed safely when schema complete):
    per_class_summary: dict[str, Any] = {}
    paired_contrasts: dict[str, Any] = {}

    schema_ok_for_eval = bool(can_exact and br_exact and can_exact and all(
        ("pre_bundle" in r and "imm_bundle" in r and "lesion_cut" in r) for r in can_ok
    ))

    pre_spread_zero_all_seeds = True
    pre_sha_same_across_classes = True
    for s in seeds:
        crows = [can_map.get((c, int(s))) for c in classes]
        if any(r is None for r in crows):
            pre_spread_zero_all_seeds = False
            pre_sha_same_across_classes = False
            continue
        if len({str(r["init_phys_state_sha_before_lesion"]) for r in crows}) != 1:
            pre_sha_same_across_classes = False
        pre_ros = [float(r["pre_bundle"]["A_ro_777"]) for r in crows]
        if max(pre_ros) - min(pre_ros) > 1e-9:
            pre_spread_zero_all_seeds = False

    if schema_ok_for_eval:
        for cls in classes:
            n_pre_valid = 0
            n_meas_def = 0
            denom_seeds: list[int] = []
            case_validity = {}
            for s in seeds:
                cr = can_map.get((cls, int(s)))
                if cr is None:
                    continue
                pv = pre_validity_and_deficit(cr["pre_bundle"], cr["imm_bundle"], rule, cls=cls)
                case_validity[str(s)] = pv
                if pv["pre_valid"]:
                    n_pre_valid += 1
                if pv["measurable_acute_deficit"]:
                    n_meas_def += 1
                if pv["in_recovery_denominator"]:
                    denom_seeds.append(int(s))

            rec_summary_by_arm = {}
            for ra in rec_arms:
                metric_names = [
                    "pre_A_ro_777", "imm_A_ro_777", "end_A_ro_777", "end_A_ro_ind", "end_A_ridge_777", "end_A_ridge_ind",
                    "recovery_fraction_A_ro_777_vs_imm_to_pre", "recovery_fraction_A_ridge_777_vs_imm_to_pre",
                    "exact_lost_edge_reformation_fraction", "alternative_new_edges_at_end_count_all",
                    "term1_surviving_reweight_s_ampa_all", "term2_exact_lost_reformed_s_ampa_sum_all", "term3_alternative_new_s_ampa_sum_all",
                    "common_surviving_mean_abs_s_ampa_delta_imm_to_end", "net_edge_change_imm_to_end",
                ]
                vals_map: dict[str, dict[int, float]] = {m: {} for m in metric_names}
                label_counts: dict[str, int] = {}
                anat_label_counts: dict[str, int] = {}
                n_censored = 0
                n_ridge_sustain = 0
                n_weights_fixed_nl = 0
                n_topo_fixed_nl = 0
                rec_frac_none_count = 0
                per_seed_arm_details = {}
                for s in denom_seeds:
                    cr = can_map[(cls, int(s))]
                    br = br_map.get((cls, int(s), ra))
                    if br is None:
                        continue
                    pre_b = cr["pre_bundle"]
                    imm_b = cr["imm_bundle"]
                    cps = [
                        {"recovery_ticks": int(c["recovery_ticks_elapsed"]), "bundle": c["bundle"]}
                        for c in br["checkpoints"]
                    ]
                    m = evaluate_recovery_branch_metrics(pre_b, imm_b, cps, br["acct_pre_imm_end_all"], br["acct_pre_imm_end_scope"], rule, cls=cls)
                    for mk in metric_names:
                        v = m.get(mk)
                        if v is not None:
                            vals_map[mk][int(s)] = float(v)
                    lab = str(m["functional_recovery_label_from_task_behaviour"])
                    label_counts[lab] = int(label_counts.get(lab, 0) + 1)
                    alab = str(m["anatomical_synaptic_regrowth_label"])
                    anat_label_counts[alab] = int(anat_label_counts.get(alab, 0) + 1)
                    if m["o_ro_sustain"]["functional_recovery_censored"]:
                        n_censored += 1
                    if not m["ridge_sustain_descriptive"]["functional_recovery_censored"]:
                        n_ridge_sustain += 1
                    if m["recovery_fraction_A_ro_777_vs_imm_to_pre"] is None:
                        rec_frac_none_count += 1
                    if ra == "no_learning":
                        if m_comp_fixed(br):
                            n_weights_fixed_nl += 1
                        if br.get("edges_src_dst_bitwise_unchanged_imm_to_end"):
                            n_topo_fixed_nl += 1
                    m_out = dict(m)
                    m_out["seed"] = int(s)
                    m_out["nonplastic_behaviour_change_on_this_branch_hz"] = float(m["end_A_ro_777"] - m["imm_A_ro_777"])
                    per_seed_arm_details[str(s)] = m_out
                nd = len(denom_seeds)
                rec_summary_by_arm[ra] = {
                    "n_seeds_in_denominator_requested": int(len(denom_seeds)),
                    "n_seeds_with_records": int(len(vals_map["end_A_ro_777"])),
                    "metrics_mean_sd": {mk: (mean_sd_summary(v) if v else None) for mk, v in vals_map.items()},
                    "functional_recovery_label_counts": label_counts,
                    "anatomical_synaptic_regrowth_label_counts": anat_label_counts,
                    "o_ro_n_censored": int(n_censored),
                    "o_ro_censoring_fraction": (float(n_censored / nd) if nd > 0 else None),
                    "ridge_sustain_n_sustained": int(n_ridge_sustain),
                    "recovery_fraction_none_count": int(rec_frac_none_count),
                    "no_learning_weights_fixed_verified_count": (int(n_weights_fixed_nl) if ra == "no_learning" else None),
                    "no_learning_edges_fixed_verified_count": (int(n_topo_fixed_nl) if ra == "no_learning" else None),
                    "per_seed_details": per_seed_arm_details,
                }

            # Plasticity-attributable behaviour gain above no_learning compensation per seed (difference-in-differences):
            comp_above_nl = {}
            for ra in ("weight_only", "weight_plus_structure"):
                d_nl = {}
                for s in denom_seeds:
                    br_n = br_map.get((cls, int(s), "no_learning"))
                    br_a = br_map.get((cls, int(s), ra))
                    if br_n is None or br_a is None:
                        continue
                    # end - imm delta of task score (o_ro_diff) minus nl branch delta:
                    end_nl = float(next(c for c in br_n["checkpoints"] if int(c["recovery_ticks_elapsed"]) == int(rule["T_recovery_ticks"]))["bundle"]["A_ro_777"])
                    imm_ro = float(cr_imm_ro(can_map[(cls, int(s))]))
                    end_a = float(next(c for c in br_a["checkpoints"] if int(c["recovery_ticks_elapsed"]) == int(rule["T_recovery_ticks"]))["bundle"]["A_ro_777"])
                    d_nl[int(s)] = (end_a - imm_ro) - (end_nl - imm_ro)
                if d_nl:
                    comp_above_nl[f"{ra}_minus_no_learning_behaviour_gain_above_compensation_hz"] = {
                        **_mean_sd(d_nl),
                        "signflip": exact_signflip_perm_p(list(d_nl.values())),
                    }

            # Paired contrasts between recovery arms on common denominator seeds:
            p_con_cls = {}
            for a_name, b_name in (("weight_plus_structure", "weight_only"), ("weight_plus_structure", "no_learning"), ("weight_only", "no_learning")):
                da_end, da_ref = {}, {}
                for s in denom_seeds:
                    bra = br_map.get((cls, int(s), a_name))
                    brb = br_map.get((cls, int(s), b_name))
                    if bra is None or brb is None:
                        continue
                    enda = float(next(c for c in bra["checkpoints"] if int(c["recovery_ticks_elapsed"]) == int(rule["T_recovery_ticks"]))["bundle"]["A_ro_777"])
                    endb = float(next(c for c in brb["checkpoints"] if int(c["recovery_ticks_elapsed"]) == int(rule["T_recovery_ticks"]))["bundle"]["A_ro_777"])
                    da_end[int(s)] = enda - endb
                    da_ref[int(s)] = float(bra["acct_pre_imm_end_all"]["exact_lost_edge_reformation_fraction"]) - float(brb["acct_pre_imm_end_all"]["exact_lost_edge_reformation_fraction"])
                if da_end:
                    p_con_cls[f"{a_name}_minus_{b_name}"] = {
                        "end_A_ro_777_diff": exact_signflip_perm_p(list(da_end.values())),
                        "exact_lost_reformation_fraction_diff_descriptive": exact_signflip_perm_p(list(da_ref.values())),
                        "n_paired_seeds": len(da_end),
                    }
            paired_contrasts[cls] = p_con_cls

            per_class_summary[cls] = {
                "n_pre_valid": int(n_pre_valid),
                "n_measurable_acute_deficit": int(n_meas_def),
                "n_recovery_denominator": int(len(denom_seeds)),
                "recovery_denominator_seeds": [int(s) for s in denom_seeds],
                "excluded_from_denominator_seeds_and_reasons": {
                    str(s): case_validity[str(s)]["exclusion_reasons_if_excluded"] for s in seeds if int(s) not in denom_seeds and str(s) in case_validity
                },
                "per_seed_pre_and_deficit_validity": case_validity,
                "mean_pre_A_ro_777_over_denominator_hz": float(np.mean([can_map[(cls, s)]["pre_bundle"]["A_ro_777"] for s in denom_seeds])) if denom_seeds else None,
                "mean_imm_A_ro_777_over_denominator_hz": float(np.mean([can_map[(cls, s)]["imm_bundle"]["A_ro_777"] for s in denom_seeds])) if denom_seeds else None,
                "mean_acute_deficit_A_ro_777_over_denominator_hz": float(np.mean([cr_pre_minus_imm(can_map[(cls, s)]) for s in denom_seeds])) if denom_seeds else None,
                "recovery_by_arm": rec_summary_by_arm,
                "plasticity_gain_above_no_learning_compensation": comp_above_nl,
                "functional_metrics_source": "frozen_clone_task_probes_only_o_ro_diff_and_ridge_accuracy",
                "comparison_type": "in_silico_model_reliance_only",
                "biological_claim_ceiling": "algorithmic_level_only",
            }

    # Mechanical and validity gate checks:
    init_tick_expected = int(rule["expected_tick_at_lesion"])
    T_rec_exp = int(rule["T_recovery_ticks"])
    t_mid_exp = [int(x) for x in rule["checkpoint_recovery_ticks"]]

    n_cut_exact_all = bool(can_ok and all(
        int(r["lesion_cut"]["n_cut"]) == n_cut_locked and int(r["lesion_cut"]["n_cut_expected_global"]) == n_cut_locked
        and int(r["E_before_lesion"]) - int(r["E_after_lesion_imm"]) == n_cut_locked
        and r["lesion_cut"]["all_requested_keys_found"]
        for r in can_ok
    ))

    canonical_monotonic_nonreset_all = bool(can_ok and all(
        int(r["tick_before_lesion"]) == init_tick_expected
        and int(r["tick_after_lesion_imm"]) == init_tick_expected
        and int(r["tick_end"]) == init_tick_expected + T_rec_exp
        and int(r["lifetime_step_start"]) == init_tick_expected
        and int(r["lifetime_step_end"]) == init_tick_expected + T_rec_exp
        and r["lifetime_strictly_monotonic_no_restore"]
        and r.get("n_checkpoint_restores_during_canonical", -1) == 0
        and r.get("positions_unchanged_over_entire_canonical", False)
        and r.get("alive_mask_unchanged_by_synaptic_lesion", False)
        and r.get("anatomical_cell_regrowth", 1) == 0
        and [int(c["recovery_ticks_elapsed"]) for c in r.get("checkpoints", [])] == t_mid_exp
        for r in can_ok
    ))

    # Canonical wps vs branch wps bitwise physics hash match (per class, seed):
    canonical_vs_branch_wps_sha = {}
    canonical_wps_matches_branch_all = True
    for cls in classes:
        for s in seeds:
            cr = can_map.get((cls, int(s)))
            brw = br_map.get((cls, int(s), "weight_plus_structure"))
            ok_m = bool(cr is not None and brw is not None and cr.get("end_full_physics_sha256") == brw.get("end_full_physics_sha256"))
            canonical_vs_branch_wps_sha[f"{cls}_s{s}"] = bool(ok_m)
            if not ok_m:
                canonical_wps_matches_branch_all = False

    nl_weights_topo_fixed_all = bool(
        all(r.get("weights_bitwise_unchanged_imm_to_end") and r.get("edges_src_dst_bitwise_unchanged_imm_to_end") for r in br_ok if str(r.get("recovery_arm")) == "no_learning")
        if br_ok else False
    )

    per_row_integrity_ok = bool(can_ok and br_ok and all(
        r.get("rule_parameters_count") == 0 and r.get("K_latent") == 0 and r.get("mechanisms_all_false") is True
        and int(r.get("e_modules_imported_count", -1)) == 0
        and r.get("comparison_type") == "in_silico_model_reliance_only"
        and r.get("biological_claim_ceiling") == "algorithmic_level_only"
        and all([
            r.get("logger_stats", {}).get("logger_zero_drop_ok"),
            r.get("logger_stats", {}).get("logger_newline_conservation_ok"),
            r.get("logger_stats", {}).get("logger_window_identity_ok"),
            r.get("logger_stats", {}).get("logger_retained_cap_ok"),
        ])
        and r.get("m_env_all_segments_match_pure_schedule")
        and r.get("external_cut_prunes_window_during_recovery") == 0
        and r.get("window_cause_sums_identity_ok")
        and r.get("plasticity_flag_matches_arm") and r.get("structural_flag_matches_arm")
        and r.get("curriculum_controller_disabled_during_recovery")
        and r.get("nonfinite_ok_end")
        and int(r.get("spatial_index_rebuild_count_end", 0)) == 1
        and r.get("positions_unchanged_imm_to_end", r.get("positions_unchanged_over_entire_canonical", False))
        and len(r.get("checkpoints", [])) == len(t_mid_exp)
        and [int(c.get("recovery_ticks_elapsed", -1)) for c in r.get("checkpoints", [])] == t_mid_exp
        and all(c.get("org_physics_sha_unchanged_by_probe") and c.get("graph_invariants_all_ok") and int(c.get("spatial_index_rebuild_count", 0)) == 1 and c.get("positions_unchanged_at_checkpoint") and c.get("bundle", {}).get("nonfinite_ok") and c.get("bundle", {}).get("weights_frozen_bitwise") and c.get("bundle", {}).get("canonical_unchanged_all") for c in r.get("checkpoints", []))
        for r in (can_ok + br_ok)
    ) and all(
        cr.get("acute_probe_integrity_ok")
        and cr.get("pre_probe_integrity_ok")
        and cr.get("lesion_cut_audit_count_matches_n_cut")
        and cr.get("acct_pre_imm_end_all", {}).get("partition_identities_ok")
        and cr.get("acct_pre_imm_end_all", {}).get("lost_disjoint_from_imm_ok")
        and cr.get("acct_pre_imm_end_scope", {}).get("partition_identities_ok")
        and cr.get("lesion_cut_prunes_total_on_org_equals_n_cut")
        and cr.get("canonical_clock_never_rolled_back")
        for cr in can_ok
    ))

    l_sha_case_match = True
    for br in br_ok:
        cr_case = can_map.get((str(br["lesion_class"]), int(br["seed"])))
        if cr_case is None or str(br.get("lesion_keys_sorted_sha256", "")) != str(cr_case.get("lesion_keys_sorted_sha256", "x")):
            l_sha_case_match = False
    branch_imm_from_post_lesion_snapshot_ok = bool(
        br_ok and l_sha_case_match and all(r.get("loaded_imm_physics_sha_matches_canonical_imm") and r.get("input_imm_ckpt_sha_ok") and r.get("positions_unchanged_imm_to_end") and r.get("alive_mask_unchanged_imm_to_end") and r.get("lifetime_strictly_monotonic_no_restore") for r in br_ok)
    )

    m_env_paired_all, m_env_pairing_details = compute_step6_m_env_within_seed_pairing(can_ok, br_ok, seeds, classes, rec_arms, rule)

    manifests = build_step6_manifests(seeds, str(run_meta.get("git_head_at_pool") or (all_cv[0] if all_cv else "unknown")), is_official, run_meta.get("a3d_config_dict"))
    man_errs = []
    for m in manifests:
        try:
            validate_manifest(m)
        except Exception as exc:
            man_errs.append(str(exc))

    min_n_pre = int(rule["min_n_pre_valid_per_class"])
    min_n_def = int(rule["min_n_measurable_deficit_per_class"])
    min_n_denom = int(rule["min_n_recovery_denominator_per_class"])
    validity_gate_ok = True
    if is_official:
        if not schema_ok_for_eval:
            validity_gate_ok = False
        else:
            for cls in classes:
                pcs = per_class_summary.get(cls, {})
                if not (int(pcs.get("n_pre_valid", 0)) >= min_n_pre and int(pcs.get("n_measurable_acute_deficit", 0)) >= min_n_def and int(pcs.get("n_recovery_denominator", 0)) >= min_n_denom):
                    validity_gate_ok = False

    nl_counts_gate = True
    if schema_ok_for_eval:
        for cls in classes:
            rec_nl = per_class_summary[cls]["recovery_by_arm"].get("no_learning", {})
            if rec_nl.get("no_learning_weights_fixed_verified_count") != int(per_class_summary[cls]["n_recovery_denominator"]):
                nl_counts_gate = False
            if rec_nl.get("no_learning_edges_fixed_verified_count") != int(per_class_summary[cls]["n_recovery_denominator"]):
                nl_counts_gate = False

    # Compensation / anatomy / functional three axes populated on every denominator record:
    three_axes_populated_all = True
    if schema_ok_for_eval:
        for cls in classes:
            for ra in rec_arms:
                details = per_class_summary[cls]["recovery_by_arm"][ra].get("per_seed_details", {})
                for s_key, det in details.items():
                    if not (
                        det.get("functional_recovery_label_from_task_behaviour") in ("functional_recovery_sustained", "partial_functional_recovery_below_sustain", "no_functional_recovery_above_acute")
                        and det.get("anatomical_synaptic_regrowth_label") in ("exact_lost_reformation_at_or_above_threshold", "exact_lost_reformation_below_threshold")
                        and isinstance(det.get("exact_lost_edge_reformation_fraction"), float)
                        and isinstance(det.get("alternative_new_edges_at_end_count_all"), int)
                        and det.get("accounting_identities_all_ok") is True
                        and det.get("end_A_ro_777") is not None and det.get("end_A_ridge_777") is not None
                        and det.get("end_A_ro_ind") is not None and det.get("end_A_ridge_ind") is not None
                    ):
                        three_axes_populated_all = False

    mech_checks = {
        "canonical_rows_exact_3x_seeds_and_branches_exact_3x3xseeds_no_error": bool(can_exact and br_exact and len(can_ok) == len(canonical_rows) and len(br_ok) == len(branch_rows)),
        "single_clean_code_version_and_official_flags": (bool(single_cv_ok and is_official and run_meta.get("is_official")) if is_official else bool(single_cv_ok)),
        "input_step4_snapshots_and_official_json_sha_unchanged": bool(run_meta.get("input_step4_shas_unchanged_after")),
        "thresholds_derived_by_locked_formula_from_calib_and_calib_json_sha_match": bool(run_meta.get("threshold_formula_and_calib_verified")),
        "pre_lesion_init_state_and_pre_bundle_identical_across_classes_per_seed": bool(pre_sha_same_across_classes and pre_spread_zero_all_seeds and schema_ok_for_eval),
        "exact_n_cut_identical_all_classes_all_seeds_and_E_pre_minus_E_imm_exact": n_cut_exact_all,
        "fixed_somas_and_positions_unchanged_and_anatomical_cell_regrowth_zero": bool(can_ok and all(r.get("positions_unchanged_over_entire_canonical") and r.get("alive_mask_unchanged_by_synaptic_lesion") and int(r.get("anatomical_cell_regrowth", 1)) == 0 for r in can_ok) and all(r.get("positions_unchanged_imm_to_end") and r.get("anatomical_cell_regrowth") == 0 for r in br_ok)),
        "canonical_lifetime_non_reset_no_checkpoint_restore_strictly_monotonic": canonical_monotonic_nonreset_all,
        "canonical_wps_nonrestored_matches_branch_wps_physics_bitwise": canonical_wps_matches_branch_all,
        "branches_start_from_one_exact_post_lesion_snapshot_sha_verified": branch_imm_from_post_lesion_snapshot_ok,
        "m_env_experience_streams_bitwise_paired_across_all_arms_and_classes": m_env_paired_all,
        "no_learning_disabled_plasticity_weights_and_topology_bitwise_fixed": (nl_weights_topo_fixed_all and nl_counts_gate if is_official else nl_weights_topo_fixed_all),
        "per_row_logger_diet_probe_immutability_accounting_and_window_cause_checks": per_row_integrity_ok,
        "lesion_cut_audit_jsonl_complete_per_edge_records": bool(run_meta.get("lesion_audit_all_line_counts_exact")),
        "pre_lesion_well_above_chance_and_measurable_deficit_and_denominators_locked": bool(validity_gate_ok),
        "three_orthogonal_axes_compensation_anatomy_functional_populated_without_rate_proxy": three_axes_populated_all,
        "primary_recovery_fraction_defined_on_all_denominator_rows": (
            bool(all(per_class_summary[cls]["recovery_by_arm"][ra].get("recovery_fraction_none_count", 0) == 0 for cls in classes for ra in rec_arms))
            if (is_official and schema_ok_for_eval) else True
        ),
        "recovery_measured_by_task_behaviour_probes_and_raw_rates_reported_separately": True if not schema_ok_for_eval else all(v.get("functional_metrics_source") == "frozen_clone_task_probes_only_o_ro_diff_and_ridge_accuracy" for v in per_class_summary.values()),
        "manifests_all_valid_and_all_in_silico_tagged": bool(len(man_errs) == 0 and all(m["comparison_type"] == "in_silico_model_reliance_only" and m["biological_claim_ceiling"] == "algorithmic_level_only" for m in manifests)),
        "viewer_e2e_pass_and_freezes_and_no_E_and_no_r1_evidence": bool(run_meta.get("viewer_e2e_pass", True if smoke else False)) and bool(run_meta.get("freeze_all_pins_ok")) and bool(run_meta.get("e_experiments_run_zero")) and bool(run_meta.get("r1_admission_evidence_flag_false")),
        "contains_forbidden_is_none": True,
    }
    failed = [k for k, v in mech_checks.items() if not bool(v)]
    adv_pass = bool(len(failed) == 0)

    doc = {
        "artifact": "mc_a3d_step6_lesions_recovery",
        "step": 6,
        "is_official": bool(is_official),
        "smoke_mode": bool(smoke),
        "arm": "A",
        "mechanism_origin": "mechanistic_teacher",
        "training_signal": "none_mechanistic_local_equations",
        "bptt_horizon_ms": 0.0,
        "comparison_type": "in_silico_model_reliance_only",
        "biological_claim_ceiling": "algorithmic_level_only",
        "e_experiments_run": 0,
        "r1_structural_birth_admission_used_as_evidence": False,
        "new_biological_mechanisms_added_in_step6": False,
        "expected_seeds": seeds,
        "lesion_classes": classes,
        "recovery_arms": rec_arms,
        "n_cut_locked": n_cut_locked,
        "validity_and_causal_rule_locked": copy.deepcopy(rule),
        "step4_provenance_context": copy.deepcopy(step4_context),
        "pre_lesion_snapshot_stage_label": run_meta.get("pre_lesion_snapshot_stage_label"),
        "code_version_pool": (all_cv[0] if len(all_cv) == 1 else all_cv),
        "git_head_at_pool": run_meta.get("git_head_at_pool"),
        "pool_wall_time_sec": run_meta.get("pool_wall_time_sec"),
        "pool_wall_time_by_wave_sec": run_meta.get("pool_wall_time_by_wave_sec"),
        "lesion_class_summaries": per_class_summary,
        "paired_recovery_arm_contrasts_descriptive": paired_contrasts,
        **m_env_pairing_details,
        "canonical_vs_branch_wps_physics_sha_match_by_case": canonical_vs_branch_wps_sha,
        "canonical_compact_rows": [_compact_can(r) for r in can_ok],
        "branch_compact_rows": [_compact_br(r) for r in br_ok],
        "summary_manifests": manifests,
        "manifest_validation_errors": man_errs,
        "manifests_all_valid": bool(len(man_errs) == 0),
        "freeze_all_pins_ok": bool(run_meta.get("freeze_all_pins_ok", False)),
        "step6_advance_gate_pass": adv_pass,
        "step6_advance_gate_checks": mech_checks,
        "step6_advance_gate_failed_checks": failed,
        "step6_advance_rule": "Engineering/scientific instrument validity gate (pre above chance, measurable deficits, exact matched n_cut, non-reset canonical + paired branches, exact anatomy accounting, orthogonal compensation/anatomy/function axes, in_silico tags); does NOT require recovery to succeed or wps > wo — negative/partial recovery results are reported openly and still valid science.",
    }
    assert_no_dense_node_pair_tensors(doc, n_cells=4000)
    assert _contains_forbidden(doc) is None, "Forbidden phrase found in Step 6 assembled doc"
    return doc


def m_comp_fixed(br: dict[str, Any]) -> bool:
    return bool(br.get("weights_bitwise_unchanged_imm_to_end"))


def cr_pre_minus_imm(cr: dict[str, Any]) -> float:
    return float(cr["pre_bundle"]["A_ro_777"]) - float(cr["imm_bundle"]["A_ro_777"])


def cr_imm_ro(cr: dict[str, Any]) -> float:
    return float(cr["imm_bundle"]["A_ro_777"])


def _mean_sd(d: dict[int, float]) -> dict[str, Any]:
    return mean_sd_summary(d)


def _compact_can(r: dict[str, Any]) -> dict[str, Any]:
    out = {k: copy.deepcopy(v) for k, v in r.items() if k not in ("imm_state_sd_inline",)}
    return out


def _compact_br(r: dict[str, Any]) -> dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in r.items()}


THRESHOLD_FORMULA_ID = "A5_calib_threshold_formula_v2_calib_min_based"


def propose_step6_thresholds_from_calib(
    calib_doc: dict[str, Any],
    step4_nl_late_A_ro_777_mean: float,
    step4_nl_late_A_ridge_777_mean: float,
    expected_tick_at_lesion: int,
    c_A: int,
    T_recovery_ticks: int = 12_000,
    checkpoint_recovery_ticks: list[int] | None = None,
) -> dict[str, Any]:
    """Pre-declared deterministic formula mapping committed calib JSON -> locked A5 thresholds.

    Never hand-tuned per life seed. Uses only calib-seed pre/acute bundles and Step 4 no_learning late baselines.
    """
    if T_recovery_ticks != 12_000:
        raise ValueError("Formula locked for T_recovery_ticks = 12,000 (4 checkpoints of 3,000)")
    cps = checkpoint_recovery_ticks if checkpoint_recovery_ticks is not None else [3_000, 6_000, 9_000, 12_000]
    pre_stats = calib_doc["pre_acute_summary_by_class"]
    min_pre_ro = min(float(v["pre_A_ro_777_min"]) for v in pre_stats.values())
    min_pre_ro_ind = min(float(v["pre_A_ro_ind_min"]) for v in pre_stats.values())
    min_pre_ridge = min(float(v["pre_A_ridge_777_min"]) for v in pre_stats.values())
    min_pre_ci = min(float(v["pre_A_ridge_ci95_low_min"]) for v in pre_stats.values())
    min_ridge_margin_cal = min(float(v["pre_ridge_above_majority_min_calib"]) for v in pre_stats.values())

    min_def_hz_by_cls = {}
    min_def_ind_hz_by_cls = {}
    for cls in LESION_CLASSES_3:
        v = pre_stats[cls]
        min_def_hz_by_cls[cls] = float(max(0.1, round(0.5 * float(v["acute_d_A_ro_777_min"]), 3)))
        min_def_ind_hz_by_cls[cls] = float(max(0.05, round(0.25 * float(v["acute_d_A_ro_ind_min"]), 3)))

    pre_ro_floor = float(max(1.0, round(0.5 * min(min_pre_ro, min_pre_ro_ind), 3)))
    return {
        "threshold_formula_id": THRESHOLD_FORMULA_ID,
        "n_cut": int(calib_doc["n_cut_effective_used"]),
        "pre_min_A_ro_hz": pre_ro_floor,
        "pre_min_A_ro_ind_hz": pre_ro_floor,
        "pre_min_ridge_acc": float(round(max(0.52, min_pre_ridge - 0.05), 2)),
        "pre_min_ridge_ci95_low": float(round(max(0.15, 0.5 * min_pre_ci), 3)),
        "pre_ridge_above_majority_margin": float(round(max(0.03, 0.5 * min_ridge_margin_cal), 3)),
        "min_acute_deficit_hz_by_class": min_def_hz_by_cls,
        "min_acute_deficit_ind_hz_by_class": min_def_ind_hz_by_cls,
        "sustain_frac_of_pre": 0.8,
        "sustain_floor_777_hz": float(max(2.0, round(3.0 * float(step4_nl_late_A_ro_777_mean), 3))),
        "sustain_floor_ind_hz": 2.0,
        "ridge_sustain_frac_of_pre": 0.8,
        "ridge_sustain_floor_777": float(max(0.72, round(float(step4_nl_late_A_ridge_777_mean) + 0.05, 3))),
        "ridge_sustain_floor_ind": float(max(0.72, round(float(step4_nl_late_A_ridge_777_mean) + 0.05, 3))),
        "min_improvement_hz": 0.5,
        "reformation_high_fraction": 0.25,
        "min_acute_ridge_deficit_for_frac": 0.05,
        "min_n_pre_valid_per_class": 5,
        "min_n_measurable_deficit_per_class": 5,
        "min_n_recovery_denominator_per_class": 5,
        "expected_tick_at_lesion": int(expected_tick_at_lesion),
        "T_recovery_ticks": int(T_recovery_ticks),
        "checkpoint_recovery_ticks": [int(x) for x in cps],
        "recovery_task": {"mode": "cue_response", "cue_set": 0, "c_plus": int(c_A)},
    }
