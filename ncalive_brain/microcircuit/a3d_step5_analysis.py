"""Pure parent analysis, gates, and manifests for A3D Step 5 (emergent organization).

No simulation in this module: consumes worker rows and pre-verified Step 4 context.
Never forms N x N dense matrices; cross-snapshot ARIs are computed on O(N) label vectors.
Both spatial degree-preserving and ER null summaries are always reported together.
"""

from __future__ import annotations

import copy
import itertools
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy.stats import rankdata

from ncalive_brain.microcircuit import metrics
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config
from ncalive_brain.microcircuit.a3d_edge_accounting import is_in_sorted, sorted_unique_keys
from ncalive_brain.microcircuit.a3d_hashes import assert_no_dense_node_pair_tensors
from ncalive_brain.microcircuit.a3d_seeds import A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_sparse_graph import ari_labels
from ncalive_brain.microcircuit.a3d_step3_analysis import exact_signflip_perm_p, mean_sd_summary
from ncalive_brain.microcircuit.provenance import _contains_forbidden, build_base_manifest, validate_manifest

MOTIF_STAT_KEYS = (
    "reciprocity_frac_edges",
    "mutual_dyads",
    "mean_local_clustering_undirected",
    "transitive_triangles",
    "chain3_no_shortcut",
    "cycles_3",
)

ARMS_4 = ("no_learning", "weight_only", "weight_plus_structure", "episodic_reset")
STAGES_3 = (0, 5, 11)

FAMILY_ROLE_MAP: dict[str, dict[str, str]] = {
    "assembly": {
        "perturb": "perturb_internal_cut",
        "control": "control_random_local_pool_cut",
        "sham": "sham",
    },
    "pathway_scramble": {
        "perturb": "perturb_target_pathway",
        "control": "control_matched_stratum_permutation",
        "sham": "sham",
    },
    "central_vs_random_lesion": {
        "perturb": "lesion_central_into_O",
        "control": "lesion_random_from_same_O_pool",
        "sham": "sham",
    },
}

HYPOTHESIS_NAMES = {
    "assembly": "H1_assembly_selective_necessity",
    "pathway_scramble": "H2_pathway_weight_organization_necessity",
    "central_vs_random_lesion": "H3_central_input_synapses_criticality",
}

NEGATIVE_RESULT_CEILING_NOTE = (
    "Task learning occurred on these organisms, and none of the pre-declared candidate organization hypotheses "
    "showed reproducible selective causal evidence under this probe battery; this does not prove no organization exists anywhere."
)


def _f(x: Any) -> float:
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"non-finite float encountered: {v}")
    return v


def _mean_sd_map(vals_by_seed: dict[int, float]) -> dict[str, Any]:
    return mean_sd_summary({int(k): float(v) for k, v in vals_by_seed.items()})


def compute_snapshot_pair_change_from_arrays(
    src0: np.ndarray,
    dst0: np.ndarray,
    sa0: np.ndarray,
    src1: np.ndarray,
    dst1: np.ndarray,
    sa1: np.ndarray,
    n: int,
    o_ids: np.ndarray,
    patch_a_ids: np.ndarray,
) -> dict[str, float]:
    """Exact edge/weight change features between early (0) and late (1) snapshots on sparse arrays."""
    n = int(n)
    k0 = sorted_unique_keys(src0, dst0, n)
    k1 = sorted_unique_keys(src1, dst1, n)
    qk0 = np.asarray(pair_keys_sorted_for(src0, dst0, n), dtype=np.int64)
    qk1 = np.asarray(pair_keys_sorted_for(src1, dst1, n), dtype=np.int64)
    order0 = np.argsort(qk0, kind="stable")
    order1 = np.argsort(qk1, kind="stable")
    sa0s = np.asarray(sa0, dtype=np.float64)[order0]
    sa1s = np.asarray(sa1, dtype=np.float64)[order1]

    o_mask = np.zeros(n, dtype=bool)
    o_mask[np.asarray(o_ids, dtype=np.int64)] = True
    pa_mask = np.zeros(n, dtype=bool)
    pa_mask[np.asarray(patch_a_ids, dtype=np.int64)] = True

    # into O scope indices in sorted arrays via dst = key % n
    dst0s = (k0 % np.int64(n)).astype(np.int64)
    dst1s = (k1 % np.int64(n)).astype(np.int64)
    o0 = o_mask[dst0s]
    o1 = o_mask[dst1s]
    sum_sa_into_O_0 = float(sa0s[o0].sum())
    sum_sa_into_O_1 = float(sa1s[o1].sum())

    # patchA -> O scope mask in sorted arrays: dst in O and src in patchA.
    src0s = (k0 // np.int64(n)).astype(np.int64)
    src1s = (k1 // np.int64(n)).astype(np.int64)
    pa_o0 = o0 & pa_mask[src0s]
    pa_o1 = o1 & pa_mask[src1s]
    sum_sa_patchA_O_0 = float(sa0s[pa_o0].sum())
    sum_sa_patchA_O_1 = float(sa1s[pa_o1].sum())

    # Common keys between k0 and k1 (both sorted unique):
    common0 = is_in_sorted(k1, k0)
    common1 = is_in_sorted(k0, k1)
    common_keys = k0[common0]
    # Indices into k0 order (identity since k0 sorted) and positions in k1 via searchsorted:
    idx0_for_common = np.where(common0)[0]
    pos_in_k1 = np.searchsorted(k1, common_keys)
    common_sa0 = sa0s[idx0_for_common]
    common_sa1 = sa1s[pos_in_k1]
    abs_ds_common = np.abs(common_sa1 - common_sa0)

    added_keys = k1[~common1]
    removed_keys = k0[~common0]
    added_dst = (added_keys % np.int64(n)).astype(np.int64)
    removed_dst = (removed_keys % np.int64(n)).astype(np.int64)

    # patchA->O added and removed exact pair-set counts:
    pa_added = int(np.sum(pa_mask[(added_keys // np.int64(n)).astype(np.int64)] & o_mask[added_dst]))
    pa_removed = int(np.sum(pa_mask[(removed_keys // np.int64(n)).astype(np.int64)] & o_mask[removed_dst]))

    return {
        "E_early": int(len(k0)),
        "E_late": int(len(k1)),
        "delta_E_total": int(len(k1) - len(k0)),
        "E_into_O_early": int(o0.sum()),
        "E_into_O_late": int(o1.sum()),
        "added_at_late_not_early_into_O": int(o_mask[added_dst].sum()),
        "removed_from_early_not_late_into_O": int(o_mask[removed_dst].sum()),
        "added_at_late_patchA_to_O": int(pa_added),
        "removed_from_early_patchA_to_O": int(pa_removed),
        "sum_s_ampa_into_O_early": sum_sa_into_O_0,
        "sum_s_ampa_into_O_late": sum_sa_into_O_1,
        "delta_s_ampa_sum_into_O": float(sum_sa_into_O_1 - sum_sa_into_O_0),
        "sum_s_ampa_all_early": float(sa0s.sum()),
        "sum_s_ampa_all_late": float(sa1s.sum()),
        "delta_s_ampa_sum_all": float(sa1s.sum() - sa0s.sum()),
        "sum_s_ampa_patchA_to_O_early": sum_sa_patchA_O_0,
        "sum_s_ampa_patchA_to_O_late": sum_sa_patchA_O_1,
        "delta_s_ampa_sum_patchA_to_O": float(sum_sa_patchA_O_1 - sum_sa_patchA_O_0),
        "common_surviving_count": int(common_keys.size),
        "common_surviving_mean_abs_ds_ampa": float(abs_ds_common.mean()) if abs_ds_common.size else 0.0,
        "jaccard_edge_overlap_early_late": float(common_keys.size / max(1, len(k0) + len(k1) - common_keys.size)),
    }


def pair_keys_sorted_for(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    return s * np.int64(int(n)) + d


def exact_corr_perm_test(x: list[float], y: list[float]) -> dict[str, Any]:
    """Exact two-sided Pearson and Spearman permutation p over all n! permutations (n <= 7)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = int(xa.size)
    if n != int(ya.size) or n < 3 or n > 7:
        raise ValueError(f"exact_corr_perm_test requires matching 3<=n<=7, got {n}")

    def _pearson_rows(xm: np.ndarray, ym: np.ndarray) -> np.ndarray:
        xc = xm - xm.mean(axis=1, keepdims=True)
        yc = ym - ym.mean(axis=1, keepdims=True)
        num = np.sum(xc * yc, axis=1)
        den = np.sqrt(np.sum(xc * xc, axis=1) * np.sum(yc * yc, axis=1))
        out = np.zeros(xm.shape[0], dtype=np.float64)
        nz = den > 1e-12
        out[nz] = num[nz] / den[nz]
        return out

    perms = np.asarray(list(itertools.permutations(range(n))), dtype=np.int64)
    deg = bool(np.std(xa) < 1e-12 or np.std(ya) < 1e-12)
    r_obs_arr = _pearson_rows(xa[None, :], ya[None, :])
    r_perm = _pearson_rows(np.repeat(xa[None, :], perms.shape[0], axis=0), ya[perms])
    r_obs = float(r_obs_arr[0])
    r_p_two = float(np.mean(np.abs(r_perm) >= abs(r_obs) - 1e-12)) if not deg else 1.0

    rx = rankdata(xa).astype(np.float64)
    ry = rankdata(ya).astype(np.float64)
    rho_obs = float(_pearson_rows(rx[None, :], ry[None, :])[0]) if not deg else 0.0
    rho_perm = _pearson_rows(np.repeat(rx[None, :], perms.shape[0], axis=0), ry[perms]) if not deg else np.zeros(perms.shape[0])
    rho_p_two = float(np.mean(np.abs(rho_perm) >= abs(rho_obs) - 1e-12)) if not deg else 1.0

    return {
        "n": n,
        "pearson_r": (r_obs if not deg else 0.0),
        "pearson_perm_p_two_sided": _f(r_p_two),
        "spearman_rho": rho_obs,
        "spearman_perm_p_two_sided": _f(rho_p_two),
        "degenerate_constant_input": deg,
        "n_permutations_enumerated": int(perms.shape[0]),
        "exploratory_small_n_note": "n=6 seeds -> exact permutation test with limited power; correlations are descriptive/exploratory, not standalone causal proof.",
    }


def exact_group_diff_perm_p(x_group_a: list[float], x_group_b: list[float]) -> dict[str, Any]:
    a = np.asarray(x_group_a, dtype=np.float64)
    b = np.asarray(x_group_b, dtype=np.float64)
    k = int(a.size)
    m = int(b.size)
    n = k + m
    if k < 1 or m < 1:
        raise ValueError("group comparison requires non-empty groups")
    vals = np.concatenate([a, b])
    obs = float(a.mean() - b.mean())
    all_diffs = []
    for comb in itertools.combinations(range(n), k):
        mask = np.zeros(n, dtype=bool)
        mask[list(comb)] = True
        all_diffs.append(float(vals[mask].mean() - vals[~mask].mean()))
    ad = np.asarray(all_diffs, dtype=np.float64)
    p_two = float(np.mean(np.abs(ad) >= abs(obs) - 1e-12))
    return {
        "n_a": k,
        "n_b": m,
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff_a_minus_b": obs,
        "perm_p_two_sided_exact": p_two,
        "n_assignments_enumerated": int(ad.size),
        "resolution_note": f"Exact two-sided permutation over C({n},{k})={ad.size} assignments; small-group power floor applies.",
    }


def _map_score(bundle: dict[str, Any], map_label: str, stream: str) -> float:
    if map_label == "A_orig":
        return _f(bundle[f"A_o_ro_{stream}"])
    if map_label == "B_map":
        return _f(bundle[f"B_o_ro_{stream}"])
    raise ValueError(f"unsupported causal map_label {map_label}")


def eval_causal_hypotheses(
    pre_probe_rows: list[dict[str, Any]],
    perturb_rows: list[dict[str, Any]],
    recovery_rows: list[dict[str, Any]],
    rule: dict[str, Any],
    step4_task_learning_context: dict[str, Any],
    seeds: list[int],
) -> dict[str, Any]:
    seeds = [int(s) for s in sorted(seeds)]
    n_seeds = int(rule.get("expected_n_seeds", len(seeds)))
    delta_target_min = float(rule["delta_target_min_hz"])
    frac_pos_req = float(rule.get("frac_seeds_positive_required", 0.75))
    n_pos_req = int(math.ceil(frac_pos_req * n_seeds))
    p_max = float(rule.get("signflip_one_sided_p_max", 0.05))

    pre_by_seed = {int(r["seed"]): r for r in pre_probe_rows}
    if set(pre_by_seed.keys()) != set(seeds):
        raise ValueError("pre_probe_rows seeds do not match causal seeds")

    def get_row(seed: int, fam: str, role_kind: str) -> dict[str, Any]:
        rname = FAMILY_ROLE_MAP[fam][role_kind]
        for r in perturb_rows:
            if int(r["seed"]) == int(seed) and str(r["family"]) == fam and str(r["role"]) == rname:
                return r
        raise KeyError(f"missing perturb row seed={seed} fam={fam} role={rname}")

    hypotheses: dict[str, Any] = {}
    recovery_summaries: dict[str, Any] = {}

    for fam in ("assembly", "pathway_scramble", "central_vs_random_lesion"):
        t_maps = {str(get_row(s, fam, "perturb")["target_map"]) for s in seeds}
        o_maps = {str(get_row(s, fam, "perturb")["other_map"]) for s in seeds}
        target_map = sorted(t_maps)[0]
        other_map = sorted(o_maps)[0]
        per_seed_details = []
        streams_stats: dict[str, Any] = {}
        for stream in ("777", "ind"):
            def_ctrl_t: dict[int, float] = {}
            def_sham_t: dict[int, float] = {}
            sel_ctrl: dict[int, float] = {}
            sel_sham: dict[int, float] = {}
            def_ctrl_o: dict[int, float] = {}
            for s in seeds:
                rp = get_row(s, fam, "perturb")["acute_bundle"]
                rc = get_row(s, fam, "control")["acute_bundle"]
                rs = get_row(s, fam, "sham")["acute_bundle"]
                dct = _map_score(rc, target_map, stream) - _map_score(rp, target_map, stream)
                dst_ = _map_score(rs, target_map, stream) - _map_score(rp, target_map, stream)
                dco = _map_score(rc, other_map, stream) - _map_score(rp, other_map, stream)
                dso = _map_score(rs, other_map, stream) - _map_score(rp, other_map, stream)
                def_ctrl_t[s] = _f(dct)
                def_sham_t[s] = _f(dst_)
                def_ctrl_o[s] = _f(dco)
                sel_ctrl[s] = _f(dct - dco)
                sel_sham[s] = _f(dst_ - dso)
            sf_dct = exact_signflip_perm_p([def_ctrl_t[s] for s in sorted(def_ctrl_t)])
            sf_sel = exact_signflip_perm_p([sel_ctrl[s] for s in sorted(sel_ctrl)])
            n_pos_dct = int(sum(1 for v in def_ctrl_t.values() if v > 0.0))
            n_pos_sel = int(sum(1 for v in sel_ctrl.values() if v > 0.0))
            if fam == "central_vs_random_lesion":
                stream_core_ok = bool(
                    float(np.mean(list(def_ctrl_t.values()))) > delta_target_min
                    and float(np.mean(list(def_sham_t.values()))) > 0.0
                    and n_pos_dct >= n_pos_req
                )
            else:
                stream_core_ok = bool(
                    float(np.mean(list(def_ctrl_t.values()))) > delta_target_min
                    and float(np.mean(list(sel_ctrl.values()))) > 0.0
                    and float(np.mean(list(def_sham_t.values()))) > 0.0
                    and n_pos_dct >= n_pos_req
                    and n_pos_sel >= n_pos_req
                )
            streams_stats[stream] = {
                "mean_deficit_vs_control_target_hz": float(np.mean(list(def_ctrl_t.values()))),
                "mean_deficit_vs_sham_target_hz": float(np.mean(list(def_sham_t.values()))),
                "mean_deficit_vs_control_other_hz": float(np.mean(list(def_ctrl_o.values()))),
                "mean_selectivity_index_vs_control_hz": float(np.mean(list(sel_ctrl.values()))),
                "mean_selectivity_index_vs_sham_hz": float(np.mean(list(sel_sham.values()))),
                "deficit_vs_control_target_by_seed": {str(k): def_ctrl_t[k] for k in sorted(def_ctrl_t)},
                "selectivity_index_vs_control_by_seed": {str(k): sel_ctrl[k] for k in sorted(sel_ctrl)},
                "n_seeds_deficit_target_positive": n_pos_dct,
                "n_seeds_selectivity_positive": n_pos_sel,
                "n_seeds_positive_required": n_pos_req,
                "signflip_deficit_vs_control_target": sf_dct,
                "signflip_selectivity_vs_control": sf_sel,
                "stream_core_criteria_met": stream_core_ok,
            }

        p_ok_777 = bool(
            streams_stats["777"]["signflip_deficit_vs_control_target"]["perm_p_one_sided_pos"] < p_max
            and (fam == "central_vs_random_lesion" or streams_stats["777"]["signflip_selectivity_vs_control"]["perm_p_one_sided_pos"] < p_max)
        )
        repro_ok = bool(streams_stats["777"]["stream_core_criteria_met"] and streams_stats["ind"]["stream_core_criteria_met"] and p_ok_777)

        # Also evaluate vs region-set secondary assembly control if present? Report target_map consistency & descriptive target criteria breakdown:
        crit_breakdown = {
            "delta_target_min_hz": delta_target_min,
            "n_pos_required": n_pos_req,
            "signflip_one_sided_p_max": p_max,
            "all_three_roles_same_target_map": bool(len(t_maps) == 1 and len(o_maps) == 1),
            "stream_777_core_ok": streams_stats["777"]["stream_core_criteria_met"],
            "stream_ind_core_ok": streams_stats["ind"]["stream_core_criteria_met"],
            "signflip_p_criteria_ok_on_777": p_ok_777,
        }

        hypotheses[HYPOTHESIS_NAMES[fam]] = {
            "family": fam,
            "target_map": target_map,
            "other_map": other_map,
            "reproducible_selective_causal_effect": repro_ok,
            "criteria": crit_breakdown,
            "by_stream": streams_stats,
            "comparison_type": "in_silico_model_reliance_only",
            "biological_claim_ceiling": "algorithmic_level_only",
        }

        # Recovery descriptive summaries per recovery arm at mid and end checkpoints:
        fam_rec_summary = {}
        for rec_arm in sorted({str(r["recovery_arm"]) for r in recovery_rows}):
            rec_sub = [r for r in recovery_rows if str(r.get("family")) == fam and str(r.get("recovery_arm")) == rec_arm]
            rec_map = {str(r["branch_base_id"]): r for r in rec_sub}
            role_base_id = {(str(r["role"]), int(r["seed"])): str(r["branch_base_id"]) for r in perturb_rows if str(r["family"]) == fam}
            end_t_pert_vs_ctrl: dict[int, float] = {}
            end_t_pert_vs_sham: dict[int, float] = {}
            mid_t_pert_vs_ctrl: dict[int, float] = {}
            for s in seeds:
                b_pert = role_base_id[(FAMILY_ROLE_MAP[fam]["perturb"], s)]
                b_ctrl = role_base_id[(FAMILY_ROLE_MAP[fam]["control"], s)]
                b_sham = role_base_id[(FAMILY_ROLE_MAP[fam]["sham"], s)]
                rr_p = rec_map.get(b_pert)
                rr_c = rec_map.get(b_ctrl)
                rr_s = rec_map.get(b_sham)
                if rr_p is None or rr_c is None or rr_s is None:
                    continue
                t_ticks = sorted({int(c["recovery_ticks_elapsed"]) for c in rr_p["checkpoints"]})
                t_last = max(t_ticks)
                t_mid = min(t_ticks)
                cp_p_end = next(c for c in rr_p["checkpoints"] if int(c["recovery_ticks_elapsed"]) == t_last)
                cp_c_end = next(c for c in rr_c["checkpoints"] if int(c["recovery_ticks_elapsed"]) == t_last)
                cp_s_end = next(c for c in rr_s["checkpoints"] if int(c["recovery_ticks_elapsed"]) == t_last)
                cp_p_mid = next(c for c in rr_p["checkpoints"] if int(c["recovery_ticks_elapsed"]) == t_mid)
                cp_c_mid = next(c for c in rr_c["checkpoints"] if int(c["recovery_ticks_elapsed"]) == t_mid)
                end_t_pert_vs_ctrl[s] = _map_score(cp_p_end["bundle"], target_map, "777") - _map_score(cp_c_end["bundle"], target_map, "777")
                end_t_pert_vs_sham[s] = _map_score(cp_p_end["bundle"], target_map, "777") - _map_score(cp_s_end["bundle"], target_map, "777")
                mid_t_pert_vs_ctrl[s] = _map_score(cp_p_mid["bundle"], target_map, "777") - _map_score(cp_c_mid["bundle"], target_map, "777")
            if end_t_pert_vs_ctrl:
                fam_rec_summary[rec_arm] = {
                    "n_seeds_matched": len(end_t_pert_vs_ctrl),
                    "end_pert_minus_control_target_o_ro_777": _mean_sd_map(end_t_pert_vs_ctrl),
                    "end_pert_minus_sham_target_o_ro_777": _mean_sd_map(end_t_pert_vs_sham),
                    "mid_pert_minus_control_target_o_ro_777": _mean_sd_map(mid_t_pert_vs_ctrl),
                    "end_pert_minus_control_signflip": exact_signflip_perm_p(list(end_t_pert_vs_ctrl.values())),
                }
        recovery_summaries[fam] = fam_rec_summary

    any_h_pass = bool(any(bool(h["reproducible_selective_causal_effect"]) for h in hypotheses.values()))
    passed_h_names = [k for k, h in hypotheses.items() if h["reproducible_selective_causal_effect"]]

    # Task-learning verification context (must be True for well-supported negative result Branch B):
    pre_a_vals = [float(pre_by_seed[s]["pre_bundle"]["A_o_ro_777"]) for s in sorted(pre_by_seed)]
    mean_pre_a = float(np.mean(pre_a_vals)) if pre_a_vals else 0.0
    pre_floor_hz = float(rule.get("learning_verified_pre_A_min_hz", 2.0))
    learning_pre_ok = bool(mean_pre_a > pre_floor_hz and pre_a_vals and all(v > 0.0 for v in pre_a_vals))
    step4_l1_ok = bool(step4_task_learning_context.get("step4_behavioral_gate_pass")) and float(step4_task_learning_context.get("s1_gain_wps_minus_nl", 0.0)) > 0.0
    task_learning_verified = bool(learning_pre_ok and step4_l1_ok)

    branch_b = bool((not any_h_pass) and task_learning_verified)
    return {
        "hypotheses": hypotheses,
        "passed_hypothesis_names": passed_h_names,
        "branch_A_reproducible_structure_function": any_h_pass,
        "branch_B_well_supported_negative_result": branch_b,
        "task_learning_verified_for_branch_B": task_learning_verified,
        "task_learning_verification_details": {
            "mean_pre_bundle_A_o_ro_777_hz": mean_pre_a,
            "pre_bundle_A_min_threshold_hz": pre_floor_hz,
            "all_seed_pre_A_o_ro_777_positive": bool(pre_a_vals and all(v > 0.0 for v in pre_a_vals)),
            "learning_pre_criterion_met": learning_pre_ok,
            "step4_official_behavioral_gate_pass": bool(step4_task_learning_context.get("step4_behavioral_gate_pass")),
            "step4_official_s1_gain_wps_minus_nl_hz": float(step4_task_learning_context.get("s1_gain_wps_minus_nl", 0.0)),
            "step4_l1_context_ok": step4_l1_ok,
        },
        "recovery_descriptive_by_family": recovery_summaries,
        "branch_B_ceiling_statement": NEGATIVE_RESULT_CEILING_NOTE,
        "comparison_type_note": "All branch perturbation causal claims use in_silico_model_reliance_only and algorithmic_level_only; acute probes are plasticity-OFF frozen clones.",
    }


def _compact_snapshot_view(r: dict[str, Any]) -> dict[str, Any]:
    v = {k: copy.deepcopy(val) for k, val in r.items() if k not in ("raw_labels", "a3d_config_dict")}
    return v


def _scalar_paths_for_obs_summary(r: dict[str, Any]) -> dict[str, float | None]:
    flat: dict[str, float | None] = {
        "E": float(r["E"]),
        "total_wiring_length_um": float(r["total_wiring_length_um"]),
        "mean_s_ampa": float(r["mean_s_ampa"]),
    }
    for k in MOTIF_STAT_KEYS + ("mean_in_degree", "in_degree_std", "out_degree_std"):
        flat[f"motif_{k}"] = float(r["motif_stats"][k])
    for k in ("modularity_Q_undirected_binary", "n_communities", "max_size", "mean_size", "mean_dominant_region_purity_size_ge_20"):
        val = r["struct_comm"].get(k)
        flat[f"struct_{k}"] = (float(val) if val is not None else None)
    for k in ("modularity_Q", "n_communities", "max_size", "mean_size", "within_minus_between_r", "mean_r_within_communities", "mean_r_between_communities"):
        val = r["coact_777"].get(k)
        flat[f"coact777_{k}"] = (float(val) if val is not None else None)
    for k in ("ari_comm_777_vs_888", "ari_comm_777_vs_spont"):
        flat[f"coact_cross_{k}"] = float(r["coact_cross"][k])
    for pk in ("min_hops", "mean_hops_reachable", "median_hops_reachable", "frac_targets_within_1_hop", "frac_targets_within_2_hops", "frac_targets_within_3_hops", "reachable_fraction", "weighted_cost_median_finite"):
        val = r["path_sens_to_O"].get(pk)
        flat[f"path_sens_O_{pk}"] = (float(val) if val is not None else None)
        val2 = r["path_patchA_to_O"].get(pk)
        flat[f"path_patchA_O_{pk}"] = (float(val2) if val2 is not None else None)
    for dk in ("frac_incoming_edges_from_sens_region", "frac_in_s_ampa_sum_from_sens_region", "frac_in_s_drive_sum_from_sens_region", "frac_incoming_edges_from_patchA", "frac_in_s_ampa_sum_from_patchA"):
        flat[f"directO_{dk}"] = float(r["direct_O_input_stats"][dk])
    for mk in ("A_orig", "B_map", "seq_or_route"):
        flat[f"stream777_{mk}_o_ro_diff_hz"] = float(r["stream_probes_777"][mk]["o_ro_diff_hz"])
    return flat


def summarize_observational_snapshots(snap_rows: list[dict[str, Any]], seeds: list[int]) -> dict[str, Any]:
    by_as = {(str(r["arm_label"]), int(r["seed"]), int(r["stage_index"])): r for r in snap_rows}
    cond_stage_summary: dict[str, Any] = {}
    for arm in ARMS_4:
        cond_stage_summary[arm] = {}
        for st in STAGES_3:
            rows_st = [by_as[(arm, int(s), int(st))] for s in seeds]
            flats = [_scalar_paths_for_obs_summary(r) for r in rows_st]
            keys_f = sorted(flats[0].keys())
            agg = {}
            for k in keys_f:
                vals = [f[k] for f in flats if f[k] is not None]
                agg[k] = (mean_sd_summary({int(s): float(f[k]) for s, f in zip(seeds, flats) if f[k] is not None}) if vals else None)
            cond_stage_summary[arm][str(st)] = agg

    # Early -> late paired per-seed deltas within each arm, and paired cross-arm contrast wps - wo and wps - nl on deltas.
    early_late_deltas: dict[str, Any] = {}
    delta_maps_by_arm: dict[str, dict[int, dict[str, float | None]]] = {a: {} for a in ARMS_4}
    for arm in ARMS_4:
        d_by_seed_list = []
        for s in seeds:
            f0 = _scalar_paths_for_obs_summary(by_as[(arm, int(s), 0)])
            f1 = _scalar_paths_for_obs_summary(by_as[(arm, int(s), 11)])
            d_s = {k: (float(f1[k] - f0[k]) if (f0[k] is not None and f1[k] is not None) else None) for k in f0}
            delta_maps_by_arm[arm][int(s)] = d_s
            d_by_seed_list.append(d_s)
        early_late_deltas[arm] = {}
        for k in sorted(d_by_seed_list[0].keys()):
            vals_s = {int(s): float(d[k]) for s, d in zip(seeds, d_by_seed_list) if d[k] is not None}
            early_late_deltas[arm][k] = mean_sd_summary(vals_s) if len(vals_s) == len(seeds) else None

    cross_arm_delta_contrasts = {}
    for other in ("weight_only", "no_learning", "episodic_reset"):
        cross_arm_delta_contrasts[f"weight_plus_structure_minus_{other}_on_delta_s11_minus_s0"] = {}
        keys_f = sorted(delta_maps_by_arm["weight_plus_structure"][int(seeds[0])].keys())
        for k in keys_f:
            diffs = []
            for s in seeds:
                v_w = delta_maps_by_arm["weight_plus_structure"][int(s)][k]
                v_o = delta_maps_by_arm[other][int(s)][k]
                if v_w is not None and v_o is not None:
                    diffs.append(float(v_w - v_o))
            if len(diffs) == len(seeds):
                cross_arm_delta_contrasts[f"weight_plus_structure_minus_{other}_on_delta_s11_minus_s0"][k] = exact_signflip_perm_p(diffs)

    # Cross-snapshot ARI from raw labels (O(n) label vectors, label-permutation invariant).
    cross_snapshot_ari: dict[str, Any] = {}
    for arm in ARMS_4:
        per_seed_ari: dict[str, dict[int, float]] = {"coact_777_s0_s5": {}, "coact_777_s0_s11": {}, "coact_777_s5_s11": {}, "struct_s0_s11": {}, "struct_s0_s5": {}, "struct_s5_s11": {}}
        for s in seeds:
            l0 = by_as[(arm, int(s), 0)]["raw_labels"]
            l5 = by_as[(arm, int(s), 5)]["raw_labels"]
            l11 = by_as[(arm, int(s), 11)]["raw_labels"]
            per_seed_ari["coact_777_s0_s5"][int(s)] = float(ari_labels(l0["coact_777"], l5["coact_777"]))
            per_seed_ari["coact_777_s0_s11"][int(s)] = float(ari_labels(l0["coact_777"], l11["coact_777"]))
            per_seed_ari["coact_777_s5_s11"][int(s)] = float(ari_labels(l5["coact_777"], l11["coact_777"]))
            per_seed_ari["struct_s0_s11"][int(s)] = float(ari_labels(l0["struct"], l11["struct"]))
            per_seed_ari["struct_s0_s5"][int(s)] = float(ari_labels(l0["struct"], l5["struct"]))
            per_seed_ari["struct_s5_s11"][int(s)] = float(ari_labels(l5["struct"], l11["struct"]))
        cross_snapshot_ari[arm] = {k: mean_sd_summary(v) for k, v in per_seed_ari.items()}

    # Region-pair mean matrices (6x6 small region matrices) early, late, delta.
    region_mats_summary: dict[str, Any] = {}
    for arm in ARMS_4:
        for kind, field in (("edge_count", "region_pair_edge_count"), ("s_ampa_sum", "region_pair_s_ampa_sum"), ("s_drive_sum", "region_pair_s_drive_sum")):
            m0 = np.mean([np.asarray(by_as[(arm, int(s), 0)]["region_matrices"][field], dtype=np.float64) for s in seeds], axis=0)
            m11 = np.mean([np.asarray(by_as[(arm, int(s), 11)]["region_matrices"][field], dtype=np.float64) for s in seeds], axis=0)
            region_mats_summary[f"{arm}_{kind}_early_mean"] = [[round(float(x), 6) for x in row] for row in m0]
            region_mats_summary[f"{arm}_{kind}_late_mean"] = [[round(float(x), 6) for x in row] for row in m11]
            region_mats_summary[f"{arm}_{kind}_delta_mean"] = [[round(float(x), 6) for x in row] for row in (m11 - m0)]

    return {
        "condition_by_stage_means_sd": cond_stage_summary,
        "early_to_late_deltas_per_arm": early_late_deltas,
        "cross_arm_early_to_late_delta_contrasts_descriptive": cross_arm_delta_contrasts,
        "cross_snapshot_ari_means_sd": cross_snapshot_ari,
        "region_pair_matrices_mean_and_delta": region_mats_summary,
    }


def summarize_motif_nulls(motif_obs_by_key: dict[str, dict[str, Any]], null_rows: list[dict[str, Any]], expected_n_null: int) -> dict[str, Any]:
    chunks: dict[tuple[str, str], list[dict[str, Any]]] = {}
    inv_by_gf: dict[tuple[str, str], list[bool]] = {}
    acc_swaps_by_gf: dict[tuple[str, str], list[float]] = {}
    for r in null_rows:
        k = (str(r["graph_key"]), str(r["family"]))
        chunks.setdefault(k, []).append(r)
        inv_by_gf.setdefault(k, []).extend([bool(x) for x in r.get("null_invariants_ok_list", [])])
        if r.get("accepted_swaps_values"):
            acc_swaps_by_gf.setdefault(k, []).extend([float(x) for x in r["accepted_swaps_values"]])

    per_graph = {}
    for gk, obs in sorted(motif_obs_by_key.items()):
        s_list = [st for r in chunks.get((gk, "spatial"), []) for st in r["null_stats_list"]]
        e_list = [st for r in chunks.get((gk, "er"), []) for st in r["null_stats_list"]]
        if not s_list or not e_list:
            per_graph[gk] = {"ok": False, "error": "missing null chunks", "n_spatial": len(s_list), "n_er": len(e_list)}
            continue
        spat_sum = metrics.summarize_against_nulls(obs, s_list, keys=MOTIF_STAT_KEYS)
        er_sum = metrics.summarize_against_nulls(obs, e_list, keys=MOTIF_STAT_KEYS)
        per_graph[gk] = {
            "ok": True,
            "n_spatial_null": len(s_list),
            "n_er_null": len(e_list),
            "expected_n_null_per_family": int(expected_n_null),
            "spatial_null_invariants_all_ok": bool(inv_by_gf.get((gk, "spatial"), []) and all(inv_by_gf[(gk, "spatial")])),
            "er_null_invariants_all_ok": bool(inv_by_gf.get((gk, "er"), []) and all(inv_by_gf[(gk, "er")])),
            "spatial_accepted_swaps_mean": (float(np.mean(acc_swaps_by_gf[(gk, "spatial")])) if acc_swaps_by_gf.get((gk, "spatial")) else 0.0),
            "against_spatial_degree_preserving_nulls": spat_sum,
            "against_erdos_renyi_nulls": er_sum,
        }

    # Group means of z-scores / enrichment across wps stages by family label encoded in graph_key group tag:
    group_z = {}
    groups: dict[str, list[str]] = {}
    for gk, blk in per_graph.items():
        if blk.get("ok") and "|" in gk:
            gname = gk.split("|", 1)[0]
            groups.setdefault(gname, []).append(gk)
    for gname, gks in sorted(groups.items()):
        group_z[gname] = {
            "n_graphs": len(gks),
            "min_possible_empirical_p_high_at_locked_n_null": (float(1.0 / (int(expected_n_null) + 1)) if int(expected_n_null) > 0 else None),
            "empirical_p_high_resolution_note": "empirical_p_high = (count(null >= obs) + 1)/(n_null + 1); report z_score and enrichment_ratio alongside p resolution floor",
            "spatial_mean_z": {}, "er_mean_z": {}, "spatial_frac_p_high_lt_0_05": {}, "er_frac_p_high_lt_0_05": {},
        }
        for mk in MOTIF_STAT_KEYS:
            zs_sp = [float(per_graph[gk]["against_spatial_degree_preserving_nulls"][mk]["z_score"]) for gk in gks if isinstance(per_graph[gk]["against_spatial_degree_preserving_nulls"][mk]["z_score"], (int, float)) and math.isfinite(float(per_graph[gk]["against_spatial_degree_preserving_nulls"][mk]["z_score"]))]
            zs_er = [float(per_graph[gk]["against_erdos_renyi_nulls"][mk]["z_score"]) for gk in gks if isinstance(per_graph[gk]["against_erdos_renyi_nulls"][mk]["z_score"], (int, float)) and math.isfinite(float(per_graph[gk]["against_erdos_renyi_nulls"][mk]["z_score"]))]
            p_sp = [float(per_graph[gk]["against_spatial_degree_preserving_nulls"][mk]["empirical_p_high"]) for gk in gks]
            p_er = [float(per_graph[gk]["against_erdos_renyi_nulls"][mk]["empirical_p_high"]) for gk in gks]
            group_z[gname]["spatial_mean_z"][mk] = float(np.mean(zs_sp)) if zs_sp else None
            group_z[gname]["er_mean_z"][mk] = float(np.mean(zs_er)) if zs_er else None
            group_z[gname]["spatial_frac_p_high_lt_0_05"][mk] = float(np.mean([p < 0.05 for p in p_sp]))
            group_z[gname]["er_frac_p_high_lt_0_05"][mk] = float(np.mean([p < 0.05 for p in p_er]))
    return {"per_graph": per_graph, "group_means_by_graph_group_tag": group_z}


def build_step5_manifests(seeds: list[int], code_version_str: str, is_official: bool, a3d_cfg_sample: dict[str, Any] | None, topology_sha_sample: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rule_stub = SimpleNamespace(arm="A", mechanism_origin="mechanistic_teacher", training_signal="none_mechanistic_local_equations")
    sample_cfg = A3DConfig.from_dict(a3d_cfg_sample) if a3d_cfg_sample else A3DConfig()
    obs_m: list[dict[str, Any]] = []
    caus_m: list[dict[str, Any]] = []

    extra_base = {"bptt_horizon_ms": 0.0, "step": 5, "is_official": bool(is_official), "r1_structural_birth_admission_used_as_evidence": False}
    m_obs = build_base_manifest(
        build_mc_config(sample_cfg, organism_seed=int(seeds[0])),
        rule_stub,
        seed=int(seeds[0]),
        code_version=str(code_version_str),
        comparison_type="unmatched_prediction",
        convergence_evidence={"step5_analysis_of_official_step4_lifetimes_not_D3_convergence_gate": True},
        causal_ablation_evidence={"observational_snapshot_analysis_paired_with_no_learning_weight_only_controls": True, "topology_sha256_initial": topology_sha_sample},
        extra={**extra_base, "manifest_scope": "observational_snapshot_and_null_analysis"},
    )
    obs_m.append(validate_manifest(m_obs))
    for fam, ct in (("assembly", "in_silico_model_reliance_only"), ("pathway_scramble", "in_silico_model_reliance_only"), ("central_vs_random_lesion", "in_silico_model_reliance_only")):
        for s in seeds:
            cm = build_base_manifest(
                build_mc_config(sample_cfg, organism_seed=int(s)),
                rule_stub,
                seed=int(s),
                code_version=str(code_version_str),
                comparison_type=ct,
                convergence_evidence={"step5_branch_experiment_not_D3_convergence_gate": True, "paired_branch_start_state_sha_verified": True},
                causal_ablation_evidence={
                    "paired_unperturbed_sham_branch": True,
                    "count_matched_control_perturbation_branch": True,
                    "acute_probes_plasticity_off_and_weights_bitwise_frozen": True,
                    "canonical_snapshot_unmodified_sha_verified": True,
                    "candidate_family": fam,
                },
                extra={**extra_base, "manifest_scope": "branch_causal_organization_test", "family": fam},
            )
            caus_m.append(validate_manifest(cm))
    return obs_m, caus_m


def assemble_step5_summary(
    snap_rows: list[dict[str, Any]],
    null_rows: list[dict[str, Any]],
    pre_probe_rows: list[dict[str, Any]],
    perturb_rows: list[dict[str, Any]],
    recovery_rows: list[dict[str, Any]],
    pair_change_rows: list[dict[str, Any]],
    step4_context: dict[str, Any],
    run_meta: dict[str, Any],
    causal_rule: dict[str, Any],
    audit_file_checks: dict[str, bool],
) -> dict[str, Any]:
    smoke = bool(run_meta.get("smoke_mode", False))
    is_official = bool(run_meta.get("is_official", not smoke)) and not smoke
    seeds = sorted({int(s) for s in run_meta.get("expected_seeds", sorted({int(r["seed"]) for r in snap_rows}))})
    n_stages_expected = STAGES_3 if not smoke else tuple(run_meta.get("smoke_stages", [0, 1, 2]))
    expected_arms = ARMS_4 if not smoke else tuple(run_meta.get("smoke_arms", list(ARMS_4)))

    # Filter main role rows when smoke includes pre-calib test rows (caller passes only target rows).
    snap_ok_rows = [r for r in snap_rows if r.get("ok") and not r.get("error")]
    expected_snap_keys = {(a, int(s), int(st)) for a in expected_arms for s in seeds for st in n_stages_expected}
    got_snap_keys = [(str(r["arm_label"]), int(r["seed"]), int(r["stage_index"])) for r in snap_rows]
    snap_exact_set = len(snap_rows) == len(expected_snap_keys) and set(got_snap_keys) == expected_snap_keys and len(set(got_snap_keys)) == len(got_snap_keys)

    all_snap_code = sorted({str(r.get("code_version")) for r in snap_rows + null_rows + pre_probe_rows + perturb_rows + recovery_rows})
    clean_single_cv = bool(len(all_snap_code) == 1 and all_snap_code[0] == str(run_meta.get("git_head_at_pool")) and run_meta.get("clean_working_tree_at_pool"))

    reprobe_max_diffs = [float(r["step4_official_reprobe_max_abs_diff"]) for r in snap_ok_rows if r.get("step4_official_reprobe_max_abs_diff") is not None]
    sample_sha_set = {str(r["coact_cross"]["sample_ids_sha256"]) for r in snap_ok_rows if "coact_cross" in r}

    # Topology and weight invariants per arm:
    topo_sha_by_key = {(str(r["arm_label"]), int(r["seed"]), int(r["stage_index"])): str(r["topology_sha256"]) for r in snap_ok_rows}
    sa_sha_by_key = {(str(r["arm_label"]), int(r["seed"]), int(r["stage_index"])): str(r["s_ampa_tensor_sha256"]) for r in snap_ok_rows}
    nl_topo_fixed = all(len({topo_sha_by_key.get(("no_learning", int(s), int(st))) for st in n_stages_expected}) == 1 for s in seeds) if ("no_learning" in expected_arms) else True
    wo_topo_fixed = all(len({topo_sha_by_key.get(("weight_only", int(s), int(st))) for st in n_stages_expected}) == 1 for s in seeds) if ("weight_only" in expected_arms) else True
    nl_weights_fixed = all(len({sa_sha_by_key.get(("no_learning", int(s), int(st))) for st in n_stages_expected}) == 1 for s in seeds) if ("no_learning" in expected_arms) else True
    nl_struct_ari_one = True
    if "no_learning" in expected_arms and set(n_stages_expected) >= {0, 5, 11} and all("raw_labels" in r for r in snap_ok_rows):
        for s in seeds:
            r0 = next(r for r in snap_rows if str(r["arm_label"]) == "no_learning" and int(r["seed"]) == int(s) and int(r["stage_index"]) == 0)
            r11 = next(r for r in snap_rows if str(r["arm_label"]) == "no_learning" and int(r["seed"]) == int(s) and int(r["stage_index"]) == 11)
            if abs(ari_labels(r0["raw_labels"]["struct"], r11["raw_labels"]["struct"]) - 1.0) > 1e-12:
                nl_struct_ari_one = False

    # Causal exact role set checks:
    expected_pert_keys = {(fam, role_name, int(s)) for fam, rm in FAMILY_ROLE_MAP.items() for role_name in rm.values() for s in seeds}
    got_pert_keys = [(str(r.get("family")), str(r.get("role")), int(r.get("seed", -1))) for r in perturb_rows]
    pert_exact_set = len(perturb_rows) == len(expected_pert_keys) and set(got_pert_keys) == expected_pert_keys and len(set(got_pert_keys)) == len(got_pert_keys)

    pre_sha_by_seed = {int(r["seed"]): str(r.get("pre_init_phys_state_sha", "")) for r in pre_probe_rows}
    branch_init_same_per_seed_fam = True
    target_map_consistent_per_seed_fam = True
    n_cut_matched_assembly = True
    n_cut_matched_central = True
    assembly_cut_nonzero = True
    perm_matched_pathway = True
    scramble_exc_inh_matched = True
    sham_noop_ok = True
    for s in seeds:
        for fam in FAMILY_ROLE_MAP:
            sub = [r for r in perturb_rows if int(r.get("seed", -1)) == int(s) and str(r.get("family")) == fam]
            if len(sub) != 3:
                branch_init_same_per_seed_fam = False
                target_map_consistent_per_seed_fam = False
                continue
            shas_sub = {str(r["init_phys_state_sha"]) for r in sub}
            if len(shas_sub) != 1 or (pre_sha_by_seed.get(int(s)) and next(iter(shas_sub)) != pre_sha_by_seed.get(int(s))):
                branch_init_same_per_seed_fam = False
            if len({(str(r["target_map"]), str(r["other_map"]), str(r.get("selection_sha256", ""))) for r in sub}) != 1:
                target_map_consistent_per_seed_fam = False
            by_role = {str(r["role"]): r for r in sub}
            roles = FAMILY_ROLE_MAP[fam]
            rp = by_role[roles["perturb"]]
            rc = by_role[roles["control"]]
            rs = by_role[roles["sham"]]
            if fam == "assembly":
                np_c = int(rp["perturbation"].get("n_cut", -1))
                nc_c = int(rc["perturbation"].get("n_cut", -2))
                if not (np_c == nc_c):
                    n_cut_matched_assembly = False
                if np_c <= 0:
                    assembly_cut_nonzero = False
            elif fam == "central_vs_random_lesion":
                np_c = int(rp["perturbation"].get("n_cut", -1))
                nc_c = int(rc["perturbation"].get("n_cut", -2))
                if not (np_c == nc_c):
                    n_cut_matched_central = False
                if np_c <= 0:
                    assembly_cut_nonzero = False
            elif fam == "pathway_scramble":
                np_s = int(rp["perturbation"].get("n_selected", -1))
                nc_s = int(rc["perturbation"].get("n_selected", -2))
                if np_s != nc_s or np_s <= 0:
                    perm_matched_pathway = False
                if int(rp["perturbation"].get("n_exc_edges_in_permutation", -1)) != int(rc["perturbation"].get("n_exc_edges_in_permutation", -2)):
                    scramble_exc_inh_matched = False
            # Sham exact noop:
            sh_p = rs["perturbation"]
            if int(sh_p.get("n_cut", 0)) != 0:
                sham_noop_ok = False
            if fam == "pathway_scramble" and int(sh_p.get("n_selected", 0)) != 0:
                sham_noop_ok = False

    # Recovery expected set:
    expected_rec_keys = {(str(r["branch_base_id"]), ra) for r in perturb_rows for ra in ("weight_only", "weight_plus_structure")}
    got_rec_keys = {(str(r.get("branch_base_id")), str(r.get("recovery_arm"))) for r in recovery_rows}
    rec_exact_set = len(recovery_rows) == len(expected_rec_keys) and got_rec_keys == expected_rec_keys and len(got_rec_keys) == len(recovery_rows)

    m_env_pair_by_seed_seg: dict[tuple[int, int], set[str]] = {}
    for r in recovery_rows:
        for seg_i, h in enumerate(r.get("m_env_segment_shas", [])):
            m_env_pair_by_seed_seg.setdefault((int(r["seed"]), seg_i), set()).add(str(h))
    m_env_streams_paired = bool(m_env_pair_by_seed_seg) and all(len(v) == 1 for v in m_env_pair_by_seed_seg.values())

    # Check window operator count identities:
    window_counts_ok = True
    for r in recovery_rows:
        sum_d_pr = sum(int(v) for v in r.get("d_pruned_by_cause_window", {}).values())
        sum_d_bc = sum(int(v) for v in r.get("d_born_by_cause_window", {}).values())
        op_b = int(r.get("operator_births_window", -1))
        op_p = int(r.get("operator_prunes_window", -1))
        ext_c = int(r.get("external_cut_prunes_window", -1))
        if not (sum_d_bc == op_b and sum_d_pr == op_p + ext_c and ext_c == 0):
            window_counts_ok = False

    pre_bundles_ok = bool(pre_probe_rows and all(r.get("ok") and r.get("pre_bundle", {}).get("nonfinite_ok") and r.get("pre_bundle", {}).get("weights_frozen_bitwise_all") for r in pre_probe_rows))

    # Motif null expected counts (exact per graph & family when official; smoke smaller via run_meta):
    n_null_locked = int(run_meta["n_null_per_family_locked"])
    graph_keys_expected = sorted(run_meta.get("motif_null_graph_keys_expected", []))
    null_counts_exact = True
    if graph_keys_expected:
        for gk in graph_keys_expected:
            for fam in ("spatial", "er"):
                cnt = sum(int(r.get("n_null_returned", 0)) for r in null_rows if str(r.get("graph_key")) == gk and str(r.get("family")) == fam and r.get("ok"))
                if cnt != n_null_locked:
                    null_counts_exact = False

    # Build manifests and validate:
    obs_m, caus_m = build_step5_manifests(
        seeds, str(run_meta.get("git_head_at_pool") or (all_snap_code[0] if all_snap_code else "unknown")), is_official,
        (snap_rows[0].get("a3d_config_dict") if snap_rows and "a3d_config_dict" in snap_rows[0] else None),
        (snap_rows[0].get("topology_sha256") if snap_rows and "topology_sha256" in snap_rows[0] else None),
    )
    manifests = obs_m + caus_m
    man_errs = []
    for m in manifests:
        try:
            validate_manifest(m)
        except Exception as exc:
            man_errs.append(str(exc))
    manifests_all_valid = (len(man_errs) == 0)
    causal_manifests_tagged = all(m["comparison_type"] == "in_silico_model_reliance_only" for m in caus_m) and len(caus_m) == 3 * len(seeds)

    # Pure observational summaries (only when schema complete enough; guard for smoke).
    have_full_obs = snap_exact_set and all("raw_labels" in r for r in snap_ok_rows) and len(n_stages_expected) == 3 and list(n_stages_expected) == [0, 5, 11]
    obs_summary = summarize_observational_snapshots(snap_ok_rows, seeds) if have_full_obs else {"skipped_smoke_incomplete_stage_set": True}

    pre_map_seeds = {int(r.get("seed", -1)) for r in pre_probe_rows}
    can_eval_causal = bool(pert_exact_set and rec_exact_set and pre_bundles_ok and pre_map_seeds == set(seeds) and len(pre_probe_rows) == len(seeds) and not smoke)
    if can_eval_causal:
        causal_eval = eval_causal_hypotheses(pre_probe_rows, perturb_rows, recovery_rows, causal_rule, step4_context, seeds)
    else:
        causal_eval = {
            "skipped_incomplete_rows_or_smoke_mode": True,
            "branch_A_reproducible_structure_function": False,
            "branch_B_well_supported_negative_result": False,
        }

    motif_keys_for_obs = {}
    for r in snap_ok_rows:
        gk_map = run_meta.get("motif_graph_key_by_row", {})
        row_k = f"{r['arm_label']}|{r['seed']}|{r['stage_index']}"
        if row_k in gk_map:
            motif_keys_for_obs[str(gk_map[row_k])] = r["motif_stats"]
    motif_null_summary = summarize_motif_nulls(motif_keys_for_obs, null_rows, n_null_locked) if (motif_keys_for_obs and null_rows) else {"skipped_smoke": True}

    # Synaptic change vs task performance summary (from pair_change_rows + official Step 4 stream/ridge deltas attached in row):
    syn_perf_corr = {}
    pair_keys_clean = [r for r in pair_change_rows if r.get("ok", True)]
    syn_keys = [
        "delta_E_total", "delta_s_ampa_sum_into_O", "common_surviving_mean_abs_ds_ampa",
        "added_at_late_not_early_into_O", "removed_from_early_not_late_into_O",
        "delta_s_ampa_sum_patchA_to_O", "added_at_late_patchA_to_O", "removed_from_early_patchA_to_O",
    ]
    perf_keys = ["delta_A_o_ro_s0_s11", "delta_B_o_ro_s0_s11", "delta_A_ridge_acc_s0_s11"]
    for arm in ARMS_4:
        sub = [r for r in pair_keys_clean if str(r.get("arm_label")) == arm]
        if len(sub) == len(seeds) and len(seeds) >= 3:
            syn_perf_corr[arm] = {
                "n_seeds": len(sub),
                "correlations": {
                    sk: {pk: exact_corr_perm_test([float(r[sk]) for r in sorted(sub, key=lambda r: int(r["seed"]))], [float(r[pk]) for r in sorted(sub, key=lambda r: int(r["seed"]))]) for pk in perf_keys}
                    for sk in syn_keys
                },
            }

    # Successful / unsuccessful seed groups on wps (B_map retention and A_orig retention groups).
    seed_group_analyses = {}
    wps_late_map = {(int(r["seed"])): r for r in snap_ok_rows if str(r["arm_label"]) == "weight_plus_structure" and int(r["stage_index"]) == (11 if 11 in n_stages_expected else n_stages_expected[-1])}
    nl_late_map = {(int(r["seed"])): r for r in snap_ok_rows if str(r["arm_label"]) == "no_learning" and int(r["stage_index"]) == (11 if 11 in n_stages_expected else n_stages_expected[-1])}
    if wps_late_map and len(wps_late_map) == len(seeds):
        pair_by_arm_seed = {(str(r["arm_label"]), int(r["seed"])): r for r in pair_keys_clean}
        for group_name, mname in (("B_map_late_retention_gain_gt_2Hz", "B_map"), ("A_orig_late_retention_gain_gt_2Hz", "A_orig")):
            vals_gain = {}
            for s in seeds:
                w_ro = float(wps_late_map[int(s)]["stream_probes_777"][mname]["o_ro_diff_hz"])
                n_ro = float(nl_late_map[int(s)]["stream_probes_777"][mname]["o_ro_diff_hz"])
                vals_gain[int(s)] = w_ro - n_ro
            high_seeds = sorted([s for s in seeds if vals_gain[int(s)] > float(causal_rule.get("seed_group_gain_threshold_hz", 2.0))])
            low_seeds = sorted([s for s in seeds if vals_gain[int(s)] <= float(causal_rule.get("seed_group_gain_threshold_hz", 2.0))])
            block = {
                "threshold_hz": float(causal_rule.get("seed_group_gain_threshold_hz", 2.0)),
                "late_gain_vs_no_learning_by_seed": {str(s): vals_gain[s] for s in seeds},
                "n_high": len(high_seeds),
                "n_low": len(low_seeds),
                "high_seeds": high_seeds,
                "low_seeds": low_seeds,
                "group_split_sufficient_both_ge_2": bool(len(high_seeds) >= 2 and len(low_seeds) >= 2),
            }
            if block["group_split_sufficient_both_ge_2"]:
                feats = {}
                for label_f in ("early_struct_Q", "early_coact_Q", "early_coact_within_between_diff", "late_coact_within_between_diff"):
                    fvals = {}
                    for s in seeds:
                        st_src = 0 if label_f.startswith("early") else (11 if 11 in n_stages_expected else n_stages_expected[-1])
                        r_src = next(r for r in snap_ok_rows if str(r["arm_label"]) == "weight_plus_structure" and int(r["seed"]) == int(s) and int(r["stage_index"]) == st_src)
                        if label_f.endswith("struct_Q"):
                            fvals[s] = float(r_src["struct_comm"]["modularity_Q_undirected_binary"])
                        elif label_f.endswith("coact_Q"):
                            fvals[s] = float(r_src["coact_777"]["modularity_Q"])
                        else:
                            fvals[s] = float(r_src["coact_777"]["within_minus_between_r"] if r_src["coact_777"]["within_minus_between_r"] is not None else 0.0)
                    feats[label_f] = exact_group_diff_perm_p([fvals[s] for s in high_seeds], [fvals[s] for s in low_seeds])
                if pair_by_arm_seed.get(("weight_plus_structure", int(seeds[0]))) is not None:
                    for label_f in ("delta_E_total", "delta_s_ampa_sum_into_O", "added_at_late_not_early_into_O", "removed_from_early_not_late_into_O"):
                        fvals = {int(s): float(pair_by_arm_seed[("weight_plus_structure", int(s))][label_f]) for s in seeds if ("weight_plus_structure", int(s)) in pair_by_arm_seed}
                        if len(fvals) == len(seeds):
                            feats[label_f] = exact_group_diff_perm_p([fvals[s] for s in high_seeds], [fvals[s] for s in low_seeds])
                block["feature_comparisons_high_minus_low"] = feats
            else:
                block["group_comparison_note"] = "Degenerate or insufficient group split (<2 seeds in one group); reporting raw group counts and gains verbatim without fabricated group comparisons."
            seed_group_analyses[group_name] = block

    # Assemble mechanical gate checks (smoke-aware via is_official flag: official checks all required when is_official=True).
    per_row_snap_flags_ok = bool(snap_ok_rows and all(
        r.get("graph_checks", {}).get("all_graph_checks_ok")
        and r.get("coact_cross", {}).get("all_recordings_nonfinite_ok")
        and r.get("coact_cross", {}).get("all_recordings_weights_frozen_bitwise")
        and r.get("coact_cross", {}).get("all_recordings_topology_unchanged")
        and float(r.get("coact_cross", {}).get("spont_m_env_abs_max", 1.0)) == 0.0
        and r.get("canonical_engine_physics_unchanged_by_all_probes")
        and int(r.get("coact_cross", {}).get("n_sampled_cells", 0)) == (512 if not smoke else int(run_meta.get("smoke_panel_size", 128)))
        and r.get("rule_parameters_count") == 0
        and r.get("K_latent") == 0
        and r.get("mechanisms_all_false") is True
        and int(r.get("e_modules_imported_count", -1)) == 0
        for r in snap_ok_rows
    ))

    reprobe_all_close = bool(
        (reprobe_max_diffs and all(d < 1e-9 for d in reprobe_max_diffs))
        if is_official else True
    )

    pert_rows_all_ok = bool(perturb_rows and all(
        r.get("ok") and r.get("init_phys_state_sha_matches_expected") and r.get("loaded_tick_matches_branch_start_tick")
        and r.get("lifetime_unchanged_by_perturb") and r.get("positions_unchanged_by_perturb")
        and r.get("nonfinite_ok_after_perturb") and r.get("probe_bare_engine_untouched")
        and r.get("acute_bundle", {}).get("nonfinite_ok") and r.get("acute_bundle", {}).get("weights_frozen_bitwise_all")
        and r.get("rule_parameters_count") == 0 and r.get("K_latent") == 0 and r.get("mechanisms_all_false") is True
        and r.get("comparison_type") == "in_silico_model_reliance_only"
        and int(r.get("e_modules_imported_count", -1)) == 0
        and all([
            r.get("logger_after_perturb", {}).get("logger_zero_drop_ok"),
            r.get("logger_after_perturb", {}).get("logger_newline_conservation_ok"),
            r.get("logger_after_perturb", {}).get("logger_window_identity_ok"),
            r.get("logger_after_perturb", {}).get("logger_retained_cap_ok"),
        ])
        for r in perturb_rows
    ))

    rec_rows_all_ok = bool(recovery_rows and all(
        r.get("ok") and r.get("input_post_ckpt_sha_ok") and r.get("lifetime_step_exact_monotonic")
        and r.get("m_env_all_segments_match_pure_schedule")
        and r.get("plasticity_flag_matches_arm") and r.get("structural_flag_matches_arm")
        and r.get("rule_parameters_count") == 0 and r.get("K_latent") == 0 and r.get("mechanisms_all_false") is True
        and r.get("curriculum_controller_disabled_during_recovery")
        and int(r.get("e_modules_imported_count", -1)) == 0
        and r.get("positions_unchanged_over_recovery")
        and int(r.get("spatial_index_rebuild_count_end", 0)) == 1
        and r.get("acct_imm_to_end_all", {}).get("partition_identities_ok")
        and r.get("acct_imm_to_end_into_O", {}).get("partition_identities_ok")
        and r.get("acct_imm_to_end_all", {}).get("lost_disjoint_from_imm_ok")
        and all([
            r.get("logger_over_recovery", {}).get("logger_zero_drop_ok"),
            r.get("logger_over_recovery", {}).get("logger_newline_conservation_ok"),
            r.get("logger_over_recovery", {}).get("logger_window_identity_ok"),
            r.get("logger_over_recovery", {}).get("logger_retained_cap_ok"),
        ])
        and all(
            c.get("graph_invariants_all_ok") and c.get("eng_bare_untouched_by_probe") and c.get("nonfinite_ok")
            and c.get("bundle", {}).get("nonfinite_ok") and c.get("bundle", {}).get("weights_frozen_bitwise_all")
            and c.get("positions_unchanged_bitwise") and int(c.get("spatial_index_rebuild_count", 0)) == 1
            for c in r.get("checkpoints", [])
        )
        for r in recovery_rows
    ))

    mech_checks = {
        "snap_rows_exact_expected_set_no_dup_no_error": bool(snap_exact_set and len(snap_ok_rows) == len(snap_rows)),
        "single_clean_code_version_matching_git_head": clean_single_cv,
        "official_flags_and_clean_working_tree_at_pool": bool(is_official and run_meta.get("clean_working_tree_at_pool")) if is_official else True,
        "snapshot_file_shas_verified_on_load_and_unchanged_after": bool(run_meta.get("input_snapshot_shas_unchanged_after") and run_meta.get("step4_raw_jsonl_sha_unchanged_after")),
        "step4_official_stream_reprobe_matches_all_216": (bool(len(reprobe_max_diffs) == len(snap_ok_rows) and reprobe_all_close) if is_official else True),
        "canonical_engines_untouched_by_snapshot_probes_and_clean_diet": per_row_snap_flags_ok,
        "sample_panel_512_fixed_identical_across_all_snapshots": bool(len(sample_sha_set) == 1) if snap_ok_rows else False,
        "no_learning_and_weight_only_topology_fixed_and_nl_weights_fixed": bool(nl_topo_fixed and wo_topo_fixed and nl_weights_fixed and nl_struct_ari_one),
        "motif_nulls_both_families_exact_counts_and_invariants": (
            bool(null_counts_exact and null_rows and all(r.get("ok") and r.get("all_null_invariants_ok") for r in null_rows) and all(float(r.get("accepted_swaps_mean") or 1.0) > 0.0 for r in null_rows if str(r.get("family")) == "spatial"))
            if is_official else True
        ),
        "causal_perturb_rows_exact_set_and_clean_and_logger_conserved": bool(pert_exact_set and pert_rows_all_ok and (len(pre_probe_rows) == len(seeds)) and pre_bundles_ok),
        "causal_branch_start_state_identical_and_maps_consistent_per_seed": bool(branch_init_same_per_seed_fam and target_map_consistent_per_seed_fam),
        "causal_counts_exact_matched_and_sham_noop": bool(
            n_cut_matched_assembly and n_cut_matched_central and perm_matched_pathway
            and scramble_exc_inh_matched and assembly_cut_nonzero and sham_noop_ok
            and all(r.get("perturbation", {}).get("multiset_s_ampa_preserved", True) for r in perturb_rows)
            and all(r.get("perturbation", {}).get("multiset_s_nmda_preserved", True) for r in perturb_rows)
            and all(r.get("perturbation", {}).get("multiset_s_gaba_preserved", True) for r in perturb_rows)
            and all(r.get("perturbation", {}).get("unselected_weights_unchanged_bitwise", True) for r in perturb_rows)
        ),
        "per_edge_audit_jsonl_files_complete_line_counts": bool(audit_file_checks.get("all_audit_files_line_counts_exact", False)),
        "causal_recovery_rows_exact_set_and_schedule_paired_and_accounting_exact": bool(rec_exact_set and rec_rows_all_ok and m_env_streams_paired and window_counts_ok),
        "manifests_all_valid_and_causal_in_silico_tagged": bool(manifests_all_valid and causal_manifests_tagged),
        "viewer_e2e_regression_pass": bool(run_meta.get("viewer_e2e_pass", True) if smoke else run_meta.get("viewer_e2e_pass", False)),
        "freeze_all_pins_ok_and_r1_admission_not_used_and_no_E": bool(run_meta.get("freeze_all_pins_ok")) and bool(run_meta.get("r1_admission_evidence_flag_false")) and bool(run_meta.get("e_experiments_run_zero")) and all(int(r.get("e_modules_imported_count", -1)) == 0 for r in (snap_rows + perturb_rows + recovery_rows)),
        "contains_forbidden_is_none": True,
    }

    failed_mech = [k for k, v in mech_checks.items() if not bool(v)]
    step5_mech_pass = bool(len(failed_mech) == 0)

    adv_checks = dict(mech_checks)
    if is_official:
        b_a = bool(causal_eval.get("branch_A_reproducible_structure_function"))
        b_b = bool(causal_eval.get("branch_B_well_supported_negative_result"))
        adv_checks["structure_function_relationship_OR_well_supported_negative_result"] = bool(b_a or b_b)
    failed_adv = [k for k, v in adv_checks.items() if not bool(v)]
    adv_pass = bool(step5_mech_pass and len(failed_adv) == 0)

    compact_snap = []
    for r in snap_ok_rows:
        v = _compact_snapshot_view(r)
        # Raw labels kept in gitignored raw JSONL; official summary keeps compact label digest only:
        compact_snap.append(v)

    doc = {
        "artifact": "mc_a3d_step5_organization",
        "step": 5,
        "is_official": bool(is_official),
        "smoke_mode": bool(smoke),
        "code_version_pool": (all_snap_code[0] if len(all_snap_code) == 1 else all_snap_code),
        "git_head_at_pool": run_meta.get("git_head_at_pool"),
        "pool_wall_time_sec": run_meta.get("pool_wall_time_sec"),
        "pool_wall_time_by_wave_sec": run_meta.get("pool_wall_time_by_wave_sec"),
        "expected_seeds": seeds,
        "arms": list(expected_arms),
        "stages": list(n_stages_expected),
        "mechanism_origin": "mechanistic_teacher",
        "arm": "A",
        "training_signal": "none_mechanistic_local_equations",
        "input_diet": "mechanistic_A_local_conductance_plant_diet",
        "latent_tau_prior": "K_latent=0_mechanistic_A_no_latent_channels",
        "bptt_horizon_ms": 0.0,
        "comparison_type": "unmatched_prediction",
        "causal_branch_comparison_type": "in_silico_model_reliance_only",
        "biological_claim_ceiling": "algorithmic_level_only",
        "e_experiments_run": 0,
        "new_biological_mechanisms_added_in_step5": False,
        "r1_structural_birth_admission_used_as_evidence": False,
        "dense_NxN_matrices_used_on_full_graph": False,
        "er_nulls_used_alone": False,
        "null_protocol_locked": run_meta.get("null_protocol_locked"),
        "causal_rule_locked": causal_rule,
        "step4_provenance_context": copy.deepcopy(step4_context),
        "observational_summary": obs_summary,
        "motif_null_comparisons": motif_null_summary,
        "synaptic_change_vs_task_performance_correlations": syn_perf_corr,
        "synaptic_pair_change_rows": pair_keys_clean,
        "successful_vs_unsuccessful_seed_group_analyses": seed_group_analyses,
        "causal_branch_results": causal_eval,
        "snapshot_compact_rows": compact_snap if not smoke else [],
        "pre_probe_compact_rows": [{k: v for k, v in r.items()} for r in pre_probe_rows] if not smoke else [],
        "causal_perturb_compact_rows": [{k: v for k, v in r.items() if k != "raw_labels"} for r in perturb_rows] if not smoke else [],
        "causal_recovery_compact_rows": [{k: v for k, v in r.items() if k != "checkpoints"} | {"checkpoints": [{ck: cv for ck, cv in c.items()} for c in r.get("checkpoints", [])]} for r in recovery_rows] if not smoke else [],
        "summary_manifests": manifests,
        "manifest_validation_errors": man_errs,
        "manifests_all_valid": bool(manifests_all_valid),
        "freeze_all_pins_ok": bool(run_meta.get("freeze_all_pins_ok", False)),
        "step5_mechanical_gate_pass": step5_mech_pass,
        "step5_mechanical_gate_checks": mech_checks,
        "step5_mechanical_gate_failed_checks": failed_mech,
        "step5_advance_gate_pass": adv_pass,
        "step5_advance_gate_checks": adv_checks,
        "step5_advance_gate_failed_checks": failed_adv,
        "step5_advance_rule": "mechanical_gate_pass AND (reproducible selective causal structure-function H1/H2/H3 OR (task learning verified AND no H1-H3 reproducible selective effect)) — both outcomes pre-declared valid advances",
    }
    assert_no_dense_node_pair_tensors(doc, n_cells=4000 if not smoke else int(run_meta.get("smoke_n", 400)) * 10)
    assert _contains_forbidden(doc) is None, "Forbidden phrase found in assembled Step 5 doc"
    return doc
