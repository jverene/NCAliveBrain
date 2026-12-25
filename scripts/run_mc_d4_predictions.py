#!/usr/bin/env python3
"""D4: generate falsifiable biological relevance predictions and run quantitative tests where public data allow.

Reads ONLY measured result JSONs (never invents numbers). Every prediction carries explicit
`falsifier`, `alternative_explanation`, `biological_test_sketch`, `comparison_type` (never
`controlled_perturbation_matched`), `biological_claim_ceiling='algorithmic_level_only'`,
`claim_scope`, `input_diet`, `latent_tau_prior`, `bptt_horizon_ms`, `mechanism_origin`,
`training_signal`, and validated `manifests`.

Semantics of `passed_falsifier_test`: `True` means the prediction SURVIVED its pre-stated falsifier
rule (was not falsified on that test); `False` means the falsifier fired (prediction falsified on
that test — reported prominently, never hidden). `None` means no matched biological test data
exist and it has NOT been biologically tested (`status='model_only_untested_on_matched_biology'`).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.provenance import (
    build_base_manifest,
    claim_scope_label,
    validate_manifest,
)

CLAIM_AB = "distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"


def _load(p: Path) -> dict[str, Any] | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _manifest(comparison_type: str, seed: int, extra: dict[str, Any]) -> dict[str, Any]:
    cfg = MicrocircuitConfig.for_arm("A", seed=seed)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    m = build_base_manifest(
        eng, eng.rule, seed=seed, code_version=code_version(), comparison_type=comparison_type,
        convergence_evidence=extra.get("convergence_evidence", "see referenced D1/D3 measured fractions"),
        causal_ablation_evidence=extra.get("causal_ablation_evidence", "see referenced D2 ablation outcomes (reported with pass/fail flags)"),
        extra=extra,
    )
    return validate_manifest(m)


def _base_fields(
    pid: str, title: str, lane: str, arm: str, mech_origin: str, ts: str, diet: dict[str, Any],
    tau_prior: str, bptt_ms: float, comparison_type: str, src_mech: str, test_prereg_status: str,
) -> dict[str, Any]:
    return {
        "id": pid, "title": title, "source_model_lane": lane, "source_mechanism_origin": src_mech,
        "arm": arm, "mechanism_origin": mech_origin, "training_signal": ts,
        "input_diet": {"allowed_groups": list(diet.get("allowed_groups", [])), "K_latent": diet.get("K_latent", 0)},
        "latent_tau_prior": str(tau_prior), "bptt_horizon_ms": float(bptt_ms),
        "comparison_type": comparison_type, "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label(comparison_type, "algorithmic_level_only"),
        "test_preregistration_status": test_prereg_status,
    }


def _manifest_field_diet_matches(p: dict[str, Any], m: dict[str, Any]) -> bool:
    return (
        set(m["input_diet"]["allowed_groups"]) == set(p["input_diet"]["allowed_groups"])
        and int(m["input_diet"]["K_latent"]) == int(p["input_diet"]["K_latent"])
        and m["latent_tau_prior"] == p["latent_tau_prior"]
        and m["comparison_type"] == p["comparison_type"]
        and _manifest_ok_diet_mode(m)
    )


def _manifest_ok_diet_mode(m: dict[str, Any]) -> bool:
    return str(m["input_diet"]["mode"]) in ("E-strict", "E-assisted", "E-noLatent", "mechanistic")


def main() -> None:
    t0 = time.time()
    ddir = ROOT / "docs" / "data"
    d1 = _load(ddir / "mc_d1_summary.json")
    d2s = _load(ddir / "mc_d2_summary.json")
    d2_sw = _load(ddir / "mc_d2_scale_sweep_E-strict.json") or (_load(ddir / f"mc_d2_scale_sweep_{d2s['arm']}.json") if d2s else None)
    d2_sc = _load(ddir / f"mc_d2_scramble_{d2s['arm']}.json") if d2s else None
    d2_mv = _load(ddir / f"mc_d2_menv_{d2s['arm']}.json") if d2s else None
    d2_tau = _load(ddir / f"mc_d2_tau_{d2s['arm']}.json") if d2s else None
    _ = d2_tau
    d3 = _load(ddir / "mc_d3_convergence.json")
    r4 = _load(ddir / "mc_r4_calibration.json")
    r5 = _load(ddir / "mc_r5_continual_lesions.json")

    if d2s is None:
        raise SystemExit("D4 requires docs/data/mc_d2_summary.json measured before generating predictions")
    d2_arm = str(d2s["arm"])
    d2_ckm = d2s.get("ckpt_meta") or {}
    d2_diet = d2_ckm.get("input_diet") or {}
    d2_bptt = float(d2_ckm.get("bptt_horizon_ms", 0.0))
    trace_gate = bool(d2s.get("baseline_above_chance_learning_for_trace_claims", False))
    d2_trace_caveat = (
        f"Trace-specific causal interpretation is licensed by baseline above-chance gate (`baseline_above_chance_learning_for_trace_claims={trace_gate}`)."
        if trace_gate else
        f"Baseline arm `{d2_arm}` did NOT pass above-chance learning gate for trace claims (`baseline_above_chance_learning_for_trace_claims=False`); predictions grounded in D2 trace measurements are EXPLORATORY candidate hypotheses with that negative baseline explicitly attached, never emergence evidence."
    )

    predictions: list[dict[str, Any]] = []

    # P1: trace tau vs Delta_50 scaling prediction (D2 scale_latent_decay measured outcomes reported honestly)
    sw_base = (d2_sw or {}).get("baseline_agg", {})
    sw_evals = (d2_sw or {}).get("evaluation", [])
    obs_ratios = {str(e["gamma"]): e.get("point_prediction_evaluation", {}).get("observed_ratio") for e in sw_evals}
    obs_dirs = {str(e["gamma"]): bool(e.get("direction_match_only")) for e in sw_evals}
    all_pass_sw = (d2_sw or {}).get("all_predictions_pass")
    p1 = _base_fields(
        "D4_P1_trace_tau_delay50_scaling",
        "Local trace time-constant perturbation shifts half-maximal reward-delay learning point (Delta_50)",
        "discovery_emergence_D2", d2_arm, d2_ckm.get("mechanism_origin", "meta_learned_functional_objective"),
        d2_ckm.get("training_signal", "unknown"), d2_diet, str(d2_diet.get("latent_tau_prior", "log_spaced")), d2_bptt,
        "unmatched_prediction", "model_channel_tau_intervention_in_silico_only",
        "falsifier_rule_fixed_in_D4_generator_before_running_D4; model-side scale_sweep outcomes already measured and reported verbatim",
    )
    p1.update({
        "algorithmic_hypothesis": "A local credit-assignment mechanism depends on a temporary local state whose persistence time constant bounds the maximum delay over which pre/post activity remains creditable.",
        "distinctive_prediction": "Multiplying effective decay timescale of the credit-relevant trace variable by gamma<1 (faster decay) shifts half-effect reward delay Delta_50 downward (and by gamma>1 upward), with Delta_50 approximately proportional to effective trace timescale; selective trace shortening should hurt long-delay acquisition before short-delay acquisition.",
        "alternative_explanation": "Delay dependence arises instead from network-level steady-state rate adaptation, homeostatic excitability, or readout-only temporal summation that would NOT scale systematically with a specific internal trace channel's tau_k when perturbed alone (or would shift immediate and delayed metrics identically).",
        "falsifier": "Biological falsifier: in a matched local circuit with an experimentally manipulable synaptic trace timescale, selectively shortening that timescale (gamma~0.5) does NOT decrease half-maximal delay learning point Delta_50 relative to baseline (95% CI of log Delta_50 ratio contains 1.0 and mean log-ratio >= 0), or increases it. Model-side falsifier recorded in model_evidence: pre-registered scale_latent_decay overall_pass=False (reported verbatim below).",
        "biological_test_sketch": "In acute cortical slice or in vivo optogenetically controllable synaptic-trace model circuit, run a multi-animal trace-conditioning delay generalization curve across >=6 log-spaced cue-outcome delays. Perturb trace persistence selectively (e.g. phosphatase/kinase activity or genetically encoded trace-stabilization domain with local specificity and measured target engagement; control viral fluorophore and temperature/light-matched stimulation) at two factor levels (faster vs slower trace clearance), measuring acquisition gain vs untrained/delayed-shuffled controls, and estimate Delta_50 by non-increasing isotonic regression with paired animal bootstrap CIs.",
        "model_finding_reference": f"docs/data/mc_d2_scale_sweep_{d2_arm}.json (arm={d2_arm}, channel_k={d2_sw.get('channel_k') if d2_sw else None}); {d2_trace_caveat}",
        "model_evidence": {
            "baseline_Delta_50_ms": sw_base.get("Delta_50_ms"), "baseline_censoring": sw_base.get("censoring"),
            "period_ms_fixed": sw_base.get("period_ms_fixed"),
            "predicted_direction_match_by_gamma": obs_dirs, "observed_Delta50_ratio_by_gamma": obs_ratios,
            "point_band_and_direction_all_pass": (d2_sw or {}).get("point_band_and_direction_all_pass"),
            "all_predictions_pass_prereg": all_pass_sw,
            "quantitative_tau_emp_correspondence": (d2_sw or {}).get("quantitative_tau_emp_correspondence"),
        },
        "real_data_test": {
            "status": "model_only_untested_on_matched_biology",
            "passed_falsifier_test": None,
            "falsifier_rule": "Requires matched biological selective trace-timescale perturbation with delay-generalization curves; not available in downloaded datasets (controlled_perturbation_matched_count=0).",
            "model_side_prereg_test_passed": all_pass_sw,
            "passed_falsifier_test_note": "null = biological test NOT performed (no matched real perturbation data); model-side pre-registered test result reported separately above.",
        },
    })
    predictions.append(p1)

    # P2: Scramble selectivity S_sel delayed vs immediate
    sc_null = (d2_sc or {}).get("random_channel_selection_null", {})
    p2 = _base_fields(
        "D4_P2_trace_scramble_delayed_selectivity",
        "Selective trace-state disruption preferentially impairs delayed relative to immediate responding",
        "discovery_emergence_D2", d2_arm, d2_ckm.get("mechanism_origin", "meta_learned_functional_objective"),
        d2_ckm.get("training_signal", "unknown"), d2_diet, str(d2_diet.get("latent_tau_prior", "log_spaced")), d2_bptt,
        "unmatched_prediction", "in_silico_model_reliance_only_for_model_scrambles_unmatched_prediction_for_biological_hypothesis",
        "falsifier_rule_fixed_in_D4_generator; model S_sel outcomes already measured",
    )
    p2.update({
        "algorithmic_hypothesis": "Some plasticity-relevant variable retains pre/post coincidence information transiently between stimulus and outcome so that disrupting that variable degrades long-delay credit assignment more than fast post-stimulus responding.",
        "distinctive_prediction": f"Scrambling the credit-weighted trace variable selectively reduces delayed acquisition/expression (L_delay) more than immediate/post-cue readout (L_imm), yielding S_sel = L_delay - L_imm > 0 above other-channel/random-channel nulls, whereas scrambling non-trace synaptic state perturbs both equally or immediate more. Model measured clean gain S_sel reference: target channel {sc_null.get('target_channel')}.",
        "alternative_explanation": "Channel scramble degrades general network excitability or immediate visual drive equally at both windows (non-selective state corruption), or apparent selectivity is only regression to the mean of noisy probe estimates.",
        "falsifier": "Biological falsifier: perturbing a candidate trace state produces L_delay - L_imm <= 0 (paired difference of performance losses with 95% CI including 0 or negative) across animals/tasks when delayed learning was demonstrably present pre-perturbation (baseline gain > chance and unaffected by vehicle). Model-side warning: in_silico_model_reliance_only scrambles on a non-learning baseline cannot support trace mechanism claims (gate state recorded in model_evidence).",
        "biological_test_sketch": "Use within-animal paired perturbation of a candidate local plasticity trace substrate (or temporally patterned optogenetic interference tuned to the trace window vs stimulus window) with three matched test readouts on the same prepared tissue/animal cohort: (a) short-interval stimulus-outcome learning (immediate control), (b) long-interval trace conditioning with identical marginal sensory and outcome statistics, (c) non-specific arousal/motion control metrics. Pre-register primary S_sel = (Perf_clean_delay - Perf_pert_delay) - (Perf_clean_imm - Perf_pert_imm) and compare against random-region perturbation and non-target molecular state controls across >=6 animals.",
        "model_finding_reference": f"docs/data/mc_d2_scramble_{d2_arm}.json; {d2_trace_caveat}",
        "model_evidence": {
            "target_random_channel_null": sc_null,
            "clean_gain_delay_mean_hz": (d2_sc or {}).get("clean_gain_delay_mean_hz"),
            "clean_gain_imm_mean_hz": (d2_sc or {}).get("clean_gain_imm_mean_hz"),
            "s_ampa_positive_control_S_sel_mean": (d2_sc or {}).get("s_ampa_positive_control_S_sel_mean"),
            "model_scramble_comparison_type": "in_silico_model_reliance_only",
            "baseline_trace_claim_gate_passed": trace_gate,
        },
        "real_data_test": {
            "status": "model_only_untested_on_matched_biology",
            "passed_falsifier_test": None,
            "falsifier_rule": "Requires matched biological pathway/trace-state perturbation on delayed and immediate readouts; not present in public datasets downloaded here.",
            "model_side_selectivity_above_random_null": sc_null.get("target_exceeds_random_single_channel_null95") if trace_gate else False,
            "model_side_note": "Model-side S_sel is in_silico_model_reliance_only and additionally gated by baseline above-chance learning.",
        },
    })
    predictions.append(p2)

    # P3: M_env timing / phasic outcome window dependence (from D2 menv measured JSON)
    ob = (d2_mv or {}).get("outcome_window_mod_blocked", {})
    menv_drop = ob.get("paired_unblocked_minus_blocked_gain_drop_hz")
    menv_p = ob.get("perm_p_one_sided_unblocked_gt_blocked")
    p3 = _base_fields(
        "D4_P3_phasic_modulator_timing_over_tonic_level",
        "Outcome-window phasic modulator timing rather than integrated tonic modulator amount drives delayed credit",
        "discovery_emergence_D2", d2_arm, d2_ckm.get("mechanism_origin", "meta_learned_functional_objective"),
        d2_ckm.get("training_signal", "unknown"), d2_diet, str(d2_diet.get("latent_tau_prior", "log_spaced")), d2_bptt,
        "unmatched_prediction", "in_silico_modulator_timing_manipulation_unmatched_prediction_biologically",
        "falsifier_rule_fixed_in_D4_generator; D2 menv outcomes already measured",
    )
    p3.update({
        "algorithmic_hypothesis": "Local plasticity reads phasic modulatory gating overlapping transient local traces within the outcome window (three-factor coincidence), so temporally displacing or suppressing phasic modulator within that window reduces credit assignment even if total modulator presence over a trial is matched.",
        "distinctive_prediction": "Suppressing modulatory gain specifically during [out_start, out_end) or delaying M_env outside the trace lifetime reduces delayed acquisition gain relative to baseline stream, whereas shifting reward by small amounts within the trace lifetime preserves graded acquisition (gain decreases with delay proportional to trace decay).",
        "alternative_explanation": "Plasticity integrates average modulator concentration over a broad window or responds to tonic average reward rate; if so, redistributing the same total modulator dose out of the immediate outcome window changes delayed acquisition little once integrated dose is matched.",
        "falsifier": "Biological falsifier: with total integrated modulatory dose and sensory stimulation matched, blocking phasic release in the outcome window produces NO reduction in delayed learning gain (paired difference unblocked minus blocked <= 0 or 95% CI upper bound within 10% of unblocked gain) while baseline unblocked learning is significantly above no-learning controls.",
        "biological_test_sketch": "Pair classical trace conditioning (cue -> variable delay -> outcome) with temporally precise optogenetic/dialysis control of the relevant neuromodulatory projection (e.g. VTA dopamine or basal forebrain ACh depending on circuit; fluorophore and opsin-negative controls). Compare four dose-matched schedules across >=8 animals per arm counterbalanced: (i) natural phasic outcome pulse, (ii) outcome-window phasic block with compensated tonic background, (iii) same pulse delayed by +0.5x and +2x trace timescale outside trace lifetime, (iv) shuffled-reward non-contingent control. Measure pre-outcome anticipatory neural/behavioral metric on held-out probe days with local plasticity state readouts.",
        "model_finding_reference": f"docs/data/mc_d2_menv_{d2_arm}.json; {d2_trace_caveat}",
        "model_evidence": {
            "outcome_window_mod_blocked": ob, "delay_reward_shift_curves_summary": (d2_mv or {}).get("delay_reward_shift_curves_summary"),
            "measured_gain_drop_hz": menv_drop, "measured_perm_p_one_sided": menv_p,
        },
        "real_data_test": {
            "status": "model_only_untested_on_matched_biology",
            "passed_falsifier_test": None,
            "falsifier_rule": "Requires dose-matched phasic modulator window perturbation data not present in downloaded datasets.",
            "model_side_direction_supported": bool(menv_drop is not None and menv_drop > 0.0 and (menv_p is not None and menv_p < 0.05)) if trace_gate else False,
        },
    })
    predictions.append(p3)

    # P4 & P5: Real-data tested predictions using R4 held-out TF and cross-session summary stats (explicit post-R4-summary test status documented)
    if r4 is not None:
        sh = r4["stationary_and_heldout"]
        base_blk = sh["baseline_uncalibrated"]
        cal_sum = sh["calibrated_summary_across_5_starts"]
        tf_agg = sh["heldout_tf_aggregated_across_starts"]
        base_per_tf = base_blk["heldout"]["per_tf"]
        tf_keys = sorted(tf_agg.keys(), key=lambda k: float(k))
        improved_tfs = []
        for k in tf_keys:
            mv = tf_agg[k]["mean_norm_mse"]
            bv = base_per_tf.get(k, {}).get("normalized_mse_over_fit_scales")
            if mv is not None and bv is not None and mv < bv:
                improved_tfs.append(k)
        n_tf_improved = len(improved_tfs)
        mean_ho_cal = cal_sum["heldout_mean_norm_mse"]
        mean_ho_base = base_blk["heldout"]["mean_normalized_mse_across_tfs"]
        # Falsifier rule: survives iff mean held-out norm MSE lower than baseline AND >=3/4 held-out TFs improve AND fraction of CEM starts beating baseline > 0.5
        frac_starts_better = float(sh["fraction_starts_improving_heldout_vs_baseline"])
        p4_survives = bool(mean_ho_cal < mean_ho_base and n_tf_improved >= 3 and frac_starts_better > 0.5)

        _cfg_a = MicrocircuitConfig.for_arm("A")
        cfg4_diet = {"allowed_groups": list(_cfg_a.input_diet.allowed_groups), "K_latent": int(_cfg_a.input_diet.K_latent)}
        p4 = _base_fields(
            "D4_P4_summary_fit_generalizes_heldout_temporal_frequencies",
            "Five-parameter summary-stat calibrated cortical point-neuron model generalizes to unseen drifting-grating temporal frequencies",
            "reference_R4_calibration", "A_cem_calibrated", "mechanistic_teacher",
            "CEM summary-statistic fit on cal TF=2.0 Hz and spontaneous windows only (plasticity OFF during sim; GCaMP external)", cfg4_diet, "log_spaced", 0.0,
            "unmatched_prediction", "mechanistic_teacher_calibrated_not_emergent",
            "posthoc_test_rule_written_after_R4_eval_summary_existed_not_blindly_preregistered_explicitly_labelled_as_such",
        )
        p4.update({
            "algorithmic_hypothesis": "Matching a small set of global firing/correlation/dF-F summary statistics constrains recurrent coupling and sensory gain sufficiently to predict response statistics at temporal frequencies not used in fitting.",
            "distinctive_prediction": "A CEM-calibrated parameter vector (fit only at calibration TF and spontaneous windows) predicts lower scale-normalized error on held-out temporal frequencies [1, 4, 8, 15] Hz than the uncalibrated prior parameter vector on held-out model seeds and condition multisets (both population summary vectors and orientation tuning R(ori) RMSE).",
            "alternative_explanation": "CEM fit overfits 6 calibration summary numbers (equifinality/mode collapse along weakly constrained directions), improving training-fit loss (~0.33 vs ~179 baseline) while failing to generalize out-of-condition stimulus frequency content.",
            "falsifier": f"Falsifier fires (passed_falsifier_test=False) if mean held-out normalized MSE of calibrated mean ({mean_ho_cal if mean_ho_cal is not None else 'NA'}) is NOT below uncalibrated baseline ({mean_ho_base}), OR fewer than 3 of {len(tf_keys)} held-out TFs individually improve over baseline, OR fraction of 5 CEM starts beating baseline held-out MSE is <= 0.5. All thresholds in this rule fixed before running D4 generator; computed on R4 metrics that already existed (not blind pre-registration — explicitly labelled).",
            "biological_test_sketch": "Already tested against measured held-out TF summary statistics from Allen Visual Coding 2P primary VISp session (conditions at held-out TFs not used in CEM fit, evaluated on 2 model seeds and fixed prereg real target vectors with primary fit_scales unchanged); true independent biological replication still requires additional animals/sessions beyond those 3 specimens.",
            "model_finding_reference": "docs/data/mc_r4_calibration.json (stationary_and_heldout, heldout_tf_aggregated_across_tfs, fraction_starts_improving_heldout_vs_baseline); mechanism_origin='mechanistic_teacher' (A arm, NOT emergent).",
            "model_evidence": {
                "cal_mean_heldout_norm_mse": mean_ho_cal, "baseline_mean_heldout_norm_mse": mean_ho_base,
                "heldout_tf_aggregated_across_starts": tf_agg, "baseline_heldout_per_tf": base_per_tf,
                "improved_tf_keys": improved_tfs, "n_tfs_improved": n_tf_improved, "fraction_cem_starts_beating_baseline_heldout": frac_starts_better,
                "mechanism_label_note": CLAIM_AB,
            },
            "real_data_test": {
                "status": "tested_heldout_real_data",
                "dataset_source": r4["nwb_files"][0]["filename"] if r4.get("nwb_files") and isinstance(r4["nwb_files"][0], dict) and "filename" in r4["nwb_files"][0] else "Allen Visual Coding 2P primary VISp session",
                "measured_model_value": {
                    "calibrated_mean_heldout_normalized_mse_over_fit_scales": mean_ho_cal,
                    "calibrated_per_tf_mean_norm_mse": {k: tf_agg[k]["mean_norm_mse"] for k in tf_keys},
                    "calibrated_per_tf_R_ori_pearson_r_mean": {k: tf_agg[k].get("mean_R_ori_pearson_r") for k in tf_keys},
                    "n_tfs_improved_over_baseline": n_tf_improved,
                },
                "measured_real_value": {
                    "note": "Real target summary vectors used to score model MSE are measured real Allen dF/F summary vectors at held-out TFs; comparison baseline is uncalibrated model on the same real targets.",
                    "baseline_uncalibrated_model_mean_heldout_normalized_mse": mean_ho_base,
                    "baseline_per_tf_norm_mse": {k: base_per_tf.get(k, {}).get("normalized_mse_over_fit_scales") for k in tf_keys},
                    "fraction_of_5_cem_starts_beating_baseline": frac_starts_better,
                },
                "falsifier_rule": "Survives falsification (passed_falsifier_test=True) iff cal_mean_ho_mse < base_mean_ho_mse AND n_tfs_improved >= 3 AND fraction_starts_beating_baseline > 0.5.",
                "passed_falsifier_test": p4_survives,
            },
        })
        predictions.append(p4)

        # P5: Cross-session transfer to 2 other specimens' held-out sessions without refit (natural session condition -> out_of_condition_natural? Use unmatched_prediction for held-out session generalization since cross-session recording is a new session condition; tag out_of_condition_natural explicitly is also defensible — use unmatched_prediction and note session state conditions uncontrolled)
        cross_cal = cal_sum["cross_session_mean_norm_mse"]
        cross_base = base_blk["cross_session_mean_norm_mse"]
        p5_survives = bool(cross_cal is not None and cross_base is not None and cross_cal < cross_base and mean_ho_cal < mean_ho_base)
        p5 = _base_fields(
            "D4_P5_cross_session_zero_refit_summary_transfer",
            "Calibrated summary fit transfers across two held-out mouse specimens' independent imaging sessions without refitting",
            "reference_R4_calibration", "A_cem_calibrated", "mechanistic_teacher",
            "CEM fit on primary specimen session only; tested zero-refit on 2 held-out specimens/sessions", cfg4_diet, "log_spaced", 0.0,
            "out_of_condition_natural", "mechanistic_teacher_calibrated_not_emergent",
            "posthoc_test_rule_written_after_R4_eval_summary_existed_explicitly_labelled; cross-session is out-of-condition natural recording condition",
        )
        p5.update({
            "algorithmic_hypothesis": "Parameters identified from population summary statistics on one animal's VISp session capture shared recurrent/gain relationships generalizable across excitatory L2/3 populations in other animals, beyond single-animal idiosyncratic tuning.",
            "distinctive_prediction": "Without refitting any parameter or rescaling fit scales, calibrated parameters yield lower scale-normalized summary MSE on held-out sessions from 2 independent specimens (all 6 summary statistics including spontaneous and orientation/TF metrics) than uncalibrated prior parameters.",
            "alternative_explanation": "5-start calibrated parameters absorbed session-specific spontaneous rate/correlation offsets or depth/indicator expression differences specific to primary specimen (equifinality to session state), failing to transfer to other Cre lines/specimens.",
            "falsifier": "Survives iff mean cross-session normalized MSE across the 2 held-out sessions for calibrated fits is strictly below uncalibrated baseline cross-session MSE (AND primary held-out TF mean MSE also below baseline); otherwise falsifier fires. Computed on already-summarized R4 cross-session fields (post-hoc rule timing explicitly disclosed).",
            "biological_test_sketch": "Uses measured data from two independent Allen NWB three_session_A VISp excitatory sessions (`real_heldout_sessions` in prereg; wkf 652268512 specimen 643479450 Slc17a7-IRES2-Cre and wkf 545670200 specimen 529503639 Emx1-IRES-Cre), evaluated with primary fit_scales_vec unchanged and zero refit. Differences in transgenic Cre line or locomotion fraction across sessions are uncontrolled state variables — tagged out_of_condition_natural, NOT a controlled causal test.",
            "model_finding_reference": "docs/data/mc_r4_calibration.json (stationary_and_heldout cross_session fields, cross_session_scale_note); mechanism_origin='mechanistic_teacher' (A arm, not emergent).",
            "model_evidence": {
                "cal_cross_session_mean_norm_mse": cross_cal, "baseline_cross_session_mean_norm_mse": cross_base,
                "per_start_cross_session": [{"start_index": b["start_index"], "cross_session_mean_norm_mse": b["cross_session_mean_norm_mse"], "per_session": b["cross_session"]} for b in sh["calibrated_per_start"]],
                "baseline_per_session": base_blk["cross_session"],
            },
            "real_data_test": {
                "status": "tested_natural_condition",
                "dataset_source": "Allen Visual Coding 2P two held-out sessions (wkf 652268512 and wkf 545670200; independent specimens from prereg)",
                "measured_model_value": {"calibrated_mean_cross_session_norm_mse": cross_cal, "calibrated_primary_heldout_norm_mse": mean_ho_cal},
                "measured_real_value": {"baseline_model_mean_cross_session_norm_mse": cross_base, "baseline_primary_heldout_norm_mse": mean_ho_base, "scale_note": sh.get("cross_session_scale_note")},
                "falsifier_rule": "Survives (passed_falsifier_test=True) iff cal_cross_session_mean_norm_mse < base_cross_session AND cal_primary_heldout_norm_mse < base_primary_heldout_norm_mse.",
                "passed_falsifier_test": p5_survives,
            },
        })
        predictions.append(p5)

    # P6: R5 developmental anatomy-vs-function prediction (from R5 measured JSON if present; else model-only design grounded in R1 structural_birth metric caveat)
    p6 = _base_fields(
        "D4_P6_resource_budget_anatomy_vs_function_decoupling",
        "Structural synaptogenesis budget buys gross edge addition and functional compensation without exact blueprint restoration",
        "reference_R5_developmental_lesion_lane", "A_laminar_lesion_recovery", "mechanistic_teacher",
        "mechanistic local plasticity plus radius/Gaussian spatial structural birth on fixed soma positions (f_theta frozen)", {"allowed_groups": list(MicrocircuitConfig.for_arm("A").input_diet.allowed_groups), "K_latent": int(MicrocircuitConfig.for_arm("A").input_diet.K_latent)}, "log_spaced", 0.0,
        "unmatched_prediction", "mechanistic_teacher_not_emergent",
        "falsifier_rule_fixed_in_D4_generator_before_running_D4; R5 measured values read dynamically from mc_r5_continual_lesions.json",
    )
    dev_b = ((r5 or {}).get("lesions") or {}).get("aggregate", {}).get("developmental_birth_budget_scaling") if r5 else None
    r5_rec = ((r5 or {}).get("lesions") or {}).get("aggregate", {}).get("recovery_arms") if r5 else {}
    p6_evidence = {"developmental_birth_budget_scaling": dev_b, "per_arm_reformation_and_function": None, "measured": False}
    if r5_rec:
        p6_evidence["per_arm_reformation_and_function"] = {
            an: {
                "unique_exact_reformation_fraction": r5_rec[an]["unique_exact_reformation_fraction"],
                "post_minus_no_learning_rate_hz": r5_rec[an]["post_minus_no_learning_post_rate_hz"],
                "gross_added_pairs_mean": r5_rec[an]["gross_added_pairs_present_at_end_mean"],
                "net_edge_change_mean": r5_rec[an]["net_edge_change_mean"],
            }
            for an in r5_rec
        }
        p6_evidence["measured"] = True
        bvp = ((r5 or {}).get("lesions") or {}).get("aggregate", {}).get("birth_vs_plasticity_only_contrasts")
        if bvp is not None:
            p6_evidence["birth_vs_plasticity_only_contrasts"] = bvp
        by_b = (bvp or {}).get("by_birth_arm", {})
        gross_by = dev_b.get("budget_arm_names", []) if dev_b else []
        p6_evidence["model_side_descriptive_components_not_biological_pass"] = {
            "low_high_gross_added": [r5_rec[an]["gross_added_pairs_present_at_end_mean"] for an in gross_by] if gross_by and all(an in r5_rec for an in gross_by) else None,
            "low_high_exact_reformation_fraction": [r5_rec[an]["unique_exact_reformation_fraction"]["mean"] for an in gross_by] if gross_by and all(an in r5_rec for an in gross_by) else None,
            "birth_minus_plasticity_only_rate_diffs_hz": {an: by_b[an]["paired_post_minus_plasticity_only_rate_hz"]["mean"] for an in by_b},
            "birth_minus_plasticity_only_perm_p_two_sided": {an: by_b[an]["perm_p_two_sided_vs_plasticity_only"] for an in by_b},
            "note": "Model-side components are descriptive in-silico measurements reported alongside pre-lesion weak-decoding caveat; biological falsification test remains NOT performed (passed_falsifier_test=None).",
        }
    p6.update({
        "algorithmic_hypothesis": "After a focal excitatory pathway synapse loss on a fixed soma lattice, homeostatic/spatially local synaptogenesis samples physically nearby candidate pairs rather than reading a stored wiring blueprint; recovery of population readout firing therefore depends on bulk excitation restoration and local reweighting more than on re-creating the exact original lost (src, dst) synapses.",
        "distinctive_prediction": "Increasing birth budget cap increases gross newly present synapses and net edge count monotonically on average, whereas exact reformation of originally lost (src,dst) pairs remains small and grows far slower than gross birth, and functional recovery gain over a frozen-edge plasticity-off control can occur without corresponding exact reformation (dissociation between exact anatomy restoration and functional compensation).",
        "alternative_explanation": "Compensation in silico occurs via direct re-formation of exact lesioned projections (blueprint restoration dominates), or additional structural births are inert bulk connections that do not influence readout function while synaptic plasticity alone accounts for all recovery.",
        "falsifier": f"Falsifier fires in model scaling block if measured functional gain vs no-learning does NOT dissociate from exact reformation — specifically if high birth budget does not exceed low budget in gross added pairs (scaling with budget absent), OR if functional gain vs plasticity-only control is zero/negative everywhere so neither gross nor exact anatomy drove functional recovery (compare functional_recovery_gain of birth arms vs synaptic_plasticity_only arm directly, not only vs no_learning). Biologically: if lesion recovery selectively restores exact pre-lesion synapse identities (clonal/engram-specific reformation disproportionately exceeding random distance-weighted candidate rate) rather than non-specific local compensatory synapses, blueprint-independent sampling is falsified.",
        "biological_test_sketch": "Biologically testable in longitudinal two-photon spine imaging after focal dendritic spine ablation / pathway lesion (e.g. single-dendrite or local L4/L2/3 spine ablation with tracked dendritic arbors over days): track exact reappearance of individual ablated spines at identical postsynaptic sites (exact reformation) vs new spine formation on nearby dendritic shafts (gross new synapses) vs population/recall functional readout restoration, across conditions manipulating structural turnover budget (e.g. local protein synthesis or trophic support modulation). Compare functional recovery animals matched on gross spine addition but differing in exact-site reformation.",
        "model_finding_reference": "docs/data/mc_r5_continual_lesions.json (lesions.aggregate.developmental_birth_budget_scaling and recovery_arms); R1 structural_birth single-metric admission caveat also recorded in docs/data/mechanism_admissions.json.",
        "model_evidence": p6_evidence,
        "real_data_test": {
            "status": "model_only_untested_on_matched_biology",
            "passed_falsifier_test": None,
            "falsifier_rule": "No longitudinal real per-spine re-formation tracking dataset downloaded here; biological comparison type for model-only anatomy vs function data remains model predictions (manifests for lesions in R5 are in_silico_model_reliance_only, biological hypothesis here is unmatched_prediction).",
            "model_side_measured_available": p6_evidence["measured"],
        },
    })
    predictions.append(p6)

    # Validate every prediction through a manifest mirroring its exact comparison_type/arm/diet fields
    manifests = []
    for i, p in enumerate(predictions):
        base_arm = p["arm"] if p["arm"] in ("A", "E-strict", "E-assisted", "E-noLatent") else "A"
        cfg = MicrocircuitConfig.for_arm(base_arm, seed=900 + i)
        cfg.input_diet.allowed_groups = list(p["input_diet"]["allowed_groups"])
        cfg.input_diet.K_latent = int(p["input_diet"]["K_latent"])
        tp = str(p["latent_tau_prior"])
        cfg.input_diet.latent_tau_prior = tp if tp in ("log_spaced", "uniform_tau", "random_loguniform") else "log_spaced"
        cfg.validate()
        eng = MicrocircuitEngine(cfg, B=1, device="cpu")
        m = build_base_manifest(
            eng, eng.rule, seed=900 + i, code_version=code_version(), comparison_type=p["comparison_type"],
            convergence_evidence="see referenced D1/D3 measured convergence fractions in docs/data/",
            causal_ablation_evidence="see referenced D2/R5 intervention outcomes (reported verbatim with pass/fail booleans)",
            extra={
                "arm": p["arm"], "mechanism_origin": p["mechanism_origin"], "training_signal": p["training_signal"],
                "bptt_horizon_ms": float(p["bptt_horizon_ms"]), "experiment": p["id"],
                "source_model_lane": p["source_model_lane"], "source_mechanism_origin": p["source_mechanism_origin"],
            },
        )
        m = validate_manifest(m)
        assert _manifest_field_diet_matches(p, m)
        manifests.append(m)

    for p in predictions:
        p["real_data_test"]["comparison_type"] = p["comparison_type"]
        p["real_data_test"]["claim_scope"] = p["claim_scope"]
        p["real_data_test"]["pre_specified_threshold"] = p["real_data_test"].get("falsifier_rule")

    out = {
        "record_type": "measured_D4_biological_relevance_predictions",
        "protocol_doc": "docs/D4_PROTOCOL.md",
        "passed_falsifier_test_semantics": "True = prediction survived its stated falsifier rule on that test; False = falsifier fired (reported honestly); None = no matched biological test data so biological falsification test NOT performed (null, never counted as pass).",
        "predictions": predictions,
        "n_predictions": len(predictions),
        "n_with_quantitative_real_data_tests": sum(1 for p in predictions if p["real_data_test"]["status"] != "model_only_untested_on_matched_biology"),
        "n_surviving_real_data_tests": sum(1 for p in predictions if p["real_data_test"].get("passed_falsifier_test") is True),
        "n_falsified_on_real_data_tests": sum(1 for p in predictions if p["real_data_test"].get("passed_falsifier_test") is False),
        "controlled_perturbation_matched_count": 0,
        "biological_claim_ceiling": "algorithmic_level_only",
        "AB_canonical_label": CLAIM_AB,
        "manifests": manifests,
        "code_version": code_version(),
        "wall_sec": time.time() - t0,
    }

    # Validate manifests again (with extra overrides on input_diet etc. via build_base_manifest) and write
    for m in out["manifests"]:
        validate_manifest(m)
    out_p = ddir / "mc_d4_predictions.json"
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    md = render_d4_markdown(out)
    exp_path = ROOT / "docs/EXPERIMENTS.md"
    txt = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    begin, end = "<!-- MC_D4_BEGIN -->", "<!-- MC_D4_END -->"
    if begin in txt and end in txt:
        new_txt = txt.split(begin)[0] + begin + "\n" + md + "\n" + end + txt.split(end)[1]
    else:
        new_txt = txt.rstrip() + "\n\n" + begin + "\n" + md + "\n" + end + "\n"
    exp_path.write_text(new_txt, encoding="utf-8")
    print(f"[d4] wrote {out_p} ({out['n_predictions']} predictions; real-data tested={out['n_with_quantitative_real_data_tests']}, survived={out['n_surviving_real_data_tests']}, falsified={out['n_falsified_on_real_data_tests']}) and EXPERIMENTS.md MC_D4 block", flush=True)


def render_d4_markdown(d: dict[str, Any]) -> str:
    lines = [
        "## Microcircuit D4 — Biological relevance: falsifiable predictions with claim ceilings and quantitative tests",
        "",
        f"- Protocol: `{d['protocol_doc']}` (committed before D4 runs). `biological_claim_ceiling='algorithmic_level_only'`, `controlled_perturbation_matched_count = {d['controlled_perturbation_matched_count']}` (never claimed: no matched real pathway perturbation data exist). `passed_falsifier_test` semantics: {d['passed_falsifier_test_semantics']}",
        f"- Counts: predictions `{d['n_predictions']}`, with quantitative real-data tests `{d['n_with_quantitative_real_data_tests']}` (survived `{d['n_surviving_real_data_tests']}`, falsified on test `{d['n_falsified_on_real_data_tests']}`), model-only pending biological test `{d['n_predictions'] - d['n_with_quantitative_real_data_tests']}`.",
        f"- Claim ceiling: even convergence/emergence in our models licenses at most *\"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks.\"* It never establishes what biological evolution did or which molecule implements a trace. A/B/C canonical label: *{d['AB_canonical_label']}*.",
        "",
        "| ID | Title | Arm / mechanism_origin | comparison_type | Real test status | Real test outcome (survived falsifier?) | Claim scope |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in d["predictions"]:
        rt = p["real_data_test"]
        st = rt.get("passed_falsifier_test")
        st_s = "SURVIVED" if st is True else ("FALSIFIED" if st is False else "not tested on matched biology (null)")
        lines.append(
            f"| {p['id']} | {p['title']} | {p['arm']} / {p['mechanism_origin']} | {p['comparison_type']} | {rt['status']} | {st_s} | {p['claim_scope'].replace("|", "/")} |"
        )
    lines.append("")
    for p in d["predictions"]:
        rt = p["real_data_test"]
        lines += [
            f"#### {p['id']} — {p['title']}",
            "",
            f"- Source lane / provenance: `{p['source_model_lane']}`, `source_mechanism_origin={p['source_mechanism_origin']}`, `mechanism_origin={p['mechanism_origin']}`, `arm={p['arm']}`, `bptt_horizon_ms={p['bptt_horizon_ms']}`, `input_diet.allowed_groups={p['input_diet']['allowed_groups']}` (`K_latent={p['input_diet']['K_latent']}`, `latent_tau_prior={p['latent_tau_prior']}`).",
            f"- Test timing honesty (`test_preregistration_status`): `{p['test_preregistration_status']}`.",
            f"- **Algorithmic hypothesis:** {p['algorithmic_hypothesis']}",
            f"- **Distinctive prediction:** {p['distinctive_prediction']}",
            f"- **Alternative explanation it discriminates from:** {p['alternative_explanation']}",
            f"- **Falsifier:** {p['falsifier']}",
            f"- **Biological test sketch:** {p['biological_test_sketch']}",
            f"- **Model finding reference:** {p['model_finding_reference']}",
            f"- **Comparison type & claim scope:** `{p['comparison_type']}` — {p['claim_scope']}",
            f"- **Real-data test result (`{rt['status']}`):** falsifier rule `{rt.get('falsifier_rule')}` -> `passed_falsifier_test = {rt.get('passed_falsifier_test')}`; measured model values `{json.dumps(rt.get('measured_model_value'), default=str)[:500]}`; measured reference values `{json.dumps(rt.get('measured_real_value'), default=str)[:500]}`.",
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
