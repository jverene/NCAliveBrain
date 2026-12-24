#!/usr/bin/env python3
"""R4 external GCaMP + Allen Visual Coding 2P real-data summary-statistic calibration.

Pipeline (strict order, tested after each stage):
1. `--part pre-register`:
   Extracts measured dF/F summary targets, held-out summaries and condition-matched locomotion
   statistics from 3 verified excitatory GCaMP6f VISp NWB sessions (Allen Brain Map public RMA/NWB
   downloads). Freezes protocol, observation model constants, parameter priors/bounds, CEM
   hyperparameters, 5 random start initial draws, and quantitative equifinality criteria into
   `docs/data/mc_r4_targets_prereg.json`. This file MUST be committed & pushed before `--part calibrate`.
2. `--part calibrate`:
   Verifies prereg file bytes equal git HEAD committed blob (`git rev-parse HEAD:<path>` ==
   `git hash-object <path>`). Runs 5-start cross-entropy method (CEM) in log-parameter space on
   arm A conductance plant on `v1_laminar` scaffold (`plasticity_enabled=False` during sim, frozen
   weights), matching 6 stationary dF/F summary statistics via external `observation.simulate_gcamp_dff`
   (never training spikes to imitate dF/F directly — mapping is spikes -> GCaMP kinetics -> camera dF/F
   -> summary stats; parameter updates via derivative-free CEM on scalar plant/drive parameters).
   Uses common random numbers (`model_seed` and `obs_seed` fixed across all CEM candidates).
3. `--part eval`:
   Evaluates calibrated and uncalibrated models on held-out temporal frequencies (never in fit),
   cross-session held-out mice (no refit), locomotion natural condition (`comparison_type` =
   `out_of_condition_natural` — NEVER clean causal perturbation, never `controlled_perturbation_matched`
   since no matched biological pathway perturbation data are obtained), log-space central-difference
   sensitivity analysis, and pre-registered quantitative equifinality analysis. Updates parameter
   provenance ledger (`measured`, `literature`, `inferred` separated) when `--update-ledger`.

Claim ceilings: `biological_claim_ceiling='algorithmic_level_only'`; we never call calibrated
dynamics ground-truth cortical dynamics; only "calibrated model summary-statistic fit".
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
import sys
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit.allen_2p import (
    STANDARD_ORIS_DEG,
    SUMMARY_NAMES,
    compute_real_locomotion_condition_matched,
    compute_real_stationary_reference,
    extract_allen_session,
)
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.observation import (
    GCAMP6F_LITERATURE_LANDMARKS,
    derive_gcamp6f_effective_taus,
)
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import (
    ParameterProvenanceLedger,
    _contains_forbidden,
    build_base_manifest,
    claim_scope_label,
    validate_manifest,
)
from ncalive_brain.microcircuit.r4_protocol import (
    R4_PARAM_BOUNDS,
    R4_PARAM_NAMES,
    R4_START_THETA,
    cal_loss_from_model_out,
    cal_worker,
    eval_worker,
    float_list_to_theta,
    simulate_model_groups,
    theta_to_float_list,
)

PREREG_REL_PATH = "docs/data/mc_r4_targets_prereg.json"
PREREG_PATH = ROOT / PREREG_REL_PATH
LEDGER_PATH = ROOT / "docs" / "data" / "parameter_provenance.json"
MICRONS_SUMMARY_PATH = ROOT / "docs" / "data" / "mc_microns_static_summary.json"

NWB_SPECS = [
    {
        "role": "primary_fit_heldout_and_locomotion",
        "wkf_id": 516878322, "exp_id": 504637623, "specimen_id": 497589976,
        "cre_driver": "Cux2-CreERT2", "depth_um": 175.0,
        "filename": "Exc6f_NWB_516878322_exp504637623_spec497589976_d175.nwb",
        "transgenic_lines": ["Camk2a-tTA", "Cux2-CreERT2", "Ai93(TITL-GCaMP6f)"],
    },
    {
        "role": "heldout_session_2",
        "wkf_id": 652268512, "exp_id": 652094901, "specimen_id": 643479450,
        "cre_driver": "Slc17a7-IRES2-Cre", "depth_um": 175.0,
        "filename": "Exc6f_NWB_652268512_exp652094901_spec643479450_d175.nwb",
        "transgenic_lines": ["Ai93(TITL-GCaMP6f)", "Camk2a-tTA", "Slc17a7-IRES2-Cre"],
    },
    {
        "role": "heldout_session_3",
        "wkf_id": 545670200, "exp_id": 545446482, "specimen_id": 529503639,
        "cre_driver": "Emx1-IRES-Cre", "depth_um": 175.0,
        "filename": "Exc6f_NWB_545670200_exp545446482_spec529503639_d175.nwb",
        "transgenic_lines": ["Emx1-IRES-Cre", "Camk2a-tTA", "Ai93(TITL-GCaMP6f)"],
    },
]

RMA_DISCOVERY_URL = "https://api.brain-map.org/api/v2/data/query.json?q=model::OphysExperiment,rma::include,specimen(donor(transgenic_lines)),targeted_structure&num_rows=all"
ALLENSDK_RUNNING_SPEED_SOURCE_URL = "https://github.com/allenInstitute/AllenSDK/blob/master/allensdk/core/brain_observatory_nwb_data_set.py"

# Fixed trial presentation order (non-monotonic permutation of 8 standard orientations so no systematic sweep order)
CAL_TRIAL_ORI_ORDER = [0.0, 90.0, 45.0, 135.0, 180.0, 270.0, 225.0, 315.0]


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def verify_prereg_committed(path: Path = PREREG_PATH, repo_root: Path = ROOT) -> dict[str, Any]:
    rel = str(path.resolve().relative_to(repo_root.resolve()))

    def git_out(*args: str) -> str:
        r = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)
        if r.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
        return r.stdout.strip()

    blob_head = git_out("rev-parse", f"HEAD:{rel}")
    blob_work = git_out("hash-object", str(path))
    commit = git_out("log", "-1", "--format=%H", "--", rel)
    info = {
        "path": rel, "head_blob_sha1": blob_head, "work_blob_sha1": blob_work,
        "matches_head_blob": bool(blob_head == blob_work), "prereg_commit": commit,
    }
    if not info["matches_head_blob"]:
        raise SystemExit(
            f"Pre-registration file {rel} differs from committed HEAD blob "
            f"(work={blob_work}, head={blob_head}). Commit & push prereg BEFORE running model calibration."
        )
    return info


def build_sim_jobs_from_protocol(pr: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    proto = pr["protocol"]
    obs_cfg = pr["obs_cfg"]
    base = {
        "model_seed": int(proto["model_seed_cem"]),
        "n_cells": int(proto["n_cells_model"]),
        "mean_in_degree": float(proto["mean_in_degree_model"]),
        "n_sub": int(proto["n_sub"]),
        "roi_sub_seed": int(proto["roi_sub_seed"]),
        "pref_seed": int(proto["lgn_pref_seed"]),
        "t_spont_ms": float(proto["t_spont_ms"]),
        "trial_period_ms": float(proto["trial_period_ms"]),
        "grating_on_ms": float(proto["grating_on_ms"]),
        "response_offset_ms": float(proto["response_offset_ms"]),
        "resp_frames_model": int(proto["resp_frames_primary"]),
        "frame_hz_cam": float(pr["nwb_files"][0]["measured_frame_hz"]),
        "obs_cfg": dict(obs_cfg),
        "num_threads": 1,
    }
    cal_trials = [[float(o), float(proto["cal_tf_hz"])] for o in proto["cal_trial_ori_order"]]
    sim_cal = copy.deepcopy(base)
    sim_cal["groups"] = [{"name": "cal", "trials": cal_trials, "gain_mult": 1.0}]
    sim_cal["loco_pair"] = None

    sim_stat_held = copy.deepcopy(base)
    groups_stat = [{"name": "cal", "trials": cal_trials, "gain_mult": 1.0}]
    for tf in proto["heldout_tfs_hz"]:
        groups_stat.append(
            {
                "name": f"heldout_tf_{float(tf)}",
                "trials": [[float(o), float(tf)] for o in STANDARD_ORIS_DEG],
                "gain_mult": 1.0,
            }
        )
    sim_stat_held["groups"] = groups_stat
    sim_stat_held["loco_pair"] = None

    sim_loco = copy.deepcopy(base)
    conds = pr["real_locomotion"]["by_threshold_cm_s"]["2.0"]["conditions_used"]
    n_rep = int(pr["real_locomotion"]["by_threshold_cm_s"]["2.0"]["n_stat_per_cond_drawn"])
    loc_trials_base = [[float(c["ori"]), float(c["tf"])] for _rep in range(n_rep) for c in conds]
    sim_loco["groups"] = [
        {"name": "loc_stat", "trials": loc_trials_base, "gain_mult": 1.0},
        {"name": "loc_loc", "trials": loc_trials_base, "gain_mult": float(proto["model_loco_gain_mult"])},
        {"name": "loc_ctrl", "trials": loc_trials_base, "gain_mult": 1.0},
    ]
    sim_loco["loco_pair"] = {"stat_group": "loc_stat", "loc_group": "loc_loc"}
    sim_loco["loco_pair_control"] = {"stat_group": "loc_stat", "loc_group": "loc_ctrl"}
    sim_loco["loc_group_gain_mult_meta"] = float(proto["model_loco_gain_mult"])
    return sim_cal, sim_stat_held, sim_loco


def run_precheck_model(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_rows = []
    for theta_label, theta in [("start_default", R4_START_THETA)]:
        job = {
            "model_seed": 42, "n_cells": int(args.n_cells_model), "mean_in_degree": 32.0,
            "n_sub": 100, "roi_sub_seed": 2024, "pref_seed": 1234,
            "t_spont_ms": 4000.0, "trial_period_ms": 1200.0, "grating_on_ms": 1100.0,
            "response_offset_ms": 150.0, "resp_frames_model": 28,
            "frame_hz_cam": 1000.0 / 32.3,
            "obs_cfg": {"peak_dff_per_spike": 0.2, "f0_photons": 1500.0, "read_noise_dff": 0.01, "obs_seed": 777},
            "num_threads": 1,
            "groups": [{"name": "cal", "trials": [[float(o), 2.0] for o in STANDARD_ORIS_DEG], "gain_mult": 1.0}],
        }
        res = simulate_model_groups(theta, job)
        res_slim = {
            "theta_label": theta_label, "n_cells": int(args.n_cells_model),
            "finite": res["finite"], "mean_E_rate_hz_full": res["mean_E_rate_hz_full"],
            "mean_I_rate_hz_full": res["mean_I_rate_hz_full"], "mean_L23E_sub_spike_rate_hz": res["mean_L23E_sub_spike_rate_hz"],
            "T_sim_ms": res["T_sim_ms"], "wall_sec": res["wall_sec"],
            "ticks_per_sec": res["T_sim_ms"] / max(1e-6, res["wall_sec"]),
            "summary_dict_cal": (res.get("by_group", {}).get("cal", {}) or {}).get("summary_dict"),
        }
        out_rows.append(res_slim)
        print(f"[r4 precheck-model] N={args.n_cells_model} E_rate={res['mean_E_rate_hz_full']:.2f}Hz L23E_rate={res['mean_L23E_sub_spike_rate_hz']:.2f}Hz wall={res['wall_sec']:.2f}s summary={res_slim['summary_dict_cal']['vector'] if res_slim['summary_dict_cal'] else None}", flush=True)
    out = {"results": out_rows, "total_wall_sec": time.perf_counter() - t0, "code_version": code_version()}
    wd = ROOT / args.work_dir
    wd.mkdir(parents=True, exist_ok=True)
    (wd / f"r4_model_precheck_N{args.n_cells_model}.json").write_text(json.dumps(_json_safe(out), indent=2, allow_nan=False) + "\n")
    return out


def run_pre_register(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    nwb_files_meta = []
    sessions = []
    for spec in NWB_SPECS:
        p = ROOT / "data" / "allen_v2p" / "nwb" / spec["filename"]
        s = extract_allen_session(p)
        if s["indicator"] != "GCaMP6f" or s["location"] != "VISp":
            raise RuntimeError(f"Unexpected indicator/location in {p.name}: {s['indicator']} / {s['location']}")
        sessions.append(s)
        nwb_files_meta.append(
            {
                **spec,
                "download_url": f"https://api.brain-map.org/api/v2/well_known_file_download/{spec['wkf_id']}",
                "rma_discovery_query_url": RMA_DISCOVERY_URL,
                "sha256": sha256_file(p),
                "file_size_bytes": int(s["file_size_bytes"]),
                "n_rois": int(s["n_rois"]),
                "n_frames": int(s["n_frames"]),
                "indicator": s["indicator"],
                "location": s["location"],
                "imaging_depth_um": s["imaging_depth_um"],
                "measured_frame_period_ms": s["measured_frame_period_ms"],
                "measured_frame_hz": s["measured_frame_hz"],
                "neuropil_r_mean": s["neuropil_r_mean"],
                "hdf5_paths_used": {
                    "dff_data": "processing/brain_observatory_pipeline/DfOverF/imaging_plane_1/data",
                    "dff_timestamps": "processing/brain_observatory_pipeline/DfOverF/imaging_plane_1/timestamps",
                    "running_speed_data": "processing/brain_observatory_pipeline/BehavioralTimeSeries/running_speed/data",
                    "running_speed_timestamps": "processing/brain_observatory_pipeline/BehavioralTimeSeries/running_speed/timestamps",
                    "drifting_data": "stimulus/presentation/drifting_gratings_stimulus/data",
                    "drifting_features": "stimulus/presentation/drifting_gratings_stimulus/features",
                    "drifting_timestamps": "stimulus/presentation/drifting_gratings_stimulus/timestamps",
                    "drifting_frame_duration": "stimulus/presentation/drifting_gratings_stimulus/frame_duration",
                    "spontaneous_timestamps": "stimulus/presentation/spontaneous_stimulus/timestamps",
                    "spontaneous_data": "stimulus/presentation/spontaneous_stimulus/data",
                    "indicator": "general/optophysiology/imaging_plane_1/indicator",
                    "location": "general/optophysiology/imaging_plane_1/location",
                },
            }
        )

    t_spont_ms = 4000.0
    trial_period_ms = 1200.0
    grating_on_ms = 1100.0
    response_offset_ms = 150.0
    resp_duration_target_ms = 900.0
    cal_tf_hz = 2.0
    heldout_tfs_hz = [1.0, 4.0, 8.0, 15.0]
    n_sub = 100
    n_draws = 16

    primary = sessions[0]
    resp_frames_primary = int(round(resp_duration_target_ms / float(primary["measured_frame_period_ms"])))
    real_primary = compute_real_stationary_reference(
        primary, t_spont_ms=t_spont_ms, resp_frames_model=resp_frames_primary,
        cal_tf_hz=cal_tf_hz, heldout_tfs=heldout_tfs_hz, n_draws=n_draws, n_sub=n_sub,
    )

    heldout_sessions_real = []
    for s in sessions[1:]:
        rf = int(round(resp_duration_target_ms / float(s["measured_frame_period_ms"])))
        heldout_sessions_real.append(
            compute_real_stationary_reference(
                s, t_spont_ms=t_spont_ms, resp_frames_model=rf,
                cal_tf_hz=cal_tf_hz, heldout_tfs=heldout_tfs_hz, n_draws=n_draws, n_sub=n_sub,
            )
        )

    loco_by_thr = {}
    for thr in (2.0, 5.0):
        loco_by_thr[f"{thr}"] = compute_real_locomotion_condition_matched(
            primary, resp_frames_model=resp_frames_primary, heldout_tfs=heldout_tfs_hz,
            loco_speed_thresh_cm_s=thr, max_locomoting_conditions=8,
            n_stat_per_cond=2, n_loc_per_cond=2, n_draws=n_draws, n_sub=n_sub,
        )
    if not loco_by_thr["2.0"]["valid"] or loco_by_thr["2.0"]["conditions_used_count"] < 3:
        raise RuntimeError("Primary session lacks sufficient condition-matched locomotion trials at 2 cm/s threshold")

    # Draw 5 independent initial parameter draws from log-uniform priors inside bounds (pre-registered)
    start_init_seeds = [7001, 7002, 7003, 7004, 7005]
    initial_thetas = []
    for ss in start_init_seeds:
        rng = np.random.default_rng(ss)
        th = {}
        for k in R4_PARAM_NAMES:
            lo, hi = R4_PARAM_BOUNDS[k]
            th[k] = float(np.exp(rng.uniform(math.log(lo), math.log(hi))))
        initial_thetas.append(th)

    protocol = {
        "t_spont_ms": t_spont_ms,
        "trial_period_ms": trial_period_ms,
        "grating_on_ms": grating_on_ms,
        "response_offset_ms": response_offset_ms,
        "resp_duration_target_ms": resp_duration_target_ms,
        "resp_frames_primary": resp_frames_primary,
        "cal_tf_hz": cal_tf_hz,
        "heldout_tfs_hz": heldout_tfs_hz,
        "n_sub": n_sub,
        "n_boot_draws": n_draws,
        "cal_trial_ori_order": CAL_TRIAL_ORI_ORDER,
        "n_cells_model": int(args.n_cells_model),
        "mean_in_degree_model": float(args.mean_in_degree_model),
        "model_seed_cem": int(args.model_seed_cem),
        "model_seeds_eval": [42, 43],
        "roi_sub_seed": 2024,
        "lgn_pref_seed": 1234,
        "lgn_sigma_ori_deg": 25.0,
        "loco_speed_thresh_primary_cm_s": 2.0,
        "loco_speed_thresh_sensitivity_cm_s": 5.0,
        "model_loco_gain_mult": 1.25,
        "model_loco_gain_mult_rule": "Fixed a priori +25% sensory L4 gain multiplier for locomotion model state — NEVER fitted to Allen locomotion outcomes. Condition list chosen only to ensure real sweeps contain both stationary and locomoting trials per condition.",
        "locomotion_analysis_tfs": heldout_tfs_hz,
    }
    obs_cfg = {
        "peak_dff_per_spike": 0.2,
        "f0_photons": 1500.0,
        "read_noise_dff": 0.01,
        "obs_seed": 777,
    }
    cem = {
        "n_starts": 5,
        "start_init_seeds": start_init_seeds,
        "start_rng_seeds": [s + 50000 for s in start_init_seeds],
        "initial_theta": initial_thetas,
        "pop_size": int(args.cem_pop),
        "n_iters": int(args.cem_iters),
        "elite_k": int(args.cem_elites),
        "sigma_init_log": [0.25, 0.22, 0.22, 0.20, 0.35],
        "sigma_floor_log": 0.05,
        "search_space": "natural_log_of_parameters_with_box_bounds",
        "common_random_numbers": True,
        "model_seed_for_all_cem_candidates": int(args.model_seed_cem),
        "obs_seed_for_all_cem_candidates": int(obs_cfg["obs_seed"]),
        "loss_formula": "mean_j(((S_model_cal_j - S_target_mean_j) / fit_scales_j)^2) over the 6 SUMMARY_NAMES",
    }
    equifinality_criteria = {
        "comparable_fit_rule": "start best loss <= comparable_fit_rel_factor * min(best_loss_across_starts)",
        "comparable_fit_rel_factor": 1.5,
        "param_cv_threshold": 0.20,
        "heldout_pred_spread_over_scale_threshold": 0.5,
        "equifinality_supported_rule": "n_comparable_fit_starts >= 2 AND mean parameter CV across comparable-fit starts > 0.20 AND mean scale-normalized held-out prediction SD across comparable-fit starts < 0.5 (also report actual measured spreads regardless of boolean)",
    }
    sensitivity_cfg = {
        "anchor_selection_rule": "anchors = (start with minimum best CEM loss, start with median best CEM loss)",
        "multiplicative_log_step_factor": 1.1,
        "log_step_h": float(math.log(1.1)),
        "jacobian_definition": "J[i,j] = (S_i(p_j*1.1) - S_i(p_j/1.1)) / (2*ln(1.1)) (central difference in log parameter), scaled per row by fit_scales_j for normalized sensitivity",
        "weak_constraint_relative_norm_threshold": 0.25,
        "model_seed_for_sensitivity": int(args.model_seed_cem),
        "obs_seed_for_sensitivity": int(obs_cfg["obs_seed"]),
    }

    nwb_for_prereg = []
    for m in nwb_files_meta:
        mm = dict(m)
        # Avoid duplicating large metadata in both places; keep concise provenance fields
        nwb_for_prereg.append(mm)

    prereg = {
        "record_type": "pre_registration_mc_r4_calibration",
        "created_wall_time": time.time(),
        "code_version": code_version(),
        "pre_registration_rule": "This file must be committed & pushed before running model calibration CEM; --part calibrate verifies byte-identical git HEAD blob.",
        "mechanism_origin_model": "mechanistic_teacher",
        "rule_origin": "A",
        "plasticity_enabled_during_calibration_sim": False,
        "summary_stat_names": list(SUMMARY_NAMES),
        "scales_floors": [0.02, 0.02, 0.03, 0.03, 0.02, 0.10],
        "parameter_names": list(R4_PARAM_NAMES),
        "parameter_bounds": {k: list(R4_PARAM_BOUNDS[k]) for k in R4_PARAM_NAMES},
        "baseline_uncalibrated_theta": dict(R4_START_THETA),
        "protocol": protocol,
        "obs_cfg": obs_cfg,
        "observation_model_spec": {
            "description": "External 2-state cascade GCaMP model (observation.py) on model spikes of 100 L23E cells -> dF/F at measured session camera frame rate; never used as direct spike training target.",
            "tau_derivation": derive_gcamp6f_effective_taus(),
            "landmarks": GCAMP6F_LITERATURE_LANDMARKS,
            "baseline_normalization_both_real_and_model": "per-cell mean subtracted over baseline spontaneous window(s) before summary stats",
        },
        "loco_speed_units_note": "cm/s verified via AllenSDK BrainObservatoryNwbDataSet.get_running_speed docstring for this exact NWB path; source URL recorded.",
        "loco_speed_source_url": ALLENSDK_RUNNING_SPEED_SOURCE_URL,
        "nwb_files": nwb_for_prereg,
        "real_reference_primary": real_primary,
        "real_heldout_sessions": heldout_sessions_real,
        "real_locomotion": {
            "by_threshold_cm_s": loco_by_thr,
            "thresholds_primary_and_sensitivity_cm_s": [2.0, 5.0],
            "baseline_rule": "dF/F baseline-normalized per ROI over spontaneous window(s) mean",
        },
        "cem": cem,
        "equifinality_criteria": equifinality_criteria,
        "sensitivity": sensitivity_cfg,
        "comparison_type_policy": "All biological/state comparisons use comparison_type in {'unmatched_prediction', 'out_of_condition_natural'} (locomotion = out_of_condition_natural). controlled_perturbation_matched is NEVER used because no matched biological pathway perturbation data are acquired. biological_claim_ceiling='algorithmic_level_only'.",
        "wall_time_sec": time.perf_counter() - t0,
    }
    prereg = _json_safe(prereg)
    bad = _contains_forbidden(prereg)
    if bad:
        raise RuntimeError(f"prereg contains forbidden phrase: {bad}")
    PREREG_PATH.write_text(json.dumps(prereg, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[r4 pre-register] wrote {PREREG_PATH} (commit & push before --part calibrate)", flush=True)
    print(f"  target mean vec={prereg['real_reference_primary']['target_mean_vec']} scales={prereg['real_reference_primary']['fit_scales_vec']}", flush=True)
    print(f"  loco 2cm/s conditions={loco_by_thr['2.0']['conditions_used_count']} diff mean={loco_by_thr['2.0']['metrics_mean_over_draws']['diff_dff_loc_minus_stat']['mean'] if loco_by_thr['2.0']['valid'] else None}", flush=True)
    return prereg


def _parameter_spread_block(thetas: list[dict[str, float]]) -> dict[str, Any]:
    out = {}
    for k in R4_PARAM_NAMES:
        vals = np.asarray([float(t[k]) for t in thetas], dtype=np.float64)
        if len(vals) == 0:
            out[k] = {"n": 0}
            continue
        q25, q50, q75 = np.percentile(vals, [25, 50, 75]) if len(vals) >= 2 else (float(vals[0]), float(vals[0]), float(vals[0]))
        mean_v = float(vals.mean())
        std_v = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        lo_b, hi_b = R4_PARAM_BOUNDS[k]
        prior_log_width = math.log(hi_b) - math.log(lo_b)
        std_log = float(np.std(np.log(vals), ddof=1)) if len(vals) > 1 else 0.0
        out[k] = {
            "n": int(len(vals)),
            "values": vals.tolist(),
            "mean": mean_v,
            "median": float(q50),
            "std": std_v,
            "cv": (std_v / abs(mean_v)) if abs(mean_v) > 1e-12 else None,
            "iqr": float(q75 - q25),
            "min": float(vals.min()), "max": float(vals.max()),
            "std_log": std_log,
            "std_log_over_prior_log_width": (std_log / prior_log_width) if prior_log_width > 0 else None,
        }
    return out


def run_calibrate(args: argparse.Namespace, write_docs: bool) -> dict[str, Any]:
    t_start = time.perf_counter()
    git_info = verify_prereg_committed(PREREG_PATH, ROOT)
    pr = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    sim_cal, _sim_stat, _sim_loc = build_sim_jobs_from_protocol(pr)
    sim_cal["num_threads"] = 1
    target_vec = pr["real_reference_primary"]["target_mean_vec"]
    scales_vec = pr["real_reference_primary"]["fit_scales_vec"]
    cem_cfg = pr["cem"]
    pop_size = int(cem_cfg["pop_size"])
    n_iters = int(cem_cfg["n_iters"])
    elite_k = int(cem_cfg["elite_k"])
    sigma_floor = float(cem_cfg["sigma_floor_log"])
    lo_u = np.log(np.asarray([R4_PARAM_BOUNDS[k][0] for k in R4_PARAM_NAMES], dtype=np.float64))
    hi_u = np.log(np.asarray([R4_PARAM_BOUNDS[k][1] for k in R4_PARAM_NAMES], dtype=np.float64))

    work_dir = ROOT / args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    ctx = make_spawn_context()
    baseline_cal = None
    start_results = []

    with ctx.Pool(max(1, int(args.workers))) as pool:
        base_job = {
            "theta": dict(R4_START_THETA), "sim_job": sim_cal,
            "target_mean_vec": target_vec, "scales_vec": scales_vec,
        }
        baseline_cal = cal_worker(base_job)
        print(f"[r4 calibrate] baseline uncalibrated loss={baseline_cal['loss']:.4f} E_rate={baseline_cal['mean_E_rate_hz_full']:.2f}Hz wall={baseline_cal['wall_sec']:.2f}s", flush=True)

        for s in range(int(cem_cfg["n_starts"])):
            init_th = cem_cfg["initial_theta"][s]
            mu = np.log(np.asarray([init_th[k] for k in R4_PARAM_NAMES], dtype=np.float64))
            sigma = np.asarray(cem_cfg["sigma_init_log"], dtype=np.float64).copy()
            rng = np.random.default_rng(int(cem_cfg["start_rng_seeds"][s]))
            best_loss = float("inf")
            best_theta: dict[str, float] = dict(init_th)
            best_summary: list[float] | None = None
            best_e_rate: float | None = None
            curve = []
            candidates_log = []
            t_s0 = time.perf_counter()

            for it in range(n_iters):
                it_t0 = time.perf_counter()
                cand_us = [mu.copy()] + [np.clip(mu + sigma * rng.standard_normal(len(R4_PARAM_NAMES)), lo_u, hi_u) for _ in range(pop_size - 1)]
                jobs = [
                    {
                        "theta_vals": [float(v) for v in np.exp(u)], "sim_job": sim_cal,
                        "target_mean_vec": target_vec, "scales_vec": scales_vec,
                    }
                    for u in cand_us
                ]
                outs = pool.map(cal_worker, jobs)
                losses = [float(o["loss"]) for o in outs]
                for o, u in zip(outs, cand_us):
                    candidates_log.append(
                        {
                            "iter": it, "theta": o["theta"], "loss": float(o["loss"]),
                            "mean_E_rate_hz_full": o.get("mean_E_rate_hz_full"), "finite": o.get("finite"),
                            "summary_vec_cal": o.get("summary_vec_cal"),
                        }
                    )
                    if float(o["loss"]) < best_loss and o.get("finite"):
                        best_loss = float(o["loss"])
                        best_theta = dict(o["theta"])
                        best_summary = list(o["summary_vec_cal"]) if o.get("summary_vec_cal") is not None else None
                        best_e_rate = o.get("mean_E_rate_hz_full")
                order = np.argsort(losses)[: max(1, elite_k)]
                elite_u = np.stack([cand_us[i] for i in order], axis=0)
                mu = elite_u.mean(axis=0)
                sigma = np.maximum(elite_u.std(axis=0), sigma_floor)
                mu = np.clip(mu, lo_u, hi_u)

                curve_row = {
                    "iter": it + 1,
                    "iter_min_loss": float(min(losses)),
                    "best_loss_so_far": best_loss,
                    "mean_loss": float(np.mean(losses)),
                    "best_theta_so_far": best_theta,
                    "mean_E_rate_hz_at_best": best_e_rate,
                    "wall_sec_iter": time.perf_counter() - it_t0,
                    "cum_wall_sec_start": time.perf_counter() - t_s0,
                }
                curve.append(curve_row)
                partial = {
                    "start_index": s, "initial_theta": init_th, "best_theta": best_theta,
                    "best_loss": best_loss, "best_summary_vec_cal": best_summary, "best_mean_E_rate_hz_full": best_e_rate,
                    "curve": curve, "candidates": candidates_log, "partial": True,
                }
                (work_dir / f"calibration_start_{s}.json").write_text(json.dumps(_json_safe(partial), indent=2, allow_nan=False) + "\n")
                print(
                    f"[r4 CEM s{s}] iter {it + 1}/{n_iters} iter_min={curve_row['iter_min_loss']:.4f} best={best_loss:.4f} "
                    f"E_rate={best_e_rate if best_e_rate is not None else -1:.2f}Hz it_wall={curve_row['wall_sec_iter']:.1f}s",
                    flush=True,
                )

            start_results.append(
                {
                    "start_index": s, "initial_theta": init_th, "best_theta": best_theta,
                    "best_loss": best_loss, "best_summary_vec_cal": best_summary,
                    "best_mean_E_rate_hz_full": best_e_rate, "curve": curve,
                    "candidates": candidates_log,
                    "n_evaluations": len(candidates_log),
                    "wall_sec_start": time.perf_counter() - t_s0,
                }
            )
            (work_dir / f"calibration_start_{s}.json").write_text(
                json.dumps(_json_safe({"partial": False, **start_results[-1]}), indent=2, allow_nan=False) + "\n"
            )

    best_losses = np.asarray([r["best_loss"] for r in start_results], dtype=np.float64)
    min_best_loss = float(best_losses.min())
    rel_factor = float(pr["equifinality_criteria"]["comparable_fit_rel_factor"])
    comp_indices = [i for i, r in enumerate(start_results) if float(r["best_loss"]) <= rel_factor * min_best_loss]
    all_best_thetas = [r["best_theta"] for r in start_results]
    comp_best_thetas = [start_results[i]["best_theta"] for i in comp_indices]

    eq_cal = {
        "start_best_losses": best_losses.tolist(),
        "min_best_loss": min_best_loss,
        "median_best_loss": float(np.median(best_losses)),
        "mean_best_loss": float(best_losses.mean()),
        "best_loss_spread_rel": float((best_losses.max() - best_losses.min()) / max(min_best_loss, 1e-12)),
        "baseline_uncalibrated_loss": baseline_cal["loss"],
        "comparable_fit_rel_factor": rel_factor,
        "comparable_fit_start_indices": comp_indices,
        "n_comparable_fit_starts": len(comp_indices),
        "parameter_spread_all_starts": _parameter_spread_block(all_best_thetas),
        "parameter_spread_comparable_fit_starts": _parameter_spread_block(comp_best_thetas),
        "median_theta_across_starts": {
            k: float(np.median([t[k] for t in all_best_thetas])) for k in R4_PARAM_NAMES
        },
    }

    cfg_m = MicrocircuitConfig.for_arm("A", seed=pr["protocol"]["model_seed_cem"], overrides={"graph": {"substrate": "v1_laminar", "num_cells": pr["protocol"]["n_cells_model"], "mean_in_degree": pr["protocol"]["mean_in_degree_model"]}})
    eng_m = MicrocircuitEngine(cfg_m, B=1, device="cpu")
    manifest = build_base_manifest(
        eng_m, eng_m.rule, seed=int(pr["protocol"]["model_seed_cem"]), code_version=code_version(), comparison_type="unmatched_prediction",
        extra={
            "arm": "A_cem_calibrated", "mechanism_origin": "mechanistic_teacher",
            "training_signal": "summary_stat_matching_CEM_6_dff_summaries_no_plasticity_during_sim",
            "bptt_horizon_ms": 0.0, "plasticity_enabled_during_sim": False,
            "prereg_commit": git_info["prereg_commit"], "prereg_git_verification": git_info,
        },
    )
    manifest = validate_manifest(manifest)

    out = {
        "record_type": "measured_R4_CEM_calibration",
        "code_version": code_version(),
        "prereg_git_verification": git_info,
        "baseline_uncalibrated_cal": baseline_cal,
        "starts": start_results,
        "equifinality_calibration": eq_cal,
        "cem_config_used": cem_cfg,
        "target_mean_vec": target_vec,
        "fit_scales_vec": scales_vec,
        "sim_job_cal": sim_cal,
        "manifest": manifest,
        "wall_time_total_sec": time.perf_counter() - t_start,
    }
    out = _json_safe(out)
    (work_dir / "r4_cem_results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if write_docs:
        (ROOT / "docs" / "data" / "mc_r4_cem_results.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[r4 calibrate] wrote docs/data/mc_r4_cem_results.json (losses {[round(x, 3) for x in best_losses.tolist()]})", flush=True)
    return out


def _mean_vec_dicts(vecs: list[list[float]]) -> dict[str, Any]:
    arr = np.asarray(vecs, dtype=np.float64)
    return {
        "mean_vec": [float(x) for x in arr.mean(axis=0)],
        "std_vec": [float(x) for x in arr.std(axis=0, ddof=1)] if arr.shape[0] > 1 else [0.0] * arr.shape[1],
        "n": int(arr.shape[0]),
    }


def _norm_mse(a_vec: list[float], b_vec: list[float], scales: list[float]) -> float:
    a = np.asarray(a_vec, dtype=np.float64)
    b = np.asarray(b_vec, dtype=np.float64)
    s = np.asarray(scales, dtype=np.float64)
    return float(np.mean(((a - b) / s) ** 2))


def _pearson_or_none(x: list[float], y: list[float]) -> float | None:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _heldout_error_block(model_by_group_list: list[dict[str, Any]], real_heldout_by_tf: dict[str, Any], scales: list[float], heldout_tfs: list[float]) -> dict[str, Any]:
    per_tf = {}
    mses = []
    for tf in heldout_tfs:
        key = f"heldout_tf_{float(tf)}"
        m_vecs = []
        m_r_oris = []
        for bg in model_by_group_list:
            if key in bg:
                m_vecs.append(bg[key]["summary_vec"])
                m_r_oris.append(bg[key]["summary_dict"]["R_ori_population_mean"])
        if not m_vecs:
            continue
        m_mean = _mean_vec_dicts(m_vecs)["mean_vec"]
        m_r_mean = np.mean(np.asarray(m_r_oris, dtype=np.float64), axis=0).tolist()
        real_tf = real_heldout_by_tf[str(tf)]
        real_vec = real_tf["vector_mean"]
        real_r = real_tf["R_ori_mean"]
        mse_n = _norm_mse(m_mean, real_vec, scales)
        r_rmse = float(np.sqrt(np.mean((np.asarray(m_r_mean) - np.asarray(real_r)) ** 2)))
        mses.append(mse_n)
        per_tf[str(tf)] = {
            "model_summary_mean_vec": m_mean,
            "real_summary_mean_vec": real_vec,
            "normalized_mse_over_fit_scales": mse_n,
            "normalized_rmse": float(math.sqrt(mse_n)),
            "abs_diff_per_summary": {n: float(m_mean[i] - real_vec[i]) for i, n in enumerate(SUMMARY_NAMES)},
            "R_ori_model": m_r_mean,
            "R_ori_real": real_r,
            "R_ori_rmse_dff": r_rmse,
            "R_ori_pearson_r": _pearson_or_none(m_r_mean, real_r),
        }
    return {
        "per_tf": per_tf,
        "mean_normalized_mse_across_tfs": float(np.mean(mses)) if mses else None,
        "mean_R_ori_rmse_dff_across_tfs": float(np.mean([v["R_ori_rmse_dff"] for v in per_tf.values()])) if per_tf else None,
    }


def update_parameter_ledger(
    pr: dict[str, Any],
    cem_res: dict[str, Any],
    eval_summary: dict[str, Any],
    ledger_path: Path = LEDGER_PATH,
) -> dict[str, Any]:
    ledger = ParameterProvenanceLedger.load(ledger_path)
    urls_note = "; exact URLs in mc_r4_targets_prereg.json"

    for m in pr["nwb_files"]:
        nm = m["filename"]
        src = f"Allen Brain Map public NWB {m['download_url']} (wkf_id={m['wkf_id']}, ophys_experiment_id={m['exp_id']}, specimen_id={m['specimen_id']}, {m['cre_driver']}, GCaMP6f, VISp); sha256={m['sha256']}"
        ledger.set(
            f"measured.allen2p.{nm}.session",
            origin="measured",
            source=src,
            constraints_summary="Session indicator, cortical area, depth, ROI count, measured 2P frame rate and neuropil correlation r from HDF5 fields",
            value={
                "indicator": m["indicator"], "location": m["location"], "imaging_depth_um": m["imaging_depth_um"],
                "n_rois": m["n_rois"], "measured_frame_hz": m["measured_frame_hz"], "neuropil_r_mean": m["neuropil_r_mean"],
                "role": m["role"],
            },
        )

    ledger.set(
        "measured.allen2p.primary_cal_target_summaries",
        origin="measured",
        source=f"Allen Visual Coding 2P primary session NWB download https://api.brain-map.org/api/v2/well_known_file_download/{pr['nwb_files'][0]['wkf_id']} (sha256 {pr['nwb_files'][0]['sha256']}); HDF5 DfOverF path processing/brain_observatory_pipeline/DfOverF/imaging_plane_1/data and drifting_gratings_stimulus paths",
        constraints_summary=f"Constrained {len(SUMMARY_NAMES)} stationary dF/F summary statistics on calibration trials (8 orientations at TF={pr['protocol']['cal_tf_hz']} Hz) and spontaneous segments via {pr['protocol']['n_boot_draws']} matched-duration draws over 100 ROI subset; values are mean and bootstrap SD. NOT ground-truth physiology — summary-statistic targets only.",
        value={
            "summary_names": pr["real_reference_primary"]["summary_names"],
            "target_mean_vec": pr["real_reference_primary"]["target_mean_vec"],
            "bootstrap_sd_vec": pr["real_reference_primary"]["target_bootstrap_sd_vec"],
            "fit_scales_vec": pr["real_reference_primary"]["fit_scales_vec"],
        },
    )
    ledger.set(
        "measured.allen2p.heldout_sessions_target_summaries",
        origin="measured",
        source=f"Allen Brain Map public NWB downloads wkf_ids [{pr['nwb_files'][1]['wkf_id']}, {pr['nwb_files'][2]['wkf_id']}] (different specimens from primary session); exact URLs and sha256 recorded in mc_r4_targets_prereg.json",
        constraints_summary="Held-out cross-session dF/F summary-statistic targets (2 independent mice, calibration TF and held-out TFs); used ONLY for held-out evaluation, never in CEM fit.",
        value={
            f"session_{i+2}": {
                "n_rois": pr["real_heldout_sessions"][i]["n_cells_used"],
                "target_mean_vec": pr["real_heldout_sessions"][i]["target_mean_vec"],
            }
            for i in range(len(pr["real_heldout_sessions"]))
        },
    )
    loco_real_2 = pr["real_locomotion"]["by_threshold_cm_s"]["2.0"]
    ledger.set(
        "measured.allen2p.primary_locomotion_condition_matched_2cms",
        origin="measured",
        source=f"Allen Brain Map primary NWB wkf_id={pr['nwb_files'][0]['wkf_id']} running_speed path processing/brain_observatory_pipeline/BehavioralTimeSeries/running_speed/data (cm/s per AllenSDK get_running_speed {ALLENSDK_RUNNING_SPEED_SOURCE_URL})",
        constraints_summary="Measured condition-matched locomotion vs stationary dF/F summary differences on held-out TF sweeps at 2.0 cm/s window-mean threshold. Held-out natural state — NOT a clean causal perturbation.",
        value=loco_real_2["metrics_mean_over_draws"],
        extra={"comparison_type": "out_of_condition_natural", "biological_claim_ceiling": "algorithmic_level_only"},
    )

    # MICrONS static measured entries (real public static CSV values with hashes/URLs)
    if MICRONS_SUMMARY_PATH.exists():
        ms = json.loads(MICRONS_SUMMARY_PATH.read_text(encoding="utf-8"))
        deg_u = ms["provenance"]["urls"]["degree_v661"]
        ms_h = ms["provenance"]["local_file_sha256"]["synapses_pni_2_in_out_degree.csv.gz"]
        ledger.set(
            "measured.microns_static_v661.n_input_degree_stats",
            origin="measured",
            source=f"MICrONS public static v661 table synapses_pni_2_in_out_degree.csv.gz ({deg_u}, sha256={ms_h}) — anonymous HTTPS HTTP 200, NO CAVE token",
            constraints_summary="Full-table EM synaptic input degree (`n_input`) distribution summary; prior for incoming synaptic fan-in heterogeneity. Out-degree less complete for unproofread axons; root IDs are segmentation IDs.",
            value={
                "n_rows": ms["degree_table_full_v661"]["n_rows_total"],
                "n_input_all": ms["degree_table_full_v661"]["n_input_all_rows"],
            },
        )
        ej = ms["baylor_coarse_v661_ei_join"]
        ledger.set(
            "measured.microns_static_v661.ei_join_input_degree_ratio",
            origin="measured",
            source=f"MICrONS v661 synapses_pni_2_in_out_degree.csv.gz ({deg_u}) joined on pt_root_id==root_id to v661 baylor_log_reg_cell_type_coarse_v1_merged.csv.gz ({ms['provenance']['urls']['baylor_coarse_v661']})",
            constraints_summary="Version-matched (v661) excitatory vs inhibitory `n_input` means and ratio; constrains E/I synaptic input asymmetry prior, not synaptic conductance strength directly.",
            value={
                "excitatory_mean_n_input": ej["excitatory_n_input"].get("mean"),
                "inhibitory_mean_n_input": ej["inhibitory_n_input"].get("mean"),
                "inhibitory_to_excitatory_mean_n_input_ratio": ej["inhibitory_to_excitatory_mean_n_input_ratio"],
                "inhibitory_fraction_of_typed_roots_in_degree_table": ej["inhibitory_fraction_of_typed_roots_in_degree_table"],
                "n_excitatory_joined": ej["n_excitatory_joined"], "n_inhibitory_joined": ej["n_inhibitory_joined"],
            },
        )
        rng_s = ms["synapse_stratified_range_sample"]
        ledger.set(
            "measured.microns_static_sample.psd_size_and_soma_distance",
            origin="measured",
            source=f"Stratified HTTP Range GETs of {ms['provenance']['urls']['synapse_view_range_url']} ({ms['provenance']['range_request_manifest']['n_ranges']} ranges, exact byte offsets & Content-Range recorded in mc_microns_static_summary.json)",
            constraints_summary="Measured PSD `size` raw voxel-count distribution and soma-to-soma distance proxy on nucleus-mapped sampled pairs; partial stratified sample with stated root-mapping and proofreading caveats (not complete-population connectivity ground truth).",
            value={
                "psd_size_raw_quantiles": rng_s["psd_size_raw_column"].get("quantiles"),
                "soma_d_um_quantiles": rng_s["soma_to_soma_distance_on_mapped_pairs_um"].get("quantiles"),
                "fraction_synapses_both_roots_mapped_to_nuclei": rng_s["soma_to_soma_distance_on_mapped_pairs_um"]["fraction_of_sampled_synapses_both_roots_mapped"],
            },
        )

    # GCaMP literature landmarks + inferred derived taus and fixed observation priors
    lm = pr["observation_model_spec"]["landmarks"]
    ledger.set(
        "literature.gcaf6f.1ap_time_to_peak_ms",
        origin="literature", source=lm["time_to_peak_source_url"],
        constraints_summary="Literature 1-AP time-to-peak (~50 ms) used with half-decay landmark to derive effective 2-state ODE kinetics in external GCaMP observation model.",
        value=float(lm["time_to_peak_1ap_ms"]),
    )
    ledger.set(
        "literature.gcaf6f.1ap_half_decay_ms",
        origin="literature", source=lm["half_decay_source_url"],
        constraints_summary="Literature GCaMP6f 1-AP half-decay t_1/2 (~140 ms; cross-checked against ~200 ms decay constant = 140/ln2) used to derive effective tail tau_decay.",
        value=float(lm["half_decay_1ap_ms"]),
    )
    tder = pr["observation_model_spec"]["tau_derivation"]
    ledger.set(
        "observation.gcaf6f_2state.tau_rise_ms",
        origin="inferred",
        source="observation.derive_gcamp6f_effective_taus from literature landmarks t_peak=50 ms and t_1/2=140 ms",
        constraints_summary="Derived effective 2-state ODE rise time constant matching both literature landmarks; external observation parameter, never brain state.",
        value=float(tder["tau_rise_ms"]),
        extra={"derived_kernel_t_peak_ms": tder["kernel_time_to_peak_ms"]},
    )
    ledger.set(
        "observation.gcaf6f_2state.tau_decay_ms",
        origin="inferred",
        source="observation.derive_gcamp6f_effective_taus from literature landmarks t_peak=50 ms and t_1/2=140 ms",
        constraints_summary="Derived effective 2-state ODE decay time constant matching literature half-decay landmark (t_1/2 = tau_decay*ln2 tail approximation refined jointly).",
        value=float(tder["tau_decay_ms"]),
    )
    ledger.set(
        "observation.gcaf6f.noise_and_gain_constants",
        origin="inferred",
        source="Fixed a priori observation-model constants in mc_r4_targets_prereg.json (obs_cfg) — NOT tuned on Allen dF/F",
        constraints_summary="Single-spike peak dF/F gain 0.2, baseline photons 1500/frame (~2.6% baseline shot-noise SD), read noise SD 0.01 dF/F, fixed obs_seed=777 common random numbers; fixed priors constraining simulated dF/F scale and noise, not uniquely identified by data.",
        value=dict(pr["obs_cfg"]),
    )

    # Equifinality parameter spreads & sensitivity norms for ledger extras
    spread_all = cem_res["equifinality_calibration"]["parameter_spread_all_starts"]
    spread_comp = cem_res["equifinality_calibration"]["parameter_spread_comparable_fit_starts"]
    sens_norms = eval_summary["sensitivity"]["mean_sensitivity_norm_per_param"]
    pr_commit = pr.get("prereg_commit_used", cem_res["prereg_git_verification"]["prereg_commit"])
    for k in R4_PARAM_NAMES:
        prior_b = pr["parameter_bounds"][k]
        ledger.set(
            f"calibrated.{k}",
            origin="inferred",
            source=f"R4 CEM multi-start summary-stat calibration on v1_laminar conductance plant (5 starts, N={pr['protocol']['n_cells_model']}), prereg commit {pr_commit}, code_version {code_version()}",
            constraints_summary=f"Inferred by matching 6 dF/F summary statistics {list(SUMMARY_NAMES)} on calibration TF={pr['protocol']['cal_tf_hz']} Hz and spontaneous windows of primary Allen VISp session wkf_id={pr['nwb_files'][0]['wkf_id']}; cross-session and held-out TF performance reported separately; subject to equifinality (see spread fields).",
            value=float(eval_summary["calibrated_parameter_median"][k]),
            extra={
                "prior_bounds_physical": prior_b,
                "prior_origin": "inferred_log_uniform_prior_bounds_fixed_a_priori",
                "spread_across_starts": spread_all.get(k, {}),
                "spread_across_comparable_fit_starts": spread_comp.get(k, {}),
                "sensitivity_scaled_jacobian_column_norm": sens_norms.get(k),
                "cem_best_per_start_values": [s["best_theta"][k] for s in cem_res["starts"]],
            },
        )

    # Scaffold parameters fixed during R4 calibration explicitly labelled unconstrained/fixed
    fixed_info = {
        "graph.mean_in_degree": (float(pr["protocol"]["mean_in_degree_model"]), "Fixed subsampled fan-in for R4 simulations (in-degree reduced from cortical ~K_CC 1600-2900 to tractable laptop budget with conductance weights calibrated); not varied in 5-parameter CEM fit."),
        "graph.init_s_gaba_mean": (1.0, "Fixed initial inhibitory strength scale 1.0 default; NOT fitted in 5-parameter CEM (unconstrained by current R4 calibration)."),
        "background.ext_i_hz": (3600.0, "Fixed inhibitory background Poisson rate 3600 Hz (G0 slice plant default); not varied in 5-parameter CEM."),
        "observation.lgn_sigma_ori_deg": (float(pr["protocol"]["lgn_sigma_ori_deg"]), "Fixed Gaussian LGN-to-L4 orientation convergence tuning width prior (25 deg); fixed scaffold prior not fitted to Allen OSI directly."),
        "observation.model_loco_gain_mult": (float(pr["protocol"]["model_loco_gain_mult"]), "Fixed a priori locomotion sensory gain multiplier 1.25; never optimized against real locomotion (held-out natural condition prediction)."),
    }
    for k, (v, cs) in fixed_info.items():
        ledger.set(
            k if k.startswith("observation.") else f"r4_fixed.{k}",
            origin="inferred",
            source="Fixed R4 scaffold/protocol constant recorded in mc_r4_targets_prereg.json",
            constraints_summary=cs,
            value=v,
        )

    ledger.validate()
    ledger.save(ledger_path)
    return ledger.counts()


def render_r4_markdown(s: dict[str, Any]) -> str:
    cs_un = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    cs_loc = claim_scope_label("out_of_condition_natural", "algorithmic_level_only").replace("|", "/")
    lines = [
        "## Microcircuit R4 — External GCaMP model + Allen Visual Coding 2P summary-statistic calibration (provenance, equifinality, sensitivity, held-out, locomotion)",
        "",
        f"- Scope: **calibrated model summary-statistic fit** (`biological_claim_ceiling='algorithmic_level_only'`). We do NOT claim unique biological ground-truth dynamics, matched biological pathway perturbation, or molecular identity. `controlled_perturbation_matched` is never used (`count = {s.get('controlled_perturbation_matched_count', 0)}`).",
        f"- Pre-registration: `{s['prereg_commit']}` (git HEAD blob verified equal to work file before CEM). Rule arm **A** mechanistic plant (`plasticity_enabled=False` during calibration simulations; `mechanism_origin='mechanistic_teacher'`; `training_signal` = summary-stat matching via external GCaMP model, never spike-to-dF/F direct imitation).",
        f"- Plant/scaffold: V1 laminar conductance spiking graph `N={s['protocol']['n_cells_model']}`, `mean_in_degree={s['protocol']['mean_in_degree_model']}`, L4E orientation-tuned external AMPA sensory drive (`sigma_ori=25°` prior), external `observation.py` 2-state GCaMP6f effective kinetics -> 30 Hz/session-rate `dF/F` on 100 L2/3E cells. `obs_cfg` fixed a priori `{s['obs_cfg']}`.",
        "",
        "### Real datasets used (public Allen Brain Map NWB, measured provenance)",
        "",
        "| Role | wkf_id / exp_id | Cre / specimen | ROIs | Camera Hz | sha256 prefix | Claim scope |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for m in s["nwb_files"]:
        lines.append(
            f"| {m['role']} | {m['wkf_id']} / {m['exp_id']} | {m['cre_driver']} / {m['specimen_id']} | {m['n_rois']} | {m['measured_frame_hz']:.3f} | `{m['sha256'][:12]}` | {cs_un} |"
        )

    lines += [
        "",
        "### Stationary calibration fit vs held-out temporal frequencies and cross-session generalization",
        "",
        "- Calibration conditions: 8 orientations at `TF = 2.0 Hz` + spontaneous windows. **Held-out TFs** (`[1.0, 4.0, 8.0, 15.0] Hz`) and **held-out mice** (2 independent specimens) never entered CEM loss. Held-out comparisons below are model-prior / out-of-sample summary comparisons (`comparison_type='unmatched_prediction'`).",
        "",
        "| Model parameter set | n params / rule | Cal loss (normalized MSE) | Held-out TF mean norm. MSE | Held-out TF mean R(ori) RMSE (dF/F) | Cross-session mean cal norm. MSE (S2/S3) | Claim scope |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    b = s["stationary_and_heldout"]["baseline_uncalibrated"]
    lines.append(
        f"| Baseline uncalibrated start | 5 params at fixed default start | {b['cal_loss_mean_over_eval_seeds']:.4f} | {b['heldout']['mean_normalized_mse_across_tfs']} | {b['heldout']['mean_R_ori_rmse_dff_across_tfs']} | {b['cross_session_mean_norm_mse']} | {cs_un} |"
    )
    for st_blk in s["stationary_and_heldout"]["calibrated_per_start"]:
        lines.append(
            f"| Calibrated start {st_blk['start_index']} (best CEM) | 5 params CEM | {st_blk['cal_loss_mean_over_eval_seeds']:.4f} | {st_blk['heldout']['mean_normalized_mse_across_tfs']} | {st_blk['heldout']['mean_R_ori_rmse_dff_across_tfs']} | {st_blk['cross_session_mean_norm_mse']} | {cs_un} |"
        )
    ca = s["stationary_and_heldout"]["calibrated_summary_across_5_starts"]
    lines += [
        f"- Across 5 calibrated starts (mean of per-start mean-over-2-eval-seed metrics): cal loss `{ca['cal_loss_mean']}` vs baseline `{b['cal_loss_mean_over_eval_seeds']}`; held-out TF mean norm. MSE `{ca['heldout_mean_norm_mse']}` vs baseline `{b['heldout']['mean_normalized_mse_across_tfs']}`; fraction of 5 starts improving held-out over baseline: `{s['stationary_and_heldout']['fraction_starts_improving_heldout_vs_baseline']}`.",
        "",
        "#### Per-held-out-TF summary error (mean across 5 calibrated starts vs baseline)",
        "",
        "| Held-out TF (Hz) | Calibrated mean norm. MSE | Baseline norm. MSE | Calibrated R(ori) RMSE (dF/F) | Baseline R(ori) RMSE | Calibrated mean R(ori) Pearson r | Claim scope |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for tf in s["protocol"]["heldout_tfs_hz"]:
        k = str(float(tf))
        hc = s["stationary_and_heldout"]["heldout_tf_aggregated_across_starts"][k]
        hb = b["heldout"]["per_tf"][k]
        pr_s = f"{hc['mean_R_ori_pearson_r']:.3f}" if hc.get("mean_R_ori_pearson_r") is not None else "n/a"
        lines.append(
            f"| {tf} | {hc['mean_norm_mse']} | {hb['normalized_mse_over_fit_scales']:.4f} | {hc['mean_R_ori_rmse_dff']:.5f} | {hb['R_ori_rmse_dff']:.5f} | {pr_s} | {cs_un} |"
        )

    tfs_list = [float(x) for x in s["protocol"]["heldout_tfs_hz"]]
    cal_rmse_mean = float(np.mean([hc['mean_R_ori_rmse_dff'] for hc in (s['stationary_and_heldout']['heldout_tf_aggregated_across_starts'][str(float(t))] for t in tfs_list) if hc.get('mean_R_ori_rmse_dff') is not None]))
    base_rmse_mean = float(np.mean([b["heldout"]["per_tf"][str(float(t))]['R_ori_rmse_dff'] for t in tfs_list]))
    cal_pr_vals = [s['stationary_and_heldout']['heldout_tf_aggregated_across_starts'][str(float(t))].get('mean_R_ori_pearson_r') for t in tfs_list]
    cal_pr_vals = [float(x) for x in cal_pr_vals if x is not None]
    base_pr_vals = [b["heldout"]["per_tf"][str(float(t))].get("R_ori_pearson_r") for t in tfs_list]
    base_pr_vals = [float(x) for x in base_pr_vals if x is not None]
    lines.append(
        f"- Pattern-shape vs amplitude honesty check: mean held-out `R(ori)` absolute RMSE is `{cal_rmse_mean:.5f}` dF/F (calibrated) vs `{base_rmse_mean:.5f}` dF/F (uncalibrated baseline — lower is much better), but mean `R(ori)` orientation-curve Pearson r is only `{float(np.mean(cal_pr_vals)):.3f}` (calibrated) vs `{float(np.mean(base_pr_vals)) if base_pr_vals else float('nan'):.3f}` (baseline). Small absolute tuning RMSE after amplitude correction does NOT imply strong orientation tuning shape correlation (and equifinality across comparable-fit parameter sets further limits mechanistic uniqueness)."
    )

    eq = s["equifinality"]
    lines += [
        "",
        "### Multi-start equifinality analysis (5 independent random initial parameter draws)",
        "",
        f"- Best CEM losses across 5 starts: `{[round(x, 4) for x in s['cem']['equifinality_calibration']['start_best_losses']]}`; comparable-fit criterion `loss <= 1.5 * min_loss` selected `{eq['n_comparable_fit_starts']}/5` starts (indices `{eq['comparable_fit_start_indices']}`).",
        f"- Pre-registered equifinality criterion (param mean CV `> {eq['criteria']['param_cv_threshold']}` AND mean held-out prediction SD/fit-scale `< {eq['criteria']['heldout_pred_spread_over_scale_threshold']}` with `>=2` comparable starts): **equifinality_supported = `{eq['equifinality_supported_by_pre_specified_criterion']}`** (measured mean param CV `{eq['mean_param_cv_comparable_fits']}`, measured mean held-out pred SD/scale `{eq['mean_heldout_pred_sd_over_scale_comparable_fits']}`).",
        "",
        "| Parameter | Median calibrated value | All-5-starts CV (std/mean) | Comparable-fit CV | Prior log-bounds width | Comparable std_log / prior log width | Sensitivity column norm | Claim scope |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for k in s["parameter_names"]:
        sp_all = eq["parameter_spread_all_starts"][k]
        sp_c = eq["parameter_spread_comparable_fit_starts"][k]
        cv_a = f"{sp_all['cv']:.3f}" if sp_all.get("cv") is not None else "n/a"
        cv_c = f"{sp_c['cv']:.3f}" if sp_c.get("cv") is not None else "n/a"
        norm_sl = f"{sp_c['std_log_over_prior_log_width']:.3f}" if sp_c.get("std_log_over_prior_log_width") is not None else "n/a"
        sens_n = f"{s['sensitivity']['mean_sensitivity_norm_per_param'][k]:.3f}" if s["sensitivity"]["mean_sensitivity_norm_per_param"].get(k) is not None else "n/a"
        lines.append(f"| `{k}` | {eq['calibrated_parameter_median'][k]:.5g} | {cv_a} | {cv_c} | {math.log(s['parameter_bounds'][k][1]/s['parameter_bounds'][k][0]):.3f} | {norm_sl} | {sens_n} | {cs_un} |")

    sen = s["sensitivity"]
    lines += [
        "",
        "### Local sensitivity analysis (central differences in log-parameter space, ±ln(1.1))",
        "",
        f"- Anchors: `{sen['anchor_labels']}` (`model_seed={sen['model_seed']}`, common random numbers). Sensitivities are scale-normalized `J_std[i,j] = (∂S_i/∂ln p_j) / fit_scale_i`.",
        f"- Parameter sensitivity norm ranking (most to least influential on fitted summaries): `{sen['ranking_most_to_least_sensitive']}`. Weakly constrained relative parameters (`< {sen['weak_constraint_relative_norm_threshold']} * max_norm`): `{sen['weakly_constrained_params_relative_to_max']}`.",
        f"- Dominant parameter per summary statistic (largest `|J_std[i,j]|`): `{sen['dominant_parameter_per_summary_stat']}`.",
        "",
        "### Held-out natural condition: locomotion modulation (`out_of_condition_natural`)",
        "",
        f"- **Claim scope (all rows):** {cs_loc} (`comparison_type='out_of_condition_natural'`, `biological_claim_ceiling='algorithmic_level_only'`). Running in 2P is associated with arousal/neuromodulatory changes and is NOT a clean causal perturbation. Model locomotion gain multiplier `{s['protocol']['model_loco_gain_mult']}` was fixed a priori, never fitted to locomotion.",
        "",
        "| Threshold (cm/s) | Model set | Model Δ mean dF/F (loc − stat) | Real Δ mean dF/F (mean ± draw SD) | Direction match ΔdF/F | Model Δ pairwise corr | Real Δ pairwise corr | Model internal control ΔdF/F (gain 1.0 vs 1.0) | Claim scope |",
        "|---:|---|---:|---:|---|---:|---:|---:|---|",
    ]
    loc_src = s["locomotion"].get("by_threshold_cm_s", s["locomotion"]) if isinstance(s.get("locomotion"), dict) else {}
    for thr_key, tb in loc_src.items():
        rbm = tb["real"]["metrics_mean_over_draws"]
        for mrow in tb["models"]:
            ctrl_v = mrow.get("model_control_diff_dff")
            ctrl_s = f"{ctrl_v:+.5f}" if ctrl_v is not None else "n/a"
            lines.append(
                f"| {thr_key} | {mrow['model_label']} | {mrow['model_diff_dff_loc_minus_stat']:+.5f} | {rbm['diff_dff_loc_minus_stat']['mean']:+.5f} ± {rbm['diff_dff_loc_minus_stat']['sd_across_draws']:.5f} | "
                f"{mrow['direction_match_dff']} | {mrow['model_corr_diff']:+.5f} | {rbm['corr_diff_loc_minus_stat']['mean']:+.5f} | {ctrl_s} | {cs_loc} |"
            )

    if s.get("post_eval_equifinality_spread_fix_audit"):
        fa = s["post_eval_equifinality_spread_fix_audit"]
        lines.append(f"- Post-eval spread-lookup bug audit (zero new simulations; CEM unchanged): `{fa['bug_description']}` Fixed via `{fa['fix_description']}` (before `{fa['before_fix_fields']}` -> after `mean_heldout_pred_sd_over_scale={fa['after_fix_mean_heldout_pred_sd_over_scale']}`, `equifinality_supported={fa['after_fix_equifinality_supported']}`).")
    lines += [
        "",
        "### MICrONS access outcome & measured priors",
        "",
        f"- MICrONS CAVE anonymous queries: `{s['microns_cave_anonymous_status']}`. Real measured MICrONS structural priors came from anonymous public static release CSV tables (HTTP 200, sha256 recorded) and stratified HTTP Range synapse samples summarized in `docs/data/mc_microns_static_summary.json` (loaded: `{s['microns_static_summary_loaded']}`). No CAVE private tokens were read or bypassed.",
    ]
    return "\n".join(lines)


def write_md_block(path: Path, block: str, begin: str, end: str) -> None:
    txt = path.read_text(encoding="utf-8") if path.exists() else ""
    if begin in txt and end in txt:
        new = txt.split(begin)[0] + begin + "\n" + block + "\n" + end + txt.split(end)[1]
    else:
        new = txt.rstrip() + "\n\n" + begin + "\n" + block + "\n" + end + "\n"
    path.write_text(new, encoding="utf-8")


def compute_heldout_pred_spread(cal_blocks: list[dict[str, Any]], comp_idx: list[int], heldout_tfs: list[float], scales_vec: list[float]) -> tuple[dict[str, Any], float | None]:
    """Mean over components of (SD across comparable-fit starts of held-out model summary vector / fit_scale), per TF."""
    pred_spread_per_tf: dict[str, Any] = {}
    pred_spread_vals_norm: list[float] = []
    for tf in heldout_tfs:
        key = str(float(tf))
        comp_vecs = []
        for i in comp_idx:
            b = next((x for x in cal_blocks if x.get("start_index") == i), None)
            if b is not None and key in b.get("heldout", {}).get("per_tf", {}):
                vec = b["heldout"]["per_tf"][key].get("model_summary_mean_vec")
                if vec is not None:
                    comp_vecs.append(vec)
        if len(comp_vecs) >= 2:
            arr = np.asarray(comp_vecs, dtype=np.float64)
            sd_v = arr.std(axis=0, ddof=1)
            rel_sd = sd_v / np.asarray(scales_vec, dtype=np.float64)
            pred_spread_per_tf[str(tf)] = {
                "prediction_std_per_component": sd_v.tolist(),
                "prediction_std_over_fit_scale_per_component": rel_sd.tolist(),
                "mean_std_over_scale": float(np.mean(rel_sd)),
            }
            pred_spread_vals_norm.append(float(np.mean(rel_sd)))
    mean_pred_sd_over_scale = float(np.mean(pred_spread_vals_norm)) if pred_spread_vals_norm else None
    return pred_spread_per_tf, mean_pred_sd_over_scale


def recompute_equifinality_in_saved_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """Recompute held-out prediction spread from ALREADY SAVED per-start model_summary_mean_vec (zero new sims)."""
    eq = summary["equifinality"]
    sh = summary["stationary_and_heldout"]
    scales_vec = summary["real_reference_primary_summary"]["fit_scales_vec"]
    heldout_tfs = summary["protocol"]["heldout_tfs_hz"]
    comp_idx = list(eq["comparable_fit_start_indices"])
    old = {
        "equifinality_supported_by_pre_specified_criterion": eq.get("equifinality_supported_by_pre_specified_criterion"),
        "mean_heldout_pred_sd_over_scale_comparable_fits": eq.get("mean_heldout_pred_sd_over_scale_comparable_fits"),
        "n_tf_entries_in_spread": len(eq.get("heldout_prediction_spread_across_comparable_starts") or {}),
    }
    pred_spread_per_tf, mean_sd = compute_heldout_pred_spread(sh["calibrated_per_start"], comp_idx, heldout_tfs, scales_vec)
    mean_cv = eq.get("mean_param_cv_comparable_fits")
    crit = eq["criteria"]
    n_comp = int(eq["n_comparable_fit_starts"])
    eq_sup = bool(
        n_comp >= 2
        and mean_cv is not None and float(mean_cv) > float(crit["param_cv_threshold"])
        and mean_sd is not None and float(mean_sd) < float(crit["heldout_pred_spread_over_scale_threshold"])
    )
    eq["heldout_prediction_spread_across_comparable_starts"] = pred_spread_per_tf
    eq["mean_heldout_pred_sd_over_scale_comparable_fits"] = mean_sd
    eq["equifinality_supported_by_pre_specified_criterion"] = eq_sup
    summary["post_eval_equifinality_spread_fix_audit"] = {
        "bug_description": "run_eval originally looked up heldout per_tf dict with key f'heldout_tf_{float(tf)}' while per_tf keys are str(float(tf)) ('1.0','4.0',...); that yielded 0 matching comp_vecs, mean_heldout_pred_sd_over_scale=None, and equifinality_supported forced False irrespective of data.",
        "fix_description": "Recomputed exact held-out prediction SD/fit_scale across comparable-fit starts from ALREADY SAVED per-start b['heldout']['per_tf'][str(float(tf))]['model_summary_mean_vec'] vectors and primary fit_scales_vec; identical criterion formula; zero new simulations run and CEM results untouched.",
        "before_fix_fields": old,
        "after_fix_mean_heldout_pred_sd_over_scale": mean_sd,
        "after_fix_mean_param_cv": mean_cv,
        "after_fix_equifinality_supported": eq_sup,
        "ledger_impact": "None on docs/data/parameter_provenance.json: ledger stored parameter spread_across_starts (from CEM theta values) and sensitivity norms only, neither affected by per_tf summary-vector key lookup.",
        "recomputed_at_unix": time.time(),
        "code_version": code_version(),
    }
    summary = _json_safe(summary)
    return summary


def run_eval(args: argparse.Namespace, write_docs: bool, update_ledger: bool) -> dict[str, Any]:
    t_start = time.perf_counter()
    git_info = verify_prereg_committed(PREREG_PATH, ROOT)
    pr = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    work_dir = ROOT / args.work_dir
    cem_path = work_dir / "r4_cem_results.json"
    if not cem_path.exists() and (ROOT / "docs" / "data" / "mc_r4_cem_results.json").exists():
        cem_path = ROOT / "docs" / "data" / "mc_r4_cem_results.json"
    cem_res = json.loads(cem_path.read_text(encoding="utf-8"))

    sim_cal, sim_stat_held, sim_loco = build_sim_jobs_from_protocol(pr)
    sim_cal["num_threads"] = 1
    sim_stat_held["num_threads"] = 1
    sim_loco["num_threads"] = 1

    target_vec = pr["real_reference_primary"]["target_mean_vec"]
    scales_vec = pr["real_reference_primary"]["fit_scales_vec"]
    heldout_tfs = list(pr["protocol"]["heldout_tfs_hz"])
    model_seeds_eval = list(pr["protocol"]["model_seeds_eval"])
    lo_u = np.log(np.asarray([R4_PARAM_BOUNDS[k][0] for k in R4_PARAM_NAMES], dtype=np.float64))
    hi_u = np.log(np.asarray([R4_PARAM_BOUNDS[k][1] for k in R4_PARAM_NAMES], dtype=np.float64))

    starts_cem = cem_res["starts"]
    theta_entries = [{"label": f"start_{r['start_index']}", "theta": r["best_theta"], "is_baseline": False, "start_index": int(r["start_index"])} for r in starts_cem]
    theta_entries.append({"label": "baseline_uncalibrated", "theta": dict(R4_START_THETA), "is_baseline": True, "start_index": None})

    # Sensitivity anchors: min-loss start and median-loss start
    sorted_starts = sorted(starts_cem, key=lambda r: float(r["best_loss"]))
    anchor_indices = sorted({int(sorted_starts[0]["start_index"]), int(sorted_starts[len(sorted_starts) // 2]["start_index"])})
    sens_cfg = pr["sensitivity"]
    step_factor = float(sens_cfg["multiplicative_log_step_factor"])
    h_log = float(sens_cfg["log_step_h"])

    all_jobs: list[dict[str, Any]] = []
    job_tags: list[dict[str, Any]] = []
    for te in theta_entries:
        for ms in model_seeds_eval:
            j_st = copy.deepcopy(sim_stat_held)
            j_st["model_seed"] = int(ms)
            all_jobs.append({"theta": te["theta"], "sim_job": j_st, "label": te["label"]})
            job_tags.append({"kind": "stat_heldout", "label": te["label"], "model_seed": int(ms), "is_baseline": te["is_baseline"], "start_index": te["start_index"]})

            j_lc = copy.deepcopy(sim_loco)
            j_lc["model_seed"] = int(ms)
            all_jobs.append({"theta": te["theta"], "sim_job": j_lc, "label": te["label"]})
            job_tags.append({"kind": "loco", "label": te["label"], "model_seed": int(ms), "is_baseline": te["is_baseline"], "start_index": te["start_index"]})

    sens_jobs_meta = []
    for ai in anchor_indices:
        anchor_theta = dict(starts_cem[ai]["best_theta"])
        for j_idx, pname in enumerate(R4_PARAM_NAMES):
            for sign, tag_s in ((1, "plus"), (-1, "minus")):
                th_p = dict(anchor_theta)
                mult = math.exp(sign * h_log)
                th_p[pname] = float(th_p[pname] * mult)
                # Bounds not clipped for small 10% local perturbation except positivity sanity check
                j_s = copy.deepcopy(sim_cal)
                j_s["model_seed"] = int(sens_cfg["model_seed_for_sensitivity"])
                all_jobs.append({"theta": th_p, "sim_job": j_s, "label": f"sens_anchor_{ai}_{pname}_{tag_s}"})
                job_tags.append({"kind": "sens", "anchor_start_index": ai, "param_name": pname, "sign": sign, "theta_center": anchor_theta})

    ctx = make_spawn_context()
    with ctx.Pool(max(1, int(args.workers))) as pool:
        results = list(pool.imap(eval_worker, all_jobs, chunksize=1))
        print(f"[r4 eval] finished {len(results)} model evaluations in {time.perf_counter() - t_start:.1f}s", flush=True)

    # Organize results
    by_label_kind: dict[tuple[str, str, int], dict[str, Any]] = {}
    sens_outs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for tag, res in zip(job_tags, results):
        if tag["kind"] == "sens":
            sens_outs.append((tag, res["out"]))
        else:
            by_label_kind[(tag["label"], tag["kind"], int(tag["model_seed"]))] = res["out"]

    def stationary_block_for_theta(te: dict[str, Any]) -> dict[str, Any]:
        lab = te["label"]
        st_outs = [by_label_kind[(lab, "stat_heldout", int(ms))] for ms in model_seeds_eval]
        cal_losses = [cal_loss_from_model_out(o, target_vec, scales_vec) for o in st_outs]
        cal_summary_vecs = [o["by_group"]["cal"]["summary_vec"] for o in st_outs if o.get("finite")]
        cal_summ_mean = _mean_vec_dicts(cal_summary_vecs) if cal_summary_vecs else {"mean_vec": None}

        # Per-seed heldout then average summary metrics; also average model summary vectors across seeds
        per_seed_held = [_heldout_error_block([o["by_group"]], pr["real_reference_primary"]["heldout_by_tf"], scales_vec, heldout_tfs) for o in st_outs]
        # Compute mean model vectors across seeds for combined heldout error too
        by_group_avg: dict[str, list[dict[str, Any]]] = {}
        # Build list of dicts {group: {"summary_vec": ...}} for each seed
        by_group_per_seed = []
        for o in st_outs:
            by_group_per_seed.append(o.get("by_group", {}))
        h_combined = _heldout_error_block(by_group_per_seed, pr["real_reference_primary"]["heldout_by_tf"], scales_vec, heldout_tfs)

        # Cross-session errors (scale source = primary fit_scales_vec unchanged)
        cross = []
        for s_idx, s_real in enumerate(pr["real_heldout_sessions"]):
            c_cal_mse = _norm_mse(cal_summ_mean["mean_vec"], s_real["target_mean_vec"], scales_vec) if cal_summ_mean["mean_vec"] is not None else None
            c_h = _heldout_error_block(by_group_per_seed, s_real["heldout_by_tf"], scales_vec, heldout_tfs)
            cross.append({"session_index": s_idx + 2, "cal_norm_mse": c_cal_mse, "heldout_mean_norm_mse": c_h["mean_normalized_mse_across_tfs"]})
        cross_cal_vals = [c["cal_norm_mse"] for c in cross if c["cal_norm_mse"] is not None]

        return {
            "label": lab, "is_baseline": te["is_baseline"], "start_index": te["start_index"],
            "theta": te["theta"],
            "cal_loss_per_eval_seed": cal_losses,
            "cal_loss_mean_over_eval_seeds": float(np.mean(cal_losses)),
            "cal_summary_vec_mean_over_eval_seeds": cal_summ_mean["mean_vec"],
            "heldout": h_combined,
            "heldout_per_eval_seed_mean_norm_mse": [x["mean_normalized_mse_across_tfs"] for x in per_seed_held],
            "cross_session": cross,
            "cross_session_mean_norm_mse": (float(np.mean(cross_cal_vals)) if cross_cal_vals else None),
            "model_mean_E_rate_hz_over_eval_seeds": float(np.mean([o["mean_E_rate_hz_full"] for o in st_outs])),
            "model_L23E_sub_spike_rate_hz_over_eval_seeds": float(np.mean([o["mean_L23E_sub_spike_rate_hz"] for o in st_outs])),
        }

    stat_blocks = [stationary_block_for_theta(te) for te in theta_entries]
    baseline_block = next(b for b in stat_blocks if b["is_baseline"])
    cal_blocks = [b for b in stat_blocks if not b["is_baseline"]]

    ho_tfs_agg = {}
    for tf in heldout_tfs:
        k = str(float(tf))
        mses = [b["heldout"]["per_tf"][k]["normalized_mse_over_fit_scales"] for b in cal_blocks if k in b["heldout"]["per_tf"]]
        rmses = [b["heldout"]["per_tf"][k]["R_ori_rmse_dff"] for b in cal_blocks if k in b["heldout"]["per_tf"]]
        prs = [b["heldout"]["per_tf"][k]["R_ori_pearson_r"] for b in cal_blocks if k in b["heldout"]["per_tf"] and b["heldout"]["per_tf"][k]["R_ori_pearson_r"] is not None]
        ho_tfs_agg[k] = {
            "mean_norm_mse": float(np.mean(mses)) if mses else None,
            "mean_R_ori_rmse_dff": float(np.mean(rmses)) if rmses else None,
            "mean_R_ori_pearson_r": float(np.mean(prs)) if prs else None,
        }

    base_ho_mse = baseline_block["heldout"]["mean_normalized_mse_across_tfs"]
    frac_imp = float(np.mean([1.0 if (b["heldout"]["mean_normalized_mse_across_tfs"] is not None and base_ho_mse is not None and b["heldout"]["mean_normalized_mse_across_tfs"] < base_ho_mse) else 0.0 for b in cal_blocks]))
    stat_eval_summary = {
        "baseline_uncalibrated": baseline_block,
        "calibrated_per_start": cal_blocks,
        "calibrated_summary_across_5_starts": {
            "n_starts": len(cal_blocks),
            "cal_loss_mean": float(np.mean([b["cal_loss_mean_over_eval_seeds"] for b in cal_blocks])),
            "cal_loss_std": float(np.std([b["cal_loss_mean_over_eval_seeds"] for b in cal_blocks], ddof=1)) if len(cal_blocks) > 1 else 0.0,
            "heldout_mean_norm_mse": float(np.mean([b["heldout"]["mean_normalized_mse_across_tfs"] for b in cal_blocks if b["heldout"]["mean_normalized_mse_across_tfs"] is not None])),
            "cross_session_mean_norm_mse": float(np.mean([b["cross_session_mean_norm_mse"] for b in cal_blocks if b["cross_session_mean_norm_mse"] is not None])),
        },
        "heldout_tf_aggregated_across_starts": ho_tfs_agg,
        "fraction_starts_improving_heldout_vs_baseline": frac_imp,
        "model_seeds_eval": model_seeds_eval,
        "cross_session_scale_note": "Primary fit_scales_vec reused unchanged for all cross-session normalized MSE comparisons.",
    }

    # Equifinality combined with held-out prediction spread among comparable-fit starts
    comp_idx = list(cem_res["equifinality_calibration"]["comparable_fit_start_indices"])
    spread_comp_params = _parameter_spread_block([starts_cem[i]["best_theta"] for i in comp_idx])
    comp_param_cvs = [v["cv"] for v in spread_comp_params.values() if v.get("cv") is not None and math.isfinite(v["cv"])]
    mean_param_cv = float(np.mean(comp_param_cvs)) if comp_param_cvs else None

    pred_spread_per_tf, mean_pred_sd_over_scale = compute_heldout_pred_spread(cal_blocks, comp_idx, heldout_tfs, scales_vec)

    eq_crit = pr["equifinality_criteria"]
    n_comp = int(len(comp_idx))
    eq_supported = bool(
        n_comp >= 2
        and mean_param_cv is not None and mean_param_cv > float(eq_crit["param_cv_threshold"])
        and mean_pred_sd_over_scale is not None and mean_pred_sd_over_scale < float(eq_crit["heldout_pred_spread_over_scale_threshold"])
    )
    eq_full = {
        **cem_res["equifinality_calibration"],
        "criteria": {
            "comparable_fit_rel_factor": eq_crit["comparable_fit_rel_factor"],
            "param_cv_threshold": eq_crit["param_cv_threshold"],
            "heldout_pred_spread_over_scale_threshold": eq_crit["heldout_pred_spread_over_scale_threshold"],
        },
        "calibrated_parameter_median": cem_res["equifinality_calibration"]["median_theta_across_starts"],
        "mean_param_cv_comparable_fits": mean_param_cv,
        "heldout_prediction_spread_across_comparable_starts": pred_spread_per_tf,
        "mean_heldout_pred_sd_over_scale_comparable_fits": mean_pred_sd_over_scale,
        "equifinality_supported_by_pre_specified_criterion": eq_supported,
    }

    # Sensitivity analysis from central differences
    J_by_anchor: dict[str, np.ndarray] = {}
    theta_center_by_anchor: dict[str, dict[str, float]] = {}
    for tag, out in sens_outs:
        ai = int(tag["anchor_start_index"])
        key = str(ai)
        if key not in J_by_anchor:
            J_by_anchor[key] = np.zeros((len(SUMMARY_NAMES), len(R4_PARAM_NAMES)), dtype=np.float64)
            theta_center_by_anchor[key] = tag["theta_center"]
        vec = out["by_group"]["cal"]["summary_vec"] if out.get("finite") and "cal" in out.get("by_group", {}) else [0.0] * len(SUMMARY_NAMES)
        j_col = R4_PARAM_NAMES.index(tag["param_name"])
        s_sign = int(tag["sign"])
        # J = (S_plus - S_minus) / (2*h) accumulated half each
        J_by_anchor[key][:, j_col] += (s_sign * np.asarray(vec, dtype=np.float64)) / (2.0 * h_log)

    sens_per_anchor = {}
    norms_accum = np.zeros(len(R4_PARAM_NAMES), dtype=np.float64)
    row_norm_accum = np.zeros(len(SUMMARY_NAMES), dtype=np.float64)
    dom_param_per_summary = {}
    sc_arr = np.asarray(scales_vec, dtype=np.float64)
    for key, J in J_by_anchor.items():
        J_std = J / sc_arr[:, None]
        col_norms = np.linalg.norm(J_std, axis=0)
        row_norms = np.linalg.norm(J_std, axis=1)
        norms_accum += col_norms
        row_norm_accum += row_norms
        dom = {SUMMARY_NAMES[i]: R4_PARAM_NAMES[int(np.argmax(np.abs(J_std[i])))] for i in range(len(SUMMARY_NAMES))}
        for i, sn in enumerate(SUMMARY_NAMES):
            dom_param_per_summary.setdefault(sn, []).append(dom[sn])
        sens_per_anchor[f"start_{key}"] = {
            "anchor_start_index": int(key),
            "anchor_label": f"start_{key}",
            "theta_center": theta_center_by_anchor[key],
            "jacobian_dS_dlogp": J.tolist(),
            "jacobian_scaled_by_fit_scales": J_std.tolist(),
            "param_sensitivity_norm": {R4_PARAM_NAMES[j]: float(col_norms[j]) for j in range(len(R4_PARAM_NAMES))},
            "summary_sensitivity_row_norm": {SUMMARY_NAMES[i]: float(row_norms[i]) for i in range(len(SUMMARY_NAMES))},
            "dominant_parameter_per_summary_stat": dom,
        }

    mean_norms_vec = norms_accum / max(1, len(J_by_anchor))
    mean_norms_map = {R4_PARAM_NAMES[j]: float(mean_norms_vec[j]) for j in range(len(R4_PARAM_NAMES))}
    max_norm = float(mean_norms_vec.max()) if len(mean_norms_vec) else 0.0
    w_thresh = float(sens_cfg["weak_constraint_relative_norm_threshold"])
    weak_params = [R4_PARAM_NAMES[j] for j in range(len(R4_PARAM_NAMES)) if mean_norms_vec[j] < w_thresh * max_norm]
    ranking = [R4_PARAM_NAMES[int(i)] for i in np.argsort(-mean_norms_vec)]
    dom_consensus = {sn: max(set(votes), key=votes.count) for sn, votes in dom_param_per_summary.items()}
    sens_summary = {
        "definition": sens_cfg["jacobian_definition"],
        "model_seed": int(sens_cfg["model_seed_for_sensitivity"]),
        "obs_seed": int(sens_cfg["obs_seed_for_sensitivity"]),
        "anchor_labels": [f"start_{ai}" for ai in anchor_indices],
        "per_anchor": sens_per_anchor,
        "mean_sensitivity_norm_per_param": mean_norms_map,
        "ranking_most_to_least_sensitive": ranking,
        "weak_constraint_relative_norm_threshold": w_thresh,
        "weakly_constrained_params_relative_to_max": weak_params,
        "dominant_parameter_per_summary_stat": dom_consensus,
        "dominant_votes_per_anchor": dom_param_per_summary,
    }

    # Locomotion comparison (out_of_condition_natural) at both thresholds 2.0 and 5.0 cm/s
    loc_by_thr_out = {}
    for thr_key in ("2.0", "5.0"):
        rb = pr["real_locomotion"]["by_threshold_cm_s"][thr_key]
        r_metrics = rb["metrics_mean_over_draws"] if rb.get("valid") else {}
        model_rows = []
        for te in theta_entries:
            lab = te["label"]
            loc_outs = [by_label_kind[(lab, "loco", int(ms))] for ms in model_seeds_eval]
            loc_ms = [o.get("locomotion_model") for o in loc_outs if o.get("locomotion_model") and o["locomotion_model"].get("valid")]
            loc_ctrl = [o.get("locomotion_control_model") for o in loc_outs if o.get("locomotion_control_model") and o["locomotion_control_model"].get("valid")]
            if not loc_ms or not r_metrics:
                continue
            m_dff = float(np.mean([m["diff_dff_loc_minus_stat"] for m in loc_ms]))
            m_corr = float(np.mean([m["corr_diff_loc_minus_stat"] for m in loc_ms]))
            m_mi = float(np.mean([m["mi_dff"] for m in loc_ms]))
            m_ctrl_dff = float(np.mean([m["diff_dff_loc_minus_stat"] for m in loc_ctrl])) if loc_ctrl else None
            r_dff = float(r_metrics["diff_dff_loc_minus_stat"]["mean"])
            r_corr = float(r_metrics["corr_diff_loc_minus_stat"]["mean"])
            dir_dff = bool(np.sign(m_dff) == np.sign(r_dff)) if abs(m_dff) > 1e-12 and abs(r_dff) > 1e-12 else bool(abs(m_dff - r_dff) < 1e-4)
            dir_corr = bool(np.sign(m_corr) == np.sign(r_corr)) if abs(m_corr) > 1e-12 and abs(r_corr) > 1e-12 else bool(abs(m_corr - r_corr) < 1e-4)
            model_rows.append(
                {
                    "model_label": lab,
                    "is_baseline": te["is_baseline"],
                    "start_index": te["start_index"],
                    "model_diff_dff_loc_minus_stat": m_dff,
                    "real_diff_dff_mean": r_dff,
                    "real_diff_dff_sd": float(r_metrics["diff_dff_loc_minus_stat"]["sd_across_draws"]),
                    "abs_error_vs_real_mean_dff": abs(m_dff - r_dff),
                    "direction_match_dff": dir_dff,
                    "model_corr_diff": m_corr,
                    "real_corr_diff": r_corr,
                    "direction_match_corr": dir_corr,
                    "model_mi_dff": m_mi,
                    "real_mi_dff_mean": float(r_metrics["mi_dff"]["mean"]),
                    "model_control_diff_dff": m_ctrl_dff,
                    "per_eval_seed_diff_dff": [float(m["diff_dff_loc_minus_stat"]) for m in loc_ms],
                }
            )
        loc_by_thr_out[thr_key] = {
            "comparison_type": "out_of_condition_natural",
            "biological_claim_ceiling": "algorithmic_level_only",
            "claim_scope": claim_scope_label("out_of_condition_natural", "algorithmic_level_only"),
            "real": {
                "loco_speed_thresh_cm_s": rb["loco_speed_thresh_cm_s"],
                "conditions_used_count": rb["conditions_used_count"],
                "n_stat_trials_per_draw": rb["n_stat_trials_per_draw"],
                "n_loc_trials_per_draw": rb["n_loc_trials_per_draw"],
                "metrics_mean_over_draws": r_metrics,
            },
            "models": model_rows,
        }

    # Manifests (validated) with proper comparison_type tags
    cfg_m = MicrocircuitConfig.for_arm("A", seed=int(pr["protocol"]["model_seed_cem"]), overrides={"graph": {"substrate": "v1_laminar", "num_cells": pr["protocol"]["n_cells_model"], "mean_in_degree": pr["protocol"]["mean_in_degree_model"]}})
    eng_m = MicrocircuitEngine(cfg_m, B=1, device="cpu")
    m_stat = build_base_manifest(
        eng_m, eng_m.rule, seed=int(pr["protocol"]["model_seed_cem"]), code_version=code_version(), comparison_type="unmatched_prediction",
        extra={
            "arm": "A_R4_calibrated", "mechanism_origin": "mechanistic_teacher",
            "training_signal": "CEM_summary_stat_fit_external_GCAMP_never_spike_to_dff_imitation",
            "bptt_horizon_ms": 0.0, "plasticity_enabled_during_sim": False,
            "experiment": "mc_r4_heldout_sensitivity_equifinality",
        },
    )
    m_loc = build_base_manifest(
        eng_m, eng_m.rule, seed=int(pr["protocol"]["model_seed_cem"]), code_version=code_version(), comparison_type="out_of_condition_natural",
        extra={
            "arm": "A_R4_calibrated", "mechanism_origin": "mechanistic_teacher",
            "training_signal": "CEM_summary_stat_fit_on_stationary_only_locomotion_heldout_not_fitted",
            "bptt_horizon_ms": 0.0, "plasticity_enabled_during_sim": False,
            "experiment": "mc_r4_locomotion_out_of_condition_natural",
        },
    )
    m_stat = validate_manifest(m_stat)
    m_loc = validate_manifest(m_loc)

    microns_loaded = MICRONS_SUMMARY_PATH.exists()
    summary = {
        "record_type": "measured_R4_real_data_calibration_summary",
        "experiment": "mc_r4_external_gcamp_allen2p_calibration",
        "code_version": code_version(),
        "prereg_commit": git_info["prereg_commit"],
        "prereg_git_verification_calibrate": cem_res.get("prereg_git_verification"),
        "prereg_git_verification_eval": git_info,
        "protocol": pr["protocol"],
        "obs_cfg": pr["obs_cfg"],
        "parameter_names": list(R4_PARAM_NAMES),
        "parameter_bounds": pr["parameter_bounds"],
        "calibrated_parameter_median": eq_full["calibrated_parameter_median"],
        "nwb_files": pr["nwb_files"],
        "summary_names": list(SUMMARY_NAMES),
        "real_reference_primary_summary": {
            "target_mean_dict": pr["real_reference_primary"]["target_mean_dict"],
            "target_mean_vec": pr["real_reference_primary"]["target_mean_vec"],
            "bootstrap_sd_vec": pr["real_reference_primary"]["target_bootstrap_sd_vec"],
            "fit_scales_vec": pr["real_reference_primary"]["fit_scales_vec"],
            "cal_R_ori_mean": pr["real_reference_primary"]["cal_R_ori_mean"],
        },
        "real_heldout_sessions_summary": [
            {"target_mean_vec": s["target_mean_vec"], "heldout_by_tf_mean": {k: v["vector_mean"] for k, v in s["heldout_by_tf"].items()}}
            for s in pr["real_heldout_sessions"]
        ],
        "cem": cem_res,
        "stationary_and_heldout": stat_eval_summary,
        "equifinality": eq_full,
        "sensitivity": sens_summary,
        "locomotion": loc_by_thr_out,
        "locomotion_manifests": [m_loc],
        "manifests": [m_stat, m_loc],
        "manifest_stationary": m_stat,
        "manifest_locomotion": m_loc,
        "comparison_type": "unmatched_prediction",
        "comparison_type_locomotion": "out_of_condition_natural",
        "biological_claim_ceiling": "algorithmic_level_only",
        "controlled_perturbation_matched_count": 0,
        "no_matched_biological_perturbation_data_claimed": True,
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "microns_cave_anonymous_status": "Blocked by OAuth redirect to Google sign-in HTML on anonymous probes (documented D40 and mc_r4_microns_cave_probe record); CAVE raw queries NOT obtained; private tokens never read or bypassed. MICrONS priors from anonymous public static CSVs (HTTP 200, measured) + published peer-reviewed values.",
        "microns_static_summary_loaded": bool(microns_loaded),
        "claim_ceiling_text": "Calibrated model summary-statistic fit only (not unique biological ground-truth dynamics; subject to equifinality). A arm plasticity off during calibration sim; no runtime backprop or external decoder writes into brain.",
        "wall_time_total_sec": time.perf_counter() - t_start,
    }

    # Make eval_summary reference sensitivity field for ledger update helper
    summary["sensitivity"] = sens_summary
    if update_ledger:
        counts = update_parameter_ledger(pr, cem_res, summary, LEDGER_PATH)
        summary["ledger_origin_counts_after_update"] = counts
        print(f"[r4 eval] updated parameter provenance ledger: {counts}", flush=True)

    summary = _json_safe(summary)
    (work_dir / "mc_r4_calibration.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if write_docs:
        out_p = ROOT / "docs" / "data" / "mc_r4_calibration.json"
        out_p.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_md_block(ROOT / "docs" / "EXPERIMENTS.md", render_r4_markdown(summary), "<!-- MC_R4_BEGIN -->", "<!-- MC_R4_END -->")
        print(f"[r4 eval] wrote {out_p} and EXPERIMENTS.md MC_R4 block", flush=True)
    print(
        f"[r4 eval] cal losses mean={summary['stationary_and_heldout']['calibrated_summary_across_5_starts']['cal_loss_mean']} vs base={baseline_block['cal_loss_mean_over_eval_seeds']}; "
        f"heldout norm mse mean={summary['stationary_and_heldout']['calibrated_summary_across_5_starts']['heldout_mean_norm_mse']} vs base={base_ho_mse}; eq_supported={eq_supported}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("precheck-model", "pre-register", "calibrate", "eval", "render", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-cells-model", type=int, default=600)
    ap.add_argument("--mean-in-degree-model", type=float, default=32.0)
    ap.add_argument("--model-seed-cem", type=int, default=42)
    ap.add_argument("--cem-pop", type=int, default=10)
    ap.add_argument("--cem-iters", type=int, default=6)
    ap.add_argument("--cem-elites", type=int, default=3)
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/r4")
    ap.add_argument("--write-docs", action="store_true")
    ap.add_argument("--update-ledger", action="store_true")
    args = ap.parse_args()

    if args.part == "precheck-model":
        run_precheck_model(args)
        return
    if args.part in ("pre-register", "all"):
        run_pre_register(args)
        if args.part == "pre-register":
            return
        # In `--part all`, pre-register runs first then STOP unless prereg already committed — enforce never run CEM uncommitted
        print("[r4 all] pre-registration written; STOPPING before calibrate because prereg must be committed & pushed before CEM runs. Run --part calibrate after committing prereg.", flush=True)
        return
    if args.part == "calibrate":
        run_calibrate(args, args.write_docs)
        return
    if args.part == "eval":
        run_eval(args, args.write_docs, args.update_ledger)
        return
    if args.part == "render":
        p_saved = ROOT / args.work_dir / "mc_r4_calibration.json"
        if not p_saved.exists():
            p_saved = ROOT / "docs" / "data" / "mc_r4_calibration.json"
        s = json.loads(p_saved.read_text(encoding="utf-8"))
        if s.get("equifinality", {}).get("mean_heldout_pred_sd_over_scale_comparable_fits") is None or "post_eval_equifinality_spread_fix_audit" not in s:
            s = recompute_equifinality_in_saved_summary(s)
        md = render_r4_markdown(s)
        write_md_block(ROOT / "docs" / "EXPERIMENTS.md", md, "<!-- MC_R4_BEGIN -->", "<!-- MC_R4_END -->")
        out_p = ROOT / "docs" / "data" / "mc_r4_calibration.json"
        out_p.write_text(json.dumps(s, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (ROOT / args.work_dir / "mc_r4_calibration.json").write_text(json.dumps(s, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[r4 render] rendered EXPERIMENTS.md MC_R4 block and wrote {out_p} from saved summary (no new simulations); eq_supported={s['equifinality']['equifinality_supported_by_pre_specified_criterion']} mean_pred_sd_over_scale={s['equifinality']['mean_heldout_pred_sd_over_scale_comparable_fits']}", flush=True)
        return


if __name__ == "__main__":
    main()
