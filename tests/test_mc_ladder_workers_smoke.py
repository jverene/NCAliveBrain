from __future__ import annotations

import copy
from pathlib import Path

import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit.config import STRICT_E_GROUPS
from ncalive_brain.microcircuit.ladder_spec import build_selected_configs, L0_GRID, REPA_DISTILL_DEFAULTS
from ncalive_brain.microcircuit.ladder_run import (
    LIFE_DEFAULTS,
    distill_rep_a_worker,
    eval_ladder_trained_seed_worker,
    meta_train_ladder_worker,
)
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

SMALL_DIET = {"K_latent": 4, "edge_hidden": 8, "edge_layers": 1}
SMALL_META = {
    "B": 2, "n_meta_updates": 3, "lr": 3e-3, "surrogate_temp": 2.0,
    "w_task": 1.0, "w_rate": 0.05, "w_energy": 0.01, "min_hz": 0.5, "max_hz": 60.0,
    "tgt_high_hz": 25.0, "tgt_low_hz": 0.0, "max_grad_norm": 5.0,
    "edge_hidden": 8, "edge_layers": 1, "K_latent": 4, "learn_log_tau": True,
    "num_threads_per_worker": 1, "loss_mode": "segment_rate", "K_trials_in_win": 2,
}


def _small_pair(rung: str, seed: int):
    bundle = dict(L0_GRID[rung][0])
    bundle["task_base"] = dict(bundle["task_base"])
    bundle["task_base"]["period_ms"] = 80.0 if rung == "P0" else 130.0
    bundle["task_base"]["cue_duration_ms"] = 20.0
    bundle["task_base"]["sensory_delay_ms"] = 10.0
    bundle["task_base"]["reward_delay_ms"] = 0.0 if rung == "P0" else 20.0
    bundle["task_base"]["reward_duration_ms"] = 10.0
    bundle["task_params"] = dict(bundle["task_params"], ro_start_ms=15.0, ro_end_ms=30.0)
    a_cd, e_cd, _ = build_selected_configs(rung, bundle, 0.002, seed)
    e_cd["input_diet"].update(SMALL_DIET)
    a_cd["input_diet"].update(SMALL_DIET)
    return a_cd, e_cd


def test_tiny_e_meta_train_and_life_smoke(tmp_path: Path):
    a_cd, e_cd = _small_pair("P0", 101)
    ck = str(tmp_path / "e_tiny.pt")
    job = {"rung": "P0", "arm": "E-strict", "seed": 101, "cfg_dict": e_cd, "meta_params": dict(SMALL_META), "ckpt_path": ck, "label": "smoke_E"}
    summ = meta_train_ladder_worker(job)
    assert summ["rule_frozen"] is True and summ["nonfinite_losses"] == 0
    validate_manifest(summ["manifest"])
    assert summ["manifest"]["arm"] == "E-strict"
    assert summ["manifest"]["mechanism_origin"] == "meta_learned_functional_objective"
    assert summ["manifest"]["input_diet"]["allowed_groups"] == list(STRICT_E_GROUPS)
    assert summ["manifest"]["bptt_horizon_ms"] == 160.0

    rec = eval_ladder_trained_seed_worker({"ckpt_path": ck, "arm_label_override": "E-strict", "life_params": {"n_life_trials": 8, "n_probe_fit_trials": 10, "n_probe_test_trials": 12}})
    assert rec["arm"] == "E-strict" and rec["f_theta_unchanged_all_life_arms"] is True
    assert rec["life_init_bitwise_equal_all_arms"] is True
    assert all(d == 0.0 for d in rec["life_arms"]["no_learning"]["s_ampa_delta_vec"])
    assert rec["manifest"]["arm"] == "E-strict" and rec["manifest"]["mechanism_origin"] == "meta_learned_functional_objective"
    validate_manifest(rec["manifest"])
    assert _contains_forbidden(rec["manifest"]) is None


def test_tiny_repa_distill_and_life_smoke_labels_distilled_never_emergent(tmp_path: Path):
    a_cd, e_cd = _small_pair("P0", 103)
    ck = str(tmp_path / "repa_tiny.pt")
    dp = dict(REPA_DISTILL_DEFAULTS, B=2, n_distill_updates=3, lr=3e-3, stride_ticks=5)
    job = {
        "rung": "P0", "seed": 103, "cfg_dict": e_cd, "a_cfg_dict": a_cd, "meta_params": dict(SMALL_META),
        "distill_params": dp, "ckpt_path": ck, "label": "smoke_REPA",
    }
    summ = distill_rep_a_worker(job)
    assert summ["rule_frozen"] is True and len(summ["val_closed_loop_fidelity"]) == 3
    assert summ["val_s_ampa_nrmse_mean_per_seed"] >= 0.0
    validate_manifest(summ["manifest"])
    assert summ["manifest"]["arm"] == "REP-A"
    assert summ["manifest"]["mechanism_origin"] == "distilled_from_teacher"
    assert summ["manifest"]["input_diet"]["allowed_groups"] == list(STRICT_E_GROUPS)

    ck_obj = load_checkpoint_file(ck, map_location="cpu")
    assert ck_obj["arm_label"] == "REP-A"
    assert ck_obj["rule_meta"]["mechanism_origin"] == "distilled_from_teacher"

    rec = eval_ladder_trained_seed_worker({"ckpt_path": ck, "arm_label_override": "REP-A", "life_params": {"n_life_trials": 8, "n_probe_fit_trials": 10, "n_probe_test_trials": 12}})
    assert rec["arm"] == "REP-A" and rec["f_theta_unchanged_all_life_arms"] is True
    assert rec["manifest"]["arm"] == "REP-A" and rec["manifest"]["mechanism_origin"] == "distilled_from_teacher"
    assert "NOT emergence" in rec["manifest"]["training_signal"]
    validate_manifest(rec["manifest"])
    assert _contains_forbidden(rec["manifest"]) is None
