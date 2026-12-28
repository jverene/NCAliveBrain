"""Single source of truth for pre-registered ladder grids, fixed meta, and config builders."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.ladder_run import build_ladder_cfg_dict

CALIB_SEEDS = [201, 202, 203]
GATE_SEEDS = [61, 62, 63, 64, 65, 66]
PRIMARY_SEEDS = [41, 42, 43, 44, 45, 46, 47, 48]
REPA_SEEDS = [41, 42, 43, 44, 45, 46]
RUNGS = ["P0", "P1", "P2", "P3"]

PREREG_PATH_REL = "docs/LADDER_PREREGISTRATION.md"
BUDGET_PATH_REL = "docs/data/mc_ladder_budget.json"
MICRO_BUDGET_PATH_REL = "docs/data/mc_e_diagnostic_budget.json"
CALIB_JSON_REL = "docs/data/mc_ladder_calib.json"
GATES_JSON_REL = "docs/data/mc_ladder_official_gates.json"
SUMMARY_JSON_REL = "docs/data/mc_ladder_summary.json"
BASELINE_FREEZE_JSON_REL = "docs/data/mc_ladder_baseline_freeze.json"

# Filled in pre-run commit before `--part calib` runs; never modified after calib begins.
L0_GRID: dict[str, list[dict[str, Any]]] = {
    "P0": [
        {
            "task_base": {"period_ms": 90.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 30.0, "reward_delay_ms": 0.0, "reward_duration_ms": 15.0, "cue_amplitude": 0.7, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.0},
            "task_params": {"fixed_c_plus": 0, "ro_start_ms": 15.0, "ro_end_ms": 40.0},
            "plant_extra": {"q_ampa": 0.6},
        },
        {
            "task_base": {"period_ms": 90.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 30.0, "reward_delay_ms": 0.0, "reward_duration_ms": 15.0, "cue_amplitude": 0.7, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.0},
            "task_params": {"fixed_c_plus": 0, "ro_start_ms": 15.0, "ro_end_ms": 40.0},
            "plant_extra": {"q_ampa": 0.7},
        },
    ],
    "P1": [
        {
            "task_base": {"period_ms": 160.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 30.0, "reward_delay_ms": 45.0, "reward_duration_ms": 15.0, "cue_amplitude": 0.7, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.0},
            "task_params": {"fixed_c_plus": 0, "ro_start_ms": 15.0, "ro_end_ms": 40.0},
            "plant_extra": {"q_ampa": 0.6},
        },
        {
            "task_base": {"period_ms": 160.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 30.0, "reward_delay_ms": 45.0, "reward_duration_ms": 15.0, "cue_amplitude": 0.7, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.0},
            "task_params": {"fixed_c_plus": 0, "ro_start_ms": 15.0, "ro_end_ms": 40.0},
            "plant_extra": {"q_ampa": 0.7},
        },
    ],
    "P2": [
        {
            "task_base": {"period_ms": 140.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 20.0, "reward_delay_ms": 35.0, "reward_duration_ms": 15.0, "cue_amplitude": 0.8, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.0},
            "task_params": {"fixed_c_plus": None, "u_tonic_amp": 0.18, "ro_start_ms": 15.0, "ro_end_ms": 30.0},
            "plant_extra": {"q_ampa": 0.5},
        },
        {
            "task_base": {"period_ms": 140.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 20.0, "reward_delay_ms": 35.0, "reward_duration_ms": 15.0, "cue_amplitude": 0.8, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.0},
            "task_params": {"fixed_c_plus": None, "u_tonic_amp": 0.16, "ro_start_ms": 15.0, "ro_end_ms": 30.0},
            "plant_extra": {"q_ampa": 0.5},
        },
    ],
    "P3": [
        {
            "task_base": {"period_ms": 180.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 25.0, "reward_delay_ms": 50.0, "reward_duration_ms": 20.0, "cue_amplitude": 1.5, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.03},
            "task_params": {"fixed_c_plus": None, "g_tonic_amp": 0.0, "ro_start_ms": 35.0, "ro_end_ms": 65.0},
            "plant_extra": {"q_ampa": 1.3},
        },
        {
            "task_base": {"period_ms": 180.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 25.0, "reward_delay_ms": 50.0, "reward_duration_ms": 20.0, "cue_amplitude": 1.0, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.03},
            "task_params": {"fixed_c_plus": None, "g_tonic_amp": 0.0, "ro_start_ms": 35.0, "ro_end_ms": 65.0},
            "plant_extra": {"q_ampa": 1.3},
        },
        {
            "task_base": {"period_ms": 180.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 25.0, "reward_delay_ms": 50.0, "reward_duration_ms": 20.0, "cue_amplitude": 1.5, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.03},
            "task_params": {"fixed_c_plus": None, "g_tonic_amp": 0.0, "ro_start_ms": 15.0, "ro_end_ms": 35.0},
            "plant_extra": {"q_ampa": 1.3},
        },
    ],
}
MECH_LR_GRID: dict[str, list[float]] = {
    "P0": [0.001, 0.002, 0.004, 0.007],
    "P1": [0.004, 0.007, 0.012, 0.002],
    "P2": [0.001, 0.002, 0.003, 0.005],
    "P3": [0.0005, 0.001, 0.002, 0.004],
}

TGT_HIGH_HZ_BY_RUNG = {"P0": 25.0, "P1": 25.0, "P2": 25.0, "P3": 20.0}
TGT_LOW_HZ = 0.0
P3_FF_G_TONIC_AMP = 0.4

E_DIET_EXTRA_FIXED = {
    "K_latent": 8,
    "edge_hidden": 32,
    "edge_layers": 2,
    "edge_activation": "tanh",
    "learn_log_tau": True,
    "latent_tau_prior": "log_spaced",
    "tau_min_ms": 5.0,
    "tau_max_ms": 2000.0,
    "mod_env_scale": 1.0,
    "strength_scale": 1.0,
}

E_PLAST_EXTRA_FIXED = {
    "learn_ds_gain": 0.05,
    "learn_lat_gain": 0.2,
}

FIXED_META_LADDER = {
    "B": 8,
    "n_meta_updates": 120,
    "lr": 0.003,
    "surrogate_temp": 2.0,
    "w_task": 1.0,
    "w_rate": 0.05,
    "w_energy": 0.01,
    "min_hz": 0.5,
    "max_hz": 60.0,
    "tgt_low_hz": TGT_LOW_HZ,
    "max_grad_norm": 5.0,
    "edge_hidden": 32,
    "edge_layers": 2,
    "K_latent": 8,
    "learn_log_tau": True,
    "num_threads_per_worker": 1,
    "loss_mode": "segment_rate",
    "K_trials_in_win": 2,
}

REPA_DISTILL_DEFAULTS = {
    "B": 8,
    "n_distill_updates": 120,
    "lr": 0.003,
    "stride_ticks": 5,
    "max_grad_norm": 5.0,
    "n_val_episodes": 3,
    "num_threads_per_worker": 1,
    "w_sampa": 1.0,
    "w_snmda": 0.25,
}


def ladder_spec_dict() -> dict[str, Any]:
    return {
        "L0_GRID": L0_GRID,
        "MECH_LR_GRID": MECH_LR_GRID,
        "TGT_HIGH_HZ_BY_RUNG": TGT_HIGH_HZ_BY_RUNG,
        "TGT_LOW_HZ": TGT_LOW_HZ,
        "P3_FF_G_TONIC_AMP": P3_FF_G_TONIC_AMP,
        "E_DIET_EXTRA_FIXED": E_DIET_EXTRA_FIXED,
        "E_PLAST_EXTRA_FIXED": E_PLAST_EXTRA_FIXED,
        "FIXED_META_LADDER": FIXED_META_LADDER,
        "REPA_DISTILL_DEFAULTS": REPA_DISTILL_DEFAULTS,
        "CALIB_SEEDS": CALIB_SEEDS,
        "GATE_SEEDS": GATE_SEEDS,
        "PRIMARY_SEEDS": PRIMARY_SEEDS,
        "REPA_SEEDS": REPA_SEEDS,
    }


def ladder_spec_sha256() -> str:
    s = json.dumps(ladder_spec_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_selected_configs(
    rung: str, l0_bundle: dict[str, Any], mech_lr: float, seed: int
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return (a_cfg_dict, e_cfg_dict, meta_params) for selected candidate at `seed`."""
    tb = dict(l0_bundle["task_base"])
    tp = dict(l0_bundle["task_params"])
    pl_extra = dict(l0_bundle.get("plant_extra") or {})
    qa = float(pl_extra["q_ampa"])
    pl_extra.setdefault("q_nmda", qa / 3.0)
    plast_a = dict(l0_bundle.get("plast_extra") or {})
    plast_a["mech_lr"] = float(mech_lr)
    plast_e = dict(plast_a)
    plast_e.update(E_PLAST_EXTRA_FIXED)

    a_cd = build_ladder_cfg_dict(
        rung, "A", int(seed), task_base=tb, task_params=tp,
        plant_extra=pl_extra, plast_extra=plast_a, diet_extra=dict(E_DIET_EXTRA_FIXED),
    )
    e_cd = build_ladder_cfg_dict(
        rung, "E-strict", int(seed), task_base=tb, task_params=tp,
        plant_extra=pl_extra, plast_extra=plast_e, diet_extra=dict(E_DIET_EXTRA_FIXED),
    )
    a_cd["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    e_cd["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    meta = dict(FIXED_META_LADDER)
    meta["tgt_high_hz"] = float(TGT_HIGH_HZ_BY_RUNG[rung])
    meta["tgt_low_hz"] = float(TGT_LOW_HZ)
    cfg_check = MicrocircuitConfig.from_dict(e_cd)
    assert cfg_check.input_diet.mode == "E-strict" and cfg_check.channels.mech_edge_traces is False
    return a_cd, e_cd, meta
