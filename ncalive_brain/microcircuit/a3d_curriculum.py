"""Deterministic lifelong curriculum schedule and controller for A3D Step 4 (arm A only).

Pure Python/numpy/torch and local unpinned helpers only. Never imports E/meta modules or
FastAPI/server modules. Stage application never touches lifetime clock, `phase_origin_tick`,
`stream_seed`, `contingency_seed`, weights, positions, or topology. Episode resets (control arm
`episodic_reset` only) call `org.episodic_reset_control`, which resets cell activity state only.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

import numpy as np

from ncalive_brain.microcircuit.a3d_hashes import canonical_json_sha256

STEP4_CONFIG_SHA256 = "a7aff87917b497210b1c2cd66b7e6dd2b9bef6eccb697bddf0ce44f8ebbb3306"
STEP4_ARM_LABELS = ("no_learning", "episodic_reset", "weight_only", "weight_plus_structure")
STEP4_DEFAULT_N_STAGES = 12
STEP4_DEFAULT_STAGE_TRIALS = 40
STEP4_DEFAULT_EPISODE_RESET_TICKS = 1200


def default_step4_spec_params(
    variant: str = "sequence",
    c_A: int = 0,
    stage_trials: int = STEP4_DEFAULT_STAGE_TRIALS,
    episode_reset_ticks: int = STEP4_DEFAULT_EPISODE_RESET_TICKS,
    n_stages: int = STEP4_DEFAULT_N_STAGES,
) -> dict[str, Any]:
    if variant not in ("sequence", "fallback_routing"):
        raise ValueError(f"unknown curriculum variant {variant!r}")
    c_a = int(c_A)
    return {
        "variant": str(variant),
        "n_stages": int(n_stages),
        "n_experiences": 6,
        "stage_trials": int(stage_trials),
        "episode_reset_ticks": int(episode_reset_ticks),
        "c_A": c_a,
        "c_B": int(1 - c_a),
        "c_plus_seq": 0,
        "seq_cue_set": 3,
    }


def curriculum_spec_sha256(spec_params: dict[str, Any]) -> str:
    return canonical_json_sha256(spec_params)


def curriculum_total_ticks(spec_params: dict[str, Any], period_ticks: int = 120) -> int:
    return int(spec_params["n_stages"]) * int(spec_params["stage_trials"]) * int(period_ticks)


def expected_episodic_resets(T_life: int, episode_reset_ticks: int) -> int:
    return len([t for t in range(1, int(T_life)) if int(t) % int(episode_reset_ticks) == 0])


def stage_experience_k(s: int, spec_params: dict[str, Any]) -> int:
    return (int(s) % int(spec_params["n_experiences"])) + 1


def stage_cycle_index(s: int, spec_params: dict[str, Any]) -> int:
    return int(s) // int(spec_params["n_experiences"])


def stage_name(s: int, spec_params: dict[str, Any]) -> str:
    s_i = int(s)
    k = stage_experience_k(s_i, spec_params)
    cyc = stage_cycle_index(s_i, spec_params)
    ctag = f"c{cyc + 1}"
    if k == 1:
        return f"s{s_i}_assoc_A_{ctag}"
    if k == 2:
        return f"s{s_i}_reverse_A_{ctag}"
    if k == 3:
        return f"s{s_i}_mix_B_A_{ctag}"
    if k == 4:
        return f"s{s_i}_alt_encoding_A_{ctag}"
    if k == 5:
        return f"s{s_i}_return_A_{ctag}"
    if str(spec_params["variant"]) == "sequence":
        return f"s{s_i}_sequence_{ctag}"
    return f"s{s_i}_route_{ctag}"


def stage_spec_at(s: int, spec_params: dict[str, Any]) -> dict[str, Any]:
    s_i = int(s)
    k = stage_experience_k(s_i, spec_params)
    c_a = int(spec_params["c_A"])
    c_rev = 1 - c_a
    c_b = int(spec_params["c_B"])
    seq_cs = int(spec_params["seq_cue_set"])
    if k == 1:
        return {
            "mode": "cue_response", "cue_set": 0, "secondary_cue_set": None, "secondary_cue_prob": 0.0,
            "secondary_c_plus": c_a, "c_plus_stage_override": c_a, "source_localization_c_plus": c_b, "seq_cue_set": seq_cs,
        }
    if k == 2:
        return {
            "mode": "cue_response", "cue_set": 0, "secondary_cue_set": None, "secondary_cue_prob": 0.0,
            "secondary_c_plus": c_a, "c_plus_stage_override": c_rev, "source_localization_c_plus": c_b, "seq_cue_set": seq_cs,
        }
    if k == 3:
        return {
            "mode": "cue_response", "cue_set": 1, "secondary_cue_set": 0, "secondary_cue_prob": 0.25,
            "secondary_c_plus": c_a, "c_plus_stage_override": c_b, "source_localization_c_plus": c_b, "seq_cue_set": seq_cs,
        }
    if k == 4:
        return {
            "mode": "cue_response", "cue_set": 2, "secondary_cue_set": 1, "secondary_cue_prob": 0.25,
            "secondary_c_plus": c_b, "c_plus_stage_override": c_a, "source_localization_c_plus": c_b, "seq_cue_set": seq_cs,
        }
    if k == 5:
        return {
            "mode": "cue_response", "cue_set": 0, "secondary_cue_set": None, "secondary_cue_prob": 0.0,
            "secondary_c_plus": c_a, "c_plus_stage_override": c_a, "source_localization_c_plus": c_b, "seq_cue_set": seq_cs,
        }
    if str(spec_params["variant"]) == "sequence":
        return {
            "mode": "sequence", "cue_set": seq_cs, "secondary_cue_set": None, "secondary_cue_prob": 0.0,
            "secondary_c_plus": c_a, "c_plus_stage_override": int(spec_params["c_plus_seq"]), "source_localization_c_plus": c_b,
            "seq_cue_set": seq_cs,
        }
    return {
        "mode": "source_localization", "cue_set": seq_cs, "secondary_cue_set": None, "secondary_cue_prob": 0.0,
        "secondary_c_plus": c_a, "c_plus_stage_override": None, "source_localization_c_plus": c_b, "seq_cue_set": seq_cs,
    }


def apply_stage_spec_to_task(task: Any, s: int, spec_params: dict[str, Any]) -> None:
    sp = stage_spec_at(s, spec_params)
    origin_before = int(task.phase_origin_tick)
    task.set_mode(str(sp["mode"]), engine=None)
    task.cue_set = int(sp["cue_set"])
    task.secondary_cue_set = None if sp["secondary_cue_set"] is None else int(sp["secondary_cue_set"])
    task.secondary_cue_prob = float(sp["secondary_cue_prob"])
    task.secondary_c_plus = int(sp["secondary_c_plus"])
    task.c_plus_stage_override = None if sp["c_plus_stage_override"] is None else int(sp["c_plus_stage_override"])
    task.source_localization_c_plus = int(sp["source_localization_c_plus"])
    task.seq_cue_set = int(sp["seq_cue_set"])
    if int(task.phase_origin_tick) != origin_before:
        raise RuntimeError("apply_stage_spec_to_task altered phase_origin_tick")


def set_step4_arm(org: Any, spec_params: dict[str, Any], arm_label: str) -> None:
    """Attach Step 4 curriculum/controller and arm toggles on a fresh tick-0 organism."""
    if arm_label not in STEP4_ARM_LABELS:
        raise ValueError(f"unknown Step 4 arm_label {arm_label!r}; expected {STEP4_ARM_LABELS}")
    if int(org.engine.tick) != 0 or int(org.task.phase_origin_tick) != 0:
        raise ValueError("set_step4_arm must be called on a fresh organism at tick 0")
    sp = copy.deepcopy(dict(spec_params))
    c_a_task = int(org.task.rewarded_cue_in_block(0))
    if c_a_task != int(sp["c_A"]):
        raise ValueError(f"task rewarded_cue_in_block(0)={c_a_task} != spec c_A={sp['c_A']}")

    if arm_label == "episodic_reset":
        org.set_runtime_condition("weight_plus_structure")
    else:
        org.set_runtime_condition(arm_label)

    org.record_life_trial_rates = True
    org.life_trial_o_anticip_rates = []
    org.life_trial_o_ro_rates = []
    org.life_trial_y_target = []
    org.life_trial_active_cells = []
    org.life_trial_ro_active_cells = []
    org.life_trial_erows = []
    org.life_trial_plast_updates = []

    extra = org.curriculum_extra_state
    extra["step4_curriculum_cfg"] = copy.deepcopy(sp)
    extra["step4_arm_kind"] = str(arm_label)
    extra["step4_last_episode_reset_tick"] = -1

    apply_stage_spec_to_task(org.task, 0, sp)
    org.curriculum_controller = A3DCurriculumController(sp, arm_label)
    org.curriculum_stage_index = 0
    org.curriculum_stage_name = stage_name(0, sp)
    org.curriculum_stage_start_tick = 0
    org.curriculum_stage_transitions = 0
    org.curriculum_stage_history = [
        {
            "stage_index": 0,
            "stage_name": org.curriculum_stage_name,
            "start_tick": 0,
            "applied_at_tick": 0,
            "experience_k": stage_experience_k(0, sp),
            "cycle_index": stage_cycle_index(0, sp),
        }
    ]
    extra["step4_applied_stage_index"] = 0


def ensure_step4_controller(org: Any) -> A3DCurriculumController:
    extra = org.curriculum_extra_state
    if not isinstance(extra, dict) or extra.get("step4_curriculum_cfg") is None:
        raise ValueError("organism has no step4_curriculum_cfg in curriculum_extra_state")
    sp = copy.deepcopy(extra["step4_curriculum_cfg"])
    arm_kind = str(extra.get("step4_arm_kind", "weight_plus_structure"))
    org.curriculum_controller = A3DCurriculumController(sp, arm_kind)
    return org.curriculum_controller


class A3DCurriculumController:
    """Time-indexed deterministic curriculum controller using `step_ticks` `before_tick` hook."""

    def __init__(self, spec_params: dict[str, Any], arm_kind: str):
        if arm_kind not in STEP4_ARM_LABELS:
            raise ValueError(f"invalid arm_kind {arm_kind!r}")
        self.spec_params = copy.deepcopy(dict(spec_params))
        self.arm_kind = str(arm_kind)

    def before_tick(self, org: Any, t_next: int) -> None:
        sp = self.spec_params
        t_now = int(t_next)
        period = int(org.task.period_ticks)
        stage_ticks = int(sp["stage_trials"]) * period
        n_stages = int(sp["n_stages"])
        s = min(n_stages - 1, max(0, t_now // stage_ticks))

        prev_applied = int(org.curriculum_extra_state.get("step4_applied_stage_index", -1))
        if prev_applied != s or int(org.curriculum_stage_index) != s:
            apply_stage_spec_to_task(org.task, s, sp)
            org.curriculum_stage_index = int(s)
            org.curriculum_stage_name = stage_name(s, sp)
            org.curriculum_stage_start_tick = int(s * stage_ticks)
            if prev_applied >= 0 and s != prev_applied:
                org.curriculum_stage_transitions = int(org.curriculum_stage_transitions) + 1
            h = org.curriculum_stage_history
            h.append(
                {
                    "stage_index": int(s),
                    "stage_name": org.curriculum_stage_name,
                    "start_tick": int(s * stage_ticks),
                    "applied_at_tick": int(t_now),
                    "experience_k": stage_experience_k(s, sp),
                    "cycle_index": stage_cycle_index(s, sp),
                }
            )
            if len(h) > 64:
                del h[:-64]
            org.curriculum_extra_state["step4_applied_stage_index"] = int(s)

        if self.arm_kind == "episodic_reset":
            ep_ticks = int(sp["episode_reset_ticks"])
            last_rt = int(org.curriculum_extra_state.get("step4_last_episode_reset_tick", -1))
            if t_now > 0 and ep_ticks > 0 and (t_now % ep_ticks) == 0 and last_rt != t_now:
                org.episodic_reset_control(cause="episodic_reset_curriculum_control")
                org.curriculum_extra_state["step4_last_episode_reset_tick"] = int(t_now)


def compute_curriculum_schedule(task_template: Any, spec_params: dict[str, Any], T_life: int) -> dict[str, Any]:
    """Pure expected per-tick `m_env` vector and per-trial schedule tuple array + SHAs.

    Uses a detached clone of `task_template` and the SAME `apply_stage_spec_to_task` function
    used by the live controller so reference and live schedules are identical by construction.
    """
    ref_t = task_template.clone()
    period = int(ref_t.period_ticks)
    stage_ticks = int(spec_params["stage_trials"]) * period
    n_stages = int(spec_params["n_stages"])
    stage_trials = int(spec_params["stage_trials"])
    T_life = int(T_life)

    m_env_vec = np.zeros(T_life, dtype=np.float64)
    rows_tr: list[list[int]] = []
    for s in range(n_stages):
        apply_stage_spec_to_task(ref_t, s, spec_params)
        t_lo = int(s * stage_ticks)
        t_hi = min(T_life, int((s + 1) * stage_ticks))
        for t in range(t_lo, t_hi):
            inf = ref_t.trial_info_at_tick(int(t))
            if inf["in_reward"]:
                m_env_vec[t] = float(ref_t.reward_amplitude if inf["rewarded"] else ref_t.m_env_unrewarded_amplitude)
            else:
                m_env_vec[t] = 0.0
        tr_lo = int(s * stage_trials)
        tr_hi = min(int(np.ceil(T_life / float(period))), int((s + 1) * stage_trials))
        for ti in range(tr_lo, tr_hi):
            inf0 = ref_t.trial_info_at_tick(int(ti * period) + 1)
            rows_tr.append(
                [
                    int(ti),
                    int(inf0["cue"]),
                    int(inf0["cue_set"]),
                    int(inf0["c_plus"]),
                    int(inf0["y_target"]),
                    int(bool(inf0["rewarded"])),
                    int(inf0["c1"]),
                    int(inf0["c2"]),
                ]
            )
    tr_arr = np.asarray(rows_tr, dtype=np.int64).reshape(-1, 8)
    m_sha = hashlib.sha256(np.ascontiguousarray(m_env_vec, dtype=np.float64).tobytes()).hexdigest()
    t_sha = hashlib.sha256(np.ascontiguousarray(tr_arr).tobytes()).hexdigest()
    return {
        "m_env_vec": m_env_vec,
        "trial_tuples": tr_arr,
        "m_env_per_tick_sha256": m_sha,
        "trial_schedule_sha256": t_sha,
        "T_life": T_life,
        "n_trials_span": int(tr_arr.shape[0]),
    }


def compute_curriculum_schedule_shas(task_template: Any, spec_params: dict[str, Any], T_life: int) -> tuple[str, str]:
    out = compute_curriculum_schedule(task_template, spec_params, T_life)
    return str(out["m_env_per_tick_sha256"]), str(out["trial_schedule_sha256"])
