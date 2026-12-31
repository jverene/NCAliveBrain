"""Shared branch-clone helpers for A3D Steps 5 and 6 (unpinned, arm A only).

Every branch organism is loaded fresh from its input checkpoint dict/path so branches
never share mutable tensors. All branch experiments are in-silico model-reliance-only
perturbations (`comparison_type="in_silico_model_reliance_only"`,
`biological_claim_ceiling="algorithmic_level_only"`). Canonical lifetimes are never reset.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import cpu_clone_tree, load_checkpoint_file
from ncalive_brain.microcircuit.a3d_edge_accounting import resolve_pair_keys_to_eids
from ncalive_brain.microcircuit.a3d_hashes import state_tree_sha256
from ncalive_brain.microcircuit.a3d_logging import RotatingJsonlLogger
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism

IN_SILICO_TAG = {
    "comparison_type": "in_silico_model_reliance_only",
    "biological_claim_ceiling": "algorithmic_level_only",
}


def sha256_int64_sorted(values: np.ndarray) -> str:
    arr = np.sort(np.asarray(values, dtype=np.int64).reshape(-1))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def append_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
        f.flush()


def reset_branch_logger_fresh_dir(org: A3DOrganism, log_dir: str | Path) -> None:
    """Close any loaded logger and attach a brand-new zero-counter RotatingJsonlLogger in a clean directory.

    Necessary because checkpoint `logger_state` holds canonical lifetime counters while a branch writes
    into its own fresh log directory; fresh local counters make local newline/record conservation exact.
    """
    old = org.logger
    if old is not None:
        try:
            old.close()
        except Exception:
            pass
    p = Path(log_dir)
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True, exist_ok=True)
    rtc = org.a3d_cfg.runtime
    org.logger = RotatingJsonlLogger(
        p,
        prefix="events",
        max_bytes_per_file=int(rtc.event_log_max_bytes_per_file),
        max_files=int(rtc.event_log_max_files),
        enabled=True,
        resume_existing=False,
    )


def open_branch_organism(
    snapshot_path: str | Path,
    work_root: str | Path,
    branch_id: str,
    arm_condition: str | None = None,
    enable_logging: bool = True,
    record_major: bool = True,
    clean_log_dir: bool = True,
) -> A3DOrganism:
    sd = load_checkpoint_file(str(snapshot_path), map_location="cpu")
    br_root = Path(work_root) / str(branch_id)
    log_dir = br_root / "event_log"
    if clean_log_dir and br_root.exists():
        shutil.rmtree(br_root)
    log_dir.mkdir(parents=True, exist_ok=True)
    org = A3DOrganism.from_state_dict(
        sd,
        enable_logging=bool(enable_logging),
        log_dir=str(log_dir) if enable_logging else None,
        device="cpu",
        attach_structural=True,
    )
    if arm_condition is not None:
        org.set_runtime_condition(arm_condition)
    if enable_logging:
        reset_branch_logger_fresh_dir(org, log_dir)
    org._record_major_flag = bool(enable_logging and record_major)
    org.rule.recording_enabled = bool(enable_logging and record_major)
    org.record_life_trial_rates = False
    return org


def disable_step4_controller_for_branch(org: A3DOrganism) -> None:
    org.curriculum_controller = None
    if isinstance(org.curriculum_extra_state, dict):
        org.curriculum_extra_state.pop("step4_curriculum_cfg", None)
        org.curriculum_extra_state["step4_controller_disabled_for_branch"] = True


def set_fixed_recovery_task(
    org: A3DOrganism,
    mode: str = "cue_response",
    cue_set: int = 0,
    c_plus: int = 0,
    secondary_cue_set: int | None = None,
    secondary_cue_prob: float = 0.0,
    secondary_c_plus: int | None = None,
) -> dict[str, Any]:
    """Pin a fixed task mapping on a branch organism without touching clock, phase origin or seeds."""
    disable_step4_controller_for_branch(org)
    t = org.task
    ss0, cs0, po0 = int(t.stream_seed), int(t.contingency_seed), int(t.phase_origin_tick)
    t.set_mode(str(mode), engine=None)
    t.cue_set = int(cue_set)
    t.secondary_cue_set = None if secondary_cue_set is None else int(secondary_cue_set)
    t.secondary_cue_prob = float(secondary_cue_prob)
    t.secondary_c_plus = int(c_plus) if secondary_c_plus is None else int(secondary_c_plus)
    if str(mode) == "source_localization":
        t.source_localization_c_plus = int(c_plus)
        t.c_plus_stage_override = None
    else:
        t.c_plus_stage_override = int(c_plus)
    t.probe_mode_override = None
    t.probe_cue_set_override = None
    t.probe_c_plus_override = None
    t.shuffled_reward = False
    t.manual_m_ticks = 0
    t.manual_m_val = 0.0
    if int(t.stream_seed) != ss0 or int(t.contingency_seed) != cs0 or int(t.phase_origin_tick) != po0:
        raise RuntimeError("set_fixed_recovery_task altered stream_seed/contingency_seed/phase_origin_tick")
    return {
        "mode": str(t.mode),
        "cue_set": int(t.cue_set),
        "c_plus": int(c_plus),
        "phase_origin_tick": int(t.phase_origin_tick),
        "stream_seed": int(t.stream_seed),
        "contingency_seed": int(t.contingency_seed),
        "period_ticks": int(t.period_ticks),
        "start_tick": int(org.tick),
        "reward_amplitude": float(t.reward_amplitude),
        "m_env_unrewarded_amplitude": float(t.m_env_unrewarded_amplitude),
        "out_start_ticks": int(t.out_start_ticks),
        "out_end_ticks": int(t.out_end_ticks),
    }


def expected_fixed_m_env_array(task_clone: Any, t_start: int, n_ticks: int) -> np.ndarray:
    """Exact float32 expected per-tick st.m_env[0] from a detached task clone (`manual_m_ticks` must be 0)."""
    if int(getattr(task_clone, "manual_m_ticks", 0)) != 0:
        raise ValueError("manual_m_ticks must be 0 for fixed recovery m_env schedule")
    n = int(n_ticks)
    out = np.zeros(n, dtype=np.float32)
    rew = float(task_clone.reward_amplitude)
    unrew = float(task_clone.m_env_unrewarded_amplitude)
    for i in range(n):
        inf = task_clone.trial_info_at_tick(int(t_start) + i, stream_seed=int(task_clone.stream_seed))
        if bool(inf["in_reward"]):
            out[i] = np.float32(rew if bool(inf["rewarded"]) else unrew)
    return out


def compute_fixed_task_expected_m_env(task_info_dicts: list[dict[str, Any]], task_desc: dict[str, Any]) -> np.ndarray:
    rew = float(task_desc["reward_amplitude"])
    unrew = float(task_desc["m_env_unrewarded_amplitude"])
    out = np.zeros(len(task_info_dicts), dtype=np.float64)
    for i, inf in enumerate(task_info_dicts):
        if inf["in_reward"]:
            out[i] = rew if bool(inf["rewarded"]) else unrew
    return out





def step_branch_collect_m_env(org: A3DOrganism, n_ticks: int, nonfinite_check_interval: int = 100) -> dict[str, Any]:
    """Step 1 tick at a time collecting exact st.m_env[0] and periodic nonfinite checks (clean exact schedule SHA)."""
    t0 = int(org.tick)
    n = int(n_ticks)
    vals = np.zeros(n, dtype=np.float32)
    steps_done = 0
    diverged_midway = False
    nonfinite_midway = False
    for i in range(n):
        if bool(org.diverged):
            diverged_midway = True
            break
        org.step_ticks(1)
        vals[i] = float(org.engine.state.m_env.reshape(-1)[0].detach().cpu().item())
        steps_done += 1
        if (steps_done % int(nonfinite_check_interval)) == 0 or steps_done == n:
            if not bool(org.check_nonfinite()):
                nonfinite_midway = True
                break
    live_arr = vals[:steps_done]
    t_ref = org.task.clone()
    exp_arr = expected_fixed_m_env_array(t_ref, t0, steps_done) if steps_done > 0 else np.zeros(0, dtype=np.float32)
    exact_sched = bool(steps_done == n and np.array_equal(live_arr, exp_arr))
    return {
        "tick_start": int(t0),
        "tick_end": int(org.tick),
        "ticks_stepped": int(steps_done),
        "target_n_ticks": int(n),
        "diverged_midway": bool(diverged_midway or org.diverged),
        "nonfinite_midway": bool(nonfinite_midway),
        "nonfinite_ok_end": bool(org.check_nonfinite()),
        "m_env_live_sha256": hashlib.sha256(live_arr.tobytes()).hexdigest(),
        "m_env_expected_sha256": hashlib.sha256(exp_arr.tobytes()).hexdigest(),
        "m_env_schedule_exact_match": exact_sched,
        "m_env_max_abs_err": float(np.max(np.abs(live_arr.astype(np.float64) - exp_arr.astype(np.float64)))) if steps_done > 0 else 0.0,
    }


def cut_pair_keys_on_org(
    org: A3DOrganism,
    keys_to_cut: np.ndarray | list[int],
    cause: str,
    lesion_class: str,
    branch_role: str,
    audit_jsonl_path: str | Path,
) -> dict[str, Any]:
    """Resolve exact (src,dst) keys to current edge indices, write full per-edge audit JSONL, and cut via organism."""
    topo = org.engine.topo
    n = int(topo.N)
    src = topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    q_keys = np.unique(np.asarray(keys_to_cut, dtype=np.int64).reshape(-1))
    if q_keys.size == 0:
        return {"n_cut": 0, "E_before": int(org.engine.E), "E_after": int(org.engine.E), "all_requested_keys_found": True, "audit_records_written": 0, "cause": str(cause), **IN_SILICO_TAG}
    eids, info = resolve_pair_keys_to_eids(src, dst, n, q_keys)
    if not info["all_found"]:
        raise ValueError(f"cut_pair_keys_on_org: {info['missing_count']} requested pair keys missing from current graph")
    e_before = int(org.engine.E)
    sa_idx = org.engine.reg.e_idx("s_ampa")
    sn_idx = org.engine.reg.e_idx("s_nmda")
    sg_idx = org.engine.reg.e_idx("s_gaba")
    ec = org.engine.state.edge_ch[0].detach().cpu().numpy().astype(np.float64)
    dly = topo.edge_delay.detach().cpu().numpy().astype(np.int64)
    ln = topo.edge_len_um.detach().cpu().numpy().astype(np.float64)
    ebs = org.edge_birth_step.detach().cpu().numpy().astype(np.int64)
    ela = org.edge_last_active.detach().cpu().numpy().astype(np.int64)
    reg_i = np.asarray(org.region_idx_np, dtype=np.int64)
    t_now = int(org.tick)
    lstep = int(org.lifetime_step)

    recs: list[dict[str, Any]] = []
    for e in eids.tolist():
        s_i = int(src[e])
        d_i = int(dst[e])
        sa_b = float(ec[e, sa_idx])
        sg_b = float(ec[e, sg_idx])
        sn_b = float(ec[e, sn_idx])
        is_e = float(org.is_exc_mask[s_i]) > 0.5
        recs.append(
            {
                "event_type": "synapse_pruned_branch_lesion_audit",
                "tick": t_now,
                "lifetime_step": lstep,
                "src": s_i,
                "dst": d_i,
                "edge_index_at_cut": int(e),
                "region_src": int(reg_i[s_i]),
                "region_dst": int(reg_i[d_i]),
                "cause": str(cause),
                "lesion_class": str(lesion_class),
                "branch_role": str(branch_role),
                "s_ampa_before": sa_b,
                "s_ampa_after": 0.0,
                "s_nmda_before": sn_b,
                "s_gaba_before": sg_b,
                "s_gaba_after": 0.0,
                "s_eff_before": (sa_b if is_e else sg_b),
                "delay_ticks": int(dly[e]),
                "len_um": float(ln[e]),
                "edge_birth_step": int(ebs[e]),
                "edge_last_active": int(ela[e]),
                "pair_key": int(s_i * n + d_i),
                **IN_SILICO_TAG,
            }
        )
    append_jsonl(audit_jsonl_path, recs)
    res = org.remove_edge_indices(
        eids,
        cause=str(cause),
        extra_fields={
            "lesion_class": str(lesion_class),
            "branch_role": str(branch_role),
            "comparison_type": "in_silico_model_reliance_only",
            "biological_claim_ceiling": "algorithmic_level_only",
        },
    )
    org.engine.events.emit(
        lstep, "lesion", str(cause),
        ids={"lost_synapses": int(len(eids)), "cells": []},
        values={"n_cut": int(len(eids)), "synapses_before": int(e_before), "synapses_after": int(org.engine.E), "lesion_class": str(lesion_class), **IN_SILICO_TAG},
    )
    return {
        "n_cut": int(len(eids)),
        "E_before": int(e_before),
        "E_after": int(org.engine.E),
        "all_requested_keys_found": True,
        "audit_records_written": int(len(recs)),
        "cut_pair_keys_sorted_sha256": sha256_int64_sorted(q_keys),
        "edge_count_identity_ok": bool(int(org.engine.E) == int(e_before) - int(len(eids))),
        **IN_SILICO_TAG,
    }


def organism_event_counters(org: A3DOrganism) -> dict[str, int]:
    return {
        "major_weight_events_total": int(org.major_weight_events_total),
        "synapses_created_total": int(org.synapses_created_total),
        "synapses_pruned_total": int(org.synapses_pruned_total),
        "tick": int(org.tick),
        "lifetime_step": int(org.lifetime_step),
    }


def logger_branch_stats(org: A3DOrganism, start_counters: dict[str, int] | None = None) -> dict[str, Any]:
    lg = org.logger
    if lg is None:
        return {"logger_present": False, "logger_zero_drop_ok": True, "logger_newline_conservation_ok": True, "logger_window_identity_ok": True, "logger_retained_cap_ok": True}
    org.flush_major_weight_events(emit_event=False)
    lg.flush()
    paths = lg.retained_paths()
    nl = 0
    for p in paths:
        if p.exists():
            with open(p, "rb") as f:
                while True:
                    b = f.read(4 * 1024 * 1024)
                    if not b:
                        break
                    nl += b.count(b"\n")
    summ = lg.summary()
    rec_w = int(summ["records_written_total"])
    if start_counters is not None:
        dm = int(org.major_weight_events_total) - int(start_counters["major_weight_events_total"])
        db = int(org.synapses_created_total) - int(start_counters["synapses_created_total"])
        dp = int(org.synapses_pruned_total) - int(start_counters["synapses_pruned_total"])
        win_id_ok = bool(rec_w == dm + db + dp)
    else:
        dm = db = dp = None
        win_id_ok = True
    return {
        "logger_present": True,
        "logger_records_written_total": rec_w,
        "logger_segments_dropped_total": int(summ["segments_dropped_total"]),
        "logger_records_dropped_oldest_total": int(summ["records_dropped_oldest_total"]),
        "logger_newline_count": int(nl),
        "logger_n_retained_files": int(len(paths)),
        "logger_max_files": int(summ["max_files"]),
        "logger_total_retained_bytes": int(summ["total_retained_bytes"]),
        "logger_zero_drop_ok": bool(int(summ["segments_dropped_total"]) == 0 and int(summ["records_dropped_oldest_total"]) == 0),
        "logger_newline_conservation_ok": bool(int(nl) + int(summ["records_dropped_oldest_total"]) == rec_w),
        "logger_window_identity_ok": win_id_ok,
        "window_d_major_weight": dm,
        "window_d_synapses_created": db,
        "window_d_synapses_pruned": dp,
        "logger_retained_cap_ok": bool(len(paths) <= int(summ["max_files"])),
    }


def full_physics_sha256(org: A3DOrganism) -> str:
    st = org.engine.state
    topo = org.engine.topo
    return state_tree_sha256(
        {
            "tick": int(st.tick),
            "lifetime_step": int(org.lifetime_step),
            "cell_ch": st.cell_ch,
            "edge_ch": st.edge_ch,
            "edge_last_t": st.edge_last_t,
            "m_env": st.m_env,
            "m_env_prev": st.m_env_prev,
            "spike_ring": st.spike_ring,
            "spike_now": st.spike_now,
            "edge_src": topo.edge_src,
            "edge_dst": topo.edge_dst,
            "edge_delay": topo.edge_delay,
            "edge_len_um": topo.edge_len_um,
        }
    )
