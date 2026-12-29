"""EG-5 system integration helpers and worker (development-only engineering validation).

Implements exact pre-declared EG-5 checks in docs/ENGINEERING_VALIDATION.md:
1. CPU checkpoint/resume at trial 20 -> fresh MicrocircuitEngine + fresh LadderTask + set_task +
   load_checkpoint -> continue to trial 40 -> bitwise state/RNG and post-resume frozen-clone q_ro equality,
   f_theta bitwise unchanged throughout.
2. canonical_snapshot / canonical_unchanged around probe_ladder_frozen_clone plus rule state bitwise equal.
3. Frozen post-life weights on 5 stream seeds [777, 8101, 8102, 8103, 8104] paired against no_learning
   post-life snapshot on same streams (plasticity OFF on probes via probe_ladder_frozen_clone).
4. MPS device execution: post-life cont and no_learning snapshots loaded on MPS -> frozen-clone probes on
   777 with plasticity OFF -> gain_mps = cont q_ro diff - nl q_ro diff; CPU gain_cpu computed identically
   on CPU post-life snapshots on 777; plus separate 10-trial plasticity-ON MPS life smoke verifying local
   edge updates execute and states remain finite; f_theta tensors bitwise equal to CPU before/after MPS.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import cpu_clone_tree, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit import eng as eng_pkg
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import bitwise_state_equal, canonical_snapshot, canonical_unchanged
from ncalive_brain.microcircuit.interventions import set_modulator_gain
from ncalive_brain.microcircuit.ladder import LadderTask, build_ladder_topology, probe_ladder_frozen_clone
from ncalive_brain.microcircuit.ladder_run import make_ladder_engine
from ncalive_brain.microcircuit.pool_context import boost_self

EG5_STREAM_SEEDS = [777, 8101, 8102, 8103, 8104]


def rule_sd_tensors_equal(sd1: dict[str, Any], sd2: dict[str, Any]) -> bool:
    """Bitwise tensor equality across CPU/MPS devices by comparing CPU copies (float32 exact)."""
    if isinstance(sd1, dict) and isinstance(sd2, dict):
        if set(sd1.keys()) != set(sd2.keys()):
            return False
        for k in sd1:
            if not rule_sd_tensors_equal(sd1[k], sd2[k]):
                return False
        return True
    if isinstance(sd1, (list, tuple)) and isinstance(sd2, (list, tuple)):
        return list(sd1) == list(sd2)
    if isinstance(sd1, torch.Tensor) and isinstance(sd2, torch.Tensor):
        if sd1.dtype != sd2.dtype or tuple(sd1.shape) != tuple(sd2.shape):
            return False
        return bool(torch.equal(sd1.detach().cpu(), sd2.detach().cpu()))
    return sd1 == sd2


def prepare_life_engine_for_mode(
    cfg_dict: dict[str, Any],
    rung: str,
    life_init_sd: dict[str, Any],
    rule_meta: dict[str, Any],
    mode: str,
    topology=None,
) -> MicrocircuitEngine:
    """Mirror run_one_life_arm_ladder setup verbatim on a fresh CPU engine (before life ticks)."""
    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    topo = topology if topology is not None else build_ladder_topology(rung)
    e = make_ladder_engine(cfg, rung, B=1, topology=topo)
    e.load_state_dict(life_init_sd)
    e.rule.arm = rule_meta["arm"]
    e.rule.mechanism_origin = rule_meta["mechanism_origin"]
    e.rule.training_signal = rule_meta["training_signal"]
    e.rule.set_frozen(True)

    e.task.stream_seed = int(life_init_sd["task"]["stream_seed"])
    e.task.contingency_seed = int(life_init_sd["task"]["contingency_seed"])
    e.task.contingency_seeds = None
    e.task.stream_seeds = None
    e.task.reversible = False
    e.task.phase_origin_tick = 0
    e.task.shuffled_reward = bool(mode == "shuffled_M_env")
    e.task.extra_reward_delay_ms = 0.0
    e.task._compute_schedule()
    e.task._rebuild_sens_template()

    e.plasticity_enabled = bool(mode != "no_learning")
    e.modulator_gain = 1.0
    if mode == "zero_modulator":
        set_modulator_gain(e, 0.0)
    return e


def run_life_ticks(e: MicrocircuitEngine, n_ticks: int) -> None:
    with torch.no_grad():
        for _ in range(int(n_ticks)):
            e.step_one(surrogate=False)


def load_engine_from_snapshot_on_device(
    cfg_dict: dict[str, Any],
    snap_sd: dict[str, Any],
    rung: str,
    device_str: str,
) -> MicrocircuitEngine:
    """Fresh MicrocircuitEngine on device with fresh LadderTask on device, loaded from CPU snapshot."""
    dev = torch.device(device_str)
    topo_dev = build_ladder_topology(rung, device=dev, dtype=torch.float32)
    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    e = MicrocircuitEngine(cfg, B=1, device=dev, dtype=torch.float32, topology=topo_dev)
    is_exc = torch.tensor(e.topo.phenotype_cell["is_exc"], dtype=torch.float32, device=dev)
    task = LadderTask(cfg.task, float(cfg.plant.dt_ms), rung, e.topo.positions, is_exc)
    e.set_task(task)
    e.load_state_dict(snap_sd)
    e.topo = topo_dev
    e.state.topo = topo_dev
    return e


def _all_finite_state(e: MicrocircuitEngine) -> bool:
    with torch.no_grad():
        return bool(
            torch.isfinite(e.state.cell_ch).all().item()
            and torch.isfinite(e.state.edge_ch).all().item()
            and torch.isfinite(e.state.m_env).all().item()
        )


def eg5_one_seed_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    seed_label = str(job["label"])
    ck_path = str(job["ckpt_path"])
    ck = load_checkpoint_file(ck_path, map_location="cpu")
    cfg_dict = ck["cfg_dict"]
    rung = str(ck.get("rung", "P0"))
    life_init_sd = ck["life_init_engine_sd"]
    rule_meta = ck["rule_meta"]
    f_theta_sd0 = ck.get("f_theta_sd_for_life", life_init_sd["rule"])
    n_life = int(job.get("n_life_trials", 40))
    n_probe = int(job.get("n_probe_test_trials", 40))

    # 1. CPU checkpoint/resume
    eng_c = prepare_life_engine_for_mode(cfg_dict, rung, life_init_sd, rule_meta, "contingent")
    period = int(eng_c.task.period_ticks)
    run_life_ticks(eng_c, (n_life // 2) * period)
    tmp_dir = eng_pkg.ENG_DIR / "eg5_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_mid = tmp_dir / f"{seed_label}_mid.pt"
    try:
        save_checkpoint_file(eng_c.state_dict(), str(tmp_mid))
        cfg = MicrocircuitConfig.from_dict(cfg_dict)
        topo_cpu = build_ladder_topology(rung)
        eng_r = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo_cpu)
        is_exc = torch.tensor(topo_cpu.phenotype_cell["is_exc"], dtype=torch.float32)
        task_fresh = LadderTask(cfg.task, float(cfg.plant.dt_ms), rung, topo_cpu.positions, is_exc)
        eng_r.set_task(task_fresh)
        eng_r.load_checkpoint(str(tmp_mid), map_location="cpu")

        n_rem_ticks = n_life * period - int(eng_c.tick)
        with torch.no_grad():
            for _ in range(n_rem_ticks):
                eng_c.step_one(surrogate=False)
                eng_r.step_one(surrogate=False)

        b_eq = bitwise_state_equal(eng_c, eng_r)
        rng_bg_eq = bool(torch.equal(eng_c.rng_bg.torch.get_state(), eng_r.rng_bg.torch.get_state()))
        rng_rel_eq = bool(torch.equal(eng_c.rng_release.torch.get_state(), eng_r.rng_release.torch.get_state()))
        stim_eq = bool(torch.equal(eng_c.stim_buffer, eng_r.stim_buffer))
        resume_bitwise_ok = bool(all(b_eq.values()) and rng_bg_eq and rng_rel_eq and stim_eq)

        ft_unch_c = rule_sd_tensors_equal(eng_c.rule.state_dict(), f_theta_sd0)
        ft_unch_r = rule_sd_tensors_equal(eng_r.rule.state_dict(), f_theta_sd0)
        p_c = probe_ladder_frozen_clone(eng_c, n_probe, stream_seed=777)
        p_r = probe_ladder_frozen_clone(eng_r, n_probe, stream_seed=777)
        q_ro_keys_eq = all(float(p_c["q_ro"][k]) == float(p_r["q_ro"][k]) for k in ("c_plus_mean_hz", "c_minus_mean_hz", "diff_hz"))
        q_ro_arr_eq = bool(np.array_equal(np.asarray(p_c["q_ro_rate_hz_per_trial"]), np.asarray(p_r["q_ro_rate_hz_per_trial"])))
        probe_q_ro_bitwise = bool(q_ro_keys_eq and q_ro_arr_eq)
        ckpt_resume_ok = bool(resume_bitwise_ok and ft_unch_c and ft_unch_r and probe_q_ro_bitwise)
    finally:
        tmp_mid.unlink(missing_ok=True)

    # eng_c is now post-life contingent engine at trial n_life (canonical clean after frozen probes)
    # Build fresh post-life no_learning engine from life_init_sd (no probes run on it until item 3)
    eng_nl = prepare_life_engine_for_mode(cfg_dict, rung, life_init_sd, rule_meta, "no_learning")
    run_life_ticks(eng_nl, n_life * period)
    ft_unch_nl = rule_sd_tensors_equal(eng_nl.rule.state_dict(), f_theta_sd0)
    cpu_ft_unch_all = bool(ft_unch_c and ft_unch_nl)

    # 2. Frozen clones canonical immutability
    snap_before = canonical_snapshot(eng_c)
    rs_before = cpu_clone_tree(eng_c.rule.state_dict())
    probe_ladder_frozen_clone(eng_c, n_probe, stream_seed=777)
    canon_checks = canonical_unchanged(eng_c, snap_before)
    frozen_clone_canonical_ok = bool(all(canon_checks.values()) and rule_sd_tensors_equal(rs_before, eng_c.rule.state_dict()))

    # 3. Stochastic streams on post-life weights (probes plasticity OFF via frozen clone)
    stream_gains = []
    stream_cont_diffs = []
    for ss in EG5_STREAM_SEEDS:
        dc = float(probe_ladder_frozen_clone(eng_c, n_probe, stream_seed=int(ss))["q_ro"]["diff_hz"])
        dn = float(probe_ladder_frozen_clone(eng_nl, n_probe, stream_seed=int(ss))["q_ro"]["diff_hz"])
        stream_cont_diffs.append(dc)
        stream_gains.append(dc - dn)
    mean_gain_5 = float(np.mean(stream_gains))
    n_pos_streams = int(sum(1 for g in stream_gains if g > 0.0))
    gain_cpu_777 = float(stream_gains[0])

    # 4. MPS device execution (post-life probes on 777 + 10-trial plasticity-ON life smoke)
    mps_available = bool(torch.backends.mps.is_available())
    mps_gain = float("nan")
    mps_f_theta_unch = False
    mps_states_finite = False
    mps_smoke_nonfinite_ok = False
    mps_smoke_edge_rows_delta = 0
    if mps_available:
        cpu_cont_rule_before = copy.deepcopy(eng_c.rule.state_dict())
        cpu_nl_rule_before = copy.deepcopy(eng_nl.rule.state_dict())
        m_cont = load_engine_from_snapshot_on_device(cfg_dict, eng_c.state_dict(), rung, "mps")
        m_nl = load_engine_from_snapshot_on_device(cfg_dict, eng_nl.state_dict(), rung, "mps")
        m_cont.plasticity_enabled = False
        m_nl.plasticity_enabled = False
        m_cont.rule.set_frozen(True)
        m_nl.rule.set_frozen(True)

        m_f_theta_before_ok = rule_sd_tensors_equal(m_cont.rule.state_dict(), f_theta_sd0) and rule_sd_tensors_equal(m_nl.rule.state_dict(), f_theta_sd0)
        dc_mps = float(probe_ladder_frozen_clone(m_cont, n_probe, stream_seed=777)["q_ro"]["diff_hz"])
        dn_mps = float(probe_ladder_frozen_clone(m_nl, n_probe, stream_seed=777)["q_ro"]["diff_hz"])
        mps_gain = float(dc_mps - dn_mps)

        cpu_life_start = prepare_life_engine_for_mode(cfg_dict, rung, life_init_sd, rule_meta, "contingent")
        m_smoke = load_engine_from_snapshot_on_device(cfg_dict, cpu_life_start.state_dict(), rung, "mps")
        m_smoke.plasticity_enabled = True
        m_smoke.modulator_gain = 1.0
        m_smoke.rule.set_frozen(True)
        m_smoke.plasticity_enabled = True
        rows_before = int(m_smoke.state.counters.get("edge_rows_touched", 0))
        run_life_ticks(m_smoke, 10 * period)
        rows_after = int(m_smoke.state.counters.get("edge_rows_touched", 0))
        mps_smoke_edge_rows_delta = int(rows_after - rows_before)
        mps_smoke_nonfinite_ok = bool(_all_finite_state(m_smoke) and m_smoke.check_nonfinite())

        m_f_theta_after_ok = rule_sd_tensors_equal(m_cont.rule.state_dict(), f_theta_sd0) and rule_sd_tensors_equal(m_smoke.rule.state_dict(), f_theta_sd0)
        mps_f_theta_unch = bool(
            m_f_theta_before_ok and m_f_theta_after_ok
            and rule_sd_tensors_equal(eng_c.rule.state_dict(), cpu_cont_rule_before)
            and rule_sd_tensors_equal(eng_nl.rule.state_dict(), cpu_nl_rule_before)
            and cpu_ft_unch_all
        )
        mps_states_finite = bool(_all_finite_state(m_cont) and _all_finite_state(m_nl) and mps_smoke_nonfinite_ok)

    return {
        "label": seed_label, "ckpt_path": ck_path, "seed": int(ck.get("seed", -1)),
        "ckpt_resume_ok": bool(ckpt_resume_ok), "resume_bitwise_ok": bool(resume_bitwise_ok),
        "probe_q_ro_bitwise_after_resume": bool(probe_q_ro_bitwise),
        "cpu_f_theta_unchanged_life_ok": bool(cpu_ft_unch_all),
        "frozen_clone_canonical_ok": bool(frozen_clone_canonical_ok),
        "canonical_checks": canon_checks,
        "stream_gains_hz": [float(g) for g in stream_gains], "stream_cont_diffs_hz": [float(x) for x in stream_cont_diffs],
        "stream_mean_gain_5": mean_gain_5, "n_pos_streams": n_pos_streams,
        "gain_cpu_777": gain_cpu_777,
        "mps_available": bool(mps_available), "gain_mps_777": mps_gain if mps_available else None,
        "mps_f_theta_unchanged": bool(mps_f_theta_unch) if mps_available else False,
        "mps_states_finite": bool(mps_states_finite) if mps_available else False,
        "mps_smoke_nonfinite_ok": bool(mps_smoke_nonfinite_ok) if mps_available else False,
        "mps_smoke_edge_rows_delta": int(mps_smoke_edge_rows_delta),
        "wall_sec": float(time.perf_counter() - t0),
    }


def eg5_pass_from_per_seed(per_seed: list[dict[str, Any]], expected_n_seeds: int = 8) -> tuple[bool, dict[str, bool], dict[str, Any]]:
    n = int(expected_n_seeds)
    mps_vals = [float(r["gain_mps_777"]) for r in per_seed if r.get("gain_mps_777") is not None]
    cpu_vals = [float(r["gain_cpu_777"]) for r in per_seed]
    n_mps_gain_pos = sum(1 for v in mps_vals if v > 0.0)
    mean_mps_gain = float(np.mean(mps_vals)) if mps_vals else 0.0
    mean_cpu_gain = float(np.mean(cpu_vals)) if cpu_vals else 0.0
    mean_abs_mps_cpu_diff = float(np.mean([abs(float(r["gain_mps_777"]) - float(r["gain_cpu_777"])) for r in per_seed if r.get("gain_mps_777") is not None])) if mps_vals else float("inf")
    bound_mps_cpu = max(5.0, 0.35 * mean_cpu_gain)

    checks = {
        "n_seeds_equals_expected": int(len(per_seed)) == int(expected_n_seeds),
        "ckpt_resume_bitwise_all_seeds": bool(all(r["ckpt_resume_ok"] for r in per_seed) and len(per_seed) == n),
        "frozen_clone_canonical_all_seeds": bool(all(r["frozen_clone_canonical_ok"] for r in per_seed) and len(per_seed) == n),
        "cpu_f_theta_unchanged_life_all_seeds": bool(all(r["cpu_f_theta_unchanged_life_ok"] for r in per_seed)),
        "streams_mean_gain_pos_all_seeds": bool(sum(1 for r in per_seed if r["stream_mean_gain_5"] > 0.0) == n),
        "streams_ge3_pos_seeds_frac_ge_7_8": bool((sum(1 for r in per_seed if r["n_pos_streams"] >= 3) / max(1, n)) >= 7.0 / 8.0 - 1e-12),
        "mps_available": bool(all(r["mps_available"] for r in per_seed)),
        "mps_cont_q_ro_gain_pos_seeds_frac_ge_7_8": bool((n_mps_gain_pos / max(1, n)) >= 7.0 / 8.0 - 1e-12),
        "mps_mean_gain_positive": bool(mean_mps_gain > 0.0),
        "mps_vs_cpu_mean_abs_diff_within_bound": bool(mean_abs_mps_cpu_diff <= bound_mps_cpu),
        "mps_f_theta_bitwise_unchanged_all_seeds": bool(all(r["mps_f_theta_unchanged"] for r in per_seed)),
        "mps_states_finite_and_smoke_ok_all_seeds": bool(all(r["mps_states_finite"] and r["mps_smoke_nonfinite_ok"] for r in per_seed)),
        "mps_smoke_edge_updates_executed_all_seeds": bool(all(r["mps_smoke_edge_rows_delta"] > 0 for r in per_seed)),
    }
    metrics = {
        "n_ckpt_resume_ok": int(sum(1 for r in per_seed if r["ckpt_resume_ok"])),
        "n_frozen_clone_canonical_ok": int(sum(1 for r in per_seed if r["frozen_clone_canonical_ok"])),
        "n_streams_mean_gain_pos_seeds": int(sum(1 for r in per_seed if r["stream_mean_gain_5"] > 0.0)),
        "n_streams_ge3_pos_seeds": int(sum(1 for r in per_seed if r["n_pos_streams"] >= 3)),
        "n_mps_gain_pos_seeds": int(n_mps_gain_pos),
        "mean_mps_gain_hz": mean_mps_gain, "mean_cpu_gain_hz": mean_cpu_gain,
        "mean_abs_mps_minus_cpu_gain_hz": mean_abs_mps_cpu_diff,
        "mps_cpu_bound_hz": bound_mps_cpu,
        "mean_stream_gain_over_seeds_hz": float(np.mean([float(r["stream_mean_gain_5"]) for r in per_seed])) if per_seed else 0.0,
    }
    return all(checks.values()), checks, metrics
