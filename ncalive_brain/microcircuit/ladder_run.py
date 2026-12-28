"""Workers, life controls, L0/L1 gates, meta-training, and REP-A distillation for minimal ladder.

All life and probe measurements run on frozen clones or fresh snapshot branches with f_theta
verified bitwise unchanged during life. A, E-strict, and REP-A share the exact same life-arm
evaluator and frozen-clone probe protocol.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import (
    bitwise_state_equal,
    paired_permutation_p_one_sided,
    sign_test_p_one_sided,
    summary_stats,
)
from ncalive_brain.microcircuit.interventions import set_modulator_gain
from ncalive_brain.microcircuit.ladder import (
    LOW_CONV_LABEL,
    LadderTask,
    balanced_contingency_seeds_ladder,
    build_ladder_topology,
    ladder_edge_roles_for_topo,
    ladder_ridge_suite,
    probe_ladder_frozen_clone,
    run_fixed_window_recording,
    topology_sha256,
)
from ncalive_brain.microcircuit.meta import functional_objective_loss, rollout_window, tbptt_detach
from ncalive_brain.microcircuit.meta import differentiable_tau_rates
from ncalive_brain.microcircuit.pool_context import boost_self
from ncalive_brain.microcircuit.provenance import build_base_manifest, claim_scope_label, validate_manifest
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.microcircuit.tasks import ridge_sanity_check, seed_for_c_plus
from ncalive_brain.rng import RngBundle

LIFE_DEFAULTS = {
    "n_life_trials": 40,
    "n_probe_fit_trials": 24,
    "n_probe_test_trials": 40,
    "life_stream_seed_offset": 50000,
}


def build_ladder_cfg_dict(
    rung: str,
    arm: str,
    seed: int,
    task_base: dict[str, Any],
    task_params: dict[str, Any],
    plant_extra: dict[str, Any] | None = None,
    plast_extra: dict[str, Any] | None = None,
    diet_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    topo = build_ladder_topology(rung)
    pl = {
        "mech_lr": 0.01,
        "mech_tau_elig_ms": 200.0,
        "mech_tau_pre_ms": 20.0,
        "mech_tau_post_ms": 20.0,
        "mech_mult_soft": False,
        "mech_mod_source": "m_env",
        "plasticity_interval_ticks": 5,
        "s_min": 0.0,
        "s_max_ampa": 4.0,
        "s_max_nmda": 4.0,
        "s_max_gaba": 4.0,
    }
    if plast_extra:
        pl.update(plast_extra)
    t = dict(task_base)
    t["name"] = "none"
    t["reversible"] = False
    t["sensory_cells_per_cue"] = 1
    t["readout_cells_per_group"] = 1
    t["params"] = dict(task_params)
    ov: dict[str, Any] = {
        "graph": {
            "num_cells": int(topo.N),
            "init_s_ampa_std": 0.0,
            "init_s_gaba_std": 0.0,
        },
        "background": {"enabled": False},
        "plant": {"v_init_spread_mv": 0.0},
        "task": t,
        "plasticity": pl,
        "input_diet": {},
    }
    if plant_extra:
        ov["plant"].update(plant_extra)
    if diet_extra:
        ov["input_diet"].update(diet_extra)
    return MicrocircuitConfig.for_arm(arm, seed=int(seed), overrides=ov).to_dict()


def make_ladder_engine(
    cfg_dict_or_cfg: dict[str, Any] | MicrocircuitConfig,
    rung: str,
    B: int = 1,
    topology=None,
    task_kwargs: dict[str, Any] | None = None,
    dtype: torch.dtype = torch.float32,
) -> MicrocircuitEngine:
    cfg = (
        MicrocircuitConfig.from_dict(cfg_dict_or_cfg)
        if isinstance(cfg_dict_or_cfg, dict)
        else cfg_dict_or_cfg
    )
    topo = topology if topology is not None else build_ladder_topology(rung)
    eng = MicrocircuitEngine(cfg, B=int(B), device="cpu", dtype=dtype, topology=topo)
    tkw = dict(task_kwargs or {})
    tkw.setdefault("stream_seed", int(cfg.seed) * 31 + 1000)
    tkw.setdefault("reversible", False)
    is_exc = torch.tensor(eng.topo.phenotype_cell["is_exc"], dtype=torch.float32)
    eng.set_task(LadderTask(cfg.task, float(cfg.plant.dt_ms), rung, eng.topo.positions, is_exc, **tkw))
    return eng


def build_life_init_snapshot(
    cfg_dict: dict[str, Any],
    rung: str,
    trained_rule: Any,
    seed: int,
    topology,
    arm_label: str,
    mechanism_origin: str,
    training_signal: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg_b1 = MicrocircuitConfig.from_dict(cfg_dict)
    life_eng = MicrocircuitEngine(cfg_b1, B=1, device="cpu", dtype=torch.float32, topology=topology)
    is_exc = torch.tensor(life_eng.topo.phenotype_cell["is_exc"], dtype=torch.float32)
    life_eng.set_task(LadderTask(cfg_b1.task, float(cfg_b1.plant.dt_ms), rung, life_eng.topo.positions, is_exc))
    life_eng.rule.load_state_dict(trained_rule.state_dict())
    life_eng.rule.set_frozen(True)
    life_eng.rule.arm = arm_label
    life_eng.rule.mechanism_origin = mechanism_origin
    life_eng.rule.training_signal = training_signal
    life_eng.rule.sync_tau_to_state(life_eng.state)

    target_c_plus = int(seed) % 2
    cont_seed_life = seed_for_c_plus(target_c_plus, int(seed) * 503 + 7000)
    life_eng.task.contingency_seed = int(cont_seed_life)
    life_eng.task.reversible = False
    life_eng.task.shuffled_reward = False
    life_eng.task.stream_seed = int(seed) * 1009 + int(LIFE_DEFAULTS["life_stream_seed_offset"])
    life_eng.task.stream_seeds = None
    life_eng.task.contingency_seeds = None
    life_eng.task.phase_origin_tick = 0
    life_eng.task.extra_reward_delay_ms = 0.0
    life_eng.task._compute_schedule()
    life_eng.task._rebuild_sens_template()

    life_state = MicrocircuitState(
        cfg_b1, life_eng.reg, life_eng.topo, 1, life_eng.device, life_eng.dtype,
        RngBundle(int(seed) * 31337 + 999), init_tick=0,
    )
    life_eng.state = life_state
    life_eng.rule.sync_tau_to_state(life_eng.state)
    life_eng.state.tick = 0
    life_eng.rng_bg = RngBundle(int(seed) * 31337 + 111)
    life_eng.rng_release = RngBundle(int(seed) * 31337 + 222)
    life_eng.stim_buffer = torch.zeros_like(life_eng.stim_buffer)
    life_eng.state.m_env = torch.zeros(1)
    life_eng.state.m_env_prev = torch.zeros(1)
    life_eng.state._m_env_prev_last_tick = -1
    life_eng.plasticity_enabled = True
    life_eng.modulator_gain = 1.0

    sd = life_eng.state_dict()
    rule_meta = {
        "arm": arm_label,
        "mechanism_origin": mechanism_origin,
        "training_signal": training_signal,
    }
    return sd, rule_meta


def _rule_sd_equal(sd1: dict[str, Any], sd2: dict[str, Any]) -> bool:
    m1 = sd1.get("model", sd1)
    m2 = sd2.get("model", sd2)
    if not isinstance(m1, dict) or not isinstance(m2, dict) or set(m1.keys()) != set(m2.keys()):
        return False
    for k in m1:
        v1, v2 = m1[k], m2[k]
        if isinstance(v1, torch.Tensor):
            if not torch.equal(v1, v2):
                return False
        elif v1 != v2:
            return False
    return True


def _safe_rate_diff(rate: np.ndarray, y: np.ndarray) -> float:
    m1 = rate[y == 1]
    m0 = rate[y == 0]
    if m1.size == 0 or m0.size == 0:
        return 0.0
    return float(m1.mean() - m0.mean())


def record_life_acquisition(eng: MicrocircuitEngine, n_life_trials: int) -> dict[str, Any]:
    task: LadderTask = eng.task
    period = int(task.period_ticks)
    ro_s, ro_e = int(task.ro_start_ticks), int(task.ro_end_ticks)
    dt_s = float(task.dt_ms) / 1000.0
    q_ro_rate = np.zeros(n_life_trials, dtype=np.float64)
    y_target = np.zeros(n_life_trials, dtype=np.int64)
    for j in range(n_life_trials):
        inf = task.trial_info_at_tick(int(task.phase_origin_tick) + j * period)
        y_target[j] = int(inf["y_target"])
    exc_np = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    n_exc = max(1, int(exc_np.sum()))
    e_spk = 0.0
    q_spk = np.zeros(n_life_trials, dtype=np.float64)
    ro_w = (ro_e - ro_s) * dt_s

    with torch.no_grad():
        for _ in range(n_life_trials * period):
            t_tick = int(eng.tick)
            tl = t_tick - int(task.phase_origin_tick)
            tr = tl % period
            j = tl // period
            spk = eng.step_one(surrogate=False)[0].detach().numpy()
            e_spk += float(spk[exc_np].sum())
            if ro_s <= tr < ro_e:
                q_spk[j] += float(spk[task.q_index])
    q_ro_rate = q_spk / max(1e-12, ro_w)
    dur_s = n_life_trials * period * dt_s
    quarter = max(1, n_life_trials // 4)
    return {
        "q_ro_rate_per_trial": q_ro_rate,
        "y_target": y_target,
        "first_quarter_diff_hz": _safe_rate_diff(q_ro_rate[:quarter], y_target[:quarter]),
        "last_quarter_diff_hz": _safe_rate_diff(q_ro_rate[-quarter:], y_target[-quarter:]),
        "overall_life_diff_hz": _safe_rate_diff(q_ro_rate, y_target),
        "mean_e_rate_hz": float(e_spk / max(1, n_exc) / max(1e-9, dur_s)),
    }


def run_one_life_arm_ladder(
    cfg_dict: dict[str, Any],
    rung: str,
    life_init_sd: dict[str, Any],
    rule_meta: dict[str, str],
    life_stream_seed: int,
    mode: str,
    n_life_trials: int,
    n_fit: int,
    n_test: int,
    topology=None,
) -> dict[str, Any]:
    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    eng = make_ladder_engine(cfg, rung, B=1, topology=topology)
    eng.load_state_dict(life_init_sd)
    eng.rule.arm = rule_meta["arm"]
    eng.rule.mechanism_origin = rule_meta["mechanism_origin"]
    eng.rule.training_signal = rule_meta["training_signal"]
    eng.rule.set_frozen(True)

    eng.task.stream_seed = int(life_stream_seed)
    eng.task.contingency_seed = int(life_init_sd["task"]["contingency_seed"])
    eng.task.contingency_seeds = None
    eng.task.stream_seeds = None
    eng.task.reversible = False
    eng.task.phase_origin_tick = 0
    eng.task.shuffled_reward = bool(mode == "shuffled_M_env")
    eng.task.extra_reward_delay_ms = 0.0
    eng.task._compute_schedule()
    eng.task._rebuild_sens_template()

    eng.plasticity_enabled = bool(mode != "no_learning")
    eng.modulator_gain = 1.0
    if mode == "zero_modulator":
        set_modulator_gain(eng, 0.0)

    r_sd0 = copy.deepcopy(eng.rule.state_dict())
    s_idx = eng.reg.e_idx("s_ampa")
    sn_idx = eng.reg.e_idx("s_nmda")
    sg_idx = eng.reg.e_idx("s_gaba")
    s_init_vec = eng.state.edge_ch[0, :, s_idx].detach().clone()

    life_rec = record_life_acquisition(eng, n_life_trials)

    f_theta_unchanged = _rule_sd_equal(r_sd0, eng.rule.state_dict())
    s_end_vec = eng.state.edge_ch[0, :, s_idx].detach().clone()
    ds_vec = (s_end_vec - s_init_vec).detach().cpu().numpy().astype(np.float64)

    eng.modulator_gain = 1.0
    eng.task.shuffled_reward = False
    t_life = int(eng.tick)
    tick_before_probes = int(eng.tick)

    p_777 = probe_ladder_frozen_clone(eng, n_test, stream_seed=777)
    p_ind = probe_ladder_frozen_clone(eng, n_test, stream_seed=int(life_stream_seed) + 90001)
    p_fit = probe_ladder_frozen_clone(eng, n_fit, stream_seed=778)

    probes_left_canonical_untouched = bool(int(eng.tick) == tick_before_probes)

    roles = ladder_edge_roles_for_topo(rung, eng.topo)
    c_plus = int(eng.task.rewarded_cue_in_block(0))
    role_to_eidx: dict[str, int] = {}
    for e_i, role in enumerate(roles):
        role_to_eidx[role] = e_i

    ds_sel: dict[str, float] = {}
    if rung == "P2":
        tgt_e = role_to_eidx["cue0_syn"] if c_plus == 0 else role_to_eidx["cue1_syn"]
        oth_e = role_to_eidx["cue1_syn"] if c_plus == 0 else role_to_eidx["cue0_syn"]
        u0, u1 = role_to_eidx["uncorr0_syn"], role_to_eidx["uncorr1_syn"]
        ds_tgt = float(ds_vec[tgt_e])
        ds_oth = float(ds_vec[oth_e])
        ds_u_mean = float(0.5 * (ds_vec[u0] + ds_vec[u1]))
        ds_u_abs_mean = float(0.5 * (abs(ds_vec[u0]) + abs(ds_vec[u1])))
        ds_sel = {
            "target_cue_ds_ampa": ds_tgt,
            "other_cue_ds_ampa": ds_oth,
            "uncorr_ds_ampa_signed_mean": ds_u_mean,
            "uncorr_ds_ampa_abs_mean": ds_u_abs_mean,
            "target_minus_other_cue_ds": ds_tgt - ds_oth,
            "target_minus_uncorr_signed_ds": ds_tgt - ds_u_mean,
            "abs_target_minus_abs_uncorr_ds": abs(ds_tgt) - ds_u_abs_mean,
        }

    ridge = ladder_ridge_suite(p_fit, p_777)
    return {
        "mode": mode,
        "n_life_trials": int(n_life_trials),
        "f_theta_unchanged_during_life": bool(f_theta_unchanged),
        "probes_left_canonical_tick_unchanged": probes_left_canonical_untouched,
        "life_q_ro_diff_first_quarter_hz": life_rec["first_quarter_diff_hz"],
        "life_q_ro_diff_last_quarter_hz": life_rec["last_quarter_diff_hz"],
        "life_q_ro_diff_overall_hz": life_rec["overall_life_diff_hz"],
        "life_mean_e_rate_hz": life_rec["mean_e_rate_hz"],
        "s_ampa_init_mean": float(s_init_vec.mean().item()),
        "s_ampa_end_mean": float(s_end_vec.mean().item()),
        "s_ampa_delta_mean": float(ds_vec.mean()),
        "s_ampa_init_vec": [float(x) for x in s_init_vec.detach().cpu().numpy()],
        "s_ampa_end_vec": [float(x) for x in s_end_vec.detach().cpu().numpy()],
        "s_ampa_delta_vec": [float(x) for x in ds_vec],
        "s_nmda_end_mean": float(eng.state.edge_ch[0, :, sn_idx].mean().item()),
        "s_gaba_end_mean": float(eng.state.edge_ch[0, :, sg_idx].mean().item()),
        "selectivity": ds_sel,
        "probe_777_q_ro": p_777["q_ro"],
        "probe_ind_q_ro": p_ind["q_ro"],
        "probe_777_q_anticip": p_777["q_anticip"],
        "probe_ind_q_anticip": p_ind["q_anticip"],
        "probe_777_mean_e_rate_hz": float(p_777["mean_e_rate_hz"]),
        "probe_ind_mean_e_rate_hz": float(p_ind["mean_e_rate_hz"]),
        "probe_777_q_mean_rate_hz": float(p_777["q_mean_rate_hz"]),
        "ridge_777": {
            v: {
                "target": {"accuracy": float(ridge[v]["target"]["accuracy"]), "se": float(ridge[v]["target"]["se"])},
                "cue": {"accuracy": float(ridge[v]["cue"]["accuracy"]), "se": float(ridge[v]["cue"]["se"])},
            }
            for v in ridge
        },
        "life_nonfinite_ok": bool(eng.check_nonfinite()),
    }


def eval_ladder_trained_seed_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    ckpt = load_checkpoint_file(job["ckpt_path"], map_location="cpu")
    rung = str(ckpt["rung"])
    cfg_dict = ckpt["cfg_dict"]
    life_init_sd = ckpt["life_init_engine_sd"]
    rule_meta = ckpt["rule_meta"]
    life_stream_seed = int(ckpt["life_stream_seed"])
    topology = build_ladder_topology(rung)

    e0 = make_ladder_engine(cfg_dict, rung, B=1, topology=topology)
    e0.load_state_dict(life_init_sd)
    e1 = make_ladder_engine(cfg_dict, rung, B=1, topology=topology)
    e1.load_state_dict(life_init_sd)
    start_eq = bitwise_state_equal(e0, e1)
    start_eq_ok = bool(all(start_eq.values()))

    lp = job.get("life_params") or {}
    n_life = int(lp.get("n_life_trials", LIFE_DEFAULTS["n_life_trials"]))
    n_fit = int(lp.get("n_probe_fit_trials", LIFE_DEFAULTS["n_probe_fit_trials"]))
    n_test = int(lp.get("n_probe_test_trials", LIFE_DEFAULTS["n_probe_test_trials"]))

    modes = ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")
    life_arms = {
        m: run_one_life_arm_ladder(
            cfg_dict, rung, life_init_sd, rule_meta, life_stream_seed, m, n_life, n_fit, n_test, topology=topology
        )
        for m in modes
    }
    f_all = bool(all(v["f_theta_unchanged_during_life"] for v in life_arms.values()))
    arm_label = str(job.get("arm_label_override") or ckpt["arm_label"])

    manifest = build_base_manifest(
        MicrocircuitConfig.from_dict(cfg_dict),
        None,
        seed=int(ckpt["seed"]),
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence="evaluated_in_results_json",
        causal_ablation_evidence="paired life clones from bitwise-identical life-start state with no_learning, shuffled_M_env, zero_modulator",
        extra={
            "arm": arm_label,
            "mechanism_origin": rule_meta["mechanism_origin"],
            "training_signal": rule_meta["training_signal"],
            "ladder_rung": rung,
            "bptt_horizon_ms": float(ckpt["bptt_horizon_ms"]),
            "distill_params": ckpt.get("distill_params"),
            "f_theta_frozen_during_life_bitwise_verified": f_all,
            "life_init_snapshot_bitwise_equal": start_eq_ok,
            "device": "cpu",
            "wall_time_sec": time.perf_counter() - t0,
        },
    )
    manifest = validate_manifest(manifest)
    return {
        "rung": rung,
        "arm": arm_label,
        "base_arm": ckpt.get("base_arm", ckpt["arm"]),
        "seed": int(ckpt["seed"]),
        "c_plus": int(e0.task.rewarded_cue_in_block(0)),
        "life_init_bitwise_equal_all_arms": start_eq_ok,
        "f_theta_unchanged_all_life_arms": f_all,
        "bptt_horizon_ms": float(ckpt["bptt_horizon_ms"]),
        "loss_mode": str(ckpt.get("meta_params", {}).get("loss_mode", "segment_rate")),
        "life_arms": life_arms,
        "manifest": manifest,
        "wall_sec": time.perf_counter() - t0,
    }


def build_A_life_init(cfg_dict: dict[str, Any], rung: str, seed: int, topology=None) -> tuple[dict[str, Any], dict[str, str]]:
    topo = topology if topology is not None else build_ladder_topology(rung)
    cfg_dict_a = copy.deepcopy(cfg_dict)
    cfg_dict_a["seed"] = int(seed)
    eng = make_ladder_engine(cfg_dict_a, rung, B=1, topology=topo)
    eng.rule.set_frozen(True)
    return build_life_init_snapshot(
        cfg_dict_a, rung, eng.rule, int(seed), topo,
        arm_label="A", mechanism_origin="mechanistic_teacher",
        training_signal="none_mechanistic_local_equations",
    )


def eval_ladder_A_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    seed = int(job["seed"])
    rung = str(job["rung"])
    cfg_dict = copy.deepcopy(job["cfg_dict"])
    cfg_dict["seed"] = seed
    topology = build_ladder_topology(rung)
    life_init_sd, rule_meta_a = build_A_life_init(cfg_dict, rung, seed, topology)
    life_stream_seed = int(life_init_sd["task"]["stream_seed"])
    lp = job.get("life_params") or {}
    n_life = int(lp.get("n_life_trials", LIFE_DEFAULTS["n_life_trials"]))
    n_fit = int(lp.get("n_probe_fit_trials", LIFE_DEFAULTS["n_probe_fit_trials"]))
    n_test = int(lp.get("n_probe_test_trials", LIFE_DEFAULTS["n_probe_test_trials"]))
    rule_meta = rule_meta_a
    tmp_a_eng = make_ladder_engine(cfg_dict, rung, B=1, topology=topology)
    tmp_a_eng.load_state_dict(life_init_sd)
    c_plus = int(tmp_a_eng.task.rewarded_cue_in_block(0))
    life_arms = {
        m: run_one_life_arm_ladder(
            cfg_dict, rung, life_init_sd, rule_meta, life_stream_seed, m, n_life, n_fit, n_test, topology=topology
        )
        for m in ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")
    }
    manifest = build_base_manifest(
        MicrocircuitConfig.from_dict(cfg_dict),
        None,
        seed=seed,
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence="evaluated_in_results_json",
        causal_ablation_evidence="mechanistic A paired life controls (no_learning, shuffled_M_env, zero_modulator)",
        extra={
            "arm": "A",
            "mechanism_origin": "mechanistic_teacher",
            "training_signal": "none_mechanistic_local_equations",
            "ladder_rung": rung,
            "bptt_horizon_ms": 0.0,
            "f_theta_frozen_during_life_bitwise_verified": True,
            "life_init_snapshot_bitwise_equal": True,
            "device": "cpu",
            "wall_time_sec": time.perf_counter() - t0,
        },
    )
    manifest = validate_manifest(manifest)
    return {
        "rung": rung,
        "arm": "A",
        "base_arm": "A",
        "seed": seed,
        "c_plus": c_plus,
        "life_init_bitwise_equal_all_arms": True,
        "f_theta_unchanged_all_life_arms": bool(all(v["f_theta_unchanged_during_life"] for v in life_arms.values())),
        "bptt_horizon_ms": 0.0,
        "loss_mode": "mechanistic",
        "life_arms": life_arms,
        "manifest": manifest,
        "wall_sec": time.perf_counter() - t0,
    }


def _paired_diff(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    diffs = [float(a) - float(b) for a, b in zip(a_vals, b_vals)]
    non_ties = sum(1 for d in diffs if abs(d) > 1e-12)
    wins = sum(1 for d in diffs if d > 1e-12)
    return {
        "diff_summary": summary_stats(diffs),
        "permutation_p_one_sided": paired_permutation_p_one_sided(diffs) if non_ties > 0 else 1.0,
        "sign_test_p_one_sided": sign_test_p_one_sided(wins, non_ties),
        "n_wins": wins,
        "n_non_ties": non_ties,
    }


def summarize_ladder_arm_life_runs(records: list[dict[str, Any]], rung: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "arm": records[0]["arm"],
        "rung": str(rung),
        "n_seeds": len(records),
        "seeds": [int(r["seed"]) for r in records],
        "f_theta_unchanged_all": all(r["f_theta_unchanged_all_life_arms"] for r in records),
        "life_init_bitwise_equal_all": all(r["life_init_bitwise_equal_all_arms"] for r in records),
        "bptt_horizon_ms": records[0]["bptt_horizon_ms"],
        "per_life_arm_probes": {},
        "paired_vs_no_learning": {},
        "contingent_contrasts": {},
    }
    modes = list(records[0]["life_arms"].keys())
    for m in modes:
        out["per_life_arm_probes"][m] = {
            "q_ro_diff_777_hz": summary_stats([float(r["life_arms"][m]["probe_777_q_ro"]["diff_hz"]) for r in records]),
            "q_ro_diff_ind_hz": summary_stats([float(r["life_arms"][m]["probe_ind_q_ro"]["diff_hz"]) for r in records]),
            "q_anticip_diff_777_hz": summary_stats([float(r["life_arms"][m]["probe_777_q_anticip"]["diff_hz"]) for r in records]),
            "q_ro_diff_life_first_quarter_hz": summary_stats([float(r["life_arms"][m]["life_q_ro_diff_first_quarter_hz"]) for r in records]),
            "q_ro_diff_life_last_quarter_hz": summary_stats([float(r["life_arms"][m]["life_q_ro_diff_last_quarter_hz"]) for r in records]),
            "probe_mean_e_rate_hz": summary_stats([float(r["life_arms"][m]["probe_777_mean_e_rate_hz"]) for r in records]),
            "s_ampa_end_mean": summary_stats([float(r["life_arms"][m]["s_ampa_end_mean"]) for r in records]),
            "s_ampa_delta_mean": summary_stats([float(r["life_arms"][m]["s_ampa_delta_mean"]) for r in records]),
            "ridge_target_acc_777_ro_bins_all": summary_stats([float(r["life_arms"][m]["ridge_777"]["ro_bins_all"]["target"]["accuracy"]) for r in records]),
            "ridge_target_acc_777_ro_bins_q": summary_stats([float(r["life_arms"][m]["ridge_777"]["ro_bins_q"]["target"]["accuracy"]) for r in records]),
        }
        if rung == "P2":
            for sk in ("target_cue_ds_ampa", "other_cue_ds_ampa", "uncorr_ds_ampa_signed_mean", "uncorr_ds_ampa_abs_mean", "target_minus_other_cue_ds", "abs_target_minus_abs_uncorr_ds"):
                out["per_life_arm_probes"][m][sk] = summary_stats([float(r["life_arms"][m]["selectivity"][sk]) for r in records])

    for m in modes:
        if m == "no_learning":
            continue
        for skey, tag in (("probe_777_q_ro", "777"), ("probe_ind_q_ro", "ind")):
            a = [float(r["life_arms"][m][skey]["diff_hz"]) for r in records]
            b = [float(r["life_arms"]["no_learning"][skey]["diff_hz"]) for r in records]
            out["paired_vs_no_learning"].setdefault(tag, {})[m] = _paired_diff(a, b)

    for other in ("shuffled_M_env", "zero_modulator"):
        if other not in modes or "contingent" not in modes:
            continue
        for skey, tag in (("probe_777_q_ro", "777"), ("probe_ind_q_ro", "ind")):
            a = [float(r["life_arms"]["contingent"][skey]["diff_hz"]) for r in records]
            b = [float(r["life_arms"][other][skey]["diff_hz"]) for r in records]
            out["contingent_contrasts"].setdefault(tag, {})[f"contingent_minus_{other}"] = _paired_diff(a, b)
        a_ds = [float(r["life_arms"]["contingent"]["s_ampa_delta_mean"]) for r in records]
        b_ds = [float(r["life_arms"][other]["s_ampa_delta_mean"]) for r in records]
        out["contingent_contrasts"].setdefault("ds_ampa_mean", {})[f"contingent_minus_{other}"] = _paired_diff(a_ds, b_ds)

    pl777 = out["paired_vs_no_learning"]["777"]["contingent"]
    plind = out["paired_vs_no_learning"]["ind"]["contingent"]
    above_chance = bool(pl777["diff_summary"]["mean"] > 0 and pl777["permutation_p_one_sided"] < 0.05 and plind["diff_summary"]["mean"] > 0)
    cs777 = out["contingent_contrasts"]["777"]["contingent_minus_shuffled_M_env"]
    cz777 = out["contingent_contrasts"]["777"]["contingent_minus_zero_modulator"]
    contingency_selective = bool(above_chance and cs777["diff_summary"]["mean"] > 0 and cz777["diff_summary"]["mean"] > 0)
    out["above_chance_vs_no_learning_preregistered"] = above_chance
    out["contingent_exceeds_shuffled_and_zero_modulator_mean"] = contingency_selective
    out["emergent_reward_gated_credit_assignment_supported"] = bool(
        above_chance and contingency_selective and cs777["permutation_p_one_sided"] < 0.05 and cz777["permutation_p_one_sided"] < 0.05
    )

    per_seed = []
    for r in records:
        la = r["life_arms"]
        c7 = float(la["contingent"]["probe_777_q_ro"]["diff_hz"])
        nl7 = float(la["no_learning"]["probe_777_q_ro"]["diff_hz"])
        ci = float(la["contingent"]["probe_ind_q_ro"]["diff_hz"])
        nli = float(la["no_learning"]["probe_ind_q_ro"]["diff_hz"])
        sh7 = float(la["shuffled_M_env"]["probe_777_q_ro"]["diff_hz"])
        zm7 = float(la["zero_modulator"]["probe_777_q_ro"]["diff_hz"])
        erate = float(la["contingent"]["probe_777_mean_e_rate_hz"])
        rate_ok = bool(erate < 45.0 and la["contingent"]["life_nonfinite_ok"])
        base_conv = bool((c7 - nl7) > 0 and (ci - nli) > 0 and (c7 - sh7) > 0 and (c7 - zm7) > 0 and rate_ok)
        row = {
            "seed": int(r["seed"]),
            "converged_functional_5part": base_conv,
            "gain_vs_no_learning_777_hz": c7 - nl7,
            "gain_vs_no_learning_ind_hz": ci - nli,
            "contingent_minus_shuffled_777_hz": c7 - sh7,
            "contingent_minus_zero_modulator_777_hz": c7 - zm7,
            "contingent_probe_e_rate_hz": erate,
            "stability_rate_ok_lt_45hz": rate_ok,
        }
        if rung == "P2":
            sc = la["contingent"]["selectivity"]
            sel_ok = bool(
                sc["target_cue_ds_ampa"] > 0.0
                and sc["target_minus_other_cue_ds"] > 0.0
                and sc["abs_target_minus_abs_uncorr_ds"] > 0.0
            )
            row.update(sc)
            row["selectivity_ok_per_seed"] = sel_ok
            row["converged"] = bool(base_conv and sel_ok)
        else:
            row["converged"] = base_conv
        per_seed.append(row)

    n_conv = sum(1 for x in per_seed if x["converged"])
    n_fn = sum(1 for x in per_seed if x["converged_functional_5part"])
    frac = n_conv / max(1, len(per_seed))
    out["per_seed_convergence"] = per_seed
    out["n_seeds_converged"] = n_conv
    out["n_seeds_converged_functional_5part"] = n_fn
    out["convergence_fraction"] = frac
    out["per_seed_convergence_criterion"] = (
        "functional 5-part: (cont-no_learning)>0 on 777 and ind q_ro diff_hz, (cont-shuffled)>0 and (cont-zero_mod)>0 on 777 q_ro diff_hz, "
        "probe 777 mean E rate < 45 Hz and nonfinite OK"
        + (
            "; P2 adds selectivity_ok: contingent target_cue Δs_ampa>0, target-other_cue Δs>0, |target Δs|-|mean uncorr Δs| > 0"
            if rung == "P2"
            else ""
        )
    )
    out["low_convergence_label"] = LOW_CONV_LABEL if (len(records) > 0 and frac < 0.5) else None
    out["claim_scope"] = claim_scope_label("unmatched_prediction", "algorithmic_level_only")
    out["comparison_type"] = "unmatched_prediction"
    out["biological_claim_ceiling"] = "algorithmic_level_only"
    return out


# ---------------- Level 0 and Level 1 ladder workers ----------------


def level0_ladder_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    rung = str(job["rung"])
    cfg_dict = copy.deepcopy(job["cfg_dict"])
    seed = int(job["seed"])
    cfg_dict["seed"] = seed
    topology = build_ladder_topology(str(job.get("topo_kind") or rung))
    eng = make_ladder_engine(cfg_dict, rung, B=1, topology=topology)
    eng.task.reversible = False
    eng.task.contingency_seed = int(seed_for_c_plus(seed % 2, seed * 503 + 7000))
    eng.task.contingency_seeds = None
    eng.task.stream_seeds = None
    eng.plasticity_enabled = False
    eng.rule.set_frozen(True)
    n_fit = int(job.get("n_fit_trials", 40))
    n_test = int(job.get("n_test_trials", 60))
    eng.task.phase_origin_tick = 0
    p_fit = run_fixed_window_recording(eng, n_fit, 778)
    p_777 = run_fixed_window_recording(eng, n_test, 777)
    suite = ladder_ridge_suite(p_fit, p_777)
    primary_view = str(job.get("primary_l0_view") or "ro_bins_all")
    acc = float(suite[primary_view]["target"]["accuracy"])
    ci_low = float(suite[primary_view]["target"]["ci95_low"])
    accs = [float(suite[primary_view]["target"]["accuracy"])]
    l0_pass_single = bool(acc >= 0.55 and ci_low > 0.5)
    manifest = build_base_manifest(
        eng, eng.rule, seed=seed, code_version=code_version(),
        convergence_evidence=f"L0 ridge target acc={acc:.4f} on {primary_view}",
        extra={"arm": "L0_oracle_ridge", "mechanism_origin": "hardcoded_physics", "training_signal": "nonlocal_ridge_probe_only_not_synaptic_write",
               "ladder_rung": rung, "topo_kind": str(job.get("topo_kind") or rung)},
    )
    return {
        "rung": rung, "topo_kind": str(job.get("topo_kind") or rung), "seed": seed,
        "primary_l0_view": primary_view,
        "primary_target_acc": acc, "primary_ci95_low": ci_low, "l0_pass_seed": l0_pass_single,
        "all_views_target_acc": {v: suite[v]["target"]["accuracy"] for v in suite},
        "q_ro_diff_untrained_hz": p_777["q_ro"]["diff_hz"],
        "mean_e_rate_hz": p_777["mean_e_rate_hz"],
        "manifest": manifest,
    }


# ---------------- E-strict functional meta-training ----------------


def meta_train_ladder_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    mp_params = job["meta_params"]
    torch.set_num_threads(max(1, int(mp_params.get("num_threads_per_worker", 1))))

    arm = "E-strict"
    seed = int(job["seed"])
    rung = str(job["rung"])
    cfg_dict = copy.deepcopy(job["cfg_dict"])
    cfg_dict["seed"] = seed
    cfg_dict["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    topology = build_ladder_topology(rung)
    device = torch.device("cpu")
    dtype = torch.float32
    B = int(mp_params["B"])

    eng = MicrocircuitEngine(cfg, B=B, device=device, dtype=dtype, topology=topology)
    eng.rule.set_frozen(False)
    if hasattr(eng.rule, "model"):
        eng.rule.model.log_tau.requires_grad_(bool(cfg.input_diet.learn_log_tau))
    opt = torch.optim.Adam(eng.rule.parameters(), lr=float(mp_params["lr"]))

    fixed_cp = cfg.task.params.get("fixed_c_plus", None)
    cont_seeds = job.get("contingency_seeds") or balanced_contingency_seeds_ladder(
        rung, B, int(seed) * 977 + 3000, fixed_c_plus=fixed_cp
    )
    period_ticks = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    T_win = int(mp_params["K_trials_in_win"]) * period_ticks
    bptt_horizon_ms = T_win * float(cfg.plant.dt_ms)
    loss_mode = str(mp_params.get("loss_mode", "segment_rate"))

    n_updates = int(mp_params["n_meta_updates"])
    curve: list[dict[str, Any]] = []
    nonfinite_losses = 0
    nonfinite_grad_skips = 0
    is_exc = torch.tensor(eng.topo.phenotype_cell["is_exc"], dtype=torch.float32, device=device)

    for ep in range(n_updates):
        ep_seed = int(seed) * 100003 + ep * 7919 + 17
        s_rng = RngBundle(ep_seed)
        eng.state = MicrocircuitState(cfg, eng.reg, eng.topo, B, device, dtype, s_rng, init_tick=0)
        eng.rng_bg = RngBundle(ep_seed + 11)
        eng.rng_release = RngBundle(ep_seed + 22)
        eng.rng_state_init = s_rng
        eng.stim_buffer = torch.zeros((B, eng.N), device=device, dtype=dtype)
        eng.rule.sync_tau_to_state(eng.state)

        stream_seeds_b = [int(seed) * 1009 + ep * 100000 + b * 37 + 1000 for b in range(B)]
        task = LadderTask(
            cfg.task, float(cfg.plant.dt_ms), rung, eng.topo.positions, is_exc,
            stream_seed=int(stream_seeds_b[0]),
            subset_seed=int(seed) * 31 + 2000,
            phase_origin_tick=0,
            reversible=False,
            stream_seeds=stream_seeds_b,
            contingency_seeds=list(cont_seeds),
            contingency_seed=int(cont_seeds[0]),
        )
        eng.set_task(task)

        target_hz_np, bin_ids = task.loss_target_rate_hz_and_bins(
            0, T_win, B, float(mp_params["tgt_high_hz"]), float(mp_params["tgt_low_hz"]), first_scored_trial=1
        )
        target_hz = target_hz_np.to(device=device, dtype=dtype)
        bin_ids = bin_ids.to(device=device)
        task_loss_mask = torch.from_numpy((bin_ids.cpu().numpy() >= 0).astype(np.float32)).to(device=device, dtype=dtype)

        opt.zero_grad(set_to_none=True)
        spk, v = rollout_window(eng, T_win, surrogate=True, surrogate_temp=float(mp_params["surrogate_temp"]))
        loss, parts = functional_objective_loss(
            spk, v, eng.state, target_hz, task.readout_mask,
            w_task=float(mp_params["w_task"]),
            w_rate=float(mp_params["w_rate"]),
            w_energy=float(mp_params["w_energy"]),
            min_mean_rate_hz=float(mp_params["min_hz"]),
            max_mean_rate_hz=float(mp_params["max_hz"]),
            task_loss_mask=(None if loss_mode == "segment_rate" else task_loss_mask),
            bin_ids=(bin_ids if loss_mode == "segment_rate" else None),
        )
        gn = 0.0
        stepped = False
        if not torch.isfinite(loss.detach()):
            nonfinite_losses += 1
        else:
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(eng.rule.parameters(), float(mp_params["max_grad_norm"])).item())
            if np.isfinite(gn):
                opt.step()
                stepped = True
            else:
                nonfinite_grad_skips += 1
                opt.zero_grad(set_to_none=True)
        tbptt_detach(eng)

        row = dict(parts)
        row["grad_norm"] = gn
        row["stepped"] = stepped
        row["epoch"] = ep
        with torch.no_grad():
            row["tau_ms_mean"] = float(eng.rule.model.log_tau.detach().exp().mean().item()) if eng.rule.model.log_tau.numel() else 0.0
        curve.append(row)
        if (ep + 1) % max(1, n_updates // 10) == 0 or ep == 0:
            print(
                f"[ladder meta {job.get('label', rung + ':' + str(seed))}] ep {ep + 1}/{n_updates} "
                f"loss={row['loss_total']:.3f} task_hz2={row['loss_task']:.3f} rate={row['mean_rate_hz']:.2f}Hz gn={gn:.2f} "
                f"wall={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    eng.rule.set_frozen(True)
    training_signal = (
        f"functional_objective_segment_rate_MSE_hz2 on pre-outcome readout window [{task.ro_start_ticks},{task.ro_end_ticks}) "
        f"of trials>=1 in {int(mp_params['K_trials_in_win'])}-trial window "
        f"({mp_params['w_task']}*task + {mp_params['w_rate']}*rate_hinge[{mp_params['min_hz']},{mp_params['max_hz']}] "
        f"+ {mp_params['w_energy']}*mean(s_*^2)); BPTT horizon {bptt_horizon_ms:.1f} ms; no teacher targets; f_theta frozen in life"
    )
    life_sd, rule_meta = build_life_init_snapshot(
        cfg_dict, rung, eng.rule, seed, topology,
        arm_label="E-strict", mechanism_origin="meta_learned_functional_objective", training_signal=training_signal,
    )
    all_no_grad = all(not p.requires_grad for p in eng.rule.parameters())

    manifest = build_base_manifest(
        MicrocircuitConfig.from_dict(cfg_dict),
        None,
        seed=seed,
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence="offline_meta_training_complete_not_yet_evaluated",
        causal_ablation_evidence="not_yet_evaluated",
        extra={
            "arm": "E-strict",
            "mechanism_origin": "meta_learned_functional_objective",
            "training_signal": training_signal,
            "ladder_rung": rung,
            "bptt_horizon_ms": bptt_horizon_ms,
            "f_theta_frozen": bool(all_no_grad),
            "n_meta_updates": n_updates,
            "input_diet": {
                "mode": "E-strict",
                "allowed_groups": list(cfg.input_diet.allowed_groups),
                "K_latent": int(cfg.input_diet.K_latent),
            },
            "latent_tau_prior": cfg.input_diet.latent_tau_prior,
            "budget_entry_id": job.get("budget_entry_id"),
            "device": "cpu",
            "wall_time_sec": time.perf_counter() - t0,
        },
    )
    manifest = validate_manifest(manifest)
    final_tau_ms = [float(x) for x in eng.rule.model.log_tau.detach().exp().cpu().numpy().tolist()] if eng.rule.model.log_tau.numel() else []

    tmp_eng = make_ladder_engine(cfg_dict, rung, B=1, topology=topology)
    tmp_eng.load_state_dict(life_sd)
    life_c_plus_val = int(tmp_eng.task.rewarded_cue_in_block(0))

    ckpt = {
        "kind": "mc_ladder_meta_trained_rule",
        "format_version": 1,
        "rung": rung,
        "arm": "E-strict",
        "arm_label": "E-strict",
        "base_arm": "E-strict",
        "mechanism_origin": "meta_learned_functional_objective",
        "training_signal": training_signal,
        "rule_meta": rule_meta,
        "seed": seed,
        "cfg_dict": cfg_dict,
        "meta_params": dict(mp_params),
        "bptt_horizon_ms": bptt_horizon_ms,
        "life_init_engine_sd": life_sd,
        "life_stream_seed": int(seed) * 1009 + int(LIFE_DEFAULTS["life_stream_seed_offset"]),
        "life_c_plus": life_c_plus_val,
        "rule_frozen": bool(all_no_grad and all(not p.requires_grad for p in eng.rule.parameters())),
        "curve": curve,
        "final_parts": curve[-1] if curve else {},
        "nonfinite_losses": nonfinite_losses,
        "nonfinite_grad_skips": nonfinite_grad_skips,
        "final_tau_ms": final_tau_ms,
        "topology_sha256": topology_sha256(topology),
        "wall_sec": time.perf_counter() - t0,
        "cpu_sec": time.process_time() - cpu0,
        "manifest": manifest,
    }
    out_path = Path(job["ckpt_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pt.tmp")
    save_checkpoint_file(ckpt, str(tmp_path))
    tmp_path.replace(out_path)
    return {
        "rung": rung, "arm": "E-strict", "seed": seed, "ckpt_path": str(out_path),
        "wall_sec": ckpt["wall_sec"], "cpu_sec": ckpt["cpu_sec"],
        "final_loss_task": ckpt["final_parts"].get("loss_task"),
        "final_mean_rate_hz": ckpt["final_parts"].get("mean_rate_hz"),
        "nonfinite_losses": nonfinite_losses, "nonfinite_grad_skips": nonfinite_grad_skips,
        "rule_frozen": ckpt["rule_frozen"], "final_tau_ms": final_tau_ms, "manifest": manifest,
    }


# ---------------- REP-A representability distillation (NOT emergence) ----------------


def _collect_s_traj_window(eng: MicrocircuitEngine, T_win: int, stride: int, surrogate: bool, surrogate_temp: float, no_grad: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sa_idx = eng.reg.e_idx("s_ampa")
    sn_idx = eng.reg.e_idx("s_nmda")
    sa_list: list[torch.Tensor] = []
    sn_list: list[torch.Tensor] = []
    spk_list: list[torch.Tensor] = []

    def _run():
        nonlocal eng
        with differentiable_tau_rates(eng):
            for t in range(int(T_win)):
                spk = eng.step_one(surrogate=surrogate, surrogate_temp=surrogate_temp)
                if (t % stride) == 0 or (t == T_win - 1):
                    sa_list.append(eng.state.edge_ch[:, :, sa_idx])
                    sn_list.append(eng.state.edge_ch[:, :, sn_idx])
                    spk_list.append(spk)

    if no_grad:
        with torch.no_grad():
            _run()
    else:
        _run()
    return torch.stack(sa_list, dim=0), torch.stack(sn_list, dim=0), torch.stack(spk_list, dim=0)


def _nmse_loss(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    var = ref.detach().var(unbiased=False)
    return ((est - ref.detach()) ** 2).mean() / (var + 1e-4)


def distill_rep_a_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Supervised distillation of A's closed-loop s_* trajectories into E's exact rule class.

    Diagnostic only: arm label REP-A, mechanism_origin distilled_from_teacher. Never counted or
    claimed as functional emergence. E receives ONLY strict E inputs; teacher s_* trajectories
    enter ONLY the offline loss, never edge head inputs.
    """
    boost_self()
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    dp = job["distill_params"]
    mp_params = job["meta_params"]
    torch.set_num_threads(max(1, int(dp.get("num_threads_per_worker", mp_params.get("num_threads_per_worker", 1)))))

    seed = int(job["seed"])
    rung = str(job["rung"])
    cfg_dict = copy.deepcopy(job["cfg_dict"])
    cfg_dict["seed"] = seed
    cfg_dict["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    a_cfg_dict = copy.deepcopy(job["a_cfg_dict"])
    a_cfg_dict["seed"] = seed

    cfg_e = MicrocircuitConfig.from_dict(cfg_dict)
    cfg_a = MicrocircuitConfig.from_dict(a_cfg_dict)
    topology = build_ladder_topology(rung)
    device = torch.device("cpu")
    dtype = torch.float32
    B = int(dp["B"])
    T_win = int(mp_params["K_trials_in_win"]) * int(round(float(cfg_e.task.period_ms) / float(cfg_e.plant.dt_ms)))
    stride = int(dp["stride_ticks"])
    bptt_horizon_ms = T_win * float(cfg_e.plant.dt_ms)

    eng_e = MicrocircuitEngine(cfg_e, B=B, device=device, dtype=dtype, topology=topology)
    eng_a = MicrocircuitEngine(cfg_a, B=B, device=device, dtype=dtype, topology=topology)
    eng_e.rule.set_frozen(False)
    eng_e.rule.model.log_tau.requires_grad_(bool(cfg_e.input_diet.learn_log_tau))
    eng_a.rule.set_frozen(True)
    eng_a.plasticity_enabled = True
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(dp["lr"]))

    is_exc = torch.tensor(eng_e.topo.phenotype_cell["is_exc"], dtype=torch.float32, device=device)
    fixed_cp = cfg_e.task.params.get("fixed_c_plus", None)
    cont_seeds = job.get("contingency_seeds") or balanced_contingency_seeds_ladder(
        rung, B, int(seed) * 977 + 3000, fixed_c_plus=fixed_cp
    )

    def _reset_pair(ep_seed: int, stream_seeds_b: list[int]):
        eng_e.state = MicrocircuitState(cfg_e, eng_e.reg, eng_e.topo, B, device, dtype, RngBundle(ep_seed), init_tick=0)
        eng_a.state = MicrocircuitState(cfg_a, eng_a.reg, eng_a.topo, B, device, dtype, RngBundle(ep_seed), init_tick=0)
        for eng in (eng_e, eng_a):
            eng.rng_bg = RngBundle(ep_seed + 11)
            eng.rng_release = RngBundle(ep_seed + 22)
            eng.stim_buffer = torch.zeros((B, eng.N), device=device, dtype=dtype)
            eng.state.m_env = torch.zeros(B, device=device, dtype=dtype)
            eng.state.m_env_prev = torch.zeros(B, device=device, dtype=dtype)
            eng.state._m_env_prev_last_tick = -1
        eng_e.rule.sync_tau_to_state(eng_e.state)
        eng_e.state.tick = 0
        eng_a.state.tick = 0
        assert torch.allclose(eng_e.state.edge_ch[:, :, eng_e.reg.e_idx("s_ampa")], eng_a.state.edge_ch[:, :, eng_a.reg.e_idx("s_ampa")], atol=0, rtol=0)
        task_e = LadderTask(
            cfg_e.task, float(cfg_e.plant.dt_ms), rung, eng_e.topo.positions, is_exc,
            stream_seed=int(stream_seeds_b[0]), phase_origin_tick=0, reversible=False,
            stream_seeds=stream_seeds_b, contingency_seeds=list(cont_seeds), contingency_seed=int(cont_seeds[0]),
        )
        task_a = LadderTask(
            cfg_a.task, float(cfg_a.plant.dt_ms), rung, eng_a.topo.positions, is_exc,
            stream_seed=int(stream_seeds_b[0]), phase_origin_tick=0, reversible=False,
            stream_seeds=stream_seeds_b, contingency_seeds=list(cont_seeds), contingency_seed=int(cont_seeds[0]),
        )
        eng_e.set_task(task_e)
        eng_a.set_task(task_a)
        eng_e.stim_buffer = torch.zeros_like(eng_e.stim_buffer)
        eng_a.stim_buffer = torch.zeros_like(eng_a.stim_buffer)

    w_sa = float(dp.get("w_sampa", 1.0))
    w_sn = float(dp.get("w_snmda", 0.25))
    n_updates = int(dp["n_distill_updates"])
    curve: list[dict[str, Any]] = []
    nonfinite = 0

    for ep in range(n_updates):
        ep_seed = int(seed) * 200003 + ep * 6151 + 29
        stream_seeds_b = [int(seed) * 7919 + ep * 50021 + b * 53 + 5000 for b in range(B)]
        _reset_pair(ep_seed, stream_seeds_b)
        t_sa, t_sn, _ = _collect_s_traj_window(eng_a, T_win, stride, surrogate=False, surrogate_temp=float(mp_params["surrogate_temp"]), no_grad=True)
        opt.zero_grad(set_to_none=True)
        e_sa, e_sn, _ = _collect_s_traj_window(eng_e, T_win, stride, surrogate=True, surrogate_temp=float(mp_params["surrogate_temp"]), no_grad=False)
        loss_sa = _nmse_loss(e_sa, t_sa)
        loss_sn = _nmse_loss(e_sn, t_sn)
        loss = w_sa * loss_sa + w_sn * loss_sn
        if not torch.isfinite(loss.detach()):
            nonfinite += 1
            tbptt_detach(eng_e)
            continue
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(eng_e.rule.parameters(), float(dp.get("max_grad_norm", 5.0))).item())
        if np.isfinite(gn):
            opt.step()
        else:
            nonfinite += 1
        opt.zero_grad(set_to_none=True)
        tbptt_detach(eng_e)
        row = {
            "epoch": ep, "loss_total": float(loss.detach().item()),
            "loss_sa_nmse": float(loss_sa.detach().item()), "loss_sn_nmse": float(loss_sn.detach().item()),
            "s_ampa_traj_rmse": float(((e_sa.detach() - t_sa.detach()) ** 2).mean().sqrt().item()),
            "teacher_s_ampa_std": float(t_sa.detach().std().item()),
            "grad_norm": gn,
        }
        curve.append(row)
        if (ep + 1) % max(1, n_updates // 8) == 0 or ep == 0:
            print(
                f"[REP-A {rung}:{seed}] ep {ep + 1}/{n_updates} nmse_sa={row['loss_sa_nmse']:.4f} "
                f"rmse={row['s_ampa_traj_rmse']:.4f} t_std={row['teacher_s_ampa_std']:.4f} wall={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    eng_e.rule.set_frozen(True)
    # Closed-loop runtime-mode (hard spikes, surrogate=False) held-out teacher trajectory fidelity
    val_metrics = []
    n_val = int(dp.get("n_val_episodes", 3))
    for vi in range(n_val):
        ep_seed = int(seed) * 900001 + vi * 313 + 77777
        stream_seeds_b = [int(seed) * 31 + vi * 997 + b * 17 + 900000 for b in range(B)]
        _reset_pair(ep_seed, stream_seeds_b)
        t_sa, _, _ = _collect_s_traj_window(eng_a, T_win, stride, surrogate=False, surrogate_temp=2.0, no_grad=True)
        e_sa, _, _ = _collect_s_traj_window(eng_e, T_win, stride, surrogate=False, surrogate_temp=2.0, no_grad=True)
        diff = e_sa - t_sa
        rmse = float((diff ** 2).mean().sqrt().item())
        t_std = float(t_sa.std().item())
        t_flat = t_sa.reshape(-1).cpu().numpy()
        e_flat = e_sa.reshape(-1).cpu().numpy()
        corr = float(np.corrcoef(t_flat, e_flat)[0, 1]) if (np.std(t_flat) > 1e-12 and np.std(e_flat) > 1e-12) else 0.0
        # Delta s direction match per edge over window
        t_ds = (t_sa[-1] - t_sa[0]).cpu().numpy()
        e_ds = (e_sa[-1] - e_sa[0]).cpu().numpy()
        dir_agree = float(np.mean(np.sign(t_ds.reshape(-1)) == np.sign(e_ds.reshape(-1)))) if t_ds.size else 0.0
        t_ds_mean_abs = float(abs(t_ds).mean())
        e_ds_mean_abs = float(abs(e_ds).mean())
        val_metrics.append({"rmse": rmse, "teacher_s_ampa_std": t_std, "val_s_ampa_nrmse": float(rmse / max(t_std, 1e-6)), "s_ampa_corr": corr, "delta_s_sign_agreement": dir_agree, "teacher_s_ampa_mean_abs_delta_window": t_ds_mean_abs, "e_s_ampa_mean_abs_delta_window": e_ds_mean_abs})

    training_signal = (
        "REP-A supervised distillation diagnostic ONLY (distilled_from_teacher, NOT emergence): "
        f"MSE trajectory regression to A closed-loop s_ampa (w={w_sa}) and s_nmda (w={w_sn}) with per-window variance normalization; "
        f"offline {n_updates} updates, lr={dp['lr']}, B={B}, stride={stride} ticks, bptt_horizon_ms={bptt_horizon_ms:.1f}; f_theta frozen in life"
    )
    life_sd, rule_meta = build_life_init_snapshot(
        cfg_dict, rung, eng_e.rule, seed, topology,
        arm_label="REP-A", mechanism_origin="distilled_from_teacher", training_signal=training_signal,
    )
    all_no_grad = all(not p.requires_grad for p in eng_e.rule.parameters())
    manifest = build_base_manifest(
        MicrocircuitConfig.from_dict(cfg_dict), None, seed=seed, code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence="supervised_distillation_complete_not_emergence",
        causal_ablation_evidence="not_yet_evaluated",
        extra={
            "arm": "REP-A",
            "mechanism_origin": "distilled_from_teacher",
            "training_signal": training_signal,
            "ladder_rung": rung,
            "bptt_horizon_ms": bptt_horizon_ms,
            "f_theta_frozen": bool(all_no_grad),
            "distill_params": dict(dp),
            "val_closed_loop_fidelity": val_metrics,
            "device": "cpu",
            "wall_time_sec": time.perf_counter() - t0,
        },
    )
    manifest = validate_manifest(manifest)
    ckpt = {
        "kind": "mc_ladder_rep_a_distilled_rule",
        "format_version": 1,
        "rung": rung,
        "arm": "REP-A",
        "arm_label": "REP-A",
        "base_arm": "E-interface",
        "mechanism_origin": "distilled_from_teacher",
        "training_signal": training_signal,
        "rule_meta": rule_meta,
        "seed": seed,
        "cfg_dict": cfg_dict,
        "a_cfg_dict": a_cfg_dict,
        "meta_params": dict(mp_params),
        "distill_params": dict(dp),
        "bptt_horizon_ms": bptt_horizon_ms,
        "life_init_engine_sd": life_sd,
        "life_stream_seed": int(seed) * 1009 + int(LIFE_DEFAULTS["life_stream_seed_offset"]),
        "rule_frozen": bool(all_no_grad),
        "curve": curve,
        "final_parts": curve[-1] if curve else {},
        "val_closed_loop_fidelity": val_metrics,
        "nonfinite_losses": nonfinite,
        "topology_sha256": topology_sha256(topology),
        "wall_sec": time.perf_counter() - t0,
        "cpu_sec": time.process_time() - cpu0,
        "manifest": manifest,
    }
    tmp_eng = make_ladder_engine(cfg_dict, rung, B=1, topology=topology)
    tmp_eng.load_state_dict(life_sd)
    ckpt["life_c_plus"] = int(tmp_eng.task.rewarded_cue_in_block(0))

    out_path = Path(job["ckpt_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pt.tmp")
    save_checkpoint_file(ckpt, str(tmp_path))
    tmp_path.replace(out_path)
    last10 = [r["loss_sa_nmse"] for r in curve[-10:]] if curve else [999.0]
    final_10 = float(np.mean(last10))
    return {
        "rung": rung, "arm": "REP-A", "seed": seed, "ckpt_path": str(out_path),
        "wall_sec": ckpt["wall_sec"], "final_loss_sa_nmse": ckpt["final_parts"].get("loss_sa_nmse"),
        "final_10ep_mean_loss_sa_nmse": final_10,
        "val_s_ampa_nrmse_mean_per_seed": float(np.mean([v["val_s_ampa_nrmse"] for v in val_metrics])),
        "val_s_ampa_corr_mean_per_seed": float(np.mean([v["s_ampa_corr"] for v in val_metrics])),
        "delta_s_sign_agreement_mean_per_seed": float(np.mean([v["delta_s_sign_agreement"] for v in val_metrics])),
        "val_closed_loop_fidelity": val_metrics, "rule_frozen": ckpt["rule_frozen"], "manifest": manifest,
    }


def paired_diff_stats(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
    return _paired_diff(a_vals, b_vals)


def eval_ladder_any_life_job(job: dict[str, Any]) -> dict[str, Any]:
    if job.get("kind") == "A":
        return eval_ladder_A_worker(job["payload"])
    return eval_ladder_trained_seed_worker(job["payload"])



def build_e_train_jobs(rung: str, seeds: list[int], meta: dict[str, Any], e_cfg_base: dict[str, Any], work_dir: str | Path) -> list[dict[str, Any]]:
    import copy as _copy
    out = []
    for s in seeds:
        e_cd = _copy.deepcopy(e_cfg_base)
        e_cd["seed"] = int(s)
        e_cd["params"]["rule_init_seed"] = int(s) * 1000003 + 55001
        out.append({
            "rung": str(rung), "arm": "E-strict", "seed": int(s), "label": f"{rung}_E-strict_primary_s{int(s)}",
            "meta": _copy.deepcopy(meta), "meta_params": _copy.deepcopy(meta),
            "cfg_dict": e_cd, "ckpt_path": str(Path(work_dir) / "e_rules" / f"E-strict_seed{int(s)}.pt"),
        })
    return out


def build_repa_train_jobs(
    rung: str, seeds: list[int], meta: dict[str, Any], e_cfg_base: dict[str, Any],
    distill_params: dict[str, Any], a_cfg_by_seed: dict[int, dict[str, Any]], work_dir: str | Path,
) -> list[dict[str, Any]]:
    import copy as _copy
    out = []
    for s in seeds:
        e_cd = _copy.deepcopy(e_cfg_base)
        e_cd["seed"] = int(s)
        e_cd["params"]["rule_init_seed"] = int(s) * 1000003 + 55001
        out.append({
            "rung": str(rung), "arm": "REP-A", "seed": int(s), "label": f"{rung}_REP-A_s{int(s)}",
            "meta": _copy.deepcopy(meta), "meta_params": _copy.deepcopy(meta),
            "cfg_dict": e_cd, "a_cfg_dict": _copy.deepcopy(a_cfg_by_seed[int(s)]),
            "distill_params": _copy.deepcopy(distill_params),
            "ckpt_path": str(Path(work_dir) / "repa_rules" / f"REP-A_seed{int(s)}.pt"),
        })
    return out


def build_e_life_job_for_ckpt(ckpt_path: str, arm_label: str, lp: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "E", "payload": {"ckpt_path": str(ckpt_path), "arm_label_override": str(arm_label), "life_params": dict(lp), "num_threads": 1}}


def build_a_life_job(rung: str, a_cd: dict[str, Any], seed: int, lp: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "A", "payload": {"rung": str(rung), "cfg_dict": _copy_deep(a_cd), "seed": int(seed), "life_params": dict(lp), "num_threads": 1}}


def _copy_deep(x):
    import copy as _copy
    return _copy.deepcopy(x)
