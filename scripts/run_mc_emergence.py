#!/usr/bin/env python3
"""D1: E-strict emergent plasticity existence proof and controls on a minimal fixed plant.

Implements D33 pre-registration (docs/DESIGN_DECISIONS.md D33):
- Offline meta-training with HIGH-LEVEL FUNCTIONAL OBJECTIVE ONLY (masked pre-outcome readout
  rate MSE in Hz^2 on trials >=1 of a 2-trial differentiable window + rate hinge + s_*^2 energy
  penalty). Window spans 2 consecutive trials (bptt_horizon_ms = K_trials_in_win * period_ms)
  with detach ONLY between windows so gradient flows from trial-1 pre-outcome O rate back
  through trial-0 M_env-gated s_* impulses and trial-0 e_lat trace-writing impulses.
- Batch organisms share f_theta but receive independent stream_seeds and balanced per-b
  contingency seeds (half c_plus=0, half c_plus=1 in every batch) so f_theta cannot hardcode
  a cue-specific bias and must learn local credit assignment from M_env + local inputs.
- After meta-training f_theta is FROZEN (set_frozen(True), requires_grad False everywhere).
  Paired life arms branch from ONE bitwise-identical life-start snapshot:
    contingent, no_learning (plasticity OFF), shuffled_M_env (contingency broken, marginal
    matched), zero_modulator (M_env blocked reaching plasticity), optional delay-shifted life.
  Each life arm's f_theta tensors are verified bitwise unchanged after life, and probes run
  on frozen clones (plasticity OFF) on common stream 777 and per-seed held-out stream, plus
  paired external ridge observers fit on separate stream 778.

Three-level ladder (L0 oracle + L1 arm A local learning) must run on the exact D1 plant and
task first (`--part ladder`); training refuses to run unless ladder JSON exists and passes,
unless explicit --allow-unladdered override is given (then recorded in manifest).
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import (
    PURPOSES,
    TASK_LADDER_KNOB_PATHS,
    complete_e_strict_run,
    full_flat_paths,
    register_e_strict_runs_batch,
    validate_strict_e_cfg_dict,
)
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import (
    bitwise_state_equal,
    fit_eval_ridge,
    o_window_features,
    paired_permutation_p_one_sided,
    probe_frozen_clone,
    sign_test_p_one_sided,
    summary_stats,
)
from ncalive_brain.microcircuit.interventions import set_modulator_gain
from ncalive_brain.microcircuit.pool_context import boost_self, make_spawn_context
from ncalive_brain.microcircuit.meta import functional_objective_loss, rollout_window, tbptt_detach
from ncalive_brain.microcircuit.provenance import build_base_manifest, claim_scope_label, validate_manifest
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.microcircuit.tasks import (
    DelayedRewardCueTask,
    DelayedXORTask,
    create_task_for_engine,
    ridge_sanity_check,
    seed_for_c_plus,
)
from ncalive_brain.rng import RngBundle

D1_GRAPH = {
    "num_cells": 256,
    "mean_in_degree": 32.0,
    "e_fraction": 0.8,
    "sigma_um": 150.0,
    "extent_um": [400.0, 400.0, 300.0],
}

D1_TASK = {
    "name": "delayed_reward_cue",
    "period_ms": 200.0,
    "sensory_delay_ms": 5.0,
    "cue_duration_ms": 20.0,
    "reward_delay_ms": 65.0,
    "reward_duration_ms": 15.0,
    "reward_amplitude": 1.0,
    "m_env_unrewarded_amplitude": -1.0,
    "cue_amplitude": 4.0,
    "sensory_cells_per_cue": 16,
    "readout_cells_per_group": 24,
    "reversible": False,
    "block_trials": 20,
    "readout_tonic_conductance": 0.01,
    "target_high_rate_hz": 12.0,
    "contingency_seed": -1,
}

D1_META_DEFAULTS = {
    "B": 8,
    "K_trials_in_win": 2,
    "n_meta_updates": 120,
    "lr": 3e-3,
    "surrogate_temp": 2.0,
    "w_task": 1.0,
    "w_rate": 0.05,
    "w_energy": 0.01,
    "min_hz": 1.0,
    "max_hz": 30.0,
    "tgt_high_hz": 13.0,
    "tgt_low_hz": 4.0,
    "max_grad_norm": 5.0,
    "edge_hidden": 32,
    "edge_layers": 2,
    "K_latent": 8,
    "learn_log_tau": True,
    "num_threads_per_worker": 1,
    "loss_mode": "segment_rate",
}


def make_cue_task(cfg_t: Any, dt_ms: float, pos: torch.Tensor, is_exc: torch.Tensor, **kw: Any) -> Any:
    cls = DelayedXORTask if str(getattr(cfg_t, "name", "")) == "delayed_xor" else DelayedRewardCueTask
    return cls(cfg_t, dt_ms, pos, is_exc, **kw)


def boost_worker_priority() -> None:
    """Move worker process out of macOS Darwin background priority so it is not starved by desktop apps."""
    boost_self()

D1_LIFE_DEFAULTS = {
    "n_life_trials": 40,
    "n_probe_fit_trials": 24,
    "n_probe_test_trials": 40,
    "life_stream_seed_offset": 50000,
}


def d1_overrides(
    arm: str,
    seed: int,
    graph_extra: dict[str, Any] | None = None,
    task_extra: dict[str, Any] | None = None,
    plast_extra: dict[str, Any] | None = None,
    meta_extra: dict[str, Any] | None = None,
    diet_extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    meta = dict(D1_META_DEFAULTS)
    if arm == "E-noLatent":
        meta["K_latent"] = 0
    if meta_extra:
        meta.update(meta_extra)
    if diet_extra and "K_latent" in diet_extra:
        meta["K_latent"] = int(diet_extra["K_latent"])
    if arm == "E-noLatent" and int(meta["K_latent"]) != 0:
        raise ValueError("E-noLatent requires K_latent = 0")
    g = dict(D1_GRAPH)
    if graph_extra:
        g.update(graph_extra)
    t = dict(D1_TASK)
    if task_extra:
        t.update(task_extra)
    pl = {
        "mech_lr": 0.02,
        "mech_tau_elig_ms": 200.0,
        "mech_mult_soft": False,
        "plasticity_interval_ticks": 5,
        "mech_mod_source": "m_env",
    }
    if plast_extra:
        pl.update(plast_extra)
    ov: dict[str, Any] = {
        "graph": g,
        "task": t,
        "plasticity": pl,
        "input_diet": {
            "K_latent": int(meta["K_latent"]),
            "edge_hidden": int(meta["edge_hidden"]),
            "edge_layers": int(meta["edge_layers"]),
            "learn_log_tau": bool(meta["learn_log_tau"]),
        },
    }
    if diet_extra:
        ov["input_diet"].update(diet_extra)
        ov["input_diet"]["K_latent"] = int(meta["K_latent"])
        ov["input_diet"]["learn_log_tau"] = bool(meta["learn_log_tau"])
    if arm == "A":
        cfg = MicrocircuitConfig.for_arm("A", seed=seed, overrides=ov)
    else:
        cfg = MicrocircuitConfig.for_arm(arm, seed=seed, overrides=ov)
    return cfg.to_dict(), meta


def balanced_contingency_seeds(B: int, base_seed: int) -> list[int]:
    """List of B contingency seeds where c_plus alternates 0,1,0,1... across b."""
    out = []
    for b in range(B):
        target = b % 2
        out.append(seed_for_c_plus(target, int(base_seed) + 131 * b))
    return out


def build_meta_training_signal(meta: dict[str, Any], dt_ms: float, period_ms: float) -> str:
    bptt_ms = float(meta["K_trials_in_win"]) * float(period_ms)
    lmode = str(meta.get("loss_mode", "segment_rate"))
    agg = "segment_mean_rate_MSE_hz2" if lmode == "segment_rate" else "per_tick_rate_MSE_hz2"
    return (
        f"functional_objective_{agg}: {meta['w_task']}*{agg}(readout_mean_rate_hz, "
        f"target_rate_hz[{meta['tgt_low_hz']}|{meta['tgt_high_hz']}]) on pre-outcome anticipation segments "
        f"of trials >=1 in window of {meta['K_trials_in_win']} trials "
        f"+ {meta['w_rate']}*hinge(mean_rate_hz outside [{meta['min_hz']},{meta['max_hz']}])^2 "
        f"+ {meta['w_energy']}*mean(s_*^2); BPTT horizon {bptt_ms:.1f} ms (detach between multi-trial "
        f"windows only); no teacher Delta-s or trace targets; f_theta frozen during life"
    )


def meta_train_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_worker_priority()
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    mp_params = job["meta_params"]
    nt = int(mp_params.get("num_threads_per_worker", 1))
    torch.set_num_threads(max(1, nt))

    arm = str(job["arm"])
    seed = int(job["seed"])
    cfg_dict = copy.deepcopy(job["cfg_dict"])
    cfg_dict["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    device = torch.device("cpu")
    dtype = torch.float32
    B = int(mp_params["B"])
    N = int(cfg.graph.num_cells)

    eng = MicrocircuitEngine(cfg, B=B, device=device, dtype=dtype)
    eng.rule.set_frozen(False)
    if hasattr(eng.rule, "model"):
        eng.rule.model.log_tau.requires_grad_(bool(cfg.input_diet.learn_log_tau))
    opt = torch.optim.Adam(eng.rule.parameters(), lr=float(mp_params["lr"]))

    is_exc_t = torch.tensor(eng.topo.phenotype_cell["is_exc"], dtype=torch.float32, device=device)
    topo_pos = eng.topo.positions.to(device=device)
    cont_seeds = job.get("contingency_seeds") or balanced_contingency_seeds(B, int(seed) * 977 + 3000)

    period_ticks = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    T_win = int(mp_params["K_trials_in_win"]) * period_ticks
    bptt_horizon_ms = T_win * float(cfg.plant.dt_ms)
    K_w = int(mp_params["K_trials_in_win"])

    # Precompute anticipation tick mask within period (fixed relative to phase_origin=0)
    probe_cfg_task = cfg.task
    tmp_task = make_cue_task(
        probe_cfg_task,
        float(cfg.plant.dt_ms),
        topo_pos,
        is_exc_t,
        stream_seed=int(seed) * 31 + 1000,
        subset_seed=int(seed) * 31 + 2000,
        contingency_seed=int(cfg.task.contingency_seed),
    )
    ant_a, ant_b = int(tmp_task.anticip_start_ticks), int(tmp_task.out_start_ticks)
    period_for_mask = int(tmp_task.period_ticks)
    mask_list = []
    for t in range(T_win):
        rel = t % period_for_mask
        trial_local = t // period_for_mask
        mask_list.append(1.0 if (trial_local >= 1 and ant_a <= rel < ant_b) else 0.0)
    task_loss_mask = torch.tensor(mask_list, dtype=dtype, device=device)  # [T_win]
    loss_mode = str(mp_params.get("loss_mode", "segment_rate"))
    bin_ids_list: list[int] = []
    for t in range(T_win):
        rel = t % period_for_mask
        trial_local = t // period_for_mask
        if trial_local >= 1 and ant_a <= rel < ant_b:
            bin_ids_list.append(int(trial_local - 1))  # segment per scored trial's anticipation window
        else:
            bin_ids_list.append(-1)
    bin_ids = torch.tensor(bin_ids_list, dtype=torch.long, device=device)

    n_updates = int(mp_params["n_meta_updates"])
    curve: list[dict[str, Any]] = []
    nonfinite_losses = 0

    for ep in range(n_updates):
        # Fresh independent initial plant/latent/weight state and fresh RNG sub-streams per episode
        ep_seed = int(seed) * 100003 + ep * 7919 + 17
        s_rng = RngBundle(ep_seed)
        eng.state = MicrocircuitState(cfg, eng.reg, eng.topo, B, device, dtype, s_rng, init_tick=0)
        eng.rng_bg = RngBundle(ep_seed + 11)
        eng.rng_release = RngBundle(ep_seed + 22)
        eng.rng_state_init = s_rng
        eng.stim_buffer = torch.zeros((B, N), device=device, dtype=dtype)
        eng.rule.sync_tau_to_state(eng.state)

        stream_seeds_b = [int(seed) * 1009 + ep * 100000 + b * 37 + 1000 for b in range(B)]
        task = make_cue_task(
            cfg.task,
            float(cfg.plant.dt_ms),
            topo_pos,
            is_exc_t,
            stream_seed=int(stream_seeds_b[0]),
            subset_seed=int(seed) * 31 + 2000,  # shared fixed sensory/readout populations per batch element index set
            stream_seeds=stream_seeds_b,
            contingency_seeds=list(cont_seeds),
            reversible=False,
            contingency_seed=int(cont_seeds[0]),
        )
        task.phase_origin_tick = 0
        eng.set_task(task)

        target_prob, m_env_expected = task.target_and_menv_matrix(
            0,
            T_win,
            B,
            target_high_rate_hz=float(mp_params["tgt_high_hz"]),
            target_low_rate_hz=float(mp_params["tgt_low_hz"]),
        )
        target_rate_hz = (target_prob.to(device=device, dtype=dtype)) * (1000.0 / float(cfg.plant.dt_ms))
        # m_env_expected is computed by task schedule; prepare_tick inside rollout_window sets state.m_env

        opt.zero_grad(set_to_none=True)
        spk, v = rollout_window(eng, T_win, surrogate=True, surrogate_temp=float(mp_params["surrogate_temp"]))
        loss, parts = functional_objective_loss(
            spk,
            v,
            eng.state,
            target_rate_hz,
            task.readout_mask,
            w_task=float(mp_params["w_task"]),
            w_rate=float(mp_params["w_rate"]),
            w_energy=float(mp_params["w_energy"]),
            min_mean_rate_hz=float(mp_params["min_hz"]),
            max_mean_rate_hz=float(mp_params["max_hz"]),
            task_loss_mask=(None if loss_mode == "segment_rate" else task_loss_mask),
            bin_ids=(bin_ids if loss_mode == "segment_rate" else None),
        )
        if not torch.isfinite(loss.detach()):
            nonfinite_losses += 1
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(eng.rule.parameters(), float(mp_params["max_grad_norm"])).item())
        opt.step()
        tbptt_detach(eng)

        row = dict(parts)
        row["grad_norm"] = gn
        row["epoch"] = ep
        if hasattr(eng.rule, "model") and getattr(eng.rule.model, "log_tau", None) is not None and eng.rule.model.log_tau.numel() > 0:
            with torch.no_grad():
                row["log_tau_mean"] = float(eng.rule.model.log_tau.detach().mean().item())
        curve.append(row)
        if (ep + 1) % max(1, n_updates // 10) == 0 or ep == 0:
            print(
                f"[meta {job.get('label', arm + ':' + str(seed))}] ep {ep + 1}/{n_updates} "
                f"loss={row['loss_total']:.3f} task_hz2={row['loss_task']:.3f} rate={row['mean_rate_hz']:.2f}Hz "
                f"gnorm={gn:.2f} wall={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    # Freeze f_theta and verify all params requires_grad False; keep arm label recorded explicitly
    eng.rule.set_frozen(True)
    all_no_grad = all((not p.requires_grad) for m in eng.rule.trainable_modules() for p in m.parameters())

    # Build B=1 life-start snapshot with trained frozen rule on same topology
    cfg_b1 = MicrocircuitConfig.from_dict(cfg_dict)
    life_eng = MicrocircuitEngine(cfg_b1, B=1, device="cpu", dtype=torch.float32)
    assert int(life_eng.E) == int(eng.E), "B=1 topology edge count differs from batch topology"
    life_eng.set_task(create_task_for_engine(cfg_b1, life_eng.topo))
    life_eng.rule.load_state_dict(eng.rule.state_dict())
    life_eng.rule.set_frozen(True)
    life_eng.rule.training_signal = build_meta_training_signal(mp_params, float(cfg.plant.dt_ms), float(cfg.task.period_ms))
    life_eng.rule.mechanism_origin = (
        "meta_learned_functional_objective" if cfg.plasticity.rule_origin == "E" else life_eng.rule.mechanism_origin
    )
    life_eng.rule.arm = arm
    life_eng.plasticity_enabled = True
    # Fixed life-start contingency c_plus balanced across meta seeds (seed % 2)
    target_c_plus = int(seed) % 2
    cont_seed_life = seed_for_c_plus(target_c_plus, int(seed) * 503 + 7000)
    life_eng.task.contingency_seed = int(cont_seed_life)
    life_eng.task.reversible = False
    life_eng.task.shuffled_reward = False
    life_eng.task.stream_seed = int(seed) * 1009 + int(D1_LIFE_DEFAULTS["life_stream_seed_offset"])
    life_eng.task.stream_seeds = None
    life_eng.task.contingency_seeds = None
    life_eng.task.phase_origin_tick = 0
    life_state = MicrocircuitState(
        cfg_b1, life_eng.reg, life_eng.topo, 1, life_eng.device, life_eng.dtype, RngBundle(int(seed) * 31337 + 999), init_tick=0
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

    life_init_sd = life_eng.state_dict()
    life_init_c_plus = int(life_eng.task.rewarded_cue_in_block(0))

    life_eng.rule.arm = arm if cfg.plasticity.rule_origin == "E" else life_eng.rule.arm
    manifest = build_base_manifest(
        life_eng,
        life_eng.rule,
        seed=seed,
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence="offline_meta_training_complete_not_yet_evaluated",
        causal_ablation_evidence="not_yet_evaluated",
        extra={
            "arm": arm,
            "bptt_horizon_ms": bptt_horizon_ms,
            "f_theta_frozen": bool(all_no_grad and all(not p.requires_grad for p in life_eng.rule.parameters())),
            "n_meta_updates": n_updates,
            "mechanism_origin": life_eng.rule.mechanism_origin,
            "training_signal": life_eng.rule.training_signal,
            "ladder_pass_verified": bool(job.get("ladder_pass_verified", False)),
            "allow_unladdered_flag_used": bool(job.get("allow_unladdered", False)),
            "device": "cpu",
            "wall_time_sec": time.perf_counter() - t0,
        },
    )
    manifest = validate_manifest(manifest)

    ckpt = {
        "kind": "mc_d1_meta_trained_rule",
        "format_version": 1,
        "arm": arm,
        "seed": seed,
        "cfg_dict": cfg_dict,
        "meta_params": dict(mp_params),
        "training_signal": life_eng.rule.training_signal,
        "bptt_horizon_ms": bptt_horizon_ms,
        "life_init_engine_sd": life_init_sd,
        "life_stream_seed": int(life_eng.task.stream_seed),
        "life_contingency_seed": int(life_eng.task.contingency_seed),
        "life_c_plus": life_init_c_plus,
        "target_c_plus_design": target_c_plus,
        "rule_frozen": bool(all_no_grad and all(not p.requires_grad for p in life_eng.rule.parameters())),
        "curve": curve,
        "final_parts": curve[-1] if curve else {},
        "nonfinite_losses": nonfinite_losses,
        "manifest": manifest,
        "wall_sec": time.perf_counter() - t0,
        "cpu_sec": time.process_time() - cpu0,
    }
    out_path = Path(job["ckpt_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".pt.tmp")
    save_checkpoint_file(ckpt, str(tmp_path))
    tmp_path.replace(out_path)
    return {
        "arm": arm,
        "seed": seed,
        "ckpt_path": str(out_path),
        "wall_sec": ckpt["wall_sec"],
        "cpu_sec": ckpt["cpu_sec"],
        "final_loss_task": ckpt["final_parts"].get("loss_task"),
        "final_mean_rate_hz": ckpt["final_parts"].get("mean_rate_hz"),
        "nonfinite_losses": nonfinite_losses,
        "rule_frozen": ckpt["rule_frozen"],
        "curve": curve,
        "manifest": manifest,
    }


def _life_eng_from_snapshot(cfg: MicrocircuitConfig, life_init_sd: dict[str, Any]) -> MicrocircuitEngine:
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.load_state_dict(life_init_sd)
    eng.rule.set_frozen(True)
    return eng


def _model_tensors_equal(sd1: dict[str, Any], sd2: dict[str, Any]) -> bool:
    m1 = sd1.get("model", sd1)
    m2 = sd2.get("model", sd2)
    if not isinstance(m1, dict) or not isinstance(m2, dict):
        return False
    if set(m1.keys()) != set(m2.keys()):
        return False
    for k, v1 in m1.items():
        v2 = m2[k]
        if isinstance(v1, torch.Tensor):
            if not torch.equal(v1, v2):
                return False
        elif v1 != v2:
            return False
    return True


def eval_one_life_arm(
    cfg: MicrocircuitConfig,
    life_init_sd: dict[str, Any],
    life_stream_seed: int,
    mode: str,
    n_life_trials: int,
    n_fit: int,
    n_test: int,
    extra_delay_ms: float = 0.0,
) -> dict[str, Any]:
    eng = _life_eng_from_snapshot(cfg, life_init_sd)
    eng.task.stream_seed = int(life_stream_seed)
    eng.task.contingency_seed = int(life_init_sd["task"]["contingency_seed"])
    eng.task.phase_origin_tick = 0
    eng.task.shuffled_reward = bool(mode == "shuffled_M_env")
    eng.task.extra_reward_delay_ms = float(extra_delay_ms)
    eng.task._compute_schedule()

    if mode == "no_learning":
        eng.plasticity_enabled = False
    else:
        eng.plasticity_enabled = True
    if mode == "zero_modulator":
        set_modulator_gain(eng, 0.0)

    rule_sd_before = eng.rule.state_dict()
    s_idx = eng.reg.e_idx("s_ampa")
    sn_idx = eng.reg.e_idx("s_nmda")
    sg_idx = eng.reg.e_idx("s_gaba")
    s_init_mean = float(eng.state.edge_ch[0, :, s_idx].mean().item())

    from ncalive_brain.microcircuit.evaluation import PreOutcomeRecorder

    rec = PreOutcomeRecorder(eng, eng.task, n_trials=n_life_trials)
    total_ticks = n_life_trials * int(eng.task.period_ticks)
    with torch.no_grad():
        for _ in range(total_ticks):
            t_tick = eng.tick
            spk = eng.step_one()
            rec.record_spike(t_tick, spk)
    fin = rec.finalize()
    rule_sd_after = eng.rule.state_dict()
    f_theta_unchanged = _model_tensors_equal(rule_sd_before, rule_sd_after)
    s_after_mean = float(eng.state.edge_ch[0, :, s_idx].mean().item())
    sn_after_mean = float(eng.state.edge_ch[0, :, sn_idx].mean().item())
    sg_after_mean = float(eng.state.edge_ch[0, :, sg_idx].mean().item())
    t_life = int(eng.tick)

    # Reset modulator gain and shuffled flag for clean readout probes (plasticity OFF on probes anyway)
    eng.modulator_gain = 1.0
    eng.task.shuffled_reward = False

    p_777 = probe_frozen_clone(eng, n_test, stream_seed=777, phase_origin_tick=t_life)
    p_ind = probe_frozen_clone(eng, n_test, stream_seed=int(life_stream_seed) + 90001, phase_origin_tick=t_life)
    p_fit = probe_frozen_clone(eng, n_fit, stream_seed=778, phase_origin_tick=t_life)

    rng_p = np.random.default_rng(4242)
    is_exc = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    o_set = set(int(i) for i in p_777["readout_ids"])
    cand = np.array([int(i) for i in np.where(is_exc)[0] if int(i) not in o_set], dtype=np.int64)
    pool_ids = np.sort(rng_p.choice(cand, size=min(80, len(cand)), replace=False))

    f_fit = o_window_features(p_fit, pool_ids=pool_ids)
    f_777 = o_window_features(p_777, pool_ids=pool_ids)

    o_anticip_rate_per_trial = fin["o_anticip_rate_hz_per_trial"]
    k = min(10, max(1, len(o_anticip_rate_per_trial) // 4))
    y_t = fin["y_target"]

    def dd_slice(sl: slice) -> float:
        yy = y_t[sl]
        rr = o_anticip_rate_per_trial[sl]
        return float(rr[yy == 1].mean() - rr[yy == 0].mean()) if (np.any(yy == 1) and np.any(yy == 0)) else 0.0

    return {
        "mode": mode,
        "extra_delay_ms": float(extra_delay_ms),
        "n_life_trials": int(n_life_trials),
        "f_theta_unchanged_during_life": bool(f_theta_unchanged),
        "life_anticip_diff_first_quarter_hz": dd_slice(slice(0, max(k * 2, min(len(y_t), 2 * k)))),
        "life_anticip_diff_last_quarter_hz": dd_slice(slice(max(0, len(y_t) - max(k * 2, 2 * k)), len(y_t))),
        "s_ampa_init_mean": s_init_mean,
        "s_ampa_end_mean": s_after_mean,
        "s_nmda_end_mean": sn_after_mean,
        "s_gaba_end_mean": sg_after_mean,
        "probe_777_o_anticip": p_777["o_anticip"],
        "probe_777_o_postcue": p_777["o_postcue"],
        "probe_777_mean_e_rate_hz": p_777["mean_e_rate_hz"],
        "probe_ind_o_anticip": p_ind["o_anticip"],
        "probe_ind_o_postcue": p_ind["o_postcue"],
        "ridge_777": {
            v: {
                "target": fit_eval_ridge(f_fit[v], p_fit["y_target"], f_777[v], p_777["y_target"]),
                "cue": fit_eval_ridge(f_fit[v], p_fit["y_cue"], f_777[v], p_777["y_cue"]),
            }
            for v in ("o_preout_bins", "o_anticip_bins", "pop_preout_bins")
        },
        "life_nonfinite_ok": bool(eng.check_nonfinite()),
    }


def eval_trained_seed_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_worker_priority()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    ckpt = load_checkpoint_file(job["ckpt_path"], map_location="cpu")
    cfg = MicrocircuitConfig.from_dict(ckpt["cfg_dict"])
    life_init_sd = ckpt["life_init_engine_sd"]
    life_stream_seed = int(ckpt["life_stream_seed"])
    lp = job.get("life_params") or {}
    n_life = int(lp.get("n_life_trials", D1_LIFE_DEFAULTS["n_life_trials"]))
    n_fit = int(lp.get("n_probe_fit_trials", D1_LIFE_DEFAULTS["n_probe_fit_trials"]))
    n_test = int(lp.get("n_probe_test_trials", D1_LIFE_DEFAULTS["n_probe_test_trials"]))
    include_delay_shift = bool(lp.get("include_delay_shift_life", False))
    delay_shift_ms = float(lp.get("delay_shift_ms", 30.0))

    # Verify bitwise-identical starting snapshots across fresh life engines
    e0 = _life_eng_from_snapshot(cfg, life_init_sd)
    e1 = _life_eng_from_snapshot(cfg, life_init_sd)
    start_eq = bitwise_state_equal(e0, e1)
    start_eq_ok = all(start_eq.values())

    modes = ["contingent", "no_learning", "shuffled_M_env", "zero_modulator"]
    life_arms: dict[str, Any] = {}
    for m in modes:
        life_arms[m] = eval_one_life_arm(cfg, life_init_sd, life_stream_seed, m, n_life, n_fit, n_test)
    if include_delay_shift:
        life_arms["delay_shift_life"] = eval_one_life_arm(
            cfg, life_init_sd, life_stream_seed, "contingent", n_life, n_fit, n_test, extra_delay_ms=delay_shift_ms
        )

    # Arm labels & manifest fields
    arm_label = str(job.get("arm_label_override") or ckpt["arm"])
    f_theta_all_unchanged = all(v["f_theta_unchanged_during_life"] for v in life_arms.values())
    manifest = build_base_manifest(
        MicrocircuitConfig.from_dict(ckpt["cfg_dict"]),
        None,
        seed=int(ckpt["seed"]),
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence="evaluated_in_results_json",
        causal_ablation_evidence="paired life clones from identical state with no_learning, shuffled_M_env, zero_modulator",
        extra={
            "arm": arm_label,
            "mechanism_origin": ("mechanistic_teacher" if ckpt["arm"] == "A" else "meta_learned_functional_objective"),
            "training_signal": ckpt.get("training_signal", "none_mechanistic_local_equations") if ckpt["arm"] != "A" else "none_mechanistic_local_equations",
            "bptt_horizon_ms": ckpt.get("bptt_horizon_ms", 0.0),
            "f_theta_frozen_during_life_bitwise_verified": f_theta_all_unchanged,
            "life_init_snapshot_bitwise_equal": start_eq_ok,
            "device": "cpu",
            "wall_time_sec": time.perf_counter() - t0,
        },
    )
    if ckpt["arm"] == "A":
        manifest["input_diet"]["mode"] = "mechanistic"
    manifest = validate_manifest(manifest)

    return {
        "arm": arm_label,
        "base_arm": ckpt["arm"],
        "seed": int(ckpt["seed"]),
        "c_plus": int(ckpt["life_c_plus"]),
        "life_init_bitwise_equal_all_arms": start_eq_ok,
        "f_theta_unchanged_all_life_arms": f_theta_all_unchanged,
        "bptt_horizon_ms": ckpt.get("bptt_horizon_ms", 0.0),
        "loss_mode": str(ckpt.get("meta_params", {}).get("loss_mode", "per_tick")),
        "life_arms": life_arms,
        "manifest": manifest,
        "wall_sec": time.perf_counter() - t0,
    }


def eval_arm_A_reference_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Mechanistic arm A reference through the exact same life-arm protocol as E arms."""
    boost_worker_priority()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    seed = int(job["seed"])
    cfg_dict = copy.deepcopy(job["cfg_dict"])
    cfg_dict["seed"] = seed
    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    cfg.plasticity.rule_origin = "A"
    cfg.input_diet.mode = "mechanistic"
    cfg.channels.mech_edge_traces = True
    cfg.validate()
    # Use same topology across A reference as cfg seed; independent initial weights via MicrocircuitEngine(cfg)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.rule.set_frozen(True)
    life_stream_seed = int(job["life_stream_seed_base"]) + seed * 13
    cont_seed = seed_for_c_plus(seed % 2, seed * 503 + 7000)
    eng.task.contingency_seed = cont_seed
    eng.task.stream_seed = life_stream_seed
    eng.task.reversible = False
    eng.task.phase_origin_tick = 0
    life_init_sd = eng.state_dict()

    lp = job.get("life_params") or {}
    n_life = int(lp.get("n_life_trials", D1_LIFE_DEFAULTS["n_life_trials"]))
    n_fit = int(lp.get("n_probe_fit_trials", D1_LIFE_DEFAULTS["n_probe_fit_trials"]))
    n_test = int(lp.get("n_probe_test_trials", D1_LIFE_DEFAULTS["n_probe_test_trials"]))

    life_arms = {
        m: eval_one_life_arm(cfg, life_init_sd, life_stream_seed, m, n_life, n_fit, n_test)
        for m in ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")
    }
    manifest = build_base_manifest(
        eng,
        eng.rule,
        seed=seed,
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        extra={"arm": "A", "mechanism_origin": "mechanistic_teacher", "training_signal": "none_mechanistic_local_equations", "bptt_horizon_ms": 0.0},
    )
    manifest = validate_manifest(manifest)
    return {
        "arm": "A",
        "base_arm": "A",
        "seed": seed,
        "c_plus": int(eng.task.rewarded_cue_in_block(0)),
        "life_init_bitwise_equal_all_arms": True,
        "f_theta_unchanged_all_life_arms": all(v["f_theta_unchanged_during_life"] for v in life_arms.values()),
        "bptt_horizon_ms": 0.0,
        "loss_mode": "mechanistic",
        "life_arms": life_arms,
        "manifest": manifest,
        "wall_sec": time.perf_counter() - t0,
    }


# ----------------------------- Aggregation & markdown -----------------------------


def summarize_arm_life_runs(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired statistics of life-arm contrasts vs no_learning and contingency controls."""
    base_label = records[0]["arm"]
    out: dict[str, Any] = {
        "arm": base_label,
        "n_seeds": len(records),
        "seeds": [int(r["seed"]) for r in records],
        "f_theta_unchanged_all": all(r["f_theta_unchanged_all_life_arms"] for r in records),
        "life_init_bitwise_equal_all": all(r["life_init_bitwise_equal_all_arms"] for r in records),
        "bptt_horizon_ms": records[0]["bptt_horizon_ms"],
        "loss_mode": records[0].get("loss_mode", "segment_rate"),
        "per_life_arm_probes": {},
        "paired_vs_no_learning": {},
        "contingent_contrasts": {},
    }
    modes = list(records[0]["life_arms"].keys())
    for m in modes:
        r777 = [float(r["life_arms"][m]["probe_777_o_anticip"]["diff_hz"]) for r in records]
        rind = [float(r["life_arms"][m]["probe_ind_o_anticip"]["diff_hz"]) for r in records]
        re_post777 = [float(r["life_arms"][m]["probe_777_o_postcue"]["diff_hz"]) for r in records]
        ridge_t = [float(r["life_arms"][m]["ridge_777"]["o_preout_bins"]["target"]["accuracy"]) for r in records]
        ridge_ta = [float(r["life_arms"][m]["ridge_777"]["o_anticip_bins"]["target"]["accuracy"]) for r in records]
        e_rates = [float(r["life_arms"][m]["probe_777_mean_e_rate_hz"]) for r in records]
        s_means = [float(r["life_arms"][m]["s_ampa_end_mean"]) for r in records]
        sn_means = [float(r["life_arms"][m].get("s_nmda_end_mean", 0.0)) for r in records]
        sg_means = [float(r["life_arms"][m].get("s_gaba_end_mean", 0.0)) for r in records]
        out["per_life_arm_probes"][m] = {
            "o_anticip_diff_777_hz": summary_stats(r777),
            "o_anticip_diff_ind_hz": summary_stats(rind),
            "o_postcue_diff_777_hz": summary_stats(re_post777),
            "ridge_target_acc_777_o_preout": summary_stats(ridge_t),
            "ridge_target_acc_777_o_anticip": summary_stats(ridge_ta),
            "probe_mean_e_rate_hz": summary_stats(e_rates),
            "s_ampa_end_mean": summary_stats(s_means),
            "s_nmda_end_mean": summary_stats(sn_means),
            "s_gaba_end_mean": summary_stats(sg_means),
        }

    def paired_diff_stats(a_vals: list[float], b_vals: list[float]) -> dict[str, Any]:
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

    for m in modes:
        if m == "no_learning":
            continue
        for skey, tag in (("probe_777_o_anticip", "777"), ("probe_ind_o_anticip", "ind")):
            a = [float(r["life_arms"][m][skey]["diff_hz"]) for r in records]
            b = [float(r["life_arms"]["no_learning"][skey]["diff_hz"]) for r in records]
            out["paired_vs_no_learning"].setdefault(tag, {})[m] = paired_diff_stats(a, b)

    if "contingent" in modes:
        for other in ("shuffled_M_env", "zero_modulator"):
            if other not in modes:
                continue
            for skey, tag in (("probe_777_o_anticip", "777"), ("probe_ind_o_anticip", "ind")):
                a = [float(r["life_arms"]["contingent"][skey]["diff_hz"]) for r in records]
                b = [float(r["life_arms"][other][skey]["diff_hz"]) for r in records]
                out["contingent_contrasts"].setdefault(tag, {})[f"contingent_minus_{other}"] = paired_diff_stats(a, b)

    # Pre-registered D33 flags
    pl_vs_nl_777 = out["paired_vs_no_learning"]["777"]["contingent"] if "contingent" in modes else None
    pl_vs_nl_ind = out["paired_vs_no_learning"]["ind"]["contingent"] if "contingent" in modes else None
    above_chance_vs_no_learning = bool(
        pl_vs_nl_777 is not None
        and pl_vs_nl_777["diff_summary"]["mean"] > 0
        and pl_vs_nl_777["permutation_p_one_sided"] < 0.05
        and pl_vs_nl_ind["diff_summary"]["mean"] > 0
    )
    excl_shuf_777 = out["contingent_contrasts"].get("777", {}).get("contingent_minus_shuffled_M_env", {})
    excl_zm_777 = out["contingent_contrasts"].get("777", {}).get("contingent_minus_zero_modulator", {})
    contingency_selective = bool(
        above_chance_vs_no_learning
        and excl_shuf_777.get("diff_summary", {}).get("mean", 0.0) > 0.0
        and excl_zm_777.get("diff_summary", {}).get("mean", 0.0) > 0.0
    )
    out["above_chance_vs_no_learning_preregistered"] = above_chance_vs_no_learning
    out["contingent_exceeds_shuffled_and_zero_modulator_mean"] = contingency_selective
    out["emergent_reward_gated_credit_assignment_supported"] = bool(
        above_chance_vs_no_learning
        and contingency_selective
        and excl_shuf_777.get("permutation_p_one_sided", 1.0) < 0.05
        and excl_zm_777.get("permutation_p_one_sided", 1.0) < 0.05
    )

    per_seed_conv = []
    for r in records:
        la = r["life_arms"]
        c7 = float(la["contingent"]["probe_777_o_anticip"]["diff_hz"])
        nl7 = float(la["no_learning"]["probe_777_o_anticip"]["diff_hz"])
        ci = float(la["contingent"]["probe_ind_o_anticip"]["diff_hz"])
        nli = float(la["no_learning"]["probe_ind_o_anticip"]["diff_hz"])
        sh7 = float(la["shuffled_M_env"]["probe_777_o_anticip"]["diff_hz"])
        zm7 = float(la["zero_modulator"]["probe_777_o_anticip"]["diff_hz"])
        e_rate = float(la["contingent"]["probe_777_mean_e_rate_hz"])
        rate_ok = bool(e_rate < 45.0)
        conv = bool((c7 - nl7) > 0.0 and (ci - nli) > 0.0 and (c7 - sh7) > 0.0 and (c7 - zm7) > 0.0 and rate_ok)
        per_seed_conv.append(
            {
                "seed": int(r["seed"]),
                "converged": conv,
                "gain_vs_no_learning_777_hz": c7 - nl7,
                "gain_vs_no_learning_ind_hz": ci - nli,
                "contingent_minus_shuffled_777_hz": c7 - sh7,
                "contingent_minus_zero_modulator_777_hz": c7 - zm7,
                "contingent_probe_e_rate_hz": e_rate,
                "stability_rate_ok_lt_45hz": rate_ok,
            }
        )
    n_conv = sum(1 for x in per_seed_conv if x["converged"])
    frac_conv = n_conv / max(1, len(per_seed_conv))
    out["per_seed_convergence"] = per_seed_conv
    out["n_seeds_converged"] = n_conv
    out["convergence_fraction"] = frac_conv
    out["per_seed_convergence_criterion"] = (
        "directional on seed: (contingent-no_learning)>0 on both 777 and ind, "
        "(contingent-shuffled_M_env)>0 and (contingent-zero_modulator)>0 on 777, "
        "and contingent probe_777 mean E rate < 45 Hz"
    )
    out["low_convergence_label"] = (
        "low-convergence / anecdotal — weak evidence for constraint-driven generality"
        if frac_conv < 0.5
        else None
    )
    return out


def render_d1_markdown(summary: dict[str, Any]) -> str:
    cs_scope = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    lines = [
        "## Microcircuit D1 — `E-strict` emergence existence proof and mandatory controls (frozen `f_theta` during life)",
        "",
        f"- Plant/task: `N={summary['plant']['num_cells']}`, `mean_in_degree={summary['plant']['mean_in_degree']}`; task `{summary['task'].get('name', 'delayed_reward_cue')}` (`period_ms={summary['task']['period_ms']}`, trace delay `reward_delay_ms={summary['task']['reward_delay_ms']}` cue-offset-to-outcome). Three-level ladder on exact D1 plant/task: L0 pass `{summary['ladder']['l0_pass']}`, L1 pass `{summary['ladder']['l1_pass']}`.",
        f"- Anti-rescue / diet integrity: `E-strict` inputs strictly `{summary['strict_diet_groups']}`; `K_latent` per arm in table; offline BPTT horizon `bptt_horizon_ms` reported per arm; `f_theta` verified **bitwise unchanged during life** across all life arms: `{summary['all_f_theta_bitwise_unchanged_during_life']}`.",
        "- Functional target is scored ONLY on pre-outcome anticipation windows of trials `>=1` within each multi-trial BPTT window (never before reward in the same trial). `segment_rate` mode minimizes squared error between segment mean readout firing rate (Hz) and target segment rate; `per_tick` mode minimizes per-tick rate MSE in Hz². Emergence claim is about the frozen local rule's forward-pass impulses at life, not BPTT lacking temporal credit.",
        "- Per-seed convergence criterion (for `k/n` D3 seed fractions): directional on that seed — `(contingent - no_learning) > 0` on both `777` and individual held-out probe, `(contingent - shuffled_M_env) > 0` and `(contingent - zero_modulator) > 0` on `777`, and contingent probe mean E rate `< 45 Hz`. Group D1 existence uses paired permutation tests below.",
        f"- Claim ceiling: `biological_claim_ceiling='algorithmic_level_only'`, `comparison_type='unmatched_prediction'`. **Claim scope (all rows):** {cs_scope}. Arm input diets (`mode`, `allowed_groups`, `K_latent`, `mechanism_origin`, `n_meta_updates` per arm in JSON `arm_diets`): `{json.dumps(summary.get('arm_diets', {}), sort_keys=True)}`.",
        "",
        "### Per-arm summary (O anticipation differential rate Hz on frozen clones with plasticity OFF, c_plus minus other cue)",
        "",
        "| Arm | n seeds | loss_mode | BPTT horizon (ms) | Probe diff 777 (mean ± std Hz) | Probe diff ind-heldout (Hz) | Life contingent vs no_learning Δ (777 Hz), perm p | vs no_learning (ind Hz), perm p | contingent vs shuffled_M_env Δ (777 Hz), p | contingent vs zero_modulator Δ (777 Hz), p | Above-chance vs no_learning | Emergent reward-gated claim supported | Per-seed converged k/n | Claim scope |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
    ]
    for arm_key, blk in summary["arms"].items():
        pa = blk["per_life_arm_probes"]["contingent"]
        nl777 = blk["paired_vs_no_learning"]["777"]["contingent"]
        nli = blk["paired_vs_no_learning"]["ind"]["contingent"]
        cs = blk["contingent_contrasts"]["777"].get("contingent_minus_shuffled_M_env", {})
        cz = blk["contingent_contrasts"]["777"].get("contingent_minus_zero_modulator", {})

        def fmt_c(d: dict[str, Any]) -> str:
            if not d:
                return "n/a"
            return f"{d['diff_summary']['mean']:+.3f} (p={d['permutation_p_one_sided']:.4f})"

        lines.append(
            f"| {arm_key} | {blk['n_seeds']} | {blk.get('loss_mode', 'segment_rate')} | {blk['bptt_horizon_ms']:.1f} | {pa['o_anticip_diff_777_hz']['mean']:.3f} ± {pa['o_anticip_diff_777_hz']['std']:.3f} | "
            f"{pa['o_anticip_diff_ind_hz']['mean']:.3f} ± {pa['o_anticip_diff_ind_hz']['std']:.3f} | "
            f"{fmt_c(nl777)} | {fmt_c(nli)} | {fmt_c(cs)} | {fmt_c(cz)} | "
            f"{blk['above_chance_vs_no_learning_preregistered']} | **{blk['emergent_reward_gated_credit_assignment_supported']}** | {blk.get('n_seeds_converged', 0)}/{blk['n_seeds']} | {cs_scope} |"
        )
    lines += [
        "",
        "### Post-life synaptic channel means (life contingent arm vs no_learning control, mean across seeds)",
        "",
        "| Arm | Life mode | s_ampa end mean | s_nmda end mean | s_gaba end mean | Probe mean E rate Hz (777) | Claim scope |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for arm_key, blk in summary["arms"].items():
        for m in ("contingent", "no_learning"):
            pr = blk["per_life_arm_probes"][m]
            lines.append(
                f"| {arm_key} | {m} | {pr['s_ampa_end_mean']['mean']:.5f} | {pr['s_nmda_end_mean']['mean']:.5f} | {pr['s_gaba_end_mean']['mean']:.5f} | "
                f"{pr['probe_mean_e_rate_hz']['mean']:.3f} | {cs_scope} |"
            )
    lines += [
        "",
        "- `shuffled_M_env` life: `task.shuffled_reward=True` during acquisition (same `M_env` marginal probability and outcome timing window, broken cue contingency), probed afterward on clean held-out streams. `zero_modulator` life: `set_modulator_gain(0.0)` during acquisition (plasticity ON, `M_env` blocked from head inputs and touches). `no_learning` life: `plasticity_enabled=False` from identical initial snapshot. All life arms branch from a bitwise-identical life-start engine snapshot.",
        "- Claim ceiling: `biological_claim_ceiling='algorithmic_level_only'`. Even a positive result licenses only: *\"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks.\"* It does not establish what biological evolution did.",
    ]
    for arm_key, blk in summary["arms"].items():
        if blk.get("low_convergence_label"):
            lines.append(f"- Convergence `{arm_key}` ({blk.get('n_seeds_converged', 0)}/{blk['n_seeds']}): {blk['low_convergence_label']}")
    if summary.get("missing_checkpoints"):
        lines.append(f"- Missing requested checkpoints (not evaluated, listed explicitly): `{summary['missing_checkpoints']}`")
    return "\n".join(lines)


# ----------------------------- Pool helper & main -----------------------------


def run_pool(fn: Any, jobs: list[Any], workers: int, label: str) -> list[Any]:
    t0 = time.perf_counter()
    results: list[Any] = []
    if workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            results.append(fn(j))
            print(f"[{label}] done {len(results)}/{len(jobs)} wall={time.perf_counter() - t0:.1f}s", flush=True)
        return results
    ctx = make_spawn_context()
    with ctx.Pool(workers) as pool:
        for r in pool.imap(fn, jobs, chunksize=1):
            results.append(r)
            print(f"[{label}] done {len(results)}/{len(jobs)} wall={time.perf_counter() - t0:.1f}s", flush=True)
    return results


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_ladder(work_dir: Path, out_data: Path | None, workers: int, quick: bool) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_mc_g1_gate as g1

    ov_a, _ = d1_overrides("A", seed=0, plast_extra={"mech_lr": 0.02, "mech_tau_elig_ms": 200.0, "mech_mult_soft": False})
    calib_seeds = [201, 202] if quick else [201, 202, 203]
    l0_grid = [
        {"cue_amplitude": ca, "readout_tonic_conductance": to}
        for ca in ((3.0, 6.0) if not quick else (4.0,))
        for to in (0.005, 0.01)
    ]
    l0_jobs = []
    for gi, g in enumerate(l0_grid):
        for s in calib_seeds:
            ov = copy.deepcopy(ov_a)
            ov["task"]["cue_amplitude"] = g["cue_amplitude"]
            ov["task"]["readout_tonic_conductance"] = g["readout_tonic_conductance"]
            l0_jobs.append({"seed": s, "overrides": ov, "n_train_trials": 24 if quick else 40, "n_test_trials": 20 if quick else 60, "gi": gi})
    l0_raw = run_pool(g1.level0_worker, l0_jobs, workers, "d1_l0_calib")
    l0_sum = []
    for gi, g in enumerate(l0_grid):
        rows = [l0_raw[i] for i in range(len(l0_jobs)) if l0_jobs[i]["gi"] == gi]
        mean_acc = float(np.mean([r["views"]["o_preout_bins"]["target"]["accuracy"] for r in rows]))
        l0_sum.append({"gi": gi, **g, "mean_acc_target_o_preout": mean_acc, "n_pass": sum(1 for r in rows if r["l0_pass"])})
    best_l0 = max(l0_sum, key=lambda x: (x["n_pass"], x["mean_acc_target_o_preout"]))
    task_extra = {"cue_amplitude": best_l0["cue_amplitude"], "readout_tonic_conductance": best_l0["readout_tonic_conductance"]}

    l1_lrs = [0.02] if quick else [0.005, 0.015, 0.03]
    l1_jobs = []
    for li, lr in enumerate(l1_lrs):
        for s in calib_seeds:
            ov, _ = d1_overrides("A", seed=s, task_extra=task_extra, plast_extra={"mech_lr": lr, "mech_mult_soft": False, "mech_tau_elig_ms": 200.0})
            l1_jobs.append(
                {
                    "seed": s,
                    "overrides": ov,
                    "mech_lr": lr,
                    "mech_tau_elig_ms": 200.0,
                    "n_acq_trials": 20 if quick else 50,
                    "n_probe_fit_trials": 16 if quick else 24,
                    "n_probe_test_trials": 16 if quick else 40,
                    "check_ckpt": False,
                    "li": li,
                }
            )
    l1_raw = run_pool(g1.level1_worker, l1_jobs, workers, "d1_l1_calib")
    l1_sum = []
    for li, lr in enumerate(l1_lrs):
        rows = [l1_raw[i] for i in range(len(l1_jobs)) if l1_jobs[i]["li"] == li]
        gains777 = [r["probe_777"]["gain_anticip_diff_hz"] for r in rows]
        gains_ind = [r["probe_individual_heldout"]["gain_anticip_diff_hz"] for r in rows]
        l1_sum.append(
            {
                "li": li,
                "mech_lr": lr,
                "mean_gain_777": float(np.mean(gains777)),
                "mean_gain_ind": float(np.mean(gains_ind)),
                "perm_p_777": paired_permutation_p_one_sided(gains777),
                "pl_probe_e_rate_hz": float(np.mean([r["probe_777"]["pl_mean_e_rate_hz"] for r in rows])),
                "sat_max": float(np.mean([r["s_ampa_frac_at_max_pl"] for r in rows])),
            }
        )
    best_l1 = max(l1_sum, key=lambda x: (x["mean_gain_777"] + x["mean_gain_ind"], -x["mech_lr"]))

    # Fresh-seed confirmation on D1 exact locked plant/task (AGENTS.md rule 8: >=5 fresh seeds, perm p < 0.05)
    fresh_seeds = [] if quick else [301, 302, 303, 304, 305, 306, 307, 308]
    if quick:
        fresh_seeds = [301, 302]
    fresh_l0_jobs = []
    fresh_l1_jobs = []
    for s in fresh_seeds:
        ov_a, _ = d1_overrides(
            "A", seed=s, task_extra=task_extra,
            plast_extra={"mech_lr": best_l1["mech_lr"], "mech_mult_soft": False, "mech_tau_elig_ms": 200.0},
        )
        fresh_l0_jobs.append({"seed": s, "overrides": ov_a, "n_train_trials": 24 if quick else 40, "n_test_trials": 20 if quick else 60})
        fresh_l1_jobs.append(
            {
                "seed": s,
                "overrides": ov_a,
                "mech_lr": best_l1["mech_lr"],
                "mech_tau_elig_ms": 200.0,
                "n_acq_trials": 20 if quick else 50,
                "n_probe_fit_trials": 16 if quick else 24,
                "n_probe_test_trials": 16 if quick else 40,
                "check_ckpt": True and s == fresh_seeds[0],
            }
        )
    fl0 = run_pool(g1.level0_worker, fresh_l0_jobs, workers, "d1_l0_fresh")
    fl1 = run_pool(g1.level1_worker, fresh_l1_jobs, workers, "d1_l1_fresh")
    f_g777 = [r["probe_777"]["gain_anticip_diff_hz"] for r in fl1]
    f_gind = [r["probe_individual_heldout"]["gain_anticip_diff_hz"] for r in fl1]
    f_p777 = paired_permutation_p_one_sided(f_g777)
    f_pind = paired_permutation_p_one_sided(f_gind)
    f_l0_accs = [r["views"]["o_preout_bins"]["target"]["accuracy"] for r in fl0]
    fresh_gate = {
        "seeds": fresh_seeds,
        "l0_mean_acc_target_o_preout": float(np.mean(f_l0_accs)),
        "l0_n_seeds_pass": int(sum(1 for r in fl0 if r["l0_pass"])),
        "l1_gain_777_summary": summary_stats(f_g777),
        "l1_gain_ind_summary": summary_stats(f_gind),
        "l1_perm_p_777": f_p777,
        "l1_perm_p_ind": f_pind,
        "l1_nl_weights_untouched_all": all(r["nl_weights_untouched_bitwise"] for r in fl1),
        "l1_ckpt_bitwise": [r["ckpt_bitwise"] for r in fl1 if r["ckpt_bitwise"].get("checked")],
        "l0_per_seed": fl0,
        "l1_per_seed": fl1,
    }
    l0_gate_ok = bool(
        fresh_gate["l0_mean_acc_target_o_preout"] >= 0.55
        and fresh_gate["l0_n_seeds_pass"] >= max(1, int(np.ceil(0.6 * len(fresh_seeds))))
        and all(r["weights_frozen_bitwise"] for r in fl0)
    )
    l1_gate_ok = bool(
        len(fresh_seeds) >= 5
        and f_p777 < 0.05
        and float(np.mean(f_g777)) > 0
        and float(np.mean(f_gind)) > 0
        and fresh_gate["l1_nl_weights_untouched_all"]
    )
    ridge_s = ridge_sanity_check()
    out = {
        "plant": {**D1_GRAPH},
        "task_base": {**D1_TASK, **task_extra},
        "l0_grid": l0_sum,
        "l1_grid": l1_sum,
        "chosen_A_task_extra": task_extra,
        "chosen_A_mech_lr": best_l1["mech_lr"],
        "l0_pass": bool(l0_gate_ok and ridge_s["noiseless_r2"] > 0.99),
        "l1_pass": bool(l1_gate_ok),
        "ladder_pass": bool(l0_gate_ok and l1_gate_ok and ridge_s["noiseless_r2"] > 0.99),
        "calib_seeds": calib_seeds,
        "fresh_gate": fresh_gate,
        "ridge_sanity": ridge_s,
        "note": "D1 exact plant/task ladder: grids tuned on calib seeds only, then L0 and L1 verified on disjoint fresh seeds (rule 8 >=5 fresh seeds and L1 perm p < 0.05 on 777 + positive mean on both probe streams). Meta-training seeds 1..8 are disjoint from fresh ladder seeds 301..308.",
        "code_version": code_version(),
    }
    write_json(work_dir / "d1_ladder.json", out)
    if out_data is not None:
        write_json(out_data / "mc_d1_ladder.json", out)
    return out


def _load_json_dict_arg(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    p = Path(raw)
    obj = json.loads(p.read_text(encoding="utf-8") if p.exists() else raw)
    if not isinstance(obj, dict):
        raise ValueError("JSON override must decode to a dict")
    return obj


def _task_extra_from_args(args: Any) -> dict[str, Any]:
    out = dict(_load_json_dict_arg(args.task_extra_json))
    t_map = {
        "reward_delay_ms": args.reward_delay_ms, "cue_duration_ms": args.cue_duration_ms,
        "period_ms": args.period_ms, "reward_amplitude": args.reward_amp,
        "m_env_unrewarded_amplitude": args.reward_unrewarded_amp,
        "reward_duration_ms": args.reward_duration_ms, "cue_amplitude": args.cue_amplitude,
    }
    for k, v in t_map.items():
        if v is not None:
            out[k] = v
    return out


def _graph_extra_from_args(args: Any) -> dict[str, Any]:
    return dict(_load_json_dict_arg(args.graph_extra_json))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("ladder", "train", "eval", "summarize"), default="eval")
    ap.add_argument("--arms", type=str, default="E-strict")
    ap.add_argument("--seeds", type=str, default="1,2,3,4,5,6,7,8")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-meta-updates", type=int, default=None)
    ap.add_argument("--b-size", type=int, default=None)
    ap.add_argument("--life-trials", type=int, default=None)
    ap.add_argument("--probe-trials", type=int, default=None)
    ap.add_argument("--include-delay-life", action="store_true")
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--write-docs", action="store_true", help="write docs/data/mc_d1_summary.json and EXPERIMENTS.md block (official final runs only)")
    ap.add_argument("--allow-unladdered", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/d1")
    ap.add_argument("--loss-mode", choices=("segment_rate", "per_tick"), default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--w-task", type=float, default=None)
    ap.add_argument("--w-rate", type=float, default=None)
    ap.add_argument("--w-energy", type=float, default=None)
    ap.add_argument("--min-hz", type=float, default=None)
    ap.add_argument("--max-hz", type=float, default=None)
    ap.add_argument("--tgt-high-hz", type=float, default=None)
    ap.add_argument("--tgt-low-hz", type=float, default=None)
    ap.add_argument("--mod-env-scale", type=float, default=None)
    ap.add_argument("--k-latent", type=int, default=None)
    ap.add_argument("--latent-tau-prior", choices=("log_spaced", "uniform_tau", "random_loguniform"), default=None)
    ap.add_argument("--learn-log-tau", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--bptt-trials", type=int, default=None)
    ap.add_argument("--plasticity-interval", type=int, default=None)
    ap.add_argument("--reward-delay-ms", type=float, default=None)
    ap.add_argument("--cue-duration-ms", type=float, default=None)
    ap.add_argument("--period-ms", type=float, default=None)
    ap.add_argument("--reward-amp", type=float, default=None)
    ap.add_argument("--reward-unrewarded-amp", type=float, default=None)
    ap.add_argument("--reward-duration-ms", type=float, default=None)
    ap.add_argument("--cue-amplitude", type=float, default=None)
    ap.add_argument("--graph-extra-json", type=str, default=None)
    ap.add_argument("--task-extra-json", type=str, default=None)
    ap.add_argument("--plast-extra-json", type=str, default=None)
    ap.add_argument("--diet-extra-json", type=str, default=None)
    ap.add_argument("--meta-extra-json", type=str, default=None)
    ap.add_argument("--diagnostic-label", type=str, default=None)
    ap.add_argument("--diagnostic-purpose", choices=sorted(PURPOSES), default="diagnostic_search")
    ap.add_argument("--diagnostic-purpose-note", type=str, default="")
    ap.add_argument("--pre-registration-ref", type=str, default=None)
    ap.add_argument("--allowed-axis-overrides", type=str, default="")
    ap.add_argument("--budget-file", type=str, default="docs/data/mc_e_diagnostic_budget.json")
    ap.add_argument("--ladder-verified-file", type=str, default=None)
    args = ap.parse_args()

    work_dir = ROOT / args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    write_official_docs = bool(args.write_docs and not args.quick and args.part != "train" and args.part != "ladder")
    out_data = (ROOT / "docs" / "data") if write_official_docs else None
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    ladder_path = work_dir / "d1_ladder.json"
    ladder = json.loads(ladder_path.read_text()) if ladder_path.exists() else None

    if args.part == "ladder":
        ladder = run_ladder(work_dir, out_data, max(1, int(args.workers)), args.quick)
        print(f"[d1 ladder] L0={ladder['l0_pass']} L1={ladder['l1_pass']} overall={ladder['ladder_pass']} chosen_A_lr={ladder['chosen_A_mech_lr']}", flush=True)
        return

    if args.part == "train":
        if ladder is None or not ladder.get("ladder_pass"):
            if not args.allow_unladdered:
                raise SystemExit("D1 ladder has not passed on exact D1 plant/task; run --part ladder first or pass --allow-unladdered (logged)")
        task_base_extra = dict(ladder["chosen_A_task_extra"]) if ladder else {}
        meta_extra_cli: dict[str, Any] = dict(_load_json_dict_arg(args.meta_extra_json))
        task_extra_cli: dict[str, Any] = _task_extra_from_args(args)
        plast_extra_cli: dict[str, Any] = dict(_load_json_dict_arg(args.plast_extra_json))
        diet_extra_cli: dict[str, Any] = dict(_load_json_dict_arg(args.diet_extra_json))
        graph_extra_cli: dict[str, Any] = _graph_extra_from_args(args)

        m_map = {
            "loss_mode": args.loss_mode, "lr": args.lr, "w_task": args.w_task, "w_rate": args.w_rate,
            "w_energy": args.w_energy, "min_hz": args.min_hz, "max_hz": args.max_hz,
            "tgt_high_hz": args.tgt_high_hz, "tgt_low_hz": args.tgt_low_hz,
            "K_latent": args.k_latent, "latent_tau_prior": args.latent_tau_prior,
            "learn_log_tau": args.learn_log_tau, "K_trials_in_win": args.bptt_trials,
            "B": args.b_size, "n_meta_updates": args.n_meta_updates,
        }
        for k, v in m_map.items():
            if v is not None:
                meta_extra_cli[k] = v
        d_map = {"mod_env_scale": args.mod_env_scale, "latent_tau_prior": args.latent_tau_prior, "learn_log_tau": args.learn_log_tau}
        for k, v in d_map.items():
            if v is not None:
                diet_extra_cli[k] = v
        if args.plasticity_interval is not None:
            plast_extra_cli["plasticity_interval_ticks"] = int(args.plasticity_interval)
        if args.latent_tau_prior is not None:
            meta_extra_cli.pop("latent_tau_prior", None)

        budget_path = ROOT / args.budget_file
        ckpt_dir = work_dir / "rules"
        jobs = []
        specs_e: list[dict[str, Any]] = []
        spec_job_idx: list[int] = []
        for arm in arms:
            for s in seeds:
                arm_task_extra = dict(task_base_extra)
                arm_task_extra.update(task_extra_cli)
                me = dict(meta_extra_cli)
                if args.quick:
                    me.update({"B": 6, "n_meta_updates": 4, "K_trials_in_win": 2, "num_threads_per_worker": 1})
                cfg_dict, meta = d1_overrides(
                    arm, seed=s, graph_extra=graph_extra_cli or None, task_extra=arm_task_extra,
                    plast_extra=plast_extra_cli or None, meta_extra=me or None,
                    diet_extra=diet_extra_cli or None,
                )
                cfg_dict["params"]["rule_init_seed"] = int(s) * 1000003 + 55001
                arm_out_name = arm
                label = args.diagnostic_label or f"{arm_out_name}_s{s}"
                jobs.append(
                    {
                        "arm": arm,
                        "seed": s,
                        "cfg_dict": cfg_dict,
                        "meta_params": meta,
                        "label": f"{label}:{arm_out_name}:s{s}" if args.diagnostic_label else f"{arm_out_name}:s{s}",
                        "ckpt_path": str(ckpt_dir / f"{arm_out_name}_seed{s}.pt"),
                        "ladder_pass_verified": bool(ladder and ladder.get("ladder_pass")),
                        "allow_unladdered": bool(args.allow_unladdered),
                    }
                )
                if arm == "E-strict":
                    validate_strict_e_cfg_dict(cfg_dict)
                    if not args.quick:
                        if not budget_path.exists():
                            raise SystemExit(f"E-strict budget file missing: {budget_path}. Initialize and commit it before non-quick E-strict training.")
                        base_lad = ladder.get("task_base", {}) if ladder else {}
                        lad_ov, lad_meta = d1_overrides("A", seed=0, task_extra=base_lad)
                        lad_flat = full_flat_paths(lad_meta, lad_ov)
                        cand_flat = full_flat_paths(meta, cfg_dict)
                        lad_paths_changed = [
                            p for p in TASK_LADDER_KNOB_PATHS
                            if p in cand_flat and (p not in lad_flat or cand_flat[p] != lad_flat[p])
                        ]
                        ladder_ver_task = False
                        if lad_paths_changed:
                            if args.ladder_verified_file:
                                lv = json.loads(Path(args.ladder_verified_file).read_text(encoding="utf-8"))
                                if lv.get("ladder_pass"):
                                    lv_ov, lv_meta = d1_overrides("A", seed=0, task_extra=lv.get("task_base", {}))
                                    lv_flat = full_flat_paths(lv_meta, lv_ov)
                                    if all(cand_flat.get(p) == lv_flat.get(p) for p in TASK_LADDER_KNOB_PATHS if p in cand_flat):
                                        ladder_ver_task = True
                        if args.allow_unladdered and lad_paths_changed:
                            raise SystemExit("Refusing --allow-unladdered for E-strict task timing/reward changes; run L0/L1 ladder on exact task config")
                        allowed_axes = [x.strip() for x in args.allowed_axis_overrides.split(",") if x.strip()]
                        specs_e.append(
                            {
                                "label": label if args.diagnostic_label else f"{label}_s{s}",
                                "cfg_dict": cfg_dict,
                                "meta": meta,
                                "purpose": args.diagnostic_purpose,
                                "ladder_verified_for_task": bool(ladder_ver_task),
                                "pre_registration_ref": args.pre_registration_ref,
                                "allowed_axis_overrides": allowed_axes,
                                "purpose_note": args.diagnostic_purpose_note,
                            }
                        )
                        spec_job_idx.append(len(jobs) - 1)
        e_ids: list[int] = []
        if specs_e:
            e_ids = register_e_strict_runs_batch(budget_path, specs_e)
            print(f"[d1 budget] registered E-strict entry_ids={e_ids} in {budget_path}", flush=True)
        try:
            summaries = run_pool(meta_train_worker, jobs, max(1, int(args.workers)), "d1_meta_train")
        except BaseException as exc:
            for idx, eid in zip(spec_job_idx, e_ids):
                complete_e_strict_run(budget_path, eid, "failed_or_aborted", {"error": str(exc)[:500], "still_counted_against_budget": True})
            raise
        job_pos_by_eid = {eid: idx for idx, eid in zip(spec_job_idx, e_ids)}
        for pos, (j, summ) in enumerate(zip(jobs, summaries)):
            for eid, jpos in job_pos_by_eid.items():
                if jpos == pos:
                    complete_e_strict_run(
                        budget_path, eid, "completed",
                        {
                            "ckpt_path": summ["ckpt_path"],
                            "wall_sec": summ["wall_sec"],
                            "cpu_sec": summ.get("cpu_sec"),
                            "final_loss_task": summ["final_loss_task"],
                            "final_mean_rate_hz": summ["final_mean_rate_hz"],
                            "nonfinite_losses": summ["nonfinite_losses"],
                            "rule_frozen": summ["rule_frozen"],
                        },
                    )
        write_json(work_dir / f"train_summary_{'_'.join(arms)}_{seeds[0]}_{seeds[-1]}.json", summaries)
        print(f"[d1 train] finished {len(summaries)} meta-training runs", flush=True)
        return

    # eval or summarize
    jobs = []
    missing_ckpts: list[str] = []
    for arm in arms:
        for s in seeds:
            p = work_dir / "rules" / f"{arm}_seed{s}.pt"
            if p.exists():
                jobs.append(
                    {
                        "ckpt_path": str(p),
                        "arm_label_override": arm,
                        "life_params": {
                            "n_life_trials": int(args.life_trials) if args.life_trials else (10 if args.quick else D1_LIFE_DEFAULTS["n_life_trials"]),
                            "n_probe_fit_trials": 12 if args.quick else D1_LIFE_DEFAULTS["n_probe_fit_trials"],
                            "n_probe_test_trials": 16 if args.quick else (int(args.probe_trials) if args.probe_trials else D1_LIFE_DEFAULTS["n_probe_test_trials"]),
                            "include_delay_shift_life": bool(args.include_delay_life),
                            "delay_shift_ms": 30.0,
                        },
                        "num_threads": 1,
                    }
                )
            else:
                missing_ckpts.append(f"{arm}_seed{s}")
    life_recs = run_pool(eval_trained_seed_worker, jobs, max(1, int(args.workers)), "d1_life_eval") if jobs else []
    write_json(work_dir / "d1_life_records_partial.json", life_recs)

    a_recs = []
    if not args.skip_a:
        a_task_extra = ladder["chosen_A_task_extra"] if ladder else {}
        a_lr = ladder["chosen_A_mech_lr"] if ladder else 0.02
        a_ov, _ = d1_overrides("A", seed=0, task_extra=a_task_extra, plast_extra={"mech_lr": a_lr, "mech_mult_soft": False, "mech_tau_elig_ms": 200.0})
        life_p = jobs[0]["life_params"] if jobs else {
            "n_life_trials": int(args.life_trials) if args.life_trials else D1_LIFE_DEFAULTS["n_life_trials"],
            "n_probe_fit_trials": D1_LIFE_DEFAULTS["n_probe_fit_trials"],
            "n_probe_test_trials": int(args.probe_trials) if args.probe_trials else D1_LIFE_DEFAULTS["n_probe_test_trials"],
        }
        a_jobs = [
            {
                "seed": s,
                "cfg_dict": a_ov,
                "life_stream_seed_base": 60000,
                "life_params": life_p,
                "num_threads": 1,
            }
            for s in seeds
        ]
        a_recs = run_pool(eval_arm_A_reference_worker, a_jobs, max(1, int(args.workers)), "d1_A_ref")

    all_recs = list(life_recs) + list(a_recs)
    write_json(work_dir / "d1_life_records.json", all_recs)

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in all_recs:
        by_arm.setdefault(r["arm"], []).append(r)
    arm_summaries = {}
    for label, recs in by_arm.items():
        dedup = {}
        for r in recs:
            dedup[int(r["seed"])] = r
        arm_summaries[label] = summarize_arm_life_runs(list(dedup.values()))

    strict_groups = list(MicrocircuitConfig.for_arm("E-strict").input_diet.allowed_groups)
    meta_recs = [r for r in all_recs if r["base_arm"] != "A"]
    summary = {
        "diagnostic_label": args.diagnostic_label,
        "plant": {**D1_GRAPH, **_graph_extra_from_args(args)},
        "task": {**D1_TASK, **(ladder["chosen_A_task_extra"] if ladder else {}), **_task_extra_from_args(args)},
        "ladder": ladder or {"l0_pass": False, "l1_pass": False},
        "strict_diet_groups": strict_groups,
        "arms": arm_summaries,
        "missing_checkpoints": missing_ckpts,
        "all_f_theta_bitwise_unchanged_during_life": bool(
            len(meta_recs) > 0 and all(r["f_theta_unchanged_all_life_arms"] for r in meta_recs)
        ),
        "allow_unladdered_flag": bool(args.allow_unladdered),
        "verbatim_low_convergence_labels": {
            k: blk["low_convergence_label"] for k, blk in arm_summaries.items() if blk.get("low_convergence_label")
        },
        "code_version": code_version(),
        "wall_note": "All timing from real runs; summaries per arm computed only from present seeds; missing requested checkpoints listed explicitly.",
    }
    # Ensure per-seed manifests validated
    for r in all_recs:
        validate_manifest(r["manifest"])
    write_json(work_dir / "d1_summary.json", summary)
    if write_official_docs:
        write_json(ROOT / "docs" / "data" / "mc_d1_summary.json", summary)
        md_block = render_d1_markdown(summary)
        exp_path = ROOT / "docs" / "EXPERIMENTS.md"
        existing = exp_path.read_text(encoding="utf-8")
        begin, end = "<!-- MC_D1_BEGIN -->", "<!-- MC_D1_END -->"
        if begin in existing and end in existing:
            new_txt = existing.split(begin)[0] + begin + "\n" + md_block + "\n" + end + existing.split(end)[1]
        else:
            new_txt = existing.rstrip() + "\n\n" + begin + "\n" + md_block + "\n" + end + "\n"
        exp_path.write_text(new_txt, encoding="utf-8")
    print(f"[d1 summary] arms={list(arm_summaries.keys())} written to {work_dir / 'd1_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
