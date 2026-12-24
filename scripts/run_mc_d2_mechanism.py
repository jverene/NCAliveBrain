#!/usr/bin/env python3
"""D2 causal mechanism identification battery on meta-trained frozen-f_theta rules.

Parts (all branch-clone interventions only; canonical snapshots never mutated):
  lag        Blind per-channel lag coincidence decoding (blocked CV + circular-shift nulls).
  tau        Empirical latent impulse-response timescale tau_emp (grid+golden exp fit with
             bootstrap CI and R^2) and ridge weights of Delta-s on materialized e_lat channels.
  scramble   Scramble selectivity S_sel = L_delay - L_imm from populated mid-life branch point
             (permute and zero modes on each e_lat_k, s_ampa positive damage control, vs
             paired unperturbed clones and non-candidate latent control channels).
  prereg     Measure baseline Delta_50 reward-delay curve (unscaled tau), compute tau_emp on
             candidate channel, and write pre-registration JSON for scale_latent_decay
             (gamma in {0.5, 2.0}) with explicit direction/ratio band and censoring fallback.
             NEVER runs scale_latent_decay. Print SHA-256; agent commits & pushes JSON next.
  scale_sweep Run ONLY after verifying pre-registration JSON is byte-identical to the blob
             committed in git HEAD (git rev-parse HEAD:<path> == git hash-object <file>).
             Applies non-retroactive scale_latent_decay at life start on branch clones, runs
             delay-grid acquisition, estimates Delta_50 and CurveAUC_logD, evaluates predictions.
  menv       M_env timing interventions: reward-delay shift grid (via delay_reward) and
             outcome-window modulator blocking during life acquisition.

All evaluated with f_theta frozen (requires_grad False) and runtime forward passes only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.analysis import (
    blind_lag_decode,
    delta_50_from_curve,
    evaluate_scale_latent_decay_prediction,
    fit_exp_decay,
    scale_latent_decay_prediction,
    scramble_selectivity,
)
from ncalive_brain.microcircuit.config import MicrocircuitConfig, apply_mc_overrides
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import (
    PreOutcomeRecorder,
    paired_permutation_p_one_sided,
    probe_frozen_clone,
    summary_stats,
)
from ncalive_brain.microcircuit.interventions import scale_latent_decay, scramble_channel
from ncalive_brain.microcircuit.plasticity import apply_plasticity_at_tick
from ncalive_brain.microcircuit.provenance import build_base_manifest, validate_manifest
from ncalive_brain.microcircuit.tasks import create_task_for_engine

PREREG_REL_PATH = "docs/data/mc_d2_prereg_scale_latent_decay.json"
DEFAULT_DELAYS_MS = [20.0, 35.0, 65.0, 110.0, 170.0, 240.0]
DEFAULT_LAGS_MS = [1.0, 5.0, 20.0, 50.0, 100.0, 200.0, 500.0]


def _run_git(args: list[str], cwd: Path = ROOT) -> str:
    r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True)
    return r.stdout.strip()


def verify_file_committed_in_head(path: Path, repo_root: Path = ROOT) -> dict[str, Any]:
    """Cryptographic verification that current file bytes equal blob committed in git HEAD."""
    rel = str(path.resolve().relative_to(repo_root.resolve()))
    blob_head = _run_git(["rev-parse", f"HEAD:{rel}"], cwd=repo_root)
    blob_work = _run_git(["hash-object", str(path)], cwd=repo_root)
    last_commit = _run_git(["log", "-1", "--format=%H", "--", rel], cwd=repo_root)
    last_commit_ts = int(_run_git(["log", "-1", "--format=%ct", "--", rel], cwd=repo_root))
    return {
        "path": rel,
        "head_blob_sha1": blob_head,
        "work_blob_sha1": blob_work,
        "matches_head_blob": bool(blob_head == blob_work),
        "commit": last_commit,
        "commit_timestamp": last_commit_ts,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_base_from_ckpt(ckpt_path: str, task_overrides: dict[str, Any] | None = None) -> tuple[MicrocircuitEngine, dict[str, Any]]:
    ckpt = load_checkpoint_file(ckpt_path, map_location="cpu")
    cfg = MicrocircuitConfig.from_dict(ckpt["cfg_dict"])
    if task_overrides:
        cfg = apply_mc_overrides(cfg, {"task": task_overrides})
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.load_state_dict(ckpt["life_init_engine_sd"])
    # Re-apply explicit task overrides after loading snapshot task state (which carries old timing fields)
    if task_overrides:
        for k, v in task_overrides.items():
            setattr(eng.task.cfg, k, v)
        if "extra_reward_delay_ms" in task_overrides:
            eng.task.extra_reward_delay_ms = float(task_overrides["extra_reward_delay_ms"])
        eng.task._compute_schedule()
    eng.rule.set_frozen(True)
    eng.rule.training_signal = ckpt.get("training_signal", eng.rule.training_signal)
    eng.task.phase_origin_tick = eng.tick
    return eng, ckpt


def set_task_reward_delay_ms(eng: MicrocircuitEngine, delay_ms: float) -> None:
    t = eng.task
    t.cfg.reward_delay_ms = float(delay_ms)
    base_min_period_ms = float(t.cfg.sensory_delay_ms + t.cfg.cue_duration_ms + delay_ms + t.cfg.reward_duration_ms + 30.0)
    if base_min_period_ms > float(t.cfg.period_ms):
        t.cfg.period_ms = float(np.ceil(base_min_period_ms / 10.0) * 10.0)
    t.extra_reward_delay_ms = 0.0
    t._compute_schedule()


def run_lag_for_seed(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seed = int(job["seed"])
    eng, ckpt = load_base_from_ckpt(job["ckpt_path"])
    cl = eng.clone()
    cl.plasticity_enabled = True  # forward-pass local trace updates active so e_lat evolves
    cl.rule.set_frozen(True)
    probe_stream = int(job.get("stream_seed", 91000 + seed))
    cl.task.stream_seed = probe_stream
    cl.task.phase_origin_tick = cl.tick

    K_lat = len(cl.reg.latent_indices)
    lat_cols = cl.reg.latent_indices
    rng = np.random.default_rng(int(job.get("select_seed", 4242)))
    M_syn = min(int(job.get("n_synapses", 48)), int(cl.E))
    eids = torch.tensor(np.sort(rng.choice(int(cl.E), size=M_syn, replace=False)), dtype=torch.long)
    delays_e = cl.topo.edge_delay[eids].cpu().numpy()
    src_e = cl.topo.edge_src[eids]
    dst_e = cl.topo.edge_dst[eids]
    src_np = src_e.cpu().numpy()
    dst_np = dst_e.cpu().numpy()
    L = int(cl.state.spike_ring.shape[1])
    dt_ms = float(cl.cfg.plant.dt_ms)

    T_obs = int(job.get("T_obs_ticks", 6000))
    z_rec = np.zeros((T_obs, M_syn, K_lat), dtype=np.float32)
    pre_rec = np.zeros((T_obs, M_syn), dtype=np.float32)
    post_rec = np.zeros((T_obs, M_syn), dtype=np.float32)

    with torch.no_grad():
        for t in range(T_obs):
            t_tick = cl.tick
            spk = cl.step_one()
            st = cl.state
            elapsed_ms = (int(t_tick) - st.edge_last_t[0, eids]).to(st.dtype) * st.dt_ms
            rates = st.effective_decay_rates()[lat_cols]
            mat_lat = st.edge_ch[0, eids][:, lat_cols] * torch.exp(-elapsed_ms.unsqueeze(-1) * rates.view(1, -1))
            z_rec[t] = mat_lat.cpu().numpy()
            t_idx = (t_tick - torch.tensor(delays_e, dtype=torch.long, device=cl.device)) % L
            pre_ev = (st.spike_ring[0, t_idx, src_e] > 0.5).float()
            pre_rec[t] = pre_ev.cpu().numpy()
            post_rec[t] = spk[0, dst_e].detach().float().cpu().numpy()

    lags_ms = job.get("lags_ms") or DEFAULT_LAGS_MS
    n_null = int(job.get("n_null", 10))
    per_channel: dict[str, Any] = []
    for k in range(K_lat):
        syn_results_off0 = []
        syn_results_off10 = []
        for m in range(M_syn):
            syn_results_off0.append(
                blind_lag_decode(
                    z_rec[:, m, k], pre_rec[:, m], post_rec[:, m],
                    lags_ms=lags_ms, dt_ms=dt_ms, offset_ms=0.0, n_null=n_null, seed=seed * 100 + k * 7 + m,
                    block_ms=150.0,
                )
            )
            syn_results_off10.append(
                blind_lag_decode(
                    z_rec[:, m, k], pre_rec[:, m], post_rec[:, m],
                    lags_ms=lags_ms, dt_ms=dt_ms, offset_ms=10.0, n_null=n_null, seed=seed * 100 + k * 13 + m + 3,
                    block_ms=150.0,
                )
            )

        def summarize_lag_set(rs: list[dict[str, Any]]) -> dict[str, Any]:
            per_l = []
            for li, lag in enumerate(lags_ms):
                per_l.append(
                    {
                        "lag_ms": float(lag),
                        "mean_auc": float(np.mean([r["per_lag"][li]["auc"] for r in rs])),
                        "mean_r2": float(np.mean([r["per_lag"][li]["r2"] for r in rs])),
                        "frac_syn_above_null95": float(np.mean([1.0 if r["per_lag"][li]["above_null95"] else 0.0 for r in rs])),
                    }
                )
            return {
                "per_lag": per_l,
                "frac_syn_any_lag_above_null95": float(np.mean([1.0 if r["any_lag_above_null95"] else 0.0 for r in rs])),
                "max_mean_auc_across_lags": max(x["mean_auc"] for x in per_l),
                "best_mean_lag_ms": max(per_l, key=lambda x: x["mean_auc"])["lag_ms"],
            }

        per_channel.append(
            {
                "channel": f"e_lat_{k}",
                "tau_base_ms_init": float(cl.state.tau_base_ms[k].item()),
                "sync_lag_offset0": summarize_lag_set(syn_results_off0),
                "causal_lag_sep10ms": summarize_lag_set(syn_results_off10),
            }
        )

    return {
        "seed": seed,
        "probe_stream_seed": probe_stream,
        "M_syn": M_syn,
        "T_obs": T_obs,
        "per_channel": per_channel,
        "wall_sec": time.perf_counter() - t0,
    }


def _direct_lazy_touch(st: Any, rule: Any, t: int, pre_val: float, post_val: float, m_val: float, mod_gain: float = 1.0) -> None:
    """Apply exact lazy impulse at tick t on all E synapses of clone with explicit event/mod values.

    Executes the exact lazy equations of apply_plasticity_at_tick on pair set (b=0, all e)
    without ring-wraparound ambiguity: materialize stored rows from edge_last_t under current
    effective decay rates, compute local impulse via rule.compute_delta_pairs, commit at t.
    """
    E = int(st.E)
    b_idx = torch.zeros(E, dtype=torch.long, device=st.device)
    e_pair = torch.arange(E, dtype=torch.long, device=st.device)
    b_lin = e_pair.clone()
    stored = st.edge_ch[0]
    last_t = st.edge_last_t[0]
    elapsed_ms = (int(t) - last_t).to(st.dtype) * st.dt_ms
    rates = st.effective_decay_rates()
    mat_p = stored * torch.exp(-elapsed_ms.unsqueeze(-1) * rates.unsqueeze(0))
    prev_m = st.m_env
    st.m_env = torch.tensor([m_val], dtype=st.dtype, device=st.device)
    pre_ev = torch.full((E,), float(pre_val), dtype=st.dtype, device=st.device)
    post_ev = torch.full((E,), float(post_val), dtype=st.dtype, device=st.device)
    with torch.no_grad():
        delta_p = rule.compute_delta_pairs(st, b_idx, e_pair, mat_p, pre_ev, post_ev, int(t), float(mod_gain))
    st.m_env = prev_m
    new_vals = mat_p + delta_p
    st.edge_ch[0] = new_vals
    st.edge_last_t[0] = int(t)
    st.counters["edge_rows_materialized"] += E
    st.counters["edge_plasticity_rows_updated"] += E
    _ = b_lin


def _read_lazy_latent_at(st: Any, t: int) -> np.ndarray:
    lat_cols = st.reg.latent_indices
    last_t = st.edge_last_t[0]
    elapsed_ms = (int(t) - last_t).to(st.dtype) * st.dt_ms
    rates = st.effective_decay_rates()[lat_cols]
    with torch.no_grad():
        z = st.edge_ch[0][:, lat_cols] * torch.exp(-elapsed_ms.unsqueeze(-1) * rates.view(1, -1))
    return z.cpu().numpy()


def measure_clean_impulse_traces(
    eng: MicrocircuitEngine,
    pair_sep_ms: float = 10.0,
    T_obs_ms: float = 1500.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure isolated pre-post pair impulse response of e_lat_* under frozen f_theta on lazy clone.

    Touches occur ONLY at t=0 (pre arrival event=1) and t=t_sep (post event=1); between and
    after touches latent channels evolve by exact lazy exponential decay (read-only materialization).
    Returns (times_ms [T], z_series [T, E, K_lat]).
    """
    cl = eng.clone()
    cl.plasticity_enabled = True
    cl.rule.set_frozen(True)
    st = cl.state
    K_lat = len(cl.reg.latent_indices)
    dt_ms = float(cl.cfg.plant.dt_ms)
    T = int(round(T_obs_ms / dt_ms))
    t_sep = max(1, int(round(pair_sep_ms / dt_ms)))

    z_out = np.zeros((T, int(st.E), K_lat), dtype=np.float32)
    t_axis = np.zeros(T, dtype=np.float64)
    st.m_env = torch.zeros(1)
    with torch.no_grad():
        _direct_lazy_touch(st, cl.rule, 0, 1.0, 0.0, 0.0)
        z_after_pre = _read_lazy_latent_at(st, 0)
        for t in range(min(t_sep, T)):
            # Pure exponential decay from t=0 touch until post touch at t_sep
            rates = st.effective_decay_rates()
            lat_c = torch.tensor(st.reg.latent_indices, dtype=torch.long)
            fac = torch.exp(-torch.tensor(t * dt_ms, dtype=st.dtype) * rates[lat_c].cpu())
            z_out[t] = z_after_pre * fac.numpy()[None, :]
            t_axis[t] = t * dt_ms
        if t_sep < T:
            _direct_lazy_touch(st, cl.rule, t_sep, 0.0, 1.0, 0.0)
            z_after_post = _read_lazy_latent_at(st, t_sep)
            rates_lat = st.effective_decay_rates()[st.reg.latent_indices].cpu().numpy()
            for t in range(t_sep, T):
                el = (t - t_sep) * dt_ms
                z_out[t] = z_after_post * np.exp(-el * rates_lat)[None, :].astype(np.float32)
                t_axis[t] = t * dt_ms
    return t_axis, z_out


def measure_reward_consolidation_ds(eng: MicrocircuitEngine, pair_sep_ms: float, m_env_delay_ms: float) -> np.ndarray:
    """Delta s_ampa produced by an M_env pulse at m_env_delay_ms after pre(post at pair_sep_ms)."""
    cl = eng.clone()
    cl.plasticity_enabled = True
    cl.rule.set_frozen(True)
    st = cl.state
    s_idx = st.reg.e_idx("s_ampa")
    dt_ms = float(cl.cfg.plant.dt_ms)
    t_sep = max(1, int(round(pair_sep_ms / dt_ms)))
    t_rew = max(t_sep + 1, int(round(m_env_delay_ms / dt_ms)))
    s0 = st.edge_ch[0, :, s_idx].detach().clone()
    with torch.no_grad():
        _direct_lazy_touch(st, cl.rule, 0, 1.0, 0.0, 0.0)
        _direct_lazy_touch(st, cl.rule, t_sep, 0.0, 1.0, 0.0)
        _direct_lazy_touch(st, cl.rule, t_rew, 0.0, 0.0, 1.0)
    s1 = st.edge_ch[0, :, s_idx].detach()
    return (s1 - s0).cpu().numpy()


def run_tau_for_seed(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seed = int(job["seed"])
    eng, ckpt = load_base_from_ckpt(job["ckpt_path"])
    pair_sep_ms = float(job.get("pair_sep_ms", 10.0))
    T_obs_ms = float(job.get("T_obs_ms", 1500.0))

    t_axis, z_clean = measure_clean_impulse_traces(eng, pair_sep_ms=pair_sep_ms, T_obs_ms=T_obs_ms)
    # Impulse onset after post spike (time since post spike >= 1 ms)
    mask_t = t_axis >= pair_sep_ms
    t_rel = t_axis[mask_t] - pair_sep_ms
    K_lat = z_clean.shape[-1]

    per_channel = []
    rng = np.random.default_rng(1000 + seed)
    n_boot = int(job.get("n_boot", 30))
    for k in range(K_lat):
        zk_t = z_clean[mask_t, :, k]  # [T', E]
        mean_curve = zk_t.mean(axis=1)
        fit = fit_exp_decay(t_rel, mean_curve)
        boot_taus = []
        for b in range(n_boot):
            idx = rng.integers(0, zk_t.shape[1], size=zk_t.shape[1])
            fb = fit_exp_decay(t_rel, zk_t[:, idx].mean(axis=1))
            boot_taus.append(fb["tau_ms"])
        per_channel.append(
            {
                "channel": f"e_lat_{k}",
                "tau_emp_ms": fit["tau_ms"],
                "r2": fit["r2"],
                "amplitude": fit["amplitude"],
                "baseline": fit["baseline"],
                "single_exp_fit_good": fit["single_exp_fit_good"],
                "boot_tau_ci95_ms": [float(np.percentile(boot_taus, 2.5)), float(np.percentile(boot_taus, 97.5))] if boot_taus else None,
                "curve_peak_abs": float(np.max(np.abs(mean_curve))),
            }
        )

    # Reward-modulated Delta-s weights: vary M_env delay across R_rew repeats to decorrelate channels
    R_rew = int(job.get("n_rew_repeats", 8))
    delays_rew = np.geomspace(max(pair_sep_ms + 15.0, 20.0), 400.0, R_rew)
    # Latent state vector at M_env time (dr) comes from deterministic lazy decay of z_after_post:
    t_axis0, z0 = measure_clean_impulse_traces(eng, pair_sep_ms=pair_sep_ms, T_obs_ms=float(np.max(delays_rew)) + 2.0)
    for dr in delays_rew:
        idx_at = int(round(float(dr) / dt_ms))
        idx_at = min(idx_at, z0.shape[0] - 1)
        z_feats.append(z0[idx_at])  # latent vector at M_env onset (before reward touch)
        ds_targets.append(measure_reward_consolidation_ds(eng, pair_sep_ms=pair_sep_ms, m_env_delay_ms=float(dr)))
    Xz = np.concatenate(z_feats, axis=0).astype(np.float64)
    Yds = np.concatenate(ds_targets, axis=0).astype(np.float64)
    from ncalive_brain.microcircuit.tasks import RidgeProbe

    probe = RidgeProbe(alpha=1.0).fit(Xz, Yds)
    w = probe.w.reshape(-1) if probe.w.ndim > 1 else probe.w
    r2_w = probe.r2(Xz, Yds)
    abs_w = np.abs(w)
    w_share = abs_w / max(float(abs_w.sum()), 1e-12)

    return {
        "seed": seed,
        "pair_sep_ms": pair_sep_ms,
        "T_obs_ms": T_obs_ms,
        "per_channel": per_channel,
        "ds_on_z_linear_r2": float(r2_w),
        "ds_channel_linear_weights": w.tolist(),
        "ds_channel_abs_weight_share": w_share.tolist(),
        "top_weight_channel": int(np.argmax(w_share)),
        "wall_sec": time.perf_counter() - t0,
    }


def _life_perf_pair(
    base_eng: MicrocircuitEngine,
    n_life_trials: int,
    delay_ms: float | None = None,
    mod_block_in_reward_window: bool = False,
    use_delay_reward_fn_ms: float | None = None,
    n_probe_trials: int = 20,
) -> dict[str, float]:
    """Run acquisition (plasticity ON vs OFF paired clones) from base_eng and return probe diffs."""
    out = {}
    for tag, pl_on in (("pl", True), ("nl", False)):
        eng = base_eng.clone()
        eng.rule.set_frozen(True)
        eng.plasticity_enabled = pl_on
        eng.task.shuffled_reward = False
        eng.modulator_gain = 1.0
        eng.task.phase_origin_tick = eng.tick
        if delay_ms is not None:
            set_task_reward_delay_ms(eng, delay_ms)
            eng.task.phase_origin_tick = eng.tick
        if use_delay_reward_fn_ms is not None:
            eng.task.delay_reward(float(use_delay_reward_fn_ms))
        rec = PreOutcomeRecorder(eng, eng.task, n_trials=n_life_trials)
        total_ticks = n_life_trials * int(eng.task.period_ticks)
        with torch.no_grad():
            for _ in range(total_ticks):
                t_tick = eng.tick
                if mod_block_in_reward_window:
                    t_rel = (t_tick - eng.task.phase_origin_tick) % eng.task.period_ticks
                    eng.modulator_gain = 0.0 if (eng.task.out_start_ticks <= t_rel < eng.task.out_end_ticks) else 1.0
                spk = eng.step_one()
                rec.record_spike(t_tick, spk)
        eng.modulator_gain = 1.0
        t_end = eng.tick
        pr = probe_frozen_clone(eng, n_trials=n_probe_trials, stream_seed=777, phase_origin_tick=t_end)
        out[f"{tag}_delay_hz"] = float(pr["o_anticip"]["diff_hz"])
        out[f"{tag}_imm_hz"] = float(pr["o_postcue"]["diff_hz"])
        out[f"{tag}_e_rate_hz"] = float(pr["mean_e_rate_hz"])
    out["gain_delay_hz"] = out["pl_delay_hz"] - out["nl_delay_hz"]
    out["gain_imm_hz"] = out["pl_imm_hz"] - out["nl_imm_hz"]
    return out


def _life_perf_plastic_only(
    base_eng: MicrocircuitEngine,
    n_life_trials: int,
    n_probe_trials: int = 20,
) -> dict[str, float]:
    """Single plasticity-ON life segment from base_eng snapshot followed by frozen-clone probe."""
    eng = base_eng.clone()
    eng.rule.set_frozen(True)
    eng.plasticity_enabled = True
    eng.task.shuffled_reward = False
    eng.modulator_gain = 1.0
    eng.task.phase_origin_tick = eng.tick
    rec = PreOutcomeRecorder(eng, eng.task, n_trials=n_life_trials)
    total_ticks = n_life_trials * int(eng.task.period_ticks)
    with torch.no_grad():
        for _ in range(total_ticks):
            t_tick = eng.tick
            spk = eng.step_one()
            rec.record_spike(t_tick, spk)
    t_end = eng.tick
    pr = probe_frozen_clone(eng, n_trials=n_probe_trials, stream_seed=777, phase_origin_tick=t_end)
    return {
        "delay_hz": float(pr["o_anticip"]["diff_hz"]),
        "imm_hz": float(pr["o_postcue"]["diff_hz"]),
        "e_rate_hz": float(pr["mean_e_rate_hz"]),
    }


def run_scramble_for_seed(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seed = int(job["seed"])
    base_eng, ckpt = load_base_from_ckpt(job["ckpt_path"])
    # Reach populated trace state at mid-life branch point T_branch
    pre = base_eng.clone()
    pre.rule.set_frozen(True)
    pre.plasticity_enabled = True
    pre.task.shuffled_reward = False
    pre.task.stream_seed = int(job.get("branch_stream_seed", 444000 + seed))
    pre.task.phase_origin_tick = pre.tick
    pre_branch_trials = int(job.get("pre_branch_trials", 20))
    with torch.no_grad():
        pre.step(pre_branch_trials * int(pre.task.period_ticks))
    branch_sd = pre.state_dict()

    n_post = int(job.get("post_branch_life_trials", 12))
    n_pr = int(job.get("scramble_probe_trials", 20))
    clean_eng = MicrocircuitEngine(base_eng.cfg, B=1, device="cpu")
    clean_eng.set_task(create_task_for_engine(base_eng.cfg, clean_eng.topo))
    clean_eng.load_state_dict(branch_sd)
    clean_eng.rule.set_frozen(True)
    clean_res = _life_perf_plastic_only(clean_eng, n_post, n_probe_trials=n_pr)

    K_lat = len(base_eng.reg.latent_indices)
    per_channel = []
    for k in range(K_lat):
        for mode in ("permute", "zero"):
            sc_eng = MicrocircuitEngine(base_eng.cfg, B=1, device="cpu")
            sc_eng.set_task(create_task_for_engine(base_eng.cfg, sc_eng.topo))
            sc_eng.load_state_dict(branch_sd)
            sc_eng.rule.set_frozen(True)
            scramble_channel(sc_eng, target=f"e_lat_{k}", mode=mode, seed=seed * 100 + k)
            sc_res = _life_perf_plastic_only(sc_eng, n_post, n_probe_trials=n_pr)
            sel = scramble_selectivity(
                {"delayed": clean_res["delay_hz"], "immediate": clean_res["imm_hz"]},
                {"delayed": sc_res["delay_hz"], "immediate": sc_res["imm_hz"]},
            )
            sel["channel"] = f"e_lat_{k}"
            sel["mode"] = mode
            sel["scrambled_probe_delay_hz"] = sc_res["delay_hz"]
            sel["clean_probe_delay_hz"] = clean_res["delay_hz"]
            sel["scrambled_probe_imm_hz"] = sc_res["imm_hz"]
            sel["clean_probe_imm_hz"] = clean_res["imm_hz"]
            per_channel.append(sel)

    w_eng = MicrocircuitEngine(base_eng.cfg, B=1, device="cpu")
    w_eng.set_task(create_task_for_engine(base_eng.cfg, w_eng.topo))
    w_eng.load_state_dict(branch_sd)
    w_eng.rule.set_frozen(True)
    scramble_channel(w_eng, target="s_ampa", mode="permute", seed=seed * 100 + 999)
    w_res = _life_perf_plastic_only(w_eng, n_post, n_probe_trials=n_pr)
    w_sel = scramble_selectivity(
        {"delayed": clean_res["delay_hz"], "immediate": clean_res["imm_hz"]},
        {"delayed": w_res["delay_hz"], "immediate": w_res["imm_hz"]},
    )

    return {
        "seed": seed,
        "branch_tick": int(pre.tick),
        "clean_probe_delay_hz": clean_res["delay_hz"],
        "clean_probe_imm_hz": clean_res["imm_hz"],
        "clean_gain_delay_hz": clean_res["delay_hz"],
        "clean_gain_imm_hz": clean_res["imm_hz"],
        "per_channel": per_channel,
        "s_ampa_permute_positive_control": w_sel,
        "wall_sec": time.perf_counter() - t0,
    }


def measure_delay_curve(
    ckpt_path: str,
    delays_ms: list[float],
    gamma: float,
    channel_k: int,
    n_life_trials: int,
    seed_offset: int = 0,
) -> dict[str, Any]:
    """Measure paired acquisition gain g(D) across reward-delay grid with optional tau_factor scaling."""
    gains = []
    per_seed_detail = []
    for d in delays_ms:
        eng = load_base_from_ckpt(ckpt_path)[0]
        eng.plasticity_enabled = True
        set_task_reward_delay_ms(eng, float(d))
        eng.task.phase_origin_tick = eng.tick
        if gamma != 1.0:
            scale_latent_decay(eng, channel=channel_k, factor=gamma)
        perf = _life_perf_pair(eng, n_life_trials, n_probe_trials=20)
        gains.append(float(perf["gain_delay_hz"]))
        per_seed_detail.append({"delay_ms": float(d), **perf})
    # Use equal-delay period for task target? gain already computed vs matched no_learning per delay
    curve = delta_50_from_curve(delays_ms, gains, reference_delay_count=2)
    # Log-delay AUC (trapezoid over log(delay))
    x = np.log(np.asarray(delays_ms, dtype=np.float64))
    y = np.asarray(gains, dtype=np.float64)
    auc_log = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
    return {
        "gamma": float(gamma),
        "channel_k": int(channel_k),
        "delays_ms": [float(d) for d in delays_ms],
        "gains_hz": gains,
        "Delta_50_ms": curve["Delta_50_ms"],
        "censoring": curve["censoring"],
        "g_ref_hz": curve["g_ref"],
        "isotonic_gains": curve["isotonic_gains"],
        "curve_auc_log_delay": auc_log,
        "per_delay": per_seed_detail,
    }


def run_delay_curve_worker(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    res = measure_delay_curve(
        job["ckpt_path"],
        job["delays_ms"],
        gamma=float(job.get("gamma", 1.0)),
        channel_k=int(job.get("channel_k", 0)),
        n_life_trials=int(job.get("n_life_trials", 30)),
    )
    res["seed"] = int(job["seed"])
    res["wall_sec"] = time.perf_counter() - t0
    return res


def run_menv_timing_for_seed(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    base_eng, _ = load_base_from_ckpt(job["ckpt_path"])
    n_life = int(job.get("n_life_trials", 30))
    shifts_ms = job.get("shifts_ms", [-20.0, 0.0, 30.0, 70.0])
    curves = []
    for sh in shifts_ms:
        eng = base_eng.clone()
        eng.plasticity_enabled = True
        perf = _life_perf_pair(eng, n_life, use_delay_reward_fn_ms=float(sh))
        curves.append({"extra_delay_ms": float(sh), **perf})
    blocked = _life_perf_pair(base_eng.clone(), n_life, mod_block_in_reward_window=True)
    return {
        "seed": int(job["seed"]),
        "delay_reward_shift_curves": curves,
        "mod_blocked_in_outcome_window": blocked,
        "wall_sec": time.perf_counter() - t0,
    }


def run_pool(fn: Any, jobs: list[Any], workers: int, label: str) -> list[Any]:
    t0 = time.perf_counter()
    results: list[Any] = []
    if workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            results.append(fn(j))
            print(f"[{label}] {len(results)}/{len(jobs)} wall={time.perf_counter() - t0:.1f}s", flush=True)
        return results
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for r in pool.imap(fn, jobs, chunksize=1):
            results.append(r)
            print(f"[{label}] {len(results)}/{len(jobs)} wall={time.perf_counter() - t0:.1f}s", flush=True)
    return results


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _agg_curves(curves: list[dict[str, Any]], delays_ms: list[float]) -> dict[str, Any]:
    mean_gains = [float(np.mean([c["gains_hz"][i] for c in curves])) for i in range(len(delays_ms))]
    d50 = delta_50_from_curve(delays_ms, mean_gains, reference_delay_count=2)
    x = np.log(np.asarray(delays_ms, dtype=np.float64))
    y = np.asarray(mean_gains, dtype=np.float64)
    auc_log = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
    per_seed_d50 = [c["Delta_50_ms"] for c in curves]
    return {
        "delays_ms": [float(d) for d in delays_ms],
        "mean_gains_hz": mean_gains,
        "Delta_50_ms": d50["Delta_50_ms"],
        "censoring": d50["censoring"],
        "g_ref_hz": d50["g_ref"],
        "curve_auc_log_delay": auc_log,
        "per_seed_curve_auc_log_delay": [float(c["curve_auc_log_delay"]) for c in curves],
        "per_seed_Delta_50_ms": per_seed_d50,
        "n_seeds_with_uncensored_Delta_50": sum(1 for v in per_seed_d50 if v is not None),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--part",
        choices=("lag", "tau", "scramble", "prereg", "scale_sweep", "menv", "summary"),
        default="summary",
    )
    ap.add_argument("--arm", type=str, default="E-strict")
    ap.add_argument("--seeds", type=str, default="1,2,3,4,5")
    ap.add_argument("--channel", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-life-trials", type=int, default=30)
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/d1")
    args = ap.parse_args()

    work_dir = ROOT / args.work_dir
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    arm = str(args.arm)
    ckpts = [str(work_dir / "rules" / f"{arm}_seed{s}.pt") for s in seeds]
    for p in ckpts:
        if not Path(p).exists():
            raise SystemExit(f"missing trained checkpoint {p}")
    workers = max(1, int(args.workers))
    d2_dir = ROOT / "results" / "mc_experiments" / "d2"
    d2_dir.mkdir(parents=True, exist_ok=True)
    out_data = ROOT / "docs" / "data"

    if args.part == "lag":
        jobs = [{"ckpt_path": p, "seed": s} for p, s in zip(ckpts, seeds)]
        res = run_pool(run_lag_for_seed, jobs, workers, "d2_lag")
        write_json(d2_dir / f"d2_lag_{arm}.json", res)
        out_data.mkdir(parents=True, exist_ok=True)
        # Compact summary per channel averaged across seeds
        K = len(res[0]["per_channel"])
        compact = []
        for k in range(K):
            chs = [r["per_channel"][k] for r in res]
            off10 = [c["causal_lag_sep10ms"] for c in chs]
            lag_arr = [lp for c in off10 for lp in c["per_lag"]]
            lags = chs[0]["causal_lag_sep10ms"]["per_lag"]
            lag_profile = []
            for li, lrow in enumerate(lags):
                lag_profile.append(
                    {
                        "lag_ms": lrow["lag_ms"],
                        "mean_auc_across_seeds": float(np.mean([c["causal_lag_sep10ms"]["per_lag"][li]["mean_auc"] for c in chs])),
                        "mean_frac_above_null95_across_seeds": float(np.mean([c["causal_lag_sep10ms"]["per_lag"][li]["frac_syn_above_null95"] for c in chs])),
                    }
                )
            compact.append(
                {
                    "channel": chs[0]["channel"],
                    "tau_base_ms_mean": float(np.mean([c["tau_base_ms_init"] for c in chs])),
                    "sep10_lag_profile": lag_profile,
                    "max_mean_auc": max(p["mean_auc_across_seeds"] for p in lag_profile),
                    "mean_frac_syn_any_lag_above_null95": float(np.mean([c["causal_lag_sep10ms"]["frac_syn_any_lag_above_null95"] for c in chs])),
                    "off0_max_mean_auc": max(c["sync_lag_offset0"]["max_mean_auc"] for c in chs),
                }
            )
        summary_lag = {"arm": arm, "seeds": seeds, "channels": compact, "code_version": code_version()}
        write_json(out_data / f"mc_d2_lag_{arm}.json", summary_lag)
        print(f"[d2 lag] wrote {out_data / f'mc_d2_lag_{arm}.json'}", flush=True)
        return

    if args.part == "tau":
        jobs = [{"ckpt_path": p, "seed": s} for p, s in zip(ckpts, seeds)]
        res = run_pool(run_tau_for_seed, jobs, workers, "d2_tau")
        write_json(d2_dir / f"d2_tau_{arm}.json", res)
        K = len(res[0]["per_channel"])
        compact = []
        for k in range(K):
            rows = [r["per_channel"][k] for r in res]
            compact.append(
                {
                    "channel": f"e_lat_{k}",
                    "tau_emp_ms_summary": summary_stats([r["tau_emp_ms"] for r in rows]),
                    "mean_r2": float(np.mean([r["r2"] for r in rows])),
                    "frac_seeds_single_exp_good": float(np.mean([1.0 if r["single_exp_fit_good"] else 0.0 for r in rows])),
                    "mean_abs_weight_share_for_ds": float(np.mean([r["ds_channel_abs_weight_share"][k] for r in res])),
                    "mean_linear_weight_for_ds": float(np.mean([r["ds_channel_linear_weights"][k] for r in res])),
                }
            )
        summary_tau = {
            "arm": arm,
            "seeds": seeds,
            "channels": compact,
            "mean_ds_on_z_linear_r2": float(np.mean([r["ds_on_z_linear_r2"] for r in res])),
            "top_weight_channel_per_seed": [r["top_weight_channel"] for r in res],
            "code_version": code_version(),
        }
        write_json(out_data / f"mc_d2_tau_{arm}.json", summary_tau)
        print(f"[d2 tau] wrote {out_data / f'mc_d2_tau_{arm}.json'}", flush=True)
        return

    if args.part == "scramble":
        jobs = [{"ckpt_path": p, "seed": s} for p, s in zip(ckpts, seeds)]
        res = run_pool(run_scramble_for_seed, jobs, workers, "d2_scramble")
        write_json(d2_dir / f"d2_scramble_{arm}.json", res)
        K = len(res[0]["per_channel"]) // 2
        ch_summary = []
        for k in range(K):
            for mode in ("permute", "zero"):
                entries = []
                for r in res:
                    match = [e for e in r["per_channel"] if e["channel"] == f"e_lat_{k}" and e["mode"] == mode][0]
                    entries.append(match)
                ch_summary.append(
                    {
                        "channel": f"e_lat_{k}",
                        "mode": mode,
                        "S_sel_mean": float(np.mean([e["S_sel"] for e in entries])),
                        "L_delay_mean": float(np.mean([e["L_delay"] for e in entries])),
                        "L_imm_mean": float(np.mean([e["L_imm"] for e in entries])),
                        "S_sel_values_per_seed": [float(e["S_sel"]) for e in entries],
                    }
                )
        # Scores against non-channel control mean S_sel per seed (controls = other latent channels of same mode)
        for row in ch_summary:
            k = int(row["channel"].split("_")[-1])
            mode = row["mode"]
            ctrl_means_per_seed = []
            for r in res:
                others = [e["S_sel"] for e in r["per_channel"] if e["mode"] == mode and e["channel"] != f"e_lat_{k}"]
                ctrl_means_per_seed.append(float(np.mean(others)))
            diffs = [a - b for a, b in zip(row["S_sel_values_per_seed"], ctrl_means_per_seed)]
            row["mean_S_sel_minus_other_latent_mean"] = float(np.mean(diffs))
            row["perm_p_vs_other_latent_mean"] = paired_permutation_p_one_sided(diffs)
            row["control_S_sel_mean_per_seed"] = ctrl_means_per_seed

        summary_sc = {
            "arm": arm,
            "seeds": seeds,
            "definition": "S_sel = L_delay - L_imm with L_c = clean_probe_diff_c - scrambled_probe_diff_c measured on frozen clones (plasticity OFF) after N post-scramble life trials; delayed metric = O anticipation diff (Hz), immediate metric = O post-cue diff (Hz); scramble applied at populated mid-life branch tick",
            "per_channel_summary": ch_summary,
            "s_ampa_positive_control_S_sel_mean": float(np.mean([r["s_ampa_permute_positive_control"]["S_sel"] for r in res])),
            "clean_gain_delay_mean_hz": float(np.mean([r["clean_gain_delay_hz"] for r in res])),
            "clean_gain_imm_mean_hz": float(np.mean([r["clean_gain_imm_hz"] for r in res])),
            "code_version": code_version(),
        }
        write_json(out_data / f"mc_d2_scramble_{arm}.json", summary_sc)
        print(f"[d2 scramble] wrote {out_data / f'mc_d2_scramble_{arm}.json'}", flush=True)
        return

    if args.part == "prereg":
        # Baseline Delta_50 (gamma=1, no scale_latent_decay call) + tau_emp from tau summary (or compute fresh)
        delays_ms = DEFAULT_DELAYS_MS
        jobs = [{"ckpt_path": p, "seed": s, "delays_ms": delays_ms, "gamma": 1.0, "channel_k": 0, "n_life_trials": int(args.n_life_trials)} for p, s in zip(ckpts, seeds)]
        base_curves = run_pool(run_delay_curve_worker, jobs, workers, "d2_base_delay_curve")
        agg_base = _agg_curves(base_curves, delays_ms)

        # Candidate channel from tau summary if available (highest ds abs weight share), else CLI --channel
        tau_path = out_data / f"mc_d2_tau_{arm}.json"
        channel_k = int(args.channel) if args.channel is not None else 0
        tau_emp_info: dict[str, Any] = {}
        if tau_path.exists():
            tau_s = json.loads(tau_path.read_text())
            if args.channel is None:
                channel_k = int(max(range(len(tau_s["channels"])), key=lambda i: tau_s["channels"][i]["mean_abs_weight_share_for_ds"]))
            tau_emp_info = tau_s["channels"][channel_k]

        preds = [scale_latent_decay_prediction(g, reference_Delta50_ms=agg_base["Delta_50_ms"]) for g in (0.5, 2.0)]
        prereg = {
            "protocol": "D2 scale_latent_decay Delta_50 shift pre-registration (committed before running scale_sweep)",
            "arm": arm,
            "seeds": seeds,
            "channel_k": int(channel_k),
            "channel_name": f"e_lat_{channel_k}",
            "tau_emp_info": tau_emp_info,
            "delays_ms": delays_ms,
            "n_life_trials": int(args.n_life_trials),
            "gammas": [0.5, 2.0],
            "baseline_curve": agg_base,
            "predictions": preds,
            "censoring_fallback_rule": (
                "If baseline Delta_50_ms is None (right-censored) OR a gamma condition Delta_50_ms is censored, point-ratio evaluation is marked non-evaluable; "
                "pre-declared fallback tests log-delay AUC of acquisition gain: gamma=0.5 (faster trace decay, shorter tau) must DECREASE curve_auc_log_delay vs baseline, "
                "and gamma=2.0 (slower trace decay) must INCREASE curve_auc_log_delay vs baseline (paired per-seed permutation one-sided p reported). "
                "If baseline gain is ~0 everywhere (no baseline credit assignment to shift), test is uninterpretable and reported as such."
            ),
            "tau_semantics_convention": "scale_latent_decay(factor=gamma) multiplies tau_eff by gamma (gamma<1 faster decay, gamma>1 slower decay), non-retroactive at tick t=0 of life on branch clone",
            "created_at_unix": time.time(),
            "code_version": code_version(),
        }
        prereg_path = ROOT / PREREG_REL_PATH
        write_json(prereg_path, prereg)
        print(f"[d2 prereg] wrote {prereg_path}; sha256={sha256_file(prereg_path)}", flush=True)
        print(f"[d2 prereg] channel=e_lat_{channel_k}, baseline Delta_50={agg_base['Delta_50_ms']} (censoring={agg_base['censoring']}); COMMIT & PUSH THIS JSON BEFORE --part scale_sweep", flush=True)
        return

    if args.part == "scale_sweep":
        prereg_path = ROOT / PREREG_REL_PATH
        if not prereg_path.exists():
            raise SystemExit("pre-registration JSON missing; run --part prereg and commit/push it first")
        ver = verify_file_committed_in_head(prereg_path, ROOT)
        if not ver["matches_head_blob"]:
            raise SystemExit(f"pre-registration JSON differs from committed HEAD blob — commit/push before running scale_sweep! {ver}")
        prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
        delays_ms = prereg["delays_ms"]
        channel_k = int(prereg["channel_k"])
        n_life = int(prereg["n_life_trials"])
        delays_expected_seeds = prereg["seeds"]
        if seeds != delays_expected_seeds:
            print(f"[scale_sweep] note CLI seeds {seeds} differs from prereg seeds {delays_expected_seeds}; using prereg seeds", flush=True)
            seeds = list(delays_expected_seeds)
            ckpts = [str(work_dir / "rules" / f"{arm}_seed{s}.pt") for s in seeds]

        results_gamma = {}
        for gamma in prereg["gammas"]:
            jobs = [
                {"ckpt_path": p, "seed": s, "delays_ms": delays_ms, "gamma": float(gamma), "channel_k": channel_k, "n_life_trials": n_life}
                for p, s in zip(ckpts, seeds)
            ]
            curves = run_pool(run_delay_curve_worker, jobs, workers, f"d2_scale_g{gamma}")
            results_gamma[str(gamma)] = {"agg": _agg_curves(curves, delays_ms), "per_seed": curves}

        # Baseline per-seed AUC from prereg baseline per-seed curves? Recompute per-seed baseline AUC from prereg baseline_curve per_seed not saved there -> load base curves saved below
        # prereg saved agg only; recompute baseline per-seed from committed baseline? Do not recompute if avoidable: prereg stores per-seed baselines below in updated prereg? Use baseline per-seed AUC recorded in prereg if present else skip paired AUC test and report mean diff.
        eval_out = []
        for pred in prereg["predictions"]:
            g = float(pred["gamma"])
            agg_g = results_gamma[str(g)]["agg"]
            ev = evaluate_scale_latent_decay_prediction(pred, agg_g["Delta_50_ms"])
            base_auc = float(prereg["baseline_curve"]["curve_auc_log_delay"])
            obs_auc = float(agg_g["curve_auc_log_delay"])
            auc_dir_ok = (g < 1.0 and obs_auc < base_auc) or (g > 1.0 and obs_auc > base_auc)
            base_aucs = prereg["baseline_curve"].get("per_seed_curve_auc_log_delay")
            obs_aucs = agg_g.get("per_seed_curve_auc_log_delay")
            auc_perm_p = None
            if base_aucs is not None and obs_aucs is not None and len(base_aucs) == len(obs_aucs):
                raw_diffs = [float(o) - float(b) for o, b in zip(obs_aucs, base_aucs)]
                oriented = raw_diffs if g > 1.0 else [-d for d in raw_diffs]
                auc_perm_p = paired_permutation_p_one_sided(oriented)
            overall_pass = bool(
                ev["pass"] or (agg_g["Delta_50_ms"] is None and auc_dir_ok and (auc_perm_p is not None and auc_perm_p < 0.05))
            )
            eval_out.append(
                {
                    "gamma": g,
                    "point_prediction_evaluation": ev,
                    "observed_agg_curve": agg_g,
                    "baseline_agg_auc_log_delay": base_auc,
                    "fallback_log_auc_direction_match": bool(auc_dir_ok),
                    "fallback_log_auc_permutation_p_one_sided": auc_perm_p,
                    "overall_pass": overall_pass,
                }
            )
        out = {
            "arm": arm,
            "channel_k": channel_k,
            "prereg_git_verification": ver,
            "prereg_sha256_at_run": sha256_file(prereg_path),
            "prereg_created_at_unix": prereg["created_at_unix"],
            "scale_sweep_started_unix": time.time(),
            "baseline_agg": prereg["baseline_curve"],
            "gammas_results": results_gamma,
            "evaluation": eval_out,
            "all_predictions_pass": bool(all(e["overall_pass"] for e in eval_out)),
            "code_version": code_version(),
        }
        write_json(out_data / f"mc_d2_scale_sweep_{arm}.json", out)
        print(f"[d2 scale_sweep] all_predictions_pass={out['all_predictions_pass']}", flush=True)
        return

    if args.part == "menv":
        jobs = [{"ckpt_path": p, "seed": s, "n_life_trials": int(args.n_life_trials)} for p, s in zip(ckpts, seeds)]
        res = run_pool(run_menv_timing_for_seed, jobs, workers, "d2_menv")
        write_json(d2_dir / f"d2_menv_{arm}.json", res)
        shifts = res[0]["delay_reward_shift_curves"]
        compact_shifts = []
        for i, row in enumerate(shifts):
            compact_shifts.append(
                {
                    "extra_delay_ms": row["extra_delay_ms"],
                    "mean_gain_delay_hz": float(np.mean([r["delay_reward_shift_curves"][i]["gain_delay_hz"] for r in res])),
                    "mean_pl_delay_hz": float(np.mean([r["delay_reward_shift_curves"][i]["pl_delay_hz"] for r in res])),
                    "mean_nl_delay_hz": float(np.mean([r["delay_reward_shift_curves"][i]["nl_delay_hz"] for r in res])),
                }
            )
        out_m = {
            "arm": arm,
            "seeds": seeds,
            "delay_reward_shift_curves_summary": compact_shifts,
            "outcome_window_mod_blocked": {
                "mean_gain_delay_hz": float(np.mean([r["mod_blocked_in_outcome_window"]["gain_delay_hz"] for r in res])),
                "mean_pl_delay_hz": float(np.mean([r["mod_blocked_in_outcome_window"]["pl_delay_hz"] for r in res])),
                "mean_nl_delay_hz": float(np.mean([r["mod_blocked_in_outcome_window"]["nl_delay_hz"] for r in res])),
            },
            "code_version": code_version(),
        }
        write_json(out_data / f"mc_d2_menv_{arm}.json", out_m)
        print(f"[d2 menv] wrote {out_data / f'mc_d2_menv_{arm}.json'}", flush=True)
        return

    raise SystemExit(f"unknown part {args.part}")


if __name__ == "__main__":
    main()
