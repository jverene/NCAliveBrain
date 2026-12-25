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
from ncalive_brain.microcircuit.pool_context import boost_self, make_spawn_context
from ncalive_brain.microcircuit.provenance import build_base_manifest, claim_scope_label, validate_manifest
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


def rule_sd_sha256(rule_sd: dict[str, Any]) -> str:
    h = hashlib.sha256()
    m = rule_sd.get("model", rule_sd)
    for k in sorted(m.keys()):
        v = m[k]
        if isinstance(v, torch.Tensor):
            h.update(k.encode("utf-8"))
            h.update(str(tuple(v.shape)).encode("utf-8"))
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(k.encode("utf-8"))
            h.update(repr(v).encode("utf-8"))
    return h.hexdigest()


def _direct_lazy_touch(st: Any, rule: Any, t: int, pre_val: float, post_val: float, m_val: float, mod_gain: float = 1.0) -> None:
    """Apply exact lazy impulse at tick t on all E synapses of clone with explicit event/mod values.

    Materializes rows to tick t via official `st.materialize_rows` (exact lazy exponential and
    affine equilibrium semantics), computes rule.compute_delta_pairs locally, and commits at t.
    Only called on dedicated probe clones.
    """
    E = int(st.E)
    b_idx = torch.zeros(E, dtype=torch.long, device=st.device)
    e_pair = torch.arange(E, dtype=torch.long, device=st.device)
    with torch.no_grad():
        mat_p = st.materialize_rows(e_pair, t=int(t))[0]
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

    dt_ms = float(eng.cfg.plant.dt_ms)
    t_axis, z_clean = measure_clean_impulse_traces(eng, pair_sep_ms=pair_sep_ms, T_obs_ms=T_obs_ms)
    # Impulse onset after post spike (time since post spike >= 1 ms)
    mask_t = t_axis >= pair_sep_ms
    t_rel = t_axis[mask_t] - pair_sep_ms
    K_lat = z_clean.shape[-1]
    if K_lat == 0:
        raise ValueError("D2 tau analysis requires K_latent > 0")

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
    z_feats: list[np.ndarray] = []
    ds_targets: list[np.ndarray] = []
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
        "ds_on_z_linear_r2_note": "in-sample linear ridge R^2 on materialized e_lat at M_env time predicting paired-isolated ds (K features vs R_rew*E samples)",
        "ds_regression_n_samples": int(Xz.shape[0]),
        "ds_regression_delays_from_pre_ms": [float(x) for x in delays_rew],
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
    plastic_on: bool = True,
) -> dict[str, float]:
    """Single life segment with plasticity flag `plastic_on` from base_eng snapshot followed by frozen-clone probe."""
    eng = base_eng.clone()
    eng.rule.set_frozen(True)
    eng.plasticity_enabled = bool(plastic_on)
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
    nl_eng = MicrocircuitEngine(base_eng.cfg, B=1, device="cpu")
    nl_eng.set_task(create_task_for_engine(base_eng.cfg, nl_eng.topo))
    nl_eng.load_state_dict(branch_sd)
    nl_eng.rule.set_frozen(True)
    nl_eng.plasticity_enabled = False
    nl_res = _life_perf_plastic_only(nl_eng, n_post, n_probe_trials=n_pr, plastic_on=False)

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
        "nl_probe_delay_hz": nl_res["delay_hz"],
        "nl_probe_imm_hz": nl_res["imm_hz"],
        "clean_gain_delay_hz": float(clean_res["delay_hz"] - nl_res["delay_hz"]),
        "clean_gain_imm_hz": float(clean_res["imm_hz"] - nl_res["imm_hz"]),
        "clean_gain_definition": "clean_probe_rate_diff - paired no_learning_probe_rate_diff on identical branch_sd post-branch life segment (frozen f_theta)",
        "clean_post_mean_e_rate_hz": clean_res["e_rate_hz"],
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
    """Measure paired acquisition gain g(D) across reward-delay grid with optional tau_factor scaling.

    period_ms is held FIXED across every delay D in the curve (`fixed_period_ms` computed once
    from max(delays_ms) and task timing margins) so trial frequency is never confounded with delay.
    """
    max_d = float(max(delays_ms))
    eng0 = load_base_from_ckpt(ckpt_path)[0]
    t0c = eng0.task.cfg
    fixed_period_ms = max(
        float(t0c.period_ms),
        float(np.ceil((float(t0c.sensory_delay_ms) + float(t0c.cue_duration_ms) + max_d + float(t0c.reward_duration_ms) + 30.0) / 10.0) * 10.0),
    )
    gains = []
    per_seed_detail = []
    for d in delays_ms:
        eng = load_base_from_ckpt(ckpt_path)[0]
        eng.plasticity_enabled = True
        eng.task.cfg.period_ms = fixed_period_ms
        set_task_reward_delay_ms(eng, float(d))
        eng.task.cfg.period_ms = fixed_period_ms
        eng.task._compute_schedule()
        eng.task.phase_origin_tick = int(eng.tick)
        if gamma != 1.0:
            scale_latent_decay(eng, channel=channel_k, factor=gamma)
        perf = _life_perf_pair(eng, n_life_trials, n_probe_trials=20)
        gains.append(float(perf["gain_delay_hz"]))
        per_seed_detail.append({"delay_ms": float(d), "period_ms": float(eng.task.cfg.period_ms), **perf})
    curve = delta_50_from_curve(delays_ms, gains, reference_delay_count=2)
    x = np.log(np.asarray(delays_ms, dtype=np.float64))
    y = np.asarray(gains, dtype=np.float64)
    auc_log = float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
    return {
        "gamma": float(gamma),
        "channel_k": int(channel_k),
        "period_ms_fixed": float(fixed_period_ms),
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
        try:
            perf = _life_perf_pair(eng, n_life, use_delay_reward_fn_ms=float(sh))
            curves.append({"extra_delay_ms": float(sh), **perf})
        except ValueError as exc:
            curves.append({"extra_delay_ms": float(sh), "skipped_due_to_phase_bounds": True, "error": str(exc)})
    blocked = _life_perf_pair(base_eng.clone(), n_life, mod_block_in_reward_window=True)
    return {
        "seed": int(job["seed"]),
        "delay_reward_shift_curves": curves,
        "mod_blocked_in_outcome_window": blocked,
        "wall_sec": time.perf_counter() - t0,
    }


def _pool_entry_fn_job(pair: tuple[Any, dict[str, Any]]) -> dict[str, Any]:
    fn, job = pair
    boost_self()
    torch.set_num_threads(1)
    return fn(job)


def run_pool(fn: Any, jobs: list[Any], workers: int, label: str) -> list[Any]:
    t0 = time.perf_counter()
    results: list[Any] = []
    if workers <= 1 or len(jobs) <= 1:
        for j in jobs:
            results.append(_pool_entry_fn_job((fn, j)))
            print(f"[{label}] {len(results)}/{len(jobs)} wall={time.perf_counter() - t0:.1f}s", flush=True)
        return results
    ctx = make_spawn_context()
    with ctx.Pool(workers) as pool:
        for r in pool.imap(_pool_entry_fn_job, [(fn, j) for j in jobs], chunksize=1):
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
        "period_ms_fixed": float(curves[0]["period_ms_fixed"]) if curves and "period_ms_fixed" in curves[0] else None,
    }


def build_d2_manifest(ckpt_path: str, seed: int, comparison_type: str, experiment: str) -> dict[str, Any]:
    eng, ck = load_base_from_ckpt(ckpt_path)
    manifest = build_base_manifest(
        eng, eng.rule, seed=int(seed), code_version=code_version(), comparison_type=comparison_type,
        convergence_evidence=f"see docs/data/mc_d2_* for {experiment} multi-seed summary",
        causal_ablation_evidence=f"branch-clone interventions/probes with plasticity OFF and f_theta frozen for {experiment}",
        extra={
            "arm": str(ck.get("arm", experiment)), "experiment": experiment,
            "bptt_horizon_ms": float(ck.get("bptt_horizon_ms", 0.0)),
            "training_signal": ck.get("training_signal", eng.rule.training_signal),
            "mechanism_origin": eng.rule.mechanism_origin,
            "f_theta_frozen_during_probes": True,
        },
    )
    return validate_manifest(manifest)


def build_d2_official_summary(arm: str, work_dir: Path, out_data: Path) -> dict[str, Any]:
    files = {
        "lag": out_data / f"mc_d2_lag_{arm}.json",
        "tau": out_data / f"mc_d2_tau_{arm}.json",
        "scramble": out_data / f"mc_d2_scramble_{arm}.json",
        "scale_sweep": out_data / f"mc_d2_scale_sweep_{arm}.json",
        "menv": out_data / f"mc_d2_menv_{arm}.json",
    }
    parts: dict[str, Any] = {}
    missing = []
    for k, p in files.items():
        if p.exists():
            parts[k] = json.loads(p.read_text(encoding="utf-8"))
        else:
            missing.append(str(p.relative_to(ROOT)))
    ck_list = sorted(work_dir.glob(f"rules/{arm}_seed*.pt"))
    ck_meta: dict[str, Any] = {}
    if ck_list:
        ck0 = load_checkpoint_file(str(ck_list[0]), map_location="cpu")
        ck_meta = {
            "ckpt_example": str(ck_list[0].relative_to(ROOT)) if ck_list[0].is_relative_to(ROOT) else str(ck_list[0]),
            "n_checkpoint_files_matching_arm": len(ck_list),
            "training_signal": ck0.get("training_signal"),
            "mechanism_origin": "meta_learned_functional_objective" if str(ck0.get("cfg_dict", {}).get("plasticity", {}).get("rule_origin")) == "E" else str(ck0.get("arm")),
            "bptt_horizon_ms": float(ck0.get("bptt_horizon_ms", 0.0)),
            "rule_frozen_flag": bool(ck0.get("rule_frozen", True)),
            "input_diet": {
                "mode": ck0["cfg_dict"]["input_diet"]["mode"],
                "allowed_groups": list(ck0["cfg_dict"]["input_diet"]["allowed_groups"]),
                "K_latent": int(ck0["cfg_dict"]["input_diet"]["K_latent"]),
                "latent_tau_prior": ck0["cfg_dict"]["input_diet"].get("latent_tau_prior"),
            },
        }

    d1_above_chance = None
    d1_summary_path = out_data / "mc_d1_summary.json"
    if d1_summary_path.exists():
        d1s = json.loads(d1_summary_path.read_text(encoding="utf-8"))
        if arm in d1s.get("arms", {}):
            d1_above_chance = bool(d1s["arms"][arm]["above_chance_vs_no_learning_preregistered"])
    clean_gain_sc = parts.get("scramble", {}).get("clean_gain_delay_mean_hz")
    trace_claim_licensed = bool(
        d1_above_chance is True and clean_gain_sc is not None and float(clean_gain_sc) > 0.0 and str(parts.get("scramble", {}).get("arm", arm)) != ""
    )
    arm_diet_mode = (ck_meta.get("input_diet") or {}).get("mode")
    strict_diet = arm_diet_mode == "E-strict"
    mechan_origin = ck_meta.get("mechanism_origin")
    emergence_mechanism_claim_licensed = bool(trace_claim_licensed and strict_diet and mechan_origin == "meta_learned_functional_objective")

    manifests = [build_d2_manifest(str(ck_list[0]), 0, "unmatched_prediction", "mc_d2_official_summary")] if ck_list else []
    return {
        "record_type": "measured_D2_causal_mechanism_identification_summary",
        "arm": arm,
        "strict_E_diet": strict_diet,
        "ckpt_meta": ck_meta,
        "present_parts": [k for k in files if k in parts],
        "missing_parts_files": missing,
        "parts": parts,
        "d1_above_chance_vs_no_learning_preregistered": d1_above_chance,
        "baseline_above_chance_learning_for_trace_claims": trace_claim_licensed,
        "emergent_strict_latent_mechanism_claim_licensed": emergence_mechanism_claim_licensed,
        "interpretation_gate_note": (
            "Trace-specific causal mechanism claims are licensed on this arm (D1 above-chance paired criterion passed and positive paired clean gain in D2 scramble branch protocol)."
            if trace_claim_licensed else
            "Baseline arm does NOT satisfy the above-chance learning gate on the recorded controls (D1 above-chance flag or D2 clean paired gain <= 0); per blueprint section 7 line 'only trace-specific claims on arms showing above-chance learning', all D2 trace readouts below are reported as descriptive/negative mechanism measurements ONLY and NOT as evidence of an emergent credit-assignment trace."
        ),
        "allowed_claim_wording_when_licensed": "the network discovered how to use generic multiscale latent state for credit assignment (and for strict E-strict only: Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks.)",
        "comparison_types_present": sorted({str(v.get("comparison_type", "unmatched_prediction")) for v in parts.values()} | {"unmatched_prediction"}),
        "controlled_perturbation_matched_count": 0,
        "biological_claim_ceiling": "algorithmic_level_only",
        "manifests": manifests,
        "code_version": code_version(),
    }


def render_d2_markdown(s: dict[str, Any]) -> str:
    cs_un = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    cs_il = claim_scope_label("in_silico_model_reliance_only", "algorithmic_level_only").replace("|", "/")
    cm = s.get("ckpt_meta") or {}
    idt = cm.get("input_diet") or {}
    lines = [
        f"## Microcircuit D2 — Causal mechanism identification (`arm={s['arm']}`)",
        "",
        f"- Arm `{s['arm']}`: `input_diet.mode='{idt.get('mode')}'`, `allowed_groups={idt.get('allowed_groups')}`, `K_latent={idt.get('K_latent')}`, `latent_tau_prior='{idt.get('latent_tau_prior')}'`, `mechanism_origin={cm.get('mechanism_origin')}`, offline BPTT truncation horizon `bptt_horizon_ms={cm.get('bptt_horizon_ms')} ms`, `rule_frozen={cm.get('rule_frozen_flag')}` (`f_theta` frozen in every probe/intervention; plasticity OFF on readout probes). `biological_claim_ceiling='algorithmic_level_only'`; `controlled_perturbation_matched` count `0`.",
        f"- **Trace-claim ladder gate (`baseline_above_chance_learning_for_trace_claims`):** `{s['baseline_above_chance_learning_for_trace_claims']}` (D1 `above_chance_vs_no_learning_preregistered` on this arm = `{s['d1_above_chance_vs_no_learning_preregistered']}`; strict `E-strict` emergence-mechanism claim additionally requires strict diet and would be `{s['emergent_strict_latent_mechanism_claim_licensed']}`).",
        f"- **Interpretation gate:** {s['interpretation_gate_note']}",
        f"- Missing D2 part JSONs not present at summary time: `{s['missing_parts_files']}` (present: `{s['present_parts']}`).",
        "",
    ]
    parts = s.get("parts", {})
    if "lag" in parts:
        lag = parts["lag"]
        lines += [
            "### 1. Blind per-channel latent lag decoding (unlabelled `e_lat_k` alone -> past pre–post coincidence; blocked CV + circular-shift nulls)",
            "",
            "| Channel | τ_base init ms (mean) | Best lag ms (offset 10 ms sep) | Max mean AUC (offset 10) | Mean frac syn above null95 at any lag | Max mean AUC (offset 0 sync) | Claim scope |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for ch in lag.get("channels", []):
            lags = ch["sep10_lag_profile"]
            best_l = max(lags, key=lambda r: r["mean_auc_across_seeds"])["lag_ms"] if lags else None
            lines.append(
                f"| {ch['channel']} | {ch['tau_base_ms_mean']:.1f} | {best_l} | {ch['max_mean_auc']:.3f} | {ch['mean_frac_syn_any_lag_above_null95']:.3f} | {ch['off0_max_mean_auc']:.3f} | {cs_un} |"
            )
        lines.append(f"- {cs_un} (`comparison_type='unmatched_prediction'`). Circular-shift nulls preserve marginal autocorrelation; decoding above null95 on a trace is a necessary consistency check, not by itself proof of causal use.")
        lines.append("")

    if "tau" in parts:
        tau = parts["tau"]
        lines += [
            "### 2. Empirical latent trace timescale `tau_emp` and `ds` linear weighting (isolated pre–post pair impulse on clean clone)",
            "",
            f"- `ds_on_z` in-sample linear ridge R² mean `{tau.get('mean_ds_on_z_linear_r2'):.4f}`; top-weight channel per seed `{tau.get('top_weight_channel_per_seed')}`. Note `ds` weight fit uses in-sample linear ridge over `R_rew*E` pair samples with `K` features (overfitting negligible at that ratio, reported as in-sample fit).",
            "",
            "| Channel | τ_emp ms (mean ± sd across seeds) | Mean exp fit R² | Frac seeds single-exp good (R²≥0.8) | Mean abs(linear weight) share for ds | Mean linear weight (ds per z) | Claim scope |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for ch in tau.get("channels", []):
            ts = ch["tau_emp_ms_summary"]
            m = ts.get("mean")
            sd = ts.get("std")
            m_s = f"{m:.2f}" if m is not None else "n/a"
            sd_s = f"{sd:.2f}" if sd is not None else "n/a"
            lines.append(
                f"| {ch['channel']} | {m_s} ± {sd_s} | {ch['mean_r2']:.3f} | {ch['frac_seeds_single_exp_good']:.3f} | {ch['mean_abs_weight_share_for_ds']:.4f} | {ch['mean_linear_weight_for_ds']:+.5f} | {cs_un} |"
            )
        lines.append(f"- {cs_un}. Single-exponential claims only where `R^2 >= 0.8`; per-seed bootstrap CI95 and poor-fit flags are in JSON (`boot_tau_ci95_ms`, `single_exp_fit_good`).")
        lines.append("")

    if "scramble" in parts:
        sc = parts["scramble"]
        scs = str(sc.get("claim_scope", cs_il)).replace("|", "/")
        rnull = sc.get("random_channel_selection_null", {})
        tch = rnull.get("target_channel", "")
        lines += [
            "### 3. Scramble selectivity `S_sel(k) = L_delay - L_imm` (clone-only mid-life scrambles, frozen-clone probes, `f_theta` frozen)",
            "",
            f"- Definition: `{sc.get('definition')}`",
            f"- Clean branch acquisition vs paired `no_learning` on identical post-branch snapshot: delayed O diff gain `{sc.get('clean_gain_delay_mean_hz', 0.0):+.3f} Hz` (raw clean O delay diff `{sc.get('clean_probe_delay_diff_mean_hz', 0.0):+.3f} Hz`), immediate O diff gain `{sc.get('clean_gain_imm_mean_hz', 0.0):+.3f} Hz`; `s_ampa` permute damage positive control mean `S_sel` `{sc.get('s_ampa_positive_control_S_sel_mean', 0.0):+.4f}`.",
            f"- `comparison_type='in_silico_model_reliance_only'`. {scs}",
            "",
            "| Channel | Mode | S_sel mean Hz (boot 95% CI) | L_delay Hz | L_imm Hz | S_sel − other-latent mean (one-sided perm p) | Frac seeds S_sel > 0 | Candidate (`ds` weight rule) | Claim scope |",
            "|---|---|---:|---:|---:|---|---:|---|---|",
        ]
        for row in sc.get("per_channel_summary", []):
            ci = row.get("S_sel_boot_ci95_ms_hz") or [None, None]
            ci_s = f"{ci[0]:+.3f}, {ci[1]:+.3f}" if ci[0] is not None else "n/a"
            cand = "**yes**" if row["channel"] == tch and row["mode"] == "permute" else ""
            lines.append(
                f"| {row['channel']} | {row['mode']} | {row['S_sel_mean']:+.4f} ({ci_s}) | {row['L_delay_mean']:+.3f} | {row['L_imm_mean']:+.3f} | "
                f"{row['mean_S_sel_minus_other_latent_mean']:+.4f} (p={row['perm_p_vs_other_latent_mean']:.4f}) | {row.get('frac_seeds_S_sel_positive', 0.0):.2f} | {cand} | {scs} |"
            )
        if rnull:
            lines.append(
                f"- Random-channel permutation null (2000 draws, `{rnull.get('mode')}`): pre-declared target `{rnull.get('target_channel')}` (`{rnull.get('target_channel_selected_by')}`) mean `S_sel = {rnull.get('target_mean_S_sel'):+.4f}` vs random single-channel null mean `{rnull.get('random_single_channel_mean_S_sel_null_mean'):+.4f}` and null 95th pct `{rnull.get('random_single_channel_mean_S_sel_null_95'):+.4f}` -> exceeds random-channel null95: `{rnull.get('target_exceeds_random_single_channel_null95')}`; half-channel random subset null95 `{rnull.get('random_half_channel_subset_mean_S_sel_null_95'):+.4f}`."
            )
        lines.append("")

    if "scale_sweep" in parts:
        sw = parts["scale_sweep"]
        scs = str(sw.get("claim_scope", cs_il)).replace("|", "/")
        base = sw.get("baseline_agg", {})
        lines += [
            "### 4. Pre-registered `scale_latent_decay` directional and `Delta_50` shift test (`tau_new = gamma * tau_old`, non-retroactive at clone life start)",
            "",
            f"- Preregistration git verification: `matches_head_blob={sw.get('prereg_git_verification', {}).get('matches_head_blob')}`, commit `{str(sw.get('prereg_git_verification', {}).get('commit', ''))[:10]}`, sha256 `{str(sw.get('prereg_sha256_at_run', ''))[:16]}…`, `prereg_created_at_unix < scale_sweep_started_unix` = `{sw.get('prereg_strictly_precedes_sweep')}`; checkpoint rule SHA-256 verified equal to prereg hashes on all seeds: `{sw.get('ckpt_rule_hash_verified_all')}`.",
            f"- Target channel `e_lat_{sw.get('channel_k')}` (selected by highest `ds` weight share); fixed `period_ms={base.get('period_ms_fixed')}` held constant across all reward delays (trial frequency unconfounded); `delays_ms={base.get('delays_ms')}`, `n_life_trials` per delay from prereg.",
            f"- Baseline `Delta_50_ms = {base.get('Delta_50_ms')}` (`censoring={base.get('censoring')}`, `g_ref={base.get('g_ref_hz')}` Hz, log-delay AUC `{base.get('curve_auc_log_delay', 0.0):.3f}`).",
            f"- **Outcomes summary:** point `Delta_50` ratio band+direction all pass = `{sw.get('point_band_and_direction_all_pass')}`; direction-only match all = `{sw.get('direction_match_all')}`; pre-registered `overall_pass` (point pass OR declared censored log-AUC direction+perm fallback) all pass = **`{sw.get('all_predictions_pass')}`**. **Claim scope:** {scs}.",
            "",
            "| gamma (tau factor) | Predicted direction | Predicted ratio band | Observed `Delta_50` ms (censoring) | Observed ratio obs/base | Direction match | Ratio in band | Point pass | Fallback AUC dir ok / perm p | Overall pass | Claim scope |",
            "|---:|---|---|---:|---:|---|---|---|---|---|---|",
        ]
        preds_by_g = {}
        prereg_p = ROOT / "docs" / "data" / "mc_d2_prereg_scale_latent_decay.json"
        if prereg_p.exists():
            pr_o = json.loads(prereg_p.read_text(encoding="utf-8"))
            preds_by_g = {float(p["gamma"]): p for p in pr_o.get("predictions", [])}
        for e in sw.get("evaluation", []):
            g = float(e["gamma"])
            pe = e["point_prediction_evaluation"]
            pr = preds_by_g.get(g, {})
            ag = e["observed_agg_curve"]
            rat = pe.get("observed_ratio")
            rat_s = f"{rat:.3f}" if rat is not None else "n/a"
            band = pr.get("predicted_ratio_band")
            band_s = f"[{band[0]:.2f}, {band[1]:.2f}]" if band else "n/a"
            fb_p = e.get("fallback_log_auc_permutation_p_one_sided")
            fb_ps = f"{fb_p:.4f}" if fb_p is not None else "n/a"
            lines.append(
                f"| {g} | {pr.get('predicted_direction', 'n/a')} | {band_s} | {ag.get('Delta_50_ms')} ({ag.get('censoring')}) | {rat_s} | {pe.get('direction_match')} | {pe.get('ratio_in_band')} | {pe.get('pass')} | {e.get('fallback_log_auc_direction_match')} / {fb_ps} | **{e.get('overall_pass')}** | {scs} |"
            )
        tc = sw.get("quantitative_tau_emp_correspondence", {})
        lines.append(
            f"- Quantitative `tau_emp` correspondence: baseline `tau_emp` mean `{tc.get('tau_emp_ms_baseline_mean')}` ms; baseline `Delta_50 / tau_emp` ratio `{tc.get('baseline_Delta50_over_tau_emp_ratio')}`; per-gamma ratios (`Delta_50 / tau_emp_base` and `Delta_50 / (gamma*tau_emp_base)` and obs/base `Delta_50` ratio) in JSON `quantitative_tau_emp_correspondence` (`{tc.get('by_gamma')}`). Per-seed curves and censoring counts in JSON (`n_seeds_with_uncensored_Delta_50`)."
        )
        lines.append("")

    if "menv" in parts:
        m = parts["menv"]
        cs_m = str(m.get("claim_scope", cs_un)).replace("|", "/")
        lines += [
            "### 5. `M_env` timing interventions (`delay_reward(extra_delay_ms)` and outcome-window `zero_modulator` blocking)",
            "",
            f"- `comparison_type='unmatched_prediction'`. {cs_m}",
            "",
            "| Extra reward delay shift (ms) | Mean gain delay Hz (pl − nl) | Mean pl delay Hz | Mean nl delay Hz | Paired gain diff vs 0 shift Hz | Perm p vs 0 shift (one-sided +diff) | Claim scope |",
            "|---:|---:|---:|---:|---:|---:|---|",
        ]
        for r in m.get("delay_reward_shift_curves_summary", []):
            gd = r.get("mean_gain_delay_hz")
            pd = r.get("mean_pl_delay_hz")
            nd = r.get("mean_nl_delay_hz")
            dd = r.get("paired_gain_diff_vs_0shift_hz")
            pp = r.get("perm_p_one_sided_vs_0shift")
            lines.append(
                f"| {r['extra_delay_ms']:+.0f} | {gd if gd is not None else float('nan'):+.3f} | {pd if pd is not None else float('nan'):+.3f} | {nd if nd is not None else float('nan'):+.3f} | "
                f"{dd if dd is not None else 'n/a'} | {f'{pp:.4f}' if pp is not None else 'n/a'} | {cs_m} |"
            )
        ob = m.get("outcome_window_mod_blocked", {})
        lines.append(
            f"- Outcome-window `M_env` block (`modulator_gain=0` during `[out_start, out_end)` of life acquisition, plasticity ON otherwise): blocked gain delay `{ob.get('mean_gain_delay_hz', 0.0):+.3f} Hz` vs unblocked 0-shift `{ob.get('unblocked_0shift_mean_gain_delay_hz')}` Hz -> paired unblocked−blocked drop `{ob.get('paired_unblocked_minus_blocked_gain_drop_hz')}` Hz (one-sided perm p `{ob.get('perm_p_one_sided_unblocked_gt_blocked')}`). Positive drop means acquisition depended on contingent `M_env` timing in the outcome window rather than tonic plasticity drift. Skipped out-of-period shifts count: `{m.get('skipped_shifts_due_to_phase_bounds_count', 0)}`."
        )
        lines.append("")

    lines += [
        "### Biological claim ceiling summary (D2)",
        "",
        "- Even when all trace-causal gates pass on a strict `E-strict` arm with positive above-chance learning, the licensed statement is algorithmic-level only: *\"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks.\"* With generic log-spaced/learnable `tau_k` filters, credit via latent state is described as *\"the network discovered how to use generic multiscale latent state for credit assignment\"*.",
        "- In-silico `scale_latent_decay` and channel scrambles are `comparison_type='in_silico_model_reliance_only'`: they demonstrate what our model's credit assignment relies on, never that a biological pathway or molecule is necessary in vivo without matched biological perturbation data (`controlled_perturbation_matched` never used here). Initial `tau` prior ablation (D2 item 6) is reported in its own `MC_D2_TAU_PRIOR` block and `docs/data/mc_d2_tau_prior_ablation.json`.",
    ]
    return "\n".join(lines)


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
                    "off0_max_mean_auc": max(c["sync_lag_offset0"]["max_mean_auc_across_lags"] for c in chs),
                }
            )
        summary_lag = {
            "arm": arm, "seeds": seeds, "channels": compact, "code_version": code_version(),
            "comparison_type": "unmatched_prediction", "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
            "manifest": build_d2_manifest(ckpts[0], seeds[0], "unmatched_prediction", "mc_d2_blind_lag_decoding"),
        }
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
            "comparison_type": "unmatched_prediction", "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
            "manifest": build_d2_manifest(ckpts[0], seeds[0], "unmatched_prediction", "mc_d2_tau_emp_and_ds_weights"),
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

        # Bootstrap 95% CIs of S_sel across seeds per channel/mode
        for row in ch_summary:
            vals = np.asarray(row["S_sel_values_per_seed"], dtype=np.float64)
            rng_ci = np.random.default_rng(12345 + int(row["channel"].split("_")[-1]) + (0 if row["mode"] == "permute" else 1000))
            boots = [float(rng_ci.choice(vals, size=len(vals), replace=True).mean()) for _ in range(2000)] if len(vals) else [0.0]
            row["S_sel_boot_ci95_ms_hz"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
            row["frac_seeds_S_sel_positive"] = float(np.mean([1.0 if v > 0 else 0.0 for v in vals])) if len(vals) else 0.0
            diffs = np.asarray([a - b for a, b in zip(row["S_sel_values_per_seed"], row["control_S_sel_mean_per_seed"])], dtype=np.float64)
            bd = [float(rng_ci.choice(diffs, size=len(diffs), replace=True).mean()) for _ in range(2000)] if len(diffs) else [0.0]
            row["S_sel_minus_other_latent_boot_ci95_hz"] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]

        # Random-channel-selection permutation null: pre-declared target channel selected by highest ds weight share in tau part (never by S_sel itself)
        tau_p = out_data / f"mc_d2_tau_{arm}.json"
        target_k = int(args.channel) if args.channel is not None else 0
        if tau_p.exists():
            tau_obj = json.loads(tau_p.read_text())
            target_k = int(max(range(len(tau_obj["channels"])), key=lambda i: tau_obj["channels"][i]["mean_abs_weight_share_for_ds"]))
        rng_rc = np.random.default_rng(987654)
        rand_null_means_per_draw = []
        rand_half_means_per_draw = []
        K = max(1, K)
        for _ in range(2000):
            sels_draw = []
            half_draw = []
            for r in res:
                vals_map = {int(e["channel"].split("_")[-1]): float(e["S_sel"]) for e in r["per_channel"] if e["mode"] == "permute"}
                ks_all = sorted(vals_map.keys())
                k_pick = int(rng_rc.choice(ks_all))
                sels_draw.append(vals_map[k_pick])
                sub = rng_rc.choice(ks_all, size=max(1, K // 2), replace=False)
                half_draw.append(float(np.mean([vals_map[int(kk)] for kk in sub])))
            rand_null_means_per_draw.append(float(np.mean(sels_draw)))
            rand_half_means_per_draw.append(float(np.mean(half_draw)))
        tgt_perm_vals = [float(e["S_sel"]) for r in res for e in r["per_channel"] if e["mode"] == "permute" and e["channel"] == f"e_lat_{target_k}"]
        tgt_mean = float(np.mean(tgt_perm_vals)) if tgt_perm_vals else 0.0
        rand_null_block = {
            "target_channel_selected_by": "argmax mean_abs_weight_share_for_ds from mc_d2_tau summary (or --channel if given); NEVER selected by S_sel",
            "target_channel": f"e_lat_{target_k}",
            "mode": "permute",
            "target_mean_S_sel": tgt_mean,
            "random_single_channel_mean_S_sel_null_mean": float(np.mean(rand_null_means_per_draw)),
            "random_single_channel_mean_S_sel_null_95": float(np.percentile(rand_null_means_per_draw, 95)),
            "target_exceeds_random_single_channel_null95": bool(tgt_mean > float(np.percentile(rand_null_means_per_draw, 95))),
            "random_half_channel_subset_mean_S_sel_null_95": float(np.percentile(rand_half_means_per_draw, 95)),
            "n_null_draws": 2000,
        }

        eng_m, _ = load_base_from_ckpt(ckpts[0])
        manifest = build_base_manifest(
            eng_m, eng_m.rule, seed=seeds[0], code_version=code_version(), comparison_type="in_silico_model_reliance_only",
            convergence_evidence=f"S_sel per-seed fractions in JSON ({len(seeds)} seeds)",
            causal_ablation_evidence="paired mid-life branch clones: channel permute/zero vs unperturbed clone, s_ampa permute damage control, other-latent and random-channel nulls",
            extra={"arm": arm, "comparison_type": "in_silico_model_reliance_only", "experiment": "mc_d2_scramble_selectivity"},
        )
        manifest = validate_manifest(manifest)
        summary_sc = {
            "arm": arm,
            "seeds": seeds,
            "comparison_type": "in_silico_model_reliance_only",
            "claim_scope": claim_scope_label("in_silico_model_reliance_only", "algorithmic_level_only"),
            "definition": "S_sel = L_delay - L_imm with L_c = clean_probe_diff_c - scrambled_probe_diff_c measured on frozen clones (plasticity OFF, f_theta frozen) after N post-scramble life trials; delayed metric = O anticipation diff (Hz), immediate metric = O post-cue diff (Hz); scramble applied at populated mid-life branch tick",
            "per_channel_summary": ch_summary,
            "random_channel_selection_null": rand_null_block,
            "s_ampa_positive_control_S_sel_mean": float(np.mean([r["s_ampa_permute_positive_control"]["S_sel"] for r in res])),
            "clean_probe_delay_diff_mean_hz": float(np.mean([r["clean_probe_delay_hz"] for r in res])),
            "clean_probe_imm_diff_mean_hz": float(np.mean([r["clean_probe_imm_hz"] for r in res])),
            "clean_gain_delay_mean_hz": float(np.mean([r["clean_gain_delay_hz"] for r in res])),
            "clean_gain_imm_mean_hz": float(np.mean([r["clean_gain_imm_hz"] for r in res])),
            "clean_gain_delay_definition": "clean_probe_delay_hz - nl_probe_delay_hz (paired no_learning branch from same post-branch snapshot)",
            "manifest": manifest,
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

        preds = []
        tau_emp_mean = tau_emp_info.get("tau_emp_ms_summary", {}).get("mean") if tau_emp_info else None
        for g in (0.5, 2.0):
            p = scale_latent_decay_prediction(g, reference_Delta50_ms=agg_base["Delta_50_ms"])
            p["tau_emp_ms_baseline_channel"] = float(tau_emp_mean) if tau_emp_mean is not None else None
            p["tau_eff_ms_predicted_channel"] = (float(tau_emp_mean) * float(g)) if tau_emp_mean is not None else None
            preds.append(p)
        ckpt_rule_hashes = [rule_sd_sha256(load_checkpoint_file(p, map_location="cpu")["life_init_engine_sd"]["rule"]) for p in ckpts]
        eng_m, _ = load_base_from_ckpt(ckpts[0])
        manifest = build_base_manifest(
            eng_m, eng_m.rule, seed=seeds[0], code_version=code_version(), comparison_type="in_silico_model_reliance_only",
            extra={"arm": arm, "experiment": "mc_d2_scale_latent_decay_prereg"},
        )
        manifest = validate_manifest(manifest)
        prereg = {
            "protocol": "D2 scale_latent_decay Delta_50 shift pre-registration (committed before running scale_sweep)",
            "arm": arm,
            "seeds": seeds,
            "work_dir": str(work_dir.relative_to(ROOT)) if work_dir.is_relative_to(ROOT) else str(work_dir),
            "ckpt_paths": [str(Path(p).resolve()) for p in ckpts],
            "ckpt_rule_sha256": ckpt_rule_hashes,
            "channel_k": int(channel_k),
            "channel_name": f"e_lat_{channel_k}",
            "tau_emp_info": tau_emp_info,
            "delays_ms": delays_ms,
            "period_ms_fixed": agg_base.get("period_ms_fixed"),
            "n_life_trials": int(args.n_life_trials),
            "gammas": [0.5, 2.0],
            "baseline_curve": agg_base,
            "predictions": preds,
            "manifest": manifest,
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
        arm_pr = str(prereg["arm"])
        if arm != arm_pr:
            print(f"[scale_sweep] note CLI --arm={arm} differs from prereg arm={arm_pr}; using prereg arm", flush=True)
        arm = arm_pr
        delays_expected_seeds = [int(x) for x in prereg["seeds"]]
        seeds = list(delays_expected_seeds)
        ckpts = list(prereg["ckpt_paths"])
        if len(ckpts) != len(seeds):
            raise SystemExit(f"prereg ckpt_paths length {len(ckpts)} != seeds length {len(seeds)}")
        for pth, exp_h in zip(ckpts, prereg["ckpt_rule_sha256"]):
            if not Path(pth).exists():
                raise SystemExit(f"prereg checkpoint missing: {pth}")
            actual_h = rule_sd_sha256(load_checkpoint_file(pth, map_location="cpu")["life_init_engine_sd"]["rule"])
            if actual_h != exp_h:
                raise SystemExit(f"checkpoint rule hash mismatch for {pth}: current {actual_h} != prereg {exp_h} — refusing scale_sweep on different rule weights")

        all_jobs = []
        for gamma in prereg["gammas"]:
            for p, s in zip(ckpts, seeds):
                all_jobs.append(
                    {"ckpt_path": p, "seed": s, "delays_ms": delays_ms, "gamma": float(gamma), "channel_k": channel_k, "n_life_trials": n_life}
                )
        all_curves = run_pool(run_delay_curve_worker, all_jobs, workers, "d2_scale_sweep_single_pool")
        results_gamma = {}
        for gamma in prereg["gammas"]:
            g_f = float(gamma)
            curves = [c for c in all_curves if abs(float(c["gamma"]) - g_f) < 1e-9]
            results_gamma[str(g_f)] = {"agg": _agg_curves(curves, delays_ms), "per_seed": curves}

        tau_emp_base = None
        if prereg.get("tau_emp_info"):
            tau_emp_base = prereg["tau_emp_info"].get("tau_emp_ms_summary", {}).get("mean")
        tau_corr = {"tau_emp_ms_baseline_mean": tau_emp_base, "by_gamma": {}}
        if tau_emp_base and float(tau_emp_base) > 0:
            b_d50s = [float(x) for x in prereg["baseline_curve"].get("per_seed_Delta_50_ms", []) if x is not None]
            tau_corr["baseline_Delta50_over_tau_emp_ratio"] = (float(np.mean(b_d50s)) / float(tau_emp_base)) if b_d50s else None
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
            d50_ratio = (float(agg_g["Delta_50_ms"]) / float(tau_emp_base)) if (tau_emp_base and agg_g["Delta_50_ms"] is not None) else None
            d50_eff_ratio = (float(agg_g["Delta_50_ms"]) / (float(tau_emp_base) * g)) if (tau_emp_base and agg_g["Delta_50_ms"] is not None) else None
            if tau_emp_base and float(tau_emp_base) > 0:
                tau_corr["by_gamma"][str(g)] = {
                    "Delta50_over_tau_emp_baseline_ratio": d50_ratio,
                    "Delta50_over_predicted_scaled_tau_emp_ratio": d50_eff_ratio,
                    "observed_Delta50_over_baseline_Delta50_ratio": ev.get("observed_ratio"),
                    "predicted_Delta50_ratio_central": pred.get("predicted_ratio_central"),
                    "predicted_Delta50_ratio_band": pred.get("predicted_ratio_band"),
                }
            eval_out.append(
                {
                    "gamma": g,
                    "point_prediction_evaluation": ev,
                    "direction_match_only": bool(ev.get("direction_match", False)),
                    "observed_agg_curve": agg_g,
                    "baseline_agg_auc_log_delay": base_auc,
                    "fallback_log_auc_direction_match": bool(auc_dir_ok),
                    "fallback_log_auc_permutation_p_one_sided": auc_perm_p,
                    "overall_pass": overall_pass,
                }
            )
        now_ts = time.time()
        out = {
            "arm": arm,
            "channel_k": channel_k,
            "comparison_type": "in_silico_model_reliance_only",
            "claim_scope": claim_scope_label("in_silico_model_reliance_only", "algorithmic_level_only"),
            "prereg_git_verification": ver,
            "prereg_sha256_at_run": sha256_file(prereg_path),
            "prereg_created_at_unix": prereg["created_at_unix"],
            "scale_sweep_started_unix": now_ts,
            "prereg_strictly_precedes_sweep": bool(prereg["created_at_unix"] < now_ts),
            "ckpt_rule_hash_verified_all": True,
            "baseline_agg": prereg["baseline_curve"],
            "gammas_results": results_gamma,
            "evaluation": eval_out,
            "quantitative_tau_emp_correspondence": tau_corr,
            "point_band_and_direction_all_pass": bool(all(e["point_prediction_evaluation"]["pass"] for e in eval_out)),
            "direction_match_all": bool(all(e["direction_match_only"] for e in eval_out)),
            "all_predictions_pass": bool(all(e["overall_pass"] for e in eval_out)),
            "code_version": code_version(),
        }
        write_json(out_data / f"mc_d2_scale_sweep_{arm}.json", out)
        print(f"[d2 scale_sweep] point_band_and_direction_all_pass={out['point_band_and_direction_all_pass']} all_predictions_pass={out['all_predictions_pass']} direction_match_all={out['direction_match_all']}", flush=True)
        return

    if args.part == "menv":
        jobs = [{"ckpt_path": p, "seed": s, "n_life_trials": int(args.n_life_trials)} for p, s in zip(ckpts, seeds)]
        res = run_pool(run_menv_timing_for_seed, jobs, workers, "d2_menv")
        write_json(d2_dir / f"d2_menv_{arm}.json", res)
        valid_shift_idxs = [i for i, row in enumerate(res[0]["delay_reward_shift_curves"]) if "gain_delay_hz" in row]
        compact_shifts = []
        for i in valid_shift_idxs:
            extra_ms = float(res[0]["delay_reward_shift_curves"][i]["extra_delay_ms"])
            gains_i = [r["delay_reward_shift_curves"][i]["gain_delay_hz"] for r in res if "gain_delay_hz" in r["delay_reward_shift_curves"][i]]
            row_c = {
                "extra_delay_ms": extra_ms,
                "mean_gain_delay_hz": float(np.mean(gains_i)) if gains_i else None,
                "mean_pl_delay_hz": float(np.mean([r["delay_reward_shift_curves"][i]["pl_delay_hz"] for r in res if "gain_delay_hz" in r["delay_reward_shift_curves"][i]])),
                "mean_nl_delay_hz": float(np.mean([r["delay_reward_shift_curves"][i]["nl_delay_hz"] for r in res if "gain_delay_hz" in r["delay_reward_shift_curves"][i]])),
                "paired_gain_diff_vs_0shift_hz": None,
                "perm_p_one_sided_vs_0shift": None,
            }
            zero_idx = next((j for j, r in enumerate(res[0]["delay_reward_shift_curves"]) if abs(float(r.get("extra_delay_ms", 999)) - 0.0) < 1e-6 and "gain_delay_hz" in r), None)
            if abs(extra_ms) > 1e-9 and zero_idx is not None and len(gains_i) >= 2:
                diffs = [float(r["delay_reward_shift_curves"][i]["gain_delay_hz"]) - float(r["delay_reward_shift_curves"][zero_idx]["gain_delay_hz"]) for r in res if "gain_delay_hz" in r["delay_reward_shift_curves"][i] and "gain_delay_hz" in r["delay_reward_shift_curves"][zero_idx]]
                row_c["paired_gain_diff_vs_0shift_hz"] = float(np.mean(diffs))
                row_c["perm_p_one_sided_vs_0shift"] = paired_permutation_p_one_sided(diffs)
            compact_shifts.append(row_c)
        blk_gains = [float(r["mod_blocked_in_outcome_window"]["gain_delay_hz"]) for r in res]
        unblk_gains = []
        for r in res:
            zrow = next((row for row in r["delay_reward_shift_curves"] if abs(float(row.get("extra_delay_ms", 999)) - 0.0) < 1e-6 and "gain_delay_hz" in row), None)
            unblk_gains.append(float(zrow["gain_delay_hz"]) if zrow else None)
        block_drop_diffs = [u - b for u, b in zip(unblk_gains, blk_gains) if u is not None]
        out_m = {
            "arm": arm,
            "seeds": seeds,
            "comparison_type": "unmatched_prediction",
            "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
            "delay_reward_shift_curves_summary": compact_shifts,
            "skipped_shifts_due_to_phase_bounds_count": int(sum(1 for r in res for row in r["delay_reward_shift_curves"] if "gain_delay_hz" not in row) // max(1, len(res))),
            "outcome_window_mod_blocked": {
                "mean_gain_delay_hz": float(np.mean(blk_gains)),
                "mean_pl_delay_hz": float(np.mean([r["mod_blocked_in_outcome_window"]["pl_delay_hz"] for r in res])),
                "mean_nl_delay_hz": float(np.mean([r["mod_blocked_in_outcome_window"]["nl_delay_hz"] for r in res])),
                "unblocked_0shift_mean_gain_delay_hz": float(np.mean([u for u in unblk_gains if u is not None])) if any(u is not None for u in unblk_gains) else None,
                "paired_unblocked_minus_blocked_gain_drop_hz": float(np.mean(block_drop_diffs)) if block_drop_diffs else None,
                "perm_p_one_sided_unblocked_gt_blocked": paired_permutation_p_one_sided(block_drop_diffs) if len(block_drop_diffs) >= 2 else None,
            },
            "manifest": build_d2_manifest(ckpts[0], seeds[0], "unmatched_prediction", "mc_d2_menv_timing"),
            "code_version": code_version(),
        }
        write_json(out_data / f"mc_d2_menv_{arm}.json", out_m)
        print(f"[d2 menv] wrote {out_data / f'mc_d2_menv_{arm}.json'}", flush=True)
        return

    if args.part == "summary":
        summary_obj = build_d2_official_summary(arm, work_dir, out_data)
        write_json(out_data / "mc_d2_summary.json", summary_obj)
        md = render_d2_markdown(summary_obj)
        exp_path = ROOT / "docs" / "EXPERIMENTS.md"
        existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
        begin, end = "<!-- MC_D2_BEGIN -->", "<!-- MC_D2_END -->"
        if begin in existing and end in existing:
            new_txt = existing.split(begin)[0] + begin + "\n" + md + "\n" + end + existing.split(end)[1]
        else:
            new_txt = existing.rstrip() + "\n\n" + begin + "\n" + md + "\n" + end + "\n"
        exp_path.write_text(new_txt, encoding="utf-8")
        print(f"[d2 summary] wrote {out_data / 'mc_d2_summary.json'} and EXPERIMENTS.md MC_D2 block (present parts={summary_obj['present_parts']})", flush=True)
        return

    raise SystemExit(f"unknown part {args.part}")


if __name__ == "__main__":
    main()
