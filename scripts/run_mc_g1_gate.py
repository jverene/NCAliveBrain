#!/usr/bin/env python3
"""G1 vertical slice gate: plant sweep, Level 0 oracle, Level 1 arm A local learning,
closed-loop stability, bitwise checkpoint resume, and canonical immutability checks.

Pre-registered protocol summary (documented in docs/EXPERIMENTS.md and DESIGN_DECISIONS D32):
- Task: delayed_reward_cue, acquisition mode reversible=False for primary L0/L1 (fixed c_plus
  per organism so potentiation-only A can consolidate without block-flip interference).
  M_env is pure modulator into plasticity (never membrane current). reward_delay_ms = 150 ms
  cue-offset-to-outcome trace interval; pre-outcome anticipation window strictly precedes M_env.
- Paired common-random-number arms from tick 0 with identical cfg.seed: plasticity_enabled True
  vs False (identical initial weights, topology, sensory subsets, background Poisson draws, and
  task cue/M_env schedule; only plasticity switch differs).
- Level 0 (information presence on never-plastic frozen clone): closed-form RidgeProbe fit on
  training-stream pre-outcome binned spike features, evaluated on held-out stream_seed=777.
  Pass (primary view o_preout_bins, target y = cue==c_plus): mean accuracy across calibration
  seeds >= 0.55 and per-seed mean CI95 low > 0.5, plus ridge synthetic sanity check
  noiseless_r2 > 0.99 and binary_sanity_acc >= 0.95. Also reports o_anticip_bins and population.
- Arm A uses additive updates (mech_mult_soft=False, NMDA increment scaled by nmda_ratio_init)
  and zero-mean signed outcome M_env (reward_amplitude=+1 rewarded, m_env_unrewarded_amplitude=-1
  unrewarded in outcome window) so expected weight change tracks cov(trace, outcome). See D32
  pre-gate amendment for measured rationale (quick-smoke multiplicative runaway).
- Level 1 primary metric: O differential firing rate (Hz, c_plus trials minus non-c_plus trials)
  in anticipation window [anticip_start, out_start) on frozen clones with plasticity OFF and
  f_theta frozen on common probe stream 777 (primary) and per-seed held-out stream seed*31+90000.
  Pass requires >=5 fresh organism seeds (8 run), exact paired sign-flip permutation one-sided
  p < 0.05 for paired gain on common 777, mean gain > 0 on per-seed held-out streams, and mean
  gain > 0 on common 777. Sign-test p also reported.
- Fresh gate organism seeds (11, 22, 33, 44, 55, 66, 77, 88) are NEVER used during calibration;
  calibration uses seeds (101, 102, 103) only and writes locked_config.json before gate runs.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit.config import MicrocircuitConfig, apply_mc_overrides
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import (
    PreOutcomeRecorder,
    bitwise_state_equal,
    canonical_snapshot,
    canonical_unchanged,
    fit_eval_ridge,
    o_window_features,
    paired_permutation_p_one_sided,
    probe_frozen_clone,
    record_frozen_run,
    sign_test_p_one_sided,
    summary_stats,
)
from ncalive_brain.microcircuit.interventions import scale_latent_decay, scramble_channel
from ncalive_brain.microcircuit.provenance import build_base_manifest, claim_scope_label, validate_manifest
from ncalive_brain.microcircuit.tasks import create_task_for_engine, ridge_sanity_check

GATE_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88]
CALIB_SEEDS = [101, 102, 103]

BASE_GRAPH = {
    "num_cells": 1000,
    "mean_in_degree": 40.0,
    "e_fraction": 0.8,
    "sigma_um": 150.0,
    "extent_um": [500.0, 500.0, 350.0],
}

BASE_TASK = {
    "name": "delayed_reward_cue",
    "period_ms": 400.0,
    "sensory_delay_ms": 10.0,
    "cue_duration_ms": 30.0,
    "reward_delay_ms": 150.0,
    "reward_duration_ms": 20.0,
    "reward_amplitude": 1.0,
    "m_env_unrewarded_amplitude": -1.0,
    "cue_amplitude": 4.0,
    "sensory_cells_per_cue": 50,
    "readout_cells_per_group": 50,
    "reversible": False,
    "block_trials": 20,
    "readout_tonic_conductance": 0.05,
    "target_high_rate_hz": 8.0,
}


def _deep_update(base: dict[str, Any], upd: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def make_overrides(
    graph_extra: dict[str, Any] | None = None,
    task_extra: dict[str, Any] | None = None,
    plast_extra: dict[str, Any] | None = None,
    background_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ov = {
        "graph": _deep_update(BASE_GRAPH, graph_extra or {}),
        "task": _deep_update(BASE_TASK, task_extra or {}),
        "plasticity": _deep_update(
            {
                "mech_lr": 0.02,
                "mech_tau_elig_ms": 250.0,
                "mech_mult_soft": False,
                "plasticity_interval_ticks": 5,
                "mech_mod_source": "m_env",
            },
            plast_extra or {},
        ),
    }
    if background_extra:
        ov["background"] = background_extra
    return ov


def make_engine(
    seed: int,
    arm: str,
    overrides: dict[str, Any],
    plasticity_enabled: bool,
    device: str = "cpu",
) -> MicrocircuitEngine:
    ov = copy.deepcopy(overrides)
    ov.setdefault("plasticity", {})["plasticity_enabled"] = bool(plasticity_enabled)
    cfg = MicrocircuitConfig.for_arm(arm, seed=int(seed), overrides=ov)
    cfg.device = device
    eng = MicrocircuitEngine(cfg, B=1, device=device)
    eng.plasticity_enabled = bool(plasticity_enabled)
    eng.rule.set_frozen(True)
    task = create_task_for_engine(cfg, eng.topo)
    if task is not None:
        eng.set_task(task)
    return eng


def _pool_ids_for(eng: MicrocircuitEngine, readout_ids: list[int], pool_size: int = 100, seed: int = 4242) -> np.ndarray:
    is_exc = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    exc_ids = np.where(is_exc)[0]
    o_set = set(int(i) for i in readout_ids)
    cand = np.array([int(i) for i in exc_ids if int(i) not in o_set], dtype=np.int64)
    rng = np.random.default_rng(seed)
    k = min(int(pool_size), len(cand))
    return np.sort(rng.choice(cand, size=k, replace=False))


# ----------------------------- Plant sweep workers -----------------------------


def plant_candidate_worker(job: tuple[int, dict[str, float], dict[str, Any]]) -> dict[str, Any]:
    idx, p, common = job
    torch.set_num_threads(1)
    from ncalive_brain.microcircuit.config import MicrocircuitConfig as MC

    overrides = {
        "graph": {
            "num_cells": int(common["num_cells"]),
            "mean_in_degree": float(common["mean_in_degree"]),
        },
        "background": {
            "enabled": True,
            "ext_e_hz": float(p["ext_e_hz"]),
            "ext_i_hz": float(p["ext_i_hz"]),
            "q_bg_e": float(p["q_bg_e"]),
            "q_bg_i": float(p["q_bg_i"]),
        },
        "plasticity": {"plasticity_enabled": False},
    }
    cfg = MC.for_arm("A", seed=int(common["seed"]), overrides=overrides)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.plasticity_enabled = False
    exc_np = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    inh_np = ~exc_np

    with torch.no_grad():
        eng.step(int(common["warmup_ms"]), check_nonfinite=True)
        T = int(common["measure_ms"])
        rec = np.empty((T, eng.N), dtype=np.float32)
        v_sum = np.zeros(eng.N, dtype=np.float64)
        for t in range(T):
            spk = eng.step_one()
            rec[t] = spk[0].cpu().numpy()
            v_sum += eng.state.cell_ch[0, :, eng.reg.c_idx("v")].cpu().numpy()

    dur_s = T * float(cfg.plant.dt_ms) / 1000.0
    rate_e_per_n = rec[:, exc_np].sum(axis=0) / dur_s
    rate_i_per_n = rec[:, inh_np].sum(axis=0) / dur_s

    def isi_cv(mask_np: np.ndarray) -> float | None:
        cvs = []
        for j in np.where(mask_np)[0]:
            ts = np.where(rec[:, j] > 0.5)[0]
            if len(ts) >= 4:
                isis = np.diff(ts)
                m = float(isis.mean())
                if m > 0:
                    cvs.append(float(isis.std() / m))
        return float(np.mean(cvs)) if cvs else None

    cv_e = isi_cv(exc_np)
    cv_i = isi_cv(inh_np)
    bin20 = rec.sum(axis=1)[: (T // 20) * 20].reshape(-1, 20).mean(axis=1)
    sync_ratio = float(bin20.max() / max(float(bin20.mean()), 1e-6))
    sub = rec[:1000, exc_np][:, :80]
    stds = sub.std(axis=0)
    sub2 = sub[:, stds > 1e-8]
    corr = 0.0
    if sub2.shape[1] >= 2:
        c = np.corrcoef(sub2.T)
        off = c[np.triu_indices(c.shape[0], k=1)]
        off = off[np.isfinite(off)]
        corr = float(off.mean()) if off.size else 0.0
    v_mean_e = float((v_sum[exc_np] / T).mean())
    active_e = float((rate_e_per_n > 0.5).mean())
    e_rate = float(rate_e_per_n.mean())
    i_rate = float(rate_i_per_n.mean())

    target_e = float(common.get("target_e_rate_hz", 4.0))
    cv_valid = cv_e if (cv_e is not None and np.isfinite(cv_e)) else 0.0
    score = (
        abs(e_rate - target_e) / target_e
        + 1.5 * abs(cv_valid - 1.0)
        + max(0.0, sync_ratio - 2.0)
        + (0.5 if active_e < 0.95 else 0.0)
    )
    slice_ok = (
        (1.0 <= e_rate <= 8.0)
        and (cv_e is not None and 0.7 <= cv_e <= 1.3)
        and sync_ratio < 2.0
        and active_e >= 0.95
        and e_rate > 0
    )
    return {
        "idx": int(idx),
        "ext_e_hz": float(p["ext_e_hz"]),
        "ext_i_hz": float(p["ext_i_hz"]),
        "q_bg_e": float(p["q_bg_e"]),
        "q_bg_i": float(p["q_bg_i"]),
        "e_rate_hz": e_rate,
        "i_rate_hz": i_rate,
        "isi_cv_e": cv_e,
        "isi_cv_i": cv_i,
        "sync_max20_over_mean": sync_ratio,
        "pair_corr_e_sample": corr,
        "v_mean_e_mv": v_mean_e,
        "active_frac_e": active_e,
        "score": score,
        "slice_gate_pass": bool(slice_ok),
    }


class _ModPulseTask:
    name = "mod_pulse_probe"

    def __init__(self, period_ms: float = 400.0, pulse_ms: float = 20.0, amp: float = 1.0, dt_ms: float = 1.0):
        self.period_ticks = max(1, int(round(period_ms / dt_ms)))
        self.pulse_ticks = max(1, int(round(pulse_ms / dt_ms)))
        self.amp = float(amp)

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        on = (engine.tick % self.period_ticks) < self.pulse_ticks
        engine.state.m_env = torch.full(
            (engine.B,), self.amp if on else 0.0, device=engine.device, dtype=engine.dtype
        )
        return torch.zeros((engine.B, engine.N), device=engine.device, dtype=engine.dtype)

    def clone(self) -> "_ModPulseTask":
        return copy.deepcopy(self)

    def state_dict(self) -> dict[str, Any]:
        return {"period_ticks": self.period_ticks, "pulse_ticks": self.pulse_ticks, "amp": self.amp}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.period_ticks = int(sd["period_ticks"])
        self.pulse_ticks = int(sd["pulse_ticks"])
        self.amp = float(sd["amp"])


def plant_closed_loop_worker(job: tuple[dict[str, float], dict[str, Any]]) -> dict[str, Any]:
    p, common = job
    torch.set_num_threads(1)
    bg_cfg = {"enabled": True, **{k: float(p[k]) for k in ("ext_e_hz", "ext_i_hz", "q_bg_e", "q_bg_i")}}
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=int(common["seed"]),
        overrides={
            "graph": {"num_cells": int(common["num_cells"]), "mean_in_degree": float(common["mean_in_degree"])},
            "background": bg_cfg,
            "plasticity": {"plasticity_enabled": True, "mech_lr": 0.05},
            "task": {"name": "none"},
        },
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.plasticity_enabled = True
    eng.set_task(_ModPulseTask(period_ms=400.0, pulse_ms=20.0, amp=1.0, dt_ms=cfg.plant.dt_ms))
    exc_np = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    T = int(common.get("closed_loop_ms", 6000))
    s_idx = eng.reg.e_idx("s_ampa")
    s0_mean = float(eng.state.edge_ch[0, :, s_idx].mean().item())
    win_rates = []
    nonfinite_ticks = 0
    with torch.no_grad():
        for w0 in range(0, T, 1000):
            wlen = min(1000, T - w0)
            acc = 0.0
            for _ in range(wlen):
                spk = eng.step_one()
                acc += float(spk[0, exc_np].sum().item())
            if not eng.check_nonfinite():
                nonfinite_ticks += 1
            win_rates.append(acc / max(1, int(exc_np.sum())) / (wlen / 1000.0))
    s_after = eng.state.edge_ch[0, :, s_idx]
    s_max = float(cfg.plasticity.s_max_ampa)
    return {
        "background": {k: float(p[k]) for k in ("ext_e_hz", "ext_i_hz", "q_bg_e", "q_bg_i")},
        "mean_e_rate_hz": float(np.mean(win_rates)),
        "max_1s_e_rate_hz": float(np.max(win_rates)),
        "min_1s_e_rate_hz": float(np.min(win_rates)),
        "nonfinite_checks_failed": nonfinite_ticks,
        "s_ampa_init_mean": s0_mean,
        "s_ampa_final_mean": float(s_after.mean().item()),
        "s_ampa_max": float(s_after.max().item()),
        "s_ampa_within_bounds": bool(
            float(s_after.min().item()) >= float(cfg.plasticity.s_min) - 1e-6 and float(s_after.max().item()) <= s_max + 1e-6
        ),
    }


# ----------------------------- Level 0 / Level 1 workers -----------------------------


def level0_worker(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seed = int(job["seed"])
    ov = job["overrides"]
    n_tr = int(job.get("n_train_trials", 30))
    n_te = int(job.get("n_test_trials", 40))
    alpha = float(job.get("alpha", 10.0))

    eng = make_engine(seed, "A", ov, plasticity_enabled=False)
    s_idx = eng.reg.e_idx("s_ampa")
    s_init = eng.state.edge_ch[:, :, s_idx].clone()

    # Train stream on this frozen initial clone (stream_seed from create_task_for_engine)
    train_stream_seed = int(eng.task.stream_seed)
    tr = record_frozen_run(eng, n_trials=n_tr, stream_seed=train_stream_seed, phase_origin_tick=0)
    te = probe_frozen_clone(eng, n_trials=n_te, stream_seed=777)

    pool = _pool_ids_for(eng, tr["readout_ids"], pool_size=int(job.get("pool_size", 100)))
    f_tr = o_window_features(tr, pool_ids=pool)
    f_te = o_window_features(te, pool_ids=pool)

    views_out: dict[str, Any] = {}
    for vname in ("o_preout_bins", "o_anticip_bins", "pop_preout_bins"):
        views_out[vname] = {
            "target": fit_eval_ridge(f_tr[vname], tr["y_target"], f_te[vname], te["y_target"], alpha=alpha),
            "cue": fit_eval_ridge(f_tr[vname], tr["y_cue"], f_te[vname], te["y_cue"], alpha=alpha),
        }
    weights_frozen = bool(torch.equal(eng.state.edge_ch[:, :, s_idx], s_init))
    primary = views_out["o_preout_bins"]["target"]
    l0_pass = bool(
        weights_frozen
        and primary["ci95_low"] > 0.5
        and primary["accuracy"] >= 0.55
        and primary["accuracy"] > primary["majority_baseline_acc"]
    )
    return {
        "seed": seed,
        "n_train_trials": n_tr,
        "n_test_trials": n_te,
        "weights_frozen_bitwise": weights_frozen,
        "mean_e_rate_hz_train": tr["mean_e_rate_hz"],
        "mean_e_rate_hz_test": te["mean_e_rate_hz"],
        "o_diff_anticip_initial_hz": tr["o_anticip"]["diff_hz"],
        "views": views_out,
        "l0_pass": l0_pass,
        "wall_sec": time.perf_counter() - t0,
    }


def level1_worker(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    seed = int(job["seed"])
    ov = copy.deepcopy(job["overrides"])
    ov.setdefault("plasticity", {})["mech_lr"] = float(job["mech_lr"])
    ov["plasticity"]["mech_tau_elig_ms"] = float(job.get("mech_tau_elig_ms", 250.0))
    n_acq = int(job.get("n_acq_trials", 50))
    n_fit = int(job.get("n_probe_fit_trials", 20))
    n_test = int(job.get("n_probe_test_trials", 30))
    do_ckpt = bool(job.get("check_ckpt", False))

    eng_pl = make_engine(seed, "A", ov, plasticity_enabled=True)
    eng_nl = make_engine(seed, "A", ov, plasticity_enabled=False)
    init_eq = bitwise_state_equal(eng_pl, eng_nl)
    assert all(init_eq.values()), f"initial paired engines differ at tick 0: {init_eq}"

    task_pl = eng_pl.task
    period_ticks = int(task_pl.period_ticks)
    s_idx = eng_pl.reg.e_idx("s_ampa")
    s_ampa_init = eng_pl.state.edge_ch[:, :, s_idx].clone()

    rec_pl = PreOutcomeRecorder(eng_pl, task_pl, n_trials=n_acq)
    rec_nl = PreOutcomeRecorder(eng_nl, eng_nl.task, n_trials=n_acq)
    nonfinite_epochs = 0
    total_acq_ticks = n_acq * period_ticks
    with torch.no_grad():
        for k in range(total_acq_ticks):
            t_tick = eng_pl.tick
            spk_pl = eng_pl.step_one()
            spk_nl = eng_nl.step_one()
            rec_pl.record_spike(t_tick, spk_pl)
            rec_nl.record_spike(t_tick, spk_nl)
            if (k + 1) % max(1, total_acq_ticks // 6) == 0:
                if not eng_pl.check_nonfinite() or not eng_nl.check_nonfinite():
                    nonfinite_epochs += 1

    fin_pl = rec_pl.finalize()
    fin_nl = rec_nl.finalize()
    s_nl_after = eng_nl.state.edge_ch[:, :, s_idx]
    nl_weights_untouched = bool(torch.equal(s_ampa_init, s_nl_after))

    n_epochs = 6
    epoch_edges = np.linspace(0, n_acq, n_epochs + 1).round().astype(int)
    acq_curve = []
    for e in range(n_epochs):
        a, b = int(epoch_edges[e]), int(epoch_edges[e + 1])
        y_t = fin_pl["y_target"][a:b]
        r_pl = fin_pl["o_anticip_rate_hz_per_trial"][a:b]
        r_nl = fin_nl["o_anticip_rate_hz_per_trial"][a:b]
        r_pl_cue = fin_pl["o_postcue_rate_hz_per_trial"][a:b]
        r_nl_cue = fin_nl["o_postcue_rate_hz_per_trial"][a:b]

        def dd(r: np.ndarray) -> float:
            m1, m0 = r[y_t == 1], r[y_t == 0]
            return float(m1.mean() - m0.mean()) if (m1.size and m0.size) else 0.0

        acq_curve.append(
            {
                "epoch": e,
                "trials": [a, b],
                "pl_anticip_diff_hz": dd(r_pl),
                "nl_anticip_diff_hz": dd(r_nl),
                "pl_postcue_diff_hz": dd(r_pl_cue),
                "nl_postcue_diff_hz": dd(r_nl_cue),
            }
        )

    ckpt_result: dict[str, Any] = {"checked": False}
    if do_ckpt:
        sd = eng_pl.state_dict()
        ref_eng = eng_pl.clone()
        extra_ticks = min(500, period_ticks)
        with torch.no_grad():
            ref_eng.step(extra_ticks)
        fresh = make_engine(seed, "A", ov, plasticity_enabled=True)
        fresh.load_state_dict(sd)
        with torch.no_grad():
            fresh.step(extra_ticks)
        mem_eq = bitwise_state_equal(ref_eng, fresh)
        file_eq: dict[str, bool] = {}
        with tempfile.TemporaryDirectory() as td:
            pth = str(Path(td) / "mc_g1_mid_acq.pt")
            eng2 = eng_pl.clone()
            eng2.save_checkpoint(pth)
            fresh2 = make_engine(seed, "A", ov, plasticity_enabled=True)
            fresh2.load_checkpoint(pth)
            with torch.no_grad():
                eng2.step(200)
                fresh2.step(200)
            file_eq = bitwise_state_equal(eng2, fresh2)
        ckpt_result = {
            "checked": True,
            "memory_state_dict_bitwise": mem_eq,
            "file_checkpoint_bitwise": file_eq,
            "all_bitwise": all(mem_eq.values()) and all(file_eq.values()),
        }

    # Frozen-clone held-out probes: all branch from tick T_acq with phase_origin = T_acq
    t_acq = int(eng_pl.tick)
    pl_fit = probe_frozen_clone(eng_pl, n_fit, stream_seed=778, phase_origin_tick=t_acq)
    nl_fit = probe_frozen_clone(eng_nl, n_fit, stream_seed=778, phase_origin_tick=t_acq)
    pl_777 = probe_frozen_clone(eng_pl, n_test, stream_seed=777, phase_origin_tick=t_acq)
    nl_777 = probe_frozen_clone(eng_nl, n_test, stream_seed=777, phase_origin_tick=t_acq)
    held_seed_pl = int(seed) * 31 + 90000
    pl_ind = probe_frozen_clone(eng_pl, n_test, stream_seed=held_seed_pl, phase_origin_tick=t_acq)
    nl_ind = probe_frozen_clone(eng_nl, n_test, stream_seed=held_seed_pl, phase_origin_tick=t_acq)

    # Canonical post-acquisition engines must not have been altered by probes
    post_probe_nl_s_unchanged = bool(torch.equal(s_ampa_init, eng_nl.state.edge_ch[:, :, s_idx]))

    pool = _pool_ids_for(eng_pl, pl_777["readout_ids"], pool_size=100)
    f_pl_fit = o_window_features(pl_fit, pool_ids=pool)
    f_nl_fit = o_window_features(nl_fit, pool_ids=pool)
    f_pl_777 = o_window_features(pl_777, pool_ids=pool)
    f_nl_777 = o_window_features(nl_777, pool_ids=pool)
    f_pl_ind = o_window_features(pl_ind, pool_ids=pool)
    f_nl_ind = o_window_features(nl_ind, pool_ids=pool)

    ridge_777: dict[str, Any] = {}
    for vname in ("o_preout_bins", "o_anticip_bins", "pop_preout_bins"):
        ridge_777[vname] = {
            "pl_target": fit_eval_ridge(f_pl_fit[vname], pl_fit["y_target"], f_pl_777[vname], pl_777["y_target"]),
            "nl_target": fit_eval_ridge(f_nl_fit[vname], nl_fit["y_target"], f_nl_777[vname], nl_777["y_target"]),
            "pl_cue": fit_eval_ridge(f_pl_fit[vname], pl_fit["y_cue"], f_pl_777[vname], pl_777["y_cue"]),
            "nl_cue": fit_eval_ridge(f_nl_fit[vname], nl_fit["y_cue"], f_nl_777[vname], nl_777["y_cue"]),
        }

    s_after_pl = eng_pl.state.edge_ch[:, :, s_idx]
    smax = float(eng_pl.cfg.plasticity.s_max_ampa)
    smin = float(eng_pl.cfg.plasticity.s_min)

    gain_777 = float(pl_777["o_anticip"]["diff_hz"] - nl_777["o_anticip"]["diff_hz"])
    gain_ind = float(pl_ind["o_anticip"]["diff_hz"] - nl_ind["o_anticip"]["diff_hz"])
    return {
        "seed": seed,
        "mech_lr": float(job["mech_lr"]),
        "mech_tau_elig_ms": float(job.get("mech_tau_elig_ms", 250.0)),
        "n_acq_trials": n_acq,
        "initial_paired_bitwise_equal": init_eq,
        "nl_weights_untouched_bitwise": nl_weights_untouched,
        "canonical_weights_unchanged_by_probes": post_probe_nl_s_unchanged,
        "nonfinite_checks_failed": nonfinite_epochs,
        "s_ampa_init_mean": float(s_ampa_init.mean().item()),
        "s_ampa_final_mean_pl": float(s_after_pl.mean().item()),
        "s_ampa_final_mean_nl": float(s_nl_after.mean().item()),
        "s_ampa_frac_at_max_pl": float((s_after_pl >= smax - 1e-5).float().mean().item()),
        "s_ampa_frac_at_min_pl": float((s_after_pl <= smin + 1e-5).float().mean().item()),
        "acq_curve": acq_curve,
        "probe_777": {
            "anticip_window_ticks": pl_777["anticip_window_ticks"],
            "pl_o_anticip": pl_777["o_anticip"],
            "nl_o_anticip": nl_777["o_anticip"],
            "pl_o_postcue": pl_777["o_postcue"],
            "nl_o_postcue": nl_777["o_postcue"],
            "gain_anticip_diff_hz": gain_777,
            "gain_postcue_diff_hz": float(pl_777["o_postcue"]["diff_hz"] - nl_777["o_postcue"]["diff_hz"]),
            "pl_mean_e_rate_hz": pl_777["mean_e_rate_hz"],
            "nl_mean_e_rate_hz": nl_777["mean_e_rate_hz"],
            "ridge": ridge_777,
        },
        "probe_individual_heldout": {
            "stream_seed": held_seed_pl,
            "pl_o_anticip_diff_hz": pl_ind["o_anticip"]["diff_hz"],
            "nl_o_anticip_diff_hz": nl_ind["o_anticip"]["diff_hz"],
            "gain_anticip_diff_hz": gain_ind,
        },
        "ckpt_bitwise": ckpt_result,
        "wall_sec": time.perf_counter() - t0,
        "cpu_sec": time.process_time() - cpu0,
    }


# ----------------------------- Stability and instrument invariants -----------------------------


def invariants_worker(job: dict[str, Any]) -> dict[str, Any]:
    torch.set_num_threads(1)
    seed = int(job.get("seed", 11))
    ov = copy.deepcopy(job["overrides"])
    ov["task"]["name"] = "delayed_reward_cue"
    eng = make_engine(seed, "A", ov, plasticity_enabled=True)
    stability_ticks = int(job.get("stability_ticks", 20000))

    exc_np = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    s_idx = eng.reg.e_idx("s_ampa")
    win_e_rates: list[float] = []
    finite_ok = True
    bounds_ok = True
    with torch.no_grad():
        for w0 in range(0, stability_ticks, 1000):
            wlen = min(1000, stability_ticks - w0)
            s_acc = 0.0
            for _ in range(wlen):
                spk = eng.step_one()
                s_acc += float(spk[0, exc_np].sum().item())
            win_e_rates.append(s_acc / max(1, int(exc_np.sum())) / (wlen / 1000.0))
            finite_ok = finite_ok and eng.check_nonfinite()
            s_col = eng.state.edge_ch[:, :, s_idx]
            bounds_ok = bounds_ok and bool(
                (s_col.min().item() >= float(eng.cfg.plasticity.s_min) - 1e-6)
                and (s_col.max().item() <= float(eng.cfg.plasticity.s_max_ampa) + 1e-6)
            )

    # Canonical immutability under clone probes & interventions
    snap = canonical_snapshot(eng)
    cl1 = eng.clone()
    cl1.task.stream_seed = 777
    cl1.task.phase_origin_tick = cl1.tick
    with torch.no_grad():
        cl1.plasticity_enabled = False
        cl1.step(600)
    cl2 = eng.clone()
    # Arm A has mech trace channels (elig); scramble elig on branch clone
    scramble_channel(cl2, target="elig", mode="permute", seed=99)
    with torch.no_grad():
        cl2.step(200)
    # Also run frozen-clone probes via public helper
    _ = probe_frozen_clone(eng, n_trials=3, stream_seed=777)
    canon_checks = canonical_unchanged(eng, snap)

    # Manifest for the stability run
    code_ver = code_version()
    manifest = build_base_manifest(
        eng,
        eng.rule,
        seed=seed,
        code_version=code_ver,
        comparison_type="in_silico_model_reliance_only",
        extra={"experiment": "mc_g1_closed_loop_stability", "mechanism_origin": "mechanistic_teacher"},
    )
    manifest = validate_manifest(manifest)

    stability_pass = bool(
        finite_ok
        and bounds_ok
        and all(canon_checks.values())
        and min(win_e_rates) > 0.3
        and max(win_e_rates) < 80.0
        and np.mean(win_e_rates[-5:]) > 0.5
        and np.mean(win_e_rates[-5:]) < 30.0
    )
    return {
        "seed": seed,
        "stability_ticks": stability_ticks,
        "mean_e_rate_hz": float(np.mean(win_e_rates)),
        "min_1s_e_rate_hz": float(np.min(win_e_rates)),
        "max_1s_e_rate_hz": float(np.max(win_e_rates)),
        "final_5s_mean_e_rate_hz": float(np.mean(win_e_rates[-5:])),
        "finite_ok": bool(finite_ok),
        "s_bounds_ok": bool(bounds_ok),
        "canonical_unchanged_checks": canon_checks,
        "stability_pass": stability_pass,
        "manifest": manifest,
    }


# ----------------------------- Orchestration & reporting -----------------------------


def run_pool(fn: Any, jobs: list[Any], workers: int, progress_name: str = "", progress_jsonl: Path | None = None) -> list[Any]:
    label = progress_name or getattr(fn, "__name__", "pool")
    t0 = time.perf_counter()
    results: list[Any] = []

    def _record(i: int, r: Any) -> None:
        results.append(r)
        if progress_jsonl is not None:
            progress_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with open(progress_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps({"i": i, "result": r}, allow_nan=False) + "\n")
        print(f"[{label}] completed {len(results)}/{len(jobs)} (wall {time.perf_counter() - t0:.1f}s)", flush=True)

    if workers <= 1 or len(jobs) <= 1:
        for i, j in enumerate(jobs):
            _record(i, fn(j))
        return results
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap(fn, jobs, chunksize=1)):
            _record(i, r)
    return results


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_plant_part(out_data: Path | None, work_dir: Path, workers: int, num_cells: int, measure_ms: int, samples: int) -> dict[str, Any]:
    cfg0 = MicrocircuitConfig()
    rng = np.random.default_rng(123)
    params: list[tuple[int, dict[str, float], dict[str, Any]]] = [
        (
            -1,
            {
                "ext_e_hz": cfg0.background.ext_e_hz,
                "ext_i_hz": cfg0.background.ext_i_hz,
                "q_bg_e": cfg0.background.q_bg_e,
                "q_bg_i": cfg0.background.q_bg_i,
            },
            {"num_cells": num_cells, "mean_in_degree": 40.0, "seed": 123, "measure_ms": measure_ms, "warmup_ms": 200, "target_e_rate_hz": 4.0},
        )
    ]
    for i in range(samples):
        qe = float(np.exp(rng.uniform(np.log(0.0015), np.log(0.03))))
        qi = float(qe * np.exp(rng.uniform(np.log(0.5), np.log(1.8))))
        ext_e = float(np.exp(rng.uniform(np.log(3000.0), np.log(80000.0))))
        ext_i = float(np.exp(rng.uniform(np.log(2000.0), np.log(60000.0))))
        common = {"num_cells": num_cells, "mean_in_degree": 40.0, "seed": 123, "measure_ms": measure_ms, "warmup_ms": 200, "target_e_rate_hz": 4.0}
        params.append((i, {"ext_e_hz": ext_e, "ext_i_hz": ext_i, "q_bg_e": qe, "q_bg_i": qi}, common))

    results = run_pool(plant_candidate_worker, params, workers)
    ranked = sorted(results, key=lambda r: r["score"])
    passing = [r for r in ranked if r["slice_gate_pass"]]
    chosen = passing[0] if passing else ranked[0]

    # Verify chosen background across 2 extra independent topology/RNG seeds and in closed-loop with M_env pulses
    verify_jobs = []
    for vseed in (123, 456, 789):
        common_v = {"num_cells": num_cells, "mean_in_degree": 40.0, "seed": vseed, "measure_ms": measure_ms, "warmup_ms": 200, "target_e_rate_hz": 4.0}
        bg_d = {k: chosen[k] for k in ("ext_e_hz", "ext_i_hz", "q_bg_e", "q_bg_i")}
        verify_jobs.append((1000 + vseed, bg_d, common_v))
    ver_res = run_pool(plant_candidate_worker, verify_jobs, workers)
    cl_jobs = [(chosen, {"num_cells": num_cells, "mean_in_degree": 40.0, "seed": s, "closed_loop_ms": 6000}) for s in (321, 654)]
    cl_res = run_pool(plant_closed_loop_worker, cl_jobs, workers)

    # Choose background for G1 slice runs: use chosen candidate if it passes on multiple seeds, else G0 default if it passes
    chosen_bg = {k: float(chosen[k]) for k in ("ext_e_hz", "ext_i_hz", "q_bg_e", "q_bg_i")}
    multi_seed_ok = sum(1 for r in ver_res if r["slice_gate_pass"]) >= 2
    summary = {
        "num_cells": num_cells,
        "mean_in_degree": 40.0,
        "measure_ms": measure_ms,
        "warmup_ms": 200,
        "n_candidates": len(results),
        "n_candidates_passing_slice_gate": len(passing),
        "slice_gate_definition": "1 <= E_rate <= 8 Hz, 0.7 <= CV_E <= 1.3, sync_max20/mean < 2.0, active_frac_E >= 0.95",
        "chosen_background": chosen_bg,
        "chosen_candidate": chosen,
        "chosen_passes_multiseed_open_loop": multi_seed_ok,
        "chosen_multiseed_verification": ver_res,
        "chosen_closed_loop_armA_plasticity_on": cl_res,
        "candidates_ranked": ranked,
        "code_version": code_version(),
    }
    if out_data is not None:
        write_json(out_data / "mc_g1_plant_sweep.json", summary)
    write_json(work_dir / "plant_sweep_full.json", summary)
    return summary


def run_calib_part(
    out_data: Path | None,
    work_dir: Path,
    workers: int,
    background_override: dict[str, float] | None,
    n_calib_seeds: int,
    quick: bool,
) -> dict[str, Any]:
    calib_seeds = CALIB_SEEDS[: max(3, n_calib_seeds)] if not quick else CALIB_SEEDS[:2]
    ridge_sanity = ridge_sanity_check()
    ridge_ok = ridge_sanity["noiseless_r2"] > 0.99 and ridge_sanity["binary_sanity_acc"] >= 0.95

    n_tr_l0 = 24 if quick else 50
    n_te_l0 = 20 if quick else 80
    l0_grid: list[dict[str, Any]] = []
    for cue_amp in ((3.0,) if quick else (2.0, 4.0)):
        for tonic in ((0.03,) if quick else (0.0, 0.01)):
            for sens_n in ((20,) if quick else (50,)):
                l0_grid.append(
                    {
                        "task_extra": {"cue_amplitude": cue_amp, "readout_tonic_conductance": tonic, "sensory_cells_per_cue": sens_n},
                        "label": f"cue{cue_amp}_tonic{tonic}_sens{sens_n}",
                    }
                )

    graph_ov = {"num_cells": 200, "mean_in_degree": 20} if quick else {}
    l0_jobs = []
    for g_idx, g in enumerate(l0_grid):
        for s in calib_seeds:
            ov = make_overrides(graph_extra=graph_ov, task_extra=g["task_extra"], background_extra=background_override)
            l0_jobs.append({"seed": s, "overrides": ov, "n_train_trials": n_tr_l0, "n_test_trials": n_te_l0, "grid_idx": g_idx})
    l0_raw = run_pool(level0_worker, l0_jobs, workers)

    l0_summary = []
    for g_idx, g in enumerate(l0_grid):
        # pool.map preserves order; group by grid_idx tag stored on jobs
        rows = [l0_raw[i] for i in range(len(l0_jobs)) if l0_jobs[i]["grid_idx"] == g_idx]
        mean_acc = float(np.mean([r["views"]["o_preout_bins"]["target"]["accuracy"] for r in rows]))
        mean_ci_low = float(np.mean([r["views"]["o_preout_bins"]["target"]["ci95_low"] for r in rows]))
        n_pass = sum(1 for r in rows if r["l0_pass"])
        l0_summary.append(
            {
                "grid_idx": g_idx,
                "label": g["label"],
                "task_extra": g["task_extra"],
                "mean_acc_target_o_preout": mean_acc,
                "mean_ci95_low_target": mean_ci_low,
                "mean_acc_cue_o_preout": float(np.mean([r["views"]["o_preout_bins"]["cue"]["accuracy"] for r in rows])),
                "mean_acc_target_o_anticip": float(np.mean([r["views"]["o_anticip_bins"]["target"]["accuracy"] for r in rows])),
                "mean_acc_target_pop_preout": float(np.mean([r["views"]["pop_preout_bins"]["target"]["accuracy"] for r in rows])),
                "n_seeds_l0_pass": n_pass,
                "n_seeds": len(rows),
            }
        )
    l0_passing = [x for x in l0_summary if x["n_seeds_l0_pass"] >= max(1, len(calib_seeds) - 1) and x["mean_acc_target_o_preout"] >= 0.55]
    chosen_l0 = max(l0_passing or l0_summary, key=lambda x: (x["n_seeds_l0_pass"] >= max(1, len(calib_seeds) - 1), x["mean_acc_target_o_preout"]))
    chosen_task_extra = dict(l0_grid[chosen_l0["grid_idx"]]["task_extra"])
    base_ov_l0 = make_overrides(graph_extra=graph_ov, task_extra=chosen_task_extra, background_extra=background_override)

    # Bounded Level 1 calibration on calibration seeds ONLY
    l1_grid = (
        [{"mech_lr": 0.02, "mech_tau_elig_ms": 250.0}]
        if quick
        else [
            {"mech_lr": 0.005, "mech_tau_elig_ms": 250.0},
            {"mech_lr": 0.015, "mech_tau_elig_ms": 250.0},
            {"mech_lr": 0.03, "mech_tau_elig_ms": 250.0},
            {"mech_lr": 0.06, "mech_tau_elig_ms": 250.0},
        ]
    )
    n_acq = 16 if quick else 60
    n_fit = 12 if quick else 30
    n_test = 16 if quick else 40
    l1_jobs = []
    for c_idx, c in enumerate(l1_grid):
        for s in calib_seeds:
            l1_jobs.append(
                {
                    "seed": s,
                    "overrides": base_ov_l0,
                    "mech_lr": c["mech_lr"],
                    "mech_tau_elig_ms": c["mech_tau_elig_ms"],
                    "n_acq_trials": n_acq,
                    "n_probe_fit_trials": n_fit,
                    "n_probe_test_trials": n_test,
                    "check_ckpt": False,
                    "calib_idx": c_idx,
                }
            )
    l1_raw = run_pool(level1_worker, l1_jobs, workers)
    l1_summary = []
    for c_idx, c in enumerate(l1_grid):
        rows = [l1_raw[i] for i in range(len(l1_jobs)) if l1_jobs[i]["calib_idx"] == c_idx]
        gains = [r["probe_777"]["gain_anticip_diff_hz"] for r in rows]
        mean_pl_e_rate = float(np.mean([r["probe_777"]["pl_mean_e_rate_hz"] for r in rows]))
        mean_sat = float(np.mean([r["s_ampa_frac_at_max_pl"] for r in rows]))
        mean_gain_777 = float(np.mean(gains))
        penalty_rate = 5.0 if mean_pl_e_rate > 25.0 else 0.0
        penalty_sat = 5.0 if mean_sat > 0.3 else 0.0
        sel_score = mean_gain_777 - penalty_rate - penalty_sat
        l1_summary.append(
            {
                "calib_idx": c_idx,
                **c,
                "mean_gain_anticip_diff_hz_777": mean_gain_777,
                "mean_gain_ind_heldout_hz": float(np.mean([r["probe_individual_heldout"]["gain_anticip_diff_hz"] for r in rows])),
                "n_seeds_positive_gain": int(sum(1 for g in gains if g > 0)),
                "mean_s_ampa_frac_at_max_pl": mean_sat,
                "mean_pl_probe_e_rate_hz": mean_pl_e_rate,
                "mean_nl_probe_e_rate_hz": float(np.mean([r["probe_777"]["nl_mean_e_rate_hz"] for r in rows])),
                "penalty_rate": penalty_rate,
                "penalty_sat": penalty_sat,
                "selection_score": sel_score,
                "mean_pl_ridge_target_acc": float(
                    np.mean([r["probe_777"]["ridge"]["o_preout_bins"]["pl_target"]["accuracy"] for r in rows])
                ),
                "mean_nl_ridge_target_acc": float(
                    np.mean([r["probe_777"]["ridge"]["o_preout_bins"]["nl_target"]["accuracy"] for r in rows])
                ),
                "mean_nl_weights_untouched": all(r["nl_weights_untouched_bitwise"] for r in rows),
            }
        )
    # Pre-registered selection rule (locked_config.json): max selection_score (ties -> smaller mech_lr)
    best_l1 = max(l1_summary, key=lambda x: (round(x["selection_score"], 9), -x["mech_lr"]))
    chosen_plast = {
        "mech_lr": best_l1["mech_lr"],
        "mech_tau_elig_ms": best_l1["mech_tau_elig_ms"],
        "mech_mult_soft": False,
        "plasticity_interval_ticks": 5,
        "mech_mod_source": "m_env",
    }
    locked_ov = make_overrides(
        graph_extra=graph_ov, task_extra=chosen_task_extra, plast_extra=chosen_plast, background_extra=background_override
    )
    locked = {
        "overrides": locked_ov,
        "n_acq_trials": n_acq,
        "n_probe_fit_trials": n_fit,
        "n_probe_test_trials": n_test,
        "l0_n_train_trials": n_tr_l0,
        "l0_n_test_trials": n_te_l0,
        "chosen_l0_candidate": chosen_l0,
        "chosen_l1_candidate": best_l1,
        "calib_seeds": calib_seeds,
        "gate_seeds_reserved": GATE_SEEDS,
        "ridge_sanity": ridge_sanity,
        "ridge_sanity_pass": ridge_ok,
        "protocol_pre_registered_before_gate": {
            "primary_metric": "O differential rate (Hz, c_plus minus other cue) in [anticip_start, out_start) on frozen clone (plasticity OFF, f_theta frozen) on common stream 777",
            "secondary_metric": "same on per-seed held-out stream seed*31+90000",
            "l0_pass_rule": "mean accuracy target on o_preout_bins across >=5 fresh seeds >= 0.55, >=60% of seeds individually l0_pass (per-seed CI95_low>0.5, acc>=0.55, acc>majority), all weights bitwise frozen, ridge_sanity pass",
            "l1_calib_selection_score": "mean_gain_777 - (5.0 if mean_pl_probe_e_rate_hz > 25 Hz else 0) - (5.0 if mean_s_ampa_frac_at_max_pl > 0.3 else 0); tie-break smaller mech_lr",
            "l1_pass_rule": ">=5 fresh seeds; exact paired sign-flip permutation p_one_sided < 0.05 on per-seed gain_777; mean gain_777 > 0 and mean gain_ind_heldout > 0; nl weights bitwise unchanged; nonfinite checks zero (sign test also reported)",
        },
        "l0_grid_summary": l0_summary,
        "l1_grid_summary": l1_summary,
        "code_version": code_version(),
    }
    write_json(work_dir / "calib.json", {"l0": l0_summary, "l1": l1_summary})
    write_json(work_dir / "locked_config.json", locked)
    if not quick and out_data is not None:
        write_json(out_data / "mc_g1_calib_locked.json", locked)
    return locked


def _l0_gate_aggregate(rows: list[dict[str, Any]], ridge_ok: bool) -> dict[str, Any]:
    accs = [r["views"]["o_preout_bins"]["target"]["accuracy"] for r in rows]
    ci_lows = [r["views"]["o_preout_bins"]["target"]["ci95_low"] for r in rows]
    n_pass = sum(1 for r in rows if r["l0_pass"])
    mean_acc = float(np.mean(accs))
    group_pass = bool(ridge_ok and mean_acc >= 0.55 and (n_pass >= max(1, int(np.ceil(0.6 * len(rows))))) and all(r["weights_frozen_bitwise"] for r in rows))
    return {
        "n_seeds": len(rows),
        "mean_acc_target_o_preout": mean_acc,
        "mean_ci95_low_per_seed": float(np.mean(ci_lows)),
        "n_seeds_individually_passing_l0": n_pass,
        "mean_acc_target_o_anticip": float(np.mean([r["views"]["o_anticip_bins"]["target"]["accuracy"] for r in rows])),
        "mean_acc_target_pop_preout": float(np.mean([r["views"]["pop_preout_bins"]["target"]["accuracy"] for r in rows])),
        "mean_acc_cue_o_preout": float(np.mean([r["views"]["o_preout_bins"]["cue"]["accuracy"] for r in rows])),
        "ridge_sanity_pass": ridge_ok,
        "l0_gate_pass": group_pass,
    }


def run_gate_part(
    out_data: Path | None,
    work_dir: Path,
    workers: int,
    locked: dict[str, Any],
    seeds: list[int],
    stability_ticks: int,
    write_docs: bool = True,
) -> dict[str, Any]:
    ov = locked["overrides"]
    n_l0_seeds = len(seeds)
    l0_jobs = [
        {
            "seed": s,
            "overrides": ov,
            "n_train_trials": int(locked.get("l0_n_train_trials", 50)),
            "n_test_trials": int(locked.get("l0_n_test_trials", 80)),
        }
        for s in seeds[:n_l0_seeds]
    ]
    l1_jobs = [
        {
            "seed": s,
            "overrides": ov,
            "mech_lr": float(ov["plasticity"]["mech_lr"]),
            "mech_tau_elig_ms": float(ov["plasticity"]["mech_tau_elig_ms"]),
            "n_acq_trials": int(locked["n_acq_trials"]),
            "n_probe_fit_trials": int(locked["n_probe_fit_trials"]),
            "n_probe_test_trials": int(locked["n_probe_test_trials"]),
            "check_ckpt": (i == 0),
        }
        for i, s in enumerate(seeds)
    ]
    inv_job = [{"seed": seeds[0], "overrides": ov, "stability_ticks": stability_ticks}]

    t_start = time.perf_counter()
    l0_rows = run_pool(level0_worker, l0_jobs, workers)
    l1_rows = run_pool(level1_worker, l1_jobs, workers)
    inv_rows = run_pool(invariants_worker, inv_job, 1)
    wall_total = time.perf_counter() - t_start

    ridge_ok = bool(locked["ridge_sanity_pass"])
    l0_agg = _l0_gate_aggregate(l0_rows, ridge_ok)
    gains_777 = [r["probe_777"]["gain_anticip_diff_hz"] for r in l1_rows]
    gains_ind = [r["probe_individual_heldout"]["gain_anticip_diff_hz"] for r in l1_rows]
    non_ties = sum(1 for g in gains_777 if abs(g) > 1e-12)
    wins = sum(1 for g in gains_777 if g > 1e-12)
    sign_p = sign_test_p_one_sided(wins, non_ties)
    perm_p = paired_permutation_p_one_sided(gains_777)
    s777 = summary_stats(gains_777)
    sind = summary_stats(gains_ind)
    nl_untouched_all = all(r["nl_weights_untouched_bitwise"] for r in l1_rows)
    ckpt_rows = [r["ckpt_bitwise"] for r in l1_rows if r["ckpt_bitwise"].get("checked")]
    ckpt_all = all(c["all_bitwise"] for c in ckpt_rows) and len(ckpt_rows) > 0

    ridge_acc_pl = float(
        np.mean([r["probe_777"]["ridge"]["o_preout_bins"]["pl_target"]["accuracy"] for r in l1_rows])
    )
    ridge_acc_nl = float(
        np.mean([r["probe_777"]["ridge"]["o_preout_bins"]["nl_target"]["accuracy"] for r in l1_rows])
    )
    l1_gate_pass = bool(
        len(seeds) >= 5
        and perm_p < 0.05
        and s777["mean"] > 0.0
        and sind["mean"] > 0.0
        and nl_untouched_all
        and all(r["nonfinite_checks_failed"] == 0 for r in l1_rows)
    )
    inv = inv_rows[0]
    gate_passed = bool(l0_agg["l0_gate_pass"] and l1_gate_pass and inv["stability_pass"] and ckpt_all)

    code_ver = code_version()
    manifests = []
    for r in l1_rows:
        m = build_base_manifest(
            MicrocircuitConfig.for_arm("A", seed=r["seed"], overrides=ov),
            None,
            seed=r["seed"],
            code_version=code_ver,
            comparison_type="in_silico_model_reliance_only",
            convergence_evidence={"n_seeds_in_study": len(seeds), "sign_test_p_gain_777": sign_p},
            causal_ablation_evidence={"paired_ablation": "plasticity_enabled True vs False from tick 0 on common random streams, frozen-clone probe"},
            extra={"mechanism_origin": "mechanistic_teacher", "training_signal": "none_mechanistic_local_equations", "experiment": "mc_g1_level1"},
        )
        manifests.append(validate_manifest(m))

    summary = {
        "gate_name": "G1_vertical_slice_gate",
        "code_version": code_ver,
        "seeds": seeds,
        "locked_config": locked,
        "l0": l0_agg,
        "l0_per_seed": l0_rows,
        "l1": {
            "l1_gate_pass": l1_gate_pass,
            "gain_777_summary_hz": s777,
            "gain_individual_heldout_summary_hz": sind,
            "sign_test_wins": wins,
            "sign_test_non_ties": non_ties,
            "sign_test_p_one_sided": sign_p,
            "paired_permutation_p_one_sided": perm_p,
            "mean_pl_ridge_target_acc_777": ridge_acc_pl,
            "mean_nl_ridge_target_acc_777": ridge_acc_nl,
            "mean_pl_o_anticip_diff_777": float(np.mean([r["probe_777"]["pl_o_anticip"]["diff_hz"] for r in l1_rows])),
            "mean_nl_o_anticip_diff_777": float(np.mean([r["probe_777"]["nl_o_anticip"]["diff_hz"] for r in l1_rows])),
            "nl_weights_untouched_all_seeds": nl_untouched_all,
            "mean_s_ampa_frac_at_max_pl": float(np.mean([r["s_ampa_frac_at_max_pl"] for r in l1_rows])),
            "mean_s_ampa_init_to_final_pl": [
                float(np.mean([r["s_ampa_init_mean"] for r in l1_rows])),
                float(np.mean([r["s_ampa_final_mean_pl"] for r in l1_rows])),
            ],
            "ckpt_bitwise_all_checked": ckpt_all,
            "ckpt_checks": ckpt_rows,
        },
        "l1_per_seed": l1_rows,
        "closed_loop_and_invariants": inv,
        "manifests": manifests,
        "wall_total_sec": wall_total,
        "gate_passed": gate_passed,
    }
    write_json(work_dir / "gate_full.json", summary)
    if out_data is not None:
        write_json(out_data / "mc_g1_gate.json", summary)

    if write_docs:
        md_block = render_g1_markdown(summary)
        exp_path = ROOT / "docs" / "EXPERIMENTS.md"
        existing = exp_path.read_text(encoding="utf-8")
        begin, end = "<!-- MC_G1_BEGIN -->", "<!-- MC_G1_END -->"
        if begin in existing and end in existing:
            pre = existing.split(begin)[0]
            post = existing.split(end)[1]
            new_txt = pre + begin + "\n" + md_block + "\n" + end + post
        else:
            new_txt = existing.rstrip() + "\n\n" + begin + "\n" + md_block + "\n" + end + "\n"
        exp_path.write_text(new_txt, encoding="utf-8")
    return summary


def render_g1_markdown(s: dict[str, Any]) -> str:
    cs_un = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    l0 = s["l0"]
    l1 = s["l1"]
    inv = s["closed_loop_and_invariants"]
    lines = [
        "## Microcircuit G1 — vertical slice, plant sweep, and Level 0/1 learnability gate",
        "",
        f"- Overall G1 gate passed: **{s['gate_passed']}** (`code_version={s['code_version']}`).",
        f"- Plant: `N={s['locked_config']['overrides']['graph']['num_cells']}`, `mean_in_degree={s['locked_config']['overrides']['graph']['mean_in_degree']}`, fixed positions, Gaussian `P(d)`, AMPA/NMDA(Mg²⁺)/GABA_A, axonal delays, arm A local 3-factor eligibility (`pre/post` traces + `M_env`).",
        f"- Task: `delayed_reward_cue` (`reversible=False` acquisition, period `{s['locked_config']['overrides']['task']['period_ms']}` ms, cue `{s['locked_config']['overrides']['task']['cue_duration_ms']}` ms after `{s['locked_config']['overrides']['task']['sensory_delay_ms']}` ms sensory delay, cue-offset-to-outcome delay `{s['locked_config']['overrides']['task']['reward_delay_ms']}` ms, `M_env` amplitude `{s['locked_config']['overrides']['task']['reward_amplitude']}` purely modulatory — never injected as membrane current).",
        f"- Locked calibration settings (chosen on calibration seeds `{s['locked_config']['calib_seeds']}` only; gate seeds `{s['seeds']}` never used in calibration): `mech_lr={s['locked_config']['overrides']['plasticity']['mech_lr']}`, `mech_tau_elig_ms={s['locked_config']['overrides']['plasticity']['mech_tau_elig_ms']}`, acquisition `{s['locked_config']['n_acq_trials']}` trials.",
        "",
        "### Level 0 — information presence on frozen initial clone (plasticity never enabled)",
        "",
        f"- Ridge synthetic sanity (`noiseless_r2 > 0.99`, `binary_sanity_acc >= 0.95`): **{l0['ridge_sanity_pass']}**.",
        f"- Held-out `stream_seed=777` target (`cue == c_plus`) decoding from pre-outcome binned `O` spike counts (`o_preout_bins`): mean acc **{l0['mean_acc_target_o_preout']:.3f}** (chance/majority baseline reported per seed in `mc_g1_gate.json`), mean per-seed CI95 low {l0['mean_ci95_low_per_seed']:.3f}; individually passing seeds `{l0['n_seeds_individually_passing_l0']}/{l0['n_seeds']}`.",
        f"- Secondary L0 views: `o_anticip_bins` (strict pre-outcome anticipation window only) mean acc {l0['mean_acc_target_o_anticip']:.3f}; `pop_preout_bins` (100 non-O exc cells) mean acc {l0['mean_acc_target_pop_preout']:.3f}; `cue` identity from `o_preout_bins` mean acc {l0['mean_acc_cue_o_preout']:.3f}.",
        f"- Level 0 gate pass: **{l0['l0_gate_pass']}**.",
        "",
        "### Level 1 — arm A local plasticity, frozen-clone held-out probes (`f_theta` frozen, plasticity OFF during probe)",
        "",
        f"- Primary internal behavioural metric: `O` differential firing rate (Hz, `c_plus` trials minus other-cue trials) in anticipation window `[{s['l1_per_seed'][0]['probe_777']['anticip_window_ticks'][0]}, {s['l1_per_seed'][0]['probe_777']['anticip_window_ticks'][1]})` ticks, strictly before `M_env` onset.",
        f"- Common probe `777` paired gain (`plastic` minus `no_learning` from identical initial state): mean **{l1['gain_777_summary_hz']['mean']:.4f} Hz** ± std {l1['gain_777_summary_hz']['std']:.4f} (`n={l1['gain_777_summary_hz']['n']}`); exact paired sign-flip permutation one-sided `p = {l1['paired_permutation_p_one_sided']:.5f}` (primary test); exact one-sided sign test `{l1['sign_test_wins']}/{l1['sign_test_non_ties']}` wins, `p = {l1['sign_test_p_one_sided']:.5f}`.",
        f"- Per-seed independent held-out streams paired gain: mean **{l1['gain_individual_heldout_summary_hz']['mean']:.4f} Hz** ± std {l1['gain_individual_heldout_summary_hz']['std']:.4f}.",
        f"- Raw probe `O` anticipation diff: `plastic` {l1['mean_pl_o_anticip_diff_777']:.4f} Hz vs `no_learning` {l1['mean_nl_o_anticip_diff_777']:.4f} Hz.",
        f"- Paired external ridge observer (fit on separate stream `778` of each frozen clone, tested on `777`, pre-outcome `O` bins) target acc: `plastic` **{l1['mean_pl_ridge_target_acc_777']:.3f}** vs `no_learning` **{l1['mean_nl_ridge_target_acc_777']:.3f}**.",
        f"- No-learning control synaptic `s_ampa` bitwise unchanged from init on all seeds: **{l1['nl_weights_untouched_all_seeds']}**. Mean `s_ampa` (plastic arm) init → post-acq: {l1['mean_s_ampa_init_to_final_pl'][0]:.3f} → {l1['mean_s_ampa_init_to_final_pl'][1]:.3f} (fraction clamped at `s_max`: {l1['mean_s_ampa_frac_at_max_pl']:.3f}).",
        f"- Bitwise CPU checkpoint resume mid-acquisition (memory + file checkpoint) all checked: **{l1['ckpt_bitwise_all_checked']}**.",
        f"- Level 1 gate pass: **{l1['l1_gate_pass']}**.",
        f"- Table below compares model-internal measurements (`Claim scope` uses `unmatched_prediction`, `algorithmic_level_only`); per-seed manifests in `mc_g1_gate.json` retain their exact recorded `comparison_type` tags verbatim.",
        "",
        "### Closed-loop stability and canonical isolation",
        "",
        f"- Closed-loop task-driven run `{inv['stability_ticks']}` ms with plasticity ON: mean E rate {inv['mean_e_rate_hz']:.2f} Hz (1 s windows min {inv['min_1s_e_rate_hz']:.2f}, max {inv['max_1s_e_rate_hz']:.2f}, final 5 s mean {inv['final_5s_mean_e_rate_hz']:.2f} Hz); finite tensors ok `{inv['finite_ok']}`, `s_*` bounds ok `{inv['s_bounds_ok']}`.",
        f"- Canonical organism tensors, `tick`, RNG sub-streams, `EventBus` counter, and task state all unchanged by branch-clone probes and `elig` scramble intervention: **{all(inv['canonical_unchanged_checks'].values())}**. Pass: **{inv['stability_pass']}**.",
        "",
        "| Seed | L0 target acc (`o_preout_bins`) | L1 gain 777 (Hz) | L1 gain held-out (Hz) | Ridge target acc `plastic` / `no_learning` | `s_max` frac (`plastic`) | Claim scope |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r0, r1 in zip(s["l0_per_seed"], s["l1_per_seed"]):
        acc0 = r0["views"]["o_preout_bins"]["target"]["accuracy"]
        racc_p = r1["probe_777"]["ridge"]["o_preout_bins"]["pl_target"]["accuracy"]
        racc_n = r1["probe_777"]["ridge"]["o_preout_bins"]["nl_target"]["accuracy"]
        lines.append(
            f"| {r1['seed']} | {acc0:.3f} | {r1['probe_777']['gain_anticip_diff_hz']:+.4f} | {r1['probe_individual_heldout']['gain_anticip_diff_hz']:+.4f} | {racc_p:.3f} / {racc_n:.3f} | {r1['s_ampa_frac_at_max_pl']:.3f} | {cs_un} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("plant", "calib", "gate", "render", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--num-cells", type=int, default=1000)
    ap.add_argument("--measure-ms", type=int, default=1500)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--stability-ticks", type=int, default=20000)
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in GATE_SEEDS))
    ap.add_argument("--locked", type=str, default="results/mc_experiments/g1/locked_config.json")
    ap.add_argument("--quick", action="store_true", help="small smoke run writing only to work-dir (never overwrites docs/data)")
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/g1")
    args = ap.parse_args()

    work_dir = ROOT / args.work_dir
    out_data = ROOT / "docs" / "data"
    workers = max(1, int(args.workers))
    locked_in = json.loads(Path(ROOT / args.locked).read_text()) if Path(ROOT / args.locked).exists() else None

    docs_target = None if args.quick else out_data
    if args.part == "render":
        sp = out_data / "mc_g1_gate.json"
        s_obj = json.loads(sp.read_text(encoding="utf-8"))
        md = render_g1_markdown(s_obj)
        exp_path = ROOT / "docs" / "EXPERIMENTS.md"
        existing = exp_path.read_text(encoding="utf-8")
        begin, end = "<!-- MC_G1_BEGIN -->", "<!-- MC_G1_END -->"
        if begin in existing and end in existing:
            new_txt = existing.split(begin)[0] + begin + "\n" + md + "\n" + end + existing.split(end)[1]
        else:
            new_txt = existing.rstrip() + "\n\n" + begin + "\n" + md + "\n" + end + "\n"
        exp_path.write_text(new_txt, encoding="utf-8")
        print("[g1 render] re-rendered EXPERIMENTS.md MC_G1 block with Claim scope column (no new simulations)", flush=True)
        return

    plant_summary = None
    if args.part in ("plant", "all"):
        nc = 240 if args.quick else args.num_cells
        ms = 600 if args.quick else args.measure_ms
        nsamp = 8 if args.quick else args.samples
        plant_summary = run_plant_part(docs_target, work_dir, workers, nc, ms, nsamp)
        print(f"[plant] passing candidates: {plant_summary['n_candidates_passing_slice_gate']}/{plant_summary['n_candidates']}, chosen bg {plant_summary['chosen_background']}", flush=True)

    background_override = None
    if plant_summary is not None:
        background_override = {k: v for k, v in plant_summary["chosen_background"].items()}

    if args.part in ("calib", "all"):
        locked = run_calib_part(docs_target, work_dir, workers, background_override, 3, args.quick)
        print(f"[calib] locked mech_lr={locked['chosen_l1_candidate']['mech_lr']} task_extra={locked['chosen_l0_candidate']['task_extra']}", flush=True)
    else:
        locked = locked_in

    if args.part in ("gate", "all"):
        if locked is None:
            raise SystemExit("--part gate requires an existing locked_config.json (run --part calib or all first)")
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        st = 4000 if args.quick else args.stability_ticks
        s = run_gate_part(docs_target, work_dir, workers, locked, seeds, st, write_docs=not args.quick)
        print(f"[gate] gate_passed={s['gate_passed']} L0={s['l0']['l0_gate_pass']} L1={s['l1']['l1_gate_pass']} stability={s['closed_loop_and_invariants']['stability_pass']}", flush=True)


if __name__ == "__main__":
    main()
