#!/usr/bin/env python3
"""R3 measured-benefit comparison: A (mechanistic) vs B (distilled) vs C (hybrid residual).

Pre-registered in D36 (docs/DESIGN_DECISIONS.md):
- A origin = mechanistic_teacher; B origin = distilled_from_teacher (training_signal =
  teacher_local_transition_regression_inverse_variance_weighted); C origin = hybrid_residual.
- Never claim B or C plasticity is emergent. Canonical label: distilled and hard-coded
  microscopic biophysics, potentially producing emergent collective computation and organization.
- B distillation: supervised local transition regression on A's recorded transitions on touched
  pairs (LearnedRule.compute_delta_pairs called on exact recorded mat_p via lightweight state view
  whose topology/m_env indexing matches real MicrocircuitState semantics — unit-tested).
- C residual: TBPTT on high-level functional objective (segment mean-rate MSE in Hz^2 + rate bound
  + s_* energy regularizer), starting from zero-init residual (C == A bitwise at init, verified).
- D36 item 5 differentiability-enabled calibration test: CEM on A's 3 mechanistic scalar parameters
  vs Adam gradient descent on distilled-B local network parameters, same target summary statistics,
  same initial state & RNG streams (common random numbers), best-on-target model selection for both,
  held-out stream summary loss and loss-vs-wall-time curves reported.
- Decision rule: keep A default unless B or C demonstrates pre-specified measured benefit.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ncalive_brain.checkpoint import code_version, cpu_clone_tree, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.evaluation import probe_frozen_clone, paired_permutation_p_one_sided, summary_stats
from ncalive_brain.microcircuit.meta import functional_objective_loss, rollout_window, tbptt_detach
from ncalive_brain.microcircuit.provenance import build_base_manifest, claim_scope_label, validate_manifest
from ncalive_brain.microcircuit.tasks import DelayedRewardCueTask, create_task_for_engine, seed_for_c_plus
from ncalive_brain.rng import RngBundle

ABC_CANONICAL_LABEL = (
    "distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"
)


def boost_self() -> None:
    try:
        subprocess.run(["taskpolicy", "-B", "-p", str(os.getpid())], capture_output=True, check=False)
    except Exception:
        pass


R3_ALLOWED_GROUPS = [
    "edge_strength", "pre_event", "post_event", "mod_env",
    "edge_latent", "pre_trace", "post_trace", "elig",
]

R3_GRAPH = {
    "num_cells": 256,
    "mean_in_degree": 32.0,
    "e_fraction": 0.8,
    "sigma_um": 150.0,
    "extent_um": [400.0, 400.0, 300.0],
}

R3_TASK = {
    "name": "delayed_reward_cue",
    "period_ms": 240.0,
    "sensory_delay_ms": 5.0,
    "cue_duration_ms": 25.0,
    "reward_delay_ms": 65.0,
    "reward_duration_ms": 20.0,
    "reward_amplitude": 1.0,
    "m_env_unrewarded_amplitude": -1.0,
    "cue_amplitude": 4.0,
    "sensory_cells_per_cue": 16,
    "readout_cells_per_group": 24,
    "reversible": False,
    "block_trials": 8,
    "readout_tonic_conductance": 0.01,
    "target_high_rate_hz": 12.0,
}


def r3_cfg(arm: str, seed: int, overrides: dict[str, Any] | None = None) -> MicrocircuitConfig:
    ov: dict[str, Any] = {
        "graph": dict(R3_GRAPH),
        "task": dict(R3_TASK),
        "plasticity": {
            "mech_lr": 0.03,
            "mech_tau_elig_ms": 200.0,
            "mech_mult_soft": False,
            "learn_ds_gain": 0.5 if arm == "B" else 0.05,
        },
    }
    if arm == "B":
        ov["input_diet"] = {"allowed_groups": list(R3_ALLOWED_GROUPS), "edge_hidden": 48, "edge_layers": 2}
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(ov.get(k), dict):
                d = dict(ov[k])
                d.update(v)
                ov[k] = d
            else:
                ov[k] = v
    cfg = MicrocircuitConfig.for_arm(arm, seed=seed, overrides=ov)
    if arm == "B":
        cfg.input_diet.allowed_groups = list(R3_ALLOWED_GROUPS)
        cfg.input_diet.edge_hidden = int(cfg.input_diet.edge_hidden)
        cfg.validate()
    return cfg


class _RichMEnvTask:
    """Random sensory bursts + randomized signed M_env pulses for rich distillation coverage."""

    name = "rich_distill_env"

    def __init__(self, N: int, seed: int, pulse_width_ms=(8.0, 32.0), amplitudes=(-1.0, 1.0), active_prob: float = 0.65):
        self.N = int(N)
        self.rng = RngBundle(int(seed))
        self.width_range = (float(pulse_width_ms[0]), float(pulse_width_ms[1]))
        self.amplitudes = [float(a) for a in amplitudes]
        self.active_prob = float(active_prob)
        self.cur_amp = 0.0
        self.cur_ticks_left = 0

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        u = self.rng.uniform((engine.B, self.N), torch.device("cpu"), torch.float32, 0.0, 1.0).to(engine.device, engine.dtype)
        sens = (u < 0.02).to(engine.dtype) * 1.5
        if self.cur_ticks_left <= 0:
            w = self.width_range[0] + (self.width_range[1] - self.width_range[0]) * self.rng.py.random()
            amp = float(self.amplitudes[self.rng.py.randrange(len(self.amplitudes))])
            self.cur_ticks_left = max(1, int(round(w)))
            self.cur_amp = amp if self.rng.py.random() < self.active_prob else 0.0
        m = torch.full((engine.B,), self.cur_amp, device=engine.device, dtype=engine.dtype)
        engine.state.m_env = m
        self.cur_ticks_left -= 1
        return sens

    def clone(self) -> "_RichMEnvTask":
        t = _RichMEnvTask(self.N, 1, self.width_range, self.amplitudes, self.active_prob)
        t.__dict__.update(self.__dict__.copy())
        t.rng = self.rng.clone()
        return t

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng": self.rng.state_dict(),
            "cur_amp": self.cur_amp,
            "cur_ticks_left": self.cur_ticks_left,
            "width_range": list(self.width_range),
            "amplitudes": list(self.amplitudes),
            "active_prob": self.active_prob,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.rng.load_state_dict(sd["rng"])
        self.cur_amp = float(sd["cur_amp"])
        self.cur_ticks_left = int(sd["cur_ticks_left"])
        if "width_range" in sd:
            self.width_range = (float(sd["width_range"][0]), float(sd["width_range"][1]))
        if "amplitudes" in sd:
            self.amplitudes = [float(a) for a in sd["amplitudes"]]
        if "active_prob" in sd:
            self.active_prob = float(sd["active_prob"])


class _RecordingARule:
    """Read-only wrapper around MechanisticRule recording exact per-pair inputs and deltas."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.arm = inner.arm
        self.mechanism_origin = inner.mechanism_origin
        self.training_signal = inner.training_signal
        self.records: list[tuple[torch.Tensor, ...]] = []

    def compute_delta_pairs(self, state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, tick, modulator_gain):
        delta = self.inner.compute_delta_pairs(state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, tick, modulator_gain)
        if int(e_pair.numel()) > 0:
            m_env_p = (state.m_env[b_idx] * float(modulator_gain)).detach().cpu()
            is_exc_p = state.topo.edge_src_is_exc[e_pair].detach().cpu()
            self.records.append(
                (
                    mat_p.detach().cpu(),
                    pre_event_p.detach().cpu(),
                    post_spike_p.detach().cpu(),
                    m_env_p,
                    is_exc_p,
                    delta.detach().cpu(),
                )
            )
        return delta

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


def _stack_records(recs: list[tuple[torch.Tensor, ...]], max_samples: int, rng: np.random.Generator) -> dict[str, torch.Tensor]:
    mats = torch.cat([r[0] for r in recs], dim=0)
    pre = torch.cat([r[1] for r in recs], dim=0)
    post = torch.cat([r[2] for r in recs], dim=0)
    me = torch.cat([r[3] for r in recs], dim=0)
    exc = torch.cat([r[4] for r in recs], dim=0)
    tgt = torch.cat([r[5] for r in recs], dim=0)
    n = mats.shape[0]
    if n > max_samples:
        sel = torch.tensor(np.sort(rng.choice(n, size=max_samples, replace=False)), dtype=torch.long)
        mats, pre, post, me, exc, tgt = mats[sel], pre[sel], post[sel], me[sel], exc[sel], tgt[sel]
    return {"mat": mats, "pre": pre, "post": post, "m_env": me, "is_exc": exc, "delta": tgt}


def collect_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    seed = int(job["seed"])
    cfg = r3_cfg("A", seed=seed)
    eng = MicrocircuitEngine(cfg, B=int(job.get("B", 12)), device="cpu")
    eng.plasticity_enabled = True
    task = _RichMEnvTask(
        eng.N,
        seed * 31 + 77,
        pulse_width_ms=tuple(job.get("width_range", (8.0, 32.0))),
        amplitudes=tuple(job.get("amplitudes", (-1.0, 1.0))),
    )
    eng.set_task(task)
    rec_rule = _RecordingARule(eng.rule)
    eng.rule = rec_rule
    T = int(job.get("T_ms", 3000))
    with torch.no_grad():
        for _ in range(T):
            eng.step_one()
    ds = _stack_records(rec_rule.records, max_samples=int(job.get("max_samples", 250000)), rng=np.random.default_rng(seed + 5))
    eng.rule = rec_rule.inner
    return {
        "seed": seed,
        "n_samples": int(ds["mat"].shape[0]),
        "ds": {k: v.numpy() for k, v in ds.items()},
        "cfg_dict": cfg.to_dict(),
        "edge_names": list(eng.reg.edge_names),
    }


class _SupervisedStateView:
    """Minimal state view sufficient for LearnedRule.compute_delta_pairs supervised calls.

    Caller passes b_idx = arange(M) and e_pair = arange(M) so state.m_env[b_idx] and
    topo.edge_src/dst[e_pair] return the per-pair arrays below (verified by unit test against
    a real MicrocircuitState).
    """

    def __init__(self, m_env: torch.Tensor, is_exc: torch.Tensor, device: torch.device | str, dtype: torch.dtype):
        m_env_d = m_env.to(device=device, dtype=dtype)
        n = int(m_env_d.shape[0])
        self.device = torch.device(device) if not isinstance(device, torch.device) else device
        self.dtype = dtype
        self.topo = SimpleNamespace(
            edge_src=torch.zeros(n, dtype=torch.long, device=self.device),
            edge_dst=torch.zeros(n, dtype=torch.long, device=self.device),
            edge_src_is_exc=is_exc.to(device=self.device, dtype=dtype),
        )
        self.m_env = m_env_d
        self.counters = {"edge_head_rows_evaluated": 0}


def _predict_pairs_on_arrays(
    rule: Any,
    mat_b: torch.Tensor,
    m_env_b: torch.Tensor,
    is_exc_b: torch.Tensor,
    pre_b: torch.Tensor,
    post_b: torch.Tensor,
    device: torch.device | str,
) -> torch.Tensor:
    view = _SupervisedStateView(m_env_b, is_exc_b, device, mat_b.dtype)
    ar = torch.arange(int(mat_b.shape[0]), dtype=torch.long, device=mat_b.device)
    return rule.compute_delta_pairs(view, ar, ar, mat_b, pre_b, post_b, 0, 1.0)


def train_b_distillation(
    collect_files: list[str],
    work_dir: Path,
    device_name: str = "cpu",
    n_steps: int = 600,
    batch_size: int = 16384,
    lr: float = 2e-3,
    seed: int = 101,
) -> dict[str, Any]:
    torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []
    edge_names = None
    cfg_dict = None
    for i, f in enumerate(collect_files):
        d = torch.load(f, map_location="cpu", weights_only=False)
        cfg_dict = d["cfg_dict"]
        edge_names = d["edge_names"]
        arrays = {k: torch.from_numpy(v) for k, v in d["ds"].items()}
        if i == 0:
            val_parts.append(arrays)
        else:
            train_parts.append(arrays)
    if not train_parts:
        train_parts = list(val_parts)
    train = {k: torch.cat([p[k] for p in train_parts], dim=0) for k in train_parts[0]}
    val = val_parts[0]

    cfg_b = r3_cfg("B", seed=seed, overrides={"graph": {"num_cells": cfg_dict["graph"]["num_cells"]}})
    cfg_b.input_diet.allowed_groups = list(R3_ALLOWED_GROUPS)
    cfg_b.validate()
    eng_b = MicrocircuitEngine(cfg_b, B=1, device=device_name, dtype=torch.float32)
    eng_b.rule.set_frozen(False)
    rule = eng_b.rule

    ch_std = train["delta"].std(dim=0).clamp(min=1e-6)
    scale_t = ch_std.to(device=device_name)

    opt = torch.optim.Adam(rule.parameters(), lr=float(lr))
    n_train = int(train["mat"].shape[0])
    curve = []
    t0 = time.perf_counter()
    for step in range(int(n_steps)):
        idx = torch.tensor(np.sort(rng.choice(n_train, size=min(int(batch_size), n_train), replace=False)), dtype=torch.long)
        mat_b = train["mat"][idx].to(device_name)
        m_env_b = train["m_env"][idx].to(device_name)
        is_exc_b = train["is_exc"][idx].to(device_name)
        pre_b = train["pre"][idx].to(device_name)
        post_b = train["post"][idx].to(device_name)
        tgt_b = train["delta"][idx].to(device_name)
        pred = _predict_pairs_on_arrays(rule, mat_b, m_env_b, is_exc_b, pre_b, post_b, device_name)
        loss = ((pred - tgt_b) / scale_t.view(1, -1)).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(rule.parameters(), 10.0).item())
        opt.step()
        if (step + 1) % max(1, int(n_steps) // 20) == 0 or step == 0:
            curve.append({"step": step + 1, "train_weighted_mse": float(loss.detach().item()), "grad_norm": gn})

    rule.set_frozen(True)

    def eval_on(arr: dict[str, torch.Tensor]) -> dict[str, Any]:
        with torch.no_grad():
            all_pred = []
            chunk = 65536
            n_tot = int(arr["mat"].shape[0])
            for s0 in range(0, n_tot, chunk):
                m_b = arr["mat"][s0 : s0 + chunk].to(device_name)
                pr = _predict_pairs_on_arrays(
                    rule, m_b, arr["m_env"][s0 : s0 + chunk], arr["is_exc"][s0 : s0 + chunk],
                    arr["pre"][s0 : s0 + chunk], arr["post"][s0 : s0 + chunk], device_name,
                )
                all_pred.append(pr.cpu())
            pred = torch.cat(all_pred, dim=0)
        tgt = arr["delta"]
        out_groups = {}
        for gname, names in (
            ("strengths", ["s_ampa", "s_nmda", "s_gaba"]),
            ("mech_traces", [n for n in ("pre_trace", "post_trace", "elig") if n in edge_names]),
            ("e_lat", [n for n in edge_names if n.startswith("e_lat_")]),
        ):
            cols = [edge_names.index(n) for n in names if n in edge_names]
            if not cols:
                continue
            p_c = pred[:, cols].double()
            t_c = tgt[:, cols].double()
            ss_res = float(torch.sum((p_c - t_c) ** 2).item())
            ss_tot = float(torch.sum((t_c - t_c.mean(dim=0, keepdim=True)) ** 2).item())
            out_groups[gname] = {
                "r2": (float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None),
                "r2_note": None if ss_tot > 1e-12 else "target variance ~0 (constant channel target for A on this group)",
                "mse": float(torch.mean((p_c - t_c) ** 2).item()),
                "target_std": float(t_c.std().item()),
            }
        nrm_mse = float((((pred - tgt) / ch_std.view(1, -1)) ** 2).mean().item())
        return {"normalized_mse_by_channel_std": nrm_mse, "groups": out_groups}

    train_eval = eval_on(train)
    val_eval = eval_on(val)

    ckpt_path = work_dir / "B_distilled_rule.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint_file(
        {
            "rule_sd": rule.state_dict(),
            "cfg_dict": cfg_b.to_dict(),
            "training_signal": "teacher_local_transition_regression_inverse_variance_weighted",
            "curve": curve,
        },
        str(ckpt_path),
    )
    manifest = build_base_manifest(
        eng_b, rule, seed=seed, code_version=code_version(), comparison_type="unmatched_prediction",
        extra={
            "mechanism_origin": "distilled_from_teacher",
            "training_signal": "teacher_local_transition_regression_inverse_variance_weighted",
            "arm": "B",
            "experiment": "mc_r3_B_distillation",
            "distill_val_normalized_mse": val_eval["normalized_mse_by_channel_std"],
            "canonical_label": ABC_CANONICAL_LABEL,
        },
    )
    return {
        "n_train_samples": n_train,
        "n_val_samples": int(val["mat"].shape[0]),
        "train_eval": train_eval,
        "val_eval": val_eval,
        "curve": curve,
        "wall_sec": time.perf_counter() - t0,
        "ckpt_path": str(ckpt_path),
        "manifest": validate_manifest(manifest),
    }


def check_c_init_equals_a_bitwise(seed: int = 7, n_ticks: int = 250) -> dict[str, Any]:
    cfg_c = r3_cfg("C", seed=seed)
    cfg_a = r3_cfg("A", seed=seed)
    eng_c = MicrocircuitEngine(cfg_c, B=1, device="cpu")
    eng_c.set_task(create_task_for_engine(cfg_c, eng_c.topo))
    eng_a = MicrocircuitEngine(cfg_a, B=1, device="cpu")
    eng_a.set_task(create_task_for_engine(cfg_a, eng_a.topo))
    sd_c = eng_c.state_dict()
    eng_a.load_state_dict(sd_c)
    eng_a.plasticity_enabled = True
    eng_c.plasticity_enabled = True
    with torch.no_grad():
        for _ in range(int(n_ticks)):
            eng_a.step_one()
            eng_c.step_one()
    equal = {
        "cell_ch": torch.equal(eng_a.state.cell_ch, eng_c.state.cell_ch),
        "edge_ch": torch.equal(eng_a.state.edge_ch, eng_c.state.edge_ch),
        "edge_last_t": torch.equal(eng_a.state.edge_last_t, eng_c.state.edge_last_t),
        "spike_ring": torch.equal(eng_a.state.spike_ring, eng_c.state.spike_ring),
    }
    return {"all_equal": all(equal.values()), "per_tensor": equal, "n_ticks": int(n_ticks)}


def train_c_residual_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    seed = int(job["seed"])
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    init_check = check_c_init_equals_a_bitwise(seed=seed, n_ticks=120)
    if not init_check["all_equal"]:
        raise RuntimeError(f"C_init != A bitwise at init: {init_check}")

    meta = {
        "K_trials_in_win": int(job.get("k_trials_in_win", 2)),
        "w_task": float(job.get("w_task", 1.0)),
        "w_rate": float(job.get("w_rate", 0.1)),
        "w_energy": float(job.get("w_energy", 0.05)),
        "min_hz": float(job.get("min_hz", 1.0)),
        "max_hz": float(job.get("max_hz", 30.0)),
        "tgt_high_hz": float(job.get("tgt_high_hz", 14.0)),
        "tgt_low_hz": float(job.get("tgt_low_hz", 3.0)),
    }
    cfg = r3_cfg("C", seed=seed)
    eng = MicrocircuitEngine(cfg, B=int(job.get("B", 8)), device="cpu")
    eng.rule.set_frozen(False)
    n_updates = int(job.get("n_updates", 60))
    lr = float(job.get("lr", 2e-3))
    opt = torch.optim.Adam(eng.rule.parameters(), lr=lr)
    is_exc = torch.tensor(eng.topo.phenotype_cell["is_exc"], dtype=torch.float32)
    period_ticks = int(round(cfg.task.period_ms / cfg.plant.dt_ms))
    T_win = int(meta["K_trials_in_win"]) * period_ticks
    tt = DelayedRewardCueTask(cfg.task, cfg.plant.dt_ms, eng.topo.positions, is_exc, subset_seed=777)
    ant_a, ant_b = int(tt.anticip_start_ticks), int(tt.out_start_ticks)
    bin_ids_list = []
    for t in range(T_win):
        rel = t % period_ticks
        trial_local = t // period_ticks
        bin_ids_list.append(int(trial_local - 1) if (trial_local >= 1 and ant_a <= rel < ant_b) else -1)
    bin_ids = torch.tensor(bin_ids_list, dtype=torch.long)
    bptt_horizon_ms = float(T_win) * float(cfg.plant.dt_ms)

    curve = []
    for ep in range(n_updates):
        ep_seed = seed * 100003 + ep * 7919 + 17
        eng.state = eng.state.__class__(
            cfg, eng.reg, eng.topo, eng.B, eng.device, eng.dtype, RngBundle(ep_seed), init_tick=0
        )
        eng.rng_bg = RngBundle(ep_seed + 11)
        eng.rng_release = RngBundle(ep_seed + 22)
        eng.stim_buffer = torch.zeros((eng.B, eng.N), device=eng.device, dtype=eng.dtype)
        eng.rule.sync_tau_to_state(eng.state)
        stream_seeds = [seed * 1009 + ep * 100003 + b * 31 for b in range(eng.B)]
        cont_seeds = [job["cont_seeds"][b % 2] for b in range(eng.B)] if job.get("cont_seeds") else [777 + (b % 2) * 13 for b in range(eng.B)]
        task = DelayedRewardCueTask(
            cfg.task, cfg.plant.dt_ms, eng.topo.positions, is_exc,
            stream_seed=int(stream_seeds[0]), subset_seed=seed * 31 + 2000,
            stream_seeds=stream_seeds, contingency_seeds=list(cont_seeds),
            reversible=False, contingency_seed=int(cont_seeds[0]),
        )
        task.phase_origin_tick = 0
        eng.set_task(task)
        tp, _ = task.target_and_menv_matrix(
            0, T_win, eng.B, target_high_rate_hz=meta["tgt_high_hz"], target_low_rate_hz=meta["tgt_low_hz"]
        )
        target_hz = tp * (1000.0 / cfg.plant.dt_ms)

        opt.zero_grad(set_to_none=True)
        spk, v = rollout_window(eng, T_win, surrogate=True, surrogate_temp=2.0)
        loss, parts = functional_objective_loss(
            spk, v, eng.state, target_hz, task.readout_mask,
            w_task=meta["w_task"], w_rate=meta["w_rate"], w_energy=meta["w_energy"],
            min_mean_rate_hz=meta["min_hz"], max_mean_rate_hz=meta["max_hz"],
            bin_ids=bin_ids,
        )
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(eng.rule.parameters(), 5.0).item())
        opt.step()
        tbptt_detach(eng)
        parts["grad_norm"] = gn
        parts["epoch"] = ep
        curve.append(parts)
        if (ep + 1) % max(1, n_updates // 5) == 0 or ep == 0:
            print(
                f"[train C s{seed}] ep {ep + 1}/{n_updates} loss_task={parts['loss_task']:.3f} "
                f"rate={parts['mean_rate_hz']:.2f}Hz wall={time.perf_counter() - t0:.1f}s",
                flush=True,
            )

    eng.rule.set_frozen(True)
    training_signal = (
        f"functional_objective_segment_mean_rate_residual_on_mech_A_base: "
        f"{meta['w_task']}*segment_MSE_hz2(readout_rate, [{meta['tgt_low_hz']}|{meta['tgt_high_hz']}]) on trials>=1 anticipation "
        f"+ {meta['w_rate']}*hinge(rate outside [{meta['min_hz']},{meta['max_hz']}])^2 + {meta['w_energy']}*mean(s_*^2); "
        f"bptt_horizon_ms={bptt_horizon_ms:.1f}; HybridRule A mechanistic base + learned residual"
    )
    cfg_b1 = MicrocircuitConfig.from_dict(cfg.to_dict())
    life_c = MicrocircuitEngine(cfg_b1, B=1, device="cpu")
    life_c.set_task(create_task_for_engine(cfg_b1, life_c.topo))
    life_c.rule.load_state_dict(eng.rule.state_dict())
    life_c.rule.set_frozen(True)
    life_c.rule.training_signal = training_signal
    life_c.rule.mechanism_origin = "hybrid_residual"
    life_c.plasticity_enabled = True
    life_c.task.reversible = False
    life_c.task.shuffled_reward = False
    life_c.task.contingency_seed = int(seed_for_c_plus(seed % 2, seed * 503 + 7000))
    life_c.task.stream_seed = int(seed * 1009 + 50000)
    life_c.task.stream_seeds = None
    life_c.task.contingency_seeds = None
    life_c.task.phase_origin_tick = 0
    life_init_sd_c = life_c.state_dict()

    cfg_a_pair = r3_cfg("A", seed=seed)
    life_a = MicrocircuitEngine(cfg_a_pair, B=1, device="cpu")
    life_a.set_task(create_task_for_engine(cfg_a_pair, life_a.topo))
    life_a.load_state_dict(life_init_sd_c)
    assert type(life_a.rule).__name__ == "MechanisticRule"
    life_a.rule.set_frozen(True)
    life_a.plasticity_enabled = True
    life_init_sd_a = life_a.state_dict()
    state_bitwise = torch.equal(life_a.state.edge_ch, life_c.state.edge_ch) and torch.equal(life_a.state.cell_ch, life_c.state.cell_ch)

    ckpt_path = Path(job["ckpt_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint_file(
        {
            "kind": "mc_r3_C_rule",
            "arm": "C",
            "seed": seed,
            "cfg_dict": cfg_b1.to_dict(),
            "life_init_sd_c": life_init_sd_c,
            "life_init_sd_a": life_init_sd_a,
            "training_signal": training_signal,
            "bptt_horizon_ms": bptt_horizon_ms,
            "meta_objective": meta,
            "c_init_equals_a_bitwise": init_check,
            "ac_life_init_state_bitwise_equal": bool(state_bitwise),
            "curve": curve,
            "wall_sec": time.perf_counter() - t0,
        },
        str(ckpt_path),
    )
    return {
        "seed": seed,
        "ckpt_path": str(ckpt_path),
        "wall_sec": time.perf_counter() - t0,
        "final_loss_task": curve[-1]["loss_task"] if curve else None,
        "c_init_equals_a_bitwise": init_check["all_equal"],
        "ac_life_init_state_bitwise_equal": bool(state_bitwise),
    }


def eval_B_closed_loop_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    ckpt = load_checkpoint_file(job["ckpt_B_path"], map_location="cpu")
    seed = int(job["seed"])
    regime = str(job.get("regime", "matched"))
    graph_n = int(job.get("num_cells", 512))

    base_ov: dict[str, Any] = {
        "graph": {"num_cells": graph_n, "mean_in_degree": 32.0},
        "plasticity": {"mech_lr": 0.03, "mech_tau_elig_ms": 200.0, "mech_mult_soft": False},
    }
    if regime == "stoch_release":
        base_ov["plasticity"]["release_prob"] = 0.7
    cfg_a = r3_cfg("A", seed=seed, overrides=base_ov)
    b_ov = copy.deepcopy(base_ov)
    b_ov["plasticity"]["learn_ds_gain"] = 0.5
    cfg_b = r3_cfg("B", seed=seed, overrides=b_ov)
    cfg_b.input_diet.allowed_groups = list(R3_ALLOWED_GROUPS)
    cfg_b.validate()

    eng_a = MicrocircuitEngine(cfg_a, B=1, device="cpu")
    eng_b = MicrocircuitEngine(cfg_b, B=1, device="cpu")
    eng_a.rule.set_frozen(True)
    eng_a.plasticity_enabled = True
    sd_a_init = eng_a.state_dict()
    eng_b.load_state_dict({**sd_a_init, "rule": ckpt["rule_sd"]})
    eng_b.rule.set_frozen(True)
    eng_b.plasticity_enabled = True
    assert type(eng_b.rule).__name__ == "LearnedRule"

    regime_params = {
        "matched": ((8.0, 32.0), (-1.0, 1.0)),
        "narrow_M": ((2.0, 4.0), (-1.5, 1.5)),
        "broad_M": ((60.0, 90.0), (-0.5, 0.5)),
        "stoch_release": ((8.0, 32.0), (-1.0, 1.0)),
    }
    widths, amps = regime_params.get(regime, ((8.0, 32.0), (-1.0, 1.0)))
    ta2 = _RichMEnvTask(eng_a.N, seed * 71 + 3, pulse_width_ms=widths, amplitudes=amps)
    tb2 = ta2.clone()
    eng_a.set_task(ta2)
    eng_b.set_task(tb2)

    s_idx = eng_a.reg.e_idx("s_ampa")
    b_rule_sd0 = eng_b.rule.state_dict()
    exc_mask = torch.tensor(eng_a.topo.phenotype_cell["is_exc"] > 0.5)
    inh_mask = ~exc_mask
    horizon_ms = int(job.get("T_max_ms", 10000))
    win = 500
    rate_a_acc = rate_b_acc = 0.0
    ia_acc = ib_acc = 0.0
    records = []
    with torch.no_grad():
        for t in range(1, horizon_ms + 1):
            sp_a = eng_a.step_one()
            sp_b = eng_b.step_one()
            rate_a_acc += float(sp_a[0, exc_mask].mean().item()) * 1000.0
            rate_b_acc += float(sp_b[0, exc_mask].mean().item()) * 1000.0
            ia_acc += float(sp_a[0, inh_mask].mean().item()) * 1000.0
            ib_acc += float(sp_b[0, inh_mask].mean().item()) * 1000.0
            if t % win == 0:
                sa = float(eng_a.state.edge_ch[0, :, s_idx].mean().item())
                sb = float(eng_b.state.edge_ch[0, :, s_idx].mean().item())
                ra = rate_a_acc / win
                rb = rate_b_acc / win
                ri_a = ia_acc / win
                ri_b = ib_acc / win
                records.append(
                    {
                        "tick": t, "mean_s_ampa_A": sa, "mean_s_ampa_B": sb, "abs_s_diff": abs(sa - sb),
                        "rate_E_A": ra, "rate_E_B": rb, "abs_rate_E_diff": abs(ra - rb),
                        "rate_I_A": ri_a, "rate_I_B": ri_b, "abs_rate_I_diff": abs(ri_a - ri_b),
                    }
                )
                rate_a_acc = rate_b_acc = ia_acc = ib_acc = 0.0

    manifest = build_base_manifest(
        eng_b, eng_b.rule, seed=seed, code_version=code_version(), comparison_type="unmatched_prediction",
        extra={
            "arm": "B", "mechanism_origin": "distilled_from_teacher",
            "training_signal": ckpt["training_signal"], "regime": regime,
            "experiment": "mc_r3_closed_loop_drift", "num_cells": graph_n,
            "canonical_label": ABC_CANONICAL_LABEL,
        },
    )
    return {
        "seed": seed, "regime": regime, "records": records,
        "mean_abs_s_diff": float(np.mean([r["abs_s_diff"] for r in records])) if records else 0.0,
        "mean_abs_rate_E_diff_hz": float(np.mean([r["abs_rate_E_diff"] for r in records])) if records else 0.0,
        "final_abs_s_diff": records[-1]["abs_s_diff"] if records else 0.0,
        "final_abs_rate_E_diff_hz": records[-1]["abs_rate_E_diff"] if records else 0.0,
        "final_rates_A_B": [records[-1]["rate_E_A"], records[-1]["rate_E_B"]] if records else [0.0, 0.0],
        "final_rates_I_A_B": [records[-1]["rate_I_A"], records[-1]["rate_I_B"]] if records else [0.0, 0.0],
        "manifest": validate_manifest(manifest),
        "wall_sec": time.perf_counter() - t0,
        "f_theta_unchanged_during_closed_loop": _rule_sd_equal(b_rule_sd0, eng_b.rule.state_dict()),
    }


def _rule_sd_equal(sd1: dict[str, Any], sd2: dict[str, Any]) -> bool:
    m1 = sd1.get("model", sd1)
    m2 = sd2.get("model", sd2)
    if not isinstance(m1, dict) or not isinstance(m2, dict) or set(m1.keys()) != set(m2.keys()):
        return False
    for k, v in m1.items():
        if isinstance(v, torch.Tensor):
            if not torch.equal(v, m2[k]):
                return False
        elif v != m2[k]:
            return False
    return True


def measure_runtime_throughput(
    cfg: MicrocircuitConfig, rule_sd: dict[str, Any] | None, label: str, ticks: int = 2000, num_threads: int = 4
) -> dict[str, Any]:
    torch.set_num_threads(int(num_threads))
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
    if rule_sd is not None:
        eng.rule.load_state_dict(rule_sd)
    eng.rule.set_frozen(True)
    eng.plasticity_enabled = True
    with torch.no_grad():
        for _ in range(200):
            eng.step_one()
        c0 = eng.state.counters["edge_rows_materialized"]
        t0 = time.perf_counter()
        for _ in range(int(ticks)):
            eng.step_one()
        wall = time.perf_counter() - t0
    return {
        "label": label,
        "ticks": int(ticks),
        "num_threads": int(num_threads),
        "wall_sec": wall,
        "ticks_per_sec": ticks / max(wall, 1e-9),
        "N": eng.N, "E": eng.E,
        "edge_rows_materialized_per_tick_over_E": (eng.state.counters["edge_rows_materialized"] - c0) / max(1.0, eng.E * ticks),
    }


def run_throughput_measurements(work_dir: Path, ticks: int = 2000, num_threads: int = 4) -> list[dict[str, Any]]:
    tps: list[dict[str, Any]] = []
    cfg_a_tp = r3_cfg("A", seed=55, overrides={"graph": {"num_cells": 1000, "mean_in_degree": 40.0}})
    tps.append(measure_runtime_throughput(cfg_a_tp, None, "A_mechanistic", ticks=ticks, num_threads=num_threads))
    bp = work_dir / "B_distilled_rule.pt"
    if bp.exists():
        b_ck = load_checkpoint_file(str(bp), map_location="cpu")
        cfg_b_tp = r3_cfg("B", seed=55, overrides={"graph": {"num_cells": 1000, "mean_in_degree": 40.0}})
        cfg_b_tp.input_diet.allowed_groups = list(R3_ALLOWED_GROUPS)
        cfg_b_tp.validate()
        tps.append(measure_runtime_throughput(cfg_b_tp, b_ck["rule_sd"], "B_distilled_frozen_f_theta", ticks=ticks, num_threads=num_threads))
    c_ckpts = sorted(work_dir.glob("C_rule_seed*.pt"))
    if c_ckpts:
        c0 = load_checkpoint_file(str(c_ckpts[0]), map_location="cpu")
        cfg_c_tp = r3_cfg("C", seed=55, overrides={"graph": {"num_cells": 1000, "mean_in_degree": 40.0}})
        rule_sd_c = c0["life_init_sd_c"]["rule"]
        tps.append(measure_runtime_throughput(cfg_c_tp, rule_sd_c, "C_hybrid_residual_frozen", ticks=ticks, num_threads=num_threads))
    return tps


def eval_C_functional_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    ckpt = load_checkpoint_file(job["ckpt_C_path"], map_location="cpu")
    cfg = MicrocircuitConfig.from_dict(ckpt["cfg_dict"])
    life_trials = int(job.get("life_trials", 40))
    probe_trials = int(job.get("probe_trials", 30))
    seed = int(ckpt["seed"])

    specs = [
        ("C", cfg, "life_init_sd_c", True),
        ("A", r3_cfg("A", seed=seed), "life_init_sd_a", True),
        ("no_learning", r3_cfg("A", seed=seed), "life_init_sd_a", False),
    ]
    out = {}
    f_theta_ok_flags = []
    for arm_key, c_use, sd_key, pl_on in specs:
        eng = MicrocircuitEngine(c_use, B=1, device="cpu")
        eng.set_task(create_task_for_engine(c_use, eng.topo))
        eng.load_state_dict(ckpt[sd_key])
        eng.plasticity_enabled = bool(pl_on)
        eng.rule.set_frozen(True)
        rsd0 = eng.rule.state_dict()
        with torch.no_grad():
            eng.step(life_trials * int(eng.task.period_ticks))
        f_theta_ok_flags.append(_rule_sd_equal(rsd0, eng.rule.state_dict()))
        pr = probe_frozen_clone(eng, probe_trials, stream_seed=777, phase_origin_tick=eng.tick)
        pr_ind = probe_frozen_clone(eng, probe_trials, stream_seed=int(ckpt["seed"]) * 7001 + 333, phase_origin_tick=eng.tick)
        out[arm_key] = {
            "o_anticip_diff_hz": float(pr["o_anticip"]["diff_hz"]),
            "o_postcue_diff_hz": float(pr["o_postcue"]["diff_hz"]),
            "o_anticip_diff_ind_hz": float(pr_ind["o_anticip"]["diff_hz"]),
            "mean_e_rate_hz": float(pr["mean_e_rate_hz"]),
            "s_ampa_mean": float(eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].mean().item()),
        }
    gain_c_vs_nl = out["C"]["o_anticip_diff_hz"] - out["no_learning"]["o_anticip_diff_hz"]
    gain_a_vs_nl = out["A"]["o_anticip_diff_hz"] - out["no_learning"]["o_anticip_diff_hz"]
    return {
        "seed": seed,
        "C": out["C"], "A": out["A"], "no_learning": out["no_learning"],
        "C_gain_vs_nl_777_hz": gain_c_vs_nl,
        "A_gain_vs_nl_777_hz": gain_a_vs_nl,
        "C_minus_A_anticip_hz": out["C"]["o_anticip_diff_hz"] - out["A"]["o_anticip_diff_hz"],
        "C_minus_A_ind_hz": out["C"]["o_anticip_diff_ind_hz"] - out["A"]["o_anticip_diff_ind_hz"],
        "C_f_theta_unchanged": bool(f_theta_ok_flags[0]),
        "A_f_theta_unchanged": bool(f_theta_ok_flags[1]),
    }


def compute_cal_summary_torch(spk_2d: torch.Tensor, s_ampa_row: torch.Tensor, exc_cells: torch.Tensor, exc_edge_mask: torch.Tensor, win_start: int, dt_ms: float) -> torch.Tensor:
    seg = spk_2d[win_start:]
    e_rate = seg[:, exc_cells].float().mean() * (1000.0 / float(dt_ms))
    i_rate = seg[:, ~exc_cells].float().mean() * (1000.0 / float(dt_ms))
    s_e = s_ampa_row[exc_edge_mask].float()
    return torch.stack([e_rate, i_rate, s_e.mean(), s_e.std(unbiased=False)])


def eval_a_summary_for_params(
    eng_a: MicrocircuitEngine,
    base_sd_a: dict[str, Any],
    theta: dict[str, float],
    t_cal: int,
    win_start: int,
    stream_seed: int,
) -> torch.Tensor:
    eng_a.load_state_dict(base_sd_a)
    eng_a.plasticity_enabled = True
    eng_a.cfg.plasticity.mech_lr = float(theta["mech_lr"])
    eng_a.cfg.plasticity.mech_tau_elig_ms = float(theta["mech_tau_elig_ms"])
    eng_a.cfg.plasticity.mech_a_plus = float(theta["mech_a_plus"])
    eng_a.task.stream_seed = int(stream_seed)
    eng_a.task.stream_seeds = None
    eng_a.task.phase_origin_tick = 0
    s_idx = eng_a.reg.e_idx("s_ampa")
    spks = []
    with torch.no_grad():
        for _ in range(int(t_cal)):
            spks.append(eng_a.step_one(surrogate=False)[0].detach().cpu().clone())
    spk_2d = torch.stack(spks, dim=0)
    exc_cells = torch.tensor(eng_a.topo.phenotype_cell["is_exc"] > 0.5, dtype=torch.bool)
    exc_edge_mask = eng_a.topo.edge_src_is_exc > 0.5
    return compute_cal_summary_torch(spk_2d, eng_a.state.edge_ch[0, :, s_idx].detach().cpu(), exc_cells, exc_edge_mask, win_start, eng_a.cfg.plant.dt_ms)


def run_calibration_comparison(
    work_dir: Path,
    device_name: str = "cpu",
    t_cal_ms: float = 1440.0,
    bptt_horizon_ms: float = 480.0,
    wall_budget_sec: float = 120.0,
    cem_pop: int = 10,
    cem_elites: int = 3,
    cem_max_iters: int = 40,
    grad_max_steps: int = 200,
    grad_lr: float = 5e-3,
    seed: int = 7777,
    theta_start: dict[str, float] | None = None,
    theta_target: dict[str, float] | None = None,
    summary_scales: list[float] | None = None,
    num_cells: int | None = None,
) -> dict[str, Any]:
    torch.set_num_threads(4)
    theta_start = dict(theta_start or {"mech_lr": 0.01, "mech_tau_elig_ms": 100.0, "mech_a_plus": 0.6})
    theta_target = dict(theta_target or {"mech_lr": 0.06, "mech_tau_elig_ms": 380.0, "mech_a_plus": 2.0})
    s_scales = list(summary_scales or [2.0, 2.0, 0.05, 0.02])
    summary_names = ["mean_E_rate_hz", "mean_I_rate_hz", "mean_s_ampa_exc", "std_s_ampa_exc"]
    holdout_streams = [54321, 99999]
    fit_stream = 12345

    g_ov = {"graph": {"num_cells": int(num_cells)}} if num_cells else None
    cfg_a = r3_cfg("A", seed=seed, overrides=g_ov)
    eng_a = MicrocircuitEngine(cfg_a, B=1, device=device_name, dtype=torch.float32)
    eng_a.set_task(create_task_for_engine(cfg_a, eng_a.topo))
    eng_a.task.reversible = False
    eng_a.task.contingency_seed = int(seed_for_c_plus(1, 4242))
    eng_a.task.stream_seed = fit_stream
    eng_a.task.phase_origin_tick = 0
    eng_a.rule.set_frozen(True)
    eng_a.plasticity_enabled = True
    base_sd_a = eng_a.state_dict()

    dt_ms = float(cfg_a.plant.dt_ms)
    t_cal = int(round(t_cal_ms / dt_ms))
    win_start = min(int(round(480.0 / dt_ms)), max(0, t_cal // 4))
    scales_t = torch.tensor(s_scales, dtype=torch.float32)

    s_target = eval_a_summary_for_params(eng_a, base_sd_a, theta_target, t_cal, win_start, fit_stream)
    s_target_fit_loss = 0.0

    def loss_of_s(s: torch.Tensor) -> float:
        return float((((s.cpu() - s_target) / scales_t) ** 2).mean().item())

    bounds = {"mech_lr": (0.001, 0.15), "mech_tau_elig_ms": (40.0, 800.0), "mech_a_plus": (0.2, 4.0)}
    p_names = ["mech_lr", "mech_tau_elig_ms", "mech_a_plus"]

    def clip_theta(theta: dict[str, float]) -> dict[str, float]:
        return {k: float(min(bounds[k][1], max(bounds[k][0], float(theta[k])))) for k in p_names}

    def to_u(theta: dict[str, float]) -> np.ndarray:
        return np.log(np.array([theta[k] for k in p_names], dtype=np.float64))

    def from_u(u: np.ndarray) -> dict[str, float]:
        return clip_theta({k: float(np.exp(u[i])) for i, k in enumerate(p_names)})

    rng_np = np.random.default_rng(seed + 77)
    mu = to_u(theta_start)
    sd_init = np.array([0.7, 0.5, 0.7], dtype=np.float64)
    sigma = sd_init.copy()
    lo_u = to_u({k: bounds[k][0] for k in p_names})
    hi_u = to_u({k: bounds[k][1] for k in p_names})

    t0_cem = time.perf_counter()
    best_loss_cem = float("inf")
    best_theta_cem = dict(theta_start)
    cem_curve: list[dict[str, Any]] = []
    cem_wall_curve: list[list[float]] = []
    stop_cem = "max_iters"
    for it in range(int(cem_max_iters)):
        cand_us = [mu] + [np.clip(mu + sigma * rng_np.standard_normal(3), lo_u, hi_u) for _ in range(int(cem_pop) - 1)]
        losses = []
        for u in cand_us:
            th = from_u(u)
            s = eval_a_summary_for_params(eng_a, base_sd_a, th, t_cal, win_start, fit_stream)
            losses.append(loss_of_s(s))
            if losses[-1] < best_loss_cem:
                best_loss_cem = float(losses[-1])
                best_theta_cem = th
        order = np.argsort(losses)[: max(1, int(cem_elites))]
        elite_us = np.stack([cand_us[i] for i in order], axis=0)
        mu = elite_us.mean(axis=0)
        sigma = np.maximum(elite_us.std(axis=0), 0.05)
        elapsed = time.perf_counter() - t0_cem
        cem_curve.append({"iter": it + 1, "best_loss_so_far": best_loss_cem, "iter_min_loss": float(min(losses)), "wall_sec": elapsed})
        cem_wall_curve.append([elapsed, best_loss_cem])
        if elapsed >= float(wall_budget_sec):
            stop_cem = "wall_budget"
            break

    cem_target_s = eval_a_summary_for_params(eng_a, base_sd_a, best_theta_cem, t_cal, win_start, fit_stream)
    cem_hold_losses = [loss_of_s(eval_a_summary_for_params(eng_a, base_sd_a, best_theta_cem, t_cal, win_start, hs)) for hs in holdout_streams]
    cem_theta_start_loss = loss_of_s(eval_a_summary_for_params(eng_a, base_sd_a, theta_start, t_cal, win_start, fit_stream))

    bp_path = work_dir / "B_distilled_rule.pt"
    if not bp_path.exists():
        raise FileNotFoundError(f"B distilled checkpoint required for gradient calibration arm: {bp_path}")
    b_ck = load_checkpoint_file(str(bp_path), map_location="cpu")
    cfg_b = MicrocircuitConfig.from_dict(b_ck["cfg_dict"])
    cfg_b.graph = copy.deepcopy(cfg_a.graph)
    if num_cells:
        cfg_b.graph.num_cells = int(num_cells)
    cfg_b.seed = seed
    cfg_b.validate()
    eng_b = MicrocircuitEngine(cfg_b, B=1, device=device_name, dtype=torch.float32, topology=eng_a.topo.to(device_name, eng_a.dtype))
    eng_b.set_task(create_task_for_engine(cfg_b, eng_b.topo))
    eng_b.load_state_dict({**base_sd_a, "rule": b_ck["rule_sd"]})
    eng_b.rule.set_frozen(False)
    eng_b.plasticity_enabled = True

    opt = torch.optim.Adam(eng_b.rule.parameters(), lr=float(grad_lr))
    s_idx_b = eng_b.reg.e_idx("s_ampa")
    exc_cells_b = torch.tensor(eng_b.topo.phenotype_cell["is_exc"] > 0.5, dtype=torch.bool, device=eng_b.device)
    exc_edge_b = eng_b.topo.edge_src_is_exc > 0.5
    phys_sd_b = {k: cpu_clone_tree(v) for k, v in base_sd_a.items() if k != "rule"}
    bptt_ticks = max(1, int(round(float(bptt_horizon_ms) / dt_ms)))

    def run_b_grad_rollout(stream_seed_val: int, surrogate: bool) -> tuple[torch.Tensor, torch.Tensor]:
        cur_rule_sd = cpu_clone_tree(eng_b.rule.state_dict())
        eng_b.load_state_dict({**phys_sd_b, "rule": cur_rule_sd})
        eng_b.task.stream_seed = int(stream_seed_val)
        eng_b.task.stream_seeds = None
        eng_b.task.phase_origin_tick = 0
        spk_chunks = []
        t_done = 0
        while t_done < t_cal:
            n_t = min(bptt_ticks, t_cal - t_done)
            spk_w, _ = rollout_window(eng_b, n_t, surrogate=surrogate, surrogate_temp=2.0)
            spk_chunks.append(spk_w[:, 0, :].cpu() if device_name != "cpu" else spk_w[:, 0, :])
            t_done += n_t
            tbptt_detach(eng_b)
        spk_all = torch.cat(spk_chunks, dim=0)
        s_row = eng_b.state.edge_ch[0, :, s_idx_b]
        return compute_cal_summary_torch(spk_all, s_row, exc_cells_b, exc_edge_b, win_start, dt_ms)

    t0_gd = time.perf_counter()
    best_loss_gd = float("inf")
    best_rule_sd_gd = cpu_clone_tree(eng_b.rule.state_dict())
    gd_curve: list[dict[str, Any]] = []
    gd_wall_curve: list[list[float]] = []
    stop_gd = "max_steps"
    n_param_b = sum(int(p.numel()) for p in eng_b.rule.parameters())

    with torch.enable_grad():
        for step in range(int(grad_max_steps)):
            opt.zero_grad(set_to_none=True)
            s_vec = run_b_grad_rollout(fit_stream, True)
            loss = (((s_vec - s_target.to(s_vec.device)) / scales_t.to(s_vec.device)) ** 2).mean()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(eng_b.rule.parameters(), 5.0).item())
            opt.step()
            loss_val = float(loss.detach().item())
            if loss_val < best_loss_gd and np.isfinite(loss_val):
                best_loss_gd = loss_val
                best_rule_sd_gd = cpu_clone_tree(eng_b.rule.state_dict())
            elapsed = time.perf_counter() - t0_gd
            gd_curve.append({"step": step + 1, "target_loss": loss_val, "best_loss_so_far": best_loss_gd, "grad_norm": gn, "wall_sec": elapsed})
            if len(gd_curve) == 1 or (step + 1) % max(1, int(grad_max_steps) // 50) == 0:
                gd_wall_curve.append([elapsed, best_loss_gd])
            if step > 0 and elapsed >= float(wall_budget_sec):
                stop_gd = "wall_budget"
                break

    eng_b.rule.load_state_dict(best_rule_sd_gd)
    eng_b.rule.set_frozen(True)
    s_gd_target = run_b_grad_rollout(fit_stream, False).detach().cpu()
    gd_hold_losses = []
    for hs in holdout_streams:
        s_h = run_b_grad_rollout(hs, False).detach().cpu()
        gd_hold_losses.append(float((((s_h - s_target) / scales_t) ** 2).mean().item()))

    eng_b.rule.load_state_dict(b_ck["rule_sd"])
    s_gd_before_s = run_b_grad_rollout(fit_stream, False).detach().cpu()
    gd_start_loss = float((((s_gd_before_s - s_target) / scales_t) ** 2).mean().item())

    thresholds = [10.0, 1.0, 0.1, 0.01]

    def times_to_thresholds(curve_items: list[tuple[float, float]]) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for thr in thresholds:
            t_hit = None
            for w, l in curve_items:
                if l <= thr:
                    t_hit = float(w)
                    break
            out[str(thr)] = t_hit
        return out

    manifest = build_base_manifest(
        eng_b, eng_b.rule, seed=seed, code_version=code_version(), comparison_type="unmatched_prediction",
        extra={
            "arm": "B_calibration_vs_A_CEM",
            "mechanism_origin": "distilled_from_teacher",
            "training_signal": "target_summary_statistic_matching_CEM_on_A_scalars_vs_gradient_on_B_surrogate",
            "bptt_horizon_ms": float(bptt_horizon_ms),
            "experiment": "mc_r3_differentiability_calibration",
            "biological_claim_ceiling": "algorithmic_level_only",
        },
    )
    return {
        "summary_names": summary_names,
        "summary_scales": s_scales,
        "target_summary": s_target.tolist(),
        "theta_start": theta_start,
        "theta_target": theta_target,
        "A_at_theta_start_target_loss": cem_theta_start_loss,
        "fit_stream_seed": fit_stream,
        "holdout_stream_seeds": holdout_streams,
        "t_cal_ms": float(t_cal_ms),
        "win_start_ms": float(win_start * dt_ms),
        "bptt_horizon_ms_for_grad_arm": float(bptt_horizon_ms),
        "wall_budget_sec": float(wall_budget_sec),
        "common_random_numbers_initial_snapshot_shared": True,
        "best_on_target_model_selection_both_methods": True,
        "CEM_on_A_scalars": {
            "theta_best": best_theta_cem,
            "n_params_optimized": 3,
            "best_target_loss": best_loss_cem,
            "best_target_summary": cem_target_s.tolist(),
            "mean_holdout_loss": float(np.mean(cem_hold_losses)),
            "holdout_losses": cem_hold_losses,
            "times_to_thresholds_wall_sec": times_to_thresholds([(c["wall_sec"], c["best_loss_so_far"]) for c in cem_curve]),
            "stop_reason": stop_cem,
            "wall_sec": time.perf_counter() - t0_cem,
            "curve": cem_curve,
        },
        "gradient_on_B_surrogate": {
            "n_params_optimized": n_param_b,
            "lr": float(grad_lr),
            "start_target_loss_before_finetune": gd_start_loss,
            "best_target_loss": best_loss_gd,
            "best_target_summary": s_gd_target.tolist(),
            "mean_holdout_loss": float(np.mean(gd_hold_losses)),
            "holdout_losses": gd_hold_losses,
            "times_to_thresholds_wall_sec": times_to_thresholds(gd_wall_curve),
            "stop_reason": stop_gd,
            "wall_sec": time.perf_counter() - t0_gd,
            "curve": gd_curve,
            "bptt_horizon_ms": float(bptt_horizon_ms),
        },
        "manifest": validate_manifest(manifest),
    }


def render_r3_markdown(s: dict[str, Any]) -> str:
    cs_un = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    lines = [
        "## Microcircuit R3 — A/B/C measured-benefit comparison (mechanistic vs distilled vs hybrid residual)",
        "",
        f"- Canonical arm label (A/B/C): *{s.get('canonical_label', ABC_CANONICAL_LABEL)}*. B plasticity is `distilled_from_teacher`; C is `hybrid_residual` (mechanistic A base + learned residual); neither is emergent credit assignment. A is mechanistic local equations (`mechanistic_teacher`).",
        f"- D36 pre-registered decision outcomes: `B_adopted_over_A_default = {s.get('B_adopted_over_A_default')}`, `C_adopted_over_A = {s.get('C_vs_A_functional_life', {}).get('C_adopted_over_A')}` (`B_faster_than_A_runtime={s.get('B_faster_than_A_runtime')}`, `B_drift_bounded_lt_2hz_final_matched={s.get('B_drift_bounded_lt_2hz_final_matched')}`, `B_calibration_efficiency_benefit={s.get('B_calibration_efficiency_benefit')}`). Default stays A unless pre-registered benefit rule met. All entries `comparison_type='unmatched_prediction'`, `biological_claim_ceiling='algorithmic_level_only'`.",
        "",
        "### Summary of D36 adoption decisions",
        "",
        "| Decision metric / flag | Measured value | Pre-registered rule | Claim scope |",
        "|---|---|---|---|",
        f"| B runtime faster than A (>1.2× at N=1000 threads=4) | {s.get('B_faster_than_A_runtime')} | `B ticks/s > 1.2 * A ticks/s` | {cs_un} |",
        f"| B matched final E-rate drift < 2 Hz | {s.get('B_drift_bounded_lt_2hz_final_matched')} | matched `final_abs_rate_E_diff_hz` mean < 2.0 | {cs_un} |",
        f"| B calibration efficiency benefit | {s.get('B_calibration_efficiency_benefit')} | GD-B time-to-0.1 < 0.5× CEM AND GD-B holdout loss < CEM holdout | {cs_un} |",
        f"| B adopted over A default | **{s.get('B_adopted_over_A_default')}** | (runtime AND drift) OR (calibration benefit AND drift) | {cs_un} |",
        f"| C adopted over A | **{s.get('C_vs_A_functional_life', {}).get('C_adopted_over_A')}** | ≥5 seeds, paired perm p<0.05, positive C−A on 777 & ind, C E rate <45 Hz all | {cs_un} |",
    ]
    tb = s.get("train_b_distillation")
    if tb:
        vg = tb["val_eval"]["groups"]
        st_r2 = vg.get("strengths", {}).get("r2")
        tr_r2 = vg.get("mech_traces", {}).get("r2")
        st_s = f"{st_r2:.4f}" if st_r2 is not None else "n/a"
        tr_s = f"{tr_r2:.4f}" if tr_r2 is not None else "n/a"
        lines += [
            "",
            "### B supervised local-transition distillation (held-out stream regression)",
            "",
            "| Metric | Measured value | Note | Claim scope |",
            "|---|---:|---|---|",
            f"| Training / validation samples | {tb['n_train_samples']} / {tb['n_val_samples']} | first collection stream held out entirely as validation | {cs_un} |",
            f"| Held-out normalized MSE (by channel std) | {tb['val_eval']['normalized_mse_by_channel_std']:.4f} | teacher inverse-std weighted local transition regression | {cs_un} |",
            f"| Strength-group R² | {st_s} | s_ampa, s_nmda, s_gaba delta prediction | {cs_un} |",
            f"| Mech-trace group R² | {tr_s} | pre_trace, post_trace, elig delta prediction | {cs_un} |",
            f"| Training wall (s) | {tb['wall_sec']:.1f} | supervised offline distillation (`distilled_from_teacher`) | {cs_un} |",
            "",
            f"- A leaves `e_lat_*` unupdated (constant-zero target) so B's `e_lat` output is trivially ~0 (group R² null when target variance ~0, see `r2_note` in JSON). Wall `{tb['wall_sec']:.1f} s`.",
        ]
    h = s.get("B_horizon_drift_matched")
    if h:
        lines += [
            "",
            "### Closed-loop summary drift B vs A (N=512, identical initial weights/RNGs, f_theta frozen and verified)",
            "",
            "| Horizon (ms) | mean abs Δ mean s_ampa | mean abs Δ E rate (Hz) | Claim scope |",
            "|---:|---:|---:|---|",
        ]
        for r in h:
            lines.append(f"| {r['horizon_ms']} | {r['mean_abs_s_diff']:.4f} | {r['mean_abs_rate_E_diff_hz']:.3f} | {cs_un} |")
        lines.append("")
        lines.append("| Held-out / test regime | mean abs Δ mean s_ampa | final abs Δ mean s_ampa | mean abs Δ E rate (Hz) | final E rate A / B (Hz) | f_theta unchanged all | Claim scope |")
        lines.append("|---|---:|---:|---:|---:|---|---|")
        for reg, blk in s.get("B_closed_loop_by_regime", {}).items():
            lines.append(
                f"| {reg} | {blk['mean_abs_s_diff_summary']['mean']:.4f} | {blk['final_abs_s_diff_summary']['mean']:.4f} | "
                f"{blk['mean_abs_rate_E_diff_hz_summary']['mean']:.3f} | {blk['mean_final_rate_A_hz']:.2f} / {blk['mean_final_rate_B_hz']:.2f} | {blk.get('f_theta_unchanged_all', 'n/a')} | {cs_un} |"
            )
    cf = s.get("C_vs_A_functional_life")
    if cf:
        lines += [
            "",
            "### C hybrid residual vs paired mechanistic A on held-out functional task metric (frozen-clone probes after life, plasticity OFF on probes)",
            "",
            "| Metric | C arm (hybrid, f_theta frozen) | A arm (mechanistic paired) | no_learning | Paired / group stat | Claim scope |",
            "|---|---:|---:|---:|---|---|",
            f"| O anticipation diff Hz (probe 777) | {cf['C_anticip_diff_summary_hz']['mean']:.3f} | {cf['A_anticip_diff_summary_hz']['mean']:.3f} | {cf['no_learning_anticip_diff_summary_hz']['mean']:.3f} | C−A perm p = {cf['C_minus_A_perm_p_one_sided']:.4f} | {cs_un} |",
            f"| Gain vs no_learning on 777 (Hz) | {cf['C_gain_vs_nl_summary_hz']['mean']:+.3f} | {cf['A_gain_vs_nl_summary_hz']['mean']:+.3f} | 0.0 (by definition) | C−A mean `{cf['C_minus_A_gain_summary_hz']['mean']:+.3f}` Hz | {cs_un} |",
            f"| C−A ind held-out stream diff (Hz) | — | — | — | mean `{cf['C_minus_A_ind_summary_hz']['mean']:+.3f}` Hz | {cs_un} |",
            f"| C f_theta bitwise unchanged all seeds | {cf.get('C_f_theta_unchanged_all', 'n/a')} | True (A parameterless) | True | C adopted over A: `{cf['C_adopted_over_A']}` | {cs_un} |",
            "",
            f"- Seeds `{cf['n_seeds']}`; per-seed values in JSON `C_vs_A_functional_life.per_seed`.",
        ]
    tp = s.get("runtime_throughput_cpu_threads4_N1000")
    if tp:
        lines += [
            "",
            "### Frozen-rule runtime throughput (CPU, N=1000, plasticity ON, measured)",
            "",
            "| Rule | threads | ticks/s | edge rows materialized / (E·tick) | Claim scope |",
            "|---|---:|---:|---:|---|",
        ]
        for r in tp:
            lines.append(f"| {r['label']} | {r['num_threads']} | {r['ticks_per_sec']:.1f} | {r['edge_rows_materialized_per_tick_over_E']:.5f} | {cs_un} |")
    cal = s.get("differentiability_calibration")
    if cal:
        cem = cal["CEM_on_A_scalars"]
        gd = cal["gradient_on_B_surrogate"]
        lines += [
            "",
            "### D36 item 5 — Differentiability-enabled calibration test (same summary target, common random numbers)",
            "",
            f"- Target summary `S*` (names `{cal['summary_names']}`): `{[round(x, 4) for x in cal['target_summary']]}`; fixed scales `{cal['summary_scales']}`; `T_cal={cal['t_cal_ms']:.0f} ms`, gradient-arm `bptt_horizon_ms={cal['bptt_horizon_ms_for_grad_arm']:.1f} ms`. Both methods select best-on-target iterate and are scored on identical held-out streams `{cal['holdout_stream_seeds']}`.",
            "",
            "| Method | params optimized | start target loss | best target loss | mean held-out stream loss | wall (s) | stop reason | Claim scope |",
            "|---|---:|---:|---:|---:|---:|---|---|",
            f"| CEM on A scalars (`mech_lr, mech_tau_elig_ms, mech_a_plus`) | {cem['n_params_optimized']} | {cal['A_at_theta_start_target_loss']:.4f} | {cem['best_target_loss']:.4f} | {cem['mean_holdout_loss']:.4f} | {cem['wall_sec']:.1f} | {cem['stop_reason']} | {cs_un} |",
            f"| Gradient (Adam) on distilled-B network | {gd['n_params_optimized']} | {gd['start_target_loss_before_finetune']:.4f} | {gd['best_target_loss']:.4f} | {gd['mean_holdout_loss']:.4f} | {gd['wall_sec']:.1f} | {gd['stop_reason']} | {cs_un} |",
        ]
    lines += [
        "",
        f"- Adoption rationale (verbatim from summary): {s.get('adoption_rationale', 'n/a')}",
        f"- Canonical label on all A/B/C rows: *{s.get('canonical_label', ABC_CANONICAL_LABEL)}*. B distilled (`distilled_from_teacher`), C hybrid (`hybrid_residual`); neither is emergent learning machinery.",
    ]
    return "\n".join(lines)


def write_markdown_block(exp_path: Path, block: str, begin: str, end: str) -> None:
    existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    if begin in existing and end in existing:
        new_txt = existing.split(begin)[0] + begin + "\n" + block + "\n" + end + existing.split(end)[1]
    else:
        new_txt = existing.rstrip() + "\n\n" + begin + "\n" + block + "\n" + end + "\n"
    exp_path.write_text(new_txt, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("collect", "train_b", "train_c", "eval", "throughput", "calibration", "render", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-collect-seeds", type=int, default=6)
    ap.add_argument("--collect-ms", type=int, default=3000)
    ap.add_argument("--b-steps", type=int, default=600)
    ap.add_argument("--c-updates", type=int, default=60)
    ap.add_argument("--c-seeds", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--cal-wall-budget", type=float, default=120.0)
    ap.add_argument("--cal-max-iters", type=int, default=40)
    ap.add_argument("--cal-max-steps", type=int, default=200)
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/r3")
    ap.add_argument("--write-docs", action="store_true")
    args = ap.parse_args()

    work_dir = ROOT / args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    ctx = make_spawn_context()
    workers = max(1, int(args.workers))
    if args.part == "render":
        rp = work_dir / "r3_summary.json"
        if not rp.exists():
            rp = ROOT / "docs" / "data" / "mc_r3_summary.json"
        s_obj = json.loads(rp.read_text(encoding="utf-8"))
        (work_dir / "r3_summary.json").write_text(json.dumps(s_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (ROOT / "docs" / "data" / "mc_r3_summary.json").write_text(json.dumps(s_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_markdown_block(ROOT / "docs" / "EXPERIMENTS.md", render_r3_markdown(s_obj), "<!-- MC_R3_BEGIN -->", "<!-- MC_R3_END -->")
        print("[r3 render] re-rendered mc_r3_summary.json and EXPERIMENTS.md MC_R3 block from saved summary (no new simulations)", flush=True)
        return

    if args.part in ("collect", "all"):
        t_jobs = [{"seed": 100 + i * 17, "B": 12, "T_ms": int(args.collect_ms)} for i in range(int(args.n_collect_seeds))]
        with ctx.Pool(workers) as pool:
            cols = pool.map(collect_worker, t_jobs)
        paths = []
        for i, c in enumerate(cols):
            p = work_dir / f"transitions_seed_{i}.pt"
            torch.save({"ds": c["ds"], "edge_names": c["edge_names"], "cfg_dict": c["cfg_dict"], "n_samples": c["n_samples"]}, p)
            paths.append(str(p))
            print(f"[collect] seed {c['seed']} samples={c['n_samples']} -> {p}", flush=True)
        (work_dir / "collect_manifest.json").write_text(json.dumps({"paths": paths, "n_samples": [c["n_samples"] for c in cols]}, indent=2) + "\n")

    if args.part in ("train_b", "all"):
        paths = json.loads((work_dir / "collect_manifest.json").read_text())["paths"]
        b_res = train_b_distillation(paths, work_dir, n_steps=int(args.b_steps))
        (work_dir / "train_b_summary.json").write_text(json.dumps(b_res, indent=2, allow_nan=False) + "\n")
        print(f"[train B] val norm MSE={b_res['val_eval']['normalized_mse_by_channel_std']:.4f} groups={b_res['val_eval']['groups']}", flush=True)

    if args.part in ("train_c", "all"):
        cs = [seed_for_c_plus(0, 500), seed_for_c_plus(1, 900)]
        c_seeds = [int(s) for s in args.c_seeds.split(",") if s.strip()]
        jobs = [{"seed": s, "n_updates": int(args.c_updates), "cont_seeds": cs, "num_threads": 1, "ckpt_path": str(work_dir / f"C_rule_seed{s}.pt")} for s in c_seeds]
        with ctx.Pool(workers) as pool:
            c_sum = list(pool.imap(train_c_residual_worker, jobs, chunksize=1))
        (work_dir / "train_c_summary.json").write_text(json.dumps(c_sum, indent=2) + "\n", encoding="utf-8")

    if args.part == "throughput":
        tps = run_throughput_measurements(work_dir)
        out = {"code_version": code_version(), "runtime_throughput_cpu_N1000": tps}
        (work_dir / "throughput_summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        if args.write_docs:
            (ROOT / "docs" / "data" / "mc_r3_throughput.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        print(f"[r3 throughput] {[(r['label'], round(r['ticks_per_sec'], 1)) for r in tps]}", flush=True)
        return

    if args.part == "calibration":
        cal = run_calibration_comparison(
            work_dir, wall_budget_sec=float(args.cal_wall_budget),
            cem_max_iters=int(args.cal_max_iters), grad_max_steps=int(args.cal_max_steps),
        )
        (work_dir / "calibration_summary.json").write_text(json.dumps(cal, indent=2, allow_nan=False) + "\n")
        if args.write_docs:
            (ROOT / "docs" / "data" / "mc_r3_calibration.json").write_text(json.dumps(cal, indent=2, allow_nan=False) + "\n")
        print(
            f"[r3 calibration] CEM best={cal['CEM_on_A_scalars']['best_target_loss']:.4f} hold={cal['CEM_on_A_scalars']['mean_holdout_loss']:.4f}; "
            f"GD-B best={cal['gradient_on_B_surrogate']['best_target_loss']:.4f} hold={cal['gradient_on_B_surrogate']['mean_holdout_loss']:.4f}",
            flush=True,
        )
        return

    if args.part in ("eval", "all"):
        eval_summary: dict[str, Any] = {"code_version": code_version(), "canonical_label": ABC_CANONICAL_LABEL}
        tb_path = work_dir / "train_b_summary.json"
        if tb_path.exists():
            eval_summary["train_b_distillation"] = json.loads(tb_path.read_text())
        bp = work_dir / "B_distilled_rule.pt"
        if bp.exists():
            regimes = ["matched", "narrow_M", "broad_M", "stoch_release"]
            seeds = [11, 22, 33, 44, 55, 66]
            for regime in regimes:
                jobs = [{"ckpt_B_path": str(bp), "seed": s, "regime": regime, "num_cells": 512, "T_max_ms": 10000} for s in seeds]
                with ctx.Pool(workers) as pool:
                    recs = list(pool.imap(eval_B_closed_loop_worker, jobs, chunksize=1))
                eval_summary.setdefault("B_closed_loop_by_regime", {})[regime] = {
                    "n_seeds": len(recs),
                    "mean_abs_s_diff_summary": summary_stats([r["mean_abs_s_diff"] for r in recs]),
                    "final_abs_s_diff_summary": summary_stats([r["final_abs_s_diff"] for r in recs]),
                    "mean_abs_rate_E_diff_hz_summary": summary_stats([r["mean_abs_rate_E_diff_hz"] for r in recs]),
                    "final_abs_rate_E_diff_hz_summary": summary_stats([r["final_abs_rate_E_diff_hz"] for r in recs]),
                    "mean_final_rate_A_hz": float(np.mean([r["final_rates_A_B"][0] for r in recs])),
                    "mean_final_rate_B_hz": float(np.mean([r["final_rates_A_B"][1] for r in recs])),
                    "f_theta_unchanged_all": all(bool(r.get("f_theta_unchanged_during_closed_loop", False)) for r in recs),
                    "per_seed": [{k: v for k, v in r.items() if k != "manifest"} for r in recs],
                    "manifests": [r["manifest"] for r in recs],
                }
                blk = eval_summary["B_closed_loop_by_regime"][regime]
                print(
                    f"[eval B {regime}] mean abs s diff={blk['mean_abs_s_diff_summary']['mean']:.4f} "
                    f"final rate A/B={blk['mean_final_rate_A_hz']:.2f}/{blk['mean_final_rate_B_hz']:.2f} Hz",
                    flush=True,
                )

            per_s = eval_summary["B_closed_loop_by_regime"]["matched"]["per_seed"]
            horizon_tab = []
            for t_target in (500, 2000, 5000, 10000):
                vals_s, vals_r = [], []
                for rec in per_s:
                    match = [x for x in rec["records"] if x["tick"] == t_target]
                    if match:
                        vals_s.append(match[0]["abs_s_diff"])
                        vals_r.append(match[0]["abs_rate_E_diff"])
                if vals_s:
                    horizon_tab.append({"horizon_ms": t_target, "mean_abs_s_diff": float(np.mean(vals_s)), "mean_abs_rate_E_diff_hz": float(np.mean(vals_r))})
            eval_summary["B_horizon_drift_matched"] = horizon_tab

        c_ckpts = sorted(work_dir.glob("C_rule_seed*.pt"))
        if c_ckpts:
            jobs = [{"ckpt_C_path": str(p), "life_trials": 40, "probe_trials": 30} for p in c_ckpts]
            with ctx.Pool(workers) as pool:
                c_recs = list(pool.imap(eval_C_functional_worker, jobs, chunksize=1))
            diffs = [float(r["C_minus_A_anticip_hz"]) for r in c_recs]
            c_perm = paired_permutation_p_one_sided(diffs)
            ind_diffs = [float(r["C_minus_A_ind_hz"]) for r in c_recs]
            eval_summary["C_vs_A_functional_life"] = {
                "n_seeds": len(diffs),
                "C_anticip_diff_summary_hz": summary_stats([r["C"]["o_anticip_diff_hz"] for r in c_recs]),
                "A_anticip_diff_summary_hz": summary_stats([r["A"]["o_anticip_diff_hz"] for r in c_recs]),
                "no_learning_anticip_diff_summary_hz": summary_stats([r["no_learning"]["o_anticip_diff_hz"] for r in c_recs]),
                "C_gain_vs_nl_summary_hz": summary_stats([r["C_gain_vs_nl_777_hz"] for r in c_recs]),
                "A_gain_vs_nl_summary_hz": summary_stats([r["A_gain_vs_nl_777_hz"] for r in c_recs]),
                "C_minus_A_gain_summary_hz": summary_stats(diffs),
                "C_minus_A_ind_summary_hz": summary_stats(ind_diffs),
                "C_minus_A_perm_p_one_sided": c_perm,
                "C_f_theta_unchanged_all": all(bool(r.get("C_f_theta_unchanged", False)) for r in c_recs),
                "C_adopted_over_A": bool(
                    len(diffs) >= 5 and c_perm < 0.05 and float(np.mean(diffs)) > 0
                    and float(np.mean(ind_diffs)) > 0
                    and all(r["C"]["mean_e_rate_hz"] < 45.0 for r in c_recs)
                ),
                "per_seed": c_recs,
            }

        tp_path = work_dir / "throughput_summary.json"
        tps = json.loads(tp_path.read_text())["runtime_throughput_cpu_N1000"] if tp_path.exists() else run_throughput_measurements(work_dir)
        eval_summary["runtime_throughput_cpu_threads4_N1000"] = tps
        cal_path = work_dir / "calibration_summary.json"
        if cal_path.exists():
            eval_summary["differentiability_calibration"] = json.loads(cal_path.read_text())

        tp_map = {r["label"]: r["ticks_per_sec"] for r in tps}
        eval_summary["throughput_ticks_per_sec"] = tp_map
        b_rt_faster = bool(tp_map.get("B_distilled_frozen_f_theta", 0.0) > 1.2 * tp_map.get("A_mechanistic", 1e30))
        drift_matched = float(eval_summary.get("B_closed_loop_by_regime", {}).get("matched", {}).get("final_abs_rate_E_diff_hz_summary", {}).get("mean", 1e9))
        b_drift_bounded = bool(drift_matched < 2.0)
        cal_blk = eval_summary.get("differentiability_calibration", {})
        cal_better = False
        if cal_blk and "CEM_on_A_scalars" in cal_blk:
            c_t01 = cal_blk["CEM_on_A_scalars"]["times_to_thresholds_wall_sec"].get("0.1")
            b_t01 = cal_blk["gradient_on_B_surrogate"]["times_to_thresholds_wall_sec"].get("0.1")
            cal_better = bool(
                c_t01 is not None and b_t01 is not None and b_t01 < 0.5 * c_t01
                and cal_blk["gradient_on_B_surrogate"]["mean_holdout_loss"] < cal_blk["CEM_on_A_scalars"]["mean_holdout_loss"]
            )
        eval_summary["B_faster_than_A_runtime"] = b_rt_faster
        eval_summary["B_drift_bounded_lt_2hz_final_matched"] = b_drift_bounded
        eval_summary["B_calibration_efficiency_benefit"] = cal_better
        b_benefit = bool((b_rt_faster and b_drift_bounded) or (cal_better and b_drift_bounded))
        eval_summary["B_adopted_over_A_default"] = b_benefit
        eval_summary["adoption_rationale"] = (
            "D36 quantitative pre-registration: B replaces A default iff (B runtime > 1.2x A AND matched final closed-loop E-rate "
            "divergence < 2 Hz) OR (B reaches target calibration loss 0.1 in < 0.5x CEM wall time to 0.1 AND B mean held-out summary "
            "loss < CEM mean held-out loss AND matched E-rate divergence < 2 Hz). C replaces A only if >=5 seeds, paired perm p<0.05, "
            "positive mean C-A on both 777 and ind probes, and C probe E rate <45 Hz on all seeds. A/B/C label: "
            + ABC_CANONICAL_LABEL
        )

        (work_dir / "r3_summary.json").write_text(json.dumps(eval_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.write_docs:
            out_p = ROOT / "docs" / "data" / "mc_r3_summary.json"
            out_p.write_text(json.dumps(eval_summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            write_markdown_block(ROOT / "docs" / "EXPERIMENTS.md", render_r3_markdown(eval_summary), "<!-- MC_R3_BEGIN -->", "<!-- MC_R3_END -->")
            print(f"[r3 eval] wrote {out_p} and EXPERIMENTS.md MC_R3 block", flush=True)
        print(f"[r3 eval] decisions: B_adopted={eval_summary['B_adopted_over_A_default']}, C_adopted={eval_summary.get('C_vs_A_functional_life', {}).get('C_adopted_over_A')}", flush=True)


if __name__ == "__main__":
    main()
