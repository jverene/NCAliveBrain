"""Tests for D1 meta-training causal window, per-b schedules, and frozen-f_theta life controls."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import bitwise_state_equal
from ncalive_brain.microcircuit.meta import functional_objective_loss, rollout_window
from ncalive_brain.microcircuit.tasks import DelayedRewardCueTask, seed_for_c_plus
from run_mc_emergence import (
    _life_eng_from_snapshot,
    balanced_contingency_seeds,
    d1_overrides,
    eval_trained_seed_worker,
    meta_train_worker,
)


def test_seed_for_c_plus_and_balanced_contingencies():
    for target in (0, 1):
        s = seed_for_c_plus(target, 12345 + target * 17)
        assert isinstance(s, int)
        # Verify seed produces desired base c_plus via task hash formula
        from ncalive_brain.microcircuit.tasks import _hash_uniform_int
        assert _hash_uniform_int(s, 0, 31, 2) == target
    cs = balanced_contingency_seeds(8, 777)
    assert len(cs) == 8 and len(set(cs)) == 8
    for b, c in enumerate(cs):
        from ncalive_brain.microcircuit.tasks import _hash_uniform_int
        assert _hash_uniform_int(c, 0, 31, 2) == b % 2


def _make_multiseed_task(B: int = 3, N: int = 80):
    cfg = MicrocircuitConfig.for_arm(
        "E-strict",
        seed=3,
        overrides={
            "graph": {"num_cells": N, "mean_in_degree": 12},
            "task": {
                "name": "delayed_reward_cue",
                "period_ms": 200.0,
                "sensory_delay_ms": 5.0,
                "cue_duration_ms": 20.0,
                "reward_delay_ms": 65.0,
                "reward_duration_ms": 15.0,
                "sensory_cells_per_cue": 8,
                "readout_cells_per_group": 10,
                "m_env_unrewarded_amplitude": -1.0,
            },
        },
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    is_exc = torch.tensor(eng.topo.phenotype_cell["is_exc"], dtype=torch.float32)
    s_seeds = [101 + 37 * b for b in range(B)]
    c_seeds = balanced_contingency_seeds(B, 999)
    t = DelayedRewardCueTask(
        cfg.task,
        cfg.plant.dt_ms,
        eng.topo.positions,
        is_exc,
        stream_seed=s_seeds[0],
        subset_seed=777,
        stream_seeds=s_seeds,
        contingency_seeds=c_seeds,
        reversible=False,
    )
    return cfg, eng.topo, t, s_seeds, c_seeds


def test_multiseed_task_alignment_and_low_target():
    cfg, topo, t, s_seeds, c_seeds = _make_multiseed_task(B=3, N=80)
    B = 3

    class StubState:
        def __init__(self):
            self.m_env = torch.zeros(B)

    class StubEng:
        def __init__(self):
            self.B = B
            self.N = topo.N
            self.device = torch.device("cpu")
            self.dtype = torch.float32
            self.state = StubState()
            self.tick = 0

    se = StubEng()
    target, m_env = t.target_and_menv_matrix(0, 2 * t.period_ticks, B, target_high_rate_hz=12.0, target_low_rate_hz=2.0)
    low_prob = 2.0 * t.dt_ms / 1000.0
    high_prob = 12.0 * t.dt_ms / 1000.0
    assert torch.all((target == 0) | (m_env == 0))

    for tick in range(2 * t.period_ticks):
        se.tick = tick
        sens = t.prepare_tick(se)
        assert torch.allclose(se.state.m_env, m_env[tick].to(se.state.m_env.dtype)), f"m_env mismatch tick {tick}"
        for b in range(B):
            inf = t.trial_info_at_tick(tick, stream_seed=s_seeds[b], contingency_seed=c_seeds[b])
            c_plus_b = t.rewarded_cue_in_block(inf["trial_index"] // t.block_trials, contingency_seed=c_seeds[b])
            exp_t = 0.0
            if inf["anticip_active"]:
                exp_t = high_prob if inf["cue"] == c_plus_b else low_prob
            assert abs(float(target[tick, b].item()) - exp_t) < 1e-7
            if inf["in_cue"]:
                cids = t.sensory_ids[inf["cue"]]
                assert float(sens[b, cids].min().item()) >= cfg.task.cue_amplitude - 1e-5
    # Per-b c_plus values include both 0 and 1 in batch
    cpls = [t.rewarded_cue_in_block(0, contingency_seed=c_seeds[b]) for b in range(B)]
    assert cpls == [0, 1, 0]


def test_causal_window_bptt_reaches_trace_tau_and_weights():
    cfg_dict, meta = d1_overrides(
        "E-strict",
        seed=11,
        graph_extra={"num_cells": 48, "mean_in_degree": 10},
        task_extra={"period_ms": 80.0, "sensory_delay_ms": 2.0, "cue_duration_ms": 10.0, "reward_delay_ms": 30.0, "reward_duration_ms": 8.0, "sensory_cells_per_cue": 6, "readout_cells_per_group": 8},
        meta_extra={"K_latent": 3, "edge_hidden": 8, "edge_layers": 1},
    )
    cfg_dict["params"]["edge_init_out_std"] = 0.03
    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    eng = MicrocircuitEngine(cfg, B=2, device="cpu", dtype=torch.float32)
    eng.rule.set_frozen(False)
    is_exc = torch.tensor(eng.topo.phenotype_cell["is_exc"], dtype=torch.float32)
    c_seeds = balanced_contingency_seeds(2, 444)
    t = DelayedRewardCueTask(
        cfg.task, cfg.plant.dt_ms, eng.topo.positions, is_exc,
        stream_seed=10, subset_seed=222, stream_seeds=[10, 20], contingency_seeds=c_seeds, reversible=False,
    )
    t.phase_origin_tick = 0
    eng.set_task(t)
    P = int(t.period_ticks)
    T_win = 2 * P
    tp, _ = t.target_and_menv_matrix(0, T_win, 2, target_high_rate_hz=12.0, target_low_rate_hz=2.0)
    target_hz = tp * (1000.0 / cfg.plant.dt_ms)
    mask = torch.zeros(T_win)
    for i in range(T_win):
        if i >= P and t.anticip_start_ticks <= (i % P) < t.out_start_ticks:
            mask[i] = 1.0

    spk, v = rollout_window(eng, T_win, surrogate=True, surrogate_temp=2.0)
    loss, parts = functional_objective_loss(
        spk, v, eng.state, target_hz, t.readout_mask,
        w_task=1.0, w_rate=0.01, w_energy=1e-4, task_loss_mask=mask,
    )
    assert loss.requires_grad
    assert parts["loss_task"] > 0
    loss.backward()
    last_w = eng.rule.model.mlp[-1].weight
    assert last_w.grad is not None and float(last_w.grad.abs().sum().item()) > 0
    assert eng.rule.model.log_tau.grad is not None
    assert float(eng.rule.model.log_tau.grad.abs().sum().item()) > 0


def test_meta_train_and_eval_smoke_f_theta_frozen_and_controls(tmp_path):
    cfg_dict, meta = d1_overrides(
        "E-strict",
        seed=7,
        graph_extra={"num_cells": 48, "mean_in_degree": 10},
        task_extra={
            "period_ms": 100.0, "sensory_delay_ms": 2.0, "cue_duration_ms": 10.0, "reward_delay_ms": 30.0,
            "reward_duration_ms": 8.0, "sensory_cells_per_cue": 6, "readout_cells_per_group": 8,
        },
        meta_extra={"B": 4, "n_meta_updates": 2, "K_trials_in_win": 2, "num_threads_per_worker": 1, "edge_hidden": 8, "K_latent": 4},
    )
    ckpt_path = str(tmp_path / "mini_e.pt")
    job = {
        "arm": "E-strict",
        "seed": 7,
        "cfg_dict": cfg_dict,
        "meta_params": meta,
        "ckpt_path": ckpt_path,
        "ladder_pass_verified": True,
        "allow_unladdered": False,
        "label": "mini",
    }
    res = meta_train_worker(job)
    assert res["rule_frozen"] is True and res["nonfinite_losses"] == 0
    ckpt = load_checkpoint_file(ckpt_path, map_location="cpu")
    assert ckpt["rule_frozen"] is True
    assert ckpt["bptt_horizon_ms"] == 200.0
    assert ckpt["manifest"]["arm"] == "E-strict"
    assert ckpt["manifest"]["biological_claim_ceiling"] == "algorithmic_level_only"
    assert set(ckpt["manifest"]["input_diet"]["allowed_groups"]) == {
        "edge_strength", "pre_event", "post_event", "edge_latent", "mod_env",
    }

    cfg = MicrocircuitConfig.from_dict(ckpt["cfg_dict"])
    e_a = _life_eng_from_snapshot(cfg, ckpt["life_init_engine_sd"])
    e_b = _life_eng_from_snapshot(cfg, ckpt["life_init_engine_sd"])
    assert all(bitwise_state_equal(e_a, e_b).values())

    ev = eval_trained_seed_worker(
        {
            "ckpt_path": ckpt_path,
            "arm_label_override": "E-strict",
            "num_threads": 1,
            "life_params": {"n_life_trials": 5, "n_probe_fit_trials": 4, "n_probe_test_trials": 5, "include_delay_shift_life": True, "delay_shift_ms": 10.0},
        }
    )
    assert ev["life_init_bitwise_equal_all_arms"] is True
    assert ev["f_theta_unchanged_all_life_arms"] is True
    assert set(ev["life_arms"].keys()) == {"contingent", "no_learning", "shuffled_M_env", "zero_modulator", "delay_shift_life"}
    for m, rec in ev["life_arms"].items():
        assert rec["f_theta_unchanged_during_life"] is True
        assert rec["life_nonfinite_ok"] is True
