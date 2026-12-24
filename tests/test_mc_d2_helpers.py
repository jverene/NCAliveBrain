from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import save_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import paired_permutation_p_one_sided
from run_mc_d2_mechanism import (
    _direct_lazy_touch,
    measure_clean_impulse_traces,
    measure_delay_curve,
    measure_reward_consolidation_ds,
    rule_sd_sha256,
    run_tau_for_seed,
)
import run_mc_d2_mechanism as d2
import run_mc_r5_continual_lesions as r5


def _small_e_cfg() -> MicrocircuitConfig:
    return MicrocircuitConfig.for_arm(
        "E-strict",
        seed=17,
        overrides={
            "graph": {"num_cells": 64, "mean_in_degree": 10.0},
            "params": {"edge_init_out_std": 0.05},
            "input_diet": {"K_latent": 4, "edge_hidden": 16, "edge_layers": 2},
            "task": {
                "name": "delayed_reward_cue", "period_ms": 200.0, "sensory_delay_ms": 5.0,
                "cue_duration_ms": 20.0, "reward_delay_ms": 65.0, "reward_duration_ms": 15.0,
                "sensory_cells_per_cue": 4, "readout_cells_per_group": 6,
            },
        },
    )


def test_direct_lazy_touch_and_clean_impulse_exact_decay():
    cfg = _small_e_cfg()
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    st = eng.state
    z_before = st.materialize_rows(torch.arange(st.E, dtype=torch.long), t=int(st.tick))[0][:, st.reg.latent_indices].detach().clone()
    assert torch.allclose(z_before, torch.zeros_like(z_before))

    # Touch at t=0 with pre=1, then verify pure exponential lazy decay between t=1..9 on read without mutating state
    d2_t = int(st.tick)
    from run_mc_d2_mechanism import _read_lazy_latent_at
    _direct_lazy_touch(st, eng.rule, d2_t, 1.0, 0.0, 0.0)
    last_t_after = st.edge_last_t.clone()
    ch_after = st.edge_ch.clone()
    z0 = _read_lazy_latent_at(st, d2_t)
    tau = st.tau_base_ms.detach().cpu().numpy()
    dt = float(cfg.plant.dt_ms)
    for dt_ticks in (1, 3, 7, 9):
        zt = _read_lazy_latent_at(st, d2_t + dt_ticks)
        expected = z0 * np.exp(-dt_ticks * dt / tau)[None, :]
        assert np.allclose(zt, expected, rtol=1e-5, atol=1e-6)
    assert torch.equal(st.edge_last_t, last_t_after), "read-only lazy read must not mutate edge_last_t"
    assert torch.equal(st.edge_ch, ch_after)


def test_clean_impulse_and_ds_and_tau_worker_smoke(tmp_path: Path):
    cfg = _small_e_cfg()
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.set_task(__import__("ncalive_brain.microcircuit.tasks", fromlist=["create_task_for_engine"]).create_task_for_engine(cfg, eng.topo))
    t_axis, z = measure_clean_impulse_traces(eng, pair_sep_ms=10.0, T_obs_ms=120.0)
    assert z.shape == (120, eng.E, 4) and len(t_axis) == 120 and np.isfinite(z).all()
    ds = measure_reward_consolidation_ds(eng, pair_sep_ms=10.0, m_env_delay_ms=40.0)
    assert ds.shape == (eng.E,) and np.isfinite(ds).all()

    ckpt = {
        "cfg_dict": cfg.to_dict(),
        "life_init_engine_sd": eng.state_dict(),
        "training_signal": "unit_test_smoke",
        "bptt_horizon_ms": 200.0,
        "arm": "E-strict",
    }
    p = tmp_path / "tiny_ck.pt"
    save_checkpoint_file(ckpt, str(p))
    out = run_tau_for_seed({"ckpt_path": str(p), "seed": 3, "T_obs_ms": 200.0, "n_rew_repeats": 4, "n_boot": 3})
    assert len(out["per_channel"]) == 4
    assert math.isfinite(out["ds_on_z_linear_r2"]) and len(out["ds_channel_linear_weights"]) == 4
    assert out["ds_regression_n_samples"] == 4 * eng.E


def test_measure_delay_curve_holds_period_fixed(monkeypatch):
    cfg = _small_e_cfg()
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    from ncalive_brain.microcircuit.tasks import create_task_for_engine
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.task.phase_origin_tick = 0
    eng_sd = eng.state_dict()
    fake_ck = {"cfg_dict": cfg.to_dict(), "life_init_engine_sd": eng_sd}

    monkeypatch.setattr(d2, "load_base_from_ckpt", lambda path: (eng, fake_ck))
    seen_periods = []

    def fake_life(base_eng, n_life, n_probe_trials=20):
        seen_periods.append(float(base_eng.task.cfg.period_ms))
        return {"gain_delay_hz": 5.0, "pl_delay_hz": 8.0, "nl_delay_hz": 3.0, "gain_imm_hz": 0.5}

    monkeypatch.setattr(d2, "_life_perf_pair", fake_life)
    delays = [20.0, 110.0, 240.0]
    out = measure_delay_curve("fake", delays, gamma=1.0, channel_k=0, n_life_trials=4)
    assert len(seen_periods) == len(delays)
    assert len(set(seen_periods)) == 1, f"period_ms changed across delays: {set(seen_periods)}"
    assert out["period_ms_fixed"] == seen_periods[0] and out["period_ms_fixed"] >= 310.0


def test_rule_hash_and_r5_two_sided_perm_and_propose_clean(tmp_path: Path):
    cfg = _small_e_cfg()
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    h1 = rule_sd_sha256(eng.rule.state_dict())
    sd2 = eng.rule.state_dict()
    sd2["model"]["mlp.0.weight"] = sd2["model"]["mlp.0.weight"] + 1e-3
    h2 = rule_sd_sha256(sd2)
    assert h1 != h2 and rule_sd_sha256(eng.rule.state_dict()) == h1

    vals = [1.0, 2.0, 3.0, 4.0]
    assert r5._perm_p_two_sided(vals) == 0.125
    assert paired_permutation_p_one_sided(vals) == 0.0625

    from ncalive_brain.microcircuit.provenance import MechanismAdmissionLedger
    import run_mc_r1_admissions as r1

    lp = tmp_path / "adm.json"
    led = MechanismAdmissionLedger.load(lp)
    stp_spec = next(c for c in r1.MECHANISM_CONTRACTS if c["mechanism"] == "stp")
    r1._propose_clean(led, stp_spec)
    led.record_result("stp", passed=False, measured_summary={"old": 1}, evidence_ref="old.json")
    r1._propose_clean(led, stp_spec)
    assert led.entries["stp"]["status"] == "proposed"
    assert len(led.entries["stp"]["history"]) == 2 and led.entries["stp"]["history"][0]["measured_summary"] == {"old": 1}
    assert led.entries["stp"]["expected_gain"]["threshold_vs_without"] == 0.05
    assert "abs_pp_minus_1" in led.entries["stp"]["expected_gain"]["metric"]
    assert "pre_run_amendment" in led.entries["stp"]
