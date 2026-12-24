"""Tests for differentiable BPTT lazy plasticity, gradient correctness, and functional objective."""

from __future__ import annotations

import torch

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.meta import (
    differentiable_tau_rates,
    functional_objective_loss,
    rollout_window,
    tbptt_detach,
)
from ncalive_brain.microcircuit.plasticity import apply_plasticity_at_tick


def test_bptt_path_matches_lazy_runtime_at_fixed_tau():
    cfg = MicrocircuitConfig.for_arm(
        "E-strict",
        seed=23,
        overrides={
            "graph": {"num_cells": 50, "mean_in_degree": 10},
            "input_diet": {"K_latent": 4},
            "params": {"edge_init_out_std": 0.05},
        },
    )
    e_rt = MicrocircuitEngine(cfg, B=2, device="cpu", dtype=torch.float64)
    e_bptt = e_rt.clone()
    # Enable log_tau requires_grad and override rates from parameter
    e_bptt.rule.set_frozen(False)
    e_bptt.rule.model.log_tau.requires_grad_(True)

    for t in range(120):
        # deterministic fixed inputs shared by both
        pre = torch.zeros((2, e_rt.N), dtype=torch.float64)
        post = torch.zeros((2, e_rt.N), dtype=torch.float64)
        pre[0, t % e_rt.N] = 1.0
        post[1, (t * 3) % e_rt.N] = 1.0
        m = torch.tensor([0.8 if t % 15 < 4 else 0.0, 0.0], dtype=torch.float64)

        # Runtime lazy on e_rt with forced ring events
        st1 = e_rt.state
        st1.spike_now = post.clone()
        st1.m_env = m.clone()
        st1.spike_ring[:, t % st1.spike_ring.shape[1], :] = pre
        apply_plasticity_at_tick(st1, e_rt.rule, t, 1.0, False, True, True, False)
        st1.tick = t + 1

        # BPTT differentiable path via step_one? Use identical forced plasticity via differentiable rates:
        st2 = e_bptt.state
        st2.spike_now = post.clone()
        st2.m_env = m.clone()
        st2.spike_ring[:, t % st2.spike_ring.shape[1], :] = pre
        with differentiable_tau_rates(e_bptt):
            apply_plasticity_at_tick(st2, e_bptt.rule, t, 1.0, False, True, True, False)
        st2.tick = t + 1

    assert torch.allclose(e_bptt.state.edge_ch, e_rt.state.edge_ch, atol=1e-13, rtol=0)
    assert torch.equal(e_bptt.state.edge_last_t, e_rt.state.edge_last_t)


def test_finite_difference_gradient_check_through_bptt_window():
    torch.set_num_threads(1)
    cfg = MicrocircuitConfig.for_arm(
        "E-strict",
        seed=31,
        overrides={
            "graph": {"num_cells": 24, "mean_in_degree": 6},
            "plant": {"v_init_spread_mv": 0.0, "tau_ref_ms": 2.0},
            "input_diet": {"K_latent": 3, "edge_hidden": 8, "edge_layers": 1},
            "background": {"enabled": False},
            "plasticity": {"release_prob": 1.0, "plasticity_interval_ticks": 3},
            "params": {"edge_init_out_std": 0.05},
        },
    )
    cfg.dtype = "float64"
    cfg.validate()

    # Fixed external Poisson-like sensory conductance input sequence (precomputed, non-grad)
    T_win = 18
    B = 2
    g_in = torch.Generator().manual_seed(555)
    sens_seq = (torch.rand((T_win, B, cfg.graph.num_cells), generator=g_in) < 0.08).to(torch.float64) * 1.5
    m_env_seq = torch.zeros((T_win, B), dtype=torch.float64)
    m_env_seq[12:15] = 1.0

    class _SensSeqTask:
        def __init__(self, start_tick: int):
            self.start_tick = start_tick

        def prepare_tick(self, engine):
            t_rel = engine.tick - self.start_tick
            engine.state.m_env = m_env_seq[t_rel].clone()
            return sens_seq[t_rel].clone()

    base_eng = MicrocircuitEngine(cfg, B=B, device="cpu", dtype=torch.float64)
    base_eng.rule.model.log_tau.requires_grad_(True)
    start_tick = int(base_eng.tick)
    base_eng.set_task(_SensSeqTask(start_tick))
    init_state_sd = base_eng.state.state_dict()
    init_rng_bg = base_eng.rng_bg.state_dict()
    init_stim = base_eng.stim_buffer.clone()

    def run_clean_loss(eng: MicrocircuitEngine) -> torch.Tensor:
        eng.state.load_state_dict(init_state_sd)
        eng.rng_bg.load_state_dict(init_rng_bg)
        eng.stim_buffer = init_stim.clone()
        st = eng.state
        with differentiable_tau_rates(eng):
            for _ in range(T_win):
                eng.step_one(surrogate=False)
        v_end = st.cell_ch[:, :, eng.reg.c_idx("v")]
        s_amp = st.edge_ch[:, :, eng.reg.e_idx("s_ampa")]
        target_v = torch.linspace(-60.0, -50.0, steps=st.N, dtype=torch.float64).unsqueeze(0).expand(B, -1)
        return ((v_end - target_v) ** 2).mean() + 5.0 * ((s_amp - 1.3) ** 2).mean()

    params = [p for p in base_eng.rule.parameters() if p.requires_grad]
    for p in params:
        if p.grad is not None:
            p.grad.zero_()

    loss = run_clean_loss(base_eng)
    loss.backward()
    grads = {i: (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for i, p in enumerate(params)}
    assert any(float(g.abs().max().item()) > 0 for g in grads.values()), "no gradient flowed through BPTT window"

    eps = 1e-5
    atol = 1e-7
    rtol = 2e-3
    worst_ratio = 0.0
    checked = 0
    for p, g_auto in zip(params, grads.values()):
        flat_p = p.detach().view(-1)
        flat_g = g_auto.view(-1)
        n_elem = flat_p.numel()
        idxs = torch.linspace(0, n_elem - 1, steps=min(8, n_elem)).long().tolist()
        for idx in idxs:
            orig = float(flat_p[idx].item())
            with torch.no_grad():
                flat_p[idx] = orig + eps
            lp = float(run_clean_loss(base_eng).item())
            with torch.no_grad():
                flat_p[idx] = orig - eps
            lm = float(run_clean_loss(base_eng).item())
            with torch.no_grad():
                flat_p[idx] = orig
            fd = (lp - lm) / (2.0 * eps)
            an = float(flat_g[idx].item())
            allowed = atol + rtol * max(abs(fd), abs(an))
            ratio = abs(fd - an) / allowed
            worst_ratio = max(worst_ratio, ratio)
            checked += 1
    assert checked >= 15
    assert worst_ratio < 1.0, f"autograd vs finite-difference exceeded abs+rel tolerance by factor {worst_ratio}"


def test_functional_objective_and_tbptt_detach():
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=4, overrides={"graph": {"num_cells": 60, "mean_in_degree": 12}})
    eng = MicrocircuitEngine(cfg, B=4, device="cpu")
    eng.rule.set_frozen(False)
    readout = torch.zeros(eng.N, dtype=torch.bool)
    readout[:10] = True
    # spike_stack values are spikes per dt tick; 0.05 per 1 ms tick = 50 Hz -> target 50 Hz in Hz units
    target = torch.full((20, 4), 50.0)

    loss1, parts1 = functional_objective_loss(
        torch.ones((20, 4, eng.N)) * 0.05, torch.zeros((20, 4, eng.N)), eng.state, target, readout
    )
    assert parts1["loss_task"] < 1e-10
    assert float(loss1.item()) >= 0.0

    # Mask selects subset of ticks: matching pred only on masked ticks gives zero loss_task
    m = torch.zeros(20)
    m[2:5] = 1.0
    spk_masked = torch.zeros((20, 4, eng.N))
    spk_masked[2:5, :, readout] = 0.01  # 10 Hz on masked ticks, 0 Hz elsewhere
    tgt_masked = torch.zeros((20, 4))
    tgt_masked[2:5] = 10.0
    lm, pm = functional_objective_loss(spk_masked, torch.zeros_like(spk_masked), eng.state, tgt_masked, readout, task_loss_mask=m)
    assert pm["loss_task"] < 1e-10

    spk, v = rollout_window(eng, 20, surrogate=True, readout_mask=readout)
    assert spk.shape == (20, 4, eng.N) and v.shape == (20, 4, eng.N)
    loss, parts = functional_objective_loss(spk, v, eng.state, target, readout, w_task=10.0)
    assert loss.requires_grad
    loss.backward()
    gnorm = sum(float(p.grad.norm().item()) for p in eng.rule.parameters() if p.grad is not None)
    assert gnorm > 0.0
    tbptt_detach(eng)
    assert not eng.state.edge_ch.requires_grad
    assert not eng.state.cell_ch.requires_grad
    assert eng.state._decay_rates_override is None


def test_segment_bin_ids_mse_matches_manual_segment_means():
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=5, overrides={"graph": {"num_cells": 20, "mean_in_degree": 6}})
    eng = MicrocircuitEngine(cfg, B=2, device="cpu")
    T, B, N = 6, 2, eng.N
    readout = torch.zeros(N, dtype=torch.bool)
    readout[:4] = True
    # Construct spk values constant per segment on readout: seg0 ticks 0..2 pred rate 10Hz, seg1 ticks 3..5 pred rate 20Hz
    dt_ms = cfg.plant.dt_ms
    spk = torch.zeros((T, B, N))
    for t in range(T):
        hz = 10.0 if t < 3 else 20.0
        spk[t, :, readout] = hz * dt_ms / 1000.0
    tgt_hz = torch.zeros((T, B))
    tgt_hz[:3] = 8.0  # seg0 target mean 8 Hz (err +2 Hz -> 4)
    tgt_hz[3:] = 24.0  # seg1 target mean 24 Hz (err -4 Hz -> 16)
    bids = torch.tensor([0, 0, 0, 1, 1, 1])
    loss, parts = functional_objective_loss(spk, spk, eng.state, tgt_hz, readout, w_rate=0.0, w_energy=0.0, bin_ids=bids)
    expected = 0.5 * ((10.0 - 8.0) ** 2 + (20.0 - 24.0) ** 2)
    assert abs(parts["loss_task"] - expected) < 1e-4, f"got {parts['loss_task']} expected {expected}"
    # Unrelated unbinned ticks do not contribute when bin_ids = -1
    bids2 = torch.tensor([-1, 0, 0, -1, 1, 1])
    # With -1 at t=0, seg0 has ticks 1,2 still at 10Hz -> still exact segment means
    _, parts2 = functional_objective_loss(spk, spk, eng.state, tgt_hz, readout, w_rate=0.0, w_energy=0.0, bin_ids=bids2)
    assert abs(parts2["loss_task"] - expected) < 1e-4
