"""Unit tests for microcircuit delay delivery, Dale's law, and conductance plant."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.channels import ChannelRegistry
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.delivery import compute_synaptic_delivery
from ncalive_brain.microcircuit.plant import (
    membrane_substep,
    mg_block,
    sample_background_conductances,
    step_plant_physics,
)
from ncalive_brain.microcircuit.state import MicrocircuitState, Topology
from ncalive_brain.rng import RngBundle


def _make_two_neuron_state(delay_ticks: int = 3, src_is_exc: bool = True, dtype=torch.float64, B: int = 1):
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=1)
    cfg.graph.num_cells = 2
    cfg.plant.dt_ms = 1.0
    reg = ChannelRegistry(cfg)
    pos = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    exc_flag = 1.0 if src_is_exc else 0.0
    pheno = {
        "is_exc": np.array([exc_flag, 1.0]),
        "is_gaba": np.array([1.0 - exc_flag, 0.0]),
        "c_PV": np.zeros(2), "c_SST": np.zeros(2), "c_5HT3aR": np.zeros(2), "vip_expr": np.zeros(2),
        "layer_idx": np.zeros(2, dtype=np.int64),
    }
    topo = Topology.from_arrays(
        pos,
        np.array([0]),
        np.array([1]),
        np.array([delay_ticks]),
        np.array([100.0]),
        np.array([exc_flag]),
        pheno,
        torch.device("cpu"),
        dtype,
    )
    st = MicrocircuitState(cfg, reg, topo, B=B, device=torch.device("cpu"), dtype=dtype, rng=RngBundle(7))
    # Zero out v spread so tests start from exact v_reset
    st.cell_ch[..., reg.c_idx("v")] = cfg.plant.v_reset
    st.cell_ch[..., reg.c_idx("refrac")] = 0.0
    return st


def test_delay_exactness_across_ring_wraparounds():
    d = 4
    st = _make_two_neuron_state(delay_ticks=d)
    L = st.topo.L
    assert L == d + 1

    emit_ticks = {2, 7, 23}
    for t in range(45):
        # Inject source spike directly into ring at end of previous logic to mimic emission at tick t:
        # we set ring for current tick before delivery? No: convention writes at END of tick t.
        # To simulate emission at tick t_emit, write ring[:, t_emit % L, src] AFTER delivery of tick t_emit.
        d_ampa, d_nmda, d_gaba, b_flat, e_flat = compute_synaptic_delivery(st, tick=t)
        expected = t in {te + d for te in emit_ticks}
        if expected:
            assert float(d_ampa[0, 1].item()) > 0.0
            assert float(d_nmda[0, 1].item()) > 0.0
            assert float(d_gaba[0, 1].item()) == 0.0
        else:
            assert float(d_ampa[0, 1].item()) == 0.0
            assert float(d_nmda[0, 1].item()) == 0.0
        st.spike_ring[:, t % L, :] = 0.0
        if t in emit_ticks:
            st.spike_ring[:, t % L, 0] = 1.0
        st.tick = t + 1
    assert L > d


def test_dale_law_gaba_source_never_excites_even_with_nonzero_sampa():
    st = _make_two_neuron_state(delay_ticks=2, src_is_exc=False)
    reg = st.reg
    # Put huge AMPA/NMDA on the GABA synapse; put huge GABA on a separate E synapse in a second state
    st.edge_ch[:, :, reg.e_idx("s_ampa")] = 50.0
    st.edge_ch[:, :, reg.e_idx("s_nmda")] = 50.0
    st.edge_ch[:, :, reg.e_idx("s_gaba")] = 1.0
    st.spike_ring[:, 0, 0] = 1.0
    st.tick = 2
    d_ampa, d_nmda, d_gaba, *_ = compute_synaptic_delivery(st, tick=2)
    assert float(d_ampa.sum().item()) == 0.0
    assert float(d_nmda.sum().item()) == 0.0
    assert float(d_gaba[0, 1].item()) > 0.0

    st_e = _make_two_neuron_state(delay_ticks=2, src_is_exc=True)
    st_e.edge_ch[:, :, reg.e_idx("s_gaba")] = 100.0
    st_e.spike_ring[:, 0, 0] = 1.0
    da, dn, dg, *_ = compute_synaptic_delivery(st_e, tick=2)
    assert float(dg.sum().item()) == 0.0
    assert float(da[0, 1].item()) > 0.0


def test_epsp_ipsp_driving_force_and_shunting():
    cfg = MicrocircuitConfig()
    dt = cfg.plant.dt_ms
    # Single EPSP from v_leak: positive depolarization bounded by e_ampa
    v = torch.tensor([[-65.0]], dtype=torch.float64)
    r = torch.zeros_like(v)
    z = torch.zeros_like(v)
    v1, r1, s1, sh1, _ = membrane_substep(cfg, v, torch.tensor([[0.05]], dtype=torch.float64), z, z, r)
    assert -65.0 < float(v1[0, 0].item()) < 0.0
    assert float(sh1.item()) == 0.0

    # IPSP at v = -50 mV hyperpolarizes toward E_gaba (-70 mV) and never crosses below -70 even with huge conductance
    v_neg50 = torch.tensor([[-50.0]], dtype=torch.float64)
    v_ipsp, _, _, _, _ = membrane_substep(cfg, v_neg50, z, z, torch.tensor([[20.0]], dtype=torch.float64), r)
    assert -70.0 < float(v_ipsp[0, 0].item()) < -50.0
    v_ipsp_huge, _, _, _, _ = membrane_substep(cfg, v_neg50, z, z, torch.tensor([[1e6]], dtype=torch.float64), r)
    assert float(v_ipsp_huge[0, 0].item()) >= -70.0 - 1e-6
    assert float(v_ipsp_huge[0, 0].item()) < -60.0

    # Shunting: same excitatory conductance produces smaller depolarization from -50 mV when inhibitory conductance present
    ve, *_ = membrane_substep(cfg, v_neg50, torch.tensor([[0.1]], dtype=torch.float64), z, z, r)
    ve_shunt, *_ = membrane_substep(
        cfg, v_neg50, torch.tensor([[0.1]], dtype=torch.float64), z, torch.tensor([[0.5]], dtype=torch.float64), r
    )
    assert float(ve_shunt[0, 0].item()) < float(ve[0, 0].item())


def test_mg_block_depolaization_unblocks_nmda():
    import copy
    cfg = copy.deepcopy(MicrocircuitConfig())
    cfg.plant.v_theta = 50.0  # disable spike reset to isolate pure subthreshold conductance physics
    assert float(mg_block(torch.tensor([-30.0]), 1.0).item()) > float(mg_block(torch.tensor([-65.0]), 1.0).item())
    v65 = torch.tensor([-65.0], dtype=torch.float64).view(1, 1)
    v30 = torch.tensor([-45.0], dtype=torch.float64).view(1, 1)
    r = torch.zeros_like(v65)
    gn = torch.full_like(v65, 0.5)
    z = torch.zeros_like(v65)
    v_leak_only, *_ = membrane_substep(cfg, v30, z, z, z, r)
    v_with_nmda_30, *_ = membrane_substep(cfg, v30, z, gn, z, r)
    v_leak_only65, *_ = membrane_substep(cfg, v65, z, z, z, r)
    v_with_nmda_65, *_ = membrane_substep(cfg, v65, z, gn, z, r)
    boost_45 = float((v_with_nmda_30 - v_leak_only).item())
    boost_65 = float((v_with_nmda_65 - v_leak_only65).item())
    assert boost_45 > 2.0 * max(boost_65, 1e-6)

    v_test = -50.0
    expected = 1.0 / (1.0 + (1.0 / 3.57) * math.exp(-0.062 * v_test))
    assert abs(float(mg_block(torch.tensor(v_test, dtype=torch.float64), 1.0).item()) - expected) < 1e-12


def test_refractory_period_and_reset_exact_ticks():
    cfg = MicrocircuitConfig()
    v = torch.tensor([[-65.0]], dtype=torch.float64)
    r = torch.zeros_like(v)
    z = torch.zeros_like(v)
    ga = torch.full_like(v, 20.0)
    spikes = []
    vs = []
    for _ in range(8):
        v, r, _, s_hard, _ = membrane_substep(cfg, v, ga, z, z, r)
        spikes.append(int(s_hard.item()))
        vs.append(float(v.item()))
    assert spikes[0] == 1
    assert vs[0] == cfg.plant.v_reset
    # tau_ref = 2 ms, dt = 1 ms -> ticks 1 blocked, tick 2 free
    assert spikes[1] == 0 and vs[1] == cfg.plant.v_reset
    assert spikes[2] == 1
    assert spikes == [1, 0, 1, 0, 1, 0, 1, 0]


def test_dt_convergence_subthreshold_trajectory():
    import copy
    base = MicrocircuitConfig()
    base.plant.v_theta = 50.0  # subthreshold only
    cfg_fine = copy.deepcopy(base)
    cfg_fine.plant.dt_ms = 0.25
    def run_with_dt(cfg_run, kick_times_ms, n_steps):
        dt = cfg_run.plant.dt_ms
        v = torch.tensor([[-65.0]], dtype=torch.float64)
        r = torch.zeros_like(v)
        ga = torch.zeros_like(v)
        gn = torch.zeros_like(v)
        gg = torch.zeros_like(v)
        out = []
        for k in range(n_steps):
            t_ms = k * dt
            for kt in kick_times_ms:
                if t_ms - 1e-9 <= kt < t_ms + dt - 1e-9:
                    ga = ga + 0.15
            v, r, _, _, _ = membrane_substep(cfg_run, v, ga, gn, gg, r)
            ga = ga * math.exp(-dt / cfg_run.plant.tau_ampa_ms)
            out.append(float(v.item()))
        return out

    kicks = [2.0, 2.0, 5.0, 11.0, 11.0, 14.0, 17.0]
    fine_all = run_with_dt(cfg_fine, kicks, 80)
    coarse_all = run_with_dt(base, kicks, 20)
    traj_fine = fine_all[3::4]
    max_err = max(abs(a - b) for a, b in zip(traj_fine, coarse_all))
    assert max_err < 0.05, f"max dt convergence error {max_err:.4f} mV"


def test_end_to_end_synapse_spike_to_target_conductance_exact_tick():
    st = _make_two_neuron_state(delay_ticks=3)
    reg = st.reg
    spike_tick = 5
    z2 = torch.zeros_like(st.cell_ch[..., 0])
    arrival_ticks = []
    emitted_ticks = []
    for t in range(20):
        drive = torch.zeros_like(z2)
        if t == spike_tick:
            drive[0, 0] = 10.0
        da, dn, dg, _, _ = compute_synaptic_delivery(st, tick=t)
        if float(da[0, 1].item()) > 0:
            arrival_ticks.append(t)
        step_plant_physics(st, da, dn, dg, drive, z2, z2)
        if float(st.spike_now[0, 0].item()) > 0.5:
            emitted_ticks.append(t)
        if t < spike_tick:
            assert float(st.spike_now[0, 0].item()) == 0.0
        st.tick = t + 1
    assert 5 in emitted_ticks
    assert arrival_ticks == [t + 3 for t in emitted_ticks]

    st2 = _make_two_neuron_state(delay_ticks=3)
    nonzero_ticks = []
    for t in range(12):
        da, dn, dg, _, _ = compute_synaptic_delivery(st2, tick=t)
        if float(da[0, 1].item()) > 0:
            nonzero_ticks.append(t)
        st2.spike_ring[:, t % st2.topo.L, :] = 0.0
        if t == spike_tick:
            st2.spike_ring[:, t % st2.topo.L, 0] = 1.0
    assert nonzero_ticks == [spike_tick + 3]
