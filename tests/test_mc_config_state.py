"""Unit tests for microcircuit config schema, channel registry, topology, and lazy state."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.channels import ChannelRegistry, initial_latent_taus_ms
from ncalive_brain.microcircuit.config import (
    STRICT_E_GROUPS,
    MicrocircuitConfig,
    apply_mc_overrides,
    load_mc_config,
    save_mc_config,
)
from ncalive_brain.microcircuit.state import (
    MicrocircuitState,
    Topology,
    build_generic_topology,
)
from ncalive_brain.rng import RngBundle


def test_config_roundtrip_and_unknown_key_rejection(tmp_path):
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=7)
    cfg.graph.num_cells = 64
    cfg.validate()
    d = cfg.to_dict()
    cfg2 = MicrocircuitConfig.from_dict(d)
    assert cfg == cfg2

    p = tmp_path / "mc.yaml"
    save_mc_config(cfg, p)
    cfg3 = load_mc_config(p, overrides={"graph": {"num_cells": 96}})
    assert cfg3.graph.num_cells == 96
    assert cfg3.input_diet.mode == "E-strict"

    with pytest.raises(ValueError, match="Unknown config key"):
        apply_mc_overrides(cfg, {"plant": {"nonexistent_param": 3}})
    with pytest.raises(ValueError, match="Unknown config key"):
        MicrocircuitConfig.from_dict({"totally_fake_section": {}})


@pytest.mark.parametrize("bad_overrides", [
    {"input_diet": {"mode": "E-strict", "allowed_groups": ["edge_strength", "pre_event", "post_event", "edge_latent", "mod_env", "pre_rate"]}},
    {"input_diet": {"mode": "E-strict", "allowed_groups": ["edge_strength", "pre_event", "post_event", "mod_env"]}},
    {"channels": {"mech_edge_traces": True}},
])
def test_e_strict_forbids_traces_and_rates(bad_overrides):
    base = MicrocircuitConfig.for_arm("E-strict", seed=1)
    d = base.to_dict()
    for section, kv in bad_overrides.items():
        d[section].update(kv)
    with pytest.raises(ValueError):
        MicrocircuitConfig.from_dict(d)


def test_e_diet_mode_invariants():
    c_nolat = MicrocircuitConfig.for_arm("E-noLatent", seed=0)
    assert c_nolat.input_diet.K_latent == 0
    assert "edge_latent" not in c_nolat.input_diet.allowed_groups
    assert "elig" not in c_nolat.input_diet.allowed_groups

    c_ass = MicrocircuitConfig.for_arm("E-assisted", seed=0)
    assert "pre_rate" in c_ass.input_diet.allowed_groups and "post_rate" in c_ass.input_diet.allowed_groups

    bad = c_ass.to_dict()
    bad["input_diet"]["allowed_groups"] = list(STRICT_E_GROUPS)
    with pytest.raises(ValueError, match="extras"):
        MicrocircuitConfig.from_dict(bad)

    bad2 = c_ass.to_dict()
    bad2["input_diet"]["allowed_groups"] = list(STRICT_E_GROUPS) + ["elig"]
    with pytest.raises(ValueError):
        MicrocircuitConfig.from_dict(bad2)


def test_mechanism_flags_wired_and_gated_rules():
    for flag in ("stp", "gabab", "neuromod_fields", "extracellular_k", "adaptation"):
        cfg = MicrocircuitConfig.for_arm("A", seed=0, overrides={"mechanisms": {flag: True}})
        assert getattr(cfg.mechanisms, flag) is True
    cfg_tag = MicrocircuitConfig.for_arm("A", seed=0, overrides={"mechanisms": {"synaptic_tag": True}})
    assert cfg_tag.mechanisms.synaptic_tag is True
    with pytest.raises(ValueError, match="synaptic_tag"):
        MicrocircuitConfig.for_arm("E-strict", seed=0, overrides={"mechanisms": {"synaptic_tag": True}})
    with pytest.raises(ValueError, match="DA"):
        MicrocircuitConfig.for_arm("A", seed=0, overrides={"plasticity": {"mech_mod_source": "DA"}})
    cfg_da = MicrocircuitConfig.for_arm(
        "A", seed=0, overrides={"plasticity": {"mech_mod_source": "DA"}, "mechanisms": {"neuromod_fields": True}}
    )
    assert cfg_da.plasticity.mech_mod_source == "DA"
    with pytest.raises(ValueError, match="Unknown config key"):
        apply_mc_overrides(MicrocircuitConfig(), {"mechanisms": {"fake_mechanism": True}})


def test_reference_profile_enables_only_admitted_mechanisms(tmp_path):
    from ncalive_brain.microcircuit.provenance import MechanismAdmissionLedger

    led = MechanismAdmissionLedger()
    led.propose(
        "adaptation", question="q", expected_gain={"metric": "m"},
        kill_criterion="seizure", paired_ablation="paired",
    )
    led.record_result("adaptation", passed=True, measured_summary={"gain": 0.2}, evidence_ref="test_run")
    led.propose(
        "stp", question="q2", expected_gain={"metric": "m2"},
        kill_criterion="seizure", paired_ablation="paired2",
    )
    led.record_result("stp", passed=False, measured_summary={"gain": -0.1}, evidence_ref="test_fail")
    p = tmp_path / "adm.json"
    led.save(p)
    prof = MicrocircuitConfig.reference_profile(seed=3, ledger_path=p, overrides={"graph": {"num_cells": 80}})
    assert prof.mechanisms.adaptation is True
    assert prof.mechanisms.stp is False
    assert prof.mechanisms.gabab is False
    assert prof.graph.num_cells == 80
    # Even if overrides ask for unadmitted stp=True, ledger admission governs default flags
    prof2 = MicrocircuitConfig.reference_profile(seed=3, ledger_path=p, overrides={"mechanisms": {"stp": True, "gabab": True}})
    assert prof2.mechanisms.stp is False and prof2.mechanisms.gabab is False


def test_channel_registry_strict_e_has_no_elig_or_trace_channels():
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=3, overrides={"input_diet": {"K_latent": 6}})
    reg = ChannelRegistry(cfg)
    assert "elig" not in reg.edge_names
    assert "pre_trace" not in reg.edge_names
    assert "post_trace" not in reg.edge_names
    assert set(reg.edge_names) == {"s_ampa", "s_nmda", "s_gaba", *(f"e_lat_{k}" for k in range(6))}
    for forbidden in ("pre_rate", "post_rate", "post_v", "pre_trace", "elig"):
        assert forbidden not in reg.edge_input_features
    assert reg.n_edge_in == 3 + 1 + 1 + 6 + 1

    reg_nl = ChannelRegistry(MicrocircuitConfig.for_arm("E-noLatent", seed=3))
    assert reg_nl.n_edge == 3
    assert reg_nl.n_edge_in == 3 + 1 + 1 + 1


def test_latent_tau_priors():
    c_ls = MicrocircuitConfig.for_arm("E-strict", overrides={"input_diet": {"K_latent": 8, "latent_tau_prior": "log_spaced"}})
    t = initial_latent_taus_ms(c_ls)
    assert np.all(np.diff(t) > 0)
    assert np.isclose(t[0], 5.0) and np.isclose(t[-1], 2000.0)

    c_un = MicrocircuitConfig.for_arm("E-strict", overrides={"input_diet": {"latent_tau_prior": "uniform_tau", "uniform_tau_ms": 42.0}})
    assert np.allclose(initial_latent_taus_ms(c_un), 42.0)

    c_r1 = MicrocircuitConfig.for_arm("E-strict", seed=5, overrides={"input_diet": {"latent_tau_prior": "random_loguniform"}})
    c_r2 = MicrocircuitConfig.for_arm("E-strict", seed=6, overrides={"input_diet": {"latent_tau_prior": "random_loguniform"}})
    a, b = initial_latent_taus_ms(c_r1), initial_latent_taus_ms(c_r2)
    assert np.allclose(a, initial_latent_taus_ms(c_r1))
    assert not np.allclose(a, b)
    assert np.all(a >= 5.0) and np.all(a <= 2000.0)


def test_topology_csr_exactness_and_no_knn_truncation():
    cfg = MicrocircuitConfig.for_arm("A", seed=11)
    cfg.graph.num_cells = 300
    cfg.graph.mean_in_degree = 35
    cfg.graph.extent_um = [1200.0, 1200.0, 800.0]
    cfg.graph.sigma_um = 1000.0  # broad relative to box: mean distance close to uniform random pairs
    cfg.graph.r_max_um = 0.0
    rng = RngBundle(11)
    topo = build_generic_topology(cfg, rng.np, torch.device("cpu"), torch.float32)

    src = topo.edge_src.numpy()
    dst = topo.edge_dst.numpy()
    dly = topo.edge_delay.numpy()
    n = cfg.graph.num_cells
    assert np.all(src != dst)
    pairs = set(zip(src.tolist(), dst.tolist()))
    assert len(pairs) == topo.E
    assert np.all(dly >= cfg.graph.min_delay_ticks)
    assert topo.L == int(dly.max()) + 1

    gp = topo.group_ptr.numpy()
    for d in range(topo.L):
        for s in range(n):
            a, b = int(gp[d, s]), int(gp[d, s + 1])
            if b > a:
                assert np.all(src[a:b] == s)
                assert np.all(dly[a:b] == d)
    # Brute force slice equality for random (d, s) pairs
    rng_np = np.random.default_rng(0)
    for _ in range(200):
        d = int(rng_np.integers(0, topo.L))
        s = int(rng_np.integers(0, n))
        a, b = int(gp[d, s]), int(gp[d, s + 1])
        expected = np.where((dly == d) & (src == s))[0]
        assert np.array_equal(np.arange(a, b), expected)

    # Padded tables match CSR slices exactly
    gpad = topo.group_pad.numpy()
    for di, d in enumerate(topo.nonempty_delays):
        for s in range(n):
            a, b = int(gp[d, s]), int(gp[d, s + 1])
            row = gpad[di, s]
            valid = row[row >= 0]
            assert len(valid) == b - a
            assert np.array_equal(np.sort(valid), np.arange(a, b))

    dpad = topo.dst_pad.numpy()
    for i in range(n):
        a, b = int(topo.dst_offsets[i].item()), int(topo.dst_offsets[i + 1].item())
        valid = dpad[i][dpad[i] >= 0]
        assert np.array_equal(np.sort(valid), np.sort(topo.dst_order.numpy()[a:b]))

    doff = topo.dst_offsets.numpy()
    dord = topo.dst_order.numpy()
    for i in [0, 1, 50, n - 1]:
        a, b = int(doff[i]), int(doff[i + 1])
        assert b - a == int(np.sum(dst == i))
        assert np.all(dst[dord[a:b]] == i)

    pos = topo.positions.numpy()
    dconn = np.linalg.norm(pos[src] - pos[dst], axis=1)
    # Uniform random ordered pairs mean 3D Euclidean distance in this box is ~680 um; Gaussian sigma=1000 keeps it broad
    idx1 = rng_np.integers(0, n, size=20000)
    idx2 = rng_np.integers(0, n, size=20000)
    duni = np.linalg.norm(pos[idx1] - pos[idx2], axis=1)
    assert abs(float(dconn.mean()) - float(duni.mean())) < 0.12 * float(duni.mean())

    pheno = topo.phenotype_cell
    assert np.allclose(pheno["is_exc"] + pheno["is_gaba"], 1.0)
    in_mask = pheno["is_gaba"] > 0.5
    sums_in = pheno["c_PV"] + pheno["c_SST"] + pheno["c_5HT3aR"]
    assert np.allclose(sums_in[in_mask], 1.0)
    assert np.allclose(sums_in[~in_mask], 0.0)
    assert np.all((pheno["vip_expr"] < 0.5) | (pheno["c_5HT3aR"] > 0.5))


def test_gaussian_sigma_narrows_distance_profile():
    base = MicrocircuitConfig.for_arm("A", seed=12)
    base.graph.num_cells = 400
    base.graph.extent_um = [2000.0, 2000.0, 2000.0]
    base.graph.mean_in_degree = 30
    base.graph.sigma_um = 80.0
    base.graph.r_max_um = 240.0
    t1 = build_generic_topology(base, RngBundle(12).np, torch.device("cpu"), torch.float32)
    d1 = torch.norm(t1.positions[t1.edge_src] - t1.positions[t1.edge_dst], dim=1).mean().item()

    b2 = base.to_dict()
    b2["graph"]["sigma_um"] = 600.0
    b2["graph"]["r_max_um"] = 1800.0
    cfg2 = MicrocircuitConfig.from_dict(b2)
    t2 = build_generic_topology(cfg2, RngBundle(12).np, torch.device("cpu"), torch.float32)
    d2 = torch.norm(t2.positions[t2.edge_src] - t2.positions[t2.edge_dst], dim=1).mean().item()
    assert d1 < 0.6 * d2


def _manual_tiny_state(dtype=torch.float64):
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=2, overrides={"input_diet": {"K_latent": 3}})
    cfg.plant.dt_ms = 1.0
    reg = ChannelRegistry(cfg)
    # 4 neurons, 5 edges with hand-chosen (src, dst, delay)
    edges = [(0, 2, 3), (0, 3, 1), (1, 2, 5), (2, 0, 2), (3, 1, 4)]
    src = np.array([e[0] for e in edges])
    dst = np.array([e[1] for e in edges])
    dly = np.array([e[2] for e in edges])
    pos = np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [0, 0, 100]], dtype=np.float64)
    src_exc = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
    pheno = {
        "is_exc": np.array([1.0, 1.0, 1.0, 0.0]),
        "is_gaba": np.array([0.0, 0.0, 0.0, 1.0]),
        "c_PV": np.zeros(4), "c_SST": np.zeros(4), "c_5HT3aR": np.zeros(4), "vip_expr": np.zeros(4),
        "layer_idx": np.zeros(4, dtype=np.int64),
    }
    topo = Topology.from_arrays(pos, src, dst, dly, np.full(5, 50.0), src_exc, pheno, torch.device("cpu"), dtype)
    # Note: from_arrays sorts canonically by (delay, src); pheno is excitation for 3rd edge? edge (1->2) had src_exc=0 in input
    # rebuild src_exc from phenotype of sorted src to be self-consistent:
    exc_sorted = pheno["is_exc"][topo.edge_src.numpy()]
    topo.edge_src_is_exc = torch.tensor(exc_sorted, dtype=dtype)
    topo.phenotype_cell = pheno
    st = MicrocircuitState(cfg, reg, topo, B=2, device=torch.device("cpu"), dtype=dtype, rng=RngBundle(5))
    return st


def test_lazy_materialization_and_untouched_rows_bitwise_preserved():
    st = _manual_tiny_state(torch.float64)
    lat0 = st.reg.latent_indices[0]
    s_ampa = st.reg.e_idx("s_ampa")

    # Advance to tick 20 with sparse touches on different edges in batch 0 vs batch 1
    eids1 = torch.tensor([0, 3], dtype=torch.long)
    tb1 = torch.tensor([[True, False], [False, True]])
    delta1 = torch.zeros((2, 2, st.reg.n_edge), dtype=torch.float64)
    delta1[..., lat0] = torch.tensor([[1.0, 5.0], [7.0, 2.0]])
    st.apply_lazy_impulses(eids1, delta1, tb1, t=0)
    assert st.edge_last_t[0, 0].item() == 0 and st.edge_last_t[1, 0].item() == 0
    assert st.edge_last_t[0, 3].item() == 0 and st.edge_last_t[1, 3].item() == 0

    # Second touch only on (batch 0, edge 3) at t=10
    eids2 = torch.tensor([3], dtype=torch.long)
    tb2 = torch.tensor([[True], [False]])
    delta2 = torch.zeros((2, 1, st.reg.n_edge), dtype=torch.float64)
    delta2[0, 0, lat0] = 0.5
    before_edge0_b1 = st.edge_ch[1, 3, :].clone()
    st.apply_lazy_impulses(eids2, delta2, tb2, t=10)
    assert torch.equal(st.edge_ch[1, 3, :], before_edge0_b1)
    assert st.edge_last_t[1, 3].item() == 0

    # Check materialization formula against analytic exponential decay.
    # Edge 3 was touched only in batch 1 at t=0 (value 2.0); in batch 0 edge 3 was untouched at t=0 and
    # touched at t=10 with impulse 0.5 (so its stored value at t=10 is 0.0 + 0.5).
    tau0 = float(st.tau_base_ms[0].item())
    vals = st.materialize_rows(torch.tensor([3, 0], dtype=torch.long), t=20)
    expected_b0_e3 = 0.5 * np.exp(-10.0 / tau0)
    expected_b1_e3 = 2.0 * np.exp(-20.0 / tau0)
    assert abs(float(vals[0, 0, lat0].item()) - expected_b0_e3) < 1e-13
    assert abs(float(vals[1, 0, lat0].item()) - expected_b1_e3) < 1e-13
    # Edge 0 was touched only in batch 0 at t=0 with impulse 1.0 -> value at t=20 is exp(-20/tau0)
    expected_b0_e0 = 1.0 * np.exp(-20.0 / tau0)
    assert abs(float(vals[0, 1, lat0].item()) - expected_b0_e0) < 1e-13
    # Non-decaying s_ampa never decays
    assert torch.allclose(vals[..., s_ampa], st.edge_ch[:, [3, 0], s_ampa])


def test_lazy_state_checkpoint_dict_roundtrip_bitwise():
    st = _manual_tiny_state(torch.float64)
    eids = torch.tensor([1, 4], dtype=torch.long)
    tb = torch.tensor([[True, True], [False, True]])
    delta = torch.zeros((2, 2, st.reg.n_edge), dtype=torch.float64)
    delta[..., st.reg.latent_indices] = 0.37
    st.apply_lazy_impulses(eids, delta, tb, t=0)
    st.tick = 1
    st.spike_ring[:, 0, 0] = 1.0
    sd = st.state_dict()

    cfg = st.cfg
    st2 = MicrocircuitState(cfg, st.reg, st.topo, B=st.B, device=st.device, dtype=st.dtype, rng=RngBundle(99))
    st2.load_state_dict(sd)
    assert st2.tick == 1
    assert torch.equal(st2.cell_ch, st.cell_ch)
    assert torch.equal(st2.edge_ch, st.edge_ch)
    assert torch.equal(st2.edge_last_t, st.edge_last_t)
    assert torch.equal(st2.spike_ring, st.spike_ring)
