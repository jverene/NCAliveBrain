"""G0c tests: lazy vs dense equivalence, O(active) counters, noninterference, locality, interventions, bitwise resume."""

from __future__ import annotations

import inspect
import re

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.config import STRICT_E_GROUPS, MicrocircuitConfig, apply_mc_overrides
from ncalive_brain.microcircuit.delivery import compute_arriving_edges, compute_arriving_pairs
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.interventions import (
    scale_latent_decay,
    scramble_channel,
    set_modulator_gain,
    zero_modulator,
)
from ncalive_brain.microcircuit.plasticity import (
    LearnedRule,
    MechanisticRule,
    apply_plasticity_at_tick,
    compute_touch_pairs,
)
from ncalive_brain.microcircuit.state import MicrocircuitState, expand_index_ranges


def _force_events(st: MicrocircuitState, tick: int, pre_spk: torch.Tensor, post_spk: torch.Tensor, m_env: torch.Tensor):
    st.spike_now = post_spk.clone()
    st.m_env = m_env.clone()
    L = st.spike_ring.shape[1]
    st.spike_ring[:, tick % L, :] = pre_spk


@pytest.mark.parametrize(
    "arm_name,dtype,tol,T",
    [
        ("A", torch.float64, 1e-12, 1500),
        ("E-strict", torch.float64, 1e-12, 1500),
        ("B", torch.float64, 1e-12, 1500),
        ("C", torch.float64, 1e-12, 1500),
        ("E-strict", torch.float32, 1e-5, 1000),
    ],
)
def test_lazy_vs_dense_equivalence_forced_streams(arm_name, dtype, tol, T):
    ov = {
        "graph": {"num_cells": 70, "mean_in_degree": 12},
        "plasticity": {"plasticity_interval_ticks": 7, "mech_lr": 0.02},
        "input_diet": {"K_latent": 4, "tau_min_ms": 5.0, "tau_max_ms": 300.0},
        "params": {"edge_init_out_std": 0.02},
    }
    cfg = MicrocircuitConfig.for_arm(arm_name, seed=13, overrides=ov)
    eng_lazy = MicrocircuitEngine(cfg, B=3, device="cpu", dtype=dtype)
    eng_dense = eng_lazy.clone()
    eng_dense.dense_reference = True

    g = torch.Generator(device="cpu").manual_seed(999)
    touched_counts_lazy = []
    touched_counts_dense = []
    max_err = 0.0

    touch_m_local = cfg.plasticity.mech_mod_source == "m_local"
    touch_m_env = "mod_env" in eng_lazy.reg.allowed_groups

    for t in range(T):
        pre_spk = (torch.rand((3, eng_lazy.N), generator=g) < 0.06).to(dtype)
        post_spk = (torch.rand((3, eng_lazy.N), generator=g) < 0.05).to(dtype)
        m_env = (torch.rand((3,), generator=g) < 0.04).to(dtype) * (
            torch.randn((3,), generator=g, dtype=torch.float32).to(dtype)
        )
        _force_events(eng_lazy.state, t, pre_spk, post_spk, m_env)
        _force_events(eng_dense.state, t, pre_spk, post_spk, m_env)

        for eng, counts in ((eng_lazy, touched_counts_lazy), (eng_dense, touched_counts_dense)):
            c0 = eng.state.counters["edge_plasticity_rows_updated"]
            apply_plasticity_at_tick(
                eng.state,
                eng.rule,
                tick=t,
                modulator_gain=1.0,
                touch_m_local=touch_m_local,
                touch_m_env=touch_m_env,
                plasticity_enabled=True,
                dense_reference=eng.dense_reference,
            )
            counts.append(eng.state.counters["edge_plasticity_rows_updated"] - c0)

        eng_lazy.state.tick = t + 1
        eng_dense.state.tick = t + 1

        if (t + 1) % 50 == 0 or t == T - 1:
            mat_l = eng_lazy.materialized_edge_ch(t=t)
            mat_d = eng_dense.state.edge_ch
            err = float((mat_l - mat_d).abs().max().item())
            max_err = max(max_err, err)
            assert err < tol, f"tick {t} lazy/dense max diff {err} >= {tol}"

    assert touched_counts_lazy == touched_counts_dense
    assert eng_lazy.state.counters["dense_all_edge_passes"] == 0
    assert eng_lazy.state.counters["explicit_bulk_materializations"] == 0
    assert eng_dense.state.counters["dense_all_edge_passes"] == T


def test_sparse_event_driven_non_OE_counters():
    cfg = MicrocircuitConfig.for_arm(
        "E-strict",
        seed=21,
        overrides={
            "graph": {"num_cells": 2000, "mean_in_degree": 30},
            "input_diet": {"K_latent": 6},
            "plasticity": {"plasticity_interval_ticks": 5},
            "params": {"edge_init_out_std": 0.2},
        },
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
    st = eng.state
    E = st.E
    assert E > 40000
    r = 0.004  # 4 Hz sparse firing
    g = torch.Generator(device="cpu").manual_seed(77)
    T = 2000

    c_mat_start = st.counters["edge_rows_materialized"]
    c_head_start = st.counters["edge_head_rows_evaluated"]
    c_mat_phase1 = 0
    per_tick_touched = []

    for t in range(T):
        pre_spk = (torch.rand((1, st.N), generator=g) < r).float()
        post_spk = (torch.rand((1, st.N), generator=g) < r).float()
        m_env = torch.tensor([1.0]) if (t >= 1000 and (t - 1000) % 500 < 20) else torch.tensor([0.0])
        _force_events(st, t, pre_spk, post_spk, m_env)
        c0 = st.counters["edge_rows_materialized"]
        apply_plasticity_at_tick(
            st, eng.rule, tick=t, modulator_gain=1.0, touch_m_local=False, touch_m_env=True,
            plasticity_enabled=True, dense_reference=False,
        )
        per_tick_touched.append(st.counters["edge_rows_materialized"] - c0)
        if t == 999:
            c_mat_phase1 = st.counters["edge_rows_materialized"] - c_mat_start
        st.tick = t + 1

    total_mat = st.counters["edge_rows_materialized"] - c_mat_start
    total_head = st.counters["edge_head_rows_evaluated"] - c_head_start

    assert c_mat_phase1 / (E * 1000) < 0.03  # spontaneous phase ~2*r = 0.8% of E*T
    assert total_mat / (E * T) < 0.05  # with reward pulses still < 5% of dense E*T
    assert total_head / (E * T) < 0.05
    assert st.counters["dense_all_edge_passes"] == 0
    assert st.counters["explicit_bulk_materializations"] == 0
    assert float(np.mean(per_tick_touched)) < 0.05 * E
    assert sum(1 for x in per_tick_touched if x < 0.05 * E) > 0.7 * len(per_tick_touched)
    # Full-E materializations occur only on the 2 phasic M_env rising edges (ticks 1000 and 1500),
    # never on plateau ticks and never on silent ticks.
    full_ticks = [t for t in range(T) if per_tick_touched[t] >= int(0.95 * E)]
    assert full_ticks == [1000, 1500]
    assert st.counters["dense_all_edge_passes"] == 0


def test_mechanistic_additive_mode_preserves_nmda_ratio_and_zero_mean_M_cancels():
    ov = {
        "graph": {"num_cells": 40, "mean_in_degree": 8},
        "plasticity": {"mech_mult_soft": False, "mech_lr": 0.1},
        "params": {},
    }
    cfg = MicrocircuitConfig.for_arm("A", seed=7, overrides=ov)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float64)
    st = eng.state
    eids = torch.arange(st.E)
    # Set all elig channel values equal via direct state write on materialized trace channels
    elig_idx = eng.reg.mech_trace_indices["elig"]
    st.edge_ch[:, :, elig_idx] = 2.0

    # Excitatory synapses: check d_nmda / d_ampa ratio equals nmda_ratio_init
    mat = st.materialize_rows(eids)[0]
    b_idx = torch.zeros(st.E, dtype=torch.long)
    exc_mask = st.topo.edge_src_is_exc.bool()
    pre_ev = torch.zeros(st.E)
    post_ev = torch.zeros(st.E)
    st.m_env = torch.tensor([1.0])
    d_pos = eng.rule.compute_delta_pairs(st, b_idx, eids, mat, pre_ev, post_ev, 1, 1.0)
    da = d_pos[:, eng.reg.e_idx("s_ampa")]
    dn = d_pos[:, eng.reg.e_idx("s_nmda")]
    assert torch.all(da[exc_mask] > 0)
    assert torch.allclose(dn[exc_mask], float(cfg.plant.nmda_ratio_init) * da[exc_mask], rtol=1e-6, atol=1e-7)
    assert torch.all(da[~exc_mask] == 0)

    # Zero-mean M_env symmetry: +M and -M impulses sum to zero delta on s_ampa (pre-clamp linear regime)
    st.m_env = torch.tensor([-1.0])
    d_neg = eng.rule.compute_delta_pairs(st, b_idx, eids, mat, pre_ev, post_ev, 1, 1.0)
    assert torch.allclose(da + d_neg[:, eng.reg.e_idx("s_ampa")], torch.zeros_like(da), atol=1e-12)


def test_modulator_phasic_onset_consolidation_once_per_pulse():
    cfg_e = MicrocircuitConfig.for_arm(
        "E-strict", seed=12, overrides={"graph": {"num_cells": 60, "mean_in_degree": 10}}
    )
    eng_e = MicrocircuitEngine(cfg_e, B=1, device="cpu")
    st = eng_e.state
    # Pulse onset at non-multiple-of-interval tick (e.g. 13 with interval 5) still consolidates immediately
    st.m_env = torch.tensor([1.0])
    b_rise, e_rise, *_ = compute_touch_pairs(st, tick=13, plasticity_enabled=True, touch_m_env=True, arrival_pairs=None)
    assert b_rise.numel() == st.E and e_rise.numel() == st.E
    assert st.counters["modulator_onset_consolidations"] == 1

    # Recording m_env_prev makes plateau tick 18 NOT trigger another all-E touch (no pre/post -> 0 touches)
    apply_plasticity_at_tick(st, eng_e.rule, 13, plasticity_enabled=True, touch_m_env=True, arrival_pairs=None)
    st.tick = 14
    st.m_env = torch.tensor([1.0])
    b_plat, _, *_ = compute_touch_pairs(st, tick=14, plasticity_enabled=True, touch_m_env=True, arrival_pairs=None)
    assert b_plat.numel() == 0

    # Same-tick repeated apply_plasticity_at_tick does not double-update m_env_prev or break resume
    st.tick = 13
    st.m_env_prev = torch.zeros_like(st.m_env)
    st._m_env_prev_last_tick = 12
    apply_plasticity_at_tick(st, eng_e.rule, 13, plasticity_enabled=True, touch_m_env=True, arrival_pairs=None)
    assert float(st.m_env_prev[0].item()) == 1.0
    assert st._m_env_prev_last_tick == 13


def test_source_audit_no_dense_edge_pass_in_hot_path():
    import ast
    import textwrap

    funcs = [
        MicrocircuitEngine.step_one,
        compute_touch_pairs,
        compute_arriving_pairs,
        apply_plasticity_at_tick,
        MicrocircuitState.commit_compacted_pairs,
        MechanisticRule.compute_delta_pairs,
        LearnedRule.compute_delta_pairs,
    ]
    for fn in funcs:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                assert not name.endswith("repeat_interleave"), f"{fn.__name__} calls {name}"
                assert not name.endswith(".item"), f"{fn.__name__} calls .item() (sync hazard)"
                if name == "torch.arange":
                    arg_src = ast.unparse(node.args[0]) if node.args else ""
                    assert arg_src not in ("E", "state.E", "self.E", "n_edge", "num_edges")


def test_lazy_vs_dense_large_random_impulse_scale_float64():
    ov = {
        "graph": {"num_cells": 70, "mean_in_degree": 12},
        "plasticity": {"plasticity_interval_ticks": 7},
        "input_diet": {"K_latent": 4, "tau_min_ms": 5.0, "tau_max_ms": 300.0},
        "params": {"edge_init_out_std": 0.25},
    }
    cfg = MicrocircuitConfig.for_arm("B", seed=13, overrides=ov)
    el = MicrocircuitEngine(cfg, B=3, device="cpu", dtype=torch.float64)
    ed = el.clone()
    ed.dense_reference = True
    g = torch.Generator().manual_seed(999)
    mx = 0.0
    for t in range(1500):
        pre = (torch.rand((3, el.N), generator=g) < 0.06).to(torch.float64)
        post = (torch.rand((3, el.N), generator=g) < 0.05).to(torch.float64)
        m = (torch.rand((3,), generator=g) < 0.04).to(torch.float64) * torch.randn((3,), generator=g, dtype=torch.float64)
        for e in (el, ed):
            e.state.spike_now = post.clone()
            e.state.m_env = m.clone()
            e.state.spike_ring[:, t % e.state.spike_ring.shape[1], :] = pre
            apply_plasticity_at_tick(e.state, e.rule, t, 1.0, False, True, True, e.dense_reference)
            e.state.tick = t + 1
        if (t + 1) % 50 == 0 or t == 1499:
            mx = max(mx, float((el.materialized_edge_ch(t=t) - ed.state.edge_ch).abs().max().item()))
    assert mx < 1e-10, f"large-signal float64 lazy/dense drift {mx}"


def test_rule_init_reproducible_and_does_not_touch_global_torch_rng():
    cfg = MicrocircuitConfig.for_arm(
        "E-strict", seed=17, overrides={"graph": {"num_cells": 40}, "params": {"edge_init_out_std": 0.2}}
    )
    s0 = torch.get_rng_state().clone()
    e1 = MicrocircuitEngine(cfg, B=1, device="cpu")
    s1 = torch.get_rng_state().clone()
    e2 = MicrocircuitEngine(cfg, B=1, device="cpu")
    assert torch.equal(s0, s1), "engine construction consumed global torch RNG"
    sd1 = e1.rule.state_dict()["model"]
    sd2 = e2.rule.state_dict()["model"]
    for k in sd1:
        if isinstance(sd1[k], torch.Tensor):
            assert torch.equal(sd1[k], sd2[k]), f"mismatch in initial weight {k}"


def test_input_group_noninterference_and_positive_control():
    cfg = MicrocircuitConfig.for_arm(
        "E-assisted",
        seed=5,
        overrides={
            "graph": {"num_cells": 200, "mean_in_degree": 20},
            "input_diet": {"K_latent": 4},
            "params": {"edge_init_out_std": 0.3},
        },
    )
    cfg.input_diet.allowed_groups = list(STRICT_E_GROUPS) + ["pre_rate"]
    cfg.validate()
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    st = eng.state

    src_all = st.topo.edge_src
    dst_all = st.topo.edge_dst
    chosen = []
    for e in range(st.E):
        s, d = int(src_all[e]), int(dst_all[e])
        srcs = {int(src_all[c]) for c in chosen}
        dsts = {int(dst_all[c]) for c in chosen}
        if s not in dsts and d not in srcs and s != d:
            chosen.append(e)
        if len(chosen) >= 60:
            break
    assert len(chosen) == 60
    eids = torch.tensor(chosen, dtype=torch.long)
    s_set = sorted({int(src_all[e]) for e in eids})
    d_set = sorted({int(dst_all[e]) for e in eids})
    assert set(s_set).isdisjoint(set(d_set))

    b_idx = torch.zeros(len(eids), dtype=torch.long)
    mat = st.materialize_rows(eids)[0]
    pre_ev = torch.zeros(len(eids))
    pre_ev[::3] = 1.0
    post_ev = torch.zeros(len(eids))
    post_ev[1::4] = 1.0
    st.m_env = torch.tensor([0.7])

    d1 = eng.rule.compute_delta_pairs(st, b_idx, eids, mat, pre_ev, post_ev, 10, 1.0)
    assert float(d1.abs().max().item()) > 0.0

    rf_idx = eng.reg.c_idx("rate_fast")
    st.cell_ch[:, d_set, rf_idx] += 500.0
    for cname in ("v", "m_local", "ca", "cell_h_0"):
        st.cell_ch[:, :, eng.reg.c_idx(cname)] = torch.randn_like(st.cell_ch[:, :, eng.reg.c_idx(cname)]) * 100.0
    mat_same = st.materialize_rows(eids)[0]
    d2 = eng.rule.compute_delta_pairs(st, b_idx, eids, mat_same, pre_ev, post_ev, 10, 1.0)
    assert torch.equal(d1, d2)

    st.cell_ch[:, s_set, rf_idx] += 10.0
    d3 = eng.rule.compute_delta_pairs(st, b_idx, eids, st.materialize_rows(eids)[0], pre_ev, post_ev, 10, 1.0)
    assert not torch.equal(d1, d3)


def test_touch_schedule_side_channel_shielding():
    base = MicrocircuitConfig.for_arm(
        "B",
        seed=8,
        overrides={
            "graph": {"num_cells": 120, "mean_in_degree": 15},
            "input_diet": {"K_latent": 3},
            "params": {"edge_init_out_std": 0.2},
        },
    )
    # Without mod_env group: M_env cannot alter touches or head inputs -> bitwise identical edge_ch
    cfg_no_env = apply_mc_overrides(
        base, {"input_diet": {"allowed_groups": ["edge_strength", "pre_event", "post_event", "edge_latent", "pre_trace"]}}
    )
    e1 = MicrocircuitEngine(cfg_no_env, B=1, device="cpu")
    e2 = MicrocircuitEngine(cfg_no_env, B=1, device="cpu")
    e2.rule.load_state_dict(e1.rule.state_dict())

    for t in range(300):
        m = torch.tensor([2.0 if (t // 17) % 3 == 0 else 0.0])
        e1.state.m_env = m.clone()
        e2.state.m_env = torch.zeros_like(m)
        e1.step_one()
        e2.step_one()

    assert torch.equal(e1.state.edge_ch, e2.state.edge_ch)
    assert torch.equal(e1.state.cell_ch, e2.state.cell_ch)

    # With mod_env group allowed: identical initial weights diverge under different M_env
    cfg_yes = base
    y1 = MicrocircuitEngine(cfg_yes, B=1, device="cpu")
    y2 = MicrocircuitEngine(cfg_yes, B=1, device="cpu")
    y2.rule.load_state_dict(y1.rule.state_dict())
    for t in range(200):
        m = torch.tensor([2.0 if (t // 17) % 3 == 0 else 0.0])
        y1.state.m_env = m.clone()
        y2.state.m_env = torch.zeros_like(m)
        y1.step_one()
        y2.step_one()
    assert not torch.equal(y1.state.edge_ch, y2.state.edge_ch)


def test_strict_locality_of_edge_impulses():
    cfg = MicrocircuitConfig.for_arm(
        "E-strict", seed=4, overrides={"graph": {"num_cells": 150}, "params": {"edge_init_out_std": 0.3}}
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    st = eng.state
    g = torch.Generator().manual_seed(5)
    eids = torch.randperm(st.E, generator=g)[:120]
    b_idx = torch.zeros(120, dtype=torch.long)
    mat = st.materialize_rows(eids)[0]
    pre_ev = (torch.rand(120, generator=g) < 0.3).float()
    post_ev = (torch.rand(120, generator=g) < 0.3).float()
    st.m_env = torch.tensor([0.4])

    d1 = eng.rule.compute_delta_pairs(st, b_idx, eids, mat, pre_ev, post_ev, 0, 1.0)
    st.cell_ch = st.cell_ch + torch.randn_like(st.cell_ch) * 1000.0
    st.edge_ch[:, [e for e in range(st.E) if e not in set(eids.tolist())][:500], :] += 50.0
    d2 = eng.rule.compute_delta_pairs(st, b_idx, eids, st.materialize_rows(eids)[0], pre_ev, post_ev, 0, 1.0)
    assert torch.equal(d1, d2)


def test_scale_latent_decay_nonretroactive_and_noninterfering_on_other_channels():
    cfg = MicrocircuitConfig.for_arm(
        "E-strict",
        seed=3,
        overrides={"graph": {"num_cells": 80, "mean_in_degree": 12}, "input_diet": {"K_latent": 4, "tau_min_ms": 10.0, "tau_max_ms": 200.0}},
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    for _ in range(40):
        eng.step_one()

    # Make sure channel values are nonzero on some edges
    st = eng.state
    eids_seed = torch.arange(min(50, st.E))
    st.apply_lazy_impulses(
        eids_seed,
        torch.ones((1, len(eids_seed), st.reg.n_edge)) * 0.5,
        torch.ones((1, len(eids_seed)), dtype=torch.bool),
        t=st.tick,
    )

    ctrl = eng.clone()  # unperturbed clone continuing with no intervention
    t_interv = st.tick
    vals_before_interv = eng.materialized_edge_ch(t_interv)

    info = scale_latent_decay(eng, channel=0, factor=0.5)
    assert info["tau_new_ms"] == pytest.approx(0.5 * info["tau_old_ms"])
    vals_at_interv_after = eng.materialized_edge_ch(t_interv)
    assert torch.allclose(vals_before_interv, vals_at_interv_after, atol=1e-12, rtol=0)

    # Advance both with plasticity disabled and zero spikes so pure decay only -> exact analytic post-tau check
    eng.plasticity_enabled = False
    ctrl.plasticity_enabled = False
    # Clear ring so no pre events fire even if plasticity re-enabled
    eng.state.spike_ring.zero_()
    ctrl.state.spike_ring.zero_()
    for _ in range(30):
        eng.step_one()
        ctrl.step_one()

    elapsed = 30.0 * eng.cfg.plant.dt_ms
    last_t = eng.state.edge_last_t[:, eids_seed]
    untouched_since_interv = (last_t == t_interv).all(dim=0)
    assert bool(untouched_since_interv.any().item())
    sel = eids_seed[untouched_since_interv]

    v_ch0_after = eng.materialized_edge_ch(eng.tick)[0, sel, eng.reg.latent_indices[0]]
    v_ch0_at_t = vals_before_interv[0, sel, eng.reg.latent_indices[0]]
    tau_new = info["tau_new_ms"]
    expected_ratio = np.exp(-elapsed / tau_new)
    actual_ratio = v_ch0_after / torch.where(v_ch0_at_t.abs() > 1e-12, v_ch0_at_t, torch.ones_like(v_ch0_at_t))
    # Verify on entries with non-negligible magnitude
    nz = v_ch0_at_t.abs() > 1e-6
    assert bool(nz.any().item())
    assert torch.allclose(v_ch0_after[nz] / v_ch0_at_t[nz], torch.full_like(v_ch0_after[nz], float(expected_ratio)), rtol=1e-4, atol=1e-6)
    _ = actual_ratio

    # Channel 1 must have decayed by original tau (identical to control clone)
    ch1 = eng.reg.latent_indices[1]
    assert torch.allclose(eng.materialized_edge_ch(eng.tick)[0, sel, ch1], ctrl.materialized_edge_ch(ctrl.tick)[0, sel, ch1], atol=1e-5, rtol=1e-5)
    assert eng.state.counters["edge_rows_materialized"] - ctrl.state.counters["edge_rows_materialized"] >= 0


def test_scramble_channel_preserves_marginals_and_leaves_other_channels_exact_and_clone_isolation():
    cfg = MicrocircuitConfig.for_arm("A", seed=9, overrides={"graph": {"num_cells": 90, "mean_in_degree": 12}})
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.step(60)
    assert eng.tick == 60

    canon_edge = eng.state.edge_ch.clone()
    canon_cell = eng.state.cell_ch.clone()
    canon_rng = eng.rng_bg.torch.get_state().clone()
    canon_seq = eng.events.seq_counter

    cl = eng.clone()
    cl.step(10)  # advance clone to tick 70 so edge_last_t < 70 on many rows

    # Snapshot values at tick 70 before scrambling elig
    before_vals = cl.materialized_edge_ch(cl.tick)
    other_cols = [i for i in range(cl.reg.n_edge) if i != cl.reg.e_idx("elig")]
    before_other = cl.materialized_edge_ch(cl.tick)[:, :, other_cols].clone()

    info = scramble_channel(cl, target="elig", mode="permute", seed=123)
    assert info["unit_count"] == cl.E
    after_mat = cl.materialized_edge_ch(cl.tick)
    # permute preserves multiset of values across edges at tick t
    b_sorted = torch.sort(before_vals[0, :, cl.reg.e_idx("elig")]).values
    a_sorted = torch.sort(after_mat[0, :, cl.reg.e_idx("elig")]).values
    assert torch.allclose(b_sorted, a_sorted, atol=1e-12, rtol=0)
    assert torch.equal(cl.state.edge_last_t, torch.full_like(cl.state.edge_last_t, cl.tick))
    # Other channels unchanged in value at tick t by the scramble operation itself
    assert torch.allclose(after_mat[:, :, other_cols], before_other, atol=1e-12, rtol=0)
    assert info is not None and cl.events.query(causes=["scramble_permute"])

    # Mode zero and reset_to_init sanity on s_ampa (non-decaying)
    scramble_channel(cl, target="s_ampa", mode="zero")
    assert torch.all(cl.state.edge_ch[:, :, cl.reg.e_idx("s_ampa")] == 0)
    scramble_channel(cl, target="s_ampa", mode="reset_to_init")
    assert torch.equal(cl.state.edge_ch[:, :, cl.reg.e_idx("s_ampa")], cl.state.edge_ch_init_cpu[:, :, cl.reg.e_idx("s_ampa")])

    set_modulator_gain(cl, 0.0)
    assert cl.modulator_gain == 0.0
    zero_modulator(cl)
    cl.step(20)
    assert cl.tick == 90

    # Canonical engine never touched by clone work
    assert torch.equal(eng.state.edge_ch, canon_edge)
    assert torch.equal(eng.state.cell_ch, canon_cell)
    assert torch.equal(eng.rng_bg.torch.get_state(), canon_rng)
    assert eng.events.seq_counter == canon_seq
    assert eng.tick == 60


class _PulseTask:
    def __init__(self, seed: int = 0):
        from ncalive_brain.rng import RngBundle
        self.rng = RngBundle(seed)
        self.counter = 0

    def prepare_tick(self, engine) -> torch.Tensor:
        self.counter += 1
        env = self.rng.py.choice([0.0, 0.0, 1.0, -0.7])
        engine.state.m_env.fill_(env)
        u = self.rng.uniform((engine.B, engine.N), torch.device("cpu"), torch.float64, 0.0, 1.0)
        return (u.to(device=engine.device, dtype=engine.dtype) < 0.03) * 2.0

    def clone(self):
        t = _PulseTask(self.rng.seed)
        t.rng = self.rng.clone()
        t.counter = self.counter
        return t

    def state_dict(self):
        return {"counter": self.counter, "rng": self.rng.state_dict()}

    def load_state_dict(self, sd):
        self.counter = int(sd["counter"])
        from ncalive_brain.rng import RngBundle
        self.rng = RngBundle(int(sd["rng"]["seed"]))
        self.rng.load_state_dict(sd["rng"])


@pytest.mark.parametrize("arm_name", ["A", "E-strict"])
def test_bitwise_checkpoint_resume_cpu_unmaterialized_offsets_and_ring(arm_name, tmp_path):
    ov = {
        "graph": {"num_cells": 120, "mean_in_degree": 18},
        "plasticity": {"release_prob": 0.7, "plasticity_interval_ticks": 5},
        "input_diet": {"K_latent": 5},
        "params": {"edge_init_out_std": 0.25},
        "plant": {"v_init_spread_mv": 4.0},
    }
    cfg = MicrocircuitConfig.for_arm(arm_name, seed=44, overrides=ov)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.set_task(_PulseTask(seed=100 + (0 if arm_name == "A" else 1)))
    eng.step(130)
    assert eng.tick == 130

    # Confirm state genuinely lazy (some edges last touched well before current tick) and ring populated
    assert int((eng.state.edge_last_t < eng.tick).sum().item()) > 0
    assert float(eng.state.spike_ring.abs().sum().item()) > 0

    ckpt_path = str(tmp_path / f"{arm_name}_ck.pt")
    eng.save_checkpoint(ckpt_path)
    mem_sd = eng.state_dict()

    for _ in range(85):
        eng.step_one()
    ref_cell = eng.state.cell_ch.clone()
    ref_edge = eng.state.edge_ch.clone()
    ref_last = eng.state.edge_last_t.clone()
    ref_ring = eng.state.spike_ring.clone()
    ref_counters = dict(eng.state.counters)
    ref_events_seq = eng.events.seq_counter
    ref_tick = eng.tick

    # 1) File checkpoint loaded into fresh engine instance with fresh task object
    fresh = MicrocircuitEngine(cfg, B=1, device="cpu")
    fresh.set_task(_PulseTask(seed=999))
    fresh.load_checkpoint(ckpt_path)
    assert fresh.tick == 130
    assert int((fresh.state.edge_last_t < fresh.tick).sum().item()) > 0  # still unmaterialized on load!
    fresh.step(85)
    assert fresh.tick == ref_tick
    assert torch.equal(fresh.state.cell_ch, ref_cell)
    assert torch.equal(fresh.state.edge_ch, ref_edge)
    assert torch.equal(fresh.state.edge_last_t, ref_last)
    assert torch.equal(fresh.state.spike_ring, ref_ring)
    assert fresh.state.counters == ref_counters
    assert torch.equal(fresh.state.m_env_prev, eng.state.m_env_prev)

    # 2) In-memory state_dict loaded into another clone
    fresh2 = MicrocircuitEngine(cfg, B=1, device="cpu")
    fresh2.set_task(_PulseTask(seed=12345))
    fresh2.load_state_dict(mem_sd)
    fresh2.step(85)
    assert torch.equal(fresh2.state.cell_ch, ref_cell)
    assert torch.equal(fresh2.state.edge_ch, ref_edge)
    assert torch.equal(fresh2.state.spike_ring, ref_ring)

    # 3) clone() mid-lifetime continuation matches canonical continuation bitwise (frozen f_theta)
    eng_c = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng_c.set_task(_PulseTask(seed=42))
    eng_c.rule.set_frozen(True)
    eng_c.step(50)
    c_clone = eng_c.clone()
    eng_c.step(60)
    c_clone.step(60)
    assert torch.equal(eng_c.state.edge_ch, c_clone.state.edge_ch)
    assert torch.equal(eng_c.state.cell_ch, c_clone.state.cell_ch)
    seq_canon = eng_c.events.seq_counter
    _ = c_clone.step(10)
    assert eng_c.events.seq_counter == seq_canon
