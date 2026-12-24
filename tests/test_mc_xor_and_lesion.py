from __future__ import annotations

import numpy as np
import torch

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import probe_frozen_clone
from ncalive_brain.microcircuit.structural import lesion_edges
from ncalive_brain.microcircuit.tasks import DelayedXORTask, create_task_for_engine


def _xor_cfg(seed: int = 5, n: int = 120) -> MicrocircuitConfig:
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=seed,
        overrides={
            "graph": {"substrate": "generic", "num_cells": n, "mean_in_degree": 16.0},
            "task": {
                "name": "delayed_xor", "period_ms": 200.0, "sensory_delay_ms": 5.0, "cue_duration_ms": 20.0,
                "reward_delay_ms": 65.0, "reward_duration_ms": 15.0, "sensory_cells_per_cue": 8,
                "readout_cells_per_group": 10, "readout_tonic_conductance": 0.005, "m_env_unrewarded_amplitude": -1.0,
                "params": {"cue_gap_ms": 30.0},
            },
        },
    )
    cfg.validate()
    return cfg


def test_xor_schedule_sensory_disjointness_and_labels():
    cfg = _xor_cfg()
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    t = create_task_for_engine(cfg, eng.topo)
    assert isinstance(t, DelayedXORTask)
    assert t.cue1_end_ticks <= t.cue2_start_ticks
    assert t.cue2_end_ticks <= t.out_start_ticks
    assert t.out_end_ticks <= t.period_ticks
    assert t.cue2_end_ticks == 55 and t.out_start_ticks == 120  # 5+30+20=55; +65=120

    rows = [set(row.tolist()) for row in t.sensory_ids]
    for i in range(4):
        assert len(rows[i]) == 8
        for j in range(i + 1, 4):
            assert rows[i].isdisjoint(rows[j])
        assert rows[i].isdisjoint(set(t.readout_ids.tolist()))

    assert t.rewarded_cue_in_block(0) == 1 and t.rewarded_cue_in_block(7) == 1
    xs = [t.cue_at_trial(k) for k in range(200)]
    assert xs.count(0) > 50 and xs.count(1) > 50
    c1s = [t.c1_at_trial(k) for k in range(200)]
    c2s = [t.c2_at_trial(k) for k in range(200)]
    assert all(x == (a ^ b) for x, a, b in zip(xs, c1s, c2s))
    assert any(x != a for x, a in zip(xs, c1s)) and any(x != b for x, b in zip(xs, c2s))
    assert all(t.trial_rewarded(k) == (t.cue_at_trial(k) == 1) for k in range(50))


def test_xor_prepare_tick_sensory_routing_and_menv_matrix_match():
    cfg = _xor_cfg()
    eng = MicrocircuitEngine(cfg, B=3, device="cpu")
    is_exc_t = torch.as_tensor(eng.topo.phenotype_cell["is_exc"], dtype=torch.float32)
    t = DelayedXORTask(
        cfg.task, cfg.plant.dt_ms, eng.topo.positions, is_exc_t,
        stream_seed=111, subset_seed=222, stream_seeds=[111, 211, 311], contingency_seeds=[500, 600, 700],
        phase_origin_tick=0, contingency_seed=500,
    )
    eng.set_task(t)
    target, m_mat = t.target_and_menv_matrix(0, 400, 3, target_high_rate_hz=12.0, target_low_rate_hz=4.0)
    assert target.shape == (400, 3) and m_mat.shape == (400, 3)

    m_seen = torch.zeros_like(m_mat)
    for tick in range(400):
        eng.state.tick = tick
        t.prepare_tick(eng)
        m_seen[tick] = eng.state.m_env.detach().clone()
    assert torch.equal(m_seen, m_mat), "M_env matrix must match prepare_tick tick-for-tick"
    # Target nonzero ONLY in anticipation window
    for rel in range(t.period_ticks):
        in_ant = t.anticip_start_ticks <= rel < t.out_start_ticks
        col_t = target[rel]
        if in_ant:
            assert bool((col_t > 0).all())
        else:
            assert float(col_t.abs().max()) == 0.0

    # Single-stream sensory routing check on B=1 task
    t1 = DelayedXORTask(cfg.task, cfg.plant.dt_ms, eng.topo.positions, is_exc_t, stream_seed=333, subset_seed=444, phase_origin_tick=0)


    class FakeState:
        m_env = torch.zeros(1)


    class FakeEng:
        B = 1
        N = t1.N
        device = torch.device("cpu")
        dtype = torch.float32
        tick = 0
        state = FakeState()

    fe = FakeEng()
    fe.tick = t1.cue1_start_ticks + 2
    inf_c1 = t1.trial_info_at_tick(fe.tick)
    assert inf_c1["in_cue1"] and not inf_c1["in_cue2"]
    s = t1.prepare_tick(fe)
    active_row = 0 if inf_c1["c1"] == 0 else 1
    assert torch.allclose(s[0, t1.sensory_ids[active_row]], torch.full((8,), float(cfg.task.cue_amplitude)))
    for r in range(4):
        if r != active_row:
            assert float(s[0, t1.sensory_ids[r]].abs().max()) == 0.0

    fe.tick = t1.cue2_start_ticks + 2
    inf_c2 = t1.trial_info_at_tick(fe.tick)
    assert inf_c2["in_cue2"] and not inf_c2["in_cue1"]
    s2 = t1.prepare_tick(fe)
    active_row2 = 2 if inf_c2["c2"] == 0 else 3
    assert torch.allclose(s2[0, t1.sensory_ids[active_row2]], torch.full((8,), float(cfg.task.cue_amplitude)))
    for r in range(4):
        if r != active_row2:
            assert float(s2[0, t1.sensory_ids[r]].abs().max()) == 0.0


def test_xor_engine_step_probe_and_checkpoint_roundtrip():
    cfg = _xor_cfg(seed=9, n=100)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.plasticity_enabled = True
    eng.rule.set_frozen(True)
    eng.step(200)
    pr = probe_frozen_clone(eng, n_trials=6, stream_seed=777)
    assert pr["bins"].shape == (6, 6, cfg.graph.num_cells)
    assert set(np.unique(pr["y_target"]).tolist()).issubset({0, 1})
    assert len(set(pr["y_target"].tolist())) == 2

    t = eng.task
    sd = t.state_dict()
    t2 = t.clone()
    t2.load_state_dict(sd)
    assert np.array_equal(t2.sensory_ids, t.sensory_ids)
    assert np.array_equal(t2.readout_ids, t.readout_ids)
    assert t2.out_start_ticks == t.out_start_ticks and t2.period_ticks == t.period_ticks

    eng_sd = eng.state_dict()
    eng2 = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng2.set_task(create_task_for_engine(cfg, eng2.topo))
    eng2.load_state_dict(eng_sd)
    assert eng2.tick == eng.tick and eng2.task.name == "delayed_xor"
    a = eng2.step_one()
    b = eng.step_one()
    assert torch.equal(a, b)


def test_lesion_edges_source_filter_and_default_invariance():
    cfg = MicrocircuitConfig.for_arm("A", seed=41, overrides={"graph": {"num_cells": 200, "mean_in_degree": 24.0}})
    e1 = MicrocircuitEngine(cfg, B=1, device="cpu")
    e2 = MicrocircuitEngine(cfg, B=1, device="cpu")
    dsts = list(range(40))
    srcs = [int(i) for i in range(100) if bool(e1.topo.phenotype_cell["is_exc"][i])][:20]
    sset = set(srcs)
    dset = set(dsts)

    info_default = lesion_edges(e1, target_dst_cells=dsts, fraction=0.4, only_exc=True, seed=99)
    info_explicit_none = lesion_edges(e2, target_dst_cells=dsts, fraction=0.4, only_exc=True, seed=99, source_cell_ids=None)
    assert info_default == info_explicit_none
    assert torch.equal(e1.topo.edge_src, e2.topo.edge_src) and torch.equal(e1.topo.edge_dst, e2.topo.edge_dst)
    assert "source_cell_ids_count" not in info_default

    e3 = MicrocircuitEngine(cfg, B=1, device="cpu")
    src_before = e3.topo.edge_src.numpy()
    dst_before = e3.topo.edge_dst.numpy()
    non_source_in_count_before = sum(1 for s, d in zip(src_before, dst_before) if int(d) in dset and int(s) not in sset)
    info_s = lesion_edges(e3, target_dst_cells=dsts, fraction=0.5, only_exc=True, seed=123, source_cell_ids=srcs)
    assert info_s["n_removed"] > 0 and info_s["source_cell_ids_count"] == len(srcs)
    src_after = e3.topo.edge_src.numpy()
    dst_after = e3.topo.edge_dst.numpy()
    non_source_in_count_after = sum(1 for s, d in zip(src_after, dst_after) if int(d) in dset and int(s) not in sset)
    assert non_source_in_count_after == non_source_in_count_before, "no non-source synapses to target may be removed"
    srcs_in_remaining = set(int(s) for s, d in zip(src_before, dst_before) if int(d) in dset and int(s) in sset)
    assert len(srcs_in_remaining) > 0
    assert e3.topo.positions.shape[0] == 200
