"""Tests for explicit synapse lesion_edges, focal neuromodulator sources, and admission contract plumbing."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.provenance import MechanismAdmissionLedger
from ncalive_brain.microcircuit.structural import lesion_edges
from ncalive_brain.microcircuit.tasks import create_task_for_engine


def test_lesion_edges_preserves_non_target_and_rng_and_recovers_checkpoint():
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=15,
        overrides={
            "graph": {"num_cells": 200, "mean_in_degree": 20},
            "plasticity": {"release_prob": 0.8},
            "mech": {"structural_interval_ticks": 50, "structural_max_birth_per_event": 10, "structural_max_prune_per_event": 5},
        },
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.plasticity_enabled = True
    eng.step(20)

    dst_before = eng.topo.edge_dst.cpu().numpy().copy()
    target_set = set(int(c) for c in np.where(np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5)[0][:20])
    e_before = eng.E
    bg_rng_before = eng.rng_bg.torch.get_state().clone()
    rel_rng_before = eng.rng_release.torch.get_state().clone()

    info = lesion_edges(eng, target_dst_cells=sorted(target_set), fraction=0.5, only_exc=True, seed=777)
    assert info["n_removed"] > 0
    assert eng.E == e_before - info["n_removed"]
    assert torch.equal(eng.rng_bg.torch.get_state(), bg_rng_before)
    assert torch.equal(eng.rng_release.torch.get_state(), rel_rng_before)

    # Non-target neurons lost NO edges
    cnt_after = np.bincount(eng.topo.edge_dst.cpu().numpy(), minlength=eng.N)
    cnt_before = np.bincount(dst_before, minlength=eng.N)
    for c in range(eng.N):
        if c not in target_set:
            assert cnt_after[c] == cnt_before[c]

    # Bitwise resume after lesion with task attached
    sd = eng.state_dict()
    fresh2 = MicrocircuitEngine(cfg, B=1, device="cpu")
    fresh2.set_task(create_task_for_engine(cfg, fresh2.topo))
    fresh2.load_state_dict(sd)
    ref = MicrocircuitEngine(cfg, B=1, device="cpu")
    ref.set_task(create_task_for_engine(cfg, ref.topo))
    ref.load_state_dict(sd)
    fresh2.step(40)
    ref.step(40)
    assert torch.equal(fresh2.state.edge_ch, ref.state.edge_ch)
    assert torch.equal(fresh2.topo.edge_src, ref.topo.edge_src)


def test_focal_stim_neuromodulator_localizes_field_and_checkpoint_schedule():
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=19,
        overrides={"graph": {"num_cells": 200, "mean_in_degree": 20}, "mechanisms": {"neuromod_fields": True}},
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    patch_ids = list(range(20))
    eng.stim_neuromodulator("ACh", amount_per_tick=3.0, duration_ms=30.0, cell_ids=patch_ids)
    with torch.no_grad():
        eng.step(25)  # during 30 ms source window
    ach_idx = eng.reg.c_idx("ACh")
    f_patch = float(eng.state.cell_ch[0, patch_ids, ach_idx].mean().item())
    pos = eng.topo.positions.numpy()
    d_mean = np.linalg.norm(pos[patch_ids].mean(axis=0)[None, :] - pos, axis=1)
    far_ids = np.where(d_mean > 350.0)[0]
    f_far = float(eng.state.cell_ch[0, far_ids, ach_idx].mean().item()) if len(far_ids) else 0.0
    assert f_patch > 0.0
    if len(far_ids):
        assert f_patch > 2.0 * f_far

    # Checkpoint resume of active neuro source schedule: exact bitwise continuation
    sd = eng.state_dict()
    eng2 = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng2.load_state_dict(sd)
    eng.step(20)
    eng2.step(20)
    assert torch.equal(eng.state.cell_ch, eng2.state.cell_ch)
    assert torch.equal(eng._neuro_spatial_ticks, eng2._neuro_spatial_ticks)


def test_admission_ledger_propose_and_kill_rule():
    led = MechanismAdmissionLedger()
    led.propose("gabab", "q", {"metric": "m", "threshold_vs_without": 0.1}, "rate>50", "paired")
    assert not led.is_admitted("gabab")
    led.record_result("gabab", passed=True, measured_summary={"mean": 0.2}, kill_triggered=True)
    assert led.entries["gabab"]["status"] == "rejected" and not led.is_admitted("gabab")
