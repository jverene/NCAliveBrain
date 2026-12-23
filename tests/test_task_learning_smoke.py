import torch

from ncalive_brain.runtime import BrainRuntime


def test_live_select_task_cycles_all_tasks_without_reset_and_rls_updates():
    cfg = {
        "seed": 31,
        "geometry": {"num_cells": 500},
        "task": {"name": "none", "warmup_steps": 10, "period": 8, "delay": 1},
        "plasticity": {"enabled": True},
        "structural": {"enabled": True, "interval": 50},
        "plasticity_interval": 2,
    }
    rt = BrainRuntime(cfg)
    total = 0
    expected_steps = [200, 240, 200, 280, 150]
    tasks = ["delayed_xor", "cue_response", "source_localization", "sequence_recall", "none"]

    for tname, nsteps in zip(tasks, expected_steps):
        pos_before = rt.state.cells.position.clone()
        step_before = rt.lifetime_step
        res = rt.apply_command({"type": "select_task", "name": tname})
        assert res["ok"], res
        assert rt.lifetime_step == step_before, "select_task must not advance or reset lifetime clock"
        assert torch.equal(rt.state.cells.position, pos_before), "select_task must not move cells"
        rt.step(nsteps)
        total += nsteps
        assert rt.lifetime_step == total
        rt.state.validate(rt.cfg)
        if tname != "none":
            pe = rt.plasticity_engine
            assert pe.rls_initialized, f"RLS did not initialize for task {tname}"
            assert torch.isfinite(pe.rls_P).all(), f"non-finite RLS covariance for {tname}"
            assert torch.isfinite(pe.rls_bias).all(), f"non-finite RLS bias for {tname}"


def test_online_tbptt_and_structural_rewiring_run_together_without_autograd_errors():
    rt = BrainRuntime(
        {
            "seed": 8,
            "geometry": {"num_cells": 250},
            "task": {"name": "delayed_xor", "warmup_steps": 0, "period": 6},
            "learner": {"enabled": True, "lr": 1e-3, "tbptt_steps": 8},
            "plasticity": {"enabled": True},
            "plasticity_interval": 4,
            "structural": {"enabled": True, "interval": 20, "max_created_per_step": 10},
            "metrics_interval": 10,
        }
    )
    rt.step(100)
    assert rt.learner.updates_total >= 5
    assert torch.isfinite(rt.state.cells.hidden).all()
    assert torch.isfinite(rt.state.synapses.weight).all()
    rt.state.validate(rt.cfg)
