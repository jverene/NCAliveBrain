import torch

from ncalive_brain.runtime import BrainRuntime


def _assert_rt_equal(rt_a: BrainRuntime, rt_b: BrainRuntime):
    assert rt_a.lifetime_step == rt_b.lifetime_step
    assert rt_a.state.phase == rt_b.state.phase
    for attr in ("position", "hidden", "activation", "alpha", "age", "resources", "alive", "lesioned", "region_id", "last_active", "input_bias"):
        ta = getattr(rt_a.state.cells, attr)
        tb = getattr(rt_b.state.cells, attr)
        assert torch.equal(ta, tb), f"cell field mismatch: {attr}"
    for attr in ("source", "target", "weight", "eligibility", "age", "structural_strength", "birth_step", "last_active"):
        ta = getattr(rt_a.state.synapses, attr)
        tb = getattr(rt_b.state.synapses, attr)
        assert torch.equal(ta, tb), f"synapse field mismatch: {attr}"
    assert rt_a.task.episode_index == rt_b.task.episode_index
    assert rt_a.task.episode_step == rt_b.task.episode_step
    assert torch.equal(rt_a.rng.torch.get_state(), rt_b.rng.torch.get_state())
    assert rt_a.rng.py.getstate() == rt_b.rng.py.getstate()


def test_full_checkpoint_resume_is_bitwise_exact_mid_cadence(tmp_path):
    cfg = {
        "seed": 44,
        "geometry": {"num_cells": 350},
        "task": {"name": "delayed_xor", "warmup_steps": 10, "period": 7, "params": {"episode_steps": 45}},
        "plasticity": {"enabled": True},
        "plasticity_interval": 4,
        "structural": {"enabled": True, "interval": 15, "maturity_grace_steps": 5},
    }
    rt1 = BrainRuntime(cfg)
    rt1.step(53)  # mid plasticity interval (53 % 4 != 0) and mid episode
    # add an active stimulus spanning the checkpoint boundary
    rt1.apply_command({"type": "stimulate", "cell_ids": [1, 2, 3], "value": 2.0, "duration": 30, "kind": "activation"})
    rt1.step(5)  # step 58, stimulus active until ~92

    p = tmp_path / "life.pt"
    rt1.save_checkpoint(p)
    # Snapshot reference of rt1 at step 58 before further evolution
    rt_ref = BrainRuntime.from_checkpoint(p)
    assert rt_ref.lifetime_step == 58
    _assert_rt_equal(rt1, rt_ref)

    rt1.step(60)  # original continues to 118 (crosses multiple episodes & structural ticks)
    rt2 = BrainRuntime.from_checkpoint(p)  # resume from file
    assert rt2.lifetime_step == 58
    rt2.step(60)
    _assert_rt_equal(rt1, rt2)
    assert rt1.lifetime_step == 118
    assert rt2.task.episode_index == rt1.task.episode_index


def test_resume_command_preserves_lifetime_clock(tmp_path):
    rt = BrainRuntime({"geometry": {"num_cells": 200}, "task": {"name": "delayed_xor", "warmup_steps": 0}})
    rt.step(25)
    p = tmp_path / "c.pt"
    rt.save_checkpoint(p)
    w_at_25 = rt.state.synapses.weight.clone()
    h_at_25 = rt.state.cells.hidden.clone()

    rt.step(30)
    assert rt.lifetime_step == 55
    res = rt.apply_command({"type": "resume_checkpoint", "path": str(p)})
    assert res["ok"] is True
    assert rt.lifetime_step == 25
    assert torch.equal(rt.state.synapses.weight, w_at_25)
    assert torch.equal(rt.state.cells.hidden, h_at_25)

    rt.step(10)
    assert rt.lifetime_step == 35
    # Re-resume must never reset lifetime clock to 0
    rt.apply_command({"type": "resume_checkpoint", "snapshot_name": "nonexistent"})
    assert rt.lifetime_step == 35  # invalid snapshot rejected without state damage


def test_checkpoint_with_online_learner_partial_window_exact(tmp_path):
    cfg = {
        "seed": 9,
        "geometry": {"num_cells": 200},
        "task": {"name": "delayed_xor", "warmup_steps": 0, "period": 6},
        "structural": {"enabled": False},
        "learner": {"enabled": True, "lr": 0.003, "tbptt_steps": 16},
    }
    rt1 = BrainRuntime(cfg)
    rt1.step(23)  # partial TBPTT window (23 % 16 = 7)
    assert rt1.learner.steps_in_window > 0
    p = tmp_path / "learner_ckpt.pt"
    rt1.save_checkpoint(p)  # flushes partial window cleanly
    assert rt1.learner.steps_in_window == 0

    rt1.step(45)  # crosses several window boundaries
    rt2 = BrainRuntime.from_checkpoint(p)
    rt2.step(45)
    assert torch.equal(rt1.state.cells.hidden, rt2.state.cells.hidden)
    assert torch.equal(rt1.activity_engine.rule.mlp[0].weight, rt2.activity_engine.rule.mlp[0].weight)
    assert rt1.learner.updates_total == rt2.learner.updates_total
