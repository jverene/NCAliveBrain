import time

import torch

from ncalive_brain.runtime import BrainRuntime


def test_episodes_end_without_resetting_canonical_brain():
    cfg = {
        "seed": 33,
        "geometry": {"num_cells": 300},
        "task": {"name": "delayed_xor", "warmup_steps": 0, "period": 6, "params": {"episode_steps": 36}},
        "structural": {"enabled": True, "interval": 50, "maturity_grace_steps": 1000},
    }
    rt = BrainRuntime(cfg)
    hidden_at_prev_end = {}

    # Verify environment stage never resets hidden/activation across episode boundary
    state_at_step_end = {}

    def obs(stage, r, s):
        if stage == "environment_write_sensory":
            if s - 1 in state_at_step_end:
                prev_h = state_at_step_end[s - 1][0]
                # hidden only changed if episodic reset control was active
                assert torch.equal(r.state.cells.hidden, prev_h), f"hidden changed in stage 1 at s={s}"
        if stage == "emit_deltas_and_checkpoints":
            state_at_step_end[s] = (r.state.cells.hidden.clone(), r.state.cells.activation.clone())

    rt.stage_observer = obs
    w_init = rt.state.synapses.weight.clone()
    rt.step(90)
    rt.stage_observer = None

    assert rt.task.episode_index >= 2
    assert rt.lifetime_step == 90
    # weights learned/changed (not episodically reset to init)
    assert not torch.equal(rt.state.synapses.weight, w_init)
    # Default must not emit episodic_reset_control events
    assert rt.events.cause_counts.get("episodic_reset_control", 0) == 0
    ep_events = [e for e in rt.events.query(types=["task_transition"]) if e["cause"] == "episode_boundary"]
    assert len(ep_events) >= 2
    assert all(e["values"]["brain_state_reset"] is False for e in ep_events)


def test_episodic_reset_control_only_when_explicitly_enabled():
    cfg = {
        "geometry": {"num_cells": 200},
        "task": {"name": "delayed_xor", "warmup_steps": 0, "params": {"episode_steps": 20}, "episodic_reset_control": True},
        "plasticity": {"enabled": False},
        "structural": {"enabled": False},
    }
    rt = BrainRuntime(cfg)
    rt.step(45)
    assert rt.events.cause_counts.get("episodic_reset_control", 0) >= 2
    # Weights frozen, lifetime clock never reset
    assert rt.lifetime_step == 45


def test_pause_and_resume_preserve_exact_state():
    rt = BrainRuntime({"geometry": {"num_cells": 200}, "task": {"name": "delayed_xor", "warmup_steps": 0}})
    rt.apply_command({"type": "set_speed", "speed": 0})  # unlimited when running
    rt.apply_command({"type": "start"})
    for _ in range(10):
        rt.simulation_tick_wall_clock()
    step_paused = rt.lifetime_step
    assert step_paused > 0

    rt.apply_command({"type": "pause"})
    h0 = rt.state.cells.hidden.clone()
    w0 = rt.state.synapses.weight.clone()
    time.sleep(0.03)
    done = rt.simulation_tick_wall_clock()
    assert done == 0
    assert rt.lifetime_step == step_paused
    assert torch.equal(rt.state.cells.hidden, h0)
    assert torch.equal(rt.state.synapses.weight, w0)

    rt.apply_command({"type": "start"})
    assert rt.running is True
    rt.step(5)
    assert rt.lifetime_step == step_paused + 5
    assert not torch.equal(rt.state.cells.hidden, h0)
