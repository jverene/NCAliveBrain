import torch

from ncalive_brain.runtime import COMMAND_SCHEMAS, STAGE_NAMES, BrainRuntime


def _make_cfg(n=300, **over):
    base = {
        "seed": 12,
        "geometry": {"num_cells": n},
        "task": {"name": "delayed_xor", "warmup_steps": 0, "period": 8, "delay": 1, "params": {"episode_steps": 60}},
        "plasticity_interval": 4,
        "structural": {"interval": 10, "maturity_grace_steps": 5},
        "metrics_interval": 5,
        "structure_metrics_interval": 10,
        "trace_interval": 1,
    }

    def merge(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                merge(d[k], v)
            else:
                d[k] = v
        return d

    merge(base, over)
    return base


def test_canonical_step_order_and_cadence_verified():
    rt = BrainRuntime(_make_cfg(300))
    calls = []
    weights_before_plasticity = {}
    weights_after_plasticity = {}

    def obs(stage, r, s):
        calls.append((s, stage))
        if stage == "environment_feedback":
            weights_before_plasticity[s] = r.state.synapses.weight.clone()
        if stage == "weight_plasticity":
            weights_after_plasticity[s] = r.state.synapses.weight.clone()

    rt.stage_observer = obs
    rt.step(25)
    rt.stage_observer = None

    for s in range(1, 26):
        stages_s = [st for (ss, st) in calls if ss == s]
        assert stages_s == STAGE_NAMES, f"step {s} order mismatch: {stages_s}"
        if s % 4 == 0:
            assert not torch.equal(weights_before_plasticity[s], weights_after_plasticity[s]), (
                f"expected weight update at plasticity tick s={s}"
            )
        else:
            assert torch.equal(weights_before_plasticity[s], weights_after_plasticity[s]), (
                f"unexpected weight change off plasticity cadence s={s}"
            )

    # Structural create/prune natural events only on structural.interval multiples
    nat_events = [
        e
        for e in rt.events.query(limit=10000)
        if (e["type"] == "synapse_creation") or (e["type"] == "synapse_pruning" and e["cause"] != "prune_lesion")
    ]
    for e in nat_events:
        assert e["step"] % rt.cfg.structural.interval == 0
        assert e["cause"]


def test_all_prd_commands_work_and_invalid_commands_rejected_safely(tmp_path):
    rt = BrainRuntime(_make_cfg(300))
    rt.step(12)

    # Baseline state for rejection checks
    w_before = rt.state.synapses.weight.clone()
    n_syn_before = len(rt.state.synapses)
    step_before = rt.lifetime_step

    bad_commands = [
        {"type": "nonexistent_command"},
        {"type": "apply_lesion", "target": "cells", "mode": "sphere", "center": [0, 0, 0], "radiu": 0.2},  # typo: must not lesion everything
        {"type": "stimulate", "value": 1.0},  # no target selector
        {"type": "set_speed", "speed": -5},
        {"type": "set_plasticity", "enabled": "yes"},
        {"type": "select_task", "name": "nlp_prompting"},
        {"type": "request_cell_details", "cell_id": 99999},
        {"type": "apply_lesion", "mode": "sphere", "center": [0, 0, 0], "radius": -1},
    ]
    for bc in bad_commands:
        res = rt.apply_command(bc)
        assert res["ok"] is False, f"should have rejected {bc}"
        assert "error" in res
    assert rt.lifetime_step == step_before
    assert len(rt.state.synapses) == n_syn_before
    assert torch.equal(rt.state.synapses.weight, w_before)
    assert rt.events.cause_counts.get("command_rejected", 0) >= len(bad_commands)

    ckpt_path = str(tmp_path / "cmd_checkpoint.pt")

    # Run all PRD §12.2 commands
    cmds = [
        {"type": "set_speed", "speed": 123.0},
        {"type": "start"},
        {"type": "pause"},
        {"type": "stimulate", "cell_ids": [0, 1, 2], "value": 3.0, "duration": 5, "kind": "activation"},
        {"type": "set_plasticity", "enabled": False},
        {"type": "set_structural_plasticity", "enabled": False},
        {"type": "set_plasticity", "enabled": True},
        {"type": "set_structural_plasticity", "enabled": True},
        {"type": "select_task", "name": "delayed_xor", "params": {"period": 6}},
        {"type": "request_cell_details", "cell_id": 1},
        {"type": "request_pathways", "source_id": 1, "mode": "downstream", "max_depth": 3},
        {"type": "create_snapshot", "name": "s_test"},
        {"type": "apply_lesion", "target": "synapses", "mode": "random", "fraction": 0.01},
        {"type": "save_checkpoint", "path": ckpt_path},
    ]
    for c in cmds:
        res = rt.apply_command(c)
        assert res["ok"] is True, f"command failed: {c} -> {res}"

    # Resume via snapshot_name then verify a resume command event logged with lifetime step
    r_snap = rt.apply_command({"type": "resume_checkpoint", "snapshot_name": "s_test"})
    assert r_snap["ok"] is True
    assert r_snap["step"] > 0

    r_path = rt.apply_command({"type": "resume_checkpoint", "path": ckpt_path})
    assert r_path["ok"] is True

    cmd_events = rt.events.query(types=["command"], limit=10000)
    causes = {e["cause"] for e in cmd_events}
    for required in (
        "start", "pause", "set_speed", "stimulate", "select_task", "set_plasticity",
        "set_structural_plasticity", "apply_lesion", "create_snapshot", "resume_checkpoint",
        "request_cell_details", "request_pathways",
    ):
        assert required in causes, f"missing command log for {required}"
        for e in cmd_events:
            if e["cause"] == required:
                assert isinstance(e["step"], int)
                assert e["values"]["command"] == required

    # Toggle actually disabled updates when off (also tested in plasticity/structural tests)
    rt.apply_command({"type": "set_plasticity", "enabled": False})
    rt.apply_command({"type": "set_structural_plasticity", "enabled": False})
    w0 = rt.state.synapses.weight.clone()
    e0 = rt.state.synapses.eligibility.clone()
    src0 = rt.state.synapses.source.clone()
    rt.step(20)
    assert torch.equal(rt.state.synapses.weight, w0)
    assert torch.equal(rt.state.synapses.eligibility, e0)
    assert torch.equal(rt.state.synapses.source, src0)


def test_stimulation_produces_measurable_response_on_none_task():
    rt = BrainRuntime(
        _make_cfg(
            300,
            task={"name": "none"},
            plasticity={"enabled": False},
            structural={"enabled": False},
            activity={"noise_std": 0.0},
        )
    )
    rt.step(30)
    target_cells = [5, 6, 7, 8]
    base_act = float(rt.state.cells.activation[target_cells].mean())
    res = rt.apply_command(
        {"type": "stimulate", "cell_ids": target_cells, "value": 4.0, "duration": 10, "kind": "activation"}
    )
    assert res["ok"]
    rt.step(5)
    stim_act = float(rt.state.cells.activation[target_cells].mean())
    assert stim_act > base_act + 0.3, (base_act, stim_act)
    assert rt.events.cause_counts.get("external_stimulation", 0) == 1


def test_nonfinite_detection_logs_and_does_not_restore_checkpoint():
    rt = BrainRuntime(_make_cfg(200, plasticity={"enabled": False}, structural={"enabled": False}))
    rt.step(30)
    step_at_corrupt = rt.lifetime_step
    rt.running = True
    rt.state.cells.activation[3] = float("nan")
    rt.step(1)
    assert rt.lifetime_step == step_at_corrupt + 1  # never restored an earlier checkpoint clock
    assert rt.running is False  # halted by halt_on_nonfinite
    assert rt.nonfinite_events_total >= 1
    w_events = [e for e in rt.events.query(types=["numerical_warning"]) if e["cause"] == "non_finite_state"]
    assert len(w_events) >= 1
    assert w_events[-1]["values"]["checkpoint_restored"] is False


def test_snapshot_and_evaluation_never_touch_canonical():
    rt = BrainRuntime(_make_cfg(300))
    rt.step(40)
    h0 = rt.state.cells.hidden.clone()
    a0 = rt.state.cells.activation.clone()
    w0 = rt.state.synapses.weight.clone()
    step0 = rt.lifetime_step
    rng_t0 = rt.rng.torch.get_state().clone()
    rng_py0 = rt.rng.py.getstate()

    snap = rt.create_snapshot("baseline")
    ev = rt.evaluate_snapshot(snapshot_name="baseline", steps=50)
    assert "accuracy" in ev and "chance_level" in ev
    assert ev["canonical_lifetime_step_before"] == step0
    assert ev["canonical_lifetime_step_after"] == step0

    assert torch.equal(rt.state.cells.hidden, h0)
    assert torch.equal(rt.state.cells.activation, a0)
    assert torch.equal(rt.state.synapses.weight, w0)
    assert rt.lifetime_step == step0
    assert torch.equal(rt.rng.torch.get_state(), rng_t0)
    assert rt.rng.py.getstate() == rng_py0


def test_inspector_pathways_filters_bundles():
    rt = BrainRuntime(_make_cfg(400))
    rt.step(20)
    cd = rt.cell_details(3)
    assert cd["hidden"] and len(cd["hidden"]) == 16
    assert len(cd["activity_trace"]["steps"]) > 5
    assert cd["in_degree"] >= 0 and "strongest_incoming" in cd

    ls = rt.list_synapses(max_edges=50)
    assert len(ls["edges"]) <= 50
    assert ls["matched_edges"] <= ls["total_synapses"]

    ls_reg = rt.list_synapses(max_edges=500, src_region=0, dst_region=1)
    for s, d, w, b in ls_reg["edges"]:
        assert cd is not None
    # region pair filtering check via positions region labels
    cells = rt.state.cells
    for s, d, w, b in ls_reg["edges"]:
        assert int(cells.region_id[s]) == 0 and int(cells.region_id[d]) == 1

    p_both = rt.pathways(3, mode="both", max_depth=3)
    assert 3 in p_both["nodes"]
    p_b = rt.pathways(3, mode="downstream", max_depth=3)
    assert all(p_b["node_depths"][str(n)] <= 3 for n in p_b["nodes"])

    rb = rt.region_bundles()
    assert len(rb["region_names"]) == len(rt.cfg.geometry.region_names)
    assert len(rb["counts"]) == len(rb["region_names"]) ** 2


def test_stage_timings_preserved_after_step_refresh():
    rt = BrainRuntime({"geometry": {"num_cells": 100}})
    m = rt.step(20)
    assert len(m["step_timings_ms"]) >= 8
    assert all(v >= 0.0 for v in m["step_timings_ms"].values())
