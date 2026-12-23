import numpy as np
import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.lesions import LesionTracker, apply_lesion, edge_keys_sorted
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state


def test_ablative_cell_lesion_removes_cells_and_synapses_and_pins_alpha():
    cfg = BrainConfig.from_dict({"geometry": {"num_cells": 500}})
    st, _, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(12))
    ev = EventBus()
    center = st.cells.position[0].tolist()
    radius = 0.2
    n_before_syn = len(st.synapses)
    c_before = st.cells.position[0].clone()
    pre_keys = edge_keys_sorted(st.synapses, st.cells.max_cells)
    c2, s2, info, lost_keys = apply_lesion(
        st.cells,
        st.synapses,
        {"target": "cells", "mode": "sphere", "center": center, "radius": radius, "kind": "ablate"},
        lifetime_step=10,
        rng=RngBundle(5),
        events=ev,
        cfg=cfg,
    )
    assert info["lost_cells"] > 0
    assert info["lost_synapses"] > 0
    assert len(s2) == n_before_syn - info["lost_synapses"]
    assert int(c2.alive[:500].sum()) == 500 - info["lost_cells"]
    assert len(lost_keys) == info["lost_synapses"]
    # dead cells have zero alpha and no synapses attached
    dead = ~c2.alive[:500]
    assert float(c2.alpha[:500][dead].max().item() if dead.any() else 0.0) == 0.0
    if len(s2):
        assert bool(torch.all(c2.alive[s2.source])) and bool(torch.all(c2.alive[s2.target]))
    # original cell positions preserved (not silently overwritten or reinitialized)
    assert torch.equal(c2.position[0], c_before)
    assert ev.type_counts.get("lesion") == 1
    assert ev.cause_counts.get("prune_lesion", 0) == 1  # one summary event per cause batch


def test_synaptic_lesion_modes_and_silence_mode():
    cfg = BrainConfig.from_dict({"geometry": {"num_cells": 400}})
    st, _, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(13))
    c1, s1, info1, _ = apply_lesion(
        st.cells,
        st.synapses,
        {"target": "synapses", "mode": "between", "src_region": 0, "dst_region": 1},
        lifetime_step=20,
        rng=RngBundle(1),
        events=None,
        cfg=cfg,
    )
    if len(s1):
        bad = (c1.region_id[s1.source] == 0) & (c1.region_id[s1.target] == 1)
        assert not bool(bad.any())
    assert int(c1.alive[:400].sum()) == 400

    # silence mode keeps cells alive with alpha = 0
    c2, s2, info2, _ = apply_lesion(
        st.cells,
        st.synapses,
        {"target": "cells", "mode": "region", "region": "frontal_l", "kind": "silence"},
        lifetime_step=21,
        rng=RngBundle(2),
        events=None,
        cfg=cfg,
    )
    assert int(c2.alive[:400].sum()) == 400
    assert info2["silenced_cells"] > 0
    lesioned = c2.lesioned[:400]
    assert float(c2.alpha[:400][lesioned].abs().max()) == 0.0
    assert len(s2) == len(st.synapses)


def test_lesion_tracker_separates_regrowth_from_recovery_and_never_restores():
    cfg = BrainConfig.from_dict({"geometry": {"num_cells": 400}})
    st, _, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(14))
    tracker = LesionTracker(deficit_window_steps=100, sustain_steps=20)
    pre_keys = edge_keys_sorted(st.synapses, st.cells.max_cells)
    pre_syn = st.synapses.clone()

    c2, s2, info, lost_keys = apply_lesion(
        st.cells,
        st.synapses,
        {"target": "cells", "mode": "sphere", "center": st.cells.position[5].tolist(), "radius": 0.18},
        lifetime_step=50,
        rng=RngBundle(3),
        events=None,
        cfg=cfg,
    )
    tracker.record_lesion(
        50, info, lost_keys, pre_keys, c2, s2, task_acc=0.80, task_loss=0.4, chance_level=0.5
    )
    # simulate deficit then partial recovery samples (never restoring pre_syn!)
    t = 50
    for dt in range(1, 301):
        t = 50 + dt
        acc = 0.55 if dt <= 60 else 0.78
        tracker.update_from_sample(
            t, c2, s2, [(t, 1.0 - acc, acc)], acc, 1.0 - acc, 0.2, structural_created_total=0
        )
    summaries = tracker.summary(t)
    assert len(summaries) == 1
    s = summaries[0]
    assert s["immediate_functional_deficit"] > 0.1
    assert s["functional_recovery_time_steps"] is not None
    assert s["anatomical"]["anatomical_cell_regrowth"] == 0  # no cell regrowth without regeneration
    # anatomical state (lesioned cells still dead, pre_syn not restored)
    assert int(c2.alive[:400].sum()) == 400 - info["lost_cells"]
    assert len(s2) == info["synapses_after_lesion"]
    # state_dict roundtrip preserves tracking
    st_dict = tracker.state_dict()
    t2 = LesionTracker()
    t2.load_state_dict(st_dict)
    assert len(t2.summary(t)) == 1



def test_runtime_lesion_tracker_updates_live_counts_and_steps():
    from ncalive_brain.runtime import BrainRuntime

    rt = BrainRuntime({"seed": 19, "geometry": {"num_cells": 300}, "task": {"name": "delayed_xor", "warmup_steps": 0}, "metrics_interval": 10})
    rt.step(50)
    pre_syn = len(rt.state.synapses)
    res = rt.apply_command({"type": "apply_lesion", "target": "cells", "mode": "sphere", "center": rt.state.cells.position[0].tolist(), "radius": 0.18})
    assert res["ok"] and res["result"]["lesion"]["lost_cells"] > 0
    alive_after = int(rt.state.cells.alive[: rt.n_allocated].sum())
    rt.step(100)
    m = rt.metrics.latest
    cases = m["lesions"]
    assert len(cases) == 1
    c = cases[0]
    assert c["steps_since_lesion"] == 100
    assert c["anatomical"]["synapses_now"] == len(rt.state.synapses)
    assert c["anatomical"]["alive_cells_now"] == alive_after
    assert c["anatomical"]["anatomical_cell_regrowth"] == 0
    assert c["current_task_accuracy"] >= 0.0
    lost_syn = res["result"]["lesion"]["lost_synapses"]
    assert c["anatomical"]["synapses_immediately_after_lesion"] == pre_syn - lost_syn
    assert isinstance(c["anatomical"]["gross_synapses_created_since_lesion"], int)
