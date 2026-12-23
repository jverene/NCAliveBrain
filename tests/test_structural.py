import numpy as np
import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state
from ncalive_brain.structural import StructuralEngine


def test_creation_and_pruning_events_reasons_and_bounds_over_many_ticks():
    cfg = BrainConfig.from_dict(
        {
            "geometry": {"num_cells": 600, "initial_synapses_per_cell": 12},
            "structural": {
                "interval": 10,
                "max_created_per_step": 30,
                "candidate_pool_size": 600,
                "maturity_grace_steps": 20,
                "prune_min_strength": 0.4,
                "ss_decay": 0.1,
                "ss_grow": 0.05,
            },
            "budgets": {
                "max_synapses": 6500,
                "max_in_degree": 25,
                "max_out_degree": 25,
                "max_total_wiring_length": 4000.0,
            },
        }
    )
    rng = RngBundle(21)
    st, spatial, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(21))
    eng = StructuralEngine(cfg)
    ev = EventBus()

    initial_keys = set(zip(st.synapses.source.tolist(), st.synapses.target.tolist()))
    ever_pruned_reasons = set()
    total_created = 0
    for step in range(10, 10 + 30 * 10, 10):
        # give cells non-trivial activity for coactivity selection & bookkeeping
        st.cells.activation[:600] = torch.sin(torch.arange(600, dtype=torch.float32) * 0.3 + step * 0.05) * 0.6
        syn_before = st.synapses
        syn_after, rep = eng.structural_step(st.cells, st.synapses, spatial, step, rng, ev)
        st.synapses = syn_after
        assert sum(rep["pruned_by_reason"].values()) == rep["pruned"]
        assert len(syn_after) == len(syn_before) - rep["pruned"] + rep["created"]
        total_created += rep["created"]
        ever_pruned_reasons.update(rep["pruned_by_reason"].keys())
        st.validate(cfg, check_unique=True)

    assert total_created > 0
    assert ev.type_counts.get("synapse_creation", 0) > 0
    assert ev.type_counts.get("synapse_pruning", 0) > 0
    assert len(ever_pruned_reasons) >= 1

    create_events = ev.query(types=["synapse_creation"], limit=10000)
    prune_events = ev.query(types=["synapse_pruning"], limit=10000)
    for e in create_events + prune_events:
        assert e["cause"]
        assert isinstance(e["step"], int)
        assert e["ids"]["count"] >= 1
        assert e["values"]


def test_degree_caps_and_wiring_budget_enforced_on_aggressive_creation():
    cfg = BrainConfig.from_dict(
        {
            "geometry": {"num_cells": 400, "initial_synapses_per_cell": 10},
            "structural": {
                "max_created_per_step": 300,
                "candidate_pool_size": 1000,
                "selection_temperature": 0.0,
            },
            "budgets": {
                "max_synapses": 4500,
                "max_in_degree": 8,
                "max_out_degree": 12,
                "max_total_wiring_length": 350.0,
            },
        }
    )
    # Note: initial scaffold itself must respect tightened caps!
    rng = RngBundle(4)
    st, spatial, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(4))
    eng = StructuralEngine(cfg)
    for k in range(15):
        st.synapses, rep = eng.structural_step(
            st.cells, st.synapses, spatial, 1000 + k * 50, rng, None
        )
        st.validate(cfg, check_unique=True)
        assert len(st.synapses) <= 4500
        pos = st.cells.position[:400]
        total_len = float((pos[st.synapses.target] - pos[st.synapses.source]).norm(dim=-1).sum())
        assert total_len <= 350.0 + 1e-3, total_len


def test_projection_matrix_zero_forbids_long_range_creation():
    # Forbid ALL cross-region long-range projections (only self-region entries > 0),
    # and force local_fraction=0 so only long-range pool is used -> zero created!
    cfg = BrainConfig.from_dict(
        {
            "geometry": {
                "num_cells": 500,
                "initial_synapses_per_cell": 0,
                "projection_weights": [
                    [1.0 if i == j else 0.0 for j in range(10)] for i in range(10)
                ],
            },
            "structural": {
                "local_fraction": 0.0,
                "candidate_pool_size": 800,
                "max_created_per_step": 200,
                "selection_temperature": 0.0,
            },
        }
    )
    st, spatial, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(8))
    assert len(st.synapses) == 0
    eng = StructuralEngine(cfg)
    syn, rep = eng.structural_step(st.cells, st.synapses, spatial, 100, RngBundle(9), None)
    reg = st.cells.region_id
    same_reg = reg[syn.source] == reg[syn.target]
    assert bool(same_reg.all()), "long-range creation violated zero projection mask"
    # Also test specific forbidden pair A->B never created while B->A allowed
    cfg2_dict = cfg.to_dict()
    proj = [[0.0] * 10 for _ in range(10)]
    for i in range(10):
        for j in range(10):
            proj[i][j] = 0.0 if (i == 0 and j == 1) else 1.0
    cfg2_dict["geometry"]["projection_weights"] = proj
    cfg2_dict["geometry"]["initial_synapses_per_cell"] = 0
    cfg2 = BrainConfig.from_dict(cfg2_dict)
    st2, _, _ = build_fixed_organism_state(cfg2, torch.device("cpu"), torch.float32, RngBundle(10))
    syn2, _ = eng2_step(cfg2, st2, spatial)
    for k in range(20):
        syn2, _ = StructuralEngine(cfg2).structural_step(st2.cells, syn2, spatial, 200 + k * 50, RngBundle(100 + k), None)
    bad = (st2.cells.region_id[syn2.source] == 0) & (st2.cells.region_id[syn2.target] == 1)
    assert not bool(bad.any()), "forbidden region pair 0->1 was created"


def eng2_step(cfg, st, spatial):
    return StructuralEngine(cfg).structural_step(st.cells, st.synapses, spatial, 100, RngBundle(1), None)
