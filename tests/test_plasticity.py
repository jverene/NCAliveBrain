import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.plasticity import PlasticityEngine
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state


def _setup(n=200, **plas_over):
    cfg = BrainConfig.from_dict(
        {
            "geometry": {"num_cells": n},
            "plasticity": {
                "lr": 0.05,
                "decay": 0.01,
                "large_weight_change_threshold": 0.02,
                "eligibility_decay": 0.8,
                "max_in_weight_sum": 5.0,
                **plas_over,
            },
        }
    )
    st, si, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(3))
    return cfg, st, PlasticityEngine(cfg), EventBus()


def test_weight_update_bounds_homeostasis_and_large_change_events():
    cfg, st, pe, ev = _setup(150)
    n_slots = st.cells.n_allocated
    mod = torch.zeros(st.cells.max_cells)
    # Strong positive modulator on targets to push weights upward, bounded by w_max and L1 cap
    mod[:] = 2.0
    st.synapses = st.synapses.replace(eligibility=torch.full_like(st.synapses.weight, 1.0))

    for s in range(1, 50):
        st.synapses, stats = pe.apply_weight_update(st.synapses, mod, s, ev)
        assert float(st.synapses.weight.max()) <= cfg.plasticity.w_max + 1e-6
        assert float(st.synapses.weight.min()) >= cfg.plasticity.w_min - 1e-6
        # per-target L1 cap
        min_t = int(st.synapses.target.max().item()) + 1
        sums = torch.zeros(min_t).index_add(0, st.synapses.target, st.synapses.weight.abs())
        assert float(sums.max()) <= cfg.plasticity.max_in_weight_sum + 1e-4

    st.validate(cfg, check_unique=True)
    w_events = ev.query(types=["weight_change"])
    assert len(w_events) > 0
    assert all("step" in e and "cause" in e for e in w_events)
    assert all(e["cause"] == "large_weight_change" for e in w_events)
    assert all(e["values"]["max_abs_delta"] > 0 for e in w_events)


def test_negative_modulator_decreases_weights_and_clamps_min():
    cfg, st, pe, ev = _setup(100)
    w0 = st.synapses.weight.clone()
    mod = torch.full((st.cells.max_cells,), -10.0)
    st.synapses = st.synapses.replace(eligibility=torch.ones_like(st.synapses.weight))
    for s in range(200):
        st.synapses, _ = pe.apply_weight_update(st.synapses, mod, s, ev)
    assert float(st.synapses.weight.min()) >= cfg.plasticity.w_min - 1e-6
    assert float((st.synapses.weight - w0).mean()) < 0


def test_eligibility_trace_decays_and_accumulates():
    cfg, st, pe, _ = _setup(50, trace_form="pre_post")
    act = torch.zeros(st.cells.max_cells)
    act[st.synapses.source] = 1.0
    alpha = torch.ones(st.cells.max_cells)
    s1 = pe.update_eligibility(st.synapses, act, alpha)
    assert float(s1.eligibility.mean()) > float(st.synapses.eligibility.mean())
    # zero activity decays trace
    s2 = pe.update_eligibility(s1, torch.zeros_like(act), alpha)
    assert torch.allclose(s2.eligibility, s1.eligibility * cfg.plasticity.eligibility_decay)
