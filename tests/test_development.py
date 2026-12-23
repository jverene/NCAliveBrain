import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.development import DevelopmentEngine
from ncalive_brain.events import EventBus
from ncalive_brain.geometry import BrainVolume
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state


def test_grown_development_bounded_and_matures_without_reinitialization():
    cfg = BrainConfig.from_dict(
        {
            "seed": 17,
            "geometry": {"num_cells": 30},
            "budgets": {"max_cells": 400, "max_synapses": 6000},
            "development": {
                "mode": "grown",
                "seed_cells": 20,
                "target_cells": 220,
                "interval": 4,
                "min_development_steps": 120,
                "min_region_count": 3,
                "maturation_target_fraction": 0.92,
            },
        }
    )
    dev = torch.device("cpu")
    dt = torch.float32
    state, spatial, _ = build_fixed_organism_state(cfg, dev, dt, RngBundle(17))
    assert state.phase == "developing"
    assert state.cells.n_allocated == 20
    engine = DevelopmentEngine(cfg, dev, dt)
    vol = BrainVolume(cfg.geometry.volume)
    ev = EventBus()
    rng = RngBundle(77)

    seen_dead: set[int] = set()
    matured_step = None
    matured_pos = None
    matured_alloc = None
    matured_syn_count = None

    for s in range(1, 5001):
        state.lifetime_step = s
        # fast-step age increment and gentle activation evolution stand-in
        alive = state.cells.alive[: state.cells.n_allocated]
        state.cells.age[: state.cells.n_allocated] = torch.where(
            alive, state.cells.age[: state.cells.n_allocated] + 1, state.cells.age[: state.cells.n_allocated]
        )
        state.cells.alpha[: state.cells.n_allocated] = torch.where(
            state.cells.lesioned[: state.cells.n_allocated], torch.zeros_like(alive, dtype=dt), state.cells.alpha[: state.cells.n_allocated]
        )

        if s % cfg.development.interval == 0:
            rep = engine.step(state, spatial, rng, ev)
            n_alloc = state.cells.n_allocated
            alive_mask = state.cells.alive[:n_alloc]
            pos_alive = state.cells.position[:n_alloc][alive_mask].detach().numpy()
            assert vol.contains_np(pos_alive).all(), f"position escaped outer volume at step {s}"
            assert int(alive_mask.sum()) <= cfg.development.target_cells
            assert n_alloc <= cfg.budgets.max_cells
            # never reanimate a dead ID
            dead_ids_now = set(torch.nonzero(~alive_mask, as_tuple=False).squeeze(-1).tolist())
            assert not (seen_dead & (set(range(n_alloc)) - dead_ids_now)), "dead slot ID reused"
            seen_dead |= dead_ids_now
            if s <= 200:
                assert rep["births"] >= 0
            state.validate(cfg)

        if state.phase == "mature" and matured_step is None:
            matured_step = s
            matured_pos = state.cells.position.clone()
            matured_alloc = state.cells.n_allocated
            matured_syn_count = len(state.synapses)
            break

    assert matured_step is not None, "development did not reach mature phase within budget"
    assert matured_step >= cfg.development.min_development_steps
    n_alive_mat = int(state.cells.alive[:matured_alloc].sum())
    assert n_alive_mat >= int(cfg.development.maturation_target_fraction * cfg.development.target_cells)
    assert matured_syn_count > matured_alloc  # non-trivial synaptic network exists

    # Continue 100 steps into maturity -> positions and cell count frozen, clock continues
    for s in range(matured_step + 1, matured_step + 101):
        state.lifetime_step = s
        engine.step(state, spatial, rng, ev)
    assert torch.equal(state.cells.position, matured_pos)
    assert state.cells.n_allocated == matured_alloc
    assert state.lifetime_step == matured_step + 100
    assert state.phase == "mature"
    assert ev.type_counts.get("phase_transition", 0) == 1
    assert ev.type_counts.get("cell_birth", 0) >= 1
