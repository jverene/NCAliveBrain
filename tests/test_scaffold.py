import torch

from ncalive_brain.checkpoint import (
    load_checkpoint_file,
    save_checkpoint_file,
    scaffold_state_from_payload,
    scaffold_state_to_payload,
)
from ncalive_brain.config import BrainConfig
from ncalive_brain.devices import resolve_device, resolve_dtype
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state, compute_geometric_graph


def test_fixed_scaffold_sparse_and_bounded_and_reproducible():
    cfg = BrainConfig.from_dict({"geometry": {"num_cells": 500}})
    dev = resolve_device("cpu")
    dt = resolve_dtype("float32")
    st1, si1, info1 = build_fixed_organism_state(cfg, dev, dt, RngBundle(42))
    st2, si2, _ = build_fixed_organism_state(cfg, dev, dt, RngBundle(42))
    assert torch.equal(st1.cells.position, st2.cells.position)
    assert torch.equal(st1.cells.region_id, st2.cells.region_id)
    assert torch.equal(st1.synapses.source, st2.synapses.source)
    assert torch.equal(st1.synapses.target, st2.synapses.target)
    assert torch.equal(st1.synapses.weight, st2.synapses.weight)
    assert len(st1.synapses) > 0
    assert len(st1.synapses) <= 500 * cfg.geometry.initial_synapses_per_cell
    # synapses are a subset of local/long-range rules, NOT equal to geometric neighbours
    eidx, efeat = compute_geometric_graph(cfg, st1.cells, si1, 0, dev, dt)
    assert eidx.shape[0] == 2 and eidx.shape[1] > 0
    assert efeat.shape == (eidx.shape[1], 4)
    # positions not on integer grid
    assert not torch.equal(st1.cells.position[:500], st1.cells.position[:500].round())
    st1.validate(cfg)


def test_scaffold_save_and_restore_preserves_exact_state(tmp_path):
    cfg = BrainConfig.from_dict({"geometry": {"num_cells": 300}})
    dev = torch.device("cpu")
    dt = torch.float32
    st, _, _ = build_fixed_organism_state(cfg, dev, dt, RngBundle(11))
    p = tmp_path / "scaffold.pt"
    payload = scaffold_state_to_payload(st.cells, st.synapses, cfg)
    save_checkpoint_file(payload, p)
    loaded = load_checkpoint_file(p)
    c2, s2, meta = scaffold_state_from_payload(loaded, dev, dt)
    assert meta["lifetime_step"] == 0
    assert torch.equal(c2.position, st.cells.position)
    assert torch.equal(c2.hidden, st.cells.hidden)
    assert torch.equal(c2.region_id, st.cells.region_id)
    assert torch.equal(s2.source, st.synapses.source)
    assert torch.equal(s2.weight, st.synapses.weight)
