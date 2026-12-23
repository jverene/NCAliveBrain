import torch

from ncalive_brain.config import load_config, apply_overrides
from ncalive_brain.geometry import BrainVolume
from ncalive_brain.rng import RngBundle
from ncalive_brain.runtime import BrainRuntime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_regional_modulation_in_shared_rule_changes_update_by_region():
    cfg = load_config(ROOT / "configs/regional.yaml")
    rt = BrainRuntime(cfg)
    eng = rt.activity_engine
    n = 50
    h = torch.randn(n, cfg.state.hidden_channels)
    act = torch.randn(n) * 0.5
    gm = torch.zeros(n, cfg.state.hidden_channels)
    sm = torch.randn(n)
    sens = torch.randn(n, cfg.state.sensory_channels) * 0.3
    ib = torch.zeros(n, cfg.state.hidden_channels)
    ds = torch.zeros(n, cfg.state.development_channels)
    ct = torch.zeros(n, dtype=torch.long)
    outs = []
    with torch.no_grad():
        for r in range(len(cfg.geometry.region_names)):
            reg = torch.full((n,), r, dtype=torch.long)
            ht, _, _, _ = eng.rule(h, act, gm, sm, sens, reg, ct, ds, ib)
            outs.append(ht)
    # Different regions must produce different target hidden states under identical non-region inputs
    diffs = [(outs[0] - outs[i]).abs().max().item() for i in range(1, len(outs))]
    assert min(diffs) > 1e-3, f"regional embeddings had no effect on shared rule: {diffs}"


def test_regional_projection_forbidden_pairs_respected_by_initial_and_long_range_rewiring():
    cfg = load_config(ROOT / "configs/regional.yaml")
    # Test with default mixed local + long-range pools (cross-region zeros forbid both)
    rt = BrainRuntime(cfg)
    src, dst = rt.state.synapses.source, rt.state.synapses.target
    reg = rt.state.cells.region_id
    init_forbidden_07 = int(((reg[src] == 0) & (reg[dst] == 7)).sum())
    init_forbidden_16 = int(((reg[src] == 1) & (reg[dst] == 6)).sum())
    assert init_forbidden_07 == 0 and init_forbidden_16 == 0

    rt.step(600)
    rt.state.validate(rt.cfg)
    src, dst = rt.state.synapses.source, rt.state.synapses.target
    assert int(((reg[src] == 0) & (reg[dst] == 7)).sum()) == 0
    assert int(((reg[src] == 1) & (reg[dst] == 6)).sum()) == 0

    # Pure long-range pool also respects projection weights (and local=False)
    cfg_pure = apply_overrides(load_config(ROOT / "configs/regional.yaml"), {"structural": {"local_fraction": 0.0}, "seed": 77})
    rt2 = BrainRuntime(cfg_pure)
    rt2.step(300)
    src2, dst2 = rt2.state.synapses.source, rt2.state.synapses.target
    reg2 = rt2.state.cells.region_id
    assert int(((reg2[src2] == 0) & (reg2[dst2] == 7)).sum()) == 0
    assert int(((reg2[src2] == 1) & (reg2[dst2] == 6)).sum()) == 0

    m = rt.metrics.latest
    assert len(m["cells_by_region"]) == len(cfg.geometry.region_names)
    assert len(m["synapses_by_region_pair"]) == len(cfg.geometry.region_names) ** 2
    assert len(m["regional_activity"]) == len(cfg.geometry.region_names)


def test_grown_mode_full_runtime_matures_without_reinitialization_then_learns():
    cfg = load_config(ROOT / "configs/grown_scaffold.yaml")
    cfg = apply_overrides(cfg, {"development": {"target_cells": 400, "min_development_steps": 120}, "budgets": {"max_cells": 450, "max_synapses": 20000}})
    rt = BrainRuntime(cfg)
    vol = BrainVolume(cfg.geometry.volume)

    start_alloc = rt.state.cells.n_allocated
    while rt.state.phase != "mature" and rt.lifetime_step < 2000:
        rt.step(20)
        alive = rt.state.cells.alive[: rt.state.cells.n_allocated]
        assert vol.contains_np(rt.state.cells.position[: rt.state.cells.n_allocated][alive].detach().numpy()).all()

    assert rt.state.phase == "mature"
    assert rt.state.cells.n_allocated > start_alloc
    pos_at_mature = rt.state.cells.position.clone()
    alloc_at_mature = rt.state.cells.n_allocated
    step_at_mature = rt.lifetime_step
    syn_keys_before = set(zip(rt.state.synapses.source.tolist(), rt.state.synapses.target.tolist()))

    # Select task on mature population without resetting lifetime or brain
    res = rt.apply_command({"type": "select_task", "name": "delayed_xor"})
    assert res["ok"] and rt.lifetime_step == step_at_mature
    rt.step(300)
    assert torch.equal(rt.state.cells.position, pos_at_mature), "positions changed after maturation"
    assert rt.state.cells.n_allocated == alloc_at_mature, "cell slots grew after maturation"
    assert rt.lifetime_step == step_at_mature + 300
    syn_keys_after = set(zip(rt.state.synapses.source.tolist(), rt.state.synapses.target.tolist()))
    overlap = len(syn_keys_before & syn_keys_after) / max(1, len(syn_keys_before))
    assert overlap > 0.3, f"developed connectome mostly replaced rather than continued: overlap={overlap}"
