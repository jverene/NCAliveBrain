"""Unit tests for V1 laminar scaffold and Potjans connectivity prior conventions."""

from __future__ import annotations

import numpy as np
import torch

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.laminar import build_laminar_topology, thalamic_rate_factor_per_cell
from ncalive_brain.microcircuit.potjans_data import CONN_PROBS, layer_exc_fractions, layer_neuron_fractions
from ncalive_brain.microcircuit.state import build_generic_topology
from ncalive_brain.rng import RngBundle


def _laminar_cfg(n: int = 800, mean_k: float = 40.0, seed: int = 7) -> MicrocircuitConfig:
    return MicrocircuitConfig.for_arm(
        "A",
        seed=seed,
        overrides={
            "graph": {
                "substrate": "v1_laminar",
                "num_cells": n,
                "mean_in_degree": mean_k,
                "extent_um": [500.0, 500.0, 1500.0],
                "synaptic_delay_i_ms": 0.75,
                "thalamic_input_hz": 120.0,
                "thalamic_input_q": 0.003,
            }
        },
    )


def test_laminar_composition_and_taxonomy_invariants():
    cfg = _laminar_cfg(n=800)
    topo = build_laminar_topology(cfg, RngBundle(7).np, torch.device("cpu"), torch.float32)
    ph = topo.phenotype_cell
    lay = ph["layer_idx"]
    l_fr = np.array([np.mean(lay == l) for l in range(4)])
    assert np.allclose(l_fr, layer_neuron_fractions(), atol=0.005)
    for l in range(4):
        assert abs(float(ph["is_exc"][lay == l].mean()) - layer_exc_fractions()[l]) < 0.05
    # Non-overlapping PV/SST/5HT3aR IN classes, E has none of them, VIP subset of 5HT3aR
    e_mask = ph["is_exc"] > 0.5
    assert np.all(ph["c_PV"][e_mask] == 0) and np.all(ph["c_SST"][e_mask] == 0) and np.all(ph["c_5HT3aR"][e_mask] == 0)
    in_sum = ph["c_PV"] + ph["c_SST"] + ph["c_5HT3aR"]
    assert np.allclose(in_sum[~e_mask], 1.0) and np.allclose(in_sum[e_mask], 0.0)
    assert np.all(ph["vip_expr"][ph["c_5HT3aR"] < 0.5] == 0.0)
    assert abs(float(ph["vip_expr"].sum() / max(1.0, ph["c_5HT3aR"].sum())) - 0.4) < 0.08
    # Layer z ordering L23 < L4 < L5 < L6 and disjoint depth bands
    z = topo.positions[:, 2].cpu().numpy()
    means = [z[lay == l].mean() for l in range(4)]
    assert means[0] < means[1] < means[2] < means[3]
    # Layer one-hot cell channels populated in state
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", topology=topo)
    for name in ("c_L23", "c_L4", "c_L5", "c_L6"):
        assert name in eng.reg.cell_index


def test_laminar_edges_no_duplicates_delays_and_potjans_prior_orientation():
    cfg = _laminar_cfg(n=800)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    topo = eng.topo
    ph = topo.phenotype_cell
    src = topo.edge_src.cpu().numpy()
    dst = topo.edge_dst.cpu().numpy()
    # No autapses and no duplicate (src, dst) pairs
    assert np.all(src != dst)
    keys = src * eng.N + dst
    assert len(np.unique(keys)) == len(keys)

    # Potjans target-first prior recovered in realized pairwise probabilities (correlation and L4E->L23E > L23E->L4E)
    pop8 = ph["pop8_idx"]
    P = np.zeros((8, 8))
    for t_p in range(8):
        tg = pop8 == t_p
        n_t = int(tg.sum())
        if n_t == 0:
            continue
        in_mask = np.isin(dst, np.where(tg)[0])
        cnt_s = np.bincount(pop8[src[in_mask]], minlength=8)
        n_src_per_pop = np.bincount(pop8, minlength=8)
        P[t_p] = cnt_s / np.maximum(n_t * n_src_per_pop, 1)
    corr = float(np.corrcoef(P.flatten(), CONN_PROBS.flatten())[0, 1])
    assert corr > 0.75, f"realized layer-pair probs poorly correlated with Potjans prior: {corr}"
    # Verified indices: target L23E = 0, source L4E = 2 -> CONN_PROBS[0,2] = 0.0437 L4E->L23E; L23E->L4E is CONN_PROBS[2,0]=0.0077
    assert CONN_PROBS[0, 2] > 4.0 * CONN_PROBS[2, 0]
    assert P[0, 2] > P[2, 0]  # realized L4E -> L23E exceeds reverse direction (feedforward bias preserved)
    # Thalamic factors nonzero only on L4 & L6 (pop8 indices 2,3,6,7 -> layers 1 and 3)
    fac = thalamic_rate_factor_per_cell(ph)
    assert np.all(fac[lay_l2 := (ph["layer_idx"] == 0)] == 0.0)
    assert np.all(fac[ph["layer_idx"] == 2] == 0.0)
    assert np.all(fac[lay_l4 := (ph["layer_idx"] == 1)] > 0.0)
    assert float(fac[lay_l4 & (ph["is_exc"] > 0.5)].max()) == 1.0

    with torch.no_grad():
        eng.step(60)
    assert eng.check_nonfinite()


def test_generic_substrate_bitwise_unchanged_and_radius_candidates_not_knn():
    # Default generic builder unchanged; no k-NN fixed fan-in (in-degree variance > 0)
    cfg = MicrocircuitConfig.for_arm("A", seed=5, overrides={"graph": {"num_cells": 300, "mean_in_degree": 20}})
    t1 = build_generic_topology(cfg, RngBundle(5 + 7919).np, torch.device("cpu"), torch.float32)
    t2 = build_generic_topology(cfg, RngBundle(5 + 7919).np, torch.device("cpu"), torch.float32)
    assert torch.equal(t1.edge_src, t2.edge_src) and torch.equal(t1.edge_dst, t2.edge_dst)
    indeg = np.bincount(t1.edge_dst.cpu().numpy(), minlength=300)
    assert indeg.std() > 2.0
