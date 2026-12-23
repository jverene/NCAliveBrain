import torch

from ncalive_brain.activity import ActivityEngine
from ncalive_brain.config import BrainConfig
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state


def _small_setup(n=30, **overrides):
    base = {
        "seed": 5,
        "geometry": {"num_cells": n, "geometric_radius": 0.25, "initial_synapses_per_cell": 0},
        "activity": {"noise_std": 0.0, "geom_hidden_gain": 0.0, "geom_act_gain": 0.0, "input_bias_gain": 0.0},
    }

    def merge(d, u):
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                merge(d[k], v)
            else:
                d[k] = v
        return d

    cfg = BrainConfig.from_dict(merge(base, overrides))
    dev = torch.device("cpu")
    dt = torch.float32
    st, si, _ = build_fixed_organism_state(cfg, dev, dt, RngBundle(cfg.seed))
    eng = ActivityEngine(cfg, dev, dt)
    eng.refresh_topology_scales(st.synapses, cfg)
    gidx, _ = __import__("ncalive_brain.scaffold", fromlist=["compute_geometric_graph"]).compute_geometric_graph(
        cfg, st.cells, si, 1, dev, dt
    )
    gmean = eng.compute_mean_geom_edge_feat(st.cells.position, gidx, st.cells.n_allocated)
    st.cells.activation.zero_()
    st.cells.hidden.zero_()
    return cfg, st, eng, gidx, gmean


def _syn(cfg, pairs, weights, device="cpu"):
    from ncalive_brain.state import SynapseState

    n = cfg.budgets.max_cells
    src = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    tgt = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    w = torch.tensor(weights, dtype=torch.float32)
    return SynapseState(
        source=src,
        target=tgt,
        weight=w,
        delay=torch.zeros(len(pairs), dtype=torch.long),
        age=torch.zeros(len(pairs), dtype=torch.long),
        eligibility=torch.zeros(len(pairs), dtype=torch.float32),
        last_active=torch.zeros(len(pairs), dtype=torch.float32),
        structural_strength=torch.ones(len(pairs), dtype=torch.float32),
        birth_step=torch.zeros(len(pairs), dtype=torch.long),
    )


def _run_steps(cfg, st, eng, gidx, gmean, syn, n_steps, stim=None, delay_buffer=None):
    rng = RngBundle(123)
    sens = torch.zeros((st.cells.max_cells, cfg.state.sensory_channels))
    out = []
    with torch.no_grad():
        for s in range(1, n_steps + 1):
            ext = torch.zeros(st.cells.max_cells)
            if stim is not None and s in stim:
                for cid, val in stim[s].items():
                    ext[cid] = val
            res = eng.fast_step(st.cells, syn, gidx, gmean, sens, ext, delay_buffer, s, rng)
            st.cells.hidden = res["hidden"]
            st.cells.activation = res["activation"]
            st.cells.alpha = res["alpha"]
            delay_buffer = res["delay_buffer"]
            out.append(st.cells.activation.detach().clone())
    return out, delay_buffer


def test_signals_travel_only_over_synapses_not_geometric_proximity():
    cfg, st, eng, gidx, gmean = _small_setup(n=60, geometry={"geometric_radius": 0.35})
    gidx, _ = __import__("ncalive_brain.scaffold", fromlist=["compute_geometric_graph"]).compute_geometric_graph(
        cfg, st.cells, __import__("ncalive_brain.spatial_index", fromlist=["SpatialIndex"]).SpatialIndex(0.35, 24), 99, torch.device("cpu"), torch.float32
    )
    # Find target cell c1 with >=2 incoming geometric neighbours
    dst_all = gidx[1]
    counts = torch.bincount(dst_all, minlength=60)
    c1 = int(torch.nonzero(counts >= 2)[0].item())
    neigh = gidx[0, dst_all == c1].tolist()
    c0, c2 = int(neigh[0]), int(neigh[1])
    # Only synapse c0 -> c1 exists. c2 is a geometric neighbour of c1 (and likely c0)
    # but has NO incoming synapse at all.
    syn = _syn(cfg, [(c0, c1)], [3.0])
    eng.refresh_topology_scales(syn, cfg)
    assert int((syn.target == c2).sum()) == 0
    acts, _ = _run_steps(cfg, st, eng, gidx, gmean, syn, 8, stim={1: {c0: 8.0}, 2: {c0: 8.0}, 3: {c0: 8.0}})
    final = acts[-1]
    assert abs(float(final[c1])) > 0.05, f"target did not receive synaptic signal: {final[c1]}"
    assert abs(float(final[c2])) < 1e-6, f"geometric-only neighbour got signal without synapse: {final[c2]}"


def test_two_hop_propagation_and_alpha_gating():
    cfg, st, eng, gidx, gmean = _small_setup(n=10)
    syn = _syn(cfg, [(0, 1), (1, 2)], [3.0, 3.0])
    eng.refresh_topology_scales(syn, cfg)

    # Direct unit check of alpha participation gating on presynaptic transmission
    act_vec = torch.zeros(st.cells.max_cells)
    act_vec[0] = 1.0
    alpha_one = torch.ones(st.cells.max_cells)
    alpha_zero = torch.ones(st.cells.max_cells)
    alpha_zero[0] = 0.0
    m_with = eng.synaptic_message(act_vec, alpha_one, syn, None, 1, st.cells.max_cells)
    m_without = eng.synaptic_message(act_vec, alpha_zero, syn, None, 1, st.cells.max_cells)
    assert float(m_with[1]) > 0.5
    assert float(m_without[1]) == 0.0

    # Chain 0 -> 1 -> 2 propagates across two synapses (no direct 0 -> 2 edge)
    acts, _ = _run_steps(cfg, st, eng, gidx, gmean, syn, 8, stim={1: {0: 6.0}, 2: {0: 6.0}, 3: {0: 6.0}})
    assert abs(float(acts[-1][1])) > 0.05
    assert abs(float(acts[-1][2])) > 0.005


def test_delay_ring_buffer_exact_off_by_one():
    cfg, st, eng, gidx, gmean = _small_setup(n=8, activity={"max_delay": 4})
    syn = _syn(cfg, [(0, 1)], [5.0])
    syn.delay = torch.tensor([3], dtype=torch.long)
    eng.refresh_topology_scales(syn, cfg)
    L = cfg.activity.max_delay + 1
    dbuf = torch.zeros((L, st.cells.max_cells))
    rng = RngBundle(99)
    sens = torch.zeros((st.cells.max_cells, cfg.state.sensory_channels))
    st.cells.activation[0] = 0.0
    observed = []
    with torch.no_grad():
        for s in range(1, 7):
            ext = torch.zeros(st.cells.max_cells)
            if s == 1:
                ext[0] = 20.0
            res = eng.fast_step(st.cells, syn, gidx, gmean, sens, ext, dbuf, s, rng)
            st.cells.activation = res["activation"]
            st.cells.hidden = res["hidden"]
            st.cells.alpha = res["alpha"]
            dbuf = res["delay_buffer"]
            observed.append(float(st.cells.activation[1].item()))
    # pulse written into buffer at step 1; target reads hist at (s - 3) == 1 -> step 4
    assert max(abs(x) for x in observed[:3]) < 1e-6, observed
    assert abs(observed[3]) > 1e-3, observed


def test_hidden_activation_alpha_bounds_and_detach():
    cfg, st, eng, gidx, gmean = _small_setup(n=200, geometry={"num_cells": 200, "initial_synapses_per_cell": 12})
    syn = st.synapses
    st.cells.hidden.requires_grad_(True)
    rng = RngBundle(7)
    sens = torch.zeros((st.cells.max_cells, cfg.state.sensory_channels))
    for s in range(1, 30):
        ext = rng.randn((st.cells.max_cells,), torch.device("cpu"), torch.float32) * 3.0
        res = eng.fast_step(st.cells, syn, gidx, gmean, sens, ext, None, s, rng)
        st.cells.hidden = res["hidden"]
        st.cells.activation = res["activation"]
        st.cells.alpha = res["alpha"]
    assert float(st.cells.hidden[:200].detach().abs().max()) <= 1.0 + 1e-5
    assert float(st.cells.activation[:200].detach().abs().max()) <= 1.0 + 1e-5
    assert float(st.cells.alpha[:200].detach().min()) >= 0.0 and float(st.cells.alpha[:200].detach().max()) <= 1.0
    loss = st.cells.activation[:200].pow(2).mean() + st.cells.hidden[:200].pow(2).mean()
    loss.backward()
    assert eng.rule.mlp[0].weight.grad is not None
    vals_before = st.cells.hidden.detach().clone()
    st.cells.detach()
    assert torch.equal(st.cells.hidden, vals_before)


def test_cpu_deterministic_given_seed():
    cfg, st1, eng1, gidx, gmean = _small_setup(n=100, geometry={"num_cells": 100, "initial_synapses_per_cell": 10})
    _, st2, _, _, gmean2 = _small_setup(n=100, geometry={"num_cells": 100, "initial_synapses_per_cell": 10})
    _run_steps(cfg, st1, eng1, gidx, gmean, st1.synapses, 10)
    _run_steps(cfg, st2, eng1, gidx, gmean2, st2.synapses, 10)
    assert torch.equal(st1.cells.hidden, st2.cells.hidden)
    assert torch.equal(st1.cells.activation, st2.cells.activation)
