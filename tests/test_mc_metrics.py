"""Unit tests for circuit/motif metrics and spatial degree-preserving nulls."""

from __future__ import annotations

import numpy as np

from ncalive_brain.microcircuit.metrics import (
    adjacency_from_edges,
    distance_binned_degree_preserving_swaps,
    erdos_renyi_adjacency,
    population_band_power_fractions,
    spike_train_statistics,
    structural_network_stats,
    summarize_against_nulls,
)


def test_exact_motif_and_reciprocity_counts_on_hand_built_graphs():
    # Single transitive triangle 0->1, 0->2, 1->2
    s = np.array([0, 0, 1])
    d = np.array([1, 2, 2])
    st = structural_network_stats(s, d, adj=adjacency_from_edges(s, d, 3))
    assert st["transitive_triangles"] == 1.0
    assert st["chain3_no_shortcut"] == 0.0
    assert st["cycles_3"] == 0.0
    assert st["mutual_dyads"] == 0.0

    # Simple chain 0->1, 1->2 (plus disconnected node 3 -> k_und<2 handled)
    s2 = np.array([0, 1])
    d2 = np.array([1, 2])
    st2 = structural_network_stats(s2, d2, adj=adjacency_from_edges(s2, d2, 4))
    assert st2["chain3_no_shortcut"] == 1.0
    assert st2["transitive_triangles"] == 0.0

    # Directed 3-cycle 0->1, 1->2, 2->0
    s3 = np.array([0, 1, 2])
    d3 = np.array([1, 2, 0])
    st3 = structural_network_stats(s3, d3, adj=adjacency_from_edges(s3, d3, 3))
    assert st3["cycles_3"] == 1.0
    assert st3["transitive_triangles"] == 0.0

    # Reciprocal pair 0<->1 plus self-isolated node 2
    s4 = np.array([0, 1])
    d4 = np.array([1, 0])
    st4 = structural_network_stats(s4, d4, adj=adjacency_from_edges(s4, d4, 3))
    assert st4["mutual_dyads"] == 1.0
    assert st4["reciprocity_frac_edges"] == 1.0
    assert st4["chain3_no_shortcut"] == 0.0


def test_spatial_degree_preserving_swaps_preserve_degrees_bins_and_simple_graph():
    rng = np.random.default_rng(42)
    n = 150
    pos = rng.normal(size=(n, 3)) * 120.0
    src_list, dst_list = [], []
    seen = set()
    # Local clustered graph: higher reciprocity due to shared neighbourhoods
    for i in range(n):
        d2 = np.sum((pos - pos[i]) ** 2, axis=1)
        w = np.exp(-d2 / (2.0 * 80.0 ** 2))
        w[i] = 0.0
        for _ in range(8):
            j = int(rng.choice(n, p=w / w.sum()))
            if j != i and (i, j) not in seen:
                seen.add((i, j))
                src_list.append(i)
                dst_list.append(j)
    s = np.array(src_list)
    d = np.array(dst_list)
    positions = pos

    bw = 50.0
    s_sw, d_sw, info = distance_binned_degree_preserving_swaps(
        s, d, positions, n_swap_attempts=50000, rng=np.random.default_rng(7), bin_width_um=bw
    )
    assert info["accepted_swaps"] > 200
    in_b = np.bincount(d, minlength=n)
    in_a = np.bincount(d_sw, minlength=n)
    out_b = np.bincount(s, minlength=n)
    out_a = np.bincount(s_sw, minlength=n)
    assert np.array_equal(in_b, in_a)
    assert np.array_equal(out_b, out_a)
    assert np.all(s_sw != d_sw)
    keys_after = set((int(a), int(b)) for a, b in zip(s_sw.tolist(), d_sw.tolist()))
    assert len(keys_after) == len(s)

    # Distance-bin histogram preserved exactly under per-slot bin-preserving swaps
    len0 = np.linalg.norm(pos[s] - pos[d], axis=1)
    len1 = np.linalg.norm(pos[s_sw] - pos[d_sw], axis=1)
    h0 = np.bincount(np.floor(len0 / bw).astype(int))
    h1 = np.bincount(np.floor(len1 / bw).astype(int))
    assert np.array_equal(h0, h1)

    er = erdos_renyi_adjacency(n, len(s), np.random.default_rng(11))
    assert float(er.sum()) == float(len(s))
    assert np.all(np.diag(er) == 0.0)


def test_motif_enrichment_spatial_null_differs_from_er_and_summarize():
    # Create clustered spatial network with geometry-induced reciprocity above ER
    rng = np.random.default_rng(3)
    n = 120
    pos = rng.uniform(-200, 200, size=(n, 3))
    src, dst = [], []
    for i in range(n):
        for j in range(n):
            if i != j and np.linalg.norm(pos[i] - pos[j]) < 55.0 and rng.random() < 0.25:
                src.append(i)
                dst.append(j)
    src = np.array(src)
    dst = np.array(dst)
    obs = structural_network_stats(src, dst, pos)
    n_sw = 12
    sp_nulls = []
    er_nulls = []
    for k in range(n_sw):
        s1, d1, _ = distance_binned_degree_preserving_swaps(src, dst, pos, len(src) * 20, np.random.default_rng(100 + k), bin_width_um=25.0)
        sp_nulls.append(structural_network_stats(s1, d1, pos))
        er_a = erdos_renyi_adjacency(n, len(src), np.random.default_rng(500 + k))
        er_s, er_d = np.nonzero(er_a)
        er_nulls.append(structural_network_stats(er_s, er_d, None, adj=er_a))
    assert np.mean([x["mean_in_degree"] for x in sp_nulls]) == obs["mean_in_degree"]
    sp_rec = float(np.mean([x["reciprocity_frac_edges"] for x in sp_nulls]))
    er_rec = float(np.mean([x["reciprocity_frac_edges"] for x in er_nulls]))
    assert sp_rec > er_rec + 0.02, f"expected spatial null reciprocity > ER null: {sp_rec} vs {er_rec}"

    summ = summarize_against_nulls(obs, sp_nulls)
    assert "reciprocity_frac_edges" in summ and summ["reciprocity_frac_edges"]["n_null"] == n_sw


def test_spike_stats_and_band_power():
    rng = np.random.default_rng(5)
    T = 4000
    dt = 1.0
    rate_hz = 8.0
    spk = (rng.random((T, 100)) < rate_hz * dt / 1000.0).astype(np.float32)
    st = spike_train_statistics(spk, dt_ms=dt)
    assert abs(st["all"]["mean_rate_hz"] - rate_hz) < 1.0
    assert st["all"]["isi_cv_mean"] is not None and 0.7 < st["all"]["isi_cv_mean"] < 1.3

    t_ms = np.arange(T) * dt
    mod_rate = 5.0 + 5.0 * np.sin(2.0 * np.pi * 20.0 * t_ms / 1000.0)  # 20 Hz modulation in beta band
    mod_spk = (rng.random((T, 400)) < (mod_rate[:, None] * dt / 1000.0)).astype(np.float32)
    # Narrowband SNR test: narrow band around 20 Hz line vs equal-width sidebands (wideband shot noise is broadband)
    bp = population_band_power_fractions(
        mod_spk, dt_ms=dt, bands={"center": (19.0, 21.0), "low_side": (4.0, 6.0), "high_side": (40.0, 42.0)}
    )
    assert bp["center"] > 0.3 and bp["center"] > 5.0 * max(bp["low_side"], bp["high_side"])
