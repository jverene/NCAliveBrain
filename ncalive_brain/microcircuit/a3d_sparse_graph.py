"""Sparse CSR motif, null-model, community, and co-activity helpers for A3D Step 5.

Never allocates an N x N dense matrix on the full N=4,000 graph. Dense pairwise matrices
are permitted ONLY on the small fixed sampled co-activity panel (`m <= 600`, < 0.5*N of
N=4,000 so `assert_no_dense_node_pair_tensors(..., n_cells=4000)` passes by construction).
Reuse `metrics.distance_binned_degree_preserving_swaps` (pure edge-list) and
`metrics.summarize_against_nulls` (pure dicts). Never use ER nulls alone (rule 11).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from ncalive_brain.microcircuit import metrics


def csr_directed_binary(src: np.ndarray, dst: np.ndarray, n: int) -> sp.csr_matrix:
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    a = sp.csr_matrix((np.ones(s.size, dtype=np.float64), (s, d)), shape=(int(n), int(n)))
    a.sum_duplicates()
    return a


def undirected_binary_csr(src: np.ndarray, dst: np.ndarray, n: int) -> sp.csr_matrix:
    a = csr_directed_binary(src, dst, n)
    u = a.maximum(a.T).tocsr()
    u.setdiag(0.0)
    u.eliminate_zeros()
    u.sort_indices()
    return u


def sparse_motif_stats(
    src: np.ndarray,
    dst: np.ndarray,
    positions: np.ndarray | None = None,
    n: int | None = None,
) -> dict[str, Any]:
    """Exact CSR equivalent of metrics.structural_network_stats without dense [N, N] arrays.

    Matches metrics.py formulas:
      mutual_dyads = sum(A * A.T) / 2
      transitive_tri = sum((A@A) * A)
      paths_len2 = sum(A@A)
      chain3 = paths_len2 - 2*mutual_dyads - transitive_tri
      cyc3 = trace((A@A) @ A) / 3 = sum((A@A) * A.T) / 3
      U = max(A, A.T) diag 0; tri_per_node = sum((U@U) * U, axis=1)/2; local C as metrics.
    """
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    if n is None:
        n = int(max(int(s.max(initial=0)), int(d.max(initial=0))) + 1)
    n = int(n)
    a = csr_directed_binary(s, d, n)
    # Duplicate check via CSR values (a.data == 1 iff no parallel duplicates).
    if a.data.size and not bool(np.all(a.data == 1.0)):
        raise ValueError("duplicate edges found when building sparse_motif_stats CSR")
    e_count = int(a.nnz)
    in_deg = np.asarray(a.sum(axis=0), dtype=np.float64).ravel()
    out_deg = np.asarray(a.sum(axis=1), dtype=np.float64).ravel()

    mutual_dyads = float(a.multiply(a.T).sum() / 2.0)
    a2 = (a @ a).tocsr()
    transitive_tri = float(a2.multiply(a).sum())
    paths_len2 = float(a2.sum())
    chain3 = float(paths_len2 - 2.0 * mutual_dyads - transitive_tri)
    cyc3 = float(a2.multiply(a.T).sum() / 3.0)
    del a2

    u = a.maximum(a.T).tocsr()
    u.setdiag(0.0)
    u.eliminate_zeros()
    k_und = np.asarray(u.sum(axis=1), dtype=np.float64).ravel()
    u2 = (u @ u).tocsr()
    tri_per_node = np.asarray(u2.multiply(u).sum(axis=1), dtype=np.float64).ravel() / 2.0
    del u2
    denom_c = np.maximum(k_und * (k_und - 1.0) / 2.0, 1.0)
    clust = np.where(k_und >= 2.0, tri_per_node / denom_c, 0.0)
    mean_clust = float(clust.mean()) if n > 0 else 0.0

    out: dict[str, Any] = {
        "N": n,
        "E": e_count,
        "mean_in_degree": float(in_deg.mean()) if n else 0.0,
        "in_degree_std": float(in_deg.std()) if n else 0.0,
        "out_degree_std": float(out_deg.std()) if n else 0.0,
        "reciprocity_frac_edges": float((2.0 * mutual_dyads) / max(1, e_count)),
        "mutual_dyads": float(mutual_dyads),
        "mean_local_clustering_undirected": mean_clust,
        "transitive_triangles": float(transitive_tri),
        "chain3_no_shortcut": float(chain3),
        "cycles_3": float(cyc3),
    }
    if positions is not None and e_count > 0:
        pos = np.asarray(positions, dtype=np.float64)
        diff = pos[s] - pos[d]
        lengths = np.linalg.norm(diff, axis=1)
        lat_lengths = np.sqrt(np.sum(diff[:, :2] * diff[:, :2], axis=1))
        out["length_mean_um"] = float(lengths.mean())
        out["length_median_um"] = float(np.median(lengths))
        out["length_p90_um"] = float(np.percentile(lengths, 90))
        out["lateral_length_mean_um"] = float(lat_lengths.mean())
    return out


def erdos_renyi_edges(n: int, m_target: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Pure edge-list Erdos-Renyi G(n, m) with exact m unique directed non-autapse edges (no dense matrix)."""
    n_i = int(n)
    m = min(int(m_target), int(n_i * (n_i - 1)))
    s = np.zeros(m, dtype=np.int64)
    d = np.zeros(m, dtype=np.int64)
    pair_set: set[int] = set()
    nn = int(n_i)
    i = 0
    while i < m:
        cand_s = rng.integers(0, n_i, size=(m - i) * 2 + 64).tolist()
        cand_d = rng.integers(0, n_i, size=(m - i) * 2 + 64).tolist()
        for a, b in zip(cand_s, cand_d):
            if a == b:
                continue
            k = int(a) * nn + int(b)
            if k in pair_set:
                continue
            pair_set.add(k)
            s[i] = int(a)
            d[i] = int(b)
            i += 1
            if i >= m:
                break
    del pair_set
    info = {
        "family": "erdos_renyi_G_N_M_exact_M",
        "M": int(m),
        "exact_M": bool(s.size == m and np.unique(s * nn + d).size == m),
        "no_autapses": bool(np.all(s != d)),
    }
    return s, d, info


def spatial_degree_preserving_null_edges(
    src: np.ndarray,
    dst: np.ndarray,
    positions: np.ndarray,
    n_swap_attempts: int,
    rng: np.random.Generator,
    bin_width_um: float = 50.0,
    enforce_each_edge_bin_preserved: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Distance-binned double-edge-swap null reusing metrics.py + full invariant verification."""
    n = int(positions.shape[0])
    s, d, info = metrics.distance_binned_degree_preserving_swaps(
        np.asarray(src, dtype=np.int64),
        np.asarray(dst, dtype=np.int64),
        np.asarray(positions, dtype=np.float64),
        int(n_swap_attempts),
        rng,
        bin_width_um=float(bin_width_um),
        enforce_each_edge_bin_preserved=bool(enforce_each_edge_bin_preserved),
    )
    s0 = np.asarray(src, dtype=np.int64)
    d0 = np.asarray(dst, dtype=np.int64)
    out_deg_same = bool(np.array_equal(np.bincount(s, minlength=n), np.bincount(s0, minlength=n)))
    in_deg_same = bool(np.array_equal(np.bincount(d, minlength=n), np.bincount(d0, minlength=n)))
    no_aut = bool(np.all(s != d))
    keys = s.astype(np.int64) * np.int64(n) + d.astype(np.int64)
    no_dup = bool(np.unique(keys).size == keys.size)
    bw = float(bin_width_um)
    l0 = np.linalg.norm(np.asarray(positions, dtype=np.float64)[s0] - np.asarray(positions, dtype=np.float64)[d0], axis=1)
    l1 = np.linalg.norm(np.asarray(positions, dtype=np.float64)[s] - np.asarray(positions, dtype=np.float64)[d], axis=1)
    bins_same = bool(np.array_equal(np.floor(l0 / bw), np.floor(l1 / bw))) if enforce_each_edge_bin_preserved else True
    info2 = dict(info)
    info2.update(
        {
            "family": "spatial_distance_binned_degree_preserving_swaps",
            "out_degree_preserved_exact": out_deg_same,
            "in_degree_preserved_exact": in_deg_same,
            "edge_distance_bins_preserved_exact": bins_same,
            "no_autapses": no_aut,
            "no_duplicate_pairs": no_dup,
            "all_null_invariants_ok": bool(out_deg_same and in_deg_same and bins_same and no_aut and no_dup and s.size == s0.size),
        }
    )
    return s, d, info2


def label_propagation_undirected(
    u: sp.csr_matrix,
    max_iter: int = 50,
    weighted: bool = False,
    initial_labels: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic asynchronous Gauss-Seidel label propagation on symmetric undirected CSR `u`.

    Node update order is fixed `0..N-1`; ties broken by smallest label (np.argmax first maximum).
    Cycle detection records period-2 or general periodic oscillations honestly (`converged` flag).
    """
    u_c = u.tocsr()
    u_c.sort_indices()
    n = int(u_c.shape[0])
    labels = np.arange(n, dtype=np.int64) if initial_labels is None else np.asarray(initial_labels, dtype=np.int64).copy()
    indptr = u_c.indptr
    indices = u_c.indices
    data = u_c.data.astype(np.float64) if weighted else None
    seen_states: dict[bytes, int] = {}
    converged = False
    periodic = False
    it_done = 0
    n_changed = -1
    for it in range(int(max_iter)):
        state_b = labels.tobytes()
        if state_b in seen_states:
            periodic = True
            break
        seen_states[state_b] = it
        n_changed = 0
        for i in range(n):
            lo = int(indptr[i])
            hi = int(indptr[i + 1])
            if hi <= lo:
                continue
            nb = indices[lo:hi]
            nbl = labels[nb]
            if weighted:
                bc = np.bincount(nbl, weights=data[lo:hi])
            else:
                bc = np.bincount(nbl)
            best = int(np.argmax(bc))
            if best != int(labels[i]):
                labels[i] = best
                n_changed += 1
        it_done = it + 1
        if n_changed == 0:
            converged = True
            break
    uniq, labels_norm = np.unique(labels, return_inverse=True)
    labels_out = labels_norm.astype(np.int64)
    info = {
        "n_iterations_run": int(it_done),
        "converged_no_change": bool(converged),
        "periodic_cycle_detected": bool(periodic),
        "last_n_changed_labels": int(max(0, n_changed)),
        "n_communities": int(uniq.size),
        "max_iter": int(max_iter),
        "weighted": bool(weighted),
        "rule": "asynchronous Gauss-Seidel labels in node order 0..N-1, tie-break smallest label",
    }
    return labels_out, info


def modularity_undirected(u: sp.csr_matrix, labels: np.ndarray) -> float:
    """Exact undirected modularity Q = sum_c (L_c / 2M - (K_c / 2M)^2) via O(E) bincounts."""
    u_c = u.tocsr()
    rows = np.repeat(np.arange(int(u_c.shape[0]), dtype=np.int64), np.diff(u_c.indptr))
    cols = u_c.indices.astype(np.int64)
    w = u_c.data.astype(np.float64)
    lbl = np.asarray(labels, dtype=np.int64).reshape(-1)
    k_comm = int(lbl.max()) + 1 if lbl.size else 0
    if k_comm == 0:
        return 0.0
    two_m = float(w.sum())
    if two_m <= 0.0:
        return 0.0
    same = lbl[rows] == lbl[cols]
    l_by_c = np.bincount(lbl[rows[same]], weights=w[same], minlength=k_comm)
    deg_row = np.asarray(u_c.sum(axis=1), dtype=np.float64).ravel()
    k_by_c = np.bincount(lbl, weights=deg_row, minlength=k_comm)
    q = np.sum(l_by_c / two_m - np.square(k_by_c / two_m))
    return float(q)


def community_size_stats(labels: np.ndarray) -> dict[str, Any]:
    lbl = np.asarray(labels, dtype=np.int64).reshape(-1)
    if lbl.size == 0:
        return {"n_communities": 0, "mean_size": 0.0, "min_size": 0, "max_size": 0, "singleton_fraction": 0.0}
    sizes = np.bincount(lbl)
    return {
        "n_communities": int(sizes.size),
        "mean_size": float(sizes.mean()),
        "min_size": int(sizes.min()),
        "max_size": int(sizes.max()),
        "singleton_fraction": float(np.mean(sizes == 1)),
    }


def ari_labels(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Exact Adjusted Rand Index in O(n log n) time / O(n) memory (no contingency matrix)."""
    a = np.asarray(labels_a, dtype=np.int64).reshape(-1)
    b = np.asarray(labels_b, dtype=np.int64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("ARI label vectors must have identical length")
    n = float(a.size)
    if a.size < 2:
        return 1.0
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    ai = ai.astype(np.int64)
    bi = bi.astype(np.int64)
    ka = int(ai.max()) + 1
    kb = int(bi.max()) + 1
    _, counts = np.unique(ai * np.int64(kb) + bi, return_counts=True)
    c = counts.astype(np.float64)

    def comb2(x: np.ndarray) -> float:
        return float(np.sum(x * (x - 1.0) / 2.0))

    sum_nij = comb2(c)
    ca = np.bincount(ai).astype(np.float64)
    cb = np.bincount(bi).astype(np.float64)
    sum_a = comb2(ca)
    sum_b = comb2(cb)
    total = n * (n - 1.0) / 2.0
    expected = sum_a * sum_b / total
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0
    return float((sum_nij - expected) / denom)


def coactivity_correlation_and_graph(
    spike_counts_per_bin: np.ndarray,
    k_coact: int = 10,
) -> tuple[np.ndarray, sp.csr_matrix, dict[str, Any]]:
    """Pearson r on (n_bins, m) binned spike counts + top-k positive correlation sparse symmetric graph.

    Returns `r_mat` of shape (m, m) (m small fixed panel, e.g. 512 -> 1 MB) with diag=0 for graph
    selection, and CSR symmetric graph `W` with positive correlation weights (union of directed top-k).
    """
    s = np.asarray(spike_counts_per_bin, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError("spike_counts_per_bin must be 2D (n_bins, m)")
    nbins, m = s.shape
    mean = s.mean(axis=0)
    xc = s - mean[None, :]
    ss = np.sqrt(np.sum(xc * xc, axis=0))
    valid = ss > 1e-9
    r = np.zeros((m, m), dtype=np.float64)
    if int(valid.sum()) >= 2:
        xv = xc[:, valid]
        rv = (xv.T @ xv) / np.outer(ss[valid], ss[valid])
        rv = np.clip(rv, -1.0, 1.0)
        r[np.ix_(valid, valid)] = rv
    r_no_diag = r.copy()
    np.fill_diagonal(r_no_diag, 0.0)

    rows_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    for i in range(m):
        cand = np.where(r_no_diag[i] > 0.0)[0].astype(np.int64)
        if cand.size == 0:
            continue
        ord_c = cand[np.argsort(-r_no_diag[i, cand], kind="stable")]
        top = ord_c[: max(0, int(k_coact))]
        rows_l.append(np.full(top.size, i, dtype=np.int64))
        cols_l.append(top)
    if rows_l:
        rr = np.concatenate(rows_l)
        cc = np.concatenate(cols_l)
        ww = r_no_diag[rr, cc]
        w_csr = sp.csr_matrix((ww, (rr, cc)), shape=(m, m))
    else:
        w_csr = sp.csr_matrix((m, m), dtype=np.float64)
    w_sym = w_csr.maximum(w_csr.T).tocsr()
    w_sym.setdiag(0.0)
    w_sym.eliminate_zeros()
    w_sym.sort_indices()
    meta = {
        "m_cells": int(m),
        "n_time_bins": int(nbins),
        "k_coact_per_node": int(k_coact),
        "n_zero_variance_cells": int((~valid).sum()),
        "n_undirected_coactivity_edges": int(w_sym.nnz // 2),
        "mean_positive_r_offdiag": float(r_no_diag[r_no_diag > 0.0].mean()) if np.any(r_no_diag > 0.0) else 0.0,
    }
    return r_no_diag, w_sym, meta


def within_between_r_stats(r_mat: np.ndarray, labels: np.ndarray) -> dict[str, float | None]:
    m = int(r_mat.shape[0])
    iu, ju = np.triu_indices(m, k=1)
    lbl = np.asarray(labels, dtype=np.int64)
    same = lbl[iu] == lbl[ju]
    vals = r_mat[iu, ju]
    within = vals[same]
    between = vals[~same]
    w_mean = float(within.mean()) if within.size else None
    b_mean = float(between.mean()) if between.size else None
    return {
        "mean_r_within_communities": w_mean,
        "mean_r_between_communities": b_mean,
        "within_minus_between_r": (float(w_mean - b_mean) if (w_mean is not None and b_mean is not None) else None),
        "n_within_pairs": int(within.size),
        "n_between_pairs": int(between.size),
    }


def shortest_path_summary_from_sources(
    src: np.ndarray,
    dst: np.ndarray,
    s_drive: np.ndarray,
    n: int,
    source_ids: np.ndarray,
    target_ids: np.ndarray,
) -> dict[str, Any]:
    """Directed shortest hop and drive-weighted path lengths from `source_ids` to `target_ids` on CSR.

    Weighted cost per edge = 1 / max(s_drive_edge, 1e-3) (stronger synapses = shorter effective path).
    Uses scipy.sparse.csgraph.dijkstra with min_only=True (returns 1D [N] vector -> O(N) output memory).
    """
    n_i = int(n)
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    drv = np.asarray(s_drive, dtype=np.float64).reshape(-1)
    a_bin = csr_directed_binary(s, d, n_i)
    a_cost = sp.csr_matrix((1.0 / np.maximum(drv, 1e-3), (s, d)), shape=(n_i, n_i))
    src_idx = np.asarray(source_ids, dtype=np.int64).reshape(-1)
    tgt_idx = np.asarray(target_ids, dtype=np.int64).reshape(-1)
    dist_hops = dijkstra(a_bin, directed=True, unweighted=True, indices=src_idx, min_only=True)
    dist_cost = dijkstra(a_cost, directed=True, indices=src_idx, min_only=True)
    dh = np.asarray(dist_hops, dtype=np.float64)[tgt_idx]
    dc = np.asarray(dist_cost, dtype=np.float64)[tgt_idx]
    fin_h = np.isfinite(dh)
    fin_c = np.isfinite(dc)
    return {
        "n_source_nodes": int(src_idx.size),
        "n_target_nodes": int(tgt_idx.size),
        "reachable_fraction": float(fin_h.mean()) if dh.size else 0.0,
        "n_unreachable": int((~fin_h).sum()),
        "min_hops": float(dh[fin_h].min()) if fin_h.any() else None,
        "mean_hops_reachable": float(dh[fin_h].mean()) if fin_h.any() else None,
        "median_hops_reachable": float(np.median(dh[fin_h])) if fin_h.any() else None,
        "frac_targets_within_1_hop": float(np.sum(dh <= 1.0) / max(1, tgt_idx.size)),
        "frac_targets_within_2_hops": float(np.sum(dh <= 2.0) / max(1, tgt_idx.size)),
        "frac_targets_within_3_hops": float(np.sum(dh <= 3.0) / max(1, tgt_idx.size)),
        "weighted_cost_mean_finite": float(dc[fin_c].mean()) if fin_c.any() else None,
        "weighted_cost_median_finite": float(np.median(dc[fin_c])) if fin_c.any() else None,
    }


def region_pair_matrices(
    src: np.ndarray,
    dst: np.ndarray,
    region_idx: np.ndarray,
    s_ampa: np.ndarray,
    s_drive: np.ndarray,
    n_regions: int = 6,
) -> dict[str, Any]:
    """R x R region-pair edge count, s_ampa sum, and s_drive sum matrices (R=6 tiny matrices)."""
    s = np.asarray(src, dtype=np.int64).reshape(-1)
    d = np.asarray(dst, dtype=np.int64).reshape(-1)
    ri = np.asarray(region_idx, dtype=np.int64).reshape(-1)
    rs = ri[s]
    rd = ri[d]
    pair_rc = rs * int(n_regions) + rd
    cnt = np.bincount(pair_rc, minlength=n_regions * n_regions).reshape(n_regions, n_regions).astype(np.float64)
    sa = np.bincount(pair_rc, weights=np.asarray(s_ampa, dtype=np.float64), minlength=n_regions * n_regions).reshape(n_regions, n_regions)
    sd = np.bincount(pair_rc, weights=np.asarray(s_drive, dtype=np.float64), minlength=n_regions * n_regions).reshape(n_regions, n_regions)
    return {
        "region_pair_edge_count": cnt.astype(np.int64).tolist(),
        "region_pair_s_ampa_sum": [[round(float(x), 8) for x in row] for row in sa],
        "region_pair_s_drive_sum": [[round(float(x), 8) for x in row] for row in sd],
    }
