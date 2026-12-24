"""Circuit, spiking, and motif statistics + spatial/degree-preserving null models (R2).

Motif/reciprocity enrichment is always reported against BOTH:
  (a) distance-binned, in/out-degree-preserving double-edge-swap nulls that also keep each
      swapped edge inside its original distance bin (null_in_deg_out_deg_distbin), AND
  (b) Erdos-Renyi G(N, E) random directed graphs with matching N and E (shown alongside to
      demonstrate how ER nulls overstate enrichment on spatially structured graphs).

Directed adjacency convention: A[i, j] = 1 iff directed edge src=i -> dst=j exists.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def spike_train_statistics(spk: np.ndarray, dt_ms: float, exc_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Compute rate, ISI CV, pairwise correlation, and synchrony stats from [T, N] 0/1 spikes."""
    s = np.asarray(spk, dtype=np.float32)
    T, N = s.shape
    dt_s = float(dt_ms) / 1000.0
    dur_s = max(1e-9, T * dt_s)
    rates = s.sum(axis=0) / dur_s

    def _subset_stats(mask: np.ndarray) -> dict[str, Any]:
        idx = np.where(mask)[0]
        r = rates[idx]
        cvs = []
        for j in idx:
            ts = np.where(s[:, j] > 0.5)[0]
            if len(ts) >= 4:
                isis = np.diff(ts).astype(np.float64)
                m = float(isis.mean())
                if m > 0:
                    cvs.append(float(isis.std() / m))
        return {
            "n": int(len(idx)),
            "mean_rate_hz": float(r.mean()) if len(idx) else 0.0,
            "std_rate_hz": float(r.std()) if len(idx) else 0.0,
            "active_frac_gt_0p5hz": float(np.mean(r > 0.5)) if len(idx) else 0.0,
            "isi_cv_mean": float(np.mean(cvs)) if cvs else None,
            "isi_cv_median": float(np.median(cvs)) if cvs else None,
            "isi_cv_frac_valid": float(len(cvs) / max(1, len(idx))),
        }

    out: dict[str, Any] = {"all": _subset_stats(np.ones(N, dtype=bool))}
    if exc_mask is not None:
        ex = np.asarray(exc_mask, dtype=bool)
        out["exc"] = _subset_stats(ex)
        out["inh"] = _subset_stats(~ex)

    # Population synchrony on 20 ms bins (and configurable bin) and sampled pairwise correlations
    bin_ms = 20.0
    nb = max(1, int(round(bin_ms / dt_ms)))
    n_bins = T // nb
    if n_bins >= 2:
        pop_bins = s[: n_bins * nb].sum(axis=1).reshape(n_bins, nb).sum(axis=1)
        m = float(pop_bins.mean())
        pop_fano = float(pop_bins.var(ddof=1) / m) if m > 0 else 0.0
        bin20_mean = float(pop_bins.mean())
        sync_peak = float(pop_bins.max() / max(bin20_mean, 1e-6)) if bin20_mean > 0 else 0.0
    else:
        pop_fano = 0.0
        sync_peak = 0.0
    out["pop_20ms_fano"] = pop_fano
    out["sync_max20_over_mean"] = sync_peak

    # Pairwise correlation on 10 ms bins for up to 80 sampled cells
    bin10 = max(1, int(round(10.0 / dt_ms)))
    n10 = T // bin10
    if n10 >= 5:
        sub_n = min(80, N)
        rng = np.random.default_rng(12345)
        cols = np.sort(rng.choice(N, size=sub_n, replace=False))
        binned = s[: n10 * bin10, cols].reshape(n10, bin10, sub_n).sum(axis=1)
        stds = binned.std(axis=0)
        keep = stds > 1e-8
        if int(keep.sum()) >= 2:
            c = np.corrcoef(binned[:, keep].T)
            off = c[np.triu_indices(int(keep.sum()), k=1)]
            out["pairwise_corr_10ms_mean"] = float(np.mean(off))
        else:
            out["pairwise_corr_10ms_mean"] = 0.0
    else:
        out["pairwise_corr_10ms_mean"] = 0.0
    return out


def population_band_power_fractions(spk: np.ndarray, dt_ms: float, bands: dict[str, tuple[float, float]] | None = None) -> dict[str, float]:
    """Fraction of population firing-rate LFP-proxy power in frequency bands (e.g. beta/gamma)."""
    s = np.asarray(spk, dtype=np.float64)
    sig = s.sum(axis=1)
    sig = sig - sig.mean()
    if len(sig) < 16 or np.allclose(sig, 0.0):
        return {k: 0.0 for k in (bands or {"beta": (15.0, 30.0), "gamma": (30.0, 80.0)}).keys()}
    win = np.hanning(len(sig))
    spec = np.abs(np.fft.rfft(sig * win)) ** 2
    freqs = np.fft.rfftfreq(len(sig), d=float(dt_ms) / 1000.0)
    b_use = bands or {"theta": (4.0, 8.0), "beta": (15.0, 30.0), "gamma_low": (30.0, 60.0), "gamma_high": (60.0, 90.0)}
    mask_pos = freqs > 0.5
    tot = float(spec[mask_pos].sum()) + 1e-30
    out = {}
    for name, (lo, hi) in b_use.items():
        m = (freqs >= lo) & (freqs <= hi)
        out[name] = float(spec[m].sum()) / tot
    return out


def adjacency_from_edges(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    a = np.zeros((int(n), int(n)), dtype=np.float32)
    a[np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64)] = 1.0
    return a


def structural_network_stats(
    src: np.ndarray | None,
    dst: np.ndarray | None,
    positions: np.ndarray | None = None,
    adj: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute E, degree distribution, reciprocity, clustering, and 3-node motif counts."""
    if adj is not None:
        a = np.asarray(adj, dtype=np.float32)
        n = int(a.shape[0])
        if src is None or dst is None:
            s, d = np.nonzero(a)
            s = s.astype(np.int64)
            d = d.astype(np.int64)
        else:
            s = np.asarray(src, dtype=np.int64)
            d = np.asarray(dst, dtype=np.int64)
    else:
        if src is None or dst is None:
            raise ValueError("src and dst required when adj is not given")
        s = np.asarray(src, dtype=np.int64)
        d = np.asarray(dst, dtype=np.int64)
        n = int(positions.shape[0]) if positions is not None else int(max(int(s.max(initial=0)), int(d.max(initial=0))) + 1)
        a = adjacency_from_edges(s, d, n)
    e_count = int(a.sum())
    in_deg = a.sum(axis=0)
    out_deg = a.sum(axis=1)

    # Local undirected clustering via symmetric undirected adjacency U
    u = np.maximum(a, a.T).astype(np.float32)
    np.fill_diagonal(u, 0.0)
    k_und = u.sum(axis=1)
    if n <= 6000:
        u2 = u @ u
        # sum_j u_ij * sum_k u_ik u_kj = 2 * T_i (each triangle through i counted for each of its 2 other nodes)
        tri_per_node = (u2 * u).sum(axis=1) / 2.0
        denom_c = np.maximum(k_und * (k_und - 1.0) / 2.0, 1.0)
        clust = np.where(k_und >= 2, tri_per_node / denom_c, 0.0)
        mean_clust = float(clust.mean())
        # Motifs from matrix products (float64 for exact integer counts up to 2^53)
        ad = a.astype(np.float64)
        mutual_dyads = float(np.sum(ad * ad.T) / 2.0)
        a2 = ad @ ad
        transitive_tri = float(np.sum(a2 * ad))
        paths_len2 = float(np.sum(a2))
        # Exclude backtracks i->j->i (count = sum_{i,j} A[i,j]*A[j,i] = 2*mutual_dyads) and shortcut paths i->j->k with i->k
        chain3 = paths_len2 - 2.0 * mutual_dyads - transitive_tri
        cyc3 = float(np.trace(a2 @ ad)) / 3.0
    else:
        mutual_dyads = float(np.sum(a * a.T) / 2.0)
        mean_clust = 0.0
        transitive_tri = -1.0
        chain3 = -1.0
        cyc3 = -1.0

    reciprocity_frac_edges = float((2.0 * mutual_dyads) / max(1, e_count))
    out = {
        "N": n,
        "E": e_count,
        "mean_in_degree": float(in_deg.mean()) if n else 0.0,
        "in_degree_std": float(in_deg.std()) if n else 0.0,
        "out_degree_std": float(out_deg.std()) if n else 0.0,
        "reciprocity_frac_edges": reciprocity_frac_edges,
        "mutual_dyads": mutual_dyads,
        "mean_local_clustering_undirected": mean_clust,
        "transitive_triangles": transitive_tri,
        "chain3_no_shortcut": chain3,
        "cycles_3": cyc3,
    }
    if positions is not None:
        pos = np.asarray(positions, dtype=np.float64)
        lengths = np.linalg.norm(pos[s] - pos[d], axis=1) if len(s) else np.zeros(0)
        dxy = pos[s][:, :2] - pos[d][:, :2] if len(s) else np.zeros((0, 2))
        lat_lengths = np.sqrt(np.sum(dxy * dxy, axis=1))
        out["length_mean_um"] = float(lengths.mean()) if len(lengths) else 0.0
        out["length_median_um"] = float(np.median(lengths)) if len(lengths) else 0.0
        out["length_p90_um"] = float(np.percentile(lengths, 90)) if len(lengths) else 0.0
        out["lateral_length_mean_um"] = float(lat_lengths.mean()) if len(lat_lengths) else 0.0
    return out


def erdos_renyi_adjacency(n: int, e_target: int, rng: np.random.Generator) -> np.ndarray:
    """Random directed simple graph G(N, M) with exact M edges (no autapses, no duplicates)."""
    m = min(int(e_target), int(n * (n - 1)))
    s = np.zeros(m, dtype=np.int64)
    d = np.zeros(m, dtype=np.int64)
    pair_set: set[tuple[int, int]] = set()
    i = 0
    while i < m:
        # Generate in batches for speed
        cand_s = rng.integers(0, n, size=(m - i) * 2 + 64)
        cand_d = rng.integers(0, n, size=(m - i) * 2 + 64)
        for a, b in zip(cand_s.tolist(), cand_d.tolist()):
            if a == b or (a, b) in pair_set:
                continue
            pair_set.add((a, b))
            s[i] = a
            d[i] = b
            i += 1
            if i >= m:
                break
    a = adjacency_from_edges(s, d, n)
    return a


def distance_binned_degree_preserving_swaps(
    src: np.ndarray,
    dst: np.ndarray,
    positions: np.ndarray,
    n_swap_attempts: int,
    rng: np.random.Generator,
    bin_width_um: float = 50.0,
    enforce_each_edge_bin_preserved: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Directed double-edge swaps preserving exact node in/out degrees AND distance-bin membership.

    Pick two edge slots e1=(a->b) and e2=(c->d) in the SAME length bin (`floor(len_um / bin_width)`).
    Swap targets to (a->d) and (c->b) after checking:
      - a, c, b, d endpoints distinct enough that neither new edge is an autapse (a != d and c != b);
      - neither new pair already exists in `pair_set` (no parallel duplicate edges);
      - if enforce_each_edge_bin_preserved: length bin of a->d equals original bin of e1 AND bin of c->b equals original bin of e2.
    Because accepted swaps never move an edge slot out of its distance bin, `bin_members` slot lists
    stay static forever — no list bookkeeping per swap. Preserves exact in-degree and out-degree of
    every neuron and preserves spatial distance-bin composition of each edge slot.
    """
    s = np.asarray(src, dtype=np.int64).copy()
    d = np.asarray(dst, dtype=np.int64).copy()
    pos = np.asarray(positions, dtype=np.float64)
    E = int(len(s))
    if E < 2:
        return s, d, {"accepted_swaps": 0, "attempts": 0, "acceptance_rate": 0.0}

    lens = np.linalg.norm(pos[s] - pos[d], axis=1)
    e_bins = np.floor(lens / float(bin_width_um)).astype(np.int64)
    n_bins = int(e_bins.max()) + 1
    bin_members: list[list[int]] = [[] for _ in range(max(1, n_bins))]
    for idx, b in enumerate(e_bins.tolist()):
        bin_members[b].append(idx)
    bin_np = [np.asarray(m, dtype=np.int64) for m in bin_members]

    pair_set = set((int(a), int(b)) for a, b in zip(s.tolist(), d.tolist()))
    n_acc = 0
    n_bin_check_reject = 0

    for _ in range(int(n_swap_attempts)):
        b = int(rng.integers(0, len(bin_np)))
        members = bin_np[b]
        if members.size < 2:
            continue
        # Pick two distinct slots in this bin
        i1 = int(members[int(rng.integers(0, members.size))])
        i2 = int(members[int(rng.integers(0, members.size))])
        if i1 == i2:
            continue
        a, b_dst = int(s[i1]), int(d[i1])
        c, d_dst = int(s[i2]), int(d[i2])
        if a == d_dst or c == b_dst:
            continue
        p_new1 = (a, d_dst)
        p_new2 = (c, b_dst)
        if p_new1 in pair_set or p_new2 in pair_set:
            continue
        if enforce_each_edge_bin_preserved:
            # Check each new edge stays in its own slot's distance bin
            len1 = float(np.linalg.norm(pos[a] - pos[d_dst]))
            len2 = float(np.linalg.norm(pos[c] - pos[b_dst]))
            bn1 = int(np.floor(len1 / float(bin_width_um)))
            bn2 = int(np.floor(len2 / float(bin_width_um)))
            if bn1 != int(e_bins[i1]) or bn2 != int(e_bins[i2]):
                n_bin_check_reject += 1
                continue
        pair_set.remove((a, b_dst))
        pair_set.remove((c, d_dst))
        pair_set.add(p_new1)
        pair_set.add(p_new2)
        d[i1] = d_dst
        d[i2] = b_dst
        n_acc += 1

    info = {
        "accepted_swaps": n_acc,
        "attempts": int(n_swap_attempts),
        "acceptance_rate": float(n_acc / max(1, int(n_swap_attempts))),
        "bin_width_um": float(bin_width_um),
        "enforce_each_edge_bin_preserved": bool(enforce_each_edge_bin_preserved),
        "n_bin_check_rejects": n_bin_check_reject,
        "bin_check_note": "enforced: each new edge in its own slot's original distance bin -> bin_members lists static and per-slot bin preserved",
    }
    return s, d, info


def summarize_against_nulls(
    obs_stats: dict[str, Any],
    null_stats_list: list[dict[str, Any]],
    keys: tuple[str, ...] = (
        "reciprocity_frac_edges",
        "mutual_dyads",
        "mean_local_clustering_undirected",
        "transitive_triangles",
        "chain3_no_shortcut",
        "cycles_3",
    ),
) -> dict[str, Any]:
    out = {}
    n_null = len(null_stats_list)
    for k in keys:
        vals = np.asarray([float(n[k]) for n in null_stats_list if n.get(k, -1) is not None and n[k] >= 0], dtype=np.float64)
        ov = float(obs_stats[k])
        if len(vals) == 0:
            out[k] = {"observed": ov, "null_mean": None, "null_std": None, "z_score": None, "enrichment_ratio": None, "empirical_p_high": None}
            continue
        nm = float(vals.mean())
        ns = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        z = (ov - nm) / ns if ns > 1e-12 else (0.0 if abs(ov - nm) < 1e-9 else float("inf") * (1 if ov > nm else -1))
        p_high = float((int(np.sum(vals >= ov)) + 1) / (len(vals) + 1))
        out[k] = {
            "observed": ov,
            "null_mean": nm,
            "null_std": ns,
            "z_score": float(z) if np.isfinite(z) else str(z),
            "enrichment_ratio": (ov / nm) if abs(nm) > 1e-12 else None,
            "empirical_p_high": p_high,
            "n_null": int(len(vals)),
        }
    return out
