"""V1-like laminar cortical scaffold on fixed 3D soma positions (R1 substrate option).

Soma layout:
- N fixed positions in micrometre box `extent_um = [X, Y, H]`. Coordinate z is depth below pia
  shifted by -H/2 (so higher z = deeper cortical layer), ordered L2/3 < L4 < L5 < L6.
- Exact layer neuron counts proportional to verified Potjans full-model layer neuron fractions
  ([0.3436, 0.3550, 0.0766, 0.2247], computed from full_num_neurons), assigned by largest remainder.
- Depth-band boundaries proportional to layer neuron fractions (uniform packing density
  convention, tagged `inferred` in provenance — exact anatomical thicknesses not assumed).
- Excitatory fraction per layer from verified Potjans layer E fractions
  ([0.78, 0.80, 0.82, 0.83] computed from full_num_neurons).
- IN classes within each layer's GABA population use non-overlapping PV / SST / 5HT3aR fractions
  (`pv_fraction_of_in`, `sst_fraction_of_in`, remainder) and `vip_expr` co-expression subset of
  5HT3aR (`vip_fraction_of_5ht3ar`), per Rudy/Tremblay taxonomy rules.

Connectivity:
- Potjans 8-population connection probabilities `CONN_PROBS[target_pop][source_pop]` (verified
  target-first orientation from reference `model.py`) combined with lateral Gaussian P(d_lat):
    weight(src for target i) = CONN_PROBS[pop8[i], pop8[src]] * exp(-d_lat_um^2 / (2*sigma_um^2))
  where `d_lat_um` is 2D lateral (x, y) distance (layer-pair vertical offsets already encoded in
  Potjans layer-pair probabilities).
- Candidate sources queried by `cKDTree.query_ball_point` within explicit radius `r_query_um`
  (never k-NN truncation), restricted to strictly positive weights, sampled without replacement.
- Mean in-degree target profile preserves Potjans relative target in-degree specificity
  (`potjans_mean_indegree_by_pop`) normalized so population mean of `mean_k_target` equals
  configured `graph.mean_in_degree` (subsampled fan-in with documented conductance calibration).

Population index arrays stored in `topology.phenotype_cell`:
- `layer_idx` (0..3), `pop8_idx` (0..7 Potjans order), and one-hot cell arrays `c_L23, c_L4, c_L5, c_L6`.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
import torch

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.potjans_data import (
    CONN_PROBS,
    CONN_PROBS_TH,
    layer_exc_fractions,
    layer_neuron_fractions,
    pop8_index,
    potjans_mean_indegree_by_pop,
)
from ncalive_brain.microcircuit.state import Topology, compute_delay_ticks


def _largest_remainder_counts(fracs: np.ndarray, n_total: int) -> np.ndarray:
    raw = np.asarray(fracs, dtype=np.float64) * float(n_total)
    base = np.floor(raw).astype(np.int64)
    rem = int(n_total) - int(base.sum())
    order = np.argsort(-(raw - base), kind="stable")
    for k in range(max(0, rem)):
        base[order[k % len(order)]] += 1
    return base


def build_laminar_topology(
    cfg: MicrocircuitConfig, rng_np: np.random.Generator, device: torch.device, dtype: torch.dtype
) -> Topology:
    n = int(cfg.graph.num_cells)
    ext = np.asarray(cfg.graph.extent_um, dtype=np.float64)
    H = float(ext[2])
    layer_fracs = layer_neuron_fractions()
    layer_e_fracs = layer_exc_fractions()

    n_layer = _largest_remainder_counts(layer_fracs, n)
    # Ensure no layer starved below 2 cells when n is large enough for meaningful laminar structure
    for l in range(4):
        if n >= 80 and n_layer[l] < 2:
            donor = int(np.argmax(n_layer))
            n_layer[donor] -= (2 - n_layer[l])
            n_layer[l] = 2

    positions = np.zeros((n, 3), dtype=np.float64)
    layer_idx = np.zeros(n, dtype=np.int64)
    positions[:, 0] = rng_np.uniform(-0.5 * ext[0], 0.5 * ext[0], size=n)
    positions[:, 1] = rng_np.uniform(-0.5 * ext[1], 0.5 * ext[1], size=n)

    bounds_frac = np.concatenate([[0.0], np.cumsum(layer_fracs)])
    cursor = 0
    for l in range(4):
        cnt = int(n_layer[l])
        idx_l = np.arange(cursor, cursor + cnt, dtype=np.int64)
        layer_idx[idx_l] = l
        z_lo = -0.5 * H + float(bounds_frac[l]) * H
        z_hi = -0.5 * H + float(bounds_frac[l + 1]) * H
        positions[idx_l, 2] = rng_np.uniform(z_lo, z_hi, size=cnt)
        cursor += cnt

    # Per-layer exact E fraction and Rudy IN class assignment
    is_exc = np.zeros(n, dtype=np.float64)
    is_gaba = np.zeros(n, dtype=np.float64)
    c_pv = np.zeros(n, dtype=np.float64)
    c_sst = np.zeros(n, dtype=np.float64)
    c_5ht = np.zeros(n, dtype=np.float64)
    vip_expr = np.zeros(n, dtype=np.float64)

    cursor = 0
    for l in range(4):
        cnt = int(n_layer[l])
        idx_l = np.arange(cursor, cursor + cnt, dtype=np.int64)
        perm = rng_np.permutation(idx_l)
        n_exc = int(round(cnt * float(layer_e_fracs[l])))
        n_exc = min(max(n_exc, 1), cnt - 1) if cnt >= 2 else cnt
        exc_l = perm[:n_exc]
        inh_l = perm[n_exc:]
        is_exc[exc_l] = 1.0
        is_gaba[inh_l] = 1.0
        n_in = len(inh_l)
        in_shuf = rng_np.permutation(inh_l)
        n_pv = int(round(n_in * cfg.graph.pv_fraction_of_in))
        n_sst = int(round(n_in * cfg.graph.sst_fraction_of_in))
        n_sst = min(n_sst, max(0, n_in - n_pv))
        n_pv = min(n_pv, max(0, n_in - n_sst))
        c_pv[in_shuf[:n_pv]] = 1.0
        c_sst[in_shuf[n_pv : n_pv + n_sst]] = 1.0
        rest5 = in_shuf[n_pv + n_sst :]
        c_5ht[rest5] = 1.0
        n_vip = int(round(len(rest5) * cfg.graph.vip_fraction_of_5ht3ar))
        if n_vip > 0 and len(rest5) > 0:
            vip_ids = rng_np.permutation(rest5)[:n_vip]
            vip_expr[vip_ids] = 1.0
        vip_expr[c_5ht < 0.5] = 0.0
        cursor += cnt

    layer_onehots = np.zeros((n, 4), dtype=np.float64)
    for l in range(4):
        layer_onehots[layer_idx == l, l] = 1.0

    pop8 = pop8_index(is_exc, layer_idx)

    tree = cKDTree(positions)
    sigma_um = float(cfg.graph.sigma_um)
    sigma2 = sigma_um * sigma_um
    r_query = float(cfg.graph.r_max_um) if cfg.graph.r_max_um > 0 else max(3.0 * sigma_um, H)

    # Target mean in-degree prior preserving Potjans relative in-degree specificity and global mean_in_degree
    k_pot = potjans_mean_indegree_by_pop()
    k_per_cell_prior = k_pot[pop8]
    k_rel = k_per_cell_prior / max(float(k_per_cell_prior.mean()), 1e-12)
    mean_k_target = float(cfg.graph.mean_in_degree) * k_rel

    conn_p_for_cell = CONN_PROBS[pop8, :]  # [N target, 8 source pop] lookup: row = pop8 target
    srcs_all: list[np.ndarray] = []
    dsts_all: list[np.ndarray] = []
    for i in range(n):
        cands = np.asarray(tree.query_ball_point(positions[i], r_query), dtype=np.int64)
        if not cfg.graph.allow_autapses:
            cands = cands[cands != i]
        if cands.size == 0:
            continue
        dxy = positions[cands, :2] - positions[i][None, :2]
        d_lat2 = np.sum(dxy * dxy, axis=1)
        prior_p = CONN_PROBS[pop8[i], pop8[cands]]  # [n_cands] target->source prior prob
        w = prior_p * np.exp(-d_lat2 / (2.0 * sigma2))
        pos_mask = w > 0.0
        cands_pos = cands[pos_mask]
        w_pos = w[pos_mask]
        k = int(rng_np.poisson(mean_k_target[i]))
        if k <= 0 or cands_pos.size == 0:
            continue
        k = min(k, int(cands_pos.size))
        chosen = rng_np.choice(cands_pos.size, size=k, replace=False, p=w_pos / w_pos.sum())
        srcs_all.append(cands_pos[chosen])
        dsts_all.append(np.full(k, i, dtype=np.int64))

    if not srcs_all:
        raise ValueError("laminar topology generated zero edges; check mean_in_degree and radius")
    src_np = np.concatenate(srcs_all).astype(np.int64)
    dst_np = np.concatenate(dsts_all).astype(np.int64)
    src_exc = is_exc[src_np]
    diff = positions[src_np] - positions[dst_np]
    len_um = np.sqrt(np.sum(diff * diff, axis=1))
    delay_ticks = compute_delay_ticks(cfg, src_exc, len_um, rng_np)

    pheno = {
        "is_exc": is_exc,
        "is_gaba": is_gaba,
        "c_PV": c_pv,
        "c_SST": c_sst,
        "c_5HT3aR": c_5ht,
        "vip_expr": vip_expr,
        "layer_idx": layer_idx,
        "pop8_idx": pop8,
        "c_L23": layer_onehots[:, 0].copy(),
        "c_L4": layer_onehots[:, 1].copy(),
        "c_L5": layer_onehots[:, 2].copy(),
        "c_L6": layer_onehots[:, 3].copy(),
    }
    return Topology.from_arrays(
        positions, src_np, dst_np, delay_ticks, len_um, src_exc, pheno, device, dtype
    )


def thalamic_rate_factor_per_cell(phenotype_cell: dict[str, np.ndarray]) -> np.ndarray:
    """Per-cell factor multiplying `graph.thalamic_input_hz` (L4E factor = 1.0, other populations scale by Potjans thalamic probs)."""
    pop8 = np.asarray(phenotype_cell["pop8_idx"], dtype=np.int64)
    raw = CONN_PROBS_TH[pop8]
    return raw / max(float(CONN_PROBS_TH.max()), 1e-12)
