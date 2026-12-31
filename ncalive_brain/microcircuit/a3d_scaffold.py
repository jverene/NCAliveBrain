"""Fixed off-lattice 3D multi-region scaffold and initial synaptic prior for arm A (`A3D`).

- Continuous positions inside `BrainVolume` union of ellipsoids (Poisson-disk or uniform sampling).
- Six coarse regions via normalized squared distance to region prototypes.
- Initial synaptic graph from documented local Gaussian `P(d)` radius-ball + regional projection
  prior (`projection_weights[src_region][dst_region]`), never k-NN truncation and never N x N.
- `SpatialIndex` geometric graph is separate from synaptic `Topology` and fixed on fixed somas.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from ncalive_brain.config import GeometryConfig, VolumeConfig
from ncalive_brain.geometry import (
    BrainVolume,
    assign_regions,
    auto_poisson_min_distance,
    sample_poisson_disk,
)
from ncalive_brain.microcircuit.a3d_config import A3DConfig
from ncalive_brain.microcircuit.a3d_hashes import canonical_json_sha256, topology_arrays_sha256
from ncalive_brain.microcircuit.a3d_seeds import scaffold_rng_seed
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.state import Topology, compute_delay_ticks
from ncalive_brain.spatial_index import SpatialIndex
from ncalive_brain.microcircuit.a3d_common import build_phenotype_dict


def build_a3d_volume_and_geo_cfg(a3d_cfg: A3DConfig) -> tuple[BrainVolume, GeometryConfig]:
    s = a3d_cfg.scaffold
    vol_cfg = VolumeConfig(type="ellipsoids", ellipsoids=[dict(e) for e in s.ellipsoids])
    volume = BrainVolume(vol_cfg)
    geo_cfg = GeometryConfig(
        volume=vol_cfg,
        region_names=list(s.region_names),
        region_prototypes=[{"center": list(p["center"]), "radii": list(p["radii"])} for p in s.region_prototypes],
        projection_weights=[list(r) for r in s.projection_weights],
        num_cells=int(s.num_cells),
        sampling=str(s.sampling),
        poisson_min_distance=float(s.poisson_min_distance_um),
        geometric_radius=float(s.geometric_sensing_radius_um),
        max_geometric_neighbors=int(s.max_geometric_neighbors),
    )
    return volume, geo_cfg


def build_scaffold_3d(
    a3d_cfg: A3DConfig,
    mc_cfg: MicrocircuitConfig | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[Topology, dict[str, Any]]:
    """Build fixed positions, phenotypes, region labels, and sparse prior synaptic Topology."""
    from ncalive_brain.microcircuit.a3d_config import build_mc_config

    s = a3d_cfg.scaffold
    cfg = mc_cfg if mc_cfg is not None else build_mc_config(a3d_cfg, organism_seed=int(s.scaffold_seed))
    dev = device if device is not None else torch.device("cpu")
    dt_t = dtype if dtype is not None else torch.float32

    volume, geo_cfg = build_a3d_volume_and_geo_cfg(a3d_cfg)
    rng = np.random.default_rng(int(scaffold_rng_seed(int(s.scaffold_seed))))

    n = int(s.num_cells)
    if s.sampling == "poisson":
        min_d = float(s.poisson_min_distance_um) if float(s.poisson_min_distance_um) > 0 else auto_poisson_min_distance(volume, n)
        pos_um = sample_poisson_disk(volume, n, float(min_d), rng)
    elif s.sampling == "uniform":
        min_d = 0.0
        pos_um = volume.sample_uniform(n, rng)
    else:
        raise ValueError(f"unknown scaffold sampling {s.sampling}")

    pos_um = np.asarray(pos_um, dtype=np.float64)
    if pos_um.shape != (n, 3):
        raise RuntimeError(f"position shape mismatch {pos_um.shape}")
    # Canonicalize positions to exact storage dtype roundtrip BEFORE region assignment, population
    # selection, and synaptic geometry so task populations and scaffold prior see bitwise-identical positions.
    pos_um = torch.tensor(pos_um, dtype=dt_t, device=torch.device("cpu")).numpy().astype(np.float64)
    inside = volume.contains_np(pos_um)
    if not bool(np.all(inside)):
        raise RuntimeError(f"{int((~inside).sum())} positions outside outer BrainVolume")

    region_idx = assign_regions(pos_um, geo_cfg)
    region_counts = np.bincount(region_idx, minlength=len(s.region_names)).astype(np.int64)
    if int(region_counts.min()) < int(s.min_region_cells):
        raise ValueError(
            f"region counts {region_counts.tolist()} below min_region_cells={s.min_region_cells}; adjust prototypes"
        )

    pheno = build_phenotype_dict(
        n,
        float(s.e_fraction),
        rng,
        region_idx,
        pv_fraction_of_in=float(cfg.graph.pv_fraction_of_in),
        sst_fraction_of_in=float(cfg.graph.sst_fraction_of_in),
        vip_fraction_of_5ht3ar=float(cfg.graph.vip_fraction_of_5ht3ar),
    )
    is_exc = pheno["is_exc"]
    proj_w = np.asarray(s.projection_weights, dtype=np.float64)

    tree = cKDTree(pos_um)
    sigma_um = float(s.sigma_um)
    sigma2 = sigma_um * sigma_um
    r_max_um = float(s.r_max_um)
    max_in_deg = int(s.max_in_degree)
    max_out_deg = int(s.max_out_degree)
    max_syn = int(s.max_synapses)
    max_wl = float(s.max_total_wiring_length_um)

    in_deg = np.zeros(n, dtype=np.int64)
    out_deg = np.zeros(n, dtype=np.int64)
    total_wl = 0.0
    src_list: list[int] = []
    dst_list: list[int] = []
    len_list: list[float] = []
    region_members = [np.where(region_idx == r)[0].astype(np.int64) for r in range(len(s.region_names))]

    from ncalive_brain.microcircuit.a3d_task import compute_regional_populations

    pop_layout = compute_regional_populations(
        pos_np=pos_um,
        region_idx=region_idx,
        is_exc_np=(is_exc > 0.5),
        sensory_cells_per_cue=int(a3d_cfg.task.sensory_cells_per_cue),
        readout_cells_per_group=int(a3d_cfg.task.readout_cells_per_group),
        min_patch_sep_um=float(a3d_cfg.task.min_patch_sep_um),
        subset_seed=int(a3d_cfg.task.subset_seed),
    )
    sensory_pool_all = np.asarray(sorted({int(c) for p in pop_layout["patch_ids"] for cp in p for c in cp}), dtype=np.int64)
    prior_src_per_cell: list[list[int]] = [[] for _ in range(n)]
    k_sp_req = int(s.sensory_readout_direct_per_o)
    if k_sp_req > 0:
        for o_cell in pop_layout["readout_ids"]:
            jo = int(o_cell)
            rjo = int(region_idx[jo])
            pool_sp = sensory_pool_all[proj_w[region_idx[sensory_pool_all], rjo] > 0.0]
            pool_sp = pool_sp[(pool_sp != jo) & (out_deg[pool_sp] < max_out_deg)]
            if pool_sp.size == 0:
                continue
            k_sp = min(k_sp_req, int(pool_sp.size), max_in_deg)
            sel_sp = rng.choice(pool_sp, size=k_sp, replace=False)
            prior_src_per_cell[jo] = sorted(int(x) for x in np.asarray(sel_sp).tolist())

    target_order = rng.permutation(n)
    for j_raw in target_order.tolist():
        j = int(j_raw)
        if int(in_deg[j]) >= max_in_deg or len(src_list) >= max_syn:
            continue
        prior_j = prior_src_per_cell[j]
        n_prior_j = len(prior_j)
        k_want = max(int(rng.poisson(float(s.mean_in_degree))), n_prior_j)
        k_want = min(k_want, max_in_deg, max(0, max_syn - len(src_list)))
        if k_want < n_prior_j:
            continue
        rj = int(region_idx[j])

        # Local radius-ball candidates weighted by Gaussian P(d) * projection prior (never k-NN truncation).
        local_c = np.asarray(tree.query_ball_point(pos_um[j], r_max_um), dtype=np.int64)
        local_c = local_c[(local_c != j) & (out_deg[local_c] < max_out_deg)]
        if local_c.size > 0:
            local_c = local_c[proj_w[region_idx[local_c], rj] > 0.0]

        # Cross-region regional projection pool: sample source regions weighted by projection_weights, then region members.
        src_regions_ok = [r for r in range(len(s.region_names)) if r != rj and float(proj_w[r][rj]) > 0.0 and region_members[r].size > 0]
        long_c = np.zeros(0, dtype=np.int64)
        if src_regions_ok and int(s.long_range_cand_cap) > 0:
            rw = np.array([float(proj_w[r][rj]) for r in src_regions_ok], dtype=np.float64)
            m_draw = min(int(s.long_range_cand_cap), max(8, 2 * k_want))
            picks = rng.choice(len(src_regions_ok), size=m_draw, replace=True, p=rw / float(rw.sum()))
            sampled_cells = []
            for pi in picks.tolist():
                members = region_members[src_regions_ok[int(pi)]]
                sampled_cells.append(int(members[int(rng.integers(0, members.size))]))
            long_c = np.unique(np.asarray(sampled_cells, dtype=np.int64))
            long_c = long_c[(long_c != j) & (out_deg[long_c] < max_out_deg)]

        chosen_src: list[int] = list(prior_j)
        chosen_len: list[float] = [float(np.linalg.norm(pos_um[int(sc)] - pos_um[j])) for sc in prior_j]
        chosen_set: set[int] = set(prior_j)

        # Choose local candidates first (bounded k_local additional random draws on top of prior_j).
        if local_c.size > 0:
            dl_local = np.sqrt(np.sum((pos_um[local_c] - pos_um[j][None, :]) ** 2, axis=1))
            pw_local = proj_w[region_idx[local_c], rj]
            wl = pw_local * np.exp(-(dl_local * dl_local) / (2.0 * sigma2))
            k_rem_random = max(0, k_want - n_prior_j)
            k_loc_target = min(int(round(float(s.local_init_fraction) * float(k_rem_random))), int(local_c.size), max_in_deg - n_prior_j)
            avail_mask_l = (dl_local + total_wl) <= max_wl
            cand_idx_l = np.where(avail_mask_l)[0]
            if cand_idx_l.size > 0 and k_loc_target > 0:
                wl_sub = wl[cand_idx_l]
                if float(wl_sub.sum()) > 0:
                    k_l_eff = min(k_loc_target, int(cand_idx_l.size))
                    sel_l = rng.choice(cand_idx_l, size=k_l_eff, replace=False, p=wl_sub / float(wl_sub.sum()))
                    for ii in np.asarray(sel_l, dtype=np.int64).tolist():
                        sc = int(local_c[ii])
                        dl_l_val = float(dl_local[ii])
                        if (
                            sc not in chosen_set
                            and out_deg[sc] < max_out_deg
                            and len(chosen_src) < k_want
                            and total_wl + sum(chosen_len) + dl_l_val <= max_wl
                        ):
                            chosen_set.add(sc)
                            chosen_src.append(sc)
                            chosen_len.append(dl_l_val)

        rem_long = min(k_want - len(chosen_src), max_in_deg - int(in_deg[j]), max_syn - len(src_list))
        if long_c.size > 0 and rem_long > 0:
            dl_long = np.sqrt(np.sum((pos_um[long_c] - pos_um[j][None, :]) ** 2, axis=1))
            pw_long = proj_w[region_idx[long_c], rj]
            avail_mask_g = np.array(
                [
                    (long_c[i] not in chosen_set)
                    and (int(out_deg[long_c[i]]) < max_out_deg)
                    and (total_wl + float(dl_long[i]) <= max_wl)
                    for i in range(long_c.size)
                ],
                dtype=bool,
            )
            cand_idx_g = np.where(avail_mask_g)[0]
            if cand_idx_g.size > 0:
                wg_sub = pw_long[cand_idx_g]
                k_g_eff = min(rem_long, int(cand_idx_g.size))
                if float(wg_sub.sum()) > 0:
                    sel_g = rng.choice(cand_idx_g, size=k_g_eff, replace=False, p=wg_sub / float(wg_sub.sum()))
                    for ii in np.asarray(sel_g, dtype=np.int64).tolist():
                        sc = int(long_c[ii])
                        if sc not in chosen_set and out_deg[sc] < max_out_deg and len(chosen_src) < k_want:
                            dl_val = float(dl_long[ii])
                            if total_wl + sum(chosen_len) + dl_val <= max_wl:
                                chosen_set.add(sc)
                                chosen_src.append(sc)
                                chosen_len.append(dl_val)

        for sc, dl in zip(chosen_src, chosen_len):
            src_list.append(sc)
            dst_list.append(j)
            len_list.append(float(dl))
            out_deg[sc] += 1
            total_wl += float(dl)
            if len(src_list) >= max_syn:
                break
        in_deg[j] = len(chosen_src)

    src_np = np.asarray(src_list, dtype=np.int64)
    dst_np = np.asarray(dst_list, dtype=np.int64)
    len_np = np.sqrt(np.sum((pos_um[src_np] - pos_um[dst_np]) ** 2, axis=1)).astype(np.float64)
    delay_ticks = compute_delay_ticks(cfg, is_exc[src_np], len_np, rng)

    if delay_ticks.size == 0:
        raise RuntimeError("initial synaptic graph has zero edges")
    if int(delay_ticks.max()) >= int(s.ring_L):
        raise ValueError(f"initial max delay {int(delay_ticks.max())} >= ring_L {s.ring_L}; raise ring_L")

    topo = Topology.from_arrays(
        pos_um,
        src_np,
        dst_np,
        delay_ticks,
        len_np,
        is_exc[src_np],
        pheno,
        torch.device(dev) if isinstance(dev, str) else dev,
        dt_t,
        sort_canonically=True,
        ring_L=int(s.ring_L),
    )

    if not np.array_equal(topo.positions.detach().cpu().numpy().astype(np.float64), pos_um):
        raise RuntimeError("Topology positions roundtrip is not bitwise equal to positions used for prior/populations")

    spatial = build_spatial_index_for_topology(topo, None, int(s.geometric_sensing_radius_um), int(s.max_geometric_neighbors))
    spatial_info = spatial.stats()
    g_src, g_dst, _ = spatial.query_radius_pairs(
        radius=float(s.geometric_sensing_radius_um), max_neighbors=int(s.max_geometric_neighbors)
    )

    sr_e = topo.edge_src.cpu().numpy().astype(np.int64)
    dr_e = topo.edge_dst.cpu().numpy().astype(np.int64)
    syn_keys = np.sort(sr_e * np.int64(n) + dr_e)
    geom_keys = np.sort(g_src.astype(np.int64) * np.int64(n) + g_dst.astype(np.int64))
    geom_overlap = 0
    if syn_keys.size and geom_keys.size:
        pos_idx = np.searchsorted(syn_keys, geom_keys, side="left")
        in_bounds = pos_idx < len(syn_keys)
        hit = np.zeros(len(geom_keys), dtype=bool)
        hit[in_bounds] = syn_keys[pos_idx[in_bounds]] == geom_keys[in_bounds]
        geom_overlap = int(np.sum(hit))

    sr_reg = region_idx[sr_e]
    dr_reg = region_idx[dr_e]
    r_cnt = len(s.region_names)
    rp_counts = np.bincount(sr_reg * r_cnt + dr_reg, minlength=r_cnt * r_cnt).astype(np.int64).reshape(r_cnt, r_cnt)

    forbidden_pairs = [
        [i, j]
        for i in range(r_cnt)
        for j in range(r_cnt)
        if i != j and float(proj_w[i][j]) == 0.0
    ]
    forbidden_edge_count = int(sum(int(rp_counts[i, j]) for i, j in forbidden_pairs))
    in_deg_real = np.bincount(dr_e, minlength=n)
    out_deg_real = np.bincount(sr_e, minlength=n)
    delays_np = topo.edge_delay.cpu().numpy().astype(np.float64)
    lens_topo_np = topo.edge_len_um.detach().cpu().numpy().astype(np.float64)

    non_integer_frac = float(np.mean(np.abs(pos_um - np.round(pos_um)) > 1e-6))
    max_ball_checks_sample = [len(tree.query_ball_point(pos_um[i], r_max_um)) for i in range(0, n, max(1, n // 200))]

    lo_b, hi_b = volume.bounds()
    max_bbox_diag_um = float(np.linalg.norm(hi_b - lo_b))
    dt_ms = float(cfg.plant.dt_ms)
    max_possible_delay_e_ticks = int(np.rint((float(cfg.graph.synaptic_delay_e_ms) + max_bbox_diag_um / float(cfg.graph.cv_um_per_ms)) / dt_ms))
    if max_possible_delay_e_ticks > int(s.max_delay_ticks):
        raise ValueError(
            f"max possible exc delay {max_possible_delay_e_ticks} exceeds max_delay_ticks {s.max_delay_ticks}; raise max_delay_ticks"
        )
    if max_possible_delay_e_ticks >= int(s.ring_L):
        raise ValueError(f"max possible delay {max_possible_delay_e_ticks} >= ring_L {s.ring_L}")
    key_sens_vis2_outp_ok = all(int(meta_ec) >= 250 for meta_ec in [int(np.sum((region_idx == r) & (is_exc > 0.5))) for r in (0, 2, 3)])
    o_ids_arr = np.asarray(pop_layout["readout_ids"], dtype=np.int64)
    o_edge_mask = np.isin(dr_e, o_ids_arr)
    o_src_edges = sr_e[o_edge_mask]
    mean_in_deg_from_patch_per_o: list[list[float]] = []
    for pk in range(4):
        row_p: list[float] = []
        for pc_idx in (0, 1):
            parr = np.asarray(pop_layout["patch_ids"][pk][pc_idx], dtype=np.int64)
            cnt = int(np.sum(np.isin(o_src_edges, parr)))
            row_p.append(float(cnt) / max(1, len(o_ids_arr)))
        mean_in_deg_from_patch_per_o.append(row_p)
    prior_keys_set = set()
    for j_idx in range(n):
        for s_prior in prior_src_per_cell[j_idx]:
            prior_keys_set.add(int(s_prior) * n + int(j_idx))
    syn_keys_np = np.sort(sr_e * np.int64(n) + dr_e)
    prior_realized_all = bool(np.all(np.isin(np.asarray(sorted(prior_keys_set), dtype=np.int64), syn_keys_np))) if prior_keys_set else True
    proto_centers_np = np.asarray([p["center"] for p in s.region_prototypes], dtype=np.float64)
    proto_centers_inside = bool(np.all(volume.contains_np(proto_centers_np)))

    meta = {
        "scaffold_type": "fixed_off_lattice_brain_volume_3d_prior_A",
        "scaffold_seed": int(s.scaffold_seed),
        "scaffold_rng_seed_used": int(scaffold_rng_seed(int(s.scaffold_seed))),
        "N": int(n),
        "E": int(len(src_np)),
        "positions_sha256_note": "positions included in topology_sha256",
        "topology_sha256": topology_arrays_sha256(topo),
        "all_positions_inside_volume": bool(np.all(inside)),
        "non_integer_position_fraction": non_integer_frac,
        "poisson_min_distance_target_um": float(min_d),
        "min_pairwise_nn_dist_um": float(cKDTree(pos_um).query(pos_um, k=2)[0][:, 1].min()),
        "region_names": list(s.region_names),
        "region_cell_counts": [int(x) for x in region_counts.tolist()],
        "region_exc_cell_counts": [int(np.sum((region_idx == r) & (is_exc > 0.5))) for r in range(r_cnt)],
        "region_inh_cell_counts": [int(np.sum((region_idx == r) & (is_exc <= 0.5))) for r in range(r_cnt)],
        "n_exc": int(np.sum(is_exc > 0.5)),
        "n_inh": int(np.sum(is_exc <= 0.5)),
        "mean_in_degree_target": float(s.mean_in_degree),
        "mean_in_degree_realized": float(in_deg_real.mean()),
        "in_degree_min": int(in_deg_real.min()),
        "in_degree_max": int(in_deg_real.max()),
        "in_degree_std": float(in_deg_real.std()),
        "out_degree_min": int(out_deg_real.min()),
        "out_degree_max": int(out_deg_real.max()),
        "out_degree_std": float(out_deg_real.std()),
        "max_in_degree_cap": max_in_deg,
        "max_out_degree_cap": max_out_deg,
        "max_synapses_cap": max_syn,
        "max_total_wiring_length_cap_um": max_wl,
        "total_wiring_length_um": float(lens_topo_np.sum()),
        "mean_wiring_length_um": float(lens_topo_np.mean()),
        "mean_wiring_length_um_std_check": float(np.abs(len_np.sum() - sum(len_list))),
        "max_wiring_length_um": float(lens_topo_np.max()),
        "synapses_by_region_pair_matrix": rp_counts.tolist(),
        "projection_weights_src_by_dst": s.projection_weights,
        "projection_weights_orientation": "row=src_region, column=dst_region",
        "forbidden_projection_pairs": forbidden_pairs,
        "forbidden_projection_edges_present": forbidden_edge_count,
        "no_autapses": bool(np.all(sr_e != dr_e)),
        "no_duplicate_edges": bool(len(np.unique(sr_e * np.int64(n) + dr_e)) == len(sr_e)),
        "delay_ticks_min": int(delays_np.min()),
        "delay_ticks_max": int(delays_np.max()),
        "delay_ticks_mean": float(delays_np.mean()),
        "delay_ticks_distinct_values": sorted(set(int(x) for x in delays_np.tolist())),
        "ring_L": int(s.ring_L),
        "ring_L_fixed_match": int(topo.L) == int(s.ring_L),
        "delay_length_pearson_r": float(np.corrcoef(delays_np, lens_topo_np)[0, 1]) if delays_np.std() > 0 else 0.0,
        "max_possible_delay_ticks_in_volume": int(max_possible_delay_e_ticks),
        "max_possible_delay_lt_ring_L": bool(max_possible_delay_e_ticks < int(s.ring_L)),
        "key_regions_exc_ge_250": bool(key_sens_vis2_outp_ok),
        "all_regions_ge_min_region_cells": bool(int(region_counts.min()) >= int(s.min_region_cells)),
        "all_region_prototype_centers_inside_volume": proto_centers_inside,
        "sensory_readout_direct_per_o_target": int(k_sp_req),
        "sensory_readout_prior_edges_total": int(len(prior_keys_set)),
        "sensory_readout_prior_all_present_in_topology": prior_realized_all,
        "sensory_readout_prior_uniform_initial_weights": True,
        "mean_in_degree_from_each_cue_patch_per_O_matrix_4x2": mean_in_deg_from_patch_per_o,
        "readout_pool_size_O": int(len(o_ids_arr)),
        "readout_mean_in_degree": float(np.mean(np.bincount(dst_np, minlength=n)[o_ids_arr])),
        "population_layout_sha256": canonical_json_sha256(pop_layout),
        "sensory_patch_sizes_4x2": [[len(p[0]), len(p[1])] for p in pop_layout["patch_ids"]],
        "sensory_patches_all_excitatory": bool(all(is_exc[c] > 0.5 for p in pop_layout["patch_ids"] for cp in p for c in cp)),
        "local_ball_candidate_count_mean_sampled": float(np.mean(max_ball_checks_sample)),
        "local_ball_candidate_count_min_sampled": int(np.min(max_ball_checks_sample)),
        "geometric_neighbour_count_sampled_mean": float(len(g_src) / n),
        "geometric_directed_pairs_total": int(len(g_src)),
        "geometric_directed_pairs_overlap_synaptic_directed": int(geom_overlap),
        "geometric_edges_equal_synaptic_edges": bool(
            len(g_src) == len(sr_e) and set(zip(g_src.tolist(), g_dst.tolist())) == set(zip(sr_e.tolist(), dr_e.tolist()))
        ),
        "spatial_index_rebuild_count": int(spatial_info["rebuild_count"]),
        "topology_mechanisms_all_false": all(v is False for v in vars(cfg.mechanisms).values()),
        "K_latent": int(cfg.input_diet.K_latent),
        "mc_cfg_sha256": canonical_json_sha256(cfg.to_dict()),
        "a3d_cfg_sha256_at_scaffold_build": a3d_cfg.config_sha256(),
        "note_on_positions_units": "positions in micrometres (um); off-lattice continuous 3D coordinates; fixed for lifetime",
    }

    # Attach fixed region_idx cleanly onto Topology pheno (already in pheno) and verify:
    if not np.array_equal(topo.phenotype_cell["region_idx"], region_idx):
        raise RuntimeError("region_idx not preserved in Topology.phenotype_cell")

    # Stash small non-tensor build metadata on Topology? Do NOT attach non-schema attrs (Topology is dataclass;
    # keep topology clean). Rebuild SpatialIndex identically via helper by caller.
    _ = spatial
    return topo, meta


def build_spatial_index_for_topology(
    topo: Topology,
    alive_mask: np.ndarray | None,
    radius_um: float,
    max_neighbors: int,
) -> SpatialIndex:
    si = SpatialIndex(default_radius=float(radius_um), max_neighbors=int(max_neighbors))
    pos_np = topo.positions.detach().cpu().numpy().astype(np.float64)
    n = int(topo.N)
    alive_np = np.ones(n, dtype=bool) if alive_mask is None else np.asarray(alive_mask, dtype=bool)
    si.rebuild_if_needed(pos_np, alive_np, geometry_version=1, force=True)
    return si
