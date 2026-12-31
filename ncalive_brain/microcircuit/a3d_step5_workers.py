"""Spawn-picklable worker functions for A3D Step 5 organization analysis and branch causal tests.

Arm A only; no E/meta/ladder/server imports. All perturbations run ONLY on branch clones loaded
fresh from SHA-verified snapshots, tagged `in_silico_model_reliance_only`, with per-edge cut and
scramble audit JSONL plus local rotating logger conservation checks.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_branch_utils import (
    IN_SILICO_TAG,
    append_jsonl,
    cut_pair_keys_on_org,
    expected_fixed_m_env_array,
    logger_branch_stats,
    open_branch_organism,
    organism_event_counters,
    set_fixed_recovery_task,
    sha256_int64_sorted,
    step_branch_collect_m_env,
)
from ncalive_brain.microcircuit.a3d_edge_accounting import (
    graph_summary_keys,
    resolve_pair_keys_to_eids,
    s_ampa_partition_accounting,
)
from ncalive_brain.microcircuit.a3d_hashes import sha256_file, topology_arrays_sha256
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd, run_stream_on_frozen_clone
from ncalive_brain.microcircuit.a3d_runtime import permute_pathway_strengths_inplace
from ncalive_brain.microcircuit.a3d_sparse_graph import (
    coactivity_correlation_and_graph,
    community_size_stats,
    erdos_renyi_edges,
    label_propagation_undirected,
    spatial_degree_preserving_null_edges,
    modularity_undirected,
    region_pair_matrices,
    shortest_path_summary_from_sources,
    sparse_motif_stats,
    undirected_binary_csr,
    within_between_r_stats,
)
from ncalive_brain.microcircuit.a3d_step2_workers import _init_phys_state_sha, _setup_worker
from ncalive_brain.microcircuit.a3d_structural import BIRTH_CAUSES, PRUNE_CAUSES
from ncalive_brain.microcircuit.a3d_step3_workers import _window_graph_invariants
def e_modules_imported_count() -> int:
    return int(sum(1 for m in ("ncalive_brain.microcircuit.meta", "ncalive_brain.microcircuit.ladder", "ncalive_brain.microcircuit.ladder_run", "ncalive_brain.microcircuit.eng") if m in sys.modules))


def _f(x: Any) -> float:
    return float(x)


def _b(x: Any) -> bool:
    return bool(x)


def _np_i64(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.int64)
    return np.asarray(x, dtype=np.int64)


def _np_f64(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64)
    return np.asarray(x, dtype=np.float64)


MAPPINGS_3 = ("A_orig", "B_map", "seq_or_route")


def mapping_stream_spec(mapping: str, c_A: int, c_B: int, variant: str = "fallback_routing") -> tuple[str, int, int]:
    if mapping == "A_orig":
        return "cue_response", 0, int(c_A)
    if mapping == "B_map":
        return "cue_response", 1, int(c_B)
    if mapping == "seq_or_route":
        if variant == "sequence":
            return "sequence", 3, 0
        return "source_localization", 3, int(c_B)
    raise ValueError(f"unknown mapping {mapping}")


def stream_probe_compact(
    eng: Any,
    mapping: str,
    c_A: int,
    c_B: int,
    variant: str,
    stream_seed: int,
    n_trials: int,
) -> dict[str, Any]:
    mode, cs, cp = mapping_stream_spec(mapping, c_A, c_B, variant)
    r = run_stream_on_frozen_clone(
        eng,
        n_trials=int(n_trials),
        stream_seed=int(stream_seed),
        probe_c_plus_override=int(cp),
        probe_cue_set_override=int(cs),
        phase_origin_tick=None,
        n_bins=6,
        probe_mode_override=str(mode),
    )
    return {
        "o_ro_diff_hz": _f(r["o_ro_diff_hz"]),
        "o_anticip_diff_hz": _f(r["o_anticip_diff_hz"]),
        "o_postcue_diff_hz": _f(r["o_postcue_diff_hz"]),
        "mean_o_ro_rate_hz": _f(r["mean_o_ro_rate_hz"]),
        "mean_e_rate_hz": _f(r["mean_e_rate_hz"]),
        "mean_o_ro_rate_target1_hz": _f(r["o_ro_rate_target1_hz"]),
        "mean_o_ro_rate_target0_hz": _f(r["o_ro_rate_target0_hz"]),
        "nonfinite_ok": _b(r["nonfinite_ok"]),
        "weights_frozen_bitwise": _b(r["weights_frozen_bitwise_on_stream"]),
        "stream_seed": int(stream_seed),
        "n_trials": int(n_trials),
        "probe_mode": str(mode),
        "probe_cue_set": int(cs),
        "probe_c_plus": int(cp),
    }


def selectivity_probe_bundle(eng_bare: Any, seed: int, c_A: int, c_B: int, variant: str, stream_trials: int, ind_stream_seed: int) -> dict[str, Any]:
    """Symmetric A_orig and B_map stream contrasts on BOTH 777 and independent ind streams (+ route descriptive)."""
    a_777 = stream_probe_compact(eng_bare, "A_orig", c_A, c_B, variant, 777, stream_trials)
    a_ind = stream_probe_compact(eng_bare, "A_orig", c_A, c_B, variant, int(ind_stream_seed), stream_trials)
    b_777 = stream_probe_compact(eng_bare, "B_map", c_A, c_B, variant, 777, stream_trials)
    b_ind = stream_probe_compact(eng_bare, "B_map", c_A, c_B, variant, int(ind_stream_seed), stream_trials)
    r_777 = stream_probe_compact(eng_bare, "seq_or_route", c_A, c_B, variant, 777, stream_trials)
    all_ok = bool(
        all(p["nonfinite_ok"] and p["weights_frozen_bitwise"] for p in (a_777, a_ind, b_777, b_ind, r_777))
    )
    return {
        "A_o_ro_777": a_777["o_ro_diff_hz"],
        "A_o_ant_777": a_777["o_anticip_diff_hz"],
        "A_o_ro_ind": a_ind["o_ro_diff_hz"],
        "A_o_ant_ind": a_ind["o_anticip_diff_hz"],
        "B_o_ro_777": b_777["o_ro_diff_hz"],
        "B_o_ant_777": b_777["o_anticip_diff_hz"],
        "B_o_ro_ind": b_ind["o_ro_diff_hz"],
        "B_o_ant_ind": b_ind["o_anticip_diff_hz"],
        "R_o_ro_777": r_777["o_ro_diff_hz"],
        "A_mean_o_ro_rate_hz_777": a_777["mean_o_ro_rate_hz"],
        "B_mean_o_ro_rate_hz_777": b_777["mean_o_ro_rate_hz"],
        "mean_e_rate_hz_probe_A": a_777["mean_e_rate_hz"],
        "nonfinite_ok": all_ok,
        "weights_frozen_bitwise_all": all_ok,
    }


def record_panel_spikes(
    engine: Any,
    sample_ids_np: np.ndarray,
    total_ticks: int,
    bin_ticks: int,
    stream_seed: int,
    mode_override: str | None,
    cue_set_override: int | None,
    c_plus_override: int | None,
    spontaneous: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Record binned spikes on fixed `sample_ids` panel on a fresh frozen clone.

    Task branch sets the exact 9 task fields of `_record_direct` (a3d_probe.py lines 85-92) so
    activity is bitwise-identical to `run_stream_on_frozen_clone` under matching parameters.
    """
    cl = engine.clone()
    cl.plasticity_enabled = False
    cl.rule.set_frozen(True)
    cl.state.cfg = cl.cfg
    reg = cl.reg
    sa_idx = reg.e_idx("s_ampa")
    o_ids_np = np.asarray(cl.task.readout_ids, dtype=np.int64) if cl.task is not None else np.zeros(0, dtype=np.int64)
    n_o = max(1, int(o_ids_np.size))
    is_exc_np = np.asarray(cl.topo.phenotype_cell["is_exc"], dtype=np.float64) > 0.5

    period = int(cl.task.period_ticks) if cl.task is not None else 120
    origin = int(cl.tick)
    t_start = int(cl.tick)
    total_ticks_i = int(total_ticks)
    bin_ticks_i = int(bin_ticks)
    if total_ticks_i % bin_ticks_i != 0:
        raise ValueError("total_ticks must be divisible by bin_ticks")
    n_bins_tot = total_ticks_i // bin_ticks_i

    t = cl.task
    if spontaneous:
        cl.task = None
        cl.state.m_env.zero_()
        cl.state.m_env_prev.zero_()
        cl.stim_buffer.zero_()
    else:
        t.stream_seed = int(stream_seed)
        t.phase_origin_tick = int(origin)
        t.probe_c_plus_override = None if c_plus_override is None else int(c_plus_override)
        t.probe_cue_set_override = None if cue_set_override is None else int(cue_set_override)
        t.probe_mode_override = None if mode_override is None else str(mode_override)
        t.shuffled_reward = False
        t.manual_m_ticks = 0
        t.manual_m_val = 0.0
        if (int(cl.tick) - int(t.phase_origin_tick)) % int(t.period_ticks) != 0:
            raise ValueError("phase_origin_tick not aligned to period")

    t = cl.task
    ro_start = int(t.ro_start_ticks) if not spontaneous and t is not None else 0
    ro_end = int(t.ro_end_ticks) if not spontaneous and t is not None else 0
    dt_ms = float(cl.cfg.plant.dt_ms)
    dt_s = dt_ms / 1000.0
    ro_dur_s = max(1e-9, (ro_end - ro_start) * dt_s)
    if not spontaneous and t is not None:
        labels = [t.trial_info_at_tick(origin + j * int(t.period_ticks) + 1) for j in range(max(1, total_ticks_i // int(t.period_ticks)))]
        y_target = np.array([int(d["y_target"]) for d in labels], dtype=np.int64)
        period = int(t.period_ticks)
    else:
        y_target = np.zeros(max(1, total_ticks_i // max(1, period)), dtype=np.int64)

    sa_before = cl.state.edge_ch[:, :, sa_idx].detach().clone()
    src_before = cl.topo.edge_src.detach().clone()
    dst_before = cl.topo.edge_dst.detach().clone()

    s_bins = np.zeros((n_bins_tot, int(sample_ids_np.size)), dtype=np.float64)
    n_trials_rec = max(1, total_ticks_i // max(1, period))
    o_ro_counts = np.zeros(n_trials_rec, dtype=np.float64)
    e_spk_sum = 0.0
    i_spk_sum = 0.0

    with torch.no_grad():
        for i in range(total_ticks_i):
            spk = cl.step_one()[0]
            s_np = spk.detach().cpu().numpy()
            samp = s_np[sample_ids_np]
            b_idx = i // bin_ticks_i
            s_bins[b_idx] += samp
            e_spk_sum += float(s_np[is_exc_np].sum())
            i_spk_sum += float(s_np[~is_exc_np].sum())
            if not spontaneous and period > 0:
                tr_mod = i % period
                if ro_start <= tr_mod < ro_end:
                    j = min(n_trials_rec - 1, i // period)
                    o_ro_counts[j] += float(s_np[o_ids_np].sum())

    weights_frozen = bool(torch.equal(sa_before, cl.state.edge_ch[:, :, sa_idx].detach()))
    topo_unch = bool(torch.equal(src_before, cl.topo.edge_src) and torch.equal(dst_before, cl.topo.edge_dst))
    nonfinite_ok = bool(torch.isfinite(cl.state.cell_ch).all().item() and torch.isfinite(cl.state.edge_ch).all().item())
    m_env_abs_max = float(cl.state.m_env.abs().max().detach().item())
    total_dur_s = max(1e-9, total_ticks_i * dt_s)
    n_exc = max(1, int(is_exc_np.sum()))
    n_inh = max(1, int((~is_exc_np).sum()))

    summary: dict[str, Any] = {
        "start_tick": t_start,
        "end_tick": int(cl.tick),
        "ticks": int(total_ticks_i),
        "mean_e_rate_hz": e_spk_sum / n_exc / total_dur_s,
        "mean_i_rate_hz": i_spk_sum / n_inh / total_dur_s,
        "nonfinite_ok": nonfinite_ok,
        "weights_frozen_bitwise": weights_frozen,
        "topology_unchanged_bitwise": topo_unch,
        "m_env_abs_max_end": m_env_abs_max,
        "panel_mean_rate_hz": float(s_bins.sum() / max(1.0, float(total_ticks_i) * dt_s) / max(1, int(sample_ids_np.size))),
    }
    if not spontaneous and y_target.size >= 2 and y_target.size == o_ro_counts.size:
        o_ro_hz = o_ro_counts / (n_o * ro_dur_s)
        m1 = y_target == 1
        m0 = y_target == 0
        r1 = float(o_ro_hz[m1].mean()) if m1.any() else 0.0
        r0 = float(o_ro_hz[m0].mean()) if m0.any() else 0.0
        summary["o_ro_diff_hz"] = float(r1 - r0)
        summary["mean_o_ro_rate_hz"] = float(o_ro_hz.mean())
    del cl
    gc.collect()
    return s_bins, summary


def _panel_coactivity_block(s_bins: np.ndarray, k_coact: int, lp_max_iter: int = 50) -> tuple[dict[str, Any], list[int]]:
    r, w_sym, meta = coactivity_correlation_and_graph(s_bins, k_coact=k_coact)
    labels, lp_info = label_propagation_undirected(w_sym, max_iter=int(lp_max_iter), weighted=True)
    q = modularity_undirected(w_sym, labels)
    cs = community_size_stats(labels)
    wbr = within_between_r_stats(r, labels)
    out = {
        **meta,
        "modularity_Q": _f(q),
        **cs,
        **wbr,
        "lp_converged_no_change": _b(lp_info["converged_no_change"]),
        "lp_periodic_cycle_detected": _b(lp_info["periodic_cycle_detected"]),
        "lp_n_iterations_run": int(lp_info["n_iterations_run"]),
    }
    return out, [int(x) for x in labels.tolist()]


def _coactivity_worker_part(eng: Any, job: dict[str, Any], sample_ids_np: np.ndarray, c_A: int) -> dict[str, Any]:
    n_trials = int(job["coact_n_trials"])
    period = int(eng.task.period_ticks)
    bin_ticks = int(job.get("bin_ticks", 10))
    k_coact = int(job.get("k_coact", 10))
    c_B = int(job["c_B"])

    s_777, summ_777 = record_panel_spikes(
        eng, sample_ids_np, n_trials * period, bin_ticks, 777, "cue_response", 0, c_A, spontaneous=False,
    )
    b777, l777 = _panel_coactivity_block(s_777, k_coact, int(job.get("coact_lp_max_iter", 50)))

    ind_stream = int(job.get("coact_second_stream_seed", 888))
    s_888, summ_888 = record_panel_spikes(
        eng, sample_ids_np, n_trials * period, bin_ticks, ind_stream, "cue_response", 0, c_A, spontaneous=False,
    )
    b888, l888 = _panel_coactivity_block(s_888, k_coact, int(job.get("coact_lp_max_iter", 50)))

    spont_ticks = int(job.get("spont_ticks", 2400))
    spont_ticks = (spont_ticks // bin_ticks) * bin_ticks
    s_sp, summ_sp = record_panel_spikes(
        eng, sample_ids_np, spont_ticks, bin_ticks, 0, None, None, None, spontaneous=True,
    )
    bsp, lsp = _panel_coactivity_block(s_sp, k_coact, int(job.get("coact_lp_max_iter", 50)))

    from ncalive_brain.microcircuit.a3d_sparse_graph import ari_labels

    cross = {
        "ari_comm_777_vs_888": _f(ari_labels(l777, l888)),
        "ari_comm_777_vs_spont": _f(ari_labels(l777, lsp)),
        "o_ro_diff_777_recorder": summ_777.get("o_ro_diff_hz"),
        "o_ro_diff_888_recorder": summ_888.get("o_ro_diff_hz"),
        "mean_e_rate_777_recorder": summ_777["mean_e_rate_hz"],
        "mean_e_rate_spont_recorder": summ_sp["mean_e_rate_hz"],
        "spont_m_env_abs_max": _f(summ_sp["m_env_abs_max_end"]),
        "all_recordings_nonfinite_ok": _b(summ_777["nonfinite_ok"] and summ_888["nonfinite_ok"] and summ_sp["nonfinite_ok"]),
        "all_recordings_weights_frozen_bitwise": _b(
            summ_777["weights_frozen_bitwise"] and summ_888["weights_frozen_bitwise"] and summ_sp["weights_frozen_bitwise"]
        ),
        "all_recordings_topology_unchanged": _b(
            summ_777["topology_unchanged_bitwise"] and summ_888["topology_unchanged_bitwise"] and summ_sp["topology_unchanged_bitwise"]
        ),
        "n_sampled_cells": int(sample_ids_np.size),
        "sample_ids_sha256": hashlib.sha256(np.asarray(sample_ids_np, dtype=np.int64).tobytes()).hexdigest(),
    }
    raw_labels = {
        "coact_777": l777,
        "coact_888": l888,
        "coact_spont": lsp,
    }
    return {"coact_777": b777, "coact_888": b888, "coact_spont": bsp, "coact_cross": cross}, raw_labels


def worker_step5_snapshot_analysis(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    row: dict[str, Any] = {
        "worker_kind": "s5_snapshot",
        "job_key": str(job["job_key"]),
        "arm_label": str(job["arm_label"]),
        "seed": int(job["seed"]),
        "stage_index": int(job["stage_index"]),
        "code_version": str(code_version()),
        "bptt_horizon_ms": 0.0,
        "comparison_type": "unmatched_prediction",
    }
    eng = None
    try:
        snap_p = Path(job["snapshot_path"])
        if str(job.get("expected_snapshot_file_sha256", "")) and sha256_file(snap_p) != str(job["expected_snapshot_file_sha256"]):
            raise RuntimeError("snapshot file SHA-256 mismatch on load in snapshot worker")
        sd = load_checkpoint_file(str(snap_p), map_location="cpu")
        eng = build_engine_from_org_sd(sd, device="cpu")
        eng.plasticity_enabled = False
        eng.rule.set_frozen(True)

        N = int(eng.N)
        topo = eng.topo
        src = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        pos = topo.positions.detach().cpu().numpy().astype(np.float64)
        ri = np.asarray(topo.phenotype_cell["region_idx"], dtype=np.int64)
        is_exc = np.asarray(topo.phenotype_cell["is_exc"], dtype=np.float64) > 0.5
        reg = eng.reg
        ec = eng.state.edge_ch[0].detach().cpu().numpy().astype(np.float64)
        sa = ec[:, reg.e_idx("s_ampa")]
        sg = ec[:, reg.e_idx("s_gaba")]
        s_drive = np.where(is_exc[src], sa, sg)
        dly = topo.edge_delay.detach().cpu().numpy().astype(np.int64)
        len_um = topo.edge_len_um.detach().cpu().numpy().astype(np.float64)

        gk = graph_summary_keys(src, dst, N)
        ukeys = gk.pop("unique_keys_sorted")
        del ukeys
        in_deg = np.bincount(dst, minlength=N)
        out_deg = np.bincount(src, minlength=N)
        tot_wl = float(len_um.sum())
        caps = dict(job["caps"])
        a3d_cfg_d = sd["a3d_config_dict"]
        proj_w = np.asarray(a3d_cfg_d["scaffold"]["projection_weights"], dtype=np.float64)
        forbidden_proj_edges = int(np.sum(proj_w[ri[src], ri[dst]] == 0.0))

        graph_checks = {
            "no_duplicates": _b(gk["no_duplicates"]),
            "no_autapses": _b(gk["no_autapses"]),
            "endpoints_in_range": _b(gk["endpoints_in_range"]),
            "edge_count_cap_ok": _b(int(src.size) <= int(caps["max_synapses_cap"])),
            "max_in_degree_cap_ok": _b(int(in_deg.max(initial=0)) <= int(caps["max_in_degree_cap"])),
            "max_out_degree_cap_ok": _b(int(out_deg.max(initial=0)) <= int(caps["max_out_degree_cap"])),
            "wiring_length_cap_ok": _b(tot_wl <= float(caps["max_wiring_length_um_cap"]) + 1e-6),
            "zero_forbidden_projection_edges": _b(forbidden_proj_edges == 0),
        }
        graph_checks["all_graph_checks_ok"] = _b(all(graph_checks.values()))

        motif_stats = sparse_motif_stats(src, dst, pos, N)
        u_bin = undirected_binary_csr(src, dst, N)
        s_lbl, s_lp_info = label_propagation_undirected(u_bin, max_iter=int(job.get("struct_lp_max_iter", 30)), weighted=False)
        s_q = modularity_undirected(u_bin, s_lbl)
        s_cs = community_size_stats(s_lbl)
        # Dominant-region purity among non-tiny communities (size >= 20).
        big_purities = []
        for c_id in range(int(s_lbl.max()) + 1 if s_lbl.size else 0):
            m = s_lbl == c_id
            sz = int(m.sum())
            if sz >= 20:
                rc = np.bincount(ri[m], minlength=6)
                big_purities.append(float(rc.max() / sz))
        struct_comm = {
            **s_cs,
            "modularity_Q_undirected_binary": _f(s_q),
            "lp_converged_no_change": _b(s_lp_info["converged_no_change"]),
            "lp_periodic_cycle_detected": _b(s_lp_info["periodic_cycle_detected"]),
            "lp_n_iterations_run": int(s_lp_info["n_iterations_run"]),
            "mean_dominant_region_purity_size_ge_20": (float(np.mean(big_purities)) if big_purities else None),
            "n_communities_size_ge_20": int(len(big_purities)),
        }

        region_mats = region_pair_matrices(src, dst, ri, sa, s_drive, 6)

        o_ids = np.asarray(eng.task.readout_ids, dtype=np.int64)
        patch_a = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng.task.patch_ids[0]]).astype(np.int64)
        patch_b = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng.task.patch_ids[1]]).astype(np.int64)
        sens_ids = np.where(ri == 0)[0].astype(np.int64)
        path_sens = shortest_path_summary_from_sources(src, dst, s_drive, N, sens_ids, o_ids)
        path_pa = shortest_path_summary_from_sources(src, dst, s_drive, N, patch_a, o_ids)
        path_pb = shortest_path_summary_from_sources(src, dst, s_drive, N, patch_b, o_ids)

        o_cell_mask = np.zeros(N, dtype=bool)
        o_cell_mask[o_ids] = True
        sens_cell_mask = np.zeros(N, dtype=bool)
        sens_cell_mask[sens_ids] = True
        pa_cell_mask = np.zeros(N, dtype=bool)
        pa_cell_mask[patch_a] = True
        into_o = o_cell_mask[dst]
        n_in_o = max(1, int(into_o.sum()))
        sa_in_o = max(1e-12, float(sa[into_o].sum()))
        sd_in_o = max(1e-12, float(s_drive[into_o].sum()))
        sens_to_o_m = into_o & sens_cell_mask[src]
        pa_to_o_m = into_o & pa_cell_mask[src]
        direct_stats = {
            "n_incoming_edges_to_O": int(into_o.sum()),
            "sum_s_ampa_into_O": float(sa[into_o].sum()),
            "sum_s_drive_into_O": float(s_drive[into_o].sum()),
            "n_edges_sens_region_to_O": int(sens_to_o_m.sum()),
            "frac_incoming_edges_from_sens_region": float(sens_to_o_m.sum() / n_in_o),
            "frac_in_s_ampa_sum_from_sens_region": float(sa[sens_to_o_m].sum() / sa_in_o),
            "frac_in_s_drive_sum_from_sens_region": float(s_drive[sens_to_o_m].sum() / sd_in_o),
            "n_edges_patchA_to_O": int(pa_to_o_m.sum()),
            "frac_incoming_edges_from_patchA": float(pa_to_o_m.sum() / n_in_o),
            "frac_in_s_ampa_sum_from_patchA": float(sa[pa_to_o_m].sum() / sa_in_o),
        }

        phys_sha_before_probes = _init_phys_state_sha(eng.state)
        sa_sha_before_probes = hashlib.sha256(sa.tobytes()).hexdigest()

        # Probe streams on fresh bare engine (also compared to official Step 4 stored values when supplied).
        stream_probes = {}
        for mname in MAPPINGS_3:
            stream_probes[mname] = stream_probe_compact(eng, mname, int(job["c_A"]), int(job["c_B"]), str(job.get("variant", "fallback_routing")), 777, int(job.get("stream_probe_trials", 24)))
        step4_diffs = {}
        off_ref = job.get("official_ref_probes") or {}
        for mname in MAPPINGS_3:
            if mname in off_ref and off_ref[mname] is not None:
                step4_diffs[mname] = _f(abs(float(stream_probes[mname]["o_ro_diff_hz"]) - float(off_ref[mname]["o_ro_diff_hz"])))

        sample_ids_np = np.asarray(job["sample_ids"], dtype=np.int64)
        ca_block, raw_ca = _coactivity_worker_part(eng, job, sample_ids_np, int(job["c_A"]))
        phys_sha = _init_phys_state_sha(eng.state)
        topo_sha = topology_arrays_sha256(topo)

        row.update(
            {
                "a3d_config_dict": a3d_cfg_d,
                "e_modules_imported_count": int(e_modules_imported_count()),
                "canonical_engine_physics_unchanged_by_all_probes": bool(phys_sha_before_probes == phys_sha and sa_sha_before_probes == hashlib.sha256(sa.tobytes()).hexdigest()),
                "rule_parameters_count": int(len(list(eng.rule.parameters()))),
                "K_latent": int(eng.cfg.input_diet.K_latent),
                "mechanisms_all_false": bool(all(v is False for v in vars(eng.cfg.mechanisms).values())),
                "ok": True,
                "error": None,
                "tick": int(eng.tick),
                "E": int(src.size),
                "E_init_expected": int(job.get("E_init_expected", src.size)),
                "total_wiring_length_um": tot_wl,
                "mean_wiring_length_um": float(len_um.mean()) if len_um.size else 0.0,
                "mean_s_ampa": float(sa.mean()),
                "s_ampa_std": float(sa.std()),
                "max_in_deg": int(in_deg.max(initial=0)),
                "max_out_deg": int(out_deg.max(initial=0)),
                "mean_in_deg": float(in_deg.mean()),
                "graph_checks": graph_checks,
                "motif_stats": motif_stats,
                "struct_comm": struct_comm,
                "region_matrices": region_mats,
                "path_sens_to_O": path_sens,
                "path_patchA_to_O": path_pa,
                "path_patchB_to_O": path_pb,
                "direct_O_input_stats": direct_stats,
                "stream_probes_777": stream_probes,
                "step4_official_stream_reprobe_abs_diffs": step4_diffs,
                "step4_official_reprobe_max_abs_diff": (max(step4_diffs.values()) if step4_diffs else None),
                "snapshot_init_phys_state_sha": phys_sha,
                "topology_sha256": topo_sha,
                "s_ampa_tensor_sha256": hashlib.sha256(sa.tobytes()).hexdigest(),
                **ca_block,
                "raw_labels": {**raw_ca, "struct": [int(x) for x in s_lbl.tolist()]},
                "wall_time_sec": float(time.time() - t0),
            }
        )
    except Exception as exc:
        row.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]})
    finally:
        if eng is not None:
            del eng
        gc.collect()
    return row


def worker_step5_motif_nulls(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    out: dict[str, Any] = {
        "worker_kind": "s5_motif_nulls",
        "graph_key": str(job["graph_key"]),
        "family": str(job["family"]),
        "chunk_index": int(job["chunk_index"]),
        "code_version": str(code_version()),
        "bptt_horizon_ms": 0.0,
    }
    try:
        sd = load_checkpoint_file(str(job["snapshot_path"]), map_location="cpu")
        eng = build_engine_from_org_sd(sd, device="cpu")
        topo = eng.topo
        src = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        pos = topo.positions.detach().cpu().numpy().astype(np.float64)
        n = int(topo.N)
        e_obs = int(src.size)
        family = str(job["family"])
        null_seeds = [int(x) for x in job["null_seeds"]]
        n_stats: list[dict[str, Any]] = []
        inv_all: list[bool] = []
        acc_swaps: list[int] = []
        for ns in null_seeds:
            ts = time.time()
            rng = np.random.default_rng(int(ns))
            if family == "spatial":
                sn, dn, ninfo = spatial_degree_preserving_null_edges(
                    src, dst, pos, int(job["n_swap_attempts"]), rng,
                    bin_width_um=float(job.get("bin_width_um", 50.0)),
                    enforce_each_edge_bin_preserved=bool(job.get("enforce_each_edge_bin_preserved", True)),
                )
                inv_all.append(bool(ninfo["all_null_invariants_ok"]))
                acc_swaps.append(int(ninfo["accepted_swaps"]))
            elif family == "er":
                sn, dn, ninfo = erdos_renyi_edges(n, e_obs, rng)
                ok = bool(ninfo["exact_M"] and ninfo["no_autapses"])
                inv_all.append(ok)
            else:
                raise ValueError(f"unknown motif null family {family}")
            st = sparse_motif_stats(sn, dn, pos, n)
            st["wall_ms_this_null"] = float((time.time() - ts) * 1000.0)
            n_stats.append(st)
            del sn, dn
        del eng
        out.update(
            {
                "ok": True,
                "error": None,
                "null_stats_list": n_stats,
                "null_invariants_ok_list": inv_all,
                "all_null_invariants_ok": _b(all(inv_all) and len(inv_all) == len(null_seeds)),
                "n_null_returned": len(n_stats),
                "accepted_swaps_values": acc_swaps,
                "accepted_swaps_mean": (float(np.mean(acc_swaps)) if acc_swaps else None),
                "wall_time_sec": float(time.time() - t0),
            }
        )
        gc.collect()
    except Exception as exc:
        out.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]})
    return out


def worker_step5_causal_pre_probe(job: dict[str, Any]) -> dict[str, Any]:
    """One pre-perturbation selectivity bundle per seed on late wps snapshot (shared with all branches of that seed)."""
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    eng = None
    try:
        sd = load_checkpoint_file(str(job["snapshot_path"]), map_location="cpu")
        eng = build_engine_from_org_sd(sd, device="cpu")
        eng.plasticity_enabled = False
        eng.rule.set_frozen(True)
        phys_sha = _init_phys_state_sha(eng.state)
        b = selectivity_probe_bundle(
            eng, int(job["seed"]), int(job["c_A"]), int(job["c_B"]), str(job.get("variant", "fallback_routing")),
            int(job.get("stream_probe_trials", 24)), int(job["ind_stream_seed"]),
        )
        return {
            "worker_kind": "s5_causal_pre_probe",
            "seed": int(job["seed"]),
            "ok": True,
            "error": None,
            "code_version": str(code_version()),
            "bptt_horizon_ms": 0.0,
            "pre_init_phys_state_sha": phys_sha,
            "pre_bundle": b,
            "tick": int(eng.tick),
            "wall_time_sec": float(time.time() - t0),
        }
    except Exception as exc:
        return {
            "worker_kind": "s5_causal_pre_probe", "seed": int(job["seed"]), "ok": False,
            "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:],
            "code_version": str(code_version()),
        }
    finally:
        if eng is not None:
            del eng
        gc.collect()


def _apply_scramble_by_keys(
    org: A3DOrganism,
    perm_keys: list[int] | np.ndarray,
    rng_seed: int,
    branch_role: str,
    audit_jsonl_path: str | Path,
) -> dict[str, Any]:
    topo = org.engine.topo
    n = int(topo.N)
    src = topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    q_keys = np.unique(np.asarray(perm_keys, dtype=np.int64).reshape(-1))
    reg = org.engine.reg
    sa_idx = reg.e_idx("s_ampa")
    sn_idx = reg.e_idx("s_nmda")
    sg_idx = reg.e_idx("s_gaba")
    if q_keys.size == 0:
        return {
            "n_perm_requested_keys": 0, "n_selected": 0, "all_requested_keys_found": True,
            "multiset_s_ampa_preserved": True, "multiset_s_nmda_preserved": True, "multiset_s_gaba_preserved": True,
            "unselected_weights_unchanged_bitwise": True, "n_changed_s_ampa": 0,
            "audit_records_written": 0, **IN_SILICO_TAG,
        }
    eids, info = resolve_pair_keys_to_eids(src, dst, n, q_keys)
    if not info["all_found"]:
        raise ValueError(f"scramble keys missing: {info['missing_count']}")
    m_sc = np.zeros(int(org.engine.E), dtype=bool)
    m_sc[eids] = True
    ec = org.engine.state.edge_ch
    with torch.no_grad():
        sa_b = ec[0, :, sa_idx].detach().clone()
        sn_b = ec[0, :, sn_idx].detach().clone()
        sg_b = ec[0, :, sg_idx].detach().clone()
    edge_exc_np = (topo.edge_src_is_exc > 0.5).detach().cpu().numpy()
    rng_np = np.random.default_rng(int(rng_seed))
    sc_res = permute_pathway_strengths_inplace(ec, m_sc, edge_exc_np, sa_idx, sn_idx, sg_idx, rng_np)
    with torch.no_grad():
        sa_a = ec[0, :, sa_idx].detach().clone()
        sn_a = ec[0, :, sn_idx].detach().clone()
        sg_a = ec[0, :, sg_idx].detach().clone()

    def _msame(x: torch.Tensor, y: torch.Tensor) -> bool:
        return bool(torch.equal(torch.sort(x).values, torch.sort(y).values))

    ms_sa = _msame(sa_b, sa_a)
    ms_sn = _msame(sn_b, sn_a)
    ms_sg = _msame(sg_b, sg_a)
    unsel_sa_same = bool(torch.equal(sa_b[~m_sc], sa_a[~m_sc]))
    unsel_sn_same = bool(torch.equal(sn_b[~m_sc], sn_a[~m_sc]))
    unsel_sg_same = bool(torch.equal(sg_b[~m_sc], sg_a[~m_sc]))
    unsel_ok = bool(unsel_sa_same and unsel_sn_same and unsel_sg_same)
    m_sc_t = torch.as_tensor(m_sc, dtype=torch.bool, device=sa_a.device)
    n_changed_sa = int(torch.sum((sa_a != sa_b) & m_sc_t).item()) if eids.size else 0

    sa_bn = sa_b.numpy().astype(np.float64)
    sa_an = sa_a.numpy().astype(np.float64)
    sn_bn = sn_b.numpy().astype(np.float64)
    sn_an = sn_a.numpy().astype(np.float64)
    sg_bn = sg_b.numpy().astype(np.float64)
    sg_an = sg_a.numpy().astype(np.float64)
    t_now = int(org.tick)
    lstep = int(org.lifetime_step)
    recs = []
    for e in eids.tolist():
        recs.append(
            {
                "event_type": "pathway_scramble_weight_change_audit",
                "tick": t_now,
                "lifetime_step": lstep,
                "src": int(src[e]),
                "dst": int(dst[e]),
                "edge_index": int(e),
                "branch_role": str(branch_role),
                "cause": "scramble_pathway_branch",
                "s_ampa_before": float(sa_bn[e]),
                "s_ampa_after": float(sa_an[e]),
                "ds_ampa": float(sa_an[e] - sa_bn[e]),
                "s_nmda_before": float(sn_bn[e]),
                "s_nmda_after": float(sn_an[e]),
                "s_gaba_before": float(sg_bn[e]),
                "s_gaba_after": float(sg_an[e]),
                **IN_SILICO_TAG,
            }
        )
    append_jsonl(audit_jsonl_path, recs)
    org.engine.events.emit(
        lstep, "intervention", "pathway_scramble_branch",
        ids={"count": int(eids.size)},
        values={
            "n_selected": int(eids.size), "n_exc_edges_in_permutation": int(sc_res["n_exc_edges_in_permutation"]),
            "n_inh_edges_in_permutation": int(sc_res["n_inh_edges_in_permutation"]),
            "multiset_preserved": bool(ms_sa and ms_sn and ms_sg), **IN_SILICO_TAG,
        },
    )
    return {
        "n_perm_requested_keys": int(q_keys.size),
        "n_selected": int(eids.size),
        "all_requested_keys_found": True,
        "n_exc_edges_in_permutation": int(sc_res["n_exc_edges_in_permutation"]),
        "n_inh_edges_in_permutation": int(sc_res["n_inh_edges_in_permutation"]),
        "multiset_s_ampa_preserved": ms_sa,
        "multiset_s_nmda_preserved": ms_sn,
        "multiset_s_gaba_preserved": ms_sg,
        "unselected_weights_unchanged_bitwise": unsel_ok,
        "n_changed_s_ampa": n_changed_sa,
        "audit_records_written": int(len(recs)),
        "perm_keys_sorted_sha256": sha256_int64_sorted(q_keys),
        **IN_SILICO_TAG,
    }


def worker_step5_causal_perturb(job: dict[str, Any]) -> dict[str, Any]:
    """Base causal branch: load late wps snapshot, verify init SHA, perturb on branch, acute frozen probes, save post state."""
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    family = str(job["family"])
    role = str(job["role"])
    seed = int(job["seed"])
    branch_id = str(job["branch_base_id"])
    row: dict[str, Any] = {
        "worker_kind": "s5_causal_perturb",
        "branch_base_id": branch_id,
        "family": family,
        "role": role,
        "seed": seed,
        "code_version": str(code_version()),
        "bptt_horizon_ms": 0.0,
        **IN_SILICO_TAG,
    }
    org = None
    try:
        snap_p = Path(job["snapshot_path"])
        if sha256_file(snap_p) != str(job["expected_snapshot_file_sha256"]):
            raise RuntimeError("input late wps snapshot file SHA mismatch")
        org = open_branch_organism(
            snap_p, job["work_root"], branch_id,
            arm_condition=None, enable_logging=True, record_major=True, clean_log_dir=True,
        )
        loaded_tick = int(org.tick)
        loaded_lifetime_step = int(org.lifetime_step)
        init_sha = _init_phys_state_sha(org.engine.state)
        init_sha_ok = bool(init_sha == str(job["expected_init_phys_sha"]))
        init_counters = organism_event_counters(org)
        positions_start = org.engine.topo.positions.detach().clone()

        prep = dict(job["prep"])
        audit_path = Path(job["work_root"]) / branch_id / "perturb_audit.jsonl"
        pert_meta: dict[str, Any]
        if family == "assembly":
            keys = prep["perturb_cut_keys"] if role == "perturb_internal_cut" else (prep["control_cut_keys"] if role == "control_random_local_pool_cut" else [])
            if role == "sham":
                pert_meta = cut_pair_keys_on_org(org, [], "prune_lesion_assembly_sham", "sham", role, audit_path)
                pert_meta["is_sham_noop"] = True
            else:
                cause = "prune_lesion_assembly_internal" if role == "perturb_internal_cut" else "prune_lesion_assembly_control_random"
                pert_meta = cut_pair_keys_on_org(org, keys, cause, "candidate_assembly_synaptic_cut", role, audit_path)
                pert_meta["is_sham_noop"] = False
        elif family == "pathway_scramble":
            keys = prep["perturb_perm_keys"] if role == "perturb_target_pathway" else (prep["control_perm_keys"] if role == "control_matched_stratum_permutation" else [])
            perm_seed = int(prep["scramble_rng_seed"])
            pert_meta = _apply_scramble_by_keys(org, keys, perm_seed, role, audit_path)
        elif family == "central_vs_random_lesion":
            keys = prep["perturb_cut_keys"] if role == "lesion_central_into_O" else (prep["control_cut_keys"] if role == "lesion_random_from_same_O_pool" else [])
            if role == "sham":
                pert_meta = cut_pair_keys_on_org(org, [], "prune_lesion_central_sham", "sham", role, audit_path)
            else:
                cause = "prune_lesion_central_into_O" if role == "lesion_central_into_O" else "prune_lesion_random_from_O_pool"
                pert_meta = cut_pair_keys_on_org(org, keys, cause, str(family), role, audit_path)
        else:
            raise ValueError(f"unknown causal family {family}")

        # Acute frozen probes on clean bare engine clone (plasticity OFF, weights frozen) — canonical org not stepped by probes.
        eng_pre_p = build_engine_from_org_sd(org.state_dict(), device="cpu")
        eng_pre_p.plasticity_enabled = False
        eng_pre_p.rule.set_frozen(True)
        sa_eng0 = eng_pre_p.state.edge_ch[:, :, eng_pre_p.reg.e_idx("s_ampa")].detach().clone()
        acute = selectivity_probe_bundle(
            eng_pre_p, seed, int(job["c_A"]), int(job["c_B"]), str(job.get("variant", "fallback_routing")),
            int(job.get("stream_probe_trials", 24)), int(job["ind_stream_seed"]),
        )
        eng_untouched_after_probe = bool(torch.equal(eng_pre_p.state.edge_ch[:, :, eng_pre_p.reg.e_idx("s_ampa")], sa_eng0))
        del eng_pre_p

        org.flush_major_weight_events(emit_event=False)
        lg_stats = logger_branch_stats(org, init_counters)
        # Weight scramble per-edge audit records are written to separate audit JSONL (not RotatingJsonlLogger),
        # so RotatingJsonlLogger window identity holds exactly on cuts/births/prunes/major-weight records.

        post_sd = org.state_dict()
        post_path = Path(job["work_root"]) / branch_id / "post_pert_state.pt"
        post_path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint_file(post_sd, str(post_path))
        post_sha = sha256_file(post_path)

        branch_cut_keys = []
        if family in ("assembly", "central_vs_random_lesion") and role != "sham":
            branch_cut_keys = list(prep["perturb_cut_keys"] if role != ("control_random_local_pool_cut" if family == "assembly" else "lesion_random_from_same_O_pool") else prep["control_cut_keys"])
        row.update(
            {
                "ok": True,
                "error": None,
                "branch_own_cut_pair_keys_sha256": __import__("hashlib").sha256(np.asarray(sorted(branch_cut_keys), dtype=np.int64).tobytes()).hexdigest(),
                "branch_own_cut_keys_count": int(len(branch_cut_keys)),
                "lost_keys_for_accounting": branch_cut_keys,
                "rule_parameters_count": int(len(list(org.rule.parameters()))),
                "K_latent": int(org.mc_cfg.input_diet.K_latent),
                "mechanisms_all_false": bool(all(v is False for v in vars(org.mc_cfg.mechanisms).values())),
                "e_modules_imported_count": int(e_modules_imported_count()),
                "init_phys_state_sha": init_sha,
                "init_phys_state_sha_matches_expected": init_sha_ok,
                "branch_start_tick": int(job["branch_start_tick"]),
                "loaded_tick_matches_branch_start_tick": bool(loaded_tick == int(job["branch_start_tick"]) and loaded_lifetime_step == int(job["branch_start_tick"])),
                "tick_after_perturb": int(org.tick),
                "lifetime_step_after_perturb": int(org.lifetime_step),
                "lifetime_unchanged_by_perturb": bool(int(org.tick) == int(job["branch_start_tick"]) and int(org.lifetime_step) == int(job["branch_start_tick"])),
                "positions_unchanged_by_perturb": bool(torch.equal(positions_start, org.engine.topo.positions)),
                "nonfinite_ok_after_perturb": bool(org.check_nonfinite()),
                "perturbation": pert_meta,
                "selection_sha256": str(prep.get("selection_sha256", "")),
                "target_map": str(prep["target_map"]),
                "other_map": str(prep["other_map"]),
                "acute_bundle": acute,
                "probe_bare_engine_untouched": eng_untouched_after_probe,
                "logger_after_perturb": lg_stats,
                "post_ckpt_path": str(post_path.resolve()),
                "post_ckpt_file_sha256": post_sha,
                "wall_time_sec": float(time.time() - t0),
            }
        )
    except Exception as exc:
        row.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]})
    finally:
        if org is not None:
            try:
                org.close_logs()
            except Exception:
                pass
            del org
        gc.collect()
    return row


def worker_step5_causal_recovery(job: dict[str, Any]) -> dict[str, Any]:
    """Recovery branch from ONE post-perturbation state per (base branch, recovery_arm) at T_mid and T_end."""
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    base_id = str(job["branch_base_id"])
    rec_arm = str(job["recovery_arm"])
    family = str(job["family"])
    role = str(job["role"])
    seed = int(job["seed"])
    branch_id = f"{base_id}__rec_{rec_arm}"
    row: dict[str, Any] = {
        "worker_kind": "s5_causal_recovery",
        "branch_base_id": base_id,
        "recovery_branch_id": branch_id,
        "family": family,
        "role": role,
        "recovery_arm": rec_arm,
        "seed": seed,
        "code_version": str(code_version()),
        "bptt_horizon_ms": 0.0,
        **IN_SILICO_TAG,
    }
    org = None
    try:
        post_p = Path(job["post_ckpt_path"])
        sha_ok = bool(sha256_file(post_p) == str(job["post_ckpt_file_sha256"]))
        org = open_branch_organism(
            post_p, job["work_root"], branch_id,
            arm_condition=rec_arm, enable_logging=True, record_major=True, clean_log_dir=True,
        )
        init_counters = organism_event_counters(org)
        init_pc_cum = {str(k): int(v) for k, v in org.cumulative_pruned_by_cause.items()}
        init_bc_cum = {str(k): int(v) for k, v in org.cumulative_born_by_cause.items()}
        positions_start = org.engine.topo.positions.detach().clone()
        tick_start = int(org.tick)
        lifetime_start = int(org.lifetime_step)

        rec_task = dict(job["recovery_task"])
        task_desc = set_fixed_recovery_task(
            org, mode=str(rec_task.get("mode", "cue_response")), cue_set=int(rec_task.get("cue_set", 0)),
            c_plus=int(rec_task["c_plus"]),
        )
        # `open_branch_organism` loaded controller and then `set_runtime_condition` ran before disabling controller:
        # step order guarantee: from here controller None and fixed task pinned for full recovery.

        t_rec = int(job["T_rec_ticks"])
        t_mid = int(job["T_mid_ticks"])
        seg_ticks = [t_mid, int(t_rec - t_mid)]
        caps = dict(job["caps"])
        stc_dict = dict(job["stc_dict"])
        struct_cfg_flags = {
            "plasticity_enabled_expected": (rec_arm != "no_learning"),
            "structural_enabled_expected": (rec_arm in ("weight_plus_structure", "episodic_reset")),
        }

        checkpoints = []
        m_env_seg_shas = []
        m_env_seg_exact = []
        for seg_i, seg_n in enumerate(seg_ticks):
            m_step = step_branch_collect_m_env(org, int(seg_n), nonfinite_check_interval=200)
            m_env_seg_shas.append(str(m_step["m_env_live_sha256"]))
            m_env_seg_exact.append(bool(m_step["m_env_schedule_exact_match"]))
            sd_now = org.state_dict()
            eng_c = build_engine_from_org_sd(sd_now, device="cpu")
            eng_c.plasticity_enabled = False
            eng_c.rule.set_frozen(True)
            sa_eng0 = eng_c.state.edge_ch[:, :, eng_c.reg.e_idx("s_ampa")].detach().clone()
            bundle = selectivity_probe_bundle(
                eng_c, seed, int(job["c_A"]), int(job["c_B"]), str(job.get("variant", "fallback_routing")),
                int(job.get("stream_probe_trials", 24)), int(job["ind_stream_seed"]),
            )
            eng_unt = bool(torch.equal(eng_c.state.edge_ch[:, :, eng_c.reg.e_idx("s_ampa")], sa_eng0))
            del eng_c
            win_inv = _window_graph_invariants(org, caps, stc_dict)
            E_now = int(org.engine.E)
            topo_sd = sd_now["engine_sd"]["state"]["topology"]
            checkpoints.append(
                {
                    "checkpoint_index": int(seg_i),
                    "recovery_ticks_elapsed": int(org.tick - tick_start),
                    "lifetime_step": int(org.lifetime_step),
                    "tick": int(org.tick),
                    "E": E_now,
                    "bundle": bundle,
                    "eng_bare_untouched_by_probe": eng_unt,
                    "graph_invariants_all_ok": bool(all(bool(v) for v in win_inv.values())),
                    "graph_invariant_failures": [k for k, v in win_inv.items() if not bool(v)],
                    "nonfinite_ok": bool(org.check_nonfinite()),
                    "m_env_segment_sha256": str(m_step["m_env_live_sha256"]),
                    "m_env_segment_matches_pure_schedule": bool(m_step["m_env_schedule_exact_match"]),
                    "m_env_segment_max_abs_err": float(m_step["m_env_max_abs_err"]),
                    "spatial_index_rebuild_count": int(org.spatial.rebuild_count),
                    "positions_unchanged_bitwise": bool(torch.equal(positions_start, org.engine.topo.positions)),
                    "synapses_created_total": int(org.synapses_created_total),
                    "synapses_pruned_total": int(org.synapses_pruned_total),
                    "sd_topology_src_sha256": hashlib.sha256(_np_i64(topo_sd["edge_src"]).tobytes()).hexdigest(),
                }
            )
            del sd_now

        org.flush_major_weight_events(emit_event=False)
        lg_stats = logger_branch_stats(org, init_counters)
        topo_sha_end = topology_arrays_sha256(org.engine.topo)

        # Exact imm -> end edge-set and s_ampa accounting on frozen snapshots (bare engines on CPU).
        imm_sd = load_checkpoint_file(str(post_p), map_location="cpu")
        end_sd = org.state_dict()
        imm_topo = imm_sd["engine_sd"]["state"]["topology"]
        end_topo = end_sd["engine_sd"]["state"]["topology"]
        src_imm = _np_i64(imm_topo["edge_src"])
        dst_imm = _np_i64(imm_topo["edge_dst"])
        src_end = _np_i64(end_topo["edge_src"])
        dst_end = _np_i64(end_topo["edge_dst"])
        eng_tmp1 = build_engine_from_org_sd(imm_sd, device="cpu")
        eng_tmp2 = build_engine_from_org_sd(end_sd, device="cpu")
        sa_idx = eng_tmp1.reg.e_idx("s_ampa")
        sa_imm = eng_tmp1.state.edge_ch[0, :, sa_idx].detach().cpu().numpy().astype(np.float64)
        sa_end = eng_tmp2.state.edge_ch[0, :, sa_idx].detach().cpu().numpy().astype(np.float64)
        o_ids = np.asarray(job["o_ids"], dtype=np.int64)
        o_mask = np.zeros(int(job["n_cells"]), dtype=bool)
        o_mask[o_ids] = True
        lost_keys = np.asarray(job.get("lost_keys_for_accounting", job.get("branch_own_cut_keys", [])), dtype=np.int64)
        acct_all = s_ampa_partition_accounting(src_imm, dst_imm, sa_imm, src_imm, dst_imm, sa_imm, src_end, dst_end, sa_end, lost_keys, int(job["n_cells"]), None, "all_edges_imm_to_end")
        acct_o = s_ampa_partition_accounting(src_imm, dst_imm, sa_imm, src_imm, dst_imm, sa_imm, src_end, dst_end, sa_end, lost_keys, int(job["n_cells"]), o_mask, "into_O_imm_to_end")
        pc_cum = {str(k): int(v) for k, v in org.cumulative_pruned_by_cause.items()}
        bc_cum = {str(k): int(v) for k, v in org.cumulative_born_by_cause.items()}
        all_pc_keys = set(pc_cum) | set(init_pc_cum)
        all_bc_keys = set(bc_cum) | set(init_bc_cum)
        d_pc = {str(k): int(pc_cum.get(k, 0) - init_pc_cum.get(k, 0)) for k in sorted(all_pc_keys)}
        d_bc = {str(k): int(bc_cum.get(k, 0) - init_bc_cum.get(k, 0)) for k in sorted(all_bc_keys)}
        op_prunes_win = int(sum(d_pc.get(c, 0) for c in PRUNE_CAUSES))
        ext_cuts_win = int(sum(v for k, v in d_pc.items() if k not in PRUNE_CAUSES))
        op_births_win = int(sum(d_bc.get(c, 0) for c in BIRTH_CAUSES))
        del eng_tmp1, eng_tmp2

        row.update(
            {
                "ok": True,
                "error": None,
                "input_post_ckpt_sha_ok": sha_ok,
                "tick_start": tick_start,
                "lifetime_step_start": lifetime_start,
                "tick_end": int(org.tick),
                "lifetime_step_end": int(org.lifetime_step),
                "lifetime_step_exact_monotonic": bool(
                    int(org.tick) == tick_start + t_rec and int(org.lifetime_step) == lifetime_start + t_rec
                    and all(int(checkpoints[i]["tick"]) <= int(checkpoints[i + 1]["tick"]) for i in range(len(checkpoints) - 1))
                ),
                "ticks_stepped_total": int(org.tick - tick_start),
                "recovery_task_desc": task_desc,
                "m_env_segment_shas": m_env_seg_shas,
                "m_env_all_segments_match_pure_schedule": bool(all(m_env_seg_exact)),
                "plasticity_flag_matches_arm": bool(org.plasticity_enabled == struct_cfg_flags["plasticity_enabled_expected"]),
                "structural_flag_matches_arm": bool(org.structural_enabled == struct_cfg_flags["structural_enabled_expected"]),
                "rule_parameters_count": int(len(list(org.rule.parameters()))),
                "K_latent": int(org.mc_cfg.input_diet.K_latent),
                "mechanisms_all_false": bool(all(v is False for v in vars(org.mc_cfg.mechanisms).values())),
                "e_modules_imported_count": int(e_modules_imported_count()),
                "checkpoints": checkpoints,
                "logger_over_recovery": lg_stats,
                "acct_imm_to_end_all": acct_all,
                "acct_imm_to_end_into_O": acct_o,
                "E_imm": int(len(src_imm)),
                "E_end": int(len(src_end)),
                "cumulative_pruned_by_cause_end": pc_cum,
                "cumulative_born_by_cause_end": bc_cum,
                "d_pruned_by_cause_window": d_pc,
                "d_born_by_cause_window": d_bc,
                "operator_prunes_window": op_prunes_win,
                "operator_births_window": op_births_win,
                "external_cut_prunes_window": ext_cuts_win,
                "curriculum_controller_disabled_during_recovery": bool(org.curriculum_controller is None),
                "positions_unchanged_over_recovery": bool(torch.equal(positions_start, org.engine.topo.positions)),
                "topo_sha_end": topo_sha_end,
                "spatial_index_rebuild_count_end": int(org.spatial.rebuild_count),
                "wall_time_sec": float(time.time() - t0),
            }
        )
    except Exception as exc:
        row.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]})
    finally:
        if org is not None:
            try:
                org.close_logs()
            except Exception:
                pass
            del org
        gc.collect()
    return row


def worker_step5_dispatch(job: dict[str, Any]) -> dict[str, Any]:
    kind = str(job.get("worker_kind", ""))
    try:
        if kind == "s5_snapshot":
            return worker_step5_snapshot_analysis(job)
        if kind == "s5_motif_nulls":
            return worker_step5_motif_nulls(job)
        if kind == "s5_causal_pre_probe":
            return worker_step5_causal_pre_probe(job)
        if kind == "s5_causal_perturb":
            return worker_step5_causal_perturb(job)
        if kind == "s5_causal_recovery":
            return worker_step5_causal_recovery(job)
        return {"ok": False, "error": f"unknown Step 5 worker_kind {kind!r}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]}
