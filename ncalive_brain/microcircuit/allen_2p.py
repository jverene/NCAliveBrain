"""Allen Visual Coding 2P NWB v1 extraction and shared dF/F summary statistics.

Extraction paths verified by direct h5py inspection of downloaded NWBOphys files (D40):
- dF/F: processing/brain_observatory_pipeline/DfOverF/imaging_plane_1/data ([n_roi, T] -> [T, n_roi])
- running speed: processing/brain_observatory_pipeline/BehavioralTimeSeries/running_speed/{data,timestamps}
  (units cm/s verified from AllenSDK BrainObservatoryNwbDataSet.get_running_speed docstring reading this exact path)
- drifting gratings: stimulus/presentation/drifting_gratings_stimulus/{data,features,timestamps,frame_duration}
  features = ['temporal_frequency', 'orientation', 'blank_sweep']
- spontaneous markers: stimulus/presentation/spontaneous_stimulus/{data,timestamps}

Summary statistics are computed by ONE set of functions on BOTH real Allen dF/F and simulated
model dF/F (from external observation model), with baseline normalization, matched frame
window lengths, and matched neuron count n_sub.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

STANDARD_ORIS_DEG = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
SUMMARY_NAMES = [
    "dff_std_spont",
    "mean_evoked_dff",
    "pairwise_corr_spont",
    "pairwise_corr_evoked",
    "dff_std_evoked",
    "gosi_mean",
]
SUMMARY_SCALES_FLOORS = [0.02, 0.02, 0.03, 0.03, 0.02, 0.10]
DEFAULT_RESPONSE_OFFSET_S = 0.15


def _decode(v: Any) -> str:
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode("utf-8", errors="replace")
    return str(v)


def _scalar_ds(group_or_file: Any, candidates: list[str]) -> Any:
    for k in candidates:
        if k in group_or_file:
            obj = group_or_file[k]
            val = obj[()] if hasattr(obj, "__getitem__") else obj
            arr = np.asarray(val)
            if arr.dtype.kind in ("S", "U", "O") or isinstance(val, (bytes, np.bytes_, str)):
                return _decode(val)
            return float(arr.reshape(()))
    return None


def baseline_normalize_dff(dff: np.ndarray, spont_windows: list[tuple[int, int]]) -> np.ndarray:
    """Return copy of dff with per-column mean over spontaneous windows subtracted."""
    arr = np.asarray(dff, dtype=np.float64)
    idx_parts = [np.arange(int(i0), int(i1), dtype=np.int64) for i0, i1 in spont_windows if int(i1) > int(i0)]
    if not idx_parts:
        raise ValueError("spont_windows must contain at least one non-empty window")
    idx = np.concatenate(idx_parts)
    base_mean = arr[idx].mean(axis=0, keepdims=True)
    return arr - base_mean


def mean_pairwise_corr(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    if a.shape[0] < 2 or a.shape[1] < 2:
        return 0.0
    ac = a - a.mean(axis=0, keepdims=True)
    norms = np.sqrt(np.sum(ac * ac, axis=0))
    iu, ju = np.triu_indices(a.shape[1], k=1)
    num = np.sum(ac[:, iu] * ac[:, ju], axis=0)
    den = norms[iu] * norms[ju]
    vals = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-18)
    return float(np.mean(vals))


def per_cell_gosi(r_by_ori: np.ndarray, oris_deg: np.ndarray) -> np.ndarray:
    theta = np.deg2rad(np.asarray(oris_deg, dtype=np.float64)) * 2.0
    e = np.exp(1j * theta)[:, None]
    r = np.asarray(r_by_ori, dtype=np.float64)
    num = np.abs(np.sum(r * e, axis=0))
    den = np.sum(np.abs(r), axis=0) + 1e-9
    return np.clip(num / den, 0.0, 1.0)


def per_cell_gdsi(r_by_ori: np.ndarray, oris_deg: np.ndarray) -> np.ndarray:
    theta = np.deg2rad(np.asarray(oris_deg, dtype=np.float64))
    e = np.exp(1j * theta)[:, None]
    r = np.asarray(r_by_ori, dtype=np.float64)
    num = np.abs(np.sum(r * e, axis=0))
    den = np.sum(np.abs(r), axis=0) + 1e-9
    return np.clip(num / den, 0.0, 1.0)


def compute_summary_from_windows(
    dff_bn: np.ndarray,
    spont_windows: list[tuple[int, int]],
    evoked_windows: list[tuple[int, int]],
    evoked_by_ori: dict[float, list[tuple[int, int]]],
    oris_order: list[float] | None = None,
) -> dict[str, Any]:
    a = np.asarray(dff_bn, dtype=np.float64)
    oris = list(oris_order) if oris_order is not None else list(STANDARD_ORIS_DEG)
    if a.ndim != 2:
        raise ValueError("dff_bn must be 2D [T, n_cells]")
    sp_cat = np.concatenate([a[int(i0) : int(i1)] for i0, i1 in spont_windows], axis=0)
    ev_cat = np.concatenate([a[int(i0) : int(i1)] for i0, i1 in evoked_windows], axis=0)
    r_rows = []
    for o in oris:
        wins = evoked_by_ori.get(o, evoked_by_ori.get(float(o), []))
        if not wins:
            r_rows.append(np.zeros(a.shape[1], dtype=np.float64))
        else:
            oc = np.concatenate([a[int(i0) : int(i1)] for i0, i1 in wins], axis=0)
            r_rows.append(oc.mean(axis=0))
    r_mat = np.stack(r_rows, axis=0)
    gosi_c = per_cell_gosi(r_mat, np.asarray(oris, dtype=np.float64))
    gdsi_c = per_cell_gdsi(r_mat, np.asarray(oris, dtype=np.float64))
    d = {
        "dff_std_spont": float(np.mean(np.std(sp_cat, axis=0))),
        "mean_evoked_dff": float(np.mean(ev_cat.mean(axis=0))),
        "pairwise_corr_spont": mean_pairwise_corr(sp_cat),
        "pairwise_corr_evoked": mean_pairwise_corr(ev_cat),
        "dff_std_evoked": float(np.mean(np.std(ev_cat, axis=0))),
        "gosi_mean": float(np.mean(gosi_c)),
        "gdsi_mean": float(np.mean(gdsi_c)),
        "R_ori_population_mean": [float(np.mean(r_mat[i])) for i in range(len(oris))],
        "oris_order": oris,
    }
    d["vector"] = [float(d[n]) for n in SUMMARY_NAMES]
    return d


def compute_locomotion_metrics_from_windows(
    dff_bn: np.ndarray,
    stat_windows: list[tuple[int, int]],
    loc_windows: list[tuple[int, int]],
) -> dict[str, Any]:
    a = np.asarray(dff_bn, dtype=np.float64)
    if not stat_windows or not loc_windows:
        return {
            "n_stat_windows": len(stat_windows), "n_loc_windows": len(loc_windows),
            "valid": False, "reason": "empty stationary or locomotion group",
        }
    st_means = [float(a[int(i0) : int(i1)].mean()) for i0, i1 in stat_windows]
    lc_means = [float(a[int(i0) : int(i1)].mean()) for i0, i1 in loc_windows]
    st_m = float(np.mean(st_means))
    lc_m = float(np.mean(lc_means))
    st_cat = np.concatenate([a[int(i0) : int(i1)] for i0, i1 in stat_windows], axis=0)
    lc_cat = np.concatenate([a[int(i0) : int(i1)] for i0, i1 in loc_windows], axis=0)
    st_sd = float(np.mean(np.std(st_cat, axis=0)))
    lc_sd = float(np.mean(np.std(lc_cat, axis=0)))
    st_c = mean_pairwise_corr(st_cat)
    lc_c = mean_pairwise_corr(lc_cat)
    return {
        "valid": True,
        "n_stat_windows": len(stat_windows),
        "n_loc_windows": len(loc_windows),
        "mean_dff_stat": st_m,
        "mean_dff_loc": lc_m,
        "diff_dff_loc_minus_stat": lc_m - st_m,
        "mi_dff": (lc_m - st_m) / (abs(lc_m) + abs(st_m) + 1e-6),
        "dff_std_stat": st_sd,
        "dff_std_loc": lc_sd,
        "pairwise_corr_stat": st_c,
        "pairwise_corr_loc": lc_c,
        "corr_diff_loc_minus_stat": lc_c - st_c,
    }


def extract_allen_session(path: str | Path, response_offset_s: float = DEFAULT_RESPONSE_OFFSET_S) -> dict[str, Any]:
    import h5py

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"NWB file not found: {p}")
    with h5py.File(p, "r") as f:
        bp = f["processing/brain_observatory_pipeline"]
        dff = np.asarray(bp["DfOverF/imaging_plane_1/data"][:], dtype=np.float64).T
        dff_ts = np.asarray(bp["DfOverF/imaging_plane_1/timestamps"][:], dtype=np.float64).reshape(-1)
        run_grp = bp["BehavioralTimeSeries/running_speed"]
        run_raw = np.asarray(run_grp["data"][:], dtype=np.float64).reshape(-1)
        run_ts = np.asarray(run_grp["timestamps"][:], dtype=np.float64).reshape(-1)

        plane = f["general/optophysiology/imaging_plane_1"]
        indicator = _scalar_ds(plane, ["indicator"])
        location = _scalar_ds(plane, ["location"])
        depth = _scalar_ds(plane, ["imaging depth", "imaging_depth"])

        neuropil_r_mean = None
        if "r" in bp["Fluorescence/imaging_plane_1"]:
            rv = np.asarray(bp["Fluorescence/imaging_plane_1/r"][:], dtype=np.float64)
            rv = rv[np.isfinite(rv)]
            neuropil_r_mean = float(rv.mean()) if rv.size else None

        dg = f["stimulus/presentation/drifting_gratings_stimulus"]
        dg_data = np.asarray(dg["data"][:], dtype=np.float64)
        feats = [_decode(x) for x in np.asarray(dg["features"][:]).reshape(-1).tolist()]
        i_tf = feats.index("temporal_frequency")
        i_ori = feats.index("orientation")
        i_blank = feats.index("blank_sweep")
        dg_ts = np.asarray(dg["timestamps"][:], dtype=np.float64).reshape(-1)
        fd = np.asarray(dg["frame_duration"][:], dtype=np.float64)

        i_st = np.clip(np.round(fd[:, 0]).astype(np.int64), 0, len(dff_ts) - 1)
        i_en = np.clip(np.round(fd[:, 1]).astype(np.int64), 0, len(dff_ts) - 1)
        err_idx = float(np.median(np.abs(dff_ts[i_st] - dg_ts)))
        srch_idx = np.clip(np.searchsorted(dff_ts, dg_ts, side="left"), 0, len(dff_ts) - 1)
        err_srch = float(np.median(np.abs(dff_ts[srch_idx] - dg_ts)))
        use_frame_index = err_idx <= err_srch
        mapping_name = "frame_duration_integer_index_into_dff_timestamps" if use_frame_index else "timestamps_searchsorted_into_dff"
        mapping_err_s = min(err_idx, err_srch)

        finite_raw = np.isfinite(run_raw)
        if np.any(finite_raw):
            run_clean = np.interp(run_ts, run_ts[finite_raw], run_raw[finite_raw])
        else:
            run_clean = np.zeros_like(run_ts)
        run_al = np.interp(dff_ts, run_ts, run_clean, left=np.nan, right=np.nan)

        sweeps: list[dict[str, Any]] = []
        for s in range(dg_data.shape[0]):
            blank = float(dg_data[s, i_blank])
            tf_v = float(dg_data[s, i_tf])
            ori_v = float(dg_data[s, i_ori])
            if blank != 0.0 or not np.isfinite(tf_v) or not np.isfinite(ori_v):
                continue
            if use_frame_index:
                i0f, i1f = int(i_st[s]), int(i_en[s])
                t_start = float(dff_ts[i0f])
                t_stop = float(dff_ts[i1f])
            else:
                t_start = float(dg_ts[s])
                t_stop = float(dg_ts[min(s + 1, len(dg_ts) - 1)]) if s + 1 < len(dg_ts) else float(dff_ts[min(len(dff_ts) - 1, i0f + 60)])
            resp_i0 = int(np.searchsorted(dff_ts, t_start + float(response_offset_s), side="left"))
            resp_i1 = int(np.searchsorted(dff_ts, t_stop, side="left"))
            resp_i0 = min(max(0, resp_i0), len(dff_ts) - 1)
            resp_i1 = min(max(resp_i0 + 1, resp_i1), len(dff_ts))
            seg = run_al[resp_i0:resp_i1]
            seg_f = seg[np.isfinite(seg)]
            run_mean_cm_s = float(seg_f.mean()) if seg_f.size >= max(3, int(0.5 * len(seg))) else None
            sweeps.append(
                {
                    "sweep_index_in_file": int(s),
                    "orientation_deg": float(ori_v),
                    "temporal_frequency_hz": float(tf_v),
                    "t_start_s": t_start,
                    "t_stop_s": t_stop,
                    "resp_i0": resp_i0,
                    "resp_i1": resp_i1,
                    "run_mean_cm_s": run_mean_cm_s,
                }
            )

        sp_grp = f["stimulus/presentation/spontaneous_stimulus"]
        sp_ts = np.asarray(sp_grp["timestamps"][:], dtype=np.float64).reshape(-1)
        sp_data = np.asarray(sp_grp["data"][:]).reshape(-1)
        t_pairs: list[tuple[float, float]] = []
        k = 0
        while k < len(sp_ts) - 1:
            if float(sp_data[k]) > 0 and float(sp_data[k + 1]) < 0:
                t_pairs.append((float(sp_ts[k]), float(sp_ts[k + 1])))
                k += 2
            else:
                k += 1
        if not t_pairs and len(sp_ts) >= 2:
            t_pairs.append((float(sp_ts[0]), float(sp_ts[-1])))
        spont_windows = []
        for t0, t1 in t_pairs:
            i0 = int(np.searchsorted(dff_ts, t0, side="left"))
            i1 = int(np.searchsorted(dff_ts, t1, side="left"))
            i0 = max(0, min(i0, len(dff_ts) - 1))
            i1 = max(i0 + 1, min(i1, len(dff_ts)))
            if i1 - i0 >= 50:
                spont_windows.append((i0, i1))

        dt_s = float(np.median(np.diff(dff_ts)))

    return {
        "path": str(p),
        "filename": p.name,
        "file_size_bytes": int(p.stat().st_size),
        "dff": dff,
        "timestamps_s": dff_ts,
        "running_speed_cm_s": run_al,
        "run_timestamps_s": run_ts,
        "indicator": indicator,
        "location": location,
        "imaging_depth_um": depth,
        "measured_frame_period_ms": float(dt_s * 1000.0),
        "measured_frame_hz": float(1.0 / dt_s),
        "neuropil_r_mean": neuropil_r_mean,
        "n_frames": int(dff.shape[0]),
        "n_rois": int(dff.shape[1]),
        "sweeps": sweeps,
        "spont_windows": spont_windows,
        "frame_mapping": {
            "method": mapping_name,
            "median_abs_err_s_frame_index": err_idx,
            "median_abs_err_s_searchsorted": err_srch,
            "mapping_median_abs_err_s": mapping_err_s,
            "response_offset_s": float(response_offset_s),
        },
    }


def build_eligible_pools(
    session: dict[str, Any], min_resp_frames: int
) -> tuple[dict[tuple[float, float], list[dict[str, Any]]], dict[str, Any]]:
    pools: dict[tuple[float, float], list[dict[str, Any]]] = {}
    sizes = {}
    for s in session["sweeps"]:
        if s["run_mean_cm_s"] is None:
            continue
        if int(s["resp_i1"]) - int(s["resp_i0"]) < int(min_resp_frames):
            continue
        key = (float(s["orientation_deg"]), float(s["temporal_frequency_hz"]))
        pools.setdefault(key, []).append(s)
        sizes[f"{key[0]}_{key[1]}"] = len(pools[key])
    return pools, {"n_conditions_with_eligible_sweeps": len(pools), "pool_sizes_by_ori_tf": sizes}


def compute_real_stationary_reference(
    session: dict[str, Any],
    t_spont_ms: float,
    resp_frames_model: int,
    cal_tf_hz: float,
    heldout_tfs: list[float],
    n_draws: int = 16,
    n_sub: int = 100,
    roi_seed: int = 2024,
    draw_seed: int = 12345,
    roi_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Matched-duration bootstrap target summaries from a real session.

    Baseline normalization uses full spontaneous windows mean per ROI; summary windows per draw
    have exact `spont_frames` spontaneous frames and `resp_frames_model` frames per trial, with
    1 trial per standard orientation at `cal_tf_hz` (8 calibration trials total).
    """
    n_rois = int(session["n_rois"])
    if roi_indices is None:
        rng_r = np.random.default_rng(int(roi_seed))
        roi_indices = np.sort(rng_r.choice(n_rois, size=min(int(n_sub), n_rois), replace=False))
    roi_indices = np.asarray(roi_indices, dtype=np.int64)
    n_used_cells = int(len(roi_indices))
    dff_bn = baseline_normalize_dff(session["dff"][:, roi_indices], session["spont_windows"])
    period_ms = float(session["measured_frame_period_ms"])
    spont_frames = max(20, int(round(float(t_spont_ms) / period_ms)))
    pools, pool_info = build_eligible_pools(session, int(resp_frames_model))

    long_spont = [w for w in session["spont_windows"] if int(w[1]) - int(w[0]) >= spont_frames]
    if not long_spont:
        raise ValueError(f"no spontaneous window long enough for {spont_frames} frames")

    rng = np.random.default_rng(int(draw_seed))
    cal_vecs, cal_r_oris = [], []
    heldout_vecs: dict[str, list[np.ndarray]] = {str(tf): [] for tf in heldout_tfs}
    heldout_r_oris: dict[str, list[list[float]]] = {str(tf): [] for tf in heldout_tfs}
    missing_cal_conds = []
    missing_heldout_conds = {}

    for _b in range(int(n_draws)):
        sw = long_spont[int(rng.integers(0, len(long_spont)))]
        s0 = int(rng.integers(int(sw[0]), int(sw[1]) - spont_frames + 1))
        sp_w = (s0, s0 + spont_frames)

        wins_c: list[tuple[int, int]] = []
        by_ori_c: dict[float, list[tuple[int, int]]] = {}
        for o in STANDARD_ORIS_DEG:
            pool = pools.get((float(o), float(cal_tf_hz)), [])
            if not pool:
                missing_cal_conds.append({"ori": o, "tf": cal_tf_hz})
                continue
            swp = pool[int(rng.integers(0, len(pool)))]
            w = (int(swp["resp_i0"]), int(swp["resp_i0"]) + int(resp_frames_model))
            wins_c.append(w)
            by_ori_c[float(o)] = [w]
        d_c = compute_summary_from_windows(dff_bn, [sp_w], wins_c, by_ori_c)
        cal_vecs.append(np.asarray(d_c["vector"], dtype=np.float64))
        cal_r_oris.append(list(d_c["R_ori_population_mean"]))

        for tf in heldout_tfs:
            wins_h: list[tuple[int, int]] = []
            by_ori_h: dict[float, list[tuple[int, int]]] = {}
            miss = 0
            for o in STANDARD_ORIS_DEG:
                pool = pools.get((float(o), float(tf)), [])
                if not pool:
                    miss += 1
                    continue
                swp = pool[int(rng.integers(0, len(pool)))]
                w = (int(swp["resp_i0"]), int(swp["resp_i0"]) + int(resp_frames_model))
                wins_h.append(w)
                by_ori_h[float(o)] = [w]
            if miss > 0:
                missing_heldout_conds[str(tf)] = miss
            d_h = compute_summary_from_windows(dff_bn, [sp_w], wins_h, by_ori_h)
            heldout_vecs[str(tf)].append(np.asarray(d_h["vector"], dtype=np.float64))
            heldout_r_oris[str(tf)].append(list(d_h["R_ori_population_mean"]))

    cal_arr = np.stack(cal_vecs, axis=0)
    cal_mean = cal_arr.mean(axis=0)
    cal_sd = cal_arr.std(axis=0, ddof=1) if cal_arr.shape[0] > 1 else np.zeros_like(cal_mean)
    scales = [float(max(cal_sd[i], SUMMARY_SCALES_FLOORS[i])) for i in range(len(SUMMARY_NAMES))]

    heldout_summary = {}
    for tf in heldout_tfs:
        arr = np.stack(heldout_vecs[str(tf)], axis=0)
        heldout_summary[str(tf)] = {
            "summary_mean_dict": {n: float(arr[:, i].mean()) for i, n in enumerate(SUMMARY_NAMES)},
            "vector_mean": [float(x) for x in arr.mean(axis=0)],
            "vector_sd": [float(x) for x in arr.std(axis=0, ddof=1)] if arr.shape[0] > 1 else [0.0] * len(SUMMARY_NAMES),
            "R_ori_mean": [float(x) for x in np.mean(np.asarray(heldout_r_oris[str(tf)]), axis=0)],
            "R_ori_sd": [float(x) for x in np.std(np.asarray(heldout_r_oris[str(tf)]), axis=0, ddof=1)] if arr.shape[0] > 1 else [0.0] * len(STANDARD_ORIS_DEG),
        }

    return {
        "summary_names": list(SUMMARY_NAMES),
        "target_mean_vec": [float(x) for x in cal_mean],
        "target_bootstrap_sd_vec": [float(x) for x in cal_sd],
        "fit_scales_vec": scales,
        "scales_rule": "scale_j = max(bootstrap_sd_across_matched_draws_j, pre_specified_floor_j)",
        "scales_floors": list(SUMMARY_SCALES_FLOORS),
        "target_mean_dict": {n: float(cal_mean[i]) for i, n in enumerate(SUMMARY_NAMES)},
        "cal_R_ori_mean": [float(x) for x in np.mean(np.asarray(cal_r_oris), axis=0)],
        "cal_R_ori_sd": [float(x) for x in np.std(np.asarray(cal_r_oris), axis=0, ddof=1)] if cal_arr.shape[0] > 1 else [0.0] * len(STANDARD_ORIS_DEG),
        "heldout_by_tf": heldout_summary,
        "n_draws": int(n_draws),
        "cal_tf_hz": float(cal_tf_hz),
        "heldout_tfs_hz": [float(t) for t in heldout_tfs],
        "t_spont_ms": float(t_spont_ms),
        "resp_frames_per_trial": int(resp_frames_model),
        "spont_frames_per_draw": int(spont_frames),
        "n_cells_used": n_used_cells,
        "roi_indices": roi_indices.tolist(),
        "calibration_trials_per_draw": 8,
        "missing_cal_conditions": missing_cal_conds,
        "missing_heldout_conditions": missing_heldout_conds,
        "pool_info": pool_info,
    }


def compute_real_locomotion_condition_matched(
    session: dict[str, Any],
    resp_frames_model: int,
    heldout_tfs: list[float],
    loco_speed_thresh_cm_s: float = 2.0,
    max_locomoting_conditions: int = 16,
    n_stat_per_cond: int = 2,
    n_loc_per_cond: int = 2,
    n_draws: int = 16,
    n_sub: int = 100,
    roi_indices: np.ndarray | None = None,
    draw_seed: int = 54321,
) -> dict[str, Any]:
    """Condition-matched real locomotion summary on held-out TF sweeps only.

    Selects conditions `(ori, tf)` with >=1 stationary and >=1 locomoting sweep; draws matched
    numbers of stationary and locomoting trials per condition (with replacement if needed) so
    orientation/TF composition is identical between stationary and locomotion groups.
    """
    n_rois = int(session["n_rois"])
    if roi_indices is None:
        rng_r = np.random.default_rng(2024)
        roi_indices = np.sort(rng_r.choice(n_rois, size=min(int(n_sub), n_rois), replace=False))
    roi_indices = np.asarray(roi_indices, dtype=np.int64)
    dff_bn = baseline_normalize_dff(session["dff"][:, roi_indices], session["spont_windows"])
    pools, _ = build_eligible_pools(session, int(resp_frames_model))

    cand_conds = []
    cond_pools_stat: dict[tuple[float, float], list[dict[str, Any]]] = {}
    cond_pools_loc: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for tf in heldout_tfs:
        for o in STANDARD_ORIS_DEG:
            pool = pools.get((float(o), float(tf)), [])
            st_p = [s for s in pool if float(s["run_mean_cm_s"]) < float(loco_speed_thresh_cm_s)]
            lc_p = [s for s in pool if float(s["run_mean_cm_s"]) >= float(loco_speed_thresh_cm_s)]
            if st_p and lc_p:
                key = (float(o), float(tf))
                cand_conds.append(key)
                cond_pools_stat[key] = st_p
                cond_pools_loc[key] = lc_p

    # Deterministic condition ordering; take up to max_locomoting_conditions conditions (all if fewer).
    chosen_conds = cand_conds[: int(max_locomoting_conditions)]
    rng = np.random.default_rng(int(draw_seed))
    loc_metrics_draws = []
    for _ in range(int(n_draws)):
        st_w, lc_w = [], []
        for key in chosen_conds:
            st_p = cond_pools_stat[key]
            lc_p = cond_pools_loc[key]
            for j in range(int(n_stat_per_cond)):
                swp = st_p[int(rng.integers(0, len(st_p)))]
                st_w.append((int(swp["resp_i0"]), int(swp["resp_i0"]) + int(resp_frames_model)))
            for j in range(int(n_loc_per_cond)):
                swp = lc_p[int(rng.integers(0, len(lc_p)))]
                lc_w.append((int(swp["resp_i0"]), int(swp["resp_i0"]) + int(resp_frames_model)))
        loc_metrics_draws.append(compute_locomotion_metrics_from_windows(dff_bn, st_w, lc_w))

    valid_draws = [m for m in loc_metrics_draws if m.get("valid")]
    keys_num = ["mean_dff_stat", "mean_dff_loc", "diff_dff_loc_minus_stat", "mi_dff", "dff_std_stat", "dff_std_loc", "pairwise_corr_stat", "pairwise_corr_loc", "corr_diff_loc_minus_stat"]

    def mean_sd(k: str) -> dict[str, float]:
        vals = np.asarray([m[k] for m in valid_draws], dtype=np.float64)
        return {
            "mean": float(vals.mean()),
            "sd_across_draws": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }

    n_loc_sweeps_total = sum(len(v) for v in cond_pools_loc.values())
    n_stat_sweeps_total = sum(len(v) for v in cond_pools_stat.values())
    chosen_n_loc_unique = sum(len(cond_pools_loc[c]) for c in chosen_conds)

    return {
        "valid": len(valid_draws) > 0,
        "loco_speed_thresh_cm_s": float(loco_speed_thresh_cm_s),
        "heldout_tfs_hz_used": [float(t) for t in heldout_tfs],
        "conditions_considered": len(cand_conds),
        "conditions_used_count": len(chosen_conds),
        "conditions_used": [{"ori": c[0], "tf": c[1]} for c in chosen_conds],
        "n_stat_per_cond_drawn": int(n_stat_per_cond),
        "n_loc_per_cond_drawn": int(n_loc_per_cond),
        "n_draws": int(n_draws),
        "n_stat_trials_per_draw": int(len(chosen_conds)) * int(n_stat_per_cond),
        "n_loc_trials_per_draw": int(len(chosen_conds)) * int(n_loc_per_cond),
        "pool_counts_among_eligible_sweeps": {
            "n_conditions_with_both_groups": len(cand_conds),
            "total_stat_sweeps_in_all_eligible_conditions": n_stat_sweeps_total,
            "total_loc_sweeps_in_all_eligible_conditions": n_loc_sweeps_total,
            "unique_loc_sweeps_in_chosen_conditions": chosen_n_loc_unique,
        },
        "metrics_mean_over_draws": {k: mean_sd(k) for k in keys_num} if valid_draws else {},
        "first_draw_metrics": valid_draws[0] if valid_draws else None,
        "claim_note": "Held-out natural condition (locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation.",
    }
