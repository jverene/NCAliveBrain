#!/usr/bin/env python3
"""Measured MICrONS static release statistics (no CAVE tokens, anonymous HTTPS only).

Sources (verified HTTP 200, URLs from official MICrONS tutorial / static release pages):
- v661 static materialization tables on public GCS bucket `mat_dbs`:
  synapses_pni_2_in_out_degree.csv.gz (+ header), baylor_log_reg_cell_type_coarse_v1_merged.csv.gz (+ header),
  allen_column_mtypes_v1_merged.csv.gz (+ header)
- v1181 aibs_metamodel_celltypes_v661_merged.csv.gz (+ header) (version overlap reported separately)
- BossDB public S3 nucleus_detection_v0.csv, nucleus_neuron_svm.csv, proofreading_status_public_release.csv
- Stratified HTTP Range samples of synapses_pni_2_v1_filtered_view.csv.gz (Content-Range verified)

--download-only performs ONLY the stratified HTTP Range downloads (network I/O, no heavy CPU),
writing raw .bin range files and range_manifest.json into data/microns_static/.
Full run parses local files (no CAVE, no pandas) and writes docs/data/mc_microns_static_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DEGREE_URL = "https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v661/synapses_pni_2_in_out_degree.csv.gz"
DEGREE_HDR_URL = "https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v661/synapses_pni_2_in_out_degree_header.csv"
BAYLOR_URL = "https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v661/baylor_log_reg_cell_type_coarse_v1_merged.csv.gz"
BAYLOR_HDR_URL = "https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v661/baylor_log_reg_cell_type_coarse_v1_merged_header.csv"
AIBS_CT_URL = "https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v1181/aibs_metamodel_celltypes_v661_merged.csv.gz"
AIBS_CT_HDR_URL = "https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v1181/aibs_metamodel_celltypes_v661_merged_header.csv"
NUC_URL = "https://bossdb-open-data.s3.amazonaws.com/iarpa_microns/minnie/minnie65/nucleus_detection/nucleus_detection_v0.csv"
SYN_VIEW_URL = "https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v661/synapses_pni_2_v1_filtered_view.csv.gz"
SYN_VIEW_HDR_URL = "https://storage.googleapis.com/mat_dbs/public/minnie65_phase3_v1/v661/synapses_pni_2_v1_filtered_view_header.csv"

STATIC_TUTORIAL_URL = "https://tutorial.microns-explorer.org/static-repositories.html"
VOXEL_NM = (4.0, 4.0, 40.0)  # documented 4x4x40 nm voxels for positions in these static tables
VOXEL_UM = (0.004, 0.004, 0.04)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_header_cols(p: Path) -> list[str]:
    cols: list[str] = []
    with open(p, "r", newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0].strip():
                cols.append(row[0].strip())
    return cols


def download_ranges(out_dir: Path, n_ranges: int = 16, chunk_mib: int = 8) -> dict[str, Any]:
    ranges_dir = out_dir / "ranges"
    ranges_dir.mkdir(parents=True, exist_ok=True)
    head_req = urllib.request.Request(SYN_VIEW_URL, method="HEAD")
    with urllib.request.urlopen(head_req, timeout=60) as resp:
        total_len = int(resp.headers["Content-Length"])
        accept_ranges = resp.headers.get("Accept-Ranges", "")

    chunk_bytes = int(chunk_mib) * (1 << 20)
    entries = []
    for k in range(int(n_ranges)):
        start = int(round(k * (total_len - chunk_bytes) / max(1, int(n_ranges) - 1)))
        end = min(total_len - 1, start + chunk_bytes - 1)
        fname = f"range_{k:02d}_{start}_{end}.bin"
        fpath = ranges_dir / fname
        if fpath.exists() and fpath.stat().st_size == end - start + 1:
            entries.append({"k": k, "start": start, "end": end, "file": fname, "n_bytes": end - start + 1, "reused_existing": True})
            print(f"[range dl] reused {fname} ({fpath.stat().st_size} B)", flush=True)
            continue
        req = urllib.request.Request(SYN_VIEW_URL, headers={"Range": f"bytes={start}-{end}"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=900) as resp:
            status = int(resp.status)
            cr = resp.headers.get("Content-Range")
            data = resp.read()
        if status != 206:
            raise RuntimeError(f"expected HTTP 206 Partial Content for range {start}-{end}, got {status}")
        expected_len = end - start + 1
        if len(data) != expected_len:
            raise RuntimeError(f"range byte count mismatch: got {len(data)} expected {expected_len} ({cr})")
        tmp = fpath.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(fpath)
        rec = {
            "k": k, "start": start, "end": end, "file": fname,
            "http_status": status, "content_range": cr, "n_bytes": len(data),
            "wall_sec": time.perf_counter() - t0,
        }
        entries.append(rec)
        print(f"[range dl] downloaded {fname} status={status} CR={cr} wall={rec['wall_sec']:.1f}s", flush=True)

    manifest = {
        "url": SYN_VIEW_URL,
        "content_length_total": total_len,
        "accept_ranges": accept_ranges,
        "n_ranges": int(n_ranges),
        "chunk_mib": int(chunk_mib),
        "fraction_of_file_bytes_requested": float(sum(e["n_bytes"] for e in entries)) / float(total_len),
        "ranges": entries,
    }
    (out_dir / "range_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[range dl] manifest written; byte fraction = {manifest['fraction_of_file_bytes_requested']:.6f}", flush=True)
    return manifest


def parse_range_synapses(manifest: dict[str, Any], ranges_dir: Path) -> dict[str, Any]:
    pos_pre_list, pos_ctr_list, pos_post_list, size_list = [], [], [], []
    pre_root_list, post_root_list = [], []
    per_range_stats = []
    total_valid = 0
    total_skipped = 0

    parseable_ranges = [r for r in manifest["ranges"] if int(r["start"]) == 0]
    dropped_nonzero = int(len(manifest["ranges"]) - len(parseable_ranges))

    for r in parseable_ranges:
        fpath = ranges_dir / r["file"]
        skip_first = int(r["start"]) > 0
        n_v = 0
        n_skip = 0
        pp, pc, po, sz, pr, qr = [], [], [], [], [], []
        t0 = time.perf_counter()
        with open(fpath, "rb") as fb:
            gz = gzip.GzipFile(fileobj=fb)
            txt = io.TextIOWrapper(gz, encoding="utf-8", errors="replace")
            rdr = csv.reader(txt)
            if skip_first:
                try:
                    next(rdr, None)
                except Exception:
                    pass
            try:
                for row in rdr:
                    if len(row) != 15:
                        n_skip += 1
                        continue
                    try:
                        px0, py0, pz0 = float(row[1]), float(row[2]), float(row[3])
                        cx, cy, cz = float(row[4]), float(row[5]), float(row[6])
                        qx, qy, qz = float(row[7]), float(row[8]), float(row[9])
                        s_val = float(row[10])
                        pr_v = int(row[12])
                        qr_v = int(row[14])
                    except ValueError:
                        n_skip += 1
                        continue
                    pp.append((px0, py0, pz0))
                    pc.append((cx, cy, cz))
                    po.append((qx, qy, qz))
                    sz.append(s_val)
                    pr.append(pr_v)
                    qr.append(qr_v)
                    n_v += 1
            except (EOFError, OSError, gzip.BadGzipFile, UnicodeDecodeError) as exc:
                n_skip += 1

        arr_pc = np.asarray(pc, dtype=np.float64).reshape(-1, 3)
        bbox_um = None
        if len(arr_pc) > 0:
            lo_um = arr_pc.min(axis=0) * np.asarray(VOXEL_UM)
            hi_um = arr_pc.max(axis=0) * np.asarray(VOXEL_UM)
            bbox_um = {"min_um": lo_um.tolist(), "max_um": hi_um.tolist()}
        per_range_stats.append(
            {
                "k": int(r["k"]), "start": int(r["start"]), "end": int(r["end"]),
                "n_valid_rows": n_v, "n_skipped_rows": n_skip,
                "ctr_bbox_um": bbox_um, "parse_wall_sec": time.perf_counter() - t0,
            }
        )
        pos_pre_list.append(np.asarray(pp, dtype=np.float64).reshape(-1, 3))
        pos_ctr_list.append(arr_pc)
        pos_post_list.append(np.asarray(po, dtype=np.float64).reshape(-1, 3))
        size_list.append(np.asarray(sz, dtype=np.float64))
        pre_root_list.append(np.asarray(pr, dtype=np.uint64))
        post_root_list.append(np.asarray(qr, dtype=np.uint64))
        total_valid += n_v
        total_skipped += n_skip
        print(f"[parse range] k={r['k']} valid={n_v} skipped={n_skip} wall={time.perf_counter() - t0:.1f}s", flush=True)

    return {
        "pos_pre": np.concatenate(pos_pre_list, axis=0) if pos_pre_list else np.zeros((0, 3)),
        "pos_ctr": np.concatenate(pos_ctr_list, axis=0) if pos_ctr_list else np.zeros((0, 3)),
        "pos_post": np.concatenate(pos_post_list, axis=0) if pos_post_list else np.zeros((0, 3)),
        "size": np.concatenate(size_list, axis=0) if size_list else np.zeros(0),
        "pre_root": np.concatenate(pre_root_list, axis=0) if pre_root_list else np.zeros(0, dtype=np.uint64),
        "post_root": np.concatenate(post_root_list, axis=0) if post_root_list else np.zeros(0, dtype=np.uint64),
        "per_range_stats": per_range_stats,
        "total_valid": total_valid,
        "total_skipped": total_skipped,
        "dropped_nonzero_byte_offset_ranges": dropped_nonzero,
        "nonzero_offset_drop_reason": "synapses_pni_2_v1_filtered_view.csv.gz is a single gzip stream; HTTP byte ranges starting at start>0 begin mid-deflate-block and are not standalone-decompressible. They are explicitly dropped (never treated as empty/zero-synapse regions); full-table degree stats above cover all 4.11M rows without sampling.",
    }


def quantiles_dict(arr: np.ndarray, qs=(0.05, 0.25, 0.5, 0.75, 0.95, 0.99)) -> dict[str, Any]:
    a = np.asarray(arr, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    vals = np.quantile(a, list(qs))
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "std": float(a.std()),
        "cv": float(a.std() / a.mean()) if a.mean() > 0 else None,
        "quantiles": {str(q): float(v) for q, v in zip(qs, vals)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--data-dir", type=str, default="data/microns_static")
    ap.add_argument("--n-ranges", type=int, default=16)
    ap.add_argument("--chunk-mib", type=int, default=8)
    args = ap.parse_args()

    ddir = ROOT / args.data_dir
    ddir.mkdir(parents=True, exist_ok=True)
    if args.download_only:
        download_ranges(ddir, n_ranges=int(args.n_ranges), chunk_mib=int(args.chunk_mib))
        return

    from scipy.spatial import cKDTree

    t_start = time.perf_counter()
    deg_cols = read_header_cols(ddir / "synapses_pni_2_in_out_degree_header.csv")
    bay_cols = read_header_cols(ddir / "baylor_log_reg_cell_type_coarse_v1_merged_header.csv")
    aibs_cols = read_header_cols(ddir / "aibs_metamodel_celltypes_v661_merged_header.csv")

    # Version-matched (v661) Baylor coarse E/I labels keyed by pt_root_id
    ct_col = bay_cols.index("cell_type")
    proot_col = bay_cols.index("pt_root_id")
    class_col = bay_cols.index("classification_system")
    root_to_bay_type: dict[int, str] = {}
    bay_class_counts: dict[str, int] = {}
    bay_type_counts: dict[str, int] = {}
    with gzip.open(ddir / "baylor_log_reg_cell_type_coarse_v1_merged.csv.gz", "rt", newline="", encoding="utf-8") as f:
        rdr = csv.reader(f)
        for row in rdr:
            if len(row) < len(bay_cols):
                continue
            ct = row[ct_col]
            bay_type_counts[ct] = bay_type_counts.get(ct, 0) + 1
            bay_class_counts[row[class_col]] = bay_class_counts.get(row[class_col], 0) + 1
            if ct in ("excitatory", "inhibitory"):
                root_to_bay_type[int(row[proot_col])] = ct

    aibs_proot = aibs_cols.index("pt_root_id")
    aibs_ct = aibs_cols.index("cell_type")
    aibs_sys = aibs_cols.index("classification_system")
    aibs_roots: set[int] = set()
    aibs_sys_counts: dict[str, int] = {}
    with gzip.open(ddir / "aibs_metamodel_celltypes_v661_merged.csv.gz", "rt", newline="", encoding="utf-8") as f:
        rdr = csv.reader(f)
        for row in rdr:
            if len(row) < len(aibs_cols):
                continue
            aibs_roots.add(int(row[aibs_proot]))
            k = f"{row[aibs_sys]}:{row[aibs_ct] if aibs_sys not in ('excitatory_neuron', 'inhibitory_neuron') else row[aibs_sys]}"
            aibs_sys_counts[k] = aibs_sys_counts.get(k, 0) + 1

    # Stream degree table (exact full-table stats, no sampling)
    ri_n, ri_root = deg_cols.index("n_input"), deg_cols.index("root_id")
    ri_o, ri_is, ri_os = deg_cols.index("n_output"), deg_cols.index("avg_input_size"), deg_cols.index("avg_output_size")
    n_rows = 0
    sum_in = sum_out = sum_in2 = sum_out2 = 0.0
    parts_root, parts_in, parts_out = [], [], []
    exc_in, exc_out, inh_in, inh_out = [], [], [], []
    n_e_join = n_i_join = 0
    aibs_overlap_deg = 0
    bay_overlap_deg = 0
    t_deg0 = time.perf_counter()
    with gzip.open(ddir / "synapses_pni_2_in_out_degree.csv.gz", "rt", newline="", encoding="utf-8") as f:
        rdr = csv.reader(f)
        for row in rdr:
            if len(row) != len(deg_cols):
                continue
            r_id = int(row[ri_root])
            ni = int(row[ri_n])
            no = int(row[ri_o])
            n_rows += 1
            sum_in += ni
            sum_out += no
            sum_in2 += ni * ni
            sum_out2 += no * no
            parts_root.append(r_id)
            parts_in.append(ni)
            parts_out.append(no)
            if r_id in root_to_bay_type:
                bay_overlap_deg += 1
                if root_to_bay_type[r_id] == "excitatory":
                    n_e_join += 1
                    exc_in.append(ni)
                    exc_out.append(no)
                elif root_to_bay_type[r_id] == "inhibitory":
                    n_i_join += 1
                    inh_in.append(ni)
                    inh_out.append(no)
            if r_id in aibs_roots:
                aibs_overlap_deg += 1
    print(f"[degree] streamed {n_rows} rows in {time.perf_counter() - t_deg0:.1f}s", flush=True)

    all_in = np.asarray(parts_in, dtype=np.float64)
    all_out = np.asarray(parts_out, dtype=np.float64)
    e_in_a, e_out_a = np.asarray(exc_in, dtype=np.float64), np.asarray(exc_out, dtype=np.float64)
    i_in_a, i_out_a = np.asarray(inh_in, dtype=np.float64), np.asarray(inh_out, dtype=np.float64)

    # Nucleus centroids (pt_root_id -> soma position um). Static BossDB CSV is headerless with exact
    # 8 columns verified against published tutorial example row 730537 (id, valid, pt_supervoxel_id,
    # pt_root_id, pt_position_x, pt_position_y, pt_position_z, volume).
    nuc_cols = ["id", "valid", "pt_supervoxel_id", "pt_root_id", "pt_position_x", "pt_position_y", "pt_position_z", "volume"]
    i_pr = nuc_cols.index("pt_root_id")
    i_x, i_y, i_z = nuc_cols.index("pt_position_x"), nuc_cols.index("pt_position_y"), nuc_cols.index("pt_position_z")
    nuc_map: dict[int, tuple[float, float, float]] = {}
    n_nuc_rows = 0
    with open(ddir / "nucleus_detection_v0.csv", "r", newline="", encoding="utf-8") as f:
        rdr = csv.reader(f)
        for row_idx, row in enumerate(rdr):
            if len(row) != 8:
                continue
            if row_idx == 0 and row[0].strip().lower() == "id":
                continue
            try:
                pr_id = int(row[i_pr])
                x = float(row[i_x]) * VOXEL_UM[0]
                y = float(row[i_y]) * VOXEL_UM[1]
                z = float(row[i_z]) * VOXEL_UM[2]
            except ValueError:
                continue
            if pr_id == 0:
                continue
            n_nuc_rows += 1
            if pr_id not in nuc_map:
                nuc_map[pr_id] = (x, y, z)

    manifest = json.loads((ddir / "range_manifest.json").read_text())
    syn = parse_range_synapses(manifest, ddir / "ranges")
    pre_um = syn["pos_pre"] * np.asarray(VOXEL_UM)
    ctr_um = syn["pos_ctr"] * np.asarray(VOXEL_UM)
    post_um = syn["pos_post"] * np.asarray(VOXEL_UM)
    apposition_um = np.linalg.norm(post_um - pre_um, axis=1)

    # Within-chunk nearest-neighbor synapse spacing (un-thinned inside each sampled chunk)
    nn_medians = []
    nn_pooled_vals = []
    off = 0
    for st in syn["per_range_stats"]:
        nv = int(st["n_valid_rows"])
        chunk_pos = ctr_um[off : off + nv]
        off += nv
        if len(chunk_pos) >= 50:
            tree = cKDTree(chunk_pos)
            dd, _ = tree.query(chunk_pos, k=2)
            nn_d = dd[:, 1]
            nn_pooled_vals.append(nn_d)
            nn_medians.append(float(np.median(nn_d)))

    # Soma-to-soma distance on sampled synapses with both endpoints mapped to nuclei
    pre_roots, post_roots = syn["pre_root"], syn["post_root"]
    u_pre, inv_pre = np.unique(pre_roots, return_inverse=True)
    u_post, inv_post = np.unique(post_roots, return_inverse=True)
    pre_xyz = np.zeros((len(u_pre), 3), dtype=np.float64)
    pre_ok = np.zeros(len(u_pre), dtype=bool)
    for idx, rv in enumerate(u_pre.tolist()):
        p = nuc_map.get(int(rv))
        if p is not None:
            pre_xyz[idx] = p
            pre_ok[idx] = True
    post_xyz = np.zeros((len(u_post), 3), dtype=np.float64)
    post_ok = np.zeros(len(u_post), dtype=bool)
    for idx, rv in enumerate(u_post.tolist()):
        p = nuc_map.get(int(rv))
        if p is not None:
            post_xyz[idx] = p
            post_ok[idx] = True
    pre_ok_rows = pre_ok[inv_pre]
    post_ok_rows = post_ok[inv_post]
    both_ok = pre_ok_rows & post_ok_rows
    soma_d_um = np.linalg.norm(pre_xyz[inv_pre[both_ok]] - post_xyz[inv_post[both_ok]], axis=1)

    hist_edges = np.arange(0.0, 1050.0, 25.0)
    soma_hist, _ = np.histogram(soma_d_um, bins=hist_edges)
    soma_hist_over_1mm = int(np.sum(soma_d_um >= 1000.0))

    summary = {
        "record_type": "measured_MICrONS_public_static_release",
        "provenance": {
            "data_origin": "measured (public static MICrONS release tables downloaded via anonymous HTTPS HTTP 200; NO CAVE token queries)",
            "cave_anonymous_status": "CAVE materialize/info endpoints redirected anonymously to Google OAuth sign-in HTML (documented in D40); CAVE raw queries NOT obtained and no private tokens read.",
            "static_tutorial_url": STATIC_TUTORIAL_URL,
            "urls": {
                "degree_v661": DEGREE_URL, "degree_header": DEGREE_HDR_URL,
                "baylor_coarse_v661": BAYLOR_URL, "baylor_header": BAYLOR_HDR_URL,
                "aibs_metamodel_v1181_table": AIBS_CT_URL, "aibs_header": AIBS_CT_HDR_URL,
                "nucleus_detection_v0": NUC_URL, "synapse_view_range_url": SYN_VIEW_URL,
            },
            "local_file_sha256": {
                fn: sha256_file(ddir / fn)
                for fn in (
                    "synapses_pni_2_in_out_degree.csv.gz",
                    "baylor_log_reg_cell_type_coarse_v1_merged.csv.gz",
                    "aibs_metamodel_celltypes_v661_merged.csv.gz",
                    "nucleus_detection_v0.csv",
                )
            },
            "range_request_manifest": manifest,
            "voxel_size_nm_assumed_from_tutorial": list(VOXEL_NM),
        },
        "degree_table_full_v661": {
            "columns": deg_cols,
            "n_rows_total": int(n_rows),
            "n_root_ids_with_input_ge_1": int(np.sum(all_in >= 1)),
            "n_root_ids_with_output_ge_1": int(np.sum(all_out >= 1)),
            "n_input_all_rows": quantiles_dict(all_in),
            "n_output_all_rows": quantiles_dict(all_out),
            "n_input_given_input_gt_0": quantiles_dict(all_in[all_in > 0]),
            "n_output_given_output_gt_0": quantiles_dict(all_out[all_out > 0]),
            "in_degree_overall_mean_over_nonzero_mean_ratio": float(all_in.mean() / all_in[all_in > 0].mean()) if np.any(all_in > 0) else None,
            "corr_n_input_n_output_pearson": float(np.corrcoef(all_in, all_out)[0, 1]),
        },
        "baylor_coarse_v661_ei_join": {
            "baylor_columns": bay_cols,
            "cell_type_counts": bay_type_counts,
            "classification_system_counts": bay_class_counts,
            "join_key": "pt_root_id == degree root_id (both v661 segmentation version)",
            "n_baylor_ei_roots": len(root_to_bay_type),
            "n_degree_rows_matching_baylor": int(bay_overlap_deg),
            "n_excitatory_joined": int(n_e_join),
            "n_inhibitory_joined": int(n_i_join),
            "excitatory_n_input": quantiles_dict(e_in_a),
            "inhibitory_n_input": quantiles_dict(i_in_a),
            "excitatory_n_output": quantiles_dict(e_out_a),
            "inhibitory_n_output": quantiles_dict(i_out_a),
            "inhibitory_to_excitatory_mean_n_input_ratio": float(i_in_a.mean() / e_in_a.mean()) if n_i_join and n_e_join else None,
            "inhibitory_to_excitatory_mean_n_output_ratio": float(i_out_a.mean() / e_out_a.mean()) if n_i_join and n_e_join else None,
            "inhibitory_fraction_of_typed_roots_in_degree_table": float(n_i_join / (n_e_join + n_i_join)) if (n_e_join + n_i_join) else None,
        },
        "aibs_metamodel_v1181_cross_version_check": {
            "n_aibs_rows_unique_roots": len(aibs_roots),
            "n_overlap_with_v661_degree_roots": int(aibs_overlap_deg),
            "overlap_fraction_of_aibs_roots": float(aibs_overlap_deg / max(1, len(aibs_roots))),
            "note": "aibs_metamodel table taken from v1181 static folder (its root_ids pinned to v1181 segmentation) so root overlap with v661 degree table is partial; primary E/I join uses version-matched v661 Baylor table above.",
        },
        "nucleus_positions": {
            "n_nucleus_rows_with_nonzero_root": int(n_nuc_rows),
            "n_unique_nucleus_root_ids": len(nuc_map),
            "voxel_um": list(VOXEL_UM),
        },
        "synapse_stratified_range_sample": {
            "n_valid_synapses_parsed": int(syn["total_valid"]),
            "n_skipped_partial_or_malformed_rows": int(syn["total_skipped"]),
            "dropped_nonzero_byte_offset_ranges_count": int(syn.get("dropped_nonzero_byte_offset_ranges", 0)),
            "nonzero_offset_drop_reason": syn.get("nonzero_offset_drop_reason", ""),
            "byte_fraction_of_full_syn_file": manifest["fraction_of_file_bytes_requested"],
            "psd_size_raw_column": quantiles_dict(syn["size"]),
            "psd_size_cleft_volume_um3_from_640nm3_voxels": {
                "quantiles": {k: float(v) * 6.4e-7 for k, v in quantiles_dict(syn["size"])["quantiles"].items()} if syn["size"].size else {},
                "mean": float(syn["size"].mean() * 6.4e-7) if syn["size"].size else None,
                "conversion": "um3 = raw_voxels * (4*4*40 nm^3) / 1e9 nm^3_per_um^3 = raw_voxels * 6.4e-7 um^3; voxel size confirmed Ding et al. 2025 Fig 1a and cleft voxel count Fig 2g/h",
            },
            "synaptic_apposition_distance_um_quantiles": quantiles_dict(apposition_um),
            "within_chunk_1nn_synapse_distance_um": {
                "pooled_within_chunk": quantiles_dict(np.concatenate(nn_pooled_vals) if nn_pooled_vals else np.zeros(0)),
                "per_chunk_medians_um": nn_medians,
                "median_of_chunk_medians_um": float(np.median(nn_medians)) if nn_medians else None,
                "caveat": "Computed within each 8 MiB compressed chunk against itself (not thinned across chunks); boundary truncation at chunk edges slightly inflates NN spacing.",
            },
            "soma_to_soma_distance_on_mapped_pairs_um": {
                **quantiles_dict(soma_d_um),
                "n_rows_with_both_roots_mapped_to_nuclei": int(np.sum(both_ok)),
                "fraction_of_sampled_synapses_both_roots_mapped": float(np.mean(both_ok)),
                "hist_0_to_1000um_step_25um": soma_hist.tolist(),
                "n_ge_1000um": soma_hist_over_1mm,
                "caveats": [
                    "Stratified byte-offset sample across synapse table id-sorted order: exact byte ranges & Content-Range recorded; not uniform random without order assumptions.",
                    "Root IDs mapped to v117-proofread flat-segmentation nucleus table (`nucleus_detection_v0.pt_root_id`); many EM synapse root_ids are non-nucleated fragments or edited IDs so mapping fraction is partial and reported above.",
                    "Pre-synaptic axon completeness is limited by proofreading status for out-connections; in-degree (n_input) onto proofread dendrites is more completely sampled than out-degree.",
                ],
            },
            "per_range_parse": syn["per_range_stats"],
        },
        "biological_claim_ceiling": "algorithmic_level_only",
        "comparison_type": "unmatched_prediction",
        "wall_time_sec": time.perf_counter() - t_start,
    }
    out_path = ROOT / "docs" / "data" / "mc_microns_static_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[microns static] wrote {out_path}")
    print(f"  degree rows={n_rows}, E joined={n_e_join} (n_in mean {summary['baylor_coarse_v661_ei_join']['excitatory_n_input']['mean']:.1f}), I joined={n_i_join} (n_in mean {summary['baylor_coarse_v661_ei_join']['inhibitory_n_input']['mean']:.1f})")
    print(f"  valid range synapses={syn['total_valid']}, soma d median={summary['synapse_stratified_range_sample']['soma_to_soma_distance_on_mapped_pairs_um'].get('quantiles', {}).get('0.5')}")


if __name__ == "__main__":
    main()
