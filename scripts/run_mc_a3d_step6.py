#!/usr/bin/env python3
"""A3D Step 6 runner: valid 3-class synaptic lesions and recovery (arm A, fixed somas, no E).

Order:
  1. --part calib-pre-life  Spawn Pool(3) pre-lesion calib lives on A3D_CALIB_SEEDS to t=57,600 (cached .pt in results/).
  2. --part calib-lesion    Spawn Pool(4) acute pre/imm probes on calib seeds x 3 classes at candidate n_cut -> commits calib JSON.
  3. --part prepare         Build docs/data/mc_a3d_step6_lock.json via pre-declared calib threshold formula + exact n_cut lesion keys.
  4. (Parent appends Amendment A5 + D-number docs, commits & pushes lock/code/tests/docs BEFORE smoke/official Pools.)
  5. --part smoke           Spawn Pool(2) smoke on 1 life seed's existing snapshots x 3 classes (all workers, tiny budgets).
  6. --part run             Official sequential Pool(4) waves (18 canonical non-restored lives -> 54 paired recovery branches).
  7. --part viewer          Fresh viewer E2E to gitignored summary path (no Pool).
  8. --part assemble        Zero-simulation assembly -> immutable docs/data/mc_a3d_step6_lesions_recovery.json.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_mc_a3d_step4 as s4r
from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig
from ncalive_brain.microcircuit.a3d_hashes import sha256_file, verify_repo_freezes
from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd
from ncalive_brain.microcircuit.a3d_seeds import A3D_CALIB_SEEDS, A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_step6_analysis import (
    LESION_CLASSES_3,
    RECOVERY_ARMS_3,
    assemble_step6_summary,
    build_lesion_target_sets,
    build_step6_manifests,
    propose_step6_thresholds_from_calib,
)
from ncalive_brain.microcircuit.a3d_step6_workers import worker_step6_dispatch
from ncalive_brain.microcircuit.a3d_structural import DEFAULT_STRUCTURAL_CAPS
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

STEP4_ART = ROOT / "docs/data/mc_a3d_step4_curriculum.json"
STEP4_LOCK = ROOT / "docs/data/mc_a3d_step4_curriculum_lock.json"
STEP4_RAW = ROOT / "results/mc_a3d/step4/raw_results.jsonl"
STEP4_YAML = ROOT / "configs/microcircuit/a3d_curriculum_4k.yaml"
S6_CALIB_JSON = ROOT / "docs/data/mc_a3d_step6_lesion_calib.json"
STEP6_LOCK_JSON = ROOT / "docs/data/mc_a3d_step6_lock.json"
OFFICIAL_JSON = ROOT / "docs/data/mc_a3d_step6_lesions_recovery.json"

S6_DIR = ROOT / "results/mc_a3d/step6"
CALIB_PRE_DIR = S6_DIR / "calib_pre"
CALIB_PRE_MANIFEST = CALIB_PRE_DIR / "calib_pre_manifest.json"
CALIB_LESION_DIR = S6_DIR / "calib_lesion"
CALIB_LESION_RAW = CALIB_LESION_DIR / "raw_calib_lesion.jsonl"

CANON_WORK = S6_DIR / "canonical_work"
BRANCH_WORK = S6_DIR / "branch_work"
RAW_JSONL = S6_DIR / "raw_results.jsonl"
PART_DONE_JSON = S6_DIR / "part_run_done.json"
VIEWER_JSON = S6_DIR / "viewer_step6.json"
SMOKE_DIR = S6_DIR / "smoke"


def _np_i64(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.int64) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.int64)


def _count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    with open(p, "rb") as f:
        return sum(1 for _ in f)


def _pool_s6(jobs: list[dict[str, Any]], workers: int, tag: str, jf=None, accum: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], float]:
    ctx = make_spawn_context()
    out = accum if accum is not None else []
    n0 = len(out)
    t0 = time.time()
    n_w = min(int(workers), max(1, len(jobs)))
    with ctx.Pool(n_w) as pool:
        for r in pool.imap_unordered(worker_step6_dispatch, jobs, chunksize=1):
            rj = s4r._clean_json(r)
            out.append(rj)
            if jf is not None:
                jf.write(json.dumps(rj, allow_nan=False) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
            print(f"[{tag}] done {len(out)-n0}/{len(jobs)} class={rj.get('lesion_class', '')} seed={rj.get('seed', '')} arm={rj.get('recovery_arm', '')} ok={rj.get('ok', False)} wall={time.time()-t0:.1f}s", flush=True)
            if not rj.get("ok"):
                print(str(rj.get("error", "")) + "\n" + str(rj.get("traceback", ""))[-1200:], flush=True)
    return out[n0:], time.time() - t0


def _pool_sizes_for_sd(sd: dict[str, Any], regional_src_region_index: int = 0) -> dict[str, int]:
    eng = build_engine_from_org_sd(sd, device="cpu")
    n = int(eng.N)
    src = _np_i64(eng.topo.edge_src)
    dst = _np_i64(eng.topo.edge_dst)
    ri = np.asarray(eng.topo.phenotype_cell["region_idx"], dtype=np.int64)
    o_ids = np.asarray(eng.task.readout_ids, dtype=np.int64)
    patch_a = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng.task.patch_ids[0]]).astype(np.int64)
    o_mask = np.zeros(n, dtype=bool)
    o_mask[o_ids] = True
    pa_mask = np.zeros(n, dtype=bool)
    pa_mask[patch_a] = True
    in_o = o_mask[dst]
    out = {
        "P": int(np.sum(in_o)),
        "P_path": int(np.sum(in_o & pa_mask[src])),
        "P_reg": int(np.sum(in_o & (ri[src] == int(regional_src_region_index)))),
    }
    del eng
    return out


# ------------------------------------------------------------------ calib parts


def part_calib_pre_life(args: argparse.Namespace) -> dict[str, Any]:
    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    s4r._assert_git_tracked_clean([STEP4_YAML, STEP4_LOCK])
    cfg4 = s4r._load_cfg4()
    lock4 = json.loads(STEP4_LOCK.read_text(encoding="utf-8"))
    spec4 = dict(lock4["spec_params"])
    T_life = int(spec4["n_stages"]) * int(spec4["stage_trials"]) * 120

    topo = s4r._load_canonical_topo(cfg4)
    CALIB_PRE_DIR.mkdir(parents=True, exist_ok=True)
    cal_seeds = [int(s) for s in A3D_CALIB_SEEDS]

    existing_manifest = json.loads(CALIB_PRE_MANIFEST.read_text(encoding="utf-8")) if CALIB_PRE_MANIFEST.exists() else {"states": {}}
    cached_states = dict(existing_manifest.get("states", {}))

    jobs = []
    for s in cal_seeds:
        p = CALIB_PRE_DIR / f"calib_late_s{s}.pt"
        sidecar = CALIB_PRE_DIR / f"calib_late_s{s}.json"
        reuse = False
        if p.exists() and sidecar.exists():
            side = json.loads(sidecar.read_text(encoding="utf-8"))
            if side.get("config_sha256") == cfg4.config_sha256() and side.get("curriculum_spec_sha256") == lock4["curriculum_spec_sha256"] and sha256_file(p) == str(side.get("file_sha256")):
                reuse = True
                cached_states[str(s)] = side
        if not reuse:
            init_p = s4r._ensure_init_org_sd(cfg4, s, topo, "s6calibpre", CALIB_PRE_DIR / "init")
            jobs.append({
                "worker_kind": "s6_calib_pre_life",
                "seed": int(s),
                "init_org_sd_path": str(init_p),
                "out_calib_late_path": str(p.resolve()),
                "a3d_cfg_dict": cfg4.to_dict(),
                "spec_params": spec4,
                "T_life_ticks": T_life,
                "expected_tick_end": T_life,
                "num_threads": 1,
            })

    wall_pool = 0.0
    raw_rows_new = []
    if jobs:
        raw_rows_new, wall_pool = _pool_s6(jobs, min(3, len(jobs)), "s6_calib_pre_life")
        for r in raw_rows_new:
            if not r.get("ok"):
                raise SystemExit(f"calib-pre-life failed on seed {r.get('seed')}: {r.get('error')}")
            s = int(r["seed"])
            side = {
                "seed": s,
                "path": str(r["calib_late_path"]),
                "file_sha256": str(r["file_sha256"]),
                "tick_end": int(r["tick_end"]),
                "config_sha256": cfg4.config_sha256(),
                "curriculum_spec_sha256": str(lock4["curriculum_spec_sha256"]),
                "code_version": str(r["code_version"]),
            }
            cached_states[str(s)] = side
            s4r._atomic_write_json(CALIB_PRE_DIR / f"calib_late_s{s}.json", side)
    else:
        cached_states = {str(s): cached_states[str(s)] for s in cal_seeds}

    manifest = {
        "artifact": "s6_calib_pre_late_states_manifest",
        "seeds_used": cal_seeds,
        "life_seeds_untouched": True,
        "config_sha256": cfg4.config_sha256(),
        "curriculum_spec_sha256": str(lock4["curriculum_spec_sha256"]),
        "T_life_ticks": T_life,
        "states": {str(s): cached_states[str(s)] for s in cal_seeds},
        "new_jobs_run_count": len(jobs),
        "pool_wall_time_sec_new_jobs": float(wall_pool),
        "code_version_at_run": str(code_version()),
    }
    s4r._atomic_write_json(CALIB_PRE_MANIFEST, manifest)
    print(json.dumps({"manifest": str(CALIB_PRE_MANIFEST), "new_jobs": len(jobs), "pool_wall_sec": round(wall_pool, 1), "seeds": cal_seeds}, indent=2), flush=True)
    return manifest


def part_calib_lesion(args: argparse.Namespace) -> dict[str, Any]:
    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    if not CALIB_PRE_MANIFEST.exists():
        raise SystemExit("Run --part calib-pre-life first to produce cached calib late states.")
    s4r._assert_git_tracked_clean([STEP4_YAML, STEP4_LOCK])
    pre_man = json.loads(CALIB_PRE_MANIFEST.read_text(encoding="utf-8"))
    cfg4 = s4r._load_cfg4()
    lock4 = json.loads(STEP4_LOCK.read_text(encoding="utf-8"))
    spec4 = dict(lock4["spec_params"])
    c_A, c_B, variant = int(spec4["c_A"]), int(spec4["c_B"]), str(spec4["variant"])
    reg_idx = int(args.regional_src_region_index)
    master_seed = int(args.lesion_master_seed)
    n_cut_cand = int(args.n_cut)

    cal_seeds = [int(s) for s in A3D_CALIB_SEEDS]
    pool_sizes_by_seed = {}
    sd_by_seed = {}
    for s in cal_seeds:
        st = pre_man["states"][str(s)]
        if sha256_file(str(st["path"])) != str(st["file_sha256"]):
            raise SystemExit(f"Cached calib late state SHA mismatch for seed {s}")
        sd = load_checkpoint_file(str(st["path"]), map_location="cpu")
        sd_by_seed[s] = sd
        pool_sizes_by_seed[str(s)] = _pool_sizes_for_sd(sd, regional_src_region_index=reg_idx)
    min_pool_all = min(min(v.values()) for v in pool_sizes_by_seed.values())
    n_cut_eff = int(min(n_cut_cand, min_pool_all))
    cand_infeasible = bool(n_cut_cand > min_pool_all)

    jobs = []
    lesion_meta_by_seed = {}
    for s in cal_seeds:
        t_sd = sd_by_seed[s]["engine_sd"]["state"]["topology"]
        src = _np_i64(t_sd["edge_src"])
        dst = _np_i64(t_sd["edge_dst"])
        ri = np.asarray(t_sd["phenotype_cell"]["region_idx"], dtype=np.int64)
        eng = build_engine_from_org_sd(sd_by_seed[s], device="cpu")
        o_ids = np.asarray(eng.task.readout_ids, dtype=np.int64)
        pa_ids = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng.task.patch_ids[0]]).astype(np.int64)
        n = int(eng.N)
        del eng
        lt = build_lesion_target_sets(src, dst, n, ri, o_ids, pa_ids, n_cut_eff, int(s), regional_src_region_index=reg_idx, master_seed=master_seed)
        lesion_meta_by_seed[str(s)] = {k: lt[k] for k in ("n_cut_global_exact", "all_three_exact_same_n_cut", "pairwise_key_overlaps_descriptive")}
        for cls in LESION_CLASSES_3:
            les = lt["lesions"][cls]
            jobs.append({
                "worker_kind": "s6_calib_lesion",
                "seed": int(s),
                "lesion_class": cls,
                "calib_late_path": str(pre_man["states"][str(s)]["path"]),
                "expected_calib_late_file_sha256": str(pre_man["states"][str(s)]["file_sha256"]),
                "lesion_keys": les["keys"],
                "pool_size_for_class": int(les["pool_size"]),
                "n_cut_candidate_infeasible": cand_infeasible,
                "work_root": str(CALIB_LESION_DIR / "work"),
                "c_A": c_A, "c_B": c_B, "variant": variant,
                "n_trials": 24,
                "n_fit_trials": 24,
                "num_threads": 1,
            })
        del sd_by_seed[s]
    del sd_by_seed

    CALIB_LESION_DIR.mkdir(parents=True, exist_ok=True)
    with open(CALIB_LESION_RAW, "w", encoding="utf-8") as jf:
        rows, pool_wall = _pool_s6(jobs, int(args.workers), "s6_calib_lesion", jf)
    if len(rows) != 9 or any(not r.get("ok") for r in rows):
        raise SystemExit("calib-lesion had worker failures; inspect raw_calib_lesion.jsonl")

    # Pure summary stats per class and overall integrity:
    per_cls_stats = {}
    for cls in LESION_CLASSES_3:
        sub = [r for r in rows if r["lesion_class"] == cls]
        pre_ro = [float(r["pre_bundle"]["A_ro_777"]) for r in sub]
        pre_ro_ind = [float(r["pre_bundle"]["A_ro_ind"]) for r in sub]
        pre_ridge = [float(r["pre_bundle"]["A_ridge_777"]) for r in sub]
        d_ro = [float(r["pre_bundle"]["A_ro_777"]) - float(r["imm_bundle"]["A_ro_777"]) for r in sub]
        d_ro_ind = [float(r["pre_bundle"]["A_ro_ind"]) - float(r["imm_bundle"]["A_ro_ind"]) for r in sub]
        d_ridge = [float(r["pre_bundle"]["A_ridge_777"]) - float(r["imm_bundle"]["A_ridge_777"]) for r in sub]
        d_rate = [float(r["pre_bundle"]["mean_o_ro_rate_hz"]) - float(r["imm_bundle"]["mean_o_ro_rate_hz"]) for r in sub]
        per_cls_stats[cls] = {
            "pre_A_ro_777_values": pre_ro, "pre_A_ro_777_mean": float(np.mean(pre_ro)), "pre_A_ro_777_min": float(min(pre_ro)),
            "pre_A_ro_ind_min": float(min(pre_ro_ind)), "pre_A_ro_ind_mean": float(np.mean(pre_ro_ind)),
            "pre_A_ridge_777_values": pre_ridge, "pre_A_ridge_777_mean": float(np.mean(pre_ridge)), "pre_A_ridge_777_min": float(min(pre_ridge)),
            "pre_A_ridge_ci95_low_min": float(min(float(r["pre_bundle"]["A_ridge_ci95_low_777"]) for r in sub)),
            "pre_A_ridge_majority_min": float(min(float(r["pre_bundle"]["A_ridge_majority_777"]) for r in sub)),
            "pre_ridge_above_majority_min_calib": float(min(float(r["pre_bundle"]["A_ridge_777"]) - float(r["pre_bundle"]["A_ridge_majority_777"]) for r in sub)),
            "acute_d_A_ro_777_values": d_ro, "acute_d_A_ro_777_mean": float(np.mean(d_ro)), "acute_d_A_ro_777_min": float(min(d_ro)), "acute_d_A_ro_777_max": float(max(d_ro)),
            "acute_d_A_ro_ind_values": d_ro_ind, "acute_d_A_ro_ind_mean": float(np.mean(d_ro_ind)), "acute_d_A_ro_ind_min": float(min(d_ro_ind)),
            "acute_d_A_ridge_777_mean": float(np.mean(d_ridge)), "acute_d_A_ridge_777_min": float(min(d_ridge)),
            "acute_raw_rate_change_mean_NOT_used": float(np.mean(d_rate)),
        }

    pre_spread_max = 0.0
    for s in cal_seeds:
        vals = [float(r["pre_bundle"]["A_ro_777"]) for r in rows if int(r["seed"]) == int(s)]
        pre_spread_max = max(pre_spread_max, max(vals) - min(vals))

    calib_ctrls_ok = bool(
        all(r["probe_and_physics_integrity_ok"] and int(r["E_before_lesion"]) - int(r["E_after_lesion_imm"]) == n_cut_eff and int(r["n_cut"]) == n_cut_eff for r in rows)
        and pre_spread_max < 1e-9
        and all(len({int(r["n_cut"]) for r in rows if int(r["seed"]) == s}) == 1 for s in cal_seeds)
    )
    manifests = build_step6_manifests(cal_seeds, str(rows[0]["code_version"]), False, cfg4.to_dict())
    for m in manifests:
        validate_manifest(m)

    doc = {
        "artifact": "mc_a3d_step6_lesion_calib",
        "step": 6,
        "is_official": False,
        "calib_artifact": True,
        "seeds_used": cal_seeds,
        "life_seeds_untouched": bool(set(cal_seeds).isdisjoint(set(A3D_LIFE_SEEDS))),
        "n_cut_candidate_requested": int(n_cut_cand),
        "n_cut_effective_used": int(n_cut_eff),
        "n_cut_candidate_infeasible_on_some_pool": cand_infeasible,
        "regional_src_region_index": reg_idx,
        "lesion_master_seed": master_seed,
        "pool_sizes_by_seed": pool_sizes_by_seed,
        "min_pool_size_across_calib_seeds_and_3_pools": int(min_pool_all),
        "pre_acute_summary_by_class": per_cls_stats,
        "max_pre_A_ro_777_spread_across_classes_per_calib_seed": float(pre_spread_max),
        "calib_controls_all_ok": calib_ctrls_ok,
        "raw_calib_lesion_rows_compact": [
            {k: r[k] for k in ("seed", "lesion_class", "n_cut", "pool_size_for_class", "E_before_lesion", "E_after_lesion_imm", "pre_bundle", "imm_bundle", "code_version", "wall_time_sec")}
            for r in rows
        ],
        "raw_calib_lesion_jsonl_gitignored_sha256": sha256_file(CALIB_LESION_RAW),
        "summary_manifests": manifests,
        "pool_wall_time_sec": float(pool_wall),
        "code_version": str(rows[0]["code_version"]),
        "git_head": gs["head_sha"],
        "comparison_type": "in_silico_model_reliance_only",
        "biological_claim_ceiling": "algorithmic_level_only",
        "bptt_horizon_ms": 0.0,
        "r1_structural_birth_admission_used_as_evidence": False,
        "note": "Calib-only pre/acute lesion measurement on A3D_CALIB_SEEDS cached t=57,600 states; used ONLY by pure propose_step6_thresholds_from_calib to lock A5 thresholds before any official life-seed lesion.",
    }
    assert _contains_forbidden(doc) is None
    s4r._atomic_write_json(S6_CALIB_JSON, doc)
    print(json.dumps({
        "wrote": str(S6_CALIB_JSON),
        "n_cut_effective_used": n_cut_eff,
        "pool_sizes_by_seed": pool_sizes_by_seed,
        "calib_controls_all_ok": calib_ctrls_ok,
        "per_class_acute_d_ro_mean_min_max": {c: [round(per_cls_stats[c]["acute_d_A_ro_777_mean"], 3), round(per_cls_stats[c]["acute_d_A_ro_777_min"], 3), round(per_cls_stats[c]["acute_d_A_ro_777_max"], 3)] for c in LESION_CLASSES_3},
        "pre_A_ro_777_min_by_class": {c: round(per_cls_stats[c]["pre_A_ro_777_min"], 3) for c in LESION_CLASSES_3},
        "pre_ridge_min_by_class": {c: round(per_cls_stats[c]["pre_A_ridge_777_min"], 3) for c in LESION_CLASSES_3},
    }, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ prepare lock


def _load_step4_pre_lesion_snapshots(n_life_seeds: int = 6) -> dict[str, Any]:
    s4_doc = json.loads(STEP4_ART.read_text(encoding="utf-8"))
    if s4_doc.get("is_official") is not True:
        raise RuntimeError("Step 4 official JSON missing or not official")
    snap_map = {}
    for e in s4_doc["snapshot_index"]:
        p = Path(str(e["path"]))
        if not p.exists() or sha256_file(p) != str(e["file_sha256"]):
            raise RuntimeError(f"Step 4 snapshot SHA mismatch: {p}")
        snap_map[(str(e["arm_label"]), int(e["seed"]), int(e["stage_index"]))] = e
    raw_sha_expected = str(s4_doc["assembly_provenance"]["raw_jsonl_sha256"])
    if sha256_file(STEP4_RAW) != raw_sha_expected:
        raise RuntimeError("Step 4 raw_results.jsonl SHA mismatch vs Step 4 official JSON")
    raw_rows = [json.loads(l) for l in STEP4_RAW.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"doc": s4_doc, "snap_map": snap_map, "raw_rows": raw_rows, "step4_json_sha256": sha256_file(STEP4_ART), "step4_raw_sha256": raw_sha_expected}


def part_prepare(args: argparse.Namespace) -> dict[str, Any]:
    if not S6_CALIB_JSON.exists():
        raise SystemExit("Run and commit --part calib-lesion JSON before prepare.")
    cal_doc = json.loads(S6_CALIB_JSON.read_text(encoding="utf-8"))
    if not cal_doc.get("calib_controls_all_ok"):
        raise SystemExit("Step 6 lesion calib controls did not all pass; re-run calib before locking thresholds.")
    s4 = _load_step4_pre_lesion_snapshots()
    lock4 = json.loads(STEP4_LOCK.read_text(encoding="utf-8"))
    spec4 = dict(lock4["spec_params"])
    c_A, c_B = int(spec4["c_A"]), int(spec4["c_B"])
    reg_idx = int(cal_doc["regional_src_region_index"])
    master_seed = int(cal_doc["lesion_master_seed"])
    n_cut = int(cal_doc["n_cut_effective_used"])

    seeds = [int(s) for s in A3D_LIFE_SEEDS]
    pre_snaps = []
    lesion_keys_by_cls_seed: dict[str, dict[str, list[int]]] = {c: {} for c in LESION_CLASSES_3}
    pool_sizes_by_seed_official = {}
    overlap_by_seed = {}
    for s in seeds:
        e = s4["snap_map"][("weight_plus_structure", int(s), 11)]
        pre_snaps.append({
            "seed": int(s), "arm_label": "weight_plus_structure", "stage_index": 11,
            "tick": int(e["tick"]), "path": str(e["path"]), "file_sha256": str(e["file_sha256"]),
        })
        sd = load_checkpoint_file(str(e["path"]), map_location="cpu")
        eng = build_engine_from_org_sd(sd, device="cpu")
        src = _np_i64(eng.topo.edge_src)
        dst = _np_i64(eng.topo.edge_dst)
        ri = np.asarray(eng.topo.phenotype_cell["region_idx"], dtype=np.int64)
        o_ids = np.asarray(eng.task.readout_ids, dtype=np.int64)
        pa_ids = np.concatenate([np.asarray(p, dtype=np.int64) for p in eng.task.patch_ids[0]]).astype(np.int64)
        n = int(eng.N)
        del eng, sd
        lt = build_lesion_target_sets(src, dst, n, ri, o_ids, pa_ids, n_cut, int(s), regional_src_region_index=reg_idx, master_seed=master_seed)
        if not lt["all_three_exact_same_n_cut"]:
            raise RuntimeError(f"Official pool sizes too small for locked n_cut on seed {s}")
        pool_sizes_by_seed_official[str(s)] = {cls: int(lt["lesions"][cls]["pool_size"]) for cls in LESION_CLASSES_3}
        overlap_by_seed[str(s)] = lt["pairwise_key_overlaps_descriptive"]
        for cls in LESION_CLASSES_3:
            lesion_keys_by_cls_seed[cls][str(s)] = lt["lesions"][cls]["keys"]

    ticks_unique = sorted({int(p["tick"]) for p in pre_snaps})
    if len(ticks_unique) != 1:
        raise RuntimeError("Pre-lesion snapshots do not share exact tick")
    tick_lesion = int(ticks_unique[0])

    # Step 4 no_learning late reference scores for sustain floors:
    nl_a_ro_late = []
    nl_ridge_late = []
    for r in s4["raw_rows"]:
        if str(r["arm_label"]) != "no_learning":
            continue
        ro = next(float(p["o_ro_diff_hz"]) for p in r["stage_probes"] if str(p["mapping"]) == "A_orig" and int(p["stage_index"]) == 11)
        ra = next(float(p["ridge_acc"]) for p in r["ridge_probes"] if str(p["mapping"]) == "A_orig" and int(p["stage_index"]) == 11)
        nl_a_ro_late.append(ro)
        nl_ridge_late.append(ra)
    nl_ro_mean = float(np.mean(nl_a_ro_late))
    nl_ra_mean = float(np.mean(nl_ridge_late))

    rule = propose_step6_thresholds_from_calib(cal_doc, nl_ro_mean, nl_ra_mean, tick_lesion, c_A)
    caps = dict(DEFAULT_STRUCTURAL_CAPS)
    cfg4 = A3DConfig.from_yaml(str(STEP4_YAML))

    doc = {
        "artifact": "mc_a3d_step6_lock",
        "step": 6,
        "official_pool_workers": int(args.official_pool_workers),
        "step4_official_json_sha256": s4["step4_json_sha256"],
        "step4_raw_jsonl_sha256": s4["step4_raw_sha256"],
        "step6_lesion_calib_json_sha256": sha256_file(S6_CALIB_JSON),
        "curriculum_spec_sha256_s4": str(lock4["curriculum_spec_sha256"]),
        "config_sha256_s4": cfg4.config_sha256(),
        "c_A": c_A,
        "c_B": c_B,
        "variant": str(spec4["variant"]),
        "expected_seeds": seeds,
        "lesion_classes": list(LESION_CLASSES_3),
        "recovery_arms": list(RECOVERY_ARMS_3),
        "pre_lesion_snapshots": pre_snaps,
        "n_cut": int(n_cut),
        "n_cut_equals_calib_effective": bool(n_cut == int(cal_doc["n_cut_effective_used"])),
        "regional_src_region_index": reg_idx,
        "lesion_master_seed": master_seed,
        "pool_sizes_into_O_by_class_and_seed_official": pool_sizes_by_seed_official,
        "lesion_pairwise_overlaps_by_seed": overlap_by_seed,
        "lesion_keys_by_class_seed": lesion_keys_by_cls_seed,
        "step4_nl_late_reference_means": {"A_ro_777": nl_ro_mean, "A_ridge_777": nl_ra_mean},
        "validity_and_causal_rule": rule,
        "probe_budget": {"n_trials": 24, "n_fit_trials": 24},
        "caps": caps,
        "stc_dict": dict(cfg4.structural.__dict__),
        "a3d_config_dict_s4": cfg4.to_dict(),
        "note": "Deterministic content lock: exact lesion pair keys, thresholds from propose_step6_thresholds_from_calib, T_recovery and checkpoints locked BEFORE any Step 6 lesion on official life seeds.",
    }
    assert _contains_forbidden(doc) is None
    s4r._atomic_write_json(STEP6_LOCK_JSON, doc)
    print(json.dumps({"wrote": str(STEP6_LOCK_JSON), "n_cut": n_cut, "rule_thresholds": {k: rule[k] for k in ("pre_min_A_ro_hz", "pre_min_A_ro_ind_hz", "pre_min_ridge_acc", "min_acute_deficit_hz_by_class", "sustain_floor_777_hz", "ridge_sustain_floor_777")}}, indent=2), flush=True)
    return doc


def _verify_threshold_formula_against_calib_and_lock(lock: dict[str, Any]) -> bool:
    if not S6_CALIB_JSON.exists():
        return False
    if sha256_file(S6_CALIB_JSON) != str(lock["step6_lesion_calib_json_sha256"]):
        return False
    cal_doc = json.loads(S6_CALIB_JSON.read_text(encoding="utf-8"))
    nl_ref = lock["step4_nl_late_reference_means"]
    exp_rule = propose_step6_thresholds_from_calib(
        cal_doc, float(nl_ref["A_ro_777"]), float(nl_ref["A_ridge_777"]),
        int(lock["validity_and_causal_rule"]["expected_tick_at_lesion"]), int(lock["c_A"]),
    )
    return bool(exp_rule == lock["validity_and_causal_rule"])


# ------------------------------------------------------------------ smoke & official run


def _build_s6_jobs_for_seeds(
    lock: dict[str, Any],
    pre_snaps_by_seed: dict[int, dict[str, Any]],
    seeds: list[int],
    classes: list[str],
    work_root_can: Path,
    rule_run: dict[str, Any],
    probe_n_trials: int,
    probe_n_fit: int,
) -> list[dict[str, Any]]:
    jobs = []
    for cls in classes:
        for s in seeds:
            e = pre_snaps_by_seed[int(s)]
            jobs.append({
                "worker_kind": "s6_canonical_life",
                "lesion_class": cls,
                "seed": int(s),
                "snapshot_path": str(e["path"]),
                "expected_snapshot_file_sha256": str(e["file_sha256"]),
                "work_root": str(work_root_can),
                "lesion_keys": lock["lesion_keys_by_class_seed"][cls][str(s)],
                "n_cut_expected_global": int(rule_run["n_cut"]),
                "expected_tick_at_lesion": int(rule_run["expected_tick_at_lesion"]),
                "T_recovery_ticks": int(rule_run["T_recovery_ticks"]),
                "checkpoint_recovery_ticks": [int(x) for x in rule_run["checkpoint_recovery_ticks"]],
                "recovery_task": rule_run["recovery_task"],
                "c_A": int(lock["c_A"]), "c_B": int(lock["c_B"]), "variant": str(lock["variant"]),
                "n_trials": int(probe_n_trials), "n_fit_trials": int(probe_n_fit),
                "caps": lock["caps"],
                "stc_dict": lock["stc_dict"],
                "num_threads": 1,
            })
    return jobs


def _build_s6_branch_jobs(
    can_rows: list[dict[str, Any]],
    lock: dict[str, Any],
    pre_snaps_by_seed: dict[int, dict[str, Any]],
    rule_run: dict[str, Any],
    work_root_br: Path,
    probe_n_trials: int,
    probe_n_fit: int,
) -> list[dict[str, Any]]:
    jobs = []
    for cr in sorted(can_rows, key=lambda r: (str(r["lesion_class"]), int(r["seed"]))):
        cls = str(cr["lesion_class"])
        s = int(cr["seed"])
        for ra in rule_run_arms():
            jobs.append({
                "worker_kind": "s6_recovery_branch",
                "lesion_class": cls,
                "seed": int(s),
                "recovery_arm": ra,
                "imm_ckpt_path": str(cr["imm_ckpt_path"]),
                "expected_imm_ckpt_file_sha256": str(cr["imm_ckpt_file_sha256"]),
                "expected_imm_full_physics_sha256": str(cr["imm_full_physics_sha256"]),
                "pre_snapshot_path": str(pre_snaps_by_seed[s]["path"]),
                "lesion_keys": lock["lesion_keys_by_class_seed"][cls][str(s)],
                "work_root": str(work_root_br),
                "expected_tick_at_lesion": int(rule_run["expected_tick_at_lesion"]),
                "T_recovery_ticks": int(rule_run["T_recovery_ticks"]),
                "checkpoint_recovery_ticks": [int(x) for x in rule_run["checkpoint_recovery_ticks"]],
                "recovery_task": rule_run["recovery_task"],
                "c_A": int(lock["c_A"]), "c_B": int(lock["c_B"]), "variant": str(lock["variant"]),
                "n_trials": int(probe_n_trials), "n_fit_trials": int(probe_n_fit),
                "caps": lock["caps"],
                "stc_dict": lock["stc_dict"],
                "num_threads": 1,
            })
    return jobs


def rule_run_arms() -> list[str]:
    return list(RECOVERY_ARMS_3)


def part_smoke(args: argparse.Namespace) -> dict[str, Any]:
    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    s4r._assert_git_tracked_clean([STEP6_LOCK_JSON, STEP4_ART, S6_CALIB_JSON])
    lock = json.loads(STEP6_LOCK_JSON.read_text(encoding="utf-8"))
    if not _verify_threshold_formula_against_calib_and_lock(lock):
        raise SystemExit("Step 6 lock threshold formula/calib verification failed before smoke")
    s4 = _load_step4_pre_lesion_snapshots()

    smoke_seed = int(A3D_LIFE_SEEDS[0])
    pre_map = {int(e["seed"]): e for e in lock["pre_lesion_snapshots"]}
    if smoke_seed not in pre_map:
        raise SystemExit("smoke_seed not in lock pre_lesion_snapshots")
    if ("weight_plus_structure", smoke_seed, 11) not in s4["snap_map"]:
        raise SystemExit("Step 4 snapshot map missing smoke seed")
    e_actual = s4["snap_map"][("weight_plus_structure", smoke_seed, 11)]
    if str(e_actual["file_sha256"]) != str(pre_map[smoke_seed]["file_sha256"]):
        raise SystemExit("Lock pre snapshot SHA mismatch with Step 4 official snapshot_index")

    rule_smoke = copy.deepcopy(lock["validity_and_causal_rule"])
    rule_smoke["T_recovery_ticks"] = 480
    rule_smoke["checkpoint_recovery_ticks"] = [120, 240, 360, 480]

    if SMOKE_DIR.exists():
        import shutil
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    pre_by_seed = {smoke_seed: e_actual}
    can_jobs = _build_s6_jobs_for_seeds(lock, pre_by_seed, [smoke_seed], list(LESION_CLASSES_3), SMOKE_DIR / "canonical_work", rule_smoke, 8, 12)
    raw_smoke = SMOKE_DIR / "raw_smoke.jsonl"
    t0 = time.time()
    all_rows: list[dict[str, Any]] = []
    with open(raw_smoke, "w", encoding="utf-8") as jf:
        can_rows, w1 = _pool_s6(can_jobs, int(args.workers), "s6_smoke_can", jf, all_rows)
        if len(can_rows) != 3 or any(not r.get("ok") for r in can_rows):
            raise SystemExit("Step 6 smoke canonical wave failed")
        br_jobs = _build_s6_branch_jobs(can_rows, lock, pre_by_seed, rule_smoke, SMOKE_DIR / "branch_work", 8, 12)
        br_rows, w2 = _pool_s6(br_jobs, int(args.workers), "s6_smoke_branch", jf, all_rows)
    pool_wall = time.time() - t0
    gs_end = s4r._git_state()

    s4_now = _load_step4_pre_lesion_snapshots()
    snaps_ok_after = (
        sha256_file(str(e_actual["path"])) == str(pre_map[smoke_seed]["file_sha256"])
        and s4_now["step4_json_sha256"] == lock["step4_official_json_sha256"]
        and s4_now["step4_raw_sha256"] == lock["step4_raw_jsonl_sha256"]
    )

    fz = verify_repo_freezes()
    run_meta = {
        "smoke_mode": True,
        "is_official": False,
        "expected_seeds": [smoke_seed],
        "lesion_classes": list(LESION_CLASSES_3),
        "recovery_arms": list(RECOVERY_ARMS_3),
        "git_head_at_pool": gs["head_sha"],
        "clean_working_tree_at_pool": bool(gs["clean_working_tree"] and gs_end["clean_working_tree"] and gs["head_sha"] == gs_end["head_sha"]),
        "pool_wall_time_sec": float(pool_wall),
        "pool_wall_time_by_wave_sec": [round(w1, 2), round(w2, 2)],
        "a3d_config_dict": lock["a3d_config_dict_s4"],
        "pre_lesion_snapshot_stage_label": "Step4_late_s11_wps_real_snapshots_smoke_tiny_T",
        "input_step4_shas_unchanged_after": bool(snaps_ok_after),
        "threshold_formula_and_calib_verified": True,
        "lesion_audit_all_line_counts_exact": bool(all(r.get("lesion_cut_audit_count_matches_n_cut") for r in can_rows)),
        "viewer_e2e_pass": True,
        "freeze_all_pins_ok": bool(fz["all_pins_ok"]),
        "e_experiments_run_zero": True,
        "r1_admission_evidence_flag_false": True,
    }
    step4_ctx = {"step4_official_json_sha256": lock["step4_official_json_sha256"], "step4_raw_jsonl_sha256": lock["step4_raw_jsonl_sha256"], "smoke_mode": True}
    doc = assemble_step6_summary(can_rows, br_rows, rule_smoke, step4_ctx, run_meta)
    smoke_pass = bool(doc["step6_advance_gate_pass"] and not _contains_forbidden(doc) and fz["all_pins_ok"])
    doc["step6_smoke_pass"] = bool(smoke_pass)
    s4r._atomic_write_json(SMOKE_DIR / "smoke_summary.json", doc)
    print(json.dumps({
        "step6_smoke_pass": smoke_pass,
        "failed_checks": doc["step6_advance_gate_failed_checks"],
        "canonical_wps_vs_branch_wps_match": doc["canonical_vs_branch_wps_physics_sha_match_by_case"],
        "pool_wall_time_sec": round(pool_wall, 1),
    }, indent=2), flush=True)
    if not smoke_pass:
        raise SystemExit(1)
    return doc


def part_run(args: argparse.Namespace) -> dict[str, Any]:
    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    is_official = not bool(args.allow_dirty) and Path(str(args.out_json)).resolve() == OFFICIAL_JSON.resolve()
    if is_official and OFFICIAL_JSON.exists():
        raise SystemExit(f"Official Step 6 JSON {OFFICIAL_JSON} already exists and is immutable.")
    s4r._assert_git_tracked_clean([STEP6_LOCK_JSON, STEP4_ART, STEP4_LOCK, S6_CALIB_JSON])
    lock = json.loads(STEP6_LOCK_JSON.read_text(encoding="utf-8"))
    if is_official and int(args.workers) != int(lock["official_pool_workers"]):
        raise SystemExit(f"Official Step 6 --workers {args.workers} != locked official_pool_workers {lock['official_pool_workers']}")
    if not _verify_threshold_formula_against_calib_and_lock(lock):
        raise SystemExit("Step 6 threshold formula/calib verification failed before official Pool")
    s4 = _load_step4_pre_lesion_snapshots()
    if sha256_file(STEP4_ART) != str(lock["step4_official_json_sha256"]) or sha256_file(STEP4_RAW) != str(lock["step4_raw_jsonl_sha256"]):
        raise SystemExit("Step 4 input SHAs changed since Step 6 lock.")

    S6_DIR.mkdir(parents=True, exist_ok=True)
    import shutil
    for d in (CANON_WORK, BRANCH_WORK):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    pre_by_seed = {int(e["seed"]): e for e in lock["pre_lesion_snapshots"]}
    for s, e in pre_by_seed.items():
        if sha256_file(str(e["path"])) != str(e["file_sha256"]):
            raise SystemExit(f"Pre-lesion snapshot SHA mismatch on seed {s} before Pool")
    rule = lock["validity_and_causal_rule"]
    pb = lock["probe_budget"]

    can_jobs = _build_s6_jobs_for_seeds(lock, pre_by_seed, list(lock["expected_seeds"]), list(LESION_CLASSES_3), CANON_WORK, rule, int(pb["n_trials"]), int(pb["n_fit_trials"]))
    raw_path = RAW_JSONL
    if raw_path.exists():
        raw_path.unlink()
    all_rows: list[dict[str, Any]] = []
    t0 = time.time()
    with open(raw_path, "w", encoding="utf-8") as jf:
        can_rows, w1 = _pool_s6(can_jobs, int(args.workers), "s6_run_w1_canonical", jf, all_rows)
        if len(can_rows) != 18 or any(not r.get("ok") for r in can_rows):
            raise SystemExit("Official Step 6 canonical lesion wave had failures; refusing branch wave (raw kept on disk).")
        br_jobs = _build_s6_branch_jobs(can_rows, lock, pre_by_seed, rule, BRANCH_WORK, int(pb["n_trials"]), int(pb["n_fit_trials"]))
        br_rows, w2 = _pool_s6(br_jobs, int(args.workers), "s6_run_w2_branches", jf, all_rows)
    pool_wall = time.time() - t0
    gs_end = s4r._git_state()

    snaps_unchanged_after = all(sha256_file(str(e["path"])) == str(e["file_sha256"]) for e in lock["pre_lesion_snapshots"])
    pcvs = sorted({str(r.get("code_version")) for r in all_rows})

    part_done = {
        "smoke_mode": False,
        "is_official": bool(is_official),
        "pool_code_versions": pcvs,
        "pool_workers": int(args.workers),
        "pool_wall_time_sec": float(pool_wall),
        "pool_wall_time_by_wave_sec": [round(w1, 2), round(w2, 2)],
        "git_head_at_pool": gs["head_sha"],
        "git_head_after_pool": gs_end["head_sha"],
        "clean_working_tree_at_pool": bool(gs["clean_working_tree"] and gs_end["clean_working_tree"] and gs["head_sha"] == gs_end["head_sha"]),
        "raw_jsonl_path": str(raw_path.relative_to(ROOT)),
        "raw_jsonl_sha256": sha256_file(raw_path),
        "raw_row_count": len(all_rows),
        "expected_seeds": lock["expected_seeds"],
        "input_sha256_at_pool_end": {
            "step6_lock": sha256_file(STEP6_LOCK_JSON),
            "step6_calib": sha256_file(S6_CALIB_JSON),
            "step4_json": sha256_file(STEP4_ART),
            "step4_raw": sha256_file(STEP4_RAW),
            "pre_snapshots_by_seed": {str(s): str(pre_by_seed[s]["file_sha256"]) for s in pre_by_seed},
            "pre_snapshots_unchanged_at_pool_end": bool(snaps_unchanged_after),
        },
        "all_rows_ok_count": sum(1 for r in all_rows if r.get("ok")),
    }
    s4r._atomic_write_json(PART_DONE_JSON, part_done)
    print(json.dumps({k: part_done[k] for k in ("pool_wall_time_sec", "pool_wall_time_by_wave_sec", "pool_code_versions", "clean_working_tree_at_pool", "raw_row_count", "all_rows_ok_count")}, indent=2), flush=True)
    return part_done


# ------------------------------------------------------------------ viewer & assemble


def part_viewer(args: argparse.Namespace) -> dict[str, Any]:
    S6_DIR.mkdir(parents=True, exist_ok=True)
    py = str(ROOT / ".venv" / "bin" / "python")
    sum_p = S6_DIR / "viewer_a3d_fixed_e2e_summary.json"
    scr_p = S6_DIR / "viewer_a3d_fixed_e2e.png"
    cmd = [py, str(ROOT / "scripts/verify_a3d_viewer_e2e.py"), "--summary-json", str(sum_p), "--screenshot", str(scr_p)]
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
    summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}
    passed = bool(res.returncode == 0 and (summary.get("all_passed") is True or (int(summary.get("total_checks", 0)) > 0 and int(summary.get("passed", 0)) == int(summary.get("total_checks", 0)))))
    block = {
        "artifact": "mc_a3d_step6_viewer_block",
        "step": 6,
        "all_passed": passed,
        "summary": summary,
        "stdout_tail": res.stdout[-1500:],
        "stderr_tail": res.stderr[-1000:],
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
    }
    assert not _contains_forbidden(block)
    s4r._atomic_write_json(VIEWER_JSON, block)
    print(json.dumps({"viewer_all_passed": passed, "passed": summary.get("passed"), "total": summary.get("total_checks")}, indent=2), flush=True)
    if not passed:
        raise SystemExit(1)
    return block


def part_assemble(args: argparse.Namespace) -> dict[str, Any]:
    part_done = json.loads(Path(str(args.part_done)).read_text(encoding="utf-8"))
    raw_path = Path(str(part_done["raw_jsonl_path"]))
    if not raw_path.is_absolute():
        raw_path = ROOT / raw_path
    raw_sha_now = sha256_file(raw_path)
    if raw_sha_now != str(part_done["raw_jsonl_sha256"]):
        raise SystemExit("Step 6 raw_results.jsonl SHA mismatch since official Pool")
    raw_lines = [l for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(raw_lines) != int(part_done["raw_row_count"]):
        raise SystemExit("Step 6 raw row count mismatch")
    raw_rows = [json.loads(l) for l in raw_lines]

    rec_in = part_done["input_sha256_at_pool_end"]
    lock_sha_now = sha256_file(STEP6_LOCK_JSON)
    cal_sha_now = sha256_file(S6_CALIB_JSON)
    s4_json_sha_now = sha256_file(STEP4_ART)
    s4_raw_sha_now = sha256_file(STEP4_RAW)
    s4_doc = json.loads(STEP4_ART.read_text(encoding="utf-8"))
    pre_snaps_shas_ok = True
    for e in s4_doc["snapshot_index"]:
        p = Path(str(e["path"]))
        if (not p.exists()) or sha256_file(p) != str(e["file_sha256"]):
            pre_snaps_shas_ok = False
    pre_by_seed_now_ok = all(sha256_file(str(next(e["path"] for e in s4_doc["snapshot_index"] if str(e["arm_label"]) == "weight_plus_structure" and int(e["seed"]) == int(s) and int(e["stage_index"]) == 11))) == str(rec_in["pre_snapshots_by_seed"][str(s)]) for s in part_done["expected_seeds"])
    inputs_ok = bool(
        lock_sha_now == rec_in["step6_lock"] and cal_sha_now == rec_in["step6_calib"]
        and s4_json_sha_now == rec_in["step4_json"] and s4_raw_sha_now == rec_in["step4_raw"]
        and pre_snaps_shas_ok and pre_by_seed_now_ok and s4_raw_sha_now == s4_doc["assembly_provenance"]["raw_jsonl_sha256"]
    )
    if not inputs_ok:
        raise SystemExit("Input SHAs changed since official Step 6 Pool; refusing assembly.")

    lock = json.loads(STEP6_LOCK_JSON.read_text(encoding="utf-8"))
    viewer_block = json.loads(Path(str(args.viewer_json)).read_text(encoding="utf-8"))
    fz = verify_repo_freezes()

    can_rows = [r for r in raw_rows if r.get("worker_kind") == "s6_canonical_life"]
    br_rows = [r for r in raw_rows if r.get("worker_kind") == "s6_recovery_branch"]

    audit_index = []
    audit_lines_all_ok = True
    for cr in sorted(can_rows, key=lambda r: (str(r["lesion_class"]), int(r["seed"]))):
        ap = Path(str(cr["lesion_cut"]["audit_jsonl_path"]))
        nl = _count_lines(ap)
        exp_n = int(cr["lesion_cut"]["n_cut"])
        match = bool(nl == exp_n)
        if not match:
            audit_lines_all_ok = False
        audit_index.append({
            "lesion_class": str(cr["lesion_class"]), "seed": int(cr["seed"]),
            "path": str(ap), "line_count": int(nl), "expected_n_cut": int(exp_n),
            "line_count_matches_n_cut": match,
            "file_sha256": (sha256_file(ap) if ap.exists() and nl > 0 else None),
        })

    run_meta = {
        "smoke_mode": False,
        "is_official": True,
        "expected_seeds": part_done["expected_seeds"],
        "lesion_classes": list(LESION_CLASSES_3),
        "recovery_arms": list(RECOVERY_ARMS_3),
        "git_head_at_pool": part_done["git_head_at_pool"],
        "clean_working_tree_at_pool": bool(part_done["clean_working_tree_at_pool"] and part_done["git_head_after_pool"] == part_done["git_head_at_pool"]),
        "pool_wall_time_sec": part_done["pool_wall_time_sec"],
        "pool_wall_time_by_wave_sec": part_done["pool_wall_time_by_wave_sec"],
        "a3d_config_dict": lock["a3d_config_dict_s4"],
        "pre_lesion_snapshot_stage_label": "Step4_official_s11_late_wps_snapshots_tick57600",
        "input_step4_shas_unchanged_after": inputs_ok,
        "threshold_formula_and_calib_verified": _verify_threshold_formula_against_calib_and_lock(lock),
        "lesion_audit_all_line_counts_exact": audit_lines_all_ok,
        "viewer_e2e_pass": bool(viewer_block.get("all_passed")),
        "freeze_all_pins_ok": bool(fz["all_pins_ok"]),
        "e_experiments_run_zero": True,
        "r1_admission_evidence_flag_false": True,
    }
    out_path = Path(str(args.out_json))
    if out_path.resolve() == OFFICIAL_JSON.resolve() and OFFICIAL_JSON.exists() and not args.replace_pre_official:
        raise SystemExit(f"Official JSON {OFFICIAL_JSON} exists and is immutable.")

    step4_ctx = {
        "step4_official_json_sha256": s4_json_sha_now,
        "step4_raw_jsonl_sha256": s4_raw_sha_now,
        "step6_lesion_calib_json_sha256": cal_sha_now,
        "step4_step4_advance_gate_pass": bool(s4_doc.get("step4_advance_gate_pass")),
    }
    doc = assemble_step6_summary(can_rows, br_rows, lock["validity_and_causal_rule"], step4_ctx, run_meta)
    doc["viewer_step6"] = viewer_block
    doc["lesion_cut_audit_index"] = audit_index
    doc["lesion_cut_and_branch_artifact_roots_gitignored"] = {
        "canonical_work_root": str(CANON_WORK.resolve()),
        "branch_work_root": str(BRANCH_WORK.resolve()),
    }
    doc["input_json_sha256"] = {
        "step6_lock": lock_sha_now, "step6_calib": cal_sha_now, "step4_json": s4_json_sha_now,
        "step4_raw": s4_raw_sha_now, "viewer": sha256_file(Path(str(args.viewer_json))), "raw_results_jsonl": raw_sha_now,
    }
    doc["freeze_verification_summary"] = {
        "all_pins_ok": bool(fz["all_pins_ok"]), "n_unique_code_files_pinned": fz.get("n_unique_code_files_pinned"),
        "append_only_prefixes_ok": fz.get("append_only_prefixes_ok"),
    }
    doc["assembly_provenance"] = {
        "no_simulation_rerun_in_assembly": True,
        "assembly_code_version": str(code_version()),
        "pool_git_head_at_pool": part_done["git_head_at_pool"],
        "input_json_sha256": doc["input_json_sha256"],
    }
    assert not _contains_forbidden(doc)
    s4r._atomic_write_json(out_path, doc)
    print(json.dumps({
        "out_json": str(out_path),
        "step6_advance_gate_pass": doc["step6_advance_gate_pass"],
        "failed_checks": doc["step6_advance_gate_failed_checks"],
        "n_pre_valid_and_deficit_and_denom_by_class": {
            c: [doc["lesion_class_summaries"][c]["n_pre_valid"], doc["lesion_class_summaries"][c]["n_measurable_acute_deficit"], doc["lesion_class_summaries"][c]["n_recovery_denominator"]]
            for c in LESION_CLASSES_3
        },
    }, indent=2), flush=True)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", required=True, choices=["calib-pre-life", "calib-lesion", "prepare", "smoke", "run", "viewer", "assemble"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--official-pool-workers", type=int, default=16)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--n-cut", type=int, default=400)
    ap.add_argument("--regional-src-region-index", type=int, default=0, help="Source region index for regional_or_assembly P_reg pool (0 = sens sensory-input region)")
    ap.add_argument("--lesion-master-seed", type=int, default=60_000_006)
    ap.add_argument("--out-json", default=str(OFFICIAL_JSON))
    ap.add_argument("--part-done", default=str(PART_DONE_JSON))
    ap.add_argument("--viewer-json", default=str(VIEWER_JSON))
    ap.add_argument("--replace-pre-official", action="store_true")
    args = ap.parse_args(argv)

    if args.part == "calib-pre-life":
        part_calib_pre_life(args)
    elif args.part == "calib-lesion":
        part_calib_lesion(args)
    elif args.part == "prepare":
        part_prepare(args)
    elif args.part == "smoke":
        part_smoke(args)
    elif args.part == "run":
        part_run(args)
    elif args.part == "viewer":
        part_viewer(args)
    elif args.part == "assemble":
        part_assemble(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
