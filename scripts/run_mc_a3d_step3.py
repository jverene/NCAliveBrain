#!/usr/bin/env python3
"""A3D Step 3 runner: bounded local structural rewiring with no_learning and weight_only controls.

Parts (run in order; code committed and pushed BEFORE smoke Pool and official Pool):
  --part smoke     Spawn Pool(2) mechanics smoke on scaled N=400 scaffold + full assemble path (gitignored out).
  --part run       Official Pool(4) on 6 A3D_LIFE_SEEDS: 18 main (40,080 ticks) + 2 long extensions (100,000 ticks).
                   Writes gitignored results/mc_a3d/step3/raw_results.jsonl and part_run_done.json only.
  --part viewer    Real serve-a3d 4k + headless Chrome CDP live-rewiring verification (no Pool).
                   Writes gitignored results/mc_a3d/step3/viewer_live_rewiring.json.
  --part assemble  Reads unchanged persisted raw JSONL (SHA verified vs part_run_done) + viewer JSON,
                   zero simulation rerun, writes immutable docs/data/mc_a3d_step3_rewiring.json once.

Usage:
  taskpolicy -a caffeinate -dimsu .venv/bin/python -u scripts/run_mc_a3d_step3.py --part smoke
  taskpolicy -a caffeinate -dimsu .venv/bin/python -u scripts/run_mc_a3d_step3.py --part run
  taskpolicy -a caffeinate -dimsu .venv/bin/python -u scripts/run_mc_a3d_step3.py --part viewer
  .venv/bin/python -u scripts/run_mc_a3d_step3.py --part assemble
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config, scale_a3d_scaffold_size
from ncalive_brain.microcircuit.a3d_hashes import (
    canonical_json_sha256,
    topology_arrays_sha256,
    verify_repo_freezes,
)
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_step3_analysis import (
    STEP2_SCAFFOLD_TOPOLOGY_SHA256,
    STEP3_CONFIG_SHA256,
    STEP3_EXT_TICKS,
    STEP3_EXT_WINDOW_TICKS,
    STEP3_INTERVAL_TICKS,
    STEP3_LIFE_SEEDS,
    STEP3_MAIN_TICKS,
    STEP3_MAIN_WINDOW_TICKS,
    STEP3_START_TICK,
    assemble_step3_summary,
    row_mechanical_checks,
)
from ncalive_brain.microcircuit.a3d_step3_workers import worker_step3_dispatch
from ncalive_brain.microcircuit.a3d_structural import BIRTH_CAUSES, PRUNE_CAUSES
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.state import Topology
from ncalive_brain.microcircuit.provenance import _contains_forbidden

OFFICIAL_JSON = ROOT / "docs/data/mc_a3d_step3_rewiring.json"
STEP3_DIR = ROOT / "results/mc_a3d/step3"
SMOKE_DIR = STEP3_DIR / "smoke"
TOPO_CACHE_PATH = ROOT / "results/mc_a3d/step2/topology_scaffold_1000010_4000.pt"
STEP2_SCAFFOLD_JSON = ROOT / "docs/data/mc_a3d_step2_scaffold.json"
STEP3_YAML = ROOT / "configs/microcircuit/a3d_structural_4k.yaml"


def _clean_json(obj: Any) -> Any:
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError(f"non-finite float in summary JSON: {v}")
        return v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            raise ValueError(f"non-finite float in summary JSON: {obj}")
        return obj
    return obj


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean_json(obj), f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _git_state() -> dict[str, Any]:
    def _go(a: list[str]) -> str:
        return subprocess.check_output(["git", *a], cwd=str(ROOT), text=True).strip()

    porcelain = _go(["status", "--porcelain"])
    head = _go(["rev-parse", "HEAD"])
    origin_main = _go(["rev-parse", "origin/main"])
    return {
        "head_sha": head,
        "origin_main_sha": origin_main,
        "head_equals_origin_main": head == origin_main,
        "clean_working_tree": (porcelain == ""),
        "porcelain_lines": len(porcelain.splitlines()) if porcelain else 0,
    }


def _enforce_clean_and_pushed(allow_dirty: bool, require_origin_sync: bool = True) -> dict[str, Any]:
    gs = _git_state()
    if not allow_dirty and not gs["clean_working_tree"]:
        raise SystemExit(f"Working tree dirty ({gs['porcelain_lines']} lines); commit and push before Step 3 runs. Use --allow-dirty only for non-official scratch runs.")
    if not allow_dirty and require_origin_sync and not gs["head_equals_origin_main"]:
        raise SystemExit(f"HEAD {gs['head_sha']} != origin/main {gs['origin_main_sha']}; push before Step 3 runs.")
    return gs


def _load_canonical_topo(a3d_cfg: A3DConfig) -> Topology:
    topo_doc = json.loads(STEP2_SCAFFOLD_JSON.read_text(encoding="utf-8"))
    exp_topo_sha = str(topo_doc["topology_sha256"])
    if exp_topo_sha != STEP2_SCAFFOLD_TOPOLOGY_SHA256:
        raise SystemExit(f"committed scaffold topology SHA {exp_topo_sha} != locked {STEP2_SCAFFOLD_TOPOLOGY_SHA256}")
    if TOPO_CACHE_PATH.exists():
        sd = torch.load(str(TOPO_CACHE_PATH), map_location="cpu", weights_only=False)
        topo = Topology.from_state_dict(sd, torch.device("cpu"), torch.float32)
        got = topology_arrays_sha256(topo)
        if got != exp_topo_sha:
            raise SystemExit(f"cached topology SHA mismatch: got {got}, expected {exp_topo_sha}")
        return topo
    topo, meta = build_scaffold_3d(a3d_cfg, build_mc_config(a3d_cfg, int(a3d_cfg.scaffold.scaffold_seed)))
    got = topology_arrays_sha256(topo)
    if got != exp_topo_sha:
        raise SystemExit(f"rebuilt topology SHA mismatch: got {got}, expected {exp_topo_sha}")
    TOPO_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(topo.state_dict(), str(TOPO_CACHE_PATH))
    _ = meta
    return topo


def _ensure_init_org_sd_path(a3d_cfg: A3DConfig, seed: int, topo: Topology, tag: str, dir_path: Path) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    p = dir_path / f"init_{tag}_s{int(seed)}.pt"
    exp_cfg_sha = a3d_cfg.config_sha256()
    if p.exists():
        sd = load_checkpoint_file(str(p), map_location="cpu")
        if sd.get("a3d_config_sha256") == exp_cfg_sha and int(sd["organism_seed"]) == int(seed) and int(sd["engine_sd"]["state"]["tick"]) == 0:
            return p
    org = A3DOrganism(
        a3d_cfg=a3d_cfg, seed=int(seed), topology=topo, condition="weight_only", enable_logging=False, major_weight_logging=True
    )
    sd = org.state_dict()
    org.close_logs()
    save_checkpoint_file(sd, str(p))
    return p


def part_smoke(args: argparse.Namespace) -> dict[str, Any]:
    gs = _enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    cfg3 = A3DConfig.from_yaml(str(STEP3_YAML))
    if cfg3.config_sha256() != STEP3_CONFIG_SHA256:
        raise SystemExit(f"Step 3 YAML config sha {cfg3.config_sha256()} != locked {STEP3_CONFIG_SHA256}")

    smoke_N = int(args.smoke_n)
    cs = scale_a3d_scaffold_size(cfg3, smoke_N)
    cs = cs.with_structural_updates(
        {
            "interval_ticks": 500,
            "start_tick": 500,
            "grace_ticks": 500,
            "max_birth_per_event": 40,
            "max_prune_natural_per_event": 40,
            "max_candidates_per_update": 2000,
            "candidate_pool_size": 32,
            "inactivity_source_silence_ticks": 1500,
        }
    )
    cs.validate()
    topo, meta = build_scaffold_3d(cs, build_mc_config(cs, int(cs.scaffold.scaffold_seed)))
    E0 = int(topo.E)
    wl0 = float(meta["total_wiring_length_um"])
    caps = {
        "max_synapses_cap": int(1.25 * E0),
        "max_in_degree_cap": int(cs.scaffold.max_in_degree),
        "max_out_degree_cap": int(cs.scaffold.max_out_degree),
        "max_wiring_length_um_cap": float(1.3 * wl0),
    }

    smoke_seeds = [int(s) for s in A3D_LIFE_SEEDS[:2]]
    if SMOKE_DIR.exists():
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    init_paths = {s: str(_ensure_init_org_sd_path(cs, s, topo, f"smokeN{smoke_N}", SMOKE_DIR / "init")) for s in smoke_seeds}
    t_main = 4_500
    for cond in ("weight_plus_structure", "weight_only", "no_learning"):
        for s in smoke_seeds:
            jobs.append(
                {
                    "a3d_cfg_dict": cs.to_dict(),
                    "init_org_sd_path": init_paths[s],
                    "condition": cond,
                    "role": "main",
                    "seed": s,
                    "smoke_mode": True,
                    "T_life_ticks": t_main,
                    "window_ticks": 1_000,
                    "caps": caps,
                    "log_dir": str(SMOKE_DIR / "logs" / f"main_{cond}_s{s}"),
                    "resume_work_dir": str(SMOKE_DIR / "resume" / f"main_{cond}_s{s}"),
                    "num_threads": 1,
                }
            )
    for cond in ("weight_plus_structure", "weight_only"):
        jobs.append(
            {
                "a3d_cfg_dict": cs.to_dict(),
                "init_org_sd_path": init_paths[smoke_seeds[0]],
                "condition": cond,
                "role": "extension",
                "seed": smoke_seeds[0],
                "smoke_mode": True,
                "T_life_ticks": t_main,
                "window_ticks": 1_500,
                "caps": caps,
                "log_dir": str(SMOKE_DIR / "logs" / f"ext_{cond}_s{smoke_seeds[0]}"),
                "resume_work_dir": str(SMOKE_DIR / "resume" / f"ext_{cond}_s{smoke_seeds[0]}"),
                "num_threads": 1,
            }
        )
    # Heavy wps first for Pool(2) throughput.
    jobs.sort(key=lambda j: (0 if j["condition"] == "weight_plus_structure" else (1 if j["condition"] == "weight_only" else 2), j["role"]))

    raw_path = SMOKE_DIR / "raw_smoke.jsonl"
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    ctx = make_spawn_context()
    with open(raw_path, "w", encoding="utf-8") as jf:
        with ctx.Pool(int(args.smoke_workers)) as pool:
            for r in pool.imap_unordered(worker_step3_dispatch, jobs, chunksize=1):
                rj = _clean_json(r)
                rows.append(rj)
                line = json.dumps(rj, allow_nan=False) + "\n"
                jf.write(line)
                jf.flush()
                os.fsync(jf.fileno())
                fails = [] if r.get("error") else [k for k, v in row_mechanical_checks(r).items() if not v]
                print(
                    f"[smoke] done {len(rows)}/{len(jobs)} role={r.get('role')} cond={r.get('condition')} seed={r.get('seed')} "
                    f"err={bool(r.get('error'))} mech_fails={len(fails)} {fails[:5]} wall={time.time()-t0:.1f}s",
                    flush=True,
                )
    pool_wall = time.time() - t0

    main_rows = [r for r in rows if r.get("role") == "main"]
    ext_rows = [r for r in rows if r.get("role") == "extension"]
    row_mech_all_ok = bool(rows) and all(not r.get("error") and all(row_mechanical_checks(r).values()) for r in rows)
    row_mech_fail_map = {
        f"{r.get('role')}_{r.get('condition')}_{r.get('seed')}": [k for k, v in row_mechanical_checks(r).items() if not v]
        for r in rows
        if r.get("error") or not all(row_mechanical_checks(r).values())
    }

    pcvs = sorted({str(r.get("code_version")) for r in rows})
    raw_sha = _sha256_file(raw_path)
    part_done = {
        "smoke_mode": True,
        "is_official": False,
        "pool_code_versions": pcvs,
        "pool_wall_time_sec": pool_wall,
        "git_head_at_pool": gs["head_sha"],
        "clean_working_tree_at_pool": bool(gs["clean_working_tree"] and _git_state()["clean_working_tree"]),
        "raw_jsonl_sha256": raw_sha,
        "raw_jsonl_path": str(raw_path.relative_to(ROOT)),
        "raw_row_count": len(rows),
        "expected_cfg_sha": cs.config_sha256(),
        "expected_topology_sha_initial": topology_arrays_sha256(topo),
        "expected_seeds": smoke_seeds,
        "main_T_ticks": t_main,
        "smoke_N": smoke_N,
        "smoke_caps": caps,
        "smoke_structural_cfg": cs.structural.__dict__,
        "smoke_topology_sha256": topology_arrays_sha256(topo),
    }
    _atomic_write_json(SMOKE_DIR / "part_run_done_smoke.json", part_done)

    viewer_stub = {
        "all_passed": True,
        "is_official": False,
        "synthetic_viewer_stub_for_smoke_assembly_only": True,
        "note": "Synthetic placeholder used ONLY to exercise pure assemble/gate path in pre-Pool smoke. Official summary uses real browser+HTTP viewer JSON from --part viewer.",
        "checks": [{"name": "smoke_synthetic_viewer_placeholder_not_browser_test", "passed": True, "detail": "smoke only"}],
    }
    run_meta = dict(part_done)
    run_meta["smoke_mode"] = True
    run_meta["viewer_json_source"] = "synthetic_smoke_assembly_stub"
    run_meta["step3_yaml_path"] = str(STEP3_YAML.relative_to(ROOT))

    fz = verify_repo_freezes()
    summary = assemble_step3_summary(rows, viewer_stub, run_meta, bool(fz["all_pins_ok"]), str(code_version()))
    summary["smoke_row_mechanical_all_pass"] = bool(row_mech_all_ok)
    summary["smoke_row_mechanical_failures"] = row_mech_fail_map
    summary["smoke_part_run_done"] = part_done
    smoke_pass = bool(
        row_mech_all_ok
        and summary["step3_advance_gate_pass"]
        and summary["manifests_all_valid"]
        and summary["forbidden_phrases_absent"]
        and _contains_forbidden(summary) is None
        and fz["all_pins_ok"]
    )
    summary["step3_smoke_pass"] = bool(smoke_pass)
    _atomic_write_json(SMOKE_DIR / "smoke_summary.json", summary)
    print(
        json.dumps(
            {
                "step3_smoke_pass": smoke_pass,
                "row_mechanical_all_ok": row_mech_all_ok,
                "row_mech_fail_map": row_mech_fail_map,
                "gate_failed_checks": summary["step3_advance_gate_failed_checks"],
                "pool_wall_time_sec": round(pool_wall, 2),
                "smoke_summary_path": str(SMOKE_DIR / "smoke_summary.json"),
            },
            indent=2,
        ),
        flush=True,
    )
    if not smoke_pass:
        raise SystemExit(1)
    return summary


def part_run(args: argparse.Namespace) -> dict[str, Any]:
    allow_dirty = bool(args.allow_dirty)
    gs = _enforce_clean_and_pushed(allow_dirty, require_origin_sync=not allow_dirty)
    cfg3 = A3DConfig.from_yaml(str(STEP3_YAML))
    if cfg3.config_sha256() != STEP3_CONFIG_SHA256:
        raise SystemExit(f"Step 3 YAML config sha {cfg3.config_sha256()} != locked {STEP3_CONFIG_SHA256}")
    is_official = not allow_dirty and str(args.out_json) == str(OFFICIAL_JSON)
    if is_official and OFFICIAL_JSON.exists():
        raise SystemExit(f"Official summary {OFFICIAL_JSON} already exists and is immutable; refusing overwrite.")
    if not is_official:
        out_p = Path(str(args.out_json))
        if not str(out_p.resolve()).startswith(str((ROOT / "results").resolve())):
            raise SystemExit("Non-official --out-json must be inside gitignored results/ directory")

    topo = _load_canonical_topo(cfg3)
    topo_sha = topology_arrays_sha256(topo)
    seeds = [int(s) for s in STEP3_LIFE_SEEDS]

    init_dir = STEP3_DIR / "init_snapshots"
    init_paths = {s: str(_ensure_init_org_sd_path(cfg3, s, topo, "official4k", init_dir)) for s in seeds}
    print(f"[run] prepared/verified {len(init_paths)} initial snapshots on canonical topology {topo_sha[:12]}...", flush=True)

    jobs: list[dict[str, Any]] = []
    seed0 = int(seeds[0])
    # Heavy extensions first so Pool starts them immediately.
    for cond in ("weight_plus_structure", "weight_only"):
        jobs.append(
            {
                "a3d_cfg_dict": cfg3.to_dict(),
                "init_org_sd_path": init_paths[seed0],
                "condition": cond,
                "role": "extension",
                "seed": seed0,
                "smoke_mode": False,
                "T_life_ticks": STEP3_EXT_TICKS,
                "window_ticks": STEP3_EXT_WINDOW_TICKS,
                "caps": None,
                "log_dir": str(STEP3_DIR / "logs" / f"ext_{cond}_s{seed0}"),
                "resume_work_dir": str(STEP3_DIR / "resume" / f"ext_{cond}_s{seed0}"),
                "num_threads": 1,
            }
        )
    for cond in ("weight_plus_structure", "weight_only", "no_learning"):
        for s in seeds:
            jobs.append(
                {
                    "a3d_cfg_dict": cfg3.to_dict(),
                    "init_org_sd_path": init_paths[s],
                    "condition": cond,
                    "role": "main",
                    "seed": int(s),
                    "smoke_mode": False,
                    "T_life_ticks": STEP3_MAIN_TICKS,
                    "window_ticks": STEP3_MAIN_WINDOW_TICKS,
                    "caps": None,
                    "log_dir": str(STEP3_DIR / "logs" / f"main_{cond}_s{int(s)}"),
                    "resume_work_dir": str(STEP3_DIR / "resume" / f"main_{cond}_s{int(s)}"),
                    "num_threads": 1,
                }
            )

    raw_path = STEP3_DIR / "raw_results.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    ctx = make_spawn_context()
    with open(raw_path, "w", encoding="utf-8") as jf:
        with ctx.Pool(int(args.workers)) as pool:
            for r in pool.imap_unordered(worker_step3_dispatch, jobs, chunksize=1):
                rj = _clean_json(r)
                rows.append(rj)
                jf.write(json.dumps(rj, allow_nan=False) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
                fails = [] if r.get("error") else [k for k, v in row_mechanical_checks(r).items() if not v]
                print(
                    f"[run] done {len(rows)}/{len(jobs)} role={r.get('role')} cond={r.get('condition')} seed={r.get('seed')} "
                    f"err={bool(r.get('error'))} mech_fails={len(fails)} {fails[:4]} "
                    f"created={r.get('structure', {}).get('synapses_created_total')} pruned={r.get('structure', {}).get('synapses_pruned_total')} "
                    f"wall={time.time()-t0:.1f}s",
                    flush=True,
                )
    pool_wall = time.time() - t0

    gs_end = _git_state()
    raw_sha = _sha256_file(raw_path)
    pcvs = sorted({str(r.get("code_version")) for r in rows})
    part_done = {
        "smoke_mode": False,
        "is_official": bool(is_official),
        "pool_code_versions": pcvs,
        "pool_wall_time_sec": float(pool_wall),
        "git_head_at_pool": gs["head_sha"],
        "git_head_after_pool": gs_end["head_sha"],
        "clean_working_tree_at_pool_start": bool(gs["clean_working_tree"]),
        "clean_working_tree_at_pool_end": bool(gs_end["clean_working_tree"]),
        "clean_working_tree_at_pool": bool(gs["clean_working_tree"] and gs_end["clean_working_tree"] and gs["head_sha"] == gs_end["head_sha"]),
        "raw_jsonl_path": str(raw_path.relative_to(ROOT)),
        "raw_jsonl_sha256": raw_sha,
        "raw_row_count": len(rows),
        "expected_cfg_sha": cfg3.config_sha256(),
        "expected_topology_sha_initial": topo_sha,
        "expected_seeds": seeds,
        "main_T_ticks": STEP3_MAIN_TICKS,
        "step3_yaml_path": str(STEP3_YAML.relative_to(ROOT)),
        "completed_rows_summary": [
            {
                "role": r.get("role"),
                "condition": r.get("condition"),
                "seed": r.get("seed"),
                "error": r.get("error"),
                "mech_pass": bool(not r.get("error") and all(row_mechanical_checks(r).values())),
            }
            for r in rows
        ],
    }
    _atomic_write_json(STEP3_DIR / "part_run_done.json", part_done)
    print(
        json.dumps(
            {
                "part_run_done": True,
                "pool_wall_time_sec": round(pool_wall, 1),
                "pool_code_versions": pcvs,
                "clean_working_tree_at_pool": part_done["clean_working_tree_at_pool"],
                "rows_with_error": sum(1 for r in rows if r.get("error")),
                "rows_failing_mechanical_checks": sum(1 for r in rows if r.get("error") or not all(row_mechanical_checks(r).values())),
                "raw_jsonl_sha256": raw_sha,
            },
            indent=2,
        ),
        flush=True,
    )
    return part_done


# ------------------------------------------------------------------ live-rewiring viewer check


def part_viewer(args: argparse.Namespace) -> dict[str, Any]:
    import base64

    from websockets.sync.client import connect as ws_connect

    from verify_viewer_e2e import find_chrome, free_port, http_get_json
    from verify_a3d_viewer_e2e import http_post_json

    out_json = Path(str(args.viewer_json))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    screenshot_path = Path(str(args.screenshot))
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)

    port = free_port()
    dbg_port = free_port()
    py = str(ROOT / ".venv" / "bin" / "python")
    srv_cmd = [
        "taskpolicy", "-a", py, "-m", "ncalive_brain.cli", "serve-a3d",
        "--config", str(STEP3_YAML), "--port", str(port), "--speed", "4000.0",
        "--condition", "weight_only",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    tmpdir = tempfile.mkdtemp(prefix="ncalive_a3d_step3_viewer_")
    srv_out_f = open(os.path.join(tmpdir, "srv_stdout.log"), "wb")
    srv_err_f = open(os.path.join(tmpdir, "srv_stderr.log"), "wb")
    srv = subprocess.Popen(srv_cmd, cwd=str(ROOT), env=env, stdout=srv_out_f, stderr=srv_err_f, start_new_session=True)
    chrome = None
    ws = None
    exceptions: list[str] = []
    console_errors: list[str] = []
    checks: list[dict[str, Any]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)})
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    delta_meta: list[dict[str, Any]] = []
    created_pairs_seen: list[list[int]] = []
    summary_events_from_delta: list[dict[str, Any]] = []

    t_start_all = time.time()
    all_passed = False
    extra_info: dict[str, Any] = {}
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < float(args.startup_timeout):
            if srv.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.3)
        check("serve-a3d healthy on Step 3 structural YAML config", ready, f"poll={srv.poll()}")
        if not ready:
            raise RuntimeError("serve-a3d failed to become healthy: " + Path(srv_err_f.name).read_text(encoding="utf-8", errors="replace")[-1500:])

        st0 = http_get_json(f"http://127.0.0.1:{port}/api/status")
        snap0 = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false&max_edges=100")
        e_init = int(snap0.get("metrics", {}).get("synapse_count", 0))
        rev_init_http = int(snap0.get("synapses_revision", 0))
        check("Initial server condition is weight_only and E matches canonical scaffold", st0.get("running") is False and e_init == 127937, f"step={st0.get('step')} E={e_init} rev={rev_init_http}")

        # Toggle to weight_plus_structure via HTTP API.
        st_code, st_res = http_post_json(
            f"http://127.0.0.1:{port}/api/command",
            {"type": "set_runtime_condition", "condition": "weight_plus_structure"},
            allow_error_status=True,
        )
        check("HTTP set_runtime_condition weight_plus_structure returns 200 ok with both toggles on", st_code == 200 and bool(st_res.get("ok")), f"status={st_code} res={str(st_res)[:200]}")

        chrome_bin = find_chrome()
        chrome = subprocess.Popen(
            [
                chrome_bin, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                "--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader",
                "--ignore-gpu-blocklist", "--mute-audio", "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                "--window-size=1440,920", f"--remote-debugging-port={dbg_port}", f"--user-data-dir={tmpdir}/chrome_profile",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        ws_url = None
        t1 = time.time()
        while time.time() - t1 < 30:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{dbg_port}/json/list", timeout=1.0) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                for t in targets:
                    if t.get("type") == "page":
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.2)
        if not ws_url:
            raise RuntimeError("Chrome CDP URL not found")

        ws = ws_connect(ws_url, max_size=32 * 1024 * 1024, legacy=True)
        msg_id = 0

        def handle_event_msg(data: dict) -> None:
            m = data.get("method")
            if m == "Runtime.exceptionThrown":
                d = data.get("params", {}).get("exceptionDetails", {})
                txt = d.get("exception", {}).get("description") or d.get("text", "")
                exceptions.append(str(txt))
            elif m == "Runtime.consoleAPICalled":
                p = data.get("params", {})
                if p.get("type") == "error":
                    args_s = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
                    console_errors.append(args_s)
            elif m == "Network.webSocketFrameReceived":
                resp = data.get("params", {}).get("response", {})
                pd = resp.get("payloadData")
                if isinstance(pd, str) and pd.startswith("{"):
                    try:
                        obj = json.loads(pd)
                    except Exception:
                        obj = None
                    if isinstance(obj, dict) and obj.get("type") == "delta":
                        ce = obj.get("created_edges") or []
                        pe = obj.get("pruned_edges") or []
                        delta_meta.append(
                            {
                                "step": int(obj.get("step", 0)),
                                "synapses_revision": int(obj.get("synapses_revision", 0)),
                                "n_created": len(ce),
                                "n_pruned": len(pe),
                                "created_truncated": bool(obj.get("created_truncated", False)),
                                "pruned_truncated": bool(obj.get("pruned_truncated", False)),
                            }
                        )
                        if ce and len(created_pairs_seen) < 4000:
                            for pr in ce[: max(0, 4000 - len(created_pairs_seen))]:
                                created_pairs_seen.append([int(pr[0]), int(pr[1])])
                        for ev in obj.get("events") or []:
                            if ev.get("type") in ("synapse_creation", "synapse_pruning"):
                                summary_events_from_delta.append({"type": ev.get("type"), "cause": ev.get("cause"), "ids": ev.get("ids")})

        def send_cmd(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            mid = msg_id
            ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
            deadline = time.time() + 30
            while time.time() < deadline:
                raw = ws.recv(timeout=30)
                data = json.loads(raw)
                handle_event_msg(data)
                if data.get("id") == mid:
                    if "error" in data:
                        raise RuntimeError(f"CDP error {method}: {data['error']}")
                    return data.get("result", {})
            raise TimeoutError(f"CDP timeout {method}")

        def drain(duration_s: float) -> None:
            end = time.time() + duration_s
            while True:
                rem = end - time.time()
                if rem <= 0.01:
                    break
                try:
                    raw = ws.recv(timeout=min(0.15, rem))
                except Exception:
                    continue
                try:
                    data = json.loads(raw)
                except Exception:
                    continue
                handle_event_msg(data)

        def js(expr: str) -> Any:
            res = send_cmd("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
            if res.get("exceptionDetails"):
                raise RuntimeError(f"JS eval exception: {res['exceptionDetails']}")
            return res.get("result", {}).get("value")

        send_cmd("Runtime.enable")
        send_cmd("Page.enable")
        send_cmd("Network.enable")
        send_cmd("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        tw = time.time()
        while time.time() - tw < 45:
            drain(0.5)
            try:
                if js("window.ncaliveBrain ? window.ncaliveBrain.store.nAlloc : 0") == 4000 and js("document.getElementById('conn-status').textContent") == "connected":
                    break
            except Exception:
                pass
        drain(1.0)
        struct_chk_synced = js("document.getElementById('chk-structural') ? document.getElementById('chk-structural').checked : null")
        check(
            "Browser viewer connected to 4,000-cell A3D store and structural toggle UI synced",
            js("window.ncaliveBrain && window.ncaliveBrain.store.nAlloc === 4000 && window.ncaliveBrain.store.engineKind === 'microcircuit'") and (struct_chk_synced is True),
            f"synRev_store={js('window.ncaliveBrain.store.synRev')} chk_structural={struct_chk_synced}",
        )

        # Sync initial store.synRev with current server revision (initial full snapshot loaded synRev).
        synrev_store_init = int(js("window.ncaliveBrain.store.synRev"))
        # Long ghost duration so pruned edges from tick 4000 remain in store.ghosts at pause (~tick >= 4200).
        js("const el = document.getElementById('inp-ghost-steps'); if (el) { el.value = '1000000'; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); } true")
        http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "set_speed", "speed": 4000.0})

        js("document.getElementById('btn-play').click()")
        target_step = int(STEP3_START_TICK + 4 * STEP3_INTERVAL_TICKS + 200)  # 6200: grace expired at 4000, rewires through 6000 executed
        t_play0 = time.time()
        step_max_seen = 0
        while time.time() - t_play0 < 180.0:
            drain(0.5)
            stp = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
            step_max_seen = max(step_max_seen, stp)
            if stp >= target_step:
                break
        http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "pause"})
        drain(2.0)
        st_end = http_get_json(f"http://127.0.0.1:{port}/api/status")
        step_end = int(st_end["step"])
        drain(1.0)

        steps_in_deltas = [d["step"] for d in delta_meta]
        revs_in_deltas = [d["synapses_revision"] for d in delta_meta]
        monotonic_delta_steps = bool(steps_in_deltas and all(steps_in_deltas[i] <= steps_in_deltas[i + 1] for i in range(len(steps_in_deltas) - 1)))
        max_created_delta = max([0] + [d["n_created"] for d in delta_meta])
        max_pruned_delta = max([0] + [d["n_pruned"] for d in delta_meta])
        ghosts_size_store = int(js("window.ncaliveBrain.store.ghosts.size") or 0)
        synrev_store_after = int(js("window.ncaliveBrain.store.synRev"))
        synrev_http_after = int(http_get_json(f"http://127.0.0.1:{port}/api/synapses?max_edges=20000").get("synapses_revision", -1))

        check("Play runs weight_plus_structure life monotonically to past grace-expiry rewires without reset", bool(step_end >= target_step and not st_end.get("running")), f"step_end={step_end} target={target_step} max_seen={step_max_seen}")
        check(
            "Browser WS deltas carry increasing synapses_revision and non-empty created_edges and pruned_edges",
            bool(delta_meta and monotonic_delta_steps and max_created_delta > 0 and max_pruned_delta > 0 and max(revs_in_deltas) > rev_init_http),
            f"n_delta={len(delta_meta)} max_rev={max(revs_in_deltas) if revs_in_deltas else None} max_c={max_created_delta} max_p={max_pruned_delta}",
        )
        check(
            "Viewer store ghosts map populated from pruned edges and synRev resynced to server revision",
            bool(ghosts_size_store > 0 and synrev_store_after == synrev_http_after and synrev_store_after > synrev_store_init),
            f"ghosts={ghosts_size_store} synRev_store={synrev_store_after} synRev_http={synrev_http_after} init={synrev_store_init}",
        )

        # /api/events summary visibility with exact cause names and counts.
        ev_resp = http_get_json(f"http://127.0.0.1:{port}/api/events?types=synapse_creation,synapse_pruning&limit=10000&since_seq=0")
        evs = ev_resp.get("events", [])
        c_evs = [e for e in evs if e.get("type") == "synapse_creation"]
        p_evs = [e for e in evs if e.get("type") == "synapse_pruning"]
        valid_causes_c = {c for c in (e.get("cause") for e in c_evs)} <= set(BIRTH_CAUSES)
        valid_causes_p = {c for c in (e.get("cause") for e in p_evs)} <= set(PRUNE_CAUSES)
        sum_c_events = sum(int(e.get("ids", {}).get("count", 0)) for e in c_evs)
        sum_p_events = sum(int(e.get("ids", {}).get("count", 0)) for e in p_evs)
        all_counts_pos = all(int(e.get("ids", {}).get("count", 0)) > 0 for e in evs)
        check(
            "/api/events exposes synapse_creation and synapse_pruning summaries with locked causes and exact positive counts",
            bool(c_evs and p_evs and valid_causes_c and valid_causes_p and sum_c_events > 0 and sum_p_events > 0 and all_counts_pos),
            f"n_c={len(c_evs)} n_p={len(p_evs)} sum_c={sum_c_events} sum_p={sum_p_events} c_causes={sorted({e.get('cause') for e in c_evs})} p_causes={sorted({e.get('cause') for e in p_evs})}",
        )

        # Full unsampled synapse listing over HTTP (E < 200,000 -> max_edges=200,000 returns every edge).
        all_syn = http_get_json(f"http://127.0.0.1:{port}/api/synapses?max_edges=200000&min_abs_weight=0.0")
        edges_full = all_syn.get("edges", [])
        e_now = int(all_syn.get("total_synapses", len(edges_full)))
        n_born_step_present = sum(1 for e in edges_full if len(e) >= 4 and int(e[3]) >= int(STEP3_START_TICK))
        created_set_http = {(int(e[0]), int(e[1]), int(e[3])) for e in edges_full if len(e) >= 4 and int(e[3]) >= int(STEP3_START_TICK)}
        sample_created_match = False
        for pair in created_pairs_seen[:50]:
            if (int(pair[0]), int(pair[1])) in {(s, d) for (s, d, _) in created_set_http}:
                sample_created_match = True
                break
        check(
            "Unsampled /api/synapses lists birth_step on every edge with surviving born edges from current rewires",
            bool(
                all_syn.get("sampled") is False
                and len(edges_full) == e_now
                and all(len(e) == 4 for e in edges_full)
                and n_born_step_present > 0
                and sample_created_match
            ),
            f"E_now={e_now} len={len(edges_full)} sampled={all_syn.get('sampled')} born_present={n_born_step_present}",
        )

        # Inspector on a target cell that received a newborn synapse: age/structural_strength fields present and in_degree consistent.
        tgt_cell = int(created_pairs_seen[0][1]) if created_pairs_seen else 0
        det = http_get_json(f"http://127.0.0.1:{port}/api/cell/{tgt_cell}")
        top_io = list(det.get("strongest_incoming", [])) + list(det.get("strongest_outgoing", []))
        check(
            "Cell inspector exposes age and structural_strength fields and consistent degrees and continuous lifetime_step",
            bool(
                int(det.get("lifetime_step", -1)) == step_end
                and int(det.get("age", -1)) == step_end
                and int(det.get("in_degree", -1)) >= 0
                and all("age" in s and "structural_strength" in s and int(s["age"]) >= 0 for s in top_io)
            ),
            f"cell={tgt_cell} age={det.get('age')} in_deg={det.get('in_degree')} n_top={len(top_io)}",
        )

        # Regions matrix sums to current E (connectivity graph updated to live rewired topology).
        reg_bundles = http_get_json(f"http://127.0.0.1:{port}/api/regions")
        conn_metrics = http_get_json(f"http://127.0.0.1:{port}/api/status").get("metrics", {})
        rp = conn_metrics.get("synapses_by_region_pair") or reg_bundles.get("synapses_by_region_pair")
        rp_sum = int(sum(int(x) for x in rp)) if isinstance(rp, list) else -1
        check("Live connectivity/region-pair matrix sums to current rewired E", rp_sum == e_now, f"rp_sum={rp_sum} E_now={e_now}")

        res_img = send_cmd("Page.captureScreenshot", {"format": "png"})
        png_bytes = base64.b64decode(res_img["data"])
        screenshot_path.write_bytes(png_bytes)
        check("Live screenshot saved after rewiring", len(png_bytes) > 10_000, f"bytes={len(png_bytes)} path={screenshot_path}")

        check("Zero uncaught JavaScript exceptions during rewiring viewer run", len(exceptions) == 0, str(exceptions[:3]))
        check("Zero browser console.error messages during rewiring viewer run", len(console_errors) == 0, str(console_errors[:3]))

        extra_info = {
            "E_init": e_init,
            "E_end_http": e_now,
            "syn_rev_init_http": rev_init_http,
            "syn_rev_end_http": synrev_http_after,
            "n_created_summary_events": len(c_evs),
            "n_pruned_summary_events": len(p_evs),
            "sum_created_ids_count_in_events": int(sum_c_events),
            "sum_pruned_ids_count_in_events": int(sum_p_events),
            "born_edges_present_with_birth_step_ge_start": int(n_born_step_present),
            "ghosts_size_store_at_pause": int(ghosts_size_store),
            "n_ws_delta_frames_observed": len(delta_meta),
            "max_created_in_single_delta": int(max_created_delta),
            "max_pruned_in_single_delta": int(max_pruned_delta),
            "step_end": int(step_end),
            "nuncaught_js_exceptions": len(exceptions),
            "n_console_errors": len(console_errors),
        }
        all_passed = bool(checks and all(c["passed"] for c in checks))
    except Exception as exc:
        check("Viewer live-rewiring E2E completed without exception", False, f"{type(exc).__name__}: {exc}")
        all_passed = False
    finally:
        try:
            if ws is not None:
                ws.close()
        except Exception:
            pass
        try:
            if chrome is not None and chrome.poll() is None:
                chrome.terminate()
                try:
                    chrome.wait(timeout=5)
                except Exception:
                    chrome.kill()
                    chrome.wait(timeout=5)
        except Exception:
            pass
        try:
            if srv.poll() is None:
                os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
                try:
                    srv.wait(timeout=8)
                except Exception:
                    os.killpg(os.getpgid(srv.pid), signal.SIGKILL)
                    srv.wait(timeout=5)
        except Exception:
            try:
                if srv.poll() is None:
                    srv.kill()
                    srv.wait(timeout=5)
            except Exception:
                pass
        try:
            srv_out_f.close()
            srv_err_f.close()
        except Exception:
            pass
        try:
            shutil.rmtree(tmpdir, ignore_errors=True)
        except Exception:
            pass

    srv_dead = srv.poll() is not None
    chrome_dead = (chrome is None) or (chrome.poll() is not None)
    checks.append({"name": "Server subprocess terminated cleanly with no leaked process", "passed": bool(srv_dead), "detail": f"srv_poll={srv.poll()}"})
    checks.append({"name": "Chrome subprocess terminated cleanly with no leaked process", "passed": bool(chrome_dead), "detail": f"chrome_poll={chrome.poll() if chrome else None}"})
    all_passed = bool(checks and all(c["passed"] for c in checks))

    doc = {
        "artifact": "mc_a3d_step3_viewer_live_rewiring",
        "step": 3,
        "is_official": True,
        "all_passed": bool(all_passed and all(c["passed"] for c in checks)),
        "checks": checks,
        "passed": int(sum(1 for c in checks if c["passed"])),
        "total_checks": len(checks),
        "uncaught_js_exceptions": exceptions,
        "console_errors": console_errors,
        "screenshot_path_gitignored": str(screenshot_path),
        "config_sha256": str(A3DConfig.from_yaml(str(STEP3_YAML)).config_sha256()),
        "interval_ticks": STEP3_INTERVAL_TICKS,
        "start_tick": STEP3_START_TICK,
        "extra_info": extra_info,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "wall_time_sec": float(time.time() - t_start_all),
    }
    assert _contains_forbidden(doc) is None
    _atomic_write_json(out_json, doc)
    print(f"A3D Step 3 live-rewiring viewer summary: {doc['passed']}/{doc['total_checks']} checks passed -> {out_json}", flush=True)
    if not doc["all_passed"]:
        raise SystemExit(1)
    return doc


def part_assemble(args: argparse.Namespace) -> dict[str, Any]:
    part_done = json.loads(Path(str(args.part_done)).read_text(encoding="utf-8"))
    raw_path = Path(str(part_done.get("raw_jsonl_path", STEP3_DIR / "raw_results.jsonl")))
    if not raw_path.is_absolute():
        raw_path = ROOT / raw_path
    raw_sha = _sha256_file(raw_path)
    if raw_sha != str(part_done["raw_jsonl_sha256"]):
        raise SystemExit(f"raw_results SHA mismatch: got {raw_sha}, expected {part_done['raw_jsonl_sha256']} (refusing assembly of modified raw rows)")
    raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(raw_rows) != int(part_done["raw_row_count"]):
        raise SystemExit(f"raw row count {len(raw_rows)} != recorded {part_done['raw_row_count']}")

    viewer_block = json.loads(Path(str(args.viewer_json)).read_text(encoding="utf-8"))
    run_meta = dict(part_done)
    run_meta["smoke_mode"] = bool(part_done.get("smoke_mode", False))
    run_meta["viewer_json_source"] = str(args.viewer_json)
    out_path = Path(str(args.out_json))
    is_official = bool(part_done.get("is_official", True)) and not bool(part_done.get("smoke_mode", False))
    if is_official and out_path.resolve() == OFFICIAL_JSON.resolve():
        if OFFICIAL_JSON.exists() and not args.replace_pre_official:
            raise SystemExit(f"Official summary {OFFICIAL_JSON} already exists and is immutable.")
        run_meta["is_official"] = True
    else:
        run_meta["is_official"] = False
        if not str(out_path.resolve()).startswith(str((ROOT / "results").resolve())):
            raise SystemExit("Non-official --out-json must be under gitignored results/")

    fz = verify_repo_freezes()
    doc = assemble_step3_summary(raw_rows, viewer_block, run_meta, bool(fz["all_pins_ok"]), str(code_version()))
    doc["freeze_verification_summary"] = {
        "all_pins_ok": bool(fz["all_pins_ok"]),
        "n_unique_code_files_pinned": fz.get("n_unique_code_files_pinned"),
        "default_mechanism_flags_all_false": fz.get("default_mechanism_flags_all_false"),
        "append_only_prefixes_ok": fz.get("append_only_prefixes_ok"),
    }
    assert _contains_forbidden(doc) is None
    _atomic_write_json(out_path, doc)
    print(
        json.dumps(
            {
                "out_json": str(out_path),
                "is_official": doc["is_official"],
                "step3_advance_gate_pass": doc["step3_advance_gate_pass"],
                "failed_checks": doc["step3_advance_gate_failed_checks"],
                "per_row_failures": doc["step3_per_row_check_failures"],
                "manifests_all_valid": doc["manifests_all_valid"],
                "freeze_all_pins_ok": doc["freeze_all_pins_ok"],
            },
            indent=2,
        ),
        flush=True,
    )
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--part",
        required=True,
        choices=["smoke", "run", "viewer", "assemble"],
        help="Stage to run",
    )
    ap.add_argument("--workers", type=int, default=4, help="Official Pool worker count (default 4)")
    ap.add_argument("--smoke-workers", type=int, default=2, help="Smoke Pool worker count (default 2)")
    ap.add_argument("--smoke-n", type=int, default=400, help="Smoke scaled cell count (default 400, pre-verified)")
    ap.add_argument("--allow-dirty", action="store_true", help="Allow dirty git tree for non-official scratch runs only")
    ap.add_argument("--out-json", default=str(OFFICIAL_JSON))
    ap.add_argument("--part-done", default=str(STEP3_DIR / "part_run_done.json"))
    ap.add_argument("--viewer-json", default=str(STEP3_DIR / "viewer_live_rewiring.json"))
    ap.add_argument("--screenshot", default=str(STEP3_DIR / "viewer_rewiring.png"))
    ap.add_argument("--startup-timeout", type=float, default=120.0)
    ap.add_argument("--replace-pre-official", action="store_true")
    args = ap.parse_args(argv)

    if args.part == "smoke":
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
