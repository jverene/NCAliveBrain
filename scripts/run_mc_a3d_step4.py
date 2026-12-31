#!/usr/bin/env python3
"""A3D Step 4 runner: continuous lifelong curriculum with matched 4-arm controls (arm A only).

Run order (code and pre-run Amendment A3 committed/pushed BEFORE Pools; curriculum lock committed/pushed BEFORE official Pool):
  1. --part smoke       Spawn Pool(2) mechanics smoke at scaled N=400 (short test-only stage_trials) + assemble path.
  2. --part seq-calib   Spawn Pool(3) sequence L0 + short A L1 on A3D_CALIB_SEEDS only -> seq calib JSON + initial lock JSON.
                        (Parent commits & pushes both docs/data JSONs before calib-life.)
  3. --part calib-life  Spawn Pool(4) on A3D_CALIB_SEEDS[0] x 4 arms at official budget -> updates lock JSON with calib_life_sanity.
                        (Parent commits & pushes updated lock JSON before official run.)
  4. --part run         Official spawn Pool(4) on 6 A3D_LIFE_SEEDS x 4 arms -> gitignored raw JSONL + part_run_done.json only.
  5. --part viewer      Real serve-a3d (--curriculum-lock) + headless Chrome CDP live curriculum viewer check (no Pool).
  6. --part assemble    Zero-simulation assembly from SHA-verified persisted raw rows + viewer/calib/lock -> immutable
                        docs/data/mc_a3d_step4_curriculum.json written once (is_official=True).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config, scale_a3d_scaffold_size
from ncalive_brain.microcircuit.a3d_curriculum import (
    STEP4_ARM_LABELS,
    STEP4_CONFIG_SHA256,
    compute_curriculum_schedule_shas,
    curriculum_spec_sha256,
    curriculum_total_ticks,
    default_step4_spec_params,
)
from ncalive_brain.microcircuit.a3d_hashes import sha256_file, topology_arrays_sha256, verify_repo_freezes
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import A3D_CALIB_SEEDS, A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_step4_analysis import (
    assemble_step4_summary,
    config_leaf_diff_paths,
    decide_sequence_variant,
    make_curriculum_lock_doc,
    row_mechanical_checks_step4,
    snapshot_physics_tensor_sha256,
    summarize_rev_calib_rows,
)
from ncalive_brain.microcircuit.a3d_step4_workers import worker_step4_dispatch
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import (
    _contains_forbidden,
    build_base_manifest,
    validate_manifest,
)
from ncalive_brain.microcircuit.state import Topology

STEP4_YAML = ROOT / "configs/microcircuit/a3d_curriculum_4k.yaml"
SEQ_CALIB_JSON = ROOT / "docs/data/mc_a3d_step4_seq_calib.json"
REV_CALIB_JSON = ROOT / "docs/data/mc_a3d_step4_rev_calib.json"
ATTEMPT1_SUMMARY_JSON = ROOT / "docs/data/mc_a3d_step4_official_attempt1_logger_capacity.json"
LOCK_JSON = ROOT / "docs/data/mc_a3d_step4_curriculum_lock.json"
OFFICIAL_JSON = ROOT / "docs/data/mc_a3d_step4_curriculum.json"
STEP2_SCAFFOLD_JSON = ROOT / "docs/data/mc_a3d_step2_scaffold.json"
TOPO_CACHE_PATH = ROOT / "results/mc_a3d/step2/topology_scaffold_1000010_4000.pt"

S4_DIR = ROOT / "results/mc_a3d/step4"
SMOKE_DIR = S4_DIR / "smoke"
SEQ_DIR = S4_DIR / "seq_calib"
CALIB_LIFE_DIR = S4_DIR / "calib_life"
OFF_SNAP_DIR = S4_DIR / "snapshots"
OFF_LOG_DIR = S4_DIR / "logs"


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
        if not (v == v and v not in (float("inf"), float("-inf"))):
            raise ValueError(f"non-finite float in JSON: {v}")
        return v
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, float):
        if not (obj == obj and obj not in (float("inf"), float("-inf"))):
            raise ValueError(f"non-finite float in JSON: {obj}")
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
        raise SystemExit(f"Working tree dirty ({gs['porcelain_lines']} lines); commit and push before Step 4 runs (or --allow-dirty for non-official scratch).")
    if not allow_dirty and require_origin_sync and not gs["head_equals_origin_main"]:
        raise SystemExit(f"HEAD {gs['head_sha']} != origin/main {gs['origin_main_sha']}; push before Step 4 runs.")
    return gs


def _assert_git_tracked_clean(paths: list[Path]) -> None:
    for p in paths:
        rel = str(p.relative_to(ROOT)) if p.is_absolute() else str(p)
        out = subprocess.check_output(["git", "ls-files", "--", rel], cwd=str(ROOT), text=True).strip()
        if out != rel:
            raise SystemExit(f"Required pre-run JSON/YAML {rel} is not git-tracked; commit & push before Pool runs.")


def _load_cfg4() -> A3DConfig:
    cfg = A3DConfig.from_yaml(str(STEP4_YAML))
    if cfg.config_sha256() != STEP4_CONFIG_SHA256:
        raise SystemExit(f"Step 4 YAML config sha {cfg.config_sha256()} != locked {STEP4_CONFIG_SHA256}")
    return cfg


def _load_canonical_topo(a3d_cfg: A3DConfig) -> Topology:
    topo_doc = json.loads(STEP2_SCAFFOLD_JSON.read_text(encoding="utf-8"))
    exp_topo_sha = str(topo_doc["topology_sha256"])
    if TOPO_CACHE_PATH.exists():
        sd = torch.load(str(TOPO_CACHE_PATH), map_location="cpu", weights_only=False)
        topo = Topology.from_state_dict(sd, torch.device("cpu"), torch.float32)
        if topology_arrays_sha256(topo) != exp_topo_sha:
            raise SystemExit("cached canonical topology SHA mismatch")
        return topo
    topo, _ = build_scaffold_3d(a3d_cfg, build_mc_config(a3d_cfg, int(a3d_cfg.scaffold.scaffold_seed)))
    if topology_arrays_sha256(topo) != exp_topo_sha:
        raise SystemExit("rebuilt canonical topology SHA mismatch")
    TOPO_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(topo.state_dict(), str(TOPO_CACHE_PATH))
    return topo


def _ensure_init_org_sd(cfg: A3DConfig, seed: int, topo: Topology, tag: str, dir_path: Path) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    p = dir_path / f"init_{tag}_s{int(seed)}.pt"
    exp_sha = cfg.config_sha256()
    if p.exists():
        sd = load_checkpoint_file(str(p), map_location="cpu")
        if sd.get("a3d_config_sha256") == exp_sha and int(sd["organism_seed"]) == int(seed) and int(sd["engine_sd"]["state"]["tick"]) == 0:
            return p
    org = A3DOrganism(cfg, seed=int(seed), topology=topo, condition="weight_only", enable_logging=False, major_weight_logging=True)
    sd = org.state_dict()
    org.close_logs()
    save_checkpoint_file(sd, str(p))
    return p


def _expected_shas_for_init(cfg: A3DConfig, init_path: Path, spec_params: dict[str, Any]) -> tuple[str, str]:
    sd = load_checkpoint_file(str(init_path), map_location="cpu")
    org = A3DOrganism.from_state_dict(sd, enable_logging=False)
    T_life = curriculum_total_ticks(spec_params, int(org.task.period_ticks))
    m_sha, t_sha = compute_curriculum_schedule_shas(org.task, spec_params, T_life)
    org.close_logs()
    del org
    return str(m_sha), str(t_sha)


def _calib_manifests(cfg: A3DConfig, calib_seeds: list[int]) -> list[dict[str, Any]]:
    from types import SimpleNamespace

    rule_stub = SimpleNamespace(arm="A", mechanism_origin="mechanistic_teacher", training_signal="none_mechanistic_local_equations")
    out = []
    for s in calib_seeds:
        m = build_base_manifest(
            build_mc_config(cfg, organism_seed=int(s)),
            rule_stub,
            seed=int(s),
            code_version=str(code_version()),
            comparison_type="unmatched_prediction",
            convergence_evidence={"seq_calib_descriptive_decision_input": True, "not_D3_convergence_label": True},
            causal_ablation_evidence={"paired_sequence_no_learning_control": True},
            extra={"step": 4, "part": "seq-calib", "bptt_horizon_ms": 0.0, "r1_structural_birth_admission_used_as_evidence": False},
        )
        out.append(validate_manifest(m))
    return out


# ------------------------------------------------------------------ smoke


def part_smoke(args: argparse.Namespace) -> dict[str, Any]:
    allow_dirty = bool(args.allow_dirty)
    gs = _enforce_clean_and_pushed(allow_dirty, require_origin_sync=not allow_dirty)
    cfg4 = _load_cfg4()

    if SMOKE_DIR.exists():
        shutil.rmtree(SMOKE_DIR)
    SMOKE_DIR.mkdir(parents=True, exist_ok=True)

    cs = scale_a3d_scaffold_size(cfg4, int(args.smoke_n))
    cs = cs.with_structural_updates(
        {
            "interval_ticks": 200, "start_tick": 200, "grace_ticks": 200, "inactivity_source_silence_ticks": 1500,
            "max_birth_per_event": 40, "max_prune_natural_per_event": 40, "max_candidates_per_update": 2000,
            "candidate_pool_size": 32,
        }
    )
    cs.validate()
    cs_sha = cs.config_sha256()
    topo, meta = build_scaffold_3d(cs, build_mc_config(cs, int(cs.scaffold.scaffold_seed)))
    E0 = int(topo.E)
    wl0 = float(meta["total_wiring_length_um"])
    smoke_caps = {
        "max_synapses_cap": int(1.25 * E0),
        "max_in_degree_cap": int(cs.scaffold.max_in_degree),
        "max_out_degree_cap": int(cs.scaffold.max_out_degree),
        "max_wiring_length_um_cap": float(1.3 * wl0),
    }
    smoke_spec = default_step4_spec_params(variant="sequence", c_A=0, stage_trials=6, episode_reset_ticks=480, n_stages=12)
    smoke_seed = int(A3D_LIFE_SEEDS[0])
    init_path = _ensure_init_org_sd(cs, smoke_seed, topo, f"smokeN{int(args.smoke_n)}", SMOKE_DIR / "init")
    m_sha_p, t_sha_p = _expected_shas_for_init(cs, init_path, smoke_spec)
    T_smoke = curriculum_total_ticks(smoke_spec, 120)

    jobs = []
    for arm in STEP4_ARM_LABELS:
        jobs.append(
            {
                "worker_kind": "curriculum",
                "a3d_cfg_dict": cs.to_dict(),
                "init_org_sd_path": str(init_path),
                "arm_label": arm,
                "role": "main",
                "seed": smoke_seed,
                "smoke_mode": True,
                "expected_T_ticks": T_smoke,
                "spec_params": smoke_spec,
                "caps": smoke_caps,
                "save_snapshots": True,
                "snapshot_dir": str(SMOKE_DIR / "snapshots"),
                "log_dir": str(SMOKE_DIR / "logs" / f"{arm}_s{smoke_seed}"),
                "resume_work_dir": str(SMOKE_DIR / "resume" / f"{arm}_s{smoke_seed}"),
                "expected_m_env_sha256": m_sha_p,
                "expected_trial_sha256": t_sha_p,
                "stream_probe_trials": 8,
                "ridge_test_trials": 12,
                "ridge_fit_trials": 12,
                "num_threads": 1,
            }
        )
    # Run weight_plus_structure and episodic_reset first so resume audits start immediately.
    jobs.sort(key=lambda j: (0 if j["arm_label"] in ("weight_plus_structure", "episodic_reset") else 1))

    raw_path = SMOKE_DIR / "raw_smoke.jsonl"
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    ctx = make_spawn_context()
    with open(raw_path, "w", encoding="utf-8") as jf:
        with ctx.Pool(int(args.smoke_workers)) as pool:
            for r in pool.imap_unordered(worker_step4_dispatch, jobs, chunksize=1):
                rj = _clean_json(r)
                rows.append(rj)
                jf.write(json.dumps(rj, allow_nan=False) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
                fails = [] if r.get("error") else [k for k, v in row_mechanical_checks_step4(r).items() if not v]
                print(f"[smoke] done {len(rows)}/{len(jobs)} arm={r.get('arm_label')} err={bool(r.get('error'))} mech_fails={len(fails)} {fails[:5]} wall={time.time()-t0:.1f}s", flush=True)
                if r.get("error"):
                    print(r.get("traceback", "")[-1200:], flush=True)
    pool_wall = time.time() - t0

    gs_end = _git_state()
    pcvs = sorted({str(r.get("code_version")) for r in rows})
    part_done = {
        "smoke_mode": True,
        "is_official": False,
        "pool_code_versions": pcvs,
        "pool_wall_time_sec": float(pool_wall),
        "git_head_at_pool": gs["head_sha"],
        "clean_working_tree_at_pool": bool(gs["clean_working_tree"] and gs_end["clean_working_tree"]),
        "raw_jsonl_path": str(raw_path.relative_to(ROOT)),
        "raw_jsonl_sha256": sha256_file(raw_path),
        "raw_row_count": len(rows),
        "expected_seeds": [smoke_seed],
        "expected_cfg_sha": cs_sha,
        "yaml_config_sha256_actual": cs_sha,
        "curriculum_spec_sha256": curriculum_spec_sha256(smoke_spec),
        "period_ticks": 120,
    }
    _atomic_write_json(SMOKE_DIR / "part_done_smoke.json", part_done)

    synthetic_dec = decide_sequence_variant(
        [{"primary_target_acc": 0.8} for _ in range(3)],
        [{"gain_ro_diff_777": 4.0} for _ in range(3)],
    )
    lock_doc = make_curriculum_lock_doc(
        smoke_spec, True, cs_sha, [smoke_seed], synthetic_dec,
    )
    calib_doc = {
        "seeds_used": list(A3D_CALIB_SEEDS),
        "l0_records": [{"primary_target_acc": 0.8} for _ in range(3)],
        "l1_records": [{"gain_ro_diff_777": 4.0} for _ in range(3)],
        "summary_manifests": [],
        "synthetic_smoke_calib_stub": True,
    }
    viewer_block = {
        "all_passed": True,
        "is_official": False,
        "synthetic_smoke_viewer_stub": True,
        "checks": [{"name": "smoke_synthetic_viewer_stub_not_browser", "passed": True}],
    }
    run_meta = dict(part_done)
    run_meta["is_official"] = False
    run_meta["viewer_json_source"] = "synthetic_smoke_stub"
    fz = verify_repo_freezes()

    doc = assemble_step4_summary(rows, viewer_block, run_meta, calib_doc, lock_doc, bool(fz["all_pins_ok"]), str(code_version()), True)
    row_fails = {
        f"{r.get('arm_label')}": [k for k, v in row_mechanical_checks_step4(r).items() if not v]
        for r in rows
        if r.get("error") or not all(row_mechanical_checks_step4(r).values())
    }
    smoke_pass = bool(
        rows and len(rows) == 4
        and not row_fails
        and doc["step4_mechanical_gate_pass"]
        and doc["manifests_all_valid"]
        and not _contains_forbidden(doc)
        and fz["all_pins_ok"]
    )
    doc["step4_smoke_pass"] = bool(smoke_pass)
    doc["smoke_row_mechanical_failures"] = row_fails
    doc["smoke_behavioral_gate_not_required_at_smoke_stage_length"] = True
    assert not _contains_forbidden(doc)
    _atomic_write_json(SMOKE_DIR / "smoke_summary.json", doc)
    print(json.dumps({
        "step4_smoke_pass": smoke_pass,
        "mechanical_gate_failed": doc["step4_mechanical_gate_checks"] and [k for k, v in doc["step4_mechanical_gate_checks"].items() if not v],
        "row_fails": row_fails,
        "pool_wall_time_sec": round(pool_wall, 2),
    }, indent=2), flush=True)
    if not smoke_pass:
        raise SystemExit(1)
    return doc


# ------------------------------------------------------------------ sequence calib


def part_seq_calib(args: argparse.Namespace) -> dict[str, Any]:
    allow_dirty = bool(args.allow_dirty)
    gs = _enforce_clean_and_pushed(allow_dirty, require_origin_sync=not allow_dirty)
    cfg4 = _load_cfg4()
    if SEQ_CALIB_JSON.exists() and not args.replace_pre_official:
        raise SystemExit(f"{SEQ_CALIB_JSON} already exists; pass --replace-pre-official only before official lock/run to regenerate calib artifact.")

    topo = _load_canonical_topo(cfg4)
    spec_seq = default_step4_spec_params(variant="sequence", c_A=0)
    calib_seeds = [int(s) for s in A3D_CALIB_SEEDS]
    init_paths = {s: str(_ensure_init_org_sd(cfg4, s, topo, "seqcalib", SEQ_DIR / "init")) for s in calib_seeds}

    jobs = [
        {
            "worker_kind": "seq_calib",
            "a3d_cfg_dict": cfg4.to_dict(),
            "spec_params": spec_seq,
            "init_org_sd_path": init_paths[s],
            "seed": s,
            "seq_l1_life_trials": 80,
            "seq_l1_probe_trials": 24,
            "num_threads": 1,
        }
        for s in calib_seeds
    ]
    ctx = make_spawn_context()
    raw: list[dict[str, Any]] = []
    t0 = time.time()
    with ctx.Pool(int(args.calib_workers)) as pool:
        for r in pool.imap_unordered(worker_step4_dispatch, jobs, chunksize=1):
            raw.append(_clean_json(r))
            print(f"[seq-calib] done {len(raw)}/{len(jobs)} seed={r.get('seed')} error={r.get('error')}", flush=True)
            if r.get("error"):
                print(r.get("traceback", "")[-1500:], flush=True)
    pool_wall = time.time() - t0
    if any(r.get("error") for r in raw) or len(raw) != 3:
        raise SystemExit(f"seq-calib workers failed: {[r.get('error') for r in raw if r.get('error')]}")

    raw_sorted = sorted(raw, key=lambda r: int(r["seed"]))
    l0_records = [r["l0"] for r in raw_sorted]
    l1_records = [r["l1"] for r in raw_sorted]
    decision = decide_sequence_variant(l0_records, l1_records)

    controls_ok = bool(
        all(r["l0"]["weights_frozen_bitwise"] and r["l0"]["nonfinite_ok"] for r in raw_sorted)
        and all(
            r["l1"]["nl_s_ampa_bitwise_unchanged"] and r["l1"]["weights_frozen_on_probes"] and r["l1"]["nonfinite_ok"]
            and r["l1"]["schedule_paired_sha_match"] and r["l1"]["cont"]["canonical_org_s_ampa_untouched_by_probe"]
            and r["l1"]["nl"]["canonical_org_s_ampa_untouched_by_probe"]
            for r in raw_sorted
        )
        and set(calib_seeds).isdisjoint(set(A3D_LIFE_SEEDS))
    )

    manifests = _calib_manifests(cfg4, calib_seeds)
    calib_doc = {
        "artifact": "mc_a3d_step4_seq_calib",
        "step": 4,
        "is_official": False,
        "calib_artifact": True,
        "seeds_used": calib_seeds,
        "life_seeds_untouched": bool(set(calib_seeds).isdisjoint(set(A3D_LIFE_SEEDS))),
        "config_sha256": cfg4.config_sha256(),
        "spec_params_calib_input": spec_seq,
        "l0_records": l0_records,
        "l1_records": l1_records,
        "raw_calib_rows": raw_sorted,
        "decision": decision,
        "sequence_variant_used": bool(decision["sequence_variant_used"]),
        "calib_controls_all_ok": bool(controls_ok),
        "pool_wall_time_sec": float(pool_wall),
        "git_head": gs["head_sha"],
        "summary_manifests": manifests,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "bptt_horizon_ms": 0.0,
        "r1_structural_birth_admission_used_as_evidence": False,
    }
    assert not _contains_forbidden(calib_doc)
    _atomic_write_json(SEQ_CALIB_JSON, calib_doc)

    final_spec = default_step4_spec_params(variant=str(decision["variant"]), c_A=0)
    lock_doc = make_curriculum_lock_doc(
        final_spec,
        bool(decision["sequence_variant_used"]),
        cfg4.config_sha256(),
        [int(s) for s in A3D_LIFE_SEEDS],
        decision,
        calib_life_sanity=None,
        calib_adjustments=[],
    )
    _atomic_write_json(LOCK_JSON, lock_doc)
    print(json.dumps({
        "wrote_seq_calib": str(SEQ_CALIB_JSON),
        "wrote_initial_lock": str(LOCK_JSON),
        "sequence_variant_used": decision["sequence_variant_used"],
        "variant": decision["variant"],
        "l0_mean_acc": decision["l0_mean_acc"],
        "l1_mean_gain_ro_777": decision["l1_mean_gain_ro_777"],
        "n_l1_pos": decision["n_l1_seeds_gain_positive"],
        "calib_controls_all_ok": controls_ok,
        "curriculum_spec_sha256": lock_doc["curriculum_spec_sha256"],
        "next_step": "Commit and push seq_calib JSON and lock JSON BEFORE running --part calib-life.",
    }, indent=2), flush=True)
    return calib_doc


# ------------------------------------------------------------------ calib-life sanity


def part_calib_life(args: argparse.Namespace) -> dict[str, Any]:
    allow_dirty = bool(args.allow_dirty)
    gs = _enforce_clean_and_pushed(allow_dirty, require_origin_sync=not allow_dirty)
    cfg4 = _load_cfg4()
    if not LOCK_JSON.exists() or not SEQ_CALIB_JSON.exists():
        raise SystemExit("Run --part seq-calib and commit/push lock + seq calib JSONs before --part calib-life.")
    _assert_git_tracked_clean([LOCK_JSON, SEQ_CALIB_JSON, STEP4_YAML])
    lock_doc = json.loads(LOCK_JSON.read_text(encoding="utf-8"))
    calib_doc = json.loads(SEQ_CALIB_JSON.read_text(encoding="utf-8"))
    spec_params = dict(lock_doc["spec_params"])
    if lock_doc.get("sequence_calib_decision", {}) != decide_sequence_variant(calib_doc["l0_records"], calib_doc["l1_records"]):
        raise SystemExit("Lock sequence decision mismatch vs persisted seq calib decision")

    calib_seed = int(A3D_CALIB_SEEDS[0])
    topo = _load_canonical_topo(cfg4)
    if CALIB_LIFE_DIR.exists():
        shutil.rmtree(CALIB_LIFE_DIR)
    CALIB_LIFE_DIR.mkdir(parents=True, exist_ok=True)
    init_path = _ensure_init_org_sd(cfg4, calib_seed, topo, "caliblife", CALIB_LIFE_DIR / "init")
    m_sha_p, t_sha_p = _expected_shas_for_init(cfg4, init_path, spec_params)
    T_life = curriculum_total_ticks(spec_params, 120)

    jobs = []
    for arm in ("weight_plus_structure", "episodic_reset", "weight_only", "no_learning"):
        jobs.append(
            {
                "worker_kind": "curriculum",
                "a3d_cfg_dict": cfg4.to_dict(),
                "init_org_sd_path": str(init_path),
                "arm_label": arm,
                "role": "main",
                "seed": calib_seed,
                "smoke_mode": False,
                "expected_T_ticks": T_life,
                "spec_params": spec_params,
                "caps": None,
                "save_snapshots": True,
                "snapshot_dir": str(CALIB_LIFE_DIR / "snapshots"),
                "log_dir": str(CALIB_LIFE_DIR / "logs" / f"{arm}_s{calib_seed}"),
                "resume_work_dir": str(CALIB_LIFE_DIR / "resume" / f"{arm}_s{calib_seed}"),
                "expected_m_env_sha256": m_sha_p,
                "expected_trial_sha256": t_sha_p,
                "stream_probe_trials": 24,
                "ridge_test_trials": 40,
                "ridge_fit_trials": 24,
                "num_threads": 1,
            }
        )

    ctx = make_spawn_context()
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    raw_path = CALIB_LIFE_DIR / "raw_calib_life.jsonl"
    with open(raw_path, "w", encoding="utf-8") as jf:
        with ctx.Pool(int(args.workers)) as pool:
            for r in pool.imap_unordered(worker_step4_dispatch, jobs, chunksize=1):
                rj = _clean_json(r)
                rows.append(rj)
                jf.write(json.dumps(rj, allow_nan=False) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
                fails = [] if r.get("error") else [k for k, v in row_mechanical_checks_step4(r).items() if not v]
                print(f"[calib-life] done {len(rows)}/4 arm={r.get('arm_label')} err={bool(r.get('error'))} mech_fails={len(fails)} {fails[:4]} pool_wall={time.time()-t0:.1f}s", flush=True)
                if r.get("error"):
                    print(r.get("traceback", "")[-1500:], flush=True)
    pool_wall = time.time() - t0

    if len(rows) != 4 or any(r.get("error") for r in rows):
        raise SystemExit("calib-life had worker errors; inspect raw_calib_life.jsonl")

    mech_all = all(all(row_mechanical_checks_step4(r).values()) for r in rows)
    row_fail_map = {str(r["arm_label"]): [k for k, v in row_mechanical_checks_step4(r).items() if not v] for r in rows if not all(row_mechanical_checks_step4(r).values())}
    logger_zero_drop_ok = all(
        int(r["logging"]["logger_segments_dropped_total"]) == 0
        and int(r["logging"]["logger_records_dropped_oldest_total"]) == 0
        and int(r["logging"]["logger_newline_count"]) == int(r["logging"]["logger_records_written_total"])
        for r in rows
    )

    per_arm = {}
    for r in rows:
        a1_stream = next((float(p["o_ro_diff_hz"]) for p in r["stage_probes"] if p["mapping"] == "A_orig" and int(p["stage_index"]) == 0), 0.0)
        per_arm[str(r["arm_label"])] = {
            "mean_e_rate_overall": float(r["life"]["mean_e_rate_overall"]),
            "stage1_A_orig_o_ro_stream_hz": a1_stream,
            "stages_with_positive_mean_late10_for_single_seed": int(sum(1 for st in r["stages"] if float(st["life_o_anticip_last10_diff_hz"]) > 0.0)),
            "s1_reversal_last10_minus_first10_hz": float(r["stages"][1]["life_o_anticip_last10_diff_hz"]) - float(r["stages"][1]["life_o_anticip_first10_diff_hz"]),
            "n_episodic_resets": int(r["life"]["n_episodic_resets"]),
            "synapses_created_total": int(r["structure"]["synapses_created_total"]),
            "synapses_pruned_total": int(r["structure"]["synapses_pruned_total"]),
            "logger_records_written_total": int(r["logging"]["logger_records_written_total"]),
            "logger_segments_dropped_total": int(r["logging"]["logger_segments_dropped_total"]),
            "mechanical_checks_all_pass": bool(all(row_mechanical_checks_step4(r).values())),
            "derived_summary_subset": {
                k: r["derived"][k]
                for k in ("A_forgetting_drop", "B_end_life_ro_diff", "adapt_o_anticip_overall_censoring_fraction", "ft_repeat_A_cycle2_minus_cycle1_first10")
            },
        }

    # Advisory plausibility flags (single calib seed, not official gate; reported verbatim).
    wps_arm = per_arm["weight_plus_structure"]
    plausibility = {
        "s1_A_learned_on_wps_vs_nl": bool(wps_arm["stage1_A_orig_o_ro_stream_hz"] > per_arm["no_learning"]["stage1_A_orig_o_ro_stream_hz"]),
        "wps_late10_positive_in_at_least_half_stages": bool(int(wps_arm["stages_with_positive_mean_late10_for_single_seed"]) >= (int(spec_params["n_stages"]) // 2)),
        "wps_s1_reversal_improvement_positive": bool(float(wps_arm["s1_reversal_last10_minus_first10_hz"]) > 0.0),
    }

    sanity = {
        "calib_seed": calib_seed,
        "pool_wall_time_sec": float(pool_wall),
        "code_version": str(rows[0]["code_version"]),
        "spec_params_sha256": curriculum_spec_sha256(spec_params),
        "n_rows": len(rows),
        "row_mechanical_all_pass": bool(mech_all),
        "row_mechanical_failures": row_fail_map,
        "logger_zero_drop_calib_ok": bool(logger_zero_drop_ok),
        "advisory_plausibility_flags": plausibility,
        "per_arm": per_arm,
        "raw_jsonl_path_gitignored": str(raw_path.relative_to(ROOT)),
        "note": "Single calib seed advisory pre-check; never used to compute official gate thresholds. Logger 0-drop MUST hold before official run (else adjust event_log_max_files pre-official and re-run).",
    }

    adjustments = list(lock_doc.get("calib_adjustments", []))
    adjustments.append(
        {
            "round_index": len(adjustments),
            "spec_params_sha256": curriculum_spec_sha256(spec_params),
            "spec_params": dict(spec_params),
            "logger_zero_drop_calib_ok": bool(logger_zero_drop_ok),
            "row_mechanical_all_pass": bool(mech_all),
            "advisory_plausibility_flags": plausibility,
            "reason": "calib-life evaluation at current locked spec before official Pool",
        }
    )
    new_lock = make_curriculum_lock_doc(
        spec_params,
        bool(lock_doc["sequence_variant_used"]),
        cfg4.config_sha256(),
        list(lock_doc["expected_seeds"]),
        lock_doc["sequence_calib_decision"],
        calib_life_sanity=sanity,
        calib_adjustments=adjustments,
    )
    _atomic_write_json(LOCK_JSON, new_lock)
    _atomic_write_json(CALIB_LIFE_DIR / "calib_life_summary.json", sanity)
    print(json.dumps({
        "logger_zero_drop_calib_ok": logger_zero_drop_ok,
        "row_mechanical_all_pass": mech_all,
        "row_mechanical_failures": row_fail_map,
        "advisory_plausibility_flags": plausibility,
        "pool_wall_time_sec": round(pool_wall, 1),
        "per_arm_rates": {k: round(v["mean_e_rate_overall"], 3) for k, v in per_arm.items()},
    }, indent=2), flush=True)
    if not logger_zero_drop_ok:
        raise SystemExit(2)
    return sanity


# ------------------------------------------------------------------ revA calib probes (A3b pre-official check)


def part_rev_calib(args: argparse.Namespace) -> dict[str, Any]:
    allow_dirty = bool(args.allow_dirty)
    gs = _enforce_clean_and_pushed(allow_dirty, require_origin_sync=not allow_dirty)
    cfg4 = _load_cfg4()
    if not LOCK_JSON.exists() or not SEQ_CALIB_JSON.exists():
        raise SystemExit("Require committed seq_calib and lock JSONs before rev-calib.")
    _assert_git_tracked_clean([LOCK_JSON, SEQ_CALIB_JSON, STEP4_YAML])
    lock_doc = json.loads(LOCK_JSON.read_text(encoding="utf-8"))
    spec_params = dict(lock_doc["spec_params"])
    if str(lock_doc["config_sha256"]) != cfg4.config_sha256():
        raise SystemExit("Lock config_sha256 stale vs Step 4 YAML; update lock before rev-calib.")

    topo = _load_canonical_topo(cfg4)
    cal_seeds = [int(s) for s in A3D_CALIB_SEEDS[:2]]
    rev_dir = S4_DIR / "rev_calib"
    rev_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in cal_seeds:
        init_p = str(_ensure_init_org_sd(cfg4, s, topo, "revcalib", rev_dir / "init"))
        for arm in ("weight_plus_structure", "no_learning"):
            jobs.append(
                {
                    "worker_kind": "rev_calib",
                    "a3d_cfg_dict": cfg4.to_dict(),
                    "spec_params": spec_params,
                    "init_org_sd_path": init_p,
                    "seed": s,
                    "arm_label": arm,
                    "stream_probe_trials": 24,
                    "num_threads": 1,
                }
            )
    prior_rev_doc = None
    prior_rev_sha = None
    if REV_CALIB_JSON.exists():
        prior_rev_sha = sha256_file(REV_CALIB_JSON)
        prior_rev_doc = json.loads(REV_CALIB_JSON.read_text(encoding="utf-8"))
    ctx = make_spawn_context()
    raw: list[dict[str, Any]] = []
    t0 = time.time()
    with ctx.Pool(int(args.calib_workers)) as pool:
        for r in pool.imap_unordered(worker_step4_dispatch, jobs, chunksize=1):
            raw.append(_clean_json(r))
            print(f"[rev-calib] done {len(raw)}/{len(jobs)} seed={r.get('seed')} arm={r.get('arm_label', '')} err={bool(r.get('error'))} wall={time.time()-t0:.1f}s", flush=True)
            if r.get("error"):
                print(r.get("traceback", "")[-1200:], flush=True)
    pool_wall = time.time() - t0
    if any(r.get("error") for r in raw) or len(raw) != len(jobs):
        raise SystemExit("rev-calib workers failed")

    per_seed, summary = summarize_rev_calib_rows(raw, cal_seeds, spec_params)
    assert _contains_forbidden(summary) is None
    doc = {
        "artifact": "mc_a3d_step4_rev_calib",
        "step": 4,
        "is_official": False,
        "calib_artifact": True,
        "seeds_used": [int(r["seed"]) for r in per_seed],
        "life_seeds_untouched": bool(set(r["seed"] for r in per_seed).isdisjoint(set(A3D_LIFE_SEEDS))),
        "rev_calib_mode": "A3c_A_orig_reversal_DiD_drop",
        "summary": summary,
        "superseded_label_mirror_attempt_1": (
            {
                "git_head": prior_rev_doc.get("git_head"),
                "pool_code_versions": prior_rev_doc.get("pool_code_versions"),
                "summary": prior_rev_doc.get("summary"),
                "per_seed_combined": prior_rev_doc.get("per_seed_combined"),
                "file_sha256_before_overwrite": prior_rev_sha,
                "reason": "A3b revA label-mirror probe (probe_c_plus_override=1-c_A flips ONLY y_target labels -> revA_o_ro_diff_hz == -A_orig_o_ro_diff_hz exactly, max abs sum = 0.0) superseded pre-official by A3c A_orig reversal difference-in-differences drop. Negative A3b calib proceed check recorded verbatim and never deleted.",
            }
            if isinstance(prior_rev_doc, dict) and "mean_gain_positive_at_all_revA_stages" in (prior_rev_doc.get("summary") or {})
            else (prior_rev_doc.get("superseded_label_mirror_attempt_1") if isinstance(prior_rev_doc, dict) else None)
        ),
        "raw_rev_calib_rows": raw,
        "per_seed_combined": per_seed,
        "pool_wall_time_sec": float(pool_wall),
        "pool_code_versions": sorted({str(r.get("code_version")) for r in raw}),
        "git_head": gs["head_sha"],
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "bptt_horizon_ms": 0.0,
        "r1_structural_birth_admission_used_as_evidence": False,
    }
    assert not _contains_forbidden(doc)
    _atomic_write_json(REV_CALIB_JSON, doc)
    print(json.dumps({"wrote": str(REV_CALIB_JSON), "summary": summary, "pool_wall_time_sec": round(pool_wall, 1)}, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ official run


def part_run(args: argparse.Namespace) -> dict[str, Any]:
    allow_dirty = bool(args.allow_dirty)
    gs = _enforce_clean_and_pushed(allow_dirty, require_origin_sync=not allow_dirty)
    cfg4 = _load_cfg4()
    is_official = not allow_dirty and Path(str(args.out_json)).resolve() == OFFICIAL_JSON.resolve()
    if is_official and OFFICIAL_JSON.exists():
        raise SystemExit(f"Official Step 4 JSON {OFFICIAL_JSON} already exists and is immutable.")
    if not is_official:
        out_p = Path(str(args.out_json)).resolve()
        if not str(out_p).startswith(str((ROOT / "results").resolve())):
            raise SystemExit("Non-official --out-json must be inside gitignored results/")

    _assert_git_tracked_clean([LOCK_JSON, SEQ_CALIB_JSON, STEP4_YAML])
    lock_doc = json.loads(LOCK_JSON.read_text(encoding="utf-8"))
    calib_doc = json.loads(SEQ_CALIB_JSON.read_text(encoding="utf-8"))
    rev_calib_doc = json.loads(REV_CALIB_JSON.read_text(encoding="utf-8")) if REV_CALIB_JSON.exists() else None
    spec_params = dict(lock_doc["spec_params"])

    if curriculum_spec_sha256(spec_params) != str(lock_doc["curriculum_spec_sha256"]):
        raise SystemExit("Lock curriculum_spec_sha256 mismatch with spec_params")
    if str(lock_doc["config_sha256"]) != cfg4.config_sha256():
        raise SystemExit("Lock config_sha256 mismatch with Step 4 YAML")
    seq_dec_now = decide_sequence_variant(calib_doc["l0_records"], calib_doc["l1_records"])
    if bool(seq_dec_now["sequence_variant_used"]) != bool(lock_doc["sequence_variant_used"]) or str(spec_params["variant"]) != str(seq_dec_now["variant"]):
        raise SystemExit("Lock sequence variant inconsistent with pure seq-calib decision rule")
    if (
        not isinstance(lock_doc.get("calib_life_sanity"), dict)
        or not bool(lock_doc["calib_life_sanity"].get("logger_zero_drop_calib_ok"))
        or not bool(lock_doc["calib_life_sanity"].get("row_mechanical_all_pass"))
    ):
        raise SystemExit("calib-life logger zero-drop and row mechanical sanity must pass and be committed in lock before official run")

    topo = _load_canonical_topo(cfg4)
    seeds = [int(s) for s in A3D_LIFE_SEEDS]
    init_paths = {s: str(_ensure_init_org_sd(cfg4, s, topo, "step4official", S4_DIR / "init_snapshots")) for s in seeds}
    T_life = curriculum_total_ticks(spec_params, 120)

    # Clean official snapshot output directory before Pool so snapshot_index matches current run only.
    if OFF_SNAP_DIR.exists():
        shutil.rmtree(OFF_SNAP_DIR)
    OFF_SNAP_DIR.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    arm_order = ("weight_plus_structure", "episodic_reset", "weight_only", "no_learning")
    for arm in arm_order:
        for s in seeds:
            m_sha_p, t_sha_p = _expected_shas_for_init(cfg4, Path(init_paths[s]), spec_params)
            jobs.append(
                {
                    "worker_kind": "curriculum",
                    "a3d_cfg_dict": cfg4.to_dict(),
                    "init_org_sd_path": init_paths[s],
                    "arm_label": arm,
                    "role": "main",
                    "seed": int(s),
                    "smoke_mode": False,
                    "expected_T_ticks": T_life,
                    "spec_params": spec_params,
                    "caps": None,
                    "save_snapshots": True,
                    "snapshot_dir": str(OFF_SNAP_DIR),
                    "log_dir": str(OFF_LOG_DIR / f"{arm}_s{int(s)}"),
                    "resume_work_dir": str(S4_DIR / "resume" / f"{arm}_s{int(s)}"),
                    "expected_m_env_sha256": m_sha_p,
                    "expected_trial_sha256": t_sha_p,
                    "stream_probe_trials": 24,
                    "ridge_test_trials": 40,
                    "ridge_fit_trials": 24,
                    "num_threads": 1,
                }
            )

    raw_path = S4_DIR / "raw_results.jsonl"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    ctx = make_spawn_context()
    with open(raw_path, "w", encoding="utf-8") as jf:
        with ctx.Pool(int(args.workers)) as pool:
            for r in pool.imap_unordered(worker_step4_dispatch, jobs, chunksize=1):
                rj = _clean_json(r)
                rows.append(rj)
                jf.write(json.dumps(rj, allow_nan=False) + "\n")
                jf.flush()
                os.fsync(jf.fileno())
                fails = [] if r.get("error") else [k for k, v in row_mechanical_checks_step4(r).items() if not v]
                print(
                    f"[s4 run] done {len(rows)}/{len(jobs)} arm={r.get('arm_label')} seed={r.get('seed')} err={bool(r.get('error'))} "
                    f"mech_fails={len(fails)} {fails[:3]} E={r.get('structure', {}).get('E_end')} wall_pool={time.time()-t0:.1f}s",
                    flush=True,
                )
                if r.get("error"):
                    print(r.get("traceback", "")[-1200:], flush=True)
    pool_wall = time.time() - t0

    gs_end = _git_state()
    pcvs = sorted({str(r.get("code_version")) for r in rows})
    part_done = {
        "smoke_mode": False,
        "is_official": bool(is_official),
        "pool_code_versions": pcvs,
        "pool_wall_time_sec": float(pool_wall),
        "git_head_at_pool": gs["head_sha"],
        "git_head_after_pool": gs_end["head_sha"],
        "clean_working_tree_at_pool": bool(gs["clean_working_tree"] and gs_end["clean_working_tree"] and gs["head_sha"] == gs_end["head_sha"]),
        "raw_jsonl_path": str(raw_path.relative_to(ROOT)),
        "raw_jsonl_sha256": sha256_file(raw_path),
        "raw_row_count": len(rows),
        "expected_seeds": seeds,
        "expected_cfg_sha": cfg4.config_sha256(),
        "yaml_config_sha256_actual": cfg4.config_sha256(),
        "curriculum_spec_sha256": str(lock_doc["curriculum_spec_sha256"]),
        "period_ticks": 120,
        "input_json_sha256": {
            "lock": sha256_file(LOCK_JSON),
            "seq_calib": sha256_file(SEQ_CALIB_JSON),
            "yaml": sha256_file(STEP4_YAML),
            "rev_calib": (sha256_file(REV_CALIB_JSON) if REV_CALIB_JSON.exists() else None),
        },
        "rev_calib_summary": (rev_calib_doc.get("summary") if isinstance(rev_calib_doc, dict) else None),
        "rows_error_count": sum(1 for r in rows if r.get("error")),
        "rows_mech_fail_count": sum(1 for r in rows if r.get("error") or not all(row_mechanical_checks_step4(r).values())),
    }
    _atomic_write_json(S4_DIR / "part_run_done.json", part_done)
    print(json.dumps({k: part_done[k] for k in ("pool_wall_time_sec", "pool_code_versions", "clean_working_tree_at_pool", "rows_error_count", "rows_mech_fail_count", "raw_jsonl_sha256")}, indent=2), flush=True)
    return part_done


# ------------------------------------------------------------------ live curriculum viewer E2E


def part_viewer(args: argparse.Namespace) -> dict[str, Any]:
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
        "--config", str(STEP4_YAML),
        "--curriculum-lock", str(LOCK_JSON),
        "--port", str(port),
        "--speed", "4000.0",
        "--condition", "weight_plus_structure",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    tmpdir = tempfile.mkdtemp(prefix="ncalive_a3d_step4_viewer_")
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
    t_start = time.time()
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
        check("serve-a3d healthy with Step 4 YAML and --curriculum-lock", ready, f"poll={srv.poll()}")
        if not ready:
            raise RuntimeError("serve-a3d failed to become healthy: " + Path(srv_err_f.name).read_text(encoding="utf-8", errors="replace")[-1500:])

        snap0 = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false&max_edges=100")
        st0 = http_get_json(f"http://127.0.0.1:{port}/api/status")
        m0 = st0.get("metrics", {})
        cp0 = str(m0.get("curriculum_phase", ""))
        check(
            "Initial server stage is s0_assoc_A_c1 in metrics.curriculum_phase and scaffold synapses present",
            cp0 == "s0_assoc_A_c1" and int(m0.get("synapse_count", 0)) > 0 and int(snap0.get("synapses_revision", 0)) == 0,
            f"curriculum_phase={cp0} step={st0.get('step')} E={m0.get('synapse_count')}",
        )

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
                        mm = obj.get("metrics") or {}
                        delta_meta.append(
                            {
                                "step": int(obj.get("step", 0)),
                                "synapses_revision": int(obj.get("synapses_revision", 0)),
                                "curriculum_phase": mm.get("curriculum_phase"),
                                "n_created": len(obj.get("created_edges") or []),
                                "n_pruned": len(obj.get("pruned_edges") or []),
                            }
                        )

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
        drain(1.5)

        cb_vis = js("!document.getElementById('curriculum-badge').classList.contains('hidden')")
        cb0 = str(js("document.getElementById('curriculum-badge').textContent") or "")
        store_cp0 = str(js("window.ncaliveBrain.store.metrics ? window.ncaliveBrain.store.metrics.curriculum_phase : ''") or "")
        struct_ui_on = js("document.getElementById('chk-structural') ? document.getElementById('chk-structural').checked : false")
        check(
            "Viewer #curriculum-badge visible showing initial stage s0_assoc_A_c1 before Play and structural checkbox on",
            bool(cb_vis and "s0_assoc_A_c1" in cb0 and store_cp0 == "s0_assoc_A_c1" and struct_ui_on is True),
            f"badge='{cb0}' store_cp='{store_cp0}' struct_chk={struct_ui_on}",
        )

        lock_doc_local = json.loads(LOCK_JSON.read_text(encoding="utf-8"))
        stage0_ticks = int(lock_doc_local["spec_params"]["stage_trials"]) * 120
        target_step = stage0_ticks + 500

        js("document.getElementById('btn-play').click()")
        t_play0 = time.time()
        while time.time() - t_play0 < 180.0:
            drain(0.5)
            stp = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
            if stp >= target_step:
                break
        http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "pause"})
        drain(2.0)
        st_end = http_get_json(f"http://127.0.0.1:{port}/api/status")
        step_end = int(st_end["step"])
        drain(1.0)

        cp_names_seen = sorted({str(d["curriculum_phase"]) for d in delta_meta if d.get("curriculum_phase")})
        revs = [d["synapses_revision"] for d in delta_meta]
        steps = [d["step"] for d in delta_meta]
        mono_steps = bool(steps and all(steps[i] <= steps[i + 1] for i in range(len(steps) - 1)))
        cb_end = str(js("document.getElementById('curriculum-badge').textContent") or "")
        store_cp_end = str(js("window.ncaliveBrain.store.metrics.curriculum_phase") or "")

        check(
            "Live life advances monotonically past first stage boundary without reset and rewire revision increases",
            bool(step_end >= target_step and not st_end.get("running") and mono_steps and revs and max(revs) > int(snap0.get("synapses_revision", 0))),
            f"step_end={step_end} target={target_step} max_rev={max(revs) if revs else None}",
        )
        check(
            "Browser WS delta stream carried multiple distinct curriculum_phase stage names across transition",
            bool("s0_assoc_A_c1" in cp_names_seen and "s1_reverse_A_c1" in cp_names_seen and len(cp_names_seen) >= 2),
            f"phases_seen={cp_names_seen} n_deltas={len(delta_meta)}",
        )
        check(
            "Paused viewer #curriculum-badge and store metrics.curriculum_phase show current later stage s1_reverse_A_c1",
            bool("s1_reverse_A_c1" in cb_end and store_cp_end == "s1_reverse_A_c1" and str(st_end.get("metrics", {}).get("curriculum_phase", "")) == "s1_reverse_A_c1"),
            f"badge='{cb_end}' store_cp='{store_cp_end}' srv_cp='{st_end.get('metrics', {}).get('curriculum_phase')}'",
        )

        res_img = send_cmd("Page.captureScreenshot", {"format": "png"})
        png_bytes = base64.b64decode(res_img["data"])
        screenshot_path.write_bytes(png_bytes)
        check("Live screenshot saved after curriculum transition", len(png_bytes) > 10_000, f"bytes={len(png_bytes)}")
        check("Zero uncaught JavaScript exceptions during curriculum viewer run", len(exceptions) == 0, str(exceptions[:3]))
        check("Zero browser console.error messages during curriculum viewer run", len(console_errors) == 0, str(console_errors[:3]))

        extra_info = {
            "step_start": int(st0.get("step", 0)),
            "step_end": step_end,
            "stage0_name_initial": cp0,
            "curriculum_phases_in_ws_deltas": cp_names_seen,
            "n_ws_delta_frames": len(delta_meta),
            "syn_rev_max_observed": max(revs) if revs else 0,
            "badge_initial": cb0,
            "badge_end": cb_end,
            "n_js_exceptions": len(exceptions),
            "n_console_errors": len(console_errors),
            "lock_file_sha256_at_viewer_run": sha256_file(LOCK_JSON),
        }
    except Exception as exc:
        check("Curriculum viewer E2E completed without exception", False, f"{type(exc).__name__}: {exc}")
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
    checks.append({"name": "Server subprocess terminated cleanly", "passed": bool(srv_dead), "detail": f"srv_poll={srv.poll()}"})
    checks.append({"name": "Chrome subprocess terminated cleanly", "passed": bool(chrome_dead), "detail": f"chrome_poll={chrome.poll() if chrome else None}"})
    all_passed = bool(checks and all(c["passed"] for c in checks))

    doc = {
        "artifact": "mc_a3d_step4_viewer_curriculum",
        "step": 4,
        "is_official": True,
        "all_passed": all_passed,
        "checks": checks,
        "passed": int(sum(1 for c in checks if c["passed"])),
        "total_checks": len(checks),
        "uncaught_js_exceptions": exceptions,
        "console_errors": console_errors,
        "screenshot_path_gitignored": str(screenshot_path),
        "extra_info": extra_info,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "wall_time_sec": float(time.time() - t_start),
    }
    assert not _contains_forbidden(doc)
    _atomic_write_json(out_json, doc)
    print(f"A3D Step 4 curriculum viewer summary: {doc['passed']}/{doc['total_checks']} checks passed -> {out_json}", flush=True)
    if not all_passed:
        raise SystemExit(1)
    return doc


# ------------------------------------------------------------------ assemble (zero re-simulation)


def part_assemble(args: argparse.Namespace) -> dict[str, Any]:
    part_done = json.loads(Path(str(args.part_done)).read_text(encoding="utf-8"))
    raw_path = Path(str(part_done["raw_jsonl_path"]))
    if not raw_path.is_absolute():
        raw_path = ROOT / raw_path
    raw_sha = sha256_file(raw_path)
    if raw_sha != str(part_done["raw_jsonl_sha256"]):
        raise SystemExit(f"raw_results SHA mismatch: {raw_sha} != {part_done['raw_jsonl_sha256']}")
    raw_rows = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(raw_rows) != int(part_done["raw_row_count"]):
        raise SystemExit(f"raw row count {len(raw_rows)} != recorded {part_done['raw_row_count']}")

    lock_sha_now = sha256_file(LOCK_JSON)
    calib_sha_now = sha256_file(SEQ_CALIB_JSON)
    yaml_sha_now = sha256_file(STEP4_YAML)
    recorded_in = part_done.get("input_json_sha256", {})
    rev_sha_now = (sha256_file(REV_CALIB_JSON) if REV_CALIB_JSON.exists() else None)
    if recorded_in and (
        lock_sha_now != recorded_in.get("lock") or calib_sha_now != recorded_in.get("seq_calib") or yaml_sha_now != recorded_in.get("yaml")
        or rev_sha_now != recorded_in.get("rev_calib")
    ):
        raise SystemExit("Lock/calib/YAML/rev_calib SHA changed since official Pool run; refusing to assemble mixed-input result.")

    viewer_block = json.loads(Path(str(args.viewer_json)).read_text(encoding="utf-8"))
    calib_doc = json.loads(SEQ_CALIB_JSON.read_text(encoding="utf-8"))
    lock_doc = json.loads(LOCK_JSON.read_text(encoding="utf-8"))

    # Verify snapshots exist and file SHA matches recorded snapshot_index across rows.
    snap_entries = [e for r in raw_rows for e in r.get("snapshot_index", [])]
    snaps_ok = bool(snap_entries) and all(
        Path(str(e["path"])).exists() and sha256_file(Path(str(e["path"]))) == str(e["file_sha256"])
        for e in snap_entries
    )

    run_meta = dict(part_done)
    run_meta["input_json_sha256"] = {
        "lock": lock_sha_now,
        "seq_calib": calib_sha_now,
        "yaml": yaml_sha_now,
        "rev_calib": rev_sha_now,
        "viewer": sha256_file(Path(str(args.viewer_json))),
    }
    run_meta["viewer_json_source"] = str(args.viewer_json)
    run_meta["rev_calib_summary"] = part_done.get("rev_calib_summary")
    is_official = bool(part_done.get("is_official", True)) and not bool(part_done.get("smoke_mode", False))
    run_meta["is_official"] = is_official
    run_meta["r1_admission_evidence_flag_false"] = True

    out_path = Path(str(args.out_json))
    if is_official and out_path.resolve() == OFFICIAL_JSON.resolve():
        if OFFICIAL_JSON.exists() and not args.replace_pre_official:
            raise SystemExit(f"Official JSON {OFFICIAL_JSON} exists and is immutable.")
    else:
        if not str(out_path.resolve()).startswith(str((ROOT / "results").resolve())):
            raise SystemExit("Non-official --out-json must be under gitignored results/")
        run_meta["is_official"] = False

    fz = verify_repo_freezes()
    doc = assemble_step4_summary(
        raw_rows, viewer_block, run_meta, calib_doc, lock_doc,
        bool(fz["all_pins_ok"]), str(code_version()), bool(snaps_ok),
    )
    if is_official and ATTEMPT1_SUMMARY_JSON.exists():
        a1_doc = json.loads(ATTEMPT1_SUMMARY_JSON.read_text(encoding="utf-8"))
        a1_tsh = dict(a1_doc.get("snapshot_physics_tensor_sha256_by_key", {}))
        t2_shas: dict[str, str] = {}
        for e in snap_entries:
            k = f"{e['arm_label']}|{int(e['seed'])}|{int(e['stage_index'])}"
            sd_sp = load_checkpoint_file(str(e["path"]), map_location="cpu")
            t2_shas[k] = snapshot_physics_tensor_sha256(sd_sp)
            del sd_sp
        common_tk = sorted(set(a1_tsh.keys()) & set(t2_shas.keys()))
        n_t_equal = int(sum(1 for k in common_tk if a1_tsh[k] == t2_shas[k]))

        a1_cfg_d = dict(a1_doc.get("a3d_config_dict_at_attempt1", {}))
        cur_cfg_d = A3DConfig.from_yaml(str(STEP4_YAML)).to_dict()
        cfg_diffs = config_leaf_diff_paths(a1_cfg_d, cur_cfg_d) if a1_cfg_d else []

        max_probe_diff = None
        n_probe_comp = 0
        a1_raw_rel = a1_doc.get("raw_results_jsonl_backup_gitignored_path")
        a1_raw_p = (ROOT / str(a1_raw_rel)) if a1_raw_rel else None
        if a1_raw_p is not None and a1_raw_p.exists():
            a1_rows_map = {}
            for line in a1_raw_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r1 = json.loads(line)
                    if str(r1.get("role")) == "main":
                        a1_rows_map[(str(r1["arm_label"]), int(r1["seed"]))] = r1
            diffs_p: list[float] = []
            for r2 in raw_rows:
                if str(r2.get("role")) != "main" or "stage_probes" not in r2:
                    continue
                r1 = a1_rows_map.get((str(r2["arm_label"]), int(r2["seed"])))
                if r1 is None:
                    continue
                p1_sp = {(str(p["mapping"]), int(p["stage_index"])): float(p["o_ro_diff_hz"]) for p in r1["stage_probes"]}
                for p2 in r2["stage_probes"]:
                    k_p = (str(p2["mapping"]), int(p2["stage_index"]))
                    if k_p in p1_sp:
                        diffs_p.append(abs(float(p2["o_ro_diff_hz"]) - p1_sp[k_p]))
                        n_probe_comp += 1
                p1_rp = {(str(p["mapping"]), int(p["stage_index"])): float(p["ridge_acc"]) for p in r1["ridge_probes"]}
                for p2 in r2["ridge_probes"]:
                    k_p = (str(p2["mapping"]), int(p2["stage_index"]))
                    if k_p in p1_rp:
                        diffs_p.append(abs(float(p2["ridge_acc"]) - p1_rp[k_p]))
                        n_probe_comp += 1
            max_probe_diff = (max(diffs_p) if diffs_p else None)

        cross_block = {
            "attempt1_git_head_at_pool": a1_doc.get("git_head_at_pool"),
            "attempt2_git_head_at_pool": part_done.get("git_head_at_pool"),
            "attempt1_pool_wall_sec": a1_doc.get("pool_wall_time_sec"),
            "attempt2_pool_wall_sec": part_done.get("pool_wall_time_sec"),
            "n_snapshots_compared": int(len(common_tk)),
            "n_snapshot_tensor_sha_equal": n_t_equal,
            "all_72_snapshot_physics_tensors_bitwise_equal": bool(len(common_tk) == 72 and n_t_equal == 72),
            "cross_attempt_probe_max_abs_diff": max_probe_diff,
            "n_probe_values_compared_across_attempts": int(n_probe_comp),
            "probe_values_bitwise_equal_across_attempts": (bool(max_probe_diff is not None and max_probe_diff == 0.0) if max_probe_diff is not None else None),
            "config_leaf_diff_paths_between_attempts": cfg_diffs,
            "only_event_log_max_files_changed_in_config": bool(cfg_diffs == ["runtime.event_log_max_files"]),
        }
        doc["superseded_official_attempt_1_logger_capacity_summary"] = a1_doc
        doc["cross_attempt_1_2_invariance"] = cross_block
        in_map = dict(doc.get("input_json_sha256") or doc.get("assembly_provenance", {}).get("input_json_sha256") or {})
        in_map["attempt1_summary"] = sha256_file(ATTEMPT1_SUMMARY_JSON)
        doc["input_json_sha256"] = dict(in_map)
        doc["assembly_provenance"]["input_json_sha256"] = dict(in_map)
    doc["freeze_verification_summary"] = {
        "all_pins_ok": bool(fz["all_pins_ok"]),
        "n_unique_code_files_pinned": fz.get("n_unique_code_files_pinned"),
        "append_only_prefixes_ok": fz.get("append_only_prefixes_ok"),
    }
    assert not _contains_forbidden(doc)
    _atomic_write_json(out_path, doc)
    print(json.dumps({
        "out_json": str(out_path),
        "is_official": doc["is_official"],
        "step4_mechanical_gate_pass": doc["step4_mechanical_gate_pass"],
        "step4_behavioral_gate_pass": doc["step4_behavioral_gate_pass"],
        "step4_advance_gate_pass": doc["step4_advance_gate_pass"],
        "failed_checks": doc["step4_advance_gate_failed_checks"],
        "per_row_check_failures": doc["step4_per_row_check_failures"],
        "manifests_all_valid": doc["manifests_all_valid"],
        "freeze_all_pins_ok": doc["freeze_all_pins_ok"],
    }, indent=2), flush=True)
    return doc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", required=True, choices=["smoke", "seq-calib", "rev-calib", "calib-life", "run", "viewer", "assemble"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke-workers", type=int, default=2)
    ap.add_argument("--calib-workers", type=int, default=3)
    ap.add_argument("--smoke-n", type=int, default=400)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out-json", default=str(OFFICIAL_JSON))
    ap.add_argument("--part-done", default=str(S4_DIR / "part_run_done.json"))
    ap.add_argument("--viewer-json", default=str(S4_DIR / "viewer_curriculum.json"))
    ap.add_argument("--screenshot", default=str(S4_DIR / "viewer_curriculum.png"))
    ap.add_argument("--startup-timeout", type=float, default=120.0)
    ap.add_argument("--replace-pre-official", action="store_true")
    args = ap.parse_args(argv)

    if args.part == "smoke":
        part_smoke(args)
    elif args.part == "seq-calib":
        part_seq_calib(args)
    elif args.part == "rev-calib":
        part_rev_calib(args)
    elif args.part == "calib-life":
        part_calib_life(args)
    elif args.part == "run":
        part_run(args)
    elif args.part == "viewer":
        part_viewer(args)
    elif args.part == "assemble":
        part_assemble(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
