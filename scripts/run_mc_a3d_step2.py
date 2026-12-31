#!/usr/bin/env python3
"""A3D Step 2 staged runner: fixed 4,000-cell 3D scaffold, A L0/L1 calib & fresh gates, longrun.

Usage (commit & push code before each Pool stage so manifests carry clean commit SHA):
  .venv/bin/python scripts/run_mc_a3d_step2.py --part scaffold
  .venv/bin/python scripts/run_mc_a3d_step2.py --part calib
  .venv/bin/python scripts/run_mc_a3d_step2.py --part gate
  .venv/bin/python scripts/run_mc_a3d_step2.py --part longrun

Official artifacts under `docs/data/` are never overwritten by `gate` or `longrun`, and once the
official gates JSON exists `scaffold` and `calib` official JSONs and frozen YAML are also locked.
Non-official smoke runs must pass `--out-json results/...json` (and `--allow-dirty` for dirty tree).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config
from ncalive_brain.microcircuit.a3d_gates import (
    check_gate_consistency,
    A3D_L0_GRID,
    A3D_L0_N_TEST_TRIALS,
    A3D_L0_N_TRAIN_TRIALS,
    A3D_L1_N_ACQ_TRIALS,
    A3D_L1_N_FIT_TRIALS,
    A3D_L1_N_TEST_TRIALS,
    A3D_MECH_LR_GRID,
    check_ridge_sanity,
    eval_l0_official,
    eval_l1_calib_candidate,
    eval_l1_official,
    select_l0_calib_bundle,
    select_l1_mech_lr,
    summarize_l0_group,
)
from ncalive_brain.microcircuit.a3d_hashes import (
    assert_no_dense_node_pair_tensors,
    canonical_json_sha256,
    sha256_file,
    topology_arrays_sha256,
    verify_repo_freezes,
)
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import (
    A3D_CALIB_SEEDS,
    A3D_GATE_SEEDS,
    A3D_LIFE_SEEDS,
    life_stream_seed,
    validate_a3d_seed_plan,
)
from ncalive_brain.microcircuit.a3d_step2_workers import (
    _validate_reused_l0_rows,
    compare_org_payloads_bitwise,
    worker_step2_dispatch,
)
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import (
    _contains_forbidden,
    build_base_manifest,
    claim_scope_label,
    validate_manifest,
)
from ncalive_brain.microcircuit.state import Topology


SCAFFOLD_JSON = ROOT / "docs/data/mc_a3d_step2_scaffold.json"
CALIB_JSON = ROOT / "docs/data/mc_a3d_step2_calib.json"
GATES_JSON = ROOT / "docs/data/mc_a3d_step2_gates.json"
LONGRUN_JSON = ROOT / "docs/data/mc_a3d_step2_longrun.json"
SCRATCH_DIR = ROOT / "results/mc_a3d/step2"


def _clean_json(obj: Any, path: str = "root") -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"non-finite float at {path}: {f}")
        return f
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 50_000:
            raise ValueError(f"refusing oversized ndarray in summary at {path}: size={obj.size}")
        return _clean_json(obj.tolist(), path)
    if isinstance(obj, torch.Tensor):
        if obj.numel() > 50_000:
            raise ValueError(f"refusing oversized tensor in summary at {path}: shape={tuple(obj.shape)}")
        return _clean_json(obj.detach().cpu().tolist(), path)
    if isinstance(obj, dict):
        return {str(k): _clean_json(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    raise TypeError(f"unsupported JSON type at {path}: {type(obj).__name__}")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _clean_json(obj)
    bad = _contains_forbidden(clean)
    if bad is not None:
        raise ValueError(f"refusing to write forbidden overclaim phrase {bad!r} into {path}")
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _guard_official_or_scratch(out_path: Path, official_default: Path, is_official: bool, replace_pre_official: bool, refuse_after_gates: bool = False) -> None:
    if refuse_after_gates and GATES_JSON.exists():
        raise SystemExit(f"Official gates JSON {GATES_JSON} already exists: scaffold/calib/frozen config are locked and cannot be rewritten.")
    if is_official and out_path.resolve() == official_default.resolve():
        if official_default in (GATES_JSON, LONGRUN_JSON) and out_path.exists():
            raise SystemExit(f"Official artifact {out_path} already exists and is immutable (never overwritten).")
        if official_default in (SCAFFOLD_JSON, CALIB_JSON) and out_path.exists() and not replace_pre_official:
            raise SystemExit(f"Pre-official artifact {out_path} exists; pass --replace-pre-official to intentionally update before gates.")
        return
    res_root = (ROOT / "results").resolve()
    rp = out_path.resolve()
    if not str(rp).startswith(str(res_root) + os.sep):
        raise SystemExit("Non-official --out-json path must be inside gitignored results/ directory")
    if out_path.exists() and not replace_pre_official:
        raise SystemExit(f"Scratch output {out_path} already exists; pass --replace-pre-official to replace scratch file")


def _git_state() -> dict[str, Any]:
    def _go(args: list[str]) -> str:
        return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, check=True).stdout.strip()

    porcelain = _go(["status", "--porcelain"])
    head = _go(["rev-parse", "HEAD"])
    try:
        origin_main = _go(["rev-parse", "origin/main"])
    except Exception:
        origin_main = None
    return {
        "clean_working_tree": len(porcelain) == 0,
        "porcelain_lines": len([l for l in porcelain.splitlines() if l.strip()]),
        "head_sha": head,
        "origin_main_sha": origin_main,
        "head_equals_origin_main": head == origin_main,
        "code_version": code_version(),
    }


def _enforce_git(allow_dirty: bool, require_origin_sync: bool = False) -> dict[str, Any]:
    gs = _git_state()
    if not allow_dirty and not gs["clean_working_tree"]:
        raise SystemExit(f"Working tree has {gs['porcelain_lines']} uncommitted changes; commit (and push) before launching A3D stages. Use --allow-dirty only for non-official scratch runs.")
    if require_origin_sync and not allow_dirty and not gs["head_equals_origin_main"]:
        raise SystemExit(f"HEAD {gs['head_sha']} != origin/main {gs['origin_main_sha']}; push before official gate stage (or --allow-dirty for non-official run).")
    return gs


def _parent_summary_manifest(cfg: A3DConfig, seed: int, comparison_type: str, convergence_evidence: Any, causal_ablation_evidence: Any, extra: dict[str, Any]) -> dict[str, Any]:
    mc_cfg = build_mc_config(cfg, organism_seed=int(seed))
    m = build_base_manifest(
        mc_cfg, None, seed=int(seed), code_version=code_version(), comparison_type=comparison_type,
        convergence_evidence=convergence_evidence, causal_ablation_evidence=causal_ablation_evidence, extra=extra,
    )
    m = validate_manifest(m)
    return m


def _load_topo(path: str | Path) -> Topology:
    sd = torch.load(str(path), map_location="cpu", weights_only=False)
    return Topology.from_state_dict(sd, torch.device("cpu"), torch.float32)


def _ensure_init_org_sd_path(a3d_cfg: A3DConfig, seed: int, topo: Topology, tag: str) -> Path:
    sdir = SCRATCH_DIR / "init_snapshots"
    sdir.mkdir(parents=True, exist_ok=True)
    p = sdir / f"init_{tag}_s{int(seed)}.pt"
    expected_cfg_sha = a3d_cfg.config_sha256()
    if p.exists():
        sd = load_checkpoint_file(str(p), map_location="cpu")
        if sd.get("a3d_config_sha256") == expected_cfg_sha and int(sd["organism_seed"]) == int(seed):
            return p
    mc_cfg = build_mc_config(a3d_cfg, organism_seed=int(seed))
    org = A3DOrganism(a3d_cfg=a3d_cfg, seed=int(seed), mc_cfg=mc_cfg, topology=topo, condition="weight_only", enable_logging=False, major_weight_logging=True)
    sd = org.state_dict()
    org.close_logs()
    save_checkpoint_file(sd, str(p))
    return p


def _run_pool_jobs(jobs: list[dict[str, Any]], workers: int, jsonl_out: Path, label: str) -> list[dict[str, Any]]:
    jsonl_out.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    t0 = time.time()
    ctx = make_spawn_context()
    with open(jsonl_out, "w", encoding="utf-8") as jf:
        with ctx.Pool(int(workers)) as pool:
            for r in pool.imap_unordered(worker_step2_dispatch, jobs, chunksize=1):
                results.append(r)
                jf.write(json.dumps(_clean_json(r), allow_nan=False) + "\n")
                jf.flush()
                print(f"[{label}] completed {len(results)}/{len(jobs)} wall={time.time()-t0:.1f}s tag={r.get('kind')} seed={r.get('seed')} grid={r.get('grid_index')}", flush=True)
    return results


# ------------------------------------------------------------------ scaffold


def part_scaffold(args: argparse.Namespace) -> dict[str, Any]:
    out_path = Path(args.out_json) if args.out_json else SCAFFOLD_JSON
    is_official = out_path.resolve() == SCAFFOLD_JSON.resolve()
    _guard_official_or_scratch(out_path, SCAFFOLD_JSON, is_official, args.replace_pre_official, refuse_after_gates=True)
    gs = _enforce_git(args.allow_dirty, require_origin_sync=False)
    t0 = time.time()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        A3DConfig().save_yaml(cfg_path)
    cfg = A3DConfig.from_yaml(cfg_path)
    cfg.validate()
    mc_cfg = build_mc_config(cfg, organism_seed=int(cfg.scaffold.scaffold_seed))
    topo, meta = build_scaffold_3d(cfg, mc_cfg)

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    topo_path = SCRATCH_DIR / f"topology_scaffold_{cfg.scaffold.scaffold_seed}_{cfg.scaffold.num_cells}.pt"
    save_checkpoint_file(topo.state_dict(), str(topo_path))
    topo_sha = topology_arrays_sha256(topo)

    # Cross-check population layout identity on constructed A3DOrganism (raises internally on mismatch).
    org = A3DOrganism(a3d_cfg=cfg, seed=int(cfg.scaffold.scaffold_seed), mc_cfg=mc_cfg, topology=topo, topology_meta=meta, condition="weight_only", enable_logging=False)
    pop_identity_ok = canonical_json_sha256(
        {"patch_ids": org.task.patch_ids, "readout_ids": [int(x) for x in org.task.readout_ids.tolist()], "readout_ids_alt": [int(x) for x in org.task.readout_ids_alt.tolist()]}
    ) == meta["population_layout_sha256"]

    assert_no_dense_node_pair_tensors(org.engine.state.state_dict(), int(cfg.scaffold.num_cells), "state_dict")
    assert_no_dense_node_pair_tensors({k: getattr(topo, k) for k in ("positions", "group_ptr", "group_pad", "dst_pad", "dst_offsets")}, int(cfg.scaffold.num_cells), "topo")
    dense_audit_ok = True

    checks = {
        "N_is_4000_default": int(cfg.scaffold.num_cells) == 4000,
        "all_positions_inside_volume": bool(meta["all_positions_inside_volume"]),
        "non_integer_position_fraction_is_1": bool(meta["non_integer_position_fraction"] == 1.0),
        "all_6_regions_ge_min_region_cells": bool(meta["all_regions_ge_min_region_cells"]),
        "sens_vis2_outp_exc_ge_250": bool(meta["key_regions_exc_ge_250"]),
        "all_prototype_centers_inside_volume": bool(meta["all_region_prototype_centers_inside_volume"]),
        "no_duplicate_edges": bool(meta["no_duplicate_edges"]),
        "no_autapses": bool(meta["no_autapses"]),
        "forbidden_projection_edges_zero": int(meta["forbidden_projection_edges_present"]) == 0,
        "degree_and_wiring_caps_respected": (
            int(meta["in_degree_max"]) <= int(cfg.scaffold.max_in_degree)
            and int(meta["out_degree_max"]) <= int(cfg.scaffold.max_out_degree)
            and int(meta["E"]) <= int(cfg.scaffold.max_synapses)
            and float(meta["total_wiring_length_um"]) <= float(cfg.scaffold.max_total_wiring_length_um) + 1e-6
        ),
        "sensory_readout_prior_all_present": bool(meta["sensory_readout_prior_all_present_in_topology"]),
        "population_layout_matches_task": bool(pop_identity_ok),
        "delays_span_ge_2_values_and_correlate_length": len(meta["delay_ticks_distinct_values"]) >= 2 and float(meta["delay_length_pearson_r"]) > 0.5,
        "max_possible_delay_lt_ring_L": bool(meta["max_possible_delay_lt_ring_L"]),
        "geometric_graph_distinct_from_synaptic_graph": not bool(meta["geometric_edges_equal_synaptic_edges"]),
        "spatial_index_rebuilt_once": int(meta["spatial_index_rebuild_count"]) == 1,
        "mechanisms_all_false": bool(meta["topology_mechanisms_all_false"]),
        "K_latent_is_0": int(meta["K_latent"]) == 0,
        "no_dense_node_pair_tensors": dense_audit_ok,
    }
    fz = verify_repo_freezes(ROOT)
    checks["repo_freeze_pins_ok"] = bool(fz["all_pins_ok"] and fz["expected_19_code_files_pinned"])

    manifest = _parent_summary_manifest(
        cfg, int(cfg.scaffold.scaffold_seed), "unmatched_prediction",
        convergence_evidence="not_applicable_scaffold_construction_only (L0/L1 gates reported separately)",
        causal_ablation_evidence="not_applicable_scaffold_construction_only",
        extra={
            "bptt_horizon_ms": 0.0,
            "config_sha256": cfg.config_sha256(),
            "topology_sha256": topo_sha,
            "scaffold_stage_pass": bool(all(checks.values())),
        },
    )
    out = {
        "artifact": "mc_a3d_step2_scaffold",
        "is_official": bool(is_official and not args.allow_dirty),
        "stage_pass": bool(all(checks.values())),
        "checks": checks,
        "a3d_config_dict": cfg.to_dict(),
        "config_sha256": cfg.config_sha256(),
        "scaffold_section_sha256": canonical_json_sha256(cfg.to_dict()["scaffold"]),
        "mc_cfg_sha256": canonical_json_sha256(mc_cfg.to_dict()),
        "topology_sha256": topo_sha,
        "topology_cache_path": str(topo_path.relative_to(ROOT)),
        "topology_cache_exists": topo_path.exists(),
        "scaffold_meta": meta,
        "freeze_verification": fz,
        "seed_plan_validation": validate_a3d_seed_plan(),
        "git_state": gs,
        "manifests": [manifest],
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_time_sec": time.time() - t0,
    }
    _atomic_write_json(out_path, out)
    org.close_logs()
    print(f"[scaffold] wrote {out_path} stage_pass={out['stage_pass']} E={meta['E']} config_sha={cfg.config_sha256()[:12]} wall={out['wall_time_sec']:.1f}s", flush=True)
    return out


# ------------------------------------------------------------------ calib


def _load_scaffold_and_topo(cfg: A3DConfig, scaffold_json_path: Path) -> tuple[dict[str, Any], Topology, Path]:
    if not scaffold_json_path.exists():
        raise SystemExit(f"Scaffold JSON missing: {scaffold_json_path}; run --part scaffold first")
    sj = json.loads(scaffold_json_path.read_text(encoding="utf-8"))
    if canonical_json_sha256(cfg.to_dict()["scaffold"]) != sj["scaffold_section_sha256"]:
        raise SystemExit("Current config scaffold section differs from committed scaffold JSON; scaffold is fixed.")
    topo_path = ROOT / sj["topology_cache_path"]
    if not topo_path.exists():
        mc_cfg = build_mc_config(cfg, organism_seed=int(cfg.scaffold.scaffold_seed))
        topo, _ = build_scaffold_3d(cfg, mc_cfg)
        save_checkpoint_file(topo.state_dict(), str(topo_path))
    else:
        topo = _load_topo(topo_path)
    got_sha = topology_arrays_sha256(topo)
    if got_sha != sj["topology_sha256"]:
        raise SystemExit(f"Cached topology SHA {got_sha} != scaffold JSON SHA {sj['topology_sha256']}")
    return sj, topo, topo_path


def part_calib(args: argparse.Namespace) -> dict[str, Any]:
    out_path = Path(args.out_json) if args.out_json else CALIB_JSON
    is_official = out_path.resolve() == CALIB_JSON.resolve()
    _guard_official_or_scratch(out_path, CALIB_JSON, is_official, args.replace_pre_official, refuse_after_gates=True)
    gs = _enforce_git(args.allow_dirty, require_origin_sync=False)
    t0 = time.time()

    cfg = A3DConfig.from_yaml(args.config)
    cfg.validate()
    _, topo, topo_path = _load_scaffold_and_topo(cfg, SCAFFOLD_JSON)
    seed_plan_ok = bool(set(A3D_CALIB_SEEDS).isdisjoint(set(A3D_GATE_SEEDS)))
    if not seed_plan_ok:
        raise SystemExit("Calib and gate seed sets overlap (seed plan violation)")

    init_paths = {int(s): _ensure_init_org_sd_path(cfg, int(s), topo, f"calibbase_{cfg.config_sha256()[:10]}") for s in A3D_CALIB_SEEDS}

    l0_jobs: list[dict[str, Any]] = []
    for g in A3D_L0_GRID:
        gi = int(g["grid_index"])
        cfg_g = cfg.with_task_updates({"cue_amplitude": float(g["cue_amplitude"]), "readout_tonic_conductance": float(g["readout_tonic_conductance"])})
        for s in A3D_CALIB_SEEDS:
            l0_jobs.append(
                {
                    "kind": "l0_calib", "dispatch": "l0_calib", "stage": "l0_calib", "grid_index": gi,
                    "seed": int(s), "a3d_cfg_dict": cfg_g.to_dict(), "topo_path": str(topo_path),
                    "n_train_trials": A3D_L0_N_TRAIN_TRIALS, "n_test_trials": A3D_L0_N_TEST_TRIALS,
                    "test_stream_seed": 777, "alpha": 10.0, "num_threads": 1,
                }
            )
    l0_jsonl_path = SCRATCH_DIR / "calib_l0_results.jsonl"
    l0_jobs_validated = []
    for j in l0_jobs:
        jj = dict(j)
        jj["cfg_sha256_expected"] = canonical_json_sha256(j["a3d_cfg_dict"])
        l0_jobs_validated.append(jj)
    topo_sha_now = topology_arrays_sha256(topo)
    reused_l0 = bool(args.reuse_l0)
    if args.reuse_l0:
        if not l0_jsonl_path.exists():
            raise SystemExit(f"--reuse-l0 requested but {l0_jsonl_path} missing")
        l0_raw = [json.loads(line) for line in l0_jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        try:
            _validate_reused_l0_rows(l0_raw, l0_jobs_validated, topo_sha_now)
        except ValueError as exc:
            raise SystemExit(f"--reuse-l0 validation failed: {exc}")
        l0_raw = list(l0_raw)
    else:
        l0_raw = _run_pool_jobs(l0_jobs, args.workers, l0_jsonl_path, "calib_l0")

    l0_groups: list[dict[str, Any]] = []
    for g in A3D_L0_GRID:
        gi = int(g["grid_index"])
        rows = sorted([r for r in l0_raw if int(r["grid_index"]) == gi], key=lambda r: int(r["seed"]))
        gs_sum = summarize_l0_group(rows)
        l0_groups.append(
            {
                "grid_index": gi,
                "cue_amplitude": float(g["cue_amplitude"]),
                "readout_tonic_conductance": float(g["readout_tonic_conductance"]),
                **gs_sum,
            }
        )
    best_l0 = select_l0_calib_bundle(l0_groups)

    l1_base_cfg = cfg.with_task_updates(
        {"cue_amplitude": float(best_l0["cue_amplitude"]), "readout_tonic_conductance": float(best_l0["readout_tonic_conductance"])}
    )
    l1_jobs: list[dict[str, Any]] = []
    for mi, lr in enumerate(A3D_MECH_LR_GRID):
        cfg_lr = l1_base_cfg.with_task_updates({"mech_lr": float(lr)})
        for s in A3D_CALIB_SEEDS:
            l1_jobs.append(
                {
                    "kind": "l1_calib", "dispatch": "l1_calib", "stage": "l1_calib", "grid_index": mi,
                    "seed": int(s), "mech_lr": float(lr), "a3d_cfg_dict": cfg_lr.to_dict(),
                    "init_org_sd_path": str(init_paths[int(s)]),
                    "modes": ["contingent", "no_learning"], "full_probe_modes": ["contingent", "no_learning"],
                    "n_life_trials": A3D_L1_N_ACQ_TRIALS, "n_test": A3D_L1_N_TEST_TRIALS, "n_fit": A3D_L1_N_FIT_TRIALS,
                    "secondary_probe_trials": 16, "check_ckpt": False, "num_threads": 1,
                    "mech_lr": float(lr),
                }
            )
    l1_raw = _run_pool_jobs(l1_jobs, args.workers, SCRATCH_DIR / "calib_l1_results.jsonl", "calib_l1")

    l1_groups: list[dict[str, Any]] = []
    for mi, lr in enumerate(A3D_MECH_LR_GRID):
        rows = sorted([r for r in l1_raw if abs(float(r["mech_lr"]) - float(lr)) < 1e-12], key=lambda r: int(r["seed"]))
        s1 = eval_l1_calib_candidate(rows)
        s1["grid_index"] = mi
        s1["mech_lr"] = float(lr)
        l1_groups.append(s1)
    best_l1 = select_l1_mech_lr(l1_groups)

    frozen_cfg = l1_base_cfg.with_task_updates({"mech_lr": float(best_l1["mech_lr"])})
    frozen_cfg.validate()
    frozen_cfg.save_yaml(args.config)
    frozen_cfg_reloaded = A3DConfig.from_yaml(args.config)
    frozen_sha = frozen_cfg_reloaded.config_sha256()

    init_state_shas_by_seed = {
        int(s): sorted({r["init_phys_state_sha256"] for r in (l0_raw + l1_raw) if int(r["seed"]) == int(s)})
        for s in A3D_CALIB_SEEDS
    }
    l0_l1_init_state_bitwise_per_seed = all(len(v) == 1 for v in init_state_shas_by_seed.values())

    sanity = check_ridge_sanity()
    sel_l0_rows = sorted([r for r in l0_raw if int(r["grid_index"]) == int(best_l0["grid_index"])], key=lambda r: int(r["seed"]))
    sel_l1_rows = sorted([r for r in l1_raw if abs(float(r["mech_lr"]) - float(best_l1["mech_lr"])) < 1e-12], key=lambda r: int(r["seed"]))
    sel_l0_sum = summarize_l0_group(sel_l0_rows)
    sel_l1_sum = eval_l1_calib_candidate(sel_l1_rows)

    summary_manifests = [
        _parent_summary_manifest(
            frozen_cfg_reloaded, int(A3D_CALIB_SEEDS[0]), "unmatched_prediction",
            convergence_evidence={
                "calib_l0_selected_mean_acc": sel_l0_sum["mean_acc_target_o_preout"],
                "calib_l0_selected_n_pass": sel_l0_sum["n_seeds_pass"],
                "calib_l1_selected_mean_gain_777": sel_l1_sum["mean_gain_777"],
                "calib_l1_selected_mean_gain_ind": sel_l1_sum["mean_gain_ind"],
            },
            causal_ablation_evidence="calibration only on dedicated A3D_CALIB_SEEDS; paired no_learning control on frozen clones; official gates use separate untouched A3D_GATE_SEEDS",
            extra={
                "bptt_horizon_ms": 0.0,
                "frozen_config_sha256": frozen_sha,
                "topology_sha256": topology_arrays_sha256(topo),
                "gate_seeds_untouched_by_calib": seed_plan_ok,
            },
        )
    ]

    out = {
        "artifact": "mc_a3d_step2_calib",
        "is_official": bool(is_official and not args.allow_dirty),
        "reused_persisted_l0_rows": reused_l0,
        "l0_reuse_provenance": (
            {
                "l0_jsonl_path": str(l0_jsonl_path.relative_to(ROOT)),
                "n_reused_rows": len(l0_raw),
                "reason": "Attempt 1 ran 12/12 L0 calib jobs cleanly on clean pushed commit b2ee1e5 (205 s Pool wall), then failed immediately on L1 worker start due to variable-name typo `init_org_sd` vs `org_init_sd` before any L1 trial ran. Fixed typo, added unit test, validated all 12 persisted L0 rows match exact expected cfg_sha256 and topology_sha256 and reused them unchanged.",
            }
            if reused_l0
            else None
        ),
        "a3d_l0_grid_selection_rule": "D1 exact max by (n_seeds_pass, mean_acc_target_o_preout) with deterministic grid_index tie-break (run_mc_emergence.py:975)",
        "a3d_l1_grid_selection_rule": "D1 exact max by (mean_gain_777 + mean_gain_ind, -mech_lr) on o_anticip_diff_hz gains vs no_learning (run_mc_emergence.py:1013)",
        "l0_grid_summaries": l0_groups,
        "l1_grid_summaries": l1_groups,
        "l0_per_seed_records": [{k: r[k] for k in ("seed", "grid_index", "primary_target_acc", "primary_ci95_low", "majority_baseline_acc", "weights_frozen_bitwise", "l0_pass", "mean_e_rate_hz_test", "o_anticip_diff_initial_hz", "cfg_sha256", "wall_sec", "cpu_sec")} for r in sorted(l0_raw, key=lambda x: (int(x["grid_index"]), int(x["seed"])))],
        "l1_per_seed_compact": [
            {
                "seed": r["seed"], "mech_lr": r["mech_lr"], "grid_index": r["grid_index"],
                "gain_777": r.get("gain_777"), "gain_ind": r.get("gain_ind"),
                "cont_777_anticip_diff_hz": r.get("cont_777_anticip_diff_hz"), "nl_777_anticip_diff_hz": r.get("nl_777_anticip_diff_hz"),
                "cont_ind_anticip_diff_hz": r.get("cont_ind_anticip_diff_hz"), "nl_ind_anticip_diff_hz": r.get("nl_ind_anticip_diff_hz"),
                "no_learning_s_ampa_unchanged": r["no_learning_s_ampa_unchanged"],
                "controls_ok": r["controls_ok"], "life_nonfinite_ok": r["life_nonfinite_ok"],
                "wall_sec": r["wall_sec"], "cpu_sec": r["cpu_sec"],
            }
            for r in sorted(l1_raw, key=lambda x: (int(x["grid_index"]), int(x["seed"])))
        ],
        "selected_l0_bundle": {"cue_amplitude": float(best_l0["cue_amplitude"]), "readout_tonic_conductance": float(best_l0["readout_tonic_conductance"])},
        "selected_mech_lr": float(best_l1["mech_lr"]),
        "selected_calib_l0_summary": sel_l0_sum,
        "selected_calib_l1_summary": sel_l1_sum,
        "ridge_sanity": sanity,
        "frozen_config_path": str(Path(args.config).resolve().relative_to(ROOT)) if str(Path(args.config).resolve()).startswith(str(ROOT)) else str(args.config),
        "frozen_config_sha256": frozen_sha,
        "frozen_config_dict": frozen_cfg_reloaded.to_dict(),
        "scaffold_topology_sha256": topology_arrays_sha256(topo),
        "scaffold_config_sha256": cfg.config_sha256(),
        "scaffold_section_sha256": canonical_json_sha256(frozen_cfg_reloaded.to_dict()["scaffold"]),
        "gate_seeds_untouched_by_calib": seed_plan_ok,
        "calib_seeds": list(A3D_CALIB_SEEDS),
        "gate_seeds_reserved": list(A3D_GATE_SEEDS),
        "l0_l1_initial_physical_state_bitwise_identical_per_seed": l0_l1_init_state_bitwise_per_seed,
        "init_phys_state_sha_per_seed": {str(k): v for k, v in init_state_shas_by_seed.items()},
        "summary_manifests": summary_manifests,
        "git_state": gs,
        "wall_time_sec": time.time() - t0,
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
    }
    _atomic_write_json(out_path, out)
    print(
        f"[calib] wrote {out_path} selected cue={frozen_cfg_reloaded.task.cue_amplitude} tonic={frozen_cfg_reloaded.task.readout_tonic_conductance} mech_lr={frozen_cfg_reloaded.task.mech_lr} "
        f"frozen_sha={frozen_sha[:12]} l0_calib_mean_acc={sel_l0_sum['mean_acc_target_o_preout']:.4f} l1_calib_gain777={sel_l1_sum['mean_gain_777']:.3f}Hz gain_ind={sel_l1_sum['mean_gain_ind']:.3f}Hz wall={out['wall_time_sec']:.1f}s",
        flush=True,
    )
    return out


# ------------------------------------------------------------------ gate


def part_gate(args: argparse.Namespace) -> dict[str, Any]:
    out_path = Path(args.out_json) if args.out_json else GATES_JSON
    is_official = out_path.resolve() == GATES_JSON.resolve()
    _guard_official_or_scratch(out_path, GATES_JSON, is_official, args.replace_pre_official, refuse_after_gates=False)
    if out_path.resolve() == GATES_JSON.resolve() and out_path.exists():
        raise SystemExit(f"Official gate JSON {out_path} already exists and is immutable; refusing any re-run/overwrite on fresh gate seeds.")
    gs = _enforce_git(args.allow_dirty, require_origin_sync=True)
    t0 = time.time()

    frozen_cfg = A3DConfig.from_yaml(args.config)
    frozen_cfg.validate()
    frozen_sha = frozen_cfg.config_sha256()
    if not CALIB_JSON.exists():
        raise SystemExit("Calib JSON missing; run --part calib and commit frozen config before gates")
    cj = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    if cj["frozen_config_sha256"] != frozen_sha:
        raise SystemExit(f"Frozen YAML config_sha256 {frozen_sha} != locked calib JSON frozen_config_sha256 {cj['frozen_config_sha256']}")

    _, topo, topo_path = _load_scaffold_and_topo(frozen_cfg, SCAFFOLD_JSON)
    if topology_arrays_sha256(topo) != cj["scaffold_topology_sha256"]:
        raise SystemExit("Topology SHA mismatch vs calib/scaffold record")

    gate_init_paths = {int(s): _ensure_init_org_sd_path(frozen_cfg, int(s), topo, f"gatefrozen_{frozen_sha[:10]}") for s in A3D_GATE_SEEDS}

    jobs: list[dict[str, Any]] = []
    # Schedule heavier L1 jobs first so Pool starts heavy jobs immediately and fills with L0 jobs at tail.
    for s in A3D_GATE_SEEDS:
        jobs.append(
            {
                "kind": "l1_official", "dispatch": "l1_calib", "stage": "gate", "grid_index": None,
                "seed": int(s), "mech_lr": float(frozen_cfg.task.mech_lr), "a3d_cfg_dict": frozen_cfg.to_dict(),
                "expected_frozen_config_sha256": frozen_sha,
                "init_org_sd_path": str(gate_init_paths[int(s)]),
                "modes": ["contingent", "no_learning", "shuffled_M_env", "zero_modulator"],
                "full_probe_modes": ["contingent", "no_learning"],
                "n_life_trials": A3D_L1_N_ACQ_TRIALS, "n_test": A3D_L1_N_TEST_TRIALS, "n_fit": A3D_L1_N_FIT_TRIALS,
                "secondary_probe_trials": 24,
                "check_ckpt": bool(int(s) == int(A3D_GATE_SEEDS[0])), "num_threads": 1,
            }
        )
    for s in A3D_GATE_SEEDS:
        jobs.append(
            {
                "kind": "l0_official", "dispatch": "l0_official", "stage": "gate_l0", "grid_index": None,
                "seed": int(s), "a3d_cfg_dict": frozen_cfg.to_dict(), "topo_path": str(topo_path),
                "n_train_trials": A3D_L0_N_TRAIN_TRIALS, "n_test_trials": A3D_L0_N_TEST_TRIALS,
                "test_stream_seed": 777, "alpha": 10.0, "num_threads": 1,
            }
        )

    raw = _run_pool_jobs(jobs, args.workers, SCRATCH_DIR / "gate_results.jsonl", "official_gate")
    return _finalize_gate_rows(raw, frozen_cfg, topo, out_path, is_official, args, gs, t0, assembly_provenance=None, pool_wall_time_sec=float(time.time() - t0))


def _finalize_gate_rows(
    raw: list[dict[str, Any]],
    frozen_cfg: A3DConfig,
    topo: Topology,
    out_path: Path,
    is_official: bool,
    args: argparse.Namespace,
    gs: dict[str, Any],
    t0: float,
    assembly_provenance: dict[str, Any] | None,
    pool_wall_time_sec: float,
) -> dict[str, Any]:
    frozen_sha = frozen_cfg.config_sha256()
    l0_rows = sorted([r for r in raw if r.get("kind") == "l0_official"], key=lambda r: int(r["seed"]))
    l1_rows = sorted([r for r in raw if r.get("kind") == "l1_official"], key=lambda r: int(r["seed"]))

    sanity = check_ridge_sanity()
    l0_eval = eval_l0_official(l0_rows, sanity=sanity)
    l1_eval = eval_l1_official(l1_rows, n_min=5)
    topo_sha = topology_arrays_sha256(topo)
    cons = check_gate_consistency(l0_rows, l1_rows, frozen_sha, topo_sha, list(A3D_GATE_SEEDS))
    frozen_cfg_all_match = cons["frozen_config_sha_all_match"]
    topo_sha_all_match = cons["topology_sha_all_match"]
    init_shas_ok = cons["l0_l1_initial_physical_state_bitwise_identical_per_seed"]
    step2_l0_l1_pass = bool(l0_eval["passed"] and l1_eval["passed"] and cons["all_consistent"])

    pool_code_versions = sorted({str(r.get("manifest", {}).get("code_version", "")) for r in (l0_rows + l1_rows) if r.get("manifest")})
    summary_manifests = [
        _parent_summary_manifest(
            frozen_cfg, int(A3D_GATE_SEEDS[0]), "unmatched_prediction",
            convergence_evidence={
                "official_l0_summary": l0_eval["summary"],
                "official_l1_gain_777_summary": l1_eval["summary"]["gain_777_summary"],
                "official_l1_gain_ind_summary": l1_eval["summary"]["gain_ind_summary"],
                "official_l1_perm_p_777": l1_eval["summary"]["perm_p_777"],
                "step2_l0_l1_pass": step2_l0_l1_pass,
                "low_convergence_label_5part": l1_eval["summary"]["low_convergence_label_5part"],
            },
            causal_ablation_evidence="fresh untouched A3D_GATE_SEEDS on frozen config_sha256; paired no_learning, shuffled_M_env, zero_modulator life controls; probes on frozen clones (plasticity=False)",
            extra={
                "bptt_horizon_ms": 0.0,
                "frozen_config_sha256": frozen_sha,
                "topology_sha256": topo_sha,
                "official_l0_pass": bool(l0_eval["passed"]),
                "official_l1_pass": bool(l1_eval["passed"]),
                "step2_l0_l1_pass": step2_l0_l1_pass,
            },
        )
    ]

    per_seed_l1_records = []
    for r in l1_rows:
        rec_keys = [
            "seed", "gain_777", "gain_ind", "cont_mean_e_rate_hz", "no_learning_s_ampa_unchanged",
            "zero_modulator_s_ampa_unchanged", "life_nonfinite_ok", "probe_nonfinite_ok", "canonical_unchanged_all",
            "schedule_pairing_ok", "lifetime_monotonic_no_reset", "cont_777_anticip_diff_hz", "nl_777_anticip_diff_hz",
            "cont_ind_anticip_diff_hz", "nl_ind_anticip_diff_hz", "shuffled_777_anticip_diff_hz", "zero_mod_777_anticip_diff_hz",
            "cont_777_ro_diff_hz", "nl_777_ro_diff_hz", "s_ampa_end_mean_cont", "s_ampa_end_mean_nl",
        ]
        per_seed_l1_records.append({k: r.get(k) for k in rec_keys})

    official_flag = bool(
        is_official and not args.allow_dirty and gs["clean_working_tree"]
        and len(pool_code_versions) == 1 and bool(pool_code_versions[0]) and not pool_code_versions[0].endswith("+dirty")
    )
    out = {
        "artifact": "mc_a3d_step2_gates",
        "is_official": official_flag,
        "frozen_config_sha256": frozen_sha,
        "frozen_config_dict": frozen_cfg.to_dict(),
        "topology_sha256": topo_sha,
        "gate_seeds": list(A3D_GATE_SEEDS),
        "gate_seeds_count": len(A3D_GATE_SEEDS),
        "calib_seeds_disjoint_from_gate_seeds": bool(set(A3D_CALIB_SEEDS).isdisjoint(set(A3D_GATE_SEEDS))),
        "official_l0": l0_eval,
        "official_l1": l1_eval,
        "l0_per_seed_records": l0_rows,
        "l1_per_seed_summary_fields": per_seed_l1_records,
        "l1_acq_curves_by_seed": {str(r["seed"]): r["acq_curve"] for r in l1_rows},
        "l1_life_compact_by_seed": {str(r["seed"]): r["life"] for r in l1_rows},
        "l1_probes_compact_by_seed": {str(r["seed"]): r["probes"] for r in l1_rows},
        "l1_ckpt_bitwise_checks": {str(r["seed"]): r["ckpt_bitwise"] for r in l1_rows if r["ckpt_bitwise"].get("checked")},
        "frozen_config_sha_all_match": frozen_cfg_all_match,
        "topology_sha_all_match": topo_sha_all_match,
        "l0_l1_initial_physical_state_bitwise_identical_per_seed": init_shas_ok,
        "gate_consistency": cons,
        "step2_l0_l1_pass": step2_l0_l1_pass,
        "step2_learning_advance_gate_met": step2_l0_l1_pass,
        "pool_code_versions": pool_code_versions,
        "pool_wall_time_sec": float(pool_wall_time_sec),
        "assembly_provenance": assembly_provenance,
        "scientific_note": "Official gates on fresh untouched A3D_GATE_SEEDS at locked pre-committed config_sha256. A is mechanistic (zero parameters, bptt_horizon_ms=0); never labelled emergent plasticity. Coarse region labels carry no anatomical equivalence claim.",
        "summary_manifests": summary_manifests,
        "git_state": gs,
        "wall_time_sec": time.time() - t0,
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
    }
    _atomic_write_json(out_path, out)
    print(
        f"[gate] wrote {out_path} official_l0_pass={l0_eval['passed']} official_l1_pass={l1_eval['passed']} "
        f"step2_l0_l1_pass={step2_l0_l1_pass} gain777_mean={l1_eval['summary']['gain_777_summary']['mean']:.3f}Hz "
        f"perm_p_777={l1_eval['summary']['perm_p_777']} l0_mean_acc={l0_eval['summary']['mean_acc_target_o_preout']:.4f} "
        f"assembled_from_raw={assembly_provenance is not None}",
        flush=True,
    )
    return out


def part_assemble(args: argparse.Namespace) -> dict[str, Any]:
    """Assemble official gate JSON from unchanged persisted gate Pool raw JSONL (zero gate re-simulation)."""
    out_path = Path(args.out_json) if args.out_json else GATES_JSON
    is_official = out_path.resolve() == GATES_JSON.resolve()
    _guard_official_or_scratch(out_path, GATES_JSON, is_official, False, refuse_after_gates=False)
    if out_path.resolve() == GATES_JSON.resolve() and out_path.exists():
        raise SystemExit(f"Official gate JSON {out_path} already exists and is immutable; refusing assemble overwrite.")
    gs = _enforce_git(args.allow_dirty, require_origin_sync=True)
    t0 = time.time()

    frozen_cfg = A3DConfig.from_yaml(args.config)
    frozen_cfg.validate()
    frozen_sha = frozen_cfg.config_sha256()
    cj = json.loads(CALIB_JSON.read_text(encoding="utf-8"))
    if cj["frozen_config_sha256"] != frozen_sha:
        raise SystemExit("Frozen YAML config_sha256 != locked calib frozen_config_sha256")
    _, topo, _ = _load_scaffold_and_topo(frozen_cfg, SCAFFOLD_JSON)

    raw_path = Path(args.gate_raw) if args.gate_raw else (SCRATCH_DIR / "gate_results.jsonl")
    if not raw_path.exists():
        raise SystemExit(f"Persisted gate raw JSONL missing: {raw_path}")
    raw_bytes = raw_path.read_bytes()
    raw_sha = sha256_file(raw_path)
    raw = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    cons = check_gate_consistency(
        sorted([r for r in raw if r.get("kind") == "l0_official"], key=lambda r: int(r["seed"])),
        sorted([r for r in raw if r.get("kind") == "l1_official"], key=lambda r: int(r["seed"])),
        frozen_sha,
        topology_arrays_sha256(topo),
        list(A3D_GATE_SEEDS),
    )
    if not cons["gate_seeds_exact_match_no_duplicates"]:
        raise SystemExit(f"Refusing official assemble: raw rows do not match exact official gate seeds once each: {cons}")

    prov = {
        "mode": "assembled_from_unchanged_persisted_gate_pool_raw_rows_no_resimulation",
        "no_simulation_rerun": True,
        "parent_aggregation_bug_fixed": "part_gate crashed after 12/12 jobs completed because l0 cfg_sha256 check called float(sha_hex_string) instead of string equality; fixed to pure string check in check_gate_consistency",
        "raw_jsonl_path": str(raw_path.relative_to(ROOT)) if str(raw_path.resolve()).startswith(str(ROOT)) else str(raw_path),
        "raw_jsonl_sha256": raw_sha,
        "n_raw_rows": len(raw),
        "official_gate_seeds_ran_once_at_commit": sorted({str(r.get("manifest", {}).get("code_version", "")) for r in raw if r.get("manifest")}),
    }
    return _finalize_gate_rows(raw, frozen_cfg, topo, out_path, is_official, args, gs, t0, assembly_provenance=prov, pool_wall_time_sec=1074.8)


# ------------------------------------------------------------------ longrun


def part_longrun(args: argparse.Namespace) -> dict[str, Any]:
    out_path = Path(args.out_json) if args.out_json else LONGRUN_JSON
    is_official = out_path.resolve() == LONGRUN_JSON.resolve()
    _guard_official_or_scratch(out_path, LONGRUN_JSON, is_official, args.replace_longrun or args.replace_pre_official, refuse_after_gates=False)
    gs = _enforce_git(args.allow_dirty, require_origin_sync=False)
    t0 = time.time()

    cfg = A3DConfig.from_yaml(args.config)
    cfg.validate()
    _, topo, topo_path = _load_scaffold_and_topo(cfg, SCAFFOLD_JSON)

    total_ticks = int(args.longrun_ticks)
    split_tick = int(args.longrun_split_tick)
    seed_lr = int(A3D_LIFE_SEEDS[0])
    dt_exact = float(build_mc_config(cfg, organism_seed=seed_lr).plant.dt_ms)
    lr_init_path = _ensure_init_org_sd_path(cfg, seed_lr, topo, f"longrunwo_{cfg.config_sha256()[:10]}")
    ck_dir = SCRATCH_DIR / "longrun_ckpts" / f"cfg_{cfg.config_sha256()[:12]}"
    ck_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        {
            "kind": "longrun_u", "dispatch": "longrun_u", "a3d_cfg_dict": cfg.to_dict(), "seed": seed_lr,
            "topo_path": str(topo_path), "init_org_sd_path": str(lr_init_path),
            "total_ticks": total_ticks, "window_ticks": int(args.longrun_window_ticks),
            "ckpt_dir": str(ck_dir / "U"), "num_threads": 1,
        },
        {
            "kind": "longrun_r", "dispatch": "longrun_r", "a3d_cfg_dict": cfg.to_dict(), "seed": seed_lr,
            "topo_path": str(topo_path), "init_org_sd_path": str(lr_init_path),
            "total_ticks": total_ticks, "window_ticks": int(args.longrun_window_ticks),
            "split_tick": split_tick, "ckpt_dir": str(ck_dir / "R"), "num_threads": 1,
        },
        {
            "kind": "sparse_scaling", "dispatch": "sparse_scaling", "a3d_cfg_dict": cfg.to_dict(),
            "seed": seed_lr, "timed_ticks": int(args.scaling_timed_ticks), "num_threads": 1,
        },
        {
            "kind": "extra_resume_audit", "dispatch": "extra_resume_audit", "a3d_cfg_dict": cfg.to_dict(),
            "init_org_sd_path": str(lr_init_path), "num_threads": 1,
        },
    ]

    raw = _run_pool_jobs(jobs, args.workers, SCRATCH_DIR / "longrun_jobs_results.jsonl", "longrun_and_scaling")
    by_kind = {str(r["kind"]): r for r in raw}
    u = by_kind["longrun_u"]
    r = by_kind["longrun_r"]
    sc = by_kind["sparse_scaling"]
    extra_res = by_kind["extra_resume_audit"]

    # Load saved final and mid .pt checkpoints from disk for exact payload bitwise comparison.
    u_fin_sd = load_checkpoint_file(u["final_checkpoint_path"], map_location="cpu")
    r_fin_sd = load_checkpoint_file(r["final_checkpoint_path"], map_location="cpu")
    fin_cmp = compare_org_payloads_bitwise(u_fin_sd, r_fin_sd)

    u_mid_path = Path(u["final_checkpoint_path"]).parent / f"U_step_{split_tick}.pt"
    r_mid_path = r["mid_checkpoint_path"]
    mid_cmp = {"checked": False}
    if u_mid_path.exists():
        u_mid_sd = load_checkpoint_file(str(u_mid_path), map_location="cpu")
        r_mid_sd = load_checkpoint_file(str(r_mid_path), map_location="cpu")
        mid_cmp = compare_org_payloads_bitwise(u_mid_sd, r_mid_sd)
        mid_cmp["checked"] = True

    probe_keys = ("o_anticip_diff_hz", "o_ro_diff_hz", "o_postcue_diff_hz", "mean_e_rate_hz", "ridge_acc")
    probe_identical = bool(all(abs(float(u["probe_777"][k]) - float(r["probe_777"][k])) == 0.0 for k in probe_keys))

    def _stab_pass(s: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
        chk = {
            "nonfinite_ok": bool(s["nonfinite_ok"]) and not bool(s["diverged"]),
            "lifetime_step_end_matches_target": int(s["lifetime_step_end"]) == total_ticks and bool(s["tick_monotonic_expected"]),
            "zero_episodic_resets": int(s["n_episodic_resets"]) == 0,
            "mean_e_rate_overall_in_0_5_to_45": 0.5 <= float(s["mean_e_rate_hz_overall"]) <= 45.0,
            "spatial_index_rebuild_count_is_1": int(s["spatial_index_rebuild_count"]) == 1,
            "zero_dense_all_edge_passes": int(s["dense_all_edge_passes_delta"]) == 0,
        }
        if s["role"] == "U_uninterrupted":
            chk["last_10k_e_rate_in_0_5_to_45"] = 0.5 <= float(s["last_10k_e_rate_hz"]) <= 45.0
            chk["last_to_first_10k_ratio_in_bounds"] = 0.25 <= float(s["last_to_first_10k_e_rate_ratio"]) <= 4.0
            chk["s_ampa_means_within_bounds_not_saturated"] = bool(s["s_ampa_mean_within_bounds"])
            chk["edge_materialization_fraction_lt_0_05"] = float(s["edge_rows_materialized_fraction_of_edge_ticks"]) < 0.05
            chk["tensor_state_bytes_constant"] = bool(s["tensor_state_bytes_constant"])
            chk["topology_unchanged_weight_only"] = bool(s["topology_unchanged_weight_only"])
        return bool(all(chk.values())), chk

    stab_u_ok, stab_u_chk = _stab_pass(u)
    stab_r_ok, stab_r_chk = _stab_pass(r)

    resume_ok = bool(
        r["resume_tick_restored_exact_not_zero"] and r["running_false_after_resume"]
        and mid_cmp.get("all_bitwise", False) and fin_cmp["all_bitwise"] and probe_identical
    )
    scaling_ok = bool(sc["linear_in_E_bytes_check_ok"] and sc["all_no_dense_node_pair_tensors"] and sc["all_spatial_rebuild_once"] and sc["E_over_N_spread_frac"] < 0.05)
    longrun_pass = bool(stab_u_ok and stab_r_ok and resume_ok and scaling_ok and extra_res["all_pass"])

    summary_manifests = [
        _parent_summary_manifest(
            cfg, seed_lr, "unmatched_prediction",
            convergence_evidence="long continuous non-reset weight_only life stability (E rate windows, s_ampa bounds, nonfinite-free) and bitwise mid-life resume; task L1 learning certified separately in gates JSON",
            causal_ablation_evidence="not_applicable_stability_and_resume_engineering_stage (weight_only topology fixed control)",
            extra={
                "bptt_horizon_ms": 0.0,
                "bptt_comparison_note": "A has zero BPTT (bptt_horizon_ms=0.0); 100,000 ms run exceeds all prior 20,000 ms closed-loop windows 5x.",
                "config_sha256": cfg.config_sha256(),
                "longrun_stability_and_resume_pass": longrun_pass,
            },
        )
    ]

    out = {
        "artifact": "mc_a3d_step2_longrun",
        "is_official": bool(is_official and not args.allow_dirty),
        "seed": seed_lr,
        "condition": "weight_only",
        "contingency_mode": "fixed_c_plus_reversible_false",
        "total_ticks_target": total_ticks,
        "total_ms_target": float(total_ticks * dt_exact),
        "dt_ms": dt_exact,
        "split_tick": split_tick,
        "longrun_u": {k: v for k, v in u.items() if k != "windows"},
        "longrun_r": {k: v for k, v in r.items() if k != "windows"},
        "stability_u_checks": stab_u_chk,
        "stability_r_checks": stab_r_chk,
        "stability_u_pass": stab_u_ok,
        "stability_r_pass": stab_r_ok,
        "mid_40k_checkpoint_bitwise_comparison": mid_cmp,
        "final_100k_checkpoint_bitwise_comparison": fin_cmp,
        "final_frozen_probe_777_metrics_identical_U_vs_R": probe_identical,
        "resume_and_continuation_bitwise_pass": resume_ok,
        "sparse_scaling": sc,
        "sparse_scaling_pass": scaling_ok,
        "extra_resume_audit": extra_res,
        "step2_longrun_pass": longrun_pass,
        "summary_manifests": summary_manifests,
        "git_state": gs,
        "wall_time_sec": time.time() - t0,
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
    }
    _atomic_write_json(out_path, out)
    print(
        f"[longrun] wrote {out_path} step2_longrun_pass={longrun_pass} stab_u={stab_u_ok} stab_r={stab_r_ok} resume_bitwise={resume_ok} "
        f"scaling={scaling_ok} extra_resume={extra_res['all_pass']} E_rate_U={u['mean_e_rate_hz_overall']:.2f}Hz last10k={u.get('last_10k_e_rate_hz')} wall={out['wall_time_sec']:.1f}s",
        flush=True,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A3D Step 2 staged runner (arm A fixed 4,000-cell 3D scaffold)")
    ap.add_argument("--part", required=True, choices=["scaffold", "calib", "gate", "longrun", "assemble"])
    ap.add_argument("--config", default=str(ROOT / "configs/microcircuit/a3d_fixed_4k.yaml"))
    ap.add_argument("--out-json", default=None, help="Override output JSON path (non-official must be under results/)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-dirty", action="store_true", help="Allow uncommitted working tree (non-official runs only; sets is_official=False)")
    ap.add_argument("--replace-pre-official", action="store_true", help="Allow replacing pre-official scaffold/calib JSON or scratch results JSON (never gate/longrun official JSONs)")
    ap.add_argument("--replace-longrun", action="store_true", help="Allow replacing longrun output when non-official scratch path")
    ap.add_argument("--longrun-ticks", type=int, default=100000)
    ap.add_argument("--longrun-split-tick", type=int, default=40000)
    ap.add_argument("--longrun-window-ticks", type=int, default=10000)
    ap.add_argument("--scaling-timed-ticks", type=int, default=2000)
    ap.add_argument("--reuse-l0", action="store_true", help="Validate and reuse persisted calib_l0_results.jsonl rows matching exact expected job config/topology hashes (for resuming after post-L0 non-L0 failure)")
    ap.add_argument("--gate-raw", default=None, help="Path to persisted gate_results.jsonl for --part assemble (zero gate simulation)")
    args = ap.parse_args(argv)

    if args.part == "scaffold":
        part_scaffold(args)
    elif args.part == "calib":
        part_calib(args)
    elif args.part == "gate":
        part_gate(args)
    elif args.part == "assemble":
        part_assemble(args)
    elif args.part == "longrun":
        part_longrun(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
