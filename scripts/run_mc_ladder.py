#!/usr/bin/env python3
"""Driver for minimal plasticity ladder (P0-P3), official L0/L1 gates, E-strict primaries, and REP-A.

Strict execution order (each committed and pushed to origin/main before the next stage):
  1. Pre-registration docs/LADDER_PREREGISTRATION.md with LADDER_SPEC_SHA256 lock committed & pushed.
  2. --part calib         -> docs/data/mc_ladder_calib.json (seeds 201-203 only; L0 then A mech_lr; zero E runs).
     Commit & push mc_ladder_calib.json.
  3. --part gate          -> docs/data/mc_ladder_official_gates.json (fresh seeds 61-66; L0 + A L1 + P3_ff L0).
     Commit & push mc_ladder_official_gates.json.
  4. --part init_budget   -> docs/data/mc_ladder_budget.json (freezes primary snapshots only for ladder_pass=True rungs).
     Commit & push mc_ladder_budget.json.
  5. Per rung: --part rung_e --rung P0 ... P3  -> immediate docs/data/mc_ladder_summary.json + EXPERIMENTS.md MC_LADDER update.
     Commit & push budget + summary + EXPERIMENTS after each rung.
  6. Per rung (for ladder_pass=True rungs, after rung_e completed): --part run_repa --rung P0 ...
     Commit & push budget + summary + EXPERIMENTS after each rung.
  7. --part audit and pytest artifact tests.

No full-microcircuit E-strict runs exist in this script. Protected runtime hashes and frozen microcircuit
budget SHA-256 are verified at the start of every stage.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.config import STRICT_E_GROUPS
from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, diff_flat, full_flat_paths, load_budget
from ncalive_brain.microcircuit.ladder import CANONICAL_ABC_LABEL, LOW_CONV_LABEL, build_ladder_topology, topology_sha256
from ncalive_brain.microcircuit.ladder_budget import (
    PURPOSE_PRIMARY,
    PURPOSE_REPA,
    assert_within_caps,
    complete_ladder_run,
    counts_by_purpose,
    freeze_rung_primary,
    init_ladder_budget,
    load_ladder_budget,
    register_ladder_runs_batch,
    retry_ladder_entries,
    sha256_file,
)
from ncalive_brain.microcircuit.ladder_run import (
    LIFE_DEFAULTS,
    build_a_life_job,
    build_e_life_job_for_ckpt,
    build_e_train_jobs,
    build_repa_train_jobs,
    distill_rep_a_worker,
    eval_ladder_A_worker,
    eval_ladder_any_life_job,
    level0_ladder_worker,
    meta_train_ladder_worker,
    paired_diff_stats,
    summarize_ladder_arm_life_runs,
)
from ncalive_brain.microcircuit.ladder_spec import (
    BUDGET_PATH_REL,
    CALIB_JSON_REL,
    CALIB_SEEDS,
    GATES_JSON_REL,
    GATE_SEEDS,
    L0_GRID,
    MECH_LR_GRID,
    MICRO_BUDGET_PATH_REL,
    PREREG_PATH_REL,
    PRIMARY_SEEDS,
    P3_FF_G_TONIC_AMP,
    REPA_DISTILL_DEFAULTS,
    REPA_SEEDS,
    RUNGS,
    SUMMARY_JSON_REL,
    build_selected_configs,
    ladder_spec_dict,
    ladder_spec_sha256,
)
from ncalive_brain.microcircuit.ladder_summary import (
    attach_records,
    compute_bottleneck_class,
    compute_first_point_of_failure,
    compute_l0_summary,
    compute_l1_official_pass,
    render_ladder_markdown,
)
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label, validate_manifest
from ncalive_brain.microcircuit.tasks import ridge_sanity_check

BASELINE_FREEZE_JSON_REL = "docs/data/mc_ladder_baseline_freeze.json"
AMEND_JSON_REL = "docs/data/mc_ladder_calib_amendment_a1.json"
EXPERIMENTS_REL = "docs/EXPERIMENTS.md"
WORK_ROOT = ROOT / "results" / "mc_experiments" / "ladder"


def _git_bytes(args: list[str]) -> bytes:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, check=True).stdout


def _git_out(args: list[str]) -> str:
    return _git_bytes(args).decode("utf-8").strip()


def _verify_files_committed_and_pushed(rels: list[str]) -> dict[str, str]:
    out = {}
    for rel in rels:
        work_hash = _git_out(["hash-object", str(ROOT / rel)])
        head_hash = _git_out(["rev-parse", f"HEAD:{rel}"])
        origin_hash = _git_out(["rev-parse", f"origin/main:{rel}"])
        if not (work_hash == head_hash == origin_hash):
            raise SystemExit(f"{rel} must be committed AND pushed to origin/main before this stage (work={work_hash}, HEAD={head_hash}, origin/main={origin_hash})")
        out[rel] = head_hash
    return out


def _assert_baseline_frozen() -> dict[str, Any]:
    fz = json.loads((ROOT / BASELINE_FREEZE_JSON_REL).read_text(encoding="utf-8"))
    for rel, sha in fz["protected_runtime_sha256"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"protected runtime file modified since baseline freeze: {rel}")
    for rel, sha in fz["immutable_baseline_doc_result_sha256"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"immutable baseline doc/result modified: {rel}")
    for rel, meta in fz["append_only_doc_prefix_at_freeze"].items():
        b = (ROOT / rel).read_bytes()
        if hashlib.sha256(b[: int(meta["byte_len"])]).hexdigest() != meta["sha256"]:
            raise RuntimeError(f"append-only baseline doc prefix altered: {rel}")
    bdoc = load_budget(ROOT / MICRO_BUDGET_PATH_REL)
    if diagnostic_search_count(bdoc) != 12 or len(bdoc["runs"]) != fz["microcircuit_budget_frozen_state"]["total_runs_entries"]:
        raise RuntimeError("microcircuit E budget counts changed from frozen baseline (expected diagnostic_search=12, total=76)")
    return fz


def _verify_prereg_hash_lock() -> str:
    sha = ladder_spec_sha256()
    txt = (ROOT / PREREG_PATH_REL).read_text(encoding="utf-8")
    if f"<!-- LADDER_SPEC_SHA256: {sha} -->" not in txt:
        raise SystemExit(f"pre-registration {PREREG_PATH_REL} does not contain LADDER_SPEC_SHA256 lock {sha}")
    return sha


def _atomic_write_json(path: Path, obj: Any) -> None:
    bad = _contains_forbidden(obj)
    if bad is not None:
        raise RuntimeError(f"refusing to write JSON containing forbidden overclaim phrase {bad!r}: {path}")
    txt = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(txt, encoding="utf-8")
    tmp.replace(path)


def _check_markdown_mc_blocks(txt: str) -> None:
    blocks = re.findall(r"<!-- (MC_[A-Z0-9_]+)_BEGIN -->(.*?)<!-- \1_END -->", txt, flags=re.S)
    for name, body in blocks:
        lines = body.splitlines()
        i = 0
        while i < len(lines):
            if not lines[i].lstrip().startswith("|"):
                i += 1
                continue
            table_lines = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            if len(table_lines) < 2:
                raise RuntimeError(f"{name}: isolated pipe line {table_lines}")
            counts = {t.count("|") for t in table_lines}
            if len(counts) != 1:
                raise RuntimeError(f"{name}: ragged table {counts}")
            if "Claim scope" not in table_lines[0]:
                raise RuntimeError(f"{name}: table missing Claim scope header: {table_lines[0]}")


def _write_experiments_ladder_block(md_body: str) -> None:
    exp_p = ROOT / EXPERIMENTS_REL
    existing = exp_p.read_text(encoding="utf-8")
    begin, end = "<!-- MC_LADDER_BEGIN -->", "<!-- MC_LADDER_END -->"
    if begin in existing and end in existing:
        new_txt = existing.split(begin)[0] + begin + "\n" + md_body + "\n" + end + existing.split(end)[1]
    else:
        new_txt = existing.rstrip() + "\n\n" + begin + "\n" + md_body + "\n" + end + "\n"
    low = new_txt.lower()
    for ph in ("ground-truth cortical dynamics", "ground truth cortical dynamics", "evolution did not have to", "evolution didn't have to", "evolution does not need to", "temporal memory emerged without"):
        if ph in low:
            raise RuntimeError(f"forbidden phrase in EXPERIMENTS.md: {ph}")
    _check_markdown_mc_blocks(new_txt)
    exp_p.write_text(new_txt, encoding="utf-8")


def _merge_unique_manifests(existing: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    out = []
    for m in list(existing) + list(new):
        mv = validate_manifest(m)
        h = hashlib.sha256(json.dumps(mv, sort_keys=True).encode("utf-8")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        out.append(mv)
    return out


def _load_calib() -> dict[str, Any]:
    return json.loads((ROOT / CALIB_JSON_REL).read_text(encoding="utf-8"))


def _load_gates() -> dict[str, Any]:
    return json.loads((ROOT / GATES_JSON_REL).read_text(encoding="utf-8"))


def _load_summary() -> dict[str, Any]:
    p = ROOT / SUMMARY_JSON_REL
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "record_type": "measured_minimal_plasticity_ladder_P0_P3_and_REPA",
        "ladder_spec_sha256": ladder_spec_sha256(),
        "preregistration_ref": PREREG_PATH_REL,
        "baseline_freeze_ref": BASELINE_FREEZE_JSON_REL,
        "canonical_ABC_label": CANONICAL_ABC_LABEL,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "controlled_perturbation_matched_count": 0,
        "official_gates": {},
        "rungs": {},
        "manifests": [],
    }


def _refresh_summary_and_write(summary: dict[str, Any]) -> None:
    gates = _load_gates() if (ROOT / GATES_JSON_REL).exists() else {"rungs": {}}
    compact_gates = {}
    for r in RUNGS:
        g = gates.get("rungs", {}).get(r)
        if g is not None and g.get("l0") is not None:
            l1s = g.get("l1_summary")
            l1s_clean = {k: v for k, v in l1s.items() if k != "life_records"} if isinstance(l1s, dict) else None
            compact_gates[r] = {
                "N": g.get("N"), "E_synapses": g.get("E_synapses"), "l0": g["l0"],
                "l1_summary": l1s_clean, "l1_pass": g.get("l1_pass"), "ladder_pass": g.get("ladder_pass"),
            }
    summary["official_gates"] = compact_gates

    for r in RUNGS:
        rb = summary["rungs"].get(r)
        if rb is None:
            continue
        if not rb.get("ladder_pass", False):
            rb["bottleneck_class"] = "plant_or_A_ladder_gate_failure_uninterpretable_for_E"
        else:
            rb["bottleneck_class"] = compute_bottleneck_class(True, rb.get("e_strict"), rb.get("rep_a"))
            if rb.get("rep_a") is not None and "rep_a_above_chance_vs_nl_descriptive" not in rb["rep_a"]:
                rpb = rb["rep_a"]
                a_same = [x for x in rb["a_ref"]["life_records"] if int(x["seed"]) in [int(z) for z in rpb.get("seeds", [])]]
                if a_same:
                    a_c = float(np.mean([x["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for x in a_same]))
                    r_c = float(rpb["per_life_arm_probes"]["contingent"]["q_ro_diff_777_hz"]["mean"])
                    r_s = float(rpb["per_life_arm_probes"]["contingent"]["s_ampa_end_mean"]["mean"])
                    nl_s = float(rpb["per_life_arm_probes"]["no_learning"]["s_ampa_end_mean"]["mean"])
                    rpb["rep_a_above_chance_vs_nl_descriptive"] = bool(rpb["above_chance_vs_no_learning_preregistered"])
                    rpb["rep_a_potentiates_s_ampa_over_life_descriptive"] = bool(r_s > nl_s + 1e-6)
                    rpb["rep_a_cont_readout_within_5hz_of_A_descriptive"] = bool(abs(r_c - a_c) <= 5.0)
                    rpb["rep_a_reward_gating_controls_pass_descriptive"] = bool(rpb["contingent_exceeds_shuffled_and_zero_modulator_mean"])

    if (ROOT / BUDGET_PATH_REL).exists():
        bdoc = load_ladder_budget(BUDGET_PATH_REL)
        assert_within_caps(bdoc)
        counts = counts_by_purpose(bdoc)
        summary["budget_accounting"] = {
            **counts,
            "caps": dict(bdoc["caps"]),
            "per_rung_caps": dict(bdoc["per_rung_caps"]),
            "frozen_rungs_in_budget": sorted(list(bdoc.get("frozen_rung_primaries", {}).keys())),
            "microcircuit_diagnostic_search_count": diagnostic_search_count(load_budget(ROOT / MICRO_BUDGET_PATH_REL)),
            "microcircuit_budget_unchanged": True,
        }

    summary["measured_e_rungs_completed"] = [r for r in RUNGS if summary["rungs"].get(r, {}).get("status") == "completed"]
    summary["skipped_e_rungs"] = [r for r in RUNGS if summary["rungs"].get(r, {}).get("status") == "skipped_ladder_gate_failure"]
    summary["first_point_of_failure"] = compute_first_point_of_failure(summary["rungs"])
    summary["all_f_theta_bitwise_unchanged_during_life"] = bool(
        all(
            (rb.get("e_strict") or {}).get("f_theta_unchanged_all", True) and (rb.get("rep_a") or {}).get("f_theta_unchanged_all", True)
            for rb in summary["rungs"].values()
            if rb.get("status") == "completed"
        )
    )
    summary["claim_scope"] = claim_scope_label("unmatched_prediction", "algorithmic_level_only")
    summary["code_version_at_last_summary_write"] = code_version()
    summary["wall_updated_unix"] = time.time()
    summary["manifests"] = _merge_unique_manifests([], summary.get("manifests", []))
    _atomic_write_json(ROOT / SUMMARY_JSON_REL, summary)
    md = render_ladder_markdown(summary)
    _write_experiments_ladder_block(md)


def _calib_l1_screen(s: dict[str, Any], recs: list[dict[str, Any]], rung: str) -> tuple[bool, dict[str, bool]]:
    ps = s["per_seed_convergence"]
    checks = {
        "all_calib_seeds_pos_777": bool(all(x["gain_vs_no_learning_777_hz"] > 0.0 for x in ps)),
        "all_calib_seeds_pos_ind": bool(all(x["gain_vs_no_learning_ind_hz"] > 0.0 for x in ps)),
        "mean_777_gain_ge_5hz": bool(s["paired_vs_no_learning"]["777"]["contingent"]["diff_summary"]["mean"] >= 5.0),
        "mean_ind_gain_ge_5hz": bool(s["paired_vs_no_learning"]["ind"]["contingent"]["diff_summary"]["mean"] >= 5.0),
        "mean_probe_e_rate_lt_45hz": bool(s["per_life_arm_probes"]["contingent"]["probe_mean_e_rate_hz"]["mean"] < 45.0),
        "nonfinite_ok": bool(all(r["life_arms"]["contingent"]["life_nonfinite_ok"] for r in recs)),
    }
    if rung == "P2":
        pr = s["per_life_arm_probes"]["contingent"]
        checks["target_cue_ds_mean_gt_0"] = bool(pr["target_cue_ds_ampa"]["mean"] > 0.0)
        checks["target_minus_other_mean_gt_0"] = bool(pr["target_minus_other_cue_ds"]["mean"] > 0.0)
        checks["abs_target_minus_abs_uncorr_mean_gt_0"] = bool(pr["abs_target_minus_abs_uncorr_ds"]["mean"] > 0.0)
    return all(checks.values()), checks


def part_calib(args: argparse.Namespace) -> None:
    _assert_baseline_frozen()
    spec_sha = _verify_prereg_hash_lock()
    git_ver = _verify_files_committed_and_pushed([PREREG_PATH_REL])
    rs = ridge_sanity_check()
    ridge_ok = bool(rs["noiseless_r2"] > 0.99 and rs["binary_sanity_acc"] >= 0.95)
    if not ridge_ok:
        raise SystemExit(f"ridge sanity check failed: {rs}")

    t0 = time.perf_counter()
    ctx = make_spawn_context()
    l0_all_records: dict[str, dict[int, list[dict[str, Any]]]] = {r: {i: [] for i in range(len(L0_GRID[r]))} for r in RUNGS}
    manifests: list[dict[str, Any]] = []

    with ctx.Pool(max(1, int(args.workers))) as pool:
        l0_jobs = []
        l0_keys = []
        for r in RUNGS:
            for li, bundle in enumerate(L0_GRID[r]):
                for s in CALIB_SEEDS:
                    _, e_cd, _ = build_selected_configs(r, bundle, MECH_LR_GRID[r][0], s)
                    l0_jobs.append({"rung": r, "topo_kind": r, "cfg_dict": e_cd, "seed": s, "num_threads": 1, "n_fit_trials": 40, "n_test_trials": 60, "li": li})
                    l0_keys.append((r, li, s))
        print(f"[ladder calib] running {len(l0_jobs)} Stage-A L0 jobs on Pool({args.workers})...", flush=True)
        l0_res = pool.map(level0_ladder_worker, l0_jobs, chunksize=1)
        for key, rec in zip(l0_keys, l0_res):
            l0_all_records[key[0]][key[1]].append(rec)
            manifests.append(rec["manifest"])

        per_rung_out: dict[str, Any] = {}
        stage_b_jobs = []
        stage_b_keys = []
        for r in RUNGS:
            l0_cands = []
            l0_sel_idx = None
            for li in range(len(L0_GRID[r])):
                recs = sorted(l0_all_records[r][li], key=lambda x: int(x["seed"]))
                sm = compute_l0_summary(recs, ridge_ok)
                l0_cands.append({"grid_index": li, "bundle": L0_GRID[r][li], "l0_summary": sm, "l0_records_stripped": [{k: v for k, v in x.items() if k != "manifest"} for x in recs]})
                if l0_sel_idx is None and sm["l0_pass"]:
                    l0_sel_idx = li
            if l0_sel_idx is not None:
                bundle = L0_GRID[r][l0_sel_idx]
                for mi, mlr in enumerate(MECH_LR_GRID[r]):
                    for s in CALIB_SEEDS:
                        a_cd, _, _ = build_selected_configs(r, bundle, mlr, s)
                        stage_b_jobs.append({"rung": r, "cfg_dict": a_cd, "seed": s, "num_threads": 1, "life_params": dict(LIFE_DEFAULTS), "mi": mi})
                        stage_b_keys.append((r, mi, s))
            per_rung_out[r] = {
                "l0_candidates": l0_cands,
                "l0_selected_index": l0_sel_idx,
                "l0_calib_pass": l0_sel_idx is not None,
                "l1_candidates": [],
                "l1_selected_index": None,
                "l1_calib_pass": False,
                "calib_pass": False,
                "selected": None,
            }
        print(f"[ladder calib] L0 stage complete; running {len(stage_b_jobs)} Stage-B A L1 jobs on calib seeds {CALIB_SEEDS}...", flush=True)
        stage_b_res: dict[tuple[str, int, int], Any] = {}
        if stage_b_jobs:
            for key, rec in zip(stage_b_keys, pool.imap(eval_ladder_A_worker, stage_b_jobs, chunksize=1)):
                stage_b_res[key] = rec
                manifests.append(rec["manifest"])

    for r in RUNGS:
        pr = per_rung_out[r]
        l0_idx = pr["l0_selected_index"]
        if l0_idx is None:
            continue
        bundle = L0_GRID[r][l0_idx]
        mlr_sel = None
        for mi, mlr in enumerate(MECH_LR_GRID[r]):
            recs = sorted([stage_b_res[(r, mi, s)] for s in CALIB_SEEDS], key=lambda x: int(x["seed"]))
            sm = summarize_ladder_arm_life_runs(recs, r)
            passed, checks = _calib_l1_screen(sm, recs, r)
            _, stripped = [], None
            clean_recs = [{k: v for k, v in x.items() if k != "manifest"} for x in recs]
            pr["l1_candidates"].append({
                "grid_index": mi, "mech_lr": float(mlr), "calib_screen_pass": passed, "calib_checks": checks,
                "summary": sm, "life_records": clean_recs,
            })
            if mlr_sel is None and passed:
                mlr_sel = mi
        pr["l1_selected_index"] = mlr_sel
        if mlr_sel is not None:
            mlr = float(MECH_LR_GRID[r][mlr_sel])
            a_cd0, e_cd0, meta0 = build_selected_configs(r, bundle, mlr, 0)
            pr["l1_calib_pass"] = True
            pr["calib_pass"] = True
            pr["selected"] = {
                "l0_grid_index": int(l0_idx), "mech_lr_grid_index": int(mlr_sel),
                "l0_bundle": bundle, "mech_lr": mlr,
                "a_cfg_template": a_cd0, "e_cfg_template": e_cd0, "meta_params": meta0,
                "bptt_horizon_ms": float(meta0["K_trials_in_win"]) * float(e_cd0["task"]["period_ms"]),
                "topology_sha256": topology_sha256(build_ladder_topology(r)),
            }

    out = {
        "record_type": "measured_ladder_two_stage_calibration_calib_seeds_only",
        "ladder_spec_sha256": spec_sha,
        "ladder_spec": ladder_spec_dict(),
        "preregistration_git_blobs": git_ver,
        "preregistration_ref": PREREG_PATH_REL,
        "calib_seeds": CALIB_SEEDS,
        "gate_seeds_reserved_unused_here": GATE_SEEDS,
        "ridge_sanity": rs,
        "ridge_sanity_ok": ridge_ok,
        "zero_E_strict_or_REPA_meta_training_runs_in_calib": True,
        "per_rung": per_rung_out,
        "selection_rule": "two-stage lowest-grid_index passing calib L0 screen then lowest mech_lr index passing calib L1 directional screen (3/3 positive gain on 777 and ind, mean >=5 Hz on both, probe E rate <45 Hz, P2 selectivity means)",
        "manifests": _merge_unique_manifests([], manifests),
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_time_sec": time.perf_counter() - t0,
    }
    _atomic_write_json(ROOT / CALIB_JSON_REL, out)
    for r in RUNGS:
        pr = out["per_rung"][r]
        sel = pr["selected"]
        print(f"[ladder calib] {r}: l0_sel={pr['l0_selected_index']} l1_sel={pr['l1_selected_index']} calib_pass={pr['calib_pass']} " + (f"mech_lr={sel['mech_lr']} reward_delay_ms={sel['e_cfg_template']['task']['reward_delay_ms']} q_ampa={sel['e_cfg_template']['plant']['q_ampa']}" if sel else "NO SELECTED CANDIDATE"), flush=True)
    print(f"[ladder calib] wrote {CALIB_JSON_REL}; COMMIT AND PUSH before --part gate", flush=True)



def _expected_p3_amended_mech_lr(calib: dict[str, Any]) -> float:
    p3_l1s = calib["per_rung"]["P3"]["l1_candidates"]
    eligible = []
    for c in p3_l1s:
        s = c["summary"]
        m777 = float(s["paired_vs_no_learning"]["777"]["contingent"]["diff_summary"]["mean"])
        mind = float(s["paired_vs_no_learning"]["ind"]["contingent"]["diff_summary"]["mean"])
        er = float(s["per_life_arm_probes"]["contingent"]["probe_mean_e_rate_hz"]["mean"])
        if m777 >= 5.0 and mind >= 5.0 and er < 45.0:
            eligible.append((int(c["grid_index"]), float(c["mech_lr"])))
    if not eligible:
        raise RuntimeError("no P3 calib candidate satisfies amended mean/rate eligibility for A1")
    eligible.sort(key=lambda x: x[0])
    return float(eligible[0][1])


def _selected_configs_from_calib_and_amend(calib: dict[str, Any], amend: dict[str, Any] | None) -> dict[str, dict[str, Any] | None]:
    out = {r: copy.deepcopy(calib["per_rung"][r]["selected"]) for r in RUNGS}
    if amend is None:
        return out
    if amend.get("amendment_id") != "A1_P3_calib_to_gate_advancement":
        raise RuntimeError(f"unknown amendment_id: {amend.get('amendment_id')}")
    for r in ("P0", "P1", "P2"):
        if amend.get("locked_base_selections", {}).get(r) != calib["per_rung"][r]["selected"]:
            raise RuntimeError(f"amendment must not alter locked P0/P1/P2 selection for {r}")
    p3_sel = copy.deepcopy(amend["selected_overrides"]["P3"])
    exp_mlr = _expected_p3_amended_mech_lr(calib)
    if abs(float(p3_sel["mech_lr"]) - exp_mlr) > 1e-15:
        raise RuntimeError(f"P3 amendment mech_lr {p3_sel['mech_lr']} != mechanical expected {exp_mlr}")
    if int(p3_sel["l0_grid_index"]) != int(calib["per_rung"]["P3"]["l0_selected_index"]):
        raise RuntimeError("P3 amendment l0_bundle must equal base calib L0-selected bundle")
    out["P3"] = p3_sel
    return out


def part_make_calib_amendment(args: argparse.Namespace) -> None:
    _assert_baseline_frozen()
    spec_sha = _verify_prereg_hash_lock()
    _verify_files_committed_and_pushed([PREREG_PATH_REL, CALIB_JSON_REL])
    calib = _load_calib()
    if calib.get("ladder_spec_sha256") != spec_sha:
        raise SystemExit("base calib spec hash mismatch")
    mlr = _expected_p3_amended_mech_lr(calib)
    l0_idx = int(calib["per_rung"]["P3"]["l0_selected_index"])
    bundle = copy.deepcopy(L0_GRID["P3"][l0_idx])
    _, e_cd0, meta0 = build_selected_configs("P3", bundle, mlr, 0)
    sel = {
        "l0_grid_index": l0_idx,
        "mech_lr_grid_index": next(i for i, v in enumerate(MECH_LR_GRID["P3"]) if abs(v - mlr) < 1e-15),
        "l0_bundle": bundle, "mech_lr": mlr,
        "meta_params": meta0, "bptt_horizon_ms": float(meta0["K_trials_in_win"]) * float(e_cd0["task"]["period_ms"]),
        "via_amendment": "A1_P3_calib_to_gate_advancement",
    }
    # verify matches what _selected_configs_from_calib_and_amend expects for l0_bundle/mech_lr
    doc = {
        "record_type": "pre_run_amendment_A1_mechanical_selection_from_immutable_base_calib",
        "amendment_id": "A1_P3_calib_to_gate_advancement",
        "preregistration_amendment_ref": f"{PREREG_PATH_REL} (Pre-Run Amendment A1 section, committed before official gate)",
        "base_calib_json_rel": CALIB_JSON_REL,
        "base_calib_json_sha256": sha256_file(ROOT / CALIB_JSON_REL),
        "ladder_spec_sha256": spec_sha,
        "zero_official_gate_or_E_seeds_touched_at_amendment": True,
        "locked_base_selections": {r: calib["per_rung"][r]["selected"] for r in ("P0", "P1", "P2")},
        "selected_overrides": {"P3": sel},
        "mechanical_rule": "P3 lowest grid_index mech_lr in base calib with mean gain >=5 Hz on 777 and ind and mean probe E rate <45 Hz; official fresh-seed 61-66 L0/L1 gates remain binding",
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
    }
    ap = ROOT / AMEND_JSON_REL
    if ap.exists():
        old = json.loads(ap.read_text(encoding="utf-8"))
        if old != doc:
            raise SystemExit(f"amendment JSON already exists and differs (never overwrite amendments): {ap}")
        print(f"[ladder A1] amendment JSON identical and already present: {ap}", flush=True)
        return
    _atomic_write_json(ap, doc)
    print(f"[ladder A1] wrote {AMEND_JSON_REL} selecting P3 mech_lr={mlr} (l0_idx={l0_idx}); COMMIT AND PUSH before --part gate", flush=True)

def part_gate(args: argparse.Namespace) -> None:
    _assert_baseline_frozen()
    spec_sha = _verify_prereg_hash_lock()
    verify_list = [PREREG_PATH_REL, CALIB_JSON_REL]
    amend_p = ROOT / AMEND_JSON_REL
    amend = None
    if amend_p.exists():
        verify_list.append(AMEND_JSON_REL)
    _verify_files_committed_and_pushed(verify_list)
    calib = _load_calib()
    if calib.get("ladder_spec_sha256") != spec_sha:
        raise SystemExit("calib JSON ladder_spec_sha256 mismatch with code spec")
    if amend_p.exists():
        amend = json.loads(amend_p.read_text(encoding="utf-8"))
        if amend.get("base_calib_json_sha256") != sha256_file(ROOT / CALIB_JSON_REL) or amend.get("ladder_spec_sha256") != spec_sha:
            raise SystemExit("amendment base calib sha256 or spec hash mismatch")
    selected_by_rung = _selected_configs_from_calib_and_amend(calib, amend)
    rs = ridge_sanity_check()
    ridge_ok = bool(rs["noiseless_r2"] > 0.99 and rs["binary_sanity_acc"] >= 0.95)
    gates_rel_hash = sha256_file(ROOT / CALIB_JSON_REL)

    t0 = time.perf_counter()
    l0_jobs, l0_keys = [], []
    a_jobs, a_keys = [], []
    cfg_cache: dict[str, tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = {}

    for r in RUNGS:
        sel = selected_by_rung[r]
        if sel is None:
            continue
        for s in GATE_SEEDS:
            a_cd, e_cd, meta = build_selected_configs(r, sel["l0_bundle"], sel["mech_lr"], s)
            cfg_cache[f"{r}:{s}"] = (a_cd, e_cd, meta)
            l0_jobs.append({"rung": r, "topo_kind": r, "cfg_dict": e_cd, "seed": s, "num_threads": 1, "n_fit_trials": 40, "n_test_trials": 60})
            l0_keys.append((r, s))
            if r == "P3":
                e_ff = copy.deepcopy(e_cd)
                e_ff["task"]["params"]["g_tonic_amp"] = float(P3_FF_G_TONIC_AMP)
                l0_jobs.append({"rung": "P3", "topo_kind": "P3_ff", "cfg_dict": e_ff, "seed": s, "num_threads": 1, "n_fit_trials": 40, "n_test_trials": 60, "is_ff": True})
                l0_keys.append(("P3_ff", s))
            a_jobs.append({"rung": r, "cfg_dict": a_cd, "seed": s, "num_threads": 1, "life_params": dict(LIFE_DEFAULTS)})
            a_keys.append((r, s))

    ctx = make_spawn_context()
    with ctx.Pool(max(1, int(args.workers))) as pool:
        l0_res = pool.map(level0_ladder_worker, l0_jobs, chunksize=1)
        a_res = pool.map(eval_ladder_A_worker, a_jobs, chunksize=1)

    l0_by: dict[Any, list[dict[str, Any]]] = {}
    ff_by: dict[str, list[dict[str, Any]]] = {}
    for k, rec in zip(l0_keys, l0_res):
        if isinstance(k[0], str) and k[0] == "P3_ff":
            ff_by.setdefault("P3", []).append(rec)
        else:
            l0_by.setdefault(k, []).append(rec)
    a_by: dict[Any, list[dict[str, Any]]] = {}
    for k, rec in zip(a_keys, a_res):
        a_by.setdefault(k, []).append(rec)

    per_rung: dict[str, Any] = {}
    all_manifests: list[dict[str, Any]] = []
    for r in RUNGS:
        sel = selected_by_rung[r]
        if sel is None:
            per_rung[r] = {"calib_pass": False, "l0_pass": False, "l1_pass": False, "ladder_pass": False, "l0": None, "l1_summary": None, "l1_checks": None, "N": build_ladder_topology(r).N, "E_synapses": build_ladder_topology(r).E}
            continue
        l0_recs = [l0_by[(r, s)][0] for s in GATE_SEEDS]
        a_recs = [a_by[(r, s)][0] for s in GATE_SEEDS]
        ff_recs = None
        if r == "P3":
            ff_recs = [rec for rec in l0_res if rec.get("topo_kind") == "P3_ff"]
            ff_recs.sort(key=lambda x: int(x["seed"]))

        l0_sum = compute_l0_summary(l0_recs, ridge_ok, ff_recs)
        l1_sum = summarize_ladder_arm_life_runs(a_recs, r)
        l1_pass, l1_checks = compute_l1_official_pass(l1_sum, a_recs, r)
        ladder_pass = bool(l0_sum["l0_pass"] and l1_pass)
        l1s_packed, m_a = attach_records(l1_sum, a_recs)
        l1s_clean = {k: v for k, v in l1s_packed.items() if k != "life_records"}
        a_life_records = [{k: v for k, v in rec.items() if k != "manifest"} for rec in a_recs]
        l0_records_clean = [{k: v for k, v in rec.items() if k != "manifest"} for rec in l0_recs]
        for rec in l0_recs:
            all_manifests.append(rec["manifest"])
        all_manifests.extend(m_a)
        if ff_recs is not None:
            for rec in ff_recs:
                all_manifests.append(rec["manifest"])

        _, e_cd0, meta0 = build_selected_configs(r, sel["l0_bundle"], sel["mech_lr"], 0)
        topo = build_ladder_topology(r)
        per_rung[r] = {
            "calib_pass": True,
            "l0_pass": l0_sum["l0_pass"],
            "l1_pass": l1_pass,
            "l1_checks": l1_checks,
            "ladder_pass": ladder_pass,
            "l0": l0_sum,
            "l1_summary": l1s_clean,
            "l0_records": l0_records_clean,
            "a_life_records_gate_seeds": a_life_records,
            "N": int(topo.N),
            "E_synapses": int(topo.E),
            "topology_sha256": topology_sha256(topo),
            "l0_bundle": sel["l0_bundle"],
            "mech_lr": sel["mech_lr"],
            "e_cfg_template": e_cd0,
            "meta_params": meta0,
            "distill_params": dict(REPA_DISTILL_DEFAULTS),
            "bptt_horizon_ms": float(meta0["K_trials_in_win"]) * float(e_cd0["task"]["period_ms"]),
            "gate_seeds": GATE_SEEDS,
            "via_amendment_A1": bool(r == "P3" and amend is not None),
        }
        print(f"[ladder gate] {r}: l0_pass={l0_sum['l0_pass']} (mean acc {l0_sum['mean_target_acc_ro_bins_all']:.3f}) l1_pass={l1_pass} ladder_pass={ladder_pass} L1 checks={l1_checks}", flush=True)

    out = {
        "record_type": "measured_official_ladder_L0_L1_gates_fresh_seeds_61_66",
        "ladder_spec_sha256": spec_sha,
        "preregistration_ref": PREREG_PATH_REL,
        "calib_json_sha256": gates_rel_hash,
        "gate_seeds": GATE_SEEDS,
        "ridge_sanity": rs,
        "ridge_sanity_ok": ridge_ok,
        "rungs": per_rung,
        "manifests": _merge_unique_manifests([], all_manifests),
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "code_version": code_version(),
        "wall_time_sec": time.perf_counter() - t0,
    }
    _atomic_write_json(ROOT / GATES_JSON_REL, out)
    print(f"[ladder gate] wrote {GATES_JSON_REL}; COMMIT AND PUSH before --part init_budget", flush=True)


def part_init_budget(args: argparse.Namespace) -> None:
    _assert_baseline_frozen()
    spec_sha = _verify_prereg_hash_lock()
    _verify_files_committed_and_pushed([PREREG_PATH_REL, CALIB_JSON_REL, GATES_JSON_REL])
    gates = _load_gates()
    if gates.get("ladder_spec_sha256") != spec_sha:
        raise SystemExit("gates JSON spec hash mismatch")

    bp = ROOT / BUDGET_PATH_REL
    if not bp.exists():
        init_ladder_budget(
            bp, ROOT / MICRO_BUDGET_PATH_REL, preregistration_ref=PREREG_PATH_REL,
            rung_order=list(RUNGS), primary_seeds=list(PRIMARY_SEEDS), repa_seeds=list(REPA_SEEDS),
        )
    for r in RUNGS:
        g = gates["rungs"][r]
        if not g.get("ladder_pass"):
            print(f"[ladder init_budget] rung {r} ladder_pass=False -> NOT frozen; E and REP-A will be skipped", flush=True)
            continue
        ladder_summary = {
            "ladder_pass": True, "l0_pass": True, "l1_pass": True,
            "ladder_evidence_ref": GATES_JSON_REL, "official_gates_json_sha256": sha256_file(ROOT / GATES_JSON_REL),
            "gate_seeds": GATE_SEEDS, "l0_mean_target_acc": g["l0"]["mean_target_acc_ro_bins_all"],
            "l1_gain_777_mean_hz": g["l1_summary"]["paired_vs_no_learning"]["777"]["contingent"]["diff_summary"]["mean"],
        }
        h = freeze_rung_primary(
            bp, r, g["meta_params"], g["e_cfg_template"], ladder_summary,
            pre_registration_ref=PREREG_PATH_REL, distill_params=dict(REPA_DISTILL_DEFAULTS),
            ladder_verified_task_dict=g["e_cfg_template"]["task"],
        )
        e_s = copy.deepcopy(g["e_cfg_template"])
        e_s["seed"] = int(PRIMARY_SEEDS[0])
        e_s["params"]["rule_init_seed"] = int(PRIMARY_SEEDS[0]) * 1000003 + 55001
        if diff_flat(load_ladder_budget(bp)["frozen_rung_primaries"][r]["flat"], full_flat_paths(g["meta_params"], e_s)) != {}:
            raise RuntimeError(f"per-seed E cfg diff vs frozen primary not empty for {r}")
        print(f"[ladder init_budget] froze {r} primary sha256={h}", flush=True)
    assert_within_caps(load_ladder_budget(bp))
    print(f"[ladder init_budget] budget ready at {bp}; COMMIT AND PUSH before training", flush=True)


def _reconcile_budget_and_jobs(
    bp: Path,
    purpose: str,
    rung: str,
    arm_label: str,
    jobs: list[dict[str, Any]],
    frozen_flat: dict[str, Any],
    frozen_sha: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    bdoc = load_ladder_budget(bp)
    existing = {
        int(r["seed"]): r
        for r in bdoc["runs"]
        if r["purpose"] == purpose and r["rung"] == rung
    }
    new_specs = []
    new_jobs = []
    retry_eids = []
    retry_specs = []
    retry_jobs = []
    ready_jobs = []

    for j in jobs:
        s = int(j["seed"])
        spec = {
            "rung": rung, "purpose": purpose, "label": j["label"], "arm": arm_label,
            "meta": j["meta"], "cfg_dict": j["cfg_dict"], "pre_registration_ref": PREREG_PATH_REL,
            "allowed_axis_overrides": [], "purpose_note": f"Pre-registered ladder {purpose} on {rung} seed {s}",
        }
        if purpose == PURPOSE_REPA:
            spec["distill_params"] = j["distill_params"]
        if diff_flat(frozen_flat, full_flat_paths(j["meta"], j["cfg_dict"])) != {}:
            raise RuntimeError(f"job config diff vs frozen primary non-empty for {rung} seed {s}")
        ck_exists = Path(j["ckpt_path"]).exists()
        if s in existing:
            eid = int(existing[s]["entry_id"])
            j["budget_entry_id"] = eid
            if ck_exists and existing[s].get("status") != "started":
                ready_jobs.append(j)
            else:
                retry_eids.append(eid)
                retry_specs.append(spec)
                retry_jobs.append(j)
        else:
            new_specs.append(spec)
            new_jobs.append(j)

    eids_map: dict[int, int] = {}
    if new_specs:
        new_ids = register_ladder_runs_batch(bp, new_specs)
        for j, eid in zip(new_jobs, new_ids):
            j["budget_entry_id"] = int(eid)
            eids_map[id(j)] = int(eid)
    if retry_eids:
        retry_ladder_entries(bp, retry_eids, retry_specs, reason="infrastructure_restart_or_recovery_identical_frozen_snapshot")

    all_listed = list(new_jobs) + list(retry_jobs) + list(ready_jobs)
    assert len(all_listed) == len(jobs)
    return jobs, {int(j["seed"]): int(j["budget_entry_id"]) for j in jobs}


def part_rung_e(args: argparse.Namespace) -> None:
    _assert_baseline_frozen()
    rung = str(args.rung)
    if rung not in RUNGS:
        raise SystemExit(f"rung must be in {RUNGS}")
    _verify_prereg_hash_lock()
    files_to_verify = [PREREG_PATH_REL, GATES_JSON_REL, BUDGET_PATH_REL]
    if not args.allow_uncommitted_budget_recovery:
        _verify_files_committed_and_pushed(files_to_verify)

    gates = _load_gates()
    summary = _load_summary()
    bp = ROOT / BUDGET_PATH_REL
    bdoc = load_ladder_budget(bp)
    topo = build_ladder_topology(rung)

    summary["manifests"] = list(summary.get("manifests", []))
    for r_other in RUNGS:
        if gates["rungs"][r_other].get("ladder_pass") is False and r_other not in summary["rungs"]:
            summary["rungs"][r_other] = {
                "status": "skipped_ladder_gate_failure", "ladder_pass": False, "l0_pass": False, "l1_pass": False,
                "uninterpretable_due_to_ladder_failure": True, "skipped_due_to_ladder_gate_failure": True,
                "e_strict": None, "a_ref": None, "rep_a": None, "budget_runs_spent_e": 0, "budget_runs_spent_repa": 0,
            }

    if rung not in bdoc.get("frozen_rung_primaries", {}):
        summary["rungs"][rung] = {
            "status": "skipped_ladder_gate_failure", "ladder_pass": False, "l0_pass": False, "l1_pass": False,
            "uninterpretable_due_to_ladder_failure": True, "skipped_due_to_ladder_gate_failure": True,
            "e_strict": None, "a_ref": None, "rep_a": None, "budget_runs_spent_e": 0, "budget_runs_spent_repa": 0,
            "N": int(topo.N), "E_synapses": int(topo.E),
        }
        _refresh_summary_and_write(summary)
        print(f"[ladder rung_e] {rung} skipped due to ladder_pass=False; wrote summary", flush=True)
        return

    rb_existing = summary["rungs"].get(rung)
    if rb_existing and rb_existing.get("status") == "completed" and not args.force:
        print(f"[ladder rung_e] {rung} already completed in summary; skipping (pass --force to recompute summary from existing life records is not enabled)", flush=True)
        return

    fp = bdoc["frozen_rung_primaries"][rung]
    meta = copy.deepcopy(fp["meta"])
    e_cfg_base = copy.deepcopy(fp["cfg_dict"])
    g = gates["rungs"][rung]

    # A cfg from selected candidate via build_selected_configs with exact selected l0_bundle/mech_lr
    from ncalive_brain.microcircuit.ladder_spec import build_selected_configs as _bsc
    sel_l0 = g["l0_bundle"]
    sel_mlr = g["mech_lr"]

    jobs = build_e_train_jobs(rung, list(PRIMARY_SEEDS), meta, e_cfg_base, WORK_ROOT / rung)

    _, seed_to_eid = _reconcile_budget_and_jobs(
        bp, PURPOSE_PRIMARY, rung, "E-strict", jobs, fp["flat"], fp["sha256"]
    )

    t0 = time.perf_counter()
    lp = dict(LIFE_DEFAULTS)
    train_summaries: list[dict[str, Any]] = []
    life_records: list[dict[str, Any]] = []
    bdoc_now = load_ladder_budget(bp)
    started_eids = {int(r["entry_id"]) for r in bdoc_now["runs"] if r["status"] == "started"}
    todo_train = [j for j in jobs if (not Path(j["ckpt_path"]).exists()) or int(j["budget_entry_id"]) in started_eids]

    ctx = make_spawn_context()
    with ctx.Pool(max(1, int(args.workers))) as pool:
        if todo_train:
            print(f"[ladder rung_e {rung}] training {len(todo_train)} E-strict jobs (120 updates each) on Pool({args.workers})...", flush=True)
            try:
                for summ in pool.imap_unordered(meta_train_ladder_worker, todo_train, chunksize=1):
                    validate_manifest(summ["manifest"])
                    train_summaries.append(summ)
                    eid = int(next(j["budget_entry_id"] for j in todo_train if int(j["seed"]) == int(summ["seed"])))
                    complete_ladder_run(bp, eid, "completed_training", {
                        "ckpt_path": summ["ckpt_path"], "wall_sec": summ["wall_sec"], "final_loss_task": summ["final_loss_task"],
                        "final_mean_rate_hz": summ["final_mean_rate_hz"], "rule_frozen": summ["rule_frozen"],
                        "nonfinite_losses": summ["nonfinite_losses"], "nonfinite_grad_skips": summ["nonfinite_grad_skips"],
                    })
                    print(f"[ladder rung_e {rung}] trained {len(train_summaries)}/{len(todo_train)} seed={summ['seed']} wall={summ['wall_sec']:.1f}s final_loss_task={summ['final_loss_task']}", flush=True)
            except BaseException as exc:
                for j in todo_train:
                    eid = int(j["budget_entry_id"])
                    cur = next((r for r in load_ladder_budget(bp)["runs"] if int(r["entry_id"]) == eid), None)
                    if cur and cur.get("status") == "started":
                        complete_ladder_run(bp, eid, "failed_or_aborted", {"error": str(exc)[:500], "still_counted_forever": True})
                raise
        else:
            print(f"[ladder rung_e {rung}] all E checkpoints already exist; skipping training, running life eval", flush=True)

        life_jobs = []
        for s in PRIMARY_SEEDS:
            ck = WORK_ROOT / rung / "e_rules" / f"E-strict_seed{s}.pt"
            if not ck.exists():
                raise SystemExit(f"E checkpoint missing after training for {rung} seed {s}: {ck}")
            life_jobs.append(build_e_life_job_for_ckpt(str(ck), "E-strict", lp))
            a_cd, _, _ = _bsc(rung, sel_l0, sel_mlr, int(s))
            life_jobs.append(build_a_life_job(rung, a_cd, int(s), lp))
        print(f"[ladder rung_e {rung}] evaluating {len(life_jobs)} life jobs (E and paired A) on Pool({args.workers})...", flush=True)
        recs_jsonl = WORK_ROOT / rung / "life_records.jsonl"
        recs_jsonl.parent.mkdir(parents=True, exist_ok=True)
        life_done = 0
        try:
            for rec in pool.imap_unordered(eval_ladder_any_life_job, life_jobs, chunksize=1):
                validate_manifest(rec["manifest"])
                life_records.append(rec)
                life_done += 1
                with open(recs_jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, allow_nan=False) + "\n")
                print(f"[ladder rung_e {rung}] life {life_done}/{len(life_jobs)} arm={rec['arm']} seed={rec['seed']} cont777={rec['life_arms']['contingent']['probe_777_q_ro']['diff_hz']:.2f} nl777={rec['life_arms']['no_learning']['probe_777_q_ro']['diff_hz']:.2f} s_end={rec['life_arms']['contingent']['s_ampa_end_mean']:.3f}", flush=True)
        except BaseException:
            raise

    e_recs = sorted([r for r in life_records if r["arm"] == "E-strict"], key=lambda x: int(x["seed"]))
    a_recs = sorted([r for r in life_records if r["arm"] == "A"], key=lambda x: int(x["seed"]))
    if len(e_recs) != len(PRIMARY_SEEDS) or len(a_recs) != len(PRIMARY_SEEDS):
        raise RuntimeError(f"expected {len(PRIMARY_SEEDS)} E and A life records, got {len(e_recs)} and {len(a_recs)}")

    e_sum = summarize_ladder_arm_life_runs(e_recs, rung)
    a_sum = summarize_ladder_arm_life_runs(a_recs, rung)
    e_blk, m_e = attach_records(e_sum, e_recs)
    a_blk, m_a = attach_records(a_sum, a_recs)
    e_blk["mechanism_origin"] = "meta_learned_functional_objective"
    a_blk["mechanism_origin"] = "mechanistic_teacher"
    e_blk["training_signal"] = e_recs[0]["manifest"]["training_signal"]
    a_blk["training_signal"] = a_recs[0]["manifest"]["training_signal"]

    # Paired E minus A comparisons on identical life/probe seeds & streams
    e_q777 = [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for r in e_recs]
    a_q777 = [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for r in a_recs]
    e_g777 = [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] - r["life_arms"]["no_learning"]["probe_777_q_ro"]["diff_hz"] for r in e_recs]
    a_g777 = [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] - r["life_arms"]["no_learning"]["probe_777_q_ro"]["diff_hz"] for r in a_recs]

    prev_repa = (rb_existing or {}).get("rep_a")
    rb_new = {
        "status": "completed",
        "rung": rung,
        "ladder_pass": True,
        "l0_pass": True,
        "l1_pass": True,
        "uninterpretable_due_to_ladder_failure": False,
        "skipped_due_to_ladder_gate_failure": False,
        "N": int(topo.N),
        "E_synapses": int(topo.E),
        "topology_sha256": topology_sha256(topo),
        "primary_seeds": list(PRIMARY_SEEDS),
        "bptt_horizon_ms": float(meta["K_trials_in_win"]) * float(e_cfg_base["task"]["period_ms"]),
        "arm_diets": {
            "E-strict": {"mode": "E-strict", "allowed_groups": list(STRICT_E_GROUPS), "K_latent": int(meta["K_latent"]), "mechanism_origin": "meta_learned_functional_objective"},
            "A": {"mode": "mechanistic", "mechanism_origin": "mechanistic_teacher", "mech_lr": sel_mlr},
        },
        "e_strict": e_blk,
        "a_ref": a_blk,
        "rep_a": prev_repa,
        "paired_e_vs_a_contingent_q_ro_777": paired_diff_stats(e_q777, a_q777),
        "paired_e_gain_vs_a_gain_777": paired_diff_stats(e_g777, a_g777),
        "strict_diet_groups": list(STRICT_E_GROUPS),
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
    }
    summary["rungs"][rung] = rb_new
    summary["manifests"] = _merge_unique_manifests(summary.get("manifests", []), m_e + m_a + [s["manifest"] for s in train_summaries])

    for j in jobs:
        eid = int(seed_to_eid[int(j["seed"])])
        bdoc_c = load_ladder_budget(bp)
        entry = next(r for r in bdoc_c["runs"] if int(r["entry_id"]) == eid)
        prev_out = dict(entry.get("outcome") or {})
        conv_info = next((x for x in e_blk["per_seed_convergence"] if int(x["seed"]) == int(j["seed"])), None)
        prev_out["life_eval"] = {
            "summary_json": SUMMARY_JSON_REL, "per_seed_convergence_record": conv_info,
            "group_emergent_supported": e_blk["emergent_reward_gated_credit_assignment_supported"],
            "f_theta_unchanged_all_life_arms": e_blk["f_theta_unchanged_all"],
        }
        complete_ladder_run(bp, eid, "completed", prev_out)

    _refresh_summary_and_write(summary)
    print(
        f"[ladder rung_e {rung}] DONE: E conv {e_blk['n_seeds_converged']}/{e_blk['n_seeds']} above_chance={e_blk['above_chance_vs_no_learning_preregistered']} "
        f"existence_supported={e_blk['emergent_reward_gated_credit_assignment_supported']} "
        f"cont-nl 777={e_blk['paired_vs_no_learning']['777']['contingent']['diff_summary']['mean']:+.3f}Hz | "
        f"A conv {a_blk['n_seeds_converged']}/{a_blk['n_seeds']} cont-nl 777={a_blk['paired_vs_no_learning']['777']['contingent']['diff_summary']['mean']:+.3f}Hz; "
        f"COMMIT AND PUSH budget+summary+EXPERIMENTS before next rung",
        flush=True,
    )


def part_run_repa(args: argparse.Namespace) -> None:
    _assert_baseline_frozen()
    rung = str(args.rung)
    if rung not in RUNGS:
        raise SystemExit(f"rung must be in {RUNGS}")
    _verify_prereg_hash_lock()
    if not args.allow_uncommitted_budget_recovery:
        _verify_files_committed_and_pushed([PREREG_PATH_REL, GATES_JSON_REL, BUDGET_PATH_REL])

    summary = _load_summary()
    rb = summary["rungs"].get(rung)
    if not rb or rb.get("status") != "completed" or not rb.get("ladder_pass"):
        raise SystemExit(f"cannot run REP-A on {rung}: rung_e must be completed with ladder_pass=True first")

    bp = ROOT / BUDGET_PATH_REL
    bdoc = load_ladder_budget(bp)
    fp = bdoc["frozen_rung_primaries"][rung]
    meta = copy.deepcopy(fp["meta"])
    e_cfg_base = copy.deepcopy(fp["cfg_dict"])
    distill_params = copy.deepcopy(fp["distill_params"])

    from ncalive_brain.microcircuit.ladder_spec import build_selected_configs as _bsc
    gates = _load_gates()
    sel_l0 = gates["rungs"][rung]["l0_bundle"]
    sel_mlr = gates["rungs"][rung]["mech_lr"]

    a_cfg_by_seed = {int(s): _bsc(rung, sel_l0, sel_mlr, int(s))[0] for s in REPA_SEEDS}
    jobs = build_repa_train_jobs(rung, list(REPA_SEEDS), meta, e_cfg_base, distill_params, a_cfg_by_seed, WORK_ROOT / rung)

    _, seed_to_eid = _reconcile_budget_and_jobs(
        bp, PURPOSE_REPA, rung, "REP-A", jobs, fp["flat"], fp["sha256"]
    )

    bdoc_now = load_ladder_budget(bp)
    started_eids = {int(r["entry_id"]) for r in bdoc_now["runs"] if r["status"] == "started"}
    todo_train = [j for j in jobs if (not Path(j["ckpt_path"]).exists()) or int(j["budget_entry_id"]) in started_eids]

    t0 = time.perf_counter()
    train_summaries: list[dict[str, Any]] = []
    repa_life_recs: list[dict[str, Any]] = []
    ctx = make_spawn_context()
    with ctx.Pool(max(1, int(args.workers))) as pool:
        if todo_train:
            print(f"[ladder REP-A {rung}] distilling {len(todo_train)} REP-A supervised jobs (diagnostic, NOT emergence) on Pool({args.workers})...", flush=True)
            try:
                for summ in pool.imap_unordered(distill_rep_a_worker, todo_train, chunksize=1):
                    validate_manifest(summ["manifest"])
                    if summ["manifest"]["arm"] != "REP-A" or summ["manifest"]["mechanism_origin"] != "distilled_from_teacher":
                        raise RuntimeError(f"REP-A manifest mislabeled: {summ['manifest']['arm']}, {summ['manifest']['mechanism_origin']}")
                    train_summaries.append(summ)
                    eid = int(next(j["budget_entry_id"] for j in todo_train if int(j["seed"]) == int(summ["seed"])))
                    complete_ladder_run(bp, eid, "completed_distillation", {
                        "ckpt_path": summ["ckpt_path"], "wall_sec": summ["wall_sec"],
                        "final_loss_sa_nmse": summ["final_loss_sa_nmse"], "final_10ep_mean_loss_sa_nmse": summ["final_10ep_mean_loss_sa_nmse"],
                        "val_s_ampa_nrmse_mean_per_seed": summ["val_s_ampa_nrmse_mean_per_seed"],
                        "val_s_ampa_corr_mean_per_seed": summ["val_s_ampa_corr_mean_per_seed"],
                        "note": "REP-A supervised distillation diagnostic, distilled_from_teacher, never emergence",
                    })
                    print(f"[ladder REP-A {rung}] distilled {len(train_summaries)}/{len(todo_train)} seed={summ['seed']} val_nrmse={summ['val_s_ampa_nrmse_mean_per_seed']:.4f} wall={summ['wall_sec']:.1f}s", flush=True)
            except BaseException as exc:
                for j in todo_train:
                    eid = int(j["budget_entry_id"])
                    cur = next((r for r in load_ladder_budget(bp)["runs"] if int(r["entry_id"]) == eid), None)
                    if cur and cur.get("status") == "started":
                        complete_ladder_run(bp, eid, "failed_or_aborted", {"error": str(exc)[:500], "still_counted_forever": True})
                raise
        else:
            print(f"[ladder REP-A {rung}] all REP-A checkpoints already exist; running life eval only", flush=True)

        life_jobs = [
            build_e_life_job_for_ckpt(str(WORK_ROOT / rung / "repa_rules" / f"REP-A_seed{s}.pt"), "REP-A", LIFE_DEFAULTS)
            for s in REPA_SEEDS
        ]
        print(f"[ladder REP-A {rung}] evaluating {len(life_jobs)} REP-A life jobs (A and E reused on identical seeds/streams)...", flush=True)
        for rec in pool.imap_unordered(eval_ladder_any_life_job, life_jobs, chunksize=1):
            if rec["arm"] != "REP-A" or rec["manifest"]["mechanism_origin"] != "distilled_from_teacher":
                raise RuntimeError(f"REP-A life record mislabeled: {rec['arm']} / {rec['manifest']['mechanism_origin']}")
            validate_manifest(rec["manifest"])
            repa_life_recs.append(rec)
            print(f"[ladder REP-A {rung}] life done {len(repa_life_recs)}/{len(life_jobs)} seed={rec['seed']} cont777={rec['life_arms']['contingent']['probe_777_q_ro']['diff_hz']:.2f} nl777={rec['life_arms']['no_learning']['probe_777_q_ro']['diff_hz']:.2f}", flush=True)

    repa_life_recs.sort(key=lambda x: int(x["seed"]))
    if [int(r["seed"]) for r in repa_life_recs] != list(REPA_SEEDS):
        raise RuntimeError(f"REP-A life seeds mismatch: {[r['seed'] for r in repa_life_recs]}")
    if any(not r["f_theta_unchanged_all_life_arms"] for r in repa_life_recs):
        raise RuntimeError("REP-A f_theta changed during life — invariant violation")

    rep_sum = summarize_ladder_arm_life_runs(repa_life_recs, rung)
    rep_blk, m_repa_life = attach_records(rep_sum, repa_life_recs)
    rep_blk["mechanism_origin"] = "distilled_from_teacher"
    rep_blk["arm"] = "REP-A"
    rep_blk["training_signal"] = repa_life_recs[0]["manifest"]["training_signal"]
    rep_blk["note_not_emergence"] = "REP-A is supervised distillation of A's s_* trajectories into E's rule class; never counted as emergent plasticity."

    # Aggregate val metrics from ckpts (works for both fresh and resumed runs)
    nrmse_s, corr_s, dir_s, last10_s = [], [], [], []
    for s in REPA_SEEDS:
        ck = load_checkpoint_file(str(WORK_ROOT / rung / "repa_rules" / f"REP-A_seed{s}.pt"), map_location="cpu")
        vm = ck["val_closed_loop_fidelity"]
        nrmse_s.append(float(np.mean([v["val_s_ampa_nrmse"] for v in vm])))
        corr_s.append(float(np.mean([v["s_ampa_corr"] for v in vm])))
        dir_s.append(float(np.mean([v["delta_s_sign_agreement"] for v in vm])))
        last10_s.append(float(np.mean([r["loss_sa_nmse"] for r in ck["curve"][-10:]])))
    nrmse_mean = float(np.mean(nrmse_s))
    corr_mean = float(np.mean(corr_s))
    rep_blk["val_s_ampa_nrmse_mean"] = nrmse_mean
    rep_blk["val_s_ampa_nrmse_per_seed"] = nrmse_s
    rep_blk["val_s_ampa_corr_mean"] = corr_mean
    rep_blk["val_s_ampa_corr_per_seed"] = corr_s
    rep_blk["delta_s_sign_agreement_mean"] = float(np.mean(dir_s))
    rep_blk["final_10ep_mean_loss_sa_nmse_across_seeds"] = float(np.mean(last10_s))
    rep_blk["rep_a_offline_closed_loop_fit_good"] = bool(nrmse_mean <= 0.5 and corr_mean >= 0.5)
    rep_blk["rep_a_closed_loop_functional_learning_supported"] = bool(rep_blk["emergent_reward_gated_credit_assignment_supported"])
    a_cont_q777_same = float(np.mean([r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for r in [x for x in rb["a_ref"]["life_records"] if int(x["seed"]) in REPA_SEEDS]]))
    rep_cont_q777_mean = float(rep_blk["per_life_arm_probes"]["contingent"]["q_ro_diff_777_hz"]["mean"])
    rep_cont_s_end = float(rep_blk["per_life_arm_probes"]["contingent"]["s_ampa_end_mean"]["mean"])
    rep_blk["rep_a_above_chance_vs_nl_descriptive"] = bool(rep_blk["above_chance_vs_no_learning_preregistered"])
    rep_blk["rep_a_potentiates_s_ampa_over_life_descriptive"] = bool(rep_cont_s_end > float(rep_blk["per_life_arm_probes"]["no_learning"]["s_ampa_end_mean"]["mean"]) + 1e-6)
    rep_blk["rep_a_cont_readout_within_5hz_of_A_descriptive"] = bool(abs(rep_cont_q777_mean - a_cont_q777_same) <= 5.0)
    rep_blk["rep_a_reward_gating_controls_pass_descriptive"] = bool(rep_blk["contingent_exceeds_shuffled_and_zero_modulator_mean"])
    rep_blk["rep_a_partial_representability_summary_note"] = (
        "Pre-registered bottleneck_class and strict group flags are kept verbatim. Constructive facts: if rep_a_potentiates_s_ampa_over_life_descriptive and/or "
        "rep_a_above_chance_vs_nl_descriptive are True, E's exact rule class can express positive local potentiation and above-no_learning functional gain (partial interface representability). "
        "Reward-gating representability is NOT claimed unless rep_a_reward_gating_controls_pass_descriptive (and strict group flag) are True; finite 120-update distillation budget non-success "
        "does not prove mathematical non-representability of M_env gating."
    )

    # Paired A and E life records on same seeds 41-46 from summary (exact same life streams)
    a_life_same = sorted([r for r in rb["a_ref"]["life_records"] if int(r["seed"]) in REPA_SEEDS], key=lambda x: int(x["seed"]))
    e_life_same = sorted([r for r in rb["e_strict"]["life_records"] if int(r["seed"]) in REPA_SEEDS], key=lambda x: int(x["seed"]))
    if [int(r["seed"]) for r in a_life_same] != list(REPA_SEEDS) or [int(r["seed"]) for r in e_life_same] != list(REPA_SEEDS):
        raise RuntimeError("paired A/E life records on REP-A seeds incomplete")

    def _c_nl(recs):
        return (
            [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] - r["life_arms"]["no_learning"]["probe_777_q_ro"]["diff_hz"] for r in recs],
            [r["life_arms"]["contingent"]["probe_ind_q_ro"]["diff_hz"] - r["life_arms"]["no_learning"]["probe_ind_q_ro"]["diff_hz"] for r in recs],
        )

    rc777, rcind = _c_nl(repa_life_recs)
    ac777, _ = _c_nl(a_life_same)
    ec777, _ = _c_nl(e_life_same)
    rep_blk["repa_paired_vs_nl_777"] = paired_diff_stats(
        [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for r in repa_life_recs],
        [r["life_arms"]["no_learning"]["probe_777_q_ro"]["diff_hz"] for r in repa_life_recs],
    )
    rep_blk["a_paired_vs_nl_777_same_seeds"] = paired_diff_stats(
        [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for r in a_life_same],
        [r["life_arms"]["no_learning"]["probe_777_q_ro"]["diff_hz"] for r in a_life_same],
    )
    rep_blk["e_paired_vs_nl_777_same_seeds"] = paired_diff_stats(
        [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for r in e_life_same],
        [r["life_arms"]["no_learning"]["probe_777_q_ro"]["diff_hz"] for r in e_life_same],
    )
    rep_blk["rep_a_cont_minus_nl_mean_777_hz"] = float(np.mean(rc777))
    rep_blk["rep_a_cont_minus_nl_mean_ind_hz"] = float(np.mean(rcind))
    rep_blk["paired_REP_A_minus_A_contingent_q_ro_777"] = paired_diff_stats(
        [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for r in repa_life_recs],
        [r["life_arms"]["contingent"]["probe_777_q_ro"]["diff_hz"] for r in a_life_same],
    )
    rep_blk["paired_A_gain_777_summary_vals"] = ac777
    rep_blk["paired_E_gain_777_summary_vals"] = ec777

    rb["rep_a"] = rep_blk
    rb["bottleneck_class"] = compute_bottleneck_class(True, rb.get("e_strict"), rep_blk)
    summary["manifests"] = _merge_unique_manifests(
        summary.get("manifests", []),
        m_repa_life + [s["manifest"] for s in train_summaries],
    )

    for s in REPA_SEEDS:
        eid = int(seed_to_eid[int(s)])
        bdoc_c = load_ladder_budget(bp)
        entry = next(r for r in bdoc_c["runs"] if int(r["entry_id"]) == eid)
        prev_out = dict(entry.get("outcome") or {})
        prev_out["life_eval"] = {
            "summary_json": SUMMARY_JSON_REL,
            "rep_a_closed_loop_functional_learning_supported": rep_blk["rep_a_closed_loop_functional_learning_supported"],
            "rep_a_above_chance": rep_blk["above_chance_vs_no_learning_preregistered"],
            "n_seeds_converged_repa_only_not_E_convergence": rep_blk["n_seeds_converged"],
            "f_theta_unchanged_all_life_arms": rep_blk["f_theta_unchanged_all"],
        }
        complete_ladder_run(bp, eid, "completed", prev_out)

    _refresh_summary_and_write(summary)
    print(
        f"[ladder REP-A {rung}] DONE: offline fit good={rep_blk['rep_a_offline_closed_loop_fit_good']} "
        f"(val nRMSE={nrmse_mean:.4f}, corr={corr_mean:.4f}) "
        f"REP-A closed-loop life cont-nl 777={np.mean(rc777):+.3f}Hz existence-flag(distilled)={rep_blk['rep_a_closed_loop_functional_learning_supported']} "
        f"bottleneck_class={rb['bottleneck_class']}; COMMIT AND PUSH budget+summary+EXPERIMENTS",
        flush=True,
    )


def part_summarize(args: argparse.Namespace) -> None:
    _assert_baseline_frozen()
    summary = _load_summary()
    _refresh_summary_and_write(summary)
    print(f"[ladder summarize] refreshed {SUMMARY_JSON_REL} and EXPERIMENTS MC_LADDER block", flush=True)


def part_audit(args: argparse.Namespace) -> None:
    _assert_baseline_frozen()
    spec_sha = _verify_prereg_hash_lock()
    for rel in (CALIB_JSON_REL, GATES_JSON_REL, SUMMARY_JSON_REL, BUDGET_PATH_REL):
        p = ROOT / rel
        if p.exists():
            obj = json.loads(p.read_text(encoding="utf-8"))
            if _contains_forbidden(obj) is not None:
                raise SystemExit(f"forbidden phrase in {rel}")
            mans = []
            if isinstance(obj.get("manifest"), dict):
                mans.append(obj["manifest"])
            if isinstance(obj.get("manifests"), list):
                mans.extend(m for m in obj["manifests"] if isinstance(m, dict))
            for m in mans:
                validate_manifest(m)
    if (ROOT / BUDGET_PATH_REL).exists():
        bdoc = load_ladder_budget(ROOT / BUDGET_PATH_REL)
        assert_within_caps(bdoc)
    exp_txt = (ROOT / EXPERIMENTS_REL).read_text(encoding="utf-8")
    _check_markdown_mc_blocks(exp_txt)
    print(f"[ladder audit] PASS: baseline protected hashes match, spec sha={spec_sha}, manifests valid, budget within caps, EXPERIMENTS tables well-formed.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("calib", "make_calib_amendment", "gate", "init_budget", "rung_e", "run_repa", "summarize", "audit"))
    ap.add_argument("--rung", type=str, default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--allow-uncommitted-budget-recovery", action="store_true")
    args = ap.parse_args()

    if args.part == "calib":
        part_calib(args)
    elif args.part == "make_calib_amendment":
        part_make_calib_amendment(args)
    elif args.part == "gate":
        part_gate(args)
    elif args.part == "init_budget":
        part_init_budget(args)
    elif args.part == "rung_e":
        part_rung_e(args)
    elif args.part == "run_repa":
        part_run_repa(args)
    elif args.part == "summarize":
        part_summarize(args)
    elif args.part == "audit":
        part_audit(args)


if __name__ == "__main__":
    main()
