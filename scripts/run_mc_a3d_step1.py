#!/usr/bin/env python3
"""Step 1 A reference regression runner (prepare lock -> Pool run -> summary JSON; assemble-only resume).

Usage:
  .venv/bin/python scripts/run_mc_a3d_step1.py --part prepare
  # commit & push code + prerun JSON first (clean git tree so code_version() is exact commit SHA)
  taskpolicy -a caffeinate -dimsu .venv/bin/python -u scripts/run_mc_a3d_step1.py --part run --workers 4
  .venv/bin/python scripts/run_mc_a3d_step1.py --part verify

Runs ONLY mechanistic A and non-plastic L0 oracle ridge reproduction of already-committed A
reference records plus a small A 3D bridge. Zero E runs, zero budget-ledger entries.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit.a3d_hashes import sha256_file, verify_repo_freezes
from ncalive_brain.microcircuit.a3d_step1_regression import (
    REFERENCE_FILES_REL,
    _safe_dispatch,
    assemble_step1_summary,
    build_step1_prerun_spec,
    run_subprocess_no_e_import_check,
    task_key_from_result,
    task_key_of,
    verify_prerun_spec_hash,
)
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

DEFAULT_PRERUN = "docs/data/mc_a3d_step1_prerun.json"
DEFAULT_OUT = "docs/data/mc_a3d_step1_a_reference.json"
DEFAULT_RAW_JSONL = "results/mc_a3d/step1/raw_results.jsonl"

EXPECTED_COUNTS = {"l0": 12, "a_life": 12, "r5_a_reversal": 6, "r5_midlife_resume": 6, "bridge_3d": 1}


def _write_json_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(txt + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _git_clean_porcelain() -> str:
    return subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(ROOT), capture_output=True, text=True, check=True
    ).stdout.strip()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _expected_tasks_from_prerun(prerun: dict) -> list[tuple[str, dict]]:
    tasks: list[tuple[str, dict]] = []
    for j in prerun["r5_jobs"]:
        tasks.append(("r5_a", j))
    for j in prerun["a_life_jobs"]:
        tasks.append(("a_life", j))
    tasks.append(("bridge", prerun["bridge_job"]))
    for j in prerun["r5_resume_jobs"]:
        tasks.append(("r5_resume", j))
    for j in prerun["l0_jobs"]:
        tasks.append(("l0", j))
    return tasks


def _finalize_rows(
    args: argparse.Namespace,
    prerun: dict,
    final_rows: list[dict],
    pool_wall_sec: float,
    out_p: Path,
    pool_run_provenance: dict,
) -> dict:
    worker_errors = [
        {
            "kind": r.get("kind"),
            "rung": r.get("rung"),
            "seed": r.get("seed"),
            "error": r.get("error"),
            "traceback_tail": r.get("traceback_tail"),
        }
        for r in final_rows
        if "error" in r
    ]
    got_counts = {k: sum(1 for r in final_rows if r.get("kind") == k and "error" not in r) for k in EXPECTED_COUNTS}
    ref_shas_after = {rel: sha256_file(ROOT / rel) for rel in REFERENCE_FILES_REL.values()}
    freezes_after = verify_repo_freezes(ROOT)

    if worker_errors or got_counts != EXPECTED_COUNTS or len(final_rows) != sum(EXPECTED_COUNTS.values()):
        fail_doc = {
            "record_type": "a3d_step1_a_reference_regression_incomplete_or_worker_error",
            "step1_advance_gate_pass": False,
            "is_e_result": False,
            "e_experiments_run": 0,
            "code_version": code_version(),
            "git_head_end": _git_head(),
            "pool_wall_sec": float(pool_wall_sec),
            "worker_errors": worker_errors,
            "expected_counts": EXPECTED_COUNTS,
            "got_counts": got_counts,
            "final_rows_count": len(final_rows),
            "raw_jsonl_path": str(ROOT / args.raw_jsonl),
            "reference_files_sha256_after": ref_shas_after,
            "reference_files_unchanged": ref_shas_after == prerun["reference_files_sha256"],
            "repo_freezes_after_all_pins_ok": bool(freezes_after["all_pins_ok"]),
            "pool_run_provenance": pool_run_provenance,
        }
        fail_doc["forbidden_phrase_scan_clean"] = _contains_forbidden(fail_doc) is None
        _write_json_atomic(out_p, fail_doc)
        return fail_doc

    l0_rows = [r for r in final_rows if r["kind"] == "l0"]
    life_rows = [r for r in final_rows if r["kind"] == "a_life"]
    r5_rows = [r for r in final_rows if r["kind"] == "r5_a_reversal"]
    r5_res_rows = [r for r in final_rows if r["kind"] == "r5_midlife_resume"]
    bridge_row = next(r for r in final_rows if r["kind"] == "bridge_3d")

    subprocess_no_e = run_subprocess_no_e_import_check()
    summary = assemble_step1_summary(
        prerun=prerun,
        l0_rows=l0_rows,
        life_rows=life_rows,
        r5_rows=r5_rows,
        r5_res_rows=r5_res_rows,
        bridge_row=bridge_row,
        subprocess_no_e=subprocess_no_e,
        repo_freezes_after=freezes_after,
        reference_files_sha_after=ref_shas_after,
        pool_wall_sec=float(pool_wall_sec),
    )
    summary["pool_run_provenance"] = pool_run_provenance
    summary["aggregation_code_version"] = code_version()
    summary["aggregation_git_head"] = _git_head()
    clean_pool = bool(
        pool_run_provenance.get("git_head_start")
        and pool_run_provenance.get("git_head_start") == pool_run_provenance.get("git_head_end")
        and not str(pool_run_provenance.get("pool_code_version", "")).endswith("+dirty")
    )
    summary["code_version_clean_during_pool"] = clean_pool
    summary["gate_checks"]["clean_git_head_throughout_pool"] = clean_pool
    summary["step1_advance_gate_pass"] = all(summary["gate_checks"].values())
    summary["forbidden_phrase_scan_clean"] = _contains_forbidden(summary) is None
    if not summary["forbidden_phrase_scan_clean"]:
        raise RuntimeError(f"Summary contains forbidden phrase: {_contains_forbidden(summary)}")

    _write_json_atomic(out_p, summary)
    return summary


def _print_headline(summary: dict, out_p: Path) -> None:
    headline = {
        "wrote": str(out_p),
        "step1_advance_gate_pass": summary["step1_advance_gate_pass"],
        "gate_checks": summary.get("gate_checks"),
        "p0_pass": summary.get("p0", {}).get("pass"),
        "p1_pass": summary.get("p1", {}).get("pass"),
        "r5_pass": summary.get("r5_reversal", {}).get("pass"),
        "pool_wall_sec": summary.get("pool_wall_sec"),
    }
    if "p0" in summary:
        headline["p0_life_mismatches"] = summary["p0"]["n_life_mismatches"]
        headline["p1_life_mismatches"] = summary["p1"]["n_life_mismatches"]
        headline["p0_l1"] = summary["p0"]["key_a_l1_metrics"]
        headline["p1_l1"] = summary["p1"]["key_a_l1_metrics"]
        headline["r5_late_diff_mean_hz"] = summary["r5_reversal"]["aggregate_recomputed_excluding_manifests"]["paired_late_congruent_diff_hz"]["mean"]
        headline["r5_perm_p"] = summary["r5_reversal"]["aggregate_recomputed_excluding_manifests"]["paired_late_perm_p_one_sided"]
    print("STEP1_SUMMARY " + json.dumps(headline, ensure_ascii=False), flush=True)


def cmd_prepare(args: argparse.Namespace) -> int:
    spec = build_step1_prerun_spec(ROOT)
    assert verify_prerun_spec_hash(spec)
    p = ROOT / args.prerun_json
    if p.exists():
        old = json.loads(p.read_text(encoding="utf-8"))
        if old != spec:
            raise SystemExit(f"Prerun JSON already exists and differs: {p}. Never overwrite a locked pre-run spec in place.")
        print(json.dumps({"ok": True, "already_identical": True, "prerun_spec_sha256": spec["prerun_spec_sha256"]}))
        return 0
    _write_json_atomic(p, spec)
    print(json.dumps({"ok": True, "wrote": str(p), "prerun_spec_sha256": spec["prerun_spec_sha256"], "job_counts": spec["job_counts"]}))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    pp = ROOT / args.prerun_json
    if not pp.exists():
        raise SystemExit(f"Prerun JSON missing: {pp}. Run --part prepare and commit first.")
    prerun = json.loads(pp.read_text(encoding="utf-8"))
    if not verify_prerun_spec_hash(prerun) or build_step1_prerun_spec(ROOT) != prerun:
        raise SystemExit("Prerun JSON hash mismatch or differs from rebuilt deterministic spec. Refusing Pool run.")
    dirty = _git_clean_porcelain()
    if dirty and not args.allow_dirty:
        raise SystemExit(f"Working tree not clean before Pool run (commit code/prerun first): {dirty[:400]}")

    out_p = ROOT / args.out_json
    if out_p.exists() and not args.overwrite_output:
        raise SystemExit(f"Output JSON already exists and will not be overwritten: {out_p}")

    tasks = _expected_tasks_from_prerun(prerun)
    raw_p = ROOT / args.raw_jsonl
    raw_p.parent.mkdir(parents=True, exist_ok=True)
    by_key: dict[tuple, dict] = {}
    if args.resume_jsonl and raw_p.exists():
        for line in raw_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_key[task_key_from_result(r)] = r
        remaining = [t for t in tasks if task_key_of(t) not in by_key or ("error" in by_key[task_key_of(t)])]
        print(f"[step1] resume-jsonl loaded {len(by_key)} prior rows; remaining tasks={len(remaining)}", flush=True)
    else:
        raw_p.write_text("", encoding="utf-8")
        remaining = tasks

    code_v_start = code_version()
    head_start = _git_head()
    t_pool0 = time.perf_counter()
    n_total = len(tasks)
    n_done_prior = n_total - len(remaining)
    ctx = make_spawn_context()
    with raw_p.open("a", encoding="utf-8") as f_out:
        with ctx.Pool(max(1, int(args.workers))) as pool:
            for i_done, res in enumerate(pool.imap_unordered(_safe_dispatch, remaining, chunksize=1), start=1):
                f_out.write(json.dumps(res, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                f_out.flush()
                os.fsync(f_out.fileno())
                by_key[task_key_from_result(res)] = res
                print(
                    f"[step1] progress {n_done_prior + i_done}/{n_total} kind={res.get('kind')} rung={res.get('rung')} "
                    f"seed={res.get('seed') if res.get('seed') is not None else res.get('bridge', {}).get('seed')} "
                    f"wall={time.perf_counter() - t_pool0:.1f}s err={res.get('error')}",
                    flush=True,
                )
    pool_wall_sec = time.perf_counter() - t_pool0
    head_end = _git_head()
    final_rows = [by_key[task_key_of(t)] for t in tasks if task_key_of(t) in by_key]
    prov = {
        "mode": "pool_run",
        "git_head_start": head_start,
        "git_head_end": head_end,
        "pool_code_version": code_v_start,
        "code_version_at_pool_end": code_version(),
        "resumed_from_jsonl": bool(args.resume_jsonl),
    }
    summary = _finalize_rows(args, prerun, final_rows, pool_wall_sec, out_p, prov)
    _print_headline(summary, out_p)
    return 0 if summary.get("step1_advance_gate_pass") else 1


def cmd_assemble(args: argparse.Namespace) -> int:
    """Assemble from persisted raw worker JSONL with ZERO re-simulation of life/ladder runs."""
    pp = ROOT / args.prerun_json
    prerun = json.loads(pp.read_text(encoding="utf-8"))
    if not verify_prerun_spec_hash(prerun):
        raise SystemExit("Prerun JSON hash mismatch.")
    raw_p = ROOT / args.raw_jsonl
    if not raw_p.exists():
        raise SystemExit(f"Raw worker results JSONL missing: {raw_p}")
    out_p = ROOT / args.out_json
    if out_p.exists() and not args.overwrite_output:
        raise SystemExit(f"Output JSON already exists and will not be overwritten: {out_p}")

    by_key: dict[tuple, dict] = {}
    for line in raw_p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_key[task_key_from_result(r)] = r

    tasks = _expected_tasks_from_prerun(prerun)
    expected_keys = {task_key_of(t) for t in tasks}
    final_rows = [by_key[k] for k in sorted(by_key.keys()) if k in expected_keys]

    prov = {
        "mode": "assembled_from_persisted_raw_worker_results_without_resimulation",
        "raw_jsonl_path": str(raw_p),
        "raw_jsonl_sha256": sha256_file(raw_p),
    }
    pool_wall_sec = 0.0
    if args.pool_info_from:
        pif_p = ROOT / args.pool_info_from
        pif = json.loads(pif_p.read_text(encoding="utf-8"))
        pool_wall_sec = float(pif["pool_wall_sec"])
        prov.update({
            "pool_info_source_json": str(pif_p),
            "pool_info_source_sha256": sha256_file(pif_p),
            "git_head_start": pif["git_head_start"],
            "git_head_end": pif["git_head_end"],
            "pool_code_version": pif["code_version"],
        })
    else:
        pool_wall_sec = float(sum(float(r.get("wall_sec", 0.0)) for r in final_rows)) / max(1, int(args.workers))
        prov["pool_wall_note"] = "estimated as sum(worker wall_sec)/workers (not measured pool wall)"

    summary = _finalize_rows(args, prerun, final_rows, pool_wall_sec, out_p, prov)
    _print_headline(summary, out_p)
    return 0 if summary.get("step1_advance_gate_pass") else 1


def cmd_verify(args: argparse.Namespace) -> int:
    pp = ROOT / args.prerun_json
    op = ROOT / args.out_json
    prerun = json.loads(pp.read_text(encoding="utf-8"))
    doc = json.loads(op.read_text(encoding="utf-8"))
    assert verify_prerun_spec_hash(prerun)
    assert doc["prerun_spec_sha256"] == prerun["prerun_spec_sha256"]
    assert _contains_forbidden(doc) is None
    assert validate_manifest(doc["bridge_3d"]["manifest"]) is not None
    fz = verify_repo_freezes(ROOT)
    assert fz["all_pins_ok"]
    ok = bool(doc.get("step1_advance_gate_pass") and all(doc.get("gate_checks", {}).values()) and fz["all_pins_ok"])
    print(json.dumps({"ok": ok, "step1_advance_gate_pass": doc.get("step1_advance_gate_pass"), "all_pins_ok": fz["all_pins_ok"]}))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["prepare", "run", "assemble", "verify"], required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--prerun-json", default=DEFAULT_PRERUN)
    ap.add_argument("--out-json", default=DEFAULT_OUT)
    ap.add_argument("--raw-jsonl", default=DEFAULT_RAW_JSONL)
    ap.add_argument("--pool-info-from", default=None, help="Optional first-attempt summary JSON supplying measured pool_wall_sec and Pool HEAD")
    ap.add_argument("--resume-jsonl", action="store_true")
    ap.add_argument("--overwrite-output", action="store_true")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)
    if args.part == "prepare":
        return cmd_prepare(args)
    if args.part == "run":
        return cmd_run(args)
    if args.part == "assemble":
        return cmd_assemble(args)
    return cmd_verify(args)


if __name__ == "__main__":
    raise SystemExit(main())
