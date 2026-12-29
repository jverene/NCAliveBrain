#!/usr/bin/env python3
"""Run EG-5 system integration validation on ENG-FUNC checkpoints (development seeds only).

Provide --from-func-json (reads train_summaries[*].ckpt_path) or --ckpt-paths (comma-separated .pt files).
Writes versioned --out-json (refuses overwrite). Runs one Pool(--workers) over checkpoint life jobs.
Engineering mode: is_scientific_result=False, zero experimental-search budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit import eng, eng_integ
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label


def _rpath(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-func-json", type=str, default=None)
    ap.add_argument("--ckpt-paths", type=str, default=None)
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--out-json", type=str, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--expected-n-seeds", type=int, default=8)
    args = ap.parse_args()

    eng.assert_scientific_budgets_untouched()
    t0 = time.perf_counter()
    out_path = _rpath(args.out_json)
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite: {out_path}")

    ck_paths: list[str] = []
    if args.from_func_json:
        doc = json.loads(_rpath(args.from_func_json).read_text(encoding="utf-8"))
        ck_paths = [t["ckpt_path"] for t in doc["train_summaries"]]
    elif args.ckpt_paths:
        ck_paths = [s.strip() for s in args.ckpt_paths.split(",") if s.strip()]
    else:
        raise ValueError("must supply --from-func-json or --ckpt-paths")

    ckpt_sha = {}
    jobs = []
    for cp in ck_paths:
        p = _rpath(cp)
        ckpt_sha[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        jobs.append({"ckpt_path": str(p), "label": f"{args.label}_{p.stem}", "num_threads": 1, "n_life_trials": 40, "n_probe_test_trials": 40})

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(args.workers), len(jobs)))) as pool:
        per_seed = pool.map(eng_integ.eg5_one_seed_worker, jobs, chunksize=1)

    per_seed = sorted(per_seed, key=lambda r: int(r["seed"]))
    eg5_pass, checks, metrics = eng_integ.eg5_pass_from_per_seed(per_seed, expected_n_seeds=int(args.expected_n_seeds))

    out_doc = {
        "record_type": "engineering_validation_EG5_system_integration",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(), "label": args.label,
        "expected_n_seeds": int(args.expected_n_seeds),
        "ckpt_paths": ck_paths, "ckpt_sha256_by_path": ckpt_sha,
        "EG5_pass": bool(eg5_pass), "eg5_checks": checks, "eg5_metrics": metrics,
        "per_seed": per_seed,
        "thresholds_ref": "ENGINEERING_VALIDATION.md EG-5 pre-declared items 1-4 (streams [777,8101..8104], 5 stream seeds; 7/8 ratios; MPS bound max(5 Hz, 0.35*mean_cpu_gain))",
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    out_path.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.log_eng_iteration({
        "kind": "EG5_system_integration_eval", "label": args.label, "out_json": str(out_path.relative_to(ROOT)),
        "expected_n_seeds": int(args.expected_n_seeds), "EG5_pass": bool(eg5_pass), "eg5_metrics": metrics,
        "failed_checks": [k for k, v in checks.items() if not v],
    })
    eng.assert_scientific_budgets_untouched()
    print(f"[EG5 {args.label}] pass={eg5_pass} failed={[k for k, v in checks.items() if not v]} metrics={json.dumps(metrics)}; wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
