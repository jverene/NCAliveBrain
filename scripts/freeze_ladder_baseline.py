#!/usr/bin/env python3
"""Freeze D1-D4 baseline/negative results and protected runtime hashes before minimal ladder work."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, load_budget

BASELINE_COMMIT = "4bf85753bf9cfb1d558ce0e7ed949e83a9607d32"
TAG_NAME = "baseline/pre-ladder-freeze"

PROTECTED_RUNTIME_FILES = [
    "ncalive_brain/microcircuit/engine.py",
    "ncalive_brain/microcircuit/plant.py",
    "ncalive_brain/microcircuit/plasticity.py",
    "ncalive_brain/microcircuit/state.py",
    "ncalive_brain/microcircuit/delivery.py",
    "ncalive_brain/microcircuit/channels.py",
    "ncalive_brain/microcircuit/config.py",
    "ncalive_brain/microcircuit/meta.py",
    "ncalive_brain/microcircuit/diagnostic_budget.py",
    "ncalive_brain/microcircuit/provenance.py",
    "ncalive_brain/microcircuit/evaluation.py",
    "ncalive_brain/microcircuit/tasks.py",
    "ncalive_brain/microcircuit/interventions.py",
]

FROZEN_RESULT_FILES = [
    "docs/data/mc_e_diagnostic_budget.json",
    "docs/data/mc_d1_summary.json",
    "docs/data/mc_d1_ladder.json",
    "docs/data/mc_d2_summary.json",
    "docs/data/mc_d2_tau_prior_ablation.json",
    "docs/data/mc_d2_prereg_scale_latent_decay.json",
    "docs/data/mc_d3_convergence.json",
    "docs/data/mc_d4_predictions.json",
    "docs/data/mc_r3_summary.json",
    "docs/data/mc_r4_calibration.json",
    "docs/data/mc_r5_continual_lesions.json",
    "docs/data/mechanism_admissions.json",
    "docs/data/parameter_provenance.json",
    "docs/D2_TAU_PRIOR_PREREGISTRATION.md",
    "docs/D3_PREREGISTRATION.md",
    "docs/R5_PREREGISTRATION.md",
    "docs/D4_PROTOCOL.md",
    "AGENTS.md",
]

APPEND_ONLY_DOCS = [
    "docs/UNIFIED_MICROCIRCUIT.md",
    "docs/DESIGN_DECISIONS.md",
    "docs/IMPLEMENTATION_LOG.md",
]


def _git(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, check=True).stdout.strip()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    out_p = ROOT / "docs" / "data" / "mc_ladder_baseline_freeze.json"
    if out_p.exists():
        raise SystemExit(f"freeze file already exists (never overwrite a freeze): {out_p}")

    bdoc = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    ds_count = diagnostic_search_count(bdoc)
    if ds_count != 12 or bdoc.get("frozen_primary_sha256") != "235c0104e20e9c4b8606fca29cb498af8bd57e65cdc3106ebc85a66583b65c31":
        raise SystemExit("microcircuit E budget is not in expected D1 frozen state")

    prot_hashes = {}
    for rel in PROTECTED_RUNTIME_FILES:
        raw = subprocess.run(["git", "show", f"{BASELINE_COMMIT}:{rel}"], cwd=str(ROOT), capture_output=True, check=True).stdout
        disk_bytes = (ROOT / rel).read_bytes()
        if raw != disk_bytes:
            raise SystemExit(f"protected runtime file {rel} differs from baseline commit {BASELINE_COMMIT}")
        prot_hashes[rel] = sha256_bytes(disk_bytes)

    frozen_results = {}
    for rel in FROZEN_RESULT_FILES:
        frozen_results[rel] = sha256_bytes((ROOT / rel).read_bytes())

    append_only = {}
    for rel in APPEND_ONLY_DOCS:
        b = (ROOT / rel).read_bytes()
        append_only[rel] = {"byte_len": len(b), "sha256": sha256_bytes(b)}

    head_now = _git(["rev-parse", "HEAD"])
    origin_now = _git(["rev-parse", "origin/main"])
    out = {
        "record_type": "baseline_and_negative_results_freeze_before_minimal_plasticity_ladder",
        "baseline_commit": BASELINE_COMMIT,
        "baseline_tree": _git(["rev-parse", f"{BASELINE_COMMIT}^{{tree}}"]),
        "head_at_freeze": head_now,
        "origin_main_at_freeze": origin_now,
        "tag_name": TAG_NAME,
        "frozen_rules": [
            "No biological features added or enabled by default; all MechanismsConfig flags remain False by default.",
            "No full-benchmark (N=256 D1 S1 primary) E-strict tuning; docs/data/mc_e_diagnostic_budget.json byte-frozen at diagnostic_search=12/20 and frozen_primary_sha256=235c0104...",
            "Protected plant physics, lazy edge state, E/A plasticity rule classes, config schema, meta objectives, D1 budget rules, provenance/manifest rules, evaluation probes, tasks, and interventions must remain byte-identical to baseline_commit (enforced by tests/test_mc_ladder_freeze.py).",
            "E-strict anti-rescue rule and strict 5 input groups unchanged everywhere.",
            "Full microcircuit E-strict return is NOT part of this ladder and remains gated behind positive ladder evidence plus separate explicit pre-registration.",
            "All prior D1-D4 negative results and low-convergence labels remain unchanged and reported verbatim.",
        ],
        "microcircuit_budget_frozen_state": {
            "diagnostic_search_count": ds_count,
            "cap": int(bdoc["cap"]),
            "frozen_primary_sha256": bdoc["frozen_primary_sha256"],
            "total_runs_entries": len(bdoc["runs"]),
        },
        "protected_runtime_sha256": prot_hashes,
        "immutable_baseline_doc_result_sha256": frozen_results,
        "append_only_doc_prefix_at_freeze": append_only,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
    }
    out_p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    existing_tag = subprocess.run(["git", "rev-parse", "--verify", f"refs/tags/{TAG_NAME}"], cwd=str(ROOT), capture_output=True, text=True)
    if existing_tag.returncode != 0:
        _git(["tag", "-a", TAG_NAME, BASELINE_COMMIT, "-m", "Freeze D1-D4 baseline and negative results before minimal plasticity ladder (P0-P3)"])
    tag_commit = _git(["rev-parse", f"{TAG_NAME}^{{commit}}"])
    if tag_commit != BASELINE_COMMIT:
        raise SystemExit(f"tag {TAG_NAME} points to {tag_commit}, expected {BASELINE_COMMIT}")
    print(f"[freeze] wrote {out_p}; tag {TAG_NAME} -> {tag_commit}. Push tag and commit freeze JSON + tests.", flush=True)


if __name__ == "__main__":
    main()
