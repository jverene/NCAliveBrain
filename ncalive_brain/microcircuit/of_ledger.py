"""Hard-capped engineering ledger for OF track (dev seeds ONLY; scientific budgets never touched).

Scientific budget ledgers (`mc_e_diagnostic_budget.json`, `mc_ladder_budget.json`) are NEVER read for
balance or written here — they are SHA-256 verified untouched via `eng.assert_scientific_budgets_untouched()`
before and after every ledger write.

Two distinct entry kinds:
- `pilot_meta`: meta-training run on `OF_PILOT_META_SEEDS` (3200-3203). Hard cap `OF_PILOT_RUN_CAP = 20`
  entries total across all OF pilots, enforced BEFORE a pilot may run (`reserve_pilot_runs` records
  reserved entries atomically BEFORE training starts so crashed/aborted pilots still count against the
  cap and can never be hidden). Anti-rescue rule 4 is respected: every pilot keeps the exact `E-strict`
  5-group diet and uses functional objective ONLY (no teacher targets, no traces/rates).
- `official_dev_acceptance`: one pre-declared 8-seed dev acceptance batch on `OF_DEV_ACCEPT_META_SEEDS`
  (3300-3307). A seed that already has a completed `official_dev_acceptance` entry CANNOT be run again
  as `official_dev_acceptance` (hard refusal), preventing tuning on dev acceptance seeds and re-running.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from ncalive_brain.microcircuit import eng
from ncalive_brain.microcircuit.of_task import (
    OF_DEV_ACCEPT_META_SEEDS,
    OF_ENG_LEDGER_REL,
    OF_PILOT_META_SEEDS,
    OF_PILOT_RUN_CAP,
)
from ncalive_brain.microcircuit.provenance import _contains_forbidden

ROOT = Path(__file__).resolve().parents[2]
LEDGER_PATH = ROOT / OF_ENG_LEDGER_REL


def load_ledger(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else LEDGER_PATH
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "record_type": "of_track_engineering_ledger_NOT_scientific_budget",
        "is_scientific_result": False,
        "engineering_mode": True,
        "consumes_experimental_search_budget": False,
        "note": "OF engineering dev ledger. Scientific budget ledgers mc_e_diagnostic_budget.json and mc_ladder_budget.json remain byte-frozen. Pilot runs are pre-reserved so aborted/failed pilots always count.",
        "pilot_meta_cap": int(OF_PILOT_RUN_CAP),
        "pilot_seeds_allowed": list(OF_PILOT_META_SEEDS),
        "official_dev_accept_seeds": list(OF_DEV_ACCEPT_META_SEEDS),
        "runs": [],
    }


def save_ledger(doc: dict[str, Any], path: str | Path | None = None) -> None:
    eng.assert_scientific_budgets_untouched()
    if _contains_forbidden(doc) is not None:
        raise RuntimeError("forbidden overclaim phrase in OF ledger")
    p = Path(path) if path is not None else LEDGER_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)
    eng.assert_scientific_budgets_untouched()


def pilot_entry_count(doc: dict[str, Any]) -> int:
    return int(sum(1 for r in doc["runs"] if r["kind"] == "pilot_meta"))


def reserve_pilot_runs(jobs: list[dict[str, Any]], label: str, path: str | Path | None = None) -> list[int]:
    """Atomically append pre-reserved pilot entries BEFORE training; returns assigned indices."""
    doc = load_ledger(path)
    n_cur = pilot_entry_count(doc)
    if n_cur + len(jobs) > int(OF_PILOT_RUN_CAP):
        raise RuntimeError(
            f"OF pilot hard cap exceeded: current {n_cur} + requested {len(jobs)} > cap {OF_PILOT_RUN_CAP}"
        )
    assigned: list[int] = []
    for j in jobs:
        s = int(j["seed"])
        if s not in OF_PILOT_META_SEEDS:
            raise ValueError(f"pilot seed {s} not in allowed pilot seeds {OF_PILOT_META_SEEDS}")
        entry = {
            "kind": "pilot_meta",
            "label": str(label),
            "seed": s,
            "is_scientific_result": False,
            "engineering_mode": True,
            "consumes_experimental_search_budget": False,
            "reserved_unix": time.time(),
            "status": "reserved_before_run",
            "job_summary": {
                "hp": j.get("hp"),
                "cfg_sha256": j.get("cfg_sha256"),
            },
        }
        doc["runs"].append(entry)
        assigned.append(len(doc["runs"]) - 1)
    save_ledger(doc, path)
    return assigned


def complete_reserved_pilot_run(indices: list[int], summaries: list[dict[str, Any]], path: str | Path | None = None) -> None:
    if len(indices) != len(summaries):
        raise ValueError("indices and summaries length mismatch")
    doc = load_ledger(path)
    for idx, summ in zip(indices, summaries):
        if idx < 0 or idx >= len(doc["runs"]) or doc["runs"][idx]["kind"] != "pilot_meta":
            raise ValueError(f"invalid reserved pilot index {idx}")
        doc["runs"][idx]["status"] = "completed"
        doc["runs"][idx]["completed_unix"] = time.time()
        doc["runs"][idx]["summary"] = dict(summ)
    save_ledger(doc, path)


def record_official_dev_run(entry: dict[str, Any], path: str | Path | None = None) -> int:
    """Append an official dev acceptance run entry; refuses re-running reserved or completed acceptance seed."""
    doc = load_ledger(path)
    s = int(entry["seed"])
    if s not in OF_DEV_ACCEPT_META_SEEDS:
        raise ValueError(f"official dev acceptance seed {s} not in {OF_DEV_ACCEPT_META_SEEDS}")
    for prev in doc["runs"]:
        if (
            prev.get("kind") == "official_dev_acceptance"
            and int(prev.get("seed", -1)) == s
            and (prev.get("completed") is True or prev.get("status") == "reserved_before_run")
        ):
            raise RuntimeError(f"refusing to re-run already reserved/completed official_dev_acceptance on seed {s}")
    full = {
        "kind": "official_dev_acceptance",
        "is_scientific_result": False,
        "engineering_mode": True,
        "consumes_experimental_search_budget": False,
        "logged_unix": time.time(),
    }
    full.update(entry)
    full["seed"] = s
    doc["runs"].append(full)
    save_ledger(doc, path)
    return len(doc["runs"]) - 1


def reserve_official_dev_runs(jobs: list[dict[str, Any]], label: str, path: str | Path | None = None) -> list[int]:
    """All-or-nothing pre-reservation of official dev acceptance jobs BEFORE any training starts."""
    doc = load_ledger(path)
    seeds = [int(j["seed"]) for j in jobs]
    if sorted(seeds) != sorted(OF_DEV_ACCEPT_META_SEEDS):
        raise ValueError(f"official dev acceptance reservation must cover exact seeds {OF_DEV_ACCEPT_META_SEEDS}, got {sorted(seeds)}")
    for prev in doc["runs"]:
        if prev.get("kind") == "official_dev_acceptance":
            raise RuntimeError("official_dev_acceptance already exists in ledger — refusing any second reservation batch")
    assigned: list[int] = []
    for j in jobs:
        hp = dict(j["hp"])
        hp_sha = hashlib.sha256(json.dumps(hp, sort_keys=True).encode("utf-8")).hexdigest()
        doc["runs"].append({
            "kind": "official_dev_acceptance",
            "label": str(label),
            "seed": int(j["seed"]),
            "status": "reserved_before_run",
            "completed": False,
            "is_scientific_result": False,
            "engineering_mode": True,
            "consumes_experimental_search_budget": False,
            "reserved_unix": time.time(),
            "hp": hp,
            "hp_sha256": hp_sha,
        })
        assigned.append(len(doc["runs"]) - 1)
    save_ledger(doc, path)
    return assigned


def complete_official_dev_runs(indices: list[int], summaries: list[dict[str, Any]], path: str | Path | None = None) -> None:
    if len(indices) != len(summaries):
        raise ValueError("indices and summaries length mismatch")
    doc = load_ledger(path)
    for idx, summ in zip(indices, summaries):
        if doc["runs"][idx]["kind"] != "official_dev_acceptance":
            raise ValueError(f"ledger index {idx} is not official_dev_acceptance")
        doc["runs"][idx]["status"] = "completed"
        doc["runs"][idx]["completed"] = True
        doc["runs"][idx]["completed_unix"] = time.time()
        doc["runs"][idx]["summary"] = dict(summ)
    save_ledger(doc, path)
