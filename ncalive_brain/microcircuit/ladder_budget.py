"""Hard-capped, append-only budget ledger for the minimal plasticity ladder (P0-P3) and REP-A.

Separate from `docs/data/mc_e_diagnostic_budget.json` (which stays frozen at 12/20 diagnostic_search
and frozen primary SHA 235c0104...). Enforces:
- strict E-strict diet on every cfg_dict (`validate_strict_e_cfg_dict`);
- per-rung frozen primary snapshots (`freeze_rung_primary` immutable once written; re-freezing only
  idempotent for byte-identical flat snapshot and requires ladder_pass=True first);
- purpose-specific hard caps (aggregate and per-rung) and unique `(purpose, rung, seed)` entries so
  seeds cannot be re-rolled or deleted after bad outcomes;
- `ladder_diagnostic_search` changes restricted to an explicit whitelist, non-empty diffs vs the
  rung's frozen primary, no anti-rescue tokens, and L0/L1 ladder verification when task knobs change;
- `ladder_preregistered_primary` and `ladder_representability` require `diff_flat == {}` vs the rung's
  frozen primary (`allowed_axis_overrides=[]` only) and `pre_registration_ref` set;
- `ladder_representability` is REP-A supervised distillation (`arm == "REP-A"`) with `distill_params`
  recorded separately from `meta`/`cfg_dict` so its network/diet/architecture flat snapshot is
  bit-identical to E-strict primary; REP-A is never labelled or counted as E emergence;
- failed/aborted runs remain counted forever; retries only with identical snapshot/seed/label.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from ncalive_brain.microcircuit.config import STRICT_E_GROUPS
from ncalive_brain.microcircuit.diagnostic_budget import (
    FORBIDDEN_RESCUE_TOKENS,
    diff_flat,
    flat_sha256,
    full_flat_paths,
    validate_strict_e_cfg_dict,
)

LADDER_RUNGS = ("P0", "P1", "P2", "P3")

PURPOSE_SEARCH = "ladder_diagnostic_search"
PURPOSE_PRIMARY = "ladder_preregistered_primary"
PURPOSE_REPA = "ladder_representability"
PURPOSES = frozenset({PURPOSE_SEARCH, PURPOSE_PRIMARY, PURPOSE_REPA})

DEFAULT_CAPS = {
    PURPOSE_SEARCH: 20,
    PURPOSE_PRIMARY: 32,
    PURPOSE_REPA: 24,
}
DEFAULT_PER_RUNG_CAPS = {
    PURPOSE_SEARCH: 20,
    PURPOSE_PRIMARY: 8,
    PURPOSE_REPA: 6,
}

DEFAULT_PRIMARY_SEEDS = [41, 42, 43, 44, 45, 46, 47, 48]
DEFAULT_REPA_SEEDS = [41, 42, 43, 44, 45, 46]

ALLOWED_SEARCH_META_KEYS = frozenset(
    {
        "lr", "w_task", "w_rate", "w_energy", "min_hz", "max_hz",
        "tgt_high_hz", "tgt_low_hz", "loss_mode", "K_trials_in_win",
        "K_latent", "learn_log_tau", "latent_tau_prior",
        "n_meta_updates", "B", "surrogate_temp", "max_grad_norm",
        "num_threads_per_worker",
    }
)

ALLOWED_SEARCH_CFG_PATHS = frozenset(
    {
        "input_diet.K_latent",
        "input_diet.mod_env_scale",
        "input_diet.latent_tau_prior",
        "input_diet.learn_log_tau",
        "input_diet.tau_min_ms",
        "input_diet.tau_max_ms",
        "input_diet.uniform_tau_ms",
        "plasticity.plasticity_interval_ticks",
        "task.reward_amplitude",
        "task.m_env_unrewarded_amplitude",
        "task.reward_duration_ms",
        "task.reward_delay_ms",
        "task.cue_duration_ms",
        "task.period_ms",
        "task.cue_amplitude",
    }
)

TASK_KNOB_FULL_PATHS = frozenset(
    {
        "cfg.task.reward_amplitude",
        "cfg.task.m_env_unrewarded_amplitude",
        "cfg.task.reward_duration_ms",
        "cfg.task.reward_delay_ms",
        "cfg.task.cue_duration_ms",
        "cfg.task.period_ms",
        "cfg.task.cue_amplitude",
    }
)


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_ladder_budget(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counts_by_purpose(doc: dict[str, Any]) -> dict[str, int]:
    out = {p: 0 for p in PURPOSES}
    for r in doc["runs"]:
        p = r["purpose"]
        out[p] = out.get(p, 0) + 1
    return out


def per_rung_counts(doc: dict[str, Any]) -> dict[str, dict[str, int]]:
    out = {rn: {p: 0 for p in PURPOSES} for rn in doc.get("rung_order", LADDER_RUNGS)}
    for r in doc["runs"]:
        rn = r["rung"]
        out.setdefault(rn, {p: 0 for p in PURPOSES})
        out[rn][r["purpose"]] = out[rn].get(r["purpose"], 0) + 1
    return out


def assert_within_caps(doc: dict[str, Any]) -> None:
    c = counts_by_purpose(doc)
    caps = doc["caps"]
    for p, n in c.items():
        if n > int(caps[p]):
            raise RuntimeError(f"ladder budget cap exceeded for {p}: {n} > {caps[p]}")
    prc = per_rung_counts(doc)
    for rn, pd in prc.items():
        for p, n in pd.items():
            cap = int(doc["per_rung_caps"][p])
            if n > cap:
                raise RuntimeError(f"ladder per-rung cap exceeded for {rn}/{p}: {n} > {cap}")


def _validate_diet_and_consistency(cfg_dict: dict[str, Any], meta: dict[str, Any]) -> None:
    validate_strict_e_cfg_dict(cfg_dict)
    groups = cfg_dict["input_diet"]["allowed_groups"]
    if list(groups) != list(STRICT_E_GROUPS):
        raise ValueError(f"allowed_groups order/content must equal STRICT_E_GROUPS {list(STRICT_E_GROUPS)}, got {groups}")
    pairs = (
        ("K_latent", "K_latent"),
        ("learn_log_tau", "learn_log_tau"),
        ("edge_hidden", "edge_hidden"),
        ("edge_layers", "edge_layers"),
    )
    for mk, ck in pairs:
        if mk in meta and ck in cfg_dict["input_diet"] and meta[mk] != cfg_dict["input_diet"][ck]:
            raise ValueError(f"meta.{mk} ({meta[mk]}) != cfg.input_diet.{ck} ({cfg_dict['input_diet'][ck]})")


def init_ladder_budget(
    path: str | Path,
    frozen_microcircuit_budget_path: str | Path,
    preregistration_ref: str,
    rung_order: list[str] | None = None,
    primary_seeds: list[int] | None = None,
    repa_seeds: list[int] | None = None,
) -> dict[str, Any]:
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"ladder budget file already exists: {p}")
    doc = {
        "schema_version": 1,
        "budget_kind": "Minimal plasticity ladder (P0-P3) E-strict and REP-A representability ledger",
        "preregistration_ref": str(preregistration_ref),
        "microcircuit_diagnostic_budget_path": str(frozen_microcircuit_budget_path),
        "microcircuit_diagnostic_budget_sha256_frozen": sha256_file(frozen_microcircuit_budget_path),
        "caps": dict(DEFAULT_CAPS),
        "per_rung_caps": dict(DEFAULT_PER_RUNG_CAPS),
        "rung_order": list(rung_order or LADDER_RUNGS),
        "primary_seeds": [int(s) for s in (primary_seeds or DEFAULT_PRIMARY_SEEDS)],
        "rep_a_seeds": [int(s) for s in (repa_seeds or DEFAULT_REPA_SEEDS)],
        "anti_rescue_rule": (
            "E-strict strict 5 input groups only; no traces/rates/elig/tag/teacher targets in E-strict; "
            "REP-A is a separate supervised distillation diagnostic (arm='REP-A', distilled_from_teacher), "
            "never emergence evidence"
        ),
        "frozen_rung_primaries": {},
        "runs": [],
    }
    _atomic_write_json(p, doc)
    return doc


def freeze_rung_primary(
    path: str | Path,
    rung: str,
    meta: dict[str, Any],
    cfg_dict: dict[str, Any],
    ladder_summary: dict[str, Any],
    pre_registration_ref: str,
    distill_params: dict[str, Any] | None = None,
    ladder_verified_task_dict: dict[str, Any] | None = None,
) -> str:
    p = Path(path)
    doc = load_ladder_budget(p)
    if rung not in doc["rung_order"]:
        raise ValueError(f"unknown rung {rung!r}; expected one of {doc['rung_order']}")
    _validate_diet_and_consistency(cfg_dict, meta)
    if not (ladder_summary.get("ladder_pass") and ladder_summary.get("l0_pass") and ladder_summary.get("l1_pass")):
        raise RuntimeError(f"refusing to freeze rung {rung} primary: L0/L1 ladder_pass must all be True")
    if pre_registration_ref != doc["preregistration_ref"]:
        raise ValueError("pre_registration_ref must equal budget's committed preregistration_ref")
    if ladder_verified_task_dict is not None and ladder_verified_task_dict != cfg_dict["task"]:
        raise ValueError("ladder_verified_task_dict must equal cfg_dict['task'] exactly")

    flat = full_flat_paths(meta, cfg_dict)
    h = flat_sha256(flat)
    existing = doc["frozen_rung_primaries"].get(rung)
    if existing is not None:
        if existing["sha256"] != h:
            raise RuntimeError(f"rung {rung} primary already frozen with different sha256 {existing['sha256']} != {h}")
        return h

    doc["frozen_rung_primaries"][rung] = {
        "flat": flat,
        "sha256": h,
        "meta": dict(meta),
        "cfg_dict": cfg_dict,
        "distill_params": dict(distill_params or {}),
        "ladder_pass": True,
        "l0_pass": True,
        "l1_pass": True,
        "ladder_summary": ladder_summary,
        "ladder_verified_task_dict": cfg_dict["task"],
        "frozen_at_wall_time": time.time(),
        "pre_registration_ref": pre_registration_ref,
    }
    assert_within_caps(doc)
    _atomic_write_json(p, doc)
    return h


def _validate_search_changes(
    changes: dict[str, dict[str, Any]],
) -> list[str]:
    if not changes:
        raise ValueError("ladder_diagnostic_search entry has empty diff vs frozen primary; use ladder_preregistered_primary instead")
    for full_k in changes:
        low = full_k.lower()
        if any(tok in low for tok in FORBIDDEN_RESCUE_TOKENS):
            raise ValueError(f"forbidden anti-rescue field {full_k!r} in E-strict diagnostic run")
        if full_k.startswith("meta."):
            if full_k[len("meta."):] not in ALLOWED_SEARCH_META_KEYS:
                raise ValueError(f"meta field {full_k!r} not in ladder diagnostic whitelist")
        elif full_k.startswith("cfg."):
            if full_k[len("cfg."):] not in ALLOWED_SEARCH_CFG_PATHS:
                raise ValueError(f"cfg field {full_k!r} not in ladder diagnostic whitelist")
        else:
            raise ValueError(f"unexpected diff path {full_k!r}")
    return sorted(k for k in changes if k in TASK_KNOB_FULL_PATHS)


def _validate_fixed_diff(changes: dict[str, dict[str, Any]], allowed_axis_overrides: list[str] | None) -> None:
    if allowed_axis_overrides:
        raise ValueError("ladder primary and REP-A require allowed_axis_overrides=[] (exact frozen snapshot)")
    if changes:
        raise ValueError(f"diff vs frozen rung primary must be empty, got {sorted(changes)}")


def register_ladder_runs_batch(path: str | Path, specs: list[dict[str, Any]]) -> list[int]:
    p = Path(path)
    doc = load_ladder_budget(p)

    # Verify frozen microcircuit E budget on disk has not changed since ladder budget creation.
    micro_p = Path(doc["microcircuit_diagnostic_budget_path"])
    if not micro_p.is_absolute():
        micro_p = Path(__file__).resolve().parents[2] / micro_p
    if micro_p.exists() and sha256_file(micro_p) != doc["microcircuit_diagnostic_budget_sha256_frozen"]:
        raise RuntimeError("frozen microcircuit E budget file changed on disk; refusing ladder registration")

    counts = counts_by_purpose(doc)
    per_rc = per_rung_counts(doc)
    caps = doc["caps"]
    pr_caps = doc["per_rung_caps"]
    rungs_order = doc["rung_order"]

    batch_counts = {k: 0 for k in PURPOSES}
    batch_pr_counts: dict[str, dict[str, int]] = {}
    existing_keys = {(r["purpose"], r["rung"], int(r["seed"])) for r in doc["runs"]}

    prepared: list[dict[str, Any]] = []
    for spec in specs:
        purpose = str(spec["purpose"])
        if purpose not in PURPOSES:
            raise ValueError(f"purpose must be one of {sorted(PURPOSES)}, got {purpose!r}")
        rung = str(spec["rung"])
        if rung not in rungs_order:
            raise ValueError(f"unknown rung {rung!r}")
        fp = doc["frozen_rung_primaries"].get(rung)
        if fp is None:
            raise RuntimeError(f"rung {rung} primary not frozen yet")
        if not fp.get("ladder_pass"):
            raise RuntimeError(f"rung {rung} ladder gate failed; E/REP-A registration forbidden (rule 8)")

        cfg_dict = spec["cfg_dict"]
        meta = spec["meta"]
        _validate_diet_and_consistency(cfg_dict, meta)
        flat = full_flat_paths(meta, cfg_dict)
        changes = diff_flat(fp["flat"], flat)
        seed = int(cfg_dict["seed"])
        if purpose == PURPOSE_PRIMARY and seed not in [int(s) for s in doc["primary_seeds"]]:
            raise ValueError(f"primary seed {seed} not in pre-registered primary_seeds {doc['primary_seeds']}")
        if purpose == PURPOSE_REPA and seed not in [int(s) for s in doc["rep_a_seeds"]]:
            raise ValueError(f"REP-A seed {seed} not in pre-registered rep_a_seeds {doc['rep_a_seeds']}")
        key = (purpose, rung, seed)
        if key in existing_keys:
            raise ValueError(f"duplicate (purpose, rung, seed) registration {key}; use hash-locked retry instead")

        allowed_axes = list(spec.get("allowed_axis_overrides") or [])
        pre_ref = spec.get("pre_registration_ref")
        if not pre_ref:
            raise ValueError("every ladder registration requires pre_registration_ref")

        task_knobs: list[str] = []
        distill_params = spec.get("distill_params")
        arm_label = str(spec.get("arm") or ("REP-A" if purpose == PURPOSE_REPA else "E-strict"))

        if purpose == PURPOSE_SEARCH:
            if arm_label != "E-strict":
                raise ValueError("ladder_diagnostic_search is E-strict functional only; arm must be 'E-strict'")
            if distill_params:
                raise ValueError("ladder_diagnostic_search cannot carry distill_params")
            task_knobs = _validate_search_changes(changes)
            lv = bool(spec.get("ladder_verified_for_task", False))
            if task_knobs and not lv:
                raise ValueError(f"task knobs {task_knobs} changed; require ladder_verified_for_task=True and ladder_evidence_ref")
            if task_knobs and not spec.get("ladder_evidence_ref"):
                raise ValueError("task knob change requires ladder_evidence_ref")
            snap_sha = flat_sha256(flat)
        elif purpose == PURPOSE_PRIMARY:
            if arm_label != "E-strict":
                raise ValueError("ladder_preregistered_primary requires arm == 'E-strict'")
            if distill_params:
                raise ValueError("ladder_preregistered_primary cannot carry distill_params")
            _validate_fixed_diff(changes, allowed_axes)
            lv = True
            snap_sha = fp["sha256"]
        else:  # PURPOSE_REPA
            if arm_label != "REP-A":
                raise ValueError("ladder_representability requires arm == 'REP-A' (never E/E-strict)")
            _validate_fixed_diff(changes, allowed_axes)
            if not isinstance(distill_params, dict) or not distill_params:
                raise ValueError("ladder_representability requires non-empty distill_params")
            if fp.get("distill_params") and distill_params != fp["distill_params"]:
                raise ValueError("distill_params differ from frozen rung distill_params")
            lv = True
            snap_sha = fp["sha256"]

        bpr = batch_pr_counts.setdefault(rung, {k: 0 for k in PURPOSES})
        batch_counts[purpose] += 1
        bpr[purpose] += 1
        if counts[purpose] + batch_counts[purpose] > int(caps[purpose]):
            raise RuntimeError(f"batch would exceed aggregate cap for {purpose}: {counts[purpose]}+{batch_counts[purpose]} > {caps[purpose]}")
        if per_rc.get(rung, {k: 0 for k in PURPOSES})[purpose] + bpr[purpose] > int(pr_caps[purpose]):
            raise RuntimeError(f"batch would exceed per-rung cap for {rung}/{purpose}")

        existing_keys.add(key)
        now_ts = time.time()
        entry = {
            "entry_id": -1,
            "label": str(spec["label"]),
            "rung": rung,
            "arm": arm_label,
            "purpose": purpose,
            "pre_registration_ref": str(pre_ref),
            "allowed_axis_overrides": allowed_axes,
            "status": "started",
            "created_wall_time": now_ts,
            "purpose_note": str(spec.get("purpose_note", "")),
            "distill_params": distill_params if purpose == PURPOSE_REPA else None,
            "knobs_changed": changes,
            "task_knobs_changed_requiring_ladder": task_knobs,
            "ladder_verified_for_task": bool(lv),
            "ladder_evidence_ref": spec.get("ladder_evidence_ref") if purpose == PURPOSE_SEARCH else fp.get("ladder_evidence_ref"),
            "snapshot_sha256": snap_sha,
            "input_diet_groups": list(cfg_dict["input_diet"]["allowed_groups"]),
            "seed": seed,
            "bptt_horizon_ms": float(meta["K_trials_in_win"]) * float(cfg_dict["task"]["period_ms"]),
            "attempts": [{"attempt_index": 1, "status": "started", "started_wall_time": now_ts}],
        }
        prepared.append(entry)

    next_id = max(int(r["entry_id"]) for r in doc["runs"]) + 1 if doc["runs"] else 1
    ids = []
    for e in prepared:
        e["entry_id"] = next_id
        next_id += 1
        ids.append(e["entry_id"])
        doc["runs"].append(e)

    assert_within_caps(doc)
    _atomic_write_json(p, doc)
    return ids


def complete_ladder_run(path: str | Path, entry_id: int, status: str, outcome: dict[str, Any]) -> None:
    p = Path(path)
    doc = load_ladder_budget(p)
    matches = [r for r in doc["runs"] if int(r["entry_id"]) == int(entry_id)]
    if len(matches) != 1:
        raise KeyError(f"entry_id {entry_id} not found in {p}")
    now_ts = time.time()
    matches[0]["status"] = str(status)
    matches[0]["completed_wall_time"] = now_ts
    matches[0]["outcome"] = outcome
    attempts = matches[0].setdefault("attempts", [])
    if attempts:
        attempts[-1]["status"] = str(status)
        attempts[-1]["completed_wall_time"] = now_ts
        attempts[-1]["outcome"] = outcome
    assert_within_caps(doc)
    _atomic_write_json(p, doc)


def retry_ladder_entries(
    path: str | Path,
    entry_ids: list[int],
    specs: list[dict[str, Any]],
    reason: str = "infrastructure_restart_identical_snapshot",
) -> list[int]:
    p = Path(path)
    doc = load_ladder_budget(p)
    if len(entry_ids) != len(specs):
        raise ValueError("entry_ids and specs must have equal length")
    by_id = {}
    for eid in entry_ids:
        found = [r for r in doc["runs"] if int(r["entry_id"]) == int(eid)]
        if len(found) != 1:
            raise KeyError(f"entry_id {eid} not found")
        by_id[int(eid)] = found[0]

    for eid, spec in zip(entry_ids, specs):
        entry = by_id[int(eid)]
        purpose = spec["purpose"]
        if purpose != entry["purpose"]:
            raise ValueError(f"retry purpose mismatch on {eid}")
        rung = str(spec["rung"])
        if rung != entry["rung"]:
            raise ValueError(f"retry rung mismatch on {eid}")
        _validate_diet_and_consistency(spec["cfg_dict"], spec["meta"])
        flat = full_flat_paths(spec["meta"], spec["cfg_dict"])
        snap_sha = flat_sha256(flat) if purpose == PURPOSE_SEARCH else doc["frozen_rung_primaries"][rung]["sha256"]
        if purpose == PURPOSE_SEARCH and snap_sha != entry["snapshot_sha256"]:
            raise ValueError(f"retry snapshot_sha256 mismatch on {eid}; register a new diagnostic entry instead")
        if purpose != PURPOSE_SEARCH and diff_flat(doc["frozen_rung_primaries"][rung]["flat"], flat):
            raise ValueError(f"retry primary/REP-A config differs from frozen rung primary on {eid}")
        if int(spec["cfg_dict"]["seed"]) != int(entry["seed"]):
            raise ValueError(f"retry seed mismatch on {eid}")
        if str(spec["label"]) != entry["label"]:
            raise ValueError(f"retry label mismatch on {eid}")

    for eid in entry_ids:
        entry = by_id[int(eid)]
        attempts = entry.setdefault("attempts", [])
        prev_status = entry.get("status")
        now_ts = time.time()
        attempts.append(
            {
                "attempt_index": len(attempts) + 1,
                "status": "started",
                "started_wall_time": now_ts,
                "reason": str(reason),
                "previous_entry_status": prev_status,
            }
        )
        entry["status"] = "started"
    _atomic_write_json(p, doc)
    return [int(e) for e in entry_ids]
