"""Hard-capped, persistent ledger for E-strict bounded diagnostic meta-training runs.

Enforces AGENTS.md rule 4 and UNIFIED_MICROCIRCUIT.md section 6:
- at most `cap` (default 20) `diagnostic_search` E-strict runs;
- every changed field across the COMPLETE flattened meta-params dict and MicrocircuitConfig
  dict (except per-seed `cfg.seed`) is diffed against baseline/frozen-primary and must be
  explicitly whitelisted — no config override can smuggle an unlisted change;
- strict E diet integrity (exact allowed_groups, no mech traces, rule_origin E);
- failed/aborted runs remain counted forever (status updated, never deleted);
- task timing/reward changes require prior L0/L1 ladder verification on that exact task config;
- `preregistered_convergence` and `preregistered_tau_prior_ablation` runs at an already frozen
  primary config are tracked under their own purpose with pre_registration_ref and explicit
  `allowed_axis_overrides` (flat dot-paths) so convergence matrices cannot loop back into tuning.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from ncalive_brain.microcircuit.config import STRICT_E_GROUPS

DEFAULT_BUDGET_CAP = 20

PURPOSES = frozenset(
    {"diagnostic_search", "preregistered_convergence", "preregistered_tau_prior_ablation"}
)

ALLOWED_DIAG_META_KEYS = frozenset(
    {
        "lr", "w_task", "w_rate", "w_energy", "min_hz", "max_hz",
        "tgt_high_hz", "tgt_low_hz", "loss_mode", "K_trials_in_win",
        "K_latent", "learn_log_tau", "latent_tau_prior",
    }
)

INFRA_META_KEYS = frozenset(
    {"B", "n_meta_updates", "num_threads_per_worker", "max_grad_norm", "surrogate_temp"}
)

ALLOWED_DIAG_CFG_PATHS = frozenset(
    {
        "input_diet.K_latent",
        "input_diet.mod_env_scale",
        "input_diet.latent_tau_prior",
        "input_diet.learn_log_tau",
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

D3_AXIS_META_EXTRA_KEYS = frozenset({"edge_hidden", "edge_layers"})

D3_AXIS_CFG_PATHS = frozenset(
    {
        "input_diet.edge_hidden",
        "input_diet.edge_layers",
        "graph.num_cells",
        "graph.mean_in_degree",
        "graph.sigma_um",
        "graph.substrate",
        "plasticity.release_prob",
        "background.ext_e_hz",
        "background.q_bg_e",
        "task.sensory_delay_ms",
        "task.name",
        "input_diet.uniform_tau_ms",
        "input_diet.tau_min_ms",
        "input_diet.tau_max_ms",
    }
)

TASK_LADDER_KNOB_PATHS = frozenset(
    {
        "cfg.task.reward_amplitude",
        "cfg.task.m_env_unrewarded_amplitude",
        "cfg.task.reward_duration_ms",
        "cfg.task.reward_delay_ms",
        "cfg.task.cue_duration_ms",
        "cfg.task.period_ms",
        "cfg.task.cue_amplitude",
        "cfg.task.name",
        "cfg.task.sensory_delay_ms",
    }
)

IGNORED_PER_SEED_PATHS = frozenset({"cfg.seed", "cfg.params.rule_init_seed"})

FORBIDDEN_RESCUE_TOKENS = (
    "elig", "tag", "pre_trace", "post_trace", "pre_rate", "post_rate",
    "post_v", "teacher", "distill", "mech_a_plus", "mech_a_minus", "mech_lr",
)


def flatten_dict(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten_dict(v, prefix=f"{key}."))
        else:
            out[key] = v
    return out


def full_flat_paths(meta: dict[str, Any], cfg_dict: dict[str, Any]) -> dict[str, Any]:
    out = {f"meta.{k}": v for k, v in flatten_dict(meta).items()}
    for k, v in flatten_dict(cfg_dict).items():
        key = f"cfg.{k}"
        if key not in IGNORED_PER_SEED_PATHS:
            out[key] = v
    return out


def diff_flat(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k in sorted(set(base) | set(cand)):
        b = base.get(k, None)
        c = cand.get(k, None)
        if isinstance(b, (int, float)) and isinstance(c, (int, float)) and not isinstance(b, bool) and not isinstance(c, bool):
            same = abs(float(b) - float(c)) <= 1e-12
        else:
            same = b == c
        if not same:
            out[k] = {"baseline": b, "value": c}
    return out


def flat_sha256(flat: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(flat, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_strict_e_cfg_dict(cfg_dict: dict[str, Any]) -> None:
    diet = cfg_dict.get("input_diet", {})
    groups = list(diet.get("allowed_groups", []))
    if set(groups) != set(STRICT_E_GROUPS) or len(groups) != len(set(STRICT_E_GROUPS)):
        raise ValueError(f"E-strict allowed_groups must be exactly {list(STRICT_E_GROUPS)}, got {groups}")
    if str(diet.get("mode")) != "E-strict":
        raise ValueError(f"E-strict input_diet.mode must be 'E-strict', got {diet.get('mode')!r}")
    ch = cfg_dict.get("channels", {})
    if bool(ch.get("mech_edge_traces", False)):
        raise ValueError("E-strict forbids mech_edge_traces (pre_trace/post_trace/elig channels)")
    pl = cfg_dict.get("plasticity", {})
    if str(pl.get("rule_origin")) != "E":
        raise ValueError("E-strict requires plasticity.rule_origin == 'E'")


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_budget(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def diagnostic_search_count(doc: dict[str, Any]) -> int:
    return sum(1 for r in doc["runs"] if r.get("purpose") == "diagnostic_search")


def _validate_flat_changes(changes: dict[str, dict[str, Any]], allow_d3_axis: bool) -> list[str]:
    unknown = []
    for full_k in changes:
        low = full_k.lower()
        if any(tok in low for tok in FORBIDDEN_RESCUE_TOKENS):
            raise ValueError(f"forbidden anti-rescue field {full_k!r} in E-strict run")
        if full_k.startswith("meta."):
            mk = full_k[len("meta."):]
            ok = mk in ALLOWED_DIAG_META_KEYS or mk in INFRA_META_KEYS or (allow_d3_axis and mk in D3_AXIS_META_EXTRA_KEYS)
        elif full_k.startswith("cfg."):
            ck = full_k[len("cfg."):]
            ok = ck in ALLOWED_DIAG_CFG_PATHS or (allow_d3_axis and ck in D3_AXIS_CFG_PATHS)
        else:
            ok = False
        if not ok:
            unknown.append(full_k)
    if unknown:
        raise ValueError(f"fields not permitted by E-strict whitelist: {unknown}")
    return sorted(k for k in changes if k in TASK_LADDER_KNOB_PATHS)


def init_budget(
    path: str | Path,
    baseline_meta: dict[str, Any],
    baseline_cfg_dict: dict[str, Any],
    historical_runs: list[dict[str, Any]],
    cap: int = DEFAULT_BUDGET_CAP,
    allocation_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"budget file already exists: {p}")
    if len(historical_runs) > cap:
        raise ValueError("historical runs exceed budget cap")
    validate_strict_e_cfg_dict(baseline_cfg_dict)
    base_flat = full_flat_paths(baseline_meta, baseline_cfg_dict)
    entries = []
    for i, h in enumerate(historical_runs, start=1):
        e = dict(h)
        e["entry_id"] = i
        e["purpose"] = "diagnostic_search"
        e["origin"] = "historical_or_conservative_reserve"
        e.setdefault("status", "completed_historical")
        entries.append(e)
    doc = {
        "cap": int(cap),
        "budget_kind": "E-strict diagnostic-search meta-training runs (AGENTS.md rule 4)",
        "anti_rescue_rule": "no traces/rates/elig/tag/teacher targets added to E-strict; any assisted variant is a separate E-assisted arm",
        "baseline_flat": base_flat,
        "baseline_sha256": flat_sha256(base_flat),
        "allocation_plan": allocation_plan or {},
        "frozen_primary_flat": None,
        "frozen_primary_sha256": None,
        "runs": entries,
    }
    _atomic_write_json(p, doc)
    return doc


def freeze_primary_config(
    path: str | Path, meta: dict[str, Any], cfg_dict: dict[str, Any]
) -> str:
    p = Path(path)
    doc = load_budget(p)
    if doc.get("frozen_primary_sha256") is not None:
        raise RuntimeError("primary config already frozen in budget file; cannot change retroactively")
    validate_strict_e_cfg_dict(cfg_dict)
    flat = full_flat_paths(meta, cfg_dict)
    h = flat_sha256(flat)
    doc["frozen_primary_flat"] = flat
    doc["frozen_primary_sha256"] = h
    _atomic_write_json(p, doc)
    return h


def register_e_strict_runs_batch(
    path: str | Path, specs: list[dict[str, Any]]
) -> list[int]:
    """Atomically validate and register a batch of E-strict runs (never deletes failed runs)."""
    p = Path(path)
    doc = load_budget(p)
    cap = int(doc["cap"])
    n_search_already = diagnostic_search_count(doc)
    n_search_new = sum(1 for s in specs if s.get("purpose", "diagnostic_search") == "diagnostic_search")
    if n_search_already + n_search_new > cap:
        raise RuntimeError(
            f"E-strict diagnostic-search batch of {n_search_new} would exceed budget: "
            f"{n_search_already} already used + {n_search_new} requested > {cap} cap"
        )
    next_id = max(int(r["entry_id"]) for r in doc["runs"]) + 1 if doc["runs"] else 1
    new_entries: list[dict[str, Any]] = []
    ids: list[int] = []
    for spec in specs:
        purpose = spec.get("purpose", "diagnostic_search")
        if purpose not in PURPOSES:
            raise ValueError(f"purpose must be one of {sorted(PURPOSES)}, got {purpose!r}")
        cfg_dict = spec["cfg_dict"]
        meta = spec["meta"]
        task_config_dict = cfg_dict["task"]
        validate_strict_e_cfg_dict(cfg_dict)
        flat = full_flat_paths(meta, cfg_dict)
        if purpose == "diagnostic_search":
            ref_flat = doc["baseline_flat"]
            changes = diff_flat(ref_flat, flat)
            task_knobs = _validate_flat_changes(changes, allow_d3_axis=False)
        else:
            if not spec.get("pre_registration_ref"):
                raise ValueError(f"{purpose} run requires pre_registration_ref (committed doc/section or commit)")
            if doc.get("frozen_primary_sha256") is None or not doc.get("frozen_primary_flat"):
                raise RuntimeError(f"{purpose} run requires frozen_primary to be frozen first")
            ref_flat = doc["frozen_primary_flat"]
            changes = diff_flat(ref_flat, flat)
            allowed_axes = set(spec.get("allowed_axis_overrides") or [])
            disallowed = sorted(set(changes) - allowed_axes)
            if disallowed:
                raise ValueError(
                    f"{purpose} run changes paths {disallowed} outside declared allowed_axis_overrides {sorted(allowed_axes)}"
                )
            _validate_flat_changes(changes, allow_d3_axis=True)
            task_knobs = sorted(k for k in changes if k in TASK_LADDER_KNOB_PATHS)
        ladder_verified_for_task = bool(spec.get("ladder_verified_for_task", False))
        if task_knobs and not ladder_verified_for_task:
            raise ValueError(
                f"task timing/reward paths {task_knobs} differ from reference: "
                "L0/L1 ladder must be re-verified on this exact task config first (ladder_verified_for_task=True)"
            )
        now_ts = time.time()
        new_entries.append(
            {
                "entry_id": next_id,
                "label": str(spec["label"]),
                "purpose": purpose,
                "pre_registration_ref": spec.get("pre_registration_ref"),
                "allowed_axis_overrides": sorted(spec.get("allowed_axis_overrides") or []),
                "origin": "logged_run",
                "status": "started",
                "created_wall_time": now_ts,
                "purpose_note": str(spec.get("purpose_note", "")),
                "knobs_changed": changes,
                "task_knobs_changed_requiring_ladder": task_knobs,
                "ladder_verified_for_task": ladder_verified_for_task,
                "snapshot_sha256": flat_sha256(flat),
                "input_diet_groups": list(cfg_dict["input_diet"]["allowed_groups"]),
                "seed": int(cfg_dict["seed"]),
                "bptt_horizon_ms": float(meta["K_trials_in_win"]) * float(task_config_dict["period_ms"]),
                "attempts": [
                    {
                        "attempt_index": 1,
                        "status": "started",
                        "started_wall_time": now_ts,
                    }
                ],
            }
        )
        ids.append(next_id)
        next_id += 1
    doc["runs"].extend(new_entries)
    _atomic_write_json(p, doc)
    return ids


def register_e_strict_run(
    path: str | Path,
    label: str,
    cfg_dict: dict[str, Any],
    meta: dict[str, Any],
    purpose: str = "diagnostic_search",
    ladder_verified_for_task: bool = False,
    pre_registration_ref: str | None = None,
    allowed_axis_overrides: list[str] | None = None,
    purpose_note: str = "",
) -> int:
    ids = register_e_strict_runs_batch(
        path,
        [
            {
                "label": label,
                "cfg_dict": cfg_dict,
                "meta": meta,
                "purpose": purpose,
                "ladder_verified_for_task": ladder_verified_for_task,
                "pre_registration_ref": pre_registration_ref,
                "allowed_axis_overrides": allowed_axis_overrides,
                "purpose_note": purpose_note,
            }
        ],
    )
    return ids[0]


def complete_e_strict_run(
    path: str | Path, entry_id: int, status: str, outcome: dict[str, Any]
) -> None:
    p = Path(path)
    doc = load_budget(p)
    matches = [r for r in doc["runs"] if int(r["entry_id"]) == int(entry_id)]
    if len(matches) != 1:
        raise KeyError(f"entry_id {entry_id} not found in budget file {p}")
    now_ts = time.time()
    matches[0]["status"] = str(status)
    matches[0]["completed_wall_time"] = now_ts
    matches[0]["outcome"] = outcome
    attempts = matches[0].get("attempts")
    if isinstance(attempts, list) and attempts:
        attempts[-1]["status"] = str(status)
        attempts[-1]["completed_wall_time"] = now_ts
        attempts[-1]["outcome"] = outcome
    _atomic_write_json(p, doc)


def retry_e_strict_entries(
    path: str | Path,
    entry_ids: list[int],
    specs: list[dict[str, Any]],
    reason: str = "infrastructure_restart_identical_snapshot",
) -> list[int]:
    """Re-start existing budget entries ONLY if snapshot hash, seed, label and purpose match.

    Pure infrastructure restarts never consume a new scientific diagnostic-search slot and
    can never smuggle a changed config or seed: snapshot_sha256, seed, label and purpose are
    all verified against the registered entry. Full attempt history is preserved in `attempts`.
    """
    p = Path(path)
    doc = load_budget(p)
    if len(entry_ids) != len(specs):
        raise ValueError("entry_ids and specs must have equal length")
    by_id = {}
    for eid in entry_ids:
        found = [r for r in doc["runs"] if int(r["entry_id"]) == int(eid)]
        if len(found) != 1:
            raise KeyError(f"entry_id {eid} not found in budget file {p}")
        if int(eid) in by_id:
            raise ValueError(f"duplicate entry_id {eid} in retry list")
        by_id[int(eid)] = found[0]

    now_ts = time.time()
    for eid, spec in zip(entry_ids, specs):
        entry = by_id[int(eid)]
        purpose = spec.get("purpose", "diagnostic_search")
        cfg_dict = spec["cfg_dict"]
        meta = spec["meta"]
        validate_strict_e_cfg_dict(cfg_dict)
        if purpose != entry.get("purpose"):
            raise ValueError(f"retry entry {eid} purpose mismatch: {purpose} vs {entry.get('purpose')}")
        snap_sha = flat_sha256(full_flat_paths(meta, cfg_dict))
        if snap_sha != entry.get("snapshot_sha256"):
            raise ValueError(f"retry entry {eid} snapshot_sha256 mismatch (config changed; register a new budget run instead)")
        if int(cfg_dict["seed"]) != int(entry["seed"]):
            raise ValueError(f"retry entry {eid} seed mismatch")
        if str(spec["label"]) != str(entry["label"]):
            raise ValueError(f"retry entry {eid} label mismatch")

    for eid in entry_ids:
        entry = by_id[int(eid)]
        attempts = entry.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            attempts = [
                {
                    "attempt_index": 1,
                    "status": entry.get("status", "started"),
                    "started_wall_time": entry.get("created_wall_time", now_ts),
                    "completed_wall_time": entry.get("completed_wall_time"),
                    "outcome": entry.get("outcome"),
                    "note": "original attempt recorded before attempts-list introduction",
                }
            ]
        prev_status = entry.get("status")
        attempts.append(
            {
                "attempt_index": len(attempts) + 1,
                "status": "started",
                "started_wall_time": now_ts,
                "reason": str(reason),
                "previous_entry_status": prev_status,
            }
        )
        entry["attempts"] = attempts
        entry["status"] = "started"
        entry["previous_outcome_before_retry"] = entry.get("outcome")
    _atomic_write_json(p, doc)
    return [int(e) for e in entry_ids]
