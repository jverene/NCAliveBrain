"""Deterministic canonical JSON and physics-state SHA-256 hashing (pure stdlib + numpy/torch)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

PHYSICS_ENGINE_SD_KEYS = (
    "state",
    "rule",
    "B",
    "master_rng",
    "rng_state_init",
    "rng_bg",
    "rng_release",
    "rng_interv",
    "plasticity_enabled",
    "synapses_revision",
    "neuro_drive_source",
    "neuro_drive_ticks",
    "neuro_spatial_source",
    "neuro_spatial_ticks",
    "modulator_gain",
    "dense_reference",
    "stim_buffer",
    "task",
    "n_nan_events",
)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    raise TypeError(f"object of type {type(o).__name__} is not JSON serializable")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default).encode("utf-8")


def canonical_json_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _feed_tree(h: "hashlib._Hash", obj: Any) -> None:
    if obj is None:
        h.update(b"N")
    elif isinstance(obj, bool):
        h.update(b"B1" if obj else b"B0")
    elif isinstance(obj, (int, np.integer)) and not isinstance(obj, bool):
        s = str(int(obj)).encode("ascii")
        h.update(b"I" + str(len(s)).encode("ascii") + b":" + s)
    elif isinstance(obj, (float, np.floating)):
        b = float(obj).hex().encode("ascii")
        h.update(b"F" + str(len(b)).encode("ascii") + b":" + b)
    elif isinstance(obj, str):
        b = obj.encode("utf-8")
        h.update(b"S" + str(len(b)).encode("ascii") + b":" + b)
    elif isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        meta = json.dumps([str(t.dtype), list(t.shape)], separators=(",", ":")).encode("utf-8")
        raw = t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.uint16).numpy().tobytes()
        h.update(b"T" + str(len(meta)).encode("ascii") + b":" + meta + str(len(raw)).encode("ascii") + b":" + raw)
    elif isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        meta = json.dumps([str(arr.dtype), list(arr.shape)], separators=(",", ":")).encode("utf-8")
        raw = arr.tobytes()
        h.update(b"A" + str(len(meta)).encode("ascii") + b":" + meta + str(len(raw)).encode("ascii") + b":" + raw)
    elif isinstance(obj, dict):
        keys = sorted(obj.keys(), key=lambda k: str(k))
        h.update(b"D" + str(len(keys)).encode("ascii") + b":")
        for k in keys:
            _feed_tree(h, str(k))
            _feed_tree(h, obj[k])
        h.update(b"d")
    elif isinstance(obj, (list, tuple)):
        h.update(b"L" + str(len(obj)).encode("ascii") + b":")
        for v in obj:
            _feed_tree(h, v)
        h.update(b"l")
    else:
        raise TypeError(f"unsupported type in state_tree_sha256: {type(obj).__name__}")


def state_tree_sha256(obj: Any) -> str:
    h = hashlib.sha256()
    _feed_tree(h, obj)
    return h.hexdigest()


def physics_payload_from_engine_sd(engine_sd: dict[str, Any]) -> dict[str, Any]:
    return {k: engine_sd[k] for k in PHYSICS_ENGINE_SD_KEYS if k in engine_sd}


def engine_physics_sha256(engine: Any) -> str:
    return state_tree_sha256(physics_payload_from_engine_sd(engine.state_dict()))


def engine_sd_physics_sha256(engine_sd: dict[str, Any]) -> str:
    return state_tree_sha256(physics_payload_from_engine_sd(engine_sd))


def topology_arrays_sha256(topo: Any) -> str:
    payload = {
        "positions": topo.positions.detach().cpu().numpy().astype(np.float64),
        "edge_src": topo.edge_src.detach().cpu().numpy().astype(np.int64),
        "edge_dst": topo.edge_dst.detach().cpu().numpy().astype(np.int64),
        "edge_delay": topo.edge_delay.detach().cpu().numpy().astype(np.int64),
        "edge_len_um": topo.edge_len_um.detach().cpu().numpy().astype(np.float64),
        "L": int(topo.L),
        "N": int(topo.N),
        "E": int(topo.E),
    }
    return state_tree_sha256(payload)


def assert_no_dense_node_pair_tensors(obj: Any, n_cells: int, path: str = "root") -> None:
    """Raise AssertionError if any tensor/ndarray has two dimensions both >= 0.5 * n_cells."""
    threshold = max(8, int(0.5 * int(n_cells)))
    if isinstance(obj, torch.Tensor):
        if obj.dim() >= 2:
            shape = list(obj.shape)
            big = [i for i, d in enumerate(shape) if d >= threshold]
            if len(big) >= 2:
                raise AssertionError(f"dense node-pair-like tensor at {path}: shape={shape}, threshold={threshold}")
    elif isinstance(obj, np.ndarray):
        if obj.ndim >= 2:
            shape = list(obj.shape)
            big = [i for i, d in enumerate(shape) if d >= threshold]
            if len(big) >= 2:
                raise AssertionError(f"dense node-pair-like ndarray at {path}: shape={shape}, threshold={threshold}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_dense_node_pair_tensors(v, n_cells, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:64]):
            assert_no_dense_node_pair_tensors(v, n_cells, f"{path}[{i}]")


def verify_repo_freezes(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Read-only verification of all freeze-pin files, append-only prefixes, and budgets."""
    from dataclasses import asdict

    from ncalive_brain.microcircuit.config import MicrocircuitConfig

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    ladder_fz = json.loads((root / "docs/data/mc_ladder_baseline_freeze.json").read_text(encoding="utf-8"))
    eng_fz = json.loads((root / "docs/data/mc_eng_baseline_freeze.json").read_text(encoding="utf-8"))
    of_fz = json.loads((root / "docs/data/mc_of_track_freeze.json").read_text(encoding="utf-8"))

    mismatches: list[str] = []
    code_pin_paths: set[str] = set()

    def check_map(m: dict[str, str], label: str, track_code: bool = False) -> None:
        for rel, expected in m.items():
            p = root / rel
            if not p.exists():
                mismatches.append(f"{label}:missing:{rel}")
                continue
            got = sha256_file(p)
            if got != expected:
                mismatches.append(f"{label}:sha_mismatch:{rel}")
            if track_code and rel.endswith(".py"):
                code_pin_paths.add(rel)

    check_map(ladder_fz["protected_runtime_sha256"], "ladder_protected_runtime", track_code=True)
    check_map(ladder_fz["immutable_baseline_doc_result_sha256"], "ladder_immutable")
    check_map(eng_fz["frozen_prior_scientific_files_sha256"], "eng_frozen_prior_scientific")
    check_map(eng_fz["frozen_runtime_hashes_from_baseline_freeze"], "eng_frozen_runtime", track_code=True)
    check_map(of_fz["protected_and_prior_code_sha256"], "of_protected_and_prior_code", track_code=True)
    check_map(of_fz["frozen_scientific_files_sha256"], "of_frozen_scientific")
    check_map(of_fz["scientific_budgets_sha256"], "of_scientific_budgets")

    budgets_sha = {
        "docs/data/mc_e_diagnostic_budget.json": sha256_file(root / "docs/data/mc_e_diagnostic_budget.json"),
        "docs/data/mc_ladder_budget.json": sha256_file(root / "docs/data/mc_ladder_budget.json"),
        "docs/data/mc_of_eng_ledger.json": sha256_file(root / "docs/data/mc_of_eng_ledger.json"),
    }
    for rel in ("docs/data/mc_e_diagnostic_budget.json", "docs/data/mc_ladder_budget.json"):
        if budgets_sha[rel] != eng_fz["microcircuit_e_budget_file_sha256_immutable" if "mc_e_" in rel else "prior_ladder_budget_file_sha256_immutable"]:
            mismatches.append(f"budget_immutable_sha_mismatch:{rel}")

    prefix_bad: list[str] = []
    for rel, meta in ladder_fz["append_only_doc_prefix_at_freeze"].items():
        b = (root / rel).read_bytes()
        prefix = b[: int(meta["byte_len"])]
        if hashlib.sha256(prefix).hexdigest() != meta["sha256"]:
            prefix_bad.append(rel)

    mech_default = all(v is False for v in asdict(MicrocircuitConfig().mechanisms).values())
    if not mech_default:
        mismatches.append("default_mechanism_flags_not_all_false")

    return {
        "all_pins_ok": len(mismatches) == 0 and len(prefix_bad) == 0,
        "n_unique_code_files_pinned": len(code_pin_paths),
        "expected_19_code_files_pinned": len(code_pin_paths) == 19,
        "code_pins_ok": len(code_pin_paths) == 19 and not any("runtime" in m or "code" in m for m in mismatches),
        "append_only_prefixes_ok": len(prefix_bad) == 0,
        "append_only_prefix_mismatches": prefix_bad,
        "default_mechanism_flags_all_false": bool(mech_default),
        "mismatches": mismatches,
        "budget_files_sha256": budgets_sha,
    }
