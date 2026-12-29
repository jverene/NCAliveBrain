"""Checkpoint tensor JSON archival and mechanical DoD summary helpers (no .pt committed).

Every parameter tensor is stored as exact float32 values list + shape + dtype + SHA-256 of raw C-order
float32 bytes. Reconstruction verifies per-tensor SHA-256 and whole-model SHA-256 before returning
tensors so tests and fresh runs can load exact weights without committing .pt files (AGENTS.md rule).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import torch

REQUIRED_DOD_GATES = ("EG1", "EG2", "EG3", "EG4", "EG5", "audit")


def tensor_to_archive_entry(t: torch.Tensor) -> dict[str, Any]:
    arr = t.detach().cpu().to(dtype=torch.float32).contiguous().numpy().astype(np.float32)
    raw = arr.tobytes(order="C")
    return {
        "dtype": "float32",
        "shape": [int(x) for x in arr.shape],
        "values": [float(v) for v in arr.reshape(-1).tolist()],
        "sha256_bytes": hashlib.sha256(raw).hexdigest(),
        "n_elements": int(arr.size),
    }


def tensor_from_archive_entry(entry: dict[str, Any]) -> torch.Tensor:
    if str(entry["dtype"]) != "float32":
        raise ValueError(f"unsupported archived dtype {entry['dtype']!r}")
    vals = entry["values"]
    if len(vals) != int(entry["n_elements"]):
        raise ValueError("archived values length mismatch")
    arr = np.asarray(vals, dtype=np.float32).reshape(tuple(int(x) for x in entry["shape"]))
    raw = arr.tobytes(order="C")
    got_sha = hashlib.sha256(raw).hexdigest()
    if got_sha != entry["sha256_bytes"]:
        raise ValueError(f"archived tensor sha256 mismatch: {got_sha} != {entry['sha256_bytes']}")
    t = torch.from_numpy(arr.copy()).to(dtype=torch.float32)
    return t


def build_model_archive(rule_sd: dict[str, Any]) -> dict[str, Any]:
    model_sd = rule_sd["model"] if "model" in rule_sd else rule_sd
    entries = {str(k): tensor_to_archive_entry(v) for k, v in model_sd.items() if isinstance(v, torch.Tensor)}
    hash_map = {k: entries[k]["sha256_bytes"] for k in sorted(entries.keys())}
    whole_sha = hashlib.sha256(json.dumps(hash_map, sort_keys=True).encode("utf-8")).hexdigest()
    out_names = list(rule_sd.get("out_names", [])) if isinstance(rule_sd, dict) else []
    return {"model_tensors": entries, "out_names": out_names, "whole_model_sha256": whole_sha}


def reconstruct_rule_sd(archive_entry: dict[str, Any]) -> dict[str, Any]:
    tens = {k: tensor_from_archive_entry(v) for k, v in archive_entry["model_tensors"].items()}
    hash_map = {k: archive_entry["model_tensors"][k]["sha256_bytes"] for k in sorted(tens.keys())}
    whole_sha = hashlib.sha256(json.dumps(hash_map, sort_keys=True).encode("utf-8")).hexdigest()
    if whole_sha != archive_entry["whole_model_sha256"]:
        raise ValueError("whole_model_sha256 mismatch on archive reconstruction")
    return {"model": tens, "out_names": list(archive_entry["out_names"])}


def compute_mechanical_dod(gates: dict[str, Any]) -> tuple[bool, str, dict[str, bool]]:
    missing = [k for k in REQUIRED_DOD_GATES if k not in gates]
    if missing:
        raise ValueError(f"missing DoD gate booleans: {missing}")
    clean = {k: bool(gates[k]) for k in REQUIRED_DOD_GATES}
    all_pass = bool(all(clean[k] for k in REQUIRED_DOD_GATES))
    conclusion = (
        "engineering_validated_on_dev_seeds_ready_for_fresh_scientific_eval"
        if all_pass
        else "engineering_not_ready_or_in_progress"
    )
    return all_pass, conclusion, clean
