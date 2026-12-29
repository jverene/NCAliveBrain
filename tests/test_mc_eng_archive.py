"""Unit tests for checkpoint float32 archive round-trip and mechanical DoD logic."""

from __future__ import annotations

import hashlib
import torch

from ncalive_brain.microcircuit import eng_archive


def test_tensor_archive_exact_bitwise_roundtrip_and_hash_guard() -> None:
    t = torch.randn(11, 14, generator=torch.Generator().manual_seed(7), dtype=torch.float32)
    sd = {"model": {"weight": t, "bias": torch.randn(11, dtype=torch.float32)}, "out_names": ["a", "b"]}
    arch = eng_archive.build_model_archive(sd)
    rec = eng_archive.reconstruct_rule_sd(arch)
    assert torch.equal(rec["model"]["weight"], t)
    assert rec["out_names"] == ["a", "b"]

    # Tamper values without updating hash -> rejected
    bad = {"model_tensors": {k: dict(v) for k, v in arch["model_tensors"].items()}, "out_names": list(arch["out_names"]), "whole_model_sha256": arch["whole_model_sha256"]}
    bad["model_tensors"]["weight"]["values"][0] += 0.5
    try:
        eng_archive.reconstruct_rule_sd(bad)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_compute_mechanical_dod_truth_table() -> None:
    all_true = {k: True for k in eng_archive.REQUIRED_DOD_GATES}
    ok, conc, clean = eng_archive.compute_mechanical_dod(all_true)
    assert ok is True and conc == "engineering_validated_on_dev_seeds_ready_for_fresh_scientific_eval"

    for k in eng_archive.REQUIRED_DOD_GATES:
        g = dict(all_true)
        g[k] = False
        ok_k, conc_k, _ = eng_archive.compute_mechanical_dod(g)
        assert ok_k is False and conc_k == "engineering_not_ready_or_in_progress"

    try:
        eng_archive.compute_mechanical_dod({"EG1": True})
        raised = False
    except ValueError:
        raised = True
    assert raised
