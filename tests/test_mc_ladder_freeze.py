from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, load_budget
from ncalive_brain.microcircuit.config import MicrocircuitConfig

ROOT = Path(__file__).resolve().parent.parent


def test_protected_runtime_and_mechanisms_and_micro_budget_stay_frozen():
    fz = json.loads((ROOT / "docs/data/mc_ladder_baseline_freeze.json").read_text(encoding="utf-8"))
    assert fz["baseline_commit"] == "4bf85753bf9cfb1d558ce0e7ed949e83a9607d32"
    for rel, sha in fz["protected_runtime_sha256"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, f"protected runtime file modified after baseline freeze: {rel}"

    for flag_name in vars(MicrocircuitConfig().mechanisms).keys():
        assert getattr(MicrocircuitConfig().mechanisms, flag_name) is False

    bdoc = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    assert diagnostic_search_count(bdoc) == 12
    assert int(bdoc["cap"]) == 20
    assert len(bdoc["runs"]) == fz["microcircuit_budget_frozen_state"]["total_runs_entries"]
    assert bdoc["frozen_primary_sha256"] == fz["microcircuit_budget_frozen_state"]["frozen_primary_sha256"]
    for rel, sha in fz["immutable_baseline_doc_result_sha256"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, f"immutable baseline doc/result modified: {rel}"

    for rel, meta in fz["append_only_doc_prefix_at_freeze"].items():
        b = (ROOT / rel).read_bytes()
        prefix = b[: int(meta["byte_len"])]
        assert hashlib.sha256(prefix).hexdigest() == meta["sha256"], f"append-only doc prefix altered: {rel}"
