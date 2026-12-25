from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_committed_legacy_acceptance_and_microcircuit_e2e_artifacts_pass():
    acc = json.loads((ROOT / "docs/data/acceptance_summary.json").read_text(encoding="utf-8"))
    assert acc["total_checks"] == 24 and acc["passed"] == 24 and acc["failed"] == 0
    assert acc["all_passed"] is True
    assert all(c["passed"] is True for c in acc["checks"])

    mc = json.loads((ROOT / "docs/data/mc_viewer_e2e_summary.json").read_text(encoding="utf-8"))
    assert mc["engine_kind"] == "microcircuit"
    assert mc["total_checks"] >= 15 and mc["passed"] == mc["total_checks"] and mc["failed"] == 0
    assert mc["all_passed"] is True
    assert all(c["passed"] is True for c in mc["checks"])
