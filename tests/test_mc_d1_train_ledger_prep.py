from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_mc_d1_primary as d1p
from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, load_budget


def test_d1_part_train_prep_handles_none_seed_reserve_entry_without_pool(tmp_path: Path, monkeypatch):
    real_b = ROOT / "docs/data/mc_e_diagnostic_budget.json"
    b = load_budget(real_b)
    assert any(r.get("seed") is None for r in b["runs"]), "reserve budget entry with seed=None expected"

    tmp_b = tmp_path / "budget.json"
    shutil.copyfile(real_b, tmp_b)
    work_dir = tmp_path / "d1_work"
    rules = work_dir / "rules"
    rules.mkdir(parents=True)

    for arm in ("E-strict", "E-assisted", "E-noLatent"):
        for s in d1p.PRIMARY_SEEDS:
            (rules / f"{arm}_seed{s}.pt").touch()

    seed_to_eid = {
        str(int(r["seed"])): int(r["entry_id"])
        for r in b["runs"]
        if r.get("label", "").startswith("primary_E-strict_s") and r.get("seed") is not None
    }
    assert len(seed_to_eid) == 8
    (work_dir / "primary_budget_entry_ids.json").write_text(__import__("json").dumps(seed_to_eid), encoding="utf-8")

    monkeypatch.setattr(d1p, "_verify_budget_committed_and_pushed", lambda p: {"HEAD_blob_sha1": "mocked"})
    args = argparse.Namespace(seeds="", arms="E-strict,E-assisted,E-noLatent", skip_existing=True)
    d1p.part_train(args, tmp_b, work_dir)

    b_after = load_budget(tmp_b)
    assert diagnostic_search_count(b_after) == diagnostic_search_count(b) == 12
    assert len(b_after["runs"]) == len(b["runs"])
    assert not (work_dir / "train_summary_last_run.json").exists()
