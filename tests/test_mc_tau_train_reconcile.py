from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_mc_d2_tau_prior as d2t
from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, load_budget


def test_tau_prior_part_train_reconciles_saved_ckpts_without_retraining(tmp_path: Path, monkeypatch):
    real_b = ROOT / "docs/data/mc_e_diagnostic_budget.json"
    b = load_budget(real_b)
    tau_entries = [r for r in b["runs"] if r.get("purpose") == "preregistered_tau_prior_ablation"]
    assert len(tau_entries) == 16, f"expected 16 registered tau-prior entries in real budget, found {len(tau_entries)}"

    bmap: dict[str, dict[str, int]] = {}
    for r in b["runs"]:
        if r.get("purpose") != "preregistered_tau_prior_ablation":
            continue
        r["status"] = "started"
        lbl = r["label"]
        assert lbl.startswith("tauprior_") and "_s" in lbl
        rest = lbl[len("tauprior_"):]
        ckey, seed_s = rest.rsplit("_s", 1)
        bmap.setdefault(ckey, {})[seed_s] = int(r["entry_id"])

    tmp_b = tmp_path / "budget.json"
    tmp_b.write_text(json.dumps(b), encoding="utf-8")
    out_dir = tmp_path / "tau_prior_work"
    rules_dir = out_dir / "rules"
    rules_dir.mkdir(parents=True)
    (out_dir / "tau_prior_budget_map.json").write_text(json.dumps(bmap), encoding="utf-8")

    for ckey, smap in bmap.items():
        for seed_s in smap:
            torch.save(
                {
                    "seed": int(seed_s), "wall_sec": 123.0, "rule_frozen": True,
                    "final_parts": {"loss_task": 30.0, "mean_rate_hz": 10.0},
                },
                rules_dir / f"{ckey}_seed{int(seed_s)}.pt",
            )

    monkeypatch.setattr(d2t, "verify_prereg_committed", lambda p: {"mocked": True})
    args = argparse.Namespace(workers=1, skip_existing=True)
    d2t.part_train(args, tmp_b, out_dir)

    after = load_budget(tmp_b)
    assert diagnostic_search_count(after) == diagnostic_search_count(b) == 12
    t_after = [r for r in after["runs"] if r.get("purpose") == "preregistered_tau_prior_ablation"]
    assert len(t_after) == 16
    assert all(r["status"] == "completed_training" for r in t_after)
    assert all(r["outcome"]["reconciled_from_existing_checkpoint_no_retraining"] is True for r in t_after)
    assert all(r["outcome"]["rule_frozen"] is True for r in t_after)
