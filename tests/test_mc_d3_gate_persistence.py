from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_mc_d3_convergence as d3
from ncalive_brain.microcircuit.diagnostic_budget import load_budget


def test_part_gates_persists_per_gate_and_aggregate_json(tmp_path: Path, monkeypatch):
    real_budget = ROOT / "docs/data/mc_e_diagnostic_budget.json"
    budget = load_budget(real_budget)
    ref = d3.get_reference(real_budget)
    fake_out = {
        "gate_key": "release_0p7_L0",
        "l0_pass": True,
        "l1_pass": None,
        "ladder_pass": True,
        "l0_mean_acc_target_o_preout_fresh": 0.7,
        "l0_n_seeds_pass_fresh": 8,
        "l1_info": None,
        "task_extra_check": {"release_prob": 0.7},
    }

    monkeypatch.setattr(d3, "ROOT", tmp_path)
    monkeypatch.setattr(d3, "get_reference", lambda bpath: ref)
    monkeypatch.setattr(d3, "run_l0_only_noise_gate", lambda gk, cfg, out_dir, workers: dict(fake_out))

    args = argparse.Namespace(gate="release_0p7_L0", workers=1)
    d3.part_gates(args, tmp_path / "budget.json", tmp_path / "d3out")

    agg_p = tmp_path / "docs" / "data" / "mc_d3_ladder_gates.json"
    per_p = d3.ladder_json_path(tmp_path / "d3out", "release_0p7_L0")
    assert agg_p.exists() and per_p.exists()
    import json
    agg = json.loads(agg_p.read_text())
    per = json.loads(per_p.read_text())
    assert agg["gates"]["release_0p7_L0"]["ladder_pass"] is True
    assert per["l0_pass"] is True and per["gate_key"] == "release_0p7_L0"
    assert budget.get("frozen_primary_sha256")
