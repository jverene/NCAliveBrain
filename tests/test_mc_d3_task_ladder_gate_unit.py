from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_mc_d3_convergence as d3
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import load_budget


def test_task_ladder_gate_emits_valid_A_configs_and_matches_candidate_train_cfg(tmp_path: Path, monkeypatch):
    budget_p = ROOT / "docs/data/mc_e_diagnostic_budget.json"
    load_budget(budget_p)
    ref = d3.get_reference(budget_p)
    seen_ov_count = {"n": 0}

    def fake_run_pool(fn, jobs, workers, label):
        for j in jobs:
            cfg = MicrocircuitConfig.from_dict(j["overrides"])
            cfg.validate()
            assert cfg.plasticity.rule_origin == "A"
            assert cfg.input_diet.mode == "mechanistic"
            assert cfg.channels.mech_edge_traces is True
            seen_ov_count["n"] += 1
        if "_l0_" in label:
            return [
                {
                    "seed": j["seed"],
                    "l0_pass": True,
                    "weights_frozen_bitwise": True,
                    "views": {"o_preout_bins": {"target": {"accuracy": 0.7}}},
                }
                for j in jobs
            ]
        return [
            {
                "seed": j["seed"],
                "nl_weights_untouched_bitwise": True,
                "probe_777": {"gain_anticip_diff_hz": 5.0, "pl_mean_e_rate_hz": 10.0},
                "probe_individual_heldout": {"gain_anticip_diff_hz": 4.5},
            }
            for j in jobs
        ]

    monkeypatch.setattr(d3.em, "run_pool", fake_run_pool)
    monkeypatch.setattr(d3, "ridge_sanity_check", lambda: {"noiseless_r2": 1.0})

    for gate_key, cond_key, task_extra in (
        ("delay_plus30ms_ladder", "delay_plus30ms", {"reward_delay_ms": float(ref["base_cfg"]["task"]["reward_delay_ms"]) + 30.0}),
        ("delayed_xor_ladder", "delayed_xor", {"name": "delayed_xor"}),
    ):
        base_cue = float(ref["base_cfg"]["task"]["cue_amplitude"])
        out_dir = tmp_path / cond_key
        out = d3.run_task_ladder_gate(gate_key, ref["base_cfg"], task_extra, [base_cue, base_cue * 2.0], out_dir, 1)
        assert out["ladder_pass"] is True and out["l0_pass"] is True and out["l1_pass"] is True
        lp = d3.ladder_json_path(out_dir, gate_key)
        assert lp.exists() and json.loads(lp.read_text())["task_base"] == out["task_base"]

        cs = d3.get_cond_spec(ref, cond_key)
        cand_cfg, _, ch = d3.condition_cfg_meta_with_ladder(ref, cs, seed=21, out_dir=out_dir)
        assert d3.verify_task_ladder_match(out, cand_cfg) is True
        assert float(cand_cfg["task"]["cue_amplitude"]) == float(out["task_base"]["cue_amplitude"])
        assert set(ch.keys()).issubset(set(cs["allowed_axes"]))
        assert "cfg.task.reward_delay_ms" not in ch or cond_key == "delay_plus30ms"

    assert seen_ov_count["n"] > 0
