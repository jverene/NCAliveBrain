"""Fast unit tests for EG-2 aggregation logic and script symbol resolution."""

from __future__ import annotations

import builtins
import runpy
import symtable
from pathlib import Path

import numpy as np


def test_run_mc_eng_closed_loop_symtable() -> None:
    p = Path("scripts/run_mc_eng_closed_loop.py")
    st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
    ns = runpy.run_path(str(p), run_name="_symtable_check_")
    mod_globals = set(ns.keys()) | set(vars(builtins))

    def walk(tbl):
        for sym in tbl.get_symbols():
            if sym.is_referenced() and sym.is_global():
                assert sym.get_name() in mod_globals, f"undefined global {sym.get_name()}"
        for ch in tbl.get_children():
            walk(ch)

    walk(st)
    assert "ENG_GATE_EVENTS_JSON_REL" in ns
    assert ns["ENG_GATE_EVENTS_JSON_REL"] == "docs/data/mc_eng_gate_events_eval.json"


def test_eg1_checkpoints_loadable_for_eg2() -> None:
    import json

    from ncalive_brain.checkpoint import load_checkpoint_file

    doc = json.loads(Path("docs/data/mc_eng_gate_events_eval.json").read_text(encoding="utf-8"))
    assert len(doc["models"]) == 3 and doc["EG1_group_pass"] is True
    for m in doc["models"]:
        ck = load_checkpoint_file(m["ckpt_path"], map_location="cpu")
        assert isinstance(ck["best_sd"], dict) and "model" in ck["best_sd"]
        assert isinstance(ck["training_signal"], str) and len(ck["training_signal"]) > 10


def _mk_rec(seed: int, kind: str, s_end: float, gain_diff: float, collapse: bool = False) -> dict:
    ramp = np.linspace(1.0, s_end, 40).tolist()
    return {
        "kind": kind, "seed": seed, "s_ampa_bins": ramp,
        "s_ampa_end_mean": s_end, "s_ampa_min_mean": 0.5 if not collapse else 0.05,
        "mean_e_rate_hz": 5.0 if not collapse else 0.0,
        "e_rate_last_over_first": 1.0, "q_rate_last_quarter_hz": 5.0 if not collapse else 0.0,
        "f_theta_unchanged": True, "life_nonfinite_ok": True,
        "probe_777_q_ro_diff_hz": gain_diff,
    }


def test_aggregate_eg2_for_model_pass_and_fail() -> None:
    ns = runpy.run_path("scripts/run_mc_eng_closed_loop.py", run_name="_test_eg2_")
    fn = ns["aggregate_eg2_for_model"]
    seeds = [3110, 3111, 3112, 3113]
    good: dict = {}
    for s in seeds:
        good[("m1", "ENG-SUP", s)] = _mk_rec(s, "ENG-SUP", 1.5, 8.0)
        good[("m1", "A", s)] = _mk_rec(s, "A", 1.55, 9.0)
        good[("m1", "no_learning", s)] = _mk_rec(s, "no_learning", 1.0, 0.0)
    agg = fn("m1", seeds, good)
    assert agg["eg2_pass"] is True
    assert agg["eg2_checks"]["all_4_rate_and_weight_stable"] is True

    bad: dict = {}
    for s in seeds:
        bad[("m2", "ENG-SUP", s)] = _mk_rec(s, "ENG-SUP", 0.05, -3.0, collapse=True)
        bad[("m2", "A", s)] = _mk_rec(s, "A", 1.55, 9.0)
        bad[("m2", "no_learning", s)] = _mk_rec(s, "no_learning", 1.0, 0.0)
    agg_b = fn("m2", seeds, bad)
    assert agg_b["eg2_pass"] is False
    assert agg_b["eg2_checks"]["all_4_rate_and_weight_stable"] is False
