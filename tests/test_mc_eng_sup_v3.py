"""Unit tests for EG-1 v3 decoupled-s_init supervised gate trainer and class-bias loss."""

from __future__ import annotations

import builtins
import runpy
import symtable
import sys
from pathlib import Path

import numpy as np
import torch

from ncalive_brain.microcircuit import eng, eng_gate
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import build_ladder_topology

if str(Path("scripts").resolve()) not in sys.path:
    sys.path.insert(0, str(Path("scripts").resolve()))


def test_symtable() -> None:
    ns = runpy.run_path("scripts/run_mc_eng_sup_v3.py", run_name="_test_sup_v3_sym_")
    assert ns["SUP_V3_JSON_REL"] == "docs/data/mc_eng_sup_v3_eval.json"
    for rel, md in (("ncalive_brain/microcircuit/eng_gate.py", vars(eng_gate)), ("scripts/run_mc_eng_sup_v3.py", ns)):
        p = Path(rel)
        st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
        bg = set(md.keys()) | set(ns.keys()) | set(vars(eng_gate).keys()) | set(vars(builtins))

        def walk(tbl):
            for sym in tbl.get_symbols():
                if sym.is_referenced() and sym.is_global():
                    assert sym.get_name() in bg, f"undefined global {sym.get_name()} in {rel}"
            for ch in tbl.get_children():
                walk(ch)

        walk(st)


def test_torch_and_numpy_v3_loss_match_and_bias_grad() -> None:
    ds = eng_gate.build_shared_event_dataset(3120, [312001, 312002], n_trials=8, mech_lr=0.004)
    cfg_e = MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("E-strict", 3120, edge_init_out_std=0.05))
    topo = build_ladder_topology("P0")
    ee = MicrocircuitEngine(cfg_e, B=2, topology=topo)
    ee.rule.set_frozen(False)
    ea = MicrocircuitEngine(MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("A", 3120)), B=2, topology=topo)
    ra = eng_gate.run_rule_on_shared_events(ea, ds, s_ampa_init=torch.ones(2))
    re = eng_gate.run_rule_on_shared_events(ee, ds, s_ampa_init=torch.ones(2), train_grad=True, compute_cf=True)
    lt, parts = eng_gate.supervised_event_loss_v3(re, ra["ds_vec"], w_leak=4.0, w_cf=4.0, w_bias=50.0)
    out_np = {
        "ds_pred": re["ds_vec"].detach().numpy(), "ds_teacher": ra["ds_vec"].numpy(),
        "ds_cf0": re["ds_cf_vec"].detach().numpy(), "m_val": re["m_vec"].numpy(),
    }
    dn = eng_gate._pack_numpy_loss_v3(out_np, 4.0, 4.0, 50.0)["loss"]
    assert abs(float(lt.item()) - dn) <= 1e-6 * max(abs(dn), 1.0), f"torch {lt.item()} vs numpy {dn}"
    lt.backward()
    gnorm = sum(float(p.grad.norm()) for p in ee.rule.parameters() if p.grad is not None)
    assert gnorm > 0.0 and np.isfinite(gnorm)
    assert "bias_pos" in parts and "bias_mzero" in parts


def test_train_eng_supervised_v3_smoke() -> None:
    eng.assert_scientific_budgets_untouched()
    hp = {
        "train_run_seed": 3120, "train_seeds": [3120, 3121], "val_seeds": [3130, 3131],
        "group_reps": 1, "slice_n_trials": 6, "cl_total_trials": 30, "cl_start_trials": [0, 10],
        "cl_hi_start_trial": 20, "n_open_packs": 2, "open_n_trials": 6,
        "val_open_n_trials": 6, "val_cl_total_trials": 24, "val_cl_start_trials": [2, 12], "val_slice_n_trials": 6,
        "w_leak": 4.0, "w_cf": 4.0, "w_bias": 50.0,
        "lr": 2e-3, "lr_min_frac": 1.0, "max_grad_norm": 10.0,
        "min_updates": 2, "max_updates": 4, "eval_every": 2, "plateau_rel_tol": 0.0, "patience_evals": 5,
        "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02, "num_threads_per_worker": 1,
    }
    label = "unit_smoke_sup_v3_cleanup"
    ck_path = Path("results/mc_engineering/sup_v3") / f"{label}.pt"
    try:
        out = eng_gate.train_eng_supervised_v3({"hp": hp, "label": label})
        assert out["n_updates_executed"] == 4 and ck_path.exists()
        assert out["best_sd"] is not None and out["train_pack0_arrays"]["ds_pred"].size > 0
        eng.assert_scientific_budgets_untouched()
    finally:
        ck_path.unlink(missing_ok=True)
