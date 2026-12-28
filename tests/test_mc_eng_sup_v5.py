"""Unit tests for EG-1 v5 dual-strength (AMPA+NMDA) supervised gate trainer."""

from __future__ import annotations

import builtins
import runpy
import symtable
import sys
from pathlib import Path

import torch

from ncalive_brain.microcircuit import eng, eng_gate
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import build_ladder_topology

if str(Path("scripts").resolve()) not in sys.path:
    sys.path.insert(0, str(Path("scripts").resolve()))


def test_symtable() -> None:
    ns = runpy.run_path("scripts/run_mc_eng_sup_v5.py", run_name="_test_sup_v5_sym_")
    assert ns["SUP_V5_JSON_REL"] == "docs/data/mc_eng_sup_v5_eval.json"
    assert ns["SUP_V5_CL_JSON_REL"] == "docs/data/mc_eng_closed_loop_v5_eval.json"
    for rel, md in (("ncalive_brain/microcircuit/eng_gate.py", vars(eng_gate)), ("scripts/run_mc_eng_sup_v5.py", ns)):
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


def test_nmda_ds_and_cf_exact_and_loss_grad() -> None:
    ds = eng_gate.build_shared_event_dataset(3120, [312001, 312002], n_trials=8, mech_lr=0.004)
    cfg_e = MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("E-strict", 3120, edge_init_out_std=0.05))
    topo = build_ladder_topology("P0")
    ee = MicrocircuitEngine(cfg_e, B=2, topology=topo)
    assert float(ee.state.fixed_decay_rate[ee.reg.e_idx("s_nmda")].item()) == 0.0
    ea = MicrocircuitEngine(MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("A", 3120)), B=2, topology=topo)
    s_init = torch.tensor([0.8, 1.3])
    ra = eng_gate.run_rule_on_shared_events(ea, ds, s_ampa_init=s_init)
    re = eng_gate.run_rule_on_shared_events(ee, ds, s_ampa_init=s_init, train_grad=True, compute_cf=True)
    assert re["max_batched_vs_step_err"] < 1e-6
    # A's NMDA increment must equal A's AMPA increment * nmda_ratio_init on m_nz touches (away from s_min clamp)
    sn_ratio = float(ea.cfg.plant.nmda_ratio_init)
    m_nz = ra["m_vec"].abs() > 1e-6
    assert torch.allclose(ra["ds_sn_vec"][m_nz], ra["ds_vec"][m_nz] * sn_ratio, atol=1e-6)

    lt, parts = eng_gate._loss_v5_from_tensors(re, ra, 4.0, 4.0, 0.5, 1.0)
    lt.backward()
    assert float(lt) > 0.0 and "nmse_fit_sn" in parts
    linears = [m for m in ee.rule.model.modules() if isinstance(m, torch.nn.Linear)]
    last_w = linears[-1].weight
    sn_i = list(ee.rule.out_names).index("s_nmda")
    assert last_w.grad is not None and float(last_w.grad[sn_i].abs().sum()) > 0.0

    with torch.no_grad():
        re_eval = eng_gate.run_rule_on_shared_events(ee, ds, s_ampa_init=s_init, train_grad=False, compute_cf=True)
        ln, _ = eng_gate._loss_v5_from_tensors(re_eval, ra, 4.0, 4.0, 0.5, 1.0)
        assert abs(float(ln) - float(lt)) < 1e-5


def test_train_eng_supervised_v5_smoke() -> None:
    eng.assert_scientific_budgets_untouched()
    hp = {
        "train_run_seed": 3120, "train_seeds": [3120, 3121], "val_seeds": [3130, 3131],
        "group_reps": 1, "slice_n_trials": 6, "cl_total_trials": 30, "cl_start_trials": [0, 10],
        "s_jitter_abs": 0.5, "n_open_packs": 2, "open_n_trials": 6, "open_s_lo": 0.7, "open_s_hi": 1.3,
        "val_open_n_trials": 6, "val_cl_total_trials": 24, "val_cl_start_trials": [2, 12], "val_slice_n_trials": 6,
        "w_leak": 4.0, "w_cf": 4.0, "w_s": 0.5, "w_nmda": 1.0,
        "lr": 2e-3, "lr_min_frac": 1.0, "max_grad_norm": 10.0,
        "min_updates": 2, "max_updates": 4, "eval_every": 2, "plateau_rel_tol": 0.0, "patience_evals": 5,
        "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02, "num_threads_per_worker": 1,
    }
    label = "unit_smoke_sup_v5_cleanup"
    ck_path = Path("results/mc_engineering/sup_v5") / f"{label}.pt"
    try:
        out = eng_gate.train_eng_supervised_v5({"hp": hp, "label": label})
        assert out["n_updates_executed"] == 4 and ck_path.exists()
        assert out["best_sd"] is not None and out["train_pack0_arrays"]["ds_pred"].size > 0
        eng.assert_scientific_budgets_untouched()
    finally:
        ck_path.unlink(missing_ok=True)
