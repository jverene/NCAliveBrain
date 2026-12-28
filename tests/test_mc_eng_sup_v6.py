"""Unit tests for EG-1 v6 s-RMSE-selected supervised trainer and script."""

from __future__ import annotations

import builtins
import runpy
import symtable
import sys
from pathlib import Path

from ncalive_brain.microcircuit import eng, eng_gate

if str(Path("scripts").resolve()) not in sys.path:
    sys.path.insert(0, str(Path("scripts").resolve()))


def test_symtable_and_thresholds_unchanged() -> None:
    ns = runpy.run_path("scripts/run_mc_eng_sup_v6.py", run_name="_test_sup_v6_sym_")
    assert ns["SUP_V6_JSON_REL"] == "docs/data/mc_eng_sup_v6_eval.json"
    assert ns["SUP_V6_CL_JSON_REL"] == "docs/data/mc_eng_closed_loop_v6_eval.json"
    assert ns["EG1_THRESHOLDS"]["R2_ds_on_m_nonzero_min"] == 0.80
    assert ns["EG2_V2_STABILITY_BOUNDS"]["e_rate_last_over_first_max"] == 2.5
    for rel, md in (("scripts/run_mc_eng_sup_v6.py", ns),):
        p = Path(rel)
        st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
        bg = set(md.keys()) | set(vars(eng_gate).keys()) | set(vars(builtins))

        def walk(tbl):
            for sym in tbl.get_symbols():
                if sym.is_referenced() and sym.is_global():
                    assert sym.get_name() in bg, f"undefined global {sym.get_name()} in {rel}"
            for ch in tbl.get_children():
                walk(ch)

        walk(st)


def test_train_eng_supervised_v6_smoke() -> None:
    eng.assert_scientific_budgets_untouched()
    hp = {
        "train_run_seed": 3120, "train_seeds": [3120, 3121], "val_seeds": [3130, 3131],
        "group_reps": 1, "slice_n_trials": 6, "cl_total_trials": 30, "cl_start_trials": [0, 10],
        "s_jitter_abs": 0.5, "n_open_packs": 2, "open_n_trials": 6, "open_s_lo": 0.7, "open_s_hi": 1.3,
        "val_open_n_trials": 6, "val_cl_total_trials": 24, "val_cl_start_trials": [2, 12], "val_slice_n_trials": 6,
        "w_leak": 4.0, "w_cf": 4.0, "w_s": 1.5, "w_nmda": 1.0,
        "lr": 2e-3, "lr_min_frac": 1.0, "max_grad_norm": 10.0,
        "min_updates": 2, "max_updates": 4, "eval_every": 2, "plateau_rel_tol": 0.0, "patience_evals": 5,
        "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02, "num_threads_per_worker": 1,
    }
    label = "unit_smoke_sup_v6_cleanup"
    ck_path = Path("results/mc_engineering/sup_v6") / f"{label}.pt"
    try:
        out = eng_gate.train_eng_supervised_v6({"hp": hp, "label": label})
        assert out["n_updates_executed"] == 4 and ck_path.exists()
        assert out["selection_metric"] == "val_mean_s_rmse_vs_A"
        assert out["best_sd"] is not None and out["train_pack0_arrays"]["ds_pred"].size > 0
        eng.assert_scientific_budgets_untouched()
    finally:
        ck_path.unlink(missing_ok=True)
