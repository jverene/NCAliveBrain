"""Unit tests for DAgger learner-state recording, warm-start trainer, and round script."""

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


def test_symtable_and_paths() -> None:
    ns = runpy.run_path("scripts/run_mc_eng_dagger.py", run_name="_test_dagger_sym_")
    assert ns["EG1_THRESHOLDS"]["R2_ds_on_m_nonzero_min"] == 0.80
    assert ns["EG2_V2_STABILITY_BOUNDS"]["s_ampa_end_max"] == 4.0
    for rel, mod_dict in (("ncalive_brain/microcircuit/eng_gate.py", vars(eng_gate)), ("scripts/run_mc_eng_dagger.py", ns)):
        p = Path(rel)
        st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
        base_globals = set(mod_dict.keys()) | set(ns.keys()) | set(vars(builtins))

        def walk(tbl):
            for sym in tbl.get_symbols():
                if sym.is_referenced() and sym.is_global():
                    assert sym.get_name() in base_globals, f"undefined global {sym.get_name()} in {rel}"
            for ch in tbl.get_children():
                walk(ch)

        walk(st)


def test_plant_rule_sd_learner_recording_and_2d_s_init() -> None:
    cfg_e_d = eng.build_eng_imm_cfg_dict("E-strict", 3120, edge_init_out_std=0.08)
    cfg_e = MicrocircuitConfig.from_dict(cfg_e_d)
    topo = build_ladder_topology("P0")
    holder = MicrocircuitEngine(cfg_e, B=2, topology=topo)
    plant_sd = holder.rule.state_dict()
    ds = eng_gate.build_shared_event_dataset(
        3120, [312001, 312002], n_trials=12, mech_lr=0.004,
        plasticity_on=True, record_s_ampa=True, rule_kind="E-strict", plant_rule_sd=plant_sd,
    )
    s_b = ds["s_ampa_before_step"]
    assert tuple(s_b.shape) == (int(ds["T"]), 2, int(ds["E"]))
    assert float((s_b[-1] - s_b[0]).abs().max().item()) > 1e-4, "learner plasticity should change s during recording"
    sl = eng_gate.slice_event_dataset(ds, 2 * int(ds["period_ticks"]), 5 * int(ds["period_ticks"]))
    assert sl["s_init_teacher"].shape == (2, int(ds["E"]))
    # Also verify run_rule_on_shared_events accepts 2D s_ampa_init [B, E]
    ee = MicrocircuitEngine(cfg_e, B=2, topology=topo)
    run = eng_gate.run_rule_on_shared_events(ee, sl, s_ampa_init=sl["s_init_teacher"])
    assert torch.allclose(run["s0"][:, 0], sl["s_init_teacher"][:, 0], atol=1e-6)


def test_train_eng_dagger_lineage_smoke() -> None:
    eng.assert_scientific_budgets_untouched()
    cfg_e_d = eng.build_eng_imm_cfg_dict("E-strict", 3120, edge_init_out_std=0.02)
    cfg_e_d["params"]["rule_init_seed"] = 3120 * 1000003 + 55001
    holder = MicrocircuitEngine(MicrocircuitConfig.from_dict(cfg_e_d), B=2, topology=build_ladder_topology("P0"))
    init_sd = holder.rule.state_dict()
    hp = {
        "train_run_seed": 3120, "train_seeds": [3120, 3121], "val_seeds": [3130, 3131],
        "group_reps": 1, "round_idx": 1,
        "learner_life_trials": 12, "learner_start_trials": [0, 5], "slice_n_trials": 3,
        "teacher_total_trials": 14, "teacher_start_trials": [4],
        "open_retention_n_trials": 5,
        "val_open_n_trials": 6, "val_slice_n_trials": 4,
        "val_closed_total_trials": 12, "val_closed_start_trials": [2],
        "s_init_lo": 0.7, "s_init_hi": 1.3,
        "w_leak": 4.0, "w_cf": 4.0, "lr": 1e-3, "lr_min_frac": 1.0, "max_grad_norm": 10.0,
        "min_updates": 2, "max_updates": 4, "eval_every": 2, "plateau_rel_tol": 0.0, "patience_evals": 5,
        "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02, "num_threads_per_worker": 1,
    }
    label = "unit_smoke_dagger_cleanup"
    ck_path = Path("results/mc_engineering/sup_dagger") / f"{label}.pt"
    try:
        out = eng_gate.train_eng_dagger_lineage({"hp": hp, "label": label, "init_rule_sd": init_sd})
        assert out["n_updates_executed"] == 4 and ck_path.exists()
        assert out["best_sd"] is not None and out["train_pack0_arrays"]["ds_pred"].size > 0
        eng.assert_scientific_budgets_untouched()
    finally:
        ck_path.unlink(missing_ok=True)
