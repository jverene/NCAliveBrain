"""Unit tests for shared-local-event EG-1 supervised gate code (dev seeds only)."""

from __future__ import annotations

import builtins
import math
import runpy
import symtable
from pathlib import Path

import pytest
import torch

from ncalive_brain.microcircuit import eng, eng_gate
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import build_ladder_topology
from ncalive_brain.microcircuit.plasticity import apply_plasticity_at_tick
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.rng import RngBundle


def _assert_no_undefined_globals(rel_path: str) -> None:
    p = Path(rel_path)
    st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
    ns = runpy.run_path(str(p), run_name="_symtable_check_")
    mod_globals = set(ns.keys()) | set(vars(builtins))

    def walk(tbl):
        for sym in tbl.get_symbols():
            if sym.is_referenced() and sym.is_global():
                assert sym.get_name() in mod_globals, f"undefined global {sym.get_name()} in {rel_path}"
        for ch in tbl.get_children():
            walk(ch)

    walk(st)


def test_symtable_no_undefined_globals() -> None:
    _assert_no_undefined_globals("ncalive_brain/microcircuit/eng_gate.py")
    _assert_no_undefined_globals("scripts/run_mc_eng_events.py")


def test_shared_event_replay_exact_vs_full_tick_loop_and_A_gate() -> None:
    ds = eng_gate.build_shared_event_dataset(3120, [3120 * 13 + 1, 3121 * 13 + 1], n_trials=6, mech_lr=0.004)
    topo = build_ladder_topology("P0")
    cfg_a = MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("A", 3120))
    ea = MicrocircuitEngine(cfg_a, B=ds["B"], topology=topo)
    ea.rule.set_frozen(True)
    s_init = torch.tensor([0.85, 1.15], dtype=torch.float32)
    run_a = eng_gate.run_rule_on_shared_events(ea, ds, s_ampa_init=s_init, train_grad=False)

    # Reference: iterate EVERY tick 0..T-1 with no tick skipping, same apply_plasticity_at_tick
    st = MicrocircuitState(cfg_a, ea.rule.reg, topo, ds["B"], torch.device("cpu"), torch.float32, RngBundle(1234), init_tick=0)
    ea.state = st
    ea.rule.sync_tau_to_state(st)
    with torch.no_grad():
        new_ec = st.edge_ch.clone()
        s_idx = ea.reg.e_idx("s_ampa")
        sn_idx = ea.reg.e_idx("s_nmda")
        exc = (topo.edge_src_is_exc > 0.5).view(1, -1)
        vals = s_init.view(-1, 1).expand(ds["B"], topo.E)
        cur = torch.where(exc, vals, new_ec[:, :, s_idx])
        new_ec[:, :, s_idx] = cur
        new_ec[:, :, sn_idx] = cur * float(cfg_a.plant.nmda_ratio_init) * topo.edge_src_is_exc.view(1, -1)
        st.edge_ch = new_ec

        ref_s_at_active = []
        active_set = set(int(x) for x in ds["active_ticks"].tolist())
        for t in range(int(ds["T"])):
            st.spike_ring = ds["ring_snap"][t].clone()
            st.spike_now = ds["post_now"][t].clone()
            st.m_env = ds["m_env"][t].clone()
            st.m_env_prev = ds["m_env"][t - 1].clone() if t > 0 else torch.zeros(ds["B"])
            st._m_env_prev_last_tick = int(t) - 1
            st.tick = int(t)
            apply_plasticity_at_tick(
                st, ea.rule, tick=int(t), modulator_gain=1.0,
                touch_m_local=False, touch_m_env=True, plasticity_enabled=True,
                dense_reference=False, arrival_pairs=(ds["arr_b"][t], ds["arr_e"][t]),
                local_mod_channel="m_local",
            )
            if t in active_set:
                ref_s_at_active.append(st.edge_ch[:, :, s_idx].clone())

    ref_s = torch.stack(ref_s_at_active, dim=0)
    assert torch.allclose(run_a["s"], ref_s, atol=1e-7, rtol=0.0), f"max diff {float((run_a['s'] - ref_s).abs().max())}"
    assert torch.all(run_a["ds"][~run_a["touch_sub"]] == 0.0), "ds must be exactly 0 outside touch mask"

    t_l, b_i, _ = torch.nonzero(run_a["touch_sub"], as_tuple=True)
    ds_a_touched = run_a["ds"][run_a["touch_sub"]]
    m_touched = run_a["m"][t_l, b_i]
    mz = m_touched.abs() <= 1e-6
    mnz = ~mz
    assert int(mz.sum()) > 0 and int(mnz.sum()) > 0
    assert torch.all(ds_a_touched[mz] == 0.0), "A ds at M_env==0 must be exact zero"
    assert float(ds_a_touched[mnz].abs().max()) > 1e-4, "A ds at M_env!=0 should be nonzero"


def test_eval_rule_on_events_consistency_and_metrics() -> None:
    ds1 = eng_gate.build_shared_event_dataset(3110, [3110 * 31 + 5, 3111 * 31 + 5], n_trials=8, mech_lr=0.004)
    ds2 = eng_gate.build_shared_event_dataset(3110, [3110 * 17 + 9, 3111 * 17 + 9], n_trials=8, mech_lr=0.004)
    cfg_e_d = eng.build_eng_imm_cfg_dict("E-strict", 3120, edge_init_out_std=0.05)
    cfg_a_d = eng.build_eng_imm_cfg_dict("A", 3120)
    s_in = [torch.tensor([0.8, 1.2]), torch.tensor([0.8, 1.2])]
    out = eng_gate.eval_rule_on_events(None, cfg_e_d, cfg_a_d, [ds1, ds2], s_in)
    assert out["max_head_eval_vs_committed_ds_err"] < 1e-6
    gm = eng_gate.gate_event_metrics(out, train_data=out)
    assert math.isfinite(gm["R2_ds_on_m_nonzero"])
    assert gm["overfit_gap_train_minus_heldout_R2"] == pytest.approx(0.0, abs=1e-12)
    assert gm["train_R2_m_nonzero"] == pytest.approx(gm["R2_ds_on_m_nonzero"], abs=1e-12)
    assert "gate_modulation_index" in gm


def test_counterfactual_head_matches_zero_modulator_gain_and_loss_backward() -> None:
    ds = eng_gate.build_shared_event_dataset(3120, [3120, 3121], n_trials=8, mech_lr=0.004)
    cfg_e = MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("E-strict", 3120, edge_init_out_std=0.05))
    topo = build_ladder_topology("P0")
    ee = MicrocircuitEngine(cfg_e, B=2, topology=topo)
    run_e = eng_gate.run_rule_on_shared_events(ee, ds, s_ampa_init=torch.tensor([0.9, 1.1]), train_grad=True, compute_cf=True)
    assert run_e["max_batched_vs_step_err"] < 1e-6
    # Verify ds_cf_vec equals exact head output with modulator_gain=0.0 on same runtime state inputs
    cfg_a = MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("A", 3120))
    ea = MicrocircuitEngine(cfg_a, B=2, topology=topo)
    run_a = eng_gate.run_rule_on_shared_events(ea, ds, s_ampa_init=torch.tensor([0.9, 1.1]))
    loss, parts = eng_gate.supervised_event_loss(run_e, run_a["ds_vec"], w_leak=1.0, w_cf=1.0)
    loss.backward()
    last_w = [p for n, p in ee.rule.model.named_parameters() if "weight" in n][-1]
    assert last_w.grad is not None and float(last_w.grad.abs().sum()) > 0.0
    assert parts["nmse_cf_mnz"] > 0.0


def test_train_eng_event_gate_smoke() -> None:
    eng.assert_scientific_budgets_untouched()
    hp = {
        "train_run_seed": 3120,
        "train_seeds": [3120, 3121],
        "val_seeds": [3130, 3131],
        "n_train_packs": 1,
        "group_reps": 2,
        "n_trials_per_batch": 8,
        "min_updates": 2,
        "max_updates": 4,
        "eval_every": 2,
        "lr": 2e-3,
        "max_grad_norm": 10.0,
        "plateau_rel_tol": 0.0,
        "patience_evals": 5,
        "w_leak": 1.0,
        "s_init_lo": 0.7,
        "s_init_hi": 1.3,
        "teacher_mech_lr": 0.004,
        "edge_init_out_std": 0.02,
        "num_threads_per_worker": 1,
    }
    label = "unit_smoke_gate_do_not_keep"
    ck_path = Path("results/mc_engineering/sup_events") / f"{label}.pt"
    try:
        out = eng_gate.train_eng_event_gate({"hp": hp, "label": label})
        assert out["n_updates_executed"] == 4
        assert ck_path.exists()
        assert out["best_sd"] is not None
        topo = build_ladder_topology("P0")
        cfg_e = MicrocircuitConfig.from_dict(out["cfg_e_dict"])
        eng_e = MicrocircuitEngine(cfg_e, B=2, topology=topo)
        eng_e.rule.load_state_dict(out["best_sd"])
        assert len(out["best_sd"]["model"]) > 0
        eng.assert_scientific_budgets_untouched()
    finally:
        ck_path.unlink(missing_ok=True)
