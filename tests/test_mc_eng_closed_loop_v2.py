"""Unit tests for closed-loop supervised slices and EG-2 v2 A-consistent stability bounds."""

from __future__ import annotations

import builtins
import json
import runpy
import symtable
import sys
from pathlib import Path

import torch

from ncalive_brain.microcircuit import eng, eng_gate
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import build_ladder_topology
from ncalive_brain.microcircuit.plasticity import apply_plasticity_at_tick
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.rng import RngBundle

if str(Path("scripts").resolve()) not in sys.path:
    sys.path.insert(0, str(Path("scripts").resolve()))
from run_mc_eng_gate import _long_per_seed_stable


def _load_script_ns():
    if str(Path("scripts").resolve()) not in sys.path:
        sys.path.insert(0, str(Path("scripts").resolve()))
    return runpy.run_path("scripts/run_mc_eng_sup_cl.py", run_name="_test_eng_sup_cl_")


def test_symtable_and_globals() -> None:
    ns = _load_script_ns()
    for rel, extra in (("ncalive_brain/microcircuit/eng_gate.py", ns), ("scripts/run_mc_eng_sup_cl.py", ns)):
        p = Path(rel)
        st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
        base_globals = set(extra.keys()) | set(vars(builtins)) | set(vars(eng_gate).keys())
        if rel.startswith("scripts/"):
            base_globals |= set(ns.keys())

        def walk(tbl):
            for sym in tbl.get_symbols():
                if sym.is_referenced() and sym.is_global():
                    assert sym.get_name() in base_globals, f"undefined global {sym.get_name()} in {rel}"
            for ch in tbl.get_children():
                walk(ch)

        walk(st)


def test_amended_bounds_contain_A_but_keep_tracking_strict() -> None:
    ns = _load_script_ns()
    stable_v2 = ns["long_per_seed_stable_v2"]
    agg_fn = ns["aggregate_eg2_v2_for_model"]

    v1 = json.loads(Path("docs/data/mc_eng_closed_loop_v1_eval.json").read_text(encoding="utf-8"))
    seeds = list(v1["ho_seeds"])
    a_recs = v1["eg2_models"]["eng_evg_v1_r3122"]["per_seed_records_a"]
    assert all(not _long_per_seed_stable(r) for r in a_recs), "v1 bounds excluded A on all 4 seeds (documented inconsistency)"
    assert all(stable_v2(r) for r in a_recs), "amended v2 bounds must contain paired A on all 4 seeds"

    # Synthetic E tracking A closely passes; E with s_end ~2.1 (like v1) still fails tracking checks.
    by_key: dict = {}
    for s, ar in zip(seeds, a_recs):
        e_rec = dict(ar)
        e_rec["kind"] = "ENG-SUP"
        e_rec["s_ampa_bins"] = [float(x) * 0.999 for x in ar["s_ampa_bins"]]
        e_rec["probe_777_q_ro_diff_hz"] = float(ar["probe_777_q_ro_diff_hz"]) * 0.98
        by_key[("mA", "A", s)] = ar
        by_key[("mA", "ENG-SUP", s)] = e_rec
        nl = dict(ar)
        nl["kind"] = "no_learning"
        nl["probe_777_q_ro_diff_hz"] = 40.0
        by_key[("mA", "no_learning", s)] = nl
    good_agg = agg_fn("mA", seeds, by_key)
    assert good_agg["eg2_pass"] is True, good_agg["eg2_checks"]

    for s in seeds:
        weak_e = dict(by_key[("mA", "ENG-SUP", s)])
        weak_e["s_ampa_end_mean"] = 2.1
        weak_e["s_ampa_bins"] = [2.1] * 40
        weak_e["probe_777_q_ro_diff_hz"] = 130.0
        by_key[("mW", "ENG-SUP", s)] = weak_e
        by_key[("mW", "A", s)] = by_key[("mA", "A", s)]
        by_key[("mW", "no_learning", s)] = by_key[("mA", "no_learning", s)]
    weak_agg = agg_fn("mW", seeds, by_key)
    assert weak_agg["eg2_pass"] is False
    assert weak_agg["eg2_checks"]["end_s_diff_le_0p25"] is False
    assert weak_agg["eg2_checks"]["gain_ratio_vs_A_ge_0p5"] is False


def test_closed_loop_recording_and_slice_exact_replay() -> None:
    ds_full = eng_gate.build_shared_event_dataset(
        3120, [3120 * 11 + 1, 3121 * 11 + 2], n_trials=10, mech_lr=0.004,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    assert "s_ampa_before_step" in ds_full
    pt = int(ds_full["period_ticks"])
    sl = eng_gate.slice_event_dataset(ds_full, 2 * pt, 5 * pt)
    assert sl["T"] == 5 * pt
    assert sl["s_init_teacher"].shape == (2, sl["E"])
    assert torch.equal(sl["s_init_teacher"][:, 0], ds_full["s_ampa_before_step"][2 * pt, :, 0])

    # Replay E (LearnedRule) on slice vs full non-skipped tick loop on slice interval with global m_env_prev
    cfg_e = MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("E-strict", 3120, edge_init_out_std=0.03))
    topo = build_ladder_topology("P0")
    ee = MicrocircuitEngine(cfg_e, B=2, topology=topo)
    run_e = eng_gate.run_rule_on_shared_events(ee, sl, s_ampa_init=sl["s_init_teacher"], train_grad=False, compute_cf=False)

    st = MicrocircuitState(cfg_e, ee.rule.reg, topo, 2, torch.device("cpu"), torch.float32, RngBundle(1234), init_tick=0)
    ee.state = st
    ee.rule.sync_tau_to_state(st)
    s_idx = ee.reg.e_idx("s_ampa")
    sn_idx = ee.reg.e_idx("s_nmda")
    with torch.no_grad():
        new_ec = st.edge_ch.clone()
        s_init_2d = sl["s_init_teacher"]
        new_ec[:, :, s_idx] = s_init_2d
        new_ec[:, :, sn_idx] = s_init_2d * float(cfg_e.plant.nmda_ratio_init) * topo.edge_src_is_exc.view(1, -1)
        st.edge_ch = new_ec

        s_ref_active = []
        active_local_set = set(int(x) for x in sl["active_ticks"].tolist())
        t_start = 2 * pt
        for tl in range(int(sl["T"])):
            tg = t_start + tl
            st.spike_ring = ds_full["ring_snap"][tg].clone()
            st.spike_now = ds_full["post_now"][tg].clone()
            st.m_env = ds_full["m_env"][tg].clone()
            st.m_env_prev = ds_full["m_env"][tg - 1].clone() if tg > 0 else torch.zeros(2)
            st._m_env_prev_last_tick = int(tg) - 1
            st.tick = int(tl)
            apply_plasticity_at_tick(
                st, ee.rule, tick=int(tl), modulator_gain=1.0,
                touch_m_local=False, touch_m_env=True, plasticity_enabled=True,
                dense_reference=False, arrival_pairs=(ds_full["arr_b"][tg], ds_full["arr_e"][tg]),
                local_mod_channel="m_local",
            )
            if tl in active_local_set:
                s_ref_active.append(st.edge_ch[:, :, s_idx].clone())
    assert torch.allclose(run_e["s"], torch.stack(s_ref_active, dim=0), atol=1e-7, rtol=0.0)


def test_train_eng_closed_loop_gate_smoke(tmp_path) -> None:
    eng.assert_scientific_budgets_untouched()
    hp = {
        "train_run_seed": 3120,
        "train_seeds": [3120, 3121, 3122, 3123],
        "val_seeds": [3130, 3131],
        "group_reps": 1,
        "closed_loop_total_trials": 20,
        "closed_loop_start_trials": [0, 6],
        "slice_n_trials": 4,
        "val_closed_total_trials": 14,
        "val_closed_start_trials": [4, 8],
        "open_retention_n_trials": 6,
        "s_init_lo": 0.7, "s_init_hi": 1.3,
        "w_leak": 4.0, "w_cf": 4.0,
        "lr": 3e-3, "lr_min_frac": 1.0, "max_grad_norm": 10.0,
        "min_updates": 2, "max_updates": 4, "eval_every": 2,
        "plateau_rel_tol": 0.0, "patience_evals": 5,
        "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02, "num_threads_per_worker": 1,
    }
    label = "unit_smoke_cl_gate_cleanup"
    ck_path = Path("results/mc_engineering/sup_cl") / f"{label}.pt"
    try:
        out = eng_gate.train_eng_closed_loop_gate({"hp": hp, "label": label})
        assert out["n_updates_executed"] == 4 and ck_path.exists()
        assert out["best_sd"] is not None and out["train_pack0_arrays"]["ds_pred"].size > 0
        eng.assert_scientific_budgets_untouched()
    finally:
        ck_path.unlink(missing_ok=True)
