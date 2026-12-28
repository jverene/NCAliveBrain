from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit import eng
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import build_ladder_topology
from ncalive_brain.microcircuit.ladder_run import make_ladder_engine
from ncalive_brain.microcircuit.plasticity import compute_touch_pairs


def test_eval_head_ds_ampa_matches_rule_and_is_m_env_sensitive():
    cd = eng.build_eng_imm_cfg_dict("E-strict", seed=3100, edge_init_out_std=0.1)
    cfg = MicrocircuitConfig.from_dict(cd)
    topo = build_ladder_topology("P0")
    eng_obj = MicrocircuitEngine(cfg, B=1, topology=topo)
    eng_obj.set_task(eng.make_eng_task(cfg, "P0", topo, 3100123))
    eng_obj.plasticity_enabled = True
    for _ in range(20):
        eng_obj.step_one()
    t = eng_obj.tick
    eng_obj.state.m_env = torch.tensor([1.5])
    all_e = torch.tensor([0], dtype=torch.long)
    mat = eng_obj.state.materialize_rows(all_e, t=t)[0].clone()
    b_idx = torch.tensor([0], dtype=torch.long)
    pre = torch.tensor([1.0])
    post = torch.tensor([1.0])
    d1 = eng.eval_head_ds_ampa(eng_obj.rule, eng_obj.state, b_idx, all_e, mat, pre, post, modulator_gain=1.0)
    ref1 = eng_obj.rule.compute_delta_pairs(eng_obj.state, b_idx, all_e, mat, pre, post, t, 1.0)[:, eng_obj.reg.e_idx("s_ampa")]
    assert torch.allclose(d1, ref1, atol=1e-7)

    # With non-zero random last layer, M_env input must affect ds output across diverse states
    g = torch.Generator().manual_seed(77)
    M = 16
    mat_r = mat.repeat(M, 1) + 0.1 * torch.randn((M, mat.shape[1]), generator=g)
    pre_r = torch.randint(0, 2, (M,), generator=g).float()
    post_r = torch.randint(0, 2, (M,), generator=g).float()
    e_r = torch.zeros(M, dtype=torch.long)
    b_r = torch.zeros(M, dtype=torch.long)
    d_m1 = eng.eval_head_ds_ampa(eng_obj.rule, eng_obj.state, b_r, e_r, mat_r, pre_r, post_r, modulator_gain=1.0)
    d_m0 = eng.eval_head_ds_ampa(eng_obj.rule, eng_obj.state, b_r, e_r, mat_r, pre_r, post_r, modulator_gain=0.0)
    ref_m0 = eng_obj.rule.compute_delta_pairs(eng_obj.state, b_r, e_r, mat_r, pre_r, post_r, t, 0.0)[:, eng_obj.reg.e_idx("s_ampa")]
    assert torch.allclose(d_m0, ref_m0, atol=1e-7)
    assert float((d_m1 - d_m0).abs().max().item()) > 1e-5, "M_env input column did not affect head ds"

    # collect_closed_loop_touch_ds internal consistency (eval vs committed step ds)
    data = eng.collect_closed_loop_touch_ds(eng_obj.rule.state_dict(), cd, eng.build_eng_imm_cfg_dict("A", seed=3100), "P0", [3110, 3111], s_init_values=None, n_windows=1)
    gm = eng.gate_metrics_from_arrays(data)
    assert gm["n_touch_rows"] >= 10 and gm["n_touch_m_nonzero"] > 5 and gm["n_touch_m_zero"] > 5
    assert gm["max_head_eval_vs_committed_ds_err"] < 1e-5


def test_budget_hash_guard_and_eng_ledger_isolation(tmp_path: Path, monkeypatch):
    # Real repo budgets untouched guard passes
    eng.assert_scientific_budgets_untouched()

    # Tamper detection on isolated tmp ROOT copy
    fz = json.loads((Path("docs/data/mc_eng_baseline_freeze.json")).read_text())
    fake_root = tmp_path / "fake_root"
    (fake_root / "docs/data").mkdir(parents=True)
    (fake_root / "docs/data/mc_eng_baseline_freeze.json").write_text(json.dumps(fz))
    micro_bytes = Path("docs/data/mc_e_diagnostic_budget.json").read_bytes()
    lad_bytes = Path("docs/data/mc_ladder_budget.json").read_bytes()
    (fake_root / "docs/data/mc_e_diagnostic_budget.json").write_bytes(micro_bytes)
    (fake_root / "docs/data/mc_ladder_budget.json").write_bytes(lad_bytes)
    monkeypatch.setattr(eng, "ROOT", fake_root)
    eng.assert_scientific_budgets_untouched()  # passes with exact copies

    (fake_root / "docs/data/mc_ladder_budget.json").write_bytes(lad_bytes + b"\n")
    with pytest.raises(RuntimeError, match="ladder budget"):
        eng.assert_scientific_budgets_untouched()

    # Ledger append in tmp path works and keeps is_scientific_result False (real ROOT restored by monkeypatch? use monkeypatch context restored below)
    monkeypatch.setattr(eng, "ROOT", Path.cwd())
    lp = tmp_path / "iters.json"
    i1 = eng.log_eng_iteration({"kind": "unit_test_eng_log", "seed": 3100}, path=lp)
    i2 = eng.log_eng_iteration({"kind": "unit_test_eng_log", "seed": 3101}, path=lp)
    assert (i1, i2) == (1, 2)
    d = json.loads(lp.read_text())
    assert d["is_scientific_result"] is False and len(d["iterations"]) == 2
    assert all(x["is_scientific_result"] is False and x["engineering_mode"] for x in d["iterations"])


def test_train_life_forward_semantics_equivalence_surrogate_vs_hard():
    cd = eng.build_eng_imm_cfg_dict("E-strict", seed=3105, edge_init_out_std=0.08)
    a_eng = make_ladder_engine(cd, "P0", B=1)
    b_eng = make_ladder_engine(cd, "P0", B=1)
    # give both same trained-ish weights and same initial state
    a_eng.rule.set_frozen(True)
    b_eng.rule.load_state_dict(a_eng.rule.state_dict())
    b_eng.rule.set_frozen(True)
    for e in (a_eng, b_eng):
        e.set_task(eng.make_eng_task(e.cfg, "P0", e.topo, 999123, contingency_seed=4242))
        e.plasticity_enabled = True
        e.rule.sync_tau_to_state(e.state)
        e.state.tick = 0
        e.state.edge_last_t.zero_()

    max_edge_diff = 0.0
    spikes_equal = True
    with torch.no_grad():
        for _ in range(300):
            sa = a_eng.step_one(surrogate=False)
            sb = b_eng.step_one(surrogate=True, surrogate_temp=2.0)
            if not torch.equal((sa > 0.5), (sb > 0.5)):
                spikes_equal = False
            d = float((a_eng.state.edge_ch - b_eng.state.edge_ch).abs().max().item())
            max_edge_diff = max(max_edge_diff, d)
    assert spikes_equal, "hard spikes differed between surrogate=True and surrogate=False forward rollouts"
    assert max_edge_diff < 1e-5, f"edge state diff {max_edge_diff} exceeded float32 tolerance"


def test_supervised_trainer_smoke_checkpoint_roundtrip():
    hp = {
        "train_seeds": [3120, 3121], "val_seeds": [3130, 3131], "B": 2, "K_trials_in_win": 2,
        "min_updates": 4, "max_updates": 6, "eval_every": 2, "lr": 2e-3, "max_grad_norm": 10.0,
        "surrogate_temp": 2.0, "w_ds": 1.0, "w_s": 0.25, "plateau_rel_tol": 0.02, "patience_evals": 3,
        "train_run_seed": 3120, "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02,
    }
    out = eng.train_eng_supervised_gate(hp, "unit_smoke_sup")
    ck_p = Path(out["ckpt_path"])
    try:
        assert ck_p.exists()
        ck = load_checkpoint_file(str(ck_p), map_location="cpu")
        assert ck["arm"] == "ENG-SUP" and ck["is_scientific_result"] is False
        assert ck["n_updates_executed"] == 6
        cfg_e = MicrocircuitConfig.from_dict(out["cfg_e_dict"])
        e = MicrocircuitEngine(cfg_e, B=1, topology=build_ladder_topology("P0"))
        e.rule.load_state_dict(ck["best_sd"])
        assert all(p.dtype == torch.float32 for p in e.rule.parameters())
    finally:
        if ck_p.exists():
            ck_p.unlink()


def test_eng_module_has_no_undefined_global_refs():
    import symtable
    p = Path("ncalive_brain/microcircuit/eng.py")
    st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
    import builtins
    mod_names = set(vars(eng).keys()) | set(dir(builtins))
    def walk(tbl, fp):
        for sym in tbl.get_symbols():
            if sym.is_referenced() and sym.is_global():
                assert sym.get_name() in mod_names, f"undefined global {sym.get_name()} in {fp}"
        for ch in tbl.get_children():
            walk(ch, fp + "/" + ch.get_name())
    walk(st, "eng")
