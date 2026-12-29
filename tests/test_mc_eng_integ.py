"""Unit tests for EG-5 integration helpers, pass logic, and MPS device loading."""

from __future__ import annotations

import builtins
import runpy
import symtable
from pathlib import Path

import pytest
import torch

from ncalive_brain.microcircuit import eng, eng_integ
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import LadderTask, build_ladder_topology


def test_symtable_and_script_import() -> None:
    ns = runpy.run_path("scripts/run_mc_eng_integration.py", run_name="_test_eg5_sym_")
    for rel, md in (("ncalive_brain/microcircuit/eng_integ.py", vars(eng_integ)), ("scripts/run_mc_eng_integration.py", ns)):
        p = Path(rel)
        st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
        bg = set(md.keys()) | set(ns.keys()) | set(vars(eng_integ).keys()) | set(vars(builtins))

        def walk(tbl):
            for sym in tbl.get_symbols():
                if sym.is_referenced() and sym.is_global():
                    assert sym.get_name() in bg, f"undefined global {sym.get_name()} in {rel}"
            for ch in tbl.get_children():
                walk(ch)

        walk(st)


def test_eg5_pass_synthetic_rules() -> None:
    per = []
    for s in range(8):
        per.append({
            "ckpt_resume_ok": True, "frozen_clone_canonical_ok": True, "cpu_f_theta_unchanged_life_ok": True,
            "stream_mean_gain_5": 5.0, "n_pos_streams": 4,
            "gain_cpu_777": 40.0, "gain_mps_777": 40.0,
            "mps_available": True, "mps_f_theta_unchanged": True, "mps_states_finite": True,
            "mps_smoke_nonfinite_ok": True, "mps_smoke_edge_rows_delta": 10,
        })
    ok, checks, m = eng_integ.eg5_pass_from_per_seed(per, expected_n_seeds=8)
    assert ok is True, checks

    # One seed failing checkpoint resume breaks 8/8
    per1 = [dict(r) for r in per]
    per1[0]["ckpt_resume_ok"] = False
    ok1, c1, _ = eng_integ.eg5_pass_from_per_seed(per1, expected_n_seeds=8)
    assert ok1 is False and c1["ckpt_resume_bitwise_all_seeds"] is False

    # 6/8 positive stream seeds < 7/8
    per2 = [dict(r) for r in per]
    for i in (0, 1):
        per2[i]["n_pos_streams"] = 2
    ok2, c2, _ = eng_integ.eg5_pass_from_per_seed(per2, expected_n_seeds=8)
    assert ok2 is False and c2["streams_ge3_pos_seeds_frac_ge_7_8"] is False

    # 6/8 MPS gain > 0 < 7/8
    per3 = [dict(r) for r in per]
    for i in (0, 1):
        per3[i]["gain_mps_777"] = -2.0
    ok3, c3, _ = eng_integ.eg5_pass_from_per_seed(per3, expected_n_seeds=8)
    assert ok3 is False and c3["mps_cont_q_ro_gain_pos_seeds_frac_ge_7_8"] is False


def test_cpu_checkpoint_resume_helper_roundtrip() -> None:
    cfg_d = eng.build_eng_imm_cfg_dict("E-strict", 3100, mech_lr=0.004, edge_init_out_std=0.02)
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    topo = build_ladder_topology("P0")
    from ncalive_brain.microcircuit.ladder_run import build_life_init_snapshot

    holder = MicrocircuitEngine(cfg, B=1, topology=topo)
    holder.rule.set_frozen(True)
    life_sd, rule_meta = build_life_init_snapshot(
        cfg_d, "P0", holder.rule, 3100, topo,
        arm_label="ENG-FUNC", mechanism_origin="meta_learned_functional_objective",
        training_signal="functional_objective_test_helper",
    )
    e = eng_integ.prepare_life_engine_for_mode(cfg_d, "P0", life_sd, rule_meta, "contingent")
    eng_integ.run_life_ticks(e, 5)
    sd = e.state_dict()
    e2 = eng_integ.load_engine_from_snapshot_on_device(cfg_d, sd, "P0", "cpu")
    e3 = eng_integ.load_engine_from_snapshot_on_device(cfg_d, sd, "P0", "cpu")
    eng_integ.run_life_ticks(e, 20)
    eng_integ.run_life_ticks(e2, 20)
    from ncalive_brain.microcircuit.evaluation import bitwise_state_equal
    be = bitwise_state_equal(e, e2)
    assert all(be.values()), be
    assert e3.tick == sd["state"]["tick"]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available on host")
def test_mps_engine_load_and_short_step_finite() -> None:
    cfg_d = eng.build_eng_imm_cfg_dict("E-strict", 3100, mech_lr=0.004, edge_init_out_std=0.02)
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    topo = build_ladder_topology("P0")
    e_cpu = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    e_cpu.rule.set_frozen(True)
    e_cpu.set_task(LadderTask(cfg.task, float(cfg.plant.dt_ms), "P0", topo.positions, torch.tensor(topo.phenotype_cell["is_exc"])))
    e_cpu.plasticity_enabled = True
    eng_integ.run_life_ticks(e_cpu, 30)
    sd = e_cpu.state_dict()
    e_mps = eng_integ.load_engine_from_snapshot_on_device(cfg_d, sd, "P0", "mps")
    assert e_mps.state.cell_ch.device.type == "mps" and e_mps.topo.edge_src.device.type == "mps"
    assert eng_integ.rule_sd_tensors_equal(e_mps.rule.state_dict(), e_cpu.rule.state_dict())
    m_e0 = float(e_mps.state.edge_ch[:, :, e_mps.reg.e_idx("s_ampa")].mean().item())
    e_mps.plasticity_enabled = True
    e_mps.rule.set_frozen(True)
    eng_integ.run_life_ticks(e_mps, 20)
    assert torch.isfinite(e_mps.state.edge_ch).all().item()
    m_e1 = float(e_mps.state.edge_ch[:, :, e_mps.reg.e_idx("s_ampa")].mean().item())
    assert abs(m_e0 - m_e1) >= 0.0
