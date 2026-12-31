"""Tests for A3D Step 3 bounded structural rewiring (Amendment A2.7 lock)."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.a3d_common import default_projection_weights_6x6
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config, scale_a3d_scaffold_size
from ncalive_brain.microcircuit.a3d_hashes import assert_no_dense_node_pair_tensors, verify_repo_freezes
from ncalive_brain.microcircuit.a3d_logging import RotatingJsonlLogger
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_runtime import A3DRuntime
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_step3_analysis import (
    STEP2_FROZEN_CONFIG_SHA256,
    STEP2_SCAFFOLD_TOPOLOGY_SHA256,
    STEP3_CONFIG_SHA256,
    STEP3_EXT_TICKS,
    STEP3_EXT_WINDOW_TICKS,
    STEP3_LIFE_SEEDS,
    STEP3_MAIN_TICKS,
    STEP3_MAIN_WINDOW_TICKS,
    assemble_step3_summary,
    eval_step3_engineering_gate,
    eval_step3_long_stability,
    exact_signflip_perm_p,
    expected_rewire_ticks,
    mean_sd_summary,
    row_mechanical_checks,
)
from ncalive_brain.microcircuit.a3d_step3_workers import (
    compute_expected_menv_and_trial_sha,
    run_rewire_resume_audit,
)
from ncalive_brain.microcircuit.a3d_structural import (
    BIRTH_CAUSES,
    BUDGET_PRUNE_CAUSES,
    INVARIANT_PRUNE_CAUSES,
    NATURAL_PRUNE_CAUSES,
    PRUNE_CAUSES,
    DEFAULT_STRUCTURAL_CAPS,
    A3DStructuralOperator,
    compute_birth_scores,
    compute_hard_budget_prunes,
    compute_prune_phase1,
    compute_survival_scores,
)
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def small_scaffold():
    cfg3 = A3DConfig.from_yaml(str(ROOT / "configs/microcircuit/a3d_structural_4k.yaml"))
    cs = scale_a3d_scaffold_size(cfg3, 400)
    topo, meta = build_scaffold_3d(cs, build_mc_config(cs, int(cs.scaffold.scaffold_seed)))
    return cfg3, cs, topo, meta


def _fast_cfg(cs: A3DConfig, **overrides) -> A3DConfig:
    base_upd = {
        "interval_ticks": 100,
        "start_tick": 100,
        "grace_ticks": 100,
        "max_birth_per_event": 40,
        "max_prune_natural_per_event": 40,
        "max_candidates_per_update": 2000,
        "candidate_pool_size": 32,
        "inactivity_source_silence_ticks": 5000,
    }
    base_upd.update(overrides)
    c = cs.with_structural_updates(base_upd)
    c.validate()
    return c


def _init_sd_for(cfg: A3DConfig, topo, seed: int = 1_000_301) -> dict:
    org = A3DOrganism(cfg, seed=int(seed), topology=topo, condition="weight_only", enable_logging=False)
    sd = org.state_dict()
    org.close_logs()
    return sd


def _baseline_tensors_from_sd(sd: dict) -> dict:
    o = A3DOrganism.from_state_dict(sd, enable_logging=False)
    reg = o.engine.reg
    out = {
        "s_ampa": o.engine.state.edge_ch[0, :, reg.e_idx("s_ampa")].detach().cpu().clone(),
        "s_nmda": o.engine.state.edge_ch[0, :, reg.e_idx("s_nmda")].detach().cpu().clone(),
        "s_gaba": o.engine.state.edge_ch[0, :, reg.e_idx("s_gaba")].detach().cpu().clone(),
        "edge_src": o.engine.topo.edge_src.detach().cpu().clone(),
        "edge_dst": o.engine.topo.edge_dst.detach().cpu().clone(),
        "edge_delay": o.engine.topo.edge_delay.detach().cpu().clone(),
        "rev": int(o.engine.synapses_revision),
        "rng_struct_np_state": repr(o.rng_struct.np.bit_generator.state),
        "rng_struct_torch_state": o.rng_struct.torch.get_state().clone(),
    }
    o.close_logs()
    return out


def _caps_dict(**kw) -> dict:
    d = dict(DEFAULT_STRUCTURAL_CAPS)
    d.update(kw)
    return d


def tot_inv_count(org: A3DOrganism) -> int:
    return int(org.curriculum_extra_state["a3d_structural_totals"]["n_structural_ticks_invoked"])


def _read_jsonl_records(lg: RotatingJsonlLogger) -> list[dict]:
    lg.flush()
    out = []
    for p in sorted(lg.retained_paths(), key=lambda x: x.name):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


# ------------------------------------------------------------------ config / caps / freeze / imports


def test_step3_config_caps_and_freezes():
    yml3 = A3DConfig.from_yaml(str(ROOT / "configs/microcircuit/a3d_structural_4k.yaml"))
    assert yml3.config_sha256() == STEP3_CONFIG_SHA256 == "57461a97bf5125af639bb275f7566dca59494a196aa3952876963139fe64819b"
    yml2 = A3DConfig.from_yaml(str(ROOT / "configs/microcircuit/a3d_fixed_4k.yaml"))
    assert yml2.config_sha256() == STEP2_FROZEN_CONFIG_SHA256

    d3, d2 = yml3.to_dict(), yml2.to_dict()
    for k in ("scaffold", "task", "runtime", "mc_overrides"):
        assert d3[k] == d2[k], f"Step 3 YAML changed non-structural section {k}"
    assert d3["structural"]["local_birth_radius_um"] == 450.0
    assert d3["structural"]["sigma_birth_um"] == 150.0
    assert d3["structural"]["wiring_length_penalty_weight"] == 0.05
    assert d3["structural"]["inactivity_source_silence_ticks"] == 20000
    assert d3["task"]["period_ms"] == 120.0 and d3["task"]["cue_amplitude"] == 6.0 and d3["task"]["mech_lr"] == 0.03

    assert DEFAULT_STRUCTURAL_CAPS == {
        "max_synapses_cap": 159921,
        "max_in_degree_cap": 72,
        "max_out_degree_cap": 72,
        "max_wiring_length_um_cap": 49119621.068172075,
    }
    op = A3DStructuralOperator(yml3.structural)
    assert op.caps["max_synapses_cap"] == 159921
    with pytest.raises(ValueError):
        A3DStructuralOperator(yml3.structural, caps={"bogus_cap": 1})
    with pytest.raises(ValueError):
        A3DStructuralOperator(yml3.structural, caps={"max_synapses_cap": 0})

    fz = verify_repo_freezes()
    assert fz["all_pins_ok"], fz

    assert len(STEP3_LIFE_SEEDS) == 6 and len(set(STEP3_LIFE_SEEDS)) == 6
    assert set(STEP3_LIFE_SEEDS).isdisjoint({1_000_101, 1_000_102, 1_000_103, *range(1_000_201, 1_000_207)})
    assert set(STEP3_LIFE_SEEDS) == set(A3D_LIFE_SEEDS)
    all_pc = list(INVARIANT_PRUNE_CAUSES) + list(NATURAL_PRUNE_CAUSES) + list(BUDGET_PRUNE_CAUSES)
    assert sorted(all_pc) == sorted(PRUNE_CAUSES) and len(set(all_pc)) == 8
    assert len(BIRTH_CAUSES) == 2 and len(set(BIRTH_CAUSES)) == 2


def test_no_E_fastapi_server_imports_in_subprocess():
    code = """
import sys
from ncalive_brain.microcircuit.a3d_config import A3DConfig
from ncalive_brain.microcircuit.a3d_structural import A3DStructuralOperator
import ncalive_brain.microcircuit.a3d_step3_analysis as ana
import ncalive_brain.microcircuit.a3d_step3_workers as wk
forbidden = [
    'ncalive_brain.microcircuit.meta', 'ncalive_brain.microcircuit.ladder',
    'ncalive_brain.microcircuit.ladder_run', 'ncalive_brain.microcircuit.eng_func',
    'ncalive_brain.microcircuit.eng', 'fastapi', 'ncalive_brain.server',
]
present = [m for m in forbidden if m in sys.modules]
assert not present, present
cfg = A3DConfig.from_yaml('configs/microcircuit/a3d_structural_4k.yaml')
op = A3DStructuralOperator(cfg.structural)
assert op.caps['max_synapses_cap'] == 159921
print('CLEAN_STEP3_IMPORTS')
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-1500:]
    assert "CLEAN_STEP3_IMPORTS" in out.stdout


# ------------------------------------------------------------------ pure formulas and prune/budget logic


def test_pure_scores_and_phase1_priority_grace_and_budget():
    surv = compute_survival_scores(np.array([0.5, 0.5]), np.array([100, 50]), 100, 0.5, 0.2)
    assert surv[0] > surv[1]
    bs = compute_birth_scores(np.array([20.0, 5.0]), np.array([0]), 1, np.array([100.0]), 0.5, 0.05)
    assert np.isfinite(bs[0])

    n = 12
    region_idx = np.arange(n) % 6
    proj_w = np.asarray(default_projection_weights_6x6(), dtype=np.float64)
    alive = np.ones(n, dtype=bool)
    alive[11] = False

    # (src, dst, s_eff, age_ticks, ticks_since_last_arrival)
    table = [
        (11, 0, 0.001, 5000, 10),   # 0: dead + forbidden + negligible -> dead wins (code 0)
        (0, 5, 0.001, 5000, 10),    # 1: forbidden (proj_w[0][5]=0, both cells alive) + negligible -> forbidden (code 1)
        (1, 2, 0.001, 100, 10),     # 2: negligible value but in grace (age 100 < 1000) -> survives
        (2, 3, 0.01, 5000, 10),     # 3: negligible (<0.02) after grace -> code 2
        (3, 4, 0.08, 5000, 10),     # 4: weak (<0.15, >=0.02) after grace -> code 3
        (4, 6, 0.80, 5000, 2500),   # 5: silent >=2000 ticks, s_eff strong -> inactivity (code 4)
        (6, 7, 0.80, 5000, 20),     # 6: healthy -> survives
    ]
    t_now = 5000
    src = np.array([r[0] for r in table], dtype=np.int64)
    dst = np.array([r[1] for r in table], dtype=np.int64)
    s_eff = np.array([r[2] for r in table], dtype=np.float64)
    ebs = t_now - np.array([r[3] for r in table], dtype=np.int64)
    ela = t_now - np.array([r[4] for r in table], dtype=np.int64)
    assert all(src[i] != dst[i] for i in range(len(table)))
    assert len(set(zip(src.tolist(), dst.tolist()))) == len(table)
    for i in (2, 3, 4, 5, 6):
        assert float(proj_w[region_idx[src[i]]][region_idx[dst[i]]]) > 0.0
    assert float(proj_w[region_idx[src[1]]][region_idx[dst[1]]]) == 0.0

    st = A3DConfig().with_structural_updates(
        {
            "grace_ticks": 1000,
            "prune_min_strength": 0.15,
            "prune_negligible_weight": 0.02,
            "inactivity_source_silence_ticks": 2000,
            "max_prune_natural_per_event": 500,
        }
    ).structural
    surv_arr = compute_survival_scores(s_eff, ela, t_now, 0.5, 0.2)
    keep_idx, pruned_idx, codes = compute_prune_phase1(src, dst, ebs, ela, s_eff, surv_arr, alive, region_idx, proj_w, t_now, st)
    code_by_edge = {int(e): int(c) for e, c in zip(pruned_idx.tolist(), codes.tolist())}
    assert code_by_edge == {0: 0, 1: 1, 3: 2, 4: 3, 5: 4}
    assert sorted(keep_idx.tolist()) == [2, 6]

    # Natural global budget = 1 -> negligible consumes it first, weak/inactivity deferred.
    st1 = A3DConfig().with_structural_updates(
        {
            "grace_ticks": 1000,
            "prune_min_strength": 0.15,
            "prune_negligible_weight": 0.02,
            "inactivity_source_silence_ticks": 2000,
            "max_prune_natural_per_event": 1,
        }
    ).structural
    _, pr1, codes1 = compute_prune_phase1(src, dst, ebs, ela, s_eff, surv_arr, alive, region_idx, proj_w, t_now, st1)
    assert [int(c) for c in codes1 if int(c) >= 2] == [2]

    # Pure budget prunes with tight in/out/syn/wl caps simultaneously.
    rng = np.random.default_rng(0)
    src_all = np.tile(np.arange(20), 20)
    dst_all = np.repeat(np.arange(20), 20)
    off_diag = src_all != dst_all
    src_all, dst_all = src_all[off_diag], dst_all[off_diag]
    pick = rng.choice(len(src_all), size=300, replace=False)
    c_src, c_dst = src_all[pick].astype(np.int64), dst_all[pick].astype(np.int64)
    c_len = rng.uniform(50.0, 500.0, size=len(c_src)).astype(np.float64)
    c_surv = rng.uniform(0.0, 1.0, size=len(c_src)).astype(np.float64)
    bcaps = _caps_dict(max_in_degree_cap=6, max_out_degree_cap=5, max_synapses_cap=70, max_wiring_length_um_cap=12000.0)
    bcodes = compute_hard_budget_prunes(c_src, c_dst, c_len, c_surv, bcaps, 20)
    k = bcodes < 0
    assert int(k.sum()) > 0
    assert int(np.bincount(c_dst[k], minlength=20).max()) <= 6
    assert int(np.bincount(c_src[k], minlength=20).max()) <= 5
    assert int(k.sum()) <= 70
    assert float(c_len[k].sum()) <= 12000.0 + 1e-6
    assert set(int(x) for x in np.unique(bcodes)) <= {-1, 5, 6, 7}


# ------------------------------------------------------------------ operator AST & radius query spy


def test_radius_query_ball_point_ast_and_spy_and_no_dense(small_scaffold, monkeypatch):
    from scipy.spatial import cKDTree

    _, cs, topo, _ = small_scaffold
    src_text = (ROOT / "ncalive_brain/microcircuit/a3d_structural.py").read_text(encoding="utf-8")
    tree_ast = ast.parse(src_text)
    has_ball_call = False
    for node in ast.walk(tree_ast):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                assert node.func.attr != "query", "forbidden k-NN .query( call in a3d_structural.py"
                if node.func.attr == "query_ball_point":
                    has_ball_call = True
            for kw in node.keywords:
                assert kw.arg != "k", "k= keyword argument forbidden in structural operator"
    assert has_ball_call

    ball_calls: list[float] = []

    class SpyKDTree:
        def __init__(self, data):
            self._inner = cKDTree(data)

        def query_ball_point(self, x, r=None, *args, **kwargs):
            ball_calls.append(float(r))
            return self._inner.query_ball_point(x, r=r, *args, **kwargs)

        def query(self, *args, **kwargs):
            raise AssertionError("cKDTree.query (k-NN) must never be called by structural operator")

    monkeypatch.setattr("ncalive_brain.microcircuit.a3d_structural.cKDTree", SpyKDTree)

    cfg = _fast_cfg(cs, local_birth_radius_um=180.0)
    sd = _init_sd_for(cfg, topo)
    org = A3DOrganism.from_state_dict(sd, enable_logging=False)
    org.set_runtime_condition("weight_plus_structure")
    org.step_ticks(650)
    assert len(ball_calls) > 0
    assert all(abs(r - 180.0) < 1e-6 for r in ball_calls)
    assert org.spatial.rebuild_count == 1
    assert org.engine.state.counters["dense_all_edge_passes"] == 0
    assert_no_dense_node_pair_tensors(org.engine.state.state_dict(), org.N, "org_state_sd")
    org.close_logs()


# ------------------------------------------------------------------ conditions and toggles


def test_three_conditions_and_independent_toggles_and_nonperturbation(small_scaffold):
    _, cs, topo, _ = small_scaffold
    cfg = _fast_cfg(cs)
    sd = _init_sd_for(cfg, topo)
    b0 = _baseline_tensors_from_sd(sd)

    nl = A3DOrganism.from_state_dict(sd, enable_logging=False)
    wo = A3DOrganism.from_state_dict(sd, enable_logging=False)
    wps = A3DOrganism.from_state_dict(sd, enable_logging=False)
    nl.set_runtime_condition("no_learning")
    wo.set_runtime_condition("weight_only")
    wps.set_runtime_condition("weight_plus_structure")

    nl_no_op = A3DOrganism.from_state_dict(sd, enable_logging=False)
    wo_no_op = A3DOrganism.from_state_dict(sd, enable_logging=False)
    nl_no_op.set_runtime_condition("no_learning")
    wo_no_op.set_runtime_condition("weight_only")
    nl_no_op.attach_structural_operator(None)
    wo_no_op.attach_structural_operator(None)

    for o in (nl, wo, wps, nl_no_op, wo_no_op):
        o.step_ticks(650)

    reg = nl.engine.reg
    assert torch.equal(nl.engine.state.edge_ch[0, :, reg.e_idx("s_ampa")], b0["s_ampa"])
    assert torch.equal(nl.engine.state.edge_ch[0, :, reg.e_idx("s_nmda")], b0["s_nmda"])
    assert torch.equal(nl.engine.state.edge_ch[0, :, reg.e_idx("s_gaba")], b0["s_gaba"])
    assert torch.equal(nl.engine.topo.edge_src, b0["edge_src"]) and torch.equal(nl.engine.topo.edge_dst, b0["edge_dst"])

    assert torch.equal(wo.engine.topo.edge_src, b0["edge_src"])
    assert torch.equal(wo.engine.topo.edge_dst, b0["edge_dst"])
    assert torch.equal(wo.engine.topo.edge_delay, b0["edge_delay"])
    assert not torch.equal(wo.engine.state.edge_ch[0, :, reg.e_idx("s_ampa")], b0["s_ampa"])
    assert wo.synapses_created_total == 0 and wo.synapses_pruned_total == 0
    assert repr(wo.rng_struct.np.bit_generator.state) == b0["rng_struct_np_state"]
    assert torch.equal(wo.rng_struct.torch.get_state(), b0["rng_struct_torch_state"])

    assert wps.synapses_created_total > 0 and wps.synapses_pruned_total > 0
    assert int(wps.engine.synapses_revision) > int(b0["rev"])
    assert repr(wps.rng_struct.np.bit_generator.state) != b0["rng_struct_np_state"]

    # Attaching default operator never perturbs weight_only or no_learning trajectories.
    assert wo.bitwise_state_report(wo_no_op)["all_equal"]
    assert nl.bitwise_state_report(nl_no_op)["all_equal"]

    # Independent toggle: structural disabled while weight plasticity stays on.
    wo_tog = A3DOrganism.from_state_dict(sd, enable_logging=False)
    wo_tog.set_runtime_condition("weight_plus_structure")
    wo_tog.step_ticks(300)  # 2 rewires at 100, 200 executed
    src_mid = wo_tog.engine.topo.edge_src.detach().cpu().clone()
    sa_mid = wo_tog.engine.state.edge_ch[0, :, reg.e_idx("s_ampa")].detach().cpu().clone()
    wo_tog.structural_enabled = False
    assert wo_tog.plasticity_enabled and not wo_tog.structural_enabled
    wo_tog.step_ticks(300)
    assert torch.equal(wo_tog.engine.topo.edge_src, src_mid)
    assert not torch.equal(wo_tog.engine.state.edge_ch[0, :, reg.e_idx("s_ampa")], sa_mid)

    # Independent toggle: plasticity off while structural on -> surviving-pair s_ampa unchanged across rewire, topology rewires.
    so = A3DOrganism.from_state_dict(sd, enable_logging=False)
    so.set_runtime_condition("weight_plus_structure")
    so.step_ticks(150)  # land at tick 150 (rewire at 100 done)
    so.plasticity_enabled = False
    so.structural_enabled = True
    assert so.condition == "structural_only_custom"
    src_a = so.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst_a = so.engine.topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    sa_a = so.engine.state.edge_ch[0, :, reg.e_idx("s_ampa")].detach().cpu().numpy().copy()
    so.step_ticks(100)  # land at tick 250 (rewire at 200 executed during 200->201)
    src_b = so.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst_b = so.engine.topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    sa_b = so.engine.state.edge_ch[0, :, reg.e_idx("s_ampa")].detach().cpu().numpy().copy()
    assert not np.array_equal(src_a, src_b) or so.synapses_created_total > 0
    n_cell = so.N
    ka = np.sort(src_a * n_cell + dst_a)
    kb = np.sort(src_b * n_cell + dst_b)
    ord_a = np.argsort(src_a * n_cell + dst_a)
    ord_b = np.argsort(src_b * n_cell + dst_b)
    _, i0, i1 = np.intersect1d(ka, kb, return_indices=True, assume_unique=True)
    common_sa_a = sa_a[ord_a[i0]]
    common_sa_b = sa_b[ord_b[i1]]
    assert np.array_equal(common_sa_a, common_sa_b)  # surviving weights not touched by A when plasticity off

    for o in (nl, wo, wps, nl_no_op, wo_no_op, wo_tog, so):
        o.close_logs()


# ------------------------------------------------------------------ injection of hard-invariant and prune causes


def test_injected_dead_and_forbidden_and_silence_and_disjoint_weight_bins(small_scaffold):
    _, cs, topo, _ = small_scaffold
    cfg = _fast_cfg(cs, grace_ticks=50, start_tick=50, interval_ticks=100, inactivity_source_silence_ticks=200)
    sd = _init_sd_for(cfg, topo)
    org = A3DOrganism.from_state_dict(sd, enable_logging=False)
    org.set_runtime_condition("weight_plus_structure")

    # Step to tick 250 (rewires already happened via step_ticks; now inject directly before a manual run_at_tick at tick 250? Use run_at_tick directly at current tick.)
    org.step_ticks(251)  # engine.tick = 251; run_at_tick expects t == engine.tick, allowed to call directly
    t_now = int(org.engine.tick)
    topo_c = org.engine.topo
    src = topo_c.edge_src.detach().cpu().numpy().astype(np.int64)
    dst = topo_c.edge_dst.detach().cpu().numpy().astype(np.int64)
    dly = topo_c.edge_delay.detach().cpu().numpy().astype(np.int64)
    ln = topo_c.edge_len_um.detach().cpu().numpy().astype(np.float64)
    ec = org.engine.state.edge_ch[0].detach().cpu().numpy().copy()
    init_ec = org.engine.state.edge_ch_init_cpu[0].detach().cpu().numpy().copy()
    ebs = org.edge_birth_step.detach().cpu().numpy().astype(np.int64).copy()
    ela = org.edge_last_active.detach().cpu().numpy().astype(np.int64).copy()
    sa_idx = org.engine.reg.e_idx("s_ampa")
    sg_idx = org.engine.reg.e_idx("s_gaba")

    # Append 4 synthetic injected edges via direct commit_rewire (bypass operator):
    # pick sources/dst ensuring no duplicates and non-self and known regions.
    existing_keys = set((src * org.N + dst).tolist())
    cand_add = []
    for s in range(20):
        for d in range(20):
            if s != d and (s * org.N + d) not in existing_keys and len(cand_add) < 4:
                cand_add.append((s, d))
    # Ensure one pair is cross-region forbidden (proj_w == 0): find explicit forbidden region pair with cells.
    region_idx = org.region_idx_np
    proj_w = np.asarray(org.a3d_cfg.scaffold.projection_weights, dtype=np.float64)
    forb_pair = None
    for rs in range(6):
        for rd in range(6):
            if proj_w[rs, rd] == 0.0 and rs != rd:
                cs_r = np.where(region_idx == rs)[0]
                cd_r = np.where(region_idx == rd)[0]
                for s in cs_r[:10]:
                    for d in cd_r[:10]:
                        if int(s) != int(d) and (int(s) * org.N + int(d)) not in existing_keys:
                            forb_pair = (int(s), int(d))
                            break
                    if forb_pair:
                        break
            if forb_pair:
                break
        if forb_pair:
            break
    assert forb_pair is not None

    inj_src = [forb_pair[0], cand_add[0][0], cand_add[1][0], cand_add[2][0]]
    inj_dst = [forb_pair[1], cand_add[0][1], cand_add[1][1], cand_add[2][1]]
    # Dead endpoint: cell 399 set alive=False with incident new edge (cand_add[0][0], cand_add[0][1] -> instead set one existing endpoint cell dead via alive_mask).
    dead_cell = int(inj_dst[1])
    org.alive_mask[dead_cell] = False  # makes MANY existing edges incident to dead_cell -> prune_dead_endpoint pool

    all_s = np.concatenate([src, np.asarray(inj_src, dtype=np.int64)])
    all_d = np.concatenate([dst, np.asarray(inj_dst, dtype=np.int64)])
    # Compute delay/len for injected pairs from positions and shared delay formula.
    pos_np = org.engine.topo.positions.detach().cpu().numpy().astype(np.float64)
    len_new = np.array([float(np.linalg.norm(pos_np[s] - pos_np[d])) for s, d in zip(inj_src, inj_dst)], dtype=np.float64)
    from ncalive_brain.microcircuit.a3d_topology_edit import compute_delay_ticks_exact
    from ncalive_brain.microcircuit.a3d_structural import make_newborn_edge_arrays

    se_new = np.array([org.is_exc_mask[s] for s in inj_src], dtype=np.float64)
    dly_new = compute_delay_ticks_exact(org.mc_cfg, se_new, len_new).astype(np.int64)
    dly_new = np.minimum(dly_new, int(org.engine.topo.L) - 1)
    dly_new = np.maximum(dly_new, 1)
    ec_new = make_newborn_edge_arrays(
        org.mc_cfg, len(inj_src), se_new, sa_idx, org.engine.reg.e_idx("s_nmda"), sg_idx,
        int(ec.shape[1]), 0.01, 0.01, float(org.mc_cfg.plant.nmda_ratio_init),
    )  # s_eff = 0.01 (<0.02) on all 4 injected edges -> those not forbidden/dead pruned as negligible (age=0 -> need ebs older for grace!)
    ebs_new = np.full(len(inj_src), t_now - 1000, dtype=np.int64)  # old enough to be past grace=50
    ela_new = np.full(len(inj_src), t_now, dtype=np.int64)

    all_len = np.concatenate([ln, len_new])
    all_delay = np.concatenate([dly, dly_new])
    all_ec = np.concatenate([ec, ec_new], axis=0)
    all_init = np.concatenate([init_ec, ec_new], axis=0)
    all_ebs = np.concatenate([ebs, ebs_new])
    all_ela = np.concatenate([ela, ela_new])
    org.commit_rewire(all_s, all_d, all_delay, all_len, all_ec, all_ebs, all_ela, all_init, [], [], {}, {}, False, t_now)

    # Force known surviving pre-existing edges into disjoint bins and inactivity (all with ebs old -> past grace).
    e_now = int(org.engine.E)
    # Set ela very old on 15 edges that have strong s_eff -> prolonged inactivity pool (inactivity horizon 200 ticks).
    st_mat = org.engine.state.edge_ch[0].detach().cpu().numpy()
    s_eff_now = np.where(org.is_exc_mask[org.engine.topo.edge_src.detach().cpu().numpy()], st_mat[:, sa_idx], st_mat[:, sg_idx])
    strong_ids = np.where(s_eff_now > 0.5)[0][:15]
    assert strong_ids.size == 15
    org.edge_last_active[strong_ids] = max(0, t_now - 500)
    # Ensure ela >= 0 and <= t_now holds: t_now >= 251 so t_now - 500 < 0 -> clamped to 0 gives t_now - 0 = t_now >= 200? Need t_now >= 200: t_now = 251 >= 200 -> ela = max(0, t_now-500) = 0 -> t_now - 0 = 251 >= 200 yes!

    res = org.structural_operator.run_at_tick(org, t_now)
    assert res["post_event_invariants_ok"]
    assert res["accounting_identity_ok"] and res["removed_minus_added_net_check"]
    assert sum(res["pruned_by_cause"].values()) == res["n_pruned"]
    assert sum(res["born_by_cause"].values()) == res["n_born"]
    assert res["pruned_by_cause"]["prune_dead_endpoint"] > 0
    assert res["pruned_by_cause"]["prune_forbidden_projection"] > 0
    assert res["pruned_by_cause"]["prune_negligible_weight"] > 0 or res["pruned_by_cause"]["prune_weak_strength"] > 0

    # Post-event hard invariants independently verified: forbidden pair absent, dead incident edges absent.
    new_src = org.engine.topo.edge_src.detach().cpu().numpy()
    new_dst = org.engine.topo.edge_dst.detach().cpu().numpy()
    assert not np.any((new_src == inj_src[0]) & (new_dst == inj_dst[0]))
    assert not np.any((new_src == dead_cell) | (new_dst == dead_cell))
    assert len(np.unique(new_src * org.N + new_dst)) == len(new_src)
    org.close_logs()


# ------------------------------------------------------------------ tiny caps stress every event


def test_tiny_caps_stress_all_budget_causes_and_candidate_cap(small_scaffold):
    _, cs, topo, meta = small_scaffold
    E0 = int(topo.E)
    wl0 = float(meta["total_wiring_length_um"])
    cfg = _fast_cfg(
        cs,
        interval_ticks=100,
        start_tick=100,
        grace_ticks=50,
        max_birth_per_event=200,
        max_prune_natural_per_event=5,
        max_candidates_per_update=128,
        candidate_pool_size=32,
    )
    caps = {
        "max_synapses_cap": int(0.60 * E0),
        "max_in_degree_cap": 12,
        "max_out_degree_cap": 12,
        "max_wiring_length_um_cap": float(0.35 * wl0),
    }
    op = A3DStructuralOperator(cfg.structural, caps=caps)
    org = A3DOrganism(cfg, seed=1_000_301, topology=topo, condition="weight_plus_structure", enable_logging=False)
    org.attach_structural_operator(op)
    org.set_runtime_condition("weight_plus_structure")

    recorded_res: list[dict] = []
    orig_run = op.run_at_tick

    def spy_run(o, t):
        r = orig_run(o, t)
        recorded_res.append(r)
        return r

    org.structural_operator = op
    op.run_at_tick = spy_run  # type: ignore[method-assign]
    org.step_ticks(705)  # scheduled rewires at 100..700 (7 events)

    assert len(recorded_res) == 7
    assert tot_inv_count(org) == 7
    for res in recorded_res:
        assert res["post_event_invariants_ok"]
        assert res["candidates_evaluated"] <= int(cfg.structural.max_candidates_per_update)
        assert res["n_born"] <= int(cfg.structural.max_birth_per_event)
        assert res["born_candidates_accepted_pre_budget"] <= int(cfg.structural.max_birth_per_event)
        assert res["n_pruned_natural"] <= int(cfg.structural.max_prune_natural_per_event)
        assert res["n_pruned"] == sum(res["pruned_by_cause"].values())
        assert res["n_born"] == sum(res["born_by_cause"].values())

    tot = org.curriculum_extra_state["a3d_structural_totals"]
    pcc = org.cumulative_pruned_by_cause
    assert int(org.E) <= int(caps["max_synapses_cap"])
    assert int(tot["max_in_degree_observed"]) <= int(caps["max_in_degree_cap"])
    assert int(tot["max_out_degree_observed"]) <= int(caps["max_out_degree_cap"])
    assert float(tot["max_wiring_length_um_observed"]) <= float(caps["max_wiring_length_um_cap"]) + 1e-6
    assert int(tot["max_candidates_per_event_observed"]) <= int(cfg.structural.max_candidates_per_update)
    assert int(tot["max_natural_pruned_per_event_observed"]) <= int(cfg.structural.max_prune_natural_per_event)
    assert int(tot["max_born_per_event_observed"]) <= int(cfg.structural.max_birth_per_event)
    assert tot["all_post_event_invariants_ok"]
    assert int(pcc.get("prune_degree_budget", 0)) > 0
    assert int(pcc.get("prune_synapse_budget", 0)) > 0
    assert int(pcc.get("prune_wiring_budget", 0)) > 0
    assert org.spatial.rebuild_count == 1
    org.close_logs()


# ------------------------------------------------------------------ checkpoint/resume with rewiring


def test_checkpoint_resume_bitwise_helper_and_custom_caps(small_scaffold, tmp_path):
    _, cs, topo, meta = small_scaffold
    cfg = _fast_cfg(cs)
    sd = _init_sd_for(cfg, topo)
    custom_caps = _caps_dict(max_in_degree_cap=40, max_out_degree_cap=40, max_synapses_cap=int(topo.E * 1.2), max_wiring_length_um_cap=float(1.2 * meta["total_wiring_length_um"]))
    out = run_rewire_resume_audit(sd, interval_ticks=100, start_tick=100, work_dir=tmp_path, caps=custom_caps)
    assert out["applicable"] and out["all_bitwise_and_extra_equal"]
    assert out["case1_mid_interval_pass"] and out["case2_boundary_pass"] and out["case3_post_rewire_pass"]
    for case in out["cases"].values():
        assert case["n_rewires_executed_after_resume"] >= 2
        assert case["curriculum_extra_state_exact_equal"] and case["cause_dicts_equal"] and case["all_bitwise_state_report"]
    assert list(tmp_path.glob("ck_*.pt")) == []  # checkpoint files cleaned after load


def test_logger_continuation_same_dir_no_overwrite_on_resume(small_scaffold, tmp_path):
    _, cs, topo, _ = small_scaffold
    cfg = _fast_cfg(cs)
    cfg.runtime.event_log_max_bytes_per_file = 1_048_576
    cfg.runtime.event_log_max_files = 8
    log_dir = tmp_path / "shared_logs"
    sd = _init_sd_for(cfg, topo)

    u = A3DOrganism.from_state_dict(sd, enable_logging=True, log_dir=log_dir)
    u.set_runtime_condition("weight_plus_structure")
    u.step_ticks(650)  # rewires at 100..600 executed
    assert u.synapses_created_total > 0
    ck = tmp_path / "resume_logger.pt"
    u.save_checkpoint(str(ck))
    u.logger.flush()
    before_files = {p.name: p.read_bytes() for p in u.logger.retained_paths()}
    before_written = int(u.logger.records_written_total)
    u.close_logs()  # close canonical U before sequential operator resume into same directory

    r = A3DOrganism.from_checkpoint(str(ck), enable_logging=True, log_dir=log_dir)
    assert int(r.logger.segment_index) >= 0
    r.step_ticks(350)  # passes rewires at 700, 800, 900 -> logger appends more records
    r.logger.flush()
    after_files = {p.name: p.read_bytes() for p in r.logger.retained_paths()}
    for name, old_bytes in before_files.items():
        assert name in after_files, f"pre-resume log segment {name} disappeared"
        assert after_files[name].startswith(old_bytes), f"pre-resume log segment {name} was overwritten/truncated"
    assert r.logger.records_written_total >= before_written + (r.synapses_created_total > 0)
    r.close_logs()


# ------------------------------------------------------------------ non-reset across rewire


def test_rewire_does_not_reset_cell_activity_traces_or_surviving_weights(small_scaffold):
    _, cs, topo, _ = small_scaffold
    cfg = _fast_cfg(cs, interval_ticks=200, start_tick=200, grace_ticks=100)
    sd = _init_sd_for(cfg, topo)
    org = A3DOrganism.from_state_dict(sd, enable_logging=False)
    org.set_runtime_condition("weight_plus_structure")
    org.step_ticks(200)  # lands at tick 200 BEFORE rewire at 200 executes
    assert int(org.tick) == 200
    t_now = int(org.tick)
    st = org.engine.state
    reg = org.engine.reg
    sa_idx, sn_idx, sg_idx = reg.e_idx("s_ampa"), reg.e_idx("s_nmda"), reg.e_idx("s_gaba")

    src_np = org.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst_np = org.engine.topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    exc_eids = np.where(org.is_exc_mask[src_np])[0][:100]
    st.edge_ch[0, exc_eids, sa_idx] = 0.005
    st.edge_ch[0, exc_eids, sn_idx] = 0.005 * float(org.mc_cfg.plant.nmda_ratio_init)

    n = int(org.N)
    e0 = int(org.engine.E)
    keys_pre = src_np * n + dst_np
    ord_pre = np.argsort(keys_pre, kind="stable")
    ks_pre = keys_pre[ord_pre]

    all_eids_t = torch.arange(e0, dtype=torch.long)
    mat_before_all = st.materialize_rows(all_eids_t, t=t_now)[0].detach().cpu().numpy().copy()

    cell_before = st.cell_ch.clone()
    ring_before = st.spike_ring.clone()
    menv_before = st.m_env.clone()
    bg_rng_before = org.engine.rng_bg.torch.get_state().clone()

    res = org.structural_operator.run_at_tick(org, t_now)

    assert res["n_born"] > 0 and res["n_pruned"] > 0
    assert torch.equal(st.cell_ch, cell_before)
    assert torch.equal(st.spike_ring, ring_before)
    assert torch.equal(st.m_env, menv_before)
    assert torch.equal(org.engine.rng_bg.torch.get_state(), bg_rng_before)
    assert int(org.tick) == t_now and int(st.tick) == t_now
    assert len(list(org.rule.parameters())) == 0
    assert org.spatial.rebuild_count == 1
    assert torch.all(st.edge_last_t == t_now)

    src_post = org.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst_post = org.engine.topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    keys_post = src_post * n + dst_post
    ord_post = np.argsort(keys_post, kind="stable")
    ks_post = keys_post[ord_post]
    _, i_pre, i_post = np.intersect1d(ks_pre, ks_post, return_indices=True, assume_unique=True)
    old_eids_common = ord_pre[i_pre]
    new_eids_common = ord_post[i_post]

    mat_after_all = st.materialize_rows(torch.arange(int(org.E), dtype=torch.long), t=t_now)[0].detach().cpu().numpy()
    sa_after_common = mat_after_all[new_eids_common, sa_idx]
    sa_before_common = mat_before_all[old_eids_common, sa_idx]
    assert np.array_equal(sa_after_common, sa_before_common)  # surviving materialized s_ampa bitwise unchanged

    for ch_name in ("pre_trace", "post_trace", "elig"):
        ci = reg.e_idx(ch_name)
        diff = np.max(np.abs(mat_after_all[new_eids_common, ci] - mat_before_all[old_eids_common, ci])) if len(old_eids_common) else 0.0
        assert float(diff) < 1e-6, f"{ch_name} max diff across rewire {diff}"
    org.close_logs()


# ------------------------------------------------------------------ complete JSONL and EventBus logging


def test_complete_jsonl_per_edge_logging_and_eventbus_counts(small_scaffold, tmp_path):
    _, cs, topo, _ = small_scaffold
    cfg = _fast_cfg(cs)
    cfg.runtime.event_log_max_bytes_per_file = 4 * 1024 * 1024
    cfg.runtime.event_log_max_files = 8
    cfg.structural.major_weight_ds_threshold = 0.05
    cfg = A3DConfig.from_dict(cfg.to_dict())  # re-validate and propagate to mc_cfg via organism init
    sd = _init_sd_for(cfg, topo)
    log_dir = tmp_path / "jsonl_full"

    org = A3DOrganism.from_state_dict(sd, enable_logging=True, log_dir=log_dir)
    org.set_runtime_condition("weight_plus_structure")
    org.rule.major_weight_ds_threshold = float(cfg.structural.major_weight_ds_threshold)
    org.rule.recording_enabled = True
    org._record_major_flag = True

    # Spy on commit_rewire inputs to capture exact operator born/pruned record lists through step_ticks.
    orig_commit = org.commit_rewire
    captured_born: list[dict] = []
    captured_pruned: list[dict] = []

    def spy_commit(*args, **kwargs):
        born = kwargs.get("born_records")
        pruned = kwargs.get("pruned_records")
        if born is None and len(args) >= 9:
            born = args[8]
        if pruned is None and len(args) >= 10:
            pruned = args[9]
        captured_born.extend(copy.deepcopy(born or []))
        captured_pruned.extend(copy.deepcopy(pruned or []))
        return orig_commit(*args, **kwargs)

    org.commit_rewire = spy_commit  # type: ignore[method-assign]
    org.step_ticks(650)  # rewires at 100..600 executed
    org.flush_major_weight_events(emit_event=True)
    assert org.logger is not None
    assert org.logger.segments_dropped_total == 0, "test expected zero segment drops (4 MiB cap)"
    assert org.logger.records_dropped_oldest_total == 0

    recs = _read_jsonl_records(org.logger)
    created_rows = [r for r in recs if r.get("event_type") == "synapse_created"]
    pruned_rows = [r for r in recs if r.get("event_type") == "synapse_pruned"]
    weight_rows = [r for r in recs if r.get("event_type") == "weight_change"]

    assert len(created_rows) == org.synapses_created_total == len(captured_born) and len(created_rows) > 0
    assert len(pruned_rows) == org.synapses_pruned_total == len(captured_pruned) and len(pruned_rows) > 0
    assert len(weight_rows) == org.major_weight_events_total and len(weight_rows) > 0
    assert len(recs) == org.logger.records_written_total

    c_counter_json = Counter((int(r["tick"]), int(r["src"]), int(r["dst"]), str(r["cause"])) for r in created_rows)
    c_counter_op = Counter((int(r["tick"]), int(r["src"]), int(r["dst"]), str(r["cause"])) for r in captured_born)
    assert c_counter_json == c_counter_op
    for r in created_rows:
        assert float(r["s_ampa_before"]) == 0.0 and float(r["s_gaba_before"]) == 0.0
        assert float(r["edge_age_ticks"]) == 0 and int(r["edge_birth_step"]) == int(r["tick"])
        assert float(r["s_ampa_after"]) >= 0.0 and float(r["s_gaba_after"]) >= 0.0

    p_counter_json = Counter((int(r["tick"]), int(r["src"]), int(r["dst"]), str(r["cause"])) for r in pruned_rows)
    p_counter_op = Counter((int(r["tick"]), int(r["src"]), int(r["dst"]), str(r["cause"])) for r in captured_pruned)
    assert p_counter_json == p_counter_op
    for r in pruned_rows:
        assert float(r["s_ampa_after"]) == 0.0 and float(r["s_gaba_after"]) == 0.0 and float(r["s_eff_after"]) == 0.0
        assert r["cause"] in PRUNE_CAUSES

    thr = float(cfg.structural.major_weight_ds_threshold)
    for r in weight_rows:
        mag = max(abs(float(r["ds_ampa"])), abs(float(r["ds_gaba"])))
        assert mag >= thr and mag > 0.0
        assert 0 <= int(r["src"]) < org.N and 0 <= int(r["dst"]) < org.N

    # EventBus per-cause summary ids.count sums match exact totals and per-cause counts.
    ev_c = org.engine.events.query(types=["synapse_creation"], limit=0)
    ev_p = org.engine.events.query(types=["synapse_pruning"], limit=0)
    assert sum(int(e["ids"]["count"]) for e in ev_c) == len(created_rows)
    assert sum(int(e["ids"]["count"]) for e in ev_p) == len(pruned_rows)
    c_by_cause = Counter()
    for r in created_rows:
        c_by_cause[str(r["cause"])] += 1
    ev_c_by_cause: dict[str, int] = {}
    for e in ev_c:
        ev_c_by_cause[str(e["cause"])] = ev_c_by_cause.get(str(e["cause"]), 0) + int(e["ids"]["count"])
    assert ev_c_by_cause == dict(c_by_cause)
    org.close_logs()


# ------------------------------------------------------------------ rotation and weight threshold 0.0


def test_rotating_logger_caps_rotation_math_and_trajectory_invariance(small_scaffold, tmp_path):
    # Direct logger math with tiny 1024-byte cap, max_files=3, immediate small flushes.
    d = tmp_path / "tiny_rot"
    lg = RotatingJsonlLogger(d, prefix="ev", max_bytes_per_file=1024, max_files=3, flush_record_threshold=1, enabled=True, resume_existing=False)
    for i in range(400):
        lg.write_record({"i": i, "pad": "ab"})
    lg.flush()
    retained = lg.retained_paths()
    assert len(retained) <= 3
    assert lg.total_retained_bytes() <= 3 * 1024 * 2
    nl = sum(p.read_bytes().count(b"\n") for p in retained)
    assert nl + lg.records_dropped_oldest_total == lg.records_written_total
    assert lg.segments_dropped_total == (lg.segment_index + 1) - len(retained)
    assert lg.segments_dropped_total > 0 and lg.records_dropped_oldest_total > 0
    sd_lg = lg.state_dict()
    lg.close()

    # Logger reload state_dict continuation does not reset counters.
    lg2 = RotatingJsonlLogger(d, prefix="ev", max_bytes_per_file=1024, max_files=3, flush_record_threshold=1, enabled=True, resume_existing=True)
    lg2.load_state_dict(sd_lg)
    assert lg2.records_written_total == sd_lg["records_written_total"]
    lg2.close()

    # Organism trajectory bitwise unaffected by aggressive log rotation.
    _, cs, topo, _ = small_scaffold
    cfg_a = _fast_cfg(cs)
    cfg_b = _fast_cfg(cs)
    cfg_a.runtime.event_log_max_bytes_per_file = 131072  # 128 KiB -> segment overshoot bounded << 2x cap
    cfg_a.runtime.event_log_max_files = 2
    sd = _init_sd_for(cfg_a, topo)

    o_small = A3DOrganism.from_state_dict(sd, enable_logging=True, log_dir=tmp_path / "rot_a")
    o_big = A3DOrganism.from_state_dict(sd, enable_logging=True, log_dir=tmp_path / "rot_b")
    o_small.set_runtime_condition("weight_plus_structure")
    o_big.set_runtime_condition("weight_plus_structure")
    o_small.logger.max_bytes_per_file = 131072
    o_small.logger.max_files = 2
    o_big.logger.max_bytes_per_file = 16 * 1024 * 1024
    o_big.logger.max_files = 8
    for o in (o_small, o_big):
        o.rule.recording_enabled = True
        o.rule.major_weight_ds_threshold = 0.01

    o_small.step_ticks(1500)
    o_big.step_ticks(1500)
    assert o_small.bitwise_state_report(o_big)["all_equal"]
    lg_s = o_small.logger
    assert len(lg_s.retained_paths()) <= 2
    assert lg_s.segments_dropped_total > 0 and lg_s.records_dropped_oldest_total > 0
    nl_s = _count_newlines_helper(lg_s)
    assert nl_s + lg_s.records_dropped_oldest_total == lg_s.records_written_total
    assert lg_s.total_retained_bytes() <= 2 * lg_s.max_bytes_per_file * 2
    o_small.close_logs()
    o_big.close_logs()


def _count_newlines_helper(lg: RotatingJsonlLogger) -> int:
    lg.flush()
    return sum(p.read_bytes().count(b"\n") for p in lg.retained_paths())


def test_weight_threshold_zero_logs_nonzero_only_and_zero_on_controls(small_scaffold, tmp_path):
    _, cs, topo, _ = small_scaffold
    cfg = _fast_cfg(cs, major_weight_ds_threshold=0.0)
    sd = _init_sd_for(cfg, topo)

    learn = A3DOrganism.from_state_dict(sd, enable_logging=True, log_dir=tmp_path / "w0_learn")
    learn.set_runtime_condition("weight_only")
    learn.rule.major_weight_ds_threshold = 0.0
    learn.rule.recording_enabled = True
    learn.step_ticks(600)
    recs = _read_jsonl_records(learn.logger)
    wrows = [r for r in recs if r["event_type"] == "weight_change"]
    assert len(wrows) == learn.major_weight_events_total and len(wrows) > 0
    for r in wrows:
        mag = max(abs(float(r["ds_ampa"])), abs(float(r["ds_gaba"])))
        assert mag > 0.0 and mag >= 0.0
        assert float(r["s_ampa_after"]) != float(r["s_ampa_before"]) or float(r["s_gaba_after"]) != float(r["s_gaba_before"])
    learn.close_logs()

    sa0_ref = _baseline_tensors_from_sd(sd)["s_ampa"]
    for mode in ("no_learning", "zero_modulator"):
        o = A3DOrganism.from_state_dict(sd, enable_logging=True, log_dir=tmp_path / f"w0_{mode}")
        o.rule.major_weight_ds_threshold = 0.0
        o.rule.recording_enabled = True
        if mode == "no_learning":
            o.set_runtime_condition("no_learning")
        else:
            o.set_runtime_condition("weight_only")
            o.engine.modulator_gain = 0.0
            o.plasticity_enabled = True
        o.step_ticks(600)
        recs_c = _read_jsonl_records(o.logger)
        wrows_c = [r for r in recs_c if r["event_type"] == "weight_change"]
        assert len(wrows_c) == 0
        assert int(o.major_weight_events_total) == 0
        assert torch.equal(o.engine.state.edge_ch[0, :, o.engine.reg.e_idx("s_ampa")], sa0_ref)
        o.close_logs()


# ------------------------------------------------------------------ runtime adapter / viewer data / cursor exact counts


def test_runtime_adapter_structural_toggles_and_exact_cursor_counts(small_scaffold):
    _, cs, topo, _ = small_scaffold
    cfg = _fast_cfg(cs)
    cfg.runtime.event_log_enabled = True
    cfg.runtime.event_log_max_bytes_per_file = 4 * 1024 * 1024
    cfg.runtime.event_log_dir = str(ROOT / "results/mc_a3d/step3/test_runtime_logs")
    rt = A3DRuntime(cfg=cfg, seed=int(A3D_LIFE_SEEDS[0]), speed_ticks_per_sec=2000.0, enable_logging=True)
    try:
        assert rt.organism.structural_operator is not None
        r0 = rt.apply_command({"type": "set_runtime_condition", "condition": "weight_plus_structure"})
        assert r0["ok"] and rt.organism.structural_enabled and rt.organism.plasticity_enabled

        r_tog = rt.apply_command({"type": "set_structural_plasticity", "enabled": False})
        assert r_tog["ok"] and not rt.organism.structural_enabled and r_tog.get("mechanisms_flags_changed", False) is False
        assert all(v is False for v in vars(rt.organism.mc_cfg.mechanisms).values())
        rt.apply_command({"type": "set_structural_plasticity", "enabled": True})
        assert rt.organism.structural_enabled

        # Step manually via runtime chunk driver (bounded).
        rt._step_chunk(650)
        org = rt.organism
        assert org.synapses_created_total > 0 and org.synapses_pruned_total > 0

        # Exact unmissed EventBus summary totals and per-cause counts on cursor query (limit=0 -> all matching).
        ev_c = rt.events.query(types=["synapse_creation"], limit=0)
        ev_p = rt.events.query(types=["synapse_pruning"], limit=0)
        assert sum(int(e["ids"]["count"]) for e in ev_c) == int(org.synapses_created_total)
        assert sum(int(e["ids"]["count"]) for e in ev_p) == int(org.synapses_pruned_total)
        assert len(rt.events._events) <= int(rt.events.capacity)

        # delta_message returns created/pruned lists and clears pending, revision matches engine.
        d = rt.delta_message(since_event_seq=0, event_limit=500, include_activation=False)
        assert d["synapses_revision"] == int(org.engine.synapses_revision)
        assert isinstance(d["created_edges"], list) and isinstance(d["pruned_edges"], list)
        assert org._pending_created == [] and org._pending_pruned == []

        # list_synapses birth_step on all unsampled edges matches organism edge_birth_step and some >= start_tick.
        s_all = rt.list_synapses(max_edges=200_000, min_abs_weight=0.0)
        assert s_all["sampled"] is False and len(s_all["edges"]) == int(org.E)
        assert any(int(e[3]) >= int(cfg.structural.start_tick) for e in s_all["edges"])
        assert all(len(e) == 4 for e in s_all["edges"])

        # cell_details age and structural_strength present.
        born_e = next(e for e in s_all["edges"] if int(e[3]) >= int(cfg.structural.start_tick))
        det = rt.cell_details(int(born_e[1]))
        assert int(det["lifetime_step"]) == int(org.lifetime_step) and int(det["age"]) == int(org.lifetime_step)
        top_io = list(det["strongest_incoming"]) + list(det["strongest_outgoing"])
        assert all("age" in x and "structural_strength" in x for x in top_io)

        # M_env and task schedule pure functions produce exact expected hashes and match m_env during life sample.
        sha1_a, sha2_a = compute_expected_menv_and_trial_sha(org, 1000)
        sha1_b, sha2_b = compute_expected_menv_and_trial_sha(org, 1000)
        assert sha1_a == sha1_b and sha2_a == sha2_b and len(sha1_a) == 64
    finally:
        rt.close()


# ------------------------------------------------------------------ pure stats / gate / assembly tests on complete schema


def _mock_h_events(T: int, stc: dict, caps: dict, E_start: int) -> tuple[list[dict], dict, dict, int, int]:
    ticks = expected_rewire_ticks(T, int(stc["interval_ticks"]), int(stc["start_tick"]))
    hist: list[dict] = []
    bc_tot = {c: 0 for c in BIRTH_CAUSES}
    pc_tot = {c: 0 for c in PRUNE_CAUSES}
    e_cur = int(E_start)
    for t in ticks:
        e_b = e_cur
        n_b, n_p = 2, 1
        bc = {"create_local_activity": 1, "create_long_range_projection": 1}
        pc = {c: 0 for c in PRUNE_CAUSES}
        pc["prune_weak_strength"] = 1
        e_cur = e_b - n_p + n_b
        bc_tot = {k: bc_tot[k] + bc[k] for k in bc}
        pc_tot = {k: pc_tot[k] + pc[k] for k in pc}
        hist.append(
            {
                "tick": int(t), "E_before": int(e_b), "E_after": int(e_cur),
                "n_born": n_b, "n_pruned": n_p, "n_pruned_natural": n_p, "n_pruned_budget": 0, "n_pruned_invariant": 0,
                "born_candidates_accepted_pre_budget": n_b, "same_event_birth_budget_cancelled": 0,
                "candidates_evaluated": 64, "born_by_cause": bc, "pruned_by_cause": pc,
                "total_wiring_length_um": 1000.0, "max_in_deg": 10, "max_out_deg": 10,
                "accounting_identity_ok": True, "removed_minus_added_net_check": True,
                "post_event_invariants_ok": True, "post_event_checks": {"no_duplicates": True},
                "synapses_revision": len(hist) + 1, "topology_changed": True, "explicit_bulk_materializations_cum": len(hist) + 1,
            }
        )
    return hist, bc_tot, pc_tot, int(sum(bc_tot.values())), int(sum(pc_tot.values()))


def _mock_row(cond: str, seed: int, role: str, T: int, window: int, cfg: A3DConfig, caps: dict) -> dict:
    stc = dict(cfg.structural.__dict__)
    n_win = int(np.ceil(T / float(window)))
    windows = []
    for wi in range(n_win):
        ws = wi * window
        we = min(T, (wi + 1) * window)
        windows.append(
            {
                "start_tick": ws, "end_tick": we, "ticks": we - ws, "partial_window": (we - ws) != window,
                "window_e_rate_hz": 12.0, "window_i_rate_hz": 10.0, "o_anticip_diff_hz_online_complete_trials": 2.0,
                "o_ro_diff_hz_online_window": 3.0, "s_ampa_mean": 0.2, "E": 1000, "total_wiring_length_um": 1000.0,
                "synapses_revision": 0, "n_born_in_window": 0, "n_pruned_in_window": 0, "rss_mb": 100.0, "invariants_ok": True,
            }
        )
    is_wps = cond == "weight_plus_structure"
    is_wo = cond == "weight_only"
    E0 = 1000
    if is_wps:
        hist, bc_tot, pc_tot, n_cr, n_pr = _mock_h_events(T, stc, caps, E0)
    else:
        hist, bc_tot, pc_tot, n_cr, n_pr = [], {c: 0 for c in BIRTH_CAUSES}, {c: 0 for c in PRUNE_CAUSES}, 0, 0
    E_end = E0 - n_pr + n_cr if is_wps else E0
    for wi, w in enumerate(windows):
        w["E"] = int(round(E0 + (E_end - E0) * ((wi + 1) / max(1, len(windows)))))

    life = {
        "tick_start": 0, "lifetime_step_start": 0, "lifetime_step_end": T, "ticks_stepped_total": T, "expected_T_ticks": T,
        "lifetime_monotonic": True, "n_episodic_resets": 0, "diverged": False, "nonfinite_ok": True,
        "mean_e_rate_overall": 15.0, "first_10k_e_rate_hz": 10.0, "last_10k_e_rate_hz": 12.0, "last_to_first_10k_e_rate_ratio": 1.2,
        "window_e_rates_hz": [12.0 for _ in windows], "window_s_ampa_means": [0.2 for _ in windows],
        "s_min_bound": 0.0, "s_max_ampa": 4.0, "topology_unchanged": not is_wps,
        "topology_changed_during_life": is_wps, "spatial_index_rebuild_count": 1, "dense_all_edge_passes_delta": 0,
        "all_window_invariants_ok": True, "windows": windows, "explicit_bulk_materializations_delta": len(hist),
        "edge_materialization_fraction_of_edge_ticks": 0.01, "pure_ticks_per_wall_s": 200.0, "rss_mb_max_observed": 100.0,
        "structural_wall_ms_total": 10.0 * len(hist), "structural_wall_ms_mean": 10.0 if hist else 0.0,
        "structural_wall_ms_max": 10.0 if hist else 0.0,
    }
    weights = {
        "s_ampa_init_mean": 0.8, "s_ampa_end_mean": 0.85 if (is_wo or is_wps) else 0.8,
        "s_ampa_unchanged_bitwise": not (is_wo or is_wps), "s_nmda_unchanged_bitwise": not (is_wo or is_wps),
        "s_gaba_unchanged_bitwise": True, "s_ampa_changed_bitwise": bool(is_wo or is_wps), "s_ampa_n_changed": (10 if (is_wo or is_wps) else 0),
        "edge_src_unchanged_bitwise": not is_wps, "edge_dst_unchanged_bitwise": not is_wps,
        "edge_delay_unchanged_bitwise": not is_wps, "edge_len_unchanged_bitwise": not is_wps,
        "n_common_surviving": max(0, E0 - n_pr), "s_ampa_mean_abs_ds_common": 0.01, "s_ampa_mean_ds_common": 0.005,
        "s_gaba_mean_abs_ds_common": 0.0, "n_newborn_at_end": n_cr if is_wps else 0,
        "mean_s_ampa_newborn_at_end": 0.05, "n_initial_removed_by_end": n_pr if is_wps else 0,
        "total_wiring_length_um_end": 1000.0, "mean_wiring_length_um_end": 1000.0,
        "in_degree_mean_end": 10.0, "in_degree_std_end": 2.0, "in_degree_max_end": 20,
        "out_degree_mean_end": 10.0, "out_degree_std_end": 2.0, "out_degree_max_end": 20,
        "region_pair_edge_counts_init_6x6": [[0] * 6 for _ in range(6)],
        "region_pair_edge_counts_end_6x6": [[0] * 6 for _ in range(6)],
    }
    def _h64(tag: str, per_cond: bool = False) -> str:
        key = f"{tag}_{seed}_{role}_{cond}" if per_cond else f"{tag}_{seed}"
        return hashlib.sha256(key.encode()).hexdigest()

    env = {
        "rule_class": "InstrumentedMechanisticRule", "rule_parameters_count": 0, "K_latent": 0, "mechanisms_all_false": True,
        "bptt_horizon_ms": 0.0, "spatial_index_rebuild_count": 1, "dense_all_edge_passes_delta": 0,
        "m_env_per_tick_sha256": _h64("menv"), "trial_schedule_sha256": _h64("tr"),
        "rng_bg_state_sha_end": _h64("bg_end"), "topology_sha256_initial": STEP2_SCAFFOLD_TOPOLOGY_SHA256,
        "topology_sha256_end": _h64("topo_end", True) if is_wps else STEP2_SCAFFOLD_TOPOLOGY_SHA256,
        "topology_unchanged": not is_wps, "synapses_revision_initial": 0, "synapses_revision_end": len(hist),
        "synapses_revision_delta": len(hist), "initial_physics_sha256": hashlib.sha256(f"phys_{seed}".encode()).hexdigest(),
        "init_s_ampa_sha256": hashlib.sha256(f"sa_init_{seed}".encode()).hexdigest(),
    }
    probe = {
        "o_anticip_diff_hz": 6.0 if (is_wo or is_wps) else 0.0, "o_ro_diff_hz": 5.0, "ridge_acc": 0.8,
        "ridge_ci95_low": 0.7, "mean_e_rate_hz": 15.0, "mean_o_ro_rate_hz": 12.0,
        "ind_o_anticip_diff_hz": 5.0, "ind_o_ro_diff_hz": 4.0, "ind_ridge_accuracy": 0.78, "s_ampa_mean": 0.2,
        "nonfinite_ok": True, "weights_frozen_bitwise": True, "canonical_unchanged_all": True,
        "canonical_organism_physics_sha_unchanged_by_probe": True,
    }
    resume = (
        {"applicable": True, "all_bitwise_and_extra_equal": True}
        if is_wps
        else {"applicable": False, "skipped_ok": True, "all_bitwise_and_extra_equal": True}
    )
    return {
        "kind": "mock_step3_row", "role": role, "smoke_mode": False, "condition": cond, "seed": int(seed),
        "organism_seed": int(seed), "code_version": "mock_clean_commit_sha", "config_sha256": cfg.config_sha256(),
        "structural_cfg": stc, "structural_caps": caps, "window_ticks": int(window), "expected_T_ticks": int(T),
        "region_names": ["sens", "assc", "outp", "vis2", "subc", "cerb"], "a3d_config_dict": cfg.to_dict(),
        "life": life, "weights": weights, "env": env, "probe": probe,
        "rng": {"rng_struct_unchanged": not is_wps},
        "structure": {
            "E_init": E0, "E_end": E_end, "synapses_created_total": int(n_cr), "synapses_pruned_total": int(n_pr),
            "born_by_cause_total": bc_tot, "pruned_by_cause_total": pc_tot, "cause_sums_match_totals": True,
            "n_structural_ticks_invoked": len(hist), "expected_n_structural_ticks_invoked": len(hist),
            "len_structural_event_history": len(hist), "history_entries_dropped_total": 0,
            "max_candidates_per_event_observed": 64 if is_wps else 0, "max_born_per_event_observed": 2 if is_wps else 0,
            "max_natural_pruned_per_event_observed": 1 if is_wps else 0, "all_post_event_invariants_ok_cum": True,
            "structural_history": hist,
        },
        "resume_audit": resume,
        "logging": {
            "logger_accounting_identity_ok": True, "logger_newline_accounting_exact": True,
            "logger_retained_file_cap_ok": True, "logger_byte_cap_bound_ok": True,
        },
        "r1_structural_birth_admission_used_as_evidence": False,
        "bptt_horizon_ms": 0.0,
        "canonical_physics_unchanged_by_probe": True,
    }


def _passing_mock_suite() -> tuple[list[dict], dict, dict]:
    cfg = A3DConfig.from_yaml(str(ROOT / "configs/microcircuit/a3d_structural_4k.yaml"))
    caps = dict(DEFAULT_STRUCTURAL_CAPS)
    main_rows = []
    for s in STEP3_LIFE_SEEDS:
        for c in ("no_learning", "weight_only", "weight_plus_structure"):
            main_rows.append(_mock_row(c, int(s), "main", STEP3_MAIN_TICKS, STEP3_MAIN_WINDOW_TICKS, cfg, caps))
    ext_rows = [
        _mock_row("weight_plus_structure", int(STEP3_LIFE_SEEDS[0]), "extension", STEP3_EXT_TICKS, STEP3_EXT_WINDOW_TICKS, cfg, caps),
        _mock_row("weight_only", int(STEP3_LIFE_SEEDS[0]), "extension", STEP3_EXT_TICKS, STEP3_EXT_WINDOW_TICKS, cfg, caps),
    ]
    viewer = {"all_passed": True, "is_official": True, "checks": [{"name": "viewer_ok", "passed": True}]}
    meta = {
        "expected_seeds": list(STEP3_LIFE_SEEDS),
        "expected_cfg_sha": cfg.config_sha256(),
        "expected_topology_sha_initial": STEP2_SCAFFOLD_TOPOLOGY_SHA256,
        "smoke_mode": False, "is_official": True,
        "pool_code_versions": ["mock_clean_commit_sha"], "git_head_at_pool": "mock_clean_commit_sha",
        "clean_working_tree_at_pool": True, "freeze_all_pins_ok": True, "manifests_valid": True,
        "contains_forbidden_is_none": True, "r1_admission_evidence_flag_false": True,
    }
    return main_rows + ext_rows, viewer, meta


def test_exact_perm_and_long_stability_pure():
    r_all_pos = exact_signflip_perm_p([1.0] * 6)
    assert abs(r_all_pos["perm_p_one_sided_pos"] - 0.015625) < 1e-15
    assert abs(r_all_pos["perm_p_two_sided"] - 0.03125) < 1e-15
    assert r_all_pos["n_permutations"] == 64 and r_all_pos["std_ddof1"] == 0.0
    r_zero = exact_signflip_perm_p([0.0] * 6)
    assert r_zero["perm_p_one_sided_pos"] == 1.0 and r_zero["perm_p_two_sided"] == 1.0
    r_5of6 = exact_signflip_perm_p([1.0] * 5 + [-0.1])
    # Exact brute check of r_5of6 p_pos via direct formula: mean(s*d) >= obs_mean:
    diffs = [1.0] * 5 + [-0.1]
    obs_m = sum(diffs) / 6.0
    cnt = sum(1 for bits in range(64) if sum((1 if (bits >> i) & 1 else -1) * diffs[i] for i in range(6)) / 6.0 >= obs_m - 1e-15)
    assert abs(r_5of6["perm_p_one_sided_pos"] - cnt / 64.0) < 1e-15

    s = mean_sd_summary({1: 1.0, 2: 3.0})
    assert s["mean"] == 2.0 and abs(s["std_ddof1"] - (2.0 ** 0.5)) < 1e-12

    life_ok = {
        "nonfinite_ok": True, "diverged": False, "lifetime_step_end": 1000, "n_episodic_resets": 0,
        "mean_e_rate_overall": 15.0, "last_10k_e_rate_hz": 12.0, "last_to_first_10k_e_rate_ratio": 1.2,
        "window_s_ampa_means": [0.5, 0.6], "window_e_rates_hz": [11.0, 12.0], "s_min_bound": 0.0, "s_max_ampa": 4.0,
        "spatial_index_rebuild_count": 1, "dense_all_edge_passes_delta": 0, "all_window_invariants_ok": True,
        "topology_unchanged": True,
    }
    assert eval_step3_long_stability(life_ok, "weight_only", 1000)["passed"]
    bad_life = dict(life_ok, mean_e_rate_overall=60.0)
    assert not eval_step3_long_stability(bad_life, "weight_only", 1000)["passed"]
    bad_w = dict(life_ok, window_s_ampa_means=[0.5, 3.99])
    assert not eval_step3_long_stability(bad_w, "weight_only", 1000)["passed"]


def test_gate_mechanical_not_performance_and_each_check_and_assembly():
    all_rows, viewer, meta = _passing_mock_suite()
    main_rows = [r for r in all_rows if r["role"] == "main"]
    ext_rows = [r for r in all_rows if r["role"] == "extension"]

    for r in all_rows:
        chk = row_mechanical_checks(r)
        assert all(chk.values()), (r["condition"], [k for k, v in chk.items() if not v])

    g0 = eval_step3_engineering_gate(main_rows, ext_rows, viewer, meta)
    assert g0["step3_advance_gate_pass"] and not g0["failed_checks"] and not g0["per_row_check_failures"]

    # Crucial rule: wps performing WORSE than no_learning / weight_only NEVER fails engineering advance gate.
    mr_worse = copy.deepcopy(main_rows)
    for r in mr_worse:
        if r["condition"] == "weight_plus_structure":
            r["probe"]["o_anticip_diff_hz"] = -50.0
            r["probe"]["o_ro_diff_hz"] = -40.0
            r["probe"]["ridge_acc"] = 0.4
    g_worse = eval_step3_engineering_gate(mr_worse, ext_rows, viewer, meta)
    assert g_worse["step3_advance_gate_pass"], g_worse["failed_checks"]

    # Flipping each meta gate flag independently must fail gate with non-empty failed_checks.
    for flag in (
        "is_official", "clean_working_tree_at_pool", "freeze_all_pins_ok",
        "manifests_valid", "contains_forbidden_is_none", "r1_admission_evidence_flag_false",
    ):
        m_bad = dict(meta)
        m_bad[flag] = False
        g_bad = eval_step3_engineering_gate(main_rows, ext_rows, viewer, m_bad)
        assert not g_bad["step3_advance_gate_pass"], f"flag {flag}=False did not fail gate"
        assert g_bad["failed_checks"]

    # Viewer block failing fails gate.
    v_bad = {"all_passed": False, "checks": [{"name": "bad", "passed": False}]}
    assert not eval_step3_engineering_gate(main_rows, ext_rows, v_bad, meta)["step3_advance_gate_pass"]

    # Per-row corruption cases each must fail gate with specific per_row failure recorded.
    corruption_cases = []
    mr1 = copy.deepcopy(main_rows)
    next(r for r in mr1 if r["condition"] == "weight_only")["weights"]["edge_src_unchanged_bitwise"] = False
    corruption_cases.append(("wo_edge_changed", mr1, ext_rows))
    mr2 = copy.deepcopy(main_rows)
    next(r for r in mr2 if r["condition"] == "no_learning")["weights"]["s_ampa_unchanged_bitwise"] = False
    corruption_cases.append(("nl_weight_changed", mr2, ext_rows))
    mr3 = copy.deepcopy(main_rows)
    wps3 = next(r for r in mr3 if r["condition"] == "weight_plus_structure")
    wps3["structure"]["structural_history"][0]["candidates_evaluated"] = int(wps3["structural_cfg"]["max_candidates_per_update"]) + 1
    corruption_cases.append(("cand_cap_exceeded", mr3, ext_rows))
    mr4 = copy.deepcopy(main_rows)
    next(r for r in mr4 if r["condition"] == "weight_plus_structure")["resume_audit"]["all_bitwise_and_extra_equal"] = False
    corruption_cases.append(("resume_fail", mr4, ext_rows))
    mr5 = copy.deepcopy(main_rows)
    wps5 = next(r for r in mr5 if r["condition"] == "weight_plus_structure")
    wps5["structure"]["pruned_by_cause_total"]["prune_weak_strength"] += 1
    wps5["structure"]["cause_sums_match_totals"] = False
    corruption_cases.append(("cause_sum_mismatch", mr5, ext_rows))
    mr6 = copy.deepcopy(main_rows)
    next(r for r in mr6 if r["condition"] == "weight_only")["env"]["m_env_per_tick_sha256"] = "other_sha"
    corruption_cases.append(("menv_unpaired", mr6, ext_rows))
    mr7 = copy.deepcopy(main_rows)
    next(r for r in mr7 if r["condition"] == "weight_only")["env"]["rng_bg_state_sha_end"] = "diff_bg_sha"
    corruption_cases.append(("rng_bg_unpaired", mr7, ext_rows))
    mr8 = copy.deepcopy(main_rows)
    mr8.pop(0)  # missing one condition-seed row
    corruption_cases.append(("missing_row", mr8, ext_rows))

    for name, mr_bad, er_bad in corruption_cases:
        gb = eval_step3_engineering_gate(mr_bad, er_bad, viewer, meta)
        assert not gb["step3_advance_gate_pass"], f"corruption {name} did not fail gate"

    # Pure full assembly produces valid manifests, clean forbidden scan, and passing gate.
    run_meta = dict(meta)
    run_meta.update(
        {
            "smoke_mode": False, "is_official": True, "main_T_ticks": STEP3_MAIN_TICKS,
            "pool_wall_time_sec": 12.0, "raw_jsonl_sha256": "0" * 64, "step3_yaml_path": "configs/microcircuit/a3d_structural_4k.yaml",
        }
    )
    doc = assemble_step3_summary(main_rows + ext_rows, viewer, run_meta, True, "mock_assembly_sha")
    assert doc["step3_advance_gate_pass"] and not doc["step3_advance_gate_failed_checks"]
    assert doc["manifests_all_valid"] and doc["manifest_validation_errors"] == []
    assert _contains_forbidden(doc) is None
    assert doc["step3_gate_requires_wps_outperformance"] is False
    assert doc["r1_structural_birth_admission_used_as_evidence"] is False
    assert doc["assembly_provenance"]["no_simulation_rerun_in_assembly"] is True
    assert doc["condition_summaries"]["weight_plus_structure"]["n_seeds"] == 6
    assert len(doc["condition_summaries"]["weight_plus_structure"]["pruned_by_cause"]) == 8
    for m in doc["summary_manifests"]:
        validate_manifest(m)


# ------------------------------------------------------------------ official artifact integrity (post-assemble)


def test_step3_official_artifact_integrity():
    p = ROOT / "docs/data/mc_a3d_step3_rewiring.json"
    assert p.exists(), "committed Step 3 official artifact must exist"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["is_official"] is True
    assert doc["step3_advance_gate_pass"] is True
    assert doc["step3_advance_gate_failed_checks"] == []
    assert all(doc["step3_advance_gate_checks"].values())
    assert doc["step3_per_row_check_failures"] == {}
    assert doc["step3_gate_requires_wps_outperformance"] is False
    assert doc["r1_structural_birth_admission_used_as_evidence"] is False
    assert doc["e_experiments_run"] == 0 and doc["e_meta_training_runs_executed"] == 0
    assert doc["viewer_live_rewiring"]["all_passed"] is True
    assert doc["manifests_all_valid"] is True and doc["freeze_all_pins_ok"] is True
    for m in doc["summary_manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(doc) is None
    fz = verify_repo_freezes()
    assert fz["all_pins_ok"]
