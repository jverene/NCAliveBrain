from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_mc_r3_abc as r3
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.provenance import validate_manifest


def test_r3_cfg_validates_for_a_b_c():
    for arm in ("A", "B", "C"):
        cfg = r3.r3_cfg(arm, seed=3)
        cfg.validate()
    cfg_b = r3.r3_cfg("B", seed=3)
    assert cfg_b.input_diet.edge_hidden == 48
    assert cfg_b.input_diet.edge_layers == 2
    assert cfg_b.plasticity.learn_ds_gain == 0.5


def test_c_init_equals_a_bitwise():
    res = r3.check_c_init_equals_a_bitwise(seed=11, n_ticks=150)
    assert res["all_equal"] is True
    assert all(res["per_tensor"].values())


def test_supervised_state_view_matches_real_microcircuit_state():
    torch.set_num_threads(1)
    cfg = r3.r3_cfg("B", seed=19)
    eng = MicrocircuitEngine(cfg, B=4, device="cpu")
    rule = eng.rule
    g = torch.Generator().manual_seed(123)
    M = 96
    b_idx = torch.randint(0, 4, (M,), generator=g)
    e_pair = torch.randint(0, eng.E, (M,), generator=g)
    mat_p = torch.randn((M, eng.reg.n_edge), generator=g) * 0.2 + 0.5
    pre_p = (torch.rand(M, generator=g) < 0.3).to(torch.float32)
    post_p = (torch.rand(M, generator=g) < 0.2).to(torch.float32)

    eng.state.m_env = torch.tensor([0.0, 1.0, -1.0, 2.0], dtype=eng.state.dtype)
    ref = rule.compute_delta_pairs(eng.state, b_idx, e_pair, mat_p, pre_p, post_p, 0, 1.0)

    m_env_rows = eng.state.m_env[b_idx]
    is_exc_rows = eng.topo.edge_src_is_exc[e_pair]
    got = r3._predict_pairs_on_arrays(rule, mat_p, m_env_rows, is_exc_rows, pre_p, post_p, "cpu")
    assert torch.equal(ref, got)


def test_tiny_B_distillation_and_calibration_smoke(tmp_path: Path):
    torch.set_num_threads(2)
    work_dir = tmp_path / "r3"
    work_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(2):
        c = r3.collect_worker({"seed": 200 + i * 13, "B": 4, "T_ms": 120, "max_samples": 3000})
        p = work_dir / f"tr_{i}.pt"
        torch.save({"ds": c["ds"], "edge_names": c["edge_names"], "cfg_dict": c["cfg_dict"]}, p)
        files.append(str(p))

    b_res = r3.train_b_distillation(files, work_dir, n_steps=4, batch_size=128, lr=1e-3)
    assert Path(b_res["ckpt_path"]).exists()
    validate_manifest(b_res["manifest"])
    assert b_res["manifest"]["mechanism_origin"] == "distilled_from_teacher"
    assert "strengths" in b_res["val_eval"]["groups"]
    assert b_res["train_eval"]["normalized_mse_by_channel_std"] > 0

    cal = r3.run_calibration_comparison(
        work_dir, t_cal_ms=240.0, bptt_horizon_ms=240.0,
        wall_budget_sec=60.0, cem_pop=3, cem_elites=1, cem_max_iters=2, grad_max_steps=2,
        seed=91, num_cells=96,
    )
    validate_manifest(cal["manifest"])
    assert cal["CEM_on_A_scalars"]["n_params_optimized"] == 3
    assert len(cal["CEM_on_A_scalars"]["curve"]) == 2
    assert len(cal["gradient_on_B_surrogate"]["curve"]) == 2
    assert cal["CEM_on_A_scalars"]["n_params_optimized"] < cal["gradient_on_B_surrogate"]["n_params_optimized"]
    assert set(cal["CEM_on_A_scalars"]["times_to_thresholds_wall_sec"].keys()) == {"10.0", "1.0", "0.1", "0.01"}
    assert len(cal["gradient_on_B_surrogate"]["holdout_losses"]) == 2
    assert r3.render_r3_markdown({"differentiability_calibration": cal})
