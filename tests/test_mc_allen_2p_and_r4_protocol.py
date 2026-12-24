from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.allen_2p import (
    STANDARD_ORIS_DEG,
    SUMMARY_NAMES,
    baseline_normalize_dff,
    build_eligible_pools,
    compute_locomotion_metrics_from_windows,
    compute_real_stationary_reference,
    compute_summary_from_windows,
    extract_allen_session,
    mean_pairwise_corr,
)
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.r4_protocol import (
    OrientationGratingTask,
    R4_PARAM_BOUNDS,
    R4_PARAM_NAMES,
    R4_START_THETA,
    ori_kernel_deg,
)


def test_summary_stats_bounds_and_tuning_sensitivity():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(800, 12))
    wins = [(300 + 40 * k, 320 + 40 * k) for k in range(8)]
    by_ori = {float(o): [wins[i]] for i, o in enumerate(STANDARD_ORIS_DEG)}
    d = compute_summary_from_windows(a, [(0, 200)], wins, by_ori)
    assert set(SUMMARY_NAMES).issubset(d.keys())
    assert len(d["vector"]) == 6
    assert np.all(np.isfinite(d["vector"]))
    assert 0.0 <= d["gosi_mean"] <= 1.0
    assert -1.0 <= d["pairwise_corr_spont"] <= 1.0

    # Flat orientation responses -> gOSI near 0; sharply tuned responses -> high gOSI
    T = 400
    flat = np.zeros((T, 4))
    tuned = np.zeros((T, 4))
    for i, o in enumerate(STANDARD_ORIS_DEG):
        w0 = 40 + 30 * i
        flat[w0 : w0 + 20] = 1.0
        # Only ori=0 strongly activates
        tuned[w0 : w0 + 20] = 5.0 if o == 0.0 else 0.05
    sp_w = [(0, 30)]
    wins2 = [(40 + 30 * i, 60 + 30 * i) for i in range(8)]
    bo = {float(o): [wins2[i]] for i, o in enumerate(STANDARD_ORIS_DEG)}
    df = compute_summary_from_windows(flat, sp_w, wins2, bo)
    dt = compute_summary_from_windows(tuned, sp_w, wins2, bo)
    assert dt["gosi_mean"] > df["gosi_mean"] + 0.4


def test_baseline_norm_and_constant_columns_corr_safe_and_locomotion_windows():
    a = np.ones((200, 4)) * 3.0
    bn = baseline_normalize_dff(a, [(0, 50)])
    assert np.allclose(bn[:50], 0.0)
    assert mean_pairwise_corr(bn[:50]) == 0.0

    rng = np.random.default_rng(5)
    r = rng.normal(size=(300, 6))
    lm = compute_locomotion_metrics_from_windows(r, [(0, 40), (60, 100)], [(120, 160), (180, 220)])
    assert lm["valid"] is True
    assert lm["n_stat_windows"] == 2 and lm["n_loc_windows"] == 2
    assert -1.0 <= lm["mi_dff"] <= 1.0


def test_ori_kernel_symmetry_and_laminar_task_bitwise_resume():
    prefs = np.array([10.0, 100.0])
    k0 = ori_kernel_deg(prefs, 10.0, 25.0)
    assert abs(k0[0] - 1.0) < 1e-12
    kp = ori_kernel_deg(prefs, 30.0, 25.0)
    km = ori_kernel_deg(prefs, -10.0, 25.0)
    assert abs(kp[0] - km[0]) < 1e-12
    k60 = ori_kernel_deg(prefs, 70.0, 25.0)
    assert k0[0] > kp[0] > k60[0]

    cfg = MicrocircuitConfig.for_arm("A", seed=17, overrides={"graph": {"substrate": "v1_laminar", "num_cells": 80, "mean_in_degree": 20.0}, "plasticity": {"plasticity_enabled": False}})
    e1 = MicrocircuitEngine(cfg, B=1, device="cpu")
    e1.plasticity_enabled = False
    pheno = e1.topo.phenotype_cell
    is_exc = (pheno["is_exc"] > 0.5) if isinstance(pheno["is_exc"], np.ndarray) else (pheno["is_exc"] > 0.5).numpy()
    c_l4 = (pheno["c_L4"] > 0.5) if isinstance(pheno["c_L4"], np.ndarray) else (pheno["c_L4"] > 0.5).numpy()
    l4e = (is_exc & c_l4).astype(np.float64)

    trials = [
        {"orientation_deg": 0.0, "temporal_frequency_hz": 2.0},
        {"orientation_deg": 90.0, "temporal_frequency_hz": 4.0},
        {"orientation_deg": 45.0, "temporal_frequency_hz": 8.0},
    ]
    t1 = OrientationGratingTask(e1.N, l4e, t_spont_ms=20.0, trials=trials, trial_period_ms=30.0, grating_on_ms=28.0, sens_gain=1.3)
    e1.set_task(t1)
    with torch.no_grad():
        for _ in range(25):
            e1.step_one()
        sd = e1.state_dict()
        spk_a = []
        sens_a = []
        for _ in range(40):
            spk_a.append(e1.step_one()[0].clone())
            sens_a.append(e1.last_sensory_drive[0].clone())

    e2 = MicrocircuitEngine(cfg, B=1, device="cpu")
    e2.set_task(OrientationGratingTask(e2.N, l4e, t_spont_ms=20.0, trials=trials, trial_period_ms=30.0, grating_on_ms=28.0, sens_gain=1.3))
    e2.load_state_dict(sd)
    e2.plasticity_enabled = False
    spk_b, sens_b = [], []
    with torch.no_grad():
        for _ in range(40):
            spk_b.append(e2.step_one()[0].clone())
            sens_b.append(e2.last_sensory_drive[0].clone())

    assert torch.equal(torch.stack(spk_a), torch.stack(spk_b))
    assert torch.equal(torch.stack(sens_a), torch.stack(sens_b))
    assert torch.stack(sens_a).abs().sum() > 0


def test_task_knobs_constants_valid():
    assert len(R4_PARAM_NAMES) == 5
    for k in R4_PARAM_NAMES:
        lo, hi = R4_PARAM_BOUNDS[k]
        assert lo > 0 and hi > lo
        assert lo <= R4_START_THETA[k] <= hi


def test_real_nwb_extraction_and_small_reference_smoke_if_downloaded():
    p = Path("data/allen_v2p/nwb/Exc6f_NWB_516878322_exp504637623_spec497589976_d175.nwb")
    if not p.exists():
        pytest.skip("local downloaded Allen NWB not present on this machine")
    s = extract_allen_session(p)
    assert s["indicator"] == "GCaMP6f"
    assert s["location"] == "VISp"
    assert s["n_rois"] >= 150
    assert s["n_frames"] > 50000
    assert len(s["spont_windows"]) >= 1
    assert len(s["sweeps"]) > 500
    assert s["frame_mapping"]["mapping_median_abs_err_s"] < 0.1
    pools, pinfo = build_eligible_pools(s, 20)
    for o in STANDARD_ORIS_DEG:
        assert len(pools.get((o, 2.0), [])) >= 2
    ref = compute_real_stationary_reference(
        s, t_spont_ms=4000.0, resp_frames_model=20, cal_tf_hz=2.0,
        heldout_tfs=[1.0, 4.0], n_draws=2, n_sub=20,
    )
    assert np.all(np.isfinite(ref["target_mean_vec"]))
    assert len(ref["fit_scales_vec"]) == len(SUMMARY_NAMES)
