from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_mc_r4_calibration as r4


def test_json_safe_handles_inf_nan_strict_dumps():
    obj = {"a": float("inf"), "b": [float("nan"), 1.5, float("-inf")], "c": "ok"}
    safe = r4._json_safe(obj)
    assert safe["a"] is None and safe["b"][0] is None and safe["b"][2] is None
    assert json.dumps(safe, allow_nan=False)


def test_verify_prereg_committed_passes_when_committed_and_rejects_dirty(tmp_path: Path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    f = tmp_path / "prereg.json"
    f.write_text('{"x": 1}\n')
    subprocess.run(["git", "add", "prereg.json"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=T", "-c", "user.email=t@t", "commit", "-q", "-m", "prereg"], cwd=tmp_path, check=True)
    info = r4.verify_prereg_committed(f, tmp_path)
    assert info["matches_head_blob"] is True
    f.write_text('{"x": 2}\n')
    with pytest.raises(SystemExit):
        r4.verify_prereg_committed(f, tmp_path)


def test_build_sim_jobs_and_end_to_end_model_gcamp_summary_smoke():
    loc_conds = [{"ori": 0.0, "tf": 1.0}, {"ori": 90.0, "tf": 4.0}]
    pr_min = {
        "protocol": {
            "t_spont_ms": 4000.0, "trial_period_ms": 1200.0, "grating_on_ms": 1100.0,
            "response_offset_ms": 150.0, "resp_frames_primary": 28, "n_sub": 20,
            "n_cells_model": 80, "mean_in_degree_model": 20.0, "model_seed_cem": 42,
            "roi_sub_seed": 2024, "lgn_pref_seed": 1234, "model_loco_gain_mult": 1.25,
            "cal_tf_hz": 2.0, "heldout_tfs_hz": [1.0, 4.0], "cal_trial_ori_order": r4.CAL_TRIAL_ORI_ORDER,
        },
        "obs_cfg": {"peak_dff_per_spike": 0.2, "f0_photons": None, "read_noise_dff": 0.0, "obs_seed": 777},
        "nwb_files": [{"measured_frame_hz": 30.0}],
        "real_locomotion": {
            "by_threshold_cm_s": {
                "2.0": {"conditions_used": loc_conds, "n_stat_per_cond_drawn": 1}
            }
        },
    }
    sim_cal, sim_stat, sim_loc = r4.build_sim_jobs_from_protocol(pr_min)
    assert len(sim_cal["groups"]) == 1 and len(sim_cal["groups"][0]["trials"]) == 8
    assert len(sim_stat["groups"]) == 1 + 2
    assert len(sim_loc["groups"]) == 3
    assert len(sim_loc["groups"][0]["trials"]) == len(sim_loc["groups"][1]["trials"])

    # End-to-end tiny V1 laminar plant -> spikes on L23E sub -> external GCaMP -> summaries
    j = dict(sim_cal)
    j.update({
        "n_cells": 80, "mean_in_degree": 20.0, "n_sub": 12, "num_threads": 1,
        "t_spont_ms": 1200.0, "trial_period_ms": 300.0, "grating_on_ms": 280.0,
        "response_offset_ms": 30.0, "resp_frames_model": 4,
    })
    j["groups"] = [{"name": "cal", "trials": [[0.0, 2.0], [90.0, 2.0]], "gain_mult": 1.0}]
    out = r4.simulate_model_groups(r4.R4_START_THETA, j)
    assert out["finite"] is True
    assert "cal" in out["by_group"]
    assert len(out["by_group"]["cal"]["summary_vec"]) == 6
    assert out["mean_E_rate_hz_full"] >= 0.0
    loss = r4.cal_loss_from_model_out(out, [0.05] * 6, [0.02] * 6)
    assert math.isfinite(loss) and loss < 1e11


def test_spread_and_norm_helpers():
    ths = [
        {"background.ext_e_hz": 5000.0, "background.q_bg_e": 0.02, "background.q_bg_i": 0.02, "graph.init_s_ampa_mean": 1.0, "sens_drive_gain": 1.0},
        {"background.ext_e_hz": 6000.0, "background.q_bg_e": 0.03, "background.q_bg_i": 0.02, "graph.init_s_ampa_mean": 1.0, "sens_drive_gain": 1.0},
    ]
    sp = r4._parameter_spread_block(ths)
    assert sp["background.ext_e_hz"]["n"] == 2
    assert sp["background.ext_e_hz"]["std"] > 0
    mse = r4._norm_mse([1.0, 2.0], [1.0, 2.0], [0.5, 0.5])
    assert mse == 0.0
