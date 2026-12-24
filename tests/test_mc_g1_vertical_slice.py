"""Fast live tests for G1 evaluation probes and G1 gate worker pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import (
    bitwise_state_equal,
    canonical_snapshot,
    canonical_unchanged,
    o_window_features,
    probe_frozen_clone,
    sign_test_p_one_sided,
)
from ncalive_brain.microcircuit.tasks import create_task_for_engine

import run_mc_g1_gate as g1


def _small_task_engine(n: int = 120, seed: int = 5) -> MicrocircuitEngine:
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=seed,
        overrides={
            "graph": {"num_cells": n, "mean_in_degree": 15},
            "task": {
                "name": "delayed_reward_cue",
                "period_ms": 300.0,
                "sensory_delay_ms": 5.0,
                "cue_duration_ms": 20.0,
                "reward_delay_ms": 60.0,
                "reward_duration_ms": 10.0,
                "sensory_cells_per_cue": 8,
                "readout_cells_per_group": 10,
                "reversible": False,
            },
        },
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.plasticity_enabled = False
    eng.rule.set_frozen(True)
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    return eng


def test_probe_frozen_clone_leaves_canonical_bitwise_and_is_deterministic():
    eng = _small_task_engine()
    with torch.no_grad():
        eng.step(50)
    eng.plasticity_enabled = True  # canonical may even have plasticity enabled; probe must still clone+freeze
    snap = canonical_snapshot(eng)
    p1 = probe_frozen_clone(eng, n_trials=4, stream_seed=777)
    p2 = probe_frozen_clone(eng, n_trials=4, stream_seed=777)
    checks = canonical_unchanged(eng, snap)
    assert all(checks.values()), f"canonical mutated by probe: {checks}"
    assert np.array_equal(p1["bins"], p2["bins"])
    assert np.array_equal(p1["y_target"], p2["y_target"])
    assert p1["phase_origin_tick"] == 50
    assert p1["bins"].shape == (4, 6, eng.N)
    assert set(np.unique(p1["y_target"])).issubset({0, 1})
    assert p1["anticip_window_ticks"][1] == eng.task.out_start_ticks

    f = o_window_features(p1, pool_ids=np.arange(10))
    assert f["o_preout_bins"].shape[0] == 4
    assert f["o_anticip_bins"].shape[0] == 4
    assert f["pop_preout_bins"].shape[1] == 6 * 10


def test_level1_worker_quick_end_to_end_pairing_and_bitwise_checkpoint():
    ov = g1.make_overrides(
        graph_extra={"num_cells": 96, "mean_in_degree": 12},
        task_extra={
            "period_ms": 300.0,
            "sensory_delay_ms": 5.0,
            "cue_duration_ms": 20.0,
            "reward_delay_ms": 60.0,
            "reward_duration_ms": 10.0,
            "sensory_cells_per_cue": 8,
            "readout_cells_per_group": 10,
        },
    )
    job = {
        "seed": 17,
        "overrides": ov,
        "mech_lr": 0.1,
        "mech_tau_elig_ms": 120.0,
        "n_acq_trials": 8,
        "n_probe_fit_trials": 6,
        "n_probe_test_trials": 8,
        "check_ckpt": True,
    }
    r = g1.level1_worker(job)
    assert all(r["initial_paired_bitwise_equal"].values())
    assert r["nl_weights_untouched_bitwise"] is True
    assert r["canonical_weights_unchanged_by_probes"] is True
    assert r["nonfinite_checks_failed"] == 0
    assert r["ckpt_bitwise"]["checked"] and r["ckpt_bitwise"]["all_bitwise"]
    assert len(r["acq_curve"]) == 6
    assert r["probe_777"]["anticip_window_ticks"][1] == 85
    assert isinstance(r["probe_777"]["gain_anticip_diff_hz"], float)
    json.dumps(r, allow_nan=False)


def test_plant_candidate_worker_strict_json_and_bounds():
    common = {"num_cells": 200, "mean_in_degree": 20.0, "seed": 3, "measure_ms": 300, "warmup_ms": 80, "target_e_rate_hz": 4.0}
    p = {"ext_e_hz": 6200.0, "ext_i_hz": 3600.0, "q_bg_e": 0.028, "q_bg_i": 0.018}
    r = g1.plant_candidate_worker((-1, p, common))
    assert np.isfinite(r["e_rate_hz"]) and r["e_rate_hz"] >= 0.0
    assert r["e_rate_hz"] == float(r["e_rate_hz"])
    json.dumps(r, allow_nan=False)


def test_bitwise_state_equal_and_sign_test_math():
    e1 = _small_task_engine(n=40, seed=2)
    e2 = _small_task_engine(n=40, seed=2)
    assert all(bitwise_state_equal(e1, e2).values())
    with torch.no_grad():
        e2.step(1)
    assert not all(bitwise_state_equal(e1, e2).values())
    assert abs(sign_test_p_one_sided(8, 8) - (1.0 / 256.0)) < 1e-15
    assert sign_test_p_one_sided(0, 0) == 1.0
    from ncalive_brain.microcircuit.evaluation import paired_permutation_p_one_sided
    assert abs(paired_permutation_p_one_sided([1.0] * 8) - (1.0 / 256.0)) < 1e-15
    assert paired_permutation_p_one_sided([0.0] * 8) == 1.0
    assert paired_permutation_p_one_sided([-1.0] * 8) == 1.0


def test_committed_g1_gate_artifacts_pass_all_requirements():
    from ncalive_brain.microcircuit.provenance import validate_manifest

    gate_path = ROOT / "docs" / "data" / "mc_g1_gate.json"
    plant_path = ROOT / "docs" / "data" / "mc_g1_plant_sweep.json"
    assert gate_path.exists() and plant_path.exists()
    s = json.loads(gate_path.read_text())
    assert s["gate_passed"] is True
    assert len(s["seeds"]) >= 5 and len(set(s["seeds"])) == len(s["seeds"])
    assert s["l0"]["l0_gate_pass"] is True and s["l0"]["n_seeds_individually_passing_l0"] == len(s["seeds"])
    assert s["l1"]["l1_gate_pass"] is True
    assert s["l1"]["paired_permutation_p_one_sided"] < 0.05
    assert s["l1"]["nl_weights_untouched_all_seeds"] is True
    assert s["l1"]["ckpt_bitwise_all_checked"] is True
    assert s["closed_loop_and_invariants"]["stability_pass"] is True
    assert all(s["closed_loop_and_invariants"]["canonical_unchanged_checks"].values())
    for m in s["manifests"]:
        validate_manifest(m)

    p = json.loads(plant_path.read_text())
    assert p["chosen_passes_multiseed_open_loop"] is True
    assert p["n_candidates_passing_slice_gate"] >= 1
    for r in p["chosen_multiseed_verification"]:
        assert r["slice_gate_pass"] is True
