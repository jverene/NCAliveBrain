from __future__ import annotations

from pathlib import Path

import pytest

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.ladder_budget import (
    PURPOSE_PRIMARY,
    PURPOSE_REPA,
    PURPOSE_SEARCH,
    assert_within_caps,
    complete_ladder_run,
    counts_by_purpose,
    freeze_rung_primary,
    init_ladder_budget,
    load_ladder_budget,
    register_ladder_runs_batch,
    retry_ladder_entries,
)


def _meta_cfg(rung_seed: int = 41):
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=rung_seed, overrides={
        "graph": {"num_cells": 2},
        "task": {"period_ms": 120.0},
    })
    meta = {
        "K_latent": cfg.input_diet.K_latent, "learn_log_tau": True, "edge_hidden": 32, "edge_layers": 2,
        "K_trials_in_win": 2, "lr": 3e-3, "w_task": 1.0, "w_rate": 0.05, "w_energy": 0.01,
    }
    return meta, cfg.to_dict()


@pytest.fixture()
def bpath(tmp_path: Path) -> Path:
    p = tmp_path / "ladder_budget.json"
    micro = tmp_path / "micro_budget.json"
    micro.write_text("{}", encoding="utf-8")
    init_ladder_budget(p, micro, "docs/LADDER_PREREGISTRATION.md")
    meta, cd = _meta_cfg(41)
    freeze_rung_primary(p, "P0", meta, cd, {"ladder_pass": True, "l0_pass": True, "l1_pass": True}, "docs/LADDER_PREREGISTRATION.md")
    return p


def _spec(rung: str, seed: int, purpose: str, meta, cd, label: str):
    cd = dict(cd)
    cd["seed"] = int(seed)
    return {
        "rung": rung, "purpose": purpose, "label": label, "arm": "REP-A" if purpose == PURPOSE_REPA else "E-strict",
        "meta": meta, "cfg_dict": cd, "pre_registration_ref": "docs/LADDER_PREREGISTRATION.md",
        "allowed_axis_overrides": [],
        "distill_params": {"n_distill_updates": 100} if purpose == PURPOSE_REPA else None,
    }


def test_freeze_requires_ladder_pass_and_immutable(tmp_path: Path):
    p = tmp_path / "b.json"
    m = tmp_path / "m.json"
    m.write_text("{}", encoding="utf-8")
    init_ladder_budget(p, m, "docs/LADDER_PREREGISTRATION.md")
    meta, cd = _meta_cfg(41)
    with pytest.raises(RuntimeError):
        freeze_rung_primary(p, "P0", meta, cd, {"ladder_pass": False, "l0_pass": True, "l1_pass": False}, "docs/LADDER_PREREGISTRATION.md")
    h1 = freeze_rung_primary(p, "P0", meta, cd, {"ladder_pass": True, "l0_pass": True, "l1_pass": True}, "docs/LADDER_PREREGISTRATION.md")
    h2 = freeze_rung_primary(p, "P0", meta, cd, {"ladder_pass": True, "l0_pass": True, "l1_pass": True}, "docs/LADDER_PREREGISTRATION.md")
    assert h1 == h2
    meta2 = dict(meta, lr=1e-3)
    with pytest.raises(RuntimeError):
        freeze_rung_primary(p, "P0", meta2, cd, {"ladder_pass": True, "l0_pass": True, "l1_pass": True}, "docs/LADDER_PREREGISTRATION.md")


def test_primary_exact_snapshot_caps_and_no_duplicate_seed(bpath: Path):
    meta, cd = _meta_cfg(41)
    meta_bad = dict(meta, lr=0.01)
    with pytest.raises(ValueError, match="diff vs frozen"):
        register_ladder_runs_batch(bpath, [_spec("P0", 41, PURPOSE_PRIMARY, meta_bad, cd, "p0_41_changed")])
    with pytest.raises(ValueError, match="not in pre-registered primary_seeds"):
        register_ladder_runs_batch(bpath, [_spec("P0", 999, PURPOSE_PRIMARY, meta, cd, "p0_999")])
    specs = [_spec("P0", s, PURPOSE_PRIMARY, meta, cd, f"p0_{s}") for s in range(41, 49)]
    ids = register_ladder_runs_batch(bpath, specs)
    assert len(ids) == 8
    with pytest.raises(ValueError, match="duplicate"):
        register_ladder_runs_batch(bpath, [_spec("P0", 41, PURPOSE_PRIMARY, meta, cd, "p0_41_again")])
    d = load_ladder_budget(bpath)
    assert_within_caps(d)
    assert counts_by_purpose(d)[PURPOSE_PRIMARY] == 8


def test_search_whitelist_anti_rescue_and_task_ladder_gate(bpath: Path):
    meta, cd = _meta_cfg(41)
    # anti-rescue token rejected
    cd_r = dict(cd)
    cd_r["task"] = dict(cd["task"], reward_delay_ms=50.0)
    spec = _spec("P0", 101, PURPOSE_SEARCH, meta, cd_r, "s_task")
    with pytest.raises(ValueError, match="ladder_verified_for_task"):
        register_ladder_runs_batch(bpath, [spec])
    # edge_hidden not in search whitelist
    cd_e = dict(cd)
    cd_e["input_diet"] = dict(cd["input_diet"], edge_hidden=64)
    meta_e = dict(meta, edge_hidden=64)
    with pytest.raises(ValueError, match="whitelist"):
        register_ladder_runs_batch(bpath, [_spec("P0", 102, PURPOSE_SEARCH, meta_e, cd_e, "s_w")])
    # forbidden token path via pre_trace input group change rejected by diet validator first
    cd_t = dict(cd)
    cd_t["input_diet"] = dict(cd["input_diet"], allowed_groups=list(cd["input_diet"]["allowed_groups"]) + ["pre_trace"])
    with pytest.raises(ValueError):
        register_ladder_runs_batch(bpath, [_spec("P0", 103, PURPOSE_SEARCH, meta, cd_t, "s_diet")])
    # valid search run registered, counts toward search cap, never deleted on failure
    meta_ok = dict(meta, w_energy=0.02)
    ok_id = register_ladder_runs_batch(bpath, [_spec("P0", 104, PURPOSE_SEARCH, meta_ok, cd, "s_ok")])[0]
    complete_ladder_run(bpath, ok_id, "failed", {"error": "test failure"})
    d = load_ladder_budget(bpath)
    assert counts_by_purpose(d)[PURPOSE_SEARCH] == 1
    assert d["runs"][-1]["status"] == "failed"


def test_repa_requires_arm_and_same_network_flat_snapshot(bpath: Path):
    meta, cd = _meta_cfg(41)
    bad = _spec("P0", 41, PURPOSE_REPA, meta, cd, "repa_bad_arm")
    bad["arm"] = "E-strict"
    with pytest.raises(ValueError, match="REP-A"):
        register_ladder_runs_batch(bpath, [bad])
    ok = _spec("P0", 41, PURPOSE_REPA, meta, cd, "repa_ok")
    rid = register_ladder_runs_batch(bpath, [ok])[0]
    # retry identical snapshot works, changed snapshot rejected
    retry_ladder_entries(bpath, [rid], [ok])
    meta2 = dict(meta, lr=0.01)
    with pytest.raises(ValueError):
        retry_ladder_entries(bpath, [rid], [_spec("P0", 41, PURPOSE_REPA, meta2, cd, "repa_ok")])


def test_repa_frozen_distill_params_enforced_and_micro_budget_tamper_blocked(tmp_path: Path):
    import json
    micro = tmp_path / "micro.json"
    micro.write_text('{"runs": []}', encoding="utf-8")
    bp = tmp_path / "lb.json"
    init_ladder_budget(bp, micro, "docs/LADDER_PREREGISTRATION.md")
    meta, cd = _meta_cfg(41)
    dp = {"n_distill_updates": 120, "lr": 0.003}
    freeze_rung_primary(
        bp, "P0", meta, cd, {"ladder_pass": True, "l0_pass": True, "l1_pass": True},
        "docs/LADDER_PREREGISTRATION.md", distill_params=dp,
    )
    s_ok = _spec("P0", 41, PURPOSE_REPA, meta, cd, "repa_dp_ok")
    s_ok["distill_params"] = dict(dp)
    register_ladder_runs_batch(bp, [s_ok])

    s_bad_dp = _spec("P0", 42, PURPOSE_REPA, meta, cd, "repa_dp_bad")
    s_bad_dp["distill_params"] = {"n_distill_updates": 121, "lr": 0.003}
    with pytest.raises(ValueError, match="distill_params differ"):
        register_ladder_runs_batch(bp, [s_bad_dp])

    s_bad_seed = _spec("P0", 999, PURPOSE_REPA, meta, cd, "repa_seed_bad")
    s_bad_seed["distill_params"] = dict(dp)
    with pytest.raises(ValueError, match="rep_a_seeds"):
        register_ladder_runs_batch(bp, [s_bad_seed])

    # tamper frozen microcircuit budget on disk -> refuse registration
    micro.write_text('{"runs": [1]}', encoding="utf-8")
    meta2 = dict(meta)
    meta2["w_rate"] = 0.06
    s_search = _spec("P0", 501, PURPOSE_SEARCH, meta2, cd, "search_tamper")
    with pytest.raises(RuntimeError, match="frozen microcircuit E budget file changed"):
        register_ladder_runs_batch(bp, [s_search])
