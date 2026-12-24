from __future__ import annotations

import json
from pathlib import Path

import pytest

from ncalive_brain.microcircuit.config import MicrocircuitConfig, STRICT_E_GROUPS
from ncalive_brain.microcircuit.diagnostic_budget import (
    DEFAULT_BUDGET_CAP,
    complete_e_strict_run,
    diagnostic_search_count,
    freeze_primary_config,
    init_budget,
    load_budget,
    register_e_strict_run,
    register_e_strict_runs_batch,
)


def _base_meta_cfg():
    meta = {
        "B": 8, "K_trials_in_win": 2, "n_meta_updates": 80, "lr": 3e-3,
        "surrogate_temp": 2.0, "w_task": 1.0, "w_rate": 0.05, "w_energy": 0.01,
        "min_hz": 1.0, "max_hz": 30.0, "tgt_high_hz": 13.0, "tgt_low_hz": 4.0,
        "max_grad_norm": 5.0, "edge_hidden": 32, "edge_layers": 2, "K_latent": 8,
        "learn_log_tau": True, "num_threads_per_worker": 1, "loss_mode": "segment_rate",
    }
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=101)
    cfg.graph.num_cells = 256
    cfg.graph.mean_in_degree = 32.0
    cfg.plasticity.plasticity_interval_ticks = 5
    cfg_dict = cfg.to_dict()
    cfg_dict["task"]["period_ms"] = 200.0
    cfg_dict["task"]["reward_delay_ms"] = 65.0
    cfg_dict["task"]["cue_amplitude"] = 3.0
    cfg_dict["task"]["readout_tonic_conductance"] = 0.005
    return meta, cfg_dict


def _spec(label: str, meta_over=None, cfg_mut=None, purpose="diagnostic_search", **kw):
    meta, cfg_dict = _base_meta_cfg()
    if meta_over:
        meta.update(meta_over)
    if cfg_mut:
        cfg_mut(cfg_dict)
    spec = {"label": label, "meta": meta, "cfg_dict": cfg_dict, "purpose": purpose}
    spec.update(kw)
    return spec


def test_budget_cap_20_atomic_batch_and_failed_runs_stay_counted(tmp_path: Path):
    p = tmp_path / "budget.json"
    meta, cfg_dict = _base_meta_cfg()
    hist = [{"label": f"hist_{i}", "status": "completed_historical"} for i in range(6)]
    doc = init_budget(p, meta, cfg_dict, hist, cap=DEFAULT_BUDGET_CAP)
    assert doc["cap"] == 20
    assert diagnostic_search_count(doc) == 6

    specs = [_spec(f"s{i}", meta_over={"lr": 1e-3 * (i + 1)}) for i in range(14)]
    ids = register_e_strict_runs_batch(p, specs)
    assert len(ids) == 14
    assert diagnostic_search_count(load_budget(p)) == 20

    before = load_budget(p)["runs"]
    over_batch = [
        _spec("over1", meta_over={"w_task": 2.0}),
        _spec("over2", meta_over={"w_task": 3.0}),
    ]
    with pytest.raises(RuntimeError, match="exceed budget"):
        register_e_strict_runs_batch(p, over_batch)
    assert len(load_budget(p)["runs"]) == len(before)

    complete_e_strict_run(p, ids[-1], "failed_or_aborted", {"error": "simulated failure", "still_counted_against_budget": True})
    doc_after = load_budget(p)
    assert diagnostic_search_count(doc_after) == 20
    failed = [r for r in doc_after["runs"] if r["entry_id"] == ids[-1]][0]
    assert failed["status"] == "failed_or_aborted"


def test_anti_rescue_diet_and_knob_whitelists_and_ladder_requirement(tmp_path: Path):
    p = tmp_path / "budget.json"
    meta, cfg_dict = _base_meta_cfg()
    init_budget(p, meta, cfg_dict, [], cap=20)

    s_diet = _spec("", cfg_mut=lambda c: c["input_diet"].__setitem__("allowed_groups", list(STRICT_E_GROUPS) + ["pre_rate"]))
    with pytest.raises(ValueError, match="allowed_groups"):
        register_e_strict_run(p, "bad_diet", s_diet["cfg_dict"], s_diet["meta"])

    s_tr = _spec("", cfg_mut=lambda c: c["channels"].__setitem__("mech_edge_traces", True))
    with pytest.raises(ValueError, match="mech_edge_traces"):
        register_e_strict_run(p, "bad_traces", s_tr["cfg_dict"], s_tr["meta"])

    s_aplus = _spec("", cfg_mut=lambda c: c["plasticity"].__setitem__("mech_a_plus", 2.5))
    with pytest.raises(ValueError, match="anti-rescue|whitelist"):
        register_e_strict_run(p, "smuggle_a_plus", s_aplus["cfg_dict"], s_aplus["meta"])

    s_mlr = _spec("", cfg_mut=lambda c: c["plasticity"].__setitem__("mech_lr", 0.5))
    with pytest.raises(ValueError, match="anti-rescue|whitelist"):
        register_e_strict_run(p, "smuggle_mech_lr", s_mlr["cfg_dict"], s_mlr["meta"])

    s_delay = _spec("", cfg_mut=lambda c: c["task"].__setitem__("reward_delay_ms", 90.0))
    with pytest.raises(ValueError, match="re-verified"):
        register_e_strict_run(p, "delay_no_ladder", s_delay["cfg_dict"], s_delay["meta"])
    eid = register_e_strict_run(p, "delay_with_ladder", s_delay["cfg_dict"], s_delay["meta"], ladder_verified_for_task=True)
    assert eid == 1

    edge_h = _spec("", meta_over={"edge_hidden": 64})
    with pytest.raises(ValueError, match="whitelist"):
        register_e_strict_run(p, "arch_not_diag_knob", edge_h["cfg_dict"], edge_h["meta"])


def test_freeze_primary_and_preregistered_convergence_axis_guard(tmp_path: Path):
    p = tmp_path / "budget.json"
    meta, cfg_dict = _base_meta_cfg()
    init_budget(p, meta, cfg_dict, [], cap=20)
    p_meta = dict(meta)
    p_meta.update({"lr": 5e-3, "w_energy": 2.0})
    p_cfg = json.loads(json.dumps(cfg_dict))
    freeze_primary_config(p, p_meta, p_cfg)
    with pytest.raises(RuntimeError, match="already frozen"):
        freeze_primary_config(p, meta, cfg_dict)

    ok_spec = _spec("conv_1", meta_over={"lr": 5e-3, "w_energy": 2.0}, purpose="preregistered_convergence", pre_registration_ref="D38:test")
    register_e_strict_runs_batch(p, [ok_spec])

    bad_spec = _spec("conv_bad", meta_over={"lr": 7e-3, "w_energy": 2.0}, purpose="preregistered_convergence", pre_registration_ref="D38:test")
    with pytest.raises(ValueError, match="allowed_axis_overrides"):
        register_e_strict_runs_batch(p, [bad_spec])

    arch_spec = _spec("conv_arch", meta_over={"lr": 5e-3, "w_energy": 2.0, "edge_hidden": 64}, purpose="preregistered_convergence", pre_registration_ref="D38:test")
    with pytest.raises(ValueError, match="allowed_axis_overrides"):
        register_e_strict_runs_batch(p, [arch_spec])
    arch_spec_ok = _spec(
        "conv_arch_ok", meta_over={"lr": 5e-3, "w_energy": 2.0, "edge_hidden": 64},
        cfg_mut=lambda c: c["input_diet"].__setitem__("edge_hidden", 64),
        purpose="preregistered_convergence", pre_registration_ref="D38:test",
        allowed_axis_overrides=["meta.edge_hidden", "cfg.input_diet.edge_hidden"],
    )
    register_e_strict_runs_batch(p, [arch_spec_ok])

    doc = load_budget(p)
    assert diagnostic_search_count(doc) == 0
    assert len(doc["runs"]) == 2


def test_committed_budget_ledger_and_batchA_record_integrity():
    from ncalive_brain.microcircuit.diagnostic_budget import _validate_flat_changes, flat_sha256
    from ncalive_brain.microcircuit.provenance import validate_manifest, _contains_forbidden

    root = Path(__file__).resolve().parent.parent
    b = json.loads((root / "docs" / "data" / "mc_e_diagnostic_budget.json").read_text())
    assert b["cap"] == 20
    assert diagnostic_search_count(b) <= 20
    assert len(b["runs"]) >= 6
    ids = [r["entry_id"] for r in b["runs"]]
    assert len(ids) == len(set(ids))
    for r in b["runs"]:
        if r.get("origin") == "historical_or_conservative_reserve":
            assert r["purpose"] == "diagnostic_search"
            continue
        ch = r["knobs_changed"]
        _validate_flat_changes(ch, allow_d3_axis=(r["purpose"] != "diagnostic_search"))
        assert list(r["input_diet_groups"]) == list(STRICT_E_GROUPS) or set(r["input_diet_groups"]) == set(STRICT_E_GROUPS)
        if r["purpose"] == "preregistered_convergence" and r.get("allowed_axis_overrides") == [] and b.get("frozen_primary_sha256"):
            assert r["snapshot_sha256"] == b["frozen_primary_sha256"]
    assert _contains_forbidden(b) is None

    ba = json.loads((root / "docs" / "data" / "mc_d1_batchA_record.json").read_text())
    assert ba["record_type"] == "partial_superseded_objective_batch_A"
    assert ba["summary"]["arms"]["E-strict"]["emergent_reward_gated_credit_assignment_supported"] is False
    assert len(ba["manifests"]) > 0
    for m in ba["manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(ba) is None


def test_committed_d37_wave_plans_register_cleanly_on_temp_copy(tmp_path: Path):
    import shutil
    import sys

    root = Path(__file__).resolve().parent.parent
    if str(root / "scripts") not in sys.path:
        sys.path.insert(0, str(root / "scripts"))
    import run_mc_d1_wave_screen as ws

    budget_path = root / "docs" / "data" / "mc_e_diagnostic_budget.json"
    bdoc = load_budget(budget_path)
    ladder = json.loads((root / "docs" / "data" / "mc_d1_ladder.json").read_text())
    wroot = tmp_path / "work"

    w1_jobs, w1_specs = ws.build_wave_jobs(bdoc["allocation_plan"]["wave1_screen"], ladder, wroot)
    assert len(w1_jobs) == 4
    tmp_b = tmp_path / "budget_copy.json"
    shutil.copyfile(budget_path, tmp_b)
    tmp_doc = load_budget(tmp_b)
    tmp_doc["runs"] = [r for r in tmp_doc["runs"] if r.get("origin") == "historical_or_conservative_reserve"]
    (tmp_b).write_text(json.dumps(tmp_doc, indent=2, allow_nan=False) + "\n")
    assert diagnostic_search_count(load_budget(tmp_b)) == 6
    ids1 = register_e_strict_runs_batch(tmp_b, w1_specs)
    assert len(ids1) == 4

    w2_jobs, w2_specs = ws.build_wave_jobs(bdoc["allocation_plan"]["wave2_optional_if_zero_wave1_screen_positive"], ladder, wroot)
    assert len(w2_jobs) == 2
    register_e_strict_runs_batch(tmp_b, w2_specs)
    doc_after = load_budget(tmp_b)
    assert diagnostic_search_count(doc_after) == 6 + 4 + 2 == 12
    assert doc_after["cap"] == 20


def test_retry_entries_requires_identical_snapshot_seed_label_and_keeps_budget_count(tmp_path: Path):
    import shutil
    import sys

    root = Path(__file__).resolve().parent.parent
    if str(root / "scripts") not in sys.path:
        sys.path.insert(0, str(root / "scripts"))
    import run_mc_d1_wave_screen as ws
    from ncalive_brain.microcircuit.diagnostic_budget import retry_e_strict_entries

    budget_path = root / "docs" / "data" / "mc_e_diagnostic_budget.json"
    bdoc = load_budget(budget_path)
    ladder = json.loads((root / "docs" / "data" / "mc_d1_ladder.json").read_text())
    wroot = tmp_path / "work"

    w1_jobs, w1_specs = ws.build_wave_jobs(bdoc["allocation_plan"]["wave1_screen"], ladder, wroot)
    entry_ids = [r["entry_id"] for r in bdoc["runs"] if r["label"] in {s["label"] for s in w1_specs} and r.get("origin") == "logged_run"]
    assert entry_ids == [7, 8, 9, 10]

    # Verify explicit n_meta_updates default keeps snapshot hash identical to already-registered entries 7..10
    by_label = {r["label"]: r for r in bdoc["runs"]}
    for spec in w1_specs:
        from ncalive_brain.microcircuit.diagnostic_budget import full_flat_paths, flat_sha256
        sha = flat_sha256(full_flat_paths(spec["meta"], spec["cfg_dict"]))
        assert sha == by_label[spec["label"]]["snapshot_sha256"]

    tmp_b = tmp_path / "budget_retry.json"
    shutil.copyfile(budget_path, tmp_b)

    with pytest.raises(ValueError, match="snapshot_sha256"):
        bad = json.loads(json.dumps(w1_specs))
        bad[0]["meta"]["lr"] = 0.123
        retry_e_strict_entries(tmp_b, entry_ids, bad, reason="test")

    with pytest.raises(ValueError, match="label mismatch"):
        bad2 = json.loads(json.dumps(w1_specs))
        bad2[1]["label"] = "different_label"
        retry_e_strict_entries(tmp_b, entry_ids, bad2, reason="test")

    before_doc = load_budget(tmp_b)
    before_search = diagnostic_search_count(before_doc)
    before_attempts = {eid: list(next(x for x in before_doc["runs"] if x["entry_id"] == eid).get("attempts", [])) for eid in entry_ids}
    got = retry_e_strict_entries(tmp_b, entry_ids, w1_specs, reason="unit_test_infra_restart")
    assert got == entry_ids
    after = load_budget(tmp_b)
    assert diagnostic_search_count(after) == before_search
    for eid in entry_ids:
        r = [x for x in after["runs"] if x["entry_id"] == eid][0]
        assert r["status"] == "started"
        prev = before_attempts[eid]
        if prev:
            assert len(r["attempts"]) == len(prev) + 1
            assert r["attempts"][: len(prev)] == prev
        assert r["attempts"][-1]["reason"] == "unit_test_infra_restart"
