"""Tests for A3D Step 7 long-run hardening, verified checkpoints, summary sink, dashboard and divergence halt."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig, Runtime3DConfig, scale_a3d_scaffold_size
from ncalive_brain.microcircuit.a3d_hashes import sha256_file, verify_repo_freezes
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_runtime import A3DRuntime
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
STEP2_YAML = ROOT / "configs/microcircuit/a3d_fixed_4k.yaml"
STEP3_YAML = ROOT / "configs/microcircuit/a3d_structural_4k.yaml"
STEP4_YAML = ROOT / "configs/microcircuit/a3d_curriculum_4k.yaml"

ACC_JSON = ROOT / "docs/data/mc_a3d_step7_acceptance.json"
HARD_JSON = ROOT / "docs/data/mc_a3d_step7_hardening.json"
PROF_JSON = ROOT / "docs/data/mc_a3d_step7_profile.json"


def _small_rt_cfg(max_files: int = 4, max_bytes: int = 65536) -> A3DConfig:
    base = scale_a3d_scaffold_size(A3DConfig.from_yaml(str(STEP4_YAML)), 400)
    d = base.to_dict()
    d["runtime"]["event_log_max_files"] = int(max_files)
    d["runtime"]["event_log_max_bytes_per_file"] = int(max_bytes)
    d["structural"]["interval_ticks"] = 200
    d["structural"]["start_tick"] = 100
    d["structural"]["grace_ticks"] = 50
    d["structural"]["max_birth_per_event"] = 10
    d["structural"]["max_prune_natural_per_event"] = 10
    d["structural"]["max_candidates_per_update"] = 500
    d["structural"]["candidate_pool_size"] = 16
    c = A3DConfig.from_dict(d)
    c.validate()
    return c


def test_runtime_auto_checkpoint_exact_counts_rotation_and_pointer(tmp_path):
    cfg = _small_rt_cfg()
    rt = A3DRuntime(cfg=cfg, seed=1000011, enable_logging=False, speed_ticks_per_sec=5000.0)
    auto_dir = tmp_path / "auto_ckpts"
    rt.configure_auto_checkpoints(interval_ticks=100, keep_last=3, directory=str(auto_dir))
    st0 = rt.metrics.latest.get("auto_checkpoint") or {}
    assert st0["enabled"] is True and st0["interval_ticks"] == 100 and st0["keep_last"] == 3

    for k in range(6):
        m = rt.step(100)
        assert rt.wait_for_auto_checkpoints(timeout_s=30.0), f"auto ckpt thread busy timeout at step {k}"
        assert rt.lifetime_step == 100 * (k + 1)

    ack = rt.metrics.latest["auto_checkpoint"]
    assert ack["verified_total"] == 6, ack
    assert ack["failed_total"] == 0 and ack["last_error"] is None
    assert ack["deleted_rotated_total"] == 3
    assert ack["n_auto_ckpt_files_retained"] == 3

    files = sorted(auto_dir.glob("ckpt_step_*.pt"))
    assert len(files) == 3
    ticks_kept = sorted(int(p.stem.split("_")[-1]) for p in files)
    assert ticks_kept == [400, 500, 600], ticks_kept
    for p in files:
        sc = Path(str(p) + ".sha256.json")
        assert sc.exists()
        so = json.loads(sc.read_text(encoding="utf-8"))
        assert so["verified"] is True and so["file_sha256"] == sha256_file(p)
        assert so["reload_cell_ch_edge_ch_src_dst_bitwise_equal"] is True and so["reload_tick_matches"] is True

    ptr_p = auto_dir / "latest_verified_checkpoint.json"
    ptr = json.loads(ptr_p.read_text(encoding="utf-8"))
    assert ptr["verified"] is True and int(ptr["tick"]) == 600
    latest_f = Path(ptr["path"])
    assert latest_f.exists() and ptr["file_sha256"] == sha256_file(latest_f)
    assert ack["last_verified_tick"] == 600 and ack["latest_verified"]["file_sha256"] == ptr["file_sha256"]

    sd_l = load_checkpoint_file(str(latest_f), map_location="cpu")
    assert int(sd_l["engine_sd"]["state"]["tick"]) == 600

    evs = rt.events.query(causes=["auto_checkpoint_verified"], limit=50)
    assert len(evs) >= 1 and all(e["values"]["verified"] is True for e in evs)
    dash = rt.metrics.latest["curriculum_dashboard"]
    assert dash["last_verified_checkpoint_tick"] == 600 and dash["auto_checkpoint_verified_total"] == 6

    # Clean close joins thread and prevents new scheduling after close:
    rt.close()
    assert rt._auto_ckpt_thread is None or not rt._auto_ckpt_thread.is_alive()
    rt.step(200)
    assert rt._auto_ckpt_verified_total == 6


def test_auto_checkpoint_disabled_by_default_or_zero_interval(tmp_path):
    cfg = _small_rt_cfg()
    rt = A3DRuntime(cfg=cfg, seed=1000012, enable_logging=False)
    assert (rt.metrics.latest["auto_checkpoint"])["enabled"] is False
    rt.step(250)
    assert rt.wait_for_auto_checkpoints(timeout_s=5.0)
    assert rt.metrics.latest["auto_checkpoint"]["verified_total"] == 0
    rt.close()


def test_summary_eventbus_sink_bounded_values_and_close_guard(tmp_path):
    cfg = _small_rt_cfg()
    rt = A3DRuntime(cfg=cfg, seed=1000013, enable_logging=False)
    st = rt.enable_summary_log_sink(str(tmp_path / "sum_log"), max_bytes_per_file=4096, max_files=3)
    assert st["enabled"] is True
    bus = rt.events
    for i in range(4_000):
        bus.emit(i, "test_event", "test_cause", ids={"count": 3, "edges": [[1, 2], [3, 4]]}, values={"a": i, "b": float("nan"), "arr": [1, 2, 3], "s": "ok"})
    lg = bus._summary_sink_logger
    assert lg is not None
    lg.flush()
    ret = lg.retained_paths()
    assert 1 <= len(ret) <= 3 and lg.segments_dropped_total > 0
    assert bus.summary_sink_status()["error_count"] == 0
    total_lines = 0
    for p in ret:
        b = p.read_bytes()
        if not b:
            continue  # empty open active segment right after boundary rotation is valid
        assert b.endswith(b"\n")
        for line in b.splitlines():
            obj = json.loads(line.decode("utf-8"))
            assert set(obj.keys()) == {"seq", "tick", "type", "cause", "ids_count", "values"}
            assert "arr" not in obj["values"] and "b" not in obj["values"]  # list and nan filtered out
            assert obj["values"]["s"] == "ok"
            total_lines += 1
    assert total_lines > 0
    written_before_close = int(lg.records_written_total)
    rt.close()
    assert lg._file is None and lg._closed is True
    assert bus.summary_sink_status()["closed"] is True
    bus.emit(999, "after_close", "ignored", values={"a": 1})
    assert int(lg.records_written_total) == written_before_close


def test_step_command_and_branch_divergence_halt_and_http_400(tmp_path):
    cfg = _small_rt_cfg()
    rt = A3DRuntime(cfg=cfg, seed=1000014, enable_logging=False)
    r = rt.apply_command({"type": "step", "n": 40})
    assert r["ok"] and r["result"]["stepped_ticks"] == 40 and r["result"]["lifetime_step"] == 40 and r["result"]["running"] is False
    assert rt.apply_command({"type": "step", "n": -5})["ok"] is False

    # Branch clones NaN cell and Inf edge:
    br1 = rt.organism.clone_branch("bdiv_nan", enable_logging=False)
    with torch.no_grad():
        br1.engine.state.cell_ch[0, 0, 0] = float("nan")
    br1.step_ticks(200)
    assert br1.diverged and not br1.running
    t_h = int(br1.tick)
    assert br1.step_ticks(50) == 0 and int(br1.tick) == t_h
    evs1 = br1.engine.events.query(causes=["non_finite_state"], limit=10)
    assert evs1 and evs1[0]["type"] == "numerical_warning" and evs1[0]["values"]["checkpoint_restored"] is False
    br1.close_logs()

    br2 = rt.organism.clone_branch("bdiv_inf", enable_logging=False)
    sa_i = int(br2.engine.reg.e_idx("s_ampa"))
    with torch.no_grad():
        br2.engine.state.edge_ch[0, 0, sa_i] = float("inf")
    br2.step_ticks(200)
    assert br2.diverged and br2.step_ticks(50) == 0
    br2.close_logs()

    # HTTP TestClient on separate fresh runtime:
    from fastapi.testclient import TestClient
    from ncalive_brain.server import create_app

    rt_h = A3DRuntime(cfg=cfg, seed=1000015, enable_logging=False)
    app = create_app(runtime=rt_h, viewer_dist=None, start_worker=True)
    with TestClient(app) as client:
        ok_r = client.post("/api/command", json={"type": "step", "n": 20})
        assert ok_r.status_code == 200 and ok_r.json()["result"]["stepped_ticks"] == 20
        ck_pre = int(rt_h.organism.checkpoint_count)
        with rt_h.lock, torch.no_grad():
            rt_h.organism.engine.state.cell_ch[0, 3, 0] = float("nan")
        s_r = client.post("/api/command", json={"type": "step", "n": 200}).json()
        assert s_r["result"]["diverged"] is True and s_r["result"]["checkpoint_auto_restored"] is False
        t_div = int(rt_h.lifetime_step)
        s2_r = client.post("/api/command", json={"type": "step", "n": 50}).json()
        assert s2_r["result"]["stepped_ticks"] == 0 and int(s2_r["result"]["lifetime_step"]) == t_div
        start_r = client.post("/api/command", json={"type": "start", "speed": 100.0})
        assert start_r.status_code == 400 and start_r.json()["ok"] is False
        assert int(rt_h.organism.checkpoint_count) == ck_pre
        st_h = client.get("/api/status").json()
        assert st_h["running"] is False and st_h["metrics"]["diverged"] is True
        assert st_h["step"] == t_div
    rt_h.close()
    rt.close()


def test_curriculum_dashboard_and_last_frozen_probe_fields():
    cfg = _small_rt_cfg()
    rt = A3DRuntime(cfg=cfg, seed=1000016, enable_logging=False)
    rt.step(30)
    m = rt.metrics.latest
    for k in ("curriculum_dashboard", "auto_checkpoint", "summary_log_sink"):
        assert k in m
    d = m["curriculum_dashboard"]
    assert d["edge_count"] == int(rt.organism.E) and d["event_queue_size"] <= d["event_bus_capacity"]
    assert d["saved_snapshots_cap"] == 32 and d["branch_results_cap"] == 64

    r = rt.apply_command({"type": "evaluate_snapshot", "task": "cue_response", "steps": 120})
    assert r["ok"], r
    m2 = rt.metrics.latest
    lp = m2["curriculum_dashboard"]["last_frozen_probe_o_ro_diff_hz_by_task"]
    assert "cue_response" in lp and isinstance(lp["cue_response"], float)
    assert len(rt._last_frozen_probe_scores) <= 16
    rt.close()


def test_runtime_config_schema_and_step2_3_4_frozen_shas_unchanged():
    expected_fields = {
        "device", "dtype", "checkpoints_dir", "auto_checkpoint_interval_ticks", "auto_checkpoint_keep_last",
        "event_log_dir", "event_log_enabled", "event_log_max_bytes_per_file", "event_log_max_files",
        "nonfinite_check_interval_ticks", "major_weight_summary_interval_ticks", "metrics_refresh_min_wall_sec",
        "viewer_geom_display_radius",
    }
    assert set(Runtime3DConfig.__dataclass_fields__.keys()) == expected_fields
    cfg2 = A3DConfig.from_yaml(str(STEP2_YAML))
    cfg3 = A3DConfig.from_yaml(str(STEP3_YAML))
    assert cfg2.config_sha256() == "cd6b0d3423feaa4fc077f7dd20c485d5853404f874f3cf704c0a8a220c804c58"
    assert cfg3.config_sha256() == "57461a97bf5125af639bb275f7566dca59494a196aa3952876963139fe64819b"
    assert verify_repo_freezes()["all_pins_ok"] is True


def test_serve_a3d_cli_exposes_step7_additive_flags():
    out = subprocess.run([sys.executable, "-m", "ncalive_brain.cli", "serve-a3d", "--help"], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0
    for flag in ("--auto-checkpoint-interval", "--auto-checkpoint-keep-last", "--auto-checkpoint-dir", "--summary-log-dir"):
        assert flag in out.stdout


# ------------------------------------------------------------------ official Step 7 artifact integrity tests (post-assembly)


def test_step7_official_acceptance_artifact_integrity():
    assert ACC_JSON.exists()
    doc = json.loads(ACC_JSON.read_text(encoding="utf-8"))
    assert doc["is_official"] is True and doc["step7_acceptance_pass"] is True and doc["all_passed"] is True
    assert doc["passed"] == doc["total_checks"] and doc["total_checks"] >= 18
    assert doc["manual_runtime_repairs_count"] == 0 and doc["processes_cleanly_terminated"] is True
    assert doc["clean_working_tree_at_end"] is True and doc["freeze_all_pins_ok"] is True
    assert doc["e_experiments_run"] == 0 and doc["r1_structural_birth_admission_used_as_evidence"] is False
    assert isinstance(doc["cuda_tested"], bool) and isinstance(doc["mps_available"], bool)
    for m in doc["summary_manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(doc) is None
    assert verify_repo_freezes()["all_pins_ok"] is True


def test_step7_official_hardening_artifact_integrity():
    assert HARD_JSON.exists()
    doc = json.loads(HARD_JSON.read_text(encoding="utf-8"))
    assert doc["is_official"] is True and doc["step7_hardening_pass"] is True and doc["all_passed"] is True
    assert doc["consistency_pass"] is True and doc["stress_and_divergence_pass"] is True
    assert doc["cuda_available"] == bool(torch.cuda.is_available()) and doc["cuda_tested"] == doc["cuda_available"]
    if doc["cuda_available"]:
        cb = doc["consistency"]["cuda"]
        assert cb["cuda_tested"] is True and cb["within_tolerance"] is True and isinstance(cb["bitwise_equal_cuda_vs_cpu"], bool)
        assert doc["consistency"]["cuda_weight_plus_structure_smoke_ok"] is True
    assert doc["mps_available"] == bool(torch.backends.mps.is_available())
    if doc["mps_available"]:
        mps = doc["consistency"]["mps"]
        assert mps["mps_tested"] is True and mps["within_tolerance"] is True and isinstance(mps["bitwise_equal_mps_vs_cpu"], bool)
        assert doc["consistency"]["mps_weight_plus_structure_smoke_ok"] is True
    st = doc["stress"]
    assert st["all_cycles_deterministic_caps_ok"] and st["zero_open_log_handles_after_close"] and st["auto_checkpoint_thread_joined_dead_after_close"]
    assert st["rss_growth_within_locked_bound"] and st["object_growth_within_locked_bound"] and st["lifetime_step_exact"]
    assert doc["divergence"]["divergence_all_ok"] is True
    assert doc["divergence"]["http_runtime_divergence_test"]["start_on_diverged_http_400"] is True
    assert doc["freeze_all_pins_ok"] is True and doc["manifest_validation_errors"] == []
    for m in doc["summary_manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(doc) is None
    assert verify_repo_freezes()["all_pins_ok"] is True


def test_step7_official_profile_artifact_integrity():
    assert PROF_JSON.exists()
    doc = json.loads(PROF_JSON.read_text(encoding="utf-8"))
    assert doc["is_official"] is True and doc["step7_profile_pass"] is True and doc["all_passed"] is True
    assert all(doc["checks"].values()) and doc["manifest_validation_errors"] == []
    rows = doc["rows"]
    assert len(rows) == len(doc["profile_grid_declared"]) and all(not r.get("skipped") for r in rows)
    for r in rows:
        assert r["num_threads_actual_torch"] == r["num_threads_requested"] and r["row_checks_ok"]
        assert r["nonfinite_ok"] and r["rule_parameters_count"] == 0 and r["ticks_per_sec"] > 0
        assert r["actual_tensor_device_type"] == r["device"]
        if r["device"] in ("mps", "cuda"):
            assert r["device_synchronized_timing"] is True
        if r["device"] == "mps":
            assert r["mps_synchronized_timing"] is True
    assert doc["freeze_all_pins_ok"] is True and doc["cuda_tested"] == (doc["cuda_available"] and bool(torch.cuda.is_available()))
    for m in doc["summary_manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(doc) is None
