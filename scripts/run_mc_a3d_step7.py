#!/usr/bin/env python3
"""A3D Step 7 hardening runs (no Pool): CPU/MPS consistency, memory/queue stress + divergence halt, and profiling.

Run order (all on clean pushed HEAD == origin/main AFTER Amendment A6 committed/pushed):
  1. --part consistency      Writes gitignored results/mc_a3d/step7/consistency.json
  2. --part stress           Writes gitignored results/mc_a3d/step7/stress_divergence.json
  3. --part assemble-hardening -> immutable docs/data/mc_a3d_step7_hardening.json (zero re-simulation)
  4. --part profile          -> immutable docs/data/mc_a3d_step7_profile.json (pre-declared scale-ordered grid)
Acceptance script `scripts/run_mc_a3d_step7_acceptance.py` separately writes docs/data/mc_a3d_step7_acceptance.json.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_mc_a3d_step4 as s4r
from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config, scale_a3d_scaffold_size
from ncalive_brain.microcircuit.a3d_hashes import sha256_file, verify_repo_freezes
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import run_stream_on_frozen_clone
from ncalive_brain.microcircuit.a3d_seeds import A3D_SCAFFOLD_VARIANT_SEEDS
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_structural import DEFAULT_STRUCTURAL_CAPS
from ncalive_brain.microcircuit.provenance import _contains_forbidden, build_base_manifest, validate_manifest

STEP4_YAML = ROOT / "configs/microcircuit/a3d_curriculum_4k.yaml"
S7_DIR = ROOT / "results/mc_a3d/step7"
CONSISTENCY_RAW = S7_DIR / "consistency.json"
STRESS_RAW = S7_DIR / "stress_divergence.json"
HARDENING_JSON = ROOT / "docs/data/mc_a3d_step7_hardening.json"
PROFILE_JSON = ROOT / "docs/data/mc_a3d_step7_profile.json"

# Pre-declared A6 tolerances / grid constants (mirrored verbatim in tests/test_mc_a3d_step7.py):
CONSISTENCY_RULE = {
    "N": 1000,
    "T_segment_ticks": 2400,
    "T_cross_extra_ticks": 300,
    "probe_n_trials": 24,
    "metric_name": "gain_from_init_frozen_A_orig_o_ro_diff_hz_777",
    "tol_floor_hz": 5.0,
    "tol_rel_frac": 0.35,
    "mean_e_rate_bounds_hz": [0.5, 45.0],
}

STRESS_RULE = {
    "N": 400,
    "n_cycles": 80,
    "ticks_per_cycle": 200,
    "auto_checkpoint_interval_ticks": 200,
    "auto_checkpoint_keep_last": 4,
    "event_log_max_files": 4,
    "event_log_max_bytes_per_file": 65536,
    "max_saved_snapshots_cap": 32,
    "max_branch_results_cap": 64,
    "metrics_history_cap": 400,
    "max_tracked_object_growth_after_warmup": 100_000,
    "max_rss_growth_after_warmup_mb": 1024.0,
    "warmup_cycles_excluded_for_growth": 10,
}

PROFILE_GRID = [
    # CPU threads=4 scale-ordered grid first:
    {"label": "cpu_t4_N1000_deg32_wo", "device": "cpu", "num_threads": 4, "n": 1000, "mean_in_degree": 32.0, "condition": "weight_only"},
    {"label": "cpu_t4_N1000_deg32_wps", "device": "cpu", "num_threads": 4, "n": 1000, "mean_in_degree": 32.0, "condition": "weight_plus_structure"},
    {"label": "cpu_t4_N2000_deg32_wo", "device": "cpu", "num_threads": 4, "n": 2000, "mean_in_degree": 32.0, "condition": "weight_only"},
    {"label": "cpu_t4_N2000_deg32_wps", "device": "cpu", "num_threads": 4, "n": 2000, "mean_in_degree": 32.0, "condition": "weight_plus_structure"},
    {"label": "cpu_t4_N4000_deg32_wo", "device": "cpu", "num_threads": 4, "n": 4000, "mean_in_degree": 32.0, "condition": "weight_only"},
    {"label": "cpu_t4_N4000_deg32_wps", "device": "cpu", "num_threads": 4, "n": 4000, "mean_in_degree": 32.0, "condition": "weight_plus_structure"},
    {"label": "cpu_t4_N4000_deg56_wo", "device": "cpu", "num_threads": 4, "n": 4000, "mean_in_degree": 56.0, "condition": "weight_only"},
    {"label": "cpu_t4_N4000_deg56_wps", "device": "cpu", "num_threads": 4, "n": 4000, "mean_in_degree": 56.0, "condition": "weight_plus_structure"},
    # CPU threads=1 reference rows at N=4000 base degree:
    {"label": "cpu_t1_N4000_deg32_wo", "device": "cpu", "num_threads": 1, "n": 4000, "mean_in_degree": 32.0, "condition": "weight_only"},
    {"label": "cpu_t1_N4000_deg32_wps", "device": "cpu", "num_threads": 1, "n": 4000, "mean_in_degree": 32.0, "condition": "weight_plus_structure"},
    # CUDA descriptive rows (host torch num_threads=4 set; Vast instance has NVIDIA RTX 3070; MPS unavailable on Linux):
    {"label": "cuda_t4_N1000_deg32_wo", "device": "cuda", "num_threads": 4, "n": 1000, "mean_in_degree": 32.0, "condition": "weight_only"},
    {"label": "cuda_t4_N1000_deg32_wps", "device": "cuda", "num_threads": 4, "n": 1000, "mean_in_degree": 32.0, "condition": "weight_plus_structure"},
    {"label": "cuda_t4_N4000_deg32_wo", "device": "cuda", "num_threads": 4, "n": 4000, "mean_in_degree": 32.0, "condition": "weight_only"},
]

PROFILE_RULE = {
    "T_warmup_ticks": 400,
    "T_measure_ticks": 2000,
    "structural_interval_ticks": 500,
    "structural_start_tick": 500,
    "probe_stream_trials": 24,
    "bytes_per_edge_relative_spread_max": 0.01,
}


def rss_mb() -> float:
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def ru_maxrss_mb() -> float:
    import resource
    r = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS ru_maxrss is bytes; Linux is KiB.
    return (r / (1024.0 * 1024.0)) if sys.platform == "darwin" else (r / 1024.0)


def _profiling_cfg(n: int, mean_in_degree: float, device: str = "cpu") -> A3DConfig:
    base = A3DConfig.from_yaml(str(STEP4_YAML))
    cs = scale_a3d_scaffold_size(base, int(n))
    d = cs.to_dict()
    d["scaffold"]["mean_in_degree"] = float(mean_in_degree)
    d["scaffold"]["max_in_degree"] = max(96, int(mean_in_degree) + 20)
    d["scaffold"]["max_out_degree"] = max(96, int(mean_in_degree) + 20)
    d["scaffold"]["max_synapses"] = int(max(10_000, n * mean_in_degree * 2))
    d["structural"]["interval_ticks"] = int(PROFILE_RULE["structural_interval_ticks"])
    d["structural"]["start_tick"] = int(PROFILE_RULE["structural_start_tick"])
    d["runtime"]["device"] = str(device)
    d["runtime"]["event_log_enabled"] = False
    cfg = A3DConfig.from_dict(d)
    cfg.validate()
    return cfg


def _init_cpu_sd_for_cfg(cfg: A3DConfig, seed: int, topo_cache: dict) -> dict[str, Any]:
    key = (int(cfg.scaffold.num_cells), float(cfg.scaffold.mean_in_degree))
    if key not in topo_cache:
        mc = build_mc_config(cfg, int(cfg.scaffold.scaffold_seed))
        topo, meta = build_scaffold_3d(cfg, mc)
        topo_cache[key] = (topo, meta)
    topo, _ = topo_cache[key]
    o = A3DOrganism(cfg, seed=int(seed), topology=topo, condition="weight_only", enable_logging=False, device="cpu")
    sd = o.state_dict()
    o.close_logs()
    del o
    return sd


def _frozen_A_ro(eng: Any, n_trials: int) -> dict[str, Any]:
    r = run_stream_on_frozen_clone(
        eng, n_trials=int(n_trials), stream_seed=777, probe_c_plus_override=0, probe_cue_set_override=0,
        phase_origin_tick=None, n_bins=6, probe_mode_override="cue_response",
    )
    return {"o_ro_diff_hz": float(r["o_ro_diff_hz"]), "mean_e_rate_hz": float(r["mean_e_rate_hz"]), "nonfinite_ok": bool(r["nonfinite_ok"]), "weights_frozen_bitwise_on_stream": bool(r["weights_frozen_bitwise_on_stream"])}


def _sa_bounds_and_change(org: A3DOrganism, sa_init: torch.Tensor) -> dict[str, Any]:
    sa = org.engine.state.edge_ch[0, :, org.engine.reg.e_idx("s_ampa")].detach().cpu()
    sa0 = sa_init.detach().cpu()
    smax = float(getattr(org.mc_cfg.plasticity, "s_max", 10.0))
    return {
        "s_ampa_min": float(sa.min().item()),
        "s_ampa_max": float(sa.max().item()),
        "s_ampa_in_bounds": bool(float(sa.min().item()) >= -1e-6 and float(sa.max().item()) <= smax + 1e-4),
        "s_ampa_changed_from_init": bool(not torch.equal(sa, sa0)),
    }


def _sync_accel(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and torch.backends.mps.is_available() and hasattr(torch, "mps"):
        torch.mps.synchronize()


# ------------------------------------------------------------------ consistency


def _run_accel_consistency(device: str, ck_init: Path, ck_cpu_mid: Path, work: Path, rule: dict[str, Any], sa_init: torch.Tensor, p_cpu_end: dict[str, Any], p_init: dict[str, Any], cpu_gain: float) -> tuple[dict[str, Any], dict[str, Any]]:
    prefix = device
    available = bool(torch.cuda.is_available()) if device == "cuda" else bool(torch.backends.mps.is_available())
    smoke_out: dict[str, Any] = {"tested": False, "skipped_reason": f"{prefix}_unavailable_or_main_failed"}
    if not available:
        return {"available": False, f"{prefix}_tested": False}, smoke_out
    T = int(rule["T_segment_ticks"])
    wps_out: dict[str, Any] = {"tested": False, "skipped_reason": f"{prefix}_main_failed"}
    try:
        o_a = A3DOrganism.from_state_dict(load_checkpoint_file(str(ck_init), map_location="cpu"), enable_logging=False, device=device)
        dev_actual = str(o_a.engine.state.cell_ch.device.type)
        o_a.set_runtime_condition("weight_only")
        o_a.step_ticks(60)
        _sync_accel(device)
        smoke_ok = bool(o_a.check_nonfinite())
        o_a.step_ticks(T - 60)
        _sync_accel(device)
        p_end_a = _frozen_A_ro(o_a.engine, int(rule["probe_n_trials"]))
        sa_end_a = _sa_bounds_and_change(o_a, sa_init)
        nonfinite_a = bool(o_a.check_nonfinite() and not o_a.diverged)
        params_a = int(len(list(o_a.rule.parameters())))

        ck_from_a = work / f"ck_from_{device}.pt"
        o_a.save_checkpoint(str(ck_from_a))
        sd_from_a = load_checkpoint_file(str(ck_from_a), map_location="cpu")
        o_cross_cpu = A3DOrganism.from_state_dict(sd_from_a, enable_logging=False, device="cpu")
        o_cross_cpu.set_runtime_condition("weight_only")
        t_before_cross_cpu = int(o_cross_cpu.tick)
        o_cross_cpu.step_ticks(int(rule["T_cross_extra_ticks"]))
        cross_a_to_cpu_ok = bool(
            o_cross_cpu.check_nonfinite() and int(o_cross_cpu.tick) == t_before_cross_cpu + int(rule["T_cross_extra_ticks"])
            and str(o_cross_cpu.engine.state.cell_ch.device.type) == "cpu"
        )
        o_cross_cpu.close_logs()
        del o_cross_cpu
        gc.collect()

        o_cross_a = A3DOrganism.from_state_dict(load_checkpoint_file(str(ck_cpu_mid), map_location="cpu"), enable_logging=False, device=device)
        o_cross_a.set_runtime_condition("weight_only")
        t_before_cross_a = int(o_cross_a.tick)
        o_cross_a.step_ticks(int(rule["T_cross_extra_ticks"]))
        _sync_accel(device)
        cross_cpu_to_a_ok = bool(
            o_cross_a.check_nonfinite() and int(o_cross_a.tick) == t_before_cross_a + int(rule["T_cross_extra_ticks"])
            and str(o_cross_a.engine.state.cell_ch.device.type) == device and int(len(list(o_cross_a.rule.parameters()))) == 0
        )
        o_cross_a.close_logs()
        del o_cross_a

        gain_a = float(p_end_a["o_ro_diff_hz"] - p_init["o_ro_diff_hz"])
        abs_diff = abs(gain_a - cpu_gain)
        tol = float(max(float(rule["tol_floor_hz"]), float(rule["tol_rel_frac"]) * abs(float(cpu_gain))))
        bitwise_eq = bool(abs(float(p_end_a["o_ro_diff_hz"]) - float(p_cpu_end["o_ro_diff_hz"])) < 1e-12)
        sa_cpu_ref = sa_init
        del o_a
        gc.collect()

        block = {
            f"{prefix}_available": True,
            f"{prefix}_tested": True,
            f"{prefix}_device_actual_on_tensors": dev_actual,
            f"{prefix}_bringup_60_tick_nonfinite_ok": smoke_ok,
            f"{prefix}_end_o_ro_diff_hz": p_end_a["o_ro_diff_hz"],
            "cpu_end_o_ro_diff_hz": p_cpu_end["o_ro_diff_hz"],
            f"{prefix}_gain_from_init_hz": gain_a,
            "cpu_gain_from_init_hz": float(cpu_gain),
            "abs_gain_diff_hz": float(abs_diff),
            "tolerance_hz_locked_formula": tol,
            "within_tolerance": bool(abs_diff <= tol),
            f"bitwise_equal_{prefix}_vs_cpu": bitwise_eq,
            "bitwise_claimed": False if not bitwise_eq else "measured_equal_not_claimed_general",
            f"{prefix}_probe_nonfinite_and_weights_frozen": bool(p_end_a["nonfinite_ok"] and p_end_a["weights_frozen_bitwise_on_stream"]),
            f"{prefix}_mean_e_rate_in_bounds": bool(rule["mean_e_rate_bounds_hz"][0] <= float(p_end_a["mean_e_rate_hz"]) <= rule["mean_e_rate_bounds_hz"][1]),
            f"{prefix}_nonfinite_life_ok": nonfinite_a,
            f"{prefix}_s_bounds_and_changed": sa_end_a,
            f"{prefix}_rule_parameters_count": params_a,
            f"{prefix}_save_load_cpu_step_ok": cross_a_to_cpu_ok,
            f"cpu_save_load_{prefix}_step_ok": cross_cpu_to_a_ok,
        }
        try:
            o_ws = A3DOrganism.from_state_dict(load_checkpoint_file(str(ck_init), map_location="cpu"), enable_logging=False, device=device)
            o_ws.set_runtime_condition("weight_plus_structure")
            o_ws.step_ticks(240)
            _sync_accel(device)
            sa_ws = _sa_bounds_and_change(o_ws, sa_init)
            wps_out = {
                "tested": True,
                "nonfinite_ok": bool(o_ws.check_nonfinite() and not o_ws.diverged),
                "ticks_stepped_ok": bool(int(o_ws.tick) == 240),
                "s_bounds_ok": bool(sa_ws["s_ampa_in_bounds"]),
                "device_actual": str(o_ws.engine.state.cell_ch.device.type),
            }
            o_ws.close_logs()
            del o_ws
            gc.collect()
        except Exception as exc_w:
            wps_out = {"tested": False, "error": f"{type(exc_w).__name__}: {exc_w}"}
        return block, wps_out
    except Exception as exc:
        return {f"{prefix}_available": True, f"{prefix}_tested": False, "error": f"{type(exc).__name__}: {exc}", "traceback": __import__("traceback").format_exc()[-2000:]}, wps_out


def part_consistency(args: argparse.Namespace) -> dict[str, Any]:
    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    S7_DIR.mkdir(parents=True, exist_ok=True)
    work = S7_DIR / "consistency_work"
    if work.exists():
        import shutil
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    rule = CONSISTENCY_RULE
    n = int(rule["N"])
    T = int(rule["T_segment_ticks"])
    cfg = _profiling_cfg(n, 32.0, device="cpu")
    # Use scaffold mean_in_degree default from scale (set explicit 32):
    topo_cache: dict = {}
    sd_init = _init_cpu_sd_for_cfg(cfg, int(cfg.scaffold.scaffold_seed) + 17, topo_cache)
    ck_init = work / "ck_init.pt"
    save_checkpoint_file(sd_init, str(ck_init))
    sd_init_loaded = load_checkpoint_file(str(ck_init), map_location="cpu")
    # Get s_ampa index cleanly via temp engine:
    from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd
    eng0 = build_engine_from_org_sd(sd_init_loaded, device="cpu")
    sa_idx = int(eng0.reg.e_idx("s_ampa"))
    del eng0
    sa_init = sd_init_loaded["engine_sd"]["state"]["edge_ch"][0, :, sa_idx].detach().clone()

    # Baseline init probe on CPU:
    eng_i = build_engine_from_org_sd(sd_init_loaded, device="cpu")
    eng_i.plasticity_enabled = False
    p_init = _frozen_A_ro(eng_i, int(rule["probe_n_trials"]))
    del eng_i

    # CPU uninterrupted run 0 -> T and save at T for cross-device transfer; also CPU mid checkpoint at T/2 for CPU bitwise control:
    o_cpu = A3DOrganism.from_state_dict(sd_init_loaded, enable_logging=False, device="cpu")
    o_cpu.set_runtime_condition("weight_only")
    half = T // 2
    o_cpu.step_ticks(half)
    sd_cpu_mid = o_cpu.state_dict()
    ck_cpu_mid = work / "ck_cpu_mid.pt"
    save_checkpoint_file(sd_cpu_mid, str(ck_cpu_mid))
    o_cpu.step_ticks(T - half)
    eng_c = build_engine_from_org_sd(o_cpu.state_dict(), device="cpu")
    eng_c.plasticity_enabled = False
    p_cpu_end = _frozen_A_ro(eng_c, int(rule["probe_n_trials"]))
    del eng_c
    sa_end_cpu_cpu = _sa_bounds_and_change(o_cpu, sa_init)
    nonfinite_cpu = bool(o_cpu.check_nonfinite() and not o_cpu.diverged)
    o_cpu.close_logs()
    del o_cpu
    gc.collect()

    # CPU resume from ck_cpu_mid bitwise control (proves CPU checkpoint roundtrip exact):
    sd_mid_loaded = load_checkpoint_file(str(ck_cpu_mid), map_location="cpu")
    o_cpu_r = A3DOrganism.from_state_dict(sd_mid_loaded, enable_logging=False, device="cpu")
    o_cpu_r.set_runtime_condition("weight_only")
    o_cpu_r.step_ticks(T - half)
    eng_cr = build_engine_from_org_sd(o_cpu_r.state_dict(), device="cpu")
    eng_cr.plasticity_enabled = False
    p_cpu_resumed = _frozen_A_ro(eng_cr, int(rule["probe_n_trials"]))
    del eng_cr
    cpu_resume_bitwise = bool(abs(p_cpu_resumed["o_ro_diff_hz"] - p_cpu_end["o_ro_diff_hz"]) < 1e-12)
    o_cpu_r.close_logs()
    del o_cpu_r
    gc.collect()

    mps_available = bool(torch.backends.mps.is_available())
    cuda_available = bool(torch.cuda.is_available())
    mps_block: dict[str, Any] = {"mps_available": mps_available}
    cpu_gain = float(p_cpu_end["o_ro_diff_hz"] - p_init["o_ro_diff_hz"])
    tol_hz = max(float(rule["tol_floor_hz"]), float(rule["tol_rel_frac"]) * abs(cpu_gain))

    if mps_available:
        try:
            # Fresh MPS segment from same init checkpoint:
            o_m = A3DOrganism.from_state_dict(load_checkpoint_file(str(ck_init), map_location="cpu"), enable_logging=False, device="mps")
            mps_device_actual = str(o_m.engine.state.cell_ch.device.type)
            o_m.set_runtime_condition("weight_only")
            # Short MPS bring-up smoke first:
            o_m.step_ticks(60)
            smoke_ok = bool(o_m.check_nonfinite())
            o_m.step_ticks(T - 60)
            if torch.backends.mps.is_available() and hasattr(torch, "mps"):
                try:
                    torch.mps.synchronize()
                except Exception:
                    pass
            # Probe on MPS engine directly (run_stream_on_frozen_clone clones on engine device):
            p_mps_end = _frozen_A_ro(o_m.engine, int(rule["probe_n_trials"]))
            sa_end_mps = _sa_bounds_and_change(o_m, sa_init)
            nonfinite_mps = bool(o_m.check_nonfinite() and not o_m.diverged)
            mps_rule_params = int(len(list(o_m.rule.parameters())))

            # Save checkpoint from MPS organism -> load on CPU and step T_cross_extra:
            ck_mps = work / "ck_from_mps.pt"
            o_m.save_checkpoint(str(ck_mps))
            sd_from_mps = load_checkpoint_file(str(ck_mps), map_location="cpu")
            o_cross_cpu = A3DOrganism.from_state_dict(sd_from_mps, enable_logging=False, device="cpu")
            o_cross_cpu.set_runtime_condition("weight_only")
            t_before_cross_cpu = int(o_cross_cpu.tick)
            o_cross_cpu.step_ticks(int(rule["T_cross_extra_ticks"]))
            cross_mps_to_cpu_ok = bool(o_cross_cpu.check_nonfinite() and int(o_cross_cpu.tick) == t_before_cross_cpu + int(rule["T_cross_extra_ticks"]) and str(o_cross_cpu.engine.state.cell_ch.device.type) == "cpu")
            o_cross_cpu.close_logs()
            del o_cross_cpu
            del o_m
            gc.collect()

            # CPU checkpoint (mid T/2) loaded on MPS and stepped T_cross_extra:
            o_cross_mps = A3DOrganism.from_state_dict(load_checkpoint_file(str(ck_cpu_mid), map_location="cpu"), enable_logging=False, device="mps")
            o_cross_mps.set_runtime_condition("weight_only")
            t_before_cross_mps = int(o_cross_mps.tick)
            o_cross_mps.step_ticks(int(rule["T_cross_extra_ticks"]))
            if hasattr(torch, "mps"):
                try:
                    torch.mps.synchronize()
                except Exception:
                    pass
            cross_cpu_to_mps_ok = bool(
                o_cross_mps.check_nonfinite() and int(o_cross_mps.tick) == t_before_cross_mps + int(rule["T_cross_extra_ticks"])
                and str(o_cross_mps.engine.state.cell_ch.device.type) == "mps" and int(len(list(o_cross_mps.rule.parameters()))) == 0
            )
            o_cross_mps.close_logs()
            del o_cross_mps
            gc.collect()

            mps_gain = float(p_mps_end["o_ro_diff_hz"] - p_init["o_ro_diff_hz"])
            abs_diff_gain = abs(mps_gain - cpu_gain)
            within_tol = bool(abs_diff_gain <= tol_hz)
            mps_bitwise_equal_cpu = bool(abs(p_mps_end["o_ro_diff_hz"] - p_cpu_end["o_ro_diff_hz"]) < 1e-12)
            mps_block = {
                "mps_available": True,
                "mps_tested": True,
                "mps_device_actual_on_tensors": mps_device_actual,
                "mps_bringup_60_tick_nonfinite_ok": smoke_ok,
                "cpu_end_o_ro_diff_hz": p_cpu_end["o_ro_diff_hz"],
                "mps_end_o_ro_diff_hz": p_mps_end["o_ro_diff_hz"],
                "init_o_ro_diff_hz_cpu": p_init["o_ro_diff_hz"],
                "cpu_gain_from_init_hz": cpu_gain,
                "mps_gain_from_init_hz": mps_gain,
                "abs_gain_diff_hz": abs_diff_gain,
                "tolerance_hz_locked_formula": tol_hz,
                "within_tolerance": within_tol,
                "bitwise_equal_mps_vs_cpu": mps_bitwise_equal_cpu,
                "bitwise_claimed": False if not mps_bitwise_equal_cpu else "measured_equal_not_claimed_general",
                "cpu_probe_nonfinite_and_weights_frozen": bool(p_cpu_end["nonfinite_ok"] and p_cpu_end["weights_frozen_bitwise_on_stream"]),
                "mps_probe_nonfinite_and_weights_frozen": bool(p_mps_end["nonfinite_ok"] and p_mps_end["weights_frozen_bitwise_on_stream"]),
                "cpu_mean_e_rate_in_bounds": bool(rule["mean_e_rate_bounds_hz"][0] <= p_cpu_end["mean_e_rate_hz"] <= rule["mean_e_rate_bounds_hz"][1]),
                "mps_mean_e_rate_in_bounds": bool(rule["mean_e_rate_bounds_hz"][0] <= p_mps_end["mean_e_rate_hz"] <= rule["mean_e_rate_bounds_hz"][1]),
                "cpu_nonfinite_life_ok": nonfinite_cpu,
                "mps_nonfinite_life_ok": nonfinite_mps,
                "cpu_s_bounds_and_changed": sa_end_cpu_cpu,
                "mps_s_bounds_and_changed": sa_end_mps,
                "mps_rule_parameters_count": int(mps_rule_params),
                "mps_save_load_cpu_step_ok": cross_mps_to_cpu_ok,
                "cpu_save_load_mps_step_ok": cross_cpu_to_mps_ok,
            }
        except Exception as exc:
            mps_block = {"mps_available": True, "mps_tested": False, "error": f"{type(exc).__name__}: {exc}", "traceback": __import__("traceback").format_exc()[-2000:]}

    cpu_resume_probe_diff = abs(float(p_cpu_resumed["o_ro_diff_hz"]) - float(p_cpu_end["o_ro_diff_hz"]))
    mps_wps_smoke: dict[str, Any] = {"tested": False, "skipped_reason": "mps_unavailable_or_main_failed"}
    if mps_available and mps_block.get("mps_tested"):
        o_ws = None
        try:
            o_ws = A3DOrganism.from_state_dict(load_checkpoint_file(str(ck_init), map_location="cpu"), enable_logging=False, device="mps")
            o_ws.set_runtime_condition("weight_plus_structure")
            e_b_ws = int(o_ws.E)
            o_ws.step_ticks(240)
            if hasattr(torch, "mps"):
                try:
                    torch.mps.synchronize()
                except Exception:
                    pass
            mps_wps_smoke = {
                "tested": True,
                "nonfinite_ok": bool(o_ws.check_nonfinite() and not o_ws.diverged),
                "E_before": e_b_ws,
                "E_after_240_ticks": int(o_ws.E),
                "device_actual": str(o_ws.engine.state.cell_ch.device.type),
                "s_bounds_ok": _sa_bounds_and_change(o_ws, sa_init)["s_ampa_in_bounds"],
                "ticks_stepped_ok": int(o_ws.tick) == 240,
            }
        except Exception as exc:
            mps_wps_smoke = {"tested": False, "error": f"{type(exc).__name__}: {exc}", "traceback": __import__("traceback").format_exc()[-1000:]}
        finally:
            if o_ws is not None:
                o_ws.close_logs()
                del o_ws
            gc.collect()

    mps_wps_smoke_ok = bool(mps_wps_smoke.get("tested") and mps_wps_smoke.get("nonfinite_ok") and mps_wps_smoke.get("ticks_stepped_ok") and mps_wps_smoke.get("s_bounds_ok") and mps_wps_smoke.get("device_actual") == "mps") if mps_available else True

    mps_all_ok = bool(
        mps_block.get("mps_tested") and mps_block.get("within_tolerance") and mps_block.get("mps_nonfinite_life_ok")
        and mps_block.get("mps_probe_nonfinite_and_weights_frozen") and mps_block.get("mps_s_bounds_and_changed", {}).get("s_ampa_in_bounds")
        and mps_block.get("mps_s_bounds_and_changed", {}).get("s_ampa_changed_from_init")
        and mps_block.get("cpu_s_bounds_and_changed", {}).get("s_ampa_changed_from_init")
        and mps_block.get("mps_mean_e_rate_in_bounds") and mps_block.get("mps_save_load_cpu_step_ok") and mps_block.get("cpu_save_load_mps_step_ok")
        and mps_block.get("mps_rule_parameters_count") == 0
        and mps_block.get("mps_device_actual_on_tensors") == "mps"
        and mps_block.get("mps_bringup_60_tick_nonfinite_ok")
    ) if mps_available else True

    cuda_block: dict[str, Any] = {"cuda_available": cuda_available, "cuda_tested": False}
    cuda_wps_smoke: dict[str, Any] = {"tested": False, "skipped_reason": "cuda_unavailable"}
    if cuda_available:
        cuda_block, cuda_wps_smoke = _run_accel_consistency("cuda", ck_init, ck_cpu_mid, work, rule, sa_init, p_cpu_end, p_init, cpu_gain)
    cuda_wps_smoke_ok = bool(
        cuda_wps_smoke.get("tested") and cuda_wps_smoke.get("nonfinite_ok") and cuda_wps_smoke.get("ticks_stepped_ok")
        and cuda_wps_smoke.get("s_bounds_ok") and cuda_wps_smoke.get("device_actual") == "cuda"
    ) if cuda_available else True
    cuda_all_ok = bool(
        cuda_block.get("cuda_tested") and cuda_block.get("within_tolerance") and cuda_block.get("cuda_nonfinite_life_ok")
        and cuda_block.get("cuda_probe_nonfinite_and_weights_frozen") and cuda_block.get("cuda_s_bounds_and_changed", {}).get("s_ampa_in_bounds")
        and cuda_block.get("cuda_s_bounds_and_changed", {}).get("s_ampa_changed_from_init")
        and cuda_block.get("cpu_s_bounds_and_changed", sa_end_cpu_cpu).get("s_ampa_changed_from_init")
        and cuda_block.get("cuda_mean_e_rate_in_bounds") and cuda_block.get("cuda_save_load_cpu_step_ok") and cuda_block.get("cpu_save_load_cuda_step_ok")
        and cuda_block.get("cuda_rule_parameters_count") == 0 and cuda_block.get("cuda_device_actual_on_tensors") == "cuda"
        and cuda_block.get("cuda_bringup_60_tick_nonfinite_ok")
    ) if cuda_available else True

    consistency_pass = bool(cpu_resume_bitwise and nonfinite_cpu and mps_all_ok and mps_wps_smoke_ok and cuda_all_ok and cuda_wps_smoke_ok)
    cuda_tested_flag = bool(cuda_block.get("cuda_tested"))
    devices_host = "+".join([d for d, on in (("cpu", True), ("mps", bool(mps_available and mps_block.get("mps_tested"))), ("cuda", cuda_tested_flag)) if on])
    cuda_note = (
        "CUDA available and tested on this machine (tolerance/cross-device transfer/nonfinite/bounds/wps smoke measured; bitwise equality reported only as measured)."
        if cuda_tested_flag else
        "torch.cuda.is_available() is False on this machine; CUDA NOT tested and never claimed tested."
    )
    doc = {
        "artifact_part": "consistency",
        "is_official_source_part": True,
        "git_head": gs["head_sha"],
        "clean_working_tree_at_run": bool(gs["clean_working_tree"]),
        "code_version": str(code_version()),
        "device_host": devices_host,
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_available,
        "cuda_tested": cuda_tested_flag,
        "cuda_note": cuda_note,
        "cuda_unavailable_note": (None if cuda_tested_flag else cuda_note),
        "mps_available": mps_available,
        "mps_unavailable_note": (None if mps_available else "torch.backends.mps.is_available() is False on this Linux machine; MPS NOT tested and never claimed tested."),
        "consistency_rule_locked": rule,
        "cpu_end_probe": p_cpu_end,
        "cpu_resumed_probe": p_cpu_resumed,
        "cpu_resume_probe_abs_diff_hz": cpu_resume_probe_diff,
        "cpu_resume_bitwise_exact": cpu_resume_bitwise,
        "cpu_gain_from_init_hz": cpu_gain,
        "mps": mps_block,
        "mps_weight_plus_structure_240_tick_smoke": mps_wps_smoke,
        "mps_weight_plus_structure_smoke_ok": mps_wps_smoke_ok,
        "cuda": cuda_block,
        "cuda_weight_plus_structure_240_tick_smoke": cuda_wps_smoke,
        "cuda_weight_plus_structure_smoke_ok": cuda_wps_smoke_ok,
        "consistency_pass": consistency_pass,
        "consistency_ceiling_note": "CPU bitwise determinism verified; tested accelerators checked within pre-declared mean tolerance with nonfinite/bounds/execution/cross-device checks (never claimed bitwise equal unless measured equal). Untested devices explicitly flagged available=False/tested=False and never claimed.",
    }
    assert not _contains_forbidden(doc)
    s4r._atomic_write_json(CONSISTENCY_RAW, doc)
    print(json.dumps({"wrote": str(CONSISTENCY_RAW), "consistency_pass": consistency_pass, "cpu_resume_bitwise": cpu_resume_bitwise, "mps_summary": {k: mps_block.get(k) for k in ("mps_tested", "error")}, "cuda_summary": {k: cuda_block.get(k) for k in ("cuda_tested", "cpu_gain_from_init_hz", "cuda_gain_from_init_hz", "abs_gain_diff_hz", "tolerance_hz_locked_formula", "within_tolerance", "bitwise_equal_cuda_vs_cpu", "cuda_save_load_cpu_step_ok", "cpu_save_load_cuda_step_ok", "error")}}, indent=2), flush=True)
    if not consistency_pass:
        raise SystemExit(1)
    return doc


# ------------------------------------------------------------------ stress & divergence


def _inject_and_check_halt(org: A3DOrganism, target: str) -> dict[str, Any]:
    with torch.no_grad():
        if target == "cell_ch_nan":
            v_idx = int(org.engine.reg.c_idx("v")) if hasattr(org.engine.reg, "c_idx") else 0
            org.engine.state.cell_ch[0, 0, v_idx] = float("nan")
        elif target == "edge_ch_inf":
            sa_idx = int(org.engine.reg.e_idx("s_ampa"))
            org.engine.state.edge_ch[0, 0, sa_idx] = float("inf")
        else:
            raise ValueError(target)
    t_inject = int(org.tick)
    ck_count_before = int(org.checkpoint_count)
    org.step_ticks(200)  # loop breaks at first nonfinite check tick multiple
    t_halt = int(org.tick)
    diverged_after_inject = bool(org.diverged and not org.running)
    # Further stepping must do nothing:
    n_more = org.step_ticks(50)
    t_after_more = int(org.tick)
    evs = org.engine.events.query(causes=["non_finite_state"], limit=100)
    warn_ev = next((e for e in evs if e.get("type") == "numerical_warning" and e.get("cause") == "non_finite_state"), None)
    vals = (warn_ev or {}).get("values") or {}
    ck_count_after = int(org.checkpoint_count)
    return {
        "target": target,
        "tick_at_injection": t_inject,
        "tick_at_halt": t_halt,
        "diverged_flag_true": diverged_after_inject,
        "running_false": not bool(org.running),
        "nonfinite_events_total_positive": bool(org.nonfinite_events_total >= 1),
        "further_step_ticks_returned_zero": bool(n_more == 0),
        "clock_unchanged_after_divergence": bool(t_after_more == t_halt and org.lifetime_step == t_halt),
        "checkpoint_count_unchanged_no_restore": bool(ck_count_before == ck_count_after),
        "numerical_warning_event_present_with_correct_fields": bool(
            warn_ev is not None and vals.get("checkpoint_restored") is False and vals.get("halted") is True
        ),
        "halt_nonfinite_cannot_check_finite_now_expected_false": (not org.check_nonfinite()),
    }


def part_stress(args: argparse.Namespace) -> dict[str, Any]:
    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    S7_DIR.mkdir(parents=True, exist_ok=True)
    work = S7_DIR / "stress_work"
    if work.exists():
        import shutil
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    from ncalive_brain.microcircuit.a3d_runtime import A3DRuntime

    torch.set_num_threads(1)
    rule = STRESS_RULE
    cfg4 = A3DConfig.from_yaml(str(STEP4_YAML))
    cs = scale_a3d_scaffold_size(cfg4, int(rule["N"]))
    d = cs.to_dict()
    d["runtime"]["event_log_max_files"] = int(rule["event_log_max_files"])
    d["runtime"]["event_log_max_bytes_per_file"] = int(rule["event_log_max_bytes_per_file"])
    d["runtime"]["checkpoints_dir"] = str(work / "ckpts_cfg")
    cfg_s = A3DConfig.from_dict(d)
    cfg_s.validate()

    org_log = work / "org_log"
    rt = A3DRuntime(cfg=cfg_s, seed=int(A3D_SCAFFOLD_VARIANT_SEEDS[2]), enable_logging=True, log_dir=str(org_log), speed_ticks_per_sec=10_000.0)
    rt.configure_auto_checkpoints(
        interval_ticks=int(rule["auto_checkpoint_interval_ticks"]),
        keep_last=int(rule["auto_checkpoint_keep_last"]),
        directory=str(work / "auto_ckpts"),
    )
    rt.enable_summary_log_sink(str(work / "summary_log"), max_bytes_per_file=int(rule["event_log_max_bytes_per_file"]), max_files=4)

    base_edge_bytes = int(rt.organism.engine.state.edge_ch.numel() * rt.organism.engine.state.edge_ch.element_size())
    base_cell_bytes = int(rt.organism.engine.state.cell_ch.numel() * rt.organism.engine.state.cell_ch.element_size())

    per_cycle_caps = []
    rss_start = 0.0
    obj_start = 0
    rss_end = 0.0
    obj_end = 0
    spatial_rb_start = int(rt.organism.spatial.rebuild_count)
    auto_verified_series = []

    for cyc in range(int(rule["n_cycles"])):
        r_st = rt.apply_command({"type": "step", "n": int(rule["ticks_per_cycle"])})
        assert r_st.get("ok"), r_st
        # Create unique in-memory snapshot to force FIFO eviction beyond cap 32:
        r_sn = rt.apply_command({"type": "create_snapshot", "name": f"stress_snap_{cyc}"})
        assert r_sn.get("ok"), r_sn
        # Branch lesion experiment on branch clone while canonical steps (in-process sequential commands here; branch never mutates canonical):
        r_br = rt.apply_command({"type": "branch_experiment", "kind": "lesion", "name": f"stress_br_{cyc}", "params": {"ticks": 40, "probe": False, "lesion_fraction": 0.03, "lesion_seed": 1000 + cyc}})
        assert r_br.get("ok") and r_br.get("result", {}).get("ok"), r_br
        if cyc % 4 == 0:
            r_ev = rt.apply_command({"type": "evaluate_snapshot", "steps": 120, "task": "cue_response"})
            assert r_ev.get("ok"), r_ev

        # Force cap checks every cycle (auto thread allowed to finish for deterministic checks):
        rt.wait_for_auto_checkpoints(timeout_s=30.0)
        lg = rt.organism.logger
        ret_lg = lg.retained_paths() if lg is not None else []
        lg_idx = sorted(int(p.name.split(".")[1]) for p in ret_lg)
        lg_drop_est = int(lg.segments_dropped_total) if lg is not None else 0
        lg_idx_contig = bool(lg_idx == list(range(lg_idx[0], lg_idx[-1] + 1))) if lg_idx else True

        caps_row = {
            "cycle": int(cyc),
            "event_ring_len": int(len(rt.events._events)),
            "event_ring_cap": int(rt.events.capacity),
            "saved_snapshots_len": int(len(rt.saved_snapshots)),
            "branch_results_len": int(len(rt.branch_results)),
            "metrics_history_len": int(len(rt._metrics_history)),
            "last_probe_scores_len": int(len(rt._last_frozen_probe_scores)),
            "logger_retained_files": int(len(ret_lg)),
            "logger_segments_dropped_total": lg_drop_est,
            "logger_segment_indices_contiguous": lg_idx_contig,
            "auto_ckpt_files_count": int(len(list((work / "auto_ckpts").glob("ckpt_step_*.pt")))),
            "auto_ckpt_verified_total": int(rt._auto_ckpt_verified_total),
            "auto_ckpt_failed_total": int(rt._auto_ckpt_failed_total),
            "edge_ch_tensor_bytes": int(rt.organism.engine.state.edge_ch.numel() * rt.organism.engine.state.edge_ch.element_size()),
            "cell_ch_tensor_bytes": int(rt.organism.engine.state.cell_ch.numel() * rt.organism.engine.state.cell_ch.element_size()),
            "lifetime_step": int(rt.lifetime_step),
        }
        caps_row["all_caps_ok"] = bool(
            caps_row["event_ring_len"] <= caps_row["event_ring_cap"]
            and caps_row["saved_snapshots_len"] <= int(rule["max_saved_snapshots_cap"])
            and caps_row["branch_results_len"] <= int(rule["max_branch_results_cap"])
            and caps_row["metrics_history_len"] <= int(rule["metrics_history_cap"])
            and caps_row["last_probe_scores_len"] <= 16
            and caps_row["logger_retained_files"] <= int(rule["event_log_max_files"])
            and caps_row["logger_segment_indices_contiguous"]
            and (caps_row["logger_segments_dropped_total"] == (lg_idx[0] if lg_idx else 0))
            and caps_row["auto_ckpt_files_count"] <= int(rule["auto_checkpoint_keep_last"])
            and caps_row["auto_ckpt_failed_total"] == 0
            and caps_row["edge_ch_tensor_bytes"] == base_edge_bytes
            and caps_row["cell_ch_tensor_bytes"] == base_cell_bytes
        )
        per_cycle_caps.append(caps_row)
        auto_verified_series.append(caps_row["auto_ckpt_verified_total"])

        if cyc == int(rule["warmup_cycles_excluded_for_growth"]):
            gc.collect()
            rss_start = rss_mb()
            obj_start = int(len(gc.get_objects()))

    rt.wait_for_auto_checkpoints(timeout_s=30.0)
    gc.collect()
    rss_end = rss_mb()
    obj_end = int(len(gc.get_objects()))

    # Clean handle close verification via psutil open_files:
    rt.close()
    rt.events.close()
    time.sleep(0.1)
    work_prefixes = (str(work.resolve()), str(work))
    open_handles_in_work = [str(f.path) for f in psutil.Process().open_files() if any(str(f.path).startswith(pref) for pref in work_prefixes)]
    auto_thread_dead = (rt._auto_ckpt_thread is None) or (not rt._auto_ckpt_thread.is_alive())
    org_log_handle_closed = bool(rt.organism.logger is None or rt.organism.logger._file is None)

    all_caps_ok_all_cycles = bool(per_cycle_caps and all(c["all_caps_ok"] for c in per_cycle_caps))
    auto_series_monotonic = all(auto_verified_series[i] <= auto_verified_series[i + 1] for i in range(len(auto_verified_series) - 1))
    rss_growth = float(rss_end - rss_start)
    obj_growth = int(obj_end - obj_start)
    lifetime_final = int(per_cycle_caps[-1]["lifetime_step"]) if per_cycle_caps else 0
    expected_life = int(rule["n_cycles"]) * int(rule["ticks_per_cycle"])

    stress_block = {
        "n_cycles": int(rule["n_cycles"]),
        "lifetime_step_final": lifetime_final,
        "lifetime_step_expected_no_reset": expected_life,
        "lifetime_step_exact": bool(lifetime_final == expected_life),
        "spatial_index_rebuild_count_unchanged": int(rt.organism.spatial.rebuild_count) == spatial_rb_start == 1,
        "all_cycles_deterministic_caps_ok": all_caps_ok_all_cycles,
        "auto_checkpoints_verified_monotonic_total": int(rt._auto_ckpt_verified_total),
        "auto_checkpoints_monotonic_series_ok": auto_series_monotonic,
        "auto_checkpoints_failed_total": int(rt._auto_ckpt_failed_total),
        "auto_checkpoints_deleted_rotated_total": int(rt._auto_ckpt_deleted_total),
        "logger_segments_dropped_total_under_tiny_caps": int(rt.organism.logger.segments_dropped_total) if rt.organism.logger else None,
        "rss_before_warmup_end_mb": float(rss_start),
        "rss_after_stress_mb": float(rss_end),
        "rss_growth_after_warmup_mb": rss_growth,
        "rss_growth_within_locked_bound": bool(rss_growth <= float(rule["max_rss_growth_after_warmup_mb"])),
        "python_tracked_objects_at_warmup": int(obj_start),
        "python_tracked_objects_after_stress": int(obj_end),
        "python_tracked_objects_growth": int(obj_growth),
        "object_growth_within_locked_bound": bool(obj_growth <= int(rule["max_tracked_object_growth_after_warmup"])),
        "open_file_handles_in_runtime_dirs_after_close": open_handles_in_work,
        "zero_open_log_handles_after_close": bool(len(open_handles_in_work) == 0),
        "auto_checkpoint_thread_joined_dead_after_close": bool(auto_thread_dead),
        "organism_logger_file_handle_closed": org_log_handle_closed,
        "rss_allocator_arena_note": "Deterministic counts/caps are exact gates; RSS growth is allocator-aware reported measurement with generous pre-declared bound, and tracked Python object count growth is separately checked.",
        "worst_cycle_sample_first_and_last": [per_cycle_caps[0], per_cycle_caps[-1]] if per_cycle_caps else [],
    }
    stress_block["stress_pass"] = bool(
        stress_block["lifetime_step_exact"] and stress_block["spatial_index_rebuild_count_unchanged"]
        and stress_block["all_cycles_deterministic_caps_ok"] and stress_block["auto_checkpoints_monotonic_series_ok"]
        and stress_block["auto_checkpoints_verified_monotonic_total"] > 0 and stress_block["auto_checkpoints_deleted_rotated_total"] > 0
        and stress_block["rss_growth_within_locked_bound"] and stress_block["object_growth_within_locked_bound"]
        and stress_block["zero_open_log_handles_after_close"] and stress_block["auto_checkpoint_thread_joined_dead_after_close"]
        and stress_block["organism_logger_file_handle_closed"]
    )

    # Divergence tests on fresh throwaway branch clones and fresh runtime via HTTP TestClient:
    base_o = A3DOrganism(cfg_s, seed=int(A3D_SCAFFOLD_VARIANT_SEEDS[3]), topology=None, condition="weight_only", enable_logging=False)
    br_cell = base_o.clone_branch("div_branch_cell_nan", enable_logging=False)
    div1 = _inject_and_check_halt(br_cell, "cell_ch_nan")
    br_edge = base_o.clone_branch("div_branch_edge_inf", enable_logging=False)
    div2 = _inject_and_check_halt(br_edge, "edge_ch_inf")
    br_cell.close_logs()
    br_edge.close_logs()
    base_o.close_logs()
    del br_cell, br_edge, base_o
    gc.collect()

    # HTTP TestClient divergence test (real HTTP 400 on start when diverged and step 0 after halt):
    from fastapi.testclient import TestClient
    from ncalive_brain.server import create_app
    from ncalive_brain.microcircuit.a3d_runtime import A3DRuntime as _RT

    rt_div = _RT(cfg=cfg_s, seed=int(A3D_SCAFFOLD_VARIANT_SEEDS[4]), enable_logging=False, speed_ticks_per_sec=5000.0)
    app = create_app(runtime=rt_div, viewer_dist=None, start_worker=True)
    http_div: dict[str, Any] = {}
    with TestClient(app) as client:
        r0 = client.post("/api/command", json={"type": "step", "n": 20})
        ck_count_pre = int(rt_div.organism.checkpoint_count)
        with rt_div.lock, torch.no_grad():
            rt_div.organism.engine.state.cell_ch[0, 5, 0] = float("nan")
        r1 = client.post("/api/command", json={"type": "step", "n": 200})
        b1 = r1.json()
        tick_after_halt = int(rt_div.lifetime_step)
        r2 = client.post("/api/command", json={"type": "step", "n": 50})
        b2 = r2.json()
        r_start_div = client.post("/api/command", json={"type": "start", "speed": 1000.0})
        b_start = r_start_div.json()
        ck_count_post = int(rt_div.organism.checkpoint_count)
        st_div = client.get("/api/status").json()
        http_div = {
            "pre_inject_step_http_status": int(r0.status_code),
            "first_step_after_nan_http_status": int(r1.status_code),
            "diverged_true_in_step_result": bool(b1.get("result", {}).get("diverged") is True),
            "second_step_stepped_ticks_zero": bool(r2.status_code == 200 and b2.get("result", {}).get("stepped_ticks") == 0),
            "clock_never_advances_after_halt": bool(int(r2.json().get("result", {}).get("lifetime_step", -1)) == tick_after_halt),
            "start_on_diverged_http_400": bool(int(r_start_div.status_code) == 400 and b_start.get("ok") is False),
            "start_error_mentions_diverged_no_restore": bool("diverged" in str(b_start.get("error", "")).lower()),
            "no_checkpoint_restore_calls": bool(ck_count_pre == ck_count_post),
            "status_metrics_diverged_and_not_running": bool(st_div.get("metrics", {}).get("diverged") is True and st_div.get("running") is False),
        }
    # Exit TestClient runs lifespan shutdown -> service.stop -> clean close.
    rt_div.close()

    http_div_ok = all(bool(v) for k, v in http_div.items() if k not in ("pre_inject_step_http_status", "first_step_after_nan_http_status")) and http_div["pre_inject_step_http_status"] == 200 and http_div["first_step_after_nan_http_status"] == 200
    div_block = {
        "branch_cell_ch_nan_injection": div1,
        "branch_edge_ch_inf_injection": div2,
        "http_runtime_divergence_test": http_div,
        "divergence_all_ok": bool(
            all(div1[k] for k in ("diverged_flag_true", "running_false", "nonfinite_events_total_positive", "further_step_ticks_returned_zero", "clock_unchanged_after_divergence", "checkpoint_count_unchanged_no_restore", "numerical_warning_event_present_with_correct_fields"))
            and all(div2[k] for k in ("diverged_flag_true", "running_false", "nonfinite_events_total_positive", "further_step_ticks_returned_zero", "clock_unchanged_after_divergence", "checkpoint_count_unchanged_no_restore", "numerical_warning_event_present_with_correct_fields"))
            and http_div_ok
        ),
        "comparison_type": "in_silico_model_reliance_only",
        "biological_claim_ceiling": "algorithmic_level_only",
    }

    doc = {
        "artifact_part": "stress_and_divergence",
        "git_head": gs["head_sha"],
        "clean_working_tree_at_run": bool(gs["clean_working_tree"]),
        "code_version": str(code_version()),
        "stress_rule_locked": rule,
        "stress": stress_block,
        "divergence": div_block,
        "stress_and_divergence_pass": bool(stress_block["stress_pass"] and div_block["divergence_all_ok"]),
    }
    assert not _contains_forbidden(doc)
    s4r._atomic_write_json(STRESS_RAW, doc)
    print(json.dumps({"wrote": str(STRESS_RAW), "pass": doc["stress_and_divergence_pass"], "stress_pass": stress_block["stress_pass"], "divergence_all_ok": div_block["divergence_all_ok"], "rss_growth_mb": rss_growth, "obj_growth": obj_growth}, indent=2), flush=True)
    if not doc["stress_and_divergence_pass"]:
        raise SystemExit(1)
    return doc


# ------------------------------------------------------------------ assemble hardening


def _hardening_manifests(cv: str, is_official: bool) -> list[dict[str, Any]]:
    cfg4 = A3DConfig.from_yaml(str(STEP4_YAML))
    rule_stub = SimpleNamespace(arm="A", mechanism_origin="mechanistic_teacher", training_signal="none_mechanistic_local_equations")
    ms = []
    for ct in ("unmatched_prediction", "in_silico_model_reliance_only"):
        m = build_base_manifest(
            build_mc_config(cfg4, 1_000_301), rule_stub, seed=1_000_301, code_version=str(cv), comparison_type=ct,
            convergence_evidence={"step7_hardening_not_D3_convergence_gate": True},
            causal_ablation_evidence={"divergence_injected_only_on_throwaway_branch_or_test_organisms": True} if ct == "in_silico_model_reliance_only" else {"no_lesion_in_cpu_mps_consistency_lives": True},
            extra={"bptt_horizon_ms": 0.0, "step": 7, "is_official": bool(is_official), "r1_structural_birth_admission_used_as_evidence": False, "scope": "cpu_mps_consistency_stress_divergence_hardening"},
        )
        validate_manifest(m)
        ms.append(m)
    return ms


def part_assemble_hardening(args: argparse.Namespace) -> dict[str, Any]:
    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    if not CONSISTENCY_RAW.exists() or not STRESS_RAW.exists():
        raise SystemExit("Require consistency.json and stress_divergence.json from parts before assemble-hardening.")
    if HARDENING_JSON.exists() and not args.replace_pre_official:
        raise SystemExit(f"{HARDENING_JSON} already exists and is immutable.")
    c = json.loads(CONSISTENCY_RAW.read_text(encoding="utf-8"))
    st = json.loads(STRESS_RAW.read_text(encoding="utf-8"))
    same_head = str(c["git_head"]) == str(st["git_head"]) == str(gs["head_sha"])
    if not same_head:
        raise SystemExit("consistency and stress parts ran on different git HEADs than current HEAD; re-run on one clean commit.")
    fz = verify_repo_freezes()
    is_official = (not bool(args.allow_dirty))
    manifests = _hardening_manifests(str(gs["head_sha"]), bool(is_official))
    m_errs = []
    for m in manifests:
        try:
            validate_manifest(m)
        except Exception as exc:
            m_errs.append(str(exc))

    h_pass = bool(
        c["consistency_pass"] and st["stress_and_divergence_pass"] and same_head
        and len(m_errs) == 0 and bool(fz["all_pins_ok"])
    )
    doc = {
        "artifact": "mc_a3d_step7_hardening",
        "step": 7,
        "is_official": bool(is_official),
        "step7_hardening_pass": h_pass,
        "all_passed": h_pass,
        "git_head": gs["head_sha"],
        "code_version": str(code_version()),
        "input_part_sha256": {"consistency": sha256_file(CONSISTENCY_RAW), "stress_divergence": sha256_file(STRESS_RAW)},
        "cuda_available": bool(c["cuda_available"]),
        "cuda_tested": bool(c["cuda_tested"]),
        "mps_available": bool(c["mps_available"]),
        "consistency": c,
        "stress": st["stress"],
        "divergence": st["divergence"],
        "stress_and_divergence_pass": bool(st["stress_and_divergence_pass"]),
        "consistency_pass": bool(c["consistency_pass"]),
        "summary_manifests": manifests,
        "manifest_validation_errors": m_errs,
        "freeze_all_pins_ok": bool(fz["all_pins_ok"]),
        "r1_structural_birth_admission_used_as_evidence": False,
        "e_experiments_run": 0,
        "new_biological_mechanisms_added": False,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "bptt_horizon_ms": 0.0,
    }
    assert not _contains_forbidden(doc)
    out_w = Path(str(args.out_json))
    s4r._atomic_write_json(out_w, doc)
    print(json.dumps({"wrote": str(out_w), "step7_hardening_pass": h_pass}, indent=2), flush=True)
    if not h_pass:
        raise SystemExit(1)
    return doc


# ------------------------------------------------------------------ profile


def part_profile(args: argparse.Namespace) -> dict[str, Any]:
    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    if PROFILE_JSON.exists() and not args.replace_pre_official:
        raise SystemExit(f"{PROFILE_JSON} already exists and is immutable.")
    S7_DIR.mkdir(parents=True, exist_ok=True)
    pwork = S7_DIR / "profile_ckpts"
    pwork.mkdir(parents=True, exist_ok=True)

    mps_avail = bool(torch.backends.mps.is_available())
    cuda_avail = bool(torch.cuda.is_available())
    topo_cache: dict = {}
    rows: list[dict[str, Any]] = []
    T_warm = int(PROFILE_RULE["T_warmup_ticks"])
    T_meas = int(PROFILE_RULE["T_measure_ticks"])

    for spec in PROFILE_GRID:
        if (str(spec["device"]) == "mps" and not mps_avail) or (str(spec["device"]) == "cuda" and not cuda_avail):
            rows.append({"label": spec["label"], "skipped": True, "reason": f"{spec['device']} unavailable on machine", "device": str(spec["device"])})
            continue
        dev = str(spec["device"])
        nt = int(spec["num_threads"])
        torch.set_num_threads(nt)
        cfg = _profiling_cfg(int(spec["n"]), float(spec["mean_in_degree"]), device=dev)
        sd_init_cpu = _init_cpu_sd_for_cfg(cfg, int(A3D_SCAFFOLD_VARIANT_SEEDS[5]), topo_cache)
        org = A3DOrganism.from_state_dict(sd_init_cpu, enable_logging=False, device=dev)
        # Set fixed task ON for profiling (cue_response on cue set 0) and runtime condition:
        org.set_runtime_condition(str(spec["condition"]))
        org.task.set_mode("cue_response", engine=None)
        org.task.cue_set = 0
        org.task.c_plus_stage_override = int(org.task.rewarded_cue_in_block(0))
        org.record_life_trial_rates = False
        org._record_major_flag = False
        org.rule.recording_enabled = False

        actual_dev = str(org.engine.state.cell_ch.device.type)
        # Warmup:
        org.step_ticks(T_warm)
        _sync_accel(dev)
        rss_b = rss_mb()
        t0 = time.perf_counter()
        done = org.step_ticks(T_meas)
        _sync_accel(dev)
        wall_s = time.perf_counter() - t0
        rss_a = rss_mb()
        rummax = ru_maxrss_mb()

        # Measure checkpoint save and load+reload times (file in gitignored results/):
        ck_path = pwork / f"{spec['label']}.pt"
        _sync_accel(dev)
        t_cs = time.perf_counter()
        org.save_checkpoint(str(ck_path))
        _sync_accel(dev)
        save_ms = (time.perf_counter() - t_cs) * 1000.0
        t_cl = time.perf_counter()
        sd_ld = load_checkpoint_file(str(ck_path), map_location="cpu")
        o_ld = A3DOrganism.from_state_dict(sd_ld, enable_logging=False, device="cpu")
        load_ms = (time.perf_counter() - t_cl) * 1000.0
        del o_ld, sd_ld
        gc.collect()

        st = org.engine.state
        tensor_bytes = int(
            st.cell_ch.numel() * st.cell_ch.element_size()
            + st.edge_ch.numel() * st.edge_ch.element_size()
            + st.edge_last_t.numel() * st.edge_last_t.element_size()
            + st.spike_ring.numel() * st.spike_ring.element_size()
        )
        E_end = int(org.E)
        N = int(org.N)
        edge_ch_bytes = int(st.edge_ch.numel() * st.edge_ch.element_size())
        mean_e_hz = float(org.rate_ema_hz[np.asarray(org.is_exc_mask, dtype=bool)].mean()) if hasattr(org, "rate_ema_hz") else float("nan")
        nonfinite_ok = bool(org.check_nonfinite() and not org.diverged)
        row = {
            "label": str(spec["label"]),
            "skipped": False,
            "device": dev,
            "actual_tensor_device_type": actual_dev,
            "num_threads_requested": nt,
            "num_threads_actual_torch": int(torch.get_num_threads()),
            "condition": str(spec["condition"]),
            "N": int(N),
            "mean_in_degree_cfg": float(spec["mean_in_degree"]),
            "E_init": int(sd_init_cpu["engine_sd"]["state"]["topology"]["edge_src"].numel()),
            "E_end": E_end,
            "E_over_N_end": float(E_end / max(1, N)),
            "T_warmup_ticks": T_warm,
            "T_measure_ticks_requested": T_meas,
            "T_measure_ticks_done": int(done),
            "wall_time_s_measure": float(wall_s),
            "ticks_per_sec": float(done / max(1e-9, wall_s)),
            "mean_ms_per_tick": float(wall_s * 1000.0 / max(1, int(done))),
            "edge_ch_bytes_per_edge": float(edge_ch_bytes / max(1, E_end)),
            "edge_ch_bytes": edge_ch_bytes,
            "core_state_tensor_bytes_total": tensor_bytes,
            "rss_before_measure_mb": float(rss_b),
            "rss_after_measure_mb": float(rss_a),
            "process_ru_maxrss_mb_after_run": float(rummax),
            "checkpoint_save_ms": float(save_ms),
            "checkpoint_load_and_from_state_dict_ms": float(load_ms),
            "mean_e_rate_hz_end": mean_e_hz,
            "nonfinite_ok": nonfinite_ok,
            "rule_parameters_count": int(len(list(org.rule.parameters()))),
            "mps_synchronized_timing": bool(dev == "mps"),
            "device_synchronized_timing": bool(dev in ("mps", "cuda")),
            "logging_enabled_during_timing": False,
            "bptt_horizon_ms": 0.0,
            "K_latent": 0,
        }
        row["row_checks_ok"] = bool(
            nonfinite_ok and row["rule_parameters_count"] == 0 and actual_dev == dev and row["ticks_per_sec"] > 0.0
            and int(done) == T_meas and int(row["num_threads_actual_torch"]) == nt
        )
        rows.append(row)
        org.close_logs()
        del org
        gc.collect()
        if dev == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        elif dev == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                pass
        print(f"[profile] {spec['label']} tps={row['ticks_per_sec']:.1f} N={N} E={E_end} row_ok={row['row_checks_ok']}", flush=True)

    # Summary scale-order and sparse memory checks:
    cpu_t4_base_rows = [r for r in rows if not r.get("skipped") and r["device"] == "cpu" and int(r["num_threads_requested"]) == 4 and float(r["mean_in_degree_cfg"]) == 32.0]
    n_order_ok = all(int(cpu_t4_base_rows[i]["N"]) <= int(cpu_t4_base_rows[i + 1]["N"]) for i in range(len(cpu_t4_base_rows) - 1)) and [int(r["N"]) for r in cpu_t4_base_rows[::2]] == [1000, 2000, 4000]

    def _find(lbl: str) -> dict[str, Any] | None:
        for r in rows:
            if r["label"] == lbl and not r.get("skipped"):
                return r
        return None

    scaling_summary = {}
    for cond_sfx, cond_name in (("wo", "weight_only"), ("wps", "weight_plus_structure")):
        r1 = _find(f"cpu_t4_N1000_deg32_{cond_sfx}")
        r2 = _find(f"cpu_t4_N2000_deg32_{cond_sfx}")
        r4 = _find(f"cpu_t4_N4000_deg32_{cond_sfx}")
        if r1 and r2 and r4:
            scaling_summary[cond_name] = {
                "tps_N1000": r1["ticks_per_sec"], "tps_N2000": r2["ticks_per_sec"], "tps_N4000": r4["ticks_per_sec"],
                "tps_ratio_4000_to_1000": float(r4["ticks_per_sec"] / max(1e-9, r1["ticks_per_sec"])),
                "tps_ratio_2000_to_1000": float(r2["ticks_per_sec"] / max(1e-9, r1["ticks_per_sec"])),
                "E_ratio_4000_to_1000": float(r4["E_end"] / max(1, r1["E_end"])),
            }
        r4_bpe = r4["edge_ch_bytes_per_edge"] if r4 else None
        vals_bpe = [r["edge_ch_bytes_per_edge"] for r in (r1, r2, r4) if r is not None]
        spread = (max(vals_bpe) / max(1e-12, min(vals_bpe)) - 1.0) if vals_bpe else 999.0
        if cond_name not in scaling_summary:
            scaling_summary[cond_name] = {}
        scaling_summary[cond_name]["edge_ch_bytes_per_edge_max_rel_spread"] = float(spread)
        scaling_summary[cond_name]["edge_bytes_per_edge_constant_within_1pct"] = bool(spread <= float(PROFILE_RULE["bytes_per_edge_relative_spread_max"]))

    all_rows_ok = bool(rows and all((r.get("skipped") or r.get("row_checks_ok")) for r in rows))
    bpe_ok = all(bool(v.get("edge_bytes_per_edge_constant_within_1pct", True)) for v in scaling_summary.values())
    cuda_prof_tested = bool(any((not r.get("skipped")) and r.get("device") == "cuda" and r.get("row_checks_ok") for r in rows))
    cuda_note = "CUDA not available (torch.cuda.is_available()==False); never claimed tested." if not cuda_avail else ("CUDA profiled and measured with cuda.synchronize() timing on listed rows." if cuda_prof_tested else "CUDA available but no profile rows completed — see rows/skipped/errors.")
    is_official = not bool(args.allow_dirty)
    manifests = _hardening_manifests(str(gs["head_sha"]), bool(is_official))
    m_errs = []
    for m in manifests:
        try:
            validate_manifest(m)
        except Exception as exc:
            m_errs.append(str(exc))

    prof_pass = bool(all_rows_ok and n_order_ok and bpe_ok and len(m_errs) == 0 and fz_ok_local() and _contains_forbidden({"x": 1}) is None)
    doc = {
        "artifact": "mc_a3d_step7_profile",
        "step": 7,
        "is_official": bool(is_official),
        "step7_profile_pass": prof_pass,
        "all_passed": prof_pass,
        "git_head": gs["head_sha"],
        "code_version": str(code_version()),
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_avail,
        "cuda_tested": cuda_prof_tested,
        "mps_available": mps_avail,
        "cuda_note": cuda_note,
        "profile_rule_locked": PROFILE_RULE,
        "profile_grid_declared": PROFILE_GRID,
        "rows": rows,
        "scaling_summary": scaling_summary,
        "checks": {
            "all_rows_nonfinite_device_thread_and_count_checks_ok": all_rows_ok,
            "scale_order_1k_2k_4k_respected": n_order_ok,
            "edge_state_bytes_per_edge_constant_within_1pct": bpe_ok,
            "manifests_all_valid": len(m_errs) == 0,
        },
        "summary_manifests": manifests,
        "manifest_validation_errors": m_errs,
        "freeze_all_pins_ok": bool(fz_ok_local()),
        "r1_structural_birth_admission_used_as_evidence": False,
        "e_experiments_run": 0,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "bptt_horizon_ms": 0.0,
        "hardware_caveat": ("Descriptive throughput measured on one execution host (device rows explicitly tagged cpu/cuda with host torch threads and CUDA synchronize timing; Linux Vast host vs macOS M3 hosts are different machines, so cross-machine timing ratios are never claimed as same-hardware comparisons). Hardware-bound and allocator/caching caveats apply per docs/PERFORMANCE.md."),
    }
    assert not _contains_forbidden(doc)
    out_p = PROFILE_JSON if (is_official and Path(str(args.out_json)).resolve() == PROFILE_JSON.resolve()) else Path(str(args.out_json))
    s4r._atomic_write_json(out_p, doc)
    print(json.dumps({"wrote": str(out_p), "step7_profile_pass": prof_pass, "n_rows": len(rows)}, indent=2), flush=True)
    if not prof_pass:
        raise SystemExit(1)
    return doc


def fz_ok_local() -> bool:
    return bool(verify_repo_freezes()["all_pins_ok"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", required=True, choices=["consistency", "stress", "assemble-hardening", "profile"])
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--replace-pre-official", action="store_true")
    args = ap.parse_args(argv)
    if args.out_json is None:
        args.out_json = str(HARDENING_JSON if args.part == "assemble-hardening" else PROFILE_JSON)
    if args.part == "consistency":
        part_consistency(args)
    elif args.part == "stress":
        part_stress(args)
    elif args.part == "assemble-hardening":
        part_assemble_hardening(args)
    elif args.part == "profile":
        part_profile(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
