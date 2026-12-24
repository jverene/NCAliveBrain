#!/usr/bin/env python3
"""Microbenchmark actual batched BPTT meta-update loop on CPU vs MPS (G0d gate)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.meta import functional_objective_loss, rollout_window, tbptt_detach


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def run_benchmark_point(
    p: dict[str, int],
    device_name: str,
    num_threads: int,
    warmup: int = 2,
    timed: int = 6,
    with_task: bool = False,
) -> dict[str, Any]:
    torch.set_num_threads(int(num_threads))
    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        return {"skipped": True, "reason": "MPS not available"}

    B = int(p["B"])
    N = int(p["N"])
    T_win = int(p["T_win"])
    mean_in_deg = float(p["mean_in_degree"])
    K_lat = int(p["K_latent"])

    overrides: dict[str, Any] = {
        "graph": {"num_cells": N, "mean_in_degree": mean_in_deg},
        "input_diet": {"K_latent": K_lat, "edge_hidden": 32, "edge_layers": 2, "learn_log_tau": True},
        "plasticity": {"plasticity_interval_ticks": 5},
    }
    if with_task:
        period_ms = float(T_win)
        cue_dur = max(10.0, round(0.05 * period_ms, 1))
        rw_dur = max(10.0, round(0.05 * period_ms, 1))
        rw_delay = max(10.0, round(0.35 * period_ms, 1))
        sens_d = 5.0
        if sens_d + cue_dur + rw_delay + rw_dur > period_ms:
            raise ValueError("benchmark task phases do not fit in T_win")
        overrides["task"] = {
            "name": "delayed_reward_cue",
            "period_ms": period_ms,
            "sensory_delay_ms": sens_d,
            "cue_duration_ms": cue_dur,
            "reward_delay_ms": rw_delay,
            "reward_duration_ms": rw_dur,
        }
    else:
        overrides["task"] = {"name": "none"}

    cfg = MicrocircuitConfig.for_arm("E-strict", seed=101, overrides=overrides)
    cfg.device = device_name
    eng = MicrocircuitEngine(cfg, B=B, device=device, dtype=torch.float32)
    eng.rule.set_frozen(False)
    eng.rule.model.log_tau.requires_grad_(True)
    opt = torch.optim.Adam(eng.rule.parameters(), lr=1e-3)

    task = None
    if with_task:
        from ncalive_brain.microcircuit.tasks import create_task_for_engine
        task = create_task_for_engine(cfg, eng.topo)
        task.phase_origin_tick = 0
        eng.set_task(task)
        readout_mask = task.readout_mask
    else:
        readout_mask = torch.zeros(N, dtype=torch.bool, device=device)
        readout_mask[: max(8, N // 20)] = True

    def current_target_hz() -> torch.Tensor:
        if task is not None:
            tgt, _ = task.target_and_menv_matrix(
                eng.tick, T_win, B, device=device, dtype=torch.float32
            )
            return tgt * (1000.0 / float(cfg.plant.dt_ms))
        tgt = torch.zeros((T_win, B), device=device, dtype=torch.float32)
        tgt[T_win // 3 : 2 * T_win // 3] = 8.0
        return tgt

    def one_meta_update() -> dict[str, float]:
        opt.zero_grad(set_to_none=True)
        target_rate_hz = current_target_hz()
        spk, v = rollout_window(eng, T_win, surrogate=True, surrogate_temp=2.0)
        loss, parts = functional_objective_loss(
            spk, v, eng.state, target_rate_hz, readout_mask,
            w_task=1.0, w_rate=0.01, w_energy=0.001, min_mean_rate_hz=0.5, max_mean_rate_hz=25.0,
        )
        loss.backward()
        opt.step()
        tbptt_detach(eng)
        return parts

    try:
        for _ in range(warmup):
            one_meta_update()
        sync_device(device)
        wall_times = []
        last_parts = None
        for _ in range(timed):
            t0 = time.perf_counter()
            last_parts = one_meta_update()
            sync_device(device)
            wall_times.append(time.perf_counter() - t0)
    except Exception as e:
        return {
            "device": device_name,
            "num_threads": num_threads,
            "B": B, "N": N, "E": eng.E, "T_win": T_win, "K_latent": K_lat,
            "error": f"{type(e).__name__}: {e}",
        }

    mean_ms = 1000.0 * sum(wall_times) / len(wall_times)
    sorted_ms = sorted(wall_times)
    median_ms = 1000.0 * sorted_ms[len(sorted_ms) // 2]
    peak_mps = None
    mps_current = None
    mps_driver = None
    if device.type == "mps":
        try:
            mps_current = int(torch.mps.current_allocated_memory())
            mps_driver = int(torch.mps.driver_allocated_memory())
            if hasattr(torch.mps, "max_memory_allocated"):
                peak_mps = int(torch.mps.max_memory_allocated())
        except Exception:
            pass
    return {
        "device": device_name,
        "num_threads": num_threads,
        "B": B,
        "N": N,
        "E": eng.E,
        "T_win_ms": T_win * float(cfg.plant.dt_ms),
        "K_latent": K_lat,
        "mean_meta_update_ms": mean_ms,
        "median_meta_update_ms": median_ms,
        "min_meta_update_ms": 1000.0 * min(wall_times),
        "simulated_biological_ms_per_wall_sec": (T_win * float(cfg.plant.dt_ms) * B) / (mean_ms / 1000.0),
        "per_organism_ms_simulated_per_wall_sec": (T_win * float(cfg.plant.dt_ms)) / (mean_ms / 1000.0),
        "peak_mps_allocated_bytes": peak_mps,
        "mps_current_allocated_bytes": mps_current,
        "mps_driver_allocated_bytes": mps_driver,
        "last_parts": last_parts,
        "mean_spike_rate_hz_in_window": float(last_parts["mean_rate_hz"]) if last_parts else None,
        "n_trainable_params": sum(p.numel() for p in eng.rule.parameters() if p.requires_grad),
        "with_task": bool(with_task),
        "final_mean_m_env_abs": float(eng.state.m_env.abs().mean().detach().item()),
        "edge_head_rows_per_BET": float(eng.state.counters["edge_head_rows_evaluated"]) / max(1, eng.B * eng.E * T_win * (warmup + timed)),
    }


def run_frozen_runtime_point(N: int, mean_in_deg: float, device_name: str, num_threads: int) -> dict[str, Any]:
    torch.set_num_threads(int(num_threads))
    device = torch.device(device_name)
    cfg = MicrocircuitConfig.for_arm(
        "E-strict",
        seed=55,
        overrides={
            "graph": {"num_cells": N, "mean_in_degree": mean_in_deg},
            "input_diet": {"K_latent": 8},
            "params": {"edge_init_out_std": 0.05},
        },
    )
    eng = MicrocircuitEngine(cfg, B=1, device=device, dtype=torch.float32)
    eng.rule.set_frozen(True)
    eng.plasticity_enabled = True
    exc_mask = torch.tensor(eng.topo.phenotype_cell["is_exc"] > 0.5, device=device)
    try:
        with torch.no_grad():
            eng.step(200, check_nonfinite=False)
            sync_device(device)
            n_timed = 500 if N >= 4000 else 1000
            t0 = time.perf_counter()
            rate_acc = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(n_timed):
                eng.step_one()
                rate_acc += eng.state.spike_now[0, exc_mask].float().mean()
            sync_device(device)
            dt_wall = time.perf_counter() - t0
            rate_acc_val = float(rate_acc.item())
        sim_ms = n_timed * float(cfg.plant.dt_ms)
        return {
            "device": device_name,
            "num_threads": num_threads,
            "N": N,
            "E": eng.E,
            "mean_in_degree": mean_in_deg,
            "ticks_measured": n_timed,
            "wall_sec": dt_wall,
            "ticks_per_sec": n_timed / dt_wall,
            "biological_ms_per_wall_sec": sim_ms / dt_wall,
            "mean_e_rate_hz": (rate_acc_val / n_timed) * 1000.0 / float(cfg.plant.dt_ms),
            "edge_rows_materialized_per_tick_over_E": eng.state.counters["edge_rows_materialized"] / max(1, eng.E * (n_timed + 200)),
        }
    except Exception as e:
        return {"device": device_name, "num_threads": num_threads, "N": N, "error": f"{type(e).__name__}: {e}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="docs/data/mc_device_benchmark.json")
    ap.add_argument(
        "--part", choices=("all", "bptt", "task_bptt", "runtime"), default="all"
    )
    args = ap.parse_args()

    out_path = ROOT / args.out
    existing = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    if "results" in existing and "pre_pair_compaction_archive" not in existing:
        existing["pre_pair_compaction_archive"] = {
            "note": "Earlier pre-optimization run before pair-compaction and padded-table hot path (cross-batch union [B, K_union] MLP, repeat_interleave arrivals). Retained only to document why pair-compaction and padded gathers were adopted; NOT current performance.",
            "results": existing.pop("results"),
        }
    elif "results" in existing:
        existing.pop("results")

    points = [
        {"B": 16, "N": 256, "mean_in_degree": 30, "T_win": 50, "K_latent": 8},
        {"B": 32, "N": 256, "mean_in_degree": 30, "T_win": 50, "K_latent": 8},
        {"B": 16, "N": 512, "mean_in_degree": 40, "T_win": 50, "K_latent": 8},
        {"B": 16, "N": 256, "mean_in_degree": 30, "T_win": 100, "K_latent": 8},
    ]
    configs_to_run = [("cpu", 4), ("cpu", 8)]
    if torch.backends.mps.is_available():
        configs_to_run.append(("mps", 1))

    if args.part in ("all", "bptt"):
        results = []
        for dev, nthreads in configs_to_run:
            for p in points:
                r = run_benchmark_point(p, dev, nthreads)
                results.append(r)
                tag = f"{dev}(threads={nthreads}) B={p['B']} N={p['N']} T={p['T_win']}"
                if "error" in r:
                    print(f"{tag}: ERROR {r['error']}", flush=True)
                else:
                    print(
                        f"{tag}: {r['mean_meta_update_ms']:.1f} ms/meta-update "
                        f"(E={r['E']}, rate={r['mean_spike_rate_hz_in_window']:.2f} Hz, "
                        f"{r['per_organism_ms_simulated_per_wall_sec']:.1f} bio-ms/s per organism)",
                        flush=True,
                    )
        existing["bptt_meta_update"] = results

    if args.part in ("all", "task_bptt"):
        task_points = [
            {"B": 16, "N": 256, "mean_in_degree": 30, "T_win": 200, "K_latent": 8},
            {"B": 16, "N": 256, "mean_in_degree": 30, "T_win": 400, "K_latent": 8},
        ]
        task_cfgs = [("cpu", 4), ("cpu", 8)]
        if torch.backends.mps.is_available():
            task_cfgs.append(("mps", 1))
        task_results = []
        for dev, nthreads in task_cfgs:
            for p in task_points:
                r = run_benchmark_point(p, dev, nthreads, warmup=1, timed=3, with_task=True)
                task_results.append(r)
                tag = f"TASK {dev}(t={nthreads}) B={p['B']} N={p['N']} T={p['T_win']}"
                if "error" in r:
                    print(f"{tag}: ERROR {r['error']}", flush=True)
                else:
                    print(
                        f"{tag}: {r['mean_meta_update_ms']:.1f} ms/meta-update "
                        f"(rate={r['mean_spike_rate_hz_in_window']:.2f} Hz, M_env_end={r['final_mean_m_env_abs']:.3f}, "
                        f"head_rows/(B*E*T)={r.get('edge_head_rows_per_BET', 0):.4f})",
                        flush=True,
                    )
        existing["bptt_meta_update_with_task"] = task_results
        existing["protocol"] = {
            "loop": "MicrocircuitEngine.step_one(surrogate=True) over T_win ms inside differentiable_tau_rates + functional_objective_loss + loss.backward() + Adam step + tbptt_detach; pair-compacted lazy MLP on exactly touched (batch, edge) pairs; M_env=0 baseline schedule (reward-pulse extra load measured separately in D1).",
            "warmup_meta_updates": 2,
            "timed_meta_updates": 6,
            "timing_note": "Wall-clock per meta-update with torch.mps.synchronize() before and after each timed block on MPS. Pair-compacted hot path has zero repeat_interleave and zero .item() calls in plasticity/touch.",
        }

    if args.part in ("all", "runtime"):
        runtime_results = []
        for dev, nt in [("cpu", 1), ("cpu", 4), ("mps", 1)]:
            if dev == "mps" and not torch.backends.mps.is_available():
                continue
            for N in (1000, 4000):
                r = run_frozen_runtime_point(N, 40.0, dev, nt)
                runtime_results.append(r)
                if "error" in r:
                    print(f"runtime {dev} N={N}: ERROR {r['error']}", flush=True)
                else:
                    print(
                        f"runtime {dev}(t={nt}) N={N} E={r['E']}: {r['ticks_per_sec']:.0f} ticks/s "
                        f"({r['biological_ms_per_wall_sec']:.0f} bio-ms/s), mean E rate {r['mean_e_rate_hz']:.2f} Hz",
                        flush=True,
                    )
        existing["frozen_runtime_throughput"] = runtime_results

    existing["code_version"] = code_version()
    try:
        import subprocess
        pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True, check=False).stdout
        existing["power_state"] = {
            "lowpowermode": next((line.strip() for line in pm.splitlines() if "lowpowermode" in line), "unknown")
        }
    except Exception:
        existing["power_state"] = {"lowpowermode": "unknown"}
    existing["platform"] = platform.platform()
    existing["torch_version"] = torch.__version__
    existing["mps_available"] = bool(torch.backends.mps.is_available())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
