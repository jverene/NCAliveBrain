#!/usr/bin/env python3
"""Profile NCAlive Brain simulation and rendering separately (PRD §0.9, §13).

Default profiles 1,000-cell smoke and 10,000-cell default development configs on CPU
and MPS (where available) BEFORE any larger scale is allowed. Configs exceeding 10,000
cells require --allow-stretch (PRD §0.9: report measured performance before increasing
scale; default runs report 1k and 10k first).

Reports: steps/s (pure compute throughput and full-runtime throughput with plasticity
and rewiring), per-stage ms breakdown, memory (RSS and tensor bytes), active cells, edge
counts, spatial-index rebuild cost, checkpoint save/load duration, and optionally
rendered frames/s from a live browser session (--viewer-fps).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Remove scripts/ from sys.path BEFORE importing torch: otherwise this file named
# `profile.py` shadows the Python standard library `profile` module when cProfile loads.
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if Path(p or ".").resolve() != SCRIPT_DIR]

import argparse
import json
import os
import socket
import subprocess
import tempfile
import time
import urllib.request
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil
import torch

from ncalive_brain.config import BrainConfig, load_config
from ncalive_brain.devices import report_devices, resolve_device
from ncalive_brain.runtime import BrainRuntime


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def measure_viewer_fps(cfg_dict: dict[str, Any], duration_s: float = 5.0) -> dict[str, Any]:
    """Measure rendered FPS and effective steps/s in a real headless Chrome browser session."""
    from websockets.sync.client import connect as ws_connect

    chrome_cands = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    ]
    chrome_bin = next((c for c in chrome_cands if Path(c).exists()), None)
    if chrome_bin is None:
        return {"available": False, "reason": "Chrome binary not found"}

    port, dbg_port = _free_port(), _free_port()
    srv_code = (
        "import uvicorn\n"
        "from ncalive_brain.server import create_app\n"
        f"app = create_app(config={repr(cfg_dict)}, start_worker=True)\n"
        f"uvicorn.run(app, host='127.0.0.1', port={port}, log_level='warning', access_log=False)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    srv_log_path = Path(tempfile.mkstemp(prefix="ncalive_prof_srv_", suffix=".log")[1])
    srv_log_f = open(srv_log_path, "w+")
    srv = subprocess.Popen(
        [sys.executable, "-c", srv_code], cwd=str(ROOT), env=env,
        stdout=srv_log_f, stderr=srv_log_f, text=True,
    )
    chrome = None
    tmpdir = tempfile.mkdtemp(prefix="ncalive_prof_chrome_")
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 30:
            if srv.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.2)
        if not ready:
            srv_log_f.flush()
            txt = srv_log_path.read_text(errors="replace")
            raise RuntimeError(f"Viewer profile server failed to start (poll={srv.poll()}): {txt[-2000:]}")
        chrome = subprocess.Popen(
            [
                chrome_bin, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                "--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader",
                "--ignore-gpu-blocklist", "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                "--mute-audio", "--window-size=1440,920", f"--remote-debugging-port={dbg_port}",
                f"--user-data-dir={tmpdir}", "about:blank",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        ws_url = None
        t1 = time.time()
        while time.time() - t1 < 25:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{dbg_port}/json/list", timeout=1) as r:
                    for t in json.loads(r.read().decode()):
                        if t.get("type") == "page":
                            ws_url = t["webSocketDebuggerUrl"]
                            break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.2)
        if not ws_url:
            return {"available": False, "reason": "CDP not ready"}

        ws = ws_connect(ws_url, legacy=True)
        mid = 0

        def call(method: str, params: dict | None = None) -> dict:
            nonlocal mid
            mid += 1
            ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
            while True:
                m = json.loads(ws.recv(timeout=15))
                if m.get("id") == mid:
                    return m.get("result", {})

        def js(expr: str) -> Any:
            r = call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
            return r.get("result", {}).get("value")

        call("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        try:
            call("Page.bringToFront")
        except Exception:
            pass

        # Wait until snapshot loaded
        tw = time.time()
        while time.time() - tw < 25:
            time.sleep(0.5)
            n = js("window.ncaliveBrain ? window.ncaliveBrain.store.nAlloc : 0")
            if n and n > 0:
                break

        js("(() => { document.getElementById('btn-play').click(); })()")
        time.sleep(2.0)  # warm up

        # Measure RAF frame count inside browser over duration_s via promise so exact frames counted
        frames_expr = f"""
        new Promise(resolve => {{
          let count = 0;
          const start = performance.now();
          function tick() {{
            count++;
            if (performance.now() - start < {duration_s * 1000.0}) requestAnimationFrame(tick);
            else {{ const el = (performance.now() - start) / 1000.0; resolve({{ fps: count / el, elapsed_s: el }}); }}
          }}
          requestAnimationFrame(tick);
        }})
        """
        call("Runtime.evaluate", {"expression": "window.__p0 = performance.now()", "returnByValue": True})
        s0 = int(http_json(f"http://127.0.0.1:{port}/api/status")["step"])
        res = call("Runtime.evaluate", {"expression": frames_expr, "awaitPromise": True, "returnByValue": True})
        val = res.get("result", {}).get("value") or {}
        fps = val.get("fps")
        exact_s = float(val.get("elapsed_s") or duration_s)
        s1 = int(http_json(f"http://127.0.0.1:{port}/api/status")["step"])
        eff_sps = (s1 - s0) / max(exact_s, 1e-3)
        m = http_json(f"http://127.0.0.1:{port}/api/status")["metrics"]
        ws.close()
        return {
            "available": True,
            "rendered_fps": round(float(fps), 3) if fps is not None else None,
            "effective_steps_per_second_with_viewer": round(eff_sps, 3),
            "renderer_note": "Headless Chrome SwiftShader software WebGL (not a discrete GPU benchmark); drawn synapses capped by viewer slider default.",
            "viewer_duration_s_exact": round(exact_s, 3),
            "sim_steps_per_second_metric": m.get("sim_steps_per_second"),
            "browser_window_s_check": round(exact_s, 3),
        }
    finally:
        if chrome is not None:
            chrome.terminate()
            try:
                chrome.wait(timeout=5)
            except Exception:
                chrome.kill()
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            srv.kill()
        try:
            srv_log_f.close()
        except Exception:
            pass


def http_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5.0) as r:
        return json.loads(r.read().decode())


def profile_one(
    cfg_path: Path,
    device_name: str,
    steps: int,
    do_viewer: bool,
    out_dir: Path,
) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    dev = resolve_device(device_name, strict=False)
    device_str = str(dev)
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    rt = BrainRuntime(cfg, device=dev)
    build_ms = (time.perf_counter() - t0) * 1000.0
    torch_threads = torch.get_num_threads()

    cells, si = rt.state.cells, rt.spatial
    pos_np = cells.position[: cells.n_allocated].detach().cpu().numpy()
    alive_np = cells.alive[: cells.n_allocated].detach().cpu().numpy()
    t1 = time.perf_counter()
    si.rebuild_if_needed(pos_np, alive_np, rt.state.geometry_version, force=True)
    forced_rebuild_ms = (time.perf_counter() - t1) * 1000.0
    rebuilds_before = si.rebuild_count

    # Pure compute full-runtime steps/s in metrics-interval chunks so stage timings are per-window averages
    m_int = int(cfg.metrics_interval)
    n_chunks = max(1, steps // m_int)
    total_steps = n_chunks * m_int
    stage_sums: dict[str, float] = {}
    stage_max: dict[str, float] = {}
    walls: list[float] = []
    with torch.no_grad():
        for _ in range(n_chunks):
            tc = time.perf_counter()
            rt.step(m_int)
            walls.append(time.perf_counter() - tc)
            tm = rt.metrics.latest.get("step_timings_ms", {})
            for k, v in tm.items():
                stage_sums[k] = stage_sums.get(k, 0.0) + float(v)
                stage_max[k] = max(stage_max.get(k, 0.0), float(v))
    total_wall = sum(walls)
    pure_sps = total_steps / max(total_wall, 1e-9)
    stage_mean_ms = {k: round(v / n_chunks, 4) for k, v in sorted(stage_sums.items(), key=lambda kv: -kv[1])}

    rebuilds_after = si.rebuild_count
    rss_after_mb = proc.memory_info().rss / (1024 * 1024)

    # Activity-only baseline (plasticity + structural rewiring off, fresh runtime)
    cfg_act = load_config(cfg_path)
    cfg_act.plasticity.enabled = False
    cfg_act.structural.enabled = False
    rt_act = BrainRuntime(cfg_act, device=dev)
    rt_act.step(min(m_int, 20))
    step_before_act = rt_act.lifetime_step
    ta = time.perf_counter()
    rt_act.step(min(total_steps, max(200, m_int * 10)))
    act_wall = time.perf_counter() - ta
    act_steps_done = rt_act.lifetime_step - step_before_act
    act_sps = act_steps_done / max(act_wall, 1e-9)

    # Checkpoint save + fresh resume duration
    ck_path = out_dir / f"_bench_ckpt_{cfg.geometry.num_cells}_{device_str}.pt"
    ck_info = rt.save_checkpoint(ck_path, emit_event=False)
    tl = time.perf_counter()
    rt_loaded = BrainRuntime.from_checkpoint(ck_path, device=dev)
    load_ms = (time.perf_counter() - tl) * 1000.0
    step_preserved = rt_loaded.lifetime_step == rt.lifetime_step
    try:
        ck_path.unlink()
    except OSError:
        pass

    # Rebuild cost check on fixed positions: number of rebuilds during steps should be 0 (or == geometry changes)
    m = rt.metrics.latest
    result: dict[str, Any] = {
        "config": str(cfg_path.relative_to(ROOT) if cfg_path.is_absolute() else cfg_path),
        "device_requested": device_name,
        "device_resolved": device_str,
        "torch_num_threads": torch_threads,
        "num_cells_capacity": int(cfg.budgets.max_cells),
        "n_allocated": int(cells.n_allocated),
        "alive_cells": int(m.get("alive_cells", 0)),
        "active_cells": int(m.get("active_cells", 0)),
        "initial_synapses": int(rt.build_info.get("initial_synapses", 0)) if hasattr(rt, "build_info") else None,
        "synapse_count_final": int(len(rt.state.synapses)),
        "geometric_neighbors_mean_est": round(
            float((rt._geom_edge_index.shape[1]) / max(1, cells.n_allocated)), 2
        ) if rt._geom_edge_index is not None else None,
        "hidden_channels": int(cfg.state.hidden_channels),
        "scaffold_build_ms": round(build_ms, 3),
        "spatial_index_forced_rebuild_ms": round(forced_rebuild_ms, 3),
        "spatial_index_lazy_rebuilds_during_steps": int(rebuilds_after - rebuilds_before),
        "steps_measured": total_steps,
        "pure_sim_steps_per_second_full_runtime": round(pure_sps, 3),
        "activity_only_steps_per_second": round(act_sps, 3),
        "wall_s_for_measured_steps": round(total_wall, 3),
        "stage_mean_ms_per_step": stage_mean_ms,
        "stage_max_window_mean_ms": {k: round(v, 3) for k, v in sorted(stage_max.items(), key=lambda kv: -kv[1])[:6]},
        "rss_before_mb": round(rss_before_mb, 2),
        "rss_after_mb": round(rss_after_mb, 2),
        "rss_delta_mb": round(rss_after_mb - rss_before_mb, 2),
        "tensor_state_mb": m.get("tensor_state_mb"),
        "total_wiring_length": round(float(m.get("total_wiring_length", 0.0)), 2),
        "mean_in_degree": round(float(m.get("in_degree_mean", 0.0)), 3),
        "checkpoint_save_ms": ck_info["duration_ms"],
        "checkpoint_load_and_restore_ms": round(load_ms, 3),
        "checkpoint_step_preserved": bool(step_preserved),
    }
    if do_viewer:
        cfg_v = cfg.to_dict()
        cfg_v["device"] = device_str
        result["viewer"] = measure_viewer_fps(cfg_v)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["configs/smoke.yaml", "configs/fixed_scaffold.yaml"])
    ap.add_argument("--devices", nargs="*", default=["cpu", "mps"])
    ap.add_argument("--steps", type=int, default=300, help="Fast-step count measured per config/device")
    ap.add_argument("--viewer-fps", action="store_true", help="Also measure live rendered FPS via headless Chrome")
    ap.add_argument("--allow-stretch", action="store_true", help="Allow >10k cell configs (only after 1k/10k reported)")
    ap.add_argument("--out-dir", default="results/profiles")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # PRD §0.9 gate: report 1k and 10k before increasing scale
    max_requested = 0
    for c in args.configs:
        cpath = Path(c)
        if not cpath.is_absolute():
            cpath = ROOT / cpath
        n_cells = load_config(cpath).geometry.num_cells
        max_requested = max(max_requested, n_cells)
    default_1k_10k_present = any(
        load_config((ROOT / c) if not Path(c).is_absolute() else Path(c)).geometry.num_cells in (1000, 10000)
        for c in args.configs
    )
    if max_requested > 10000 and not args.allow_stretch:
        raise SystemExit(
            f"Refusing to profile {max_requested} cells before 1k/10k profiling is recorded. "
            "Run default 1k and 10k profiles first (or pass --allow-stretch once documented)."
        )

    all_results: dict[str, Any] = {
        "devices_report": report_devices(),
        "timestamp_unix": time.time(),
        "profiles": [],
    }

    for dev in args.devices:
        resolved = str(resolve_device(dev, strict=False))
        if dev == "cuda" and resolved != "cuda":
            print(f"[SKIP] CUDA requested but not available on this machine", flush=True)
            continue
        if dev == "mps" and resolved != "mps":
            print(f"[SKIP] MPS requested but not available on this machine", flush=True)
            continue
        for c in args.configs:
            cpath = Path(c)
            if not cpath.is_absolute():
                cpath = ROOT / cpath
            print(f"Profiling {cpath.name} on {dev} (steps={args.steps})...", flush=True)
            res = profile_one(cpath, dev, args.steps, args.viewer_fps and resolved == "cpu", out_dir)
            all_results["profiles"].append(res)
            print(
                f"  {dev} N={res['n_allocated']} syn={res['synapse_count_final']}: full={res['pure_sim_steps_per_second_full_runtime']} steps/s, "
                f"act_only={res['activity_only_steps_per_second']} steps/s, RSS+={res['rss_delta_mb']} MB, "
                f"ckpt save/load={res['checkpoint_save_ms']}/{res['checkpoint_load_and_restore_ms']} ms",
                flush=True,
            )
            if "viewer" in res and res["viewer"].get("available"):
                print(f"  viewer: rendered FPS={res['viewer']['rendered_fps']}, effective steps/s with viewer={res['viewer']['effective_steps_per_second_with_viewer']}", flush=True)

    out_file = out_dir / f"profile_latest.json"
    out_file.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Wrote profile results to {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
