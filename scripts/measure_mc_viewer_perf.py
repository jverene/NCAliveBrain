#!/usr/bin/env python3
"""Measure microcircuit viewer FPS and sim steps/s SEPARATELY on real headless Chrome + `serve-mc`.

Writes tracked `docs/data/mc_viewer_perf.json`. Uses free ports and its own process groups only
(start_new_session=True, killed in finally via os.killpg on own PIDs — never touches other servers).
Viewer FPS is measured three ways (independent CDP requestAnimationFrame counter over timed window,
viewer DOM `#kpi-fps` text from its own `currentFps` loop, and server `metrics.viewer_fps` updated via
WS `report_viewer_metrics`). Sim throughput is measured independently via `Delta step / Delta wall_s`
from `/api/status` and compared with server EMA `metrics.sim_steps_per_second`.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect as ws_connect

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from verify_viewer_e2e import find_chrome, free_port, http_get_json

SPEED_SETTINGS = ["200", "1000", "0"]


def main() -> None:
    t_start = time.perf_counter()
    port = free_port()
    dbg_port = free_port()
    py = str(ROOT / ".venv" / "bin" / "python")
    tmpdir = tempfile.mkdtemp(prefix="mc_viewer_perf_")
    srv_cmd = [
        "taskpolicy", "-a", py, "-m", "ncalive_brain.cli", "serve-mc",
        "--config", "configs/microcircuit/v1_laminar.yaml",
        "--n-cells", "1000",
        "--port", str(port),
        "--speed", "200",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    srv = subprocess.Popen(srv_cmd, cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True)
    chrome = None
    ws = None
    rows = []
    exceptions: list[str] = []
    console_errors: list[str] = []

    try:
        ready = False
        t0 = time.time()
        while time.time() - t0 < 45:
            try:
                st = http_get_json(f"http://127.0.0.1:{port}/api/status")
                if st.get("config", {}).get("engine_kind") == "microcircuit":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.3)
        if not ready:
            raise RuntimeError("serve-mc failed to become ready")

        chrome_bin = find_chrome()
        chrome = subprocess.Popen(
            [
                chrome_bin, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                "--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader",
                "--ignore-gpu-blocklist", "--mute-audio", "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                "--window-size=1440,920", f"--remote-debugging-port={dbg_port}", f"--user-data-dir={tmpdir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        ws_url = None
        t1 = time.time()
        while time.time() - t1 < 25:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{dbg_port}/json/list", timeout=1.0) as r:
                    targets = json.loads(r.read().decode("utf-8"))
                for t in targets:
                    if t.get("type") == "page":
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                pass
            time.sleep(0.2)
        if not ws_url:
            raise RuntimeError("Chrome DevTools endpoint unavailable")

        ws = ws_connect(ws_url, max_size=32 * 1024 * 1024, legacy=True)
        msg_id = 0

        def send_cmd(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            mid = msg_id
            ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
            deadline = time.time() + 30
            while time.time() < deadline:
                raw = ws.recv(timeout=25)
                data = json.loads(raw)
                if data.get("method") == "Runtime.exceptionThrown":
                    d = data.get("params", {}).get("exceptionDetails", {})
                    txt = d.get("exception", {}).get("description") or d.get("text", "")
                    exceptions.append(str(txt))
                elif data.get("method") == "Runtime.consoleAPICalled":
                    p = data.get("params", {})
                    if p.get("type") == "error":
                        args_s = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
                        console_errors.append(args_s)
                if data.get("id") == mid:
                    if "error" in data:
                        raise RuntimeError(f"CDP error for {method}: {data['error']}")
                    return data.get("result", {})
            raise TimeoutError(f"CDP timeout on {method}")

        def js(expr: str):
            res = send_cmd("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
            if res.get("exceptionDetails"):
                raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
            return res.get("result", {}).get("value")

        send_cmd("Runtime.enable")
        send_cmd("Page.enable")
        send_cmd("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        tw = time.time()
        while time.time() - tw < 30:
            n_ok = js("window.ncaliveBrain ? window.ncaliveBrain.store.nAlloc : 0") if True else 0
            if n_ok and n_ok > 0:
                break
            time.sleep(0.5)
        n_alloc = int(js("window.ncaliveBrain ? window.ncaliveBrain.store.nAlloc : 0"))
        if n_alloc <= 0:
            raise RuntimeError("viewer did not initialize store.nAlloc")

        js("if (document.getElementById('btn-play').textContent !== 'Pause') document.getElementById('btn-play').click(); true")
        time.sleep(2.0)

        for sp in SPEED_SETTINGS:
            js(f"(() => {{ const s = document.getElementById('sel-speed'); s.value='{sp}'; s.dispatchEvent(new Event('change')); return s.value; }})()")
            time.sleep(2.5)
            raf_res = js(
                "new Promise(resolve => { let frames = 0; const t0 = performance.now(); "
                "function tick() { frames += 1; const dt = performance.now() - t0; "
                "if (dt < 3000.0) { requestAnimationFrame(tick); } else { resolve({frames: frames, duration_ms: dt, raf_fps: frames * 1000.0 / dt}); } } "
                "requestAnimationFrame(tick); })"
            )
            st_after = http_get_json(f"http://127.0.0.1:{port}/api/status")
            # Also measure server sim steps/s independently over a clean 3.0 s HTTP window (no CDP round-trip in timing interval)
            st_a = http_get_json(f"http://127.0.0.1:{port}/api/status")
            ta = time.perf_counter()
            time.sleep(3.0)
            tb = time.perf_counter()
            st_b = http_get_json(f"http://127.0.0.1:{port}/api/status")

            def metric(st: dict, key: str):
                m = st.get("metrics") or {}
                if key in m and m[key] is not None:
                    return m[key]
                return st.get(key)

            step_a = int(st_a.get("step", st_a.get("lifetime_step", 0)))
            step_b = int(st_b.get("step", st_b.get("lifetime_step", 0)))
            sps_delta = (step_b - step_a) / max(1e-9, tb - ta)
            raf_fps = float(raf_res["raf_fps"])
            dom_fps_txt = str(js("document.getElementById('kpi-fps').textContent"))
            try:
                dom_fps = float(dom_fps_txt.replace(",", ""))
            except ValueError:
                dom_fps = None
            rows.append(
                {
                    "speed_dropdown_value": sp,
                    "speed_budget_label": "Max (unthrottled)" if sp == "0" else f"{sp} ticks/s target",
                    "server_running": bool(st_b.get("running")),
                    "server_step_start": step_a,
                    "server_step_end": step_b,
                    "sim_steps_per_sec_delta_over_wall": float(sps_delta),
                    "sim_steps_per_sec_window_sec": float(tb - ta),
                    "server_sim_steps_per_second_ema": float(metric(st_b, "sim_steps_per_second") or 0.0),
                    "viewer_rAF_fps_measured": float(raf_fps),
                    "viewer_rAF_frames": int(raf_res["frames"]),
                    "viewer_rAF_duration_ms": float(raf_res["duration_ms"]),
                    "viewer_dom_kpi_fps": dom_fps,
                    "server_viewer_fps_reported_by_client": float(metric(st_b, "viewer_fps") or 0.0),
                    "dom_kpi_sps_text": str(js("document.getElementById('kpi-sps').textContent")),
                }
            )
            print(
                f"[mc viewer perf] speed={sp}: rAF_fps={raf_fps:.2f} dom_fps={dom_fps} server_viewer_fps={rows[-1]['server_viewer_fps_reported_by_client']:.2f} "
                f"sim_sps_delta={sps_delta:.2f} server_sps_ema={rows[-1]['server_sim_steps_per_second_ema']:.2f} running={rows[-1]['server_running']}",
                flush=True,
            )

        st_init = http_get_json(f"http://127.0.0.1:{port}/api/status")
        out = {
            "record_type": "measured_microcircuit_viewer_fps_and_sim_throughput",
            "engine_kind": "microcircuit",
            "config": "configs/microcircuit/v1_laminar.yaml",
            "n_cells": 1000,
            "renderer": "headless Chrome SwiftShader WebGL (--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader)",
            "chrome_flags_note": "headless=new, disable-background-timer-throttling, disable-renderer-backgrounding, disable-backgrounding-occluded-windows",
            "status_config_snapshot": st_init.get("config"),
            "measurements": rows,
            "all_windows_running": all(r["server_running"] and r["server_step_end"] > r["server_step_start"] for r in rows),
            "viewer_fps_positive_all_windows": all(r["viewer_rAF_fps_measured"] > 0 for r in rows),
            "zero_uncaught_js_exceptions": len(exceptions) == 0,
            "zero_console_errors": len(console_errors) == 0,
            "uncaught_js_exceptions": exceptions,
            "console_errors": console_errors,
            "uncapped_offline_sim_reference": "See PERFORMANCE.md R3 table: mechanistic A N=1000 deg=40 threads=4 measured 1295.4 ticks/s without viewer/browser (separate protocol from live viewer server loop).",
            "wall_time_sec": time.perf_counter() - t_start,
        }
        p_out = ROOT / "docs" / "data" / "mc_viewer_perf.json"
        p_out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[mc viewer perf] wrote {p_out} (all_windows_running={out['all_windows_running']}, viewer_fps_positive_all_windows={out['viewer_fps_positive_all_windows']})", flush=True)
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass
        for proc in (chrome, srv):
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
        time.sleep(1.5)
        for proc in (chrome, srv):
            if proc is not None and proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except Exception:
                    pass
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
