#!/usr/bin/env python3
"""End-to-end browser verification of the NCAlive Brain viewer and runtime API.

Spins up a real uvicorn server (CPU BrainRuntime, smoke 1000 cells by default),
launches headless Chrome with software WebGL (SwiftShader), connects via Chrome
DevTools Protocol over websockets, and checks:
- built static viewer is served and mounts a canvas with a WebGL context
- WebSocket connects and receives synapse/cell data
- Play button starts background simulation and lifetime step advances live
- clicking cells in the 3D viewport populates the Cell Inspector
- switching color mode / region filters works without errors
- zero uncaught JS exceptions and zero console.error messages

Usage:
  .venv/bin/python scripts/verify_viewer_e2e.py [--cells 1000] [--screenshot /tmp/ncalive_viewer.png]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect as ws_connect

ROOT = Path(__file__).resolve().parent.parent
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "google-chrome",
    "chromium",
]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5.0) as r:
        return json.loads(r.read().decode("utf-8"))


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if c.startswith("/") and Path(c).exists():
            return c
        if not c.startswith("/"):
            from shutil import which

            p = which(c)
            if p:
                return p
    raise RuntimeError("Chrome/Chromium not found on this machine")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, default=1000)
    ap.add_argument("--screenshot", default="/tmp/ncalive_brain_viewer.png")
    ap.add_argument("--keep-open-seconds", type=float, default=0.0)
    args = ap.parse_args()

    port = free_port()
    dbg_port = free_port()
    cfg = {
        "seed": 42,
        "device": "cpu",
        "geometry": {"num_cells": args.cells},
        "task": {"name": "delayed_xor"},
        "default_speed_steps_per_sec": 250.0,
    }
    cfg_json = json.dumps(cfg)
    server_code = (
        "import uvicorn\n"
        "from ncalive_brain.server import create_app\n"
        f"app = create_app(config={cfg_json!r}, start_worker=True)\n"
        f"uvicorn.run(app, host='127.0.0.1', port={port}, log_level='warning', access_log=False)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    srv = subprocess.Popen(
        [str(ROOT / ".venv" / "bin" / "python"), "-c", server_code],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    chrome = None
    tmpdir = tempfile.mkdtemp(prefix="ncalive_chrome_")
    exceptions: list[str] = []
    console_errors: list[str] = []

    try:
        # Wait for API readiness
        t0 = time.time()
        ready = False
        while time.time() - t0 < 25:
            if srv.poll() is not None:
                err = srv.stderr.read().decode(errors="replace") if srv.stderr else ""
                raise RuntimeError(f"Server exited early: {err}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.15)
        check("Runtime HTTP server becomes healthy", ready)
        if not ready:
            return 1

        # Check index and asset serving directly
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as r:
            html = r.read().decode("utf-8")
            check("Built viewer index.html served at /", "NCAlive Brain" in html and "/assets/" in html)

        chrome_bin = find_chrome()
        chrome = subprocess.Popen(
            [
                chrome_bin,
                "--headless=new",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--enable-unsafe-swiftshader",
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--ignore-gpu-blocklist",
                "--mute-audio",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
                "--disable-backgrounding-occluded-windows",
                f"--window-size=1440,920",
                f"--remote-debugging-port={dbg_port}",
                f"--user-data-dir={tmpdir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Find page websocket
        ws_url = None
        t1 = time.time()
        while time.time() - t1 < 20:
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
        check("Headless Chrome DevTools endpoint available", bool(ws_url))
        if not ws_url:
            return 1

        ws = ws_connect(ws_url, max_size=32 * 1024 * 1024, legacy=True)
        msg_id = 0

        def send_cmd(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            mid = msg_id
            ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
            deadline = time.time() + 15
            while time.time() < deadline:
                raw = ws.recv(timeout=15)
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
            raise TimeoutError(f"CDP timeout waiting for {method}")

        def drain(duration_s: float) -> None:
            end = time.time() + duration_s
            while True:
                rem = end - time.time()
                if rem <= 0.01:
                    break
                try:
                    raw = ws.recv(timeout=min(0.15, rem))
                except Exception:
                    continue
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

        def js(expr: str):
            res = send_cmd("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
            if res.get("exceptionDetails"):
                raise RuntimeError(f"JS eval exception: {res['exceptionDetails']}")
            return res.get("result", {}).get("value")

        send_cmd("Runtime.enable")
        send_cmd("Page.enable")
        send_cmd("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        try:
            send_cmd("Page.bringToFront")
        except Exception:
            pass
        # Poll until connected and initial snapshot populated (up to 25s on loaded machines)
        tw = time.time()
        while time.time() - tw < 25:
            drain(0.5)
            n_ok = js("window.ncaliveBrain ? window.ncaliveBrain.store.nAlloc : 0")
            if n_ok and n_ok > 0 and js("document.getElementById('conn-status').textContent") == "connected":
                break
        drain(1.0)

        check(
            "Page connects WebSocket and renders a WebGL canvas",
            js("document.getElementById('conn-status').textContent === 'connected' && !!document.querySelector('#viewport canvas')"),
            f"conn={js('document.getElementById(\"conn-status\").textContent')}",
        )
        syn_drawn_txt = js("document.getElementById('lbl-syn-count').textContent")
        kpi_syn = js("document.getElementById('kpi-syn').textContent")
        check("Viewer receives non-zero synapse counts", int(str(kpi_syn).replace(",", "") or 0) > 0, f"{syn_drawn_txt} | kpi={kpi_syn}")

        # Click Start/Play to run live simulation; verify both server-side clock and viewer label
        before_btn = js("document.getElementById('btn-play').textContent")
        step0_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        js("document.getElementById('btn-play').click()")
        drain(1.5)
        step1_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        drain(1.5)
        step2_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        check(
            "Play button runs simulation and server lifetime advances",
            step1_srv > step0_srv and step2_srv > step1_srv,
            f"server steps {step0_srv} -> {step1_srv} -> {step2_srv} (initial btn '{before_btn}')",
        )
        # Viewer label must eventually reflect advancing lifetime (poll up to 12s for slow SwiftShader)
        lbl_a = int(str(js("document.getElementById('lbl-step').textContent")).replace(",", ""))
        lbl_b = lbl_a
        tpoll = time.time()
        while time.time() - tpoll < 12:
            drain(1.0)
            lbl_b = int(str(js("document.getElementById('lbl-step').textContent")).replace(",", ""))
            if lbl_b > lbl_a:
                break
        check("Viewer lifetime step label updates live", lbl_b > lbl_a, f"label steps {lbl_a} -> {lbl_b}")

        # Switch color mode to region for clear region visualization check
        js("(() => { const s = document.getElementById('sel-color-mode'); s.value='region'; s.dispatchEvent(new Event('change')); })()")
        drain(0.5)

        # Try canvas click at several nearby offsets to select a real 3D point
        rect = js("(() => { const r = document.querySelector('#viewport canvas').getBoundingClientRect(); return {x:r.left, y:r.top, w:r.width, h:r.height}; })()")
        offsets = [(ox, oy) for oy in (-90, -60, -30, 0, 30, 60, 90) for ox in (-120, -90, -60, -30, 0, 30, 60, 90, 120)]
        selected_ok = False
        for ox, oy in offsets:
            x = rect["x"] + rect["w"] / 2 + ox
            y = rect["y"] + rect["h"] / 2 + oy
            send_cmd("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
            send_cmd("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
            drain(0.4)
            ci_id = js("document.getElementById('ci-id').textContent")
            if ci_id and ci_id != "Cell #—":
                selected_ok = True
                break
        check("Clicking 3D viewport selects a cell and populates inspector", selected_ok, f"inspector id = {js('document.getElementById(\"ci-id\").textContent')}")

        if selected_ok:
            has_trace = js("document.getElementById('ci-pos').textContent !== '—' && document.getElementById('ci-deg').textContent !== '—'")
            check("Inspector shows position, degrees and state fields", bool(has_trace))

        # Pause to keep deterministic clean screenshot state with positions & regions
        js("if (document.getElementById('btn-play').textContent === 'Pause') document.getElementById('btn-play').click();")
        drain(0.8)

        # Pathway buttons and Regions & Health tab checks
        js("document.getElementById('btn-path-down').click()")
        drain(0.8)
        pi_txt = js("document.getElementById('path-info').textContent")
        check("Pathway button populates pathway inspector", bool(pi_txt) and 'DOWNSTREAM' in pi_txt.upper(), str(pi_txt)[:80])

        js("(() => { document.querySelector('.tab[data-tab=\"regions\"]').click(); })()")
        drain(1.2)
        comp_txt = js("document.getElementById('st-comp').textContent")
        check("Regions & Health tab renders connectivity metrics", comp_txt not in ('—', ''), f"connected components = {comp_txt}")
        js("(() => { document.querySelector('.tab[data-tab=\"inspector\"]').click(); })()")

        step_pre_l = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        js("""fetch('/api/command', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({type:'apply_lesion', target:'synapses', mode:'random', fraction:0.02})}).then(r=>r.text())""")
        drain(1.5)
        st_l = http_get_json(f"http://127.0.0.1:{port}/api/status")
        lesions = st_l["metrics"].get("lesions", [])
        check("Lesion intervention tracked and same lifetime continues", len(lesions) >= 1 and lesions[-1]["lesion_size"]["lost_synapses"] > 0 and st_l["step"] >= step_pre_l,
              f"lesion cases={len(lesions)}, lost_syn={lesions[-1]['lesion_size']['lost_synapses'] if lesions else None}, step {step_pre_l}->{st_l['step']}")

        # Screenshot via CDP
        shot = send_cmd("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        out_path = Path(args.screenshot)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(shot["data"]))
        check("Screenshot captured from live rendered viewer", out_path.exists() and out_path.stat().st_size > 10000, str(out_path))

        # Also screenshot task learning / activity view after running learning briefly
        js("(() => { const s = document.getElementById('sel-color-mode'); s.value='activity'; s.dispatchEvent(new Event('change')); })()")
        js("if (document.getElementById('btn-play').textContent !== 'Pause') document.getElementById('btn-play').click();")
        drain(2.0)
        if args.keep_open_seconds > 0:
            drain(args.keep_open_seconds)
        shot2 = send_cmd("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        out2 = out_path.with_name(out_path.stem + "_activity" + out_path.suffix)
        out2.write_bytes(base64.b64decode(shot2["data"]))
        print(f"Second activity screenshot saved: {out2}", flush=True)

        check("Zero uncaught JavaScript exceptions", len(exceptions) == 0, "; ".join(exceptions[:3]))
        check("Zero browser console.error messages", len(console_errors) == 0, "; ".join(console_errors[:3]))

        ws.close()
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

    failed = [c for c in checks if not c[1]]
    print(f"\nViewer E2E summary: {len(checks) - len(failed)}/{len(checks)} checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
