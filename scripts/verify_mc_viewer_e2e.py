#!/usr/bin/env python3
"""End-to-end real-browser verification of microcircuit viewer via `serve-mc` CLI and Chrome CDP.

Spins up `ncalive-brain serve-mc` (V1 laminar N=800 arm A) on a free non-default port with
`taskpolicy -a` app scheduling priority, launches headless Chrome with SwiftShader WebGL,
connects via CDP (same proven pattern as legacy `verify_viewer_e2e.py`), and runs 18 checks:
- server healthy, microcircuit engine_kind in status/snapshot, static viewer served
- Chrome DevTools endpoint up; page connects WS and renders WebGL canvas with engineKind microcircuit
- non-zero synapses rendered; cell_class codes populated; no latent channels leaked in snapshot JSON
- Play button advances server lifetime and viewer lifetime label
- cell_class and region/layer colour modes switch cleanly; laminar region names (L2/3, L4, L5, L6)
- canvas click selects cell; inspector shows microcircuit named membrane voltage/conductances and hidden=[]
- speed dropdown command updates runtime speed; stimulation button triggers stimulation events
- pathway button populates DOWNSTREAM info; Regions & Health connectivity metric renders
- reward_pulse & set_plasticity commands ok; set_online_learning(true) rejected (frozen f_theta guard)
- apply_lesion tagged in_silico_model_reliance_only with lost_synapses>0 and continuous lifetime
- checkpoint save & resume via API preserves step under live server; pause stops step advance; screenshot
- zero uncaught JS exceptions and zero console.error messages

Usage:
  .venv/bin/python scripts/verify_mc_viewer_e2e.py [--summary-json docs/data/mc_viewer_e2e_summary.json]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from websockets.sync.client import connect as ws_connect

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from verify_viewer_e2e import find_chrome, free_port, http_get_json


def http_post_json(url: str, body: dict, allow_error_status: bool = False):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=20.0) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        if allow_error_status:
            try:
                return e.code, json.loads(raw)
            except Exception:
                return e.code, {"raw": raw}
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cells", type=int, default=800)
    ap.add_argument("--speed", type=float, default=300.0)
    ap.add_argument("--summary-json", type=str, default="docs/data/mc_viewer_e2e_summary.json")
    ap.add_argument("--screenshot", type=str, default="results/mc_viewer_e2e/mc_viewer_e2e.png")
    args = ap.parse_args()

    port = free_port()
    dbg_port = free_port()
    py = str(ROOT / ".venv" / "bin" / "python")
    srv_cmd = [
        "taskpolicy", "-a", py, "-m", "ncalive_brain.cli", "serve-mc",
        "--config", "configs/microcircuit/v1_laminar.yaml",
        "--n-cells", str(int(args.n_cells)),
        "--port", str(port),
        "--speed", str(float(args.speed)),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), str(detail)))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    srv = subprocess.Popen(srv_cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    chrome = None
    tmpdir = tempfile.mkdtemp(prefix="ncalive_mc_chrome_")
    exceptions: list[str] = []
    console_errors: list[str] = []
    t0_all = time.time()

    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < 35:
            if srv.poll() is not None:
                err = srv.stderr.read().decode(errors="replace") if srv.stderr else ""
                raise RuntimeError(f"serve-mc exited early: {err[-1500:]}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.2)
        st_init = http_get_json(f"http://127.0.0.1:{port}/api/status") if ready else {}
        check("serve-mc HTTP server healthy with engine_kind=microcircuit", bool(ready and st_init.get("config", {}).get("engine_kind") == "microcircuit"), f"ready={ready} step={st_init.get('step')}")

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as r:
            html = r.read().decode("utf-8")
        check("Built viewer index.html served at /", "NCAlive Brain" in html and "/assets/" in html)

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
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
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
        check("Headless Chrome DevTools endpoint available", bool(ws_url))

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
        tw = time.time()
        while time.time() - tw < 30:
            drain(0.5)
            n_ok = js("window.ncaliveBrain ? window.ncaliveBrain.store.nAlloc : 0")
            if n_ok and n_ok > 0 and js("document.getElementById('conn-status').textContent") == "connected":
                break
        drain(1.0)

        check(
            "Page connects WS, renders WebGL canvas, and store engineKind is microcircuit",
            bool(
                js("document.getElementById('conn-status').textContent === 'connected' && !!document.querySelector('#viewport canvas')")
                and js("window.ncaliveBrain && window.ncaliveBrain.store.engineKind === 'microcircuit'")
                and int(js("window.ncaliveBrain.store.nAlloc") or 0) == int(args.n_cells)
            ),
            f"nAlloc={js('window.ncaliveBrain.store.nAlloc')}",
        )

        kpi_syn = js("document.getElementById('kpi-syn').textContent")
        check("Viewer receives non-zero synapse counts", int(str(kpi_syn).replace(",", "") or 0) > 0, f"kpi-syn={kpi_syn}")

        snap_api = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false&max_edges=100")
        snap_txt = json.dumps(snap_api)
        cc_len = int(js("window.ncaliveBrain.store.cellClass ? window.ncaliveBrain.store.cellClass.length : 0") or 0)
        cc_distinct = int(js("window.ncaliveBrain ? new Set(Array.from(window.ncaliveBrain.store.cellClass || [])).size : 0") or 0)
        check(
            "Microcircuit cell_class populated and zero latent channels in snapshot payload",
            cc_len == int(args.n_cells) and cc_distinct >= 3 and "e_lat_" not in snap_txt and "cell_h_" not in snap_txt and snap_api.get("engine_kind") == "microcircuit",
            f"cellClass len={cc_len} distinct={cc_distinct} latent_absent={'e_lat_' not in snap_txt and 'cell_h_' not in snap_txt}",
        )

        # Play button live advance
        step0_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        js("document.getElementById('btn-play').click()")
        drain(1.5)
        step1_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        drain(1.5)
        step2_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        check("Play button runs simulation and server lifetime advances", step1_srv > step0_srv and step2_srv > step1_srv, f"steps {step0_srv} -> {step1_srv} -> {step2_srv}")

        lbl_a = int(str(js("document.getElementById('lbl-step').textContent")).replace(",", ""))
        lbl_b = lbl_a
        tpoll = time.time()
        while time.time() - tpoll < 12:
            drain(1.0)
            lbl_b = int(str(js("document.getElementById('lbl-step').textContent")).replace(",", ""))
            if lbl_b > lbl_a:
                break
        check("Viewer lifetime step label updates live", lbl_b > lbl_a, f"label {lbl_a} -> {lbl_b}")

        # Colour modes + laminar regions
        js("(() => { const s = document.getElementById('sel-color-mode'); s.value='cell_class'; s.dispatchEvent(new Event('change')); })()")
        drain(0.8)
        cm1 = js("document.getElementById('sel-color-mode').value")
        js("(() => { const s = document.getElementById('sel-color-mode'); s.value='region'; s.dispatchEvent(new Event('change')); })()")
        drain(0.8)
        rn = js("window.ncaliveBrain.store.regionNames")
        check(
            "Microcircuit cell_class and region/layer colour modes switch cleanly",
            cm1 == "cell_class" and rn == ["L2/3", "L4", "L5", "L6"],
            f"cm1={cm1} regionNames={rn}",
        )

        # Canvas click selection + inspector microcircuit fields
        rect = js("(() => { const r = document.querySelector('#viewport canvas').getBoundingClientRect(); return {x:r.left, y:r.top, w:r.width, h:r.height}; })()")
        offsets = [(ox, oy) for oy in (-90, -60, -30, 0, 30, 60, 90) for ox in (-120, -90, -60, -30, 0, 30, 60, 90, 120)]
        selected_ok = False
        for ox, oy in offsets:
            x = rect["x"] + rect["w"] / 2 + ox
            y = rect["y"] + rect["h"] / 2 + oy
            send_cmd("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
            send_cmd("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
            drain(0.35)
            ci_id = js("document.getElementById('ci-id').textContent")
            if ci_id and ci_id != "Cell #—":
                selected_ok = True
                break
        mc_txt = str(js("document.getElementById('mc-named-fields').textContent") or "") if selected_ok else ""
        sel_id = int(js("window.ncaliveBrain.store.selectedId") if selected_ok else 0)
        cd_api = http_get_json(f"http://127.0.0.1:{port}/api/cell/{sel_id}") if selected_ok else {}
        check(
            "Clicking viewport selects cell; microcircuit inspector shows named v/g/fields and no latent channels",
            bool(selected_ok and "MC named" in mc_txt and "v=" in mc_txt and cd_api.get("hidden") == [] and "v_mv" in cd_api.get("microcircuit", {}) and "e_lat_" not in json.dumps(cd_api)),
            f"selected={sel_id} mc_txt={mc_txt[:80]}",
        )

        # Speed dropdown + pathway + Regions tab (combined UI controls check or separate)
        js("(() => { const s = document.getElementById('sel-speed'); s.value='200'; s.dispatchEvent(new Event('change')); })()")
        drain(0.8)
        snap_sp = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false")
        check("Speed dropdown command updates microcircuit runtime speed", abs(float(snap_sp.get("speed", 0.0)) - 200.0) < 1e-6, f"speed={snap_sp.get('speed')}")

        # Pathway button
        js("document.getElementById('btn-path-down').click()")
        drain(0.8)
        pi_txt = str(js("document.getElementById('path-info').textContent") or "")
        check("Pathway button populates DOWNSTREAM pathway inspector", "DOWNSTREAM" in pi_txt.upper(), pi_txt[:80])

        # Stimulate button (region sample target so no dependency on selection) and stimulation events visible
        ev_pre = http_get_json(f"http://127.0.0.1:{port}/api/events?types=stimulation&limit=100")["events"]
        js("(() => { const s = document.getElementById('sel-stim-target'); s.value='region'; s.dispatchEvent(new Event('change')); })()")
        js("document.getElementById('btn-stimulate').click()")
        drain(1.5)
        ev_post = http_get_json(f"http://127.0.0.1:{port}/api/events?types=stimulation&limit=100")["events"]
        check("Viewer stimulate button applies external drive and logs stimulation events", len(ev_post) > len(ev_pre), f"stimulation events {len(ev_pre)} -> {len(ev_post)}")

        # Regions & Health tab
        js("(() => { document.querySelector('.tab[data-tab=\"regions\"]').click(); })()")
        drain(1.2)
        comp_txt = js("document.getElementById('st-comp').textContent")
        js("(() => { document.querySelector('.tab[data-tab=\"inspector\"]').click(); })()")
        check("Regions & Health tab renders connectivity metrics on microcircuit", comp_txt not in ("—", "", None), f"st-comp={comp_txt}")

        # Plasticity / reward API + frozen f_theta guard
        st_rp, r_rp = http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "reward_pulse", "amplitude": 1.0, "duration_ms": 20})
        st_ol, r_ol = http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "set_online_learning", "enabled": True}, allow_error_status=True)
        check("Reward pulse API works and online f_theta training rejected by API", st_rp == 200 and r_rp.get("ok") and st_ol == 400 and r_ol.get("ok") is False, f"reward={st_rp} online_train_status={st_ol}")

        # Lesion via API tracked with comparison_type and continuous lifetime
        step_pre_l = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        st_l, r_l = http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "apply_lesion", "target": "synapses", "mode": "random", "fraction": 0.05, "only_exc": True})
        drain(1.0)
        st_after_l = http_get_json(f"http://127.0.0.1:{port}/api/status")
        lesions = st_after_l["metrics"].get("lesions", [])
        check(
            "Lesion command removes synapses with in_silico_model_reliance_only tag and same lifetime continues",
            bool(st_l == 200 and r_l.get("ok") and r_l.get("result", {}).get("comparison_type") == "in_silico_model_reliance_only" and len(lesions) >= 1 and lesions[-1]["lesion_size"]["lost_synapses"] > 0 and st_after_l["step"] >= step_pre_l),
            f"lost_syn={lesions[-1]['lesion_size']['lost_synapses'] if lesions else 0} step {step_pre_l}->{st_after_l['step']}",
        )

        # Checkpoint save & resume via HTTP under running server
        st_ck, r_ck = http_post_json(f"http://127.0.0.1:{port}/api/checkpoint", {"path": f"results/mc_viewer_e2e/ui_ckpt_{int(time.time())}.pt"})
        saved_step = int(r_ck.get("lifetime_step", -1)) if isinstance(r_ck, dict) else -1
        drain(0.6)
        st_rs, r_rs = http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "resume_checkpoint", "path": r_ck.get("path", "")})
        resumed_step = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        check("Checkpoint save and resume via HTTP preserve lifetime step on microcircuit server", st_ck == 200 and r_ck.get("ok") and st_rs == 200 and r_rs.get("ok") and abs(resumed_step - saved_step) <= max(5, int(args.speed) // 5), f"saved={saved_step} after_resume={resumed_step}")

        # Pause + screenshot
        js("if (document.getElementById('btn-play').textContent === 'Pause') document.getElementById('btn-play').click();")
        drain(1.0)
        step_pa = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        drain(1.0)
        step_pb = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        shot = send_cmd("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        out_path = ROOT / args.screenshot
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(shot["data"]))
        check("Pause stops lifetime advance and live viewer screenshot captured", step_pb == step_pa and out_path.exists() and out_path.stat().st_size > 10000, f"paused steps {step_pa}->{step_pb} shot={out_path}")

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
        try:
            os.killpg(srv.pid, signal.SIGTERM)
        except Exception:
            srv.terminate()
        try:
            srv.wait(timeout=5)
        except Exception:
            try:
                os.killpg(srv.pid, signal.SIGKILL)
            except Exception:
                srv.kill()
            srv.wait(timeout=5)

    passed_n = sum(1 for c in checks if c[1])
    failed = [c for c in checks if not c[1]]
    summary_obj = {
        "total_checks": len(checks),
        "passed": passed_n,
        "failed": len(failed),
        "all_passed": len(failed) == 0,
        "engine_kind": "microcircuit",
        "n_cells": int(args.n_cells),
        "wall_time_sec": time.time() - t0_all,
        "uncaught_js_exceptions": exceptions,
        "console_errors": console_errors,
        "checks": [{"name": c[0], "passed": c[1], "detail": c[2]} for c in checks],
    }
    sum_path = ROOT / args.summary_json
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nMicrocircuit Viewer E2E summary: {passed_n}/{len(checks)} checks passed -> {sum_path}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
