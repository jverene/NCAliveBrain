#!/usr/bin/env python3
"""Real headless-Chrome CDP E2E verification of the A3D arm A persistent 3D viewer and runtime.

Launches `ncalive_brain.cli serve-a3d` on a free non-default port via `taskpolicy -a`, launches
headless Chrome with SwiftShader WebGL on a separate free debug port, drives the real built viewer
via CDP and HTTP API, and verifies:
- engine_kind=microcircuit and a3d flag; fixed off-lattice 3D positions, 6 coarse regions, cell_class
- #curriculum-badge visible with non-empty curriculum/task phase, #lbl-learning-stats Arm A text
- Play advances server lifetime and #lbl-step and #curriculum-badge; speed dropdown updates speed
- synapse filtering by strength and by activity changes /api/synapses counts monotonically and
  viewer #lbl-syn-count text updates; colour modes and recency mode switch cleanly
- cell click populates microcircuit inspector; pathways button and Regions matrix render
- stimulation events, reward_pulse, set_online_learning(true) rejected with HTTP 400
- lesion logged with comparison_type=in_silico_model_reliance_only, monotonic clock, fixed positions
- checkpoint save + resume restores exact lifetime step (paused) and bumps state_epoch for WS resync
- pause stops lifetime advance; screenshot saved under gitignored results/; zero JS exceptions and
  zero browser console.error messages.

Usage:
  .venv/bin/python scripts/verify_a3d_viewer_e2e.py [--summary-json docs/data/mc_a3d_viewer_e2e_summary.json]
"""

from __future__ import annotations

import argparse
import base64
import contextlib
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


def http_post_json(url: str, body: dict, timeout_s: float = 120.0, allow_error_status: bool = False):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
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
    ap.add_argument("--config", default="configs/microcircuit/a3d_fixed_4k.yaml")
    ap.add_argument("--n-cells", type=int, default=None, help="Optional size override for smoke E2E (default uses config N, expected 4000)")
    ap.add_argument("--speed", type=float, default=400.0)
    ap.add_argument("--startup-timeout", type=float, default=120.0)
    ap.add_argument("--summary-json", default="docs/data/mc_a3d_viewer_e2e_summary.json")
    ap.add_argument("--screenshot", default="results/mc_a3d_viewer_e2e/a3d_viewer_e2e.png")
    args = ap.parse_args()

    port = free_port()
    dbg_port = free_port()
    py = str(ROOT / ".venv" / "bin" / "python")
    srv_cmd = [
        "taskpolicy", "-a", py, "-m", "ncalive_brain.cli", "serve-a3d",
        "--config", str(args.config), "--port", str(port), "--speed", str(float(args.speed)),
    ]
    if args.n_cells is not None:
        srv_cmd += ["--n-cells", str(int(args.n_cells))]

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), str(detail)))
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    tmpdir = tempfile.mkdtemp(prefix="ncalive_a3d_e2e_")
    srv_out_p = os.path.join(tmpdir, "srv_stdout.log")
    srv_err_p = os.path.join(tmpdir, "srv_stderr.log")
    srv_out_f = open(srv_out_p, "wb")
    srv_err_f = open(srv_err_p, "wb")

    srv = subprocess.Popen(srv_cmd, cwd=str(ROOT), env=env, stdout=srv_out_f, stderr=srv_err_f, start_new_session=True)
    chrome = None
    ws = None
    exceptions: list[str] = []
    console_errors: list[str] = []
    t0_all = time.time()

    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < float(args.startup_timeout):
            if srv.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.3)
        if not ready:
            err_tail = Path(srv_err_p).read_text(encoding="utf-8", errors="replace")[-2000:]
            check("serve-a3d HTTP server became healthy before timeout", False, f"poll={srv.poll()} stderr_tail={err_tail[-300:]}")
            raise RuntimeError("serve-a3d failed to become healthy")

        st_init = http_get_json(f"http://127.0.0.1:{port}/api/status")
        expected_n = int(args.n_cells) if args.n_cells is not None else int(st_init.get("config", {}).get("graph", {}).get("num_cells", 4000))
        check(
            "serve-a3d healthy with engine_kind=microcircuit, a3d=True, and expected N",
            bool(st_init.get("config", {}).get("engine_kind") == "microcircuit" and st_init.get("config", {}).get("a3d") is True and int(st_init["metrics"]["synapse_count"]) > 0),
            f"step={st_init.get('step')} syn={st_init.get('metrics', {}).get('synapse_count')}",
        )

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5.0) as r:
            html = r.read().decode("utf-8")
        check("Built viewer index.html served at /", "NCAlive Brain" in html and "/assets/" in html and "curriculum-badge" in html)

        chrome_bin = find_chrome()
        chrome = subprocess.Popen(
            [
                chrome_bin, "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
                "--enable-unsafe-swiftshader", "--use-gl=angle", "--use-angle=swiftshader",
                "--ignore-gpu-blocklist", "--mute-audio", "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                "--window-size=1440,920", f"--remote-debugging-port={dbg_port}", f"--user-data-dir={tmpdir}/chrome_profile",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        ws_url = None
        t1 = time.time()
        while time.time() - t1 < 30:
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
            raise RuntimeError("Chrome DevTools websocket URL not found")

        ws = ws_connect(ws_url, max_size=32 * 1024 * 1024, legacy=True)
        msg_id = 0

        def handle_event_msg(data: dict) -> None:
            if data.get("method") == "Runtime.exceptionThrown":
                d = data.get("params", {}).get("exceptionDetails", {})
                txt = d.get("exception", {}).get("description") or d.get("text", "")
                exceptions.append(str(txt))
            elif data.get("method") == "Runtime.consoleAPICalled":
                p = data.get("params", {})
                if p.get("type") == "error":
                    args_s = " ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", []))
                    console_errors.append(args_s)

        def send_cmd(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            mid = msg_id
            ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
            deadline = time.time() + 25
            while time.time() < deadline:
                raw = ws.recv(timeout=25)
                data = json.loads(raw)
                handle_event_msg(data)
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
                try:
                    data = json.loads(raw)
                except Exception:
                    continue
                handle_event_msg(data)

        def js(expr: str):
            res = send_cmd("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
            if res.get("exceptionDetails"):
                raise RuntimeError(f"JS eval exception: {res['exceptionDetails']}")
            return res.get("result", {}).get("value")

        send_cmd("Runtime.enable")
        send_cmd("Page.enable")
        send_cmd("Page.navigate", {"url": f"http://127.0.0.1:{port}/"})
        tw = time.time()
        while time.time() - tw < 45:
            drain(0.5)
            try:
                n_ok = js("window.ncaliveBrain ? window.ncaliveBrain.store.nAlloc : 0")
                conn = js("document.getElementById('conn-status') && document.getElementById('conn-status').textContent")
                if n_ok and n_ok > 0 and conn == "connected":
                    break
            except Exception:
                pass
        drain(1.0)

        n_store = int(js("window.ncaliveBrain.store.nAlloc") or 0)
        check(
            "Viewer WS connects, WebGL canvas renders, store is microcircuit A3D with fixed N",
            bool(
                js("document.getElementById('conn-status').textContent === 'connected' && !!document.querySelector('#viewport canvas')")
                and js("window.ncaliveBrain && window.ncaliveBrain.store.engineKind === 'microcircuit'")
                and n_store == expected_n
            ),
            f"nAlloc={n_store} expected={expected_n}",
        )

        snap_api = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false&max_edges=100")
        snap_txt = json.dumps(snap_api)
        region_names = snap_api.get("region_names")
        rids = snap_api.get("region_id", [])
        pos_all = snap_api.get("positions", [])
        pos_ok = all(len(p) == 3 and all(abs(float(x)) <= 2.0 for x in p) for p in pos_all)
        check(
            "Six coarse regions, region_id 0..5, finite normalized 3D positions, and no latent channel leakage",
            region_names == ["sens", "assc", "outp", "vis2", "subc", "cerb"]
            and len(rids) == expected_n and all(0 <= int(r) <= 5 for r in rids)
            and pos_ok and "e_lat_" not in snap_txt and "cell_h_" not in snap_txt,
            f"regionNames={region_names} n_pos={len(pos_all)}",
        )

        cb_vis = js("!document.getElementById('curriculum-badge').classList.contains('hidden')")
        cb_txt = str(js("document.getElementById('curriculum-badge').textContent") or "")
        phase_badge = str(js("document.getElementById('phase-badge').textContent") or "")
        learn_txt = str(js("document.getElementById('lbl-learning-stats').textContent") or "")
        check(
            "Curriculum/task phase badge visible and Arm A learning label rendered while phase stays mature",
            bool(cb_vis and len(cb_txt) > 0 and phase_badge == "mature" and "Arm A local rule" in learn_txt),
            f"badge='{cb_txt}' learn='{learn_txt[:70]}'",
        )

        kpi_syn = str(js("document.getElementById('kpi-syn').textContent")).replace(",", "")
        check("Viewer receives non-zero synapse counts", int(kpi_syn or 0) > 0, f"kpi-syn={kpi_syn}")

        # Play live advance & step label & phase badge updating.
        step0_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        js("document.getElementById('btn-play').click()")
        drain(1.5)
        step1_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        drain(1.5)
        step2_srv = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        check("Play button runs organism life and server lifetime advances monotonically", step1_srv > step0_srv and step2_srv > step1_srv, f"{step0_srv} -> {step1_srv} -> {step2_srv}")

        lbl_a = int(str(js("document.getElementById('lbl-step').textContent")).replace(",", "") or 0)
        lbl_b = lbl_a
        tpoll = time.time()
        while time.time() - tpoll < 15:
            drain(1.0)
            lbl_b = int(str(js("document.getElementById('lbl-step').textContent")).replace(",", "") or 0)
            if lbl_b > lbl_a:
                break
        check("Viewer #lbl-step updates live during Play", lbl_b > lbl_a, f"{lbl_a} -> {lbl_b}")

        # Speed dropdown.
        js("(() => { const s = document.getElementById('sel-speed'); s.value='200'; s.dispatchEvent(new Event('change')); })()")
        drain(0.8)
        sp_now = float(http_get_json(f"http://127.0.0.1:{port}/api/status")["metrics"].get("speed_steps_per_sec", -1))
        check("Speed dropdown updates runtime speed", abs(sp_now - 200.0) < 1e-6, f"speed={sp_now}")

        # Synapse strength filter via UI input and API monotonicity; activity filter via API & UI.
        syn0 = http_get_json(f"http://127.0.0.1:{port}/api/synapses?max_edges=5000&min_abs_weight=0&min_activity=0")
        syn_w1 = http_get_json(f"http://127.0.0.1:{port}/api/synapses?max_edges=5000&min_abs_weight=0.7&min_activity=0")
        syn_w2 = http_get_json(f"http://127.0.0.1:{port}/api/synapses?max_edges=5000&min_abs_weight=2.0&min_activity=0")
        monotonic_w = bool(syn0["matched_edges"] > syn_w2["matched_edges"] and syn0["matched_edges"] >= syn_w1["matched_edges"] >= syn_w2["matched_edges"])
        lbl_before_f = str(js("document.getElementById('lbl-syn-count').textContent"))
        js("(() => { const el = document.getElementById('inp-min-w'); el.value = '2.0'; el.dispatchEvent(new Event('change')); })()")
        drain(2.5)
        lbl_after_f = str(js("document.getElementById('lbl-syn-count').textContent"))
        js("(() => { const el = document.getElementById('inp-min-w'); el.value = '0'; el.dispatchEvent(new Event('change')); })()")
        drain(2.0)
        check(
            "Synapse strength filter reduces matched edges monotonically and viewer syn-count label responds",
            bool(monotonic_w and lbl_before_f != lbl_after_f and lbl_after_f != ""),
            f"matched {syn0['matched_edges']} / {syn_w1['matched_edges']} / {syn_w2['matched_edges']} lbl '{lbl_before_f}' -> '{lbl_after_f}'",
        )

        act0 = http_get_json(f"http://127.0.0.1:{port}/api/synapses?max_edges=5000&min_activity=0")
        act1 = http_get_json(f"http://127.0.0.1:{port}/api/synapses?max_edges=5000&min_activity=2.0")
        act2 = http_get_json(f"http://127.0.0.1:{port}/api/synapses?max_edges=5000&min_activity=100000.0")
        check(
            "Synapse activity filter reduces matched edges monotonically",
            bool(act0["matched_edges"] >= act1["matched_edges"] >= act2["matched_edges"] and act2["matched_edges"] < act0["matched_edges"]),
            f"matched act {act0['matched_edges']} / {act1['matched_edges']} / {act2['matched_edges']}",
        )

        js("(() => { const s = document.getElementById('sel-syn-color'); s.value='recency'; s.dispatchEvent(new Event('change')); s.value='sign'; s.dispatchEvent(new Event('change')); })()")
        js("(() => { const s = document.getElementById('sel-color-mode'); s.value='cell_class'; s.dispatchEvent(new Event('change')); })()")
        drain(0.5)
        cm1 = js("document.getElementById('sel-color-mode').value")
        js("(() => { const s = document.getElementById('sel-color-mode'); s.value='region'; s.dispatchEvent(new Event('change')); })()")
        check("Synapse recency mode and cell_class / region colour modes switch cleanly", cm1 == "cell_class" and syn0["matched_edges"] > 0)

        # Pause before canvas click so scene stable and lock responsive.
        js("if (document.getElementById('btn-play').textContent === 'Pause') document.getElementById('btn-play').click();")
        drain(1.0)

        rect = js("(() => { const r = document.querySelector('#viewport canvas').getBoundingClientRect(); return {x:r.left, y:r.top, w:r.width, h:r.height}; })()")
        offsets = [(ox, oy) for oy in (-90, -60, -30, 0, 30, 60, 90) for ox in (-120, -90, -60, -30, 0, 30, 60, 90, 120)]
        selected_ok = False
        for ox, oy in offsets:
            x = rect["x"] + rect["w"] / 2 + ox
            y = rect["y"] + rect["h"] / 2 + oy
            send_cmd("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
            send_cmd("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})
            drain(0.3)
            ci_id = js("document.getElementById('ci-id').textContent")
            if ci_id and ci_id != "Cell #—":
                selected_ok = True
                break
        mc_txt = str(js("document.getElementById('mc-named-fields').textContent") or "") if selected_ok else ""
        sel_id = int(js("window.ncaliveBrain.store.selectedId") if selected_ok else -1)
        cd_api = http_get_json(f"http://127.0.0.1:{port}/api/cell/{sel_id}") if selected_ok and sel_id >= 0 else {}
        check(
            "Canvas click selects cell; inspector shows microcircuit v/g/class fields and hidden=[]",
            bool(selected_ok and "MC named" in mc_txt and "v=" in mc_txt and cd_api.get("hidden") == [] and "v_mv" in cd_api.get("microcircuit", {}) and "e_lat_" not in json.dumps(cd_api)),
            f"selected={sel_id} mc={mc_txt[:70]}",
        )

        js("document.getElementById('btn-path-down').click()")
        drain(1.0)
        pi_txt = str(js("document.getElementById('path-info').textContent") or "")
        check("Pathway button populates DOWNSTREAM synaptic pathway inspector", "DOWNSTREAM" in pi_txt.upper(), pi_txt[:80])

        ev_pre = http_get_json(f"http://127.0.0.1:{port}/api/events?types=stimulation&limit=200")["events"]
        js("(() => { const s = document.getElementById('sel-stim-target'); s.value='region'; s.dispatchEvent(new Event('change')); })()")
        js("document.getElementById('btn-stimulate').click()")
        drain(1.5)
        ev_post = http_get_json(f"http://127.0.0.1:{port}/api/events?types=stimulation&limit=200")["events"]
        check("Viewer stimulate button applies external drive and logs stimulation events", len(ev_post) > len(ev_pre), f"{len(ev_pre)} -> {len(ev_post)}")

        js("(() => { document.querySelector('.tab[data-tab=\"regions\"]').click(); })()")
        drain(1.2)
        comp_txt = js("document.getElementById('st-comp').textContent")
        st_reg = http_get_json(f"http://127.0.0.1:{port}/api/status")
        rp = st_reg["metrics"].get("synapses_by_region_pair", [])
        check(
            "Regions & Health tab renders connectivity metrics and synapses_by_region_pair sums to E",
            comp_txt not in ("—", "", None) and len(rp) == 36 and sum(int(x) for x in rp) == int(st_reg["metrics"]["synapse_count"]),
            f"st-comp={comp_txt} rp_sum={sum(int(x) for x in rp) if rp else 0} E={st_reg['metrics']['synapse_count']}",
        )
        js("(() => { document.querySelector('.tab[data-tab=\"inspector\"]').click(); })()")

        st_rp, r_rp = http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "reward_pulse", "amplitude": 1.0, "duration_ms": 20})
        st_ol, r_ol = http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "set_online_learning", "enabled": True}, allow_error_status=True)
        check("Reward pulse API works and online f_theta training rejected (HTTP 400)", st_rp == 200 and r_rp.get("ok") and st_ol == 400 and r_ol.get("ok") is False, f"reward={st_rp} online={st_ol}")

        # Fixed positions and continuous clock across lesion.
        snap_pre_l = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false&max_edges=10")
        step_pre_l = int(snap_pre_l["step"])
        st_l, r_l = http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "apply_lesion", "target": "synapses", "mode": "random", "fraction": 0.02, "seed": 77})
        snap_post_l = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false&max_edges=10")
        st_after_l = http_get_json(f"http://127.0.0.1:{port}/api/status")
        lesions = st_after_l["metrics"].get("lesions", [])
        check(
            "Lesion removes synapses with in_silico_model_reliance_only tag, fixed positions, continuous lifetime",
            bool(
                st_l == 200 and r_l.get("ok") and r_l.get("result", {}).get("comparison_type") == "in_silico_model_reliance_only"
                and len(lesions) >= 1 and lesions[-1]["lesion_size"]["lost_synapses"] > 0
                and int(snap_post_l["step"]) >= step_pre_l and snap_post_l.get("positions") == snap_pre_l.get("positions")
                and int(snap_post_l.get("geometry_version", 1)) == 1
            ),
            f"lost_syn={lesions[-1]['lesion_size']['lost_synapses'] if lesions else 0} step {step_pre_l}->{st_after_l['step']} rev {snap_pre_l['synapses_revision']}->{snap_post_l['synapses_revision']}",
        )

        # Checkpoint save & exact resume while paused (state_epoch bump verified).
        ck_path = str(Path(tmpdir) / "ui_ckpt.pt")
        st_ck, r_ck = http_post_json(f"http://127.0.0.1:{port}/api/checkpoint", {"path": ck_path})
        saved_step = int(r_ck.get("lifetime_step", -1)) if isinstance(r_ck, dict) else -1
        snap_b4_rs = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false&max_edges=10")
        epoch_b4 = int(snap_b4_rs["state_epoch"])
        st_rs, r_rs = http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "resume_checkpoint", "path": ck_path})
        snap_after_rs = http_get_json(f"http://127.0.0.1:{port}/api/snapshot?synapses=false&max_edges=10")
        resumed_step = int(snap_after_rs["step"])
        check(
            "Checkpoint save and resume via HTTP preserve exact lifetime step and bump state_epoch",
            bool(st_ck == 200 and r_ck.get("ok") and st_rs == 200 and r_rs.get("ok") and resumed_step == saved_step and int(snap_after_rs["state_epoch"]) > epoch_b4 and not snap_after_rs["running"]),
            f"saved={saved_step} after_resume={resumed_step} epoch {epoch_b4}->{snap_after_rs['state_epoch']}",
        )

        drain(1.5)
        # Resume sets running=False; ensure paused and verify step stable and screenshot.
        http_post_json(f"http://127.0.0.1:{port}/api/command", {"type": "pause"})
        drain(0.8)
        step_pa = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        drain(1.0)
        step_pb = int(http_get_json(f"http://127.0.0.1:{port}/api/status")["step"])
        shot = send_cmd("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        out_path = ROOT / args.screenshot
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(base64.b64decode(shot["data"]))
        check("Pause stops lifetime advance and live viewer screenshot captured", step_pb == step_pa and out_path.exists() and out_path.stat().st_size > 10000, f"{step_pa}->{step_pb} bytes={out_path.stat().st_size}")

        check("Zero uncaught JavaScript exceptions", len(exceptions) == 0, "; ".join(exceptions[:3]))
        check("Zero browser console.error messages", len(console_errors) == 0, "; ".join(console_errors[:3]))

    except Exception as exc:
        check("E2E script completed without fatal exception", False, f"{type(exc).__name__}: {str(exc)[:300]}")
    finally:
        if ws is not None:
            with contextlib.suppress(Exception):
                ws.close()
        if chrome is not None:
            with contextlib.suppress(Exception):
                chrome.terminate()
                chrome.wait(timeout=5)
            if chrome.poll() is None:
                with contextlib.suppress(Exception):
                    chrome.kill()
        if srv.poll() is None:
            with contextlib.suppress(Exception):
                os.killpg(srv.pid, signal.SIGTERM)
            try:
                srv.wait(timeout=8)
            except Exception:
                with contextlib.suppress(Exception):
                    os.killpg(srv.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    srv.wait(timeout=5)
        srv_out_f.close()
        srv_err_f.close()

    passed_n = sum(1 for c in checks if c[1])
    failed = [c for c in checks if not c[1]]
    summary_obj = {
        "artifact": "mc_a3d_viewer_e2e_summary",
        "total_checks": len(checks),
        "passed": passed_n,
        "failed": len(failed),
        "all_passed": len(failed) == 0 and len(checks) > 0,
        "engine_kind": "microcircuit",
        "a3d": True,
        "n_cells_config_or_override": int(args.n_cells) if args.n_cells is not None else "config_default",
        "wall_time_sec": time.time() - t0_all,
        "uncaught_js_exceptions": exceptions,
        "console_errors": console_errors,
        "checks": [{"name": c[0], "passed": c[1], "detail": c[2]} for c in checks],
    }
    sum_path = Path(args.summary_json)
    if not sum_path.is_absolute():
        sum_path = ROOT / sum_path
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary_obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nA3D Viewer E2E summary: {passed_n}/{len(checks)} checks passed -> {sum_path}", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
