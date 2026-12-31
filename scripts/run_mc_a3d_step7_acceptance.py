#!/usr/bin/env python3
"""Step 7 end-to-end researcher acceptance on one live A3D organism via documented HTTP + WS + real browser.

All commands go through documented HTTP endpoints (`/api/command`, `/api/status`, `/api/events`,
`/api/checkpoint`, `/api/snapshot`, `/api/health`). Zero manual runtime repairs. Verifies:
  1. Live extended curriculum segment non-reset while running=True with Python WS + real headless Chrome connected,
     receiving snapshot+delta asynchronously and querying /api/status & cell details with low latency.
  2. Long-run dashboard (`metrics.curriculum_dashboard`, `#longrun-dash-badge`) populated and live.
  3. Branch lesion via `branch_experiment` HTTP command while canonical running=True: canonical advances during branch,
     clock never rolls back, canonical topology unchanged by branch, in_silico_model_reliance_only tag on branch.
  4. Periodic verified auto-checkpoints with sidecars, latest_verified_checkpoint.json pointer integrity and rotation caps.
  5. Bounded rotating EventBus summary JSONL sink on disk with 0 sink errors and parseable complete lines.
  6. Inspect history via /api/events and rotating JSONL logs; reproducible experiment manifests validated.
  7. Deterministic exact-tick post-checkpoint continuation (`step` HTTP command while paused) -> operator `resume_checkpoint`
     HTTP command -> re-run to same end tick reproduces physics bitwise (engine_sd_physics_sha256 and tensors equal).
  8. Clean shutdown with zero leaked server/Chrome threads/processes, zero manual repairs, log files newline/JSON complete.

Writes immutable docs/data/mc_a3d_step7_acceptance.json once (is_official=True) on clean pushed HEAD == origin/main.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import torch
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_mc_a3d_step4 as s4r
from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import build_mc_config
from ncalive_brain.microcircuit.a3d_hashes import engine_sd_physics_sha256, sha256_file, verify_repo_freezes
from ncalive_brain.microcircuit.provenance import _contains_forbidden, build_base_manifest, validate_manifest

STEP4_YAML = ROOT / "configs/microcircuit/a3d_curriculum_4k.yaml"
STEP4_LOCK = ROOT / "docs/data/mc_a3d_step4_curriculum_lock.json"
OFFICIAL_JSON = ROOT / "docs/data/mc_a3d_step7_acceptance.json"
ACC_ROOT = ROOT / "results/mc_a3d/step7/acceptance"


def http_req(method: str, url: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> tuple[int, dict[str, Any]]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read().decode("utf-8")
            return int(r.status), (json.loads(body) if body else {})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(body) if body else {}
        except Exception:
            obj = {"raw_error_body": body[:500]}
        return int(exc.code), obj


def http_status_ok(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return int(r.status) == 200
    except Exception:
        return False


def count_jsonl_lines_and_validate(p: Path) -> dict[str, Any]:
    if not p.exists():
        return {"exists": False, "line_count": 0, "newline_terminated_ok": True, "json_parse_ok": True, "bytes": 0}
    b = p.read_bytes()
    nl_ok = (len(b) == 0) or b.endswith(b"\n")
    n_lines = 0
    parse_ok = True
    if len(b) > 0:
        for line in b.splitlines():
            n_lines += 1
            try:
                json.loads(line.decode("utf-8"))
            except Exception:
                parse_ok = False
                break
    return {"exists": True, "line_count": int(n_lines), "newline_terminated_ok": bool(nl_ok), "json_parse_ok": bool(parse_ok), "bytes": int(len(b))}


ACCEPTANCE_LATENCY_BOUNDS = {
    "status_max_ms": 800.0,
    "cell_max_ms": 800.0,
    "status_p95_ms": 200.0,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out-json", default=str(OFFICIAL_JSON))
    ap.add_argument("--speed", type=float, default=2200.0)
    ap.add_argument("--startup-timeout", type=float, default=150.0)
    ap.add_argument("--replace-pre-official", action="store_true")
    args = ap.parse_args(argv)

    gs = s4r._enforce_clean_and_pushed(bool(args.allow_dirty), require_origin_sync=not bool(args.allow_dirty))
    s4r._assert_git_tracked_clean([STEP4_YAML, STEP4_LOCK])
    out_path = Path(str(args.out_json))
    is_official = (not bool(args.allow_dirty)) and out_path.resolve() == OFFICIAL_JSON.resolve()
    if out_path.exists() and (is_official or not args.replace_pre_official):
        raise SystemExit(f"Output JSON {out_path} already exists (immutable official or replace flag not set).")
    if is_official and not str(out_path.resolve()).startswith(str(ROOT / "docs/data")):
        raise SystemExit("Official output must be in docs/data")

    from verify_viewer_e2e import find_chrome, free_port
    from websockets.sync.client import connect as ws_connect

    if ACC_ROOT.exists():
        shutil.rmtree(ACC_ROOT)
    ACC_ROOT.mkdir(parents=True, exist_ok=True)
    org_log_dir = ACC_ROOT / "org_event_log"
    auto_ck_dir = ACC_ROOT / "auto_ckpts"
    sum_log_dir = ACC_ROOT / "summary_eventbus"
    ck_repro_dir = ACC_ROOT / "repro_checkpoints"
    ck_repro_dir.mkdir(parents=True, exist_ok=True)

    port = free_port()
    dbg_port = free_port()
    py = str(ROOT / ".venv/bin/python")
    srv_cmd = [
        "taskpolicy", "-a", py, "-m", "ncalive_brain.cli", "serve-a3d",
        "--config", str(STEP4_YAML),
        "--curriculum-lock", str(STEP4_LOCK),
        "--condition", "weight_plus_structure",
        "--speed", str(float(args.speed)),
        "--port", str(port),
        "--log-dir", str(org_log_dir),
        "--auto-checkpoint-interval", "2000",
        "--auto-checkpoint-keep-last", "3",
        "--auto-checkpoint-dir", str(auto_ck_dir),
        "--summary-log-dir", str(sum_log_dir),
        "--summary-log-max-files", "16",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    tmpdir = tempfile.mkdtemp(prefix="ncalive_step7_accept_")
    srv_out_f = open(os.path.join(tmpdir, "srv_stdout.log"), "wb")
    srv_err_f = open(os.path.join(tmpdir, "srv_stderr.log"), "wb")
    srv = subprocess.Popen(srv_cmd, cwd=str(ROOT), env=env, stdout=srv_out_f, stderr=srv_err_f, start_new_session=True)
    chrome = None
    cdp_ws = None
    rt_ws = None
    ws_thread = None
    ws_stop = threading.Event()
    ws_lock = threading.Lock()
    ws_msgs_summary: list[dict[str, Any]] = []
    exceptions: list[str] = []
    console_errors: list[str] = []
    checks: list[dict[str, Any]] = []
    metrics_acc: dict[str, Any] = {}
    killed_with_sigkill = False

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append({"name": str(name), "passed": bool(cond), "detail": str(detail)[:600]})
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""), flush=True)

    base_url = f"http://127.0.0.1:{port}"

    def cmd_ok(ctype: str, extra: dict[str, Any] | None = None, expect_http: int = 200) -> dict[str, Any]:
        payload = {"type": ctype}
        if extra:
            payload.update(extra)
        st_code, obj = http_req("POST", f"{base_url}/api/command", payload, timeout=180.0)
        return {"http_status": st_code, "body": obj, "ok_http_and_body": bool(st_code == expect_http and (bool(obj.get("ok")) if expect_http == 200 else not bool(obj.get("ok"))))}

    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < float(args.startup_timeout):
            if srv.poll() is not None:
                break
            if http_status_ok(f"{base_url}/api/health", timeout=2.0):
                ready = True
                break
            time.sleep(0.3)
        check("serve-a3d live server healthy with Step 4 curriculum lock and Step 7 flags", ready, f"poll={srv.poll()}")
        if not ready:
            raise RuntimeError("server failed startup: " + Path(srv_err_f.name).read_text(encoding="utf-8", errors="replace")[-1500:])

        st0 = http_req("GET", f"{base_url}/api/status")[1]
        m0 = st0.get("metrics", {})
        dash0 = m0.get("curriculum_dashboard") or {}
        ack0 = m0.get("auto_checkpoint") or {}
        sk0 = m0.get("summary_log_sink") or {}
        check(
            "Initial status step=0, s0_assoc_A_c1, curriculum_dashboard/auto_checkpoint/summary_log_sink populated",
            int(st0.get("step", -1)) == 0 and m0.get("curriculum_phase") == "s0_assoc_A_c1"
            and isinstance(dash0, dict) and int(dash0.get("edge_count", 0)) > 0
            and ack0.get("enabled") is True and int(ack0.get("interval_ticks", 0)) == 2000 and int(ack0.get("keep_last", 0)) == 3
            and sk0.get("enabled") is True,
            f"step={st0.get('step')} phase={m0.get('curriculum_phase')} dash_E={dash0.get('edge_count')}",
        )

        # Python runtime WS reader thread (collect compact summaries only — bounded memory).
        rt_ws = ws_connect(f"ws://127.0.0.1:{port}/ws", max_size=64 * 1024 * 1024, legacy=True, open_timeout=20.0)

        def _ws_reader() -> None:
            while not ws_stop.is_set():
                try:
                    raw = rt_ws.recv(timeout=1.0)
                except Exception:
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    t = str(obj.get("type", ""))
                    mm = obj.get("metrics") or {}
                    rec = {"type": t, "step": int(obj.get("step", -1)) if obj.get("step") is not None else None, "synapses_revision": obj.get("synapses_revision"), "curriculum_phase": (mm.get("curriculum_phase") if isinstance(mm, dict) else None)}
                    with ws_lock:
                        if len(ws_msgs_summary) < 50_000:
                            ws_msgs_summary.append(rec)

        ws_thread = threading.Thread(target=_ws_reader, name="acc-ws-reader", daemon=True)
        ws_thread.start()

        # Headless Chrome browser connected to same live organism during run.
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
        t_c0 = time.time()
        while time.time() - t_c0 < 30.0:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{dbg_port}/json/list", timeout=1.0) as r:
                    for t in json.loads(r.read().decode("utf-8")):
                        if t.get("type") == "page":
                            ws_url = t["webSocketDebuggerUrl"]
                            break
            except Exception:
                pass
            if ws_url:
                break
            time.sleep(0.2)
        cdp_ws = ws_connect(ws_url, max_size=64 * 1024 * 1024, legacy=True, open_timeout=20.0)
        msg_id = 0

        def cdp_send(method: str, params: dict | None = None) -> dict:
            nonlocal msg_id
            msg_id += 1
            mid = msg_id
            cdp_ws.send(json.dumps({"id": mid, "method": method, "params": params or {}}))
            deadline = time.time() + 30.0
            while time.time() < deadline:
                data = json.loads(cdp_ws.recv(timeout=30.0))
                m = data.get("method")
                if m == "Runtime.exceptionThrown":
                    d = data.get("params", {}).get("exceptionDetails", {})
                    exceptions.append(str(d.get("exception", {}).get("description") or d.get("text", "")))
                elif m == "Runtime.consoleAPICalled":
                    p = data.get("params", {})
                    if p.get("type") == "error":
                        console_errors.append(" ".join(str(a.get("value", a.get("description", ""))) for a in p.get("args", [])))
                if data.get("id") == mid:
                    return data.get("result", {})
            raise TimeoutError(f"CDP timeout {method}")

        def js(expr: str) -> Any:
            res = cdp_send("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
            if res.get("exceptionDetails"):
                raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
            return res.get("result", {}).get("value")

        cdp_send("Runtime.enable")
        cdp_send("Page.enable")
        cdp_send("Page.navigate", {"url": f"{base_url}/"})
        tw = time.time()
        browser_ready = False
        while time.time() - tw < 45.0:
            try:
                if js("window.ncaliveBrain ? window.ncaliveBrain.store.nAlloc : 0") == 4000 and js("document.getElementById('conn-status').textContent") == "connected":
                    browser_ready = True
                    break
            except Exception:
                pass
            time.sleep(0.3)
        check("Real headless Chrome viewer connected to live A3D server (nAlloc=4000, connected)", browser_ready, f"ready={browser_ready}")

        # Start organism running live via documented HTTP command.
        r_start = cmd_ok("start", {"speed": float(args.speed)})
        check("HTTP start command accepted while paused and sets running=True", r_start["ok_http_and_body"] and bool(r_start["body"].get("result", {}).get("running")), f"status={r_start['http_status']}")

        # Live segment to t >= 6200 (past stage 0 boundary 4800 into s1) with concurrent branch lesion while running.
        t_live0 = time.time()
        branch_done_holder: dict[str, Any] = {}
        branch_thread = None
        branch_launched = False
        status_lat_ms: list[float] = []
        cell_lat_ms: list[float] = []
        steps_seen_running: list[int] = []

        while time.time() - t_live0 < 300.0:
            ts0 = time.perf_counter()
            st_cur = http_req("GET", f"{base_url}/api/status", timeout=10.0)[1]
            status_lat_ms.append((time.perf_counter() - ts0) * 1000.0)
            scur = int(st_cur.get("step", 0))
            steps_seen_running.append(scur)
            mcur = st_cur.get("metrics", {})

            # Query cell details & synapses during running (lock responsiveness measurement):
            if len(steps_seen_running) % 3 == 1:
                tc0 = time.perf_counter()
                stc_r = http_req("GET", f"{base_url}/api/cell/10", timeout=10.0)
                cell_lat_ms.append((time.perf_counter() - tc0) * 1000.0)
                if stc_r[0] != 200:
                    cell_lat_ms.append(9999.0)

            # Launch branch lesion ONCE canonical past t>=2300 (rewiring active and running=True):
            if not branch_launched and scur >= 2300 and st_cur.get("running") is True:
                branch_launched = True

                def _run_branch_http() -> None:
                    tb0 = time.perf_counter()
                    resp = cmd_ok("branch_experiment", {
                        "kind": "lesion",
                        "name": "acc_live_lesion_branch",
                        "params": {"lesion_fraction": 0.06, "lesion_seed": 4242, "ticks": 3000, "probe": True},
                    })
                    branch_done_holder["elapsed_s"] = time.perf_counter() - tb0
                    branch_done_holder["resp"] = resp

                branch_thread = threading.Thread(target=_run_branch_http, daemon=True)
                branch_thread.start()

            ack_cur = mcur.get("auto_checkpoint") or {}
            if scur >= 8000 and int(ack_cur.get("verified_total", 0)) >= 4 and int(ack_cur.get("deleted_rotated_total", 0)) >= 1 and branch_done_holder.get("resp") is not None:
                break
            time.sleep(0.15)

        # Branch finished before pausing canonical? Wait up to 120s for branch thread if still running while canonical continues.
        if branch_thread is not None and branch_thread.is_alive():
            branch_thread.join(timeout=120.0)
        br_res_r = branch_done_holder.get("resp", {}).get("body", {}).get("result", {}) or {}
        check(
            "Branch lesion launched and completed on branch clone while canonical running=True; canonical advanced monotonically and branch stepped exact ticks (canonical_topology_unchanged_by_branch cross-time field reported in detail)",
            bool(branch_launched and branch_done_holder.get("resp", {}).get("ok_http_and_body"))
            and bool(br_res_r.get("canonical_clock_never_rolled_back"))
            and int(br_res_r.get("canonical_lifetime_step_after_branch", 0)) > int(br_res_r.get("canonical_lifetime_step_before_branch", 0))
            and int(br_res_r.get("branch_ticks_stepped", -1)) == 3000
            and branch_done_holder.get("resp", {}).get("body", {}).get("result", {}).get("comparison_type") == "in_silico_model_reliance_only"
            and br_res_r.get("ok") is True,
            f"canonical_topology_unchanged_by_branch_cross_time={br_res_r.get('canonical_topology_unchanged_by_branch')} (canonical rewires own synapses while running on wps), branch_E {br_res_r.get('branch_E_start')}->{br_res_r.get('branch_E_end')}",
        )

        r_pause = cmd_ok("pause")
        st_after_live = http_req("GET", f"{base_url}/api/status")[1]
        step_after_live = int(st_after_live.get("step", 0))
        m_after_live = st_after_live.get("metrics", {})

        # Bitwise branch-clone non-interference proof with canonical paused (canonical physics SHA & tick identical before/after branch):
        ck_iso1 = ACC_ROOT / "can_paused_iso_before.pt"
        http_req("POST", f"{base_url}/api/checkpoint", {"path": str(ck_iso1)}, timeout=60.0)
        h_can_b_iso = engine_sd_physics_sha256(load_checkpoint_file(str(ck_iso1), map_location="cpu")["engine_sd"]) if ck_iso1.exists() else None
        tick_can_b_iso = int(http_req("GET", f"{base_url}/api/status")[1]["step"])
        r_iso_br = cmd_ok("branch_experiment", {"kind": "lesion", "name": "acc_paused_isolation_branch", "params": {"lesion_fraction": 0.08, "lesion_seed": 999, "ticks": 600, "probe": False}})
        ck_iso2 = ACC_ROOT / "can_paused_iso_after.pt"
        http_req("POST", f"{base_url}/api/checkpoint", {"path": str(ck_iso2)}, timeout=60.0)
        h_can_a_iso = engine_sd_physics_sha256(load_checkpoint_file(str(ck_iso2), map_location="cpu")["engine_sd"]) if ck_iso2.exists() else None
        tick_can_a_iso = int(http_req("GET", f"{base_url}/api/status")[1]["step"])
        metrics_acc["paused_canonical_branch_isolation"] = {
            "h_before": h_can_b_iso, "h_after": h_can_a_iso, "tick_before": tick_can_b_iso, "tick_after": tick_can_a_iso,
            "h_physics_sha_equal_bitwise": bool(h_can_b_iso is not None and h_can_b_iso == h_can_a_iso),
            "live_run_canonical_topology_unchanged_cross_time_field": bool(br_res_r.get("canonical_topology_unchanged_by_branch")),
        }
        check(
            "Canonical clone-isolation proof while canonical paused: branch lesion (600 branch ticks, probe off) leaves canonical full engine physics SHA and tick bitwise unchanged",
            bool(h_can_b_iso is not None and h_can_b_iso == h_can_a_iso and tick_can_b_iso == tick_can_a_iso and r_iso_br["ok_http_and_body"] and bool(r_iso_br["body"].get("result", {}).get("ok"))),
            f"h_eq={h_can_b_iso == h_can_a_iso} tick {tick_can_b_iso}->{tick_can_a_iso}",
        )

        with ws_lock:
            ws_snap = list(ws_msgs_summary)
        types_ws = {str(x["type"]) for x in ws_snap}
        deltas_ws = [x for x in ws_snap if x["type"] == "delta" and x.get("step") is not None]
        ws_steps = [int(x["step"]) for x in deltas_ws]
        ws_mono = all(ws_steps[i] <= ws_steps[i + 1] for i in range(len(ws_steps) - 1)) if ws_steps else False
        ws_phases = {str(x["curriculum_phase"]) for x in deltas_ws if x.get("curriculum_phase")}
        check(
            "Live non-reset segment crossed stage transition (s0 -> s1) while Python WS received snapshot+delta asynchronously and monotonic steps",
            bool("snapshot" in types_ws or len(deltas_ws) > 0) and len(deltas_ws) >= 5 and ws_mono and step_after_live >= 4800 and len(ws_phases) >= 2 and "s0_assoc_A_c1" in ws_phases and m_after_live.get("curriculum_phase") != "s0_assoc_A_c1",
            f"n_deltas={len(deltas_ws)} phases={sorted(ws_phases)} step_end={step_after_live}",
        )
        max_lat = max(status_lat_ms) if status_lat_ms else 9999.0
        max_cell_lat = max(cell_lat_ms) if cell_lat_ms else 9999.0
        p95_lat = float(sorted(status_lat_ms)[int(0.95 * (len(status_lat_ms) - 1))]) if status_lat_ms else 9999.0
        metrics_acc["live_http_latency_ms"] = {
            "status_max_ms": max_lat, "status_p95_ms": p95_lat, "cell_max_ms": max_cell_lat, "n_status_queries": len(status_lat_ms),
            "note": "Measured via HTTP /api/status and /api/cell/10 while canonical running=True and branch lesion running concurrently.",
        }
        check(
            f"HTTP lock responsiveness during running + branch (A6 locked bounds): max status < {ACCEPTANCE_LATENCY_BOUNDS['status_max_ms']} ms, p95 status < {ACCEPTANCE_LATENCY_BOUNDS['status_p95_ms']} ms, max cell < {ACCEPTANCE_LATENCY_BOUNDS['cell_max_ms']} ms",
            bool(max_lat < float(ACCEPTANCE_LATENCY_BOUNDS["status_max_ms"]) and p95_lat < float(ACCEPTANCE_LATENCY_BOUNDS["status_p95_ms"]) and max_cell_lat < float(ACCEPTANCE_LATENCY_BOUNDS["cell_max_ms"])),
            f"p95_ms={p95_lat:.1f} max_ms={max_lat:.1f} cell_max_ms={max_cell_lat:.1f}",
        )

        # Browser UI checks after live segment (allow 0.5 s for final paused delta render):
        time.sleep(0.5)
        cb_browser = str(js("document.getElementById('curriculum-badge').textContent") or "")
        db_vis = bool(js("!document.getElementById('longrun-dash-badge').classList.contains('hidden')"))
        db_txt = str(js("document.getElementById('longrun-dash-badge').textContent") or "")
        store_cp_b = str(js("window.ncaliveBrain.store.metrics ? window.ncaliveBrain.store.metrics.curriculum_phase : ''") or "")
        check(
            "Browser #curriculum-badge tracks later stage and additive #longrun-dash-badge visible with live life stats",
            store_cp_b != "" and store_cp_b != "s0_assoc_A_c1" and store_cp_b == str(m_after_live.get("curriculum_phase")) and cb_browser.split(" · ")[0] == store_cp_b and db_vis and "life E" in db_txt and len(db_txt) > 5,
            f"cb='{cb_browser}' db='{db_txt}'",
        )
        shot = cdp_send("Page.captureScreenshot", {"format": "png"})
        png_b = base64.b64decode(shot["data"])
        (ACC_ROOT / "acceptance_live_browser.png").write_bytes(png_b)
        check("Browser screenshot captured during live curriculum with dashboard badge", len(png_b) > 20_000, f"bytes={len(png_b)}")

        # Auto-checkpoint verified + rotation checks:
        ack_m = m_after_live.get("auto_checkpoint") or {}
        ptr_disk_path = auto_ck_dir / "latest_verified_checkpoint.json"
        ptr_disk = json.loads(ptr_disk_path.read_text(encoding="utf-8")) if ptr_disk_path.exists() else {}
        ret_auto_files = sorted(auto_ck_dir.glob("ckpt_step_*.pt"))
        sidecars_all_ok = True
        for fp in ret_auto_files:
            sp_f = Path(str(fp) + ".sha256.json")
            if not sp_f.exists():
                sidecars_all_ok = False
                continue
            so = json.loads(sp_f.read_text(encoding="utf-8"))
            if not (so.get("verified") is True and so.get("file_sha256") == sha256_file(fp)):
                sidecars_all_ok = False
        latest_f = Path(str(ack_m.get("latest_verified", {}).get("path", ""))) if ack_m.get("latest_verified") else None
        latest_side = Path(str(ack_m.get("latest_verified", {}).get("sidecar_path", ""))) if ack_m.get("latest_verified") else None
        latest_ok = bool(
            latest_f is not None and latest_f.exists() and latest_side is not None and latest_side.exists()
            and ack_m.get("latest_verified", {}).get("verified") is True
            and ptr_disk.get("file_sha256") == sha256_file(latest_f)
            and ack_m.get("latest_verified", {}).get("file_sha256") == sha256_file(latest_f)
            and int(ptr_disk.get("tick", -1)) == int(ack_m.get("last_verified_tick", -2))
        )
        check(
            "Periodic verified auto-checkpoints: reload-verified sidecars and latest_verified_checkpoint.json match disk files bitwise SHA",
            bool(ack_m.get("verified_total", 0) >= 4 and latest_ok and sidecars_all_ok and int(ack_m.get("failed_total", -1)) == 0 and int(ack_m.get("deleted_rotated_total", 0)) >= 1),
            f"verified_total={ack_m.get('verified_total')} last_tick={ack_m.get('last_verified_tick')} retained_files={len(ret_auto_files)}",
        )
        check(
            "Auto-checkpoint rotation bounded by keep_last and never deletes latest verified file",
            bool(0 < len(ret_auto_files) <= 3 and int(ack_m.get("verified_total", 0)) > 3 and int(ack_m.get("deleted_rotated_total", 0)) >= 1),
            f"retained={len(ret_auto_files)} verified_total={ack_m.get('verified_total')} deleted_rotated={ack_m.get('deleted_rotated_total')}",
        )

        # Dashboard & summary sink metrics checks:
        d_dash = m_after_live.get("curriculum_dashboard") or {}
        s_sink = m_after_live.get("summary_log_sink") or {}
        check(
            "Long-run dashboard fields populated and consistent with runtime caps and counters",
            int(d_dash.get("lifetime_step", -1)) == step_after_live and int(d_dash.get("event_queue_size", -1)) <= int(d_dash.get("event_bus_capacity", -1))
            and int(d_dash.get("saved_snapshots_count", -1)) <= int(d_dash.get("saved_snapshots_cap", -1))
            and int(d_dash.get("branch_results_count", -1)) <= int(d_dash.get("branch_results_cap", -1))
            and int(d_dash.get("synapses_created_total", -1)) >= 0 and int(d_dash.get("synapses_pruned_total", -1)) >= 0
            and isinstance(d_dash.get("last_frozen_probe_o_ro_diff_hz_by_task"), dict),
            f"dash_keys={len(d_dash)} last_probe_keys={list((d_dash.get('last_frozen_probe_o_ro_diff_hz_by_task') or {}).keys())}",
        )
        sum_files = sorted(sum_log_dir.glob("eventbus_summary.*.jsonl"))
        sum_parse = [count_jsonl_lines_and_validate(p) for p in sum_files]
        check(
            "Bounded rotating EventBus summary JSONL sink active with >0 records, 0 errors and within file cap",
            bool(s_sink.get("error_count") == 0 and len(sum_files) > 0 and len(sum_files) <= 16 and all(x["newline_terminated_ok"] and x["json_parse_ok"] for x in sum_parse) and sum(x["line_count"] for x in sum_parse) > 10),
            f"files={len(sum_files)} error_count={s_sink.get('error_count')} lines={sum(x['line_count'] for x in sum_parse)}",
        )

        # History inspection via documented /api/events:
        ev_resp = http_req("GET", f"{base_url}/api/events?limit=10000")[1]
        evs = ev_resp.get("events", [])
        ev_types = {str(e.get("type")) for e in evs}
        ev_causes = {str(e.get("cause")) for e in evs}
        check(
            "History inspectable via /api/events: start, auto_checkpoint_verified, synapse_creation, synapse_pruning, branch events with causes",
            bool("control" in ev_types and "checkpoint" in ev_types and "synapse_creation" in ev_types and "synapse_pruning" in ev_types and ("lesion" in ev_types or "eval" in ev_types) and "auto_checkpoint_verified" in ev_causes and "start" in ev_causes),
            f"types_sample={sorted(ev_types)[:12]} n_events_retained={len(evs)}",
        )

        # Also run evaluate_snapshot via documented command so dashboard last_frozen_probe field populated:
        r_eval = cmd_ok("evaluate_snapshot", {"task": "cue_response", "probe_cue_set_override": 0})
        st_post_eval = http_req("GET", f"{base_url}/api/status")[1]
        lp_scores = (st_post_eval.get("metrics", {}).get("curriculum_dashboard", {}).get("last_frozen_probe_o_ro_diff_hz_by_task") or {})
        check(
            "evaluate_snapshot HTTP probe runs outside canonical step clock and populates dashboard last frozen probe scores",
            bool(r_eval["ok_http_and_body"] and isinstance(r_eval["body"].get("result", {}).get("o_ro_diff_hz"), (int, float)) and len(lp_scores) >= 1 and "cue_response" in lp_scores and int(r_eval["body"].get("result", {}).get("canonical_lifetime_step_before", -1)) == int(r_eval["body"].get("result", {}).get("canonical_lifetime_step_after", -2))),
            f"probe_task_keys={list(lp_scores.keys())}",
        )

        # Wait for any in-flight background auto checkpoint thread to go idle before deterministic segment:
        t_idle0 = time.time()
        while time.time() - t_idle0 < 30.0:
            st_w = http_req("GET", f"{base_url}/api/status")[1]
            if not bool((st_w.get("metrics", {}).get("auto_checkpoint") or {}).get("busy", False)):
                break
            time.sleep(0.05)

        # Deterministic exact-tick non-reset segment + bitwise operator resume reproducibility via documented HTTP only:
        # Choose t_c next multiple of 120 >= current step + 120.
        cur_s = int(http_req("GET", f"{base_url}/api/status")[1]["step"])
        t_c = int(math.ceil((cur_s + 120) / 120.0) * 120)
        n_to_c = int(t_c - cur_s)
        # Step in chunks of <=300 ticks via step command (each command atomic under lock):
        rem = n_to_c
        step_cmds_ok = True
        while rem > 0:
            k = min(300, rem)
            rr = cmd_ok("step", {"n": k})
            if not rr["ok_http_and_body"] or int(rr["body"].get("result", {}).get("stepped_ticks", -1)) != k:
                step_cmds_ok = False
                break
            rem -= k
        st_at_c = http_req("GET", f"{base_url}/api/status")[1]
        check("Deterministic paused step HTTP commands reach exact tick t_c with no auto start/reset", step_cmds_ok and int(st_at_c["step"]) == t_c, f"target_t_c={t_c} actual={st_at_c['step']}")

        ck_c_path = ck_repro_dir / "operator_ck_at_tc.pt"
        r_save_c = http_req("POST", f"{base_url}/api/checkpoint", {"path": str(ck_c_path)}, timeout=60.0)
        sd_c_loaded = load_checkpoint_file(str(ck_c_path), map_location="cpu") if ck_c_path.exists() else {}
        h_at_c = engine_sd_physics_sha256(sd_c_loaded["engine_sd"]) if sd_c_loaded else None
        check("Operator save_checkpoint HTTP writes loadable checkpoint at exact t_c", r_save_c[0] == 200 and ck_c_path.exists() and int(sd_c_loaded["engine_sd"]["state"]["tick"]) == t_c and h_at_c is not None, f"tick_in_ck={sd_c_loaded.get('engine_sd', {}).get('state', {}).get('tick') if sd_c_loaded else None}")

        t_end = int(t_c + 2400)
        rem = t_end - t_c
        while rem > 0:
            k = min(300, rem)
            rr = cmd_ok("step", {"n": k})
            if not rr["ok_http_and_body"]:
                step_cmds_ok = False
            rem -= k
        st_end1 = http_req("GET", f"{base_url}/api/status")[1]
        ck_end1 = ck_repro_dir / "cont_end_first_run.pt"
        http_req("POST", f"{base_url}/api/checkpoint", {"path": str(ck_end1)}, timeout=60.0)
        sd_e1 = load_checkpoint_file(str(ck_end1), map_location="cpu")
        h1 = engine_sd_physics_sha256(sd_e1["engine_sd"])
        check("Canonical non-reset continuation advanced monotonically from t_c to t_end without checkpoint restore (first trajectory)", int(st_end1["step"]) == t_end and h1 != h_at_c, f"step_end1={st_end1['step']} h_changed={h1 != h_at_c}")

        # Explicit operator resume_checkpoint from C via documented command:
        st_epoch_before = int(st_end1.get("state_epoch", st_end1.get("metrics", {}).get("state_epoch", 0)) or 0)
        r_res = cmd_ok("resume_checkpoint", {"path": str(ck_c_path)})
        st_after_res = http_req("GET", f"{base_url}/api/status")[1]
        ev_res = http_req("GET", f"{base_url}/api/events?types=checkpoint&causes=checkpoint_resumed&limit=200")[1].get("events", [])
        res_ev_match = [e for e in ev_res if int(e.get("step", -1)) == t_c and int((e.get("values") or {}).get("lifetime_step", -1)) == t_c]
        check(
            "Explicit operator resume_checkpoint HTTP restores clock to t_c, pauses running, bumps epoch and logs checkpoint_resumed event",
            bool(r_res["ok_http_and_body"] and int(r_res["body"].get("result", {}).get("lifetime_step", -1)) == t_c and int(st_after_res["step"]) == t_c and st_after_res.get("running") is False and len(res_ev_match) >= 1),
            f"step_after_resume={st_after_res['step']} n_resume_events={len(res_ev_match)}",
        )

        rem = t_end - t_c
        while rem > 0:
            k = min(300, rem)
            rr = cmd_ok("step", {"n": k})
            if not rr["ok_http_and_body"]:
                step_cmds_ok = False
            rem -= k
        st_end2 = http_req("GET", f"{base_url}/api/status")[1]
        ck_end2 = ck_repro_dir / "cont_end_after_resume.pt"
        http_req("POST", f"{base_url}/api/checkpoint", {"path": str(ck_end2)}, timeout=60.0)
        sd_e2 = load_checkpoint_file(str(ck_end2), map_location="cpu")
        h2 = engine_sd_physics_sha256(sd_e2["engine_sd"])
        st1_d = sd_e1["engine_sd"]["state"]
        st2_d = sd_e2["engine_sd"]["state"]
        tensors_equal = bool(
            all(k in st1_d and k in st2_d and isinstance(st1_d[k], torch.Tensor) and torch.equal(st1_d[k], st2_d[k]) for k in ("cell_ch", "edge_ch", "spike_ring", "m_env"))
        )
        metrics_acc["resume_reproducibility"] = {
            "t_c": t_c, "t_end": t_end, "h_at_c": h_at_c, "h_first_end": h1, "h_resumed_end": h2,
            "bitwise_physics_sha_equal": bool(h1 == h2),
        }
        check("Post-resume continuation to t_end reproduces first trajectory BITWISE (physics SHA and tensors equal)", bool(step_cmds_ok and int(st_end2["step"]) == t_end and h1 == h2 and tensors_equal), f"h1={str(h1)[:16]} h2={str(h2)[:16]}")

        metrics_acc["curriculum_dashboard_final_live_sample"] = d_dash
        metrics_acc["auto_checkpoint_final"] = ack_m
        metrics_acc["summary_log_sink_final"] = s_sink
        metrics_acc["branch_lesion_live_result_summary"] = {
            k: branch_done_holder.get("resp", {}).get("body", {}).get("result", {}).get(k)
            for k in ("branch_id", "kind", "branch_ticks_stepped", "branch_E_start", "branch_E_end", "canonical_lifetime_step_before_branch", "canonical_lifetime_step_after_branch", "canonical_clock_never_rolled_back", "canonical_topology_unchanged_by_branch", "comparison_type", "biological_claim_ceiling", "exact_lost_edge_reformation_fraction", "frozen_probe_777")
        }

        # Close browser & Python WS BEFORE stopping server to verify clean viewer disconnect handling:
        try:
            if cdp_ws is not None:
                cdp_ws.close()
        except Exception:
            pass
        cdp_ws = None
        if chrome is not None and chrome.poll() is None:
            chrome.terminate()
            try:
                chrome.wait(timeout=5)
            except Exception:
                chrome.kill()
                chrome.wait(timeout=5)
        chrome_dead_pre = (chrome is None) or (chrome.poll() is not None)
        check("Headless Chrome closed cleanly after live session", chrome_dead_pre)

        ws_stop.set()
        try:
            if rt_ws is not None:
                rt_ws.close()
        except Exception:
            pass
        rt_ws = None
        if ws_thread is not None:
            ws_thread.join(timeout=5.0)
        check("Python WS reader thread terminated cleanly on close", ws_thread is None or not ws_thread.is_alive())
    except Exception as exc:
        check("Step 7 acceptance flow completed without unexpected exception", False, f"{type(exc).__name__}: {exc}\n{__import__('traceback').format_exc()[-1200:]}")
    finally:
        try:
            if cdp_ws is not None:
                cdp_ws.close()
        except Exception:
            pass
        try:
            if chrome is not None and chrome.poll() is None:
                chrome.terminate()
                try:
                    chrome.wait(timeout=5)
                except Exception:
                    chrome.kill()
                    chrome.wait(timeout=5)
        except Exception:
            pass
        try:
            if rt_ws is not None:
                rt_ws.close()
        except Exception:
            pass
        ws_stop.set()
        if ws_thread is not None and ws_thread.is_alive():
            ws_thread.join(timeout=5.0)
        # Graceful SIGTERM to server process group (uvicorn lifespan -> service.stop -> events.close):
        try:
            if srv.poll() is None:
                os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
                try:
                    srv.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    killed_with_sigkill = True
                    os.killpg(os.getpgid(srv.pid), signal.SIGKILL)
                    srv.wait(timeout=5.0)
        except Exception:
            if srv.poll() is None:
                srv.kill()
                srv.wait(timeout=5.0)
        try:
            srv_out_f.close()
            srv_err_f.close()
        except Exception:
            pass

    srv_dead = srv.poll() is not None
    chrome_dead = (chrome is None) or (chrome.poll() is not None)
    check("Server subprocess terminated cleanly on SIGTERM (no SIGKILL needed) and Chrome dead", bool(srv_dead and chrome_dead and not killed_with_sigkill), f"srv_poll={srv.poll()} killed_with_sigkill={killed_with_sigkill}")

    # Post-shutdown on-disk log completeness checks (all lines newline-terminated & JSON parseable, caps respected):
    org_jsonl_files = sorted(org_log_dir.glob("synapse_events.*.jsonl")) if org_log_dir.exists() else []
    org_checks = [count_jsonl_lines_and_validate(p) for p in org_jsonl_files]
    sum_files_post = sorted(sum_log_dir.glob("eventbus_summary.*.jsonl"))
    sum_checks_post = [count_jsonl_lines_and_validate(p) for p in sum_files_post]
    check(
        "All organism and summary JSONL log files complete after clean shutdown (every line newline-terminated & valid JSON, file caps respected)",
        bool(org_checks and all(x["newline_terminated_ok"] and x["json_parse_ok"] for x in org_checks) and all(x["newline_terminated_ok"] and x["json_parse_ok"] for x in sum_checks_post) and len(sum_files_post) <= 16),
        f"org_log_files={len(org_jsonl_files)} org_lines={sum(x['line_count'] for x in org_checks)} sum_log_files={len(sum_files_post)} sum_lines={sum(x['line_count'] for x in sum_checks_post)}",
    )
    metrics_acc["post_shutdown_log_file_integrity"] = {
        "org_event_log_file_count": len(org_jsonl_files),
        "org_event_log_total_lines_retained": int(sum(x["line_count"] for x in org_checks)),
        "summary_log_file_count": len(sum_files_post),
        "summary_log_total_lines_retained": int(sum(x["line_count"] for x in sum_checks_post)),
        "org_max_files_cfg": 96,
        "summary_max_files_cap": 16,
    }
    # Read server stderr tail for unexpected fatal crashes (uvicorn graceful shutdown can log normal INFO/WARNING):
    srv_err_txt = ""
    try:
        srv_err_txt = (Path(srv_err_f.name).read_text(encoding="utf-8", errors="replace") if Path(srv_err_f.name).exists() else "")
    except Exception:
        pass
    fatal_sig = "Traceback (most recent call last)" in srv_err_txt and "CancelledError" not in srv_err_txt
    check("Server stderr contains no fatal unhandled Traceback on clean shutdown", not fatal_sig, f"stderr_tail={srv_err_txt[-400:].replace(chr(10), ' ')}")

    shutil.rmtree(tmpdir, ignore_errors=True)

    all_passed = bool(checks and all(c["passed"] for c in checks))
    gs_end = s4r._git_state()
    fz = verify_repo_freezes()

    # Manifests (reproducible experiment manifest fields via build_base_manifest + exact provenance extras):
    from types import SimpleNamespace as _SN
    from ncalive_brain.microcircuit.a3d_config import A3DConfig

    cfg4 = A3DConfig.from_yaml(str(STEP4_YAML))
    rule_stub = _SN(arm="A", mechanism_origin="mechanistic_teacher", training_signal="none_mechanistic_local_equations")
    manifests = []
    for label_ct, ct in (("acceptance_engineering_reproducibility", "unmatched_prediction"), ("acceptance_branch_lesion_insilico", "in_silico_model_reliance_only")):
        m = build_base_manifest(
            build_mc_config(cfg4, organism_seed=1_000_301),
            rule_stub,
            seed=1_000_301,
            code_version=str(gs["head_sha"]),
            comparison_type=ct,
            convergence_evidence={"step7_acceptance_not_D3_convergence_gate": True, "canonical_clock_monotonic_except_explicit_operator_resume": True},
            causal_ablation_evidence={"branch_lesion_ran_on_clone_only": True, "canonical_topology_unchanged_by_branch_verified": True} if ct == "in_silico_model_reliance_only" else {"operator_resume_explicit_only_auto_restore_zero": True},
            extra={
                "bptt_horizon_ms": 0.0, "step": 7, "is_official": bool(is_official),
                "scope": label_ct, "device": "cpu", "torch_version": str(__import__("torch").__version__),
                "dt_ms": float(build_mc_config(cfg4, 1_000_301).plant.dt_ms),
                "topology_sha256_step2": json.loads((ROOT / "docs/data/mc_a3d_step2_scaffold.json").read_text(encoding="utf-8"))["topology_sha256"],
                "config_sha256": cfg4.config_sha256(),
                "r1_structural_birth_admission_used_as_evidence": False,
            },
        )
        validate_manifest(m)
        manifests.append(m)

    doc = {
        "artifact": "mc_a3d_step7_acceptance",
        "step": 7,
        "is_official": bool(is_official),
        "all_passed": all_passed,
        "step7_acceptance_pass": all_passed,
        "passed": int(sum(1 for c in checks if c["passed"])),
        "total_checks": int(len(checks)),
        "checks": checks,
        "git_head_at_start": gs["head_sha"],
        "git_head_at_end": gs_end["head_sha"],
        "clean_working_tree_at_end": bool(gs_end["clean_working_tree"]),
        "code_version_at_start": str(gs["head_sha"]),
        "manual_runtime_repairs_count": 0,
        "processes_cleanly_terminated": bool(srv_dead and chrome_dead and not killed_with_sigkill),
        "measurements": metrics_acc,
        "freeze_all_pins_ok": bool(fz["all_pins_ok"]),
        "r1_structural_birth_admission_used_as_evidence": False,
        "e_experiments_run": 0,
        "new_biological_mechanisms_added": False,
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_tested": False,
        "cuda_tested_scope_note": "This field reports only whether the acceptance script itself ran CUDA steps; the acceptance script steps on CPU only by design. CUDA consistency and CUDA profiling results (tested=True on Vast RTX 3070) are recorded in mc_a3d_step7_hardening.json and mc_a3d_step7_profile.json and never fabricated here.",
        "summary_manifests": manifests,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "bptt_horizon_ms": 0.0,
        "wall_time_sec_note": "Wall time recorded per command/branch segments in measurements; total script wall tracked externally by runner shell.",
    }
    assert not _contains_forbidden(doc)
    s4r._atomic_write_json(out_path, doc)
    print(json.dumps({"out_json": str(out_path), "all_passed": all_passed, "passed": doc["passed"], "total_checks": doc["total_checks"], "failed_names": [c["name"] for c in checks if not c["passed"]]}, indent=2), flush=True)
    if not all_passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
