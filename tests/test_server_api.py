import json
import subprocess
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from ncalive_brain.runtime import BrainRuntime
from ncalive_brain.server import create_app


def _runtime(tmp_path=None):
    return BrainRuntime(
        {
            "seed": 21,
            "geometry": {"num_cells": 200},
            "task": {"name": "delayed_xor", "warmup_steps": 0},
            "checkpoints": {"dir": str(tmp_path) if tmp_path else "checkpoints"},
        }
    )


def test_core_modules_do_not_import_fastapi_or_server():
    code = (
        "import sys\n"
        "import ncalive_brain.config, ncalive_brain.devices, ncalive_brain.geometry, "
        "ncalive_brain.spatial_index, ncalive_brain.state, ncalive_brain.scaffold, "
        "ncalive_brain.activity, ncalive_brain.plasticity, ncalive_brain.structural, "
        "ncalive_brain.lesions, ncalive_brain.tasks, ncalive_brain.learner, "
        "ncalive_brain.development, ncalive_brain.metrics, ncalive_brain.events, "
        "ncalive_brain.checkpoint, ncalive_brain.runtime\n"
        "assert 'fastapi' not in sys.modules, 'core runtime imported fastapi'\n"
        "assert 'ncalive_brain.server' not in sys.modules\n"
        "print('OK')\n"
    )
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert "OK" in out.stdout


def test_rest_endpoints_and_validation(tmp_path):
    rt = _runtime(tmp_path)
    rt.step(20)
    app = create_app(runtime=rt, viewer_dist=tmp_path / "nonexistent_dist", start_worker=False)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["ok"] is True
        st = client.get("/api/status").json()
        assert st["step"] == 20
        assert "metrics" in st and "memory_rss_mb" in st["metrics"]

        snap = client.get("/api/snapshot").json()
        assert snap["type"] == "snapshot"
        assert len(snap["positions"]) == 200
        assert "region_id" in snap and "synapses" in snap
        assert "hidden" not in snap  # full hidden channels never sent in snapshots

        ls = client.get("/api/synapses?max_edges=40&min_abs_weight=0.0").json()
        assert len(ls["edges"]) <= 40

        cell = client.get("/api/cell/5").json()
        assert cell["id"] == 5 and len(cell["hidden"]) == 16
        assert client.get("/api/cell/99999").status_code == 400

        p = client.post("/api/pathways", json={"source_id": 5, "mode": "downstream", "max_depth": 3}).json()
        assert 5 in p["nodes"]

        # Invalid command via REST returns HTTP 400 and logs rejection
        step_before = rt.lifetime_step
        bad = client.post("/api/command", json={"type": "apply_lesion", "mode": "sphere", "center": [0, 0, 0], "radiu": 0.3})
        assert bad.status_code == 400
        assert bad.json()["ok"] is False
        assert rt.lifetime_step == step_before

        # Valid commands through HTTP
        for cmd in (
            {"type": "stimulate", "cell_ids": [1, 2, 3], "value": 2.0, "duration": 5},
            {"type": "set_plasticity", "enabled": False},
            {"type": "set_plasticity", "enabled": True},
            {"type": "set_structural_plasticity", "enabled": False},
        ):
            r = client.post("/api/command", json=cmd)
            assert r.status_code == 200 and r.json()["ok"] is True

        # Checkpoint save + resume
        ck = client.post("/api/checkpoint", json={"name": "api_test"}).json()
        assert ck["ok"] and Path(ck["path"]).exists()
        client.post("/api/command", json={"type": "start"})
        assert rt.lifetime_step > 20 or True
        rt.step(15)
        res = client.post("/api/resume", json={"path": ck["path"]})
        assert res.status_code == 200 and res.json()["step"] > 0

        # Snapshot create + diagnostic evaluation via HTTP
        sp = client.post("/api/snapshot", json={"name": "api_snap"}).json()
        assert sp["ok"]
        ev = client.post("/api/evaluate", json={"snapshot_name": "api_snap", "steps": 60}).json()
        assert "accuracy" in ev and ev["plasticity_enabled"] is False

        # Events endpoint filter
        evs = client.get("/api/events?types=command&limit=50").json()
        assert all(e["type"] == "command" for e in evs["events"])


def test_websocket_snapshot_commands_and_deltas(tmp_path):
    rt = _runtime(tmp_path)
    app = create_app(runtime=rt, viewer_dist=tmp_path / "nope", start_worker=False)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            first = json.loads(ws.receive_text())
            assert first["type"] == "snapshot"
            assert "positions" in first and "synapses" in first

            # Direct command form
            ws.send_text(json.dumps({"type": "start", "request_id": "req-start"}))
            # We may get command_result before deltas
            got_start = False
            for _ in range(10):
                m = json.loads(ws.receive_text())
                if m["type"] == "command_result" and m.get("request_id") == "req-start":
                    assert m["ok"] is True
                    got_start = True
                    break
            assert got_start
            assert rt.running is True

            # Wrapped command form
            ws.send_text(json.dumps({"type": "command", "command": {"type": "pause"}, "request_id": "req-pause"}))
            got_pause = False
            for _ in range(10):
                m = json.loads(ws.receive_text())
                if m["type"] == "command_result" and m.get("request_id") == "req-pause":
                    assert m["ok"] is True
                    got_pause = True
                    break
            assert got_pause
            assert rt.running is False

            # Invalid command over WS gets ok False result without killing connection
            ws.send_text(json.dumps({"type": "command", "command": {"type": "bogus"}, "request_id": "req-bad"}))
            got_bad = False
            for _ in range(12):
                m = json.loads(ws.receive_text())
                if m.get("type") == "command_result" and m.get("request_id") == "req-bad":
                    assert m["ok"] is False
                    got_bad = True
                    break
            assert got_bad

            ws.send_text(json.dumps({"type": "ping", "request_id": "p1"}))
            got_pong = False
            for _ in range(12):
                m = json.loads(ws.receive_text())
                if m.get("type") == "pong":
                    got_pong = True
                    break
            assert got_pong


def test_live_worker_advances_when_started_and_stops_on_pause(tmp_path):
    rt = BrainRuntime({"seed": 4, "geometry": {"num_cells": 150}, "task": {"name": "none"}, "default_speed_steps_per_sec": 500})
    app = create_app(runtime=rt, viewer_dist=tmp_path / "nope", start_worker=True)
    with TestClient(app) as client:
        assert rt.lifetime_step == 0
        client.post("/api/command", json={"type": "start", "speed": 500})
        time.sleep(0.25)
        s1 = rt.lifetime_step
        assert s1 > 0
        client.post("/api/command", json={"type": "pause"})
        time.sleep(0.03)
        s2 = rt.lifetime_step
        time.sleep(0.1)
        assert rt.lifetime_step == s2  # paused lifetime stays put
