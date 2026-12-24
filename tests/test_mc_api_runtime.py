from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from ncalive_brain.cli import main as cli_main
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.runtime_adapter import MicrocircuitRuntime
from ncalive_brain.server import create_app


def _small_rt(n: int = 100, seed: int = 11) -> MicrocircuitRuntime:
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=seed,
        overrides={
            "graph": {"substrate": "generic", "num_cells": n, "mean_in_degree": 16.0},
            "plasticity": {"plasticity_enabled": True, "mech_mult_soft": False, "mech_lr": 0.01},
            "task": {"name": "delayed_reward_cue", "sensory_cells_per_cue": 8, "readout_cells_per_group": 8},
        },
    )
    return MicrocircuitRuntime(cfg, speed_ticks_per_sec=100.0)


def _assert_no_latent_fields(obj) -> None:
    txt = json.dumps(obj)
    assert "e_lat_" not in txt
    assert "cell_h_" not in txt


def test_adapter_rest_endpoints_and_latent_non_leakage(tmp_path: Path):
    rt = _small_rt(120)
    app = create_app(runtime=rt, viewer_dist=tmp_path / "no_dist", start_worker=False)
    with TestClient(app) as client:
        assert client.get("/api/health").json()["ok"] is True
        st = client.get("/api/status").json()
        assert st["config"]["engine_kind"] == "microcircuit"
        assert st["metrics"]["engine_kind"] == "microcircuit"

        snap = client.get("/api/snapshot?synapses=true").json()
        assert snap["type"] == "snapshot" and snap["engine_kind"] == "microcircuit"
        assert len(snap["positions"]) == 120 and len(snap["region_id"]) == 120
        assert len(snap["cell_class"]) == 120
        assert "hidden" not in snap
        _assert_no_latent_fields(snap)
        # Display positions scaled to ~[-1.2, 1.2] from um positions
        assert max(abs(p[0]) for p in snap["positions"]) < 2.0

        ls = client.get("/api/synapses?max_edges=50").json()
        assert len(ls["edges"]) <= 50 and ls["total_synapses"] > 0

        b = client.get("/api/bundles").json()
        assert b["region_names"] == ["E", "I"] and len(b["centroids"]) == 2

        ge = client.get("/api/geometry_edges?max_edges=500").json()
        assert "edges" in ge and "geometry_version" in ge

        c0 = client.get("/api/cell/5").json()
        assert c0["id"] == 5 and c0["hidden"] == []
        assert "v_mv" in c0["microcircuit"]
        assert abs(c0["position_um"][0]) > 1.5  # physical um coordinates preserved separately
        _assert_no_latent_fields(c0)
        assert client.get(f"/api/cell/{10**6}").status_code == 400

        cds = client.post("/api/cell_details", json={"cell_ids": [1, 2]}).json()
        assert len(cds["cells"]) == 2

        pw = client.post("/api/pathways", json={"source_id": 0, "mode": "downstream", "max_depth": 2}).json()
        assert pw["mode"] == "downstream" and 0 in pw["nodes"]
        pw_b = client.post("/api/pathways", json={"source_id": 0, "target_id": 3, "mode": "between"}).json()
        assert pw_b["mode"] == "between"

        # Stimulation and command endpoints
        stim = client.post("/api/command", json={"type": "stimulate", "cell_ids": [1, 2, 3], "value": 4.0, "duration": 20}).json()
        assert stim["ok"] and stim["result"]["target_count"] == 3
        rt.step(20)
        assert all(math_isfinite(v) for v in rt.metrics.latest["regional_activity"])

        rp = client.post("/api/command", json={"type": "reward_pulse", "amplitude": 1.0, "duration_ms": 15}).json()
        assert rp["ok"] is True

        # Frozen-rule guard: online f_theta training rejected via HTTP 400
        bad_online = client.post("/api/command", json={"type": "set_online_learning", "enabled": True})
        assert bad_online.status_code == 400 and bad_online.json()["ok"] is False

        # Invalid lesion (fraction out of range) -> 400 and canonical lifetime unchanged
        t_pre = rt.lifetime_step
        bad_les = client.post("/api/command", json={"type": "apply_lesion", "fraction": 5.0})
        assert bad_les.status_code == 400 and rt.lifetime_step == t_pre

        # Valid lesion: edges removed, soma positions unchanged, exact lost pairs tracked, in_silico tag
        pos_before = rt.engine.topo.positions.detach().clone()
        step_before_les = rt.lifetime_step
        les = client.post("/api/command", json={"type": "apply_lesion", "target": "synapses", "mode": "random", "fraction": 0.1, "only_exc": True}).json()
        assert les["ok"] and les["result"]["lesion"]["lost_synapses"] > 0
        assert les["result"]["comparison_type"] == "in_silico_model_reliance_only"
        assert torch.equal(pos_before, rt.engine.topo.positions.detach())
        assert rt.lifetime_step == step_before_les  # lesion itself does not advance or reset lifetime
        assert rt.n_allocated == 120
        st2 = client.get("/api/status").json()
        assert len(st2["metrics"]["lesions"]) == 1 and st2["metrics"]["lesions"][0]["lesion_size"]["lost_synapses"] > 0

        # Checkpoint save/resume preserves step & continues lifetime
        ck = client.post("/api/checkpoint", json={"path": str(tmp_path / "mc_ck.pt")}).json()
        assert ck["ok"] and Path(ck["path"]).exists()
        saved_step = ck["lifetime_step"]
        rt.step(15)
        assert rt.lifetime_step == saved_step + 15
        res = client.post("/api/resume", json={"path": ck["path"]}).json()
        assert res["ok"] and res["step"] == saved_step and rt.lifetime_step == saved_step

        sp = client.post("/api/snapshot", json={"name": "snap_a"}).json()
        assert sp["ok"] and "snap_a" in rt.saved_snapshots
        rt.step(10)
        res2 = client.post("/api/command", json={"type": "resume_checkpoint", "snapshot_name": "snap_a"}).json()
        assert res2["ok"] and rt.lifetime_step == sp["result"]["lifetime_step"]

        ev = client.post("/api/evaluate", json={"snapshot_name": "snap_a", "steps": 16}).json()
        assert 0.0 <= ev["accuracy"] <= 1.0 and ev["plasticity_enabled"] is False
        assert ev["canonical_lifetime_step_before"] == ev["canonical_lifetime_step_after"]
        assert rt.lifetime_step == sp["result"]["lifetime_step"]  # canonical not advanced by eval on clone

        evs = client.get("/api/events?limit=20").json()
        assert len(evs["events"]) > 0 and all("seq" in e and "cause" in e for e in evs["events"])


def math_isfinite(x: float) -> bool:
    import math
    return math.isfinite(float(x))


def test_adapter_plasticity_toggle_and_frozen_f_theta_on_E_strict():
    rt = _small_rt(100, seed=23)
    # Plasticity OFF leaves s_* weights bitwise unchanged; ON with reward pulses changes them
    rt.plasticity_enabled = False
    s_idx = rt.engine.reg.e_idx("s_ampa")
    w0 = rt.engine.state.edge_ch[0, :, s_idx].detach().clone()
    rt.apply_command({"type": "stimulate", "cell_ids": list(range(20)), "value": 5.0, "duration": 50})
    rt.apply_command({"type": "reward_pulse", "amplitude": 1.0, "duration_ms": 40})
    rt.step(60)
    w1 = rt.engine.state.edge_ch[0, :, s_idx].detach().clone()
    assert torch.equal(w0, w1)

    rt.plasticity_enabled = True
    rt.apply_command({"type": "stimulate", "cell_ids": list(range(20)), "value": 5.0, "duration": 50})
    rt.apply_command({"type": "reward_pulse", "amplitude": 1.0, "duration_ms": 40})
    rt.step(80)
    w2 = rt.engine.state.edge_ch[0, :, s_idx].detach().clone()
    assert not torch.equal(w1, w2)

    # E-strict adapter never updates f_theta weights even during life with plasticity enabled
    cfg_e = MicrocircuitConfig.for_arm(
        "E-strict",
        seed=7,
        overrides={
            "graph": {"num_cells": 80, "mean_in_degree": 16.0},
            "params": {"edge_init_out_std": 0.05},
            "task": {"sensory_cells_per_cue": 8, "readout_cells_per_group": 8},
        },
    )
    cfg_e.validate()
    rt_e = MicrocircuitRuntime(cfg_e)
    params0 = {k: v.detach().clone() for k, v in rt_e.engine.rule.model.state_dict().items()}
    rt_e.step(60)
    rt_e.apply_command({"type": "reward_pulse", "amplitude": 1.0, "duration_ms": 30})
    rt_e.step(80)
    rt_e.apply_command({"type": "evaluate_snapshot", "steps": 12})
    for k, v in rt_e.engine.rule.model.state_dict().items():
        assert torch.equal(v.detach(), params0[k]), f"f_theta tensor {k} changed at runtime"


def test_adapter_bounded_wall_clock_lock_slices_and_ws(tmp_path: Path):
    rt = _small_rt(100, seed=31)
    rt.running = True
    rt.speed_steps_per_sec = 0.0
    slices = []
    for _ in range(8):
        done = rt.simulation_tick_wall_clock()
        slices.append(done)
        assert 1 <= done <= 16
    # Verify lock is promptly acquirable from another thread between slices
    acquired = []

    def grab():
        t0 = time.perf_counter()
        with rt.lock:
            acquired.append(time.perf_counter() - t0)

    rt.running = False
    time.sleep(0.08)  # paused period -> no debt accumulation
    rt.running = True
    th = threading.Thread(target=grab)
    th.start()
    for _ in range(5):
        rt.simulation_tick_wall_clock()
    th.join(timeout=2.0)
    assert acquired and acquired[0] < 0.2
    rt.running = False

    app = create_app(runtime=rt, viewer_dist=tmp_path / "none", start_worker=False)
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            first = json.loads(ws.receive_text())
            assert first["type"] == "snapshot" and first["engine_kind"] == "microcircuit"
            ws.send_text(json.dumps({"type": "command", "command": {"type": "set_speed", "speed": 333}, "request_id": "r1"}))
            got = False
            for _ in range(15):
                m = json.loads(ws.receive_text())
                if m.get("type") == "command_result" and m.get("request_id") == "r1":
                    assert m["ok"] is True
                    got = True
                    break
            assert got and rt.speed_steps_per_sec == 333.0

            # Direct microcircuit-specific command form over WS
            ws.send_text(json.dumps({"type": "reward_pulse", "amplitude": 1.0, "duration_ms": 10, "request_id": "r2"}))
            got2 = False
            for _ in range(15):
                m = json.loads(ws.receive_text())
                if m.get("type") == "command_result" and m.get("request_id") == "r2":
                    assert m["ok"] is True
                    got2 = True
                    break
            assert got2


def test_cli_headless_mc_and_yaml_configs(tmp_path: Path, capsys):
    ck = tmp_path / "headless_mc.pt"
    rc = cli_main(["headless-mc", "--config", "configs/microcircuit/smoke.yaml", "--steps", "40", "--print-interval", "20", "--save", str(ck)])
    assert rc == 0 and ck.exists()
    out1 = capsys.readouterr().out
    assert "SUMMARY" in out1 and "microcircuit" in out1

    rc2 = cli_main(["headless-mc", "--resume", str(ck), "--steps", "20", "--print-interval", "20"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "SUMMARY" in out2

    rc3 = cli_main(["headless-mc", "--config", "configs/microcircuit/v1_laminar.yaml", "--n-cells", "80", "--steps", "20", "--print-interval", "20"])
    assert rc3 == 0


def test_laminar_substrate_region_names_and_cell_class():
    cfg = MicrocircuitConfig.for_arm("A", seed=19, overrides={"graph": {"substrate": "v1_laminar", "num_cells": 120, "mean_in_degree": 16.0}})
    rt = MicrocircuitRuntime(cfg)
    snap = rt.snapshot_message(include_positions=True, include_synapses=True)
    assert snap["region_names"] == ["L2/3", "L4", "L5", "L6"]
    classes = set(snap["cell_class"])
    assert 0 in classes  # excitatory present
    assert classes.issubset({0, 1, 2, 3, 4, 5})
