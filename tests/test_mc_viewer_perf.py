from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_microcircuit_viewer_perf_measured_separately_and_valid():
    p = ROOT / "docs/data/mc_viewer_perf.json"
    assert p.exists()
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["record_type"] == "measured_microcircuit_viewer_fps_and_sim_throughput"
    assert d["engine_kind"] == "microcircuit" and d["n_cells"] == 1000
    assert d["all_windows_running"] is True and d["viewer_fps_positive_all_windows"] is True
    assert d["zero_uncaught_js_exceptions"] is True and d["zero_console_errors"] is True

    ms = d["measurements"]
    assert {m["speed_dropdown_value"] for m in ms} == {"200", "1000", "0"}
    for m in ms:
        assert m["viewer_rAF_fps_measured"] > 0.0
        assert m["sim_steps_per_sec_delta_over_wall"] > 0.0
        assert m["server_step_end"] > m["server_step_start"]
        assert abs(m["viewer_rAF_fps_measured"] - m["sim_steps_per_sec_delta_over_wall"]) > 1.0
