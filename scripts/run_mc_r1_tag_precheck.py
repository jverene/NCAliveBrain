#!/usr/bin/env python3
"""Parallel fixture pre-check for R1 synaptic_tag on seed 21 (NOT admission evidence)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_mc_r1_admissions as r1
from ncalive_brain.microcircuit.pool_context import make_spawn_context


def _tag_point_worker(job: dict) -> dict:
    t0 = time.perf_counter()
    r = r1._ablate_synaptic_tag(
        int(job["seed"]),
        mech_lr_f=float(job["mech_lr"]),
        tag_gain_f=float(job["tag_gain"]),
        rew_dur_f=float(job["rew_dur"]),
    )
    r["job"] = job
    r["wall_sec"] = time.perf_counter() - t0
    print(
        f"[tag precheck] job={job} metric={r['metric_value']:.4f} kill={r['kill_triggered']} "
        f"gain T/F={r['true_summary']['gain_hz']:.3f}/{r['false_summary']['gain_hz']:.3f} "
        f"ind_gain T/F={r['true_summary']['gain_ind_hz']:.3f}/{r['false_summary']['gain_ind_hz']:.3f} "
        f"Er T/F={r['true_summary']['pl_e_rate_hz']:.2f}/{r['false_summary']['pl_e_rate_hz']:.2f} wall={r['wall_sec']:.1f}s",
        flush=True,
    )
    return r


def main() -> None:
    points = [
        {"seed": 21, "mech_lr": 0.003, "tag_gain": 1.0, "rew_dur": 20.0},
        {"seed": 21, "mech_lr": 0.005, "tag_gain": 0.5, "rew_dur": 20.0},
        {"seed": 21, "mech_lr": 0.01, "tag_gain": 0.5, "rew_dur": 5.0},
        {"seed": 21, "mech_lr": 0.02, "tag_gain": 0.2, "rew_dur": 5.0},
    ]
    t0 = time.perf_counter()
    ctx = make_spawn_context()
    with ctx.Pool(4) as pool:
        res = pool.map(_tag_point_worker, points)
    out = ROOT / "results" / "mc_experiments" / "r1_admissions" / "tag_fixture_precheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"note": "fixture pre-check only, not admission evidence", "wall_sec": time.perf_counter() - t0, "points": res}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[tag precheck] wrote {out} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
