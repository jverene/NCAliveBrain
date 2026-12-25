from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.tasks import create_task_for_engine
from run_mc_d2_mechanism import _life_perf_plastic_only


def test_life_perf_plastic_only_respects_plastic_on_false_control():
    cfg = MicrocircuitConfig.for_arm(
        "A", seed=3, overrides={"graph": {"num_cells": 64, "mean_in_degree": 8}, "task": {
            "name": "delayed_reward_cue", "period_ms": 200, "sensory_delay_ms": 5.0,
            "cue_duration_ms": 20.0, "reward_delay_ms": 65.0, "reward_duration_ms": 15.0,
            "sensory_cells_per_cue": 8, "readout_cells_per_group": 10,
        }}
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.rule.set_frozen(True)

    s_idx = eng.reg.e_idx("s_ampa")
    w0 = eng.state.edge_ch[0, :, s_idx].clone()
    _life_perf_plastic_only(eng, n_life_trials=3, n_probe_trials=2, plastic_on=False)
    w_after_nl = eng.state.edge_ch[0, :, s_idx].clone()
    assert torch.equal(w0, w_after_nl), "base_eng weights mutated or control flag ignored"

    out_off = _life_perf_plastic_only(eng, n_life_trials=3, n_probe_trials=2, plastic_on=False)
    out_on = _life_perf_plastic_only(eng, n_life_trials=3, n_probe_trials=2, plastic_on=True)
    for k in ("delay_hz", "imm_hz", "e_rate_hz"):
        assert isinstance(out_off[k], float) and isinstance(out_on[k], float)
    assert torch.isfinite(torch.tensor(out_on["e_rate_hz"]))
