"""Long closed-loop rollout stability measurement and Pool worker for OF track (CL_LONG).

Runs continuous hard-spike (surrogate=False) plasticity-ON life from life_init_sd for 20,000 ms (20,000 ticks)
with f_theta frozen (rule.set_frozen(True)) and OutcomeFeedbackTask contingent feedback (shuffled_reward=False).
Bounds checked by of_gates.compute_cl_long_pass are pre-declared in docs/OUTCOME_FEEDBACK_TRACK.md §6.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit.ladder import build_ladder_topology
from ncalive_brain.microcircuit.of_life import build_of_A_life_init, prepare_of_engine_from_life_init
from ncalive_brain.microcircuit.of_task import OF_RUNG, build_of_cfg_dict, make_of_engine
from ncalive_brain.microcircuit.pool_context import boost_self


def measure_long_rollout(eng: Any, n_ticks: int, stream_seed: int) -> dict[str, Any]:
    """Run `eng` for `n_ticks` continuous hard-spike ticks on `stream_seed` and summarize rate/s stability.

    Caller passes engine already loaded from life_init_sd with mode set (plasticity_enabled, modulator_gain).
    First/last E-rate windows are the first and last `min(5000, n_ticks // 4)` ticks (5,000 ms for official n_ticks=20000).
    """
    task = eng.task
    task.stream_seed = int(stream_seed)
    task.stream_seeds = None
    task.contingency_seeds = None
    task.shuffled_reward = False
    task.reversible = False
    task.phase_origin_tick = int(eng.tick)
    task.extra_reward_delay_ms = 0.0
    task.m_env_override = None
    task._compute_schedule()
    task._rebuild_sens_template()
    task._ca_acc = torch.zeros(1, dtype=torch.float32)
    task._m_cur = torch.zeros(1, dtype=torch.float32)
    task._ca_trial_idx = -1

    r_sd0 = copy.deepcopy(eng.rule.state_dict())
    req_grad_all_false = bool(all(not p.requires_grad for p in eng.rule.parameters()))

    exc_np = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    n_exc = max(1, int(exc_np.sum()))
    sa_idx = int(eng.reg.e_idx("s_ampa"))
    dt_s = float(task.dt_ms) / 1000.0

    w = min(5000, int(n_ticks) // 4)
    e_spk_total = 0.0
    e_spk_first = 0.0
    e_spk_last = 0.0
    q_spk_total = 0.0
    s_end_last_tick = float("nan")
    nonfinite_ok = True
    finite_every_tick = True

    with torch.no_grad():
        for t in range(int(n_ticks)):
            spk = eng.step_one(surrogate=False)[0].detach().cpu().numpy().astype(np.float64)
            e_t = float(spk[exc_np].sum())
            e_spk_total += e_t
            if t < w:
                e_spk_first += e_t
            if t >= int(n_ticks) - w:
                e_spk_last += e_t
            q_spk_total += float(spk[int(task.q_index)])
            if not eng.check_nonfinite():
                finite_every_tick = False
                nonfinite_ok = False
        s_end_last_tick = float(eng.state.edge_ch[0, :, sa_idx].mean().item())
        nonfinite_ok = bool(nonfinite_ok and eng.check_nonfinite())

    dur_s = float(n_ticks) * dt_s
    win_s = float(w) * dt_s
    mean_e_rate = float(e_spk_total / max(1, n_exc) / max(1e-12, dur_s))
    first_e_rate = float(e_spk_first / max(1, n_exc) / max(1e-12, win_s))
    last_e_rate = float(e_spk_last / max(1, n_exc) / max(1e-12, win_s))
    ratio_lf = float(last_e_rate / first_e_rate) if first_e_rate > 1e-9 else -1.0

    from ncalive_brain.microcircuit.ladder_run import _rule_sd_equal
    ft_unch = bool(_rule_sd_equal(r_sd0, eng.rule.state_dict()) and req_grad_all_false)
    return {
        "n_ticks": int(n_ticks),
        "stream_seed": int(stream_seed),
        "mean_e_rate_hz": mean_e_rate,
        "first_5s_e_rate_hz": first_e_rate,
        "last_5s_e_rate_hz": last_e_rate,
        "e_rate_last_over_first": ratio_lf,
        "s_ampa_end_mean": s_end_last_tick,
        "q_mean_rate_hz": float(q_spk_total / max(1e-12, dur_s)),
        "nonfinite_ok": bool(nonfinite_ok and finite_every_tick and np.isfinite(s_end_last_tick)),
        "f_theta_unchanged": ft_unch,
        "window_5s_ticks": int(w),
    }


def cl_long_seed_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    n_ticks = int(job.get("n_ticks", 20000))

    ck = load_checkpoint_file(job["ckpt_path"], map_location="cpu")
    cfg_dict = ck["cfg_dict"]
    life_init_sd = ck["life_init_engine_sd"]
    rule_meta = ck["rule_meta"]
    seed = int(ck["seed"])
    life_ss = int(ck["life_stream_seed"])
    topo = build_ladder_topology(OF_RUNG)

    e_main = prepare_of_engine_from_life_init(cfg_dict, life_init_sd, rule_meta, "contingent", topology=topo)
    m_e = measure_long_rollout(e_main, n_ticks, life_ss)

    e_s2 = prepare_of_engine_from_life_init(cfg_dict, life_init_sd, rule_meta, "contingent", topology=topo)
    m_e_s2 = measure_long_rollout(e_s2, n_ticks, life_ss + 777)

    cfg_a = build_of_cfg_dict(seed, "A")
    a_init_sd, a_rule_meta = build_of_A_life_init(cfg_a, seed, topo)
    a_main = prepare_of_engine_from_life_init(cfg_a, a_init_sd, a_rule_meta, "contingent", topology=topo)
    m_a = measure_long_rollout(a_main, n_ticks, life_ss)

    return {
        "seed": seed,
        "ckpt_path": str(job["ckpt_path"]),
        "life_stream_seed": life_ss,
        "e_metrics": m_e,
        "e_metrics_stream2_descriptive": m_e_s2,
        "a_metrics": m_a,
        "wall_sec": float(time.perf_counter() - t0),
    }
