"""Module-level Pool worker functions for A3D Step 3 structural rewiring runs.

Spawn-picklable by qualified module name. Workers call `boost_self()` and
`torch.set_num_threads(1)`. Import NO E training/meta modules and NO FastAPI/server modules.
Never mutate canonical organism during frozen probes (probes run on bare engine built from
`org.state_dict()` with `probe_a3d_frozen_clone` which clones and verifies immutability).
"""

from __future__ import annotations

import hashlib
import math
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig
from ncalive_brain.microcircuit.a3d_hashes import topology_arrays_sha256
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd, probe_a3d_frozen_clone
from ncalive_brain.microcircuit.a3d_seeds import ind_probe_stream_seed
from ncalive_brain.microcircuit.a3d_step2_workers import (
    _compact_probe,
    _init_phys_state_sha,
    _setup_worker,
)
from ncalive_brain.microcircuit.a3d_structural import (
    BIRTH_CAUSES,
    DEFAULT_STRUCTURAL_CAPS,
    PRUNE_CAUSES,
    A3DStructuralOperator,
)
from ncalive_brain.microcircuit.a3d_topology_edit import is_present_in_sorted_keys, pair_keys
from ncalive_brain.microcircuit.provenance import _contains_forbidden

STEP3_WORKER_KIND = "a3d_step3_worker"


def _sha1d_f64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.float64).tobytes()).hexdigest()


def _sha_tensor_i64_or_f32(t: torch.Tensor) -> str:
    b = t.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(b).hexdigest()


def compute_expected_menv_and_trial_sha(org: A3DOrganism, T_life: int) -> tuple[str, str]:
    """Exact expected per-tick m_env vector SHA and per-trial tuple SHA from pure task schedule."""
    t = org.task
    origin = int(t.phase_origin_tick)
    period = int(t.period_ticks)
    n_t = int(T_life)
    m_env_vec = np.zeros(n_t, dtype=np.float64)
    r_amp = float(t.reward_amplitude)
    u_amp = float(t.m_env_unrewarded_amplitude)
    for k in range(n_t):
        inf = t.trial_info_at_tick(origin + k)
        if inf["in_reward"]:
            m_env_vec[k] = r_amp if bool(inf["rewarded"]) else u_amp
    n_trials_span = int(math.ceil(float(n_t) / float(period))) + 1
    rows_tr: list[list[int]] = []
    for ti in range(n_trials_span):
        inf0 = t.trial_info_at_tick(origin + ti * period + 1)
        rows_tr.append(
            [
                int(ti),
                int(inf0["cue"]),
                int(inf0["cue_set"]),
                int(inf0["c_plus"]),
                int(inf0["y_target"]),
                int(bool(inf0["rewarded"])),
            ]
        )
    tr_arr = np.asarray(rows_tr, dtype=np.int64)
    return _sha1d_f64(m_env_vec), hashlib.sha256(tr_arr.tobytes()).hexdigest()


def _window_graph_invariants(org: A3DOrganism, caps: dict[str, Any], stc: dict[str, Any]) -> dict[str, bool]:
    topo = org.engine.topo
    n = int(topo.N)
    src = topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    dly = topo.edge_delay.detach().cpu().numpy().astype(np.int64)
    ln = topo.edge_len_um.detach().cpu().numpy().astype(np.float64)
    e = int(len(src))
    reg_i = np.asarray(org.region_idx_np, dtype=np.int64)
    proj_w = np.asarray(org.a3d_cfg.scaffold.projection_weights, dtype=np.float64)
    alive = np.asarray(org.alive_mask, dtype=bool)
    l_ring = int(org.engine.state.spike_ring.shape[1])
    in_deg = np.bincount(dst, minlength=n)
    out_deg = np.bincount(src, minlength=n)
    sa = org.engine.state.edge_ch[0, :, org.engine.reg.e_idx("s_ampa")].detach().cpu().numpy()
    sg = org.engine.state.edge_ch[0, :, org.engine.reg.e_idx("s_gaba")].detach().cpu().numpy()
    is_exc_src = org.is_exc_mask[src]
    wl = float(np.sum(ln, dtype=np.float64))
    return {
        "no_duplicates": bool(len(np.unique(src * n + dst)) == e),
        "no_autapses": bool(np.all(src != dst)),
        "synapse_cap_ok": bool(e <= int(caps["max_synapses_cap"])),
        "in_degree_cap_ok": bool(int(in_deg.max(initial=0)) <= int(caps["max_in_degree_cap"])),
        "out_degree_cap_ok": bool(int(out_deg.max(initial=0)) <= int(caps["max_out_degree_cap"])),
        "wiring_cap_ok": bool(wl <= float(caps["max_wiring_length_um_cap"]) + 1e-6),
        "no_forbidden_projection_edges": bool(np.all(proj_w[reg_i[src], reg_i[dst]] > 0.0)),
        "no_dead_endpoint_edges": bool(np.all(alive[src]) and np.all(alive[dst])),
        "delays_ok": bool(np.all(dly >= 1) and np.all(dly < l_ring)),
        "dale_ok": bool(np.all(sa[~is_exc_src] == 0.0) and np.all(sg[is_exc_src] == 0.0)),
        "nonfinite_ok": bool(org.check_nonfinite()),
        "not_diverged": bool(not org.diverged),
    }


def _compare_u_r_full(u: A3DOrganism, r: A3DOrganism) -> dict[str, Any]:
    rep = u.bitwise_state_report(r)
    cause_eq = (
        u.cumulative_born_by_cause == r.cumulative_born_by_cause
        and u.cumulative_pruned_by_cause == r.cumulative_pruned_by_cause
    )
    extra_eq = bool(u.curriculum_extra_state == r.curriculum_extra_state)
    mism = [k for k, v in rep.items() if k != "all_equal" and not v]
    ok = bool(rep["all_equal"] and cause_eq and extra_eq and u.lifetime_step == r.lifetime_step)
    return {
        "all_bitwise_state_report": bool(rep["all_equal"]),
        "mismatch_fields": mism,
        "cause_dicts_equal": bool(cause_eq),
        "curriculum_extra_state_exact_equal": extra_eq,
        "lifetime_step_equal": bool(u.lifetime_step == r.lifetime_step),
        "end_lifetime_step": int(u.lifetime_step),
        "n_episodic_resets_equal_and_zero": bool(int(u.n_episodic_resets) == 0 and int(r.n_episodic_resets) == 0 and int(u.n_episodic_resets) == int(r.n_episodic_resets)),
        "passed": bool(ok and int(u.n_episodic_resets) == 0 and int(r.n_episodic_resets) == 0),
    }


def run_rewire_resume_audit(
    init_org_sd: dict[str, Any],
    interval_ticks: int,
    start_tick: int,
    work_dir: str | Path,
    caps: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Three-case bitwise resume audit with rewiring on one sequential branch U and three fresh R loads.

    Cases (all on `weight_plus_structure`):
      1. mid-interval `mid_t = start + interval + interval//2` (after >=2 rewires), continue to `mid_t + 2*interval` (2 more rewires).
      2. exact boundary `bnd_t` = next multiple of `interval` strictly after prior end (rewire at `bnd_t` NOT yet run), continue to `bnd_t + 2*interval`.
      3. immediately post-rewire `post_t` = `bnd_end + 1` after `step_ticks(1)` through rewire at `bnd_end`, continue to `post_t + 2*interval`.
    Checkpoints deleted immediately after load so disk holds <=1 .pt per worker at a time.
    """
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    interval = int(interval_ticks)
    start = int(start_tick)

    u = A3DOrganism.from_state_dict(init_org_sd, enable_logging=False)
    u.set_runtime_condition("weight_plus_structure")
    if caps is not None:
        u.attach_structural_operator(A3DStructuralOperator(u.a3d_cfg.structural, caps=caps))

    def _fresh_r_from_ckpt(p: Path) -> A3DOrganism:
        r = A3DOrganism.from_checkpoint(str(p), enable_logging=False)
        p.unlink(missing_ok=True)
        if caps is not None:
            r.attach_structural_operator(A3DStructuralOperator(r.a3d_cfg.structural, caps=caps))
        return r

    cases: dict[str, Any] = {}
    try:
        # Case 1: mid-interval
        mid_t = start + interval + max(1, interval // 2)
        while mid_t % interval == 0:
            mid_t += 1
        u.step_ticks(mid_t - int(u.tick))
        hist_u1 = u.curriculum_extra_state.get("structural_event_history", [])
        ticks_before_mid = [int(h["tick"]) for h in hist_u1]
        n_rew_before_mid = len(ticks_before_mid)
        mid_end = mid_t + 2 * interval
        p1 = wdir / f"ck_mid_{int(mid_t)}.pt"
        u.save_checkpoint(str(p1))
        r1 = _fresh_r_from_ckpt(p1)
        r1_mid_state_ok = bool(
            int(r1.tick) == mid_t
            and r1.plasticity_enabled
            and r1.structural_enabled
            and r1.structural_operator is not None
        )
        u.step_ticks(mid_end - int(u.tick))
        r1.step_ticks(mid_end - int(r1.tick))
        cmp1 = _compare_u_r_full(u, r1)
        rew_next_ticks = [int(tk) for tk in range(int(mid_t), int(mid_end)) if int(tk) >= start and int(tk) % interval == 0]
        n_rew_executed_between = len(rew_next_ticks)
        cases["case1_mid_interval"] = {
            "ckpt_tick": int(mid_t),
            "end_tick": int(mid_end),
            "n_rewires_before_ckpt": int(n_rew_before_mid),
            "rewire_next_ticks_after_resume_executed": rew_next_ticks,
            "n_rewires_executed_after_resume": int(n_rew_executed_between),
            "r_initial_state_after_load_ok": bool(r1_mid_state_ok),
            **cmp1,
            "passed": bool(
                cmp1["passed"]
                and r1_mid_state_ok
                and n_rew_before_mid >= 2
                and n_rew_executed_between >= 2
                and mid_t % interval != 0
            ),
        }
        r1.close_logs()
        del r1

        # Case 2: exact boundary before rewire at bnd_t executes
        bnd_t = ((int(u.tick) // interval) + 1) * interval
        while bnd_t <= int(u.tick):
            bnd_t += interval
        u.step_ticks(bnd_t - int(u.tick))
        hist_u2 = u.curriculum_extra_state.get("structural_event_history", [])
        ticks_before_bnd = [int(h["tick"]) for h in hist_u2]
        p2 = wdir / f"ck_bnd_{int(bnd_t)}.pt"
        u.save_checkpoint(str(p2))
        r2 = _fresh_r_from_ckpt(p2)
        r2_ok_init = bool(int(r2.tick) == bnd_t and r2.structural_enabled and r2.plasticity_enabled and int(bnd_t) not in ticks_before_bnd)
        bnd_end = bnd_t + 2 * interval
        u.step_ticks(bnd_end - int(u.tick))
        r2.step_ticks(bnd_end - int(r2.tick))
        cmp2 = _compare_u_r_full(u, r2)
        rew_bnd_ticks = [int(tk) for tk in range(int(bnd_t), int(bnd_end)) if int(tk) >= start and int(tk) % interval == 0]
        cases["case2_boundary"] = {
            "ckpt_tick": int(bnd_t),
            "end_tick": int(bnd_end),
            "bnd_t_multiple_of_interval": bool(bnd_t % interval == 0),
            "rewire_at_bnd_not_yet_executed_at_save": bool(int(bnd_t) not in ticks_before_bnd),
            "rewire_next_ticks_after_resume_executed": rew_bnd_ticks,
            "n_rewires_executed_after_resume": len(rew_bnd_ticks),
            "r_initial_state_after_load_ok": bool(r2_ok_init),
            **cmp2,
            "passed": bool(
                cmp2["passed"]
                and r2_ok_init
                and bnd_t % interval == 0
                and int(bnd_t) not in ticks_before_bnd
                and len(rew_bnd_ticks) >= 2
            ),
        }
        r2.close_logs()
        del r2

        # Case 3: immediately after a rewire executes (step 1 tick from boundary through rewire)
        post_prev_bnd = int(u.tick)
        u.step_ticks(1)
        post_t = int(u.tick)
        hist_u3 = u.curriculum_extra_state.get("structural_event_history", [])
        ticks_before_post = [int(h["tick"]) for h in hist_u3]
        p3 = wdir / f"ck_post_{int(post_t)}.pt"
        u.save_checkpoint(str(p3))
        r3 = _fresh_r_from_ckpt(p3)
        r3_ok_init = bool(int(r3.tick) == post_t and r3.structural_enabled and r3.plasticity_enabled and (post_t - 1) in ticks_before_post)
        post_end = post_t + 2 * interval
        u.step_ticks(post_end - int(u.tick))
        r3.step_ticks(post_end - int(r3.tick))
        cmp3 = _compare_u_r_full(u, r3)
        rew_post_ticks = [int(tk) for tk in range(int(post_t), int(post_end)) if int(tk) >= start and int(tk) % interval == 0]
        cases["case3_post_rewire"] = {
            "ckpt_tick": int(post_t),
            "rewire_just_executed_at_tick_minus_1": int(post_prev_bnd),
            "end_tick": int(post_end),
            "rewire_at_post_minus_1_executed": bool((post_t - 1) in ticks_before_post),
            "rewire_next_ticks_after_resume_executed": rew_post_ticks,
            "n_rewires_executed_after_resume": len(rew_post_ticks),
            "r_initial_state_after_load_ok": bool(r3_ok_init),
            **cmp3,
            "passed": bool(
                cmp3["passed"]
                and r3_ok_init
                and (post_t - 1) in ticks_before_post
                and len(rew_post_ticks) >= 2
            ),
        }
        r3.close_logs()
        del r3
    finally:
        u.close_logs()
        for leftover in wdir.glob("ck_*.pt"):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass

    all_ok = bool(cases and all(bool(c.get("passed")) for c in cases.values()))
    return {
        "applicable": True,
        "cases": cases,
        "case1_mid_interval_pass": bool(cases.get("case1_mid_interval", {}).get("passed")),
        "case2_boundary_pass": bool(cases.get("case2_boundary", {}).get("passed")),
        "case3_post_rewire_pass": bool(cases.get("case3_post_rewire", {}).get("passed")),
        "all_bitwise_and_extra_equal": all_ok,
    }


def _logger_final_stats(org: A3DOrganism) -> dict[str, Any]:
    org.flush_major_weight_events(emit_event=False)
    lg = org.logger
    if lg is None:
        return {
            "logger_enabled": False,
            "logger_records_written_total": 0,
            "logger_segments_dropped_total": 0,
            "logger_records_dropped_oldest_total": 0,
            "logger_n_retained_files": 0,
            "logger_max_files": int(org.a3d_cfg.runtime.event_log_max_files),
            "logger_max_bytes_per_file": int(org.a3d_cfg.runtime.event_log_max_bytes_per_file),
            "logger_total_retained_bytes": 0,
            "logger_accounting_identity_ok": bool(org.major_weight_events_total == 0 and org.synapses_created_total == 0 and org.synapses_pruned_total == 0),
            "logger_newline_accounting_exact": True,
            "logger_retained_file_cap_ok": True,
            "logger_byte_cap_bound_ok": True,
        }
    lg.flush()
    summ = lg.summary()
    nl_count = 0
    for p in lg.retained_paths():
        if not p.exists():
            continue
        with open(p, "rb") as f:
            while True:
                chunk = f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                nl_count += chunk.count(b"\n")
    rec_written = int(summ["records_written_total"])
    identity_ok = bool(rec_written == int(org.major_weight_events_total) + int(org.synapses_created_total) + int(org.synapses_pruned_total))
    newline_ok = bool(int(nl_count) + int(summ["records_dropped_oldest_total"]) == rec_written)
    ret_cap_ok = bool(int(summ["n_retained_files"]) <= int(summ["max_files"]))
    max_b = int(summ["max_bytes_per_file"])
    max_f = int(summ["max_files"])
    byte_bound_ok = bool(int(summ["total_retained_bytes"]) <= 2 * max_f * max_b)
    return {
        "logger_enabled": bool(lg.enabled),
        "logger_records_written_total": rec_written,
        "logger_segments_dropped_total": int(summ["segments_dropped_total"]),
        "logger_records_dropped_oldest_total": int(summ["records_dropped_oldest_total"]),
        "logger_n_retained_files": int(summ["n_retained_files"]),
        "logger_max_files": max_f,
        "logger_max_bytes_per_file": max_b,
        "logger_total_retained_bytes": int(summ["total_retained_bytes"]),
        "logger_accounting_identity_ok": identity_ok,
        "logger_newline_accounting_exact": newline_ok,
        "logger_retained_file_cap_ok": ret_cap_ok,
        "logger_byte_cap_bound_ok": byte_bound_ok,
        "logger_summary": summ,
    }


def _rss_mb() -> float:
    try:
        import psutil

        return float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))
    except Exception:
        return 0.0


def _state_bytes_now(org: A3DOrganism) -> int:
    st = org.engine.state
    ts = (st.cell_ch, st.edge_ch, st.edge_last_t, st.spike_ring, st.m_env)
    return int(sum(t.numel() * t.element_size() for t in ts))


def worker_step3_run(job: dict[str, Any]) -> dict[str, Any]:
    _setup_worker(int(job.get("num_threads", 1)))
    t0_all = time.perf_counter()
    cpu0_all = time.process_time()

    cond = str(job["condition"])
    role = str(job.get("role", "main"))
    seed = int(job["seed"])
    smoke = bool(job.get("smoke_mode", False))
    T_life = int(job["T_life_ticks"])
    window_ticks = int(job["window_ticks"])
    caps = job.get("caps")

    a3d_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    st_cfg = a3d_cfg.structural
    stc_dict = dict(st_cfg.__dict__)

    sd_init = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
    log_dir = Path(str(job["log_dir"]))
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    org = A3DOrganism.from_state_dict(sd_init, enable_logging=True, log_dir=log_dir, device="cpu")
    org.set_runtime_condition(cond)
    org.rule.recording_enabled = True
    org._record_major_flag = True
    org.rule.major_weight_ds_threshold = float(st_cfg.major_weight_ds_threshold)
    org.record_life_trial_rates = True
    org.life_trial_o_anticip_rates = []
    org.life_trial_y_target = []

    eff_caps = dict(org.structural_operator.caps) if org.structural_operator is not None else dict(DEFAULT_STRUCTURAL_CAPS)
    if caps is not None:
        # Explicit caps override attached operator so operator and checker use identical caps.
        org.attach_structural_operator(A3DStructuralOperator(org.a3d_cfg.structural, caps=caps))
        eff_caps = dict(org.structural_operator.caps)

    topo = org.engine.topo
    st = org.engine.state
    reg = org.engine.reg
    n = int(topo.N)
    E_init = int(topo.E)
    period = int(org.task.period_ticks)
    phase_origin = int(org.task.phase_origin_tick)
    tick_start = int(org.engine.tick)
    assert tick_start == 0, f"expected fresh init_org_sd tick 0, got {tick_start}"

    # Initial tensors/hashes for exact bitwise before/after checks.
    sa_idx, sn_idx, sg_idx = reg.e_idx("s_ampa"), reg.e_idx("s_nmda"), reg.e_idx("s_gaba")
    s_ampa0 = st.edge_ch[0, :, sa_idx].detach().cpu().clone()
    s_nmda0 = st.edge_ch[0, :, sn_idx].detach().cpu().clone()
    s_gaba0 = st.edge_ch[0, :, sg_idx].detach().cpu().clone()
    src0_t = topo.edge_src.detach().cpu().clone()
    dst0_t = topo.edge_dst.detach().cpu().clone()
    dly0_t = topo.edge_delay.detach().cpu().clone()
    len0_t = topo.edge_len_um.detach().cpu().clone()

    sa0_np = s_ampa0.numpy().astype(np.float64)
    sg0_np = s_gaba0.numpy().astype(np.float64)
    is_exc_cell = np.asarray(org.is_exc_mask, dtype=bool)
    src0_np = src0_t.numpy().astype(np.int64)
    dst0_np = dst0_t.numpy().astype(np.int64)
    seff0 = np.where(is_exc_cell[src0_np], sa0_np, sg0_np)
    init_s_eff_stats = {
        "init_s_eff_mean": float(np.mean(seff0)),
        "init_s_eff_min": float(np.min(seff0)),
        "init_s_eff_max": float(np.max(seff0)),
        "init_s_eff_count_lt_0_02": int(np.sum(seff0 < float(st_cfg.prune_negligible_weight))),
        "init_s_eff_count_lt_0_15": int(np.sum(seff0 < float(st_cfg.prune_min_strength))),
    }
    init_phys_sha = _init_phys_state_sha(st)
    init_sa_sha = hashlib.sha256(s_ampa0.numpy().tobytes()).hexdigest()
    topo_sha_init = topology_arrays_sha256(topo)
    rev0 = int(org.engine.synapses_revision)
    m_env_sha, trial_sched_sha = compute_expected_menv_and_trial_sha(org, T_life)

    rng_struct_np0 = repr(org.rng_struct.np.bit_generator.state)
    rng_struct_torch0 = org.rng_struct.torch.get_state().clone()
    rng_bg0_state = org.engine.rng_bg.torch.get_state().clone()
    rng_release0_state = org.engine.rng_release.torch.get_state().clone()

    key0 = src0_np * np.int64(n) + dst0_np
    ord0 = np.argsort(key0, kind="stable")
    ks0 = key0[ord0]
    sa0_sorted = sa0_np[ord0]
    sg0_sorted = sg0_np[ord0]
    region_idx = np.asarray(org.region_idx_np, dtype=np.int64)
    rp_init = np.bincount(region_idx[src0_np] * 6 + region_idx[dst0_np], minlength=36).reshape(6, 6).astype(np.int64).tolist()
    wl_init = float(np.sum(len0_t.numpy().astype(np.float64), dtype=np.float64))
    tb_start = _state_bytes_now(org)

    counters0 = dict(st.counters)
    e_cum0 = float(org.e_spikes_cum)
    i_cum0 = float(org.i_spikes_cum)
    created0 = int(org.synapses_created_total)
    pruned0 = int(org.synapses_pruned_total)

    m_env_per_tick_sha_ok = bool(len(m_env_sha) == 64 and len(trial_sched_sha) == 64)

    # Breakpoint stepping: includes all window ends, all rewire ticks r and r+1, and 10k rate anchors.
    bpoints: set[int] = {0, T_life}
    w_boundaries: list[int] = []
    w = window_ticks
    wb = w
    while wb < T_life:
        bpoints.add(int(wb))
        w_boundaries.append(int(wb))
        wb += w
    w_boundaries.append(T_life)
    w_boundaries = sorted(set(w_boundaries))
    for b in w_boundaries:
        bpoints.add(int(b))
    interval = int(st_cfg.interval_ticks)
    start_tick_s = int(st_cfg.start_tick)
    if cond == "weight_plus_structure":
        for r_tick in range(1, T_life):
            if r_tick >= start_tick_s and r_tick % interval == 0:
                bpoints.add(int(r_tick))
                if r_tick + 1 <= T_life:
                    bpoints.add(int(r_tick + 1))
    first10k_anchor = min(10000, T_life)
    last10k_anchor = max(0, T_life - 10000)
    bpoints.add(int(first10k_anchor))
    bpoints.add(int(last10k_anchor))
    bsorted = sorted(b for b in bpoints if 0 <= b <= T_life)
    if bsorted[0] != 0 or bsorted[-1] != T_life:
        raise RuntimeError("breakpoint set malformed")

    e_cum_at: dict[int, float] = {0: e_cum0}
    windows: list[dict[str, Any]] = []
    win_inv_all_ok = True

    prev_e_win = e_cum0
    prev_i_win = i_cum0
    prev_c_win = created0
    prev_p_win = pruned0
    w_start_tick = 0

    pure_step_wall = 0.0
    pure_step_cpu = 0.0
    t_life_wall0 = time.perf_counter()
    rss_init = _rss_mb()

    for b_lo, b_hi in zip(bsorted[:-1], bsorted[1:]):
        if b_hi <= b_lo:
            continue
        ta_w = time.perf_counter()
        ta_c = time.process_time()
        done = org.step_ticks(int(b_hi - b_lo), emit_weight_events=False)
        pure_step_cpu += time.process_time() - ta_c
        pure_step_wall += time.perf_counter() - ta_w
        if done != int(b_hi - b_lo):
            raise RuntimeError(f"step_ticks returned {done} != requested {int(b_hi - b_lo)} at {b_lo}->{b_hi} (diverged={org.diverged})")

        tick_now = int(org.tick)
        if tick_now in (first10k_anchor, last10k_anchor, T_life):
            e_cum_at[int(tick_now)] = float(org.e_spikes_cum)

        while len(windows) < len(w_boundaries) and tick_now == w_boundaries[len(windows)]:
            wi = len(windows)
            w_end = w_boundaries[wi]
            ws = w_start_tick
            n_t = max(1, int(w_end) - int(ws))
            secs = n_t * float(org.dt_ms) / 1000.0
            we_rate = (float(org.e_spikes_cum) - prev_e_win) / max(1, org.n_exc_cells) / max(1e-9, secs)
            wi_rate = (float(org.i_spikes_cum) - prev_i_win) / max(1, (n - org.n_exc_cells)) / max(1e-9, secs)
            snap = org.snapshot_online_window(reset=True)
            sa_now = st.edge_ch[0, :, sa_idx].detach()
            sa_mean = float(sa_now.mean().item())

            # Complete-trial online anticip discrimination within window (origin == 0 aligned).
            tr_a = max(0, int(ws - phase_origin) // period)
            tr_b = min(len(org.life_trial_o_anticip_rates), int(w_end - phase_origin) // period)
            rates_sl = org.life_trial_o_anticip_rates[tr_a:tr_b]
            ys_sl = org.life_trial_y_target[tr_a:tr_b]
            y1v = [float(x) for x, y in zip(rates_sl, ys_sl) if int(y) == 1]
            y0v = [float(x) for x, y in zip(rates_sl, ys_sl) if int(y) == 0]
            o_ant_on = (float(np.mean(y1v)) - float(np.mean(y0v))) if (y1v and y0v) else 0.0

            ec_arr = st.edge_ch[0, :, sa_idx].detach().cpu().numpy()
            topo_c = org.engine.topo
            wl_now = float(np.sum(topo_c.edge_len_um.detach().cpu().numpy().astype(np.float64), dtype=np.float64))
            wchecks = _window_graph_invariants(org, eff_caps, stc_dict)
            win_inv_all_ok = win_inv_all_ok and all(wchecks.values()) and (tick_now == w_end)

            windows.append(
                {
                    "window_index": int(wi),
                    "start_tick": int(ws),
                    "end_tick": int(w_end),
                    "ticks": int(n_t),
                    "partial_window": bool(int(n_t) != int(window_ticks)),
                    "n_trials_in_window_complete": int(tr_b - tr_a),
                    "n_target1_trials": len(y1v),
                    "n_target0_trials": len(y0v),
                    "window_e_rate_hz": float(we_rate),
                    "window_i_rate_hz": float(wi_rate),
                    "o_anticip_diff_hz_online_complete_trials": float(o_ant_on),
                    "o_ro_diff_hz_online_window": float(snap["o_ro_diff_hz_online_window"]),
                    "s_ampa_mean": float(sa_mean),
                    "s_ampa_min": float(np.min(ec_arr)),
                    "s_ampa_max": float(np.max(ec_arr)),
                    "E": int(org.E),
                    "total_wiring_length_um": float(wl_now),
                    "synapses_revision": int(org.engine.synapses_revision),
                    "n_born_in_window": int(org.synapses_created_total - prev_c_win),
                    "n_pruned_in_window": int(org.synapses_pruned_total - prev_p_win),
                    "rss_mb": float(_rss_mb()),
                    "invariants_ok": bool(all(wchecks.values())),
                }
            )
            prev_e_win = float(org.e_spikes_cum)
            prev_i_win = float(org.i_spikes_cum)
            prev_c_win = int(org.synapses_created_total)
            prev_p_win = int(org.synapses_pruned_total)
            w_start_tick = int(w_end)

    total_wall_life = time.perf_counter() - t_life_wall0
    if len(windows) != len(w_boundaries):
        raise RuntimeError(f"window count mismatch: closed {len(windows)} != scheduled {len(w_boundaries)}")

    e_total = float(org.e_spikes_cum) - e_cum0
    total_secs = max(1e-9, (int(org.engine.tick) - tick_start) * float(org.dt_ms) / 1000.0)
    mean_e_overall = e_total / max(1, org.n_exc_cells) / total_secs
    e_first10k = (float(e_cum_at.get(first10k_anchor, e_cum0)) - e_cum0) / max(1, org.n_exc_cells) / max(1e-9, first10k_anchor * org.dt_ms / 1000.0)
    e_last10k = (float(org.e_spikes_cum) - float(e_cum_at.get(last10k_anchor, e_cum0))) / max(1, org.n_exc_cells) / max(1e-9, (T_life - last10k_anchor) * org.dt_ms / 1000.0)
    ratio_10k = float(e_last10k / max(1e-9, e_first10k))

    window_e_rates = [float(x["window_e_rate_hz"]) for x in windows]
    window_sa_means = [float(x["s_ampa_mean"]) for x in windows]

    wtail = list(getattr(org, "_structural_wall_ms_tail", []))
    wms_list = [float(v[1]) for v in wtail if int(v[0]) < T_life]
    wms_total = float(sum(wms_list))

    E_time_avg = float(sum(float(w_["E"]) * float(w_["ticks"]) for w_ in windows) / max(1, sum(int(w_["ticks"]) for w_ in windows)))
    edge_rows_mat_delta = int(st.counters.get("edge_rows_materialized", 0)) - int(counters0.get("edge_rows_materialized", 0))
    bulk_mat_delta = int(st.counters.get("explicit_bulk_materializations", 0)) - int(counters0.get("explicit_bulk_materializations", 0))
    dense_delta = int(st.counters.get("dense_all_edge_passes", 0)) - int(counters0.get("dense_all_edge_passes", 0))
    lazy_mat_frac = float(edge_rows_mat_delta) / max(1.0, E_time_avg * float(T_life))
    bulk_equiv_mat_frac = float(bulk_mat_delta) / max(1.0, float(T_life))

    # 6 equal-count bins of life per-trial anticip rates split by target.
    n_tr_life = len(org.life_trial_o_anticip_rates)
    bin_t1: list[float] = []
    bin_t0: list[float] = []
    for bi in range(6):
        i0 = int(round(bi * n_tr_life / 6.0))
        i1 = int(round((bi + 1) * n_tr_life / 6.0))
        r_seg = org.life_trial_o_anticip_rates[i0:i1]
        y_seg = org.life_trial_y_target[i0:i1]
        t1v = [float(x) for x, y in zip(r_seg, y_seg) if int(y) == 1]
        t0v = [float(x) for x, y in zip(r_seg, y_seg) if int(y) == 0]
        bin_t1.append(float(np.mean(t1v)) if t1v else 0.0)
        bin_t0.append(float(np.mean(t0v)) if t0v else 0.0)

    # End-of-life weights & graph statistics.
    src1_np = org.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst1_np = org.engine.topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    sa1_np = st.edge_ch[0, :, sa_idx].detach().cpu().numpy().astype(np.float64)
    sg1_np = st.edge_ch[0, :, sg_idx].detach().cpu().numpy().astype(np.float64)
    key1 = src1_np * np.int64(n) + dst1_np
    ord1 = np.argsort(key1, kind="stable")
    ks1 = key1[ord1]
    sa1_sorted = sa1_np[ord1]
    sg1_sorted = sg1_np[ord1]
    src1_sorted = src1_np[ord1]

    common_keys, idx0_c, idx1_c = np.intersect1d(ks0, ks1, return_indices=True, assume_unique=True)
    n_common = int(common_keys.size)
    if n_common:
        dsa_c = sa1_sorted[idx1_c] - sa0_sorted[idx0_c]
        dsg_c = sg1_sorted[idx1_c] - sg0_sorted[idx0_c]
        s_ampa_mean_abs_ds_common = float(np.mean(np.abs(dsa_c)))
        s_ampa_mean_ds_common = float(np.mean(dsa_c))
        s_gaba_mean_abs_ds_common = float(np.mean(np.abs(dsg_c)))
    else:
        s_ampa_mean_abs_ds_common = 0.0
        s_ampa_mean_ds_common = 0.0
        s_gaba_mean_abs_ds_common = 0.0

    in_init_mask = is_present_in_sorted_keys(ks1, ks0)
    new_mask = ~in_init_mask
    new_idx = np.where(new_mask)[0]
    new_src_exc = is_exc_cell[src1_sorted[new_idx]] if new_idx.size else np.zeros(0, dtype=bool)
    sa_new = sa1_sorted[new_idx] if new_idx.size else np.zeros(0)
    sg_new = sg1_sorted[new_idx] if new_idx.size else np.zeros(0)
    seff_new = np.where(new_src_exc, sa_new, sg_new) if new_idx.size else np.zeros(0)
    new_exc_mask = new_src_exc
    new_inh_mask = ~new_src_exc
    n_new = int(new_idx.size)
    n_new_exc = int(np.sum(new_exc_mask))
    n_new_inh = int(np.sum(new_inh_mask))

    in_deg1 = np.bincount(dst1_np, minlength=n).astype(np.float64)
    out_deg1 = np.bincount(src1_np, minlength=n).astype(np.float64)
    len1_np = org.engine.topo.edge_len_um.detach().cpu().numpy().astype(np.float64)
    wl_end = float(np.sum(len1_np, dtype=np.float64))
    rp_end = np.bincount(region_idx[src1_np] * 6 + region_idx[dst1_np], minlength=36).reshape(6, 6).astype(np.int64).tolist()

    sa1_t = st.edge_ch[0, :, sa_idx].detach().cpu()
    sn1_t = st.edge_ch[0, :, sn_idx].detach().cpu()
    sg1_t = st.edge_ch[0, :, sg_idx].detach().cpu()
    sa_unch = bool(torch.equal(s_ampa0, sa1_t))
    sn_unch = bool(torch.equal(s_nmda0, sn1_t))
    sg_unch = bool(torch.equal(s_gaba0, sg1_t))
    edges_fixed_now = bool(
        sa1_t.shape == s_ampa0.shape
        and topo.edge_src.numel() == src0_t.numel()
        and torch.equal(topo.edge_src.detach().cpu(), src0_t)
        and torch.equal(topo.edge_dst.detach().cpu(), dst0_t)
    )
    s_ampa_n_changed_same_idx: int | None = int(torch.count_nonzero(s_ampa0 != sa1_t).item()) if edges_fixed_now else None
    s_ampa_n_changed_common = int(np.count_nonzero((sa1_sorted[idx1_c] - sa0_sorted[idx0_c]) != 0.0)) if n_common else 0
    s_ampa_n_changed_val = int(s_ampa_n_changed_same_idx) if s_ampa_n_changed_same_idx is not None else s_ampa_n_changed_common
    src_unch = bool(torch.equal(src0_t, org.engine.topo.edge_src.detach().cpu()))
    dst_unch = bool(torch.equal(dst0_t, org.engine.topo.edge_dst.detach().cpu()))
    dly_unch = bool(torch.equal(dly0_t, org.engine.topo.edge_delay.detach().cpu()))
    len_unch = bool(torch.equal(len0_t, org.engine.topo.edge_len_um.detach().cpu()))
    topo_sha_end = topology_arrays_sha256(org.engine.topo)
    topo_unchanged = bool(topo_sha_end == topo_sha_init and src_unch and dst_unch and dly_unch)

    hist_full = list(org.curriculum_extra_state.get("structural_event_history", []))
    totals_s = dict(org.curriculum_extra_state.get("a3d_structural_totals", {}))
    born_c_tot = {c: int(org.cumulative_born_by_cause.get(c, 0)) for c in BIRTH_CAUSES}
    prun_c_tot = {c: int(org.cumulative_pruned_by_cause.get(c, 0)) for c in PRUNE_CAUSES}
    n_created_tot = int(org.synapses_created_total - created0)
    n_pruned_tot = int(org.synapses_pruned_total - pruned0)
    cause_sums_ok = bool(
        sum(born_c_tot.values()) == n_created_tot
        and sum(prun_c_tot.values()) == n_pruned_tot
        and int(totals_s.get("n_structural_ticks_invoked", 0)) == len(hist_full)
    )

    life_out = {
        "tick_start": int(tick_start),
        "lifetime_step_start": int(tick_start),
        "lifetime_step_end": int(org.engine.tick),
        "ticks_stepped_total": int(org.engine.tick - tick_start),
        "expected_T_ticks": int(T_life),
        "lifetime_monotonic": bool(int(org.engine.tick) - int(tick_start) == int(T_life) and org.engine.tick >= 0),
        "n_episodic_resets": int(org.n_episodic_resets),
        "diverged": bool(org.diverged),
        "nonfinite_ok": bool(org.check_nonfinite() and all(w_["invariants_ok"] for w_ in windows)),
        "mean_e_rate_overall": float(mean_e_overall),
        "first_10k_e_rate_hz": float(e_first10k),
        "last_10k_e_rate_hz": float(e_last10k),
        "last_to_first_10k_e_rate_ratio": float(ratio_10k),
        "window_e_rates_hz": window_e_rates,
        "window_s_ampa_means": window_sa_means,
        "window_e_rate_min_hz": float(min(window_e_rates)) if window_e_rates else 0.0,
        "window_e_rate_max_hz": float(max(window_e_rates)) if window_e_rates else 0.0,
        "s_min_bound": float(org.mc_cfg.plasticity.s_min),
        "s_max_ampa": float(org.mc_cfg.plasticity.s_max_ampa),
        "topology_unchanged": bool(topo_unchanged),
        "topology_changed_during_life": bool(n_created_tot > 0 and n_pruned_tot > 0 and int(org.engine.synapses_revision - rev0) > 0),
        "spatial_index_rebuild_count": int(org.spatial.rebuild_count),
        "dense_all_edge_passes_delta": int(dense_delta),
        "all_window_invariants_ok": bool(win_inv_all_ok and len(windows) == len(w_boundaries)),
        "windows": windows,
        "online_curve_binned_anticip_target1_hz": bin_t1,
        "online_curve_binned_anticip_target0_hz": bin_t0,
        "life_trial_rates_sha256": hashlib.sha256(np.asarray(org.life_trial_o_anticip_rates, dtype=np.float64).tobytes()).hexdigest(),
        "n_life_trials_recorded": int(n_tr_life),
        "explicit_bulk_materializations_delta": int(bulk_mat_delta),
        "edge_rows_materialized_delta": int(edge_rows_mat_delta),
        "edge_materialization_fraction_of_edge_ticks": float(lazy_mat_frac),
        "bulk_materialization_equiv_fraction_of_edge_ticks": float(bulk_equiv_mat_frac),
        "combined_materialization_incl_bulk_frac": float(lazy_mat_frac + bulk_equiv_mat_frac),
        "pure_step_wall_s": float(pure_step_wall),
        "pure_step_cpu_s": float(pure_step_cpu),
        "pure_ticks_per_wall_s": float(T_life / max(1e-9, pure_step_wall)),
        "pure_ticks_per_cpu_s": float(T_life / max(1e-9, pure_step_cpu)),
        "wall_total_s_life_loop": float(total_wall_life),
        "rss_mb_max_observed": float(max([rss_init] + [float(w_["rss_mb"]) for w_ in windows])),
        "rss_mb_end": float(windows[-1]["rss_mb"] if windows else rss_init),
        "structural_wall_ms_total": float(wms_total),
        "structural_wall_ms_mean": float(wms_total / len(wms_list)) if wms_list else 0.0,
        "structural_wall_ms_max": float(max(wms_list)) if wms_list else 0.0,
        "n_structural_wall_events_observed": int(len(wms_list)),
    }

    weights_out = {
        "s_ampa_init_mean": float(np.mean(sa0_np)),
        "s_ampa_end_mean": float(np.mean(sa1_np)),
        "s_gaba_end_mean": float(np.mean(sg1_np)),
        "s_ampa_unchanged_bitwise": sa_unch,
        "s_nmda_unchanged_bitwise": sn_unch,
        "s_gaba_unchanged_bitwise": sg_unch,
        "s_ampa_changed_bitwise": bool(not sa_unch),
        "s_ampa_n_changed": int(s_ampa_n_changed_val),
        "s_ampa_n_changed_same_index_fixed_topology": s_ampa_n_changed_same_idx,
        "s_ampa_n_changed_common_surviving_pairs": int(s_ampa_n_changed_common),
        "edge_src_unchanged_bitwise": src_unch,
        "edge_dst_unchanged_bitwise": dst_unch,
        "edge_delay_unchanged_bitwise": dly_unch,
        "edge_len_unchanged_bitwise": len_unch,
        "n_common_surviving": n_common,
        "s_ampa_mean_abs_ds_common": float(s_ampa_mean_abs_ds_common),
        "s_ampa_mean_ds_common": float(s_ampa_mean_ds_common),
        "s_gaba_mean_abs_ds_common": float(s_gaba_mean_abs_ds_common),
        "n_newborn_at_end": n_new,
        "mean_s_ampa_newborn_at_end": float(np.mean(sa_new)) if n_new else 0.0,
        "mean_s_eff_newborn_exc_at_end": float(np.mean(seff_new[new_exc_mask])) if n_new_exc else 0.0,
        "mean_s_eff_newborn_inh_at_end": float(np.mean(seff_new[new_inh_mask])) if n_new_inh else 0.0,
        "n_newborn_exc_at_end": n_new_exc,
        "n_newborn_inh_at_end": n_new_inh,
        "n_initial_removed_by_end": int(E_init - n_common),
        "total_wiring_length_um_init": float(wl_init),
        "total_wiring_length_um_end": float(wl_end),
        "mean_wiring_length_um_end": float(wl_end / max(1, int(org.E))),
        "in_degree_mean_end": float(np.mean(in_deg1)),
        "in_degree_std_end": float(np.std(in_deg1)),
        "in_degree_max_end": int(np.max(in_deg1)),
        "in_degree_min_end": int(np.min(in_deg1)),
        "out_degree_mean_end": float(np.mean(out_deg1)),
        "out_degree_std_end": float(np.std(out_deg1)),
        "out_degree_max_end": int(np.max(out_deg1)),
        "out_degree_min_end": int(np.min(out_deg1)),
        "region_pair_edge_counts_init_6x6": rp_init,
        "region_pair_edge_counts_end_6x6": rp_end,
    }

    rng_struct_unchanged = bool(
        repr(org.rng_struct.np.bit_generator.state) == rng_struct_np0
        and torch.equal(org.rng_struct.torch.get_state(), rng_struct_torch0)
    )
    env_out = {
        "rule_class": type(org.rule).__name__,
        "rule_parameters_count": int(len(list(org.rule.parameters()))),
        "K_latent": int(org.mc_cfg.input_diet.K_latent),
        "mechanisms_all_false": bool(all(v is False for v in vars(org.mc_cfg.mechanisms).values())),
        "bptt_horizon_ms": 0.0,
        "spatial_index_rebuild_count": int(org.spatial.rebuild_count),
        "geometry_version": int(org.spatial.geometry_version),
        "dense_all_edge_passes_delta": int(dense_delta),
        "m_env_per_tick_sha256": m_env_sha,
        "trial_schedule_sha256": trial_sched_sha,
        "m_env_schedule_sha_wellformed": m_env_per_tick_sha_ok,
        "rng_bg_state_sha_start": _sha_tensor_i64_or_f32(rng_bg0_state),
        "rng_bg_state_sha_end": _sha_tensor_i64_or_f32(org.engine.rng_bg.torch.get_state()),
        "rng_release_unchanged": bool(torch.equal(rng_release0_state, org.engine.rng_release.torch.get_state())),
        "topology_sha256_initial": topo_sha_init,
        "topology_sha256_end": topo_sha_end,
        "topology_unchanged": topo_unchanged,
        "synapses_revision_initial": int(rev0),
        "synapses_revision_end": int(org.engine.synapses_revision),
        "synapses_revision_delta": int(org.engine.synapses_revision - rev0),
        "initial_physics_sha256": init_phys_sha,
        "init_s_ampa_sha256": init_sa_sha,
        **init_s_eff_stats,
        "tensor_state_bytes_start": int(tb_start),
        "tensor_state_bytes_end": int(_state_bytes_now(org)),
        "ring_L": int(org.engine.topo.L),
    }

    structure_out = {
        "E_init": int(E_init),
        "E_end": int(org.E),
        "synapses_created_total": int(n_created_tot),
        "synapses_pruned_total": int(n_pruned_tot),
        "born_by_cause_total": born_c_tot,
        "pruned_by_cause_total": prun_c_tot,
        "cause_sums_match_totals": cause_sums_ok,
        "n_structural_ticks_invoked": int(totals_s.get("n_structural_ticks_invoked", 0)),
        "expected_n_structural_ticks_invoked": int(len([t for t in range(1, T_life) if t >= start_tick_s and t % interval == 0])),
        "len_structural_event_history": int(len(hist_full)),
        "history_entries_dropped_total": int(totals_s.get("history_entries_dropped_total", 0)),
        "max_candidates_per_event_observed": int(totals_s.get("max_candidates_per_event_observed", 0)),
        "max_born_per_event_observed": int(totals_s.get("max_born_per_event_observed", 0)),
        "max_natural_pruned_per_event_observed": int(totals_s.get("max_natural_pruned_per_event_observed", 0)),
        "all_post_event_invariants_ok_cum": bool(totals_s.get("all_post_event_invariants_ok", True)),
        "structural_history": hist_full,
    }

    rng_out = {
        "rng_struct_unchanged": rng_struct_unchanged,
        "rng_bg_advanced_expected": bool(not torch.equal(rng_bg0_state, org.engine.rng_bg.torch.get_state())),
    }

    # Canonical physics snapshot before and after external probe.
    sd_pre_probe = org.state_dict()
    st_pre_sd = sd_pre_probe["engine_sd"]["state"]
    canon_pre_sha = hashlib.sha256(
        st_pre_sd["cell_ch"].numpy().tobytes() + st_pre_sd["edge_ch"].numpy().tobytes()
    ).hexdigest()
    eng_probe = build_engine_from_org_sd(sd_pre_probe, device="cpu")
    eng_probe.plasticity_enabled = False
    eng_probe.rule.set_frozen(True)
    acq_c_plus = int(org.task.rewarded_cue_in_block(0))
    tp0 = time.perf_counter()
    pr_full = probe_a3d_frozen_clone(
        eng_probe,
        n_trials=int(job.get("probe_n_trials", 40)),
        stream_seed=777,
        n_fit_trials=int(job.get("probe_n_fit_trials", 24)),
        fit_stream_seed=778,
        probe_c_plus_override=int(acq_c_plus),
        probe_cue_set_override=0,
        phase_origin_tick=int(eng_probe.tick),
        ind_stream_seed=ind_probe_stream_seed(int(org.organism_seed)),
    )
    probe_wall = time.perf_counter() - tp0
    del eng_probe

    sd_post_probe = org.state_dict()
    st_post_sd = sd_post_probe["engine_sd"]["state"]
    canon_post_sha = hashlib.sha256(
        st_post_sd["cell_ch"].numpy().tobytes() + st_post_sd["edge_ch"].numpy().tobytes()
    ).hexdigest()
    canon_sha_unch_by_probe = bool(canon_pre_sha == canon_post_sha and int(st_post_sd["tick"]) == int(org.engine.tick))

    pr_compact = _compact_probe(pr_full)
    pr_compact["probe_wall_s"] = float(probe_wall)
    pr_compact["canonical_organism_physics_sha_unchanged_by_probe"] = bool(canon_sha_unch_by_probe)

    # Refresh final logger stats after final state_dict flushes.
    lg_stats = _logger_final_stats(org)

    # Resume audit on weight_plus_structure from the same init snapshot on a separate branch.
    if cond == "weight_plus_structure":
        res_dir = Path(str(job.get("resume_work_dir") or (log_dir.parent / f"resume_{role}_{cond}_s{seed}")))
        resume_audit = run_rewire_resume_audit(
            sd_init,
            interval_ticks=interval,
            start_tick=start_tick_s,
            work_dir=res_dir,
            caps=caps,
        )
    else:
        resume_audit = {"applicable": False, "skipped_ok": True, "all_bitwise_and_extra_equal": True}

    cv = str(code_version())
    wall_total_s = float(time.perf_counter() - t0_all)
    cpu_total_s = float(time.process_time() - cpu0_all)

    row = {
        "kind": STEP3_WORKER_KIND,
        "role": role,
        "smoke_mode": bool(smoke),
        "condition": cond,
        "seed": seed,
        "organism_seed": int(org.organism_seed),
        "code_version": cv,
        "config_sha256": a3d_cfg.config_sha256(),
        "structural_cfg": stc_dict,
        "structural_caps": eff_caps,
        "window_ticks": int(window_ticks),
        "expected_T_ticks": int(T_life),
        "region_names": list(org.region_names),
        "a3d_config_dict": a3d_cfg.to_dict(),
        "life": life_out,
        "env": env_out,
        "weights": weights_out,
        "rng": rng_out,
        "structure": structure_out,
        "resume_audit": resume_audit,
        "logging": lg_stats,
        "probe": pr_compact,
        "worker_wall_s": wall_total_s,
        "worker_cpu_s": cpu_total_s,
        "r1_structural_birth_admission_used_as_evidence": False,
        "bptt_note": "Arm A has zero parameters and zero BPTT horizon (bptt_horizon_ms=0.0); bptt_note is descriptive metadata only",
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "bptt_horizon_ms": 0.0,
        "canonical_physics_unchanged_by_probe": bool(canon_sha_unch_by_probe and pr_compact.get("canonical_unchanged_all", False)),
    }
    bad = _contains_forbidden(row)
    if bad is not None:
        raise ValueError(f"worker result contains forbidden phrase {bad!r}")
    org.close_logs()
    return row


def worker_step3_dispatch(job: dict[str, Any]) -> dict[str, Any]:
    try:
        return worker_step3_run(job)
    except Exception as exc:
        return {
            "kind": STEP3_WORKER_KIND,
            "role": str(job.get("role", "main")),
            "smoke_mode": bool(job.get("smoke_mode", False)),
            "condition": str(job.get("condition", "")),
            "seed": int(job.get("seed", -1)),
            "code_version": str(code_version()),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
            "bptt_horizon_ms": 0.0,
        }
