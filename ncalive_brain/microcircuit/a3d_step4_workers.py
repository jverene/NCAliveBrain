"""Module-level Pool worker functions for A3D Step 4 lifelong curriculum and sequence calib.

Spawn-picklable by qualified module name. Workers call `boost_self()` and `torch.set_num_threads(1)`.
Import NO E training/meta modules and NO FastAPI/server modules. Probes run on fresh bare
engines/clones built from snapshots with plasticity off; canonical organism immutability
(physics SHA and topology SHA) and bare probe engine immutability verified every probe round.
"""

from __future__ import annotations

import gc
import hashlib
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig
from ncalive_brain.microcircuit.a3d_curriculum import (
    STEP4_ARM_LABELS,
    compute_curriculum_schedule_shas,
    curriculum_spec_sha256,
    expected_episodic_resets,
    set_step4_arm,
    ensure_step4_controller,
)
from ncalive_brain.microcircuit.a3d_hashes import topology_arrays_sha256
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import (
    build_engine_from_org_sd,
    probe_a3d_frozen_clone,
    probe_a3d_l0_ridge,
    run_stream_on_frozen_clone,
)
from ncalive_brain.microcircuit.a3d_seeds import ind_probe_stream_seed, life_stream_seed
from ncalive_brain.microcircuit.a3d_step2_workers import _init_phys_state_sha, _setup_worker
from ncalive_brain.microcircuit.a3d_step3_workers import _rss_mb, _sha_tensor_i64_or_f32, _window_graph_invariants
from ncalive_brain.microcircuit.a3d_step4_analysis import (
    altA_probe_stage_indices,
    assoc3rd_probe_stage_indices,
    compute_stage_metrics_for_one_stage,
    compute_step4_derived_metrics,
    revA_probe_stage_indices,
)
from ncalive_brain.microcircuit.a3d_structural import (
    BIRTH_CAUSES,
    DEFAULT_STRUCTURAL_CAPS,
    PRUNE_CAUSES,
    A3DStructuralOperator,
)
from ncalive_brain.microcircuit.provenance import _contains_forbidden

STEP4_WORKER_KIND = "a3d_step4_curriculum_worker"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _state_bytes_now(org: A3DOrganism) -> int:
    st = org.engine.state
    return int(sum(t.numel() * t.element_size() for t in (st.cell_ch, st.edge_ch, st.edge_last_t, st.spike_ring)))


def _cmp_u_r_resume(u: A3DOrganism, r: A3DOrganism) -> dict[str, Any]:
    rep = u.bitwise_state_report(r)
    mism = [k for k, v in rep.items() if k != "all_equal" and not v]
    extra_eq = bool(u.curriculum_extra_state == r.curriculum_extra_state)
    cause_eq = bool(u.cumulative_born_by_cause == r.cumulative_born_by_cause and u.cumulative_pruned_by_cause == r.cumulative_pruned_by_cause)
    task_eq = bool(u.task.state_dict() == r.task.state_dict())
    resets_eq = bool(int(u.n_episodic_resets) == int(r.n_episodic_resets))
    passed = bool(rep["all_equal"] and extra_eq and cause_eq and task_eq and resets_eq and int(u.lifetime_step) == int(r.lifetime_step))
    return {
        "bitwise_state_report_all_equal": bool(rep["all_equal"]),
        "mismatch_fields": mism,
        "curriculum_extra_state_equal": extra_eq,
        "cause_dicts_equal": cause_eq,
        "task_state_dict_equal": task_eq,
        "n_episodic_resets_equal": resets_eq,
        "end_lifetime_step": int(u.lifetime_step),
        "passed": passed,
    }


def run_curriculum_resume_audit(
    sd_init: dict[str, Any],
    spec_params: dict[str, Any],
    arm_label: str,
    caps: dict[str, Any] | None,
    work_dir: str | Path,
) -> dict[str, Any]:
    """Two-case bitwise resume audit with curriculum controller and (if applicable) resets."""
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    u = A3DOrganism.from_state_dict(sd_init, enable_logging=False)
    period = int(u.task.period_ticks)
    stage_ticks = int(spec_params["stage_trials"]) * period
    ep_ticks = int(spec_params["episode_reset_ticks"])

    def _prep(o: A3DOrganism) -> None:
        o.rule.recording_enabled = False
        o._record_major_flag = False
        if caps is not None:
            o.attach_structural_operator(A3DStructuralOperator(o.a3d_cfg.structural, caps=caps))

    _prep(u)
    set_step4_arm(u, spec_params, arm_label)
    _prep(u)  # keep recording flags False after set_step4_arm (which doesn't touch them; explicit)

    ck1_t = int(stage_ticks) - min(200, max(20, int(stage_ticks) // 12))
    while ck1_t <= 0 or ck1_t % int(ep_ticks) == 0:
        ck1_t -= 1

    cases: dict[str, Any] = {}
    try:
        # Case 1: mid-stage before first stage boundary
        u.step_ticks(ck1_t - int(u.tick))
        s_at_ck1 = int(u.curriculum_stage_index)
        resets_before_1 = int(u.n_episodic_resets)
        p1 = wdir / f"cur_ck1_{int(u.organism_seed)}_{ck1_t}.pt"
        u.save_checkpoint(str(p1))
        r1 = A3DOrganism.from_checkpoint(str(p1), enable_logging=False)
        p1.unlink(missing_ok=True)
        _prep(r1)
        ensure_step4_controller(r1)
        r1_init_ok = bool(
            int(r1.tick) == ck1_t
            and int(r1.curriculum_stage_index) == s_at_ck1
            and r1.structural_enabled == u.structural_enabled
            and r1.plasticity_enabled == u.plasticity_enabled
            and r1.curriculum_controller is not None
            and r1.curriculum_controller.arm_kind == arm_label
        )
        end1 = int(stage_ticks) + int(ep_ticks) + 10
        u.step_ticks(end1 - int(u.tick))
        r1.step_ticks(end1 - int(r1.tick))
        cmp1 = _cmp_u_r_resume(u, r1)
        exp_res_delta1 = int(expected_episodic_resets(end1, ep_ticks) - expected_episodic_resets(ck1_t, ep_ticks))
        exp_act_res_delta1 = int(exp_res_delta1 if arm_label == "episodic_reset" else 0)
        act_res_delta1 = int(u.n_episodic_resets - resets_before_1)
        bnds_crossed_1 = [int(s * stage_ticks) for s in range(1, int(spec_params["n_stages"])) if ck1_t < int(s * stage_ticks) < end1]
        cases["case1"] = {
            "ckpt_tick": int(ck1_t),
            "end_tick": int(end1),
            "stage_index_at_ckpt": int(s_at_ck1),
            "stage_boundaries_crossed_after_resume": bnds_crossed_1,
            "n_stage_transitions_crossed_after_resume": len(bnds_crossed_1),
            "expected_reset_boundaries_crossed_formula": exp_res_delta1,
            "expected_actual_resets_delta": exp_act_res_delta1,
            "actual_reset_delta_u": act_res_delta1,
            "r_init_after_load_ok": r1_init_ok,
            **cmp1,
            "passed": bool(
                cmp1["passed"] and r1_init_ok and ck1_t % stage_ticks != 0
                and end1 > int(stage_ticks) and s_at_ck1 == 0 and len(bnds_crossed_1) >= 1
                and act_res_delta1 == exp_act_res_delta1
                and (arm_label != "episodic_reset" or exp_res_delta1 >= 1)
            ),
        }
        r1.close_logs()
        del r1

        # Case 2: exact stage boundary before before_tick for that tick
        bnd_t = ((int(u.tick) // int(stage_ticks)) + 1) * int(stage_ticks)
        bnd_t_prev_tick = int(u.tick)
        u.step_ticks(bnd_t - int(u.tick))
        s_idx_at_bnd = int(u.curriculum_stage_index)
        applied_at_bnd = int(u.curriculum_extra_state.get("step4_applied_stage_index", -1))
        resets_before_2 = int(u.n_episodic_resets)
        p2 = wdir / f"cur_ck2_{int(u.organism_seed)}_{bnd_t}.pt"
        u.save_checkpoint(str(p2))
        r2 = A3DOrganism.from_checkpoint(str(p2), enable_logging=False)
        p2.unlink(missing_ok=True)
        _prep(r2)
        ensure_step4_controller(r2)
        exp_stage_before_bnd = int(bnd_t // int(stage_ticks)) - 1
        r2_init_ok = bool(
            int(r2.tick) == bnd_t
            and s_idx_at_bnd == exp_stage_before_bnd
            and applied_at_bnd == exp_stage_before_bnd
            and int(r2.curriculum_stage_index) == s_idx_at_bnd
            and int(r2.curriculum_extra_state.get("step4_applied_stage_index", -2)) == exp_stage_before_bnd
        )
        end2 = int(bnd_t) + int(ep_ticks) + 10
        u.step_ticks(end2 - int(u.tick))
        r2.step_ticks(end2 - int(r2.tick))
        cmp2 = _cmp_u_r_resume(u, r2)
        exp_res_delta2 = int(expected_episodic_resets(end2, ep_ticks) - expected_episodic_resets(bnd_t, ep_ticks))
        exp_act_res_delta2 = int(exp_res_delta2 if arm_label == "episodic_reset" else 0)
        act_res_delta2 = int(u.n_episodic_resets - resets_before_2)
        bnds_crossed_2 = [int(s * stage_ticks) for s in range(1, int(spec_params["n_stages"])) if bnd_t_prev_tick < int(s * stage_ticks) < end2]
        cases["case2"] = {
            "stage_boundaries_crossed_after_resume": bnds_crossed_2,
            "ckpt_tick": int(bnd_t),
            "end_tick": int(end2),
            "stage_index_at_ckpt_before_boundary_applied": int(s_idx_at_bnd),
            "expected_reset_boundaries_crossed_formula": exp_res_delta2,
            "expected_actual_resets_delta": exp_act_res_delta2,
            "actual_reset_delta_u": act_res_delta2,
            "r_init_after_load_ok": r2_init_ok,
            **cmp2,
            "passed": bool(
                cmp2["passed"] and r2_init_ok and bnd_t % int(stage_ticks) == 0
                and int(u.curriculum_stage_index) >= exp_stage_before_bnd + 1 and len(bnds_crossed_2) >= 1
                and act_res_delta2 == exp_act_res_delta2
                and (arm_label != "episodic_reset" or exp_res_delta2 >= 1)
            ),
        }
        r2.close_logs()
        del r2
    finally:
        u.close_logs()
        for leftover in wdir.glob("cur_ck*.pt"):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass

    all_ok = bool(cases and cases.get("case1", {}).get("passed") and cases.get("case2", {}).get("passed"))
    return {
        "applicable": True,
        "case1": cases.get("case1", {}),
        "case2": cases.get("case2", {}),
        "all_bitwise_and_extra_equal": all_ok,
    }


def _logger_final_stats_s4(org: A3DOrganism) -> dict[str, Any]:
    org.flush_major_weight_events(emit_event=False)
    lg = org.logger
    if lg is None:
        raise RuntimeError("Step 4 worker requires enabled logger for full-history retention checks")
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
    max_b = int(summ["max_bytes_per_file"])
    max_f = int(summ["max_files"])
    return {
        "logger_enabled": bool(lg.enabled),
        "logger_records_written_total": rec_written,
        "logger_segments_dropped_total": int(summ["segments_dropped_total"]),
        "logger_records_dropped_oldest_total": int(summ["records_dropped_oldest_total"]),
        "logger_newline_count": int(nl_count),
        "logger_n_retained_files": int(summ["n_retained_files"]),
        "logger_max_files": max_f,
        "logger_max_bytes_per_file": max_b,
        "logger_total_retained_bytes": int(summ["total_retained_bytes"]),
        "logger_accounting_identity_ok": identity_ok,
        "logger_newline_accounting_exact": newline_ok,
        "logger_retained_file_cap_ok": bool(int(summ["n_retained_files"]) <= max_f),
        "logger_byte_cap_bound_ok": bool(int(summ["total_retained_bytes"]) <= 2 * max_f * max_b),
        "logger_summary": summ,
    }


def _compact_stream_probe(raw: dict[str, Any], s_idx: int, t_end: int, mapping: str, mapping_variant: str | None,
                          p_mode: str | None, p_cs: int | None, p_cp: int | None, n_tr: int) -> dict[str, Any]:
    return {
        "stage_index": int(s_idx),
        "stage_end_tick": int(t_end),
        "mapping": str(mapping),
        "mapping_variant": mapping_variant,
        "o_anticip_diff_hz": float(raw["o_anticip_diff_hz"]),
        "o_ro_diff_hz": float(raw["o_ro_diff_hz"]),
        "o_postcue_diff_hz": float(raw["o_postcue_diff_hz"]),
        "o_anticip_rate_target1_hz": float(raw["o_anticip_rate_target1_hz"]),
        "o_anticip_rate_target0_hz": float(raw["o_anticip_rate_target0_hz"]),
        "o_ro_rate_target1_hz": float(raw["o_ro_rate_target1_hz"]),
        "o_ro_rate_target0_hz": float(raw["o_ro_rate_target0_hz"]),
        "mean_e_rate_hz": float(raw["mean_e_rate_hz"]),
        "mean_o_ro_rate_hz": float(raw["mean_o_ro_rate_hz"]),
        "mean_o_anticip_rate_hz": float(raw["mean_o_anticip_rate_hz"]),
        "nonfinite_ok": bool(raw["nonfinite_ok"]),
        "weights_frozen_bitwise": bool(raw["weights_frozen_bitwise_on_stream"]),
        "canonical_unchanged_all": True,  # patched with verified round-level checks before row return
        "n_test_trials": int(n_tr),
        "stream_seed": 777,
        "probe_mode_override": p_mode,
        "probe_cue_set_override": p_cs,
        "probe_c_plus_override": p_cp,
    }


def _compact_ridge_probe(pr: dict[str, Any], s_idx: int, t_end: int, mapping: str, mapping_variant: str | None,
                         p_mode: str | None, p_cs: int | None, p_cp: int | None) -> dict[str, Any]:
    return {
        "stage_index": int(s_idx),
        "stage_end_tick": int(t_end),
        "mapping": str(mapping),
        "mapping_variant": mapping_variant,
        "o_anticip_diff_hz": float(pr["o_anticip_diff_hz"]),
        "o_ro_diff_hz": float(pr["o_ro_diff_hz"]),
        "o_postcue_diff_hz": float(pr["o_postcue_diff_hz"]),
        "ridge_acc": float(pr["ridge_ro_bins_o"]["accuracy"]),
        "ridge_ci95_low": float(pr["ridge_ro_bins_o"]["ci95_low"]),
        "mean_e_rate_hz": float(pr["mean_e_rate_hz"]),
        "mean_o_ro_rate_hz": float(pr["mean_o_ro_rate_hz"]),
        "s_ampa_mean": float(pr["s_ampa_mean"]),
        "nonfinite_ok": bool(pr["nonfinite_ok"]),
        "weights_frozen_bitwise": bool(pr["weights_frozen_bitwise"]),
        "canonical_unchanged_all": bool(pr["canonical_unchanged_all"]),
        "ind_o_anticip_diff_hz": (float(pr["ind_o_anticip_diff_hz"]) if pr.get("ind_o_anticip_diff_hz") is not None else None),
        "ind_o_ro_diff_hz": (float(pr["ind_o_ro_diff_hz"]) if pr.get("ind_o_ro_diff_hz") is not None else None),
        "ind_ridge_accuracy": (float(pr["ind_ridge_accuracy"]) if pr.get("ind_ridge_accuracy") is not None else None),
        "probe_mode_override": pr.get("probe_mode_override", p_mode),
        "probe_cue_set_override": pr.get("probe_cue_set_override", p_cs),
        "probe_c_plus_override": pr.get("probe_c_plus_override", p_cp),
        "n_test_trials": int(pr["n_test_trials"]),
        "n_fit_trials": int(pr["n_fit_trials"]),
    }


def worker_step4_curriculum_run(job: dict[str, Any]) -> dict[str, Any]:
    _setup_worker(int(job.get("num_threads", 1)))
    t0_all = time.perf_counter()
    cpu0_all = time.process_time()

    arm_label = str(job["arm_label"])
    if arm_label not in STEP4_ARM_LABELS:
        raise ValueError(f"invalid arm_label {arm_label!r}")
    seed = int(job["seed"])
    role = str(job.get("role", "main"))
    smoke = bool(job.get("smoke_mode", False))
    spec_params = dict(job["spec_params"])
    sp_sha = curriculum_spec_sha256(spec_params)
    sequence_variant_used = bool(str(spec_params["variant"]) == "sequence")
    caps = job.get("caps")
    save_snaps = bool(job.get("save_snapshots", True))

    a3d_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    st_cfg = a3d_cfg.structural
    stc_dict = dict(st_cfg.__dict__)

    sd_init = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
    log_dir = Path(str(job["log_dir"]))
    if log_dir.exists():
        import shutil

        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    org = A3DOrganism.from_state_dict(sd_init, enable_logging=True, log_dir=log_dir, device="cpu")
    org._record_major_flag = True
    org.rule.recording_enabled = True
    org.rule.major_weight_ds_threshold = float(st_cfg.major_weight_ds_threshold)
    if caps is not None:
        org.attach_structural_operator(A3DStructuralOperator(org.a3d_cfg.structural, caps=caps))
    set_step4_arm(org, spec_params, arm_label)
    # set_step4_arm does not touch rule flags, but enforce explicitly after any hooks:
    org.rule.recording_enabled = True
    org._record_major_flag = True

    eff_caps = dict(org.structural_operator.caps) if org.structural_operator is not None else dict(DEFAULT_STRUCTURAL_CAPS)

    topo = org.engine.topo
    st = org.engine.state
    reg = org.engine.reg
    n = int(topo.N)
    E_init = int(topo.E)
    period = int(org.task.period_ticks)
    dt_ms = float(org.dt_ms)
    stage_trials = int(spec_params["stage_trials"])
    n_stages = int(spec_params["n_stages"])
    stage_ticks = int(stage_trials) * int(period)
    T_life = int(n_stages * stage_ticks)
    assert T_life == int(job["expected_T_ticks"]), f"job expected_T {job['expected_T_ticks']} != computed T_life {T_life}"

    stream_probe_trials = int(job.get("stream_probe_trials", 24))
    ridge_test_trials = int(job.get("ridge_test_trials", 40))
    ridge_fit_trials = int(job.get("ridge_fit_trials", 24))

    sa_idx, sn_idx, sg_idx = reg.e_idx("s_ampa"), reg.e_idx("s_nmda"), reg.e_idx("s_gaba")
    s_ampa0 = st.edge_ch[0, :, sa_idx].detach().cpu().clone()
    s_nmda0 = st.edge_ch[0, :, sn_idx].detach().cpu().clone()
    s_gaba0 = st.edge_ch[0, :, sg_idx].detach().cpu().clone()
    src0_t = topo.edge_src.detach().cpu().clone()
    dst0_t = topo.edge_dst.detach().cpu().clone()
    dly0_t = topo.edge_delay.detach().cpu().clone()
    len0_t = topo.edge_len_um.detach().cpu().clone()
    pos0_t = topo.positions.detach().cpu().clone()

    init_phys_sha = _init_phys_state_sha(st)
    init_sa_sha = hashlib.sha256(s_ampa0.numpy().tobytes()).hexdigest()
    topo_sha_init = topology_arrays_sha256(topo)
    rev0 = int(org.engine.synapses_revision)

    stream_seed0 = int(org.task.stream_seed)
    contingency_seed0 = int(org.task.contingency_seed)
    m_env_sha, trial_sha = compute_curriculum_schedule_shas(org.task, spec_params, T_life)
    exp_m_env_parent = str(job.get("expected_m_env_sha256", m_env_sha))
    exp_tr_parent = str(job.get("expected_trial_sha256", trial_sha))
    schedule_shas_match_parent = bool(m_env_sha == exp_m_env_parent and trial_sha == exp_tr_parent)

    rng_struct_np0 = repr(org.rng_struct.np.bit_generator.state)
    rng_struct_torch0 = org.rng_struct.torch.get_state().clone()

    # Sorted pair key alignment for common surviving weight stats (R5 D50 lesson).
    src0_np = src0_t.numpy().astype(np.int64)
    dst0_np = dst0_t.numpy().astype(np.int64)
    key0 = src0_np * np.int64(n) + dst0_np
    ord0 = np.argsort(key0, kind="stable")
    ks0 = key0[ord0]
    sa0_np = s_ampa0.numpy().astype(np.float64)
    sa0_sorted = sa0_np[ord0]

    counters0 = dict(st.counters)
    e_cum0 = float(org.e_spikes_cum)
    tb_start = _state_bytes_now(org)

    # Breakpoint stepping: stage ends + rewire r and r+1 so every rewire observed right after execution and stage ends exact.
    stage_end_ticks = [int((s_i + 1) * stage_ticks) for s_i in range(n_stages)]
    bpoints: set[int] = {0, T_life, *stage_end_ticks}
    interval = int(st_cfg.interval_ticks)
    start_tick_s = int(st_cfg.start_tick)
    if org.structural_enabled:
        for r_tick in range(1, T_life):
            if r_tick >= start_tick_s and r_tick % interval == 0:
                bpoints.add(int(r_tick))
                if r_tick + 1 <= T_life:
                    bpoints.add(int(r_tick + 1))
    bsorted = sorted(b for b in bpoints if 0 <= b <= T_life)

    stages: list[dict[str, Any]] = []
    windows_compact: list[dict[str, Any]] = []
    stage_probes: list[dict[str, Any]] = []
    ridge_probes: list[dict[str, Any]] = []
    snapshot_index: list[dict[str, Any]] = []
    snap_stages = sorted({0, int(spec_params.get("n_experiences", 6)) - 1, n_stages - 1})
    snap_dir = Path(str(job["snapshot_dir"]))
    snap_dir.mkdir(parents=True, exist_ok=True)

    win_inv_all_ok = True
    mg_is_one_all = True
    canon_org_untouched_all = True
    bare_eng_untouched_all = True
    rss_max_seen = float(_rss_mb())

    prev_e_stage = e_cum0
    prev_i_stage = float(org.i_spikes_cum)
    prev_c_stage = int(org.synapses_created_total)
    prev_p_stage = int(org.synapses_pruned_total)
    pure_step_wall = 0.0
    pure_step_cpu = 0.0
    t_life_loop_wall0 = time.perf_counter()

    def _run_stage_probes_and_snap(s_idx: int) -> None:
        nonlocal canon_org_untouched_all, bare_eng_untouched_all
        t_e = int(org.tick)
        c_A = int(spec_params["c_A"])
        c_B = int(spec_params["c_B"])
        variant = str(spec_params["variant"])

        sd_round = org.state_dict()
        if s_idx in snap_stages and save_snaps:
            sp_path = snap_dir / f"{arm_label}_s{seed}_stage{s_idx:02d}.pt"
            save_checkpoint_file(sd_round, str(sp_path))
            snapshot_index.append(
                {
                    "arm_label": arm_label,
                    "seed": int(seed),
                    "stage_index": int(s_idx),
                    "tick": int(t_e),
                    "path": str(sp_path.resolve()),
                    "file_sha256": _sha256_file(sp_path),
                }
            )

        canon_pre = _init_phys_state_sha(org.engine.state)
        topo_pre = topology_arrays_sha256(org.engine.topo)

        eng = build_engine_from_org_sd(sd_round, device="cpu")
        eng.plasticity_enabled = False
        eng.rule.set_frozen(True)
        sa_eng0 = eng.state.edge_ch[:, :, sa_idx].detach().clone()
        eng_tick0 = int(eng.tick)

        round_sp: list[dict[str, Any]] = []
        round_rp: list[dict[str, Any]] = []

        def _do_stream(mapping: str, p_mode: str, p_cs: int, p_cp: int) -> None:
            raw = run_stream_on_frozen_clone(
                eng, n_trials=stream_probe_trials, stream_seed=777,
                probe_c_plus_override=int(p_cp), probe_cue_set_override=int(p_cs),
                phase_origin_tick=None, n_bins=6, probe_mode_override=p_mode,
            )
            mv = (mapping_variant_lbl(variant)) if mapping == "seq_or_route" else None
            round_sp.append(_compact_stream_probe(raw, s_idx, t_e, mapping, mv, p_mode, int(p_cs), int(p_cp), stream_probe_trials))

        _do_stream("A_orig", "cue_response", 0, c_A)
        _do_stream("B_map", "cue_response", 1, c_B)
        if s_idx in revA_probe_stage_indices(spec_params):
            _do_stream("revA_map", "cue_response", 0, int(1 - c_A))
        if s_idx in altA_probe_stage_indices(spec_params):
            _do_stream("altA_map", "cue_response", 2, c_A)
        if s_idx in assoc3rd_probe_stage_indices(spec_params):
            p_mode_3 = "sequence" if variant == "sequence" else "source_localization"
            p_cp_3 = int(spec_params["c_plus_seq"]) if variant == "sequence" else c_B
            _do_stream("seq_or_route", p_mode_3, 3, p_cp_3)

        # Ridge landmarks: s == 0 (A_orig) and s == n_stages - 1 (A_orig + ind, B_map, seq_or_route).
        if s_idx == 0:
            p_mode, p_cs, p_cp = "cue_response", 0, c_A
            pr = probe_a3d_frozen_clone(
                eng, n_trials=ridge_test_trials, stream_seed=777, n_fit_trials=ridge_fit_trials, fit_stream_seed=778,
                probe_c_plus_override=p_cp, probe_cue_set_override=p_cs, probe_mode_override=p_mode,
                phase_origin_tick=int(eng.tick), ind_stream_seed=None,
            )
            round_rp.append(_compact_ridge_probe(pr, s_idx, t_e, "A_orig", None, p_mode, p_cs, p_cp))
        if s_idx == n_stages - 1:
            p_mode_a, p_cs_a, p_cp_a = "cue_response", 0, c_A
            pr_a = probe_a3d_frozen_clone(
                eng, n_trials=ridge_test_trials, stream_seed=777, n_fit_trials=ridge_fit_trials, fit_stream_seed=778,
                probe_c_plus_override=p_cp_a, probe_cue_set_override=p_cs_a, probe_mode_override=p_mode_a,
                phase_origin_tick=int(eng.tick), ind_stream_seed=ind_probe_stream_seed(int(org.organism_seed)),
            )
            round_rp.append(_compact_ridge_probe(pr_a, s_idx, t_e, "A_orig", None, p_mode_a, p_cs_a, p_cp_a))

            pr_b = probe_a3d_frozen_clone(
                eng, n_trials=ridge_test_trials, stream_seed=777, n_fit_trials=ridge_fit_trials, fit_stream_seed=778,
                probe_c_plus_override=c_B, probe_cue_set_override=1, probe_mode_override="cue_response",
                phase_origin_tick=int(eng.tick), ind_stream_seed=None,
            )
            round_rp.append(_compact_ridge_probe(pr_b, s_idx, t_e, "B_map", None, "cue_response", 1, c_B))

            seq_pm = "sequence" if variant == "sequence" else "source_localization"
            seq_pc = int(spec_params["c_plus_seq"]) if variant == "sequence" else c_B
            pr_s = probe_a3d_frozen_clone(
                eng, n_trials=ridge_test_trials, stream_seed=777, n_fit_trials=ridge_fit_trials, fit_stream_seed=778,
                probe_c_plus_override=seq_pc, probe_cue_set_override=3, probe_mode_override=seq_pm,
                phase_origin_tick=int(eng.tick), ind_stream_seed=None,
            )
            round_rp.append(_compact_ridge_probe(pr_s, s_idx, t_e, "seq_or_route", mapping_variant_lbl(variant), seq_pm, 3, seq_pc))

        eng_unt = bool(torch.equal(eng.state.edge_ch[:, :, sa_idx], sa_eng0) and int(eng.tick) == eng_tick0)
        org_unt = bool(_init_phys_state_sha(org.engine.state) == canon_pre and topology_arrays_sha256(org.engine.topo) == topo_pre)
        bare_eng_untouched_all = bool(bare_eng_untouched_all and eng_unt)
        canon_org_untouched_all = bool(canon_org_untouched_all and org_unt)

        for p in round_sp:
            p["canonical_unchanged_all"] = bool(p["canonical_unchanged_all"] and org_unt and eng_unt)
        for p in round_rp:
            p["canonical_unchanged_all"] = bool(p["canonical_unchanged_all"] and org_unt and eng_unt)

        stage_probes.extend(round_sp)
        ridge_probes.extend(round_rp)
        del eng
        del sd_round
        gc.collect()

    next_s_close = 0
    for b_lo, b_hi in zip(bsorted[:-1], bsorted[1:]):
        if b_hi <= b_lo:
            continue
        ta_w = time.perf_counter()
        ta_c = time.process_time()
        done = org.step_ticks(int(b_hi - b_lo), emit_weight_events=False)
        pure_step_cpu += time.process_time() - ta_c
        pure_step_wall += time.perf_counter() - ta_w
        if done != int(b_hi - b_lo):
            raise RuntimeError(f"curriculum step_ticks stopped early {done} != {int(b_hi - b_lo)} at {b_lo}->{b_hi} (diverged={org.diverged})")
        tick_now = int(org.tick)
        while next_s_close < n_stages and tick_now == stage_end_ticks[next_s_close]:
            s_idx = next_s_close
            # Compute per-stage e/i rates over exact stage ticks.
            n_t = int(stage_ticks)
            secs = max(1e-9, n_t * dt_ms / 1000.0)
            e_rate = (float(org.e_spikes_cum) - prev_e_stage) / max(1, org.n_exc_cells) / secs
            i_rate = (float(org.i_spikes_cum) - prev_i_stage) / max(1, (n - org.n_exc_cells)) / secs
            sa_mean = float(st.edge_ch[0, :, sa_idx].detach().float().mean().item())
            wl_now = float(np.sum(org.engine.topo.edge_len_um.detach().cpu().numpy().astype(np.float64), dtype=np.float64))
            wchecks = _window_graph_invariants(org, eff_caps, stc_dict)
            st_ok = bool(all(wchecks.values()))
            win_inv_all_ok = bool(win_inv_all_ok and st_ok and int(org.task.phase_origin_tick) == 0)
            mg_is_one_all = bool(mg_is_one_all and float(org.engine.modulator_gain) == 1.0)
            if int(org.task.phase_origin_tick) != 0:
                win_inv_all_ok = False
            if int(org.task.stream_seed) != stream_seed0 or int(org.task.contingency_seed) != contingency_seed0:
                win_inv_all_ok = False

            s_m = compute_stage_metrics_for_one_stage(
                s_idx, spec_params, period, dt_ms,
                list(org.life_trial_o_anticip_rates), list(org.life_trial_o_ro_rates), [int(x) for x in org.life_trial_y_target],
                [int(x) for x in org.life_trial_active_cells], [int(x) for x in org.life_trial_ro_active_cells],
                [int(x) for x in org.life_trial_erows], [int(x) for x in org.life_trial_plast_updates],
                float(e_rate), float(i_rate), float(sa_mean), int(org.E),
                int(org.synapses_created_total - prev_c_stage), int(org.synapses_pruned_total - prev_p_stage),
                int(org.engine.synapses_revision), float(wl_now), st_ok,
            )
            stages.append(s_m)
            rss_max_seen = max(rss_max_seen, float(_rss_mb()))
            windows_compact.append(
                {
                    "window_index": int(s_idx), "start_tick": int(s_m["start_tick"]), "end_tick": int(s_m["end_tick"]),
                    "window_e_rate_hz": float(e_rate), "invariants_ok": bool(st_ok),
                }
            )

            # Run probes at this stage end BEFORE any tick of next stage is executed.
            _run_stage_probes_and_snap(s_idx)

            prev_e_stage = float(org.e_spikes_cum)
            prev_i_stage = float(org.i_spikes_cum)
            prev_c_stage = int(org.synapses_created_total)
            prev_p_stage = int(org.synapses_pruned_total)
            next_s_close += 1

    total_life_loop_wall = time.perf_counter() - t_life_loop_wall0
    if len(stages) != n_stages or next_s_close != n_stages:
        raise RuntimeError(f"stage metrics count mismatch {len(stages)} != {n_stages}")

    # Per-trial expected lengths.
    exp_trials_total = n_stages * stage_trials
    n_tr_life = len(org.life_trial_o_anticip_rates)
    per_trial = {
        "n_trials": int(n_tr_life),
        "o_anticip": [float(x) for x in org.life_trial_o_anticip_rates],
        "o_ro": [float(x) for x in org.life_trial_o_ro_rates],
        "y_target": [int(x) for x in org.life_trial_y_target],
        "active_all": [int(x) for x in org.life_trial_active_cells],
        "active_ro": [int(x) for x in org.life_trial_ro_active_cells],
        "erows": [int(x) for x in org.life_trial_erows],
        "plast": [int(x) for x in org.life_trial_plast_updates],
    }
    if n_tr_life != exp_trials_total:
        per_trial["length_mismatch_expected"] = int(exp_trials_total)

    reset_events = org.engine.events.query(types=["control"], causes=["episodic_reset_curriculum_control"], limit=0)
    reset_eventbus_count = int(len(reset_events))
    reset_flags_ok = all(
        bool(ev.get("values", {}).get("brain_state_reset") is True)
        and bool(ev.get("values", {}).get("control_only") is True)
        and bool(ev.get("values", {}).get("weights_reset") is False)
        and bool(ev.get("values", {}).get("topology_reset") is False)
        and bool(ev.get("values", {}).get("clock_reset") is False)
        for ev in reset_events
    )

    total_secs = max(1e-9, T_life * dt_ms / 1000.0)
    mean_e_overall = (float(org.e_spikes_cum) - e_cum0) / max(1, org.n_exc_cells) / total_secs

    # End-of-life weights & topology bitwise checks.
    src1_np = org.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64)
    dst1_np = org.engine.topo.edge_dst.detach().cpu().numpy().astype(np.int64)
    sa1_t = st.edge_ch[0, :, sa_idx].detach().cpu()
    sn1_t = st.edge_ch[0, :, sn_idx].detach().cpu()
    sg1_t = st.edge_ch[0, :, sg_idx].detach().cpu()
    sa_unch = bool(torch.equal(s_ampa0, sa1_t))
    sn_unch = bool(torch.equal(s_nmda0, sn1_t))
    sg_unch = bool(torch.equal(s_gaba0, sg1_t))
    src_unch = bool(torch.equal(src0_t, org.engine.topo.edge_src.detach().cpu()))
    dst_unch = bool(torch.equal(dst0_t, org.engine.topo.edge_dst.detach().cpu()))
    dly_unch = bool(torch.equal(dly0_t, org.engine.topo.edge_delay.detach().cpu()))
    len_unch = bool(torch.equal(len0_t, org.engine.topo.edge_len_um.detach().cpu()))
    topo_sha_end = topology_arrays_sha256(org.engine.topo)
    topo_unch = bool(topo_sha_end == topo_sha_init and src_unch and dst_unch and dly_unch)

    edges_fixed = bool(sa1_t.shape == s_ampa0.shape and src_unch and dst_unch)
    sa_n_changed_common = 0
    key1 = src1_np * np.int64(n) + dst1_np
    ord1 = np.argsort(key1, kind="stable")
    ks1 = key1[ord1]
    if n > 0:
        common_k, idx0_c, idx1_c = np.intersect1d(ks0, ks1, return_indices=True, assume_unique=True)
        n_common = int(common_k.size)
        if n_common:
            sa1_np = sa1_t.numpy().astype(np.float64)
            sa1_sorted = sa1_np[ord1]
            sa_n_changed_common = int(np.count_nonzero((sa1_sorted[idx1_c] - sa0_sorted[idx0_c]) != 0.0))
        else:
            sa1_sorted = np.zeros(0, dtype=np.float64)
    else:
        n_common = 0
        sa1_sorted = np.zeros(0, dtype=np.float64)

    if edges_fixed:
        sa_n_changed = int(torch.count_nonzero(s_ampa0 != sa1_t).item())
    else:
        sa_n_changed = sa_n_changed_common

    hist_full = list(org.curriculum_extra_state.get("structural_event_history", []))
    totals_s = dict(org.curriculum_extra_state.get("a3d_structural_totals", {}))
    born_c_tot = {c: int(org.cumulative_born_by_cause.get(c, 0)) for c in BIRTH_CAUSES}
    prun_c_tot = {c: int(org.cumulative_pruned_by_cause.get(c, 0)) for c in PRUNE_CAUSES}
    n_created_tot = int(org.synapses_created_total)
    n_pruned_tot = int(org.synapses_pruned_total)

    rng_struct_unchanged = bool(
        repr(org.rng_struct.np.bit_generator.state) == rng_struct_np0
        and torch.equal(org.rng_struct.torch.get_state(), rng_struct_torch0)
    )

    # Logger stats computed AFTER final org.state_dict() flush inside probe rounds and one more explicit flush.
    lg_stats = _logger_final_stats_s4(org)
    rt_cond_str = str(org.condition)

    life_out = {
        "tick_start": 0,
        "lifetime_step_start": 0,
        "lifetime_step_end": int(org.engine.tick),
        "ticks_stepped_total": int(org.engine.tick),
        "expected_T_ticks": int(T_life),
        "lifetime_monotonic": bool(int(org.engine.tick) == T_life and all(w_["end_tick"] - w_["start_tick"] == stage_ticks for w_ in windows_compact)),
        "n_episodic_resets": int(org.n_episodic_resets),
        "diverged": bool(org.diverged),
        "nonfinite_ok": bool(org.check_nonfinite() and win_inv_all_ok),
        "curriculum_stage_transitions": int(org.curriculum_stage_transitions),
        "curriculum_stage_index": int(org.curriculum_stage_index),
        "curriculum_stage_name": str(org.curriculum_stage_name),
        "curriculum_stage_history_len": int(len(org.curriculum_stage_history)),
        "modulator_gain_is_one_all_checks": bool(mg_is_one_all),
        "reset_events_flagged_control_only_all": bool(reset_flags_ok),
        "all_window_invariants_ok": bool(win_inv_all_ok),
        "windows": windows_compact,
        "mean_e_rate_overall": float(mean_e_overall),
        "explicit_bulk_materializations_delta": int(st.counters.get("explicit_bulk_materializations", 0)) - int(counters0.get("explicit_bulk_materializations", 0)),
        "edge_rows_materialized_delta": int(st.counters.get("edge_rows_materialized", 0)) - int(counters0.get("edge_rows_materialized", 0)),
        "dense_all_edge_passes_delta": int(st.counters.get("dense_all_edge_passes", 0)) - int(counters0.get("dense_all_edge_passes", 0)),
        "spatial_index_rebuild_count": int(org.spatial.rebuild_count),
        "pure_step_wall_s": float(pure_step_wall),
        "pure_step_cpu_s": float(pure_step_cpu),
        "pure_ticks_per_wall_s": float(T_life / max(1e-9, pure_step_wall)),
        "wall_total_s_life_loop": float(total_life_loop_wall),
        "rss_mb_end": float(_rss_mb()),
        "rss_mb_max_observed": float(max(rss_max_seen, _rss_mb())),
        "tensor_state_bytes_start": int(tb_start),
        "tensor_state_bytes_end": int(_state_bytes_now(org)),
    }

    env_out = {
        "rule_class": type(org.rule).__name__,
        "rule_parameters_count": int(len(list(org.rule.parameters()))),
        "K_latent": int(org.mc_cfg.input_diet.K_latent),
        "mechanisms_all_false": bool(all(v is False for v in vars(org.mc_cfg.mechanisms).values())),
        "bptt_horizon_ms": 0.0,
        "major_weight_ds_threshold_used": float(org.rule.major_weight_ds_threshold),
        "spatial_index_rebuild_count": int(org.spatial.rebuild_count),
        "dense_all_edge_passes_delta": int(life_out["dense_all_edge_passes_delta"]),
        "phase_origin_tick_end": int(org.task.phase_origin_tick),
        "stream_seed": int(org.task.stream_seed),
        "contingency_seed": int(org.task.contingency_seed),
        "stream_seed_unchanged": bool(int(org.task.stream_seed) == stream_seed0),
        "contingency_seed_unchanged": bool(int(org.task.contingency_seed) == contingency_seed0),
        "m_env_per_tick_sha256": str(m_env_sha),
        "trial_schedule_sha256": str(trial_sha),
        "expected_m_env_sha_from_parent": exp_m_env_parent,
        "expected_trial_sha_from_parent": exp_tr_parent,
        "schedule_shas_match_parent_expected": bool(schedule_shas_match_parent),
        "rng_bg_state_sha_end": _sha_tensor_i64_or_f32(org.engine.rng_bg.torch.get_state()),
        "initial_physics_sha256": init_phys_sha,
        "init_s_ampa_sha256": init_sa_sha,
        "topology_sha256_initial": topo_sha_init,
        "topology_sha256_end": topo_sha_end,
        "topology_unchanged": topo_unch,
        "synapses_revision_initial": int(rev0),
        "synapses_revision_end": int(org.engine.synapses_revision),
        "synapses_revision_delta": int(org.engine.synapses_revision - rev0),
    }

    weights_out = {
        "s_ampa_init_mean": float(sa0_np.mean()),
        "s_ampa_end_mean": float(sa1_t.numpy().mean()),
        "s_ampa_unchanged_bitwise": sa_unch,
        "s_nmda_unchanged_bitwise": sn_unch,
        "s_gaba_unchanged_bitwise": sg_unch,
        "s_ampa_changed_bitwise": bool(not sa_unch),
        "s_ampa_n_changed": int(sa_n_changed),
        "edge_src_unchanged_bitwise": src_unch,
        "edge_dst_unchanged_bitwise": dst_unch,
        "edge_delay_unchanged_bitwise": dly_unch,
        "edge_len_unchanged_bitwise": len_unch,
        "n_common_surviving": int(n_common),
    }

    structure_out = {
        "E_init": int(E_init),
        "E_end": int(org.E),
        "synapses_created_total": int(n_created_tot),
        "synapses_pruned_total": int(n_pruned_tot),
        "born_by_cause_total": born_c_tot,
        "pruned_by_cause_total": prun_c_tot,
        "n_structural_ticks_invoked": int(totals_s.get("n_structural_ticks_invoked", 0)),
        "expected_n_structural_ticks_invoked": int(len([t for t in range(1, T_life) if t >= start_tick_s and t % interval == 0])),
        "len_structural_event_history": int(len(hist_full)),
        "history_entries_dropped_total": int(totals_s.get("history_entries_dropped_total", 0)),
        "all_post_event_invariants_ok_cum": bool(totals_s.get("all_post_event_invariants_ok", True)),
        "structural_history": hist_full,
    }

    derived = compute_step4_derived_metrics(
        stages, stage_probes, n_created_tot, n_pruned_tot, T_life, spec_params
    )

    if arm_label in ("weight_plus_structure", "episodic_reset"):
        res_dir = Path(str(job.get("resume_work_dir") or (log_dir.parent / f"resume_{arm_label}_s{seed}")))
        resume_audit = run_curriculum_resume_audit(sd_init, spec_params, arm_label, caps, res_dir)
    else:
        resume_audit = {"applicable": False, "skipped_ok": True, "all_bitwise_and_extra_equal": True}

    # RSS max across end-of-life samples: include per-stage sampled RSS to report honest max.
    org.close_logs()

    row = {
        "kind": STEP4_WORKER_KIND,
        "role": role,
        "smoke_mode": bool(smoke),
        "arm_label": arm_label,
        "runtime_toggles_condition": rt_cond_str,
        "condition": arm_label,
        "seed": int(seed),
        "organism_seed": int(org.organism_seed),
        "code_version": str(code_version()),
        "config_sha256": a3d_cfg.config_sha256(),
        "a3d_config_dict": a3d_cfg.to_dict(),
        "structural_cfg": stc_dict,
        "structural_caps": eff_caps,
        "spec_params": dict(spec_params),
        "curriculum_spec_sha256": str(sp_sha),
        "sequence_variant_used": bool(sequence_variant_used),
        "expected_T_ticks": int(T_life),
        "task_period_ticks": int(period),
        "life": life_out,
        "env": env_out,
        "weights": weights_out,
        "structure": structure_out,
        "rng": {"rng_struct_unchanged": bool(rng_struct_unchanged)},
        "stages": stages,
        "stage_probes": stage_probes,
        "ridge_probes": ridge_probes,
        "derived": derived,
        "per_trial": per_trial,
        "snapshot_index": snapshot_index,
        "reset_eventbus_count": int(reset_eventbus_count),
        "positions_unchanged_bitwise": bool(torch.equal(pos0_t, org.engine.topo.positions.detach().cpu())),
        "canonical_physics_unchanged_by_probes": bool(canon_org_untouched_all),
        "probe_bare_engine_untouched_all": bool(bare_eng_untouched_all),
        "resume_audit": resume_audit,
        "logging": lg_stats,
        "worker_wall_s": float(time.perf_counter() - t0_all),
        "worker_cpu_s": float(time.process_time() - cpu0_all),
        "r1_structural_birth_admission_used_as_evidence": False,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "bptt_horizon_ms": 0.0,
    }
    bad = _contains_forbidden(row)
    if bad is not None:
        raise ValueError(f"Step 4 worker row contains forbidden phrase {bad!r}")
    return row


def mapping_variant_lbl(variant: str) -> str:
    return "sequence" if str(variant) == "sequence" else "routing"


def worker_step4_seq_calib(job: dict[str, Any]) -> dict[str, Any]:
    _setup_worker(int(job.get("num_threads", 1)))
    seed = int(job["seed"])  # Must be A3D_CALIB_SEEDS — runner enforces.
    a3d_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    spec_params = dict(job["spec_params"])
    c_plus_seq = int(spec_params["c_plus_seq"])
    seq_cs = int(spec_params["seq_cue_set"])
    sd_init = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
    variant = str(spec_params["variant"])
    mode_for_cal = "sequence" if variant == "sequence" else "source_localization"

    # 1) L0 on never-plastic engine with task mode override.
    org0 = A3DOrganism.from_state_dict(sd_init, enable_logging=False)
    org0.set_runtime_condition("no_learning")
    t0 = org0.task
    t0.set_mode(mode_for_cal, engine=None)
    t0.seq_cue_set = int(seq_cs)
    t0.cue_set = int(seq_cs)
    t0.c_plus_stage_override = int(c_plus_seq) if mode_for_cal == "sequence" else None
    t0.source_localization_c_plus = int(spec_params["c_B"])
    t0.phase_origin_tick = 0
    sd_l0 = org0.state_dict()
    org0.close_logs()
    del org0

    eng_l0 = build_engine_from_org_sd(sd_l0, device="cpu")
    eng_l0.plasticity_enabled = False
    eng_l0.rule.set_frozen(True)
    l0 = probe_a3d_l0_ridge(
        eng_l0, n_train_trials=40, n_test_trials=60,
        train_stream_seed=life_stream_seed(seed), test_stream_seed=777, alpha=10.0,
        probe_c_plus_override=int(c_plus_seq) if mode_for_cal == "sequence" else int(spec_params["c_B"]),
        probe_cue_set_override=int(seq_cs),
        probe_mode_override=mode_for_cal,
    )
    l0_rec = {
        "seed": int(seed),
        "primary_target_acc": float(l0["primary_target_acc"]),
        "ci95_low": float(l0["ci95_low"]),
        "majority_baseline_acc": float(l0["primary_majority_baseline_acc"]),
        "weights_frozen_bitwise": bool(l0["weights_frozen_bitwise"]),
        "nonfinite_ok": bool(l0["nonfinite_ok"]),
        "l0_pass_d1_rule": bool(l0["l0_pass"]),
        "mean_e_rate_test_hz": float(l0["mean_e_rate_hz_test"]),
        "probe_mode_used": str(mode_for_cal),
    }
    del eng_l0
    del sd_l0
    gc.collect()

    # 2) Short A L1 life on sequence/routing task: weight_plus_structure vs no_learning from same init snapshot.
    n_life_trials = int(job.get("seq_l1_life_trials", 80))
    probe_trials = int(job.get("seq_l1_probe_trials", 24))
    from ncalive_brain.microcircuit.a3d_config import build_mc_config

    mc_tmp = build_mc_config(a3d_cfg, organism_seed=seed)
    period = int(round(float(a3d_cfg.task.period_ms) / float(mc_tmp.plant.dt_ms)))
    n_life_ticks = int(n_life_trials * period)

    life_probe: dict[str, Any] = {}
    schedule_shas: list[str] = []
    sa_unch_flags: dict[str, bool] = {}
    sa_chg_flags: dict[str, bool] = {}
    for label, cond in (("cont", "weight_plus_structure"), ("nl", "no_learning")):
        o = A3DOrganism.from_state_dict(sd_init, enable_logging=False)
        o.set_runtime_condition(cond)
        sa_idx_o = o.engine.reg.e_idx("s_ampa")
        sa_before = o.engine.state.edge_ch[0, :, sa_idx_o].detach().cpu().clone()
        t = o.task
        t.set_mode(mode_for_cal, engine=None)
        t.seq_cue_set = int(seq_cs)
        t.cue_set = int(seq_cs)
        t.c_plus_stage_override = int(c_plus_seq) if mode_for_cal == "sequence" else None
        t.source_localization_c_plus = int(spec_params["c_B"])
        t.secondary_cue_set = None
        t.secondary_cue_prob = 0.0
        t.phase_origin_tick = 0
        t.stream_seed = int(life_stream_seed(seed))
        o.step_ticks(n_life_ticks)
        sa_end = o.engine.state.edge_ch[0, :, sa_idx_o].detach().cpu()
        sa_unch_flags[label] = bool(torch.equal(sa_before, sa_end))
        sa_chg_flags[label] = bool(not sa_unch_flags[label])
        eng_p = build_engine_from_org_sd(o.state_dict(), device="cpu")
        eng_p.plasticity_enabled = False
        eng_p.rule.set_frozen(True)
        p_cp = int(c_plus_seq) if mode_for_cal == "sequence" else int(spec_params["c_B"])
        s_777 = run_stream_on_frozen_clone(
            eng_p, n_trials=probe_trials, stream_seed=777, probe_c_plus_override=p_cp,
            probe_cue_set_override=seq_cs, phase_origin_tick=None, probe_mode_override=mode_for_cal,
        )
        s_ind = run_stream_on_frozen_clone(
            eng_p, n_trials=probe_trials, stream_seed=int(ind_probe_stream_seed(seed)), probe_c_plus_override=p_cp,
            probe_cue_set_override=seq_cs, phase_origin_tick=None, probe_mode_override=mode_for_cal,
        )
        # Also verify canonical organism s_ampa still equal after external probes (probes ran on separate eng_p).
        sa_after_probes_still = bool(torch.equal(sa_end, o.engine.state.edge_ch[0, :, sa_idx_o].detach().cpu()))
        life_probe[label] = {
            "o_ro_diff_777": float(s_777["o_ro_diff_hz"]),
            "o_ant_diff_777": float(s_777["o_anticip_diff_hz"]),
            "o_postcue_diff_777": float(s_777["o_postcue_diff_hz"]),
            "o_ro_diff_ind": float(s_ind["o_ro_diff_hz"]),
            "mean_e_rate_777": float(s_777["mean_e_rate_hz"]),
            "weights_frozen_bitwise": bool(s_777["weights_frozen_bitwise_on_stream"] and s_ind["weights_frozen_bitwise_on_stream"]),
            "nonfinite_ok": bool(s_777["nonfinite_ok"] and s_ind["nonfinite_ok"]),
            "canonical_org_s_ampa_untouched_by_probe": sa_after_probes_still,
        }
        ref_t = t.clone()
        ss_vec = []
        import hashlib as _hl
        for tt in range(n_life_ticks):
            inf = ref_t.trial_info_at_tick(int(tt))
            ss_vec.append((int(inf["cue"]), int(inf["cue_set"]), int(inf["c_plus"]), int(inf["y_target"]), int(inf["c1"]), int(inf["c2"]), int(inf["rewarded"])))
        arr = np.asarray(ss_vec, dtype=np.int64)
        schedule_shas.append(_hl.sha256(arr.tobytes()).hexdigest())
        o.close_logs()
        del o, eng_p
        gc.collect()

    l1_rec = {
        "seed": int(seed),
        "cont": life_probe["cont"],
        "nl": life_probe["nl"],
        "gain_ro_diff_777": float(life_probe["cont"]["o_ro_diff_777"] - life_probe["nl"]["o_ro_diff_777"]),
        "gain_ant_diff_777": float(life_probe["cont"]["o_ant_diff_777"] - life_probe["nl"]["o_ant_diff_777"]),
        "gain_ro_diff_ind": float(life_probe["cont"]["o_ro_diff_ind"] - life_probe["nl"]["o_ro_diff_ind"]),
        "nl_s_ampa_bitwise_unchanged": bool(sa_unch_flags["nl"]),
        "cont_s_ampa_changed_vs_init": bool(sa_chg_flags["cont"]),
        "schedule_paired_sha_match": bool(len(set(schedule_shas)) == 1),
        "weights_frozen_on_probes": bool(life_probe["cont"]["weights_frozen_bitwise"] and life_probe["nl"]["weights_frozen_bitwise"]),
        "nonfinite_ok": bool(life_probe["cont"]["nonfinite_ok"] and life_probe["nl"]["nonfinite_ok"]),
        "mode_calib": str(mode_for_cal),
        "n_life_ticks": int(n_life_ticks),
    }
    return {
        "seed": int(seed),
        "l0": l0_rec,
        "l1": l1_rec,
        "code_version": str(code_version()),
        "bptt_horizon_ms": 0.0,
        "r1_structural_birth_admission_used_as_evidence": False,
    }


def worker_step4_rev_calib(job: dict[str, Any]) -> dict[str, Any]:
    """Calib-only single-arm frozen `revA` and `A_orig` probes at reversal stage ends on calib seed."""
    _setup_worker(int(job.get("num_threads", 1)))
    seed = int(job["seed"])
    arm = str(job["arm_label"])
    if arm not in ("weight_plus_structure", "no_learning"):
        raise ValueError(f"rev_calib unsupported arm_label {arm}")
    spec_params = dict(job["spec_params"])
    sd_init = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
    c_A = int(spec_params["c_A"])
    c_rev = int(1 - c_A)
    st_indices = revA_probe_stage_indices(spec_params)
    o_tmp = A3DOrganism.from_state_dict(sd_init, enable_logging=False)
    period = int(o_tmp.task.period_ticks)
    o_tmp.close_logs()
    del o_tmp
    stage_ticks = int(spec_params["stage_trials"]) * period
    max_target_tick = int(max(st_indices) + 1) * int(stage_ticks)
    n_tr = int(job.get("stream_probe_trials", 24))

    o = A3DOrganism.from_state_dict(sd_init, enable_logging=False)
    o.rule.recording_enabled = False
    set_step4_arm(o, spec_params, arm)
    o.rule.recording_enabled = False
    o._record_major_flag = False
    per_s: dict[str, Any] = {}
    for s_i in st_indices:
        t_target = int((s_i + 1) * stage_ticks)
        if t_target > int(o.tick):
            o.step_ticks(t_target - int(o.tick))
        eng = build_engine_from_org_sd(o.state_dict(), device="cpu")
        eng.plasticity_enabled = False
        eng.rule.set_frozen(True)
        sa_eng0 = eng.state.edge_ch[:, :, eng.reg.e_idx("s_ampa")].detach().clone()
        p_rev = run_stream_on_frozen_clone(
            eng, n_trials=n_tr, stream_seed=777, probe_c_plus_override=c_rev, probe_cue_set_override=0,
            phase_origin_tick=None, probe_mode_override="cue_response",
        )
        p_orig = run_stream_on_frozen_clone(
            eng, n_trials=n_tr, stream_seed=777, probe_c_plus_override=c_A, probe_cue_set_override=0,
            phase_origin_tick=None, probe_mode_override="cue_response",
        )
        eng_unt = bool(torch.equal(eng.state.edge_ch[:, :, eng.reg.e_idx("s_ampa")], sa_eng0))
        per_s[str(s_i)] = {
            "revA_o_ro_diff_hz": float(p_rev["o_ro_diff_hz"]),
            "revA_o_ant_diff_hz": float(p_rev["o_anticip_diff_hz"]),
            "A_orig_o_ro_diff_hz": float(p_orig["o_ro_diff_hz"]),
            "revA_nonfinite_ok": bool(p_rev["nonfinite_ok"] and p_orig["nonfinite_ok"]),
            "weights_frozen_bitwise": bool(p_rev["weights_frozen_bitwise_on_stream"] and p_orig["weights_frozen_bitwise_on_stream"]),
            "probe_engine_untouched": eng_unt,
            "life_nonfinite_ok": bool(o.check_nonfinite()),
        }
        del eng
        gc.collect()
    lifetime_step_end = int(o.lifetime_step)
    o.close_logs()
    del o
    gc.collect()

    return {
        "seed": int(seed),
        "arm_label": arm,
        "stages_probed": [int(s) for s in st_indices],
        "per_stage": per_s,
        "lifetime_step_end": int(lifetime_step_end),
        "max_target_tick": int(max_target_tick),
        "code_version": str(code_version()),
        "bptt_horizon_ms": 0.0,
    }


def worker_step4_dispatch(job: dict[str, Any]) -> dict[str, Any]:
    kind = str(job.get("worker_kind", "curriculum"))
    try:
        if kind == "seq_calib":
            return worker_step4_seq_calib(job)
        if kind == "rev_calib":
            return worker_step4_rev_calib(job)
        return worker_step4_curriculum_run(job)
    except Exception as exc:
        return {
            "kind": STEP4_WORKER_KIND,
            "role": str(job.get("role", "main")),
            "smoke_mode": bool(job.get("smoke_mode", False)),
            "arm_label": str(job.get("arm_label", job.get("worker_kind", kind))),
            "condition": str(job.get("arm_label", kind)),
            "seed": int(job.get("seed", -1)),
            "code_version": str(code_version()),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
            "bptt_horizon_ms": 0.0,
        }
