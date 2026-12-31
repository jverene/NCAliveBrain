"""Spawn-picklable workers for A3D Step 6 valid lesion and recovery experiments (arm A).

All lesions are synaptic-edge cuts on fixed somas (`anatomical_cell_regrowth = 0`), tagged
in_silico_model_reliance_only with ceiling algorithmic_level_only. Canonical organism receives
lesion and continues its own non-reset lifetime without checkpoint restore. Paired branches
start from ONE verified post-lesion snapshot per case for no_learning / weight_only / wps.
"""

from __future__ import annotations

import gc
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_branch_utils import (
    IN_SILICO_TAG,
    cut_pair_keys_on_org,
    full_physics_sha256,
    logger_branch_stats,
    open_branch_organism,
    organism_event_counters,
    set_fixed_recovery_task,
    step_branch_collect_m_env,
    sha256_int64_sorted,
)
from ncalive_brain.microcircuit.a3d_edge_accounting import s_ampa_partition_accounting
from ncalive_brain.microcircuit.a3d_hashes import sha256_file
from ncalive_brain.microcircuit.a3d_curriculum import set_step4_arm
from ncalive_brain.microcircuit.a3d_probe import (
    build_engine_from_org_sd,
    probe_a3d_frozen_clone,
    run_stream_on_frozen_clone,
)
from ncalive_brain.microcircuit.a3d_seeds import ind_probe_stream_seed
from ncalive_brain.microcircuit.a3d_step2_workers import _init_phys_state_sha, _setup_worker
from ncalive_brain.microcircuit.a3d_step3_workers import _window_graph_invariants
from ncalive_brain.microcircuit.a3d_step6_analysis import lesion_probe_bundle_from_ridge
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_structural import BIRTH_CAUSES, PRUNE_CAUSES


def e_modules_imported_count() -> int:
    import sys
    return int(sum(1 for m in ("ncalive_brain.microcircuit.meta", "ncalive_brain.microcircuit.ladder", "ncalive_brain.microcircuit.ladder_run", "ncalive_brain.microcircuit.eng") if m in sys.modules))


def _np_i64(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.int64) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.int64)


def _np_f64(x: Any) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float64) if isinstance(x, torch.Tensor) else np.asarray(x, dtype=np.float64)


def run_target_probe_bundle(
    org: Any,
    seed: int,
    c_A: int,
    c_B: int,
    variant: str,
    n_trials: int,
    n_fit_trials: int,
    with_b: bool = False,
) -> tuple[dict[str, Any], bool, bool]:
    """Run frozen-clone A_orig probe on org's bare engine copy; verify org physics & bare engine untouched."""
    phys_before = full_physics_sha256(org)
    sd = org.state_dict()
    phys_after_sd = full_physics_sha256(org)
    eng = build_engine_from_org_sd(sd, device="cpu")
    eng.plasticity_enabled = False
    eng.rule.set_frozen(True)
    sa0 = eng.state.edge_ch[:, :, eng.reg.e_idx("s_ampa")].detach().clone()
    res = run_target_probe_bundle_on_bare(eng, int(seed), int(c_A), int(c_B), int(n_trials), int(n_fit_trials), bool(with_b))
    eng_unt = bool(torch.equal(sa0, eng.state.edge_ch[:, :, eng.reg.e_idx("s_ampa")].detach()))
    del eng
    phys_after = full_physics_sha256(org)
    org_unt = bool(phys_before == phys_after_sd == phys_after and eng_unt)
    bundle = res["bundle"]
    probe_int_ok = bool(res["probe_int_ok"] and bundle.get("A_ro_ind") is not None and bundle.get("A_ridge_ind") is not None)
    del res, sd
    gc.collect()
    return bundle, probe_int_ok, org_unt


def _s_arrays_via_eng(sd: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    eng = build_engine_from_org_sd(sd, device="cpu")
    reg = eng.reg
    sa_idx = int(reg.e_idx("s_ampa"))
    sn_idx = int(reg.e_idx("s_nmda"))
    sg_idx = int(reg.e_idx("s_gaba"))
    ec_cpu = eng.state.edge_ch[0].detach().cpu()
    src = _np_i64(eng.topo.edge_src)
    dst = _np_i64(eng.topo.edge_dst)
    sa_np = ec_cpu[:, sa_idx].numpy().astype(np.float64)
    sa_t = ec_cpu[:, sa_idx].clone()
    sn_t = ec_cpu[:, sn_idx].clone()
    sg_t = ec_cpu[:, sg_idx].clone()
    del eng
    return src, dst, sa_np, sa_t, sn_t, sg_t, sa_idx


def _compute_pre_imm_end_acct(
    sd_pre: dict[str, Any],
    sd_imm: dict[str, Any],
    sd_end: dict[str, Any],
    lost_keys: list[int],
    o_ids: np.ndarray,
    n: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    src_pre, dst_pre, sa_pre, _, _, _, _ = _s_arrays_via_eng(sd_pre)
    src_imm, dst_imm, sa_imm, _, _, _, _ = _s_arrays_via_eng(sd_imm)
    src_end, dst_end, sa_end, _, _, _, _ = _s_arrays_via_eng(sd_end)
    o_mask = np.zeros(int(n), dtype=bool)
    o_mask[np.asarray(o_ids, dtype=np.int64)] = True
    L = np.asarray(lost_keys, dtype=np.int64)
    a_all = s_ampa_partition_accounting(src_pre, dst_pre, sa_pre, src_imm, dst_imm, sa_imm, src_end, dst_end, sa_end, L, int(n), None, "all_edges")
    a_sc = s_ampa_partition_accounting(src_pre, dst_pre, sa_pre, src_imm, dst_imm, sa_imm, src_end, dst_end, sa_end, L, int(n), o_mask, "into_O")
    return a_all, a_sc


def _recovery_window_counters(org: Any) -> dict[str, Any]:
    return {
        "counters": organism_event_counters(org),
        "pc_cum": {str(k): int(v) for k, v in org.cumulative_pruned_by_cause.items()},
        "bc_cum": {str(k): int(v) for k, v in org.cumulative_born_by_cause.items()},
    }


def _window_cause_summary(org: Any, start_w: dict[str, Any]) -> dict[str, Any]:
    end_c = organism_event_counters(org)
    st_c = start_w["counters"]
    d_pr_total = int(end_c["synapses_pruned_total"]) - int(st_c["synapses_pruned_total"])
    d_bc_total = int(end_c["synapses_created_total"]) - int(st_c["synapses_created_total"])
    pc_end = {str(k): int(v) for k, v in org.cumulative_pruned_by_cause.items()}
    bc_end = {str(k): int(v) for k, v in org.cumulative_born_by_cause.items()}
    pc0 = start_w["pc_cum"]
    bc0 = start_w["bc_cum"]
    d_pc = {str(k): int(pc_end.get(k, 0) - pc0.get(k, 0)) for k in sorted(set(pc_end) | set(pc0))}
    d_bc = {str(k): int(bc_end.get(k, 0) - bc0.get(k, 0)) for k in sorted(set(bc_end) | set(bc0))}
    sum_d_pc = int(sum(d_pc.values()))
    sum_d_bc = int(sum(d_bc.values()))
    op_pr = int(sum(d_pc.get(c, 0) for c in PRUNE_CAUSES))
    op_bc = int(sum(d_bc.get(c, 0) for c in BIRTH_CAUSES))
    ext_cut = int(sum(v for k, v in d_pc.items() if k not in PRUNE_CAUSES))
    return {
        "operator_prunes_window": op_pr,
        "operator_births_window": op_bc,
        "external_cut_prunes_window_during_recovery": ext_cut,
        "d_pruned_by_cause_window": d_pc,
        "d_born_by_cause_window": d_bc,
        "window_cause_sums_identity_ok": bool(sum_d_pc == d_pr_total and sum_d_bc == d_bc_total and op_pr + ext_cut == sum_d_pc and ext_cut == 0),
        "cumulative_lesion_cut_prunes_total_on_org": int(pc_end.get("prune_lesion_cut", 0)),
    }


def _count_lines_local(p: Path) -> int:
    if not p.exists():
        return 0
    with open(p, "rb") as f:
        return sum(1 for _ in f)


def run_target_probe_bundle_on_bare(
    eng: Any,
    seed: int,
    c_A: int,
    c_B: int,
    n_trials: int,
    n_fit_trials: int,
    with_b: bool,
) -> dict[str, Any]:
    eng.plasticity_enabled = False
    eng.rule.set_frozen(True)
    pr = probe_a3d_frozen_clone(
        eng,
        n_trials=int(n_trials),
        stream_seed=777,
        n_fit_trials=int(n_fit_trials),
        fit_stream_seed=778,
        probe_c_plus_override=int(c_A),
        probe_cue_set_override=0,
        phase_origin_tick=None,
        ind_stream_seed=int(ind_probe_stream_seed(int(seed))),
        ind_n_trials=int(n_trials),
        probe_mode_override="cue_response",
    )
    b777 = None
    if with_b:
        b777 = run_stream_on_frozen_clone(
            eng, n_trials=int(n_trials), stream_seed=777, probe_c_plus_override=int(c_B), probe_cue_set_override=1,
            phase_origin_tick=None, n_bins=6, probe_mode_override="cue_response",
        )
    bundle = lesion_probe_bundle_from_ridge(pr, b777)
    return {"bundle": bundle, "probe_int_ok": bool(bundle["nonfinite_ok"] and bundle["weights_frozen_bitwise"] and bundle["canonical_unchanged_all"])}


def _run_recovery_segments_and_probe(
    org: Any,
    job: dict[str, Any],
    with_b_indices: set[int],
) -> tuple[list[dict[str, Any]], list[str], bool, bool]:
    T_rec = int(job["T_recovery_ticks"])
    cp_ticks = [int(x) for x in job["checkpoint_recovery_ticks"]]
    seg_bounds = [0] + cp_ticks
    seg_ticks = [seg_bounds[i + 1] - seg_bounds[i] for i in range(len(seg_bounds) - 1)]
    if sum(seg_ticks) != T_rec or any(n <= 0 for n in seg_ticks):
        raise ValueError("checkpoint_recovery_ticks must be strictly increasing positive within T_recovery_ticks")

    caps = dict(job["caps"])
    stc = dict(job["stc_dict"])
    positions_start = org.engine.topo.positions.detach().clone()
    checkpoints: list[dict[str, Any]] = []
    m_shas: list[str] = []
    m_exact_all = True
    monotonic_ok = True
    tick0 = int(org.tick)
    prev_tick = int(org.tick)
    prev_lstep = int(org.lifetime_step)

    for i, seg_n in enumerate(seg_ticks):
        m_step = step_branch_collect_m_env(org, int(seg_n), nonfinite_check_interval=200)
        m_shas.append(str(m_step["m_env_live_sha256"]))
        m_exact_all = bool(m_exact_all and m_step["m_env_schedule_exact_match"] and not m_step["diverged_midway"])
        elapsed_exp = int(sum(seg_ticks[: i + 1]))
        if int(org.tick) != tick0 + elapsed_exp or (int(org.tick) <= prev_tick) or (int(org.lifetime_step) <= prev_lstep):
            monotonic_ok = False
        prev_tick = int(org.tick)
        prev_lstep = int(org.lifetime_step)

        org_phys_before_sd = full_physics_sha256(org)
        sd_cp = org.state_dict()
        org_phys_after_sd = full_physics_sha256(org)
        eng_c = build_engine_from_org_sd(sd_cp, device="cpu")
        sa_eng_idx = eng_c.reg.e_idx("s_ampa")
        sa_before_cp = eng_c.state.edge_ch[:, :, sa_eng_idx].detach().clone()
        b = run_target_probe_bundle_on_bare(eng_c, int(job["seed"]), int(job["c_A"]), int(job["c_B"]), int(job["n_trials"]), int(job["n_fit_trials"]), (i in with_b_indices))
        eng_unt = bool(torch.equal(sa_before_cp, eng_c.state.edge_ch[:, :, sa_eng_idx].detach()))
        del eng_c
        org_phys_after_probe = full_physics_sha256(org)
        org_unt = bool(org_phys_before_sd == org_phys_after_sd == org_phys_after_probe)
        win_inv = _window_graph_invariants(org, caps, stc)
        checkpoints.append(
            {
                "checkpoint_index": int(i),
                "recovery_ticks_elapsed": int(elapsed_exp),
                "tick": int(org.tick),
                "lifetime_step": int(org.lifetime_step),
                "bundle": b["bundle"],
                "org_physics_sha_unchanged_by_probe": bool(org_unt and eng_unt and b["probe_int_ok"]),
                "nonfinite_ok": bool(org.check_nonfinite() and b["bundle"]["nonfinite_ok"]),
                "graph_invariants_all_ok": bool(all(bool(v) for v in win_inv.values())),
                "graph_invariant_failures": [k for k, v in win_inv.items() if not bool(v)],
                "spatial_index_rebuild_count": int(org.spatial.rebuild_count),
                "positions_unchanged_at_checkpoint": bool(torch.equal(positions_start, org.engine.topo.positions)),
            }
        )
        del sd_cp
        if bool(org.diverged):
            break
    return checkpoints, m_shas, m_exact_all, monotonic_ok


def _common_diet_fields(org: Any) -> dict[str, Any]:
    return {
        "rule_parameters_count": int(len(list(org.rule.parameters()))),
        "K_latent": int(org.mc_cfg.input_diet.K_latent),
        "mechanisms_all_false": bool(all(v is False for v in vars(org.mc_cfg.mechanisms).values())),
        "e_modules_imported_count": int(e_modules_imported_count()),
        "bptt_horizon_ms": 0.0,
        **IN_SILICO_TAG,
    }


def worker_step6_canonical_life(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    cls = str(job["lesion_class"])
    seed = int(job["seed"])
    case_id = f"{cls}__s{seed}"
    row: dict[str, Any] = {
        "worker_kind": "s6_canonical_life",
        "lesion_class": cls,
        "seed": seed,
        "case_id": case_id,
        "code_version": str(code_version()),
        "bptt_horizon_ms": 0.0,
        **IN_SILICO_TAG,
    }
    org = None
    try:
        snap_p = Path(job["snapshot_path"])
        if sha256_file(snap_p) != str(job["expected_snapshot_file_sha256"]):
            raise RuntimeError("pre-lesion snapshot file SHA mismatch in canonical worker")
        org = open_branch_organism(snap_p, job["work_root"], case_id, arm_condition="weight_plus_structure", enable_logging=True, record_major=True, clean_log_dir=True)
        lg_start_counters = organism_event_counters(org)
        init_phys_sha_state = _init_phys_state_sha(org.engine.state)
        positions_start = org.engine.topo.positions.detach().clone()
        alive_start = np.asarray(org.alive_mask, dtype=bool).copy()
        tick_b = int(org.tick)
        lstep_b = int(org.lifetime_step)
        sd_pre = org.state_dict()

        pre_b, pre_int_ok, pre_org_unt = run_target_probe_bundle(org, seed, int(job["c_A"]), int(job["c_B"]), str(job.get("variant", "fallback_routing")), int(job["n_trials"]), int(job["n_fit_trials"]), with_b=True)

        cut_res = cut_pair_keys_on_org(
            org, job["lesion_keys"], "prune_lesion_cut", cls, "canonical_nonreset",
            Path(job["work_root"]) / case_id / "lesion_cut_audit.jsonl",
        )
        tick_imm = int(org.tick)
        lstep_imm = int(org.lifetime_step)
        imm_phys_sha = full_physics_sha256(org)
        sd_imm = org.state_dict()
        imm_ckpt_path = Path(job["work_root"]) / case_id / "imm_state.pt"
        imm_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint_file(sd_imm, str(imm_ckpt_path))
        imm_ckpt_file_sha = sha256_file(imm_ckpt_path)

        imm_b, imm_int_ok, imm_org_unt = run_target_probe_bundle(org, seed, int(job["c_A"]), int(job["c_B"]), str(job.get("variant", "fallback_routing")), int(job["n_trials"]), int(job["n_fit_trials"]), with_b=True)
        imm_sha_after_probe = full_physics_sha256(org)
        acute_integrity = bool(imm_int_ok and imm_org_unt and imm_sha_after_probe == imm_phys_sha)

        # Fixed recovery task on canonical organism WITHOUT restoring any checkpoint and disabling controller:
        set_fixed_recovery_task(org, mode=str(job["recovery_task"].get("mode", "cue_response")), cue_set=int(job["recovery_task"].get("cue_set", 0)), c_plus=int(job["recovery_task"]["c_plus"]))
        rec_win_start = _recovery_window_counters(org)
        checkpoints, m_shas, m_exact_all, seg_mono_ok = _run_recovery_segments_and_probe(
            org, job, with_b_indices={len(job["checkpoint_recovery_ticks"]) - 1},
        )

        end_full_phys_sha = full_physics_sha256(org)
        sd_end = org.state_dict()
        end_ckpt_path = Path(job["work_root"]) / case_id / "canonical_end_state.pt"
        save_checkpoint_file(sd_end, str(end_ckpt_path))
        end_ckpt_sha = sha256_file(end_ckpt_path)

        o_ids = np.asarray(org.task.readout_ids, dtype=np.int64)
        n_cells = int(org.N)
        acct_all, acct_sc = _compute_pre_imm_end_acct(sd_pre, sd_imm, sd_end, [int(x) for x in job["lesion_keys"]], o_ids, n_cells)
        w_sum = _window_cause_summary(org, rec_win_start)
        lg_stats = logger_branch_stats(org, lg_start_counters)

        life_mono = bool(
            seg_mono_ok
            and tick_b == int(job["expected_tick_at_lesion"])
            and tick_imm == tick_b
            and lstep_b == tick_b and lstep_imm == tick_imm
            and int(org.tick) == tick_imm + int(job["T_recovery_ticks"])
            and int(org.lifetime_step) == lstep_imm + int(job["T_recovery_ticks"])
            and [int(c["tick"]) for c in checkpoints] == sorted(int(c["tick"]) for c in checkpoints)
        )
        audit_path = Path(job["work_root"]) / case_id / "lesion_cut_audit.jsonl"
        n_audit_lines = _count_lines_local(audit_path)

        row.update(
            {
                "ok": True,
                "error": None,
                **_common_diet_fields(org),
                "init_phys_state_sha_before_lesion": init_phys_sha_state,
                "snapshot_file_sha_verified": True,
                "pre_bundle": pre_b,
                "imm_bundle": imm_b,
                "pre_probe_integrity_ok": bool(pre_int_ok and pre_org_unt),
                "acute_probe_integrity_ok": bool(acute_integrity),
                "tick_before_lesion": tick_b,
                "tick_after_lesion_imm": tick_imm,
                "tick_end": int(org.tick),
                "lifetime_step_start": lstep_b,
                "lifetime_step_end": int(org.lifetime_step),
                "E_before_lesion": int(cut_res["E_before"]),
                "E_after_lesion_imm": int(cut_res["E_after"]),
                "lesion_cut": {**cut_res, "n_cut_expected_global": int(job["n_cut_expected_global"]), "audit_jsonl_path": str(audit_path), "audit_jsonl_line_count": int(n_audit_lines)},
                "lesion_keys_sorted_sha256": sha256_int64_sorted(np.asarray(job["lesion_keys"], dtype=np.int64)),
                "lesion_cut_audit_count_matches_n_cut": bool(n_audit_lines == int(cut_res["n_cut"]) and int(cut_res["n_cut"]) == int(job["n_cut_expected_global"])),
                "lesion_cut_prunes_total_on_org_equals_n_cut": bool(w_sum["cumulative_lesion_cut_prunes_total_on_org"] == int(job["n_cut_expected_global"])),
                "positions_unchanged_over_entire_canonical": bool(torch.equal(positions_start, org.engine.topo.positions) and all(c["positions_unchanged_at_checkpoint"] for c in checkpoints)),
                "alive_mask_unchanged_by_synaptic_lesion": bool(np.array_equal(alive_start, np.asarray(org.alive_mask, dtype=bool))),
                "anatomical_cell_regrowth": 0,
                "lifetime_strictly_monotonic_no_restore": life_mono,
                "canonical_clock_never_rolled_back": bool(int(org.tick) >= tick_imm and all(int(checkpoints[i]["tick"]) < int(checkpoints[i + 1]["tick"]) for i in range(len(checkpoints) - 1)) and int(checkpoints[0]["tick"]) > tick_imm) if checkpoints else False,
                "n_checkpoint_restores_during_canonical": 0,
                "curriculum_controller_disabled_during_canonical_recovery": bool(org.curriculum_controller is None),
                "curriculum_controller_disabled_during_recovery": bool(org.curriculum_controller is None),
                "plasticity_flag_matches_arm": bool(org.plasticity_enabled is True),
                "structural_flag_matches_arm": bool(org.structural_enabled is True),
                "m_env_segment_shas": m_shas,
                "m_env_all_segments_match_pure_schedule": bool(m_exact_all and len(checkpoints) == len(job["checkpoint_recovery_ticks"])),
                "checkpoints": checkpoints,
                "end_full_physics_sha256": end_full_phys_sha,
                "imm_full_physics_sha256": imm_phys_sha,
                "imm_ckpt_path": str(imm_ckpt_path.resolve()),
                "imm_ckpt_file_sha256": imm_ckpt_file_sha,
                "canonical_end_ckpt_path": str(end_ckpt_path.resolve()),
                "canonical_end_ckpt_file_sha256": end_ckpt_sha,
                "acct_pre_imm_end_all": acct_all,
                "acct_pre_imm_end_scope": acct_sc,
                **w_sum,
                "logger_stats": lg_stats,
                "spatial_index_rebuild_count_end": int(org.spatial.rebuild_count),
                "nonfinite_ok_end": bool(org.check_nonfinite()),
                "wall_time_sec": float(time.time() - t0),
            }
        )
    except Exception as exc:
        row.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]})
    finally:
        if org is not None:
            try:
                org.close_logs()
            except Exception:
                pass
            del org
        gc.collect()
    return row


def worker_step6_recovery_branch(job: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    cls = str(job["lesion_class"])
    seed = int(job["seed"])
    ra = str(job["recovery_arm"])
    case_id = f"{cls}__s{seed}"
    branch_id = f"{case_id}__branch_{ra}"
    row: dict[str, Any] = {
        "worker_kind": "s6_recovery_branch",
        "lesion_class": cls,
        "seed": seed,
        "recovery_arm": ra,
        "case_id": case_id,
        "branch_id": branch_id,
        "code_version": str(code_version()),
        "bptt_horizon_ms": 0.0,
        **IN_SILICO_TAG,
    }
    org = None
    try:
        imm_p = Path(job["imm_ckpt_path"])
        imm_file_sha_now = sha256_file(imm_p)
        sha_ok = bool(imm_file_sha_now == str(job["expected_imm_ckpt_file_sha256"]))
        org = open_branch_organism(imm_p, job["work_root"], branch_id, arm_condition=ra, enable_logging=True, record_major=True, clean_log_dir=True)
        loaded_imm_phys_sha = full_physics_sha256(org)
        loaded_phys_matches = bool(loaded_imm_phys_sha == str(job["expected_imm_full_physics_sha256"]))

        lg_start_counters = organism_event_counters(org)
        positions_imm = org.engine.topo.positions.detach().clone()
        alive_imm = np.asarray(org.alive_mask, dtype=bool).copy()
        tick_imm = int(org.tick)
        lstep_imm = int(org.lifetime_step)
        sd_imm_at_start = org.state_dict()

        set_fixed_recovery_task(org, mode=str(job["recovery_task"].get("mode", "cue_response")), cue_set=int(job["recovery_task"].get("cue_set", 0)), c_plus=int(job["recovery_task"]["c_plus"]))
        rec_win_start = _recovery_window_counters(org)
        checkpoints, m_shas, m_exact_all, seg_mono_ok = _run_recovery_segments_and_probe(
            org, job, with_b_indices={len(job["checkpoint_recovery_ticks"]) - 1},
        )

        end_full_phys_sha = full_physics_sha256(org)
        sd_end = org.state_dict()
        sd_pre = load_checkpoint_file(str(job["pre_snapshot_path"]), map_location="cpu")
        n_cells = int(org.N)
        o_ids = np.asarray(org.task.readout_ids, dtype=np.int64)
        acct_all, acct_sc = _compute_pre_imm_end_acct(sd_pre, sd_imm_at_start, sd_end, [int(x) for x in job["lesion_keys"]], o_ids, n_cells)

        # Weight & edge bitwise fixed checks on no_learning (compute on all arms for reporting):
        _, _, _, sa_t_imm, sn_t_imm, sg_t_imm, sa_idx = _s_arrays_via_eng(sd_imm_at_start)
        _, _, _, sa_t_end, sn_t_end, sg_t_end, _ = _s_arrays_via_eng(sd_end)
        t_imm = sd_imm_at_start["engine_sd"]["state"]["topology"]
        t_end = sd_end["engine_sd"]["state"]["topology"]
        src_imm_t = t_imm["edge_src"].detach().cpu() if isinstance(t_imm["edge_src"], torch.Tensor) else torch.as_tensor(t_imm["edge_src"])
        dst_imm_t = t_imm["edge_dst"].detach().cpu() if isinstance(t_imm["edge_dst"], torch.Tensor) else torch.as_tensor(t_imm["edge_dst"])
        src_end_t = t_end["edge_src"].detach().cpu() if isinstance(t_end["edge_src"], torch.Tensor) else torch.as_tensor(t_end["edge_src"])
        dst_end_t = t_end["edge_dst"].detach().cpu() if isinstance(t_end["edge_dst"], torch.Tensor) else torch.as_tensor(t_end["edge_dst"])

        w_bit_fixed = bool(torch.equal(sa_t_imm, sa_t_end) and torch.equal(sn_t_imm, sn_t_end) and torch.equal(sg_t_imm, sg_t_end))
        e_bit_fixed = bool(torch.equal(src_imm_t, src_end_t) and torch.equal(dst_imm_t, dst_end_t))
        w_sum = _window_cause_summary(org, rec_win_start)
        lg_stats = logger_branch_stats(org, lg_start_counters)

        life_mono = bool(
            seg_mono_ok
            and tick_imm == int(job["expected_tick_at_lesion"])
            and int(org.tick) == tick_imm + int(job["T_recovery_ticks"])
            and int(org.lifetime_step) == lstep_imm + int(job["T_recovery_ticks"])
        )

        row.update(
            {
                "ok": True,
                "error": None,
                **_common_diet_fields(org),
                "input_imm_ckpt_sha_ok": sha_ok,
                "loaded_imm_physics_sha_matches_canonical_imm": loaded_phys_matches,
                "loaded_imm_full_physics_sha256": loaded_imm_phys_sha,
                "lesion_keys_sorted_sha256": sha256_int64_sorted(np.asarray(job["lesion_keys"], dtype=np.int64)),
                "tick_at_imm": tick_imm,
                "tick_end": int(org.tick),
                "lifetime_step_start": lstep_imm,
                "lifetime_step_end": int(org.lifetime_step),
                "lifetime_strictly_monotonic_no_restore": life_mono,
                "plasticity_flag_matches_arm": bool(org.plasticity_enabled == (ra != "no_learning")),
                "structural_flag_matches_arm": bool(org.structural_enabled == (ra in ("weight_plus_structure", "episodic_reset"))),
                "curriculum_controller_disabled_during_recovery": bool(org.curriculum_controller is None),
                "m_env_segment_shas": m_shas,
                "m_env_all_segments_match_pure_schedule": bool(m_exact_all and len(checkpoints) == len(job["checkpoint_recovery_ticks"])),
                "checkpoints": checkpoints,
                "end_full_physics_sha256": end_full_phys_sha,
                "weights_bitwise_unchanged_imm_to_end": w_bit_fixed,
                "edges_src_dst_bitwise_unchanged_imm_to_end": e_bit_fixed,
                "positions_unchanged_imm_to_end": bool(torch.equal(positions_imm, org.engine.topo.positions)),
                "alive_mask_unchanged_imm_to_end": bool(np.array_equal(alive_imm, np.asarray(org.alive_mask, dtype=bool))),
                "anatomical_cell_regrowth": 0,
                "acct_pre_imm_end_all": acct_all,
                "acct_pre_imm_end_scope": acct_sc,
                **w_sum,
                "logger_stats": lg_stats,
                "spatial_index_rebuild_count_end": int(org.spatial.rebuild_count),
                "nonfinite_ok_end": bool(org.check_nonfinite()),
                "wall_time_sec": float(time.time() - t0),
            }
        )
    except Exception as exc:
        row.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]})
    finally:
        if org is not None:
            try:
                org.close_logs()
            except Exception:
                pass
            del org
        gc.collect()
    return row


def worker_step6_dispatch(job: dict[str, Any]) -> dict[str, Any]:
    kind = str(job.get("worker_kind", ""))
    try:
        if kind == "s6_canonical_life":
            return worker_step6_canonical_life(job)
        if kind == "s6_recovery_branch":
            return worker_step6_recovery_branch(job)
        if kind == "s6_calib_pre_life":
            return worker_step6_calib_pre_life(job)
        if kind == "s6_calib_lesion":
            return worker_step6_calib_lesion_one(job)
        return {"ok": False, "error": f"unknown Step 6 worker_kind {kind!r}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:]}



def worker_step6_calib_pre_life(job: dict[str, Any]) -> dict[str, Any]:
    """Calib-seed-only pre-lesion life to t=57,600 under locked Step 4 curriculum (weight_plus_structure)."""
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    seed = int(job["seed"])
    org = None
    try:
        sd_init = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
        org = A3DOrganism.from_state_dict(sd_init, enable_logging=False, device="cpu")
        set_step4_arm(org, dict(job["spec_params"]), "weight_plus_structure")
        org.record_life_trial_rates = False
        org.step_ticks(int(job["T_life_ticks"]))
        fin = bool(org.check_nonfinite() and not org.diverged)
        sd_late = org.state_dict()
        out_p = Path(job["out_calib_late_path"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint_file(sd_late, str(out_p))
        fsha = sha256_file(out_p)
        info = {
            "ok": True,
            "error": None,
            "worker_kind": "s6_calib_pre_life",
            "seed": seed,
            "calib_late_path": str(out_p.resolve()),
            "file_sha256": fsha,
            "tick_end": int(org.tick),
            "lifetime_step_end": int(org.lifetime_step),
            "expected_tick_end": int(job["expected_tick_end"]),
            "nonfinite_ok": fin,
            "stage_transitions": int(org.curriculum_stage_transitions),
            "curriculum_stage_index": int(org.curriculum_stage_index),
            "code_version": str(code_version()),
            "wall_time_sec": float(time.time() - t0),
            "bptt_horizon_ms": 0.0,
        }
        org.close_logs()
        return info
    except Exception as exc:
        return {
            "ok": False, "worker_kind": "s6_calib_pre_life", "seed": seed,
            "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:],
            "code_version": str(code_version()),
        }
    finally:
        if org is not None:
            try:
                org.close_logs()
            except Exception:
                pass
            del org
        gc.collect()


def worker_step6_calib_lesion_one(job: dict[str, Any]) -> dict[str, Any]:
    """Calib-only one lesion class acute pre/imm probe pair on cached calib late state (0 recovery life ticks)."""
    t0 = time.time()
    _setup_worker(int(job.get("num_threads", 1)))
    seed = int(job["seed"])
    cls = str(job["lesion_class"])
    org = None
    try:
        cal_p = Path(job["calib_late_path"])
        if sha256_file(cal_p) != str(job["expected_calib_late_file_sha256"]):
            raise RuntimeError("calib late state file SHA mismatch")
        org = open_branch_organism(
            cal_p, job["work_root"], f"calib_{cls}_s{seed}",
            arm_condition="weight_plus_structure", enable_logging=False, record_major=False, clean_log_dir=True,
        )
        pre_b, pre_ok, pre_unt = run_target_probe_bundle(
            org, seed, int(job["c_A"]), int(job["c_B"]), str(job.get("variant", "fallback_routing")),
            int(job.get("n_trials", 24)), int(job.get("n_fit_trials", 24)), with_b=False,
        )
        cut_res = cut_pair_keys_on_org(
            org, job["lesion_keys"], "prune_lesion_cut", cls, "calib_acute_only",
            Path(job["work_root"]) / f"calib_{cls}_s{seed}" / "cut_audit.jsonl",
        )
        imm_b, imm_ok, imm_unt = run_target_probe_bundle(
            org, seed, int(job["c_A"]), int(job["c_B"]), str(job.get("variant", "fallback_routing")),
            int(job.get("n_trials", 24)), int(job.get("n_fit_trials", 24)), with_b=False,
        )
        row = {
            "ok": True,
            "error": None,
            "worker_kind": "s6_calib_lesion",
            "seed": seed,
            "lesion_class": cls,
            "is_official": False,
            "calib_artifact_row": True,
            "comparison_type": "in_silico_model_reliance_only",
            "biological_claim_ceiling": "algorithmic_level_only",
            "pre_bundle": pre_b,
            "imm_bundle": imm_b,
            "probe_and_physics_integrity_ok": bool(pre_ok and pre_unt and imm_ok and imm_unt),
            "n_cut": int(cut_res["n_cut"]),
            "E_before_lesion": int(cut_res["E_before"]),
            "E_after_lesion_imm": int(cut_res["E_after"]),
            "pool_size_for_class": int(job["pool_size_for_class"]),
            "n_cut_candidate_infeasible": bool(job.get("n_cut_candidate_infeasible", False)),
            "code_version": str(code_version()),
            "wall_time_sec": float(time.time() - t0),
            "bptt_horizon_ms": 0.0,
        }
        return row
    except Exception as exc:
        return {
            "ok": False, "worker_kind": "s6_calib_lesion", "seed": seed, "lesion_class": cls,
            "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-4000:],
            "code_version": str(code_version()),
        }
    finally:
        if org is not None:
            try:
                org.close_logs()
            except Exception:
                pass
            del org
        gc.collect()
