"""Functional-only meta trainer (from random init until convergence) for OF track on frozen P0.

Uses UNCHANGED rollout_window, functional_objective_loss (segment_rate bin_ids branch), tbptt_detach
(between sub-windows ONLY), MicrocircuitEngine, and strict E-strict LearnedRule (exact 5 input groups,
validate_strict_e_cfg_dict). Loss is functional objective ONLY: zero teacher tensors or transition targets.
Checkpoint selection for life is final_sd uniformly (never min-of-noisy-val best_val_sd, never life metrics).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import cpu_clone_tree, save_checkpoint_file
from ncalive_brain.microcircuit import eng, eng_func
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import balanced_contingency_seeds_ladder, build_ladder_topology
from ncalive_brain.microcircuit.meta import functional_objective_loss, rollout_window, tbptt_detach
from ncalive_brain.microcircuit.of_life import build_of_life_init_snapshot, eval_of_trained_seed_worker
from ncalive_brain.microcircuit.of_task import (
    OF_C_LO_BLANK,
    OF_FRESH_SCI_SEEDS,
    OF_M_NORM_HZ,
    OF_M_SCALE_BLANK,
    OF_OLD_RESERVED_UNTOUCHED_SEEDS,
    OF_Q_EMA_ALPHA,
    OF_Q_EMA_INIT_HZ,
    OF_RETIRED_SCI_CANDIDATE_SEEDS,
    OF_R_TARGET_HI_HZ,
    OF_R_TARGET_LO_HZ,
    OF_RUNG,
    OF_SHUF_MAG_PROBS,
    OF_TARGET_BLOCK_TRIALS,
    OF_TGT_HIGH_HZ,
    OF_TGT_LOW_HZ,
    build_of_cfg_dict,
    make_of_engine,
    of_config_sha256,
)
from ncalive_brain.microcircuit.pool_context import boost_self
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.rng import RngBundle

OF_FUNC_TRAIN_SIGNAL = (
    "functional_objective_segment_rate_MSE_hz2 on pre-outcome Q readout segment mean rate over target-block "
    "groups of [15,40) ms ro windows (per-tick target is block R_target in {40,120} Hz on y_target==1 active-cue "
    "ticks and tgt_low_hz 0 Hz on y_target==0 blank-cue ticks; bin_ids group ro ticks by target block) plus "
    "w_rate hinge on population mean rate outside [0.5, 60] Hz plus w_energy mean(strength^2); environment "
    "feedback M_env is signed post-readout smoothed rate error (R_target - Q_ema)/m_norm_hz on active trials "
    "and residual calcium baseline error on blank trials, delivered at [40,55) ms and reaching plasticity "
    "only through mod_env input; f_theta frozen in life; functional objective only"
)

assert "teacher" not in OF_FUNC_TRAIN_SIGNAL.lower() and "distill" not in OF_FUNC_TRAIN_SIGNAL.lower()


def official_of_meta_hp(num_threads: int = 1) -> dict[str, Any]:
    hp = dict(eng_func.official_meta_hp(num_threads=num_threads))
    hp["val_seed_base"] = 3400
    hp["tgt_high_hz"] = OF_TGT_HIGH_HZ  # 100.0 mean block target reference (active target is block schedule)
    hp["tgt_low_hz"] = OF_TGT_LOW_HZ
    hp["ckpt_subdir"] = "of_func"
    assert hp["min_updates"] == 300 and hp["max_updates"] == 2500 and hp["eval_every"] == 25
    return hp


def build_of_e_cfg_for_meta(
    meta_seed: int,
    hp: dict[str, Any],
) -> dict[str, Any]:
    cd = build_of_cfg_dict(
        int(meta_seed),
        "E-strict",
        r_lo=float(hp.get("of_r_target_lo_hz", OF_R_TARGET_LO_HZ)),
        r_hi=float(hp.get("of_r_target_hi_hz", OF_R_TARGET_HI_HZ)),
        target_block_trials=int(hp.get("of_target_block_trials", OF_TARGET_BLOCK_TRIALS)),
        m_norm_hz=float(hp.get("of_m_norm_hz", OF_M_NORM_HZ)),
        c_lo_blank=float(hp.get("of_c_lo_blank", OF_C_LO_BLANK)),
        m_scale_blank=float(hp.get("of_m_scale_blank", OF_M_SCALE_BLANK)),
        shuf_mag_probs=hp.get("of_shuf_mag_probs", OF_SHUF_MAG_PROBS),
        q_ema_alpha=float(hp.get("of_q_ema_alpha", OF_Q_EMA_ALPHA)),
        q_ema_init_hz=float(hp.get("of_q_ema_init_hz", OF_Q_EMA_INIT_HZ)),
        mod_env_scale=float(hp.get("mod_env_scale", 1.0)),
        tau_min_ms=float(hp.get("tau_min_ms", 25.0)),
        tau_max_ms=float(hp.get("tau_max_ms", 250.0)),
        latent_tau_prior=str(hp.get("latent_tau_prior", "log_spaced")),
        edge_init_out_std=float(hp.get("edge_init_out_std", 0.02)),
    )
    validate_strict_e_cfg_dict(cd)
    assert int(cd["input_diet"]["K_latent"]) == 8
    assert all(bool(v) is False for v in cd["mechanisms"].values())
    return cd


def fresh_of_episode(
    eng_m: MicrocircuitEngine,
    cfg: MicrocircuitConfig,
    rng_base: int,
    stream_list: list[int],
    cont_list: list[int],
) -> Any:
    from ncalive_brain.microcircuit.of_task import OutcomeFeedbackTask

    s_rng = RngBundle(int(rng_base))
    B = int(eng_m.B)
    st = MicrocircuitState(cfg, eng_m.reg, eng_m.topo, B, eng_m.device, eng_m.dtype, s_rng, init_tick=0)
    eng_m.state = st
    eng_m.rng_bg = RngBundle(int(rng_base) + 11)
    eng_m.rng_release = RngBundle(int(rng_base) + 22)
    eng_m.rng_state_init = s_rng
    eng_m.stim_buffer = torch.zeros((B, eng_m.N), device=eng_m.device, dtype=eng_m.dtype)
    eng_m.rule.sync_tau_to_state(eng_m.state)
    task = OutcomeFeedbackTask(
        cfg.task, float(cfg.plant.dt_ms), OF_RUNG, eng_m.topo.positions,
        torch.tensor(eng_m.topo.phenotype_cell["is_exc"], dtype=torch.float32, device=eng_m.device),
        stream_seed=int(stream_list[0]), subset_seed=int(rng_base) % 100000,
        phase_origin_tick=0, reversible=False,
        stream_seeds=[int(s) for s in stream_list],
        contingency_seeds=[int(c) for c in cont_list], contingency_seed=int(cont_list[0]),
    )
    eng_m.set_task(task)
    eng_m.plasticity_enabled = True
    eng_m.modulator_gain = 1.0
    return task


def objective_alignment_precondition_of(
    tgt_high_hz: float = OF_TGT_HIGH_HZ,
    tgt_low_hz: float = OF_TGT_LOW_HZ,
    val_trials: int = 16,
    r_lo: float = OF_R_TARGET_LO_HZ,
    r_hi: float = OF_R_TARGET_HI_HZ,
    target_block_trials: int = OF_TARGET_BLOCK_TRIALS,
    m_norm_hz: float = OF_M_NORM_HZ,
) -> dict[str, Any]:
    """Pre-declared objective-alignment precondition on B=32 dev organisms with fixed post-life A weights on OF block task.

    Reference active target for matching checks is mean block target tgt_high_hz (`0.5*(r_lo+r_hi)` default
    `100 Hz`); loss_task itself uses exact per-trial block target `th` returned by `loss_target_rate_hz_and_bins`.
    Also verifies exact feedback identity M_env_active * m_norm_hz == th_active - Q_obs_ro_hz on active trials.
    """
    B32 = 32
    topo = build_ladder_topology(OF_RUNG)
    cd_a = build_of_cfg_dict(3120, "A", r_lo=r_lo, r_hi=r_hi, target_block_trials=target_block_trials, m_norm_hz=m_norm_hz)
    cd_e = build_of_cfg_dict(3120, "E-strict", r_lo=r_lo, r_hi=r_hi, target_block_trials=target_block_trials, m_norm_hz=m_norm_hz)
    c_a = MicrocircuitConfig.from_dict(cd_a)
    c_e = MicrocircuitConfig.from_dict(cd_e)
    ea = make_of_engine(c_a, B=B32, topology=topo)
    ee = make_of_engine(c_e, B=B32, topology=topo)
    streams32 = [3120 * 131 + b * 17 for b in range(B32)]
    cs32 = balanced_contingency_seeds_ladder(OF_RUNG, B32, 999, fixed_c_plus=0)
    period_ticks = int(round(float(c_e.task.period_ms) / float(c_e.plant.dt_ms)))
    T = int(val_trials) * period_ticks

    def fresh(e_obj: MicrocircuitEngine, c_obj: MicrocircuitConfig, plast: bool) -> None:
        from ncalive_brain.microcircuit.of_task import OutcomeFeedbackTask
        is_exc = torch.tensor(topo.phenotype_cell["is_exc"], dtype=torch.float32)
        t = OutcomeFeedbackTask(
            c_obj.task, float(c_obj.plant.dt_ms), OF_RUNG, topo.positions, is_exc,
            stream_seed=streams32[0], stream_seeds=list(streams32), contingency_seeds=list(cs32),
            contingency_seed=cs32[0], phase_origin_tick=0, reversible=False,
        )
        e_obj.set_task(t)
        eng.reset_engine_state_fresh(e_obj, B32, 3120)
        e_obj.plasticity_enabled = bool(plast)
        e_obj.rule.set_frozen(True)

    with torch.no_grad():
        fresh(ea, c_a, True)
        for _ in range(40 * period_ticks):
            ea.step_one(surrogate=False)
        s_a = ea.state.edge_ch[:, :, ea.reg.e_idx("s_ampa")].clone()
        s_n_a = ea.state.edge_ch[:, :, ea.reg.e_idx("s_nmda")].clone()
        a_life_s_end = float(s_a.mean().item())

    fresh(ee, c_e, False)
    with torch.no_grad():
        ec = ee.state.edge_ch.clone()
        ec[:, :, ee.reg.e_idx("s_ampa")] = s_a
        ec[:, :, ee.reg.e_idx("s_nmda")] = s_n_a
        ee.state.edge_ch = ec
        spk_a, v_a = rollout_window(ee, T, surrogate=False)

    fresh(ee, c_e, False)
    with torch.no_grad():
        spk_nl, v_nl = rollout_window(ee, T, surrogate=False)
        th, bids = ee.task.loss_target_rate_hz_and_bins(0, T, B32, tgt_high_hz, tgt_low_hz, first_scored_trial=1)
        ref_th, _ = ee.task.loss_target_rate_hz_and_bins(0, T, B32, 999.0, 111.0, first_scored_trial=1)
        hp = official_of_meta_hp(1)
        _, pa = eng_func._loss_task_from_spikes(spk_a, v_a, ee.state, th, ee.task.readout_mask, bids, hp)
        _, pnl = eng_func._loss_task_from_spikes(spk_nl, v_nl, ee.state, th, ee.task.readout_mask, bids, hp)
        exp_np = np.zeros((T, B32), dtype=np.float32)
        ro_s, ro_e = int(ee.task.ro_start_ticks), int(ee.task.ro_end_ticks)
        for ti in range(T):
            rel = ti % period_ticks
            tri = ti // period_ticks
            for b in range(B32):
                if ro_s <= rel < ro_e and tri >= 1:
                    ss_b = int(ee.task.stream_seeds[b])
                    cs_b = int(ee.task.contingency_seeds[b])
                    c = ee.task.cue_at_trial(tri, stream_seed=ss_b)
                    cp = ee.task.rewarded_cue_in_block(tri // max(1, ee.task.block_trials), contingency_seed=cs_b)
                    exp_np[ti, b] = float(ee.task.block_target_rate_hz(tri, ss_b)) if c == cp else float(tgt_low_hz)
        expected_th = torch.from_numpy(exp_np)
        th_exact_match = bool(torch.equal(th, expected_th))
        pr_a = spk_a[:, :, ee.task.readout_mask].mean(dim=-1) * (1000.0 / float(c_e.plant.dt_ms))
        pr_nl = spk_nl[:, :, ee.task.readout_mask].mean(dim=-1) * (1000.0 / float(c_e.plant.dt_ms))
        # Active masks from y_target (not from th value equality since block targets may equal other constants)
        hi_tb = np.zeros((T, B32), dtype=bool)
        lo_tb = np.zeros((T, B32), dtype=bool)
        for b in range(B32):
            for tri in range(1, int(val_trials)):
                ss_b = int(ee.task.stream_seeds[b])
                cs_b = int(ee.task.contingency_seeds[b])
                inf = ee.task.trial_info_at_tick(tri * period_ticks, stream_seed=ss_b, contingency_seed=cs_b)
                if int(inf["y_target"]) == 1:
                    hi_tb[tri * period_ticks + ro_s:tri * period_ticks + ro_e, b] = True
                else:
                    lo_tb[tri * period_ticks + ro_s:tri * period_ticks + ro_e, b] = True
        hi_m = torch.from_numpy(hi_tb)
        lo_m = torch.from_numpy(lo_tb)
        untrained_cp = float(pr_nl[hi_m].mean().item())
        untrained_cm = float(pr_nl[lo_m].mean().item())
        a_cp = float(pr_a[hi_m].mean().item())
        a_cm = float(pr_a[lo_m].mean().item())

    # Exact identity check: M_env at out_start on active trials equals (R_target - updated Q_ema Hz) / m_norm_hz.
    fb_errors: list[float] = []
    active_m_seen: list[float] = []
    e_fb = make_of_engine(c_e, B=8, topology=topo)
    fss = [3120 * 977 + b * 53 for b in range(8)]
    e_fb.set_task(ee.task.__class__(
        c_e.task, float(c_e.plant.dt_ms), OF_RUNG, topo.positions,
        torch.tensor(topo.phenotype_cell["is_exc"], dtype=torch.float32),
        stream_seed=fss[0], stream_seeds=fss, phase_origin_tick=0, reversible=False,
    ))
    eng.reset_engine_state_fresh(e_fb, 8, 77123)
    e_fb.plasticity_enabled = True
    e_fb.rule.set_frozen(True)
    n_ro_ticks = float(ee.task.ro_end_ticks - ee.task.ro_start_ticks)
    ro_dur_s = n_ro_ticks * float(c_e.plant.dt_ms) / 1000.0
    q_spk_ro = np.zeros((20, 8), dtype=np.float64)
    ema_track = np.full(8, float(ee.task.q_ema_init_hz), dtype=np.float64)
    with torch.no_grad():
        for tick in range(20 * period_ticks):
            rel = tick % period_ticks
            tr_i = tick // period_ticks
            spk_t = e_fb.step_one(surrogate=False).detach()
            if ee.task.ro_start_ticks <= rel < ee.task.ro_end_ticks:
                q_spk_ro[tr_i] += spk_t[:, int(e_fb.task.q_index)].cpu().numpy()
            if rel == ee.task.out_start_ticks:
                m_now = e_fb.state.m_env.detach().cpu().numpy().copy()
                ema_track = (1.0 - float(ee.task.q_ema_alpha)) * ema_track + float(ee.task.q_ema_alpha) * (q_spk_ro[tr_i] / ro_dur_s)
                for b in range(8):
                    ss_b = fss[b]
                    cs_b = int(e_fb.task.contingency_seed)
                    c = e_fb.task.cue_at_trial(tr_i, stream_seed=ss_b)
                    cp = e_fb.task.rewarded_cue_in_block(tr_i // max(1, e_fb.task.block_trials), contingency_seed=cs_b)
                    if c == cp:
                        rt = e_fb.task.block_target_rate_hz(tr_i, ss_b)
                        expected_m = (rt - ema_track[b]) / m_norm_hz
                        fb_errors.append(abs(float(m_now[b]) - float(expected_m)))
                        active_m_seen.append(float(m_now[b]))
    max_fb_err = float(max(fb_errors)) if fb_errors else 999.0

    ratio = float(pa["loss_task"] / max(pnl["loss_task"], 1e-12))
    checks = {
        "target_hz_exact_helper_output": th_exact_match,
        "ratio_lt_0p75": bool(ratio < 0.75),
        "mean_tgt_high_above_untrained_cp": bool(tgt_high_hz > untrained_cp + 1.0),
        "mean_tgt_high_near_A_conditioned_cp_le_15Hz": bool(abs(float(tgt_high_hz) - a_cp) <= 15.0),
        "tgt_low_near_untrained_cm_le_5Hz": bool(abs(float(tgt_low_hz) - untrained_cm) <= 5.0),
        "ro_ticks_strictly_before_m_env_onset": bool(ee.task.ro_end_ticks <= ee.task.out_start_ticks),
        "m_env_active_exact_normalized_target_minus_smoothed_observed_rate": bool(max_fb_err < 1e-4 and len(fb_errors) > 20),
    }
    return {
        "pass": bool(all(checks.values())), "checks": checks,
        "m_env_active_identity_max_abs_err": max_fb_err,
        "m_env_active_n_values_checked": len(fb_errors),
        "m_env_active_distinct_values": sorted({round(x, 4) for x in active_m_seen}),
        "tgt_high_hz": float(tgt_high_hz), "tgt_low_hz": float(tgt_low_hz),
        "r_lo": float(r_lo), "r_hi": float(r_hi), "target_block_trials": int(target_block_trials), "m_norm_hz": float(m_norm_hz),
        "B": B32, "window_ticks": int(T), "first_scored_trial": 1,
        "loss_task_A_fixed_postlife_s": float(pa["loss_task"]), "loss_task_no_learning": float(pnl["loss_task"]),
        "ratio_A_over_nl": ratio,
        "untrained_c_plus_ro_hz": untrained_cp, "untrained_c_minus_ro_hz": untrained_cm,
        "A_postlife_c_plus_ro_hz": a_cp, "A_postlife_c_minus_ro_hz": a_cm,
        "A_life_40t_mean_s_ampa_end": a_life_s_end,
        "target_hz_equals_loss_target_rate_hz_and_bins_output": th_exact_match,
    }


def train_of_func_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Train one strict E-strict LearnedRule from random init on OF task via functional objective ONLY."""
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    seed = int(job["seed"])
    label = str(job["label"])
    is_sci = bool(job.get("is_scientific_run", False))
    arm_label = str(job.get("arm_label", "E-OF" if is_sci else "ENG-OF"))
    if not is_sci:
        forbidden_eng = set(OF_OLD_RESERVED_UNTOUCHED_SEEDS) | set(OF_FRESH_SCI_SEEDS) | set(OF_RETIRED_SCI_CANDIDATE_SEEDS)
        if seed in forbidden_eng:
            raise ValueError(f"engineering training refuses reserved/fresh/retired seed {seed}")
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    rung = OF_RUNG
    cfg_d = build_of_e_cfg_for_meta(seed, hp)

    if is_sci:
        root = Path(__file__).resolve().parents[2]
        prereg_p = root / "docs/OUTCOME_FEEDBACK_SCI_PREREG.md"
        freeze_p = root / "docs/data/mc_of_sci_freeze.json"
        budget_p = root / "docs/data/mc_of_sci_budget.json"
        if not (prereg_p.is_file() and freeze_p.is_file() and budget_p.is_file()):
            raise RuntimeError("scientific OF training refused: prereg, freeze JSON, and budget ledger must all exist on disk")
        if seed not in OF_FRESH_SCI_SEEDS:
            raise ValueError(f"scientific OF training seed {seed} not in pre-registered fresh seeds {OF_FRESH_SCI_SEEDS}")
        budget_doc = json.loads(budget_p.read_text(encoding="utf-8"))
        if budget_doc.get("prereg_sha256") != hashlib.sha256(prereg_p.read_bytes()).hexdigest():
            raise RuntimeError("scientific budget ledger prereg_sha256 does not match current prereg document")
        if budget_doc.get("freeze_json_sha256") != hashlib.sha256(freeze_p.read_bytes()).hexdigest():
            raise RuntimeError("scientific budget ledger freeze_json_sha256 mismatch")
        for rel_f, sha_f in budget_doc.get("frozen_files_sha256", {}).items():
            if hashlib.sha256((root / rel_f).read_bytes()).hexdigest() != sha_f:
                raise RuntimeError(f"frozen scientific code file modified: {rel_f}")
        hp_sha = hashlib.sha256(json.dumps(hp, sort_keys=True).encode("utf-8")).hexdigest()
        if budget_doc.get("hp_sha256") != hp_sha:
            raise RuntimeError("scientific request hp differs from ledger-wide locked hp_sha256")
        cfg_sha = of_config_sha256(cfg_d)
        eid = job.get("sci_budget_entry_id")
        if eid is None:
            raise RuntimeError("scientific OF training requires sci_budget_entry_id from pre-reserved ledger entry")
        entry = budget_doc["runs"][int(eid)]
        if not (
            entry.get("kind") == "E-OF_meta"
            and int(entry.get("seed", -1)) == int(seed)
            and entry.get("status") == "reserved_before_run"
            and entry.get("hp_sha256") == hp_sha
            and entry.get("cfg_sha256") == cfg_sha
        ):
            raise RuntimeError("scientific budget entry does not match requested seed, hp hash, cfg hash, or reservation status")

    topo = build_ladder_topology(rung)
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    device, dtype = torch.device("cpu"), torch.float32
    B = int(hp["B"])
    period_ticks = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    dt_ms = float(cfg.plant.dt_ms)
    K_bptt = int(hp["K_bptt"])
    n_sub = int(hp["n_sub"])
    T_win = K_bptt * period_ticks
    episode_trials = K_bptt * n_sub
    episode_ticks = episode_trials * period_ticks
    bptt_horizon_ms = T_win * dt_ms
    T_val = int(hp["val_trials"]) * period_ticks
    val_num_ep = int(hp.get("val_num_episodes", 2))
    val_seed_base = int(hp.get("val_seed_base", 3400))
    tgt_hi = float(hp["tgt_high_hz"])
    tgt_lo = float(hp["tgt_low_hz"])
    fixed_cp = cfg.task.params.get("fixed_c_plus", 0)

    eng_m = make_of_engine(cfg, B=B, topology=topo, device=device)
    eng_m.rule.set_frozen(False)
    if hasattr(eng_m.rule, "model") and eng_m.rule.model.log_tau.numel() > 0:
        eng_m.rule.model.log_tau.requires_grad_(bool(cfg.input_diet.learn_log_tau))
    opt = torch.optim.Adam(eng_m.rule.parameters(), lr=float(hp["lr"]))

    val_specs = []
    val_stream_seeds_flat: list[int] = []
    for vi in range(val_num_ep):
        vss = [(val_seed_base + vi) * 3571 + b * 97 + 13 for b in range(B)]
        vcs = balanced_contingency_seeds_ladder(rung, B, 913300 + vi * 77, fixed_c_plus=fixed_cp)
        val_specs.append((913000 + vi * 101, vss, vcs))
        val_stream_seeds_flat.extend(int(s) for s in vss)

    sa_idx = int(eng_m.reg.e_idx("s_ampa"))

    def eval_val() -> dict[str, float]:
        sd_before = cpu_clone_tree(eng_m.rule.state_dict())
        eng_m.rule.set_frozen(True)
        lt_list, mr_list, s_end_list = [], [], []
        try:
            with torch.no_grad():
                for rb, vss, vcs in val_specs:
                    task = fresh_of_episode(eng_m, cfg, rb, vss, vcs)
                    spk, v = rollout_window(eng_m, T_val, surrogate=False)
                    th, bids = task.loss_target_rate_hz_and_bins(0, T_val, B, tgt_hi, tgt_lo, first_scored_trial=1)
                    assert int(bids.max().item()) >= 0 and sorted(int(x) for x in bids[bids >= 0].unique().tolist()) == list(range(int(bids.max().item()) + 1)), "val bin_ids must be contiguous non-empty 0..n_seg-1 with >=1 segment"
                    _, parts = functional_objective_loss(
                        spk, v, eng_m.state, th, task.readout_mask,
                        w_task=float(hp["w_task"]), w_rate=float(hp["w_rate"]), w_energy=float(hp["w_energy"]),
                        min_mean_rate_hz=float(hp["min_hz"]), max_mean_rate_hz=float(hp["max_hz"]),
                        task_loss_mask=None, bin_ids=bids,
                    )
                    lt_list.append(float(parts["loss_task"]))
                    mr_list.append(float(parts["mean_rate_hz"]))
                    s_end_list.append(float(eng_m.state.edge_ch[:, :, sa_idx].mean().item()))
        finally:
            eng_m.rule.set_frozen(False)
        assert eng_func._model_sd_equal(sd_before, eng_m.rule.state_dict()), "validation changed f_theta weights"
        return {
            "val_loss_task": float(np.mean(lt_list)),
            "val_mean_rate_hz": float(np.mean(mr_list)),
            "val_s_ampa_end_mean": float(np.mean(s_end_list)),
        }

    base_val = eval_val()
    val_loss_untrained = float(base_val["val_loss_task"])
    assert val_loss_untrained > 0.0 and np.isfinite(val_loss_untrained)

    ema_decay = float(hp.get("ema_decay", 0.9))
    min_rel_drop = float(hp.get("ema_min_rel_drop", 0.40))
    plateau_tol = float(hp.get("ema_plateau_rel_tol", 0.02))
    trailing_n = int(hp.get("ema_trailing_evals", 8))
    min_updates = int(hp["min_updates"])
    max_updates = int(hp["max_updates"])
    eval_every = int(hp["eval_every"])
    mg = float(hp["max_grad_norm"])

    ema_prev = val_loss_untrained
    ema_list: list[float] = []
    best_val_lt = val_loss_untrained
    best_val_sd = cpu_clone_tree(eng_m.rule.state_dict())
    best_update = 0
    val_curve: list[dict[str, Any]] = [{"update": 0, **base_val, "ema_val_loss": ema_prev}]
    curve: list[dict[str, Any]] = []
    nonfinite_loss_skips = 0
    nonfinite_grad_skips = 0
    converged_stop = False
    n_done = 0
    meta_stream_set: set[int] = set()

    for ep in range(max_updates):
        ep_seed = int(seed) * 100003 + ep * 7919 + 17
        ss_b = [int(seed) * 1009 + ep * 100000 + b * 37 + 1000 for b in range(B)]
        meta_stream_set.update(ss_b)
        cs_b = balanced_contingency_seeds_ladder(rung, B, int(seed) * 977 + ep * 13 + 3000, fixed_c_plus=fixed_cp)
        task = fresh_of_episode(eng_m, cfg, ep_seed, ss_b, cs_b)
        opt.zero_grad(set_to_none=True)

        ep_ok = True
        lt_acc = 0.0
        last_lt = 0.0
        last_mr = 0.0
        for _w in range(n_sub):
            st_tick = int(eng_m.state.tick)
            assert st_tick % period_ticks == 0, f"window start tick {st_tick} not trial-aligned"
            start_tr = st_tick // period_ticks
            th, bids = task.loss_target_rate_hz_and_bins(st_tick, T_win, B, tgt_hi, tgt_lo, first_scored_trial=start_tr)
            assert int(bids.max().item()) >= 0 and sorted(int(x) for x in bids[bids >= 0].unique().tolist()) == list(range(int(bids.max().item()) + 1)), f"train bin_ids must be contiguous non-empty 0..n_seg-1 with >=1 segment, max={int(bids.max())}"
            spk, v = rollout_window(eng_m, T_win, surrogate=True, surrogate_temp=float(hp["surrogate_temp"]))
            loss_w, parts_w = functional_objective_loss(
                spk, v, eng_m.state, th, task.readout_mask,
                w_task=float(hp["w_task"]), w_rate=float(hp["w_rate"]), w_energy=float(hp["w_energy"]),
                min_mean_rate_hz=float(hp["min_hz"]), max_mean_rate_hz=float(hp["max_hz"]),
                task_loss_mask=None, bin_ids=bids,
            )
            last_lt = float(parts_w["loss_task"])
            last_mr = float(parts_w["mean_rate_hz"])
            if torch.isfinite(loss_w.detach()):
                (loss_w / float(n_sub)).backward()
                lt_acc += parts_w["loss_task"]
            else:
                ep_ok = False
            tbptt_detach(eng_m)
            if not ep_ok:
                break

        gn = 0.0
        stepped = False
        if ep_ok:
            gn = float(torch.nn.utils.clip_grad_norm_(eng_m.rule.parameters(), mg).item())
            if np.isfinite(gn):
                opt.step()
                stepped = True
            else:
                nonfinite_grad_skips += 1
                opt.zero_grad(set_to_none=True)
        else:
            nonfinite_loss_skips += 1
            opt.zero_grad(set_to_none=True)
            gn = -1.0

        curve.append({
            "epoch": ep, "loss_task_ep_mean": float(lt_acc / max(1, n_sub)) if ep_ok else -1.0,
            "loss_task_last_win": float(last_lt), "mean_rate_hz_last_win": float(last_mr),
            "s_ampa_ep_end_mean": float(eng_m.state.edge_ch[:, :, sa_idx].mean().item()),
            "grad_norm": float(gn), "stepped": bool(stepped), "lr": float(hp["lr"]),
        })
        n_done = ep + 1

        if (ep + 1) % eval_every == 0:
            vp = eval_val()
            ema = ema_decay * ema_prev + (1.0 - ema_decay) * vp["val_loss_task"]
            ema_prev = float(ema)
            ema_list.append(float(ema))
            if vp["val_loss_task"] < best_val_lt:
                best_val_lt = float(vp["val_loss_task"])
                best_val_sd = cpu_clone_tree(eng_m.rule.state_dict())
                best_update = ep + 1
            val_curve.append({"update": ep + 1, **vp, "ema_val_loss": ema_prev})

            if (ep + 1) % max(50, eval_every) == 0:
                print(
                    f"[OF-FUNC meta {label}] ep {ep+1}/{max_updates} val_task={vp['val_loss_task']:.2f} ema={ema_prev:.2f} "
                    f"(ratio {ema_prev/val_loss_untrained:.3f}, target <={1.0-min_rel_drop:.2f}) val_s_end={vp['val_s_ampa_end_mean']:.3f} "
                    f"best_val={best_val_lt:.2f}@{best_update} wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

            if (ep + 1) >= min_updates and len(ema_list) >= trailing_n + 1 and ema_prev <= (1.0 - min_rel_drop) * val_loss_untrained:
                ref_ema = ema_list[-(trailing_n + 1)]
                rel_imp = (ref_ema - ema_list[-1]) / max(ref_ema, 1e-12)
                if rel_imp < plateau_tol:
                    converged_stop = True
                    break

    final_sd = cpu_clone_tree(eng_m.rule.state_dict())
    sd_for_life = final_sd
    rule_holder = make_of_engine(cfg, B=1, topology=topo)
    rule_holder.rule.load_state_dict(sd_for_life)
    rule_holder.rule.set_frozen(True)
    life_init_sd, rule_meta = build_of_life_init_snapshot(
        cfg_d, rung, rule_holder.rule, seed, topo,
        arm_label=arm_label, mechanism_origin="meta_learned_functional_objective", training_signal=OF_FUNC_TRAIN_SIGNAL,
    )
    for k in sd_for_life["model"]:
        assert torch.equal(life_init_sd["rule"]["model"][k], sd_for_life["model"][k]), "life_init rule weights mismatch sd_for_life"

    life_stream_seed = int(life_init_sd["task"]["stream_seed"])
    val_stream_set = {int(x) for x in val_stream_seeds_flat}
    check_streams = {int(life_stream_seed), 777, int(life_stream_seed) + 90001, 778}
    stream_disjoint_ok = len(check_streams & meta_stream_set) == 0 and len(check_streams & val_stream_set) == 0
    assert stream_disjoint_ok, "life/probe streams overlap meta-training or validation streams"

    out_dir = eng.ENG_DIR / str(hp.get("ckpt_subdir", "of_func"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    if is_sci and ck_path.exists():
        raise FileExistsError(f"refusing to overwrite existing scientific checkpoint: {ck_path}")
    meta_params_record = dict(hp)
    meta_params_record["loss_mode"] = "segment_rate"
    meta_params_record["episode_trials"] = episode_trials
    meta_params_record["episode_ms"] = episode_ticks * dt_ms
    sorted_meta_streams = sorted(meta_stream_set)
    ckpt = {
        "kind": "of_func_meta_checkpoint",
        "is_scientific_result": bool(is_sci),
        "engineering_mode": not bool(is_sci),
        "rung": rung, "arm": arm_label, "arm_label": arm_label, "base_arm": "E-strict",
        "seed": int(seed), "label": label,
        "cfg_dict": cfg_d, "meta_params": meta_params_record,
        "bptt_horizon_ms": float(bptt_horizon_ms), "episode_ms": float(episode_ticks * dt_ms),
        "life_init_engine_sd": life_init_sd, "rule_meta": rule_meta, "life_stream_seed": life_stream_seed,
        "f_theta_sd_for_life": sd_for_life, "final_sd": final_sd, "best_val_sd": best_val_sd,
        "converged_stop": bool(converged_stop), "n_updates_executed": int(n_done),
        "val_loss_untrained": float(val_loss_untrained), "final_ema_val_loss": float(ema_prev),
        "best_val_loss_task": float(best_val_lt), "best_update": int(best_update),
        "final_val_loss_task": float(val_curve[-1]["val_loss_task"]),
        "training_signal": OF_FUNC_TRAIN_SIGNAL,
        "curve": curve, "val_curve": val_curve,
        "meta_stream_seeds_sha256": hashlib.sha256(json.dumps(sorted_meta_streams, sort_keys=True).encode("utf-8")).hexdigest(),
        "val_stream_seeds_flat": list(val_stream_seeds_flat),
        "stream_disjoint_verified": bool(stream_disjoint_ok),
        "feedback_constants": dict(cfg_d["task"]["params"]),
        "wall_sec": float(time.perf_counter() - t0),
    }
    save_checkpoint_file(ckpt, str(ck_path))
    sha = hashlib.sha256(ck_path.read_bytes()).hexdigest()
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "seed": int(seed), "ckpt_path": str(ck_path), "ckpt_sha256": sha,
        "cfg_dict": cfg_d, "hp": dict(hp), "meta_params": meta_params_record,
        "bptt_horizon_ms": float(bptt_horizon_ms), "episode_ms": float(episode_ticks * dt_ms),
        "training_signal": OF_FUNC_TRAIN_SIGNAL,
        "arm_label": arm_label,
        "is_scientific_result": bool(is_sci),
        "converged_stop": bool(converged_stop), "n_updates_executed": int(n_done),
        "best_update": int(best_update), "val_loss_untrained": float(val_loss_untrained),
        "final_ema_val_loss": float(ema_prev), "best_val_loss_task": float(best_val_lt),
        "final_val_loss_task": float(val_curve[-1]["val_loss_task"]),
        "final_ema_over_untrained_ratio": float(ema_prev / val_loss_untrained),
        "nonfinite_loss_skips": nonfinite_loss_skips, "nonfinite_grad_skips": nonfinite_grad_skips,
        "val_curve": val_curve, "last_curve_rows": curve[-20:], "wall_sec": float(time.perf_counter() - t0),
    }


def train_and_life_of_func_worker(job: dict[str, Any]) -> dict[str, Any]:
    tr = train_of_func_worker(job)
    lp = job.get("life_params") or {"n_life_trials": 40, "n_probe_fit_trials": 24, "n_probe_test_trials": 40}
    life = eval_of_trained_seed_worker({
        "ckpt_path": tr["ckpt_path"], "life_params": dict(lp), "num_threads": int(job["hp"].get("num_threads_per_worker", 1)),
    })
    manifest = validate_manifest(life.pop("manifest"))
    return {"train": tr, "life_rec": life, "manifest": manifest}


OF_CONT_FUNC_TRAIN_SIGNAL = (
    "functional_objective_segment_rate_MSE_hz2 on pre-outcome Q readout target-block mean rate over [15,40) ms "
    "ro windows (per-tick target block R_target in {40,120} Hz on y_target==1 active-cue ticks and 0 Hz on "
    "y_target==0 blank-cue ticks; bin_ids group ro ticks by target block) plus w_rate hinge and w_energy "
    "mean(strength^2); continuous-lifetime meta-training carrying organism state across optimizer updates "
    "with tbptt_detach only between updates; M_env smoothed signed rate error on active trials and residual "
    "calcium baseline error on blank trials at [40,55) ms via mod_env input only; f_theta frozen in life; "
    "functional objective only"
)
assert "teacher" not in OF_CONT_FUNC_TRAIN_SIGNAL.lower() and "distill" not in OF_CONT_FUNC_TRAIN_SIGNAL.lower()


def train_of_func_cont_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Continuous-lifetime functional-only meta-training on OF task (state carried across Adam updates).

    Organism `state` and `task` (with fixed per-organism `stream_seeds`) are created ONCE at training start
    and never reset between updates; `tbptt_detach` runs after each update's backward (bptt_horizon_ms is
    T_ep * dt_ms reported explicitly). Validation runs on a SEPARATE engine `eng_val` (never touches training
    engine state) for `val_trials` hard-spike trials scored from `val_first_scored_trial`, with f_theta frozen.
    Checkpoint selection for life is `final_sd` uniformly (never best_val_sd, never life metrics).
    """
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    seed = int(job["seed"])
    label = str(job["label"])
    is_sci = bool(job.get("is_scientific_run", False))
    arm_label = str(job.get("arm_label", "E-OF" if is_sci else "ENG-OF"))
    if not is_sci:
        forbidden_eng = set(OF_OLD_RESERVED_UNTOUCHED_SEEDS) | set(OF_FRESH_SCI_SEEDS) | set(OF_RETIRED_SCI_CANDIDATE_SEEDS)
        if seed in forbidden_eng:
            raise ValueError(f"engineering continuous training refuses reserved/fresh/retired seed {seed}")
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    rung = OF_RUNG
    cfg_d = build_of_e_cfg_for_meta(seed, hp)

    if is_sci:
        root = Path(__file__).resolve().parents[2]
        prereg_p = root / "docs/OUTCOME_FEEDBACK_SCI_PREREG.md"
        freeze_p = root / "docs/data/mc_of_sci_freeze.json"
        budget_p = root / "docs/data/mc_of_sci_budget.json"
        if not (prereg_p.is_file() and freeze_p.is_file() and budget_p.is_file()):
            raise RuntimeError("scientific OF training refused: prereg, freeze JSON, and budget ledger must all exist on disk")
        if seed not in OF_FRESH_SCI_SEEDS:
            raise ValueError(f"scientific OF training seed {seed} not in pre-registered fresh seeds {OF_FRESH_SCI_SEEDS}")
        budget_doc = json.loads(budget_p.read_text(encoding="utf-8"))
        if budget_doc.get("prereg_sha256") != hashlib.sha256(prereg_p.read_bytes()).hexdigest():
            raise RuntimeError("scientific budget ledger prereg_sha256 mismatch")
        if budget_doc.get("freeze_json_sha256") != hashlib.sha256(freeze_p.read_bytes()).hexdigest():
            raise RuntimeError("scientific budget ledger freeze_json_sha256 mismatch")
        for rel_f, sha_f in budget_doc.get("frozen_files_sha256", {}).items():
            if hashlib.sha256((root / rel_f).read_bytes()).hexdigest() != sha_f:
                raise RuntimeError(f"frozen scientific code file modified: {rel_f}")
        hp_sha = hashlib.sha256(json.dumps(hp, sort_keys=True).encode("utf-8")).hexdigest()
        if budget_doc.get("hp_sha256") != hp_sha:
            raise RuntimeError("scientific request hp differs from ledger-wide locked hp_sha256")
        cfg_sha = of_config_sha256(cfg_d)
        eid = job.get("sci_budget_entry_id")
        if eid is None:
            raise RuntimeError("scientific OF training requires sci_budget_entry_id")
        entry = budget_doc["runs"][int(eid)]
        if not (
            entry.get("kind") == "E-OF_meta"
            and int(entry.get("seed", -1)) == int(seed)
            and entry.get("status") == "reserved_before_run"
            and entry.get("hp_sha256") == hp_sha
            and entry.get("cfg_sha256") == cfg_sha
        ):
            raise RuntimeError("scientific budget entry mismatch")

    topo = build_ladder_topology(rung)
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    device, dtype = torch.device("cpu"), torch.float32
    B = int(hp["B"])
    period_ticks = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    dt_ms = float(cfg.plant.dt_ms)
    K_bptt = int(hp["K_bptt"])
    n_sub = int(hp["n_sub"])
    if n_sub != 1:
        raise ValueError(f"train_of_func_cont_worker requires n_sub == 1 (single unbroken segment per update), got {n_sub}")
    T_ep = K_bptt * period_ticks
    episode_trials = K_bptt
    episode_ticks = T_ep
    bptt_horizon_ms = T_ep * dt_ms
    val_trials = int(hp["val_trials"])
    val_first_tr = int(hp.get("val_first_scored_trial", 1))
    T_val = val_trials * period_ticks
    val_num_ep = int(hp.get("val_num_episodes", 2))
    val_seed_base = int(hp.get("val_seed_base", 3400))
    tgt_hi = float(hp["tgt_high_hz"])
    tgt_lo = float(hp["tgt_low_hz"])
    fixed_cp = cfg.task.params.get("fixed_c_plus", 0)

    # Persistent training engine state & task created ONCE (never reset between updates).
    base_ss_b = [int(seed) * 1009 + b * 37 + 1000 for b in range(B)]
    base_cs_b = balanced_contingency_seeds_ladder(rung, B, int(seed) * 977 + 3000, fixed_c_plus=fixed_cp)
    eng_m = make_of_engine(cfg, B=B, topology=topo, device=device)
    eng_m.rule.set_frozen(False)
    if hasattr(eng_m.rule, "model") and eng_m.rule.model.log_tau.numel() > 0:
        eng_m.rule.model.log_tau.requires_grad_(bool(cfg.input_diet.learn_log_tau))
    fresh_of_episode(eng_m, cfg, int(seed) * 100003 + 17, base_ss_b, base_cs_b)
    opt = torch.optim.Adam(eng_m.rule.parameters(), lr=float(hp["lr"]))

    # Separate validation engine: eval_val never touches eng_m state, task, or RNGs.
    eng_val = make_of_engine(cfg, B=B, topology=topo, device=device)
    sa_idx = int(eng_m.reg.e_idx("s_ampa"))

    val_specs = []
    val_stream_seeds_flat: list[int] = []
    for vi in range(val_num_ep):
        vss = [(val_seed_base + vi) * 3571 + b * 97 + 13 for b in range(B)]
        vcs = balanced_contingency_seeds_ladder(rung, B, 913300 + vi * 77, fixed_c_plus=fixed_cp)
        val_specs.append((913000 + vi * 101, vss, vcs))
        val_stream_seeds_flat.extend(int(s) for s in vss)

    def eval_val() -> dict[str, float]:
        eng_val.rule.load_state_dict(cpu_clone_tree(eng_m.rule.state_dict()))
        eng_val.rule.set_frozen(True)
        lt_list, mr_list, s_end_list = [], [], []
        with torch.no_grad():
            for rb, vss, vcs in val_specs:
                task = fresh_of_episode(eng_val, cfg, rb, vss, vcs)
                eng_val.rule.set_frozen(True)
                spk, v = rollout_window(eng_val, T_val, surrogate=False)
                th, bids = task.loss_target_rate_hz_and_bins(0, T_val, B, tgt_hi, tgt_lo, first_scored_trial=val_first_tr)
                assert int(bids.max().item()) >= 0 and sorted(int(x) for x in bids[bids >= 0].unique().tolist()) == list(range(int(bids.max().item()) + 1)), "val bin_ids must be contiguous non-empty"
                _, parts = functional_objective_loss(
                    spk, v, eng_val.state, th, task.readout_mask,
                    w_task=float(hp["w_task"]), w_rate=float(hp["w_rate"]), w_energy=float(hp["w_energy"]),
                    min_mean_rate_hz=float(hp["min_hz"]), max_mean_rate_hz=float(hp["max_hz"]),
                    task_loss_mask=None, bin_ids=bids,
                )
                lt_list.append(float(parts["loss_task"]))
                mr_list.append(float(parts["mean_rate_hz"]))
                s_end_list.append(float(eng_val.state.edge_ch[:, :, sa_idx].mean().item()))
        return {
            "val_loss_task": float(np.mean(lt_list)),
            "val_mean_rate_hz": float(np.mean(mr_list)),
            "val_s_ampa_end_mean": float(np.mean(s_end_list)),
        }

    base_val = eval_val()
    val_loss_untrained = float(base_val["val_loss_task"])
    assert val_loss_untrained > 0.0 and np.isfinite(val_loss_untrained)

    ema_decay = float(hp.get("ema_decay", 0.9))
    min_rel_drop = float(hp.get("ema_min_rel_drop", 0.40))
    plateau_tol = float(hp.get("ema_plateau_rel_tol", 0.02))
    trailing_n = int(hp.get("ema_trailing_evals", 8))
    min_updates = int(hp["min_updates"])
    max_updates = int(hp["max_updates"])
    eval_every = int(hp["eval_every"])
    mg = float(hp["max_grad_norm"])

    ema_prev = val_loss_untrained
    ema_list: list[float] = []
    best_val_lt = val_loss_untrained
    best_val_sd = cpu_clone_tree(eng_m.rule.state_dict())
    best_update = 0
    val_curve: list[dict[str, Any]] = [{"update": 0, **base_val, "ema_val_loss": ema_prev}]
    curve: list[dict[str, Any]] = []
    nonfinite_loss_skips = 0
    nonfinite_grad_skips = 0
    converged_stop = False
    n_done = 0

    for ep in range(max_updates):
        opt.zero_grad(set_to_none=True)
        st_tick = int(eng_m.state.tick)
        assert st_tick % period_ticks == 0 and st_tick == ep * T_ep, f"continuous training tick {st_tick} != expected {ep*T_ep}"
        start_tr = st_tick // period_ticks
        task = eng_m.task
        th, bids = task.loss_target_rate_hz_and_bins(st_tick, T_ep, B, tgt_hi, tgt_lo, first_scored_trial=start_tr)
        assert int(bids.max().item()) >= 0 and sorted(int(x) for x in bids[bids >= 0].unique().tolist()) == list(range(int(bids.max().item()) + 1)), "train bin_ids must be contiguous non-empty"

        spk, v = rollout_window(eng_m, T_ep, surrogate=True, surrogate_temp=float(hp["surrogate_temp"]))
        loss_w, parts_w = functional_objective_loss(
            spk, v, eng_m.state, th, task.readout_mask,
            w_task=float(hp["w_task"]), w_rate=float(hp["w_rate"]), w_energy=float(hp["w_energy"]),
            min_mean_rate_hz=float(hp["min_hz"]), max_mean_rate_hz=float(hp["max_hz"]),
            task_loss_mask=None, bin_ids=bids,
        )
        last_lt = float(parts_w["loss_task"])
        last_mr = float(parts_w["mean_rate_hz"])
        gn = 0.0
        stepped = False
        if torch.isfinite(loss_w.detach()):
            loss_w.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(eng_m.rule.parameters(), mg).item())
            if np.isfinite(gn):
                opt.step()
                stepped = True
            else:
                nonfinite_grad_skips += 1
                opt.zero_grad(set_to_none=True)
        else:
            nonfinite_loss_skips += 1
            opt.zero_grad(set_to_none=True)
            gn = -1.0
        # Detach carried lifetime state between optimizer updates (BPTT horizon = T_ep reported).
        tbptt_detach(eng_m)
        opt.zero_grad(set_to_none=True)

        curve.append({
            "epoch": ep, "loss_task_ep": last_lt, "mean_rate_hz_last_win": last_mr,
            "s_ampa_ep_end_mean": float(eng_m.state.edge_ch[:, :, sa_idx].mean().item()),
            "grad_norm": float(gn), "stepped": bool(stepped), "lr": float(hp["lr"]),
            "state_tick_end": int(eng_m.state.tick),
        })
        n_done = ep + 1

        if (ep + 1) % eval_every == 0:
            vp = eval_val()
            ema = ema_decay * ema_prev + (1.0 - ema_decay) * vp["val_loss_task"]
            ema_prev = float(ema)
            ema_list.append(float(ema))
            if vp["val_loss_task"] < best_val_lt:
                best_val_lt = float(vp["val_loss_task"])
                best_val_sd = cpu_clone_tree(eng_m.rule.state_dict())
                best_update = ep + 1
            val_curve.append({"update": ep + 1, **vp, "ema_val_loss": ema_prev})

            if (ep + 1) % max(50, eval_every) == 0:
                print(
                    f"[OF-CONT meta {label}] ep {ep+1}/{max_updates} val_task={vp['val_loss_task']:.2f} ema={ema_prev:.2f} "
                    f"(ratio {ema_prev/val_loss_untrained:.3f}, target <={1.0-min_rel_drop:.2f}) val_s_end={vp['val_s_ampa_end_mean']:.3f} "
                    f"train_s_end={curve[-1]['s_ampa_ep_end_mean']:.3f} best_val={best_val_lt:.2f}@{best_update} wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

            if (ep + 1) >= min_updates and len(ema_list) >= trailing_n + 1 and ema_prev <= (1.0 - min_rel_drop) * val_loss_untrained:
                ref_ema = ema_list[-(trailing_n + 1)]
                rel_imp = (ref_ema - ema_list[-1]) / max(ref_ema, 1e-12)
                if rel_imp < plateau_tol:
                    converged_stop = True
                    break

    final_train_state_tick = int(eng_m.state.tick)
    assert final_train_state_tick == int(n_done) * int(T_ep), "training state was reset during continuous meta-training"

    final_sd = cpu_clone_tree(eng_m.rule.state_dict())
    sd_for_life = final_sd
    rule_holder = make_of_engine(cfg, B=1, topology=topo)
    rule_holder.rule.load_state_dict(sd_for_life)
    rule_holder.rule.set_frozen(True)
    life_init_sd, rule_meta = build_of_life_init_snapshot(
        cfg_d, rung, rule_holder.rule, seed, topo,
        arm_label=arm_label, mechanism_origin="meta_learned_functional_objective", training_signal=OF_CONT_FUNC_TRAIN_SIGNAL,
    )
    for k in sd_for_life["model"]:
        assert torch.equal(life_init_sd["rule"]["model"][k], sd_for_life["model"][k]), "life_init rule weights mismatch"

    life_stream_seed = int(life_init_sd["task"]["stream_seed"])
    meta_stream_set = {int(s) for s in base_ss_b}
    val_stream_set = {int(x) for x in val_stream_seeds_flat}
    check_streams = {int(life_stream_seed), 777, int(life_stream_seed) + 90001, 778}
    stream_disjoint_ok = len(check_streams & meta_stream_set) == 0 and len(check_streams & val_stream_set) == 0
    assert stream_disjoint_ok, "life/probe streams overlap continuous meta-training or validation streams"

    out_dir = eng.ENG_DIR / str(hp.get("ckpt_subdir", "of_func_cont"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    if is_sci and ck_path.exists():
        raise FileExistsError(f"refusing to overwrite existing scientific checkpoint: {ck_path}")
    meta_params_record = dict(hp)
    meta_params_record["loss_mode"] = "segment_rate"
    meta_params_record["continuous_life_carry"] = True
    meta_params_record["episode_trials"] = episode_trials
    meta_params_record["episode_ms"] = float(episode_ticks * dt_ms)
    ckpt = {
        "kind": "of_func_meta_checkpoint",
        "trainer_kind": "continuous_life_carry",
        "is_scientific_result": bool(is_sci),
        "engineering_mode": not bool(is_sci),
        "rung": rung, "arm": arm_label, "arm_label": arm_label, "base_arm": "E-strict",
        "seed": int(seed), "label": label,
        "cfg_dict": cfg_d, "meta_params": meta_params_record,
        "bptt_horizon_ms": float(bptt_horizon_ms), "episode_ms": float(episode_ticks * dt_ms),
        "life_init_engine_sd": life_init_sd, "rule_meta": rule_meta, "life_stream_seed": life_stream_seed,
        "f_theta_sd_for_life": sd_for_life, "final_sd": final_sd, "best_val_sd": best_val_sd,
        "converged_stop": bool(converged_stop), "n_updates_executed": int(n_done),
        "final_train_state_tick": int(final_train_state_tick),
        "val_loss_untrained": float(val_loss_untrained), "final_ema_val_loss": float(ema_prev),
        "best_val_loss_task": float(best_val_lt), "best_update": int(best_update),
        "final_val_loss_task": float(val_curve[-1]["val_loss_task"]),
        "training_signal": OF_CONT_FUNC_TRAIN_SIGNAL,
        "curve": curve, "val_curve": val_curve,
        "meta_stream_seeds_sha256": hashlib.sha256(json.dumps(sorted(meta_stream_set), sort_keys=True).encode("utf-8")).hexdigest(),
        "val_stream_seeds_flat": list(val_stream_seeds_flat),
        "stream_disjoint_verified": bool(stream_disjoint_ok),
        "feedback_constants": dict(cfg_d["task"]["params"]),
        "wall_sec": float(time.perf_counter() - t0),
    }
    save_checkpoint_file(ckpt, str(ck_path))
    sha = hashlib.sha256(ck_path.read_bytes()).hexdigest()
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "seed": int(seed), "ckpt_path": str(ck_path), "ckpt_sha256": sha,
        "cfg_dict": cfg_d, "hp": dict(hp), "meta_params": meta_params_record,
        "bptt_horizon_ms": float(bptt_horizon_ms), "episode_ms": float(episode_ticks * dt_ms),
        "training_signal": OF_CONT_FUNC_TRAIN_SIGNAL,
        "trainer_kind": "continuous_life_carry", "final_train_state_tick": int(final_train_state_tick),
        "arm_label": arm_label,
        "is_scientific_result": bool(is_sci),
        "converged_stop": bool(converged_stop), "n_updates_executed": int(n_done),
        "best_update": int(best_update), "val_loss_untrained": float(val_loss_untrained),
        "final_ema_val_loss": float(ema_prev), "best_val_loss_task": float(best_val_lt),
        "final_val_loss_task": float(val_curve[-1]["val_loss_task"]),
        "final_ema_over_untrained_ratio": float(ema_prev / val_loss_untrained),
        "nonfinite_loss_skips": nonfinite_loss_skips, "nonfinite_grad_skips": nonfinite_grad_skips,
        "val_curve": val_curve, "last_curve_rows": curve[-20:], "wall_sec": float(time.perf_counter() - t0),
    }
