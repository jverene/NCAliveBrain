"""Functional-only meta-training (ENG-FUNC) and EG-3/EG-4 pure gate evaluation (engineering mode, dev seeds).

Uses UNCHANGED rollout_window, functional_objective_loss, tbptt_detach, MicrocircuitEngine, LearnedRule
(strict E-strict 5 input groups via validate_strict_e_cfg_dict) and plant/task config from
build_eng_imm_cfg_dict. Loss is functional objective ONLY (no teacher tensors anywhere in loss; training
signal string explicitly functional). Meta updates run continuous multi-trial episodes with state
carried across differentiable sub-windows (TBPTT detach between sub-windows, gradient accumulation
over all sub-windows of an episode into ONE optimizer step per episode), so f_theta is penalized for
weight collapse/drift later in the episode rather than exploiting a 2-trial reset transient.
Validation episodes are fixed deterministic multi-trial hard-spike (surrogate=False) rollouts under
torch.no_grad() with f_theta frozen via set_frozen(True), measuring exact loss_task from
functional_objective_loss. Convergence EMA rule matches ENGINEERING_VALIDATION.md EG-3 exactly.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import cpu_clone_tree, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit import eng
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import (
    LadderTask,
    balanced_contingency_seeds_ladder,
    build_ladder_topology,
)
from ncalive_brain.microcircuit.ladder_run import (
    build_life_init_snapshot,
    eval_ladder_A_worker,
    eval_ladder_trained_seed_worker,
    summarize_ladder_arm_life_runs,
)
from ncalive_brain.microcircuit.meta import functional_objective_loss, rollout_window, tbptt_detach
from ncalive_brain.microcircuit.pool_context import boost_self
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.rng import RngBundle

TGT_HIGH_HZ = 90.0
TGT_LOW_HZ = 0.0
ENG_FUNC_JSON_REL = "docs/data/mc_eng_func_eval.json"

FUNC_TRAIN_SIGNAL = (
    "functional_objective_segment_rate_MSE_hz2 on pre-outcome Q readout segment rate (target 90 Hz on "
    "rewarded-cue trials and 0 Hz on unrewarded-cue trials, window [15,40) ms of 90 ms trial) plus "
    "w_rate hinge on population mean rate outside [0.5, 60] Hz plus w_energy mean(strength^2); "
    "f_theta frozen during life; functional environmental objective only"
)


def official_meta_hp(num_threads: int = 1) -> dict[str, Any]:
    """Fixed official EG-3 meta hyperparameters (frozen after E-N11 pilot selection, never tuned on fresh seeds)."""
    return {
        "B": 8,
        "K_bptt": 3,
        "n_sub": 4,
        "val_trials": 16,
        "val_num_episodes": 2,
        "val_seed_base": 3130,
        "tgt_high_hz": TGT_HIGH_HZ,
        "tgt_low_hz": TGT_LOW_HZ,
        "loss_mode": "segment_rate",
        "lr": 1e-3,
        "surrogate_temp": 2.0,
        "w_task": 1.0,
        "w_rate": 0.05,
        "w_energy": 0.01,
        "min_hz": 0.5,
        "max_hz": 60.0,
        "max_grad_norm": 500.0,
        "mod_env_scale": 1.0,
        "latent_tau_prior": "log_spaced",
        "tau_min_ms": 25.0,
        "tau_max_ms": 250.0,
        "min_updates": 300,
        "max_updates": 2500,
        "eval_every": 25,
        "ema_decay": 0.9,
        "ema_min_rel_drop": 0.40,
        "ema_plateau_rel_tol": 0.02,
        "ema_trailing_evals": 8,
        "ckpt_subdir": "func",
        "num_threads_per_worker": int(num_threads),
    }


def build_func_cfg_dict(
    meta_seed: int,
    mod_env_scale: float = 1.0,
    tau_min_ms: float | None = None,
    tau_max_ms: float | None = None,
    latent_tau_prior: str | None = None,
) -> dict[str, Any]:
    cfg_d = eng.build_eng_imm_cfg_dict("E-strict", seed=int(meta_seed), mech_lr=0.004, edge_init_out_std=0.02)
    cfg_d["seed"] = int(meta_seed)
    cfg_d["params"]["edge_init_out_std"] = 0.02
    cfg_d["params"]["rule_init_seed"] = int(meta_seed) * 1000003 + 55001
    cfg_d["input_diet"]["mod_env_scale"] = float(mod_env_scale)
    if tau_min_ms is not None:
        cfg_d["input_diet"]["tau_min_ms"] = float(tau_min_ms)
    if tau_max_ms is not None:
        cfg_d["input_diet"]["tau_max_ms"] = float(tau_max_ms)
    if latent_tau_prior is not None:
        cfg_d["input_diet"]["latent_tau_prior"] = str(latent_tau_prior)
    validate_strict_e_cfg_dict(cfg_d)
    assert float(cfg_d["params"]["edge_init_out_std"]) == 0.02
    assert len(cfg_d["input_diet"]["allowed_groups"]) == 5
    return cfg_d


def _loss_task_from_spikes(spk: torch.Tensor, v: torch.Tensor, state: MicrocircuitState, target_hz: torch.Tensor, readout_mask: torch.Tensor, bin_ids: torch.Tensor, mp: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
    return functional_objective_loss(
        spk, v, state, target_hz, readout_mask,
        w_task=float(mp["w_task"]), w_rate=float(mp["w_rate"]), w_energy=float(mp["w_energy"]),
        min_mean_rate_hz=float(mp["min_hz"]), max_mean_rate_hz=float(mp["max_hz"]),
        task_loss_mask=None, bin_ids=bin_ids,
    )


def objective_alignment_precondition(
    tgt_high_hz: float = TGT_HIGH_HZ,
    tgt_low_hz: float = TGT_LOW_HZ,
    val_trials: int = 16,
) -> dict[str, Any]:
    """Spec EG-3 objective-alignment precondition on B=32 dev batch organisms with fixed post-life A weights.

    Compares exact functional loss_task on fresh val-style rollouts starting from A's 40-trial post-life
    s_ampa/s_nmda vs untrained no_learning s on identical initial cell state, streams and RNG streams.
    Pre-declared pass requires: ratio < 0.75, tgt_high strictly above untrained Q c_plus ro rate by > 0 Hz,
    abs(tgt_high - A post-life c_plus ro rate) <= 15 Hz (matched near A achievable conditioned rate),
    abs(tgt_low - untrained Q c_minus ro rate) <= 5 Hz (matched near untrained c_minus baseline).
    """
    rung = "P0"
    B32 = 32
    topo = build_ladder_topology(rung)
    c_a = MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("A", 3120, mech_lr=0.004))
    c_e = MicrocircuitConfig.from_dict(eng.build_eng_imm_cfg_dict("E-strict", 3120, mech_lr=0.004))
    ea = MicrocircuitEngine(c_a, B=B32, topology=topo)
    ee = MicrocircuitEngine(c_e, B=B32, topology=topo)
    is_exc = torch.tensor(topo.phenotype_cell["is_exc"], dtype=torch.float32)
    streams32 = [3120 * 131 + b * 17 for b in range(B32)]
    cs32 = balanced_contingency_seeds_ladder(rung, B32, 999, fixed_c_plus=0)
    period_ticks = int(round(float(c_e.task.period_ms) / float(c_e.plant.dt_ms)))
    T = int(val_trials) * period_ticks

    def fresh(e_obj: MicrocircuitEngine, c_obj: MicrocircuitConfig, plast: bool) -> None:
        t = LadderTask(
            c_obj.task, float(c_obj.plant.dt_ms), rung, topo.positions, is_exc,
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
        mp = official_meta_hp(1)
        _, pa = _loss_task_from_spikes(spk_a, v_a, ee.state, th, ee.task.readout_mask, bids, mp)
        _, pnl = _loss_task_from_spikes(spk_nl, v_nl, ee.state, th, ee.task.readout_mask, bids, mp)
        expected_th = torch.where(
            ref_th == 999.0, torch.tensor(float(tgt_high_hz)),
            torch.where(ref_th == 111.0, torch.tensor(float(tgt_low_hz)), torch.tensor(0.0)),
        ).to(dtype=th.dtype)
        th_exact_match = bool(torch.equal(th, expected_th))
        pr_a = spk_a[:, :, ee.task.readout_mask].mean(dim=-1) * (1000.0 / float(c_e.plant.dt_ms))
        pr_nl = spk_nl[:, :, ee.task.readout_mask].mean(dim=-1) * (1000.0 / float(c_e.plant.dt_ms))
        hi_m = ref_th == 999.0
        lo_m = ref_th == 111.0
        untrained_cp = float(pr_nl[hi_m].mean().item())
        untrained_cm = float(pr_nl[lo_m].mean().item())
        a_cp = float(pr_a[hi_m].mean().item())
        a_cm = float(pr_a[lo_m].mean().item())

    ratio = float(pa["loss_task"] / max(pnl["loss_task"], 1e-12))
    checks = {
        "target_hz_exact_helper_output": th_exact_match,
        "ratio_lt_0p75": bool(ratio < 0.75),
        "tgt_high_above_untrained_cp": bool(tgt_high_hz > untrained_cp + 1.0),
        "tgt_high_near_A_conditioned_cp_le_15Hz": bool(abs(float(tgt_high_hz) - a_cp) <= 15.0),
        "tgt_low_near_untrained_cm_le_5Hz": bool(abs(float(tgt_low_hz) - untrained_cm) <= 5.0),
    }
    return {
        "pass": bool(all(checks.values())), "checks": checks,
        "tgt_high_hz": float(tgt_high_hz), "tgt_low_hz": float(tgt_low_hz),
        "B": B32, "window_ticks": int(T), "first_scored_trial": 1,
        "loss_task_A_fixed_postlife_s": float(pa["loss_task"]), "loss_task_no_learning": float(pnl["loss_task"]),
        "ratio_A_over_nl": ratio,
        "untrained_c_plus_ro_hz": untrained_cp, "untrained_c_minus_ro_hz": untrained_cm,
        "A_postlife_c_plus_ro_hz": a_cp, "A_postlife_c_minus_ro_hz": a_cm,
        "A_life_40t_mean_s_ampa_end": a_life_s_end,
        "target_hz_equals_loss_target_rate_hz_and_bins_output": th_exact_match,
    }


def _model_sd_equal(sd1: dict[str, Any], sd2: dict[str, Any]) -> bool:
    m1 = sd1.get("model", sd1)
    m2 = sd2.get("model", sd2)
    if set(m1.keys()) != set(m2.keys()):
        return False
    for k in m1:
        v1, v2 = m1[k], m2[k]
        if isinstance(v1, torch.Tensor):
            if not torch.equal(v1, v2):
                return False
        elif v1 != v2:
            return False
    return True


def train_eng_func_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Train one ENG-FUNC LearnedRule from random init via functional objective only until convergence rule.

    Checkpoint selection for life uses final_sd (weights at converged stop, or at max_updates cap if cap
    reached before converged_stop) uniformly on all seeds — never min-of-noisy-val best_val_sd (saved only
    for reference). Life metrics are NEVER computed inside this function and never influence checkpoint selection.
    """
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    seed = int(job["seed"])
    label = str(job["label"])
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    rung = "P0"
    topo = build_ladder_topology(rung)
    cfg_d = build_func_cfg_dict(
        seed,
        mod_env_scale=float(hp.get("mod_env_scale", 1.0)),
        tau_min_ms=hp.get("tau_min_ms"),
        tau_max_ms=hp.get("tau_max_ms"),
        latent_tau_prior=hp.get("latent_tau_prior"),
    )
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
    val_seed_base = int(hp.get("val_seed_base", 3130))
    tgt_hi = float(hp["tgt_high_hz"])
    tgt_lo = float(hp["tgt_low_hz"])
    fixed_cp = cfg.task.params.get("fixed_c_plus", None)

    eng_m = MicrocircuitEngine(cfg, B=B, device=device, dtype=dtype, topology=topo)
    eng_m.rule.set_frozen(False)
    if hasattr(eng_m.rule, "model") and eng_m.rule.model.log_tau.numel() > 0:
        eng_m.rule.model.log_tau.requires_grad_(True)
    opt = torch.optim.Adam(eng_m.rule.parameters(), lr=float(hp["lr"]))

    val_specs = []
    for vi in range(val_num_ep):
        vss = [(val_seed_base + vi) * 3571 + b * 97 + 13 for b in range(B)]
        vcs = balanced_contingency_seeds_ladder(rung, B, 913300 + vi * 77, fixed_c_plus=fixed_cp)
        val_specs.append((913000 + vi * 101, vss, vcs))

    def fresh_episode(rng_base: int, stream_list: list[int], cont_list: list[int]) -> LadderTask:
        s_rng = RngBundle(int(rng_base))
        st = MicrocircuitState(cfg, eng_m.reg, eng_m.topo, B, device, dtype, s_rng, init_tick=0)
        eng_m.state = st
        eng_m.rng_bg = RngBundle(int(rng_base) + 11)
        eng_m.rng_release = RngBundle(int(rng_base) + 22)
        eng_m.rng_state_init = s_rng
        eng_m.stim_buffer = torch.zeros((B, eng_m.N), device=device, dtype=dtype)
        eng_m.rule.sync_tau_to_state(eng_m.state)
        task = LadderTask(
            cfg.task, dt_ms, rung, eng_m.topo.positions,
            torch.tensor(eng_m.topo.phenotype_cell["is_exc"], dtype=torch.float32, device=device),
            stream_seed=int(stream_list[0]), subset_seed=int(rng_base) % 100000,
            phase_origin_tick=0, reversible=False, stream_seeds=[int(s) for s in stream_list],
            contingency_seeds=[int(c) for c in cont_list], contingency_seed=int(cont_list[0]),
        )
        eng_m.set_task(task)
        eng_m.plasticity_enabled = True
        eng_m.modulator_gain = 1.0
        return task

    sa_idx = int(eng_m.reg.e_idx("s_ampa"))

    def eval_val() -> dict[str, float]:
        sd_before = cpu_clone_tree(eng_m.rule.state_dict())
        eng_m.rule.set_frozen(True)
        lt_list, s_end_list, mr_list = [], [], []
        try:
            with torch.no_grad():
                for vi, (rb, vss, vcs) in enumerate(val_specs):
                    task = fresh_episode(rb, vss, vcs)
                    spk, v = rollout_window(eng_m, T_val, surrogate=False)
                    th, bids = task.loss_target_rate_hz_and_bins(0, T_val, B, tgt_hi, tgt_lo, first_scored_trial=1)
                    assert int(bids.max().item()) == int(hp["val_trials"]) - 2, "val bin_ids must be contiguous 0..val_trials-2"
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
        assert _model_sd_equal(sd_before, eng_m.rule.state_dict()), "validation changed f_theta weights"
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
        ep_seed = int(seed) * 100003 + ep * 7919 + 17
        ss_b = [int(seed) * 1009 + ep * 100000 + b * 37 + 1000 for b in range(B)]
        cs_b = balanced_contingency_seeds_ladder(rung, B, int(seed) * 977 + ep * 13 + 3000, fixed_c_plus=fixed_cp)
        task = fresh_episode(ep_seed, ss_b, cs_b)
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
            assert int(bids.max().item()) == K_bptt - 1, f"train bin_ids not contiguous 0..{K_bptt-1}: max={int(bids.max())}"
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
                    f"[ENG-FUNC meta {label}] ep {ep+1}/{max_updates} val_task={vp['val_loss_task']:.2f} ema={ema_prev:.2f} "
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
    rule_holder = MicrocircuitEngine(cfg, B=1, device=device, dtype=dtype, topology=topo)
    rule_holder.rule.load_state_dict(sd_for_life)
    rule_holder.rule.set_frozen(True)
    life_init_sd, rule_meta = build_life_init_snapshot(
        cfg_d, rung, rule_holder.rule, seed, topo,
        arm_label="ENG-FUNC", mechanism_origin="meta_learned_functional_objective", training_signal=FUNC_TRAIN_SIGNAL,
    )
    for k in sd_for_life["model"]:
        assert torch.equal(life_init_sd["rule"]["model"][k], sd_for_life["model"][k]), "life_init rule weights mismatch sd_for_life"

    out_dir = eng.ENG_DIR / str(hp.get("ckpt_subdir", "func"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    meta_params_record = dict(hp)
    meta_params_record["loss_mode"] = "segment_rate"
    meta_params_record["episode_trials"] = episode_trials
    meta_params_record["episode_ms"] = episode_ticks * dt_ms
    ckpt = {
        "kind": "eng_func_meta_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "rung": rung, "arm": "ENG-FUNC", "arm_label": "ENG-FUNC", "base_arm": "E-strict",
        "seed": int(seed), "label": label,
        "cfg_dict": cfg_d, "meta_params": meta_params_record,
        "bptt_horizon_ms": float(bptt_horizon_ms), "episode_ms": float(episode_ticks * dt_ms),
        "life_init_engine_sd": life_init_sd, "rule_meta": rule_meta, "life_stream_seed": int(life_init_sd["task"]["stream_seed"]),
        "f_theta_sd_for_life": sd_for_life, "final_sd": final_sd, "best_val_sd": best_val_sd,
        "converged_stop": bool(converged_stop), "n_updates_executed": int(n_done),
        "val_loss_untrained": float(val_loss_untrained), "final_ema_val_loss": float(ema_prev),
        "best_val_loss_task": float(best_val_lt), "best_update": int(best_update),
        "final_val_loss_task": float(val_curve[-1]["val_loss_task"]),
        "training_signal": FUNC_TRAIN_SIGNAL,
        "curve": curve, "val_curve": val_curve,
        "wall_sec": float(time.perf_counter() - t0),
    }
    save_checkpoint_file(ckpt, str(ck_path))
    import hashlib

    sha = hashlib.sha256(ck_path.read_bytes()).hexdigest()
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "seed": int(seed), "ckpt_path": str(ck_path), "ckpt_sha256": sha,
        "cfg_dict": cfg_d, "hp": dict(hp), "meta_params": meta_params_record,
        "bptt_horizon_ms": float(bptt_horizon_ms), "episode_ms": float(episode_ticks * dt_ms),
        "training_signal": FUNC_TRAIN_SIGNAL,
        "converged_stop": bool(converged_stop), "n_updates_executed": int(n_done),
        "best_update": int(best_update), "val_loss_untrained": float(val_loss_untrained),
        "final_ema_val_loss": float(ema_prev), "best_val_loss_task": float(best_val_lt),
        "final_val_loss_task": float(val_curve[-1]["val_loss_task"]),
        "final_ema_over_untrained_ratio": float(ema_prev / val_loss_untrained),
        "nonfinite_loss_skips": nonfinite_loss_skips, "nonfinite_grad_skips": nonfinite_grad_skips,
        "val_curve": val_curve, "last_curve_rows": curve[-20:], "wall_sec": float(time.perf_counter() - t0),
    }


def train_and_life_eng_func_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Pilot helper: train one seed then run standard ladder life worker on its saved checkpoint."""
    tr = train_eng_func_worker(job)
    lp = job.get("life_params") or {"n_life_trials": 40, "n_probe_fit_trials": 24, "n_probe_test_trials": 40}
    life = eval_ladder_trained_seed_worker({
        "ckpt_path": tr["ckpt_path"], "life_params": dict(lp), "num_threads": int(job["hp"].get("num_threads_per_worker", 1)),
    })
    manifest = validate_manifest(life.pop("manifest"))
    return {"train": tr, "life_rec": life, "manifest": manifest}


def eval_eng_func_life_dispatch(item: dict[str, Any]) -> dict[str, Any]:
    """Pool dispatcher returning tagged life records (stripped of manifest into mans by caller)."""
    kind = str(item["kind"])
    if kind == "A":
        rec = eval_ladder_A_worker(item["payload"])
    elif kind in ("ENG-FUNC", "ENG-FUNC-ext80"):
        rec = eval_ladder_trained_seed_worker(item["payload"])
    else:
        raise ValueError(f"unknown life dispatch kind {kind!r}")
    m = rec.pop("manifest")
    m = validate_manifest(m)
    return {"tag": list(item["tag"]), "kind": kind, "rec": rec, "manifest": m}


def summarize_func_life_records(records: list[dict[str, Any]], rung: str = "P0") -> dict[str, Any]:
    recs = copy.deepcopy(records)
    s = summarize_ladder_arm_life_runs(recs, rung)
    s.pop("emergent_reward_gated_credit_assignment_supported", None)
    s["note_on_mechanical_flags"] = (
        "above_chance_vs_no_learning_preregistered and contingent_exceeds_shuffled_and_zero_modulator_mean are "
        "mechanical group statistics computed by summarize_ladder_arm_life_runs on this population; for "
        "engineering acceptance only compute_eg3_gate and compute_eg4_gate booleans count, and even all-pass "
        "here is engineering validation on dev seeds, not scientific emergence evidence."
    )
    return s


def compute_eg3_gate(func_summary: dict[str, Any], life_records: list[dict[str, Any]], n_meta_converged_stop: int, precond_pass: bool, expected_n_seeds: int = 8) -> tuple[bool, dict[str, bool]]:
    pl777 = func_summary["paired_vs_no_learning"]["777"]["contingent"]
    plind = func_summary["paired_vs_no_learning"]["ind"]["contingent"]
    above_chance_explicit = bool(
        pl777["diff_summary"]["mean"] > 0.0
        and pl777["permutation_p_one_sided"] < 0.05
        and plind["diff_summary"]["mean"] > 0.0
    )
    n_f_unch = sum(1 for r in life_records if r["f_theta_unchanged_all_life_arms"])
    n_probes_canon_ok = sum(
        1 for r in life_records if all(v["probes_left_canonical_tick_unchanged"] for v in r["life_arms"].values())
    )
    checks = {
        "objective_alignment_precondition_pass": bool(precond_pass),
        "n_seeds_5part_converged_ge_6": int(func_summary["n_seeds_converged_functional_5part"]) >= 6,
        "above_chance_vs_no_learning_preregistered": bool(func_summary["above_chance_vs_no_learning_preregistered"]) and above_chance_explicit,
        "f_theta_bitwise_unchanged_all_seeds": int(n_f_unch) == int(expected_n_seeds) and bool(func_summary["f_theta_unchanged_all"]),
        "life_init_bitwise_equal_all": bool(func_summary["life_init_bitwise_equal_all"]),
        "probes_left_canonical_unchanged_all_seeds": int(n_probes_canon_ok) == int(expected_n_seeds),
        "meta_train_converged_stop_seeds_ge_6": int(n_meta_converged_stop) >= 6,
        "n_seeds_equals_expected": int(len(life_records)) == int(expected_n_seeds) and int(func_summary["n_seeds"]) == int(expected_n_seeds),
    }
    return all(checks.values()), checks


def compute_eg4_gate(func_summary: dict[str, Any], life_records: list[dict[str, Any]]) -> tuple[bool, dict[str, bool], dict[str, Any]]:
    cc = func_summary["contingent_contrasts"]
    pl = func_summary["paired_vs_no_learning"]
    pp = func_summary["per_life_arm_probes"]
    cs777 = cc["777"]["contingent_minus_shuffled_M_env"]
    cz777 = cc["777"]["contingent_minus_zero_modulator"]
    cs_ind = cc["ind"]["contingent_minus_shuffled_M_env"]
    cz_ind = cc["ind"]["contingent_minus_zero_modulator"]
    s_d_c = pp["contingent"]["s_ampa_delta_mean"]["mean"]
    s_d_sh = pp["shuffled_M_env"]["s_ampa_delta_mean"]["mean"]
    s_d_zm = pp["zero_modulator"]["s_ampa_delta_mean"]["mean"]
    s_end_c_mean = float(np.mean([float(r["life_arms"]["contingent"]["s_ampa_end_mean"]) for r in life_records]))
    s_init_nl_mean = float(np.mean([float(r["life_arms"]["no_learning"]["s_ampa_init_mean"]) for r in life_records]))

    g_cont = pl["777"]["contingent"]["diff_summary"]["mean"]
    g_shuf = pl["777"]["shuffled_M_env"]["diff_summary"]["mean"]
    g_zm = pl["777"]["zero_modulator"]["diff_summary"]["mean"]
    g_cont_ind = pl["ind"]["contingent"]["diff_summary"]["mean"]
    g_shuf_ind = pl["ind"]["shuffled_M_env"]["diff_summary"]["mean"]
    g_zm_ind = pl["ind"]["zero_modulator"]["diff_summary"]["mean"]

    checks = {
        "cont_minus_shuf_777_mean_pos": bool(cs777["diff_summary"]["mean"] > 0.0),
        "cont_minus_shuf_777_perm_p_lt_0p05": bool(cs777["permutation_p_one_sided"] < 0.05),
        "cont_minus_zm_777_mean_pos": bool(cz777["diff_summary"]["mean"] > 0.0),
        "cont_minus_zm_777_perm_p_lt_0p05": bool(cz777["permutation_p_one_sided"] < 0.05),
        "cont_minus_shuf_ind_mean_pos": bool(cs_ind["diff_summary"]["mean"] > 0.0),
        "cont_minus_zm_ind_mean_pos": bool(cz_ind["diff_summary"]["mean"] > 0.0),
        "s_delta_cont_gt_shuf": bool(s_d_c > s_d_sh),
        "s_delta_cont_gt_zm": bool(s_d_c > s_d_zm),
        "s_end_cont_gt_no_learning_init_mean": bool(s_end_c_mean > s_init_nl_mean),
        "gain_shuf_lt_30pct_cont_gain": bool(g_shuf < 0.3 * g_cont),
        "gain_zm_lt_30pct_cont_gain": bool(g_zm < 0.3 * g_cont),
    }
    metrics = {
        "cont_minus_shuf_777_mean_hz": float(cs777["diff_summary"]["mean"]),
        "cont_minus_shuf_777_perm_p": float(cs777["permutation_p_one_sided"]),
        "cont_minus_zm_777_mean_hz": float(cz777["diff_summary"]["mean"]),
        "cont_minus_zm_777_perm_p": float(cz777["permutation_p_one_sided"]),
        "cont_minus_shuf_ind_mean_hz": float(cs_ind["diff_summary"]["mean"]),
        "cont_minus_zm_ind_mean_hz": float(cz_ind["diff_summary"]["mean"]),
        "s_delta_cont_mean": float(s_d_c), "s_delta_shuf_mean": float(s_d_sh), "s_delta_zm_mean": float(s_d_zm),
        "s_end_cont_mean": float(s_end_c_mean), "s_init_no_learning_mean": float(s_init_nl_mean),
        "gain_cont_vs_nl_777_hz": float(g_cont), "gain_shuf_vs_nl_777_hz": float(g_shuf), "gain_zm_vs_nl_777_hz": float(g_zm),
        "shuf_gain_over_cont_ratio_777": float(g_shuf / g_cont) if g_cont != 0 else None,
        "zm_gain_over_cont_ratio_777": float(g_zm / g_cont) if g_cont != 0 else None,
        "shuf_gain_over_cont_ratio_ind": float(g_shuf_ind / g_cont_ind) if g_cont_ind != 0 else None,
        "zm_gain_over_cont_ratio_ind": float(g_zm_ind / g_cont_ind) if g_cont_ind != 0 else None,
    }
    return all(checks.values()), checks, metrics
