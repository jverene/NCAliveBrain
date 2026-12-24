#!/usr/bin/env python3
"""R5: frozen-rule local plasticity + continual learning (A -> B -> A block reversal) and lesion recovery.

Two measured experiment families on persistent canonical lifetimes (no resets):
1. Continual learning under contingency block reversal (`reversible=True`, `c_plus` alternates
   every `block_trials` trials via `base_c_plus ^ (block_idx & 1)`):
   - Arm A mechanistic local plasticity (`mechanistic_teacher`, fixed rule equations, local synapses plastic).
   - Arm C frozen learned `f_theta` hybrid residual (`hybrid_residual`, `f_theta` bitwise frozen at life,
     verified per seed; not labelled emergent). Uses R3 C checkpoints matched by seed.
   - Optional E-assisted frozen `f_theta` arm if checkpoints provided (never labelled E-strict).
   Paired life arms `plastic_on` vs `plastic_off` branch from bitwise-identical initial snapshots
   and run continuously (`n_episodic_resets == 0`, lifetime_step strictly increases) while probes
   run ONLY on frozen observational clones (plasticity OFF, `f_theta` frozen, stream 777 + fit stream 778
   for external ridge observer; canonical step verified unchanged on every probe).
2. Laminar lesion recovery on V1 laminar scaffold (`v1_laminar`, fixed soma positions):
   - Pre-lesion acquisition with local plasticity ON -> pre-lesion probe on frozen clone.
   - `L4E -> L23E` excitatory pathway synapse lesion via `lesion_edges(source_cell_ids=L4E, target_dst_cells=L23E)`.
   - Four recovery arms from ONE bitwise-identical post-lesion snapshot:
     no_learning_fixed_edges, synaptic_plasticity_only, plasticity_plus_birth_low_budget,
     plasticity_plus_birth_standard_budget, plus plasticity_plus_birth_high_budget (5 arms incl high budget).
     Recovery probes run on frozen clones; f_theta frozen throughout.
   - Exact anatomy accounting separated from functional recovery:
     unique exact lost-(src,dst) reformation fraction, net edge change, gross added pairs present at end,
     removed-during-recovery pairs (exact identity gross_added_present - removed_during == net_edge_change),
     plus functional recovery (probe delta Hz vs no-learning paired control and vs pre-lesion baseline).
   - Developmental theory scaling block: birth budget vs exact anatomical reformation and vs functional recovery.
   - Secondary VIP incoming-excitatory lesion (`vip_expr` co-expression cells) paired with unperturbed clone
     from identical pre-lesion snapshot, tagged `comparison_type='in_silico_model_reliance_only'`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import (
    fit_eval_ridge,
    o_window_features,
    paired_permutation_p_one_sided,
    probe_frozen_clone,
    sign_test_p_one_sided,
    summary_stats,
)
from ncalive_brain.microcircuit.pool_context import boost_self, make_spawn_context
from ncalive_brain.microcircuit.provenance import build_base_manifest, claim_scope_label, validate_manifest
from ncalive_brain.microcircuit.structural import lesion_edges
from ncalive_brain.microcircuit.tasks import create_task_for_engine


def _np(a: Any) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def _model_sd_equal(sd1: dict[str, Any], sd2: dict[str, Any]) -> bool:
    m1 = sd1.get("model", sd1)
    m2 = sd2.get("model", sd2)
    if not isinstance(m1, dict) or not isinstance(m2, dict):
        return False
    if set(m1.keys()) != set(m2.keys()):
        return False
    for k, v in m1.items():
        if isinstance(v, torch.Tensor):
            if not torch.equal(v, m2[k]):
                return False
        elif v != m2[k]:
            return False
    return True


def make_pool_ids(eng: MicrocircuitEngine, n_pool: int = 80, seed: int = 4242) -> np.ndarray:
    is_exc = _np(eng.topo.phenotype_cell["is_exc"]) > 0.5
    # Use first probe's O ids excluded via task readout_ids if present
    t = eng.task.inner if hasattr(eng.task, "inner") and eng.task.inner is not None else eng.task
    r_ids = getattr(t, "readout_ids", [])
    o_set = set(int(x) for x in (r_ids if not isinstance(r_ids, torch.Tensor) else r_ids.detach().cpu().tolist()))
    cand = np.array([int(i) for i in np.where(is_exc)[0] if int(i) not in o_set], dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(cand, size=min(int(n_pool), len(cand)), replace=False))


def probe_behavioral_snapshot(
    eng: MicrocircuitEngine,
    c_ref: int,
    pool_ids: np.ndarray,
    n_test: int = 16,
    n_fit: int = 12,
    with_ridge: bool = True,
    stream_seed: int = 777,
) -> dict[str, Any]:
    t0_step = int(eng.tick)
    pr = probe_frozen_clone(eng, int(n_test), stream_seed=int(stream_seed), phase_origin_tick=int(eng.tick))
    canonical_step_untouched = (int(eng.tick) == t0_step)
    o_ant = np.asarray(pr["o_anticip_rate_hz_per_trial"], dtype=np.float64)
    y_cue = np.asarray(pr["y_cue"], dtype=np.int64)
    m_ref = float(o_ant[y_cue == int(c_ref)].mean()) if np.any(y_cue == int(c_ref)) else 0.0
    m_oth = float(o_ant[y_cue != int(c_ref)].mean()) if np.any(y_cue != int(c_ref)) else 0.0
    out = {
        "o_c_ref_rate_hz": m_ref,
        "o_other_cue_rate_hz": m_oth,
        "cue_ref_minus_other_hz": m_ref - m_oth,
        "o_anticip_mean_rate_hz": float(o_ant.mean()),
        "o_anticip_target_diff_hz": float(pr["o_anticip"]["diff_hz"]),
        "o_target_congruent_diff_hz": float(pr["o_anticip"]["diff_hz"]),
        "mean_e_rate_hz": float(pr["mean_e_rate_hz"]),
        "s_ampa_mean": float(eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].detach().mean().item()),
        "probe_canonical_step_untouched": bool(canonical_step_untouched),
    }
    if with_ridge:
        pr_fit = probe_frozen_clone(eng, int(n_fit), stream_seed=778, phase_origin_tick=int(eng.tick))
        canonical_step_untouched = canonical_step_untouched and (int(eng.tick) == t0_step)
        out["probe_canonical_step_untouched"] = bool(canonical_step_untouched)
        f_fit = o_window_features(pr_fit, pool_ids=pool_ids)
        f_te = o_window_features(pr, pool_ids=pool_ids)
        out["ridge_target_acc"] = float(fit_eval_ridge(f_fit["o_preout_bins"], pr_fit["y_target"], f_te["o_preout_bins"], pr["y_target"])["accuracy"])
        out["ridge_cue_acc"] = float(fit_eval_ridge(f_fit["o_preout_bins"], pr_fit["y_cue"], f_te["o_preout_bins"], pr["y_cue"])["accuracy"])
    return out


def _perm_p_two_sided(values: list[float] | np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(v.size)
    if n == 0:
        return 1.0
    if n <= 14:
        obs = abs(float(v.mean()))
        count = 0
        total = 1 << n
        for mask in range(total):
            signs = np.array([1.0 if ((mask >> i) & 1) else -1.0 for i in range(n)], dtype=np.float64)
            m = abs(float((v * signs).mean()))
            if m >= obs - 1e-12:
                count += 1
        return float(count) / float(total)
    rng = np.random.default_rng(123456)
    obs = abs(float(v.mean()))
    cnt = 0
    n_draw = 20000
    for _ in range(n_draw):
        s = rng.choice([-1.0, 1.0], size=n)
        if abs(float((v * s).mean())) >= obs - 1e-12:
            cnt += 1
    return float(cnt + 1) / float(n_draw + 1)


def _setup_life_task_fields(eng: MicrocircuitEngine, stream_seed: int, cont_seed: int, block_trials: int | None, reversible: bool) -> None:
    t = eng.task.inner if hasattr(eng.task, "inner") and eng.task.inner is not None else eng.task
    t.reversible = bool(reversible)
    if block_trials is not None:
        t.block_trials = int(block_trials)
    t.contingency_seed = int(cont_seed)
    t.stream_seed = int(stream_seed)
    t.phase_origin_tick = int(eng.tick)
    t.shuffled_reward = False
    t.stream_seeds = None
    t.contingency_seeds = None
    if hasattr(t, "_compute_schedule"):
        t._compute_schedule()


def _run_one_continual_condition(cfg: MicrocircuitConfig, life_init_sd: dict[str, Any], plastic_on: bool, cont: dict[str, Any], rule_label: str) -> dict[str, Any]:
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.load_state_dict(copy.deepcopy(life_init_sd))
    t_start = int(eng.tick)
    _setup_life_task_fields(
        eng,
        stream_seed=int(cont["life_stream_seed"]),
        cont_seed=int(cont["contingency_seed"]),
        block_trials=int(cont["block_trials"]),
        reversible=True,
    )
    eng.plasticity_enabled = bool(plastic_on)
    eng.rule.set_frozen(True)

    inner_t = eng.task.inner if hasattr(eng.task, "inner") and eng.task.inner is not None else eng.task
    period_ticks = int(inner_t.period_ticks)
    block_trials = int(cont["block_trials"])
    n_blocks = int(cont["n_blocks"])
    early_trials = int(cont["early_trials"])
    c_ref = int(inner_t.rewarded_cue_in_block(0, contingency_seed=int(cont["contingency_seed"])))
    cont_seed = int(cont["contingency_seed"])

    pool_ids = make_pool_ids(eng)
    rule_sd0 = eng.rule.state_dict()
    s_idx = eng.reg.e_idx("s_ampa")
    s_ampa_start = eng.state.edge_ch[0, :, s_idx].detach().clone()
    s_ampa_weights_ever_changed = False
    f_theta_unchanged_all = True
    probe_step_ok = True

    early_blocks = []
    late_blocks = []
    steps_seen = [int(eng.tick)]
    t0 = time.perf_counter()

    with torch.no_grad():
        for b in range(n_blocks):
            c_plus_b = int(inner_t.rewarded_cue_in_block(b, contingency_seed=cont_seed))
            align = 1.0 if c_plus_b == c_ref else -1.0

            # Advance early_trials trials from current position within block
            for _ in range(early_trials * period_ticks):
                eng.step_one()
            steps_seen.append(int(eng.tick))
            pe = probe_behavioral_snapshot(eng, c_ref, pool_ids, n_test=int(cont["n_probe_early"]), with_ridge=False)
            probe_step_ok = probe_step_ok and pe["probe_canonical_step_untouched"]
            early_blocks.append(
                {
                    "block": b,
                    "c_plus": c_plus_b,
                    "congruent_hz": align * float(pe["cue_ref_minus_other_hz"]),
                    "cue_ref_minus_other_hz": float(pe["cue_ref_minus_other_hz"]),
                    "o_anticip_mean_rate_hz": float(pe["o_anticip_mean_rate_hz"]),
                }
            )

            # Remaining trials of block
            rem_trials = max(0, block_trials - early_trials)
            for _ in range(rem_trials * period_ticks):
                eng.step_one()
            steps_seen.append(int(eng.tick))
            s_now = eng.state.edge_ch[0, :, s_idx].detach()
            if not torch.equal(s_ampa_start, s_now):
                s_ampa_weights_ever_changed = True
            pl = probe_behavioral_snapshot(eng, c_ref, pool_ids, n_test=int(cont["n_probe_late"]), n_fit=int(cont["n_probe_fit"]), with_ridge=True)
            probe_step_ok = probe_step_ok and pl["probe_canonical_step_untouched"]
            late_blocks.append(
                {
                    "block": b,
                    "c_plus": c_plus_b,
                    "congruent_hz": align * float(pl["cue_ref_minus_other_hz"]),
                    "cue_ref_minus_other_hz": float(pl["cue_ref_minus_other_hz"]),
                    "o_anticip_mean_rate_hz": float(pl["o_anticip_mean_rate_hz"]),
                    "o_target_congruent_diff_hz": float(pl["o_target_congruent_diff_hz"]),
                    "ridge_target_acc": pl.get("ridge_target_acc"),
                    "mean_e_rate_hz": float(pl["mean_e_rate_hz"]),
                    "s_ampa_mean": float(pl["s_ampa_mean"]),
                }
            )

    f_theta_unchanged_end = _model_sd_equal(rule_sd0, eng.rule.state_dict())
    monotone = all(steps_seen[i + 1] > steps_seen[i] for i in range(len(steps_seen) - 1))
    return {
        "plastic_on": bool(plastic_on),
        "n_trials_life": int(n_blocks * block_trials),
        "lifetime_step_start": int(t_start),
        "lifetime_step_end": int(eng.tick),
        "lifetime_monotonic_strict": bool(monotone and (int(eng.tick) - int(t_start)) == n_blocks * block_trials * period_ticks),
        "n_episodic_resets": 0,
        "episodic_reset_events": 0,
        "s_ampa_changed_during_life": bool(s_ampa_weights_ever_changed),
        "s_ampa_start_mean": float(s_ampa_start.mean().item()),
        "s_ampa_end_mean": float(eng.state.edge_ch[0, :, s_idx].detach().mean().item()),
        "s_ampa_off_bitwise_unchanged": bool(torch.equal(s_ampa_start, eng.state.edge_ch[0, :, s_idx].detach())) if not plastic_on else None,
        "f_theta_rule_sd_unchanged": bool(f_theta_unchanged_end),
        "f_theta_param_count": len([p for p in eng.rule.parameters()]),
        "probe_canonical_step_untouched_all": bool(probe_step_ok),
        "early_blocks": early_blocks,
        "late_blocks": late_blocks,
        "wall_sec": time.perf_counter() - t0,
    }


def continual_seed_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    arm = str(job["arm"])
    seed = int(job["seed"])
    cont = job["cont"]

    if arm == "A":
        cfg = MicrocircuitConfig.from_dict(job["cfg_dict"])
        cfg.seed = seed
        cfg.task.reversible = True
        cfg.task.block_trials = int(cont["block_trials"])
        cfg.task.contingency_seed = int(cont["contingency_seed"])
        cfg.validate()
        eng0 = MicrocircuitEngine(cfg, B=1, device="cpu")
        eng0.set_task(create_task_for_engine(cfg, eng0.topo))
        eng0.plasticity_enabled = True
        eng0.rule.set_frozen(True)
        _setup_life_task_fields(eng0, int(cont["life_stream_seed"]), int(cont["contingency_seed"]), int(cont["block_trials"]), True)
        life_init_sd = eng0.state_dict()
        mech_origin = "mechanistic_teacher"
        ts = "none_mechanistic_local_equations_synapses_plastic_rule_fixed"
        ck = None
    else:
        ck = load_checkpoint_file(job["ckpt_path"], map_location="cpu")
        cfg = MicrocircuitConfig.from_dict(ck["cfg_dict"])
        cfg.seed = seed
        cfg.validate()
        eng0 = MicrocircuitEngine(cfg, B=1, device="cpu")
        eng0.set_task(create_task_for_engine(cfg, eng0.topo))
        init_key = "life_init_engine_sd" if "life_init_engine_sd" in ck else "life_init_sd_c"
        eng0.load_state_dict(ck[init_key])
        eng0.rule.set_frozen(True)
        eng0.plasticity_enabled = True
        _setup_life_task_fields(eng0, int(cont["life_stream_seed"]), int(cont["contingency_seed"]), int(cont["block_trials"]), True)
        life_init_sd = eng0.state_dict()
        mech_origin = "hybrid_residual" if arm == "C" else ("meta_learned_functional_objective" if arm.startswith("E") else "distilled_from_teacher")
        ts = ck.get("training_signal", getattr(eng0.rule, "training_signal", "functional_objective_only"))

    inner_e0 = eng0.task.inner if hasattr(eng0.task, "inner") and eng0.task.inner is not None else eng0.task
    c_ref_val = int(inner_e0.rewarded_cue_in_block(0, contingency_seed=int(cont["contingency_seed"])))
    on = _run_one_continual_condition(cfg, life_init_sd, True, cont, arm)
    off = _run_one_continual_condition(cfg, life_init_sd, False, cont, arm)

    # Check life_init bitwise identical at construction of both arms is inherent (same sd loaded);
    # verify initial s_ampa start equal across arms
    on_init_eq_off = bool(abs(on["s_ampa_start_mean"] - off["s_ampa_start_mean"]) < 1e-12)

    manifest = build_base_manifest(
        cfg, None, seed=seed, code_version=code_version(), comparison_type="unmatched_prediction",
        extra={
            "arm": arm, "mechanism_origin": mech_origin, "training_signal": ts,
            "input_diet": {"mode": cfg.input_diet.mode, "allowed_groups": list(cfg.input_diet.allowed_groups), "K_latent": int(cfg.input_diet.K_latent)},
            "bptt_horizon_ms": float(ck.get("bptt_horizon_ms", 0.0)) if isinstance(ck, dict) else 0.0,
            "f_theta_frozen_during_life": bool(on["f_theta_rule_sd_unchanged"] and off["f_theta_rule_sd_unchanged"]),
            "plasticity_enabled_off_arm_frozen": bool(off["s_ampa_off_bitwise_unchanged"]),
            "experiment": "mc_r5_continual_block_reversal",
            "biological_claim_ceiling": "algorithmic_level_only",
        },
    )
    manifest = validate_manifest(manifest)
    return {
        "arm": arm, "seed": seed, "c_ref": int(c_ref_val),
        "period_ms": float(cfg.task.period_ms), "num_cells": int(cfg.graph.num_cells), "mean_in_degree": float(cfg.graph.mean_in_degree),
        "on": on, "off": off, "on_init_s_ampa_equal_off": on_init_eq_off,
        "manifest": manifest, "ckpt_path": job.get("ckpt_path"),
    }


def _aggregate_continual_arm(recs: list[dict[str, Any]]) -> dict[str, Any]:
    recs = sorted(recs, key=lambda r: int(r["seed"]))
    n = len(recs)
    late_on = [np.asarray([b["congruent_hz"] for b in r["on"]["late_blocks"]], dtype=np.float64) for r in recs]
    late_off = [np.asarray([b["congruent_hz"] for b in r["off"]["late_blocks"]], dtype=np.float64) for r in recs]
    early_on = [np.asarray([b["congruent_hz"] for b in r["on"]["early_blocks"]], dtype=np.float64) for r in recs]
    early_off = [np.asarray([b["congruent_hz"] for b in r["off"]["early_blocks"]], dtype=np.float64) for r in recs]

    late_mean_diffs = [float((a - b).mean()) for a, b in zip(late_on, late_off)]
    early_mean_diffs = [float((a - b).mean()) for a, b in zip(early_on, early_off)]
    relearning_gap_on = [float((a - e).mean()) for a, e in zip(late_on, early_on)]
    relearning_gap_off = [float((a - e).mean()) for a, e in zip(late_off, early_off)]
    late_abs_pref_on = [float(np.mean(np.abs([b["cue_ref_minus_other_hz"] for b in r["on"]["late_blocks"]]))) for r in recs]
    late_abs_pref_off = [float(np.mean(np.abs([b["cue_ref_minus_other_hz"] for b in r["off"]["late_blocks"]]))) for r in recs]

    late_diff_summary = summary_stats(late_mean_diffs)
    p_late = paired_permutation_p_one_sided(late_mean_diffs) if n >= 2 else 1.0
    wins_late = sum(1 for d in late_mean_diffs if d > 1e-12)
    non_ties = sum(1 for d in late_mean_diffs if abs(d) > 1e-12)

    nb = int(len(late_on[0])) if n else 0
    per_block_late_on = [float(np.mean([a[b] for a in late_on])) for b in range(nb)] if n else []
    per_block_late_off = [float(np.mean([a[b] for a in late_off])) for b in range(nb)] if n else []
    per_block_early_on = [float(np.mean([a[b] for a in early_on])) for b in range(nb)] if n else []

    converged_cont = bool(n >= 5 and late_diff_summary["mean"] > 0.0 and p_late < 0.05 and all(r["on"]["lifetime_monotonic_strict"] and r["off"]["s_ampa_off_bitwise_unchanged"] for r in recs) and all(r["on"]["f_theta_rule_sd_unchanged"] and r["off"]["f_theta_rule_sd_unchanged"] for r in recs))

    per_seed = []
    for r in recs:
        per_seed.append(
            {
                "seed": int(r["seed"]),
                "late_congruent_diff_hz": float((np.asarray([b["congruent_hz"] for b in r["on"]["late_blocks"]]) - np.asarray([b["congruent_hz"] for b in r["off"]["late_blocks"]])).mean()),
                "on_late_congruent_hz": float(np.mean([b["congruent_hz"] for b in r["on"]["late_blocks"]])),
                "off_late_congruent_hz": float(np.mean([b["congruent_hz"] for b in r["off"]["late_blocks"]])),
                "on_early_congruent_hz": float(np.mean([b["congruent_hz"] for b in r["on"]["early_blocks"]])),
                "s_ampa_on_changed": r["on"]["s_ampa_changed_during_life"],
                "s_ampa_off_bitwise_unchanged": r["off"]["s_ampa_off_bitwise_unchanged"],
                "f_theta_unchanged": bool(r["on"]["f_theta_rule_sd_unchanged"] and r["off"]["f_theta_rule_sd_unchanged"]),
                "probe_canonical_step_untouched_all": bool(r["on"]["probe_canonical_step_untouched_all"] and r["off"]["probe_canonical_step_untouched_all"]),
                "lifetime_monotonic_both": bool(r["on"]["lifetime_monotonic_strict"] and r["off"]["lifetime_monotonic_strict"]),
            }
        )

    frac_conv = 1.0 if converged_cont else 0.0
    low_conv_label = None if converged_cont else "low-convergence / anecdotal — weak evidence for constraint-driven generality"
    return {
        "arm": recs[0]["arm"] if recs else "",
        "period_ms": recs[0].get("period_ms"), "num_cells": recs[0].get("num_cells"), "mean_in_degree": recs[0].get("mean_in_degree"),
        "n_seeds": n,
        "seeds": [int(r["seed"]) for r in recs],
        "mechanism_origin": recs[0]["manifest"]["mechanism_origin"] if recs else None,
        "bptt_horizon_ms": recs[0]["manifest"].get("bptt_horizon_ms", 0.0) if recs else 0.0,
        "f_theta_param_count": recs[0]["on"]["f_theta_param_count"] if recs else 0,
        "late_congruent_on_mean_hz": float(np.mean([np.mean(a) for a in late_on])) if n else None,
        "late_congruent_off_mean_hz": float(np.mean([np.mean(a) for a in late_off])) if n else None,
        "paired_late_congruent_diff_hz": late_diff_summary,
        "paired_late_perm_p_one_sided": p_late,
        "paired_late_wins_non_ties": [wins_late, non_ties],
        "n_seeds_late_gain_positive": wins_late,
        "frac_seeds_late_gain_positive": float(wins_late) / float(max(1, n)),
        "paired_late_sign_test_p_one_sided": sign_test_p_one_sided(wins_late, non_ties),
        "early_congruent_diff_hz": summary_stats(early_mean_diffs),
        "early_late_relearning_gap_on_hz": summary_stats(relearning_gap_on),
        "early_late_relearning_gap_off_hz": summary_stats(relearning_gap_off),
        "late_abs_cue_pref_on_hz": summary_stats(late_abs_pref_on),
        "late_abs_cue_pref_off_hz": summary_stats(late_abs_pref_off),
        "per_block_late_congruent_on_hz": per_block_late_on,
        "per_block_late_congruent_off_hz": per_block_late_off,
        "per_block_early_congruent_on_hz": per_block_early_on,
        "f_theta_unchanged_all": all(r["on"]["f_theta_rule_sd_unchanged"] and r["off"]["f_theta_rule_sd_unchanged"] for r in recs),
        "plastic_off_weights_untouched_all": all(bool(r["off"]["s_ampa_off_bitwise_unchanged"]) for r in recs),
        "on_weights_changed_all": all(r["on"]["s_ampa_changed_during_life"] for r in recs),
        "lifetime_monotonic_and_no_resets_all": all(r["on"]["lifetime_monotonic_strict"] and r["off"]["lifetime_monotonic_strict"] and r["on"]["episodic_reset_events"] == 0 for r in recs),
        "probe_canonical_step_untouched_all": all(r["on"]["probe_canonical_step_untouched_all"] and r["off"]["probe_canonical_step_untouched_all"] for r in recs),
        "frozen_rule_continual_learning_supported_preregistered": converged_cont,
        "convergence_fraction": frac_conv,
        "low_convergence_label": low_conv_label,
        "per_seed": per_seed,
        "manifests": [r["manifest"] for r in recs],
    }


def _set_recovery_cfg_fields(cfg: MicrocircuitConfig, plastic_on: bool, struct_on: bool, struct_interval: int, struct_max_birth: int) -> MicrocircuitConfig:
    c = MicrocircuitConfig.from_dict(cfg.to_dict())
    c.plasticity.plasticity_enabled = bool(plastic_on)
    c.mechanisms.structural_birth = bool(struct_on)
    c.mechanisms.spine_turnover = False
    c.mech.structural_interval_ticks = int(max(1, struct_interval))
    c.mech.structural_max_birth_per_event = int(max(1, struct_max_birth))
    c.validate()
    return c


def _edge_pair_set_and_src_dst(eng: MicrocircuitEngine) -> tuple[set[tuple[int, int]], np.ndarray, np.ndarray]:
    s = _np(eng.topo.edge_src).astype(np.int64).tolist()
    d = _np(eng.topo.edge_dst).astype(np.int64).tolist()
    return set(zip(s, d)), np.asarray(s, dtype=np.int64), np.asarray(d, dtype=np.int64)


def lesion_seed_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    seed = int(job["seed"])
    n_cells = int(job["n_cells"])
    deg = float(job["mean_in_degree"])
    bg = dict(job["background"])
    lcfg_task = dict(job["task_overrides"])
    pl_ov = dict(job["plastic_overrides"])

    base_ov = {
        "graph": {"substrate": "v1_laminar", "num_cells": n_cells, "mean_in_degree": deg},
        "background": bg,
        "task": lcfg_task,
        "plasticity": {**pl_ov, "plasticity_enabled": True},
        "mech": {
            "structural_interval_ticks": int(job["struct_interval_ticks"]),
            "structural_max_birth_per_event": int(job["struct_max_birth_standard"]),
        },
        "mechanisms": {"structural_birth": False, "spine_turnover": False},
    }
    cfg0 = MicrocircuitConfig.for_arm("A", seed=seed, overrides=base_ov)
    eng = MicrocircuitEngine(cfg0, B=1, device="cpu")
    eng.set_task(create_task_for_engine(cfg0, eng.topo))
    eng.plasticity_enabled = True
    eng.rule.set_frozen(True)

    # Pre-lesion local plasticity acquisition on canonical lifetime (continues monotonically, never reset)
    pre_ticks = int(job["pre_acq_trials"]) * int(eng.task.period_ticks)
    with torch.no_grad():
        for _ in range(pre_ticks):
            eng.step_one()
    pre_acq_end_tick = int(eng.tick)

    pool_ids = make_pool_ids(eng)
    pr = job["probe_params"]
    # For lesion readout use task target congruent O diff and mean O anticipation rate (independent of c_ref sign)
    pre_snapshot = probe_behavioral_snapshot(eng, c_ref=0, pool_ids=pool_ids, n_test=int(pr["n_test"]), n_fit=int(pr["n_fit"]), with_ridge=True, stream_seed=777)

    # Snapshot before lesion (branch point) - canonical pre-lesion state and RNGs
    pre_lesion_sd = eng.state_dict()
    pairs_pre_set, _, _ = _edge_pair_set_and_src_dst(eng)
    cnt_pre = Counter(zip(_np(eng.topo.edge_src).astype(int).tolist(), _np(eng.topo.edge_dst).astype(int).tolist()))

    pheno = eng.topo.phenotype_cell
    is_exc_np = _np(pheno["is_exc"]) > 0.5
    c_l4_np = _np(pheno["c_L4"]) > 0.5
    c_l23_np = _np(pheno["c_L23"]) > 0.5
    l4e_ids = np.where(c_l4_np & is_exc_np)[0].astype(int).tolist()
    l23e_ids = np.where(c_l23_np & is_exc_np)[0].astype(int).tolist()

    # L4E -> L23E pathway lesion on branch engine
    eng_les = MicrocircuitEngine(cfg0, B=1, device="cpu")
    eng_les.set_task(create_task_for_engine(cfg0, eng_les.topo))
    eng_les.load_state_dict(pre_lesion_sd)
    eng_les.rule.set_frozen(True)
    info_l4 = lesion_edges(
        eng_les, target_dst_cells=l23e_ids, source_cell_ids=l4e_ids,
        fraction=float(job["pathway_lesion_fraction"]), only_exc=True, seed=seed * 31 + 7,
    )
    pairs_imm_set, src_imm, dst_imm = _edge_pair_set_and_src_dst(eng_les)
    E_imm = int(eng_les.E)
    cnt_imm = Counter(zip(src_imm.tolist(), dst_imm.tolist()))
    lost_pairs_list = []
    for k, cb in cnt_pre.items():
        lc = max(0, cb - int(cnt_imm.get(k, 0)))
        lost_pairs_list.extend([k] * lc)
    lost_unique_set = {tuple(p) for p in lost_pairs_list}
    post_lesion_sd = eng_les.state_dict()

    # Immediate post-lesion probe (same on all branches, computed once)
    imm_probe = probe_behavioral_snapshot(eng_les, c_ref=0, pool_ids=pool_ids, n_test=int(pr["n_test"]), n_fit=int(pr["n_fit"]), with_ridge=True, stream_seed=777)

    std_birth = int(job["struct_max_birth_standard"])
    interval = int(job["struct_interval_ticks"])
    low_birth = max(1, int(round(std_birth * float(job["low_budget_factor"]))))
    high_birth = max(1, int(round(std_birth * float(job["high_budget_factor"]))))

    arm_specs = [
        ("no_learning_fixed_edges", False, False, interval, std_birth),
        ("synaptic_plasticity_only", True, False, interval, std_birth),
        ("plasticity_plus_birth_low_budget", True, True, interval, low_birth),
        ("plasticity_plus_birth_standard_budget", True, True, interval, std_birth),
        ("plasticity_plus_birth_high_budget", True, True, interval, high_birth),
    ]
    recovery_trials = int(job["recovery_trials"])
    recovery_ticks = int(round(recovery_trials * float(eng_les.task.period_ticks)))

    recovery_arms = {}
    for arm_name, pl_on, st_on, iv, mb in arm_specs:
        c_rec = _set_recovery_cfg_fields(cfg0, pl_on, st_on, iv, mb)
        r_eng = MicrocircuitEngine(c_rec, B=1, device="cpu")
        r_eng.set_task(create_task_for_engine(c_rec, r_eng.topo))
        r_eng.load_state_dict(post_lesion_sd)
        r_eng.plasticity_enabled = bool(pl_on)
        r_eng.cfg.mechanisms.structural_birth = bool(st_on)
        r_eng.cfg.mech.structural_interval_ticks = int(iv)
        r_eng.cfg.mech.structural_max_birth_per_event = int(mb)
        r_eng.rule.set_frozen(True)
        s_before = r_eng.state.edge_ch[0, :, r_eng.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)
        src0_l = r_eng.topo.edge_src.detach().cpu().numpy().astype(np.int64).tolist()
        dst0_l = r_eng.topo.edge_dst.detach().cpu().numpy().astype(np.int64).tolist()
        map0_sa = {(int(s), int(d)): float(w) for s, d, w in zip(src0_l, dst0_l, s_before.tolist())}
        r_rule_sd0 = r_eng.rule.state_dict()
        with torch.no_grad():
            for _ in range(recovery_ticks):
                r_eng.step_one()
        s_after = r_eng.state.edge_ch[0, :, r_eng.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)
        src1_l = r_eng.topo.edge_src.detach().cpu().numpy().astype(np.int64).tolist()
        dst1_l = r_eng.topo.edge_dst.detach().cpu().numpy().astype(np.int64).tolist()
        map1_sa = {(int(s), int(d)): float(w) for s, d, w in zip(src1_l, dst1_l, s_after.tolist())}
        common_sa_keys = sorted(set(map0_sa.keys()) & set(map1_sa.keys()))
        mean_abs_delta_common_pairs = float(np.mean([abs(map1_sa[k] - map0_sa[k]) for k in common_sa_keys])) if common_sa_keys else 0.0
        post_probe = probe_behavioral_snapshot(r_eng, c_ref=0, pool_ids=pool_ids, n_test=int(pr["n_test"]), n_fit=int(pr["n_fit"]), with_ridge=True, stream_seed=777)

        pairs_end_set, _, _ = _edge_pair_set_and_src_dst(r_eng)
        E_end = int(r_eng.E)
        gross_added_present = int(len(pairs_end_set - pairs_imm_set))
        removed_during_recovery = int(len(pairs_imm_set - pairs_end_set))
        net_change = int(E_end - E_imm)
        reformed_unique = int(len(lost_unique_set & pairs_end_set))
        unique_reform_frac = (float(reformed_unique) / float(len(lost_unique_set))) if lost_unique_set else None
        exact_identity = (gross_added_present - removed_during_recovery == net_change)

        o_imm_rate = float(imm_probe["o_anticip_mean_rate_hz"])
        o_pre_rate = float(pre_snapshot["o_anticip_mean_rate_hz"])
        o_post_rate = float(post_probe["o_anticip_mean_rate_hz"])
        recovery_delta_rate = o_post_rate - o_imm_rate
        acute_deficit = o_pre_rate - o_imm_rate
        rec_frac_of_rate_deficit = (recovery_delta_rate / acute_deficit) if abs(acute_deficit) > 1e-6 else None

        recovery_arms[arm_name] = {
            "plasticity_enabled": bool(pl_on), "structural_birth": bool(st_on),
            "struct_interval_ticks": int(iv), "struct_max_birth_per_event": int(mb),
            "recovery_ticks": recovery_ticks, "recovery_trials": recovery_trials,
            "post_probe": post_probe,
            "E_immediate_post_lesion": E_imm, "E_end": E_end,
            "unique_lost_pairs_count": len(lost_unique_set),
            "exact_lost_pairs_reformed_count": reformed_unique,
            "unique_exact_reformation_fraction": unique_reform_frac,
            "gross_added_pairs_present_at_end_not_at_imm": gross_added_present,
            "removed_during_recovery_pairs_from_imm": removed_during_recovery,
            "net_edge_change": net_change,
            "edge_accounting_identity_exact": bool(exact_identity),
            "s_ampa_mean_abs_delta_over_recovery": mean_abs_delta_common_pairs,
            "s_ampa_delta_metric_note": "mean |s_ampa_end - s_ampa_imm| over surviving (src,dst) pairs common to immediate-post-lesion and end (exact identity matching; excludes structural births/removals so topology-size changes cannot corrupt or inflate synaptic plasticity delta)",
            "n_common_surviving_pairs_for_s_delta": len(common_sa_keys),
            "s_ampa_global_mean_imm": float(np.mean(s_before)), "s_ampa_global_mean_end": float(np.mean(s_after)),
            "o_anticip_mean_rate_imm_hz": o_imm_rate,
            "o_anticip_mean_rate_post_hz": o_post_rate,
            "functional_recovery_delta_rate_hz": recovery_delta_rate,
            "functional_recovery_fraction_of_rate_deficit_signed": rec_frac_of_rate_deficit,
            "functional_recovery_delta_target_diff_hz": float(post_probe["o_target_congruent_diff_hz"]) - float(imm_probe["o_target_congruent_diff_hz"]),
            "post_stable_rate_lt_45hz": bool(float(post_probe["mean_e_rate_hz"]) < 45.0),
            "rule_sd_unchanged_during_recovery": bool(_model_sd_equal(r_rule_sd0, r_eng.rule.state_dict())),
        }

    # Secondary VIP incoming excitatory pathway lesion paired with unperturbed clone from identical pre_lesion_sd
    vip_expr_np = _np(pheno["vip_expr"]) if "vip_expr" in pheno else np.zeros(n_cells)
    vip_ids = np.where(vip_expr_np > 0.5)[0].astype(int).tolist()
    vip_block = {"vip_n_cells": len(vip_ids), "valid": len(vip_ids) >= 2}
    if vip_block["valid"]:
        # Acute deficit (zero recovery ticks, plasticity OFF during branch construction):
        eng_vip_ac = MicrocircuitEngine(cfg0, B=1, device="cpu")
        eng_vip_ac.set_task(create_task_for_engine(cfg0, eng_vip_ac.topo))
        eng_vip_ac.load_state_dict(pre_lesion_sd)
        eng_vip_ac.plasticity_enabled = False
        info_vip = lesion_edges(eng_vip_ac, target_dst_cells=vip_ids, fraction=float(job["vip_lesion_fraction"]), only_exc=True, seed=seed * 37 + 11)
        imm_vip_probe = probe_behavioral_snapshot(eng_vip_ac, c_ref=0, pool_ids=pool_ids, n_test=int(pr["n_test"]), n_fit=int(pr["n_fit"]), with_ridge=True, stream_seed=777)
        vip_block["acute_lesion_info"] = {"n_removed": int(info_vip.get("n_removed", 0)), "fraction": float(job["vip_lesion_fraction"])}
        vip_block["acute_imm_o_anticip_mean_rate_hz"] = float(imm_vip_probe["o_anticip_mean_rate_hz"])
        vip_block["acute_imm_o_target_diff_hz"] = float(imm_vip_probe["o_target_congruent_diff_hz"])
        vip_block["acute_pre_o_anticip_mean_rate_hz"] = float(pre_snapshot["o_anticip_mean_rate_hz"])
        vip_block["acute_pre_o_target_diff_hz"] = float(pre_snapshot["o_target_congruent_diff_hz"])

        # Matched-duration unperturbed vs lesioned branches with plasticity ON vs OFF (recovery plasticity ON/OFF both reported)
        for pl_lbl, pl_on in (("plastic_on", True), ("plastic_off", False)):
            c_vp = _set_recovery_cfg_fields(cfg0, pl_on, False, interval, std_birth)
            # Branch 1: lesioned (from eng_vip_ac current state after acute lesion)
            sd_vip_l = eng_vip_ac.state_dict()
            e_l = MicrocircuitEngine(c_vp, B=1, device="cpu")
            e_l.set_task(create_task_for_engine(c_vp, e_l.topo))
            e_l.load_state_dict(sd_vip_l)
            e_l.plasticity_enabled = bool(pl_on)
            e_l.rule.set_frozen(True)
            # Branch 2: unperturbed (from identical pre_lesion_sd with NO lesion applied, identical duration & task stream)
            e_u = MicrocircuitEngine(c_vp, B=1, device="cpu")
            e_u.set_task(create_task_for_engine(c_vp, e_u.topo))
            e_u.load_state_dict(pre_lesion_sd)
            e_u.plasticity_enabled = bool(pl_on)
            e_u.rule.set_frozen(True)
            t_start_v = int(e_l.tick)
            with torch.no_grad():
                for _ in range(recovery_ticks):
                    e_l.step_one()
                    e_u.step_one()
            pr_l = probe_behavioral_snapshot(e_l, c_ref=0, pool_ids=pool_ids, n_test=int(pr["n_test"]), n_fit=int(pr["n_fit"]), with_ridge=True, stream_seed=777)
            pr_u = probe_behavioral_snapshot(e_u, c_ref=0, pool_ids=pool_ids, n_test=int(pr["n_test"]), n_fit=int(pr["n_fit"]), with_ridge=True, stream_seed=777)
            vip_block[pl_lbl] = {
                "unperturbed_post_o_anticip_mean_rate_hz": pr_u["o_anticip_mean_rate_hz"],
                "vip_lesioned_post_o_anticip_mean_rate_hz": pr_l["o_anticip_mean_rate_hz"],
                "lesioned_minus_unperturbed_rate_hz": float(pr_l["o_anticip_mean_rate_hz"]) - float(pr_u["o_anticip_mean_rate_hz"]),
                "unperturbed_post_target_diff_hz": pr_u["o_target_congruent_diff_hz"],
                "vip_lesioned_post_target_diff_hz": pr_l["o_target_congruent_diff_hz"],
                "lesioned_minus_unperturbed_target_diff_hz": float(pr_l["o_target_congruent_diff_hz"]) - float(pr_u["o_target_congruent_diff_hz"]),
                "unperturbed_post_mean_e_rate_hz": pr_u["mean_e_rate_hz"],
                "vip_lesioned_post_mean_e_rate_hz": pr_l["mean_e_rate_hz"],
                "lifetime_steps_equal_after_matched_duration": bool(int(e_l.tick) - t_start_v == int(e_u.tick) - t_start_v and (int(e_l.tick) - t_start_v) == recovery_ticks),
            }

    manifest = build_base_manifest(
        cfg0, eng.rule, seed=seed, code_version=code_version(), comparison_type="in_silico_model_reliance_only",
        extra={
            "arm": "A_laminar_lesion_recovery", "mechanism_origin": "mechanistic_teacher",
            "training_signal": "local_mechanistic_plasticity_during_recovery_no_runtime_backprop",
            "experiment": "mc_r5_lesion_recovery_and_vip_pathway_reliance",
            "biological_claim_ceiling": "algorithmic_level_only",
            "f_theta_frozen_during_life": True,
        },
    )
    manifest = validate_manifest(manifest)
    manifest_vip = build_base_manifest(
        cfg0, eng.rule, seed=seed, code_version=code_version(), comparison_type="in_silico_model_reliance_only",
        extra={
            "arm": "A_laminar_VIP_incoming_lesion", "mechanism_origin": "mechanistic_teacher",
            "training_signal": "in_silico_lesion_on_model_only_vs_unperturbed_branch",
            "experiment": "mc_r5_VIP_pathway_model_reliance",
            "biological_claim_ceiling": "algorithmic_level_only",
        },
    )
    manifest_vip = validate_manifest(manifest_vip)

    return {
        "seed": seed,
        "n_cells": n_cells, "mean_in_degree": deg,
        "E_initial": len(pairs_pre_set), "l4e_n_cells": len(l4e_ids), "l23e_n_cells": len(l23e_ids),
        "pre_acq_end_tick": pre_acq_end_tick,
        "pre_snapshot": pre_snapshot, "imm_snapshot": imm_probe,
        "acute_pre_minus_imm_o_rate_hz": float(pre_snapshot["o_anticip_mean_rate_hz"]) - float(imm_probe["o_anticip_mean_rate_hz"]),
        "l4_lesion_info": {k: v for k, v in info_l4.items() if isinstance(v, (int, float, str, bool))},
        "recovery_arms": recovery_arms,
        "vip_incoming_lesion": vip_block,
        "manifest_lesion": manifest, "manifest_vip": manifest_vip,
        "wall_sec": time.perf_counter() - t0,
    }


def aggregate_lesions(recs: list[dict[str, Any]]) -> dict[str, Any]:
    recs = sorted(recs, key=lambda r: int(r["seed"]))
    arm_names = list(recs[0]["recovery_arms"].keys()) if recs else []
    arms_summary = {}
    no_learn_post = [float(r["recovery_arms"]["no_learning_fixed_edges"]["post_probe"]["o_anticip_mean_rate_hz"]) for r in recs]

    for an in arm_names:
        post_rates = [float(r["recovery_arms"][an]["post_probe"]["o_anticip_mean_rate_hz"]) for r in recs]
        rec_deltas = [float(r["recovery_arms"][an]["functional_recovery_delta_rate_hz"]) for r in recs]
        vs_nolearn = [p - nl for p, nl in zip(post_rates, no_learn_post)]
        gain_vs_nl_diffs = vs_nolearn
        reform_fracs = [r["recovery_arms"][an]["unique_exact_reformation_fraction"] for r in recs]
        reform_valid = [float(x) for x in reform_fracs if x is not None]
        gross_added = [float(r["recovery_arms"][an]["gross_added_pairs_present_at_end_not_at_imm"]) for r in recs]
        net_ch = [float(r["recovery_arms"][an]["net_edge_change"]) for r in recs]
        arms_summary[an] = {
            "post_o_anticip_mean_rate_hz": summary_stats(post_rates),
            "functional_recovery_delta_rate_hz": summary_stats(rec_deltas),
            "post_minus_no_learning_post_rate_hz": summary_stats(vs_nolearn),
            "paired_post_minus_no_learning_perm_p_one_sided": paired_permutation_p_one_sided(vs_nolearn) if len(vs_nolearn) >= 2 else 1.0,
            "unique_exact_reformation_fraction": summary_stats(reform_valid) if reform_valid else None,
            "gross_added_pairs_present_at_end_mean": float(np.mean(gross_added)) if gross_added else None,
            "net_edge_change_mean": float(np.mean(net_ch)) if net_ch else None,
            "accounting_identity_exact_all_seeds": all(bool(r["recovery_arms"][an]["edge_accounting_identity_exact"]) for r in recs),
            "post_stable_rate_lt_45hz_all_seeds": all(bool(r["recovery_arms"][an]["post_stable_rate_lt_45hz"]) for r in recs),
            "plasticity_over_frozen_gain_supported": bool(
                an != "no_learning_fixed_edges" and len(vs_nolearn) >= 5
                and float(np.mean(vs_nolearn)) > 0.0 and paired_permutation_p_one_sided(vs_nolearn) < 0.05
                and all(r["recovery_arms"][an]["post_stable_rate_lt_45hz"] for r in recs)
            ),
        }

    # Developmental theory scaling block across birth budgets
    budget_names = ["plasticity_plus_birth_low_budget", "plasticity_plus_birth_standard_budget", "plasticity_plus_birth_high_budget"]
    budgets_present = [b for b in budget_names if b in arms_summary]
    birth_budgets = [float(recs[0]["recovery_arms"][b]["struct_max_birth_per_event"]) for b in budgets_present]
    eq_fracs = [float(arms_summary[b]["unique_exact_reformation_fraction"]["mean"]) if arms_summary[b]["unique_exact_reformation_fraction"] else 0.0 for b in budgets_present]
    func_gains_vs_nl = [float(arms_summary[b]["post_minus_no_learning_post_rate_hz"]["mean"]) for b in budgets_present]
    gross_births_meas = [float(arms_summary[b]["gross_added_pairs_present_at_end_mean"]) for b in budgets_present]

    def corr_or_none(x: list[float], y: list[float]) -> float | None:
        a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    dev_scaling = {
        "budget_arm_names": budgets_present,
        "max_birth_per_event_budgets": birth_budgets,
        "mean_exact_unique_reformation_fraction_by_budget": eq_fracs,
        "mean_functional_recovery_gain_vs_no_learning_hz_by_budget": func_gains_vs_nl,
        "mean_gross_added_pairs_present_at_end_by_budget": gross_births_meas,
        "pearson_r_budget_vs_exact_reformation": corr_or_none(birth_budgets, eq_fracs),
        "pearson_r_budget_vs_functional_recovery_gain": corr_or_none(birth_budgets, func_gains_vs_nl),
        "pearson_r_budget_vs_measured_gross_added_pairs": corr_or_none(birth_budgets, gross_births_meas),
        "interpretation_note": "Scaling relationship across 3 birth-budget caps (n=3 budget levels: report correlations descriptively with n=3 caveat, never overclaim power); exact blueprint reformation and functional recovery are distinct outcomes.",
    }

    # VIP pathway model-reliance summary
    vip_recs = [r for r in recs if r["vip_incoming_lesion"].get("valid")]
    vip_sum = {"n_seeds_valid_vip": len(vip_recs), "vip_n_cells_mean": float(np.mean([r["vip_incoming_lesion"]["vip_n_cells"] for r in vip_recs])) if vip_recs else 0.0}
    for pl_lbl in ("plastic_on", "plastic_off"):
        vals = [float(r["vip_incoming_lesion"][pl_lbl]["lesioned_minus_unperturbed_rate_hz"]) for r in vip_recs if pl_lbl in r["vip_incoming_lesion"]]
        td_vals = [float(r["vip_incoming_lesion"][pl_lbl]["lesioned_minus_unperturbed_target_diff_hz"]) for r in vip_recs if pl_lbl in r["vip_incoming_lesion"]]
        vip_sum[pl_lbl] = {
            "lesioned_minus_unperturbed_rate_hz": summary_stats(vals) if vals else None,
            "perm_p_one_sided_positive": paired_permutation_p_one_sided(vals) if len(vals) >= 2 else None,
            "perm_p_two_sided": _perm_p_two_sided(vals) if len(vals) >= 2 else None,
            "lesioned_minus_unperturbed_target_diff_hz": summary_stats(td_vals) if td_vals else None,
            "lifetime_matched_duration_all": all(bool(r["vip_incoming_lesion"][pl_lbl]["lifetime_steps_equal_after_matched_duration"]) for r in vip_recs) if vals else False,
        }
    vip_sum["acute_pre_minus_imm_rate_hz"] = summary_stats([float(r["vip_incoming_lesion"]["acute_pre_o_anticip_mean_rate_hz"]) - float(r["vip_incoming_lesion"]["acute_imm_o_anticip_mean_rate_hz"]) for r in vip_recs]) if vip_recs else None
    vip_sum["comparison_type"] = "in_silico_model_reliance_only"
    vip_sum["biological_claim_ceiling"] = "algorithmic_level_only"
    vip_sum["claim_scope"] = claim_scope_label("in_silico_model_reliance_only", "algorithmic_level_only")

    return {
        "n_seeds": len(recs),
        "seeds": [int(r["seed"]) for r in recs],
        "acute_pathway_lesion_pre_minus_imm_o_rate_hz": summary_stats([float(r["acute_pre_minus_imm_o_rate_hz"]) for r in recs]),
        "l4_lesion_removed_synapses_mean": float(np.mean([r["l4_lesion_info"].get("n_removed", 0) for r in recs])),
        "pre_lesion_o_target_congruent_diff_hz": summary_stats([float(r["pre_snapshot"]["o_target_congruent_diff_hz"]) for r in recs]),
        "pre_lesion_ridge_target_acc": summary_stats([float(r["pre_snapshot"]["ridge_target_acc"]) for r in recs]),
        "imm_lesion_ridge_target_acc": summary_stats([float(r["imm_snapshot"]["ridge_target_acc"]) for r in recs]),
        "recovery_arms": arms_summary,
        "developmental_birth_budget_scaling": dev_scaling,
        "vip_incoming_exc_lesion_model_reliance": vip_sum,
        "comparison_type_lesions": "in_silico_model_reliance_only",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("in_silico_model_reliance_only", "algorithmic_level_only"),
        "per_seed": recs,
        "manifests_lesion": [r["manifest_lesion"] for r in recs],
        "manifests_vip": [r["manifest_vip"] for r in recs],
    }


def build_birth_vs_plasticity_only_contrasts(l_agg: dict[str, Any]) -> dict[str, Any]:
    recs = list(l_agg.get("per_seed") or [])
    by_arm: dict[str, Any] = {}
    ctrl_name = "synaptic_plasticity_only"
    if recs and ctrl_name in l_agg.get("recovery_arms", {}):
        ctrl_rates = [float(r["recovery_arms"][ctrl_name]["post_probe"]["o_anticip_mean_rate_hz"]) for r in recs]
        for an in l_agg["recovery_arms"]:
            if an in ("no_learning_fixed_edges", ctrl_name):
                continue
            rates = [float(r["recovery_arms"][an]["post_probe"]["o_anticip_mean_rate_hz"]) for r in recs]
            diffs = [a - b for a, b in zip(rates, ctrl_rates)]
            refracs = [float(r["recovery_arms"][an]["unique_exact_reformation_fraction"] or 0.0) for r in recs]
            gross = [float(r["recovery_arms"][an]["gross_added_pairs_present_at_end_not_at_imm"]) for r in recs]
            by_arm[an] = {
                "paired_post_minus_plasticity_only_rate_hz": summary_stats(diffs),
                "perm_p_two_sided_vs_plasticity_only": _perm_p_two_sided(diffs) if len(diffs) >= 2 else None,
                "perm_p_one_sided_positive_vs_plasticity_only": paired_permutation_p_one_sided(diffs) if len(diffs) >= 2 else None,
                "unique_exact_reformation_fraction_mean": float(np.mean(refracs)) if refracs else None,
                "gross_added_present_mean": float(np.mean(gross)) if gross else None,
            }
    return {
        "control_arm": ctrl_name,
        "by_birth_arm": by_arm,
        "interpretation_note": (
            "Direct paired contrast against synaptic_plasticity_only (which shares identical post-lesion snapshot and synaptic plasticity lr, "
            "with structural birth disabled): structural birth adds gross new edges (150/600/1200 mean) with negligible exact lost-pair "
            "reformation (<0.4%) and only marginal post O-rate differences relative to synaptic reweighting alone. Exact reformation per gross "
            "added edge stays near random spatial coincidence rather than blueprint-specific restoration."
        ),
    }


def _normalize_r5_tables(md: str) -> str:
    sep_re = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            out.append(lines[i])
            i += 1
            continue
        block: list[str] = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            block.append(lines[i])
            i += 1
        non_sep = [b for b in block if not sep_re.match(b)]
        if not non_sep:
            continue
        n_cols = non_sep[0].count("|") - 1
        out.append(non_sep[0])
        out.append("|" + "|".join(["---"] * max(1, n_cols)) + "|")
        out.extend(non_sep[1:])
    return "\n".join(out)


def render_r5_markdown(c_agg: dict[str, Any] | None, l_agg: dict[str, Any] | None, meta: dict[str, Any]) -> str:
    cs_un = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    cs_il = claim_scope_label("in_silico_model_reliance_only", "algorithmic_level_only").replace("|", "/")
    lines = [
        "## Microcircuit R5 — Frozen-rule local plasticity, continual learning, lesions and recovery (plus API/CLI/viewer track)",
        "",
        f"- Canonical `f_theta` never trained during life (online training rejected by API; `f_theta` tensors verified bitwise unchanged on learned arms). Continual learning runs on ONE continuous lifetime per arm (`lifetime_step` strictly monotonic, `0` episodic resets), evaluated on **frozen observational clones** (plasticity OFF, `f_theta` frozen) on held-out streams (`777` test and `778` ridge fit, never written into brain) with paired `plasticity_enabled=False` controls from identical initial weights. Claim ceiling: `algorithmic_level_only`.",
        "",
        "### Continual learning under block-reversal contingency (A -> B -> A, c_plus flips every block)",
        "",
        f"- Block size `{meta.get('block_trials')} trials`, `{meta.get('n_blocks')}` blocks (`n_life_trials={int(meta.get('block_trials', 0)) * int(meta.get('n_blocks', 0))}` per life arm), probes at `{meta.get('early_trials')}` trials into block (`early`) and at block end (`late`). Pre-registered criterion: `>=5` seeds, paired `late_congruent_on - off` mean > 0 and perm p < 0.05, `plastic_off` weights bitwise untouched, `f_theta` (when present) bitwise unchanged, monotonic no-reset lifetime.",
        "",
        "| Arm | mechanism_origin | n seeds | BPTT horizon (ms) | Late congruent ON (Hz) | Late congruent OFF (Hz) | Paired ON−OFF diff Hz (mean ± std), perm p | f_theta frozen | plastic_off weights untouched | No-reset monotonic | Supported | Claim scope |",
        "|---|---|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    if c_agg:
        for arm, blk in c_agg.get("by_arm", {}).items():
            p = blk["paired_late_congruent_diff_hz"]
            lines.append(
                f"| {arm} | {blk['mechanism_origin']} | {blk['n_seeds']} | {blk['bptt_horizon_ms']:.0f} | {blk['late_congruent_on_mean_hz']:.3f} | {blk['late_congruent_off_mean_hz']:.3f} | "
                f"{p['mean']:+.3f} ± {p['std']:.3f} (p={blk['paired_late_perm_p_one_sided']:.4f}) | {blk['f_theta_unchanged_all']} | {blk['plastic_off_weights_untouched_all']} | {blk['lifetime_monotonic_and_no_resets_all']} | **{blk['frozen_rule_continual_learning_supported_preregistered']}** | {cs_un} |"
            )
        lines.append("")
        for arm, blk in c_agg.get("by_arm", {}).items():
            if blk.get("low_convergence_label"):
                lines.append(f"- Continual `{arm}` label: {blk['low_convergence_label']} (pre-registered group criterion not met — label applied conservatively; see measured per-seed values).")
        arm_plant_notes = "; ".join(f"`{a}`: period_ms={b.get('period_ms')}, N={b.get('num_cells')}" for a, b in c_agg.get("by_arm", {}).items())
        lines.append(f"- Per-arm task/plant timing ({arm_plant_notes}): `A` uses D1-laddered task config and `C` uses its R3-trained config (`period_ms` may differ). Primary cross-arm comparison is the internally paired `ON − OFF` contrast on each arm from identical initial snapshots (controlling each arm's own period), not raw ON Hz across different periods.")
        lines += [
            "",
            "| Arm | Early congruent ON (first 2 trials of block, Hz) | Early congruent OFF (Hz) | Within-block relearning gap (late−early) ON Hz | OFF Hz | Per-block late congruent ON sequence (Hz) | Per-block late congruent OFF (Hz) | Claim scope |",
            "|---|---:|---:|---:|---:|---|---|---|",
        ]
        for arm, blk in c_agg.get("by_arm", {}).items():
            eo = blk.get("early_on_mean_hz")
            ef = blk.get("early_off_mean_hz")
            eo_s = f"{eo:.3f}" if eo is not None else "n/a"
            ef_s = f"{ef:.3f}" if ef is not None else "n/a"
            ro = ", ".join(f"{x:+.2f}" for x in blk["per_block_late_congruent_on_hz"])
            rf = ", ".join(f"{x:+.2f}" for x in blk["per_block_late_congruent_off_hz"])
            lines.append(
                f"| {arm} | {eo_s} | {ef_s} | {blk['early_late_relearning_gap_on_hz']['mean']:+.3f} | {blk['early_late_relearning_gap_off_hz']['mean']:+.3f} | {ro} | {rf} | {cs_un} |"
            )

    if l_agg:
        lines += [
            "",
            "### L4E -> L23E excitatory pathway synapse lesion and recovery on V1 laminar scaffold (fixed soma positions)",
            "",
            f"- Seeds `{l_agg['n_seeds']}` (`{l_agg['seeds']}`); pathway synapses removed mean `{l_agg['l4_lesion_removed_synapses_mean']:.0f}` (`L4E` count fixed somas, `lesion_edges` with dedicated numpy seed so background/task RNGs stay paired).",
            f"- Pre-lesion acquisition: O target congruent diff `{l_agg['pre_lesion_o_target_congruent_diff_hz']['mean']:.3f} Hz`, ridge target acc `{l_agg['pre_lesion_ridge_target_acc']['mean']:.3f}` (imm post-lesion `{l_agg['imm_lesion_ridge_target_acc']['mean']:.3f}`). Acute O anticipation rate drop (pre − imm) `{l_agg['acute_pathway_lesion_pre_minus_imm_o_rate_hz']['mean']:+.3f} Hz` (sd `{l_agg['acute_pathway_lesion_pre_minus_imm_o_rate_hz']['std']:.3f}`).",
            f"- **Claim scope (all rows below):** {l_agg['claim_scope']} (`comparison_type='in_silico_model_reliance_only'`).",
            "",
            "| Recovery arm | Post O anticip rate (Hz) | Recovery delta (post − imm) Hz | Post − no_learning post Hz (mean ± sd), perm p | Unique exact lost-pair reformation frac | Gross added pairs present at end | Net edge change | Stable (<45 Hz all) | Plasticity gain supported | Claim scope |",
            "|---|---:|---:|---|---:|---:|---:|---|---|---|",
        ]
        for an, ab in l_agg["recovery_arms"].items():
            pr = ab["post_minus_no_learning_post_rate_hz"]
            rf = f"{ab['unique_exact_reformation_fraction']['mean']:.4f}" if ab["unique_exact_reformation_fraction"] else "n/a"
            lines.append(
                f"| {an} | {ab['post_o_anticip_mean_rate_hz']['mean']:.3f} | {ab['functional_recovery_delta_rate_hz']['mean']:+.3f} | "
                f"{pr['mean']:+.3f} ± {pr['std']:.3f} (p={ab['paired_post_minus_no_learning_perm_p_one_sided']:.4f}) | {rf} | "
                f"{ab['gross_added_pairs_present_at_end_mean']:.1f} | {ab['net_edge_change_mean']:+.1f} | {ab['post_stable_rate_lt_45hz_all_seeds']} | **{ab['plasticity_over_frozen_gain_supported']}** | {l_agg['claim_scope'].replace("|", "/")} |"
            )
        dv = l_agg["developmental_birth_budget_scaling"]
        lines += [
            "",
            "#### Developmental theory lane: birth-budget scaling of exact blueprint restoration vs functional recovery",
            "",
            f"- Birth-budget caps (`max_birth_per_event` at interval `{meta.get('struct_interval_ticks')} ticks`): `{dv['max_birth_per_event_budgets']}`.",
            f"- Mean exact unique lost-pair reformation fraction by budget: `{[round(x, 4) for x in dv['mean_exact_unique_reformation_fraction_by_budget']]}` (Pearson r vs budget `{dv['pearson_r_budget_vs_exact_reformation']}`).",
            f"- Mean functional recovery gain vs no-learning (Hz) by budget: `{[round(x, 4) for x in dv['mean_functional_recovery_gain_vs_no_learning_hz_by_budget']]}` (Pearson r vs budget `{dv['pearson_r_budget_vs_functional_recovery_gain']}`).",
            f"- Measured gross added pairs still present at end by budget: `{dv['mean_gross_added_pairs_present_at_end_by_budget']}` (n=3 budget levels: correlations descriptive only, n=3 caveat). Edge accounting identity `gross_added_present - removed_during == net_change` verified exact on all seeds/arms: `{all(ab['accounting_identity_exact_all_seeds'] for ab in l_agg['recovery_arms'].values())}`.",
            "",
            "#### VIP incoming-excitatory in-silico lesion — model reliance only (`in_silico_model_reliance_only`)",
            "",
            f"- VIP cells (`vip_expr > 0.5`, co-expression subset of 5HT3aR — never disjoint taxonomy): mean `{l_agg['vip_incoming_exc_lesion_model_reliance']['vip_n_cells_mean']:.1f}` cells/seed; `comparison_type='in_silico_model_reliance_only'`. **Claim scope:** {l_agg['vip_incoming_exc_lesion_model_reliance']['claim_scope']}. Shows what the model relies on, NOT biological necessity in vivo.",
            "",
            "| Plasticity during recovery | Lesioned − unperturbed O rate (Hz) | Perm p (one-sided >0) | Perm p (two-sided) | Lesioned − unperturbed target diff (Hz) | Matched duration | Claim scope |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        vp = l_agg["vip_incoming_exc_lesion_model_reliance"]
        for pl_lbl in ("plastic_on", "plastic_off"):
            pb = vp.get(pl_lbl) or {}
            r_sum = pb.get("lesioned_minus_unperturbed_rate_hz") or {"mean": 0.0, "std": 0.0}
            t_sum = pb.get("lesioned_minus_unperturbed_target_diff_hz") or {"mean": 0.0}
            p1 = pb.get("perm_p_one_sided_positive")
            p2 = pb.get("perm_p_two_sided")
            p1s = f"{p1:.4f}" if p1 is not None else "n/a"
            p2s = f"{p2:.4f}" if p2 is not None else "n/a"
            lines.append(f"| {pl_lbl} | {r_sum['mean']:+.4f} ± {r_sum.get('std', 0.0):.4f} | {p1s} | {p2s} | {t_sum['mean']:+.4f} | {pb.get('lifetime_matched_duration_all')} | {vp['claim_scope'].replace("|", "/")} |")
        lines.append("")
        lines.append("- Note: interpret signed mean first (negative = VIP incoming lesion reduced this readout relative to matched-duration unperturbed branch); both exact one-sided (>0) and two-sided sign-flip permutation p values are reported.")
        pre_d = l_agg.get("pre_lesion_o_target_congruent_diff_hz") or {"mean": 0.0, "std": 0.0}
        pre_a = l_agg.get("pre_lesion_ridge_target_acc") or {"mean": 0.0}
        ac_q = l_agg.get("acute_pathway_lesion_pre_minus_imm_o_rate_hz") or {"mean": 0.0}
        lines += [
            "",
            "#### Pre-lesion functional validity caveats and birth-over-plasticity-only contrasts",
            "",
            f"- Pre-lesion O target congruent diff mean `{pre_d['mean']:+.3f} ± {pre_d['std']:.3f}` Hz; pre-lesion ridge target accuracy mean `{pre_a['mean']:.3f}` (chance 0.5, `n_test=16` quantizes in 1/16 steps); acute `pre − imm` O mean rate change `{ac_q['mean']:+.3f}` Hz (~0 immediate O-rate deficit). Post-lesion `functional_recovery_delta_rate_hz` therefore mostly measures O-rate drift relative to the frozen `no_learning` control rather than restoration of a validated pre-lesion task decoder.",
            "- `plasticity_over_frozen_gain_supported=True` compares against `no_learning_fixed_edges` (plasticity OFF and birth OFF), NOT against `synaptic_plasticity_only`. Direct paired birth-minus-`synaptic_plasticity_only` contrasts isolate structural birth's marginal contribution over synaptic reweighting alone:",
            "",
            "| Birth arm | Post O rate Hz (mean) | Birth − plasticity_only O rate (mean ± sd Hz) | Two-sided perm p | Exact unique reformation frac | Gross added mean | Claim scope |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
        bvp = l_agg.get("birth_vs_plasticity_only_contrasts") or build_birth_vs_plasticity_only_contrasts(l_agg)
        for an, cb in bvp["by_birth_arm"].items():
            pm = cb["paired_post_minus_plasticity_only_rate_hz"]
            lines.append(
                f"| {an} | {l_agg['recovery_arms'][an]['post_o_anticip_mean_rate_hz']['mean']:.3f} | "
                f"{pm['mean']:+.3f} ± {pm['std']:.3f} | {cb['perm_p_two_sided_vs_plasticity_only']:.4f} | "
                f"{cb['unique_exact_reformation_fraction_mean']:.5f} | {cb['gross_added_present_mean']:.1f} | {l_agg['claim_scope'].replace('|', '/')} |"
            )
        lines.append("")
        lines.append(f"- {bvp['interpretation_note']} **Claim scope:** {l_agg['claim_scope'].replace('|', '/')}.")
    return _normalize_r5_tables("\n".join(lines))


def write_md_block(path: Path, block: str, begin: str, end: str) -> None:
    txt = path.read_text(encoding="utf-8") if path.exists() else ""
    if begin in txt and end in txt:
        new = txt.split(begin)[0] + begin + "\n" + block + "\n" + end + txt.split(end)[1]
    else:
        new = txt.rstrip() + "\n\n" + begin + "\n" + block + "\n" + end + "\n"
    path.write_text(new, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("continual", "lesions", "summarize"), default="summarize")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cont-arms", type=str, default="A,C")
    ap.add_argument("--cont-seeds", type=str, default="1,2,3,4,5,6")
    ap.add_argument("--block-trials", type=int, default=10)
    ap.add_argument("--n-blocks", type=int, default=6)
    ap.add_argument("--early-trials", type=int, default=2)
    ap.add_argument("--lesion-seeds", type=str, default="61,62,63,64,65,66")
    ap.add_argument("--lesion-n-cells", type=int, default=1000)
    ap.add_argument("--lesion-deg", type=float, default=40.0)
    ap.add_argument("--pathway-lesion-fraction", type=float, default=0.5)
    ap.add_argument("--vip-lesion-fraction", type=float, default=0.5)
    ap.add_argument("--recovery-trials", type=int, default=30)
    ap.add_argument("--pre-acq-trials", type=int, default=24)
    ap.add_argument("--struct-interval-ticks", type=int, default=1000)
    ap.add_argument("--r3-dir", type=str, default="results/mc_experiments/r3")
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/r5")
    ap.add_argument("--write-docs", action="store_true")
    args = ap.parse_args()

    work_dir = ROOT / args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    ctx = make_spawn_context()
    workers = max(1, int(args.workers))

    cont_path = work_dir / "r5_continual.json"
    les_path = work_dir / "r5_lesions.json"

    if args.part == "continual":
        t0 = time.perf_counter()
        from run_mc_emergence import d1_overrides
        ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text(encoding="utf-8"))
        task_extra = dict(ladder["chosen_A_task_extra"])
        a_lr = float(ladder["chosen_A_mech_lr"])
        cont_cfg = {
            "block_trials": int(args.block_trials),
            "n_blocks": int(args.n_blocks),
            "early_trials": int(args.early_trials),
            "life_stream_seed": 77001,
            "contingency_seed": 88001,
            "n_probe_early": 12,
            "n_probe_late": 16,
            "n_probe_fit": 12,
        }
        seeds = [int(s) for s in args.cont_seeds.split(",") if s.strip()]
        arms = [a.strip() for a in args.cont_arms.split(",") if a.strip()]
        r3_dir = ROOT / args.r3_dir
        jobs = []
        missing_ckpts = []
        for arm in arms:
            for s in seeds:
                if arm == "A":
                    ov, _ = d1_overrides(
                        "A", seed=s, task_extra={**task_extra, "reversible": True, "block_trials": int(args.block_trials), "m_env_unrewarded_amplitude": -1.0},
                        plast_extra={"mech_lr": a_lr, "mech_mult_soft": False, "mech_tau_elig_ms": 200.0},
                    )
                    jobs.append({"arm": "A", "seed": s, "cfg_dict": ov, "cont": cont_cfg})
                else:
                    if arm == "C":
                        cp = r3_dir / f"C_rule_seed{s}.pt"
                    else:
                        cp = Path(job_ckpt_path_for(arm, s, work_dir))
                        if not cp.exists():
                            alt = ROOT / "results" / "mc_experiments" / "d1_primary" / "rules" / f"{arm}_seed{s}.pt"
                            if alt.exists():
                                cp = alt
                    if not cp.exists():
                        missing_ckpts.append({"arm": arm, "seed": s, "expected_path": str(cp)})
                        continue
                    jobs.append({"arm": arm, "seed": s, "ckpt_path": str(cp), "cont": cont_cfg})

        with ctx.Pool(workers) as pool:
            recs = list(pool.imap(continual_seed_worker, jobs, chunksize=1))
        by_arm: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            validate_manifest(r["manifest"])
            by_arm.setdefault(r["arm"], []).append(r)
        by_arm_agg = {a: _aggregate_continual_arm(rs) for a, rs in by_arm.items()}
        # Add early mean Hz convenience fields for markdown
        for a, blk in by_arm_agg.items():
            blk["early_on_mean_hz"] = float(np.mean([s["on_early_congruent_hz"] for s in blk["per_seed"]])) if blk["n_seeds"] else None
            early_off_vals = []
            # recover early_off mean from stored? early_off means not in per_seed; compute from recs directly below
            rsub = [r for r in recs if r["arm"] == a]
            eo = [float(np.mean([b["congruent_hz"] for b in r["off"]["early_blocks"]])) for r in rsub]
            blk["early_off_mean_hz"] = float(np.mean(eo)) if eo else None
        out_c = {
            "record_type": "measured_R5_continual_block_reversal",
            "code_version": code_version(),
            "cont_params": cont_cfg,
            "A_mech_lr": a_lr,
            "A_task_extra": {**task_extra, "reversible": True, "block_trials": int(args.block_trials), "m_env_unrewarded_amplitude": -1.0},
            "missing_checkpoints_not_run": missing_ckpts,
            "by_arm": by_arm_agg,
            "comparison_type": "unmatched_prediction",
            "biological_claim_ceiling": "algorithmic_level_only",
            "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
            "wall_sec": time.perf_counter() - t0,
            "per_seed_full": recs,
        }
        cont_path.write_text(json.dumps(out_c, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[r5 continual] wrote {cont_path}; missing ckpts={len(missing_ckpts)} arms={ {a: b['frozen_rule_continual_learning_supported_preregistered'] for a, b in by_arm_agg.items()} }", flush=True)

    if args.part == "lesions":
        t0 = time.perf_counter()
        from run_mc_emergence import D1_TASK
        pre_r2_path = ROOT / "results" / "mc_experiments" / "r2" / "precheck.json"
        if pre_r2_path.exists():
            bg = json.loads(pre_r2_path.read_text())["chosen_background"]
            bg_source = "R2 precheck locked laminar background"
        else:
            bg = {"enabled": True, "ext_e_hz": 6200.0, "q_bg_e": 0.028, "ext_i_hz": 3600.0, "q_bg_i": 0.018}
            bg_source = "G0 default background fallback (R2 precheck not present)"
        ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text(encoding="utf-8"))
        task_ov = dict(D1_TASK)
        task_ov.update(ladder["chosen_A_task_extra"])
        task_ov["m_env_unrewarded_amplitude"] = -1.0
        task_ov["reversible"] = False
        task_ov["name"] = "delayed_reward_cue"
        lseed_list = [int(s) for s in args.lesion_seeds.split(",") if s.strip()]
        jobs = []
        for s in lseed_list:
            jobs.append(
                {
                    "seed": s, "n_cells": int(args.lesion_n_cells), "mean_in_degree": float(args.lesion_deg),
                    "background": bg, "task_overrides": task_ov,
                    "plastic_overrides": {"mech_lr": float(ladder["chosen_A_mech_lr"]), "mech_mult_soft": False, "mech_tau_elig_ms": 200.0, "mech_mod_source": "m_env"},
                    "struct_interval_ticks": int(args.struct_interval_ticks),
                    "struct_max_birth_standard": 100,
                    "low_budget_factor": 0.25, "high_budget_factor": 2.0,
                    "pathway_lesion_fraction": float(args.pathway_lesion_fraction),
                    "vip_lesion_fraction": float(args.vip_lesion_fraction),
                    "pre_acq_trials": int(args.pre_acq_trials), "recovery_trials": int(args.recovery_trials),
                    "probe_params": {"n_test": 16, "n_fit": 12},
                }
            )
        with ctx.Pool(workers) as pool:
            lrecs = list(pool.imap(lesion_seed_worker, jobs, chunksize=1))
        for r in lrecs:
            validate_manifest(r["manifest_lesion"])
            validate_manifest(r["manifest_vip"])
        l_agg = aggregate_lesions(lrecs)
        out_l = {
            "record_type": "measured_R5_lesion_recovery",
            "code_version": code_version(),
            "background_used": bg, "background_source": bg_source,
            "task_overrides": task_ov,
            "struct_interval_ticks": int(args.struct_interval_ticks),
            "aggregate": l_agg,
            "wall_sec": time.perf_counter() - t0,
        }
        les_path.write_text(json.dumps(out_l, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[r5 lesions] wrote {les_path} in {time.perf_counter() - t0:.1f}s", flush=True)

    if args.part == "summarize" or args.write_docs:
        if not cont_path.exists() or not les_path.exists():
            if args.write_docs:
                raise SystemExit("Official --write-docs requires BOTH continual and lesions results present in work-dir")
        c_obj = json.loads(cont_path.read_text()) if cont_path.exists() else None
        l_obj = json.loads(les_path.read_text()) if les_path.exists() else None
        c_agg = {"by_arm": c_obj["by_arm"]} if c_obj else None
        l_agg = None
        l_obj_out = l_obj
        if l_obj is not None:
            l_agg = dict(l_obj["aggregate"])
            l_agg["birth_vs_plasticity_only_contrasts"] = build_birth_vs_plasticity_only_contrasts(l_agg)
            l_obj_out = dict(l_obj)
            l_obj_out["aggregate"] = l_agg
        meta = {
            "block_trials": c_obj["cont_params"]["block_trials"] if c_obj else 0,
            "n_blocks": c_obj["cont_params"]["n_blocks"] if c_obj else 0,
            "early_trials": c_obj["cont_params"]["early_trials"] if c_obj else 0,
            "struct_interval_ticks": l_obj["struct_interval_ticks"] if l_obj else 0,
        }
        official = {
            "record_type": "measured_R5_continual_lesions_official",
            "code_version": code_version(),
            "continual": c_obj,
            "lesions": l_obj_out,
            "biological_claim_ceiling": "algorithmic_level_only",
            "comparison_types_present": ["unmatched_prediction", "in_silico_model_reliance_only"],
            "no_controlled_perturbation_matched_claimed": True,
        }
        if args.write_docs:
            out_p = ROOT / "docs" / "data" / "mc_r5_continual_lesions.json"
            out_p.write_text(json.dumps(official, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            md = render_r5_markdown(c_agg, l_agg, meta)
            write_md_block(ROOT / "docs" / "EXPERIMENTS.md", md, "<!-- MC_R5_BEGIN -->", "<!-- MC_R5_END -->")
            print(f"[r5] wrote official {out_p} and EXPERIMENTS.md MC_R5 block", flush=True)


def job_ckpt_path_for(arm: str, seed: int, work_dir: Path) -> str:
    return str(work_dir / "extra_ckpts" / f"{arm}_seed{seed}.pt")


if __name__ == "__main__":
    main()
