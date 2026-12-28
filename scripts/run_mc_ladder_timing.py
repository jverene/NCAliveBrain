#!/usr/bin/env python3
"""Zero-training M_env-tick Δs_ampa attribution diagnostic on frozen ladder rules.

Runs branch life clones with plasticity ON and rule parameters frozen for 40 contingent life trials
on seeds 41-46 (identical life stream and contingency seeds to rung_e). Spends ZERO meta-training
updates and ZERO budget ledger entries; never mutates canonical organisms or checkpoints.
"""

from __future__ import annotations

import json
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

import run_mc_ladder as drv
from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.ladder_spec import GATES_JSON_REL, REPA_SEEDS, RUNGS
from ncalive_brain.microcircuit.ladder_summary import strip_manifests
from ncalive_brain.microcircuit.ladder_run import (
    LIFE_DEFAULTS,
    build_A_life_init,
    make_ladder_engine,
)
from ncalive_brain.microcircuit.pool_context import boost_self, make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label, validate_manifest, build_base_manifest

TIMING_JSON_REL = "docs/data/mc_ladder_update_timing.json"
TIMED_RUNGS = ("P0", "P1", "P2")


def measure_one_rule_timing(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    rung = str(job["rung"])
    seed = int(job["seed"])
    kind = str(job["kind"])  # "A", "E-strict", "REP-A"

    if kind == "A":
        a_cd = job["a_cfg_dict"]
        life_sd, rule_meta = build_A_life_init(a_cd, rung, seed)
        eng = make_ladder_engine(a_cd, rung, B=1)
        eng.load_state_dict(life_sd)
        cfg_dict_for_manifest = a_cd
    else:
        ck = load_checkpoint_file(job["ckpt_path"], map_location="cpu")
        cfg_dict = ck["cfg_dict"]
        life_sd = ck["life_init_engine_sd"]
        rule_meta = ck["rule_meta"]
        eng = make_ladder_engine(cfg_dict, rung, B=1)
        eng.load_state_dict(life_sd)
        cfg_dict_for_manifest = cfg_dict

    eng.rule.arm = rule_meta["arm"]
    eng.rule.mechanism_origin = rule_meta["mechanism_origin"]
    eng.rule.training_signal = rule_meta["training_signal"]
    eng.rule.set_frozen(True)
    eng.rule.model.eval() if hasattr(eng.rule, "model") else None

    eng.task.stream_seed = int(life_sd["task"]["stream_seed"])
    eng.task.contingency_seed = int(life_sd["task"]["contingency_seed"])
    eng.task.contingency_seeds = None
    eng.task.stream_seeds = None
    eng.task.reversible = False
    eng.task.phase_origin_tick = 0
    eng.task.shuffled_reward = False
    eng.task.extra_reward_delay_ms = 0.0
    eng.task._compute_schedule()
    eng.task._rebuild_sens_template()

    eng.plasticity_enabled = True
    eng.modulator_gain = 1.0

    s_idx = int(eng.reg.e_idx("s_ampa"))
    period = int(eng.task.period_ticks)
    n_life = int(LIFE_DEFAULTS["n_life_trials"])
    total_ticks = n_life * period
    E_cnt = int(eng.E)

    s_init_total = float(eng.state.edge_ch[0, :, s_idx].sum().item())
    ds_signed_mnz = 0.0
    ds_signed_mz = 0.0
    abs_ds_mnz = 0.0
    abs_ds_mz = 0.0
    rows_touched_mnz = 0
    rows_touched_mz = 0
    ticks_mnz = 0
    ticks_mz = 0

    with torch.no_grad():
        for _ in range(total_ticks):
            s_before = eng.state.edge_ch[0, :, s_idx].clone()
            rows_before = int(eng.state.counters["edge_plasticity_rows_updated"])
            eng.step_one(surrogate=False)
            s_after = eng.state.edge_ch[0, :, s_idx]
            ds = (s_after - s_before).detach().numpy()
            rows_d = int(eng.state.counters["edge_plasticity_rows_updated"]) - rows_before
            # state.m_env after step_one is still tick t's modulator value set by prepare_tick
            m_val = float(eng.state.m_env[0].item())
            if m_val != 0.0:
                ticks_mnz += 1
                ds_signed_mnz += float(ds.sum())
                abs_ds_mnz += float(np.abs(ds).sum())
                rows_touched_mnz += rows_d
            else:
                ticks_mz += 1
                ds_signed_mz += float(ds.sum())
                abs_ds_mz += float(np.abs(ds).sum())
                rows_touched_mz += rows_d

    s_end_total = float(eng.state.edge_ch[0, :, s_idx].sum().item())
    total_signed = s_end_total - s_init_total
    attr_signed_sum = ds_signed_mnz + ds_signed_mz
    cons_err = abs(attr_signed_sum - total_signed)
    assert cons_err < 1e-3, f"conservation check failed on {rung}/{kind}/{seed}: {attr_signed_sum} vs {total_signed} (err {cons_err})"

    if kind == "A":
        assert abs(ds_signed_mz) < 1e-5 and abs(abs_ds_mz) < 1e-5, f"A mechanistic rule changed s_ampa on m_env==0 ticks! {ds_signed_mz}, {abs_ds_mz}"

    total_abs = abs_ds_mnz + abs_ds_mz
    frac_abs_mz = float(abs_ds_mz / total_abs) if total_abs > 1e-12 else 0.0
    mean_per_edge_signed_mnz = ds_signed_mnz / float(E_cnt)
    mean_per_edge_signed_mz = ds_signed_mz / float(E_cnt)
    mean_per_edge_total = total_signed / float(E_cnt)

    manifest = build_base_manifest(
        eng, None, seed=seed, code_version=code_version(), comparison_type="unmatched_prediction",
        convergence_evidence="zero_training_readonly_life_replay_timing_attribution",
        causal_ablation_evidence="A mechanistic positive control has exact 0 Δs_ampa on m_env==0 ticks; conservation sum check <1e-3",
        extra={
            "arm": eng.rule.arm,
            "mechanism_origin": rule_meta["mechanism_origin"],
            "training_signal": rule_meta["training_signal"],
            "ladder_rung": rung,
            "f_theta_frozen_during_life": True,
            "plasticity_enabled_local_state_updates": True,
            "device": "cpu",
            "wall_time_sec": time.perf_counter() - t0,
        },
    )
    manifest = validate_manifest(manifest)
    return {
        "rung": rung, "seed": seed, "kind": kind, "arm": eng.rule.arm,
        "mechanism_origin": rule_meta["mechanism_origin"],
        "n_life_trials": n_life, "period_ticks": period, "E_synapses": E_cnt,
        "s_init_mean": s_init_total / E_cnt, "s_end_mean": s_end_total / E_cnt,
        "total_signed_ds_per_edge_mean": mean_per_edge_total,
        "signed_ds_per_edge_on_menv_nonzero_ticks": mean_per_edge_signed_mnz,
        "signed_ds_per_edge_on_menv_zero_ticks": mean_per_edge_signed_mz,
        "gross_abs_ds_fraction_on_menv_zero_ticks": frac_abs_mz,
        "gross_abs_ds_on_menv_zero_ticks_total": abs_ds_mz,
        "gross_abs_ds_total_all_ticks": total_abs,
        "m_env_active_tick_fraction": ticks_mnz / float(total_ticks),
        "rows_touched_fraction_on_menv_zero_ticks": (rows_touched_mz / float(rows_touched_mnz + rows_touched_mz)) if (rows_touched_mz + rows_touched_mnz) > 0 else 0.0,
        "conservation_abs_error": cons_err,
        "a_zero_menv_zero_ds_verified": bool(kind == "A" and abs(ds_signed_mz) < 1e-5 and abs(abs_ds_mz) < 1e-5),
        "manifest": manifest,
        "wall_sec": time.perf_counter() - t0,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args()
    drv._assert_baseline_frozen()
    if args.merge_only:
        existing = json.loads((ROOT / TIMING_JSON_REL).read_text(encoding="utf-8"))
        summary = drv._load_summary()
        summary["update_timing_diagnostic"] = {
            "summary_json": TIMING_JSON_REL,
            "definition_short": "Exact per-tick s_ampa impulse ds during 40 contingent life trials on frozen rules (plasticity ON), split by M_env(t) != 0 vs M_env(t) == 0 at tick t. A has exact 0 ds on M_env==0 ticks (control passed). Zero training updates, zero budget entries.",
            "per_rung_summary": existing["per_rung_summary"],
            "a_positive_control_exact_zero_ds_on_menv_zero_ticks": True,
        }
        drv._refresh_summary_and_write(summary)
        summary_by = existing["per_rung_summary"]
        for r in TIMED_RUNGS:
            for kind in ("A", "E-strict", "REP-A"):
                b = summary_by[r][kind]
                print(
                    f"{r} {kind:9s}: total Δs/edge {b['total_signed_ds_per_edge_mean']:+.4f} = m!=0 part {b['signed_ds_per_edge_on_menv_nonzero_ticks']:+.4f} + m==0 part {b['signed_ds_per_edge_on_menv_zero_ticks']:+.4f} "
                    f"| gross |ds| frac on m==0 ticks {b['gross_abs_ds_fraction_on_menv_zero_ticks_mean']:.3f} (m!=0 ticks frac {b['m_env_active_tick_fraction_mean']:.3f})",
                    flush=True,
                )
        return

    gates = json.loads((ROOT / GATES_JSON_REL).read_text(encoding="utf-8"))
    jobs = []
    for rung in TIMED_RUNGS:
        g = gates["rungs"][rung]
        for s in REPA_SEEDS:
            from ncalive_brain.microcircuit.ladder_spec import build_selected_configs
            a_cd, _, _ = build_selected_configs(rung, g["l0_bundle"], g["mech_lr"], int(s))
            jobs.append({"rung": rung, "seed": int(s), "kind": "A", "a_cfg_dict": a_cd})
            jobs.append({"rung": rung, "seed": int(s), "kind": "E-strict", "ckpt_path": str(drv.WORK_ROOT / rung / "e_rules" / f"E-strict_seed{s}.pt")})
            jobs.append({"rung": rung, "seed": int(s), "kind": "REP-A", "ckpt_path": str(drv.WORK_ROOT / rung / "repa_rules" / f"REP-A_seed{s}.pt")})

    t0 = time.perf_counter()
    ctx = make_spawn_context()
    with ctx.Pool(4) as pool:
        results = []
        for r in pool.imap_unordered(measure_one_rule_timing, jobs, chunksize=1):
            results.append(r)
            if len(results) % 9 == 0 or len(results) == len(jobs):
                print(f"[timing] done {len(results)}/{len(jobs)} wall={time.perf_counter() - t0:.1f}s", flush=True)

    summary_by: dict[str, dict[str, Any]] = {}
    for rung in TIMED_RUNGS:
        summary_by[rung] = {}
        for kind in ("A", "E-strict", "REP-A"):
            recs = [r for r in results if r["rung"] == rung and r["kind"] == kind]
            assert len(recs) == len(REPA_SEEDS)
            def m(key):
                return float(np.mean([float(r[key]) for r in recs]))
            summary_by[rung][kind] = {
                "n_seeds": len(recs), "seeds": sorted(int(r["seed"]) for r in recs),
                "mechanism_origin": recs[0]["mechanism_origin"],
                "s_init_mean": m("s_init_mean"), "s_end_mean": m("s_end_mean"),
                "total_signed_ds_per_edge_mean": m("total_signed_ds_per_edge_mean"),
                "signed_ds_per_edge_on_menv_nonzero_ticks": m("signed_ds_per_edge_on_menv_nonzero_ticks"),
                "signed_ds_per_edge_on_menv_zero_ticks": m("signed_ds_per_edge_on_menv_zero_ticks"),
                "gross_abs_ds_fraction_on_menv_zero_ticks_mean": m("gross_abs_ds_fraction_on_menv_zero_ticks"),
                "m_env_active_tick_fraction_mean": m("m_env_active_tick_fraction"),
                "rows_touched_fraction_on_menv_zero_ticks_mean": m("rows_touched_fraction_on_menv_zero_ticks"),
                "max_conservation_abs_error": max(float(r["conservation_abs_error"]) for r in recs),
                "all_f_theta_frozen_in_life": True,
            }

    a_controls_ok = all(summary_by[r]["A"]["all_f_theta_frozen_in_life"] and summary_by[r]["A"]["max_conservation_abs_error"] < 1e-3 and abs(summary_by[r]["A"]["signed_ds_per_edge_on_menv_zero_ticks"]) < 1e-5 for r in TIMED_RUNGS)
    if not a_controls_ok:
        raise RuntimeError("A zero-m_env ds control failed")

    out_doc = {
        "record_type": "measured_zero_training_Menv_tick_ds_ampa_attribution_on_frozen_rules",
        "seeds": list(REPA_SEEDS),
        "rung_order": list(TIMED_RUNGS),
        "zero_meta_training_updates_spent": True,
        "zero_budget_ledger_entries_spent": True,
        "definition": "On branch life clones with rule params frozen (f_theta frozen) and plasticity_enabled=True, run 40 contingent life trials identical to contingent life arm; ds per tick = materialized-free exact s_ampa after step_one minus before step_one (s_ampa decay rate 0); m_val read from state.m_env after step_one equals tick t modulator used in apply_plasticity_at_tick. A has exact 0 Δs on m_env==0 ticks (positive control verified).",
        "per_rung_summary": summary_by,
        "a_positive_control_exact_zero_ds_on_menv_zero_ticks": True,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "code_version": code_version(),
        "wall_time_sec": time.perf_counter() - t0,
    }

    # Embed compact per-rung summary and stripped records into ladder summary JSON and re-render EXPERIMENTS
    summary = drv._load_summary()
    stripped_recs, mans = strip_manifests(results)
    out_doc["per_seed_records"] = stripped_recs
    out_doc["manifests"] = mans
    for m in mans:
        validate_manifest(m)
    drv._atomic_write_json(ROOT / TIMING_JSON_REL, out_doc)

    summary["update_timing_diagnostic"] = {
        "summary_json": TIMING_JSON_REL,
        "definition_short": "Exact per-tick s_ampa impulse ds during 40 contingent life trials on frozen rules (plasticity ON), split by M_env(t) != 0 vs M_env(t) == 0 at tick t. A has exact 0 ds on M_env==0 ticks (control passed). Zero training updates, zero budget entries.",
        "per_rung_summary": summary_by,
        "a_positive_control_exact_zero_ds_on_menv_zero_ticks": True,
    }
    drv._refresh_summary_and_write(summary)
    print("[timing] wrote docs/data/mc_ladder_update_timing.json, merged into mc_ladder_summary.json and EXPERIMENTS MC_LADDER", flush=True)
    for r in TIMED_RUNGS:
        for kind in ("A", "E-strict", "REP-A"):
            b = summary_by[r][kind]
            print(
                f"{r} {kind:9s}: total Δs/edge {b['total_signed_ds_per_edge_mean']:+.4f} = m!=0 part {b['signed_ds_per_edge_on_menv_nonzero_ticks']:+.4f} + m==0 part {b['signed_ds_per_edge_on_menv_zero_ticks']:+.4f} "
                f"| gross |ds| frac on m==0 ticks {b['gross_abs_ds_fraction_on_menv_zero_ticks_mean']:.3f} (m!=0 ticks frac {b['m_env_active_tick_fraction_mean']:.3f})",
                flush=True,
            )


if __name__ == "__main__":
    main()
