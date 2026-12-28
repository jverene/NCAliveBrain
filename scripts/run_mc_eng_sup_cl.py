#!/usr/bin/env python3
"""EG-1 closed-loop-aware supervised training + EG-2 long closed-loop validation v2 (dev seeds only).

Engineering mode: is_scientific_result=False, consumes zero experimental-search budget (SHA-256 of
both scientific budgets verified before/after). Never overwrites prior EG-1/EG-2 files (use distinct --sup-json / --cl-json paths per version):
- --part sup writes --sup-json (default docs/data/mc_eng_gate_closed_sup_v2_eval.json; unchanged
  EG1_THRESHOLDS on unchanged open-loop held-out protocol on dev_ho 3110-3113, plus reported
  closed-loop window diagnostic).
- --part closed_loop reads --sup-json and writes --cl-json (default
  docs/data/mc_eng_closed_loop_v2_eval.json) using
  EG2_V2_STABILITY_BOUNDS (pre-amended in E-N3 before any run so paired A itself satisfies them on 4/4
  seeds; A-tracking checks end_s_diff<=0.25, s_bins corr>=0.85, gain ratio>=0.5 UNCHANGED).
"""

from __future__ import annotations

import argparse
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

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit import eng, eng_gate
from ncalive_brain.microcircuit.eng_gate import CLOSED_LOOP_SUP_JSON_REL
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label
from run_mc_eng_gate import (
    EG1_THRESHOLDS,
    EG2_THRESHOLDS,
    SUP_PASS_FRACTION_NEEDED,
    SUP_TRAIN_RUN_SEEDS,
    eg1_model_pass,
)

ENG_CLOSED_LOOP_V2_JSON_REL = "docs/data/mc_eng_closed_loop_v2_eval.json"


def _resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    return p if p.is_absolute() else (ROOT / p)

EG2_V2_STABILITY_BOUNDS = {
    "mean_e_rate_hz_min": 1.0,
    "mean_e_rate_hz_max": 60.0,
    "e_rate_last_over_first_min": 0.4,
    "e_rate_last_over_first_max": 2.5,
    "s_ampa_end_min": 0.4,
    "s_ampa_end_max": 4.0,
    "s_ampa_min_mean_min": 0.2,
    "q_rate_last_quarter_min_hz": 1.0,
}


def long_per_seed_stable_v2(r: dict[str, Any]) -> bool:
    b = EG2_V2_STABILITY_BOUNDS
    return bool(
        r["life_nonfinite_ok"] and r["f_theta_unchanged"]
        and b["mean_e_rate_hz_min"] <= r["mean_e_rate_hz"] <= b["mean_e_rate_hz_max"]
        and b["e_rate_last_over_first_min"] <= r["e_rate_last_over_first"] <= b["e_rate_last_over_first_max"]
        and r["q_rate_last_quarter_hz"] >= b["q_rate_last_quarter_min_hz"]
        and b["s_ampa_end_min"] <= r["s_ampa_end_mean"] <= b["s_ampa_end_max"]
        and r["s_ampa_min_mean"] >= b["s_ampa_min_mean_min"]
    )


def aggregate_eg2_v2_for_model(label: str, ho_seeds: list[int], by_key: dict[tuple[Any, ...], dict[str, Any]]) -> dict[str, Any]:
    recs_e = [by_key[(label, "ENG-SUP", int(s))] for s in ho_seeds]
    recs_a = [by_key[(label, "A", int(s))] for s in ho_seeds]
    recs_nl = [by_key[(label, "no_learning", int(s))] for s in ho_seeds]

    stable_count = sum(1 for r in recs_e if long_per_seed_stable_v2(r))
    a_self_stable_count = sum(1 for r in recs_a if long_per_seed_stable_v2(r))
    corrs, gains, a_gains = [], [], []
    for e, a, nl in zip(recs_e, recs_a, recs_nl):
        if float(np.std(e["s_ampa_bins"])) > 1e-12 and float(np.std(a["s_ampa_bins"])) > 1e-12:
            c = float(np.corrcoef(e["s_ampa_bins"], a["s_ampa_bins"])[0, 1])
        else:
            c = 1.0 if e["s_ampa_bins"] == a["s_ampa_bins"] else 0.0
        corrs.append(c)
        gains.append(float(e["probe_777_q_ro_diff_hz"]) - float(nl["probe_777_q_ro_diff_hz"]))
        a_gains.append(float(a["probe_777_q_ro_diff_hz"]) - float(nl["probe_777_q_ro_diff_hz"]))

    t = EG2_THRESHOLDS
    mean_e_s_end = float(np.mean([r["s_ampa_end_mean"] for r in recs_e]))
    mean_a_s_end = float(np.mean([r["s_ampa_end_mean"] for r in recs_a]))
    mean_gain = float(np.mean(gains))
    a_mean_gain = float(np.mean(a_gains))
    e_gain = mean_gain
    gain_ratio_ok = bool(e_gain >= t["eng_gain_over_A_gain_min_ratio"] * a_mean_gain) if a_mean_gain > 0 else bool(e_gain > 0.0)
    n_pos = sum(1 for g in gains if g > 0.0)

    checks = {
        "all_4_rate_and_weight_stable": bool(stable_count == int(t["n_seeds_total"])),
        "paired_A_self_stable_in_bounds": bool(a_self_stable_count == len(ho_seeds)),
        "s_bins_corr_mean_ge_0p85": bool(float(np.mean(corrs)) >= t["s_bins_corr_with_A_min"]),
        "end_s_diff_le_0p25": bool(abs(mean_e_s_end - mean_a_s_end) <= t["abs_end_s_diff_vs_A_max"]),
        "positive_gain_seeds_ge_3": bool(n_pos >= int(t["min_seeds_positive_gain"])),
        "mean_gain_gt_0": bool(mean_gain > 0.0),
        "gain_ratio_vs_A_ge_0p5": gain_ratio_ok,
    }
    return {
        "n_seeds": len(ho_seeds), "n_stable_seeds": stable_count, "a_self_stable_count": a_self_stable_count,
        "s_bins_corr_with_A_mean": float(np.mean(corrs)), "s_bins_corr_per_seed": corrs,
        "mean_e_s_end": mean_e_s_end, "mean_a_s_end": mean_a_s_end,
        "abs_end_s_diff_vs_A": abs(mean_e_s_end - mean_a_s_end),
        "mean_gain_over_nl_hz": mean_gain, "gain_per_seed_hz": gains, "n_positive_gain_seeds": n_pos,
        "A_mean_gain_over_nl_hz": a_mean_gain, "A_gain_per_seed_hz": a_gains,
        "mean_e_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_e])),
        "mean_a_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_a])),
        "mean_nl_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_nl])),
        "per_seed_records_e": recs_e, "per_seed_records_a": recs_a,
        "per_seed_records_nl_summary": [
            {k: r[k] for k in ("seed", "s_ampa_end_mean", "mean_e_rate_hz", "probe_777_q_ro_diff_hz", "f_theta_unchanged", "life_nonfinite_ok")}
            for r in recs_nl
        ],
        "eg2_checks": checks, "eg2_pass": bool(all(checks.values())),
    }


def part_sup(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    seeds = eng.eng_seeds()
    ho_seeds = list(seeds["dev_ho"])
    train_seeds = list(seeds["dev_sup"])
    val_seeds = [3130, 3131, 3132, 3133]

    hp_base = {
        "train_seeds": train_seeds, "val_seeds": val_seeds,
        "group_reps": 4,
        "closed_loop_total_trials": 180,
        "closed_loop_start_trials": [0, 30, 60, 95, 135, 165],
        "slice_n_trials": 12,
        "val_closed_total_trials": 135,
        "val_closed_start_trials": [30, 120],
        "open_retention_n_trials": 12,
        "s_init_lo": 0.7, "s_init_hi": 1.3,
        "w_leak": 4.0, "w_cf": 4.0,
        "lr": 3e-3, "lr_min_frac": 0.1, "max_grad_norm": 10.0,
        "min_updates": 100, "max_updates": 2000, "eval_every": 20,
        "plateau_rel_tol": 0.005, "patience_evals": 20,
        "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02,
        "num_threads_per_worker": 1,
    }
    jobs = [{"hp": dict(hp_base, train_run_seed=int(rs)), "label": f"{args.label_prefix}_r{rs}"} for rs in SUP_TRAIN_RUN_SEEDS]

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(len(jobs), int(args.workers)))) as pool:
        train_outs = pool.map(eng_gate.train_eng_closed_loop_gate, jobs)

    ho_s_init = torch.tensor(np.random.default_rng(310999).uniform(0.7, 1.5, size=len(ho_seeds)), dtype=torch.float32)
    ho_ds_1 = eng_gate.build_shared_event_dataset(
        int(ho_seeds[0]), [int(s) * 3571 + 101 for s in ho_seeds], n_trials=int(args.eval_trials), mech_lr=0.004,
    )
    ho_ds_2 = eng_gate.build_shared_event_dataset(
        int(ho_seeds[1]), [int(s) * 2221 + 503 for s in ho_seeds], n_trials=int(args.eval_trials), mech_lr=0.004,
    )
    ho_events = [ho_ds_1, ho_ds_2]
    s_ho_per = [ho_s_init, ho_s_init]

    # Reported diagnostic only (not gating): held-out closed-loop teacher window ds tracking
    ho_cl_streams = [int(s) * 4441 + 7 for s in ho_seeds]
    ho_cl_full = eng_gate.build_shared_event_dataset(
        int(ho_seeds[0]), ho_cl_streams, n_trials=64, mech_lr=0.004,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    ho_cl_slice = eng_gate.slice_event_dataset(ho_cl_full, 40 * int(ho_cl_full["period_ticks"]), 12 * int(ho_cl_full["period_ticks"]))
    ho_cl_sinit = ho_cl_slice["s_init_teacher"]

    models = []
    for j, out in zip(jobs, train_outs):
        best_sd = out["best_sd"]
        data_ho = eng_gate.eval_rule_on_events(best_sd, out["cfg_e_dict"], out["cfg_a_dict"], ho_events, s_ho_per)
        gm = eng_gate.gate_event_metrics(data_ho, train_data=out["train_pack0_arrays"])
        passed, checks = eg1_model_pass(gm)
        d_cl = eng_gate.eval_rule_on_events(best_sd, out["cfg_e_dict"], out["cfg_a_dict"], [ho_cl_slice], [ho_cl_sinit])
        gm_cl = eng_gate.gate_event_metrics(d_cl, train_data=None)

        summary_train = {k: v for k, v in out.items() if k not in ("best_sd", "cfg_e_dict", "cfg_a_dict", "train_pack0_arrays")}
        models.append({
            "label": out["label"], "train_run_seed": int(j["hp"]["train_run_seed"]),
            "ckpt_path": out["ckpt_path"], "cfg_e_dict": out["cfg_e_dict"], "cfg_a_dict": out["cfg_a_dict"],
            "training_summary": summary_train,
            "heldout_gate_metrics": gm, "eg1_checks": checks, "eg1_pass": bool(passed),
            "heldout_closed_loop_window_metrics_diagnostic_only": gm_cl,
        })
        eng.log_eng_iteration({
            "kind": "EG1_closed_loop_sup_train_and_eval", "label": out["label"], "ckpt_path": out["ckpt_path"],
            "method_version": "closed_loop_stage_slices_plus_open_loop_retention_v1", "hp": dict(j["hp"]),
            "n_updates_executed": summary_train["n_updates_executed"], "converged_stop": summary_train["converged_stop"],
            "best_val_loss": summary_train["best_val_loss"], "baseline_untrained_val_loss": summary_train["baseline_untrained_val_loss"],
            "heldout_gate_metrics": gm, "eg1_pass": bool(passed),
        })
        print(
            f"[EG1-cl {out['label']}] updates={summary_train['n_updates_executed']} conv={summary_train['converged_stop']} "
            f"best_val={summary_train['best_val_loss']:.4f} | open heldout R2={gm['R2_ds_on_m_nonzero']:.4f} gate_idx={gm['gate_modulation_index']:.4f} "
            f"RMSE_m0={gm['RMSE_ds_on_m_zero']:.5f} train_R2={gm['train_R2_m_nonzero']:.4f} -> eg1_pass={passed} failed={[k for k, v in checks.items() if not v]} | "
            f"cl window R2={gm_cl['R2_ds_on_m_nonzero']:.4f} corr_s={gm_cl['s_traj_corr_with_A_on_events']:.4f}",
            flush=True,
        )

    n_pass = sum(1 for m in models if m["eg1_pass"])
    sup_group_pass = bool(n_pass / float(len(models)) >= SUP_PASS_FRACTION_NEEDED - 1e-12)
    eligible = [m for m in models if m["eg1_pass"]]
    selected = min(eligible if eligible else models, key=lambda m: m["training_summary"]["best_val_loss"])

    out_doc = {
        "record_type": "engineering_validation_EG1_closed_loop_sup_gate",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(),
        "method": "ENG-SUP supervised shared-local-event gate trained on 6 teacher closed-loop-stage slices (s_init = A s_ampa at slice start) + 1 open-loop retention pack; EG-1 gate metrics evaluated on UNCHANGED v2 open-loop held-out protocol and UNCHANGED EG1_THRESHOLDS.",
        "training_signal_formula": eng_gate.EVENT_GATE_LOSS_SPEC,
        "hp_common": hp_base, "eg1_thresholds": EG1_THRESHOLDS,
        "heldout_seeds": ho_seeds, "heldout_s_init": ho_s_init.tolist(),
        "sup_n_models": len(models), "sup_pass_fraction_needed": SUP_PASS_FRACTION_NEEDED,
        "sup_n_models_eg1_pass": n_pass, "EG1_group_pass": sup_group_pass,
        "selected_sup_label": selected["label"], "selected_sup_ckpt_path": selected["ckpt_path"],
        "models": models,
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    sup_out_path = _resolve_path(args.sup_json)
    sup_out_path.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[EG1-cl] group pass={sup_group_pass} ({n_pass}/{len(models)}); wrote {sup_out_path}; commit before closed_loop part", flush=True)


def part_closed_loop(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    doc = json.loads(_resolve_path(args.sup_json).read_text(encoding="utf-8"))
    ho_seeds = list(eng.eng_seeds()["dev_ho"])

    jobs = []
    for m in doc["models"]:
        label = m["label"]
        ck = load_checkpoint_file(m["ckpt_path"], map_location="cpu")
        for s in ho_seeds:
            for kind in ("ENG-SUP", "A", "no_learning"):
                payload = {
                    "kind": kind, "seed": int(s),
                    "cfg_e_dict": m["cfg_e_dict"], "cfg_a_dict": m["cfg_a_dict"],
                    "n_ticks": int(args.n_ticks), "num_threads": 1,
                }
                if kind != "A":
                    payload["rule_sd"] = ck["best_sd"]
                    payload["training_signal"] = ck["training_signal"] if kind == "ENG-SUP" else "plasticity_disabled_life"
                jobs.append({"tag": (label, kind, int(s)), "payload": payload})

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(args.workers), len(jobs)))) as pool:
        tagged = pool.map(eng.long_closed_loop_tagged, jobs, chunksize=1)

    by_key = {(item["tag"][0], item["tag"][1], int(item["tag"][2])): item["rec"] for item in tagged}
    eg2_models = {}
    n_eg2_pass = 0
    for m in doc["models"]:
        label = m["label"]
        agg = aggregate_eg2_v2_for_model(label, ho_seeds, by_key)
        eg2_models[label] = agg
        if agg["eg2_pass"]:
            n_eg2_pass += 1
        print(
            f"[EG2v2 {label}] pass={agg['eg2_pass']} stable={agg['n_stable_seeds']}/4 A_stable={agg['a_self_stable_count']}/4 "
            f"corr={agg['s_bins_corr_with_A_mean']:.3f} |s_end E-A|={agg['abs_end_s_diff_vs_A']:.3f} (E {agg['mean_e_s_end']:.3f}, A {agg['mean_a_s_end']:.3f}) "
            f"gain E={agg['mean_gain_over_nl_hz']:+.2f}Hz vs A={agg['A_mean_gain_over_nl_hz']:+.2f}Hz (pos seeds {agg['n_positive_gain_seeds']}/4) "
            f"failed={[k for k, v in agg['eg2_checks'].items() if not v]}",
            flush=True,
        )

    n_models = len(doc["models"])
    eg2_group_pass = bool(n_eg2_pass / float(n_models) >= SUP_PASS_FRACTION_NEEDED - 1e-12)
    n_both = sum(1 for m in doc["models"] if m["eg1_pass"] and eg2_models[m["label"]]["eg2_pass"])
    both_groups_pass = bool(doc["EG1_group_pass"] and eg2_group_pass)
    eligible = [lab for lab in eg2_models if eg2_models[lab]["eg2_pass"]]
    selected = eligible[0] if eligible else doc["selected_sup_label"]
    if len(eligible) > 1:
        selected = min(eligible, key=lambda lab: (-eg2_models[lab]["s_bins_corr_with_A_mean"], abs(eg2_models[lab]["abs_end_s_diff_vs_A"])))

    out_doc = {
        "record_type": "engineering_validation_EG2_closed_loop_v2",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(),
        "source_sup_json": str(args.sup_json),
        "prior_v1_sup_json_reference": CLOSED_LOOP_SUP_JSON_REL,
        "amendment_ref": "E-N3 (pre-amended before any v2 run: stability bounds made consistent with paired A; A-tracking checks unchanged)",
        "eg2_v2_stability_bounds": EG2_V2_STABILITY_BOUNDS,
        "eg2_unchanged_thresholds": EG2_THRESHOLDS,
        "n_ticks": int(args.n_ticks), "sim_ms_per_life": float(args.n_ticks), "ho_seeds": ho_seeds,
        "eg2_models": eg2_models, "eg2_n_models_pass": n_eg2_pass,
        "EG2_group_pass": eg2_group_pass, "EG1_group_pass": bool(doc["EG1_group_pass"]),
        "both_groups_pass": both_groups_pass, "n_models_passing_both_eg1_and_eg2": n_both,
        "selected_eng_sup_label": selected,
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    eng.log_eng_iteration({
        "kind": "EG2_long_closed_loop_eval_v2", "n_ticks": int(args.n_ticks),
        "eg2_n_models_pass": n_eg2_pass, "EG2_group_pass": eg2_group_pass, "both_groups_pass": both_groups_pass,
        "selected_eng_sup_label": selected,
    })
    cl_out_path = _resolve_path(args.cl_json)
    cl_out_path.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[EG2v2] group pass={eg2_group_pass} ({n_eg2_pass}/{n_models}), both EG1+EG2 pass={both_groups_pass}; wrote {cl_out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("sup", "closed_loop"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eval-trials", type=int, default=24)
    ap.add_argument("--n-ticks", type=int, default=20000)
    ap.add_argument("--sup-json", type=str, default="docs/data/mc_eng_gate_closed_sup_v2_eval.json")
    ap.add_argument("--cl-json", type=str, default="docs/data/mc_eng_closed_loop_v2_eval.json")
    ap.add_argument("--label-prefix", type=str, default="eng_cls_v2")
    args = ap.parse_args()
    if args.part == "sup":
        part_sup(args)
    else:
        part_closed_loop(args)


if __name__ == "__main__":
    main()
