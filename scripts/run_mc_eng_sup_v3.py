#!/usr/bin/env python3
"""EG-1 v3 supervised gate (decoupled s_init + class-bias loss) and EG-2 v3 closed loop (dev seeds only).

Engineering mode: is_scientific_result=False, zero experimental-search budget. Writes new files only
(refuses to overwrite existing target JSONs). Thresholds unchanged: EG1_THRESHOLDS from run_mc_eng_gate
on unchanged open-loop held-out protocol; EG-2 via aggregate_eg2_v2_for_model (E-N3 bounds, unchanged
A-tracking criteria and paired A self-stability requirement).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit import eng, eng_gate
from ncalive_brain.microcircuit.eng_gate import SUP_V3_JSON_REL
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label
from run_mc_eng_gate import EG1_THRESHOLDS, SUP_PASS_FRACTION_NEEDED, SUP_TRAIN_RUN_SEEDS, eg1_model_pass
from run_mc_eng_sup_cl import EG2_THRESHOLDS, EG2_V2_STABILITY_BOUNDS, aggregate_eg2_v2_for_model

SUP_V3_CL_JSON_REL = "docs/data/mc_eng_closed_loop_v3_eval.json"


def _rpath(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p)


def part_sup(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    out_sup = _rpath(args.sup_json)
    if out_sup.exists():
        raise FileExistsError(f"refusing to overwrite: {out_sup}")
    seeds = eng.eng_seeds()
    ho_seeds = list(seeds["dev_ho"])
    train_seeds = list(seeds["dev_sup"])
    val_seeds = [3130, 3131, 3132, 3133]

    hp_base = {
        "train_seeds": train_seeds, "val_seeds": val_seeds, "group_reps": 4,
        "slice_n_trials": 12, "cl_total_trials": 180, "cl_start_trials": [0, 45, 90, 140],
        "cl_hi_start_trial": 160, "n_open_packs": 3, "open_n_trials": 12,
        "val_open_n_trials": 12, "val_cl_total_trials": 180, "val_cl_start_trials": [30, 120], "val_slice_n_trials": 12,
        "s_init_lo": 0.7, "s_init_hi": 1.3,
        "w_leak": 4.0, "w_cf": 4.0, "w_bias": 50.0,
        "lr": float(args.lr), "lr_min_frac": 0.1, "max_grad_norm": 10.0,
        "min_updates": 100, "max_updates": 2000, "eval_every": 20,
        "plateau_rel_tol": 0.005, "patience_evals": 20,
        "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02, "num_threads_per_worker": 1,
    }
    jobs = [{"hp": dict(hp_base, train_run_seed=int(rs)), "label": f"{args.label_prefix}_r{rs}"} for rs in SUP_TRAIN_RUN_SEEDS]

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(len(jobs), int(args.workers)))) as pool:
        train_outs = pool.map(eng_gate.train_eng_supervised_v3, jobs)

    ho_s_init = torch.tensor(np.random.default_rng(310999).uniform(0.7, 1.5, size=len(ho_seeds)), dtype=torch.float32)
    ho_ds_1 = eng_gate.build_shared_event_dataset(
        int(ho_seeds[0]), [int(s) * 3571 + 101 for s in ho_seeds], n_trials=int(args.eval_trials), mech_lr=0.004,
    )
    ho_ds_2 = eng_gate.build_shared_event_dataset(
        int(ho_seeds[1]), [int(s) * 2221 + 503 for s in ho_seeds], n_trials=int(args.eval_trials), mech_lr=0.004,
    )
    ho_events = [ho_ds_1, ho_ds_2]
    s_ho_per = [ho_s_init, ho_s_init]

    models = []
    for j, out in zip(jobs, train_outs):
        best_sd = out["best_sd"]
        data_ho = eng_gate.eval_rule_on_events(best_sd, out["cfg_e_dict"], out["cfg_a_dict"], ho_events, s_ho_per)
        gm = eng_gate.gate_event_metrics(data_ho, train_data=out["train_pack0_arrays"])
        passed, checks = eg1_model_pass(gm)
        summary_train = {k: v for k, v in out.items() if k not in ("best_sd", "cfg_e_dict", "cfg_a_dict", "train_pack0_arrays")}
        models.append({
            "label": out["label"], "train_run_seed": int(j["hp"]["train_run_seed"]),
            "ckpt_path": out["ckpt_path"], "cfg_e_dict": out["cfg_e_dict"], "cfg_a_dict": out["cfg_a_dict"],
            "training_summary": summary_train, "heldout_gate_metrics": gm, "eg1_checks": checks, "eg1_pass": bool(passed),
        })
        eng.log_eng_iteration({
            "kind": "EG1_supervised_v3_train_and_eval", "label": out["label"], "ckpt_path": out["ckpt_path"],
            "hp": dict(j["hp"]), "n_updates_executed": summary_train["n_updates_executed"],
            "converged_stop": summary_train["converged_stop"],
            "best_val_loss": summary_train["best_val_loss"], "heldout_gate_metrics": gm, "eg1_pass": bool(passed),
        })
        print(
            f"[EG1-sup-v3 {out['label']}] updates={summary_train['n_updates_executed']} conv={summary_train['converged_stop']} "
            f"best_val={summary_train['best_val_loss']:.4f} | R2={gm['R2_ds_on_m_nonzero']:.4f} r={gm['r_ds_on_m_nonzero']:.4f} "
            f"gate_idx={gm['gate_modulation_index']:.4f} RMSE_m0={gm['RMSE_ds_on_m_zero']:.5f} mAE_m0={gm['mean_abs_ds_on_m_zero']:.5f} "
            f"train_R2={gm['train_R2_m_nonzero']:.4f} -> pass={passed} failed={[k for k, v in checks.items() if not v]}",
            flush=True,
        )

    n_pass = sum(1 for m in models if m["eg1_pass"])
    sup_group_pass = bool(n_pass / float(len(models)) >= SUP_PASS_FRACTION_NEEDED - 1e-12)
    eligible = [m for m in models if m["eg1_pass"]]
    selected = min(eligible if eligible else models, key=lambda m: m["training_summary"]["best_val_loss"])

    out_doc = {
        "record_type": "engineering_validation_EG1_sup_v3",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(), "method": "Decoupled uniform s_init per pack + class-separated mean-bias penalty in supervised ds loss (E-N6); fresh random init strict E-strict LearnedRule",
        "training_signal_formula": eng_gate.SUP_V3_LOSS_SPEC,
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
    out_sup.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[EG1-sup-v3] group pass={sup_group_pass} ({n_pass}/{len(models)}); wrote {out_sup}; commit before closed_loop", flush=True)
    return out_sup


def part_closed_loop(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    sup_path = _rpath(args.sup_json)
    cl_out = _rpath(args.cl_json)
    if cl_out.exists():
        raise FileExistsError(f"refusing to overwrite: {cl_out}")
    doc = json.loads(sup_path.read_text(encoding="utf-8"))
    ho_seeds = list(eng.eng_seeds()["dev_ho"])

    jobs = []
    for m in doc["models"]:
        label = m["label"]
        ck = load_checkpoint_file(m["ckpt_path"], map_location="cpu")
        for s in ho_seeds:
            for kind in ("ENG-SUP", "A", "no_learning"):
                payload = {
                    "kind": kind, "seed": int(s), "cfg_e_dict": m["cfg_e_dict"], "cfg_a_dict": m["cfg_a_dict"],
                    "n_ticks": int(args.n_ticks), "num_threads": 1,
                }
                if kind != "A":
                    payload["rule_sd"] = ck["best_sd"]
                    payload["training_signal"] = ck["training_signal"] if kind == "ENG-SUP" else "plasticity_disabled_life"
                jobs.append({"tag": (label, kind, int(s)), "payload": payload})

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(args.cl_workers), len(jobs)))) as pool:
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
            f"[EG2v3 {label}] pass={agg['eg2_pass']} stable={agg['n_stable_seeds']}/4 A_stable={agg['a_self_stable_count']}/4 "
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
        "record_type": "engineering_validation_EG2_v3_closed_loop",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(), "source_sup_json": str(sup_path),
        "eg2_v2_stability_bounds": EG2_V2_STABILITY_BOUNDS, "eg2_unchanged_thresholds": EG2_THRESHOLDS,
        "n_ticks": int(args.n_ticks), "ho_seeds": ho_seeds,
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
        "kind": "EG2_v3_closed_loop_eval", "n_ticks": int(args.n_ticks), "eg2_n_models_pass": n_eg2_pass,
        "EG2_group_pass": eg2_group_pass, "both_groups_pass": both_groups_pass, "selected_eng_sup_label": selected,
    })
    cl_out.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[EG2v3] group pass={eg2_group_pass} ({n_eg2_pass}/{n_models}), both_groups_pass={both_groups_pass}; wrote {cl_out}", flush=True)
    return cl_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("sup", "closed_loop"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cl-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-trials", type=int, default=24)
    ap.add_argument("--n-ticks", type=int, default=20000)
    ap.add_argument("--sup-json", type=str, default=SUP_V3_JSON_REL)
    ap.add_argument("--cl-json", type=str, default=SUP_V3_CL_JSON_REL)
    ap.add_argument("--label-prefix", type=str, default="eng_sup_v3")
    args = ap.parse_args()
    if args.part == "sup":
        part_sup(args)
    else:
        part_closed_loop(args)


if __name__ == "__main__":
    main()
