#!/usr/bin/env python3
"""EG-1 shared-local-event supervised gate training and held-out eval (development seeds only).

Engineering mode: is_scientific_result=False, zero experimental-search budget (verified SHA-256
of both scientific budget files before/after). Model count 3, pass rule >=2/3, thresholds from
scripts/run_mc_eng_gate.py (matching ENGINEERING_VALIDATION.md, never loosened). Does NOT overwrite
v1 files: writes docs/data/mc_eng_gate_events_eval.json.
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

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit import eng, eng_gate
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label
from run_mc_eng_gate import EG1_THRESHOLDS, SUP_PASS_FRACTION_NEEDED, SUP_TRAIN_RUN_SEEDS, eg1_model_pass


def part_sup(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    seeds = eng.eng_seeds()
    ho_seeds = list(seeds["dev_ho"])
    train_seeds = list(seeds["dev_sup"])
    val_seeds = [3130, 3131, 3132, 3133]

    hp_base = {
        "train_seeds": train_seeds,
        "val_seeds": val_seeds,
        "n_train_packs": int(args.n_train_packs),
        "n_train_event_batches": int(args.n_train_packs),
        "group_reps": int(args.group_reps),
        "n_trials_per_batch": int(args.n_trials_batch),
        "min_updates": int(args.min_updates),
        "max_updates": int(args.max_updates),
        "eval_every": int(args.eval_every),
        "lr": float(args.lr),
        "lr_min_frac": float(args.lr_min_frac),
        "max_grad_norm": float(args.max_grad_norm),
        "plateau_rel_tol": float(args.plateau_rel_tol),
        "patience_evals": int(args.patience_evals),
        "w_leak": float(args.w_leak),
        "w_cf": float(args.w_cf),
        "s_init_lo": 0.7,
        "s_init_hi": 1.3,
        "teacher_mech_lr": float(args.teacher_mech_lr),
        "edge_init_out_std": 0.02,
        "num_threads_per_worker": 1,
    }
    jobs = [{"hp": dict(hp_base, train_run_seed=int(rs)), "label": f"{args.label_prefix}_r{rs}"} for rs in SUP_TRAIN_RUN_SEEDS]

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(len(jobs), int(args.workers)))) as pool:
        train_outs = pool.map(eng_gate.train_eng_event_gate, jobs)

    ho_s_init = torch.tensor(np.random.default_rng(310999).uniform(0.7, 1.5, size=len(ho_seeds)), dtype=torch.float32)
    ho_ds_1 = eng_gate.build_shared_event_dataset(
        int(ho_seeds[0]), [int(s) * 3571 + 101 for s in ho_seeds],
        n_trials=int(args.eval_trials), mech_lr=float(args.teacher_mech_lr),
    )
    ho_ds_2 = eng_gate.build_shared_event_dataset(
        int(ho_seeds[1]), [int(s) * 2221 + 503 for s in ho_seeds],
        n_trials=int(args.eval_trials), mech_lr=float(args.teacher_mech_lr),
    )
    ho_events = [ho_ds_1, ho_ds_2]
    s_ho_per = [ho_s_init, ho_s_init]

    models = []
    for j, out in zip(jobs, train_outs):
        best_sd = out["best_sd"]
        data_ho = eng_gate.eval_rule_on_events(best_sd, out["cfg_e_dict"], out["cfg_a_dict"], ho_events, s_ho_per)
        data_tr = out["train_pack0_arrays"]
        gm = eng_gate.gate_event_metrics(data_ho, train_data=data_tr)
        gm["train_RMSE_ds_on_m_zero"] = float(eng_gate.eng.gate_metrics_from_arrays(data_tr)["RMSE_ds_on_m_zero"])
        passed, checks = eg1_model_pass(gm)
        summary_train = {k: v for k, v in out.items() if k not in ("best_sd", "cfg_e_dict", "cfg_a_dict", "train_pack0_arrays")}

        models.append({
            "label": out["label"], "train_run_seed": int(j["hp"]["train_run_seed"]),
            "ckpt_path": out["ckpt_path"], "cfg_e_dict": out["cfg_e_dict"], "cfg_a_dict": out["cfg_a_dict"],
            "training_summary": summary_train, "heldout_gate_metrics": gm,
            "eg1_checks": checks, "eg1_pass": bool(passed),
        })
        eng.log_eng_iteration({
            "kind": "EG1_shared_event_gate_train_and_eval", "label": out["label"], "ckpt_path": out["ckpt_path"],
            "method_version": "shared_local_events_stride1_ds_loss_v2", "hp": dict(j["hp"]),
            "n_updates_executed": summary_train["n_updates_executed"], "converged_stop": summary_train["converged_stop"],
            "best_val_loss": summary_train["best_val_loss"], "baseline_untrained_val_loss": summary_train["baseline_untrained_val_loss"],
            "heldout_gate_metrics": gm, "eg1_pass": bool(passed),
        })
        print(
            f"[EG1-events {out['label']}] updates={summary_train['n_updates_executed']} conv={summary_train['converged_stop']} "
            f"best_val={summary_train['best_val_loss']:.4f} (base {summary_train['baseline_untrained_val_loss']:.4f}) | "
            f"R2_nz={gm['R2_ds_on_m_nonzero']:.4f} r_nz={gm['r_ds_on_m_nonzero']:.4f} RMSE_m0={gm['RMSE_ds_on_m_zero']:.5f} "
            f"mAE_m0={gm['mean_abs_ds_on_m_zero']:.5f} cfM0_RMSE={gm['RMSE_ds_counterfactual_M0_vs_zero']:.5f} "
            f"gate_idx={gm['gate_modulation_index']:.4f} train_R2={gm['train_R2_m_nonzero']:.4f} "
            f"s_corr={gm['s_traj_corr_with_A_on_events']:.4f} -> pass={passed} failed={[k for k, v in checks.items() if not v]}",
            flush=True,
        )

    n_pass = sum(1 for m in models if m["eg1_pass"])
    sup_group_pass = bool(n_pass / float(len(models)) >= SUP_PASS_FRACTION_NEEDED - 1e-12)
    eligible = [m for m in models if m["eg1_pass"]]
    selected = min(eligible if eligible else models, key=lambda m: m["training_summary"]["best_val_loss"])

    out_doc = {
        "record_type": "engineering_validation_EG1_shared_event_supervised_gate",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(),
        "method": "Shared local events (exact spike_ring, spike_now, m_env, arrivals, touch mask) through unchanged apply_plasticity_at_tick; per-touch balanced ds_ampa loss (m!=0 fit + m==0 leakage); cosine lr schedule; best-val checkpoint on separate dev val seeds 3130-3133.",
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
    (ROOT / eng_gate.ENG_GATE_EVENTS_JSON_REL).write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[EG1-events] group pass={sup_group_pass} ({n_pass}/{len(models)}), selected={selected['label']}; wrote {eng_gate.ENG_GATE_EVENTS_JSON_REL}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("sup",), default="sup")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--lr-min-frac", type=float, default=0.2)
    ap.add_argument("--max-grad-norm", type=float, default=10.0)
    ap.add_argument("--w-leak", type=float, default=4.0)
    ap.add_argument("--w-cf", type=float, default=4.0)
    ap.add_argument("--teacher-mech-lr", type=float, default=0.004)
    ap.add_argument("--n-train-packs", type=int, default=2)
    ap.add_argument("--group-reps", type=int, default=4)
    ap.add_argument("--n-trials-batch", type=int, default=12)
    ap.add_argument("--eval-trials", type=int, default=24)
    ap.add_argument("--min-updates", type=int, default=100)
    ap.add_argument("--max-updates", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--plateau-rel-tol", type=float, default=0.02)
    ap.add_argument("--patience-evals", type=int, default=10)
    ap.add_argument("--label-prefix", type=str, default="eng_evg_v1")
    args = ap.parse_args()
    part_sup(args)


if __name__ == "__main__":
    main()
