#!/usr/bin/env python3
"""DAgger rounds for ENG-SUP lineages: supervised gate + EG-2 closed loop (dev seeds only).

Engineering mode: is_scientific_result=False, zero experimental-search budget (SHA-256 verified).
Never overwrites existing output JSONs (raises FileExistsError if target exists). Sequential pools
only: Pool(workers<=3) for DAgger fine-tuning first, then Pool(cl_workers<=4) for EG-2 closed loop.
Thresholds: EG1_THRESHOLDS unchanged; EG-2 uses E-N3 A-consistent bounds via aggregate_eg2_v2_for_model
(A-tracking criteria unchanged, paired A self-stability check enforced).
"""

from __future__ import annotations

import argparse
import hashlib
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
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label
from run_mc_eng_gate import EG1_THRESHOLDS, SUP_PASS_FRACTION_NEEDED, SUP_TRAIN_RUN_SEEDS, eg1_model_pass
from run_mc_eng_sup_cl import EG2_THRESHOLDS, EG2_V2_STABILITY_BOUNDS, aggregate_eg2_v2_for_model


def _sup_path(round_idx: int, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        return p if p.is_absolute() else (ROOT / p)
    return ROOT / f"docs/data/mc_eng_dagger_round{round_idx}_sup.json"


def _cl_path(round_idx: int, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        return p if p.is_absolute() else (ROOT / p)
    return ROOT / f"docs/data/mc_eng_dagger_round{round_idx}_cl.json"


def part_sup(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    r = int(args.round)
    out_sup = _sup_path(r, args.sup_json)
    if out_sup.exists():
        raise FileExistsError(f"refusing to overwrite existing round JSON: {out_sup}")

    src_sup = Path(args.src_sup_json) if args.src_sup_json else (
        ROOT / "docs/data/mc_eng_gate_closed_sup_v2_eval.json" if r == 1 else ROOT / f"docs/data/mc_eng_dagger_round{r-1}_sup.json"
    )
    if not src_sup.is_absolute():
        src_sup = ROOT / src_sup
    doc_src = json.loads(src_sup.read_text(encoding="utf-8"))
    by_rs = {int(m["train_run_seed"]): m for m in doc_src["models"]}
    seeds = eng.eng_seeds()
    train_seeds = list(seeds["dev_sup"])
    val_seeds = [3130, 3131, 3132, 3133]

    hp_base = {
        "train_seeds": train_seeds, "val_seeds": val_seeds,
        "group_reps": 4, "round_idx": r,
        "learner_life_trials": 222,
        "learner_start_trials": [0, 20, 40, 60, 80, 100, 125, 150, 180, 205],
        "slice_n_trials": 10,
        "teacher_total_trials": 160,
        "teacher_start_trials": [30, 145],
        "open_retention_n_trials": 10,
        "val_open_n_trials": 12, "val_slice_n_trials": 12,
        "val_closed_total_trials": 135, "val_closed_start_trials": [30, 120],
        "s_init_lo": 0.7, "s_init_hi": 1.3,
        "w_leak": 4.0, "w_cf": 4.0,
        "lr": float(args.lr), "lr_min_frac": 0.1, "max_grad_norm": 10.0,
        "min_updates": 200, "max_updates": 1200, "eval_every": 20,
        "plateau_rel_tol": 0.005, "patience_evals": 15,
        "teacher_mech_lr": 0.004, "edge_init_out_std": 0.02,
        "num_threads_per_worker": 1,
    }

    jobs = []
    for rs in SUP_TRAIN_RUN_SEEDS:
        m = by_rs[int(rs)]
        ck_path = Path(m["ckpt_path"])
        ck = load_checkpoint_file(ck_path, map_location="cpu")
        jobs.append({
            "hp": dict(hp_base, train_run_seed=int(rs)),
            "label": f"{args.label_prefix}_r{int(rs)}",
            "init_rule_sd": ck["best_sd"],
        })
        jobs[-1]["init_ckpt_path"] = str(ck_path)
        jobs[-1]["init_ckpt_sha256"] = hashlib.sha256(ck_path.read_bytes()).hexdigest()

    prefix = args.label_prefix if args.label_prefix else f"eng_dag_r{r}"
    for j in jobs:
        j["label"] = f"{prefix}_r{int(j['hp']['train_run_seed'])}"

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(len(jobs), int(args.workers)))) as pool:
        train_outs = pool.map(eng_gate.train_eng_dagger_lineage, jobs)

    ho_seeds = list(seeds["dev_ho"])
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
            "training_summary": summary_train,
            "heldout_gate_metrics": gm, "eg1_checks": checks, "eg1_pass": bool(passed),
            "init_ckpt_sha256": j["init_ckpt_sha256"], "init_ckpt_path": j["init_ckpt_path"],
        })
        eng.log_eng_iteration({
            "kind": "EG1_dagger_round_train_and_eval", "round": r, "label": out["label"], "ckpt_path": out["ckpt_path"],
            "hp": dict(j["hp"]), "n_updates_executed": summary_train["n_updates_executed"],
            "converged_stop": summary_train["converged_stop"],
            "best_val_loss": summary_train["best_val_loss"], "baseline_untrained_val_loss": summary_train["baseline_untrained_val_loss"],
            "heldout_gate_metrics": gm, "eg1_pass": bool(passed),
        })
        print(
            f"[DAGGER sup r{r} {out['label']}] updates={summary_train['n_updates_executed']} conv={summary_train['converged_stop']} "
            f"best_val={summary_train['best_val_loss']:.4f} | R2={gm['R2_ds_on_m_nonzero']:.4f} gate_idx={gm['gate_modulation_index']:.4f} "
            f"RMSE_m0={gm['RMSE_ds_on_m_zero']:.5f} train_R2={gm['train_R2_m_nonzero']:.4f} -> eg1_pass={passed} failed={[k for k, v in checks.items() if not v]}",
            flush=True,
        )

    n_pass = sum(1 for m in models if m["eg1_pass"])
    sup_group_pass = bool(n_pass / float(len(models)) >= SUP_PASS_FRACTION_NEEDED - 1e-12)
    eligible = [m for m in models if m["eg1_pass"]]
    selected = min(eligible if eligible else models, key=lambda m: m["training_summary"]["best_val_loss"])

    out_doc = {
        "record_type": "engineering_validation_dagger_sup_round",
        "round": r, "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(), "source_sup_json": str(src_sup.relative_to(ROOT) if src_sup.is_relative_to(ROOT) else src_sup),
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
    out_sup.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[DAGGER sup r{r}] EG1 group pass={sup_group_pass} ({n_pass}/{len(models)}); wrote {out_sup}; commit before closed_loop", flush=True)
    return out_sup


def part_closed_loop(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    r = int(args.round)
    sup_path = _sup_path(r, args.sup_json)
    cl_out = _cl_path(r, args.cl_json)
    if cl_out.exists():
        raise FileExistsError(f"refusing to overwrite existing round CL JSON: {cl_out}")
    doc = json.loads(sup_path.read_text(encoding="utf-8"))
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
            f"[DAGGER cl r{r} {label}] pass={agg['eg2_pass']} stable={agg['n_stable_seeds']}/4 A_stable={agg['a_self_stable_count']}/4 "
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
        "record_type": "engineering_validation_dagger_closed_loop_round",
        "round": r, "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(),
        "source_sup_json": str(sup_path.relative_to(ROOT) if sup_path.is_relative_to(ROOT) else sup_path),
        "amendment_ref": "E-N3 (EG2_V2_STABILITY_BOUNDS; A-tracking unchanged; paired A self-stable required)",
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
        "kind": "EG2_dagger_round_closed_loop_eval", "round": r, "n_ticks": int(args.n_ticks),
        "eg2_n_models_pass": n_eg2_pass, "EG2_group_pass": eg2_group_pass, "both_groups_pass": both_groups_pass,
        "n_models_passing_both_eg1_and_eg2": n_both, "selected_eng_sup_label": selected,
    })
    cl_out.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[DAGGER cl r{r}] EG2 pass={eg2_group_pass} ({n_eg2_pass}/{n_models}), both_groups_pass={both_groups_pass}; wrote {cl_out}", flush=True)
    return cl_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--part", choices=("all", "sup", "closed_loop"), default="all")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cl-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-trials", type=int, default=24)
    ap.add_argument("--n-ticks", type=int, default=20000)
    ap.add_argument("--src-sup-json", type=str, default=None)
    ap.add_argument("--sup-json", type=str, default=None)
    ap.add_argument("--cl-json", type=str, default=None)
    ap.add_argument("--label-prefix", type=str, default=None)
    args = ap.parse_args()
    if args.part in ("all", "sup"):
        part_sup(args)
    if args.part in ("all", "closed_loop"):
        part_closed_loop(args)


if __name__ == "__main__":
    main()
