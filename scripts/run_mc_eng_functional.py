#!/usr/bin/env python3
"""EG-3/EG-4 functional-only training until convergence and life evaluation (dev seeds only).

Modes:
  pilot    - development hyperparameter pilot on explicit dev seeds (default 3100-3103) with pilot
             --max-updates cap (default 1200); NOT an acceptance run; writes versioned pilot JSON.
  official - pre-declared EG-3/EG-4 acceptance on all 8 dev meta seeds [3100..3107] with official_meta_hp
             (spec min/max updates 300/2500, eval every 25, EMA rule) and unchanged EG3/EG4 gate rules;
             writes docs/data/mc_eng_func_eval.json (refuses overwrite).
Engineering mode: is_scientific_result=False everywhere, zero experimental-search budget (SHA-256
of scientific budgets verified before and after every stage). Sequential pools only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit import eng, eng_func
from ncalive_brain.microcircuit.eng_func import ENG_FUNC_JSON_REL
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label, validate_manifest

LIFE_PARAMS_40 = {"n_life_trials": 40, "n_probe_fit_trials": 24, "n_probe_test_trials": 40}
LIFE_PARAMS_80 = {"n_life_trials": 80, "n_probe_fit_trials": 24, "n_probe_test_trials": 40}


def _rpath(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (ROOT / p)


def _run_life_pools(train_outs: list[dict[str, Any]], cl_workers: int) -> dict[str, Any]:
    jobs: list[dict[str, Any]] = []
    for t in train_outs:
        s = int(t["seed"])
        jobs.append({
            "kind": "ENG-FUNC", "tag": ("ENG-FUNC", s, 40),
            "payload": {"ckpt_path": t["ckpt_path"], "life_params": LIFE_PARAMS_40, "num_threads": 1},
        })
        cfg_a = eng.build_eng_imm_cfg_dict("A", s, mech_lr=0.004)
        jobs.append({
            "kind": "A", "tag": ("A", s, 40),
            "payload": {"rung": "P0", "seed": s, "cfg_dict": cfg_a, "life_params": LIFE_PARAMS_40, "num_threads": 1},
        })
        jobs.append({
            "kind": "ENG-FUNC-ext80", "tag": ("ENG-FUNC-ext80", s, 80),
            "payload": {"ckpt_path": t["ckpt_path"], "life_params": LIFE_PARAMS_80, "num_threads": 1},
        })

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(cl_workers), len(jobs)))) as pool:
        tagged = pool.map(eng_func.eval_eng_func_life_dispatch, jobs, chunksize=1)

    mans = [item["manifest"] for item in tagged]
    for m in mans:
        validate_manifest(m)
        assert _contains_forbidden(m) is None

    by_key = {(item["tag"][0], int(item["tag"][1]), int(item["tag"][2])): item["rec"] for item in tagged}
    seeds = sorted(int(t["seed"]) for t in train_outs)
    e40 = [by_key[("ENG-FUNC", s, 40)] for s in seeds]
    a40 = [by_key[("A", s, 40)] for s in seeds]
    e80 = [by_key[("ENG-FUNC-ext80", s, 80)] for s in seeds]
    return {"e40": e40, "a40": a40, "e80": e80, "manifests": mans}


def run_official(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    out_json = _rpath(args.out_json)
    if out_json.exists():
        raise FileExistsError(f"refusing to overwrite official output: {out_json}")

    hp_base = eng_func.official_meta_hp(num_threads=1)
    assert hp_base["min_updates"] == 300 and hp_base["max_updates"] == 2500 and hp_base["eval_every"] == 25
    assert hp_base["tgt_high_hz"] == eng_func.TGT_HIGH_HZ and hp_base["tgt_low_hz"] == eng_func.TGT_LOW_HZ

    precond = eng_func.objective_alignment_precondition()
    print(f"[EG3 official precond] pass={precond['pass']} ratio={precond['ratio_A_over_nl']:.4f} loss_A={precond['loss_task_A_fixed_postlife_s']:.2f} loss_nl={precond['loss_task_no_learning']:.2f}", flush=True)
    if not precond["pass"]:
        raise RuntimeError(f"Objective alignment precondition failed before official training: {precond}")

    seeds = list(eng.eng_seeds()["dev_meta"])
    jobs = [{"seed": int(s), "label": f"{args.label}_s{int(s)}", "hp": dict(hp_base)} for s in seeds]
    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(args.workers), len(jobs)))) as pool:
        train_outs = pool.map(eng_func.train_eng_func_worker, jobs)

    for t in sorted(train_outs, key=lambda x: int(x["seed"])):
        print(
            f"[EG3 train seed {t['seed']}] updates={t['n_updates_executed']} converged_stop={t['converged_stop']} "
            f"val_untrained={t['val_loss_untrained']:.2f} final_ema={t['final_ema_val_loss']:.2f} (ratio {t['final_ema_over_untrained_ratio']:.3f}) wall={t['wall_sec']:.1f}s",
            flush=True,
        )
        eng.log_eng_iteration({
            "kind": "ENG_FUNC_official_meta_train", "label": t["label"], "seed": int(t["seed"]),
            "ckpt_path": t["ckpt_path"], "ckpt_sha256": t["ckpt_sha256"], "hp": t["hp"],
            "converged_stop": t["converged_stop"], "n_updates_executed": t["n_updates_executed"],
            "val_loss_untrained": t["val_loss_untrained"], "final_ema_val_loss": t["final_ema_val_loss"],
            "bptt_horizon_ms": t["bptt_horizon_ms"], "episode_ms": t["episode_ms"], "training_signal": t["training_signal"],
        })

    life = _run_life_pools(train_outs, int(args.cl_workers))
    e40, a40, e80 = life["e40"], life["a40"], life["e80"]
    func_summary = eng_func.summarize_func_life_records(e40, "P0")
    a_summary = eng_func.summarize_func_life_records(a40, "P0")
    ext80_summary = eng_func.summarize_func_life_records(e80, "P0")

    n_meta_conv_stop = sum(1 for t in train_outs if t["converged_stop"])
    eg3_pass, eg3_checks = eng_func.compute_eg3_gate(func_summary, e40, n_meta_conv_stop, precond["pass"], expected_n_seeds=8)
    eg4_pass, eg4_checks, eg4_metrics = eng_func.compute_eg4_gate(func_summary, e40)

    bptt_vals = {float(t["bptt_horizon_ms"]) for t in train_outs}
    assert len(bptt_vals) == 1
    bptt_horizon_ms = next(iter(bptt_vals))
    ep_ms_vals = {float(t["episode_ms"]) for t in train_outs}
    assert len(ep_ms_vals) == 1

    out_doc = {
        "record_type": "engineering_validation_EG3_EG4_functional_official_dev",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(), "label": args.label,
        "objective_alignment_precondition": precond,
        "hp_common": hp_base, "bptt_horizon_ms": bptt_horizon_ms, "episode_ms": next(iter(ep_ms_vals)),
        "train_summaries": train_outs, "n_meta_converged_stop": n_meta_conv_stop,
        "EG3_pass": bool(eg3_pass), "eg3_checks": eg3_checks,
        "EG4_pass": bool(eg4_pass), "eg4_checks": eg4_checks, "eg4_metrics": eg4_metrics,
        "EG3_EG4_both_pass": bool(eg3_pass and eg4_pass),
        "func_summary": func_summary, "A_reference_summary": a_summary, "ENG_FUNC_ext80_diagnostic_summary": ext80_summary,
        "life_records_40": e40, "life_records_A_40": a40, "life_records_ext80": e80, "manifests": life["manifests"],
        "scientific_conclusion": (
            "engineering_dod_eg3_eg4_passed_on_dev_seeds_not_scientific_emergence_result"
            if (eg3_pass and eg4_pass) else "engineering_not_ready_or_in_progress"
        ),
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    for m in out_doc["manifests"]:
        validate_manifest(m)
    out_json.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    eng.log_eng_iteration({
        "kind": "ENG_FUNC_official_life_eval", "label": args.label, "out_json": str(out_json.relative_to(ROOT)),
        "EG3_pass": bool(eg3_pass), "EG4_pass": bool(eg4_pass), "EG3_EG4_both_pass": bool(eg3_pass and eg4_pass),
        "n_seeds_5part_converged": int(func_summary["n_seeds_converged_functional_5part"]),
        "n_meta_converged_stop": int(n_meta_conv_stop),
        "above_chance_vs_no_learning": bool(func_summary["above_chance_vs_no_learning_preregistered"]),
        "eg4_metrics": eg4_metrics,
    })
    eng.assert_scientific_budgets_untouched()
    print(
        f"[EG3/EG4 official] EG3_pass={eg3_pass} (failed={[k for k, v in eg3_checks.items() if not v]}), "
        f"EG4_pass={eg4_pass} (failed={[k for k, v in eg4_checks.items() if not v]}), both={eg3_pass and eg4_pass}; wrote {out_json}",
        flush=True,
    )


def run_pilot(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    label = str(args.label)
    out_json = _rpath(args.out_json) if args.out_json else _rpath(f"docs/data/mc_eng_func_pilot_{label}.json")
    if out_json.exists():
        raise FileExistsError(f"refusing to overwrite pilot output: {out_json}")

    hp_base = eng_func.official_meta_hp(num_threads=1)
    hp_base["lr"] = float(args.lr)
    hp_base["max_grad_norm"] = float(args.max_grad_norm)
    hp_base["mod_env_scale"] = float(args.mod_env_scale)
    hp_base["max_updates"] = int(args.max_updates)
    hp_base["min_updates"] = int(min(300, int(args.max_updates)))
    hp_base["ckpt_subdir"] = f"func_pilot_{label}"
    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]

    precond = eng_func.objective_alignment_precondition()
    print(f"[func pilot {label} precond] pass={precond['pass']} ratio={precond['ratio_A_over_nl']:.4f}", flush=True)
    if not precond["pass"]:
        raise RuntimeError(f"Precondition failed for pilot: {precond}")

    jobs = [{"seed": int(s), "label": f"{label}_s{int(s)}", "hp": dict(hp_base), "life_params": LIFE_PARAMS_40} for s in seeds]
    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(args.workers), len(jobs)))) as pool:
        results = pool.map(eng_func.train_and_life_eng_func_worker, jobs)

    train_outs = [r["train"] for r in results]
    life_recs = [r["life_rec"] for r in results]
    mans = [r["manifest"] for r in results]
    for m in mans:
        validate_manifest(m)

    ps = eng_func.summarize_func_life_records(life_recs, "P0")
    cc = ps["contingent_contrasts"]
    pp = ps["per_life_arm_probes"]
    summary_print = {
        "n_seeds": len(seeds),
        "n_seeds_5part_converged": int(ps["n_seeds_converged_functional_5part"]),
        "above_chance_vs_no_learning_mechanical": bool(ps["above_chance_vs_no_learning_preregistered"]),
        "n_meta_converged_stop": sum(1 for t in train_outs if t["converged_stop"]),
        "cont_minus_shuf_777_mean_hz": float(cc["777"]["contingent_minus_shuffled_M_env"]["diff_summary"]["mean"]),
        "cont_minus_zm_777_mean_hz": float(cc["777"]["contingent_minus_zero_modulator"]["diff_summary"]["mean"]),
        "cont_minus_shuf_ind_mean_hz": float(cc["ind"]["contingent_minus_shuffled_M_env"]["diff_summary"]["mean"]),
        "cont_minus_zm_ind_mean_hz": float(cc["ind"]["contingent_minus_zero_modulator"]["diff_summary"]["mean"]),
        "s_delta_cont_mean": float(pp["contingent"]["s_ampa_delta_mean"]["mean"]),
        "s_delta_shuf_mean": float(pp["shuffled_M_env"]["s_ampa_delta_mean"]["mean"]),
        "s_delta_zm_mean": float(pp["zero_modulator"]["s_ampa_delta_mean"]["mean"]),
        "s_end_per_arm": {m: float(pp[m]["s_ampa_end_mean"]["mean"]) for m in ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")},
        "q777_diff_per_arm_mean": {m: float(pp[m]["q_ro_diff_777_hz"]["mean"]) for m in ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")},
        "per_seed_convergence": [
            {
                "seed": int(r["seed"]), "5part": bool(r["converged_functional_5part"]),
                "cont_nl_777": round(r["gain_vs_no_learning_777_hz"], 2),
                "cont_nl_ind": round(r["gain_vs_no_learning_ind_hz"], 2),
                "cont_sh_777": round(r["contingent_minus_shuffled_777_hz"], 2),
                "cont_zm_777": round(r["contingent_minus_zero_modulator_777_hz"], 2),
            }
            for r in ps["per_seed_convergence"]
        ],
    }
    out_doc = {
        "record_type": "engineering_validation_EG3_EG4_functional_DEV_PILOT",
        "is_scientific_result": False, "engineering_mode": True, "is_pilot_not_acceptance": True,
        "consumes_experimental_search_budget": False, "code_version": code_version(), "label": label,
        "objective_alignment_precondition": precond, "hp_common": hp_base,
        "train_summaries": [{k: v for k, v in t.items() if k != "last_curve_rows"} for t in train_outs],
        "pilot_life_summary_numbers": summary_print,
        "func_summary": ps, "life_records_40": life_recs, "manifests": mans,
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    out_json.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for t in train_outs:
        eng.log_eng_iteration({
            "kind": "ENG_FUNC_dev_pilot_seed", "pilot_label": label, "seed": int(t["seed"]),
            "ckpt_path": t["ckpt_path"], "ckpt_sha256": t["ckpt_sha256"], "hp": t["hp"],
            "converged_stop": t["converged_stop"], "n_updates_executed": t["n_updates_executed"],
            "val_loss_untrained": t["val_loss_untrained"], "final_ema_val_loss": t["final_ema_val_loss"],
            "final_ema_over_untrained_ratio": t["final_ema_over_untrained_ratio"],
        })
    eng.log_eng_iteration({
        "kind": "ENG_FUNC_dev_pilot_summary", "pilot_label": label, "out_json": str(out_json.relative_to(ROOT)),
        "pilot_life_summary_numbers": summary_print,
    })
    eng.assert_scientific_budgets_untouched()
    print(f"[func pilot {label}] numbers={json.dumps(summary_print)}; wrote {out_json}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "official"), required=True)
    ap.add_argument("--label", type=str, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cl-workers", type=int, default=4)
    ap.add_argument("--seeds", type=str, default="3100,3101,3102,3103")
    ap.add_argument("--max-updates", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-grad-norm", type=float, default=1000.0)
    ap.add_argument("--mod-env-scale", type=float, default=1.0)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()
    if args.mode == "official":
        args.label = args.label or "eng_func_official_v1"
        args.out_json = args.out_json or ENG_FUNC_JSON_REL
        run_official(args)
    else:
        args.label = args.label or "fp_v1"
        run_pilot(args)


if __name__ == "__main__":
    main()
