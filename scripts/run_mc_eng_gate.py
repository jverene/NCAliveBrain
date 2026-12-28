#!/usr/bin/env python3
"""Engineering EG-1 (supervised gate) and EG-2 (long closed loop) on development seeds only.

Mode: engineering validation, is_scientific_result=False, zero experimental-search budget.
Model count (3) and pass rule (>=2/3 models pass all EG-1 / EG-2 checks) are fixed here BEFORE
running. Thresholds are those pre-declared in ENGINEERING_VALIDATION.md.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit import eng
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label

GATE_JSON_REL = "docs/data/mc_eng_gate_eval.json"

SUP_N_MODELS = 3
SUP_TRAIN_RUN_SEEDS = [3120, 3121, 3122]
SUP_PASS_FRACTION_NEEDED = 2.0 / 3.0

EG1_THRESHOLDS = {
    "R2_ds_on_m_nonzero_min": 0.80,
    "r_ds_on_m_nonzero_min": 0.88,
    "RMSE_ds_on_m_zero_max": 0.002,
    "mean_abs_ds_on_m_zero_max": 0.0015,
    "RMSE_ds_counterfactual_M0_vs_zero_max": 0.003,
    "gate_modulation_index_min": 0.80,
    "train_R2_m_nonzero_min": 0.90,
    "overfit_gap_train_minus_heldout_R2_max": 0.15,
}
EG2_THRESHOLDS = {
    "mean_e_rate_hz_min": 1.0,
    "mean_e_rate_hz_max": 45.0,
    "rate_last_over_first_min": 0.5,
    "rate_last_over_first_max": 2.0,
    "q_rate_last_quarter_min_hz": 1.0,
    "s_ampa_end_min": 0.4,
    "s_ampa_end_max": 3.0,
    "s_ampa_min_mean_min": 0.2,
    "s_bins_corr_with_A_min": 0.85,
    "abs_end_s_diff_vs_A_max": 0.25,
    "min_seeds_positive_gain": 3,
    "n_seeds_total": 4,
    "eng_gain_over_A_gain_min_ratio": 0.5,
}


def eg1_model_pass(m: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
    t = EG1_THRESHOLDS
    checks = {
        "R2_m_nonzero_min_ok": bool(m["R2_ds_on_m_nonzero"] >= t["R2_ds_on_m_nonzero_min"]),
        "r_m_nonzero_min_ok": bool(m["r_ds_on_m_nonzero"] >= t["r_ds_on_m_nonzero_min"]),
        "RMSE_m_zero_max_ok": bool(m["RMSE_ds_on_m_zero"] <= t["RMSE_ds_on_m_zero_max"]),
        "mean_abs_m_zero_max_ok": bool(m["mean_abs_ds_on_m_zero"] <= t["mean_abs_ds_on_m_zero_max"]),
        "RMSE_cf_M0_max_ok": bool(m["RMSE_ds_counterfactual_M0_vs_zero"] <= t["RMSE_ds_counterfactual_M0_vs_zero_max"]),
        "gate_mod_index_min_ok": bool(m["gate_modulation_index"] >= t["gate_modulation_index_min"]),
        "train_R2_min_ok": bool(m.get("train_R2_m_nonzero", 0.0) >= t["train_R2_m_nonzero_min"]),
        "overfit_gap_max_ok": bool(m.get("overfit_gap_train_minus_heldout_R2", 999.0) <= t["overfit_gap_train_minus_heldout_R2_max"]),
        "head_eval_matches_runtime_ds": bool(m["max_head_eval_vs_committed_ds_err"] < 1e-5),
    }
    return all(checks.values()), checks


def _long_per_seed_stable(r: dict[str, Any]) -> bool:
    t = EG2_THRESHOLDS
    return bool(
        r["life_nonfinite_ok"] and r["f_theta_unchanged"]
        and t["mean_e_rate_hz_min"] <= r["mean_e_rate_hz"] <= t["mean_e_rate_hz_max"]
        and t["rate_last_over_first_min"] <= r["e_rate_last_over_first"] <= t["rate_last_over_first_max"]
        and r["q_rate_last_quarter_hz"] >= t["q_rate_last_quarter_min_hz"]
        and t["s_ampa_end_min"] <= r["s_ampa_end_mean"] <= t["s_ampa_end_max"]
        and r["s_ampa_min_mean"] >= t["s_ampa_min_mean_min"]
    )


def eg2_model_pass(agg: dict[str, Any], per_seed_ok_count: int) -> tuple[bool, dict[str, bool]]:
    t = EG2_THRESHOLDS
    a_gain = float(agg["A_mean_gain_over_nl_hz"])
    e_gain = float(agg["mean_gain_over_nl_hz"])
    gain_ratio_ok = bool(e_gain >= t["eng_gain_over_A_gain_min_ratio"] * a_gain) if a_gain > 0 else bool(e_gain > 0.0)
    checks = {
        "all_4_rate_and_weight_stable": bool(per_seed_ok_count == int(t["n_seeds_total"])),
        "s_bins_corr_mean_ge_0p85": bool(agg["s_bins_corr_with_A_mean"] >= t["s_bins_corr_with_A_min"]),
        "end_s_diff_le_0p25": bool(agg["abs_end_s_diff_vs_A"] <= t["abs_end_s_diff_vs_A_max"]),
        "positive_gain_seeds_ge_3": bool(agg["n_positive_gain_seeds"] >= t["min_seeds_positive_gain"]),
        "mean_gain_gt_0": bool(e_gain > 0.0),
        "gain_ratio_vs_A_ge_0p5": gain_ratio_ok,
    }
    return all(checks.values()), checks


def part_sup(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    seeds = eng.eng_seeds()
    train_seeds = list(seeds["dev_sup"])
    ho_seeds = list(seeds["dev_ho"])
    hp_base = {
        "train_seeds": train_seeds,
        "val_seeds": [3130, 3131, 3132, 3133],
        "B": 4, "K_trials_in_win": 2,
        "min_updates": 100, "max_updates": int(args.max_updates), "eval_every": 20,
        "lr": float(args.lr), "max_grad_norm": float(args.max_grad_norm), "surrogate_temp": float(args.surrogate_temp),
        "w_ds": 1.0, "w_s": 0.25, "plateau_rel_tol": 0.02, "patience_evals": 10,
        "teacher_mech_lr": float(args.teacher_mech_lr), "edge_init_out_std": 0.02,
        "s_init_lo": 0.7, "s_init_hi": 1.3, "num_threads_per_worker": 1,
    }

    starmap_args = []
    for rs in SUP_TRAIN_RUN_SEEDS:
        hp = dict(hp_base, train_run_seed=int(rs))
        starmap_args.append((hp, f"{args.label_prefix}_r{rs}"))

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(SUP_N_MODELS, int(args.workers)))) as pool:
        train_outs = pool.starmap(eng.train_eng_supervised_gate, starmap_args)

    models = []
    for (hp_call, label), out in zip(starmap_args, train_outs):
        best_sd = out["best_sd"]
        s_ho = np.asarray([0.8, 1.0, 1.2, 1.45], dtype=np.float64)
        data_ho = eng.collect_closed_loop_touch_ds(
            best_sd, out["cfg_e_dict"], out["cfg_a_dict"], "P0", ho_seeds,
            episode_stream_seeds=[int(s) * 3571 + 999 for s in ho_seeds], s_init_values=s_ho, n_windows=12,
            surrogate_e=False,
        )
        gm = eng.gate_metrics_from_arrays(data_ho)
        s_tr = np.asarray([0.8, 0.95, 1.1, 1.25], dtype=np.float64)
        data_tr = eng.collect_closed_loop_touch_ds(
            best_sd, out["cfg_e_dict"], out["cfg_a_dict"], "P0", train_seeds,
            episode_stream_seeds=[int(s) * 1117 + 333 for s in train_seeds], s_init_values=s_tr, n_windows=12,
            surrogate_e=False,
        )
        gm_tr = eng.gate_metrics_from_arrays(data_tr)
        gm["train_R2_m_nonzero"] = gm_tr["R2_ds_on_m_nonzero"]
        gm["overfit_gap_train_minus_heldout_R2"] = gm_tr["R2_ds_on_m_nonzero"] - gm["R2_ds_on_m_nonzero"]
        passed, checks = eg1_model_pass(gm)
        summary_train = {k: v for k, v in out.items() if k not in ("best_sd", "cfg_e_dict", "cfg_a_dict")}

        models.append({
            "label": label, "train_run_seed": int(hp_call["train_run_seed"]),
            "ckpt_path": summary_train["ckpt_path"],
            "cfg_e_dict": out["cfg_e_dict"], "cfg_a_dict": out["cfg_a_dict"],
            "training_summary": summary_train,
            "heldout_gate_metrics": gm, "eg1_checks": checks, "eg1_pass": bool(passed),
        })
        eng.log_eng_iteration({
            "kind": "EG1_supervised_gate_model_train_and_eval", "label": label,
            "ckpt_path": summary_train["ckpt_path"], "hp": dict(hp_call),
            "n_updates_executed": summary_train["n_updates_executed"], "converged_stop": summary_train["converged_stop"],
            "best_val_loss": summary_train["best_val_loss"], "baseline_untrained_val_loss": summary_train["baseline_untrained_val_loss"],
            "heldout_gate_metrics": gm, "eg1_pass": bool(passed),
        })
        print(
            f"[EG1 {label}] updates={summary_train['n_updates_executed']} best_val={summary_train['best_val_loss']:.4f} (base {summary_train['baseline_untrained_val_loss']:.4f}) | "
            f"R2_nz={gm['R2_ds_on_m_nonzero']:.4f} r_nz={gm['r_ds_on_m_nonzero']:.4f} RMSE_m0={gm['RMSE_ds_on_m_zero']:.5f} "
            f"cfM0_RMSE={gm['RMSE_ds_counterfactual_M0_vs_zero']:.5f} gate_idx={gm['gate_modulation_index']:.4f} "
            f"train_R2={gm['train_R2_m_nonzero']:.4f} -> eg1_pass={passed} failed_checks={[k for k, v in checks.items() if not v]}",
            flush=True,
        )

    n_pass = sum(1 for m in models if m["eg1_pass"])
    sup_group_pass = bool(n_pass / float(len(models)) >= SUP_PASS_FRACTION_NEEDED - 1e-12)
    eligible = [m for m in models if m["eg1_pass"]]
    selected = min(eligible if eligible else models, key=lambda m: m["training_summary"]["best_val_loss"])

    out_doc = {
        "record_type": "engineering_validation_EG1_supervised_gate_and_EG2_closed_loop",
        "is_scientific_result": False,
        "engineering_mode": True,
        "consumes_experimental_search_budget": False,
        "code_version_at_sup": code_version(),
        "sup_n_models": len(models),
        "sup_pass_rule": ">=2/3 models pass all EG-1 checks (and separately >=2/3 for EG-2); selected model = lowest best_val_loss among EG-1 passing (or all if none)",
        "sup_pass_fraction_needed": SUP_PASS_FRACTION_NEEDED,
        "sup_n_models_eg1_pass": n_pass, "EG1_group_pass": sup_group_pass,
        "selected_sup_label": selected["label"], "selected_sup_ckpt_path": selected["ckpt_path"],
        "hp_common": hp_base, "eg1_thresholds": EG1_THRESHOLDS, "eg2_thresholds": EG2_THRESHOLDS,
        "models": models,
        "eg2_models": {},
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec_sup": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    (ROOT / GATE_JSON_REL).write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[EG1] group pass={sup_group_pass} ({n_pass}/{len(models)}), selected={selected['label']}; wrote {GATE_JSON_REL}; COMMIT AND PUSH before --part closed_loop", flush=True)


def part_closed_loop(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    doc = json.loads((ROOT / GATE_JSON_REL).read_text(encoding="utf-8"))
    ho_seeds = list(eng.eng_seeds()["dev_ho"])

    jobs = []
    for m in doc["models"]:
        label = m["label"]
        ck = load_checkpoint_file(m["ckpt_path"], map_location="cpu")
        for s in ho_seeds:
            for kind in ("ENG-SUP", "A", "no_learning"):
                payload = {"kind": kind, "seed": int(s), "cfg_e_dict": m["cfg_e_dict"], "cfg_a_dict": m["cfg_a_dict"], "n_ticks": int(args.n_ticks), "num_threads": 1}
                if kind != "A":
                    payload["rule_sd"] = ck["best_sd"]
                    payload["training_signal"] = ck["training_signal"] if kind == "ENG-SUP" else "plasticity_disabled_life"
                jobs.append({"tag": (label, kind, int(s)), "payload": payload})

    ctx = make_spawn_context()
    with ctx.Pool(max(1, int(args.workers))) as pool:
        tagged = pool.map(eng.long_closed_loop_tagged, jobs, chunksize=1)

    by_key = {(item["tag"][0], item["tag"][1], item["tag"][2]): item["rec"] for item in tagged}

    eg2_models = {}
    n_eg2_pass = 0
    for m in doc["models"]:
        label = m["label"]
        recs_e = [by_key[(label, "ENG-SUP", int(s))] for s in ho_seeds]
        recs_a = [by_key[(label, "A", int(s))] for s in ho_seeds]
        recs_nl = [by_key[(label, "no_learning", int(s))] for s in ho_seeds]

        stable_count = sum(1 for r in recs_e if _long_per_seed_stable(r))
        corrs = []
        gains, a_gains = [], []
        for e, a, nl in zip(recs_e, recs_a, recs_nl):
            if float(np.std(e["s_ampa_bins"])) > 1e-12 and float(np.std(a["s_ampa_bins"])) > 1e-12:
                c = float(np.corrcoef(e["s_ampa_bins"], a["s_ampa_bins"])[0, 1])
            else:
                c = 1.0 if e["s_ampa_bins"] == a["s_ampa_bins"] else 0.0
            corrs.append(c)
            gains.append(float(e["probe_777_q_ro_diff_hz"]) - float(nl["probe_777_q_ro_diff_hz"]))
            a_gains.append(float(a["probe_777_q_ro_diff_hz"]) - float(nl["probe_777_q_ro_diff_hz"]))

        mean_e_s_end = float(np.mean([r["s_ampa_end_mean"] for r in recs_e]))
        mean_a_s_end = float(np.mean([r["s_ampa_end_mean"] for r in recs_a]))
        agg = {
            "n_seeds": len(ho_seeds), "n_stable_seeds": stable_count,
            "s_bins_corr_with_A_mean": float(np.mean(corrs)), "s_bins_corr_per_seed": corrs,
            "mean_e_s_end": mean_e_s_end, "mean_a_s_end": mean_a_s_end,
            "abs_end_s_diff_vs_A": abs(mean_e_s_end - mean_a_s_end),
            "mean_gain_over_nl_hz": float(np.mean(gains)), "gain_per_seed_hz": gains,
            "n_positive_gain_seeds": sum(1 for g in gains if g > 0.0),
            "A_mean_gain_over_nl_hz": float(np.mean(a_gains)), "A_gain_per_seed_hz": a_gains,
            "mean_e_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_e])),
            "mean_a_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_a])),
            "mean_nl_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_nl])),
            "per_seed_records_e": recs_e,
            "per_seed_records_a_summary": [{k: r[k] for k in ("seed", "s_ampa_end_mean", "mean_e_rate_hz", "probe_777_q_ro_diff_hz", "f_theta_unchanged", "life_nonfinite_ok")} for r in recs_a],
        }
        passed, checks = eg2_model_pass(agg, stable_count)
        agg["eg2_checks"] = checks
        agg["eg2_pass"] = bool(passed)
        eg2_models[label] = agg
        if passed:
            n_eg2_pass += 1
        print(
            f"[EG2 {label}] stable {stable_count}/4 corr={agg['s_bins_corr_with_A_mean']:.3f} |s_end E-A|={agg['abs_end_s_diff_vs_A']:.3f} "
            f"(E {mean_e_s_end:.3f}, A {mean_a_s_end:.3f}) gain E={agg['mean_gain_over_nl_hz']:+.2f}Hz vs A={agg['A_mean_gain_over_nl_hz']:+.2f}Hz "
            f"(pos seeds {agg['n_positive_gain_seeds']}/4) -> eg2_pass={passed} failed={[k for k, v in checks.items() if not v]}",
            flush=True,
        )

    eg2_group_pass = bool(n_eg2_pass / float(len(doc["models"])) >= SUP_PASS_FRACTION_NEEDED - 1e-12)
    doc["eg2_models"] = eg2_models
    doc["eg2_n_models_pass"] = n_eg2_pass
    doc["EG2_group_pass"] = eg2_group_pass
    doc["code_version_at_closed_loop"] = code_version()
    doc["wall_sec_closed_loop"] = time.perf_counter() - t0

    eng.log_eng_iteration({
        "kind": "EG2_long_closed_loop_eval", "n_ticks": int(args.n_ticks),
        "eg2_n_models_pass": n_eg2_pass, "EG2_group_pass": eg2_group_pass,
        "per_model_summary": {k: {kk: vv for kk, vv in v.items() if kk != "per_seed_records_e"} for k, v in eg2_models.items()},
    })
    assert _contains_forbidden(doc) is None
    (ROOT / GATE_JSON_REL).write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[EG2] group pass={eg2_group_pass} ({n_eg2_pass}/{len(doc['models'])}); updated {GATE_JSON_REL}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=("sup", "closed_loop"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--max-grad-norm", type=float, default=10.0)
    ap.add_argument("--surrogate-temp", type=float, default=2.0)
    ap.add_argument("--teacher-mech-lr", type=float, default=0.004)
    ap.add_argument("--max-updates", type=int, default=2000)
    ap.add_argument("--n-ticks", type=int, default=20000)
    ap.add_argument("--label-prefix", type=str, default="eng_sup_v1")
    args = ap.parse_args()
    if args.part == "sup":
        part_sup(args)
    elif args.part == "closed_loop":
        part_closed_loop(args)


if __name__ == "__main__":
    main()
