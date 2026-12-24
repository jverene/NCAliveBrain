#!/usr/bin/env python3
"""Run pre-registered D37 E-strict wave-1 segment-rate screening (or wave-2 if requested).

Reads wave configs from committed docs/data/mc_e_diagnostic_budget.json allocation_plan
(matching D37 table in docs/DESIGN_DECISIONS.md), registers all E-strict runs atomically
in the budget ledger BEFORE training, trains them in a single Pool stage on disjoint seeds,
then evaluates life controls and writes a self-contained summary JSON to docs/data/.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_mc_emergence as em
from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.diagnostic_budget import (
    complete_e_strict_run,
    diagnostic_search_count,
    load_budget,
    register_e_strict_runs_batch,
    retry_e_strict_entries,
)
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import validate_manifest


def build_wave_jobs(wave_items: list[dict[str, Any]], ladder: dict[str, Any], root_work_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    jobs: list[dict[str, Any]] = []
    specs: list[dict[str, Any]] = []
    for item in wave_items:
        label = str(item["label"])
        seed = int(item["seed"])
        meta_over = {k: v for k, v in dict(item["meta_over"]).items() if v is not None}
        meta_over.setdefault("n_meta_updates", int(item.get("n_meta_updates", 120)))
        meta_over.setdefault("B", int(item.get("B", 8)))
        meta_over.setdefault("num_threads_per_worker", int(item.get("num_threads_per_worker", 1)))
        diet_over = {"mod_env_scale": float(item["diet_mod_env_scale"])}
        cfg_dict, meta = em.d1_overrides(
            "E-strict",
            seed=seed,
            task_extra=dict(ladder["chosen_A_task_extra"]),
            meta_extra=meta_over,
            diet_extra=diet_over,
        )
        cfg_dict["params"]["rule_init_seed"] = seed * 1000003 + 55001
        work_dir = root_work_dir / label
        work_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "docs" / "data" / "mc_d1_ladder.json", work_dir / "d1_ladder.json")
        ckpt_path = work_dir / "rules" / f"E-strict_seed{seed}.pt"
        jobs.append(
            {
                "arm": "E-strict",
                "seed": seed,
                "cfg_dict": cfg_dict,
                "meta_params": meta,
                "label": f"{label}:s{seed}",
                "ckpt_path": str(ckpt_path),
                "ladder_pass_verified": True,
                "allow_unladdered": False,
                "_work_dir": str(work_dir),
            }
        )
        specs.append(
            {
                "label": label,
                "cfg_dict": cfg_dict,
                "meta": meta,
                "purpose": "diagnostic_search",
                "ladder_verified_for_task": False,
                "purpose_note": "D37 pre-registered non-task-knob segment-rate screen on exact laddered D1 plant/task",
            }
        )
    return jobs, specs


def screen_metrics(rec: dict[str, Any]) -> dict[str, Any]:
    la = rec["life_arms"]
    c7 = float(la["contingent"]["probe_777_o_anticip"]["diff_hz"])
    nl7 = float(la["no_learning"]["probe_777_o_anticip"]["diff_hz"])
    ci = float(la["contingent"]["probe_ind_o_anticip"]["diff_hz"])
    nli = float(la["no_learning"]["probe_ind_o_anticip"]["diff_hz"])
    sh7 = float(la["shuffled_M_env"]["probe_777_o_anticip"]["diff_hz"])
    zm7 = float(la["zero_modulator"]["probe_777_o_anticip"]["diff_hz"])
    shi = float(la["shuffled_M_env"]["probe_ind_o_anticip"]["diff_hz"])
    zmi = float(la["zero_modulator"]["probe_ind_o_anticip"]["diff_hz"])
    e_rate = float(la["contingent"]["probe_777_mean_e_rate_hz"])
    s_mean = float(la["contingent"]["s_ampa_end_mean"])

    g_nl_777 = c7 - nl7
    g_nl_ind = ci - nli
    cs_777 = c7 - sh7
    cz_777 = c7 - zm7
    screen_positive = bool(
        g_nl_777 > 1.0 and g_nl_ind > 1.0 and cs_777 > 0.5 and cz_777 > 0.5
        and e_rate < 45.0 and s_mean < 3.0
    )
    score = 0.5 * (0.5 * (cs_777 + cz_777) + 0.5 * ((ci - shi) + (ci - zmi)))
    return {
        "screen_positive": screen_positive,
        "screen_score_hz": float(score),
        "gain_vs_no_learning_777_hz": g_nl_777,
        "gain_vs_no_learning_ind_hz": g_nl_ind,
        "contingent_minus_shuffled_777_hz": cs_777,
        "contingent_minus_zero_modulator_777_hz": cz_777,
        "contingent_o_anticip_diff_777_hz": c7,
        "contingent_probe_mean_e_rate_hz": e_rate,
        "contingent_s_ampa_end_mean": s_mean,
        "f_theta_unchanged_all_life_arms": bool(rec["f_theta_unchanged_all_life_arms"]),
        "life_init_bitwise_equal_all_arms": bool(rec["life_init_bitwise_equal_all_arms"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=("wave1", "wave2"), default="wave1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--budget-file", type=str, default="docs/data/mc_e_diagnostic_budget.json")
    ap.add_argument("--work-root", type=str, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--retry-entry-ids", type=str, default=None)
    ap.add_argument("--retry-reason", type=str, default="infrastructure_restart_identical_snapshot_taskpolicy_wrapper")
    args = ap.parse_args()

    budget_path = ROOT / args.budget_file
    bdoc = load_budget(budget_path)
    plan = bdoc["allocation_plan"]
    if args.wave == "wave1":
        items = plan["wave1_screen"]
    else:
        items = bdoc.get("wave2_amended_effective") or plan["wave2_optional_if_zero_wave1_screen_positive"]
    work_root = ROOT / (args.work_root or f"results/mc_experiments/d1_{args.wave}")
    ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text())
    if not ladder.get("ladder_pass"):
        raise SystemExit("D1 ladder JSON does not pass")

    jobs, specs = build_wave_jobs(items, ladder, work_root)
    for j in jobs:
        em.validate_strict_e_cfg_dict(j["cfg_dict"])

    if args.dry_run:
        with tempfile.TemporaryDirectory() as td:
            tmp_b = Path(td) / "budget.json"
            shutil.copyfile(budget_path, tmp_b)
            ids = register_e_strict_runs_batch(tmp_b, specs)
        print(f"[dry-run] {args.wave}: {len(jobs)} jobs valid, simulated entry_ids={ids}, current search count={diagnostic_search_count(bdoc)}/{bdoc['cap']}")
        return

    if args.retry_entry_ids:
        retry_ids = [int(x) for x in args.retry_entry_ids.split(",") if x.strip()]
        entry_ids = retry_e_strict_entries(budget_path, retry_ids, specs, reason=args.retry_reason)
        print(f"[{args.wave}] retrying identical-snapshot budget entry_ids={entry_ids} (budget slots unchanged); search count={diagnostic_search_count(load_budget(budget_path))}/{bdoc['cap']}", flush=True)
    else:
        entry_ids = register_e_strict_runs_batch(budget_path, specs)
        print(f"[{args.wave}] registered budget entry_ids={entry_ids}; search budget now {diagnostic_search_count(load_budget(budget_path))}/{bdoc['cap']}", flush=True)

    ctx = make_spawn_context()
    t_start = time.perf_counter()
    train_summaries: list[Any] = []
    try:
        with ctx.Pool(max(1, int(args.workers))) as pool:
            for i, r in enumerate(pool.imap(em.meta_train_worker, jobs, chunksize=1)):
                train_summaries.append(r)
                print(f"[{args.wave} train] done {i + 1}/{len(jobs)} wall={time.perf_counter() - t_start:.1f}s label={r.get('label', '')} final_loss_task={r.get('final_loss_task')} rate={r.get('final_mean_rate_hz')}", flush=True)
    except BaseException as exc:
        for eid in entry_ids:
            complete_e_strict_run(budget_path, eid, "failed_or_aborted", {"error": str(exc)[:500], "still_counted_against_budget": True})
        raise

    for eid, j, ts in zip(entry_ids, jobs, train_summaries):
        complete_e_strict_run(
            budget_path, eid, "completed_training",
            {
                "ckpt_path": ts["ckpt_path"], "wall_sec": ts["wall_sec"], "cpu_sec": ts["cpu_sec"],
                "final_loss_task_hz2": ts["final_loss_task"], "final_mean_rate_hz": ts["final_mean_rate_hz"],
                "nonfinite_losses": ts["nonfinite_losses"], "rule_frozen": ts["rule_frozen"],
            },
        )

    life_jobs = [
        {
            "ckpt_path": j["ckpt_path"],
            "arm_label_override": "E-strict",
            "life_params": {
                "n_life_trials": em.D1_LIFE_DEFAULTS["n_life_trials"],
                "n_probe_fit_trials": em.D1_LIFE_DEFAULTS["n_probe_fit_trials"],
                "n_probe_test_trials": em.D1_LIFE_DEFAULTS["n_probe_test_trials"],
                "include_delay_shift_life": False,
            },
            "num_threads": 1,
        }
        for j in jobs
    ]
    t_life0 = time.perf_counter()
    ctx_eval = make_spawn_context()
    with ctx_eval.Pool(max(1, int(args.workers))) as pool:
        life_recs = list(pool.imap(em.eval_trained_seed_worker, life_jobs, chunksize=1))
        a_life_jobs = [
            {
                "seed": int(j["seed"]), "cfg_dict": j["cfg_dict"],
                "life_stream_seed_base": 60000,
                "life_params": life_jobs[0]["life_params"], "num_threads": 1,
            }
            for j in jobs
        ]
        a_recs = list(pool.imap(em.eval_arm_A_reference_worker, a_life_jobs, chunksize=1))

    for r in life_recs + a_recs:
        validate_manifest(r["manifest"])

    per_config = []
    for item, j, rec, eid in zip(items, jobs, life_recs, entry_ids):
        m = screen_metrics(rec)
        arm_sum = em.summarize_arm_life_runs([rec])
        ck = load_checkpoint_file(j["ckpt_path"], map_location="cpu")
        entry = {
            "label": item["label"],
            "meta_seed": int(j["seed"]),
            "budget_entry_id": int(eid),
            "ckpt_path": j["ckpt_path"],
            "meta_params": ck["meta_params"],
            "bptt_horizon_ms": float(ck["bptt_horizon_ms"]),
            "training_signal": ck["training_signal"],
            "mechanism_origin": "meta_learned_functional_objective",
            "input_diet": {
                "mode": j["cfg_dict"]["input_diet"]["mode"],
                "allowed_groups": list(j["cfg_dict"]["input_diet"]["allowed_groups"]),
                "K_latent": int(j["cfg_dict"]["input_diet"]["K_latent"]),
                "mod_env_scale": float(j["cfg_dict"]["input_diet"]["mod_env_scale"]),
            },
            "curriculum_first_final_loss_hz2": [r.get("loss_task") for r in ck["curve"][:3]] + [r.get("loss_task") for r in ck["curve"][-3:]],
            "train_wall_sec": ck["wall_sec"],
            "life_eval": m,
            "manifest": rec["manifest"],
            "per_life_arm_o_anticip_777": {k: v["probe_777_o_anticip"]["diff_hz"] for k, v in rec["life_arms"].items()},
            "per_life_arm_e_rate_777": {k: v["probe_777_mean_e_rate_hz"] for k, v in rec["life_arms"].items()},
            "low_convergence_label": arm_sum["low_convergence_label"],
        }
        per_config.append(entry)
        complete_e_strict_run(
            budget_path, eid, "completed",
            {
                "ckpt_path": j["ckpt_path"],
                "wall_sec": ck["wall_sec"],
                "final_loss_task_hz2": ck["final_parts"].get("loss_task"),
                "life_screen": m,
                "screen_summary_json": f"docs/data/mc_d1_{args.wave}_screen.json",
            },
        )
        print(f"[{args.wave} screen] {entry['label']}: positive={m['screen_positive']} score={m['screen_score_hz']:+.3f}Hz g_nl777={m['gain_vs_no_learning_777_hz']:+.3f} E_rate={m['contingent_probe_mean_e_rate_hz']:.2f}Hz", flush=True)

    winners = sorted(
        [c for c in per_config if c["life_eval"]["screen_positive"]],
        key=lambda c: (c["life_eval"]["screen_score_hz"], c["life_eval"]["gain_vs_no_learning_777_hz"], -int(c["input_diet"]["K_latent"])),
        reverse=True,
    )
    all_ranked = sorted(
        per_config,
        key=lambda c: (c["life_eval"]["screen_positive"], c["life_eval"]["screen_score_hz"]),
        reverse=True,
    )
    a_sum = em.summarize_arm_life_runs(a_recs)
    out = {
        "record_type": f"preregistered_D37_{args.wave}_screen",
        "wave": args.wave,
        "n_runs_registered_this_script": len(jobs),
        "budget_search_count_after": diagnostic_search_count(load_budget(budget_path)),
        "budget_cap": bdoc["cap"],
        "ladder_pass": True,
        "strict_diet_groups": list(jobs[0]["cfg_dict"]["input_diet"]["allowed_groups"]),
        "all_f_theta_bitwise_unchanged_during_life": all(c["life_eval"]["f_theta_unchanged_all_life_arms"] for c in per_config),
        "per_config": per_config,
        "n_screen_positive": len(winners),
        "best_screen_positive_label": winners[0]["label"] if winners else None,
        "best_overall_label_by_screen_rule": all_ranked[0]["label"] if all_ranked else None,
        "A_reference_on_screen_seeds": a_sum,
        "manifests": [r["manifest"] for r in life_recs + a_recs],
        "code_version": code_version(),
        "wall_time_total_sec": time.perf_counter() - t_start,
        "wall_time_life_eval_sec": time.perf_counter() - t_life0,
        "claim_ceiling_note": "Single-seed screening runs are diagnostic only, never existence proof. Claim ceiling: algorithmic_level_only.",
    }
    out_data = ROOT / "docs" / "data" / f"mc_d1_{args.wave}_screen.json"
    out_data.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    work_root.mkdir(parents=True, exist_ok=True)
    (work_root / f"{args.wave}_life_records.json").write_text(json.dumps(life_recs + a_recs, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[{args.wave}] wrote {out_data}; n_screen_positive={len(winners)}, best={out['best_screen_positive_label'] or out['best_overall_label_by_screen_rule']}", flush=True)


if __name__ == "__main__":
    main()
