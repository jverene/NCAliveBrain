#!/usr/bin/env python3
"""Pre-registered functional-only runner for OF track (engineering dev mode; scientific ledgers never touched).

Two-phase pattern so every run's hyperparameters are locked, committed, and pushed BEFORE training starts:
  prepare-pilot    -> atomically pre-reserves pilot runs in docs/data/mc_of_eng_ledger.json (hard cap 20 total,
                      including crashed/failed pilots) and appends §8 progress entry to docs/OUTCOME_FEEDBACK_TRACK.md.
                      No simulator runs. Commit & push BEFORE calling run-pilot.
  run-pilot        -> reads ONLY the ledger-reserved hp dicts for --label (cannot diverge from pre-registered hp),
                      runs objective precondition + meta training on Pool + 40-trial and 80-trial life with 4 controls
                      and paired A reference. Marks reserved ledger entries completed AFTER JSON is safely written.
                      Refuses to overwrite existing JSON output.
  prepare-official -> verifies objective-alignment precondition passes, atomically reserves the exact 8 official
                      dev acceptance seeds 3300-3307 (all-or-nothing, at most once ever in ledger), appends §8 entry.
                      Commit & push BEFORE calling run-official.
  run-official     -> trains the 8 pre-registered dev seeds from random init with functional objective ONLY until
                      convergence, runs 40/80-trial life + paired A + 20,000 ms CL_LONG (and A self-stability),
                      computes unchanged compute_eg3_gate / compute_eg4_gate and of_gates.compute_cl_long_pass.
                      Marks official ledger entries completed (permanently blocks re-running 3300-3307).

Pools run sequentially (one Pool at a time), spawned via make_spawn_context(), with module-level worker functions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit import eng, of_cl, of_func, of_gates, of_life, of_ledger
from ncalive_brain.microcircuit.of_task import (
    OF_DEV_ACCEPT_META_SEEDS,
    OF_PILOT_META_SEEDS,
    OF_RUNG,
    build_of_cfg_dict,
    of_config_sha256,
)
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label, validate_manifest

LIFE_PARAMS_40 = {"n_life_trials": 40, "n_probe_fit_trials": 24, "n_probe_test_trials": 40}
LIFE_PARAMS_80 = {"n_life_trials": 80, "n_probe_fit_trials": 24, "n_probe_test_trials": 40}
SPEC_MD_REL = "docs/OUTCOME_FEEDBACK_TRACK.md"


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()


def _append_spec_log(text: str) -> None:
    with open(ROOT / SPEC_MD_REL, "a", encoding="utf-8") as f:
        f.write("\n" + text.rstrip() + "\n")


def _build_pilot_hp(args: argparse.Namespace) -> dict[str, Any]:
    hp = of_func.official_of_meta_hp(num_threads=1)
    hp["lr"] = float(args.lr)
    hp["max_grad_norm"] = float(args.max_grad_norm)
    hp["mod_env_scale"] = float(args.mod_env_scale)
    hp["surrogate_temp"] = float(args.surrogate_temp)
    hp["tau_min_ms"] = float(args.tau_min_ms)
    hp["tau_max_ms"] = float(args.tau_max_ms)
    hp["latent_tau_prior"] = str(args.latent_tau_prior)
    hp["max_updates"] = int(args.max_updates)
    hp["min_updates"] = min(300, int(args.max_updates))
    hp["K_bptt"] = int(args.k_bptt)
    hp["n_sub"] = int(args.n_sub)
    hp["val_trials"] = int(args.val_trials)
    hp["val_first_scored_trial"] = int(args.val_first_scored_trial)
    hp["continuous_life_carry"] = bool(args.continuous_life)
    hp["ckpt_subdir"] = (f"of_cont_pilot_{args.label}" if args.continuous_life else f"of_pilot_{args.label}")
    return hp


def mode_prepare_pilot(args: argparse.Namespace) -> None:
    eng.assert_scientific_budgets_untouched()
    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip()]
    if not seeds or any(s not in OF_PILOT_META_SEEDS for s in seeds):
        raise ValueError(f"pilot seeds must be subset of {OF_PILOT_META_SEEDS}, got {seeds}")
    doc = of_ledger.load_ledger()
    if any(r.get("label") == args.label and r.get("kind") == "pilot_meta" for r in doc["runs"]):
        raise RuntimeError(f"pilot label {args.label} already reserved — use a new versioned label")

    hp = _build_pilot_hp(args)
    jobs = []
    for s in seeds:
        cfg_d = of_func.build_of_e_cfg_for_meta(s, hp)
        jobs.append({"seed": s, "hp": dict(hp), "cfg_sha256": of_config_sha256(cfg_d)})
    idxs = of_ledger.reserve_pilot_runs(jobs, args.label)
    after_doc = of_ledger.load_ledger()
    n_used = of_ledger.pilot_entry_count(after_doc)
    git_sha = _git_head()

    log_entry = (
        f"- **Pilot `ofp` reservation `{args.label}` (pre-run, committed before training)** — ledger indices `{idxs}`, "
        f"pilot ledger usage `{n_used}/{of_ledger.OF_PILOT_RUN_CAP}` hard cap, seeds `{seeds}`, code HEAD `{git_sha}`, "
        f"zero scientific budget (`is_scientific_result=False`). Locked `hp` JSON: `{json.dumps(hp, sort_keys=True)}`. "
        f"Purpose / pre-declared hypothesis: `{args.purpose}`"
    )
    _append_spec_log(log_entry)
    print(f"[prepare-pilot {args.label}] reserved {len(idxs)} pilot runs (ledger indices {idxs}), cap usage {n_used}/20", flush=True)


def _run_life_for_trained(train_outs: list[dict[str, Any]], cl_workers: int) -> dict[str, Any]:
    jobs: list[dict[str, Any]] = []
    for t in train_outs:
        s = int(t["seed"])
        jobs.append({
            "kind": "OF", "tag": ("OF", s, 40),
            "payload": {"ckpt_path": t["ckpt_path"], "life_params": dict(LIFE_PARAMS_40), "num_threads": 1},
        })
        jobs.append({
            "kind": "OF-ext80", "tag": ("OF", s, 80),
            "payload": {"ckpt_path": t["ckpt_path"], "life_params": dict(LIFE_PARAMS_80), "num_threads": 1},
        })
        jobs.append({
            "kind": "A", "tag": ("A", s, 40),
            "payload": {"cfg_dict": build_of_cfg_dict(s, "A"), "seed": s, "life_params": dict(LIFE_PARAMS_40), "num_threads": 1},
        })
        jobs.append({
            "kind": "A", "tag": ("A", s, 80),
            "payload": {"cfg_dict": build_of_cfg_dict(s, "A"), "seed": s, "life_params": dict(LIFE_PARAMS_80), "num_threads": 1},
        })
    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(cl_workers), len(jobs)))) as pool:
        tagged = pool.map(of_life.eval_of_life_dispatch, jobs, chunksize=1)
    mans = [it["manifest"] for it in tagged]
    for m in mans:
        validate_manifest(m)
        assert _contains_forbidden(m) is None
    by_key = {(it["tag"][0], int(it["tag"][1]), int(it["tag"][2])): it["rec"] for it in tagged}
    seeds = sorted(int(t["seed"]) for t in train_outs)
    return {
        "e40": [by_key[("OF", s, 40)] for s in seeds],
        "e80": [by_key[("OF", s, 80)] for s in seeds],
        "a40": [by_key[("A", s, 40)] for s in seeds],
        "a80": [by_key[("A", s, 80)] for s in seeds],
        "manifests": mans,
    }


def _gate_summaries(e40: list[dict[str, Any]], a40: list[dict[str, Any]], e80: list[dict[str, Any]], a80: list[dict[str, Any]], n_meta_conv_stop: int, precond_pass: bool, expected_n: int) -> dict[str, Any]:
    fs = of_life.summarize_of_life_records(e40, OF_RUNG)
    as_ = of_life.summarize_of_life_records(a40, OF_RUNG)
    es80 = of_life.summarize_of_life_records(e80, OF_RUNG)
    as80 = of_life.summarize_of_life_records(a80, OF_RUNG)
    eg3_ok, eg3_checks = of_gates.compute_eg3_gate(fs, e40, int(n_meta_conv_stop), bool(precond_pass), expected_n_seeds=int(expected_n))
    eg4_ok, eg4_checks, eg4_metrics = of_gates.compute_eg4_gate(fs, e40)
    return {
        "func_summary": fs, "A_reference_summary": as_,
        "func_ext80_summary": es80, "A_ext80_summary": as80,
        "EG3_pass": bool(eg3_ok), "eg3_checks": eg3_checks,
        "EG4_pass": bool(eg4_ok), "eg4_checks": eg4_checks, "eg4_metrics": eg4_metrics,
        "EG3_EG4_both_pass": bool(eg3_ok and eg4_ok),
    }


def mode_run_pilot(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    out_json = ROOT / "docs/data" / f"mc_of_func_pilot_{args.label}.json"
    if out_json.exists():
        raise FileExistsError(f"refusing to overwrite pilot output: {out_json}")

    ledger = of_ledger.load_ledger()
    reserved = [
        (i, r) for i, r in enumerate(ledger["runs"])
        if r.get("kind") == "pilot_meta" and r.get("label") == args.label and r.get("status") == "reserved_before_run"
    ]
    if not reserved:
        raise RuntimeError(f"no reserved_before_run pilot entries for label {args.label}; run prepare-pilot first")
    reserved.sort(key=lambda x: int(x[1]["seed"]))

    hp0 = dict(reserved[0][1]["job_summary"]["hp"])
    for _i, r in reserved:
        if r["job_summary"]["hp"] != hp0:
            raise RuntimeError("reserved pilot entries have mismatched hp dicts")
    hp = dict(hp0)

    precond = of_func.objective_alignment_precondition_of()
    print(f"[OF pilot {args.label} precond] pass={precond['pass']} ratio={precond['ratio_A_over_nl']:.4f} A_cp={precond['A_postlife_c_plus_ro_hz']:.2f}", flush=True)

    jobs = [{"seed": int(r["seed"]), "label": f"{args.label}_s{int(r['seed'])}", "hp": dict(hp)} for _i, r in reserved]
    worker_fn = of_func.train_of_func_cont_worker if hp.get("continuous_life_carry") else of_func.train_of_func_worker
    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(args.workers), len(jobs)))) as pool:
        train_outs = pool.map(worker_fn, jobs, chunksize=1)

    life = _run_life_for_trained(train_outs, int(args.cl_workers))
    n_conv_stop = sum(1 for t in train_outs if t["converged_stop"])
    gs = _gate_summaries(life["e40"], life["a40"], life["e80"], life["a80"], n_conv_stop, bool(precond["pass"]), len(jobs))
    adv_ok, adv_checks = of_gates.compute_of_pilot_advance(gs["func_summary"], train_outs, gs["eg4_checks"], bool(precond["pass"]))

    fs = gs["func_summary"]
    cc = fs["contingent_contrasts"]
    pp = fs["per_life_arm_probes"]
    pl = fs["paired_vs_no_learning"]
    summary_print = {
        "pilot_advance_pass_predeclared_4seed_rule": bool(adv_ok),
        "pilot_advance_checks": adv_checks,
        "n_seeds": len(jobs),
        "n_meta_converged_stop": int(n_conv_stop),
        "n_seeds_5part_converged": int(fs["n_seeds_converged_functional_5part"]),
        "low_convergence_label": fs["low_convergence_label"],
        "above_chance_vs_no_learning_preregistered": bool(fs["above_chance_vs_no_learning_preregistered"]),
        "EG3_pass_with_current_pilot_seed_count": bool(gs["EG3_pass"]),
        "EG4_pass": bool(gs["EG4_pass"]),
        "eg3_failed_checks": [k for k, v in gs["eg3_checks"].items() if not v],
        "eg4_failed_checks": [k for k, v in gs["eg4_checks"].items() if not v],
        "cont_minus_shuf_777_mean_hz": float(cc["777"]["contingent_minus_shuffled_M_env"]["diff_summary"]["mean"]),
        "cont_minus_zm_777_mean_hz": float(cc["777"]["contingent_minus_zero_modulator"]["diff_summary"]["mean"]),
        "cont_minus_shuf_ind_mean_hz": float(cc["ind"]["contingent_minus_shuffled_M_env"]["diff_summary"]["mean"]),
        "cont_minus_zm_ind_mean_hz": float(cc["ind"]["contingent_minus_zero_modulator"]["diff_summary"]["mean"]),
        "cont_nl_777_diff_mean_hz": float(pl["777"]["contingent"]["diff_summary"]["mean"]),
        "cont_nl_777_p": float(pl["777"]["contingent"]["permutation_p_one_sided"]),
        "shuf_gain_ratio_777": gs["eg4_metrics"]["shuf_gain_over_cont_ratio_777"],
        "zm_gain_ratio_777": gs["eg4_metrics"]["zm_gain_over_cont_ratio_777"],
        "s_delta_c_sh_zm": [float(pp[m]["s_ampa_delta_mean"]["mean"]) for m in ("contingent", "shuffled_M_env", "zero_modulator")],
        "q777_diff_per_arm_mean": {m: float(pp[m]["q_ro_diff_777_hz"]["mean"]) for m in ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")},
        "per_seed_convergence": [
            {
                "seed": int(r["seed"]), "5part": bool(r["converged_functional_5part"]),
                "cont_nl_777": round(r["gain_vs_no_learning_777_hz"], 2),
                "cont_nl_ind": round(r["gain_vs_no_learning_ind_hz"], 2),
                "cont_sh_777": round(r["contingent_minus_shuffled_777_hz"], 2),
                "cont_zm_777": round(r["contingent_minus_zero_modulator_777_hz"], 2),
            }
            for r in fs["per_seed_convergence"]
        ],
    }

    out_doc = {
        "record_type": "of_track_functional_DEV_PILOT",
        "is_scientific_result": False, "engineering_mode": True, "is_pilot_not_acceptance": True,
        "consumes_experimental_search_budget": False, "code_version": code_version(), "label": args.label,
        "objective_alignment_precondition": precond, "hp_common": hp,
        "bptt_horizon_ms": float(hp["K_bptt"]) * 90.0, "episode_ms": float(hp["K_bptt"] * hp["n_sub"]) * 90.0,
        "train_summaries": [{k: v for k, v in t.items() if k != "last_curve_rows"} for t in train_outs],
        "n_meta_converged_stop": int(n_conv_stop),
        **gs,
        "pilot_life_summary_numbers": summary_print,
        "pilot_advance_pass": bool(adv_ok), "pilot_advance_checks": adv_checks,
        "life_records_40": life["e40"], "life_records_A_40": life["a40"],
        "life_records_ext80": life["e80"], "life_records_A_ext80": life["a80"],
        "manifests": life["manifests"],
        "scientific_conclusion": "engineering_pilot_not_scientific_result",
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    out_json.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Mark reserved ledger runs completed only after JSON is safely written.
    summaries = [
        {
            "out_json": str(out_json.relative_to(ROOT)),
            "n_updates_executed": int(t["n_updates_executed"]),
            "converged_stop": bool(t["converged_stop"]),
            "final_ema_over_untrained_ratio": float(t["final_ema_over_untrained_ratio"]),
            "ckpt_sha256": t["ckpt_sha256"],
        }
        for t in sorted(train_outs, key=lambda x: int(x["seed"]))
    ]
    of_ledger.complete_reserved_pilot_run([i for i, _r in reserved], summaries)
    eng.assert_scientific_budgets_untouched()

    _append_spec_log(
        f"- **Pilot `{args.label}` measured (engineering only, `is_scientific_result=False`, 0 sci budget)**: "
        f"`pilot_advance_pass(OF-A2 4-seed rule)={bool(adv_ok)}` (failed `{[k for k, v in adv_checks.items() if not v]}`), "
        f"`meta_converged_stop={n_conv_stop}/{len(jobs)}`, `n_5part={fs['n_seeds_converged_functional_5part']}`, "
        f"`above_chance={fs['above_chance_vs_no_learning_preregistered']}`, `EG3(all-pilot-seeds formula)={gs['EG3_pass']}`, "
        f"`EG4={gs['EG4_pass']}`; `cont-shuf` 777 mean `{summary_print['cont_minus_shuf_777_mean_hz']:.2f}` Hz, "
        f"`cont-zm` 777 mean `{summary_print['cont_minus_zm_777_mean_hz']:.2f}` Hz, "
        f"`shuf`/`zm` gain ratios `{summary_print['shuf_gain_ratio_777']}`/`{summary_print['zm_gain_ratio_777']}`; "
        f"JSON `{out_json.relative_to(ROOT)}`. Full numbers preserved verbatim in JSON and ledger."
    )
    print(f"[OF pilot {args.label}] DONE summary={json.dumps(summary_print)} wall={time.perf_counter()-t0:.1f}s", flush=True)


def mode_prepare_official(args: argparse.Namespace) -> None:
    eng.assert_scientific_budgets_untouched()
    out_json = ROOT / "docs/data" / f"mc_of_func_official_{args.label}.json"
    if out_json.exists():
        raise FileExistsError(f"official output already exists: {out_json}")
    if not args.from_pilot_json:
        raise ValueError("prepare-official requires --from-pilot-json pointing to a pilot with pilot_advance_pass=True")
    pilot_doc = json.loads((ROOT / args.from_pilot_json).read_text(encoding="utf-8"))
    hp = of_gates.load_passing_pilot_hp(pilot_doc)
    precond = of_func.objective_alignment_precondition_of()
    if not precond["pass"]:
        raise RuntimeError(f"objective alignment precondition failed before official dev acceptance: {precond}")

    jobs = [{"seed": int(s), "hp": dict(hp)} for s in OF_DEV_ACCEPT_META_SEEDS]
    idxs = of_ledger.reserve_official_dev_runs(jobs, args.label)
    git_sha = _git_head()
    _append_spec_log(
        f"- **Official dev acceptance `{args.label}` pre-declaration (committed & pushed before any training on `3300–3307`)**: "
        f"ledger indices `{idxs}`, seeds `{OF_DEV_ACCEPT_META_SEEDS}` (untouched by all pilots), `precond` pass=True "
        f"(ratio `{precond['ratio_A_over_nl']:.4f}`, `A_cp={precond['A_postlife_c_plus_ro_hz']:.2f}` Hz, `nl_cp={precond['untrained_c_plus_ro_hz']:.2f}` Hz, "
        f"`loss_A={precond['loss_task_A_fixed_postlife_s']:.2f}`, `loss_nl={precond['loss_task_no_learning']:.2f}`), "
        f"exact official `hp` JSON `{json.dumps(hp, sort_keys=True)}`, life `40` and `80` trials with 4 controls and paired `A`, "
        f"`CL_LONG` `20,000` ms on main life stream (`paired_A_self_stable_all` required) plus descriptive second stream `life_stream_seed+777`. "
        f"Source pilot `{args.from_pilot_json}` (label `{pilot_doc.get('label')}`, `pilot_advance_pass=True` verified) — exact `hp` taken verbatim from passing pilot. "
        f"Commit before `run-official`: `{git_sha}`. Gates `EG3`, `EG4`, `CL_LONG` per `docs/OUTCOME_FEEDBACK_TRACK.md` §6; "
        f"ledger permanently blocks any second official acceptance reservation on `3300–3307`."
    )
    print(f"[prepare-official {args.label}] reserved 8 official dev seeds 3300-3307 at indices {idxs}", flush=True)


def mode_run_official(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    out_json = ROOT / "docs/data" / f"mc_of_func_official_{args.label}.json"
    if out_json.exists():
        raise FileExistsError(f"refusing to overwrite official output: {out_json}")

    ledger = of_ledger.load_ledger()
    rows = [(i, r) for i, r in enumerate(ledger["runs"]) if r.get("kind") == "official_dev_acceptance" and r.get("label") == args.label]
    if len(rows) != len(OF_DEV_ACCEPT_META_SEEDS):
        raise RuntimeError(f"expected {len(OF_DEV_ACCEPT_META_SEEDS)} reserved official entries for {args.label}, found {len(rows)}")
    for _i, r in rows:
        if r.get("status") != "reserved_before_run" or r.get("completed") is True:
            raise RuntimeError(f"official entry for seed {r['seed']} is not in clean reserved_before_run state")
    rows.sort(key=lambda x: int(x[1]["seed"]))
    hp = dict(rows[0][1]["hp"])
    for _i, r in rows:
        if r["hp"] != hp:
            raise RuntimeError("official reserved entries have differing hp")

    precond = of_func.objective_alignment_precondition_of()
    if not precond["pass"]:
        raise RuntimeError(f"official precondition failed: {precond}")

    jobs = [{"seed": int(r["seed"]), "label": f"{args.label}_s{int(r['seed'])}", "hp": dict(hp)} for _i, r in rows]
    worker_fn = of_func.train_of_func_cont_worker if hp.get("continuous_life_carry") else of_func.train_of_func_worker
    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(args.workers), len(jobs)))) as pool:
        train_outs = pool.map(worker_fn, jobs, chunksize=1)

    for t in sorted(train_outs, key=lambda x: int(x["seed"])):
        print(f"[OF official train {t['label']}] updates={t['n_updates_executed']} conv_stop={t['converged_stop']} ema_ratio={t['final_ema_over_untrained_ratio']:.3f} wall={t['wall_sec']:.1f}s", flush=True)

    life = _run_life_for_trained(train_outs, int(args.cl_workers))
    cl_jobs = [{"ckpt_path": t["ckpt_path"], "num_threads": 1} for t in sorted(train_outs, key=lambda x: int(x["seed"]))]
    ctx2 = make_spawn_context()
    with ctx2.Pool(max(1, min(int(args.cl_workers), len(cl_jobs)))) as pool:
        cl_rows = pool.map(of_cl.cl_long_seed_worker, cl_jobs, chunksize=1)

    n_conv_stop = sum(1 for t in train_outs if t["converged_stop"])
    gs = _gate_summaries(life["e40"], life["a40"], life["e80"], life["a80"], n_conv_stop, bool(precond["pass"]), 8)
    cl_ok, cl_checks, cl_metrics = of_gates.compute_cl_long_pass(cl_rows, expected_n_seeds=8)

    out_doc = {
        "record_type": "of_track_engineering_EG3_EG4_CLLONG_official_dev",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(), "label": args.label,
        "objective_alignment_precondition": precond, "hp_common": hp,
        "bptt_horizon_ms": float(hp["K_bptt"]) * 90.0, "episode_ms": float(hp["K_bptt"] * hp["n_sub"]) * 90.0,
        "train_summaries": [{k: v for k, v in t.items() if k != "last_curve_rows"} for t in train_outs], "n_meta_converged_stop": int(n_conv_stop),
        **gs,
        "CL_LONG_pass": bool(cl_ok), "cl_long_checks": cl_checks, "cl_long_metrics": cl_metrics,
        "cl_long_rows": cl_rows,
        "EG3_EG4_CL_LONG_all_pass": bool(gs["EG3_pass"] and gs["EG4_pass"] and cl_ok),
        "life_records_40": life["e40"], "life_records_A_40": life["a40"],
        "life_records_ext80": life["e80"], "life_records_A_ext80": life["a80"],
        "manifests": life["manifests"],
        "scientific_conclusion": "engineering_dev_eg3_eg4_cllong_passed_pending_eg5_audit_counterfactual" if (gs["EG3_pass"] and gs["EG4_pass"] and cl_ok) else "engineering_not_ready_or_in_progress",
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    for m in out_doc["manifests"]:
        validate_manifest(m)
    out_json.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    summaries = [
        {
            "out_json": str(out_json.relative_to(ROOT)),
            "n_updates_executed": int(t["n_updates_executed"]),
            "converged_stop": bool(t["converged_stop"]),
            "ckpt_sha256": t["ckpt_sha256"],
        }
        for t in sorted(train_outs, key=lambda x: int(x["seed"]))
    ]
    of_ledger.complete_official_dev_runs([i for i, _r in rows], summaries)
    eng.assert_scientific_budgets_untouched()

    fs = gs["func_summary"]
    _append_spec_log(
        f"- **Official dev acceptance `{args.label}` measured (`is_scientific_result=False`, 0 sci budget)** — JSON `{out_json.relative_to(ROOT)}`: "
        f"`EG3_pass={gs['EG3_pass']}` (failed `{[k for k, v in gs['eg3_checks'].items() if not v]}`), "
        f"`EG4_pass={gs['EG4_pass']}` (failed `{[k for k, v in gs['eg4_checks'].items() if not v]}`), "
        f"`CL_LONG_pass={bool(cl_ok)}` (failed `{[k for k, v in cl_checks.items() if not v]}`); "
        f"`meta_converged_stop={n_conv_stop}/8`, `n_5part={fs['n_seeds_converged_functional_5part']}`, "
        f"`above_chance={fs['above_chance_vs_no_learning_preregistered']}`; official dev seeds `3300–3307` now permanently marked completed in ledger."
    )
    print(
        f"[OF official {args.label}] EG3={gs['EG3_pass']} EG4={gs['EG4_pass']} CL_LONG={cl_ok} "
        f"5part={fs['n_seeds_converged_functional_5part']} above_chance={fs['above_chance_vs_no_learning_preregistered']} "
        f"wrote {out_json} wall={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("prepare-pilot", "run-pilot", "prepare-official", "run-official"))
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--seeds", type=str, default=",".join(str(s) for s in OF_PILOT_META_SEEDS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cl-workers", type=int, default=8)
    ap.add_argument("--purpose", type=str, default="initial functional-only pilot with pre-run locked official baseline hp on OF feedback")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-grad-norm", type=float, default=500.0)
    ap.add_argument("--mod-env-scale", type=float, default=1.0)
    ap.add_argument("--surrogate-temp", type=float, default=2.0)
    ap.add_argument("--tau-min-ms", type=float, default=25.0)
    ap.add_argument("--tau-max-ms", type=float, default=250.0)
    ap.add_argument("--latent-tau-prior", type=str, default="log_spaced")
    ap.add_argument("--max-updates", type=int, default=2500)
    ap.add_argument("--k-bptt", type=int, default=3)
    ap.add_argument("--n-sub", type=int, default=4)
    ap.add_argument("--val-trials", type=int, default=16)
    ap.add_argument("--val-first-scored-trial", type=int, default=1)
    ap.add_argument("--continuous-life", action="store_true")
    ap.add_argument("--from-pilot-json", type=str, default=None)
    args = ap.parse_args()

    if args.mode == "prepare-pilot":
        mode_prepare_pilot(args)
    elif args.mode == "run-pilot":
        mode_run_pilot(args)
    elif args.mode == "prepare-official":
        mode_prepare_official(args)
    elif args.mode == "run-official":
        mode_run_official(args)
    else:
        raise ValueError(args.mode)


if __name__ == "__main__":
    main()
