#!/usr/bin/env python3
"""D2 item 6 initial `tau` prior ablation per docs/D2_TAU_PRIOR_PREREGISTRATION.md.

Case 1 (frozen `E-strict` primary exists): runs on `E-strict` frozen primary config with
`purpose='preregistered_tau_prior_ablation'` in the budget ledger, exact declared axis overrides,
and verifies `docs/D2_TAU_PRIOR_PREREGISTRATION.md` committed in HEAD and origin/main before training.

Case 2 (`frozen_primary_sha256` is None, i.e. `E-strict` bounded negative at screen without primary):
runs identical 5-condition design on named `E-assisted` arm (never labelled `E-strict`, never touches
`E-strict` budget). Case 1 reuses `log_spaced, learn_log_tau=True` reference checkpoints on seeds 21..24
(0 baseline re-training). Each --part train and --part eval uses ONE Pool block.
"""

from __future__ import annotations

import argparse
import json
import subprocess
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

import run_mc_emergence as em
import run_mc_d1_primary as d1p
from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.channels import initial_latent_taus_ms
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import (
    complete_e_strict_run,
    diagnostic_search_count,
    diff_flat,
    full_flat_paths,
    load_budget,
    register_e_strict_runs_batch,
    retry_e_strict_entries,
)
from ncalive_brain.microcircuit.evaluation import paired_permutation_p_one_sided, summary_stats
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import claim_scope_label, validate_manifest

PRE_REG_PATH = "docs/D2_TAU_PRIOR_PREREGISTRATION.md"
SEEDS = [21, 22, 23, 24]

CONDITION_SPECS = [
    {"key": "log_spaced_learn", "prior": "log_spaced", "learn_log_tau": True, "reuse_baseline": True},
    {"key": "uniform_tau_learn", "prior": "uniform_tau", "learn_log_tau": True, "reuse_baseline": False},
    {"key": "random_loguniform_learn", "prior": "random_loguniform", "learn_log_tau": True, "reuse_baseline": False},
    {"key": "log_spaced_fixed", "prior": "log_spaced", "learn_log_tau": False, "reuse_baseline": False},
    {"key": "uniform_tau_fixed", "prior": "uniform_tau", "learn_log_tau": False, "reuse_baseline": False},
]

ALLOWED_TAU_AXIS_PATHS = frozenset(
    {
        "cfg.input_diet.latent_tau_prior",
        "cfg.input_diet.uniform_tau_ms",
        "cfg.input_diet.learn_log_tau",
        "meta.learn_log_tau",
    }
)


def _git_out(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, check=True).stdout.strip()


def verify_prereg_committed(rel_path: str = PRE_REG_PATH) -> dict[str, Any]:
    work_h = _git_out(["hash-object", str(ROOT / rel_path)])
    head_h = _git_out(["rev-parse", f"HEAD:{rel_path}"])
    origin_h = None
    try:
        origin_h = _git_out(["rev-parse", f"origin/main:{rel_path}"])
    except subprocess.CalledProcessError:
        origin_h = None
    if work_h != head_h or origin_h != head_h:
        raise SystemExit(f"pre-registration doc {rel_path} must be committed in HEAD and pushed to origin/main before runs (work={work_h}, HEAD={head_h}, origin={origin_h})")
    return {"path": rel_path, "blob_sha1": head_h, "matches_HEAD_and_origin": True}


def _perm_p_two_sided_exact(values: list[float]) -> float:
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    n = len(v)
    if n == 0:
        return 1.0
    obs = abs(float(v.mean()))
    cnt = 0
    for mask in range(1 << n):
        signs = np.array([1.0 if ((mask >> i) & 1) else -1.0 for i in range(n)], dtype=np.float64)
        if abs(float((v * signs).mean())) >= obs - 1e-12:
            cnt += 1
    return float(cnt) / float(1 << n)


def get_reference_context(budget_path: Path, case_override: int | None = None) -> dict[str, Any]:
    budget = load_budget(budget_path)
    ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text(encoding="utf-8"))
    case = case_override if case_override is not None else (1 if budget.get("frozen_primary_sha256") else 2)
    if case == 1:
        base_meta_cfg = d1p.build_s1_snapshot(21, ladder, budget)
        base_meta, base_cfg = base_meta_cfg[1], base_meta_cfg[0]
        ref_arm = "E-strict"
        primary_dir = ROOT / "results" / "mc_experiments" / "d1_primary"
    else:
        meta_over, mod_scale = d1p.s1_meta_over_and_mod(budget)
        m_ov = dict(meta_over)
        m_ov["K_latent"] = 8
        base_cfg, base_meta = em.d1_overrides(
            "E-assisted", seed=21, task_extra=dict(ladder["chosen_A_task_extra"]),
            meta_extra=m_ov, diet_extra={"mod_env_scale": float(mod_scale)},
        )
        ref_arm = "E-assisted"
        primary_dir = ROOT / "results" / "mc_experiments" / "d1_primary"
    return {"case": case, "ref_arm": ref_arm, "base_meta": base_meta, "base_cfg": base_cfg, "ladder": ladder, "primary_dir": primary_dir}


def build_condition_job(ctx_info: dict[str, Any], cond: dict[str, Any], seed: int, out_dir: Path) -> dict[str, Any]:
    ref_arm = ctx_info["ref_arm"]
    base_meta = ctx_info["base_meta"]
    m_extra = dict(base_meta)
    m_extra.update({"K_latent": int(base_meta["K_latent"]), "learn_log_tau": bool(cond["learn_log_tau"]), "num_threads_per_worker": 1})
    d_extra = {
        "mod_env_scale": float(ctx_info["base_cfg"]["input_diet"].get("mod_env_scale", 1.0)),
        "latent_tau_prior": str(cond["prior"]),
        "learn_log_tau": bool(cond["learn_log_tau"]),
    }
    if str(cond["prior"]) == "uniform_tau":
        d_extra["uniform_tau_ms"] = float(ctx_info["base_cfg"]["input_diet"].get("uniform_tau_ms", 50.0))
    cfg_dict, meta = em.d1_overrides(
        ref_arm, seed=int(seed), task_extra=dict(ctx_info["base_cfg"]["task"]),
        meta_extra=m_extra, diet_extra=d_extra,
    )
    cfg_dict["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    assert str(cfg_dict["input_diet"]["latent_tau_prior"]) == str(cond["prior"])
    assert bool(cfg_dict["input_diet"]["learn_log_tau"]) == bool(cond["learn_log_tau"])
    assert bool(meta["learn_log_tau"]) == bool(cond["learn_log_tau"])
    if ref_arm == "E-strict":
        em.validate_strict_e_cfg_dict(cfg_dict)
    else:
        assert cfg_dict["input_diet"]["mode"] == "E-assisted"
    ckpt_path = out_dir / "rules" / f"{cond['key']}_seed{seed}.pt"
    return {
        "arm": ref_arm,
        "seed": int(seed),
        "cfg_dict": cfg_dict,
        "meta_params": meta,
        "label": f"tauprior_{cond['key']}_s{seed}",
        "ckpt_path": str(ckpt_path),
        "ladder_pass_verified": True,
        "allow_unladdered": False,
    }


def baseline_ckpt_path(ctx_info: dict[str, Any], seed: int) -> Path:
    return Path(ctx_info["primary_dir"]) / "rules" / f"{ctx_info['ref_arm']}_seed{seed}.pt"


def part_train(args: argparse.Namespace, budget_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_info = get_reference_context(budget_path)
    git_ver = verify_prereg_committed(PRE_REG_PATH)
    budget = load_budget(budget_path)
    frozen_flat = budget.get("frozen_primary_flat")

    map_p = out_dir / "tau_prior_budget_map.json"
    bmap: dict[str, dict[str, int]] = json.loads(map_p.read_text(encoding="utf-8")) if map_p.exists() else {}

    train_jobs: list[dict[str, Any]] = []
    train_pos_cond_key: list[str] = []
    pos_existing_eid: list[int | None] = []
    new_spec_pos_indices: list[int] = []
    new_specs: list[dict[str, Any]] = []
    retry_eids: list[int] = []
    retry_specs: list[dict[str, Any]] = []

    for cond in CONDITION_SPECS:
        ckey = cond["key"]
        if cond["reuse_baseline"]:
            for s in SEEDS:
                bp = baseline_ckpt_path(ctx_info, s)
                if not bp.exists():
                    raise SystemExit(f"baseline reused checkpoint missing for {ckey} seed {s}: {bp} (D1 baseline training must complete first)")
            continue
        bmap.setdefault(ckey, {})
        for s in SEEDS:
            j = build_condition_job(ctx_info, cond, s, out_dir)
            spec = {
                "label": j["label"],
                "cfg_dict": j["cfg_dict"],
                "meta": j["meta_params"],
                "purpose": "preregistered_tau_prior_ablation" if ctx_info["case"] == 1 else "diagnostic_search",
                "ladder_verified_for_task": False,
                "pre_registration_ref": PRE_REG_PATH if ctx_info["case"] == 1 else None,
                "allowed_axis_overrides": [],
                "purpose_note": "D2 item 6 tau prior ablation per docs/D2_TAU_PRIOR_PREREGISTRATION.md",
            }
            if ctx_info["case"] == 1:
                ch = diff_flat(frozen_flat, full_flat_paths(j["meta_params"], j["cfg_dict"]))
                disallowed = sorted(set(ch.keys()) - ALLOWED_TAU_AXIS_PATHS)
                if disallowed:
                    raise SystemExit(f"tau prior condition {ckey} changes disallowed paths {disallowed}")
                spec["allowed_axis_overrides"] = sorted(ch.keys())

            key = str(int(s))
            ck_exists = Path(j["ckpt_path"]).exists()
            if ctx_info["case"] == 2:
                if ck_exists and args.skip_existing:
                    continue
            else:
                if key not in bmap[ckey]:
                    if ck_exists and args.skip_existing:
                        raise SystemExit(f"unregistered existing tau-prior checkpoint for {ckey} seed {s}; refusing ambiguity")
                elif ck_exists and args.skip_existing:
                    continue

            pos = len(train_jobs)
            train_jobs.append(j)
            train_pos_cond_key.append(ckey)
            pos_existing_eid.append(None)
            if ctx_info["case"] == 1:
                if key not in bmap[ckey]:
                    new_spec_pos_indices.append(pos)
                    new_specs.append(spec)
                else:
                    pos_existing_eid[pos] = int(bmap[ckey][key])
                    retry_eids.append(int(bmap[ckey][key]))
                    retry_specs.append(spec)

    if new_specs:
        new_ids = register_e_strict_runs_batch(budget_path, new_specs)
        for pos, eid in zip(new_spec_pos_indices, new_ids):
            bmap[train_pos_cond_key[pos]][str(int(train_jobs[pos]["seed"]))] = int(eid)
            pos_existing_eid[pos] = int(eid)
        map_p.write_text(json.dumps(bmap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[tau prior] registered NEW preregistered_tau_prior_ablation entries {new_ids} (diagnostic_search count unchanged={diagnostic_search_count(load_budget(budget_path))})", flush=True)

    if retry_eids:
        retry_e_strict_entries(budget_path, retry_eids, retry_specs, reason="infrastructure_restart_same_tau_prior_snapshot")
        print(f"[tau prior] hash-locked retry on {len(retry_eids)} existing entries", flush=True)

    job_eids = {idx: int(eid) for idx, eid in enumerate(pos_existing_eid) if eid is not None}
    if ctx_info["case"] == 1:
        for idx, eid in job_eids.items():
            assert int(eid) == int(bmap[train_pos_cond_key[idx]][str(int(train_jobs[idx]["seed"]))])

    if not train_jobs:
        if ctx_info["case"] == 1 and bmap:
            bdoc = load_budget(budget_path)
            by_eid = {int(r["entry_id"]): r for r in bdoc["runs"]}
            for ckey, smap in bmap.items():
                for seed_str, eid in smap.items():
                    entry = by_eid.get(int(eid))
                    ck_p = out_dir / "rules" / f"{ckey}_seed{int(seed_str)}.pt"
                    if entry is not None and ck_p.exists() and entry.get("status") not in ("completed_training", "completed"):
                        ck_obj = load_checkpoint_file(str(ck_p), map_location="cpu")
                        if int(ck_obj["seed"]) != int(seed_str):
                            raise RuntimeError(f"checkpoint seed mismatch in tau-prior ledger reconcile: {ck_p}")
                        fp = ck_obj.get("final_parts", {})
                        complete_e_strict_run(
                            budget_path, int(eid), "completed_training",
                            {
                                "ckpt_path": str(ck_p), "wall_sec": float(ck_obj.get("wall_sec", 0.0)),
                                "final_loss_task_hz2": fp.get("loss_task"), "final_mean_rate_hz": fp.get("mean_rate_hz"),
                                "rule_frozen": bool(ck_obj.get("rule_frozen", True)), "git_prereg": git_ver,
                                "reconciled_from_existing_checkpoint_no_retraining": True,
                            },
                        )
            print(f"[tau prior] reconciled ledger statuses from {len(bmap)} conditions' saved checkpoints without retraining", flush=True)
        print("[tau prior] all non-baseline checkpoints already present and skipped", flush=True)
        return

    summaries_by_pos: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    ctx = make_spawn_context()
    jsonl_p = out_dir / "train_summaries.jsonl"
    with ctx.Pool(max(1, int(args.workers))) as pool:
        for i, r in enumerate(pool.imap(em.meta_train_worker, train_jobs, chunksize=1)):
            validate_manifest(r["manifest"])
            summaries_by_pos[i] = r
            with open(jsonl_p, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, allow_nan=False) + "\n")
            print(f"[tau prior train] {i + 1}/{len(train_jobs)} {train_jobs[i]['label']} wall={r['wall_sec']:.1f}s loss_task={r['final_loss_task']}", flush=True)

    if ctx_info["case"] == 1:
        for idx, eid in job_eids.items():
            j = train_jobs[idx]
            summ = summaries_by_pos.get(idx)
            if summ is not None:
                wall_s, loss_t, rate_m, frozen_flag = summ["wall_sec"], summ["final_loss_task"], summ["final_mean_rate_hz"], bool(summ["rule_frozen"])
            else:
                ck_obj = load_checkpoint_file(j["ckpt_path"], map_location="cpu")
                fp = ck_obj.get("final_parts", {})
                wall_s, loss_t, rate_m, frozen_flag = float(ck_obj.get("wall_sec", 0.0)), fp.get("loss_task"), fp.get("mean_rate_hz"), bool(ck_obj.get("rule_frozen", True))
            complete_e_strict_run(
                budget_path, eid, "completed_training",
                {"ckpt_path": j["ckpt_path"], "wall_sec": float(wall_s), "final_loss_task_hz2": loss_t, "final_mean_rate_hz": rate_m, "rule_frozen": frozen_flag, "git_prereg": git_ver},
            )
    print(f"[tau prior train] done in {time.perf_counter() - t0:.1f}s", flush=True)


def part_eval(args: argparse.Namespace, budget_path: Path) -> None:
    out_dir = ROOT / "results" / "mc_experiments" / "d2_tau_prior"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx_info = get_reference_context(budget_path)
    ref_arm = ctx_info["ref_arm"]

    life_jobs = []
    labels_by_ckpt: dict[str, str] = {}
    for cond in CONDITION_SPECS:
        ckey = cond["key"]
        label = f"{ref_arm}:{ckey}"
        labels_by_ckpt[ckey] = label
        for s in SEEDS:
            if cond["reuse_baseline"]:
                ckp = baseline_ckpt_path(ctx_info, s)
            else:
                ckp = out_dir / "rules" / f"{ckey}_seed{s}.pt"
            if not ckp.exists():
                raise SystemExit(f"missing checkpoint for condition {ckey} seed {s}: {ckp}")
            life_jobs.append(
                {
                    "cond_key": ckey,
                    "job": {
                        "ckpt_path": str(ckp),
                        "arm_label_override": label,
                        "life_params": {
                            "n_life_trials": int(em.D1_LIFE_DEFAULTS["n_life_trials"]),
                            "n_probe_fit_trials": int(em.D1_LIFE_DEFAULTS["n_probe_fit_trials"]),
                            "n_probe_test_trials": int(em.D1_LIFE_DEFAULTS["n_probe_test_trials"]),
                            "include_delay_shift_life": False,
                        },
                        "num_threads": 1,
                    },
                }
            )

    t0 = time.perf_counter()
    recs: list[tuple[str, dict[str, Any]]] = []
    ctx = make_spawn_context()
    with ctx.Pool(max(1, int(args.workers))) as pool:
        for jinfo, r in zip(life_jobs, pool.imap(em.eval_trained_seed_worker, [x["job"] for x in life_jobs], chunksize=1)):
            validate_manifest(r["manifest"])
            recs.append((jinfo["cond_key"], r))
            print(f"[tau prior eval] {len(recs)}/{len(life_jobs)} cond={jinfo['cond_key']} seed={r['seed']} wall={r['wall_sec']:.1f}s", flush=True)

    by_cond_recs: dict[str, list[dict[str, Any]]] = {}
    for ck, r in recs:
        by_cond_recs.setdefault(ck, []).append(r)

    cond_summaries = {}
    for cond in CONDITION_SPECS:
        ck = cond["key"]
        rs = sorted(by_cond_recs[ck], key=lambda r: int(r["seed"]))
        s = em.summarize_arm_life_runs(rs)
        taus_base = []
        taus_final = []
        for r in rs:
            p = out_dir / "rules" / f"{ck}_seed{r['seed']}.pt"
            if cond["reuse_baseline"]:
                p = baseline_ckpt_path(ctx_info, int(r["seed"]))
            ck_obj = load_checkpoint_file(str(p), map_location="cpu")
            cfg_k = MicrocircuitConfig.from_dict(ck_obj["cfg_dict"])
            init_tau = initial_latent_taus_ms(cfg_k)
            st_tau_t = ck_obj["life_init_engine_sd"]["state"]["tau_base_ms"].detach().cpu()
            log_tau_final_t = ck_obj["life_init_engine_sd"]["rule"]["model"]["log_tau"].detach().cpu()
            st_tau = st_tau_t.numpy()
            if len(init_tau) and len(st_tau) == len(init_tau):
                taus_base.append(float(np.mean(init_tau)))
                taus_final.append(float(np.mean(st_tau)))
                log_tau_init_t = torch.tensor(np.log(np.asarray(init_tau, dtype=np.float64)), dtype=log_tau_final_t.dtype, device=log_tau_final_t.device)
                expected_st_tau_t = log_tau_init_t.exp().to(dtype=st_tau_t.dtype, device=st_tau_t.device)
                max_tau_drift = float(torch.max(torch.abs(st_tau_t - expected_st_tau_t)).item())
                max_log_tau_drift = float(torch.max(torch.abs(log_tau_final_t - log_tau_init_t)).item())
            elif len(init_tau) == 0:
                taus_base.append(0.0)
                taus_final.append(0.0)
                max_tau_drift = 0.0
                max_log_tau_drift = 0.0
            else:
                max_tau_drift = float("inf")
                max_log_tau_drift = float("inf")
            r["max_abs_log_tau_drift_from_init"] = max_log_tau_drift
            r["max_abs_tau_drift_from_init_ms"] = max_tau_drift
        max_drift_all = max(float(r["max_abs_tau_drift_from_init_ms"]) for r in rs) if rs else 0.0
        c_gains_777 = []
        for r in rs:
            c7 = float(r["life_arms"]["contingent"]["probe_777_o_anticip"]["diff_hz"])
            n7 = float(r["life_arms"]["no_learning"]["probe_777_o_anticip"]["diff_hz"])
            c_gains_777.append(c7 - n7)
        s["tau_prior_mean_init_ms"] = float(np.mean(taus_base)) if taus_base else None
        s["tau_prior_mean_life_start_ms"] = float(np.mean(taus_final)) if taus_final else None
        s["max_abs_tau_drift_from_init_ms_all_seeds"] = float(max_drift_all)
        s["fixed_tau_verified_unchanged"] = (bool(max_drift_all < 1e-5) if not cond["learn_log_tau"] else None)
        s["mean_contingent_gain_vs_nl_777_hz"] = float(np.mean(c_gains_777)) if c_gains_777 else 0.0
        s["condition_spec"] = dict(cond)
        cond_summaries[ck] = s

    base_gains = []
    for r in sorted(by_cond_recs["log_spaced_learn"], key=lambda r: int(r["seed"])):
        base_gains.append(float(r["life_arms"]["contingent"]["probe_777_o_anticip"]["diff_hz"]) - float(r["life_arms"]["no_learning"]["probe_777_o_anticip"]["diff_hz"]))
    paired_vs_base = {}
    for cond in CONDITION_SPECS:
        ck = cond["key"]
        c_gains = []
        for r in sorted(by_cond_recs[ck], key=lambda r: int(r["seed"])):
            c_gains.append(float(r["life_arms"]["contingent"]["probe_777_o_anticip"]["diff_hz"]) - float(r["life_arms"]["no_learning"]["probe_777_o_anticip"]["diff_hz"]))
        diffs = [float(a) - float(b) for a, b in zip(c_gains, base_gains)]
        paired_vs_base[ck] = {
            "per_seed_gain_diff_minus_log_spaced_learn_hz": diffs,
            "mean_diff_hz": float(np.mean(diffs)) if diffs else 0.0,
            "perm_p_two_sided_exact": _perm_p_two_sided_exact(diffs) if diffs else 1.0,
            "perm_p_one_sided_positive": paired_permutation_p_one_sided(diffs) if diffs else 1.0,
            "min_possible_one_sided_perm_p_at_n4": 0.0625,
            "min_possible_two_sided_perm_p_at_n4": 0.125,
        }

    cs = claim_scope_label("unmatched_prediction", "algorithmic_level_only")
    out = {
        "record_type": "measured_D2_tau_prior_ablation",
        "pre_reg_path": PRE_REG_PATH,
        "case": int(ctx_info["case"]),
        "reference_arm": ref_arm,
        "arm": ref_arm,
        "strict_E_diet": ref_arm == "E-strict",
        "K_latent": int(ctx_info["base_meta"]["K_latent"]),
        "bptt_horizon_ms": float(ctx_info["base_meta"]["K_trials_in_win"]) * float(ctx_info["base_cfg"]["task"]["period_ms"]),
        "n_meta_updates": int(ctx_info["base_meta"]["n_meta_updates"]),
        "loss_mode": str(ctx_info["base_meta"].get("loss_mode")),
        "seeds": SEEDS,
        "input_diet_groups_baseline": list(ctx_info["base_cfg"]["input_diet"]["allowed_groups"]),
        "latent_tau_prior": "varied per condition (see conditions table)",
        "conditions": cond_summaries,
        "paired_contrasts_vs_log_spaced_learn_gain_vs_no_learning_777": paired_vs_base,
        "all_f_theta_bitwise_unchanged_during_life": all(c["f_theta_unchanged_all"] for c in cond_summaries.values()),
        "claim_wording_generic_multiscale": "the network discovered how to use generic multiscale latent state for credit assignment",
        "claim_wording_strict_condition": "Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks.",
        "claim_scope": cs,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "per_seed_records": [
            {"cond_key": ck, "seed": r["seed"], "f_theta_unchanged_all_life_arms": r["f_theta_unchanged_all_life_arms"], "max_abs_tau_drift_from_init_ms": r["max_abs_tau_drift_from_init_ms"], "max_abs_log_tau_drift_from_init": r["max_abs_log_tau_drift_from_init"], "life_contingent_gain_777_hz": float(r["life_arms"]["contingent"]["probe_777_o_anticip"]["diff_hz"]) - float(r["life_arms"]["no_learning"]["probe_777_o_anticip"]["diff_hz"]), "manifest": r["manifest"]}
            for ck, r in recs
        ],
        "code_version": code_version(),
        "wall_sec": time.perf_counter() - t0,
    }
    p_out = ROOT / "docs" / "data" / "mc_d2_tau_prior_ablation.json"
    p_out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md = render_tau_prior_markdown(out)
    exp_path = ROOT / "docs" / "EXPERIMENTS.md"
    existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    begin, end = "<!-- MC_D2_TAU_PRIOR_BEGIN -->", "<!-- MC_D2_TAU_PRIOR_END -->"
    if begin in existing and end in existing:
        new_txt = existing.split(begin)[0] + begin + "\n" + md + "\n" + end + existing.split(end)[1]
    else:
        new_txt = existing.rstrip() + "\n\n" + begin + "\n" + md + "\n" + end + "\n"
    exp_path.write_text(new_txt, encoding="utf-8")
    print(f"[tau prior eval] wrote {p_out} and EXPERIMENTS.md MC_D2_TAU_PRIOR block", flush=True)


def render_tau_prior_markdown(o: dict[str, Any]) -> str:
    cs = o["claim_scope"].replace("|", "/")
    lines = [
        "### D2 item 6 — Initial `tau` prior ablation (pre-registered in `docs/D2_TAU_PRIOR_PREREGISTRATION.md`)",
        "",
        f"- Reference arm `{o['reference_arm']}` (`strict_E_diet={o['strict_E_diet']}`, `case={o['case']}`, `K_latent={o['K_latent']}`, `bptt_horizon_ms={o['bptt_horizon_ms']:.1f} ms`, `n_meta_updates={o['n_meta_updates']}`, `loss_mode='{o['loss_mode']}'`, baseline groups `{o['input_diet_groups_baseline']}`). `f_theta` bitwise unchanged during life across all conditions/arms: `{o['all_f_theta_bitwise_unchanged_during_life']}`. Seeds `{o['seeds']}` (`n=4` paired).",
        f"- Exact claim wording for latent trace credit when supported: *\"{o['claim_wording_generic_multiscale']}\"* (never claim absence of temporal inductive bias: `tau_k` are exponential filters and offline multi-trial BPTT is used). Strict-arm formulation (only if strict E criteria pass): *\"{o['claim_wording_strict_condition']}\"*.",
        "- Permutation floor note: at `n=4` seeds the minimum non-zero one-sided paired sign-flip p is `0.0625` and two-sided p is `0.125`, so no n=4 ablation contrast can reach two-sided p<0.05; interpret effect sizes and directional consistency `k/4` rather than binary p<0.05.",
        "",
        "| Prior condition | Prior / learn_log_tau | Tau init mean ms | Tau life-start mean ms | Fixed-tau unchanged verified | O gain vs no_learning 777 Hz (mean) | Above-chance vs no_learning | Per-seed converged k/n | Claim scope |",
        "|---|---|---:|---:|---|---:|---|---:|---|",
    ]
    for ck, c in o["conditions"].items():
        spec = c["condition_spec"]
        fx = c.get("fixed_tau_verified_unchanged")
        lines.append(
            f"| {ck} | `{spec['prior']}` / `{spec['learn_log_tau']}` | {c['tau_prior_mean_init_ms']:.1f} | {c['tau_prior_mean_life_start_ms']:.1f} | {fx if fx is not None else 'n/a (learnable)'} | "
            f"{c['mean_contingent_gain_vs_nl_777_hz']:+.3f} | {c['above_chance_vs_no_learning_preregistered']} | {c['n_seeds_converged']}/{c['n_seeds']} | {cs} |"
        )
    lines.append("")
    lines.append("Paired contrasts vs `log_spaced_learn` on the same 4 seeds (per-seed `gain_777` difference minus baseline):")
    for ck, pv in o["paired_contrasts_vs_log_spaced_learn_gain_vs_no_learning_777"].items():
        vals = ", ".join(f"{x:+.3f}" for x in pv["per_seed_gain_diff_minus_log_spaced_learn_hz"])
        lines.append(f"- `{ck}`: mean `{pv['mean_diff_hz']:+.3f}` Hz, per-seed `[{vals}]` Hz, exact two-sided perm p `{pv['perm_p_two_sided_exact']:.4f}`, one-sided p `{pv['perm_p_one_sided_positive']:.4f}`.")
    for ck, c in o["conditions"].items():
        if c.get("low_convergence_label"):
            lines.append(f"- Convergence `{ck}` ({c['n_seeds_converged']}/{c['n_seeds']}): {c['low_convergence_label']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("train", "eval"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--budget-file", type=str, default="docs/data/mc_e_diagnostic_budget.json")
    args = ap.parse_args()
    budget_path = ROOT / args.budget_file
    out_dir = ROOT / "results" / "mc_experiments" / "d2_tau_prior"
    if args.part == "train":
        part_train(args, budget_path, out_dir)
    elif args.part == "eval":
        part_eval(args, budget_path)


if __name__ == "__main__":
    main()
