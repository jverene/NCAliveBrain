#!/usr/bin/env python3
"""D1 frozen-primary (`S1_seg_base_wE2`) 8-seed existence run and named comparison arms.

Pre-registered in D37 and D41 (docs/DESIGN_DECISIONS.md lines D41):
- Screen pooled 6 configs: 4/6 pass `<45 Hz` stability (`S1, S2, S3, W2a`), 0/6 screen-positive.
- D41 rule selects highest `screen_score_hz` among `<45 Hz` stable -> `S1_seg_base_wE2`.
- `--part freeze` freezes exact `S1` `meta`/`cfg_dict` snapshot via `freeze_primary_config`
  (hash asserted equal to budget entry 7 `snapshot_sha256`), after which budget JSON must be
  committed and pushed before `--part train`.
- `--part train` verifies budget file bytes equal both `HEAD` and `origin/main` committed blobs,
  registers 8 fresh `E-strict` seeds `21..28` under `purpose='preregistered_convergence'`,
  `allowed_axis_overrides=[]`, `pre_registration_ref='D37/D41'` (all diffs vs frozen primary
  verified empty), and trains `E-strict` plus named comparison arms `E-assisted` (`+pre_rate,
  post_rate`) and `E-noLatent` (`K_latent=0`, memoryless interface) on matched meta schedule.
- `--part eval` evaluates life controls on frozen clones (`eval_trained_seed_worker` / arm `A`
  `eval_arm_A_reference_worker`) on one shared Pool, writes `docs/data/mc_d1_summary.json` and
  `EXPERIMENTS.md` `MC_D1` block, and merges life outcomes back into primary budget entries.

`--part audit_screen` measures `s_ampa/s_nmda/s_gaba` post-life end means on all 6 saved screen
checkpoints (contingent life-only branch, `f_theta` frozen) to complete D41's weight-channel audit.
"""

from __future__ import annotations

import argparse
import json
import shutil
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
from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.config import STRICT_E_GROUPS, MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import (
    complete_e_strict_run,
    diagnostic_search_count,
    diff_flat,
    flat_sha256,
    freeze_primary_config,
    full_flat_paths,
    load_budget,
    register_e_strict_runs_batch,
    retry_e_strict_entries,
)
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import PreOutcomeRecorder, summary_stats
from ncalive_brain.microcircuit.pool_context import boost_self, make_spawn_context
from ncalive_brain.microcircuit.provenance import (
    build_base_manifest,
    claim_scope_label,
    validate_manifest,
)
from ncalive_brain.microcircuit.tasks import create_task_for_engine

S1_LABEL = "S1_seg_base_wE2"
EXPECTED_S1_SNAPSHOT_SHA256 = "235c0104e20e9c4b8606fca29cb498af8bd57e65cdc3106ebc85a66583b65c31"
PRIMARY_SEEDS = [21, 22, 23, 24, 25, 26, 27, 28]
COMPARISON_ARMS = ("E-strict", "E-assisted", "E-noLatent")


def _git_out(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, check=True).stdout.strip()


def _rule_sd_equal(sd1: dict[str, Any], sd2: dict[str, Any]) -> bool:
    m1 = sd1.get("model", sd1)
    m2 = sd2.get("model", sd2)
    if not isinstance(m1, dict) or not isinstance(m2, dict) or set(m1.keys()) != set(m2.keys()):
        return False
    for k, v in m1.items():
        if isinstance(v, torch.Tensor):
            if not torch.equal(v, m2[k]):
                return False
        elif v != m2[k]:
            return False
    return True


def s1_meta_over_and_mod(budget: dict[str, Any]) -> tuple[dict[str, Any], float]:
    item = next(x for x in budget["allocation_plan"]["wave1_screen"] if x["label"] == S1_LABEL)
    meta_over = {k: v for k, v in dict(item["meta_over"]).items() if v is not None}
    meta_over.setdefault("n_meta_updates", int(item.get("n_meta_updates", 120)))
    meta_over.setdefault("B", int(item.get("B", 8)))
    meta_over.setdefault("num_threads_per_worker", int(item.get("num_threads_per_worker", 1)))
    return meta_over, float(item["diet_mod_env_scale"])


def build_s1_snapshot(seed: int, ladder: dict[str, Any], budget: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    meta_over, mod_scale = s1_meta_over_and_mod(budget)
    cfg_dict, meta = em.d1_overrides(
        "E-strict", seed=int(seed), task_extra=dict(ladder["chosen_A_task_extra"]),
        meta_extra=dict(meta_over), diet_extra={"mod_env_scale": float(mod_scale)},
    )
    cfg_dict["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    return cfg_dict, meta


def screen_weight_audit_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    ck = load_checkpoint_file(job["ckpt_path"], map_location="cpu")
    cfg = MicrocircuitConfig.from_dict(ck["cfg_dict"])
    life_init_sd = ck["life_init_engine_sd"]
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
    eng.set_task(create_task_for_engine(cfg, eng.topo))
    eng.load_state_dict(life_init_sd)
    eng.rule.set_frozen(True)
    eng.plasticity_enabled = True
    eng.modulator_gain = 1.0
    eng.task.shuffled_reward = False
    eng.task.extra_reward_delay_ms = 0.0
    eng.task.stream_seed = int(ck["life_stream_seed"])
    eng.task.contingency_seed = int(life_init_sd["task"]["contingency_seed"])
    eng.task.phase_origin_tick = 0
    eng.task._compute_schedule()

    r_sd0 = eng.rule.state_dict()
    n_life = int(em.D1_LIFE_DEFAULTS["n_life_trials"])
    rec = PreOutcomeRecorder(eng, eng.task, n_trials=n_life)
    total_ticks = n_life * int(eng.task.period_ticks)
    e_spk = 0.0
    is_exc = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    with torch.no_grad():
        for _ in range(total_ticks):
            t_tick = int(eng.tick)
            spk = eng.step_one()
            e_spk += float(spk[0, is_exc].sum().item())
            rec.record_spike(t_tick, spk)
    fin = rec.finalize()
    sa = float(eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].mean().item())
    sn = float(eng.state.edge_ch[0, :, eng.reg.e_idx("s_nmda")].mean().item())
    sg = float(eng.state.edge_ch[0, :, eng.reg.e_idx("s_gaba")].mean().item())
    dur_s = total_ticks * float(cfg.plant.dt_ms) / 1000.0
    e_rate = e_spk / max(1, int(is_exc.sum())) / max(1e-9, dur_s)
    return {
        "label": job["label"],
        "seed": int(job["seed"]),
        "budget_entry_id": job.get("budget_entry_id"),
        "s_ampa_end_mean": sa,
        "s_nmda_end_mean": sn,
        "s_gaba_end_mean": sg,
        "life_o_anticip_diff_hz": float(fin["o_anticip"]["diff_hz"]),
        "life_mean_e_rate_hz": float(e_rate),
        "f_theta_unchanged": bool(_rule_sd_equal(r_sd0, eng.rule.state_dict())),
        "nonfinite_ok": bool(eng.check_nonfinite()),
        "wall_sec": time.perf_counter() - t0,
    }


def run_audit_screen(work_dir: Path, workers: int) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for wave_file in ("mc_d1_wave1_screen.json", "mc_d1_wave2_screen.json"):
        p = ROOT / "docs" / "data" / wave_file
        w = json.loads(p.read_text(encoding="utf-8"))
        for c in w["per_config"]:
            jobs.append({"label": c["label"], "seed": c["meta_seed"], "ckpt_path": c["ckpt_path"], "budget_entry_id": c["budget_entry_id"]})
    if len(jobs) != 6:
        raise SystemExit(f"expected 6 screen checkpoints across wave1+wave2, found {len(jobs)}")
    t0 = time.perf_counter()
    ctx = make_spawn_context()
    with ctx.Pool(max(1, workers)) as pool:
        rows = pool.map(screen_weight_audit_worker, jobs)
    for r in rows:
        if not r["f_theta_unchanged"] or not r["nonfinite_ok"]:
            raise RuntimeError(f"screen audit failed invariant: {r}")
    out = {
        "record_type": "measured_D41_post_screen_weight_channel_audit",
        "audit_type": "contingent life-only acquisition (40 trials, plasticity ON, f_theta frozen) from saved life_init snapshots; reports post-life edge channel means and life anticip diff (no probe pass, documented distinct from probe_777 rates)",
        "per_config": rows,
        "summary_means": {
            k: summary_stats([float(r[k]) for r in rows])
            for k in ("s_ampa_end_mean", "s_nmda_end_mean", "s_gaba_end_mean", "life_o_anticip_diff_hz", "life_mean_e_rate_hz")
        },
        "all_f_theta_unchanged": all(r["f_theta_unchanged"] for r in rows),
        "comparison_type": "unmatched_prediction",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "biological_claim_ceiling": "algorithmic_level_only",
        "code_version": code_version(),
        "wall_sec": time.perf_counter() - t0,
    }
    p = ROOT / "docs" / "data" / "mc_d1_screen_weight_channel_audit.json"
    p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[d1 audit_screen] wrote {p}; mean end weights s_ampa={out['summary_means']['s_ampa_end_mean']['mean']:.4f} s_nmda={out['summary_means']['s_nmda_end_mean']['mean']:.4f} s_gaba={out['summary_means']['s_gaba_end_mean']['mean']:.4f}", flush=True)
    return out


def part_freeze(budget_path: Path, work_dir: Path) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text(encoding="utf-8"))
    if not ladder.get("ladder_pass"):
        raise SystemExit("D1 ladder has not passed")
    budget = load_budget(budget_path)
    e7 = [r for r in budget["runs"] if r.get("label") == S1_LABEL]
    if len(e7) != 1:
        raise SystemExit(f"expected exactly 1 budget entry labelled {S1_LABEL}, found {len(e7)}")
    cfg21, meta21 = build_s1_snapshot(21, ladder, budget)
    flat21 = full_flat_paths(meta21, cfg21)
    h21 = flat_sha256(flat21)
    if h21 != e7[0]["snapshot_sha256"] or h21 != EXPECTED_S1_SNAPSHOT_SHA256:
        raise SystemExit(f"S1 snapshot hash mismatch: computed {h21}, entry7 {e7[0]['snapshot_sha256']}, expected {EXPECTED_S1_SNAPSHOT_SHA256}")
    em.validate_strict_e_cfg_dict(cfg21)
    if budget.get("frozen_primary_sha256") is None:
        h_frozen = freeze_primary_config(budget_path, meta21, cfg21)
    else:
        h_frozen = str(budget["frozen_primary_sha256"])
    if h_frozen != h21:
        raise SystemExit(f"frozen primary hash {h_frozen} != expected S1 hash {h21}")
    bdoc = load_budget(budget_path)
    if diff_flat(bdoc["frozen_primary_flat"], flat21) != {}:
        raise SystemExit("diff vs frozen primary non-empty for exact S1 reconstruction")
    (work_dir / "frozen_S1_meta.json").write_text(json.dumps(meta21, indent=2) + "\n", encoding="utf-8")
    (work_dir / "frozen_S1_cfg_dict.json").write_text(json.dumps(cfg21, indent=2) + "\n", encoding="utf-8")
    print(f"[d1 freeze] frozen_primary_sha256={h_frozen}; COMMIT AND PUSH budget JSON before --part train", flush=True)
    rel_b = str(budget_path.relative_to(ROOT)) if budget_path.is_relative_to(ROOT) else str(budget_path)
    return {"frozen_primary_sha256": h_frozen, "budget_file": rel_b}


def build_primary_jobs(work_dir: Path, seeds: list[int], arms: list[str]) -> list[dict[str, Any]]:
    ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text(encoding="utf-8"))
    budget = load_budget(ROOT / "docs" / "data" / "mc_e_diagnostic_budget.json")
    if budget.get("frozen_primary_sha256") is None:
        raise RuntimeError("primary config must be frozen before building primary jobs")
    meta_over_s1, mod_scale = s1_meta_over_and_mod(budget)
    jobs = []
    for arm in arms:
        for s in seeds:
            m_ov = dict(meta_over_s1)
            if arm == "E-noLatent":
                m_ov["K_latent"] = 0
            elif "K_latent" in m_ov:
                m_ov["K_latent"] = int(meta_over_s1["K_latent"])
            cfg_dict, meta = em.d1_overrides(
                arm, seed=int(s), task_extra=dict(ladder["chosen_A_task_extra"]),
                meta_extra=dict(m_ov), diet_extra={"mod_env_scale": float(mod_scale)},
            )
            cfg_dict["params"]["rule_init_seed"] = int(s) * 1000003 + 55001
            if arm == "E-strict":
                em.validate_strict_e_cfg_dict(cfg_dict)
                flat = full_flat_paths(meta, cfg_dict)
                if diff_flat(budget["frozen_primary_flat"], flat) != {} or flat_sha256(flat) != budget["frozen_primary_sha256"]:
                    raise RuntimeError(f"E-strict job seed {s} does not equal frozen primary snapshot")
            elif arm == "E-assisted":
                assert cfg_dict["input_diet"]["mode"] == "E-assisted"
                assert list(cfg_dict["input_diet"]["allowed_groups"]) == list(STRICT_E_GROUPS) + ["pre_rate", "post_rate"]
                assert int(cfg_dict["input_diet"]["K_latent"]) == int(meta["K_latent"])
                assert cfg_dict["channels"]["mech_edge_traces"] is False and cfg_dict["plasticity"]["rule_origin"] == "E"
            elif arm == "E-noLatent":
                assert cfg_dict["input_diet"]["mode"] == "E-noLatent"
                assert int(cfg_dict["input_diet"]["K_latent"]) == 0 and int(meta["K_latent"]) == 0
                assert list(cfg_dict["input_diet"]["allowed_groups"]) == ["edge_strength", "pre_event", "post_event", "mod_env"]
                assert cfg_dict["channels"]["mech_edge_traces"] is False and cfg_dict["plasticity"]["rule_origin"] == "E"
            jobs.append(
                {
                    "arm": arm,
                    "seed": int(s),
                    "cfg_dict": cfg_dict,
                    "meta_params": meta,
                    "label": f"primary_{arm}_s{s}" if arm == "E-strict" else f"{arm}_s{s}",
                    "ckpt_path": str(work_dir / "rules" / f"{arm}_seed{s}.pt"),
                    "ladder_pass_verified": True,
                    "allow_unladdered": False,
                }
            )
    return jobs


def _verify_budget_committed_and_pushed(budget_path: Path) -> dict[str, str]:
    rel = str(budget_path.relative_to(ROOT))
    work_hash = _git_out(["hash-object", str(budget_path)])
    head_hash = _git_out(["rev-parse", f"HEAD:{rel}"])
    if work_hash != head_hash:
        raise SystemExit(f"budget file {rel} not committed in HEAD (work {work_hash} != HEAD {head_hash}); commit and push frozen budget before primary training")
    origin_hash = None
    try:
        origin_hash = _git_out(["rev-parse", f"origin/main:{rel}"])
    except subprocess.CalledProcessError:
        origin_hash = None
    if origin_hash != head_hash:
        raise SystemExit(f"budget file {rel} in origin/main ({origin_hash}) != HEAD ({head_hash}); push frozen budget before primary training")
    return {"work_blob_sha1": work_hash, "HEAD_blob_sha1": head_hash, "origin_main_blob_sha1": str(origin_hash)}


def part_train(args: argparse.Namespace, budget_path: Path, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text(encoding="utf-8"))
    shutil.copyfile(ROOT / "docs" / "data" / "mc_d1_ladder.json", work_dir / "d1_ladder.json")
    budget = load_budget(budget_path)
    if budget.get("frozen_primary_sha256") != EXPECTED_S1_SNAPSHOT_SHA256:
        raise SystemExit("budget frozen_primary_sha256 is not the D41-selected S1 hash")
    git_ver = _verify_budget_committed_and_pushed(budget_path)
    print(f"[d1 train] budget frozen & git-verified in HEAD and origin/main: {git_ver['HEAD_blob_sha1']}", flush=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else list(PRIMARY_SEEDS)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    jobs = build_primary_jobs(work_dir, seeds, arms)

    mapping_path = work_dir / "primary_budget_entry_ids.json"
    seed_to_eid: dict[str, int] = json.loads(mapping_path.read_text(encoding="utf-8")) if mapping_path.exists() else {}

    train_jobs: list[dict[str, Any]] = []
    new_e_specs: list[dict[str, Any]] = []
    new_e_jobs: list[dict[str, Any]] = []
    retry_e_eids: list[int] = []
    retry_e_specs: list[dict[str, Any]] = []
    retry_e_jobs: list[dict[str, Any]] = []

    for j in jobs:
        ck_exists = Path(j["ckpt_path"]).exists()
        if j["arm"] == "E-strict":
            spec = {
                "label": j["label"],
                "cfg_dict": j["cfg_dict"],
                "meta": j["meta_params"],
                "purpose": "preregistered_convergence",
                "ladder_verified_for_task": False,
                "pre_registration_ref": "D37/D41",
                "allowed_axis_overrides": [],
                "purpose_note": "D41 frozen S1_seg_base_wE2 primary fresh meta seed; exact frozen snapshot, allowed_axis_overrides=[]",
            }
            key = str(int(j["seed"]))
            if key not in seed_to_eid:
                if ck_exists and args.skip_existing:
                    raise SystemExit(f"checkpoint exists for unregistered E-strict seed {j['seed']} without entry mapping; refusing ambiguity")
                new_e_specs.append(spec)
                new_e_jobs.append(j)
            else:
                eid = int(seed_to_eid[key])
                if ck_exists and args.skip_existing:
                    continue
                retry_e_eids.append(eid)
                retry_e_specs.append(spec)
                retry_e_jobs.append(j)
        else:
            if ck_exists and args.skip_existing:
                continue
            train_jobs.append(j)

    if new_e_specs:
        bdoc_before = load_budget(budget_path)
        n_total_e_before = len(bdoc_before["runs"])
        if n_total_e_before + len(new_e_specs) > 20:
            raise SystemExit(f"refusing registration: total E-strict entries {n_total_e_before}+{len(new_e_specs)} would exceed 20 (D41 cap)")
        new_ids = register_e_strict_runs_batch(budget_path, new_e_specs)
        for j, eid in zip(new_e_jobs, new_ids):
            seed_to_eid[str(int(j["seed"]))] = int(eid)
            train_jobs.append(j)
        mapping_path.write_text(json.dumps(seed_to_eid, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[d1 train] registered NEW preregistered_convergence E-strict entries {new_ids} (diagnostic_search count unchanged at {diagnostic_search_count(load_budget(budget_path))})", flush=True)

    if retry_e_eids:
        retry_e_strict_entries(budget_path, retry_e_eids, retry_e_specs, reason="infrastructure_restart_same_frozen_S1_snapshot")
        train_jobs.extend(retry_e_jobs)
        print(f"[d1 train] retrying {len(retry_e_eids)} already-registered E-strict entries via hash-locked retry: {retry_e_eids}", flush=True)

    if not train_jobs:
        print("[d1 train] all requested checkpoints already exist and skipped; nothing to train", flush=True)
        return

    bdoc_now = load_budget(budget_path)
    e_seed_by_eid = {int(r["entry_id"]): int(r["seed"]) for r in bdoc_now["runs"] if r.get("seed") is not None}
    job_eid_by_pos: dict[int, int] = {}
    for idx, j in enumerate(train_jobs):
        if j["arm"] == "E-strict":
            job_eid_by_pos[idx] = int(seed_to_eid[str(int(j["seed"]))])
            assert int(e_seed_by_eid[job_eid_by_pos[idx]]) == int(j["seed"])

    t0 = time.perf_counter()
    summaries_by_idx: dict[int, dict[str, Any]] = {}
    jsonl_path = work_dir / "train_summaries.jsonl"
    ctx = make_spawn_context()
    try:
        with ctx.Pool(max(1, int(args.workers))) as pool:
            for pos, summ in zip(range(len(train_jobs)), pool.imap(em.meta_train_worker, train_jobs, chunksize=1)):
                validate_manifest(summ["manifest"])
                summaries_by_idx[pos] = summ
                with open(jsonl_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(summ, allow_nan=False) + "\n")
                print(f"[d1 train] completed {len(summaries_by_idx)}/{len(train_jobs)} arm={summ['arm']} seed={summ['seed']} wall={summ['wall_sec']:.1f}s loss_task={summ.get('final_loss_task')}", flush=True)
    except BaseException as exc:
        for pos, eid in job_eid_by_pos.items():
            if pos not in summaries_by_idx:
                complete_e_strict_run(budget_path, eid, "failed_or_aborted", {"error": str(exc)[:500], "still_counted_in_total_E_runs": True})
        raise

    for pos, eid in job_eid_by_pos.items():
        summ = summaries_by_idx.get(pos)
        if summ is None:
            ck = load_checkpoint_file(train_jobs[pos]["ckpt_path"], map_location="cpu") if Path(train_jobs[pos]["ckpt_path"]).exists() else None
            if ck is None:
                continue
            complete_e_strict_run(
                budget_path, eid, "completed_training",
                {"ckpt_path": train_jobs[pos]["ckpt_path"], "final_loss_task": ck.get("final_parts", {}).get("loss_task"), "wall_sec": ck.get("wall_sec"), "rule_frozen": ck.get("rule_frozen"), "note": "checkpoint verified present after prior run"},
            )
        else:
            complete_e_strict_run(
                budget_path, eid, "completed_training",
                {"ckpt_path": summ["ckpt_path"], "wall_sec": summ["wall_sec"], "cpu_sec": summ["cpu_sec"], "final_loss_task": summ["final_loss_task"], "final_mean_rate_hz": summ["final_mean_rate_hz"], "nonfinite_losses": summ["nonfinite_losses"], "rule_frozen": summ["rule_frozen"]},
            )

    all_sum = list(summaries_by_idx.values())
    (work_dir / "train_summary_last_run.json").write_text(json.dumps({"code_version": code_version(), "budget_git_verification": git_ver, "wall_sec": time.perf_counter() - t0, "summaries": all_sum}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[d1 train] finished training pool in {time.perf_counter() - t0:.1f}s", flush=True)


def _eval_life_dispatch(job: dict[str, Any]) -> dict[str, Any]:
    if job.get("kind") == "A_ref":
        return em.eval_arm_A_reference_worker(job["payload"])
    return em.eval_trained_seed_worker(job["payload"])


def part_eval(args: argparse.Namespace, budget_path: Path, work_dir: Path) -> None:
    ladder_path = work_dir / "d1_ladder.json"
    ladder = json.loads((ladder_path if ladder_path.exists() else (ROOT / "docs" / "data" / "mc_d1_ladder.json")).read_text(encoding="utf-8"))
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else list(PRIMARY_SEEDS)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    lp = {
        "n_life_trials": int(em.D1_LIFE_DEFAULTS["n_life_trials"]),
        "n_probe_fit_trials": int(em.D1_LIFE_DEFAULTS["n_probe_fit_trials"]),
        "n_probe_test_trials": int(em.D1_LIFE_DEFAULTS["n_probe_test_trials"]),
        "include_delay_shift_life": False,
    }
    all_jobs: list[dict[str, Any]] = []
    missing_ckpts: list[str] = []
    for arm in arms:
        for s in seeds:
            p = work_dir / "rules" / f"{arm}_seed{s}.pt"
            if p.exists():
                all_jobs.append(
                    {
                        "kind": "E_life",
                        "tag": f"{arm}:{s}",
                        "payload": {
                            "ckpt_path": str(p), "arm_label_override": arm, "life_params": lp, "num_threads": 1,
                        },
                    }
                )
            else:
                missing_ckpts.append(f"{arm}_seed{s}")
    a_ov, _ = em.d1_overrides("A", seed=0, task_extra=dict(ladder["chosen_A_task_extra"]), plast_extra={"mech_lr": float(ladder["chosen_A_mech_lr"]), "mech_mult_soft": False, "mech_tau_elig_ms": 200.0})
    if not args.skip_a:
        for s in seeds:
            all_jobs.append(
                {
                    "kind": "A_ref",
                    "tag": f"A:{s}",
                    "payload": {"seed": int(s), "cfg_dict": a_ov, "life_stream_seed_base": 60000, "life_params": lp, "num_threads": 1},
                }
            )

    recs_jsonl = work_dir / "d1_life_records.jsonl"
    done_tags: set[str] = set()
    existing_recs: list[dict[str, Any]] = []
    if recs_jsonl.exists() and args.resume_life:
        for line in recs_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            tag = f"{r.get('arm')}:{r.get('seed')}"
            done_tags.add(tag)
            existing_recs.append(r)
    elif recs_jsonl.exists() and not args.resume_life:
        recs_jsonl.unlink()

    todo_jobs = [j for j in all_jobs if j["tag"] not in done_tags]
    t0 = time.perf_counter()
    ctx = make_spawn_context()
    new_recs: list[dict[str, Any]] = []
    if todo_jobs:
        with ctx.Pool(max(1, int(args.workers))) as pool:
            for rec in pool.imap_unordered(_eval_life_dispatch, todo_jobs, chunksize=1):
                validate_manifest(rec["manifest"])
                new_recs.append(rec)
                with open(recs_jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, allow_nan=False) + "\n")
                print(f"[d1 eval] done {len(new_recs)}/{len(todo_jobs)} (total unique {len(existing_recs) + len(new_recs)}/{len(all_jobs)}) arm={rec['arm']} seed={rec['seed']} wall={rec['wall_sec']:.1f}s", flush=True)

    all_recs = list(existing_recs) + list(new_recs)
    (work_dir / "d1_life_records.json").write_text(json.dumps(all_recs, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    by_arm: dict[str, list[dict[str, Any]]] = {}
    for r in all_recs:
        by_arm.setdefault(r["arm"], []).append(r)
    arm_summaries = {}
    arm_diets = {}
    for label, recs in sorted(by_arm.items()):
        dedup = {int(r["seed"]): r for r in recs}
        ordered = [dedup[k] for k in sorted(dedup.keys())]
        arm_summaries[label] = em.summarize_arm_life_runs(ordered)
        first_ck = work_dir / "rules" / f"{label}_seed{ordered[0]['seed']}.pt"
        if first_ck.exists() and label != "A":
            ck = load_checkpoint_file(str(first_ck), map_location="cpu")
            cd = ck["cfg_dict"]
            arm_diets[label] = {
                "mode": cd["input_diet"]["mode"],
                "allowed_groups": list(cd["input_diet"]["allowed_groups"]),
                "K_latent": int(cd["input_diet"]["K_latent"]),
                "mechanism_origin": "meta_learned_functional_objective",
                "n_meta_updates": int(ck["meta_params"]["n_meta_updates"]),
                "lr": float(ck["meta_params"]["lr"]),
            }
        else:
            arm_diets[label] = {
                "mode": "mechanistic", "allowed_groups": "mechanistic local pre/post traces and eligibility (A equations)",
                "K_latent": None, "mechanism_origin": "mechanistic_teacher", "n_meta_updates": 0, "mech_lr": float(ladder["chosen_A_mech_lr"]),
            }

    meta_recs = [r for r in all_recs if r.get("base_arm", r["arm"]) != "A"]
    strict_groups = list(MicrocircuitConfig.for_arm("E-strict").input_diet.allowed_groups)
    bdoc_after = load_budget(budget_path)
    n_search = diagnostic_search_count(bdoc_after)
    n_total_e_runs = len(bdoc_after["runs"])
    if n_search > 20 or n_total_e_runs > 20:
        raise RuntimeError(f"budget exceeded: diagnostic_search={n_search}, total runs={n_total_e_runs}")

    summary = {
        "record_type": "measured_D1_official_primary_and_controls",
        "diagnostic_label": "D41_frozen_S1_primary_8seed_and_named_controls",
        "plant": {**em.D1_GRAPH},
        "task": {**em.D1_TASK, **ladder["chosen_A_task_extra"]},
        "ladder": ladder,
        "strict_diet_groups": strict_groups,
        "arm_diets": arm_diets,
        "arms": arm_summaries,
        "missing_checkpoints": missing_ckpts,
        "all_f_theta_bitwise_unchanged_during_life": bool(len(meta_recs) > 0 and all(r["f_theta_unchanged_all_life_arms"] for r in meta_recs)),
        "all_life_init_bitwise_equal": bool(all(r["life_init_bitwise_equal_all_arms"] for r in all_recs)),
        "frozen_primary_sha256": bdoc_after.get("frozen_primary_sha256"),
        "frozen_primary_label": S1_LABEL,
        "budget_accounting": {
            "diagnostic_search_count": int(n_search),
            "diagnostic_search_cap": int(bdoc_after["cap"]),
            "total_E_strict_budget_entries_all_purposes": int(n_total_e_runs),
            "within_cap_both_accountings": bool(n_search <= 20 and n_total_e_runs <= 20),
            "historical_conservative_reserve_entries": sum(1 for r in bdoc_after["runs"] if r.get("origin") != "logged_run" or int(r["entry_id"]) <= 6),
        },
        "E_strict_primary_group_existence_supported_preregistered": bool(
            arm_summaries.get("E-strict", {}).get("emergent_reward_gated_credit_assignment_supported", False)
        ),
        "E_strict_primary_above_chance_vs_no_learning": bool(
            arm_summaries.get("E-strict", {}).get("above_chance_vs_no_learning_preregistered", False)
        ),
        "verbatim_low_convergence_labels": {k: blk["low_convergence_label"] for k, blk in arm_summaries.items() if blk.get("low_convergence_label")},
        "manifests_count": len(all_recs),
        "manifests": [r["manifest"] for r in all_recs],
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "code_version": code_version(),
        "wall_time_sec": time.perf_counter() - t0,
        "wall_note": "All timing from real runs; life evaluated on frozen clones (plasticity OFF, f_theta frozen), acquisition on branch life clones from bitwise-identical life-start snapshots; no runtime f_theta updates.",
    }
    for r in all_recs:
        validate_manifest(r["manifest"])
    (work_dir / "d1_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (ROOT / "docs" / "data" / "mc_d1_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    exp_path = ROOT / "docs" / "EXPERIMENTS.md"
    existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    md_block = em.render_d1_markdown(summary)
    begin, end = "<!-- MC_D1_BEGIN -->", "<!-- MC_D1_END -->"
    if begin in existing and end in existing:
        new_txt = existing.split(begin)[0] + begin + "\n" + md_block + "\n" + end + existing.split(end)[1]
    else:
        new_txt = existing.rstrip() + "\n\n" + begin + "\n" + md_block + "\n" + end + "\n"
    exp_path.write_text(new_txt, encoding="utf-8")

    seed_to_eid: dict[str, int] = {}
    if (work_dir / "primary_budget_entry_ids.json").exists():
        seed_to_eid = json.loads((work_dir / "primary_budget_entry_ids.json").read_text(encoding="utf-8"))
    e_conv_by_seed = {
        int(x["seed"]): x for x in arm_summaries.get("E-strict", {}).get("per_seed_convergence", [])
    }
    for s, eid in seed_to_eid.items():
        bdoc_cur = load_budget(budget_path)
        entry = next((r for r in bdoc_cur["runs"] if int(r["entry_id"]) == int(eid)), None)
        prev_out = dict(entry.get("outcome") or {}) if entry else {}
        conv_info = e_conv_by_seed.get(int(s))
        prev_out["life_eval"] = {
            "summary_json": "docs/data/mc_d1_summary.json",
            "per_seed_convergence_record": conv_info,
            "f_theta_bitwise_unchanged_all_life_arms": bool(arm_summaries["E-strict"]["f_theta_unchanged_all"]),
        }
        complete_e_strict_run(budget_path, int(eid), "completed", prev_out)

    print(
        f"[d1 eval] wrote official summary; E-strict existence_supported={summary['E_strict_primary_group_existence_supported_preregistered']} "
        f"conv={arm_summaries.get('E-strict', {}).get('n_seeds_converged')}/{arm_summaries.get('E-strict', {}).get('n_seeds')} "
        f"budget search={n_search}/20 total_E_entries={n_total_e_runs}/20",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("audit_screen", "freeze", "train", "eval"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--arms", type=str, default="E-strict,E-assisted,E-noLatent")
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume-life", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--budget-file", type=str, default="docs/data/mc_e_diagnostic_budget.json")
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/d1_primary")
    args = ap.parse_args()

    budget_path = ROOT / args.budget_file
    work_dir = ROOT / args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.part == "audit_screen":
        run_audit_screen(work_dir, max(1, int(args.workers)))
    elif args.part == "freeze":
        part_freeze(budget_path, work_dir)
    elif args.part == "train":
        part_train(args, budget_path, work_dir)
    elif args.part == "eval":
        part_eval(args, budget_path, work_dir)


if __name__ == "__main__":
    main()
