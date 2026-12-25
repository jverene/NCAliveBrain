#!/usr/bin/env python3
"""D3 staged convergence runner per docs/D3_PREREGISTRATION.md.

Sub-stages reported incrementally into docs/data/mc_d3_convergence.json and EXPERIMENTS.md MC_D3
block after each completed unit. Never overwrites completed sub-stage results.

Parts:
  report_d3a        Populate D3a from docs/data/mc_d1_summary.json immediately (0 new runs).
  gates             Run one pre-registered L0/L1 gate by --gate key.
  train             Train requested meta-trained conditions on seeds 21..25 in ONE Pool.
                    Case 1 E-strict runs registered under purpose='preregistered_convergence'
                    with pre_registration_ref and declared allowed_axis_overrides after
                    pre-reg doc verified in HEAD and origin/main. Task-knob diffs require a
                    passing exact-task ladder JSON. delayed_xor trains ONLY if ladder passed.
  eval              Evaluate specified conditions on frozen clones with paired life controls
                    in ONE Pool (plus matched A reference where plant/task/noise differs), and
                    merge results incrementally into docs/data/mc_d3_convergence.json.
  size_transfer     Zero-shot frozen f_theta size transfer at N=1000 and N=4000 from N_train=256
                    (NO meta-training -> zero budget registrations; SHA-256 proof), plus L0
                    oracle accuracy and A reference at each target size, in ONE Pool.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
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
import run_mc_g1_gate as g1
from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import (
    TASK_LADDER_KNOB_PATHS,
    complete_e_strict_run,
    diff_flat,
    full_flat_paths,
    load_budget,
    register_e_strict_runs_batch,
    retry_e_strict_entries,
)
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import paired_permutation_p_one_sided
from ncalive_brain.microcircuit.pool_context import boost_self, make_spawn_context
from ncalive_brain.microcircuit.provenance import build_base_manifest, claim_scope_label, validate_manifest
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.microcircuit.tasks import create_task_for_engine, ridge_sanity_check
from ncalive_brain.rng import RngBundle

PRE_REG_PATH = "docs/D3_PREREGISTRATION.md"
SEEDS_5 = [21, 22, 23, 24, 25]
LOW_CONV_VERBATIM = "low-convergence / anecdotal — weak evidence for constraint-driven generality"
D3B_META_KEYS = ("edge_hidden_narrow", "edge_hidden_wide", "edge_layers_contrast", "substrate_laminar_slab", "graph_sparser_more_local")
D3C_META_KEYS = ("delay_plus30ms", "delayed_xor", "stochastic_release_0p7", "background_noise_plus25pct")


def _git_out(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, check=True).stdout.strip()


def verify_prereg_committed() -> dict[str, Any]:
    p = ROOT / PRE_REG_PATH
    work_h = _git_out(["hash-object", str(p)])
    head_h = _git_out(["rev-parse", f"HEAD:{PRE_REG_PATH}"])
    origin_h = _git_out(["rev-parse", f"origin/main:{PRE_REG_PATH}"])
    if work_h != head_h or origin_h != head_h:
        raise SystemExit(f"{PRE_REG_PATH} must be committed in HEAD and pushed to origin/main before D3 runs")
    return {"path": PRE_REG_PATH, "blob_sha1": head_h, "verified_in_HEAD_and_origin": True}


def _deep_merge_into(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_into(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def get_reference(budget_path: Path, case_override: int | None = None) -> dict[str, Any]:
    budget = load_budget(budget_path)
    ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text(encoding="utf-8"))
    case = case_override if case_override is not None else (1 if budget.get("frozen_primary_sha256") else 2)
    if case == 1:
        cfg21, meta21 = d1p.build_s1_snapshot(21, ladder, budget)
        ref_arm = "E-strict"
    else:
        meta_over, mod_scale = d1p.s1_meta_over_and_mod(budget)
        cfg21, meta21 = em.d1_overrides(
            "E-assisted", seed=21, task_extra=dict(ladder["chosen_A_task_extra"]),
            meta_extra=dict(meta_over), diet_extra={"mod_env_scale": float(mod_scale)},
        )
        ref_arm = "E-assisted"
    return {
        "case": case,
        "ref_arm": ref_arm,
        "base_meta": meta21,
        "base_cfg": cfg21,
        "ladder": ladder,
        "primary_dir": ROOT / "results" / "mc_experiments" / "d1_primary",
    }


def meta_trained_condition_specs(ref: dict[str, Any]) -> list[dict[str, Any]]:
    bm = ref["base_meta"]
    bc = ref["base_cfg"]
    base_lt = int(bm["edge_layers"])
    contrast_layers = 1 if base_lt != 1 else 2
    base_rd = float(bc["task"]["reward_delay_ms"])
    base_ext_e = float(bc["background"]["ext_e_hz"])
    return [
        {
            "key": "baseline", "kind": "baseline",
            "meta_extra": {}, "graph_extra": {}, "task_extra": {}, "plast_extra": {}, "bg_extra": {},
            "allowed_axes": [],
        },
        {
            "key": "edge_hidden_narrow", "sub_stage": "d3b", "kind": "meta",
            "meta_extra": {"edge_hidden": 16}, "graph_extra": {}, "task_extra": {}, "plast_extra": {}, "bg_extra": {},
            "allowed_axes": ["meta.edge_hidden", "cfg.input_diet.edge_hidden"],
        },
        {
            "key": "edge_hidden_wide", "sub_stage": "d3b", "kind": "meta",
            "meta_extra": {"edge_hidden": 64}, "graph_extra": {}, "task_extra": {}, "plast_extra": {}, "bg_extra": {},
            "allowed_axes": ["meta.edge_hidden", "cfg.input_diet.edge_hidden"],
        },
        {
            "key": "edge_layers_contrast", "sub_stage": "d3b", "kind": "meta",
            "meta_extra": {"edge_layers": int(contrast_layers)}, "graph_extra": {}, "task_extra": {}, "plast_extra": {}, "bg_extra": {},
            "allowed_axes": ["meta.edge_layers", "cfg.input_diet.edge_layers"],
        },
        {
            "key": "substrate_laminar_slab", "sub_stage": "d3b", "kind": "meta",
            "meta_extra": {}, "graph_extra": {"substrate": "v1_laminar"}, "task_extra": {}, "plast_extra": {}, "bg_extra": {},
            "allowed_axes": ["cfg.graph.substrate"], "gate_key": "laminar_slab",
        },
        {
            "key": "graph_sparser_more_local", "sub_stage": "d3b", "kind": "meta",
            "meta_extra": {}, "graph_extra": {"mean_in_degree": 16.0, "sigma_um": 80.0}, "task_extra": {}, "plast_extra": {}, "bg_extra": {},
            "allowed_axes": ["cfg.graph.mean_in_degree", "cfg.graph.sigma_um"], "gate_key": "sparser_local",
        },
        {
            "key": "delay_plus30ms", "sub_stage": "d3c", "kind": "meta",
            "meta_extra": {}, "graph_extra": {}, "task_extra": {"reward_delay_ms": base_rd + 30.0}, "plast_extra": {}, "bg_extra": {},
            "allowed_axes": ["cfg.task.reward_delay_ms", "cfg.task.cue_amplitude"], "task_ladder": True, "ladder_gate": "delay_plus30ms_ladder",
        },
        {
            "key": "delayed_xor", "sub_stage": "d3c", "kind": "meta",
            "meta_extra": {}, "graph_extra": {}, "task_extra": {"name": "delayed_xor"}, "plast_extra": {}, "bg_extra": {},
            "allowed_axes": ["cfg.task.name", "cfg.task.cue_amplitude"], "task_ladder": True, "ladder_gate": "delayed_xor_ladder",
            "requires_ladder_pass_to_train": True,
        },
        {
            "key": "stochastic_release_0p7", "sub_stage": "d3c", "kind": "meta",
            "meta_extra": {}, "graph_extra": {}, "task_extra": {}, "plast_extra": {"release_prob": 0.7}, "bg_extra": {},
            "allowed_axes": ["cfg.plasticity.release_prob"], "gate_key": "release_0p7_L0",
        },
        {
            "key": "background_noise_plus25pct", "sub_stage": "d3c", "kind": "meta",
            "meta_extra": {}, "graph_extra": {}, "task_extra": {}, "plast_extra": {}, "bg_extra": {"ext_e_hz": base_ext_e * 1.25},
            "allowed_axes": ["cfg.background.ext_e_hz"], "gate_key": "bg_plus25_L0",
        },
    ]


def sub_stage_of_key(key: str) -> str:
    if key == "baseline":
        return "shared_baseline"
    if key in D3B_META_KEYS:
        return "d3b"
    if key in D3C_META_KEYS:
        return "d3c"
    raise KeyError(key)


def get_cond_spec(ref: dict[str, Any], key: str) -> dict[str, Any]:
    for c in meta_trained_condition_specs(ref):
        if c["key"] == key:
            return c
    raise KeyError(f"unknown D3 condition {key!r}")


def build_condition_cfg_meta(ref: dict[str, Any], cspec: dict[str, Any], seed: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    m_extra = dict(ref["base_meta"])
    m_extra.update(cspec["meta_extra"])
    m_extra["num_threads_per_worker"] = 1
    t_full = {**ref["base_cfg"]["task"], **cspec["task_extra"]}
    g_full = {**ref["base_cfg"]["graph"], **cspec["graph_extra"]}
    p_full = {**ref["base_cfg"]["plasticity"], **cspec["plast_extra"]}
    d_extra = {
        "mod_env_scale": float(ref["base_cfg"]["input_diet"].get("mod_env_scale", 1.0)),
        "latent_tau_prior": str(ref["base_cfg"]["input_diet"].get("latent_tau_prior", "log_spaced")),
    }
    cfg_dict, meta = em.d1_overrides(
        ref["ref_arm"], seed=int(seed), task_extra=t_full,
        plast_extra=p_full, meta_extra=m_extra, graph_extra=g_full, diet_extra=d_extra,
    )
    if cspec["bg_extra"]:
        cfg_dict = _deep_merge_into(cfg_dict, {"background": cspec["bg_extra"]})
    cfg_dict["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    cfg_obj = MicrocircuitConfig.from_dict(cfg_dict)
    cfg_obj.validate()
    if ref["ref_arm"] == "E-strict":
        em.validate_strict_e_cfg_dict(cfg_dict)
    base_flat = full_flat_paths(ref["base_meta"], ref["base_cfg"])
    ch = diff_flat(base_flat, full_flat_paths(meta, cfg_dict))
    extra = sorted(set(ch.keys()) - set(cspec["allowed_axes"]))
    if extra:
        raise RuntimeError(f"D3 condition {cspec['key']} seed {seed} changes undeclared paths {extra} (allowed {cspec['allowed_axes']})")
    return cfg_dict, meta, ch


def condition_cfg_meta_with_ladder(ref: dict[str, Any], cs: dict[str, Any], seed: int, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    cfg_dict, meta, _ = build_condition_cfg_meta(ref, cs, seed)
    if cs.get("task_ladder"):
        lp = ladder_json_path(out_dir, str(cs["ladder_gate"]))
        if lp.exists():
            lv = json.loads(lp.read_text(encoding="utf-8"))
            tb = lv.get("task_base") or {}
            if "cue_amplitude" in tb:
                cfg_dict["task"]["cue_amplitude"] = float(tb["cue_amplitude"])
    base_flat = full_flat_paths(ref["base_meta"], ref["base_cfg"])
    ch = diff_flat(base_flat, full_flat_paths(meta, cfg_dict))
    extra = sorted(set(ch.keys()) - set(cs["allowed_axes"]))
    if extra:
        raise RuntimeError(f"D3 condition {cs['key']} seed {seed} changes undeclared paths {extra} (allowed {cs['allowed_axes']})")
    return cfg_dict, meta, ch


def baseline_ckpt_for(ref: dict[str, Any], seed: int) -> Path:
    return Path(ref["primary_dir"]) / "rules" / f"{ref['ref_arm']}_seed{seed}.pt"


def ckpt_for_condition(ref: dict[str, Any], out_dir: Path, cspec: dict[str, Any], seed: int) -> Path:
    if cspec["kind"] == "baseline":
        return baseline_ckpt_for(ref, seed)
    return out_dir / "ckpts" / f"{cspec['key']}_seed{seed}.pt"


def ladder_json_path(out_dir: Path, ladder_gate: str) -> Path:
    return out_dir / "ladders" / f"{ladder_gate}.json"


def ctx_is_e_strict(ref: dict[str, Any]) -> bool:
    return str(ref["ref_arm"]) == "E-strict" and int(ref["case"]) == 1


def cspec_needs_matched_A(cs: dict[str, Any]) -> bool:
    if cs["kind"] == "baseline":
        return True
    return bool(cs.get("graph_extra") or cs.get("task_extra") or cs.get("plast_extra") or cs.get("bg_extra"))


def default_life_params() -> dict[str, Any]:
    return {
        "n_life_trials": int(em.D1_LIFE_DEFAULTS["n_life_trials"]),
        "n_probe_fit_trials": int(em.D1_LIFE_DEFAULTS["n_probe_fit_trials"]),
        "n_probe_test_trials": int(em.D1_LIFE_DEFAULTS["n_probe_test_trials"]),
        "include_delay_shift_life": False,
    }


def verify_task_ladder_match(lv: dict[str, Any], cand_cfg: dict[str, Any]) -> bool:
    if not lv.get("ladder_pass"):
        return False
    task_base = lv.get("task_base")
    if not isinstance(task_base, dict):
        return False
    ov_lv, m_lv = em.d1_overrides("A", seed=0, task_extra=task_base)
    flat_lv = full_flat_paths(m_lv, ov_lv)
    cand_as_a = copy.deepcopy(cand_cfg)
    cand_as_a["plasticity"]["rule_origin"] = "A"
    _, m_c = em.d1_overrides("A", seed=0, task_extra=cand_cfg["task"])
    flat_c = full_flat_paths(m_c, cand_as_a)
    for p in TASK_LADDER_KNOB_PATHS:
        if p in flat_c and flat_lv.get(p) != flat_c.get(p):
            return False
    return True


# --------------------------------------------------------------------- gates


def _l0_gate_from_fresh(fl0: list[dict[str, Any]], ridge_s: dict[str, Any], n_fresh: int) -> bool:
    f_l0_accs = [r["views"]["o_preout_bins"]["target"]["accuracy"] for r in fl0]
    return bool(
        float(np.mean(f_l0_accs)) >= 0.55
        and sum(1 for r in fl0 if r["l0_pass"]) >= max(1, int(np.ceil(0.6 * n_fresh)))
        and all(r["weights_frozen_bitwise"] for r in fl0)
        and float(ridge_s["noiseless_r2"]) > 0.99
    )


def _l1_gate_from_fresh(fl1: list[dict[str, Any]], fresh_seeds: list[int]) -> tuple[bool, dict[str, Any]]:
    f_g777 = [r["probe_777"]["gain_anticip_diff_hz"] for r in fl1]
    f_gind = [r["probe_individual_heldout"]["gain_anticip_diff_hz"] for r in fl1]
    f_p777 = paired_permutation_p_one_sided(f_g777)
    ok = bool(len(fresh_seeds) >= 5 and f_p777 < 0.05 and float(np.mean(f_g777)) > 0 and float(np.mean(f_gind)) > 0 and all(r["nl_weights_untouched_bitwise"] for r in fl1))
    info = {
        "fresh_seeds": fresh_seeds,
        "l1_gain_777_mean_hz": float(np.mean(f_g777)),
        "l1_gain_ind_mean_hz": float(np.mean(f_gind)),
        "l1_perm_p_777": f_p777,
        "l1_nl_weights_untouched_all": all(r["nl_weights_untouched_bitwise"] for r in fl1),
        "l1_pl_e_rate_hz_mean": float(np.mean([r["probe_777"]["pl_mean_e_rate_hz"] for r in fl1])),
    }
    return ok, info


def _ladder_summary_from_parts(
    gate_key: str, l0_pass: bool, l1_pass: bool | None, l0_mean_acc: float, l0_n_pass: int,
    l1_info: dict[str, Any] | None, extra: dict[str, Any]
) -> dict[str, Any]:
    ladder_pass = bool(l0_pass and l1_pass) if l1_pass is not None else bool(l0_pass)
    out = {
        "gate_key": gate_key, "l0_pass": bool(l0_pass), "l1_pass": l1_pass,
        "ladder_pass": ladder_pass,
        "l0_mean_acc_target_o_preout_fresh": float(l0_mean_acc),
        "l0_n_seeds_pass_fresh": int(l0_n_pass),
        "l1_info": l1_info,
        "protocol": "Exact L0/L1 pass predicates of run_mc_emergence.run_ladder (fresh >=5 seeds, perm p<0.05 on 777 and positive mean gains on both 777/ind, weights_frozen_bitwise on L0)",
        "code_version": code_version(),
        "completed_at_unix": time.time(),
    }
    out.update(extra)
    return out


def run_task_ladder_gate(gate_key: str, base_cfg: dict[str, Any], extra_task_over: dict[str, Any], grid_cue_values: list[float], out_dir: Path, workers: int) -> dict[str, Any]:
    task_base_fixed = {**base_cfg["task"], **extra_task_over}
    task_base_fixed["readout_tonic_conductance"] = float(base_cfg["task"]["readout_tonic_conductance"])
    base_ov, _ = em.d1_overrides(
        "A", seed=0, task_extra=task_base_fixed, graph_extra=dict(base_cfg["graph"]),
        plast_extra={"mech_lr": 0.03, "mech_tau_elig_ms": 200.0, "mech_mult_soft": False, "mech_mod_source": "m_env"},
    )
    base_ov = _deep_merge_into(base_ov, {"background": dict(base_cfg.get("background", {}))})

    calib_seeds = [411, 412, 413]
    ridge_s = ridge_sanity_check()

    l0_jobs = []
    for gi, ca in enumerate(grid_cue_values):
        for s in calib_seeds:
            ov = _deep_merge_into(base_ov, {"task": {"cue_amplitude": float(ca)}})
            l0_jobs.append({"seed": s, "overrides": ov, "n_train_trials": 40, "n_test_trials": 60, "gi": gi})
    l0_raw = em.run_pool(g1.level0_worker, l0_jobs, workers, f"d3_{gate_key}_l0_calib")
    l0_sum = []
    for gi, ca in enumerate(grid_cue_values):
        rows = [l0_raw[i] for i in range(len(l0_jobs)) if l0_jobs[i]["gi"] == gi]
        l0_sum.append({"gi": gi, "cue_amplitude": float(ca), "mean_acc_target_o_preout": float(np.mean([r["views"]["o_preout_bins"]["target"]["accuracy"] for r in rows])), "n_pass": sum(1 for r in rows if r["l0_pass"])})
    best_l0 = max(l0_sum, key=lambda x: (x["n_pass"], x["mean_acc_target_o_preout"]))
    chosen_ov_full, _ = em.d1_overrides(
        "A", seed=0, task_extra={**task_base_fixed, "cue_amplitude": float(best_l0["cue_amplitude"])},
        graph_extra=dict(base_cfg["graph"]),
    )
    chosen_task_full = dict(chosen_ov_full["task"])

    l1_lrs = [0.005, 0.015, 0.03]
    l1_jobs = []
    for li, lr in enumerate(l1_lrs):
        for s in calib_seeds:
            ov = _deep_merge_into(base_ov, {"task": chosen_task_full, "plasticity": {"mech_lr": lr, "mech_tau_elig_ms": 200.0, "mech_mult_soft": False}})
            l1_jobs.append({"seed": s, "overrides": ov, "mech_lr": lr, "mech_tau_elig_ms": 200.0, "n_acq_trials": 50, "n_probe_fit_trials": 24, "n_probe_test_trials": 40, "check_ckpt": False, "li": li})
    l1_raw = em.run_pool(g1.level1_worker, l1_jobs, workers, f"d3_{gate_key}_l1_calib")
    l1_sum = []
    for li, lr in enumerate(l1_lrs):
        rows = [l1_raw[i] for i in range(len(l1_jobs)) if l1_jobs[i]["li"] == li]
        gains777 = [r["probe_777"]["gain_anticip_diff_hz"] for r in rows]
        gains_ind = [r["probe_individual_heldout"]["gain_anticip_diff_hz"] for r in rows]
        l1_sum.append({"li": li, "mech_lr": lr, "mean_gain_777": float(np.mean(gains777)), "mean_gain_ind": float(np.mean(gains_ind)), "perm_p_777": paired_permutation_p_one_sided(gains777), "pl_probe_e_rate_hz": float(np.mean([r["probe_777"]["pl_mean_e_rate_hz"] for r in rows]))})
    best_l1 = max(l1_sum, key=lambda x: (x["mean_gain_777"] + x["mean_gain_ind"], -x["mech_lr"]))

    fresh_seeds = [421, 422, 423, 424, 425, 426, 427, 428]
    fl0_jobs, fl1_jobs = [], []
    for s in fresh_seeds:
        ov = _deep_merge_into(base_ov, {"task": chosen_task_full, "plasticity": {"mech_lr": float(best_l1["mech_lr"]), "mech_tau_elig_ms": 200.0, "mech_mult_soft": False}})
        fl0_jobs.append({"seed": s, "overrides": ov, "n_train_trials": 40, "n_test_trials": 60})
        fl1_jobs.append({"seed": s, "overrides": ov, "mech_lr": float(best_l1["mech_lr"]), "mech_tau_elig_ms": 200.0, "n_acq_trials": 50, "n_probe_fit_trials": 24, "n_probe_test_trials": 40, "check_ckpt": False})
    fl0 = em.run_pool(g1.level0_worker, fl0_jobs, workers, f"d3_{gate_key}_l0_fresh")
    fl1 = em.run_pool(g1.level1_worker, fl1_jobs, workers, f"d3_{gate_key}_l1_fresh")

    l0_pass = _l0_gate_from_fresh(fl0, ridge_s, len(fresh_seeds))
    l1_pass, l1_info = _l1_gate_from_fresh(fl1, fresh_seeds)
    out = _ladder_summary_from_parts(
        gate_key, l0_pass, l1_pass, float(np.mean([r["views"]["o_preout_bins"]["target"]["accuracy"] for r in fl0])), sum(1 for r in fl0 if r["l0_pass"]),
        l1_info,
        {
            "l0_grid_calib": l0_sum, "l1_grid_calib": l1_sum,
            "chosen_A_mech_lr": float(best_l1["mech_lr"]), "task_base": chosen_task_full,
            "fresh_seeds": fresh_seeds, "ridge_sanity_noiseless_r2": float(ridge_s["noiseless_r2"]),
        },
    )
    ladder_json_path(out_dir, gate_key).parent.mkdir(parents=True, exist_ok=True)
    ladder_json_path(out_dir, gate_key).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def run_fixed_task_graph_gate(gate_key: str, a_ov: dict[str, Any], out_dir: Path, workers: int) -> dict[str, Any]:
    fresh_seeds = [421, 422, 423, 424, 425, 426, 427, 428]
    calib_seeds = [411, 412, 413]
    lrs = [0.015, 0.03]
    l1_jobs = []
    for li, lr in enumerate(lrs):
        for s in calib_seeds:
            ov = _deep_merge_into(a_ov, {"plasticity": {"mech_lr": lr, "mech_tau_elig_ms": 200.0, "mech_mult_soft": False}})
            l1_jobs.append({"seed": s, "overrides": ov, "mech_lr": lr, "mech_tau_elig_ms": 200.0, "n_acq_trials": 50, "n_probe_fit_trials": 24, "n_probe_test_trials": 40, "check_ckpt": False, "li": li})
    l1_raw = em.run_pool(g1.level1_worker, l1_jobs, workers, f"d3_{gate_key}_l1_calib")
    l1_sum = []
    for li, lr in enumerate(lrs):
        rows = [l1_raw[i] for i in range(len(l1_jobs)) if l1_jobs[i]["li"] == li]
        g777 = [r["probe_777"]["gain_anticip_diff_hz"] for r in rows]
        l1_sum.append({"li": li, "mech_lr": lr, "mean_gain_777": float(np.mean(g777))})
    best_lr = float(max(l1_sum, key=lambda x: x["mean_gain_777"])["mech_lr"])

    fl0_jobs, fl1_jobs = [], []
    for s in fresh_seeds:
        ov = _deep_merge_into(a_ov, {"plasticity": {"mech_lr": best_lr, "mech_tau_elig_ms": 200.0, "mech_mult_soft": False}})
        fl0_jobs.append({"seed": s, "overrides": ov, "n_train_trials": 40, "n_test_trials": 60})
        fl1_jobs.append({"seed": s, "overrides": ov, "mech_lr": best_lr, "mech_tau_elig_ms": 200.0, "n_acq_trials": 50, "n_probe_fit_trials": 24, "n_probe_test_trials": 40, "check_ckpt": False})
    fl0 = em.run_pool(g1.level0_worker, fl0_jobs, workers, f"d3_{gate_key}_l0_fresh")
    fl1 = em.run_pool(g1.level1_worker, fl1_jobs, workers, f"d3_{gate_key}_l1_fresh")
    ridge_s = ridge_sanity_check()
    l0_pass = _l0_gate_from_fresh(fl0, ridge_s, len(fresh_seeds))
    l1_pass, l1_info = _l1_gate_from_fresh(fl1, fresh_seeds)
    return _ladder_summary_from_parts(
        gate_key, l0_pass, l1_pass, float(np.mean([r["views"]["o_preout_bins"]["target"]["accuracy"] for r in fl0])), sum(1 for r in fl0 if r["l0_pass"]),
        l1_info, {"chosen_A_mech_lr": best_lr, "l1_grid_calib": l1_sum, "fresh_seeds": fresh_seeds, "task_unchanged_from_laddered_D1": True},
    )


def run_l0_only_noise_gate(gate_key: str, cfg_override: dict[str, Any], out_dir: Path, workers: int) -> dict[str, Any]:
    fresh_seeds = [421, 422, 423, 424, 425, 426, 427, 428]
    ov = _deep_merge_into(cfg_override, {"plasticity": {"plasticity_enabled": False}})
    jobs = [{"seed": s, "overrides": ov, "n_train_trials": 40, "n_test_trials": 60} for s in fresh_seeds]
    fl0 = em.run_pool(g1.level0_worker, jobs, workers, f"d3_{gate_key}_l0_fresh")
    ridge_s = ridge_sanity_check()
    l0_pass = _l0_gate_from_fresh(fl0, ridge_s, len(fresh_seeds))
    return _ladder_summary_from_parts(
        gate_key, l0_pass, None, float(np.mean([r["views"]["o_preout_bins"]["target"]["accuracy"] for r in fl0])), sum(1 for r in fl0 if r["l0_pass"]),
        None, {"fresh_seeds": fresh_seeds, "note": "Noise-axis L0 oracle signal gate on exact noise config; matched arm-A life reference also run in eval for L1 context."},
    )


def part_gates(args: argparse.Namespace, budget_path: Path, out_dir: Path) -> None:
    ref = get_reference(budget_path)
    gate = str(args.gate)
    workers = max(1, int(args.workers))

    if gate in ("laminar_slab", "sparser_local"):
        cond_name = "substrate_laminar_slab" if gate == "laminar_slab" else "graph_sparser_more_local"
        cs = get_cond_spec(ref, cond_name)
        a_ov, _ = em.d1_overrides(
            "A", seed=0, task_extra=dict(ref["ladder"]["chosen_A_task_extra"]), graph_extra=dict(cs["graph_extra"]),
            plast_extra={"mech_lr": ref["ladder"]["chosen_A_mech_lr"], "mech_mult_soft": False, "mech_tau_elig_ms": 200.0},
        )
        out = run_fixed_task_graph_gate(gate, a_ov, out_dir, workers)
    elif gate in ("release_0p7_L0", "bg_plus25_L0"):
        cond_name = "stochastic_release_0p7" if gate == "release_0p7_L0" else "background_noise_plus25pct"
        cs = get_cond_spec(ref, cond_name)
        cfg_o, _, _ = build_condition_cfg_meta(ref, cs, seed=0)
        out = run_l0_only_noise_gate(gate, cfg_o, out_dir, workers)
    elif gate in ("delay_plus30ms_ladder", "delayed_xor_ladder"):
        cond_name = "delay_plus30ms" if gate == "delay_plus30ms_ladder" else "delayed_xor"
        cs = get_cond_spec(ref, cond_name)
        base_cue = float(ref["base_cfg"]["task"]["cue_amplitude"])
        out = run_task_ladder_gate(gate, ref["base_cfg"], dict(cs["task_extra"]), [base_cue, base_cue * 2.0], out_dir, workers)
        if gate == "delayed_xor_ladder":
            committed_xor = ROOT / "docs" / "data" / "mc_d3_xor_ladder.json"
            committed_xor.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(f"[d3 gates] wrote committed XOR ladder JSON {committed_xor} (ladder_pass={out['ladder_pass']})", flush=True)
            if not out["ladder_pass"]:
                doc = load_agg_doc()
                doc["conditions"]["delayed_xor"] = {
                    "key": "delayed_xor", "cond_key": "delayed_xor", "sub_stage": "d3c",
                    "status": "completed_skipped_ladder_gate_failed",
                    "skipped_due_to_ladder_gate_failure": True, "uninterpretable_due_to_ladder_failure": True,
                    "arm": ref["ref_arm"], "strict_E_diet": ref["ref_arm"] == "E-strict",
                    "n_seeds": 0, "n_converged": 0, "low_convergence_label": None,
                    "ladder_gate": {"ladder_pass": False, "l0_pass": out["l0_pass"], "l1_pass": out["l1_pass"], "l0_mean_acc_target_o_preout_fresh": out["l0_mean_acc_target_o_preout_fresh"], "l1_info": out.get("l1_info")},
                    "skip_reason": "Rule 8 and D3 pre-registration: delayed_xor E meta-training is forbidden when L0 or L1 fails on DelayedXORTask; this entry records the completed negative gate outcome (0 E runs).",
                    "completed_at_unix": time.time(),
                }
                doc["sub_stages"].setdefault("d3c", {})
                _refresh_d3_sub_stage_status(doc)
                save_agg_doc(doc)
                print("[d3 gates] recorded delayed_xor skip entry in mc_d3_convergence.json due to failed XOR L0/L1 gate (no E XOR training will be allowed)", flush=True)
    else:
        raise SystemExit(f"unknown --gate {gate!r}")

    agg_p = ROOT / "docs" / "data" / "mc_d3_ladder_gates.json"
    agg = json.loads(agg_p.read_text(encoding="utf-8")) if agg_p.exists() else {"gates": {}}
    agg["gates"][gate] = out
    agg["code_version"] = code_version()
    agg_p.parent.mkdir(parents=True, exist_ok=True)
    agg_p.write_text(json.dumps(agg, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    per_gate_p = ladder_json_path(out_dir, gate)
    per_gate_p.parent.mkdir(parents=True, exist_ok=True)
    per_gate_p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[d3 gates] {gate}: ladder_pass={out['ladder_pass']} l0_pass={out['l0_pass']} l1_pass={out['l1_pass']} per-gate JSON={per_gate_p}", flush=True)


# --------------------------------------------------------------------- training


def part_train(args: argparse.Namespace, budget_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = get_reference(budget_path)
    git_ver = verify_prereg_committed()
    budget = load_budget(budget_path)
    frozen_flat = budget.get("frozen_primary_flat")
    budget_mode = ctx_is_e_strict(ref)

    cond_keys = [k.strip() for k in args.conditions.split(",") if k.strip()]
    map_p = out_dir / "d3_budget_map.json"
    bmap: dict[str, dict[str, int]] = json.loads(map_p.read_text(encoding="utf-8")) if map_p.exists() else {}

    # Single ordered list of positions -> clean parallel bookkeeping without string parsing
    jobs_to_train: list[dict[str, Any]] = []
    pos_cond_key: list[str] = []
    pos_is_new_budget: list[bool] = []
    pos_existing_eid: list[int | None] = []
    new_spec_pos_indices: list[int] = []
    new_specs: list[dict[str, Any]] = []
    retry_eids: list[int] = []
    retry_specs: list[dict[str, Any]] = []
    retry_pos_for_eid: list[int] = []

    for ck in cond_keys:
        cs = get_cond_spec(ref, ck)
        if cs["kind"] != "meta":
            raise SystemExit(f"condition {ck} is baseline (reused checkpoints) — do not pass baseline to --part train")
        lv = None
        if cs.get("task_ladder"):
            lv_p = ladder_json_path(out_dir, str(cs["ladder_gate"]))
            if not lv_p.exists():
                raise SystemExit(f"missing task ladder JSON for {ck}: {lv_p}")
            lv = json.loads(lv_p.read_text(encoding="utf-8"))
        if cs.get("requires_ladder_pass_to_train") and (lv is None or not lv.get("ladder_pass")):
            raise SystemExit(f"condition {ck} requires passing L0/L1 ladder first (rule 8) — refusing to train E on unladdered task")

        bmap.setdefault(ck, {})
        for s in SEEDS_5:
            cfg_dict, meta, ch = condition_cfg_meta_with_ladder(ref, cs, s, out_dir)
            tknobs = sorted(k for k in ch if k in TASK_LADDER_KNOB_PATHS)
            lver = bool(tknobs and lv is not None and verify_task_ladder_match(lv, cfg_dict))
            if tknobs and not lver:
                raise SystemExit(f"{ck} has task knob diffs {tknobs} but exact-task ladder verification failed")
            if lv is not None and not verify_task_ladder_match(lv, cfg_dict):
                raise SystemExit(f"task ladder for {ck} does not match candidate cfg.task")

            j = {
                "arm": ref["ref_arm"], "seed": int(s), "cfg_dict": cfg_dict, "meta_params": meta,
                "label": f"d3_{ck}_s{s}", "ckpt_path": str(out_dir / "ckpts" / f"{ck}_seed{s}.pt"),
                "ladder_pass_verified": True, "allow_unladdered": False,
            }
            spec = {
                "label": j["label"], "cfg_dict": cfg_dict, "meta": meta,
                "purpose": "preregistered_convergence" if budget_mode else "diagnostic_search",
                "ladder_verified_for_task": bool(lver),
                "pre_registration_ref": PRE_REG_PATH if budget_mode else None,
                "allowed_axis_overrides": list(cs["allowed_axes"]),
                "purpose_note": f"D3 staged convergence condition {ck} per {PRE_REG_PATH}",
            }
            key_s = str(int(s))
            ck_exists = Path(j["ckpt_path"]).exists()
            pos = len(jobs_to_train)
            jobs_to_train.append(j)
            pos_cond_key.append(ck)
            if budget_mode:
                if key_s not in bmap[ck]:
                    if ck_exists and args.skip_existing:
                        raise SystemExit(f"checkpoint exists for unregistered D3 E-strict job {ck} seed {s}; refusing ambiguous budget state")
                    pos_is_new_budget.append(True)
                    pos_existing_eid.append(None)
                    new_spec_pos_indices.append(pos)
                    new_specs.append(spec)
                else:
                    eid = int(bmap[ck][key_s])
                    if ck_exists and args.skip_existing:
                        jobs_to_train.pop()
                        pos_cond_key.pop()
                        continue
                    pos_is_new_budget.append(False)
                    pos_existing_eid.append(eid)
                    retry_eids.append(eid)
                    retry_specs.append(spec)
                    retry_pos_for_eid.append(pos)
            else:
                if ck_exists and args.skip_existing:
                    jobs_to_train.pop()
                    pos_cond_key.pop()
                    continue
                pos_is_new_budget.append(False)
                pos_existing_eid.append(None)

    if new_specs:
        new_ids = register_e_strict_runs_batch(budget_path, new_specs)
        for pos, eid in zip(new_spec_pos_indices, new_ids):
            cand_ck = pos_cond_key[pos]
            s_seed = int(jobs_to_train[pos]["seed"])
            bmap[cand_ck][str(s_seed)] = int(eid)
            pos_existing_eid[pos] = int(eid)
        map_p.write_text(json.dumps(bmap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[d3 train] registered NEW preregistered_convergence entries {new_ids} (git prereg verified={git_ver['verified_in_HEAD_and_origin']})", flush=True)

    if retry_eids:
        retry_e_strict_entries(budget_path, retry_eids, retry_specs, reason="infrastructure_restart_same_d3_condition_snapshot")
        print(f"[d3 train] hash-locked retry on {len(retry_eids)} existing entries", flush=True)

    if not jobs_to_train:
        print("[d3 train] no jobs to train (all checkpoints already present and skipped)", flush=True)
        return

    assert len(jobs_to_train) == len(pos_existing_eid) == len(pos_cond_key)
    eid_for_pos = {pos: int(eid) for pos, eid in enumerate(pos_existing_eid) if eid is not None}
    if budget_mode:
        for pos, eid in eid_for_pos.items():
            expected_eid = int(bmap[pos_cond_key[pos]][str(int(jobs_to_train[pos]["seed"]))])
            assert int(eid) == expected_eid, f"position {pos} budget entry mapping mismatch {eid} != {expected_eid}"

    done_by_pos: dict[int, dict[str, Any]] = {}
    t0 = time.perf_counter()
    ctx = make_spawn_context()
    try:
        with ctx.Pool(max(1, int(args.workers))) as pool:
            for pos, r in enumerate(pool.imap(em.meta_train_worker, jobs_to_train, chunksize=1)):
                validate_manifest(r["manifest"])
                done_by_pos[pos] = r
                with open(out_dir / "train_summaries.jsonl", "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r, allow_nan=False) + "\n")
                print(f"[d3 train] {len(done_by_pos)}/{len(jobs_to_train)} {jobs_to_train[pos]['label']} wall={r['wall_sec']:.1f}s loss_task={r['final_loss_task']}", flush=True)
    except BaseException as exc:
        for pos, eid in eid_for_pos.items():
            if pos not in done_by_pos:
                complete_e_strict_run(budget_path, eid, "failed_or_aborted", {"error": str(exc)[:500]})
        raise

    for pos, eid in eid_for_pos.items():
        r = done_by_pos.get(pos)
        if r is not None:
            complete_e_strict_run(
                budget_path, eid, "completed_training",
                {"ckpt_path": r["ckpt_path"], "wall_sec": r["wall_sec"], "final_loss_task": r["final_loss_task"], "rule_frozen": r["rule_frozen"]},
            )
    print(f"[d3 train] finished {len(jobs_to_train)} jobs in {time.perf_counter() - t0:.1f}s", flush=True)


# --------------------------------------------------------------------- eval & size transfer


def _d3_eval_dispatch(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    if job["kind"] == "E":
        return em.eval_trained_seed_worker(job["payload"])
    return em.eval_arm_A_reference_worker(job["payload"])


def load_agg_doc() -> dict[str, Any]:
    p = ROOT / "docs" / "data" / "mc_d3_convergence.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {
        "record_type": "measured_D3_staged_convergence_incremental",
        "pre_reg_path": PRE_REG_PATH,
        "verbatim_low_convergence_label": LOW_CONV_VERBATIM,
        "sub_stages": {},
        "conditions": {},
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
    }


def save_agg_doc(doc: dict[str, Any]) -> None:
    doc["last_updated_unix"] = time.time()
    doc["code_version"] = code_version()
    doc["claim_scope"] = claim_scope_label("unmatched_prediction", "algorithmic_level_only")
    p = ROOT / "docs" / "data" / "mc_d3_convergence.json"
    p.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    exp_path = ROOT / "docs" / "EXPERIMENTS.md"
    existing = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    md = render_d3_markdown(doc)
    begin, end = "<!-- MC_D3_BEGIN -->", "<!-- MC_D3_END -->"
    if begin in existing and end in existing:
        new_txt = existing.split(begin)[0] + begin + "\n" + md + "\n" + end + existing.split(end)[1]
    else:
        new_txt = existing.rstrip() + "\n\n" + begin + "\n" + md + "\n" + end + "\n"
    exp_path.write_text(new_txt, encoding="utf-8")


def part_report_d3a(budget_path: Path) -> None:
    p_d1 = ROOT / "docs" / "data" / "mc_d1_summary.json"
    if not p_d1.exists():
        raise SystemExit("docs/data/mc_d1_summary.json must exist before reporting D3a")
    d1 = json.loads(p_d1.read_text(encoding="utf-8"))
    doc = load_agg_doc()
    arms_blk = {}
    for arm_label, a in d1["arms"].items():
        frac = float(a.get("convergence_fraction", 0.0))
        arms_blk[arm_label] = {
            "arm": arm_label, "n_seeds": int(a["n_seeds"]),
            "n_converged": int(a.get("n_seeds_converged", 0)), "convergence_fraction": frac,
            "low_convergence_label": LOW_CONV_VERBATIM if frac < 0.5 else None,
            "above_chance_vs_no_learning_preregistered": bool(a["above_chance_vs_no_learning_preregistered"]),
            "emergent_reward_gated_credit_assignment_supported": bool(a["emergent_reward_gated_credit_assignment_supported"]),
            "bptt_horizon_ms": float(a["bptt_horizon_ms"]), "f_theta_unchanged_all": bool(a["f_theta_unchanged_all"]),
            "paired_vs_no_learning_777_mean_hz": float(a["paired_vs_no_learning"]["777"]["contingent"]["diff_summary"]["mean"]),
            "paired_vs_no_learning_777_perm_p": float(a["paired_vs_no_learning"]["777"]["contingent"]["permutation_p_one_sided"]),
            "summary_block": a,
        }
    doc["sub_stages"]["d3a"] = {
        "status": "completed_reported_immediately_after_D1", "completed_at_unix": time.time(),
        "case": 1 if d1.get("frozen_primary_sha256") else 2, "source_json": "docs/data/mc_d1_summary.json",
        "arms": arms_blk,
    }
    save_agg_doc(doc)
    fracs_str = {k: f"{v['n_converged']}/{v['n_seeds']}" for k, v in arms_blk.items()}
    print(f"[d3a] reported immediately into mc_d3_convergence.json and EXPERIMENTS.md: {fracs_str}", flush=True)


def _refresh_d3_sub_stage_status(doc: dict[str, Any]) -> None:
    for sub, expected_keys in (("d3b", D3B_META_KEYS), ("d3c", D3C_META_KEYS)):
        present_meta = [k for k in expected_keys if k in doc["conditions"] and str(doc["conditions"][k].get("status", "")).startswith("completed")]
        if present_meta:
            st_obj = doc["sub_stages"].get(sub, {})
            st_obj["status"] = "completed" if len(present_meta) == len(expected_keys) else "partial_incremental_report"
            st_obj["expected_meta_conditions"] = list(expected_keys)
            st_obj["completed_meta_conditions"] = sorted(present_meta)
            st_obj["last_reported_at_unix"] = time.time()
            doc["sub_stages"][sub] = st_obj


def part_eval(args: argparse.Namespace, budget_path: Path, out_dir: Path) -> None:
    ref = get_reference(budget_path)
    ldir = out_dir / "ladders"
    cond_keys = [k.strip() for k in args.conditions.split(",") if k.strip()]
    lp = default_life_params()

    jobs: list[dict[str, Any]] = []
    job_tags: list[str] = []
    for ck in cond_keys:
        cs = get_cond_spec(ref, ck)
        for s in SEEDS_5:
            p = ckpt_for_condition(ref, out_dir, cs, int(s))
            if not p.exists():
                raise SystemExit(f"missing checkpoint for {ck} seed {s}: {p} (train condition first or baseline D1 must exist)")
            jobs.append(
                {
                    "kind": "E", "tag": f"{ck}|E|{s}",
                    "payload": {
                        "ckpt_path": str(p), "arm_label_override": f"{ref['ref_arm']}|{ck}",
                        "life_params": lp, "num_threads": 1,
                    },
                }
            )
            job_tags.append(f"{ck}|E|{s}")
        if cspec_needs_matched_A(cs):
            cfg_dict, _, _ = condition_cfg_meta_with_ladder(ref, cs, 0, out_dir)
            for s in SEEDS_5:
                jobs.append(
                    {
                        "kind": "A", "tag": f"{ck}|A|{s}",
                        "payload": {"seed": int(s), "cfg_dict": copy.deepcopy(cfg_dict), "life_stream_seed_base": 61000, "life_params": lp, "num_threads": 1},
                    }
                )
                job_tags.append(f"{ck}|A|{s}")

    recs_jsonl = out_dir / "d3_eval_records.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if recs_jsonl.exists() and args.resume_eval:
        for line in recs_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                tag = obj.get("_d3_tag")
                if tag:
                    existing[tag] = obj

    todo_jobs = []
    todo_tags = []
    for j, tag in zip(jobs, job_tags):
        if tag not in existing:
            todo_jobs.append(j)
            todo_tags.append(tag)

    ctx = make_spawn_context()
    t0 = time.perf_counter()
    if todo_jobs:
        with ctx.Pool(max(1, int(args.workers))) as pool:
            for tag, rec in zip(todo_tags, pool.imap(_d3_eval_dispatch, todo_jobs, chunksize=1)):
                validate_manifest(rec["manifest"])
                rec["_d3_tag"] = tag
                existing[tag] = rec
                with open(recs_jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, allow_nan=False) + "\n")
                print(f"[d3 eval] done {tag} wall={rec['wall_sec']:.1f}s ({len(existing)}/{len(jobs)} requested tags ready)", flush=True)

    doc = load_agg_doc()
    for ck in cond_keys:
        cs = get_cond_spec(ref, ck)
        sub = sub_stage_of_key(ck)
        cond_id = f"{ck}_baseline" if ck == "baseline" else ck
        if ck == "baseline":
            sub = "d3b"  # baseline block stored explicitly under baseline_reference shared by both
            cond_id = "baseline_reference"
        e_recs = sorted([existing[f"{ck}|E|{s}"] for s in SEEDS_5 if f"{ck}|E|{s}" in existing], key=lambda r: int(r["seed"]))
        s_agg = em.summarize_arm_life_runs(e_recs)
        for r in e_recs:
            validate_manifest(r["manifest"])

        gate_info = None
        uninterpretable = False
        gate_file_key = cs.get("gate_key") or cs.get("ladder_gate")
        if gate_file_key:
            gp = ldir / f"{gate_file_key}.json"
            if not gp.exists():
                raise SystemExit(f"required ladder gate JSON missing for {ck}: {gp} (run --part gates --gate {gate_file_key} first; rule 8 forbids interpreting unladdered cells)")
            g_obj = json.loads(gp.read_text(encoding="utf-8"))
            gate_info = {k: g_obj.get(k) for k in ("gate_key", "l0_pass", "l1_pass", "ladder_pass", "l0_mean_acc_target_o_preout_fresh", "l0_n_seeds_pass_fresh", "l1_info", "note") if k in g_obj}
            if cs.get("task_ladder") or (cs.get("gate_key") and not str(cs["gate_key"]).endswith("_L0")):
                uninterpretable = not bool(g_obj.get("ladder_pass"))
            else:
                uninterpretable = not bool(g_obj.get("l0_pass"))

        a_block = None
        if cspec_needs_matched_A(cs):
            a_recs = sorted([existing[f"{ck}|A|{s}"] for s in SEEDS_5 if f"{ck}|A|{s}" in existing], key=lambda r: int(r["seed"]))
            if a_recs:
                a_block = em.summarize_arm_life_runs(a_recs)

        cfg0, _, ch = condition_cfg_meta_with_ladder(ref, cs, SEEDS_5[0], out_dir)
        frac = float(s_agg["convergence_fraction"])
        cond_entry = {
            "key": cond_id, "cond_key": ck, "sub_stage": ("d3b_baseline_ref" if ck == "baseline" else sub), "status": "completed",
            "completed_at_unix": time.time(), "arm": ref["ref_arm"], "strict_E_diet": ref["ref_arm"] == "E-strict",
            "mechanism_origin": "meta_learned_functional_objective",
            "bptt_horizon_ms": float(s_agg["bptt_horizon_ms"]),
            "input_diet": {"mode": cfg0["input_diet"]["mode"], "allowed_groups": list(cfg0["input_diet"]["allowed_groups"]), "K_latent": int(cfg0["input_diet"]["K_latent"]), "latent_tau_prior": cfg0["input_diet"].get("latent_tau_prior")},
            "seeds": [int(r["seed"]) for r in e_recs],
            "n_seeds": int(s_agg["n_seeds"]), "n_converged": int(s_agg["n_seeds_converged"]), "convergence_fraction": frac,
            "low_convergence_label": LOW_CONV_VERBATIM if frac < 0.5 else None,
            "above_chance_vs_no_learning_preregistered": bool(s_agg["above_chance_vs_no_learning_preregistered"]),
            "emergent_reward_gated_credit_assignment_supported": bool(s_agg["emergent_reward_gated_credit_assignment_supported"]),
            "f_theta_unchanged_all": bool(s_agg["f_theta_unchanged_all"]),
            "life_init_bitwise_equal_all": bool(s_agg["life_init_bitwise_equal_all"]),
            "config_flat_changes_vs_baseline": ch, "allowed_axis_overrides": list(cs["allowed_axes"]),
            "budget_purpose": "preregistered_convergence" if ctx_is_e_strict(ref) and cs["kind"] == "meta" else ("reused_D1_baseline" if cs["kind"] == "baseline" else "named_non_strict_arm"),
            "ladder_gate": gate_info, "uninterpretable_due_to_ladder_failure": bool(uninterpretable),
            "summary_block": s_agg, "A_reference_same_plant_if_run": a_block,
            "manifests": [r["manifest"] for r in e_recs],
        }
        doc["conditions"][cond_id] = cond_entry

    _refresh_d3_sub_stage_status(doc)
    save_agg_doc(doc)
    print(f"[d3 eval] merged conditions {cond_keys} incrementally into docs/data/mc_d3_convergence.json and EXPERIMENTS.md", flush=True)


def _sha256_rule_model(model_sd: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(model_sd.keys()):
        v = model_sd[k]
        if isinstance(v, torch.Tensor):
            h.update(k.encode("utf-8"))
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(k.encode("utf-8"))
            h.update(repr(v).encode("utf-8"))
    return h.hexdigest()


def _size_transfer_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    ck = load_checkpoint_file(job["ref_ckpt_path"], map_location="cpu")
    seed = int(job["seed"])
    n_target = int(job["n_target"])
    ref_cfg = MicrocircuitConfig.from_dict(ck["cfg_dict"])
    cfg_dict_t = _deep_merge_into(ck["cfg_dict"], {"graph": {"num_cells": n_target}, "seed": seed})
    cfg_t = MicrocircuitConfig.from_dict(cfg_dict_t)
    cfg_t.validate()

    eng = MicrocircuitEngine(cfg_t, B=1, device="cpu", dtype=torch.float32)
    eng.set_task(create_task_for_engine(cfg_t, eng.topo))
    rule_sd_orig = ck["life_init_engine_sd"]["rule"]
    h_expected = _sha256_rule_model(rule_sd_orig["model"])
    eng.rule.load_state_dict(rule_sd_orig)
    eng.rule.sync_tau_to_state(eng.state)
    eng.rule.set_frozen(True)
    eng.rule.training_signal = ck.get("training_signal", eng.rule.training_signal)
    h_eng_loaded = _sha256_rule_model(eng.rule.state_dict()["model"])
    rule_transfer_exact = bool(h_eng_loaded == h_expected)

    cont_seed_life = em.seed_for_c_plus(int(seed) % 2, int(seed) * 503 + 7000)
    eng.task.contingency_seed = int(cont_seed_life)
    eng.task.reversible = False
    eng.task.shuffled_reward = False
    eng.task.stream_seed = int(seed) * 1009 + int(em.D1_LIFE_DEFAULTS["life_stream_seed_offset"])
    eng.task.stream_seeds = None
    eng.task.contingency_seeds = None
    eng.task.phase_origin_tick = 0
    eng.state = MicrocircuitState(cfg_t, eng.reg, eng.topo, 1, eng.device, eng.dtype, RngBundle(int(seed) * 31337 + 999), init_tick=0)
    eng.rule.sync_tau_to_state(eng.state)
    eng.state.tick = 0
    eng.rng_bg = RngBundle(int(seed) * 31337 + 111)
    eng.rng_release = RngBundle(int(seed) * 31337 + 222)
    eng.stim_buffer = torch.zeros_like(eng.stim_buffer)
    eng.state.m_env = torch.zeros(1)
    eng.state.m_env_prev = torch.zeros(1)
    eng.state._m_env_prev_last_tick = -1
    life_init_sd = eng.state_dict()
    life_stream_seed = int(eng.task.stream_seed)

    lp = job["life_params"]
    life_arms = {}
    for mode in ("contingent", "no_learning", "shuffled_M_env", "zero_modulator"):
        life_arms[mode] = em.eval_one_life_arm(cfg_t, life_init_sd, life_stream_seed, mode, int(lp["n_life_trials"]), int(lp["n_probe_fit_trials"]), int(lp["n_probe_test_trials"]))
    f_theta_all_unch = all(v["f_theta_unchanged_during_life"] for v in life_arms.values())
    l0_acc = float(life_arms["no_learning"]["ridge_777"]["o_preout_bins"]["target"]["accuracy"])

    rec_for_summary = {
        "arm": job["arm_label"], "seed": seed, "life_arms": life_arms,
        "f_theta_unchanged_all_life_arms": f_theta_all_unch, "life_init_bitwise_equal_all_arms": True,
        "bptt_horizon_ms": float(ck["bptt_horizon_ms"]), "loss_mode": str(ck.get("meta_params", {}).get("loss_mode", "segment_rate")),
    }
    manifest = build_base_manifest(
        cfg_t, eng.rule, seed=seed, code_version=code_version(),
        comparison_type="unmatched_prediction", convergence_evidence="zero-shot size-transfer per-seed criteria in JSON",
        causal_ablation_evidence="paired no_learning, shuffled_M_env, zero_modulator from bitwise-identical target-size life-init snapshot with f_theta frozen",
        extra={
            "arm": job["arm_label"], "mechanism_origin": "meta_learned_functional_objective",
            "training_signal": ck.get("training_signal"), "bptt_horizon_ms": float(ck["bptt_horizon_ms"]),
            "zero_shot_size_transfer": True, "N_train": int(ref_cfg.graph.num_cells), "N_target": n_target,
            "rule_sha256_transferred_unchanged": rule_transfer_exact, "f_theta_frozen_during_life": f_theta_all_unch,
            "bptt_horizon_ms_note": "offline BPTT horizon of the transferred frozen f_theta (no BPTT performed at target size)",
        },
    )
    manifest = validate_manifest(manifest)
    return {
        "seed": seed, "n_target": n_target, "n_train": int(ref_cfg.graph.num_cells),
        "arm_label": job["arm_label"], "rule_transfer_sha256_equal": rule_transfer_exact,
        "f_theta_unchanged_all_life_arms": f_theta_all_unch, "l0_no_learning_ridge_target_acc": l0_acc,
        "life_arms": life_arms, "rec_for_summary": rec_for_summary, "manifest": manifest, "wall_sec": time.perf_counter() - t0,
    }


def _size_transfer_A_ref_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    cfg_d = copy.deepcopy(job["a_cfg_dict"])
    cfg_d["graph"]["num_cells"] = int(job["n_target"])
    cfg_d["seed"] = int(job["seed"])
    return em.eval_arm_A_reference_worker({"seed": int(job["seed"]), "cfg_dict": cfg_d, "life_stream_seed_base": 62000, "life_params": job["life_params"], "num_threads": 1})


def part_size_transfer(args: argparse.Namespace, budget_path: Path, out_dir: Path) -> None:
    ref = get_reference(budget_path)
    lp = default_life_params()
    jobs, a_jobs = [], []
    base_cs = get_cond_spec(ref, "baseline")
    for n_t in (1000, 4000):
        for s in SEEDS_5:
            rp = baseline_ckpt_for(ref, int(s))
            if not rp.exists():
                raise SystemExit(f"baseline checkpoint for size transfer missing: {rp}")
            jobs.append({"ref_ckpt_path": str(rp), "seed": int(s), "n_target": int(n_t), "life_params": lp, "arm_label": f"{ref['ref_arm']}|size_transfer_N{n_t}"})
            a_cd, _, _ = build_condition_cfg_meta(ref, base_cs, seed=int(s))
            a_jobs.append({"a_cfg_dict": a_cd, "seed": int(s), "n_target": int(n_t), "life_params": lp})

    ctx = make_spawn_context()
    t0 = time.perf_counter()
    st_recs: list[dict[str, Any]] = []
    with ctx.Pool(max(1, int(args.workers))) as pool:
        for i, r in enumerate(pool.imap(_size_transfer_worker, jobs, chunksize=1)):
            st_recs.append(r)
            print(f"[size transfer] {i + 1}/{len(jobs)} N={r['n_target']} seed={r['seed']} rule_exact={r['rule_transfer_sha256_equal']} wall={r['wall_sec']:.1f}s", flush=True)
        a_recs = list(pool.imap(_size_transfer_A_ref_worker, a_jobs, chunksize=1))

    doc = load_agg_doc()
    by_n: dict[str, Any] = {}
    for n_t in (1000, 4000):
        rs = [r for r in st_recs if int(r["n_target"]) == int(n_t)]
        rs = sorted(rs, key=lambda r: int(r["seed"]))
        s_agg = em.summarize_arm_life_runs([r["rec_for_summary"] for r in rs])
        n_conv = int(s_agg["n_seeds_converged"])
        frac = float(s_agg["convergence_fraction"])
        # Select A records matching this target N via aligned index (imap preserved a_jobs order)
        a_sub_exact = [a_recs[i] for i in range(len(a_jobs)) if int(a_jobs[i]["n_target"]) == int(n_t)]
        a_sub_exact = sorted(a_sub_exact, key=lambda r: int(r["seed"]))
        a_s_agg = em.summarize_arm_life_runs(a_sub_exact)
        by_n[str(n_t)] = {
            "n_target": int(n_t), "n_train": int(ref["base_cfg"]["graph"]["num_cells"]),
            "n_seeds": int(s_agg["n_seeds"]), "n_converged": n_conv, "convergence_fraction": frac,
            "low_convergence_label": LOW_CONV_VERBATIM if frac < 0.5 else None,
            "above_chance_vs_no_learning_preregistered": bool(s_agg["above_chance_vs_no_learning_preregistered"]),
            "f_theta_unchanged_all_life_arms": all(bool(r["f_theta_unchanged_all_life_arms"]) for r in rs),
            "rule_transfer_sha256_equal_all": all(bool(r["rule_transfer_sha256_equal"]) for r in rs),
            "l0_no_learning_ridge_target_acc_mean": float(np.mean([r["l0_no_learning_ridge_target_acc"] for r in rs])),
            "summary_block": s_agg, "A_reference_at_target_N_summary": a_s_agg,
            "manifests": [r["manifest"] for r in rs],
            "per_seed": [{"seed": int(r["seed"]), "l0_acc": r["l0_no_learning_ridge_target_acc"], "converged": next(x["converged"] for x in s_agg["per_seed_convergence"] if int(x["seed"]) == int(r["seed"]))} for r in rs],
        }
    doc["conditions"]["size_transfer_block"] = {
        "sub_stage": "size_transfer", "kind": "zero_shot_size_transfer_no_retraining", "status": "completed",
        "completed_at_unix": time.time(), "arm": ref["ref_arm"],
        "budget_runs_spent": 0, "budget_not_applicable_reason": "f_theta transferred frozen without meta-training; zero E-strict meta-training runs performed",
        "by_target_N": by_n,
    }
    st_d3b = doc["sub_stages"].setdefault("d3b", {})
    st_d3b["size_transfer_status"] = "completed"
    doc["sub_stages"]["d3b"] = st_d3b
    save_agg_doc(doc)
    print(f"[size transfer] done in {time.perf_counter() - t0:.1f}s -> merged into mc_d3_convergence.json", flush=True)


# --------------------------------------------------------------------- markdown


def render_d3_markdown(doc: dict[str, Any]) -> str:
    cs = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    lines = [
        "## Microcircuit D3 — Staged convergence (reported incrementally per completed sub-stage)",
        "",
        f"- Pre-registration: `{doc.get('pre_reg_path')}` (committed before D3 runs). Verbatim low-convergence label applied wherever `k/n < 0.5`: **\"{doc.get('verbatim_low_convergence_label')}\"**. `f_theta` frozen in all life evaluations and verified bitwise unchanged (`f_theta` never trained at life). Every condition states its true arm label (`E-strict` strict diet vs `E-assisted` assisted diet) and BPTT horizon.",
        f"- Last incremental update unix `{doc.get('last_updated_unix')}` (`code_version={doc.get('code_version')}`). **Claim scope:** {cs}.",
        "",
    ]
    subs = doc.get("sub_stages", {})
    if "d3a" in subs:
        a = subs["d3a"]
        lines += [
            "### D3a — Independent meta-training seeds (reported immediately after D1)",
            "",
            "| Arm | n seeds | Per-seed converged k/n | Convergence fraction | Above-chance vs no_learning | Emergent reward-gated claim supported | Paired (contingent − no_learning) Δ Hz on 777 (perm p) | BPTT horizon (ms) | Low-convergence label (verbatim if <0.5) | Claim scope |",
            "|---|---:|---:|---:|---|---|---:|---:|---|---|",
        ]
        for arm, b in a["arms"].items():
            lbl = b.get("low_convergence_label") or "—"
            lines.append(
                f"| {arm} | {b['n_seeds']} | {b['n_converged']}/{b['n_seeds']} | {b['convergence_fraction']:.3f} | {b['above_chance_vs_no_learning_preregistered']} | {b['emergent_reward_gated_credit_assignment_supported']} | "
                f"{b['paired_vs_no_learning_777_mean_hz']:+.3f} (p={b['paired_vs_no_learning_777_perm_p']:.4f}) | {b['bptt_horizon_ms']:.0f} | {lbl} | {cs} |"
            )
        lines.append("")

    for sub, title in (("d3b", "D3b — Architectures, substrates, and zero-shot size transfer"), ("d3c", "D3c — Task families, delays, and noise regimes")):
        keys_order = list(D3B_META_KEYS) if sub == "d3b" else list(D3C_META_KEYS)
        conds = [doc["conditions"][k] for k in keys_order if k in doc.get("conditions", {})]
        base_cond = doc.get("conditions", {}).get("baseline_reference")
        st_block = doc.get("conditions", {}).get("size_transfer_block") if sub == "d3b" else None
        if not conds and not st_block and base_cond is None:
            continue
        st_obj = subs.get(sub, {})
        lines += [
            f"### {title}",
            "",
            f"- Status: `{st_obj.get('status', 'partial_incremental_report')}`; meta conditions completed so far: `{st_obj.get('completed_meta_conditions', [])}`.",
            "",
            "| Condition | Arm (diet honesty) | k/n converged | Low-convergence label (if k/n<0.5) | Above-chance vs no_learning | Paired Δ vs no_learning 777 Hz (perm p) | f_theta frozen all | Ladder gate pass | Uninterpretable due to ladder fail | BPTT horizon (ms) | Claim scope |",
            "|---|---|---:|---|---|---|---|---|---|---:|---|",
        ]
        show_list = ([base_cond] if base_cond is not None else []) + conds
        for c in show_list:
            if c is None:
                continue
            if c.get("skipped_due_to_ladder_gate_failure"):
                lines.append(
                    f"| {c['cond_key']} (E not trained) | {c['arm']} | 0/0 (gate skip) | — | n/a | n/a | n/a | {c['ladder_gate'].get('ladder_pass')} | True (rule 8 gate failed) | n/a | {cs} |"
                )
                continue
            sb = c["summary_block"]
            nl = sb["paired_vs_no_learning"]["777"]["contingent"]
            lg = c.get("ladder_gate") or {}
            lg_s = str(lg.get("ladder_pass")) if lg else "n/a (baseline/task unchanged)"
            lbl = c.get("low_convergence_label") or "—"
            lines.append(
                f"| {c['cond_key']} | {c['arm']} (`{c['input_diet']['mode']}`, K={c['input_diet']['K_latent']}) | {c['n_converged']}/{c['n_seeds']} | {lbl} | "
                f"{c['above_chance_vs_no_learning_preregistered']} | {nl['diff_summary']['mean']:+.3f} (p={nl['permutation_p_one_sided']:.4f}) | {c['f_theta_unchanged_all']} | {lg_s} | {c['uninterpretable_due_to_ladder_failure']} | {c['bptt_horizon_ms']:.0f} | {cs} |"
            )
        if st_block:
            lines += [
                "",
                "#### Zero-shot size transfer (`f_theta` frozen from N_train=256, NO re-training, SHA-256 transfer exact)",
                "",
                "| Target N | k/n converged | Low-convergence label (if <0.5) | L0 no-learning ridge target acc | A reference paired gain vs nl (Hz) | f_theta unchanged all life arms | Rule SHA-256 equal all | Claim scope |",
                "|---:|---:|---|---:|---:|---|---|---|",
            ]
            for n_k in sorted(st_block["by_target_N"].keys(), key=lambda x: int(x)):
                blk = st_block["by_target_N"][n_k]
                a_sb = blk["A_reference_at_target_N_summary"]
                a_d = a_sb["paired_vs_no_learning"]["777"]["contingent"]["diff_summary"]["mean"]
                lines.append(
                    f"| {blk['n_target']} | {blk['n_converged']}/{blk['n_seeds']} | {blk.get('low_convergence_label') or '—'} | {blk['l0_no_learning_ridge_target_acc_mean']:.3f} | {a_d:+.3f} | {blk['f_theta_unchanged_all_life_arms']} | {blk['rule_transfer_sha256_equal_all']} | {cs} |"
                )
        lines.append("")
    lines += [
        "- Convergence per-seed criterion is D1 pre-registered functional + contingency-control criterion (`(contingent-no_learning)>0` on 777 and ind, `(contingent-shuffled_M_env)>0` and `(contingent-zero_modulator)>0` on 777, probe E rate `<45 Hz`). D2 `S_sel` and `scale_latent_decay` causal trace evidence are reported separately in `MC_D2` and are required alongside `k/n` before claiming a specific causal trace mechanism.",
        "- Claim ceilings: `biological_claim_ceiling='algorithmic_level_only'`, `comparison_type='unmatched_prediction'`. Even robust cross-seed/cross-condition convergence licenses only that a mechanism can arise across this class of functionally optimized artificial networks — not what biological evolution did or that any specific molecule implements a trace.",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("report_d3a", "gates", "train", "eval", "size_transfer"), required=True)
    ap.add_argument("--gate", type=str, default=None)
    ap.add_argument("--conditions", type=str, default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume-eval", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--budget-file", type=str, default="docs/data/mc_e_diagnostic_budget.json")
    args = ap.parse_args()

    budget_path = ROOT / args.budget_file
    out_dir = ROOT / "results" / "mc_experiments" / "d3"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.part == "report_d3a":
        part_report_d3a(budget_path)
    elif args.part == "gates":
        if not args.gate:
            raise SystemExit("--part gates requires --gate <key>")
        part_gates(args, budget_path, out_dir)
    elif args.part == "train":
        part_train(args, budget_path, out_dir)
    elif args.part == "eval":
        cks = [k.strip() for k in args.conditions.split(",") if k.strip()]
        if not cks:
            raise SystemExit("--part eval requires explicit --conditions list")
        part_eval(args, budget_path, out_dir)
    elif args.part == "size_transfer":
        part_size_transfer(args, budget_path, out_dir)


if __name__ == "__main__":
    main()
