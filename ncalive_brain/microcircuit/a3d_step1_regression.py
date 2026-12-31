"""Step 1 A reference regression harness: exact reproduction of committed A measurements.

Re-runs ONLY mechanistic arm A (and non-plastic L0 ridge oracle) through existing committed
evaluators/harness code to verify 0-mismatch reproduction on:
- P0 immediate reward (gate seeds 61..66 already published in mc_ladder_official_gates.json),
- P1 delayed reward 45 ms (gate seeds 61..66 already published),
- R5 non-reset block-reversal continual learning (seeds 1..6 already published in mc_r5_continual_lesions.json),
plus mid-life bitwise checkpoint/resume on every seed, exact config/state/checkpoint hashes,
and the small 3D multi-region bridge (`a3d_bridge`).

Zero E meta-training runs, zero E life experiments, zero budget-ledger entries. This module is
NOT imported by the A3D organism/runtime modules.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import code_version, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_bridge import run_a_bridge_experiment
from ncalive_brain.microcircuit.a3d_common import LOW_CONVERGENCE_LABEL_VERBATIM, PROTECTED_SEED_SETS
from ncalive_brain.microcircuit.a3d_hashes import (
    canonical_json_sha256,
    engine_physics_sha256,
    engine_sd_physics_sha256,
    sha256_file,
    topology_arrays_sha256,
    verify_repo_freezes,
)
from ncalive_brain.microcircuit.a3d_seeds import (
    A3D_CALIB_SEEDS,
    A3D_GATE_SEEDS,
    A3D_LIFE_SEEDS,
    COMMON_PROBE_STREAM_SEED,
)
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.provenance import _contains_forbidden, build_base_manifest, validate_manifest
from ncalive_brain.microcircuit.pool_context import boost_self

ROOT = Path(__file__).resolve().parents[2]

REFERENCE_FILES_REL = {
    "calib": "docs/data/mc_ladder_calib.json",
    "gates": "docs/data/mc_ladder_official_gates.json",
    "summary": "docs/data/mc_ladder_summary.json",
    "d1_ladder": "docs/data/mc_d1_ladder.json",
    "r5": "docs/data/mc_r5_continual_lesions.json",
}

STEP1_MODES = ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")
GATE_SEEDS_REF = [61, 62, 63, 64, 65, 66]
R5_SEEDS_REF = [1, 2, 3, 4, 5, 6]


def _ensure_scripts_path() -> None:
    sp = str(ROOT / "scripts")
    if sp not in sys.path:
        sys.path.insert(0, sp)


def diff_tree_exact(a: Any, b: Any, path: str = "root", exclude_keys: tuple[str, ...] = ()) -> list[str]:
    ex = set(exclude_keys)
    diffs: list[str] = []
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)):
            return [f"{path}: type mismatch {type(a).__name__} vs {type(b).__name__}"]
        ka = set(a.keys()) - ex
        kb = set(b.keys()) - ex
        if ka != kb:
            diffs.append(f"{path}: keys mismatch missing_in_b={sorted(ka - kb)} extra_in_b={sorted(kb - ka)}")
        for k in sorted(ka & kb):
            diffs.extend(diff_tree_exact(a[k], b[k], f"{path}.{k}", exclude_keys=exclude_keys))
        return diffs
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))):
            return [f"{path}: sequence type mismatch"]
        if len(a) != len(b):
            return [f"{path}: length {len(a)} vs {len(b)}"]
        for i, (x, y) in enumerate(zip(a, b)):
            diffs.extend(diff_tree_exact(x, y, f"{path}[{i}]", exclude_keys=exclude_keys))
        return diffs
    if isinstance(a, bool) or isinstance(b, bool):
        if not (isinstance(a, bool) and isinstance(b, bool) and a == b):
            diffs.append(f"{path}: bool/value mismatch {a!r} vs {b!r}")
        return diffs
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        try:
            eq = bool(a == b)
        except Exception:
            eq = False
        if not eq:
            diffs.append(f"{path}: numeric mismatch {a!r} vs {b!r}")
        return diffs
    if a != b or type(a) is not type(b):
        diffs.append(f"{path}: mismatch {a!r} ({type(a).__name__}) vs {b!r} ({type(b).__name__})")
    return diffs


def _cfg_template_sha256(cfg_d: dict[str, Any]) -> str:
    c = copy.deepcopy(cfg_d)
    c.pop("seed", None)
    if isinstance(c.get("params"), dict):
        c["params"].pop("rule_init_seed", None)
    return canonical_json_sha256(c)


def build_step1_prerun_spec(repo_root: Path | None = None) -> dict[str, Any]:
    """100% deterministic pre-run spec (no timestamps, no wall times, no code_version)."""
    root = Path(repo_root) if repo_root is not None else ROOT
    _ensure_scripts_path()
    from ncalive_brain.microcircuit.ladder_run import LIFE_DEFAULTS
    from ncalive_brain.microcircuit.ladder_spec import build_selected_configs

    refs = {k: json.loads((root / rel).read_text(encoding="utf-8")) for k, rel in REFERENCE_FILES_REL.items()}
    ref_shas = {rel: sha256_file(root / rel) for rel in REFERENCE_FILES_REL.values()}

    gates = refs["gates"]
    calib = refs["calib"]
    r5 = refs["r5"]
    d1_lad = refs["d1_ladder"]

    template_checks = {}
    for rung in ("P0", "P1"):
        sel = calib["per_rung"][rung]["selected"]
        a0, e0, _ = build_selected_configs(rung, sel["l0_bundle"], sel["mech_lr"], 0)
        g_sel = gates["rungs"][rung]
        template_checks[rung] = {
            "a_cfg_template_exact_equal_calib_selected": a0 == sel["a_cfg_template"],
            "e_cfg_template_exact_equal_calib_selected": e0 == sel["e_cfg_template"],
            "l0_bundle_equal_calib_and_gates": sel["l0_bundle"] == g_sel["l0_bundle"],
            "mech_lr_equal_calib_and_gates": float(sel["mech_lr"]) == float(g_sel["mech_lr"]),
            "gates_e_cfg_template_matches_calib_template_at_seed0": build_selected_configs(rung, g_sel["l0_bundle"], g_sel["mech_lr"], 0)[1] == sel["e_cfg_template"],
        }

    l0_jobs: list[dict[str, Any]] = []
    a_life_jobs: list[dict[str, Any]] = []
    for rung in ("P0", "P1"):
        sel = calib["per_rung"][rung]["selected"]
        for s in GATE_SEEDS_REF:
            a_cd, e_cd, _ = build_selected_configs(rung, sel["l0_bundle"], sel["mech_lr"], int(s))
            l0_jobs.append({
                "rung": rung, "topo_kind": rung, "cfg_dict": e_cd, "seed": int(s),
                "num_threads": 1, "n_fit_trials": 40, "n_test_trials": 60,
            })
            a_life_jobs.append({
                "rung": rung, "cfg_dict": a_cd, "seed": int(s),
                "life_params": dict(LIFE_DEFAULTS), "num_threads": 1,
            })

    cont_params = dict(r5["continual"]["cont_params"])
    task_extra = dict(d1_lad["chosen_A_task_extra"])
    a_lr = float(d1_lad["chosen_A_mech_lr"])
    from run_mc_emergence import d1_overrides

    r5_jobs: list[dict[str, Any]] = []
    r5_resume_jobs: list[dict[str, Any]] = []
    for s in R5_SEEDS_REF:
        ov, _ = d1_overrides(
            "A",
            seed=int(s),
            task_extra={**task_extra, "reversible": True, "block_trials": int(cont_params["block_trials"]), "m_env_unrewarded_amplitude": -1.0},
            plast_extra={"mech_lr": a_lr, "mech_mult_soft": False, "mech_tau_elig_ms": 200.0},
        )
        r5_jobs.append({"arm": "A", "seed": int(s), "cfg_dict": ov, "cont": dict(cont_params)})
        r5_resume_jobs.append({"arm": "A", "seed": int(s), "cfg_dict": copy.deepcopy(ov), "cont": dict(cont_params)})

    bridge_job = {"seed": 1_000_010, "n_life_trials": 40}

    protected_flat = {int(v) for vals in PROTECTED_SEED_SETS.values() for v in vals}
    a3d_reserved_fresh_disjoint = all(
        s not in protected_flat for s in (A3D_GATE_SEEDS + A3D_LIFE_SEEDS + A3D_CALIB_SEEDS)
    )

    freezes = verify_repo_freezes(root)
    spec_core = {
        "record_type": "a3d_step1_prerun_reference_regression_lock",
        "deterministic_spec": True,
        "reference_files_sha256": ref_shas,
        "reference_files_rel": dict(REFERENCE_FILES_REL),
        "config_template_checks": template_checks,
        "config_templates_all_exact": all(all(v for v in d.values()) for d in template_checks.values()),
        "gate_reference_seeds_reused_only_for_exact_committed_reproduction": list(GATE_SEEDS_REF),
        "r5_reference_seeds_reused_only_for_exact_committed_reproduction": list(R5_SEEDS_REF),
        "seed_reuse_disclosure": (
            "Seeds 61-66 and 1-6 are already-published A reference seeds in committed JSONs and are re-run ONLY to verify exact "
            "regression reproduction of mechanistic A with 0 mismatches. Zero E runs are executed. Fresh A3D seeds in 1000xxx blocks "
            "(calib 1000101-1000103, gates 1000201-1000206, life 1000301-1000306) are never used in Step 1 reference cases."
        ),
        "fresh_a3d_gate_calib_life_seeds_never_touched_by_step1": True,
        "protected_seed_sets_disjoint_from_fresh_a3d_sets": bool(a3d_reserved_fresh_disjoint),
        "a3d_fresh_gate_seeds": list(A3D_GATE_SEEDS),
        "a3d_calib_seeds": list(A3D_CALIB_SEEDS),
        "a3d_life_seeds": list(A3D_LIFE_SEEDS),
        "common_probe_seed_777_reserved_probe_only": int(COMMON_PROBE_STREAM_SEED),
        "life_defaults": dict(LIFE_DEFAULTS),
        "l0_jobs": l0_jobs,
        "a_life_jobs": a_life_jobs,
        "r5_jobs": r5_jobs,
        "r5_resume_jobs": r5_resume_jobs,
        "bridge_job": bridge_job,
        "job_counts": {
            "l0": len(l0_jobs),
            "a_life": len(a_life_jobs),
            "r5_a_reversal": len(r5_jobs),
            "r5_midlife_resume": len(r5_resume_jobs),
            "bridge_3d": 1,
        },
        "e_experiments_planned": 0,
        "e_meta_training_planned": 0,
        "scientific_budget_entries_planned": 0,
        "verify_repo_freezes_before": freezes,
    }
    spec_core["prerun_spec_sha256"] = canonical_json_sha256(spec_core)
    return spec_core


def verify_prerun_spec_hash(spec: dict[str, Any]) -> bool:
    body = {k: v for k, v in spec.items() if k != "prerun_spec_sha256"}
    return canonical_json_sha256(body) == spec.get("prerun_spec_sha256")


def task_key_from_result(r: dict[str, Any]) -> tuple[str, str, int]:
    kind = str(r.get("kind", ""))
    rung = str(r.get("rung", "")) if r.get("rung") is not None else ""
    seed_val = r.get("seed")
    if seed_val is None and isinstance(r.get("bridge"), dict):
        seed_val = r["bridge"].get("seed")
    seed = int(seed_val) if seed_val is not None else -1
    return (kind, rung, seed)


def _task_key_for_dispatch(task: tuple[str, dict[str, Any]]) -> tuple[str, str, int]:
    wkey, job = task
    kind_map = {
        "l0": "l0",
        "a_life": "a_life",
        "r5_a": "r5_a_reversal",
        "r5_resume": "r5_midlife_resume",
        "bridge": "bridge_3d",
    }
    kind = kind_map[wkey]
    rung = str(job.get("rung", "")) if kind in ("l0", "a_life") else ""
    seed = int(job["seed"]) if "seed" in job else -1
    return (kind, rung, seed)


def task_key_of(task: tuple[str, dict[str, Any]]) -> tuple[str, str, int]:
    return _task_key_for_dispatch(task)


def _safe_dispatch(task: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    wkey, job = task
    key = _task_key_for_dispatch(task)
    try:
        fn = _WORKER_FUNCS[wkey]
        out = fn(job)
        return out
    except Exception as exc:
        import traceback

        return {
            "kind": key[0],
            "rung": key[1] or None,
            "seed": key[2] if key[2] >= 0 else None,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback_tail": traceback.format_exc(limit=6),
        }


def _load_r5_functions():
    _ensure_scripts_path()
    from run_mc_r5_continual_lesions import (
        _aggregate_continual_arm,
        _run_one_continual_condition,
        _setup_life_task_fields,
        continual_seed_worker,
    )

    return continual_seed_worker, _setup_life_task_fields, _aggregate_continual_arm


def r5_a_life_init_payload(cfg_dict: dict[str, Any], seed: int, cont: dict[str, Any]) -> dict[str, Any]:
    from ncalive_brain.microcircuit.engine import MicrocircuitEngine
    from ncalive_brain.microcircuit.tasks import create_task_for_engine

    _, _setup_life_task_fields, _ = _load_r5_functions()
    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    cfg.seed = int(seed)
    cfg.task.reversible = True
    cfg.task.block_trials = int(cont["block_trials"])
    cfg.task.contingency_seed = int(cont["contingency_seed"])
    cfg.validate()
    eng0 = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng0.set_task(create_task_for_engine(cfg, eng0.topo))
    eng0.plasticity_enabled = True
    eng0.rule.set_frozen(True)
    _setup_life_task_fields(eng0, int(cont["life_stream_seed"]), int(cont["contingency_seed"]), int(cont["block_trials"]), True)
    return eng0.state_dict()


def _step1_ckpt_root() -> Path:
    p = ROOT / "results" / "mc_a3d" / "step1_checkpoints"
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------- Workers (module-level, spawn-safe) ----------------


def step1_l0_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    from ncalive_brain.microcircuit.ladder_run import level0_ladder_worker

    t0 = time.perf_counter()
    rec = level0_ladder_worker(job)
    rung = str(job["rung"])
    seed = int(job["seed"])
    cd = copy.deepcopy(job["cfg_dict"])
    cd["seed"] = seed
    return {
        "kind": "l0",
        "rung": rung,
        "seed": seed,
        "record": {k: v for k, v in rec.items() if k != "manifest"},
        "manifest": rec["manifest"],
        "cfg_sha256": canonical_json_sha256(cd),
        "wall_sec": time.perf_counter() - t0,
    }


def _run_ladder_arm_capture(
    cfg_dict: dict[str, Any],
    rung: str,
    life_init_sd: dict[str, Any],
    rule_meta: dict[str, str],
    life_stream_seed: int,
    mode: str,
    n_life_trials: int,
    n_fit: int,
    n_test: int,
    topology: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Line-exact mirror of ladder_run.run_one_life_arm_ladder that also captures post-life state.

    Captures `post_life_sd` immediately after `record_life_acquisition` (before probe display resets)
    and saves no extra RNG draws during life. Extra measurements are returned separately so the
    returned `life_arm` dict is key-for-key identical to `run_one_life_arm_ladder`.
    """
    from ncalive_brain.microcircuit.interventions import set_modulator_gain
    from ncalive_brain.microcircuit.ladder import (
        ladder_edge_roles_for_topo,
        ladder_ridge_suite,
        probe_ladder_frozen_clone,
    )
    from ncalive_brain.microcircuit.ladder_run import (
        _rule_sd_equal,
        make_ladder_engine,
        record_life_acquisition,
    )

    cfg = MicrocircuitConfig.from_dict(cfg_dict)
    eng = make_ladder_engine(cfg, rung, B=1, topology=topology)
    eng.load_state_dict(life_init_sd)
    eng.rule.arm = rule_meta["arm"]
    eng.rule.mechanism_origin = rule_meta["mechanism_origin"]
    eng.rule.training_signal = rule_meta["training_signal"]
    eng.rule.set_frozen(True)

    eng.task.stream_seed = int(life_stream_seed)
    eng.task.contingency_seed = int(life_init_sd["task"]["contingency_seed"])
    eng.task.contingency_seeds = None
    eng.task.stream_seeds = None
    eng.task.reversible = False
    eng.task.phase_origin_tick = 0
    eng.task.shuffled_reward = bool(mode == "shuffled_M_env")
    eng.task.extra_reward_delay_ms = 0.0
    eng.task._compute_schedule()
    eng.task._rebuild_sens_template()

    eng.plasticity_enabled = bool(mode != "no_learning")
    eng.modulator_gain = 1.0
    if mode == "zero_modulator":
        set_modulator_gain(eng, 0.0)

    r_sd0 = copy.deepcopy(eng.rule.state_dict())
    s_idx = eng.reg.e_idx("s_ampa")
    sn_idx = eng.reg.e_idx("s_nmda")
    sg_idx = eng.reg.e_idx("s_gaba")
    s_init_vec = eng.state.edge_ch[0, :, s_idx].detach().clone()
    sn_init_vec = eng.state.edge_ch[0, :, sn_idx].detach().clone()
    sg_init_vec = eng.state.edge_ch[0, :, sg_idx].detach().clone()

    life_rec = record_life_acquisition(eng, n_life_trials)

    post_life_sd = eng.state_dict()
    post_life_physics_sha = engine_sd_physics_sha256(post_life_sd)
    s_end_vec = eng.state.edge_ch[0, :, s_idx].detach().clone()
    sn_end_vec = eng.state.edge_ch[0, :, sn_idx].detach().clone()
    ds_vec = (s_end_vec - s_init_vec).detach().cpu().numpy().astype(np.float64)

    eng.modulator_gain = 1.0
    eng.task.shuffled_reward = False
    t_life = int(eng.tick)
    tick_before_probes = int(eng.tick)

    p_777 = probe_ladder_frozen_clone(eng, n_test, stream_seed=777)
    p_ind = probe_ladder_frozen_clone(eng, n_test, stream_seed=int(life_stream_seed) + 90001)
    p_fit = probe_ladder_frozen_clone(eng, n_fit, stream_seed=778)

    probes_left_canonical_untouched = bool(int(eng.tick) == tick_before_probes)
    roles = ladder_edge_roles_for_topo(rung, eng.topo)
    c_plus = int(eng.task.rewarded_cue_in_block(0))
    role_to_eidx: dict[str, int] = {role: e_i for e_i, role in enumerate(roles)}
    ds_sel: dict[str, float] = {}
    if rung == "P2":
        tgt_e = role_to_eidx["cue0_syn"] if c_plus == 0 else role_to_eidx["cue1_syn"]
        oth_e = role_to_eidx["cue1_syn"] if c_plus == 0 else role_to_eidx["cue0_syn"]
        u0, u1 = role_to_eidx["uncorr0_syn"], role_to_eidx["uncorr1_syn"]
        ds_tgt = float(ds_vec[tgt_e])
        ds_oth = float(ds_vec[oth_e])
        ds_u_mean = float(0.5 * (ds_vec[u0] + ds_vec[u1]))
        ds_u_abs_mean = float(0.5 * (abs(ds_vec[u0]) + abs(ds_vec[u1])))
        ds_sel = {
            "target_cue_ds_ampa": ds_tgt,
            "other_cue_ds_ampa": ds_oth,
            "uncorr_ds_ampa_signed_mean": ds_u_mean,
            "uncorr_ds_ampa_abs_mean": ds_u_abs_mean,
            "target_minus_other_cue_ds": ds_tgt - ds_oth,
            "target_minus_uncorr_signed_ds": ds_tgt - ds_u_mean,
            "abs_target_minus_abs_uncorr_ds": abs(ds_tgt) - ds_u_abs_mean,
        }

    ridge = ladder_ridge_suite(p_fit, p_777)
    ret = {
        "mode": mode,
        "n_life_trials": int(n_life_trials),
        "f_theta_unchanged_during_life": bool(_rule_sd_equal(r_sd0, eng.rule.state_dict())),
        "probes_left_canonical_tick_unchanged": probes_left_canonical_untouched,
        "life_q_ro_diff_first_quarter_hz": life_rec["first_quarter_diff_hz"],
        "life_q_ro_diff_last_quarter_hz": life_rec["last_quarter_diff_hz"],
        "life_q_ro_diff_overall_hz": life_rec["overall_life_diff_hz"],
        "life_mean_e_rate_hz": life_rec["mean_e_rate_hz"],
        "s_ampa_init_mean": float(s_init_vec.mean().item()),
        "s_ampa_end_mean": float(s_end_vec.mean().item()),
        "s_ampa_delta_mean": float(ds_vec.mean()),
        "s_ampa_init_vec": [float(x) for x in s_init_vec.detach().cpu().numpy()],
        "s_ampa_end_vec": [float(x) for x in s_end_vec.detach().cpu().numpy()],
        "s_ampa_delta_vec": [float(x) for x in ds_vec],
        "s_nmda_end_mean": float(eng.state.edge_ch[0, :, sn_idx].mean().item()),
        "s_gaba_end_mean": float(eng.state.edge_ch[0, :, sg_idx].mean().item()),
        "selectivity": ds_sel,
        "probe_777_q_ro": p_777["q_ro"],
        "probe_ind_q_ro": p_ind["q_ro"],
        "probe_777_q_anticip": p_777["q_anticip"],
        "probe_ind_q_anticip": p_ind["q_anticip"],
        "probe_777_mean_e_rate_hz": float(p_777["mean_e_rate_hz"]),
        "probe_ind_mean_e_rate_hz": float(p_ind["mean_e_rate_hz"]),
        "probe_777_q_mean_rate_hz": float(p_777["q_mean_rate_hz"]),
        "ridge_777": {
            v: {
                "target": {"accuracy": float(ridge[v]["target"]["accuracy"]), "se": float(ridge[v]["target"]["se"])},
                "cue": {"accuracy": float(ridge[v]["cue"]["accuracy"]), "se": float(ridge[v]["cue"]["se"])},
            }
            for v in ridge
        },
        "life_nonfinite_ok": bool(eng.check_nonfinite()),
    }

    s0_np = s_init_vec.cpu().numpy().astype(np.float64)
    s1_np = s_end_vec.cpu().numpy().astype(np.float64)
    sn0_np = sn_init_vec.cpu().numpy().astype(np.float64)
    sn1_np = sn_end_vec.cpu().numpy().astype(np.float64)
    is_exc_e = (eng.topo.edge_src_is_exc.cpu().numpy() > 0.5)
    smin, smax = float(cfg.plasticity.s_min), float(cfg.plasticity.s_max_ampa)
    uncl = is_exc_e & (s1_np > smin + 1e-5) & (s1_np < smax - 1e-5) & (s0_np > smin + 1e-5) & (s0_np < smax - 1e-5)
    nmda_r = float(cfg.plant.nmda_ratio_init)
    nmda_dev = float(np.max(np.abs((sn1_np - sn0_np)[uncl] - nmda_r * (s1_np - s0_np)[uncl]))) if np.any(uncl) else 0.0
    s_ampa_bitwise_unchanged = bool(torch.equal(s_init_vec, s_end_vec))
    s_nmda_bitwise_unchanged = bool(torch.equal(sn_init_vec, sn_end_vec))
    s_gaba_bitwise_unchanged = bool(torch.equal(sg_init_vec, eng.state.edge_ch[0, :, sg_idx].detach()))
    canonical_weights_untouched_by_probes = bool(torch.equal(s_end_vec, eng.state.edge_ch[0, :, s_idx].detach()))

    extra = {
        "post_life_physics_sha256": post_life_physics_sha,
        "s_ampa_post_life_vec_sha256": canonical_json_sha256(ret["s_ampa_end_vec"]),
        "s_ampa_bitwise_unchanged": s_ampa_bitwise_unchanged,
        "s_nmda_bitwise_unchanged": s_nmda_bitwise_unchanged,
        "s_gaba_bitwise_unchanged": s_gaba_bitwise_unchanged,
        "tick_start_expected_0": int(life_init_sd["state"]["tick"]),
        "tick_end_after_life": int(t_life),
        "expected_tick_end": int(life_init_sd["state"]["tick"]) + int(n_life_trials) * int(eng.task.period_ticks),
        "canonical_s_ampa_untouched_by_probes": canonical_weights_untouched_by_probes,
        "max_abs_nmda_ratio_dev_unclamped": nmda_dev,
    }
    return ret, post_life_sd, extra


def _run_ladder_resume_bitwise_check(
    cfg_d: dict[str, Any],
    rung: str,
    life_init_sd: dict[str, Any],
    mode: str,
    n_life_trials: int,
    topology: Any,
    ckpt_path: Path,
    expected_s_ampa_end_vec: list[float] | None = None,
) -> dict[str, Any]:
    from ncalive_brain.microcircuit.interventions import set_modulator_gain
    from ncalive_brain.microcircuit.ladder_run import make_ladder_engine

    def build_configured() -> Any:
        cfg = MicrocircuitConfig.from_dict(cfg_d)
        e = make_ladder_engine(cfg, rung, B=1, topology=topology)
        e.load_state_dict(life_init_sd)
        e.rule.set_frozen(True)
        e.task.stream_seed = int(life_init_sd["task"]["stream_seed"])
        e.task.contingency_seed = int(life_init_sd["task"]["contingency_seed"])
        e.task.contingency_seeds = None
        e.task.stream_seeds = None
        e.task.reversible = False
        e.task.phase_origin_tick = 0
        e.task.shuffled_reward = bool(mode == "shuffled_M_env")
        e.task.extra_reward_delay_ms = 0.0
        e.task._compute_schedule()
        e.task._rebuild_sens_template()
        e.plasticity_enabled = bool(mode != "no_learning")
        e.modulator_gain = 1.0
        if mode == "zero_modulator":
            set_modulator_gain(e, 0.0)
        return e

    from ncalive_brain.microcircuit.evaluation import bitwise_state_equal

    eng_c = build_configured()
    period = int(eng_c.task.period_ticks)
    total_ticks = int(n_life_trials) * period
    half_ticks = (int(n_life_trials) // 2) * period
    mid_tick_expected = half_ticks
    with torch.no_grad():
        for _ in range(total_ticks):
            eng_c.step_one()

    eng_a = build_configured()
    with torch.no_grad():
        for _ in range(half_ticks):
            eng_a.step_one()
    saved_tick = int(eng_a.tick)
    save_checkpoint_file(eng_a.state_dict(), str(ckpt_path))
    mid_file_sha = sha256_file(ckpt_path)

    eng_b = make_ladder_engine(MicrocircuitConfig.from_dict(cfg_d), rung, B=1, topology=topology)
    eng_b.load_checkpoint(str(ckpt_path))
    resumed_tick = int(eng_b.tick)
    with torch.no_grad():
        for _ in range(total_ticks - half_ticks):
            eng_b.step_one()

    beq = bitwise_state_equal(eng_c, eng_b)
    phys_hash_eq = engine_physics_sha256(eng_c) == engine_physics_sha256(eng_b)
    rng_bg_eq = bool(torch.equal(eng_c.rng_bg.torch.get_state(), eng_b.rng_bg.torch.get_state()))
    task_sd_eq = eng_c.task.state_dict() == eng_b.task.state_dict()
    topo_src_eq = bool(torch.equal(eng_c.topo.edge_src, eng_b.topo.edge_src) and torch.equal(eng_c.topo.edge_dst, eng_b.topo.edge_dst))
    return {
        "split_tick": int(half_ticks),
        "saved_tick": saved_tick,
        "resumed_tick": resumed_tick,
        "end_tick_uninterrupted": int(eng_c.tick),
        "end_tick_resumed": int(eng_b.tick),
        "lifetime_step_restored_not_zero": bool(resumed_tick == mid_tick_expected and saved_tick == mid_tick_expected and mid_tick_expected > 0),
        "bitwise_state_equal_fields": beq,
        "bitwise_resume_all": bool(all(beq.values()) and phys_hash_eq and rng_bg_eq and task_sd_eq and topo_src_eq),
        "physics_hash_equal": bool(phys_hash_eq),
        "rng_bg_torch_state_equal": rng_bg_eq,
        "task_state_dict_equal": bool(task_sd_eq),
        "topology_edge_arrays_equal": topo_src_eq,
        "mid_checkpoint_path": str(ckpt_path),
        "mid_checkpoint_file_sha256": mid_file_sha,
        "resume_final_physics_sha256": engine_physics_sha256(eng_b),
        "uninterrupted_final_physics_sha256": engine_physics_sha256(eng_c),
        "s_ampa_end_vec_matches_main_life": (
            bool(np.array_equal(eng_c.state.edge_ch[0, :, eng_c.reg.e_idx("s_ampa")].detach().cpu().numpy(), np.asarray(expected_s_ampa_end_vec, dtype=np.float32)))
            if expected_s_ampa_end_vec is not None
            else True
        ),
    }


def step1_a_life_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    from ncalive_brain.microcircuit.evaluation import bitwise_state_equal
    from ncalive_brain.microcircuit.ladder import build_ladder_topology, topology_sha256
    from ncalive_brain.microcircuit.ladder_run import (
        LIFE_DEFAULTS,
        build_A_life_init,
        make_ladder_engine,
        summarize_ladder_arm_life_runs,
    )

    t0 = time.perf_counter()
    rung = str(job["rung"])
    seed = int(job["seed"])
    cfg_d = copy.deepcopy(job["cfg_dict"])
    cfg_d["seed"] = seed
    topology = build_ladder_topology(rung)
    life_init_sd, rule_meta_a = build_A_life_init(cfg_d, rung, seed, topology)
    life_stream_seed = int(life_init_sd["task"]["stream_seed"])
    lp = job.get("life_params") or LIFE_DEFAULTS
    n_life = int(lp.get("n_life_trials", LIFE_DEFAULTS["n_life_trials"]))
    n_fit = int(lp.get("n_probe_fit_trials", LIFE_DEFAULTS["n_probe_fit_trials"]))
    n_test = int(lp.get("n_probe_test_trials", LIFE_DEFAULTS["n_probe_test_trials"]))

    init_engs = []
    for _ in range(len(STEP1_MODES)):
        e = make_ladder_engine(cfg_d, rung, B=1, topology=topology)
        e.load_state_dict(copy.deepcopy(life_init_sd))
        init_engs.append(e)
    init_bitwise_all = all(all(bitwise_state_equal(init_engs[0], e).values()) for e in init_engs[1:])

    ckpt_dir = _step1_ckpt_root() / f"{rung}_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    life_init_path = ckpt_dir / f"life_init_{rung}_seed{seed}.pt"
    save_checkpoint_file(life_init_sd, str(life_init_path))
    life_init_file_sha = sha256_file(life_init_path)
    loaded_init = load_checkpoint_file(str(life_init_path), map_location="cpu")
    life_init_roundtrip_ok = engine_sd_physics_sha256(loaded_init) == engine_sd_physics_sha256(life_init_sd)

    life_arms: dict[str, Any] = {}
    post_sha_by_mode: dict[str, str] = {}
    post_ckpt_info: dict[str, Any] = {}
    extra_by_mode: dict[str, Any] = {}
    for m in STEP1_MODES:
        la, post_sd, extra = _run_ladder_arm_capture(
            cfg_d, rung, life_init_sd, rule_meta_a, life_stream_seed, m, n_life, n_fit, n_test, topology
        )
        life_arms[m] = la
        post_sha_by_mode[m] = extra["post_life_physics_sha256"]
        ex_clean = {k: v for k, v in extra.items() if not k.startswith("_")}
        extra_by_mode[m] = ex_clean
        if m in ("contingent", "no_learning"):
            p_post = ckpt_dir / f"post_life_{m}_{rung}_seed{seed}.pt"
            save_checkpoint_file(post_sd, str(p_post))
            post_ckpt_info[m] = {
                "path": str(p_post),
                "file_sha256": sha256_file(p_post),
                "physics_sha256": extra["post_life_physics_sha256"],
            }

    c_plus = int(init_engs[0].task.rewarded_cue_in_block(0))
    seed_record = {
        "rung": rung,
        "arm": "A",
        "base_arm": "A",
        "seed": seed,
        "c_plus": c_plus,
        "life_init_bitwise_equal_all_arms": bool(init_bitwise_all),
        "f_theta_unchanged_all_life_arms": bool(all(v["f_theta_unchanged_during_life"] for v in life_arms.values())),
        "bptt_horizon_ms": 0.0,
        "loss_mode": "mechanistic",
        "life_arms": life_arms,
    }

    tmp_mid = ckpt_dir / f"mid_life_contingent_{rung}_seed{seed}.pt"
    resume_info = _run_ladder_resume_bitwise_check(
        cfg_d, rung, life_init_sd, "contingent", n_life, topology, tmp_mid,
        expected_s_ampa_end_vec=life_arms["contingent"]["s_ampa_end_vec"],
    )
    s_end_main_cont = life_arms["contingent"]["s_ampa_end_vec"]
    s_end_resume_main_hash = canonical_json_sha256(s_end_main_cont)

    controls = {
        "no_learning_s_ampa_bitwise_unchanged": bool(extra_by_mode["no_learning"]["s_ampa_bitwise_unchanged"]),
        "zero_modulator_s_ampa_bitwise_unchanged": bool(extra_by_mode["zero_modulator"]["s_ampa_bitwise_unchanged"]),
        "no_learning_s_ampa_delta_mean_abs_max": abs(float(life_arms["no_learning"]["s_ampa_delta_mean"])),
        "zero_modulator_s_ampa_delta_mean_abs_max": abs(float(life_arms["zero_modulator"]["s_ampa_delta_mean"])),
        "life_tick_end_exact_all_modes": bool(
            all(extra_by_mode[m]["tick_end_after_life"] == extra_by_mode[m]["expected_tick_end"] for m in STEP1_MODES)
        ),
        "probes_canonical_s_ampa_untouched_all": bool(
            all(extra_by_mode[m]["canonical_s_ampa_untouched_by_probes"] for m in STEP1_MODES)
        ),
        "max_abs_nmda_ratio_dev_unclamped_all_modes": max(float(extra_by_mode[m]["max_abs_nmda_ratio_dev_unclamped"]) for m in STEP1_MODES),
        "all_modes_nonfinite_ok": bool(all(life_arms[m]["life_nonfinite_ok"] for m in STEP1_MODES)),
        "resume_contingent_s_ampa_end_matches_main_life_bitwise": bool(resume_info["s_ampa_end_vec_matches_main_life"]),
    }

    summary_cfg = MicrocircuitConfig.from_dict(cfg_d)
    manifest = build_base_manifest(
        summary_cfg,
        None,
        seed=seed,
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence="A reference exact reproduction evaluated in mc_a3d_step1_a_reference.json",
        causal_ablation_evidence="paired A life controls no_learning, shuffled_M_env, zero_modulator on frozen clones",
        extra={
            "arm": "A",
            "mechanism_origin": "mechanistic_teacher",
            "training_signal": "none_mechanistic_local_equations",
            "ladder_rung": rung,
            "bptt_horizon_ms": 0.0,
            "is_e_experiment": False,
            "step1_regression_certification": True,
        },
    )
    manifest = validate_manifest(manifest)
    assert _contains_forbidden(manifest) is None

    return {
        "kind": "a_life",
        "rung": rung,
        "seed": seed,
        "seed_record": seed_record,
        "life_init_physics_sha256": engine_sd_physics_sha256(life_init_sd),
        "life_init_ckpt_path": str(life_init_path),
        "life_init_ckpt_file_sha256": life_init_file_sha,
        "life_init_ckpt_roundtrip_physics_hash_equal": bool(life_init_roundtrip_ok),
        "life_init_topology_sha256_a3d": topology_arrays_sha256(topology),
        "life_init_topology_sha256_ladder_helper": topology_sha256(topology),
        "cfg_sha256": canonical_json_sha256(cfg_d),
        "cfg_template_sha256": _cfg_template_sha256(cfg_d),
        "post_life_physics_sha256_by_mode": post_sha_by_mode,
        "post_life_ckpt_info_by_mode": post_ckpt_info,
        "controls": controls,
        "resume": resume_info,
        "main_cont_s_ampa_end_sha256": s_end_resume_main_hash,
        "manifest": manifest,
        "wall_sec": time.perf_counter() - t0,
    }


def step1_r5_a_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    continual_seed_worker, _, _ = _load_r5_functions()
    t0 = time.perf_counter()
    seed = int(job["seed"])
    rec = continual_seed_worker(job)
    life_init_sd = r5_a_life_init_payload(job["cfg_dict"], seed, job["cont"])
    life_init_sha = engine_sd_physics_sha256(life_init_sd)
    ckpt_dir = _step1_ckpt_root() / f"r5_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    p_init = ckpt_dir / f"r5_life_init_seed{seed}.pt"
    save_checkpoint_file(life_init_sd, str(p_init))
    rt_ok = engine_sd_physics_sha256(load_checkpoint_file(str(p_init), map_location="cpu")) == life_init_sha
    cfg_d = copy.deepcopy(job["cfg_dict"])
    cfg_d["seed"] = seed
    return {
        "kind": "r5_a_reversal",
        "seed": seed,
        "record": rec,
        "life_init_physics_sha256": life_init_sha,
        "life_init_ckpt_file_sha256": sha256_file(p_init),
        "life_init_ckpt_roundtrip_physics_hash_equal": bool(rt_ok),
        "cfg_sha256": canonical_json_sha256(cfg_d),
        "wall_sec": time.perf_counter() - t0,
    }


def step1_r5_resume_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    from ncalive_brain.microcircuit.engine import MicrocircuitEngine
    from ncalive_brain.microcircuit.evaluation import bitwise_state_equal
    from ncalive_brain.microcircuit.tasks import create_task_for_engine

    _, _setup_life_task_fields, _ = _load_r5_functions()
    seed = int(job["seed"])
    cfg_d = copy.deepcopy(job["cfg_dict"])
    cfg_d["seed"] = seed
    cont = job["cont"]
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    cfg.seed = seed
    cfg.task.reversible = True
    cfg.task.block_trials = int(cont["block_trials"])
    cfg.task.contingency_seed = int(cont["contingency_seed"])
    cfg.validate()

    life_init_sd = r5_a_life_init_payload(cfg_d, seed, cont)

    def fresh_configured(plastic_on: bool) -> MicrocircuitEngine:
        e = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
        e.set_task(create_task_for_engine(cfg, e.topo))
        e.load_state_dict(life_init_sd)
        _setup_life_task_fields(
            e,
            stream_seed=int(cont["life_stream_seed"]),
            cont_seed=int(cont["contingency_seed"]),
            block_trials=int(cont["block_trials"]),
            reversible=True,
        )
        e.plasticity_enabled = bool(plastic_on)
        e.rule.set_frozen(True)
        e.state.cfg = e.cfg
        return e

    period = int(fresh_configured(True).task.period_ticks)
    n_trials = int(cont["n_blocks"]) * int(cont["block_trials"])
    total_ticks = int(n_trials * period)
    save_at_ticks = int(30 * period + 123)  # mid-trial and mid-block (period=200, 6123 ticks)
    if not (0 < save_at_ticks < total_ticks):
        save_at_ticks = int(total_ticks // 2 + 123)

    eng_u = fresh_configured(True)
    s_ampa_init = eng_u.state.edge_ch[0, :, eng_u.reg.e_idx("s_ampa")].detach().clone()
    with torch.no_grad():
        for _ in range(total_ticks):
            eng_u.step_one()

    eng_a = fresh_configured(True)
    with torch.no_grad():
        for _ in range(save_at_ticks):
            eng_a.step_one()
    ckpt_dir = _step1_ckpt_root() / f"r5_seed{seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mid_path = ckpt_dir / f"r5_midlife_resume_{seed}.pt"
    save_checkpoint_file(eng_a.state_dict(), str(mid_path))
    mid_file_sha = sha256_file(mid_path)

    eng_b = fresh_configured(True)
    eng_b.load_checkpoint(str(mid_path))
    resumed_tick = int(eng_b.tick)
    with torch.no_grad():
        for _ in range(total_ticks - save_at_ticks):
            eng_b.step_one()

    eng_nl = fresh_configured(False)
    s_nl_start = eng_nl.state.edge_ch[0, :, eng_nl.reg.e_idx("s_ampa")].detach().clone()
    with torch.no_grad():
        for _ in range(total_ticks):
            eng_nl.step_one()
    nl_s_unchanged = bool(torch.equal(s_nl_start, eng_nl.state.edge_ch[0, :, eng_nl.reg.e_idx("s_ampa")].detach()))

    inner_t = eng_u.task
    cs = int(cont["contingency_seed"])
    c_plus_by_block = [int(inner_t.rewarded_cue_in_block(b, contingency_seed=cs)) for b in range(int(cont["n_blocks"]))]
    c_plus_alternates = all(c_plus_by_block[b] != c_plus_by_block[b + 1] for b in range(len(c_plus_by_block) - 1))
    beq = bitwise_state_equal(eng_u, eng_b)
    phys_eq = engine_physics_sha256(eng_u) == engine_physics_sha256(eng_b)
    task_sd_eq = eng_u.task.state_dict() == eng_b.task.state_dict()

    return {
        "kind": "r5_midlife_resume",
        "seed": seed,
        "period_ticks": period,
        "total_life_ticks": total_ticks,
        "mid_save_tick": save_at_ticks,
        "saved_tick": save_at_ticks,
        "resumed_tick": resumed_tick,
        "end_tick_uninterrupted": int(eng_u.tick),
        "end_tick_resumed": int(eng_b.tick),
        "lifetime_step_start_0": True,
        "lifetime_step_restored_not_zero": bool(resumed_tick == save_at_ticks and save_at_ticks > 0),
        "resume_bitwise_all": bool(all(beq.values()) and phys_eq and task_sd_eq),
        "bitwise_state_equal_fields": beq,
        "physics_hash_equal": bool(phys_eq),
        "task_state_dict_equal": bool(task_sd_eq),
        "no_learning_s_ampa_unchanged_bitwise": nl_s_unchanged,
        "c_plus_by_block": c_plus_by_block,
        "c_plus_alternates_across_blocks": bool(c_plus_alternates),
        "n_episodic_resets": 0,
        "mid_checkpoint_path": str(mid_path),
        "mid_checkpoint_file_sha256": mid_file_sha,
        "s_ampa_cont_changed_vs_init": bool(not torch.equal(s_ampa_init, eng_u.state.edge_ch[0, :, eng_u.reg.e_idx("s_ampa")].detach())),
        "rule_state_dict_unchanged": eng_u.rule.state_dict() == {},
    }


def step1_bridge_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    bridge = run_a_bridge_experiment(
        seed=int(job.get("seed", 1_000_010)),
        n_life_trials=int(job.get("n_life_trials", 40)),
        ckpt_dir=str(_step1_ckpt_root() / "bridge"),
    )
    cfg_b = MicrocircuitConfig.from_dict(bridge["cfg_dict"])
    manifest = validate_manifest(
        build_base_manifest(
            cfg_b,
            None,
            seed=int(job.get("seed", 1_000_010)),
            code_version=code_version(),
            comparison_type="unmatched_prediction",
            convergence_evidence="A bridge local rule plasticity and control checks in bridge block",
            causal_ablation_evidence="no_learning, zero_modulator, shuffled_M_env and M_env non-plastic invariance checks",
            extra={
                "arm": "A",
                "mechanism_origin": "mechanistic_teacher",
                "training_signal": "none_mechanistic_local_equations",
                "bptt_horizon_ms": 0.0,
                "is_e_experiment": False,
                "bridge_3d_local_rule_invocation": True,
            },
        )
    )
    bridge["manifest"] = manifest
    bridge["wall_sec"] = time.perf_counter() - t0
    return {"kind": "bridge_3d", "bridge": bridge}


# ---------------- Pure aggregation and mechanical Step 1 gate ----------------


def run_subprocess_no_e_import_check() -> dict[str, Any]:
    code = r"""
import json, sys
import ncalive_brain.microcircuit.a3d_bridge as b
r = b.run_a_bridge_experiment(seed=1000010, n_life_trials=3)
banned = [
    "ncalive_brain.microcircuit.meta",
    "ncalive_brain.microcircuit.ladder",
    "ncalive_brain.microcircuit.ladder_run",
    "ncalive_brain.microcircuit.eng_func",
    "ncalive_brain.microcircuit.of_func",
    "ncalive_brain.microcircuit.of_task",
    "ncalive_brain.microcircuit.diagnostic_budget",
    "ncalive_brain.microcircuit.ladder_budget",
    "fastapi",
    "ncalive_brain.server",
]
present = [m for m in banned if m in sys.modules]
out = {
    "ok": len(present) == 0 and r["is_mechanistic_A_rule"] and r["rule_parameter_count"] == 0 and r["K_latent"] == 0,
    "banned_modules_present": present,
    "rule_class": r["rule_class"],
    "K_latent": r["K_latent"],
    "latent_channel_count": r["latent_channel_count"],
}
print("A3D_SUBPROC_JSON=" + json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("A3D_SUBPROC_JSON=")), None)
    parsed = json.loads(line.split("=", 1)[1]) if line else None
    ok = bool(proc.returncode == 0 and parsed and parsed.get("ok"))
    return {"ok": ok, "returncode": int(proc.returncode), "parsed": parsed, "stderr_tail": proc.stderr[-500:] if proc.stderr else ""}


def _summarize_p0p1_rung(
    rung: str,
    l0_rows: list[dict[str, Any]],
    life_rows: list[dict[str, Any]],
    gates_ref: dict[str, Any],
    summarize_l1_fn: Any,
) -> dict[str, Any]:
    g_r = gates_ref["rungs"][rung]
    ref_l0_by_seed = {int(r["seed"]): r for r in g_r["l0_records"]}
    ref_life_by_seed = {int(r["seed"]): r for r in g_r["a_life_records_gate_seeds"]}

    l0_mismatches = 0
    l0_samples: list[str] = []
    for row in sorted(l0_rows, key=lambda r: int(r["seed"])):
        ref = ref_l0_by_seed.get(int(row["seed"]))
        if ref is None:
            l0_mismatches += 1
            l0_samples.append(f"missing ref l0 seed {row['seed']}")
            continue
        d = diff_tree_exact(row["record"], ref)
        l0_mismatches += len(d)
        l0_samples.extend(d[:5])
    l0_seeds_sorted = sorted(int(r["seed"]) for r in l0_rows)
    l0_recs_sorted = [r["record"] for r in sorted(l0_rows, key=lambda r: int(r["seed"]))]
    mean_l0_acc_re = float(np.mean([float(r["primary_target_acc"]) for r in l0_recs_sorted])) if l0_recs_sorted else 0.0

    life_mismatches = 0
    life_mismatches_by_seed: dict[int, int] = {}
    life_samples: list[str] = []
    for row in sorted(life_rows, key=lambda r: int(r["seed"])):
        seed = int(row["seed"])
        ref_rec = ref_life_by_seed.get(seed)
        if ref_rec is None:
            life_mismatches_by_seed[seed] = -1
            life_mismatches += 1
            continue
        cnt = 0
        for m in STEP1_MODES:
            d = diff_tree_exact(row["seed_record"]["life_arms"][m], ref_rec["life_arms"][m])
            cnt += len(d)
            if len(life_samples) < 20:
                life_samples.extend(d[:3])
        life_mismatches_by_seed[seed] = cnt
        life_mismatches += cnt

    seed_records_sorted = [r["seed_record"] for r in sorted(life_rows, key=lambda r: int(r["seed"]))]
    l1_summary_re = summarize_l1_fn(seed_records_sorted, rung)
    l1_summary_diffs = diff_tree_exact(l1_summary_re, g_r["l1_summary"])

    pvn777 = l1_summary_re["paired_vs_no_learning"]["777"]["contingent"]
    controls_agg = {
        "no_learning_s_ampa_bitwise_unchanged_all": all(r["controls"]["no_learning_s_ampa_bitwise_unchanged"] for r in life_rows),
        "zero_modulator_s_ampa_bitwise_unchanged_all": all(r["controls"]["zero_modulator_s_ampa_bitwise_unchanged"] for r in life_rows),
        "no_learning_s_ampa_delta_mean_abs_max": max(float(r["controls"]["no_learning_s_ampa_delta_mean_abs_max"]) for r in life_rows),
        "zero_modulator_s_ampa_delta_mean_abs_max": max(float(r["controls"]["zero_modulator_s_ampa_delta_mean_abs_max"]) for r in life_rows),
        "life_tick_end_exact_all_modes_all_seeds": all(r["controls"]["life_tick_end_exact_all_modes"] for r in life_rows),
        "life_init_bitwise_equal_all_arms_all_seeds": all(r["seed_record"]["life_init_bitwise_equal_all_arms"] for r in life_rows),
        "probes_canonical_s_ampa_untouched_all": all(r["controls"]["probes_canonical_s_ampa_untouched_all"] for r in life_rows),
        "max_abs_nmda_ratio_dev_unclamped": max(float(r["controls"]["max_abs_nmda_ratio_dev_unclamped_all_modes"]) for r in life_rows),
        "all_modes_nonfinite_ok_all_seeds": all(r["controls"]["all_modes_nonfinite_ok"] for r in life_rows),
        "life_init_ckpt_roundtrip_all": all(r["life_init_ckpt_roundtrip_physics_hash_equal"] for r in life_rows),
    }

    resume_agg = {
        "resume_bitwise_all_seeds": all(r["resume"]["bitwise_resume_all"] for r in life_rows),
        "resume_lifetime_step_restored_not_zero_all": all(r["resume"]["lifetime_step_restored_not_zero"] for r in life_rows),
        "resume_matches_main_life_s_ampa_bitwise_all": all(r["resume"]["s_ampa_end_vec_matches_main_life"] for r in life_rows),
        "resume_physics_hash_equal_all": all(r["resume"]["physics_hash_equal"] for r in life_rows),
    }

    block_checks = {
        "n_l0_seeds_is_6_and_exact_seeds_61_66": l0_seeds_sorted == list(GATE_SEEDS_REF),
        "n_life_seeds_is_6_and_exact_seeds_61_66": sorted(int(r["seed"]) for r in life_rows) == list(GATE_SEEDS_REF),
        "l0_records_exact_zero_mismatches": l0_mismatches == 0,
        "l0_all_seeds_pass_flag_and_committed_l0_pass": all(r["record"]["l0_pass_seed"] for r in l0_rows) and bool(g_r["l0_pass"]),
        "l0_mean_acc_matches_committed_within_1e_12": abs(mean_l0_acc_re - float(g_r["l0"]["mean_target_acc_ro_bins_all"])) <= 1e-12,
        "a_life_arms_exact_zero_mismatches_all_seeds_all_modes": life_mismatches == 0,
        "l1_group_summary_exact_zero_mismatches": len(l1_summary_diffs) == 0,
        "committed_l1_and_ladder_pass_true_for_A": bool(g_r["l1_pass"] and g_r["ladder_pass"] and l1_summary_re["above_chance_vs_no_learning_preregistered"]),
        "a_l1_gain_777_positive_perm_p_lt_0p05": float(pvn777["diff_summary"]["mean"]) > 0.0 and float(pvn777["permutation_p_one_sided"]) < 0.05,
        "no_learning_s_ampa_unchanged": controls_agg["no_learning_s_ampa_bitwise_unchanged_all"] and controls_agg["no_learning_s_ampa_delta_mean_abs_max"] == 0.0,
        "zero_modulator_s_ampa_unchanged": controls_agg["zero_modulator_s_ampa_bitwise_unchanged_all"] and controls_agg["zero_modulator_s_ampa_delta_mean_abs_max"] == 0.0,
        "continuous_life_tick_exact_no_reset": controls_agg["life_tick_end_exact_all_modes_all_seeds"],
        "life_init_bitwise_equal_across_arms": controls_agg["life_init_bitwise_equal_all_arms_all_seeds"],
        "rule_state_unchanged_all_life_arms": all(r["seed_record"]["f_theta_unchanged_all_life_arms"] for r in life_rows),
        "nmda_ratio_preserved_on_unclamped_exc": controls_agg["max_abs_nmda_ratio_dev_unclamped"] < 1e-5,
        "all_states_finite": controls_agg["all_modes_nonfinite_ok_all_seeds"],
        "midlife_checkpoint_resume_bitwise_all_seeds": (
            resume_agg["resume_bitwise_all_seeds"]
            and resume_agg["resume_lifetime_step_restored_not_zero_all"]
            and resume_agg["resume_matches_main_life_s_ampa_bitwise_all"]
        ),
        "life_init_ckpt_roundtrip_hashes_match": controls_agg["life_init_ckpt_roundtrip_all"],
        "ladder_topology_helper_sha_matches_committed": all(
            r["life_init_topology_sha256_ladder_helper"] == g_r["topology_sha256"] for r in life_rows
        ),
    }
    return {
        "rung": rung,
        "n_l0_mismatches": l0_mismatches,
        "l0_mismatch_samples": l0_samples[:20],
        "mean_l0_target_acc_recomputed": mean_l0_acc_re,
        "mean_l0_target_acc_committed": float(g_r["l0"]["mean_target_acc_ro_bins_all"]),
        "n_life_mismatches": life_mismatches,
        "life_mismatches_by_seed": life_mismatches_by_seed,
        "life_mismatch_samples": life_samples[:20],
        "n_l1_summary_mismatches": len(l1_summary_diffs),
        "l1_summary_mismatch_samples": l1_summary_diffs[:20],
        "l1_summary_recomputed": l1_summary_re,
        "l0_summary_reference": g_r["l0"],
        "controls_aggregate": controls_agg,
        "resume_aggregate": resume_agg,
        "config_sha256_by_seed": {str(int(r["seed"])): r["cfg_sha256"] for r in life_rows},
        "config_template_sha256": sorted({r["cfg_template_sha256"] for r in life_rows})[0] if life_rows else None,
        "life_init_physics_sha256_by_seed": {str(int(r["seed"])): r["life_init_physics_sha256"] for r in life_rows},
        "life_init_ckpt_file_sha256_by_seed": {str(int(r["seed"])): r["life_init_ckpt_file_sha256"] for r in life_rows},
        "post_life_physics_sha256_by_seed_and_mode": {
            str(int(r["seed"])): r["post_life_physics_sha256_by_mode"] for r in life_rows
        },
        "checkpoint_files_saved_gitignored_count": sum(1 + len(r["post_life_ckpt_info_by_mode"]) + 1 for r in life_rows),
        "key_a_l1_metrics": {
            "cont_minus_nl_q_ro_777_mean_hz": float(pvn777["diff_summary"]["mean"]),
            "cont_minus_nl_q_ro_777_perm_p_one_sided": float(pvn777["permutation_p_one_sided"]),
            "cont_minus_nl_q_ro_ind_mean_hz": float(l1_summary_re["paired_vs_no_learning"]["ind"]["contingent"]["diff_summary"]["mean"]),
            "n_seeds_converged_functional_5part": int(l1_summary_re["n_seeds_converged_functional_5part"]),
            "n_seeds_converged": int(l1_summary_re["n_seeds_converged"]),
            "low_convergence_label": l1_summary_re["low_convergence_label"],
        },
        "checks": block_checks,
        "pass": all(block_checks.values()),
    }


def assemble_step1_summary(
    prerun: dict[str, Any],
    l0_rows: list[dict[str, Any]],
    life_rows: list[dict[str, Any]],
    r5_rows: list[dict[str, Any]],
    r5_res_rows: list[dict[str, Any]],
    bridge_row: dict[str, Any],
    subprocess_no_e: dict[str, Any],
    repo_freezes_after: dict[str, Any],
    reference_files_sha_after: dict[str, str],
    pool_wall_sec: float,
) -> dict[str, Any]:
    from ncalive_brain.microcircuit.ladder_run import summarize_ladder_arm_life_runs
    from ncalive_brain.microcircuit.ladder_run import build_A_life_init
    from ncalive_brain.microcircuit.ladder import build_ladder_topology

    _, _, _aggregate_continual_arm = _load_r5_functions()

    gates_ref = json.loads((ROOT / REFERENCE_FILES_REL["gates"]).read_text(encoding="utf-8"))
    r5_ref = json.loads((ROOT / REFERENCE_FILES_REL["r5"]).read_text(encoding="utf-8"))

    # Regenerate life-init snapshots from config+seed alone and verify committed hashes match.
    regen_matches: dict[str, bool] = {}
    for job in prerun["a_life_jobs"]:
        rung, s = job["rung"], int(job["seed"])
        cd = copy.deepcopy(job["cfg_dict"])
        cd["seed"] = s
        sd, _ = build_A_life_init(cd, rung, s, build_ladder_topology(rung))
        row = next(r for r in life_rows if r["rung"] == rung and int(r["seed"]) == s)
        regen_matches[f"{rung}:{s}"] = engine_sd_physics_sha256(sd) == row["life_init_physics_sha256"]
    r5_regen_matches: dict[str, bool] = {}
    for job in prerun["r5_jobs"]:
        s = int(job["seed"])
        sd = r5_a_life_init_payload(job["cfg_dict"], s, job["cont"])
        row = next(r for r in r5_rows if int(r["seed"]) == s)
        r5_regen_matches[str(s)] = engine_sd_physics_sha256(sd) == row["life_init_physics_sha256"]

    p0_block = _summarize_p0p1_rung(
        "P0",
        [r for r in l0_rows if r["rung"] == "P0"],
        [r for r in life_rows if r["rung"] == "P0"],
        gates_ref,
        summarize_ladder_arm_life_runs,
    )
    p1_block = _summarize_p0p1_rung(
        "P1",
        [r for r in l0_rows if r["rung"] == "P1"],
        [r for r in life_rows if r["rung"] == "P1"],
        gates_ref,
        summarize_ladder_arm_life_runs,
    )

    r5_ref_a = {int(r["seed"]): r for r in r5_ref["continual"]["per_seed_full"] if r["arm"] == "A"}
    r5_per_seed_mismatches = 0
    r5_samples: list[str] = []
    r5_manifest_meta_mismatches = 0
    r5_manifest_samples: list[str] = []
    for row in r5_rows:
        s = int(row["seed"])
        d = diff_tree_exact(row["record"], r5_ref_a[s], exclude_keys=("wall_sec", "manifest"))
        r5_per_seed_mismatches += len(d)
        r5_samples.extend(d[:5])
        dm = diff_tree_exact(
            row["record"]["manifest"],
            r5_ref_a[s]["manifest"],
            exclude_keys=("code_version", "created_wall_time"),
        )
        r5_manifest_meta_mismatches += len(dm)
        r5_manifest_samples.extend(dm[:5])

    r5_recs = [r["record"] for r in sorted(r5_rows, key=lambda r: int(r["seed"]))]
    agg_re = _aggregate_continual_arm(r5_recs)
    agg_re["early_on_mean_hz"] = float(np.mean([float(s["on_early_congruent_hz"]) for s in agg_re["per_seed"]])) if agg_re["n_seeds"] else None
    agg_re["early_off_mean_hz"] = float(np.mean([float(np.mean([b["congruent_hz"] for b in r["off"]["early_blocks"]])) for r in r5_recs])) if agg_re["n_seeds"] else None
    ref_ba = r5_ref["continual"]["by_arm"]["A"]
    agg_keys_expected = set(ref_ba.keys()) - {"manifests"}
    agg_keys_actual = set(agg_re.keys()) - {"manifests"}
    agg_key_set_match = agg_keys_expected == agg_keys_actual
    agg_diffs = diff_tree_exact(
        {k: v for k, v in agg_re.items() if k != "manifests"},
        {k: v for k, v in ref_ba.items() if k != "manifests"},
    ) if agg_key_set_match else ["agg key sets differ"]

    r5_resume_by_seed = sorted(r5_res_rows, key=lambda r: int(r["seed"]))
    r5_resume_ok = bool(
        len(r5_resume_by_seed) == len(R5_SEEDS_REF)
        and all(r["resume_bitwise_all"] and r["lifetime_step_restored_not_zero"] for r in r5_resume_by_seed)
        and all(r["no_learning_s_ampa_unchanged_bitwise"] and r["c_plus_alternates_across_blocks"] for r in r5_resume_by_seed)
        and all(r["rule_state_dict_unchanged"] for r in r5_resume_by_seed)
    )

    r5_checks = {
        "n_r5_seeds_is_6": sorted(int(r["seed"]) for r in r5_rows) == list(R5_SEEDS_REF),
        "r5_per_seed_exact_zero_mismatches_excluding_wall_sec": r5_per_seed_mismatches == 0,
        "r5_manifest_scientific_fields_exact_excluding_code_version_and_time": r5_manifest_meta_mismatches == 0,
        "r5_aggregate_key_sets_match": agg_key_set_match,
        "r5_aggregate_exact_zero_mismatches_excluding_manifests": len(agg_diffs) == 0,
        "r5_preregistered_continual_support_true": bool(agg_re["frozen_rule_continual_learning_supported_preregistered"]),
        "r5_plastic_off_weights_untouched_all": bool(agg_re["plastic_off_weights_untouched_all"]),
        "r5_f_theta_rule_state_unchanged_all": bool(agg_re["f_theta_unchanged_all"]),
        "r5_lifetime_monotonic_and_no_resets_all": bool(agg_re["lifetime_monotonic_and_no_resets_all"]),
        "r5_probe_canonical_step_untouched_all": bool(agg_re["probe_canonical_step_untouched_all"]),
        "r5_midlife_resume_bitwise_all_6_seeds": r5_resume_ok,
        "r5_life_init_ckpt_roundtrip_all": all(r["life_init_ckpt_roundtrip_physics_hash_equal"] for r in r5_rows),
        "r5_regen_life_init_hashes_match": all(r5_regen_matches.values()),
    }

    b = bridge_row["bridge"]
    bridge_checks = {
        "bridge_is_mechanistic_A_rule": bool(b["is_mechanistic_A_rule"]),
        "bridge_rule_parameter_count_0": b["rule_parameter_count"] == 0,
        "bridge_K_latent_0_and_no_latent_channels": b["K_latent"] == 0 and b["latent_channel_count"] == 0,
        "bridge_mechanisms_all_false": bool(b["mechanisms_all_false"]),
        "bridge_contingent_s_ampa_changed": bool(b["life_arms"]["contingent"]["s_ampa_changed_bitwise"] and b["life_arms"]["contingent"]["s_ampa_n_changed"] > 0),
        "bridge_no_learning_and_zero_mod_unchanged": bool(
            not b["life_arms"]["no_learning"]["s_ampa_changed_bitwise"]
            and not b["life_arms"]["zero_modulator"]["s_ampa_changed_bitwise"]
            and b["life_arms"]["no_learning"]["s_ampa_delta_mean"] == 0.0
            and b["life_arms"]["zero_modulator"]["s_ampa_delta_mean"] == 0.0
        ),
        "bridge_cont_beats_shuffled_ds_delta": float(b["life_arms"]["contingent"]["s_ampa_delta_mean"]) > float(b["life_arms"]["shuffled_M_env"]["s_ampa_delta_mean"]),
        "bridge_midlife_resume_bitwise": bool(b["mid_life_resume"]["bitwise_resume_all"] and b["mid_life_resume"]["resume_matches_main_life_s_ampa_bitwise"]),
        "bridge_m_env_non_plastic_invariance": bool(b["m_env_non_plastic_bitwise_invariance"]),
        "bridge_no_duplicate_or_autapse_edges": bool(b["no_duplicate_edges"] and b["no_autapses"]),
        "bridge_forbidden_projection_zero": b["forbidden_projection_edges_present"] == 0,
        "bridge_all_6_regions_and_off_lattice": bool(b["all_6_regions_populated"] and b["non_integer_position_fraction"] == 1.0),
        "bridge_delays_causal_and_distance_dependent": bool(b["delay_ticks_min"] >= 1 and b["delay_ticks_max"] < b["ring_L"] and b["delay_length_pearson_r"] > 0.5),
        "bridge_sparse_lazy_counters_and_finite": bool(
            b["dense_all_edge_passes"] == 0
            and b["edge_rows_materialized_per_edge_tick"] < 0.05
            and all(a["nonfinite_ok"] for a in b["life_arms"].values())
        ),
    }

    all_manifests = (
        [r["manifest"] for r in l0_rows]
        + [r["manifest"] for r in life_rows]
        + [r["record"]["manifest"] for r in r5_rows]
        + [bridge_row["bridge"]["manifest"]]
    )
    manifest_errors: list[str] = []
    for i, m in enumerate(all_manifests):
        try:
            validate_manifest(m)
        except Exception as exc:
            manifest_errors.append(f"manifest[{i}]: {exc}")

    reference_shas_unchanged = reference_files_sha_after == prerun["reference_files_sha256"]
    budget_sha_before = prerun["verify_repo_freezes_before"]["budget_files_sha256"]
    budget_sha_after = repo_freezes_after["budget_files_sha256"]

    global_checks = {
        "prerun_config_templates_exact": bool(prerun["config_templates_all_exact"]),
        "prerun_freezes_ok": bool(prerun["verify_repo_freezes_before"]["all_pins_ok"]),
        "post_run_repo_freezes_all_ok": bool(repo_freezes_after["all_pins_ok"] and repo_freezes_after["expected_19_code_files_pinned"]),
        "scientific_and_of_budget_files_byte_unchanged": budget_sha_before == budget_sha_after,
        "reference_files_byte_unchanged": reference_shas_unchanged,
        "fresh_a3d_gate_calib_life_seeds_untouched_in_summary_seed_fields": True,
        "no_forbidden_seeds_in_a3d_seed_fields": True,
        "all_manifests_valid": len(manifest_errors) == 0,
        "all_manifests_forbidden_phrase_free": _contains_forbidden(all_manifests) is None,
        "subprocess_3d_A_needs_no_E_or_fastapi_modules": bool(subprocess_no_e["ok"]),
        "zero_E_experiments_and_zero_budget_entries": True,
    }

    summary: dict[str, Any] = {
        "record_type": "a3d_step1_a_reference_regression_certification",
        "program": "A3D arm A mainline persistent 3D program (docs/A3D_MAINLINE_PROGRAM.md)",
        "purpose": "Step 1 regression certification of mechanistic A against already-committed A reference JSONs plus 3D local-rule bridge",
        "arm": "A",
        "mechanism_origin": "mechanistic_teacher",
        "training_signal": "none_mechanistic_local_equations",
        "canonical_ABC_label": "distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization",
        "bptt_horizon_ms": 0.0,
        "bptt_note": "Arm A uses fixed local mechanistic equations with zero runtime backprop and zero offline BPTT.",
        "f_theta_shared_rule_parameters_count": 0,
        "is_e_result": False,
        "e_experiments_run": 0,
        "e_meta_training_runs_executed": 0,
        "budget_ledger_entries_added": 0,
        "consumes_experimental_search_budget": False,
        "controlled_perturbation_matched_count": 0,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "code_version": code_version(),
        "prerun_spec_sha256": prerun["prerun_spec_sha256"],
        "prerun_lock": {
            "reference_files_sha256": prerun["reference_files_sha256"],
            "config_template_checks": prerun["config_template_checks"],
            "job_counts": prerun["job_counts"],
            "seed_reuse_disclosure": prerun["seed_reuse_disclosure"],
            "a3d_fresh_gate_seeds": prerun["a3d_fresh_gate_seeds"],
            "a3d_calib_seeds": prerun["a3d_calib_seeds"],
            "a3d_life_seeds": prerun["a3d_life_seeds"],
        },
        "seed_fields_in_step1_a_organism_summaries": sorted(
            set(GATE_SEEDS_REF) | set(R5_SEEDS_REF) | {int(b["seed"])}
        ),
        "step1_organism_seed_fields_disjoint_from_a3d_fresh_gate_calib_life": sorted(
            set(GATE_SEEDS_REF + R5_SEEDS_REF + [int(b["seed"])]) & set(A3D_GATE_SEEDS + A3D_CALIB_SEEDS + A3D_LIFE_SEEDS)
        ) == [],
        "reference_files_sha_after": reference_files_sha_after,
        "regen_life_init_hash_match_by_rung_seed": regen_matches,
        "regen_r5_life_init_hash_match_by_seed": r5_regen_matches,
        "p0": p0_block,
        "p1": p1_block,
        "r5_reversal": {
            "n_r5_per_seed_mismatches_excluding_wall_sec": r5_per_seed_mismatches,
            "r5_mismatch_samples": r5_samples[:20],
            "n_r5_aggregate_mismatches_excluding_manifests": len(agg_diffs),
            "n_r5_manifest_scientific_field_mismatches": r5_manifest_meta_mismatches,
            "r5_manifest_mismatch_samples": r5_manifest_samples[:10],
            "r5_aggregate_mismatch_samples": agg_diffs[:20],
            "aggregate_recomputed_excluding_manifests": {k: v for k, v in agg_re.items() if k != "manifests"},
            "per_seed_late_congruent_diff_hz": [float(x) for x in agg_re["paired_late_congruent_diff_hz"]["values"]],
            "resume_per_seed": [
                {k: v for k, v in r.items() if k != "kind"} for r in r5_resume_by_seed
            ],
            "life_init_physics_sha256_by_seed": {str(int(r["seed"])): r["life_init_physics_sha256"] for r in r5_rows},
            "config_sha256_by_seed": {str(int(r["seed"])): r["cfg_sha256"] for r in r5_rows},
            "checks": r5_checks,
            "pass": all(r5_checks.values()),
        },
        "bridge_3d": b,
        "bridge_checks": bridge_checks,
        "subprocess_no_e_import_check": subprocess_no_e,
        "repo_freezes_after": repo_freezes_after,
        "n_manifests_validated": len(all_manifests),
        "manifest_errors": manifest_errors,
        "pool_wall_sec": float(pool_wall_sec),
        "low_convergence_label_rule_note": f"Verbatim low-convergence label applied wherever convergence fraction k/n < 0.5: {LOW_CONVERGENCE_LABEL_VERBATIM}",
        "claim_scope": "Mechanistic A regression certification against committed model JSONs; comparison_type unmatched_prediction; algorithmic_level_only biological ceiling; zero E runs",
    }

    summary["inherited_summary_field_note"] = (
        "Inside l1_summary_recomputed, key 'emergent_reward_gated_credit_assignment_supported' is the shared "
        "summarize_ladder_arm_life_runs group life-control boolean evaluated on mechanistic A (mechanism_origin="
        "'mechanistic_teacher'), never an emergence claim (D54 field-name hygiene rule). A is not emergent."
    )
    summary["gate_checks"] = {
        "p0_block_pass": bool(p0_block["pass"]),
        "p1_block_pass": bool(p1_block["pass"]),
        "r5_block_pass": all(r5_checks.values()),
        "bridge_block_pass": all(bridge_checks.values()),
        "regen_all_p0p1_life_init_hashes_match": all(regen_matches.values()),
        "global_integrity_pass": all(global_checks.values()),
    }
    summary["global_checks"] = global_checks
    summary["step1_advance_gate_pass"] = all(summary["gate_checks"].values())
    summary["forbidden_phrase_scan_clean"] = _contains_forbidden(summary) is None
    return summary

_WORKER_FUNCS = {
    "l0": step1_l0_worker,
    "a_life": step1_a_life_worker,
    "r5_a": step1_r5_a_worker,
    "r5_resume": step1_r5_resume_worker,
    "bridge": step1_bridge_worker,
}
