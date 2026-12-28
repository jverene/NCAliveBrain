"""Engineering-validation helpers (development seeds ONLY; never scientific results or arms).

Mode rules (docs/ENGINEERING_VALIDATION.md):
- Protected runtime/plant/rule/config/meta files are hash-pinned and never modified.
- E-strict interface unchanged: strict 5 groups, LearnedRule unchanged, mech_edge_traces=False.
- Engineering runs carry is_scientific_result=False, engineering arm labels ENG-SUP / ENG-FUNC
  (never E-strict scientific labels in engineering records), and consume zero entries in
  scientific ledgers (SHA-256 of mc_e_diagnostic_budget.json and mc_ladder_budget.json checked on
  every engineering ledger append and before/after training runs).
- Development seeds only (from mc_eng_baseline_freeze.json); reserved fresh scientific seeds
  (7000-7007) are never used by any training/evaluation function here.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import code_version, cpu_clone_tree, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.config import STRICT_E_GROUPS, MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import summary_stats
from ncalive_brain.microcircuit.ladder import LadderTask, build_ladder_topology, probe_ladder_frozen_clone
from ncalive_brain.microcircuit.ladder_run import (
    build_ladder_cfg_dict,
    build_life_init_snapshot,
    make_ladder_engine,
    run_one_life_arm_ladder,
)
from ncalive_brain.microcircuit.meta import differentiable_tau_rates
from ncalive_brain.microcircuit.plasticity import compute_touch_pairs
from ncalive_brain.microcircuit.pool_context import boost_self
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label, validate_manifest
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.microcircuit.tasks import seed_for_c_plus
from ncalive_brain.rng import RngBundle

ROOT = Path(__file__).resolve().parents[2]
ENG_FREEZE_REL = "docs/data/mc_eng_baseline_freeze.json"
ENG_ITER_LOG_REL = "docs/data/mc_eng_iterations.json"
ENG_DIR = ROOT / "results" / "mc_engineering"

ENG_FIXED_DIET_EXTRA = {
    "K_latent": 8,
    "edge_hidden": 32,
    "edge_layers": 2,
    "edge_activation": "tanh",
    "learn_log_tau": True,
    "latent_tau_prior": "log_spaced",
    "tau_min_ms": 5.0,
    "tau_max_ms": 2000.0,
    "mod_env_scale": 1.0,
    "strength_scale": 1.0,
}

ENG_FIXED_PLAST_EXTRA = {
    "learn_ds_gain": 0.05,
    "learn_lat_gain": 0.2,
}


def eng_seeds() -> dict[str, list[int]]:
    fz = json.loads((ROOT / ENG_FREEZE_REL).read_text(encoding="utf-8"))
    return {
        "dev_meta": list(fz["dev_seed_sets"]["dev_meta_seeds"]),
        "dev_ho": list(fz["dev_seed_sets"]["dev_heldout_eval_seeds"]),
        "dev_sup": list(fz["dev_seed_sets"]["dev_sup_seeds"]),
        "fresh_reserved_untouched": list(fz["reserved_untouched_fresh_scientific_seeds"]),
    }


def assert_scientific_budgets_untouched() -> dict[str, str]:
    fz = json.loads((ROOT / ENG_FREEZE_REL).read_text(encoding="utf-8"))
    micro_p = ROOT / "docs/data/mc_e_diagnostic_budget.json"
    ladder_b_p = ROOT / "docs/data/mc_ladder_budget.json"
    ms = hashlib.sha256(micro_p.read_bytes()).hexdigest()
    ls = hashlib.sha256(ladder_b_p.read_bytes()).hexdigest()
    if ms != fz["microcircuit_e_budget_file_sha256_immutable"]:
        raise RuntimeError("scientific micro E budget file changed during engineering mode — forbidden")
    if ls != fz["prior_ladder_budget_file_sha256_immutable"]:
        raise RuntimeError("prior ladder budget file changed during engineering mode — forbidden")
    return {"micro_budget_sha256": ms, "ladder_budget_sha256": ls}


def log_eng_iteration(record: dict[str, Any], path: str | Path | None = None) -> int:
    """Append one engineering-only iteration record; verifies sci budget hashes before & after."""
    assert_scientific_budgets_untouched()
    p = Path(path) if path is not None else (ROOT / ENG_ITER_LOG_REL)
    if p.exists():
        doc = json.loads(p.read_text(encoding="utf-8"))
    else:
        doc = {
            "record_type": "engineering_validation_iteration_log_NOT_scientific_results",
            "is_scientific_result": False,
            "engineering_mode": True,
            "consumes_experimental_search_budget": False,
            "development_seeds_only": True,
            "note": "Append-only engineering debugging/training log; scientific budget ledgers SHA-256 verified unchanged on every append.",
            "iterations": [],
        }
    entry = dict(record)
    entry["iteration_index"] = len(doc["iterations"]) + 1
    entry["logged_unix"] = time.time()
    entry["code_version"] = code_version()
    entry["is_scientific_result"] = False
    entry["engineering_mode"] = True
    if _contains_forbidden(entry) is not None:
        raise RuntimeError("forbidden phrase in engineering iteration log record")
    doc["iterations"].append(entry)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)
    assert_scientific_budgets_untouched()
    return int(entry["iteration_index"])


def build_eng_imm_cfg_dict(
    arm: str,
    seed: int,
    mech_lr: float = 0.004,
    edge_init_out_std: float | None = None,
    extra_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Immediate-reward dev plant/task on P0 topology N=2, E=1 (exact frozen ladder P0 plant/task)."""
    tb = {
        "period_ms": 90.0,
        "sensory_delay_ms": 10.0,
        "cue_duration_ms": 30.0,
        "reward_delay_ms": 0.0,
        "reward_duration_ms": 15.0,
        "cue_amplitude": 0.7,
        "m_env_unrewarded_amplitude": -1.0,
        "reward_amplitude": 1.0,
        "readout_tonic_conductance": 0.0,
        "target_high_rate_hz": 25.0,
    }
    tp = {"fixed_c_plus": 0, "ro_start_ms": 15.0, "ro_end_ms": 40.0}
    plast = dict(ENG_FIXED_PLAST_EXTRA)
    plast["mech_lr"] = float(mech_lr)
    cd = build_ladder_cfg_dict(
        "P0", arm, int(seed), task_base=tb, task_params=tp,
        plant_extra={"q_ampa": 0.6, "q_nmda": 0.2}, plast_extra=plast, diet_extra=dict(ENG_FIXED_DIET_EXTRA),
    )
    cd["params"]["rule_init_seed"] = int(seed) * 1000003 + 55001
    if edge_init_out_std is not None:
        cd["params"]["edge_init_out_std"] = float(edge_init_out_std)
    if extra_overrides:
        from ncalive_brain.microcircuit.config import apply_mc_overrides
        cd = apply_mc_overrides(MicrocircuitConfig.from_dict(cd), extra_overrides).to_dict()
    return cd


def make_eng_task(cfg: MicrocircuitConfig, rung: str, topo: Any, stream_seed: int, **kw: Any) -> LadderTask:
    is_exc = torch.tensor(topo.phenotype_cell["is_exc"], dtype=torch.float32)
    kw.setdefault("reversible", False)
    return LadderTask(cfg.task, float(cfg.plant.dt_ms), rung, topo.positions, is_exc, stream_seed=int(stream_seed), **kw)


def reset_engine_state_fresh(
    eng: MicrocircuitEngine,
    B: int,
    seed: int,
    s_ampa_init: torch.Tensor | None = None,
) -> None:
    cfg = eng.cfg
    device, dtype = eng.device, eng.dtype
    s_rng = RngBundle(int(seed))
    eng.state = MicrocircuitState(cfg, eng.reg, eng.topo, B, device, dtype, s_rng, init_tick=0)
    eng.rng_bg = RngBundle(int(seed) + 11)
    eng.rng_release = RngBundle(int(seed) + 22)
    eng.rng_state_init = s_rng
    eng.stim_buffer = torch.zeros((B, eng.N), device=device, dtype=dtype)
    eng.rule.sync_tau_to_state(eng.state)
    if s_ampa_init is not None:
        sa_idx = eng.reg.e_idx("s_ampa")
        sn_idx = eng.reg.e_idx("s_nmda")
        with torch.no_grad():
            new_ec = eng.state.edge_ch.clone()
            cur_sa = new_ec[:, :, sa_idx].clone()
            if s_ampa_init.dim() == 1:
                vals = s_ampa_init.to(device=device, dtype=dtype).view(B, 1).expand_as(cur_sa)
            else:
                vals = s_ampa_init.to(device=device, dtype=dtype).expand_as(cur_sa)
            exc = (eng.topo.edge_src_is_exc > 0.5).view(1, -1)
            cur_sa = torch.where(exc, vals, cur_sa)
            new_ec[:, :, sa_idx] = cur_sa
            new_ec[:, :, sn_idx] = cur_sa * float(cfg.plant.nmda_ratio_init) * eng.topo.edge_src_is_exc.view(1, -1).to(dtype)
            eng.state.edge_ch = new_ec
    eng.state.m_env = torch.zeros(B, device=device, dtype=dtype)
    eng.state.m_env_prev = torch.zeros(B, device=device, dtype=dtype)
    eng.state._m_env_prev_last_tick = -1


def eval_head_ds_ampa(
    rule: Any,
    state: MicrocircuitState,
    b_idx: torch.Tensor,
    e_pair: torch.Tensor,
    mat_p: torch.Tensor,
    pre_event_p: torch.Tensor,
    post_spike_p: torch.Tensor,
    modulator_gain: float = 1.0,
) -> torch.Tensor:
    """Exact s_ampa impulse delta from LearnedRule forward math without mutating state.

    Uses rule.assemble_edge_inputs and rule.model (tanh * out_gains, Dale gating, clamp to
    [s_min, s_max]) identically to LearnedRule.compute_delta_pairs. Passing modulator_gain=0.0
    zeroes ONLY the M_env input feature in assemble_edge_inputs (exact zero_modulator head input).
    Verified bitwise/allclose-equal to rule.compute_delta_pairs and committed step ds in tests.
    """
    reg = rule.reg
    pl = rule.cfg.plasticity
    x = rule.assemble_edge_inputs(state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, modulator_gain=modulator_gain)
    out = rule.model(x)  # EdgePlasticityNet.forward already returns tanh(raw)*out_gains
    exc = state.topo.edge_src_is_exc[e_pair].to(out.dtype)
    amp_i = list(rule.out_names).index("s_ampa")
    ds = out[:, amp_i] * exc
    s_cur = mat_p[:, reg.e_idx("s_ampa")]
    new_s = torch.clamp(s_cur + ds, min=float(pl.s_min), max=float(pl.s_max_ampa))
    return new_s - s_cur


def run_paired_rollout_s_trajectories(
    eng_a: MicrocircuitEngine,
    eng_e: MicrocircuitEngine,
    rung: str,
    T_win: int,
    stream_seeds_b: list[int],
    contingency_seeds_b: list[int],
    ep_seed: int,
    s_ampa_init: torch.Tensor | None,
    surrogate_student: bool,
    surrogate_temp: float,
    train_student: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, torch.Tensor]:
    """Roll A (teacher no_grad hard spikes) and E (student) on identical external schedules.

    Returns (s_A, s_E, ds_A, ds_E, m_hist [T,B], s0_E). Teacher s_A and ds_A are detached constants.
    Student s_E/ds_E carry gradients when train_student=True (surrogate spike forward values are hard).
    """
    cfg_a, cfg_e = eng_a.cfg, eng_e.cfg
    B = eng_e.B
    assert eng_a.B == B
    reset_engine_state_fresh(eng_a, B, ep_seed, s_ampa_init=s_ampa_init)
    reset_engine_state_fresh(eng_e, B, ep_seed, s_ampa_init=s_ampa_init)
    s_idx_a = eng_a.reg.e_idx("s_ampa")
    s_idx_e = eng_e.reg.e_idx("s_ampa")
    s0_a = eng_a.state.edge_ch[:, :, s_idx_a].detach().clone()
    s0_e = eng_e.state.edge_ch[:, :, s_idx_e].detach().clone()

    is_exc = torch.tensor(eng_e.topo.phenotype_cell["is_exc"], dtype=torch.float32)
    task_a = LadderTask(
        cfg_a.task, float(cfg_a.plant.dt_ms), rung, eng_a.topo.positions, is_exc,
        stream_seeds=list(stream_seeds_b), contingency_seeds=list(contingency_seeds_b),
        phase_origin_tick=0, reversible=False, contingency_seed=int(contingency_seeds_b[0]),
    )
    task_e = LadderTask(
        cfg_e.task, float(cfg_e.plant.dt_ms), rung, eng_e.topo.positions, is_exc,
        stream_seeds=list(stream_seeds_b), contingency_seeds=list(contingency_seeds_b),
        phase_origin_tick=0, reversible=False, contingency_seed=int(contingency_seeds_b[0]),
    )
    eng_a.set_task(task_a)
    eng_e.set_task(task_e)
    for e in (eng_a, eng_e):
        e.plasticity_enabled = True
        e.modulator_gain = 1.0

    s_a_list: list[torch.Tensor] = []
    s_e_list: list[torch.Tensor] = []
    m_hist = np.zeros((int(T_win), B), dtype=np.float64)
    with torch.no_grad():
        for t in range(int(T_win)):
            eng_a.step_one(surrogate=False)
            s_a_list.append(eng_a.state.edge_ch[:, :, s_idx_a].detach().clone())
            m_hist[t] = eng_a.state.m_env.detach().cpu().numpy()

    ctx = torch.enable_grad() if train_student else torch.no_grad()
    with ctx:
        with differentiable_tau_rates(eng_e):
            for t in range(int(T_win)):
                eng_e.step_one(surrogate=surrogate_student, surrogate_temp=surrogate_temp)
                s_e_list.append(eng_e.state.edge_ch[:, :, s_idx_e])

    s_a = torch.stack(s_a_list, dim=0)
    s_e = torch.stack(s_e_list, dim=0)
    ds_a = s_a - torch.cat([s0_a.unsqueeze(0), s_a[:-1]], dim=0)
    ds_e = s_e - torch.cat([s0_e.unsqueeze(0), s_e[:-1]], dim=0)
    return s_a, s_e, ds_a, ds_e, m_hist, s0_e


def supervised_loss_parts(
    s_a: torch.Tensor, s_e: torch.Tensor, ds_a: torch.Tensor, ds_e: torch.Tensor, w_ds: float, w_s: float
) -> tuple[torch.Tensor, dict[str, float]]:
    nmse_ds = ((ds_e - ds_a.detach()) ** 2).mean() / (ds_a.detach() ** 2).mean().clamp(min=1e-8)
    s_drift_a = s_a.detach() - s_a.detach()[0:1]
    nmse_s = ((s_e - s_a.detach()) ** 2).mean() / ((s_drift_a ** 2).mean() + 1e-6)
    loss = float(w_ds) * nmse_ds + float(w_s) * nmse_s
    parts = {
        "loss_total": float(loss.detach().item()),
        "nmse_ds": float(nmse_ds.detach().item()),
        "nmse_s": float(nmse_s.detach().item()),
        "ds_rmse": float(((ds_e - ds_a.detach()) ** 2).mean().sqrt().detach().item()),
        "teacher_ds_rms": float((ds_a.detach() ** 2).mean().sqrt().item()),
    }
    return loss, parts


def _r2(pred: np.ndarray, target: np.ndarray) -> float:
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    y = np.asarray(target, dtype=np.float64).reshape(-1)
    if p.size == 0:
        return 0.0
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 1e-20:
        return 0.0 if ss_res > 1e-20 else 1.0
    return float(1.0 - ss_res / ss_tot)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if x.size < 2 or float(np.std(x)) < 1e-15 or float(np.std(y)) < 1e-15:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def collect_closed_loop_touch_ds(
    rule_sd: dict[str, Any] | None,
    cfg_e_dict: dict[str, Any],
    cfg_a_dict: dict[str, Any],
    rung: str,
    seeds: list[int],
    episode_stream_seeds: list[int] | None = None,
    s_init_values: np.ndarray | None = None,
    n_windows: int = 2,
    surrogate_e: bool = False,
    surrogate_temp: float = 2.0,
) -> dict[str, Any]:
    """Exact per-touch ds_ampa predictions vs A teacher and same-x M_env=0 counterfactual.

    Wraps the E rule instance's assemble_edge_inputs during each step_one ONLY (instance shadow
    attribute removed in finally) to record exact runtime b_idx, e_pair, mat_p and x returned to
    the unchanged LearnedRule forward pass. No state tensor is mutated by recording. ds_pred is
    computed from recorded (mat_p, x) using rule.model (already tanh*out_gains) + exact s clamp;
    ds_cf0 is computed on identical recorded x with ONLY the mod_env slice set to 0. Verified per
    window to equal committed s_ampa step delta (<1e-6 tolerance for float32 mat_p rounding).
    """
    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology(rung)
    eng_e = MicrocircuitEngine(cfg_e, B=1, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=1, device="cpu", dtype=torch.float32, topology=topo)
    if rule_sd is not None:
        eng_e.rule.load_state_dict(rule_sd)
    eng_e.rule.set_frozen(True)
    eng_a.rule.set_frozen(True)
    eng_e.plasticity_enabled = True
    eng_a.plasticity_enabled = True
    eng_e.modulator_gain = 1.0
    eng_a.modulator_gain = 1.0

    sa_e = int(eng_e.reg.e_idx("s_ampa"))
    sa_a = int(eng_a.reg.e_idx("s_ampa"))
    amp_i = list(eng_e.rule.out_names).index("s_ampa")
    sl = eng_e.reg.edge_input_group_slices["mod_env"]
    assert (sl[1] - sl[0]) == 1

    orig_assemble = eng_e.rule.assemble_edge_inputs
    rec_list: list[tuple] = []

    def recording_assemble(state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, modulator_gain=1.0):
        x = orig_assemble(state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, modulator_gain=modulator_gain)
        rec_list.append((e_pair.detach().clone(), mat_p.detach().clone(), x.detach().clone()))
        return x

    out_pred: list[float] = []
    out_tch: list[float] = []
    out_cf0: list[float] = []
    out_m: list[float] = []
    max_err = 0.0

    eng_e.rule.assemble_edge_inputs = recording_assemble  # instance attribute shadow (restored below)
    try:
        for i, sd in enumerate(seeds):
            ss = int(episode_stream_seeds[i]) if episode_stream_seeds is not None else int(sd) * 977 + 12345
            s_init_t = None if s_init_values is None else torch.tensor([float(s_init_values[i])], dtype=torch.float32)
            for win in range(int(n_windows)):
                reset_engine_state_fresh(eng_e, 1, int(sd) * 101 + win * 17 + 5, s_ampa_init=s_init_t)
                reset_engine_state_fresh(eng_a, 1, int(sd) * 101 + win * 17 + 5, s_ampa_init=s_init_t)
                eng_e.rule.sync_tau_to_state(eng_e.state)
                cs = int(seed_for_c_plus(0, int(sd) * 13 + 99))
                task_e = make_eng_task(cfg_e, rung, eng_e.topo, ss + win * 10007, contingency_seed=cs)
                task_a = make_eng_task(cfg_a, rung, eng_a.topo, ss + win * 10007, contingency_seed=cs)
                eng_e.set_task(task_e)
                eng_a.set_task(task_a)
                period = int(task_e.period_ticks)
                tw = 3 * period

                with torch.no_grad():
                    for t in range(tw):
                        rec_list.clear()
                        s_pre_a = eng_a.state.edge_ch[0, :, sa_a].clone()
                        s_pre_e = eng_e.state.edge_ch[0, :, sa_e].clone()
                        eng_a.step_one(surrogate=False)
                        eng_e.step_one(surrogate=surrogate_e, surrogate_temp=surrogate_temp)
                        ds_a_vec = eng_a.state.edge_ch[0, :, sa_a] - s_pre_a
                        ds_step_e = eng_e.state.edge_ch[0, :, sa_e] - s_pre_e
                        m_v = float(eng_e.state.m_env[0].item())

                        if rec_list:
                            assert len(rec_list) == 1
                            e_pair, mat_p, x = rec_list[0]
                            out_mlp = eng_e.rule.model(x)
                            ds_col = out_mlp[:, amp_i]  # exc=1 on P0 edge; multiply by exc to be general
                            exc = eng_e.topo.edge_src_is_exc[e_pair].to(out_mlp.dtype)
                            ds_col = ds_col * exc
                            s_cur = mat_p[:, sa_e]
                            new_s = torch.clamp(s_cur + ds_col, min=float(eng_e.cfg.plasticity.s_min), max=float(eng_e.cfg.plasticity.s_max_ampa))
                            ds_pred = new_s - s_cur

                            x_cf0 = torch.cat([x[:, :sl[0]], torch.zeros((x.shape[0], 1), dtype=x.dtype), x[:, sl[1]:]], dim=-1)
                            out_cf = eng_e.rule.model(x_cf0)
                            ds_cf = out_cf[:, amp_i] * exc
                            new_s_cf = torch.clamp(s_cur + ds_cf, min=float(eng_e.cfg.plasticity.s_min), max=float(eng_e.cfg.plasticity.s_max_ampa))
                            ds_cf0 = new_s_cf - s_cur

                            err = float((ds_pred - ds_step_e[e_pair]).abs().max().item())
                            max_err = max(max_err, err)
                            for j in range(int(e_pair.numel())):
                                out_pred.append(float(ds_pred[j].item()))
                                out_tch.append(float(ds_a_vec[int(e_pair[j].item())].item()))
                                out_cf0.append(float(ds_cf0[j].item()))
                                out_m.append(m_v)
    finally:
        if "assemble_edge_inputs" in eng_e.rule.__dict__:
            del eng_e.rule.__dict__["assemble_edge_inputs"]

    assert max_err < 1e-5, f"recorded head ds evaluator diverged from committed step ds: {max_err}"
    return {
        "ds_pred": np.asarray(out_pred, dtype=np.float64),
        "ds_teacher": np.asarray(out_tch, dtype=np.float64),
        "ds_cf0": np.asarray(out_cf0, dtype=np.float64),
        "m_val": np.asarray(out_m, dtype=np.float64),
        "max_head_eval_vs_committed_ds_err": max_err,
        "n_touch_rows": len(out_pred),
    }


def gate_metrics_from_arrays(data: dict[str, Any], train_data: dict[str, Any] | None = None) -> dict[str, Any]:
    p = data["ds_pred"]
    t = data["ds_teacher"]
    cf = data["ds_cf0"]
    m = data["m_val"]
    m_nz = np.abs(m) > 1e-6
    m_z = np.abs(m) <= 1e-6

    p_nz, t_nz, cf_nz = p[m_nz], t[m_nz], cf[m_nz]
    p_z = p[m_z]
    r2_nz = _r2(p_nz, t_nz) if p_nz.size else 0.0
    r_nz = _pearson(p_nz, t_nz) if p_nz.size else 0.0
    rmse_m0 = float(np.sqrt(np.mean(p_z ** 2))) if p_z.size else 0.0
    mae_m0 = float(np.mean(np.abs(p_z))) if p_z.size else 0.0
    rmse_cf0 = float(np.sqrt(np.mean(cf_nz ** 2))) if cf_nz.size else 0.0
    rms_pred_nz = float(np.sqrt(np.mean(p_nz ** 2))) if p_nz.size else 0.0
    gate_mod_index = float(1.0 - (rmse_cf0 / max(rms_pred_nz, 1e-12))) if cf_nz.size else 0.0

    out: dict[str, Any] = {
        "n_touch_rows": int(len(p)),
        "n_touch_m_nonzero": int(m_nz.sum()),
        "n_touch_m_zero": int(m_z.sum()),
        "R2_ds_on_m_nonzero": r2_nz,
        "r_ds_on_m_nonzero": r_nz,
        "RMSE_ds_on_m_zero": rmse_m0,
        "mean_abs_ds_on_m_zero": mae_m0,
        "RMSE_ds_counterfactual_M0_vs_zero": rmse_cf0,
        "RMS_ds_pred_on_m_nonzero": rms_pred_nz,
        "gate_modulation_index": gate_mod_index,
        "max_head_eval_vs_committed_ds_err": float(data.get("max_head_eval_vs_committed_ds_err", 0.0)),
    }
    if train_data is not None:
        mp = train_data["ds_pred"][np.abs(train_data["m_val"]) > 1e-6]
        mt = train_data["ds_teacher"][np.abs(train_data["m_val"]) > 1e-6]
        train_r2 = _r2(mp, mt) if mp.size else 0.0
        out["train_R2_m_nonzero"] = train_r2
        out["overfit_gap_train_minus_heldout_R2"] = train_r2 - r2_nz
    return out


def train_eng_supervised_gate(hp: dict[str, Any], label: str) -> dict[str, Any]:
    """Supervised per-tick (stride=1) gate training on dev sup seeds only (engineering diagnostic)."""
    boost_self()
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))
    t0 = time.perf_counter()
    assert_scientific_budgets_untouched()

    rung = "P0"
    train_run_seed = int(hp.get("train_run_seed", hp["train_seeds"][0]))
    cfg_e_dict = build_eng_imm_cfg_dict("E-strict", train_run_seed, mech_lr=float(hp.get("teacher_mech_lr", 0.004)), edge_init_out_std=float(hp.get("edge_init_out_std", 0.0)))
    cfg_a_dict = build_eng_imm_cfg_dict("A", train_run_seed, mech_lr=float(hp.get("teacher_mech_lr", 0.004)))
    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology(rung)

    B = int(hp["B"])
    eng_e = MicrocircuitEngine(cfg_e, B=B, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=B, device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.set_frozen(False)
    eng_e.rule.model.log_tau.requires_grad_(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))
    T_win = int(hp["K_trials_in_win"]) * int(round(float(cfg_e.task.period_ms) / float(cfg_e.plant.dt_ms)))

    min_updates = int(hp["min_updates"])
    max_updates = int(hp["max_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    w_ds = float(hp.get("w_ds", 1.0))
    w_s = float(hp.get("w_s", 0.25))
    s_temp = float(hp.get("surrogate_temp", 2.0))
    mg = float(hp.get("max_grad_norm", 10.0))

    # Fixed validation episodes (val seeds passed in hp['val_seeds'], distinct from EG-1 held-out seeds)
    val_seeds_list = [int(s) for s in hp["val_seeds"]]
    val_cs = [int(seed_for_c_plus(0, int(s) * 13 + 99)) for s in val_seeds_list[:B]]
    val_ss = [int(s) * 977 + 777 for s in val_seeds_list[:B]]
    val_s_init = torch.full((B,), 1.0, dtype=torch.float32)

    def eval_val_loss() -> dict[str, float]:
        sa, se, dsa, dse, mh, _ = run_paired_rollout_s_trajectories(
            eng_a, eng_e, rung, T_win, val_ss, val_cs, int(hp.get("val_state_seed", 424242)), val_s_init,
            surrogate_student=False, surrogate_temp=s_temp, train_student=False,
        )
        _, parts = supervised_loss_parts(sa, se, dsa, dse, w_ds, w_s)
        return parts

    # Baseline untrained validation parts before any training
    base_val = eval_val_loss()

    best_val = float("inf")
    best_sd = None
    best_update = 0
    curve: list[dict[str, Any]] = []
    val_curve: list[dict[str, Any]] = [{"update": 0, "val_loss": base_val["loss_total"], "val_nmse_ds": base_val["nmse_ds"]}]
    val_loss_hist = [base_val["loss_total"]]
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0
    eng_e.rule.model.train()

    for ep in range(max_updates):
        ep_seed = int(train_run_seed) * 100003 + ep * 7919 + 101
        stream_seeds_b = [int(hp['train_seeds'][b]) * 1009 + ep * 1000003 + b * 37 + 5000 for b in range(B)]
        cs_list = [int(seed_for_c_plus(0, int(hp['train_seeds'][b]) * 13 + 99)) for b in range(B)]
        np_rng = np.random.default_rng(ep_seed + 777)
        s_init = torch.tensor(np_rng.uniform(float(hp.get("s_init_lo", 0.7)), float(hp.get("s_init_hi", 1.3)), size=(B,)), dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        sa, se, dsa, dse, _, _ = run_paired_rollout_s_trajectories(
            eng_a, eng_e, rung, T_win, stream_seeds_b, cs_list, ep_seed, s_init,
            surrogate_student=True, surrogate_temp=s_temp, train_student=True,
        )
        loss, parts = supervised_loss_parts(sa, se, dsa, dse, w_ds, w_s)
        if torch.isfinite(loss.detach()):
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(eng_e.rule.parameters(), mg).item())
            if math.isfinite(gn):
                opt.step()
            else:
                nonfinite_steps += 1
                opt.zero_grad(set_to_none=True)
        else:
            nonfinite_steps += 1
        parts["epoch"] = ep
        parts["gn"] = gn if math.isfinite(gn) else -1.0
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_val_loss()
            vloss = vp["loss_total"]
            val_loss_hist.append(vloss)
            val_curve.append({"update": ep + 1, "val_loss": vloss, "val_nmse_ds": vp["nmse_ds"], "val_nmse_s": vp["nmse_s"]})
            if vloss < best_val - 1e-6:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            eng_e.rule.model.train()
            if (ep + 1) % max(eval_every, max_updates // 10) == 0 or ep == 0:
                print(f"[ENG-SUP {label}] ep {ep+1}/{max_updates} train_loss={parts['loss_total']:.4f} val_loss={vloss:.4f} val_nds={vp['nmse_ds']:.4f} best_val={best_val:.4f}@{best_update} wall={time.perf_counter()-t0:.1f}s", flush=True)
            if len(val_loss_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_loss_hist[-(patience_evals + 1)]
                cur = val_loss_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    # Load best into a clean B=1 snapshot-less rule state dict (already CPU cloned)
    out_dir = ENG_DIR / "sup"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_sup_gate_checkpoint",
        "is_scientific_result": False,
        "engineering_mode": True,
        "label": label,
        "arm": "ENG-SUP",
        "mechanism_origin": "distilled_from_teacher",
        "training_signal": "ENG-SUP supervised per-tick (stride=1) teacher A s_ampa and ds_ampa trajectory matching on dev seeds ONLY — engineering validation diagnostic, not E-strict functional, not emergence",
        "cfg_e_dict": cfg_e_dict,
        "cfg_a_dict": cfg_a_dict,
        "hp": dict(hp),
        "best_sd": best_sd,
        "best_update": best_update,
        "best_val_loss": best_val,
        "final_val_loss": val_loss_hist[-1],
        "baseline_untrained_val_loss": base_val["loss_total"],
        "curve": curve,
        "val_curve": val_curve,
        "converged_stop": bool(converged_stop),
        "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps,
        "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path), "arm": "ENG-SUP",
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["loss_total"],
        "final_val_loss": val_loss_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "wall_sec": ckpt["wall_sec"],
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
    }


def long_closed_loop_one(job: dict[str, Any]) -> dict[str, Any]:
    """One continuous long life rollout (default 20,000 ticks) with frozen rule params and probes."""
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    rung = "P0"
    kind = str(job["kind"])  # "ENG-SUP", "ENG-FUNC", "A", "no_learning"
    seed = int(job["seed"])
    n_ticks = int(job.get("n_ticks", 20000))
    bin_ticks = int(job.get("bin_ticks", 500))
    n_probe_trials = int(job.get("n_probe_trials", 40))

    if kind == "A":
        cfg_d = copy.deepcopy(job["cfg_a_dict"])
        cfg_d["seed"] = seed
        eng_tmp = make_ladder_engine(cfg_d, rung, B=1)
        life_sd, rule_meta = build_life_init_snapshot(
            cfg_d, rung, eng_tmp.rule, seed, build_ladder_topology(rung),
            arm_label="A", mechanism_origin="mechanistic_teacher", training_signal="none_mechanistic_local_equations",
        )
    else:
        cfg_d = copy.deepcopy(job["cfg_e_dict"])
        cfg_d["seed"] = seed
        rule_holder = make_ladder_engine(cfg_d, rung, B=1).rule
        rule_holder.load_state_dict(job["rule_sd"])
        label = kind if kind != "no_learning" else "ENG-FUNC"
        mo = "mechanistic_teacher" if kind == "A" else ("meta_learned_functional_objective" if kind in ("ENG-FUNC", "no_learning") else "distilled_from_teacher")
        ts = job.get("training_signal", "eng life rule")
        life_sd, rule_meta = build_life_init_snapshot(
            cfg_d, rung, rule_holder, seed, build_ladder_topology(rung),
            arm_label=label, mechanism_origin=mo, training_signal=ts,
        )

    eng = make_ladder_engine(cfg_d, rung, B=1)
    eng.load_state_dict(life_sd)
    eng.rule.arm = rule_meta["arm"]
    eng.rule.mechanism_origin = rule_meta["mechanism_origin"]
    eng.rule.training_signal = rule_meta["training_signal"]
    eng.rule.set_frozen(True)
    eng.modulator_gain = 1.0
    eng.task.stream_seed = int(seed) * 1009 + 50000
    eng.task.contingency_seed = int(seed_for_c_plus(seed % 2, seed * 503 + 7000))
    eng.task.stream_seeds = None
    eng.task.contingency_seeds = None
    eng.task.reversible = False
    eng.task.shuffled_reward = False
    eng.task.phase_origin_tick = 0
    eng.task.extra_reward_delay_ms = 0.0
    eng.task._compute_schedule()
    eng.task._rebuild_sens_template()
    eng.plasticity_enabled = bool(kind != "no_learning")

    r_sd0 = copy.deepcopy(eng.rule.state_dict())
    s_idx = eng.reg.e_idx("s_ampa")
    q_idx = int(eng.task.q_index)
    exc_np = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    n_exc = max(1, int(exc_np.sum()))
    period = int(eng.task.period_ticks)

    s_means = np.zeros(n_ticks, dtype=np.float64)
    e_spk = np.zeros(n_ticks, dtype=np.float64)
    q_spk = np.zeros(n_ticks, dtype=np.float64)
    with torch.no_grad():
        for t in range(n_ticks):
            spk = eng.step_one(surrogate=False)[0].numpy()
            e_spk[t] = float(spk[exc_np].sum())
            q_spk[t] = float(spk[q_idx])
            s_means[t] = float(eng.state.edge_ch[0, :, s_idx].mean().item())

    dt_s = float(eng.cfg.plant.dt_ms) / 1000.0
    quarter = max(1, n_ticks // 4)
    e_rates_q = [float(e_spk[i * quarter:(i + 1) * quarter].sum() / max(1, n_exc) / (quarter * dt_s)) for i in range(4)]
    s_bins = [float(s_means[i:i + bin_ticks].mean()) for i in range(0, n_ticks - bin_ticks + 1, bin_ticks)]
    f_theta_unch = _model_sd_equal(r_sd0, eng.rule.state_dict())
    nonfinite_ok = bool(eng.check_nonfinite())

    eng.modulator_gain = 1.0
    eng.task.shuffled_reward = False
    probe = probe_ladder_frozen_clone(eng, n_probe_trials, stream_seed=777)
    s_end_mean = float(s_means[-1])

    return {
        "kind": kind, "seed": seed, "n_ticks": n_ticks, "sim_ms": n_ticks * float(eng.cfg.plant.dt_ms),
        "mean_e_rate_hz": float(e_spk.mean() / max(1, n_exc) / dt_s),
        "q_rate_quarters_hz": [float(q_spk[i * quarter:(i + 1) * quarter].sum() / (quarter * dt_s)) for i in range(4)],
        "e_rate_quarters_hz": e_rates_q,
        "e_rate_first_q_hz": e_rates_q[0], "e_rate_last_q_hz": e_rates_q[-1],
        "e_rate_last_over_first": float(e_rates_q[-1] / max(e_rates_q[0], 1e-6)),
        "q_rate_last_quarter_hz": float(q_spk[-quarter:].sum() / (quarter * dt_s)),
        "s_ampa_start_mean": float(s_means[0]), "s_ampa_end_mean": s_end_mean, "s_ampa_min_mean": float(s_means.min()), "s_ampa_max_mean": float(s_means.max()),
        "s_ampa_bins": s_bins,
        "f_theta_unchanged": bool(f_theta_unch),
        "life_nonfinite_ok": nonfinite_ok,
        "probe_777_q_ro_diff_hz": float(probe["q_ro"]["diff_hz"]),
        "probe_777_q_ro_c_plus_hz": float(probe["q_ro"]["c_plus_mean_hz"]),
        "wall_sec": time.perf_counter() - t0,
    }


def _model_sd_equal(sd1: dict[str, Any], sd2: dict[str, Any]) -> bool:
    m1 = sd1.get("model", sd1)
    m2 = sd2.get("model", sd2)
    if not isinstance(m1, dict) or not isinstance(m2, dict) or set(m1.keys()) != set(m2.keys()):
        return False
    for k in m1:
        if isinstance(m1[k], torch.Tensor):
            if not torch.equal(m1[k], m2[k]):
                return False
        elif m1[k] != m2[k]:
            return False
    return True



def long_closed_loop_tagged(job: dict[str, Any]) -> dict[str, Any]:
    rec = long_closed_loop_one(job["payload"])
    return {"tag": list(job["tag"]), "rec": rec}
