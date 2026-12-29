#!/usr/bin/env python3
"""Final engineering causal-path audit on frozen ENG-FUNC config and trained checkpoints (dev only).

Implements spec section 3 items 1-5 (ENGINEERING_VALIDATION.md). Operational pass rules (pre-declared in
E-N13 before official audit run):
- Item 1: 500-tick step_one(surrogate=True, trainable) vs step_one(surrogate=False, frozen) on identical
  initial state/task/RNG: hard spikes equal every tick and binary; final edge_ch max diff < 1e-5 on s_*
  and < 1e-4 on e_lat; frozen life f_theta requires_grad all False and tensors bitwise unchanged after
  500 plasticity-ON ticks. Checked on all official checkpoints.
- Item 2: static AST call audit shows rollout_window and MicrocircuitEngine.step_one never CALL
  tbptt_detach (docstring mentions are not calls); runtime edge_ch.requires_grad True at end
  of rollout_window; step-1 and step-2 gradient norms of all 5 groups (s_ampa last-layer row, e_lat rows,
  mod_env input col, hidden first-layer weights, log_tau) finite and > 0 (after >=1 optimizer step, nonzero
  last layer), computed on 4-trial all-trial windows (first_scored_trial=0, nonzero target asserted);
  non-vacuous smooth membrane surrogate central FD (analytic norm > 0, min relative error
  over eps [1e-3,3e-4,1e-4] < 0.05, sign agree on best eps) AND multi-direction cos >= 0.8 (max over same eps
  set) in 8 orthonormal directions. Never treats 0=0 hard-spike FD as pass.
- Item 3: on each trained f_theta checkpoint weights, raw term gradients computed once via autograd.grad
  on fresh identical 4-trial all-trial windows (first_scored_trial=0 so y_target target segments present;
  th nonzero count asserted > 0) -> weighted norms ||w*g|| = w||g|| -> G_task > 0 on all checkpoints and
  mean task_grad_share_weighted = G_t/(G_t+G_r+G_e) >= 0.5 (unweighted share also reported); first-layer
  input group grad norms recorded for all 5 strict groups (finite); mean over all checkpoints of
  ||d(ds_ampa)/d(M_env input)|| Jacobian norm on M_env!=0 touches > 0 (finite per checkpoint).
- Item 4: mid-life branch at trial 20: clone A keeps acquired s_ampa, clone B restores initial s_ampa only
  (all other state channels/tensors unchanged) -> frozen probe q_ro mean rate on 777 differs in expected
  direction (sign(q_A - q_B) == sign(s_mid - s_init)) on >= 75% of seeds with |s_mid - s_init| > 1e-3 (and
  >= 4 applicable seeds); post-life frozen probe mean q_ro difference between cont and no_learning is > 0
  on >= 75% of seeds with |life s_ampa delta| > 1e-3 (and >= 4 applicable seeds).
- Item 5: target_hz non-zero iff y_target==1 on [ro_start, ro_end) for scored trials, all such ticks
  strictly < out_start (M_env onset), for both full-episode val convention and training sub-window
  convention; fixed-s hard-spike segment-mean loss_task (unchanged bin_ids branch of
  functional_objective_loss with bin_ids selecting only y_target==1 ro segments on B=1 episodes)
  averaged over n_eps dev episodes is strictly lower at s0 + delta_s than s0 - delta_s.

Runs sequentially (no Pool). Engineering mode: is_scientific_result=False, zero experimental-search budget.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import inspect
import json
import math
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit import eng, eng_integ
from ncalive_brain.microcircuit.config import MicrocircuitConfig, STRICT_E_GROUPS
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import LadderTask, build_ladder_topology, probe_ladder_frozen_clone
from ncalive_brain.microcircuit.meta import differentiable_tau_rates, functional_objective_loss, rollout_window, tbptt_detach
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label
from ncalive_brain.microcircuit.tasks import seed_for_c_plus
from run_mc_eng_audit import smooth_surrogate_fd_check


def _make_batch_engine(cfg_d: dict[str, Any], B: int, ep_seed: int, rule_sd: dict[str, Any] | None = None, plasticity: bool = True, s_init: float | None = None) -> MicrocircuitEngine:
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    topo = build_ladder_topology("P0")
    e = MicrocircuitEngine(cfg, B=B, device="cpu", dtype=torch.float32, topology=topo)
    if rule_sd is not None:
        e.rule.load_state_dict(rule_sd)
    ss_b = [int(ep_seed) * 31 + b * 37 + 1000 for b in range(B)]
    cs_b = [int(seed_for_c_plus(0, int(ep_seed) + b * 131)) for b in range(B)]
    is_exc = torch.tensor(topo.phenotype_cell["is_exc"], dtype=torch.float32)
    task = LadderTask(
        cfg.task, float(cfg.plant.dt_ms), "P0", topo.positions, is_exc,
        stream_seed=ss_b[0], subset_seed=int(ep_seed) % 99991, phase_origin_tick=0, reversible=False,
        stream_seeds=ss_b, contingency_seeds=cs_b, contingency_seed=cs_b[0],
    )
    e.set_task(task)
    s_t = torch.full((B,), float(s_init), dtype=torch.float32) if s_init is not None else None
    eng.reset_engine_state_fresh(e, B, int(ep_seed), s_ampa_init=s_t)
    e.plasticity_enabled = bool(plasticity)
    e.modulator_gain = 1.0
    return e


def item1_forward_and_frozen(cfg_e_dict: dict[str, Any], rule_sd: dict[str, Any] | None, n_ticks: int = 500, seed_init: int = 551001) -> dict[str, Any]:
    B = 4
    e_s = _make_batch_engine(cfg_e_dict, B, seed_init, rule_sd=rule_sd, plasticity=True)
    e_h = _make_batch_engine(cfg_e_dict, B, seed_init, rule_sd=rule_sd, plasticity=True)
    e_l = _make_batch_engine(cfg_e_dict, B, seed_init, rule_sd=rule_sd, plasticity=True)
    e_s.rule.set_frozen(False)
    e_h.rule.set_frozen(True)
    e_l.rule.set_frozen(True)

    strength_idx = list(e_s.reg.strength_indices)
    lat_idx = list(e_s.reg.latent_indices)
    max_spk_diff = 0.0
    max_s_diff = 0.0
    max_lat_diff = 0.0
    all_binary = True
    for _t in range(int(n_ticks)):
        with torch.enable_grad():
            spk_s = e_s.step_one(surrogate=True, surrogate_temp=2.0).detach()
        with torch.no_grad():
            spk_h = e_h.step_one(surrogate=False).detach()
        max_spk_diff = max(max_spk_diff, float((spk_s - spk_h).abs().max().item()))
        if not bool(torch.all((spk_s == 0) | (spk_s == 1))) or not bool(torch.all((spk_h == 0) | (spk_h == 1))):
            all_binary = False
        ec_s, ec_h = e_s.state.edge_ch.detach(), e_h.state.edge_ch.detach()
        max_s_diff = max(max_s_diff, float((ec_s[:, :, strength_idx] - ec_h[:, :, strength_idx]).abs().max().item()))
        if lat_idx:
            max_lat_diff = max(max_lat_diff, float((ec_s[:, :, lat_idx] - ec_h[:, :, lat_idx]).abs().max().item()))

    e_l_sd_before = e_l.rule.state_dict()
    req_grad_all_false = all(not p.requires_grad for p in e_l.rule.parameters())
    with torch.no_grad():
        for _ in range(int(n_ticks)):
            e_l.step_one(surrogate=False)
    e_l_sd_after = e_l.rule.state_dict()
    frozen_life_ok = bool(req_grad_all_false and eng_integ.rule_sd_tensors_equal(e_l_sd_before, e_l_sd_after))

    checks = {
        "hard_spikes_equal_every_tick": max_spk_diff == 0.0,
        "spikes_binary_0_or_1": bool(all_binary),
        "s_channels_max_diff_lt_1e-5": max_s_diff < 1e-5,
        "e_lat_max_diff_lt_1e-4": max_lat_diff < 1e-4,
        "frozen_life_f_theta_bitwise_unchanged": frozen_life_ok,
    }
    return {
        "pass": bool(all(checks.values())), "checks": checks,
        "max_spike_diff": float(max_spk_diff), "max_s_diff_over_rollout": float(max_s_diff),
        "max_e_lat_diff_over_rollout": float(max_lat_diff), "final_s_diff": float((e_s.state.edge_ch.detach()[:, :, strength_idx] - e_h.state.edge_ch.detach()[:, :, strength_idx]).abs().max().item()),
        "n_ticks": int(n_ticks), "req_grad_all_false_in_frozen_life": bool(req_grad_all_false),
    }


def smooth_membrane_loss(eng_obj: MicrocircuitEngine, n_ticks: int) -> torch.Tensor:
    eng_obj.rule.set_frozen(False)
    eng_obj.rule.model.log_tau.requires_grad_(True)
    v_idx = int(eng_obj.reg.c_idx("v"))
    v_list = []
    with differentiable_tau_rates(eng_obj):
        for _ in range(int(n_ticks)):
            eng_obj.step_one(surrogate=True, surrogate_temp=2.0)
            v_list.append(eng_obj.state.cell_ch[:, :, v_idx])
    v_st = torch.stack(v_list, dim=0)
    soft_rate = torch.sigmoid((v_st + 55.0) / 2.0).mean()
    return soft_rate + 0.5 * (eng_obj.state.edge_ch[..., eng_obj.reg.e_idx("s_ampa")] ** 2).mean() * 0.01


def _source_calls_function(obj: Any, func_name: str) -> bool:
    tree = ast.parse(textwrap.dedent(inspect.getsource(obj)))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id == func_name:
                return True
            if isinstance(f, ast.Attribute) and f.attr == func_name:
                return True
    return False


def item2_grad_flow_and_fd(cfg_e_dict: dict[str, Any], hp: dict[str, Any]) -> dict[str, Any]:
    calls_in_rw = _source_calls_function(rollout_window, "tbptt_detach")
    calls_in_step = _source_calls_function(MicrocircuitEngine.step_one, "tbptt_detach")
    static_no_tbptt = bool(not calls_in_rw and not calls_in_step)

    cfg = MicrocircuitConfig.from_dict(cfg_e_dict)
    period = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    e_rt = _make_batch_engine(cfg_e_dict, int(hp.get("B", 8)), 661001, rule_sd=None, plasticity=True)
    e_rt.rule.set_frozen(False)
    e_rt.rule.model.log_tau.requires_grad_(True)
    _spk, _v = rollout_window(e_rt, 2 * period, surrogate=True, surrogate_temp=float(hp["surrogate_temp"]))
    edge_ch_req_grad = bool(e_rt.state.edge_ch.requires_grad)

    g_groups = _grad_groups_steps_local(cfg_e_dict, hp, n_steps=3, ep_seed=777001)
    group_keys = ["s_ampa_row_grad_norm", "e_lat_rows_grad_norm", "mod_env_input_col_grad_norm", "hidden_first_layer_grad_norm", "log_tau_grad_norm"]
    step_checks = {}
    for idx in (1, 2):
        row = g_groups["per_step"][idx]
        step_checks[f"step_{idx}_all_groups_finite_positive"] = bool(all(math.isfinite(float(row[k])) and float(row[k]) > 0.0 for k in group_keys))

    sfd = smooth_surrogate_fd_check(cfg_e_dict, ep_seed=888111)
    rows_fd = sfd["smooth_surrogate_fd_rows"]
    min_rel_err = min(float(r["rel_err"]) for r in rows_fd)
    best_row = min(rows_fd, key=lambda r: float(r["rel_err"]))
    sfd_ok = bool(sfd["analytic_grad_norm"] > 0.0 and min_rel_err < 0.05 and best_row["sign_agree"])

    # Multi-direction cosine between analytic gradient projections and central-FD directional derivatives
    cfg_fd = copy.deepcopy(cfg_e_dict)
    cfg_fd["params"]["edge_init_out_std"] = 0.05
    B_fd = 2
    T_sm = int(round(1.5 * period))
    e_g = _make_batch_engine(cfg_fd, B_fd, 888222, plasticity=True)
    e_g.rule.model.log_tau.requires_grad_(True)
    lg = smooth_membrane_loss(e_g, T_sm)
    lg.backward()
    g_vec = e_g.rule.model.mlp[0].weight.grad.detach().reshape(-1).clone()
    base_msd = {k: v.detach().clone() for k, v in e_g.rule.model.state_dict().items()}
    del e_g, lg

    K = 8
    G = torch.randn(g_vec.numel(), K, generator=torch.Generator().manual_seed(4242), dtype=torch.float64)
    Qm, _ = torch.linalg.qr(G, mode="reduced")
    U = Qm.to(dtype=torch.float32)  # [d, K] orthonormal columns
    a_vec = (U.T @ g_vec)  # [K] exact analytic directional derivatives along U

    def loss_at(eps_signed: float, col: torch.Tensor) -> float:
        e = _make_batch_engine(cfg_fd, B_fd, 888222, plasticity=True)
        e.rule.set_frozen(False)
        sd = {k: v.detach().clone() for k, v in base_msd.items()}
        sd["mlp.0.weight"] = (sd["mlp.0.weight"].reshape(-1) + eps_signed * col).reshape_as(sd["mlp.0.weight"])
        e.rule.model.load_state_dict(sd)
        e.rule.model.log_tau.requires_grad_(True)
        with torch.no_grad():
            val = float(smooth_membrane_loss(e, T_sm).detach().item())
        return val

    cos_rows = []
    for eps in (1e-3, 3e-4, 1e-4):
        f_vec = torch.zeros(K, dtype=torch.float32)
        for k in range(K):
            u_k = U[:, k]
            f_vec[k] = float((loss_at(eps, u_k) - loss_at(-eps, u_k)) / (2.0 * eps))
        cosv = float(torch.dot(a_vec, f_vec).item() / max(float(a_vec.norm().item() * f_vec.norm().item()), 1e-20))
        rel_l2 = float((f_vec - a_vec).norm().item() / max(float(a_vec.norm().item()), 1e-20))
        cos_rows.append({"eps": eps, "cos_analytic_vs_fd": cosv, "rel_l2_fd_vs_analytic": rel_l2})
    max_cos = max(float(r["cos_analytic_vs_fd"]) for r in cos_rows)
    cos_ok = bool(float(a_vec.norm().item()) > 0.0 and max_cos >= 0.8)

    checks = {
        "rollout_window_and_step_one_ast_no_tbptt_detach_call": static_no_tbptt,
        "step_one_ast_no_tbptt_detach_call": not bool(calls_in_step),
        "edge_ch_requires_grad_at_end_of_rollout_window": edge_ch_req_grad,
        **{k: v for k, v in step_checks.items()},
        "smooth_fd_non_vacuous_rel_err_lt_0p05": sfd_ok,
        "multi_direction_cos_ge_0p8": cos_ok,
    }
    return {
        "pass": bool(all(checks.values())), "checks": checks,
        "edge_ch_requires_grad_at_end_of_rollout_window": edge_ch_req_grad,
        "grad_groups_after_steps": g_groups, "step0_grad_group_norms": g_groups["per_step"][0],
        "smooth_surrogate_fd_check": sfd, "smooth_surrogate_min_rel_err": min_rel_err,
        "multi_direction_cos_rows": cos_rows, "max_cos_analytic_vs_fd": max_cos,
        "hard_spike_FD_note": "Hard-spike forward under STE is piecewise constant so finite differences at non-spike-jumping eps are 0 while STE analytic gradient is nonzero; FD equivalence is therefore verified on smooth membrane surrogate (never on 0=0).",
    }


def _grad_groups_steps_local(cfg_e_dict: dict[str, Any], hp: dict[str, Any], n_steps: int = 3, ep_seed: int = 777001) -> dict[str, Any]:
    B = 4
    e = _make_batch_engine(cfg_e_dict, B, ep_seed, plasticity=True)
    e.rule.set_frozen(False)
    e.rule.model.log_tau.requires_grad_(True)
    opt = torch.optim.Adam(e.rule.parameters(), lr=float(hp["lr"]))
    period = int(round(float(e.cfg.task.period_ms) / float(e.cfg.plant.dt_ms)))
    T_win = 4 * period
    history = []
    for step in range(int(n_steps)):
        ss_b = [int(ep_seed) * 31 + step * 1000 + b * 37 + 1000 for b in range(B)]
        cs_b = [int(seed_for_c_plus(0, int(ep_seed) + b * 131)) for b in range(B)]
        is_exc = torch.tensor(e.topo.phenotype_cell["is_exc"], dtype=torch.float32)
        task = LadderTask(e.cfg.task, float(e.cfg.plant.dt_ms), "P0", e.topo.positions, is_exc, stream_seed=ss_b[0], stream_seeds=ss_b, contingency_seeds=cs_b, contingency_seed=cs_b[0], phase_origin_tick=0, reversible=False)
        e.set_task(task)
        eng.reset_engine_state_fresh(e, B, int(ep_seed) + step * 991)
        e.plasticity_enabled = True
        e.rule.model.train()
        th, bids = task.loss_target_rate_hz_and_bins(0, T_win, B, float(hp["tgt_high_hz"]), float(hp["tgt_low_hz"]), first_scored_trial=0)
        assert int(bids.max().item()) == 3 and float(th.sum().item()) > 0.0, "gradient audit window must have nonzero target on cue-0 segments"
        opt.zero_grad(set_to_none=True)
        spk, v = rollout_window(e, T_win, surrogate=True, surrogate_temp=float(hp["surrogate_temp"]))
        loss, parts = functional_objective_loss(
            spk, v, e.state, th, task.readout_mask,
            w_task=float(hp["w_task"]), w_rate=float(hp["w_rate"]), w_energy=float(hp["w_energy"]),
            min_mean_rate_hz=float(hp["min_hz"]), max_mean_rate_hz=float(hp["max_hz"]), bin_ids=bids,
        )
        loss.backward()
        lins = [m for m in e.rule.model.mlp if isinstance(m, torch.nn.Linear)]
        fw = lins[0].weight.grad.detach()
        lw = lins[-1].weight.grad.detach()
        sl_ml = e.reg.edge_input_group_slices["mod_env"]
        row_norms = {on: float(lw[i].norm().item()) for i, on in enumerate(e.rule.out_names)}
        lt_g = e.rule.model.log_tau.grad
        history.append({
            "step": step, "loss_total": float(loss.detach().item()), "loss_task": float(parts["loss_task"]),
            "mean_rate_hz": float(parts["mean_rate_hz"]),
            "s_ampa_row_grad_norm": row_norms["s_ampa"],
            "e_lat_rows_grad_norm": float(sum(row_norms[n] ** 2 for n in e.rule.out_names if str(n).startswith("e_lat_")) ** 0.5),
            "mod_env_input_col_grad_norm": float(fw[:, sl_ml[0]:sl_ml[1]].norm().item()),
            "hidden_first_layer_grad_norm": float(fw.norm().item()),
            "log_tau_grad_norm": float(lt_g.norm().item()) if lt_g is not None else 0.0,
        })
        opt.step()
        tbptt_detach(e)
    return {"n_steps": int(n_steps), "window_trials": 4, "first_scored_trial": 0, "per_step": history}


def _term_grad_info(cfg_e_dict: dict[str, Any], rule_sd: dict[str, Any] | None, hp: dict[str, Any], term: str, ep_seed: int = 312001, B: int = 4) -> dict[str, Any]:
    e = _make_batch_engine(cfg_e_dict, B, ep_seed, rule_sd=rule_sd, plasticity=True)
    e.rule.set_frozen(False)
    e.rule.model.log_tau.requires_grad_(True)
    period = int(round(float(e.cfg.task.period_ms) / float(e.cfg.plant.dt_ms)))
    T_win = 4 * period
    if term == "task":
        wt, wr, we = 1.0, 0.0, 0.0
        w_scale = float(hp["w_task"])
    elif term == "rate":
        wt, wr, we = 0.0, 1.0, 0.0
        w_scale = float(hp["w_rate"])
    else:
        wt, wr, we = 0.0, 0.0, 1.0
        w_scale = float(hp["w_energy"])
    th, bids = e.task.loss_target_rate_hz_and_bins(0, T_win, B, float(hp["tgt_high_hz"]), float(hp["tgt_low_hz"]), first_scored_trial=0)
    assert int(bids.max().item()) == 3
    spk, v = rollout_window(e, T_win, surrogate=True, surrogate_temp=float(hp["surrogate_temp"]))
    loss_raw, parts = functional_objective_loss(
        spk, v, e.state, th, e.task.readout_mask, w_task=wt, w_rate=wr, w_energy=we,
        min_mean_rate_hz=float(hp["min_hz"]), max_mean_rate_hz=float(hp["max_hz"]), bin_ids=bids,
    )
    params = list(e.rule.parameters())
    grads = torch.autograd.grad(loss_raw, params, allow_unused=True)
    g_list = [g.detach() if g is not None else torch.zeros_like(p) for g, p in zip(grads, params)]
    g_raw_l2 = float(math.sqrt(max(sum(float((g ** 2).sum().item()) for g in g_list), 0.0)))
    lins = [m for m in e.rule.model.mlp if isinstance(m, torch.nn.Linear)]
    fw_idx = next(i for i, p in enumerate(params) if p is lins[0].weight)
    fw_grad_w = float(w_scale) * g_list[fw_idx]
    return {
        "g_raw_l2": g_raw_l2, "g_weighted_l2": abs(float(w_scale)) * g_raw_l2,
        "fw_grad_weighted": fw_grad_w, "slices": e.reg.edge_input_group_slices,
        "loss_task_raw": float(parts["loss_task"]), "th_nonzero_elements": int((th > 0).sum().item()),
    }


def _mod_env_jacobian_norm(cfg_e_dict: dict[str, Any], rule_sd: dict[str, Any] | None, seed: int, n_trials: int = 12) -> dict[str, Any]:
    topo = build_ladder_topology("P0")
    cfg = MicrocircuitConfig.from_dict(cfg_e_dict)
    e = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    if rule_sd is not None:
        e.rule.load_state_dict(rule_sd)
    is_exc = torch.tensor(topo.phenotype_cell["is_exc"], dtype=torch.float32)
    t = LadderTask(cfg.task, float(cfg.plant.dt_ms), "P0", topo.positions, is_exc)
    e.set_task(t)
    eng.reset_engine_state_fresh(e, 1, int(seed))
    e.plasticity_enabled = True
    e.rule.set_frozen(True)

    m_nz_x: list[torch.Tensor] = []
    orig_asm = e.rule.assemble_edge_inputs

    def wrap(state_, b_idx, e_pair, mat_p, pre_p, post_p, modulator_gain=1.0):
        x = orig_asm(state_, b_idx, e_pair, mat_p, pre_p, post_p, modulator_gain=modulator_gain)
        mv_row = state_.m_env[b_idx].detach()
        sel = mv_row.abs() > 1e-6
        if bool(sel.any()):
            m_nz_x.append(x.detach()[sel].clone())
        return x

    try:
        e.rule.assemble_edge_inputs = wrap  # type: ignore[method-assign]
        with torch.no_grad():
            for _ in range(int(n_trials) * int(e.task.period_ticks)):
                e.step_one(surrogate=False)
    finally:
        if "assemble_edge_inputs" in e.rule.__dict__:
            del e.rule.__dict__["assemble_edge_inputs"]

    if not m_nz_x:
        return {"jac_norm": 0.0, "n_m_rows": 0, "error": "no m_nonzero touches captured"}
    X = torch.cat(m_nz_x, dim=0)[:128].detach().clone().requires_grad_(True)
    amp_i = list(e.rule.out_names).index("s_ampa")
    sl = e.reg.edge_input_group_slices["mod_env"]
    ds_col = e.rule.model(X)[:, amp_i]
    g = torch.autograd.grad(ds_col.sum(), X)[0]
    mod_g = g[:, sl[0]:sl[1]]
    return {"jac_norm": float(mod_g.norm().item()), "jac_mean_abs": float(mod_g.abs().mean().item()), "n_m_rows": int(X.shape[0])}


def item3_loss_and_input_grads(cfg_e_dict: dict[str, Any], hp: dict[str, Any], rule_sds: list[dict[str, Any] | None]) -> dict[str, Any]:
    per_ckpt = []
    for ci, rsd in enumerate(rule_sds):
        info_t = _term_grad_info(cfg_e_dict, rsd, hp, "task")
        info_r = _term_grad_info(cfg_e_dict, rsd, hp, "rate")
        info_e = _term_grad_info(cfg_e_dict, rsd, hp, "energy")
        g_t_w = info_t["g_weighted_l2"]
        g_r_w = info_r["g_weighted_l2"]
        g_e_w = info_e["g_weighted_l2"]
        share_w = float(g_t_w / max(g_t_w + g_r_w + g_e_w, 1e-12))
        gt_r, gr_r, ge_r = info_t["g_raw_l2"], info_r["g_raw_l2"], info_e["g_raw_l2"]
        share_raw = float(gt_r / max(gt_r + gr_r + ge_r, 1e-12))
        fw_grad = info_t["fw_grad_weighted"]
        slices = info_t["slices"]
        group_grad_norms = {grp: float(fw_grad[:, slices[grp][0]:slices[grp][1]].norm().item()) for grp in STRICT_E_GROUPS}
        per_ckpt.append({
            "ckpt_index": ci, "g_task_weighted": g_t_w, "g_rate_weighted": g_r_w, "g_energy_weighted": g_e_w,
            "g_task_raw": gt_r, "g_rate_raw": gr_r, "g_energy_raw": ge_r,
            "task_grad_share_weighted": share_w, "task_grad_share_unweighted": share_raw,
            "task_loss_raw_value": info_t["loss_task_raw"], "th_nonzero_elements": info_t["th_nonzero_elements"],
            "first_layer_task_grad_norms_by_input_group_weighted": group_grad_norms,
        })

    shares = [c["task_grad_share_weighted"] for c in per_ckpt]
    gts = [c["g_task_weighted"] for c in per_ckpt]
    mean_share = float(np.mean(shares)) if shares else 0.0
    jac_rows = [_mod_env_jacobian_norm(cfg_e_dict, rsd, seed=770000 + i * 13) for i, rsd in enumerate(rule_sds)]
    jac_norms = [float(j["jac_norm"]) for j in jac_rows]
    mean_jac = float(np.mean(jac_norms)) if jac_norms else 0.0

    all_groups_finite = all(
        all(math.isfinite(v) for v in c["first_layer_task_grad_norms_by_input_group_weighted"].values())
        and set(c["first_layer_task_grad_norms_by_input_group_weighted"].keys()) == set(STRICT_E_GROUPS)
        for c in per_ckpt
    )
    checks = {
        "task_grad_positive_all_checkpoints": bool(all(g > 0.0 and math.isfinite(g) for g in gts)),
        "target_nonzero_in_every_task_window": bool(all(c["th_nonzero_elements"] > 0 for c in per_ckpt)),
        "mean_task_grad_share_weighted_ge_0p5": bool(mean_share >= 0.5),
        "all_5_input_group_task_grad_norms_finite": bool(all_groups_finite),
        "mean_ds_jacobian_wrt_M_env_input_nonzero": bool(mean_jac > 0.0 and math.isfinite(mean_jac) and all(math.isfinite(v) for v in jac_norms)),
    }
    return {
        "pass": bool(all(checks.values())), "checks": checks,
        "mean_task_grad_share_weighted": mean_share, "min_task_grad_share_weighted": float(min(shares)) if shares else 0.0,
        "per_ckpt_term_grads": per_ckpt,
        "per_ckpt_m_env_jacobian": jac_rows, "mean_m_env_jacobian_norm": mean_jac,
    }


def item4_one_ckpt_life_causal(ckpt_path: str, n_life: int = 40, n_probe: int = 40) -> dict[str, Any]:
    ck = load_checkpoint_file(ckpt_path, map_location="cpu")
    cfg_d = ck["cfg_dict"]
    rung = str(ck.get("rung", "P0"))
    life_init_sd = ck["life_init_engine_sd"]
    rule_meta = ck["rule_meta"]

    e_init = eng_integ.prepare_life_engine_for_mode(cfg_d, rung, life_init_sd, rule_meta, "contingent")
    sa_idx = int(e_init.reg.e_idx("s_ampa"))
    s_init_edges = e_init.state.edge_ch[0, :, sa_idx].detach().clone()
    s_init_mean = float(s_init_edges.mean().item())
    period = int(e_init.task.period_ticks)

    eng_mid = eng_integ.prepare_life_engine_for_mode(cfg_d, rung, life_init_sd, rule_meta, "contingent")
    eng_integ.run_life_ticks(eng_mid, (n_life // 2) * period)
    sd_mid = eng_mid.state_dict()
    s_mid_mean = float(eng_mid.state.edge_ch[0, :, sa_idx].detach().mean().item())

    eng_u = eng_integ.load_engine_from_snapshot_on_device(cfg_d, sd_mid, rung, "cpu")
    eng_s0 = eng_integ.load_engine_from_snapshot_on_device(cfg_d, sd_mid, rung, "cpu")
    with torch.no_grad():
        ec = eng_s0.state.edge_ch.clone()
        ec[:, :, sa_idx] = s_init_edges.view(1, -1)
        eng_s0.state.edge_ch = ec
    # Verify ONLY s_ampa differs between eng_u and eng_s0 stored edge_ch and all other state tensors identical
    only_s_amp_changed = bool(torch.equal(eng_u.state.cell_ch, eng_s0.state.cell_ch)) and bool(torch.equal(eng_u.state.spike_ring, eng_s0.state.spike_ring)) and bool(torch.equal(eng_u.state.edge_last_t, eng_s0.state.edge_last_t))
    s_other_diff = float((eng_u.state.edge_ch[0, :, 1:] - eng_s0.state.edge_ch[0, :, 1:]).abs().max().item()) if eng_u.state.edge_ch.shape[-1] > 1 else 0.0

    pu = probe_ladder_frozen_clone(eng_u, n_probe, stream_seed=777)
    ps0 = probe_ladder_frozen_clone(eng_s0, n_probe, stream_seed=777)
    q_mean_u = float(np.mean(np.asarray(pu["q_ro_rate_hz_per_trial"])))
    q_mean_s0 = float(np.mean(np.asarray(ps0["q_ro_rate_hz_per_trial"])))
    ds_mid = float(s_mid_mean - s_init_mean)
    q_diff_mid = float(q_mean_u - q_mean_s0)

    eng_life_c = eng_integ.prepare_life_engine_for_mode(cfg_d, rung, life_init_sd, rule_meta, "contingent")
    eng_life_nl = eng_integ.prepare_life_engine_for_mode(cfg_d, rung, life_init_sd, rule_meta, "no_learning")
    eng_integ.run_life_ticks(eng_life_c, n_life * period)
    eng_integ.run_life_ticks(eng_life_nl, n_life * period)
    s_delta_life = float(eng_life_c.state.edge_ch[0, :, sa_idx].detach().mean().item() - s_init_mean)
    plc = probe_ladder_frozen_clone(eng_life_c, n_probe, stream_seed=777)
    pln = probe_ladder_frozen_clone(eng_life_nl, n_probe, stream_seed=777)
    q_mean_c_life = float(np.mean(np.asarray(plc["q_ro_rate_hz_per_trial"])))
    q_mean_nl_life = float(np.mean(np.asarray(pln["q_ro_rate_hz_per_trial"])))
    q_diff_life = float(q_mean_c_life - q_mean_nl_life)

    return {
        "ckpt_path": ckpt_path, "seed": int(ck.get("seed", -1)),
        "s_init_mean": s_init_mean, "s_mid_mean": s_mid_mean, "ds_mid": ds_mid,
        "mid_clone_only_s_ampa_restored_verified": bool(only_s_amp_changed and s_other_diff == 0.0 and float(eng_s0.state.edge_ch[0, :, sa_idx].mean().item()) == s_init_mean),
        "q_mean_restored_diff_mid": q_diff_mid, "mid_direction_match": bool(ds_mid * q_diff_mid > 0.0),
        "life_s_delta_cont": s_delta_life, "life_probe_mean_q_diff_cont_vs_nl": q_diff_life,
        "life_probe_diff_nonzero_given_s_nonzero": bool(abs(q_diff_life) > 0.0) if abs(s_delta_life) > 1e-3 else True,
        "life_s_delta_abs_gt_1e-3": bool(abs(s_delta_life) > 1e-3), "ds_mid_abs_gt_1e-3": bool(abs(ds_mid) > 1e-3),
    }


def item4_aggregate(rows: list[dict[str, Any]], min_applicable: int = 4, min_frac: float = 0.75) -> dict[str, Any]:
    mid_rows = [r for r in rows if r["ds_mid_abs_gt_1e-3"]]
    life_rows = [r for r in rows if r["life_s_delta_abs_gt_1e-3"]]
    n_mid = len(mid_rows)
    n_life = len(life_rows)
    f_mid = sum(1 for r in mid_rows if r["mid_direction_match"]) / max(1, n_mid)
    f_life = sum(1 for r in life_rows if r["life_probe_diff_nonzero_given_s_nonzero"]) / max(1, n_life)
    checks = {
        "mid_only_s_ampa_restored_clean_all": all(r["mid_clone_only_s_ampa_restored_verified"] for r in rows),
        "mid_applicable_count_ge_min": n_mid >= int(min_applicable),
        "mid_predicted_direction_frac_ge_min": f_mid >= float(min_frac),
        "life_s_nonzero_applicable_count_ge_min": n_life >= int(min_applicable),
        "life_probe_diff_nonzero_given_s_nonzero_frac_ge_min": f_life >= float(min_frac),
    }
    return {
        "pass": bool(all(checks.values())), "checks": checks,
        "n_mid_applicable": n_mid, "frac_mid_direction_match": float(f_mid),
        "n_life_s_nonzero_applicable": n_life, "frac_life_probe_diff_nonzero_given_s_nonzero": float(f_life),
        "per_ckpt": rows,
    }


def item5_timing_and_s_fd(cfg_e_dict: dict[str, Any], hp: dict[str, Any], s0: float = 1.0, delta_s: float = 0.1, n_eps: int = 4, B: int = 16) -> dict[str, Any]:
    cfg = MicrocircuitConfig.from_dict(cfg_e_dict)
    topo = build_ladder_topology("P0")
    period = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    dt = float(cfg.plant.dt_ms)
    is_exc = torch.tensor(topo.phenotype_cell["is_exc"], dtype=torch.float32)
    ss = [3130 * 1009 + b * 41 for b in range(B)]
    cs = [int(seed_for_c_plus(0, 3130 + b * 19)) for b in range(B)]
    task = LadderTask(cfg.task, dt, "P0", topo.positions, is_exc, stream_seed=ss[0], stream_seeds=ss, contingency_seeds=cs, contingency_seed=cs[0], phase_origin_tick=0, reversible=False)
    ro_s, ro_e, out_s = int(task.ro_start_ticks), int(task.ro_end_ticks), int(task.out_start_ticks)

    def check_th(start_tick: int, T: int, first_tr: int) -> dict[str, Any]:
        th, bids = task.loss_target_rate_hz_and_bins(int(start_tick), int(T), B, float(hp["tgt_high_hz"]), float(hp["tgt_low_hz"]), first_scored_trial=int(first_tr))
        th_np = th.numpy()
        expected_nz = np.zeros((T, B), dtype=bool)
        for ti in range(int(T)):
            tg = int(start_tick) + ti
            rel = tg % period
            tr_idx = tg // period
            for b in range(B):
                yt = int(task.trial_info_at_tick(tg, stream_seed=ss[b], contingency_seed=cs[b])["y_target"])
                ok_in = (ro_s <= rel < ro_e) and (tr_idx >= int(first_tr))
                if yt == 1 and ok_in:
                    expected_nz[ti, b] = True
        nonzero = th_np != 0.0
        only_on_expected = bool(np.array_equal(nonzero, expected_nz))
        return {
            "only_nonzero_on_ytarget_scored_ro": only_on_expected,
            "all_ro_ticks_strictly_before_m_env_onset": bool(ro_e <= out_s),
            "ro_end_ticks": ro_e, "out_start_ticks": out_s,
        }

    val_chk = check_th(0, 16 * period, 1)
    sub_start = 4 * period
    sub_chk = check_th(sub_start, 3 * period, 4)
    T_eval = 10 * period
    n_eval_trials = 10

    def episode_c0_target_and_bins(task_one: LadderTask) -> tuple[torch.Tensor, torch.Tensor]:
        th_one, bids_all = task_one.loss_target_rate_hz_and_bins(0, T_eval, 1, float(hp["tgt_high_hz"]), float(hp["tgt_low_hz"]), first_scored_trial=0)
        bids_np = bids_all.numpy().copy()
        seg_map: dict[int, int] = {}
        new_bids = np.full((T_eval,), -1, dtype=np.int64)
        next_id = 0
        for ti in range(T_eval):
            rel = ti % period
            tr_idx = ti // period
            yt = int(task_one.trial_info_at_tick(ti)["y_target"])
            if yt == 1 and ro_s <= rel < ro_e and tr_idx < n_eval_trials:
                if tr_idx not in seg_map:
                    seg_map[tr_idx] = next_id
                    next_id += 1
                new_bids[ti] = seg_map[tr_idx]
        assert next_id > 0, "episode has zero cue-0 ro segments"
        bids_t = torch.from_numpy(new_bids)
        assert bool(torch.equal((th_one.reshape(-1) != 0), (bids_t >= 0))), "cue-0 target_hz must be nonzero exactly on selected cue-0 ro bins"
        return th_one, bids_t

    def mean_c0_loss_at_s(s_val: float) -> float:
        ls = []
        for ei in range(int(n_eps)):
            ep_seed = 991000 + ei * 733
            e = _make_batch_engine(cfg_e_dict, 1, ep_seed, plasticity=False, s_init=float(s_val))
            e.plasticity_enabled = False
            e.rule.set_frozen(True)
            with torch.no_grad():
                spk, v = rollout_window(e, T_eval, surrogate=False)
                th_one, bids_c0 = episode_c0_target_and_bins(e.task)
                _, parts = functional_objective_loss(
                    spk, v, e.state, th_one, e.task.readout_mask,
                    w_task=float(hp["w_task"]), w_rate=float(hp["w_rate"]), w_energy=float(hp["w_energy"]),
                    min_mean_rate_hz=float(hp["min_hz"]), max_mean_rate_hz=float(hp["max_hz"]),
                    task_loss_mask=None, bin_ids=bids_c0,
                )
            ls.append(float(parts["loss_task"]))
        return float(np.mean(ls))

    loss_at_s_minus = mean_c0_loss_at_s(s0 - delta_s)
    loss_at_s_plus = mean_c0_loss_at_s(s0 + delta_s)
    s_fd_ok = bool(loss_at_s_plus < loss_at_s_minus)

    checks = {
        "val_target_nonzero_only_on_ytarget_ro_and_ro_lt_menv": bool(val_chk["only_nonzero_on_ytarget_scored_ro"] and val_chk["all_ro_ticks_strictly_before_m_env_onset"] and val_chk["ro_end_ticks"] <= val_chk["out_start_ticks"]),
        "train_subwindow_target_nonzero_only_on_ytarget_ro_and_ro_lt_menv": bool(sub_chk["only_nonzero_on_ytarget_scored_ro"] and sub_chk["all_ro_ticks_strictly_before_m_env_onset"] and sub_chk["ro_end_ticks"] <= sub_chk["out_start_ticks"]),
        "loss_task_c0_lower_at_higher_s": s_fd_ok,
    }
    return {
        "pass": bool(all(checks.values())), "checks": checks,
        "val_window_target_check": val_chk, "train_subwindow_target_check": sub_chk,
        "s0": float(s0), "delta_s": float(delta_s), "n_eps": int(n_eps), "B": int(B),
        "loss_task_c0_at_s_minus_delta": loss_at_s_minus, "loss_task_c0_at_s_plus_delta": loss_at_s_plus,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--func-json", type=str, default="docs/data/mc_eng_func_eval.json")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    out_path = Path(args.out_json)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite: {out_path}")

    fdoc = json.loads((ROOT / args.func_json if not Path(args.func_json).is_absolute() else Path(args.func_json)).read_text(encoding="utf-8"))
    train_summaries = fdoc["train_summaries"]
    hp = dict(fdoc["hp_common"])
    cfg_e_dict = copy.deepcopy(train_summaries[0]["cfg_dict"])

    item1_rows = []
    rule_sds = []
    for i, ts in enumerate(train_summaries):
        ck = load_checkpoint_file(ts["ckpt_path"], map_location="cpu")
        rsd = ck["f_theta_sd_for_life"]
        rule_sds.append(rsd)
        r1 = item1_forward_and_frozen(cfg_e_dict, rsd, n_ticks=500, seed_init=551001 + i * 17)
        r1["label"] = ts["label"]
        item1_rows.append(r1)
        print(f"[audit item1 {ts['label']}] pass={r1['pass']} s_diff={r1['max_s_diff_over_rollout']:.2e} lat_diff={r1['max_e_lat_diff_over_rollout']:.2e}", flush=True)
    item1_agg = {"pass": bool(all(r["pass"] for r in item1_rows)), "per_ckpt": item1_rows}

    item2 = item2_grad_flow_and_fd(cfg_e_dict, hp)
    print(f"[audit item2] pass={item2['pass']} failed={[k for k,v in item2['checks'].items() if not v]} max_cos={item2['max_cos_analytic_vs_fd']:.4f} min_rel_err={item2['smooth_surrogate_min_rel_err']:.5f}", flush=True)

    item3 = item3_loss_and_input_grads(cfg_e_dict, hp, rule_sds)
    print(f"[audit item3] pass={item3['pass']} mean_share={item3['mean_task_grad_share_weighted']:.4f} mean_jac={item3['mean_m_env_jacobian_norm']:.5f}", flush=True)

    i4_rows = [item4_one_ckpt_life_causal(ts["ckpt_path"]) for ts in train_summaries]
    item4 = item4_aggregate(i4_rows)
    print(f"[audit item4] pass={item4['pass']} frac_mid_dir={item4['frac_mid_direction_match']:.3f} (n={item4['n_mid_applicable']}) frac_life_probe={item4['frac_life_probe_diff_nonzero_given_s_nonzero']:.3f} (n={item4['n_life_s_nonzero_applicable']})", flush=True)

    item5 = item5_timing_and_s_fd(cfg_e_dict, hp)
    print(f"[audit item5] pass={item5['pass']} loss_s_minus={item5['loss_task_c0_at_s_minus_delta']:.2f} loss_s_plus={item5['loss_task_c0_at_s_plus_delta']:.2f}", flush=True)

    audit_pass = bool(item1_agg["pass"] and item2["pass"] and item3["pass"] and item4["pass"] and item5["pass"])
    cfg_sha = hashlib.sha256(json.dumps(cfg_e_dict, sort_keys=True).encode("utf-8")).hexdigest()

    out_doc = {
        "record_type": "engineering_validation_final_causal_path_audit",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(), "func_json": str(args.func_json), "cfg_e_sha256": cfg_sha,
        "audit_end_to_end_causal_path_pass": audit_pass,
        "engineering_audit_pass": audit_pass,
        "sub_gates": {"item1_forward_and_frozen": item1_agg, "item2_grad_flow_and_fd": item2, "item3_loss_and_input_grads": item3, "item4_life_causal_updates": item4, "item5_target_timing_and_s_fd": item5},
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    out_path.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.log_eng_iteration({
        "kind": "ENG_final_causal_path_audit", "out_json": str(out_path.relative_to(ROOT)),
        "audit_end_to_end_causal_path_pass": audit_pass,
        "sub_pass": {k: bool(v["pass"]) for k, v in out_doc["sub_gates"].items()},
    })
    eng.assert_scientific_budgets_untouched()
    print(f"[final audit] audit_pass={audit_pass} sub={ {k: v['pass'] for k, v in out_doc['sub_gates'].items()} } wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
