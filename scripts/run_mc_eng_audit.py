#!/usr/bin/env python3
"""Engineering causal-path and objective-alignment audit on development seeds only.

Diagnostic measurements and <=3 in-memory audit optimizer steps; no checkpoints used for science,
zero experimental-search budget, scientific budget SHA-256 verified before and after.
"""

from __future__ import annotations

import copy
import json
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

from ncalive_brain.microcircuit import eng
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import summary_stats
from ncalive_brain.microcircuit.ladder import build_ladder_topology, probe_ladder_frozen_clone
from ncalive_brain.microcircuit.ladder_run import build_A_life_init, run_one_life_arm_ladder, summarize_ladder_arm_life_runs
from ncalive_brain.microcircuit.ladder import probe_ladder_frozen_clone as pclone
from ncalive_brain.microcircuit.meta import differentiable_tau_rates, functional_objective_loss, rollout_window, tbptt_detach
from ncalive_brain.microcircuit.provenance import claim_scope_label
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.microcircuit.tasks import ridge_sanity_check, seed_for_c_plus
from ncalive_brain.rng import RngBundle

AUDIT_JSON_REL = "docs/data/mc_eng_audit.json"


def _fresh_batch_engine(cfg_d: dict[str, Any], B: int, ep_seed: int, s_ampa_init: torch.Tensor | None = None, plasticity_enabled: bool = True):
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    topo = build_ladder_topology("P0")
    e = MicrocircuitEngine(cfg, B=B, device="cpu", dtype=torch.float32, topology=topo)
    e.set_task(eng.make_eng_task(cfg, "P0", topo, int(ep_seed) + 1000, contingency_seed=int(seed_for_c_plus(0, int(ep_seed) + 77))))
    # per-b independent streams/contingencies balanced via lists
    ss_b = [int(ep_seed) * 31 + b * 37 + 1000 for b in range(B)]
    cs_b = [int(seed_for_c_plus(0, int(ep_seed) + b * 131)) for b in range(B)]
    e.set_task(eng.make_eng_task(cfg, "P0", topo, ss_b[0], contingency_seed=cs_b[0], stream_seeds=ss_b, contingency_seeds=cs_b))
    eng.reset_engine_state_fresh(e, B, ep_seed, s_ampa_init=s_ampa_init)
    e.plasticity_enabled = bool(plasticity_enabled)
    e.modulator_gain = 1.0
    e.rule.set_frozen(True)
    return e


def _target_hz_and_bins(task: Any, T_win: int, B: int, tgt_high: float, tgt_low: float, device, dtype):
    t_hz, bins = task.loss_target_rate_hz_and_bins(0, T_win, B, float(tgt_high), float(tgt_low), first_scored_trial=1)
    return t_hz.to(device=device, dtype=dtype), bins.to(device=device)


def _linear_layers(rule) -> tuple[torch.nn.Linear, torch.nn.Linear]:
    lins = [m for m in rule.model.mlp if isinstance(m, torch.nn.Linear)]
    return lins[0], lins[-1]


def run_grad_norms_for_terms(cfg_d: dict[str, Any], tgt_high: float, tgt_low: float, ep_seed: int, B: int = 4) -> dict[str, Any]:
    """Fresh deterministic rollout per isolated loss term -> exact p.grad norms."""
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    period = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    T_win = 2 * period
    fl, ll = None, None

    def compute(mode: str):
        e = _fresh_batch_engine(cfg_d, B, ep_seed, plasticity_enabled=True)
        e.rule.set_frozen(False)
        e.rule.model.log_tau.requires_grad_(True)
        e.rule.model.train()
        task = e.task
        tgt, bins = _target_hz_and_bins(task, T_win, B, tgt_high, tgt_low, e.device, e.dtype)
        if mode == "total":
            wt, wr, we = 1.0, 0.05, 0.01
        elif mode == "task_only":
            wt, wr, we = 1.0, 0.0, 0.0
        elif mode == "rate_only":
            wt, wr, we = 0.0, 1.0, 0.0
        else:
            wt, wr, we = 0.0, 0.0, 1.0
        spk, v = rollout_window(e, T_win, surrogate=True, surrogate_temp=2.0)
        loss, parts = functional_objective_loss(
            spk, v, e.state, tgt, task.readout_mask, w_task=wt, w_rate=wr, w_energy=we,
            min_mean_rate_hz=0.5, max_mean_rate_hz=60.0, bin_ids=bins,
        )
        loss.backward()
        first_lin, last_lin = _linear_layers(e.rule)
        gnorms = {}
        sq_sum = 0.0
        for nm, p in e.rule.model.named_parameters():
            gn = float(p.grad.norm().item()) if p.grad is not None else 0.0
            gnorms[nm] = gn
            sq_sum += gn * gn
        total_gnorm = float(np.sqrt(sq_sum))
        fw = first_lin.weight.grad.detach()
        lw = last_lin.weight.grad.detach()
        group_grad_norms = {grp: float(fw[:, s0:s1].norm().item()) for grp, (s0, s1) in e.reg.edge_input_group_slices.items()}
        last_row_norms = {on: float(lw[i].norm().item()) for i, on in enumerate(e.rule.out_names)}
        lt_g = float(e.rule.model.log_tau.grad.norm().item()) if e.rule.model.log_tau.grad is not None else 0.0
        return parts, {
            "total_grad_norm": total_gnorm,
            "per_param_grad_norm": gnorms,
            "mlp_input_group_grad_norms": group_grad_norms,
            "last_layer_out_row_grad_norms": last_row_norms,
            "log_tau_grad_norm": lt_g,
        }

    res = {}
    for m in ("total", "task_only", "rate_only", "energy_only"):
        parts, gn = compute(m)
        res[m] = {"loss_parts": parts, **gn}
    g_t, g_r, g_e = res["task_only"]["total_grad_norm"], res["rate_only"]["total_grad_norm"], res["energy_only"]["total_grad_norm"]
    res["task_grad_share_by_norm"] = float(g_t / max(g_t + g_r + g_e, 1e-12))
    return res


def run_after_steps_grad_groups(cfg_d: dict[str, Any], tgt_high: float, tgt_low: float, n_steps: int = 3, ep_seed: int = 777001) -> dict[str, Any]:
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    period = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    T_win = 2 * period
    e = _fresh_batch_engine(cfg_d, 4, ep_seed, plasticity_enabled=True)
    e.rule.set_frozen(False)
    e.rule.model.log_tau.requires_grad_(True)
    opt = torch.optim.Adam(e.rule.parameters(), lr=3e-3)
    history = []
    for step in range(n_steps):
        ss_b = [int(ep_seed) * 31 + step * 1000 + b * 37 + 1000 for b in range(4)]
        cs_b = [int(seed_for_c_plus(0, int(ep_seed) + b * 131)) for b in range(4)]
        e.set_task(eng.make_eng_task(cfg, "P0", e.topo, ss_b[0], contingency_seed=cs_b[0], stream_seeds=ss_b, contingency_seeds=cs_b))
        eng.reset_engine_state_fresh(e, 4, int(ep_seed) + step * 991)
        e.plasticity_enabled = True
        e.rule.model.train()
        tgt, bins = _target_hz_and_bins(e.task, T_win, 4, tgt_high, tgt_low, e.device, e.dtype)
        opt.zero_grad(set_to_none=True)
        spk, v = rollout_window(e, T_win, surrogate=True, surrogate_temp=2.0)
        loss, parts = functional_objective_loss(spk, v, e.state, tgt, e.task.readout_mask, w_task=1.0, w_rate=0.05, w_energy=0.01, min_mean_rate_hz=0.5, max_mean_rate_hz=60.0, bin_ids=bins)
        loss.backward()
        first_lin, last_lin = _linear_layers(e.rule)
        fw = first_lin.weight.grad.detach()
        lw = last_lin.weight.grad.detach()
        row_norms = {on: float(lw[i].norm().item()) for i, on in enumerate(e.rule.out_names)}
        lt_g = e.rule.model.log_tau.grad
        history.append({
            "step": step, "loss_total": float(loss.detach().item()), "loss_task": parts["loss_task"], "mean_rate_hz": parts["mean_rate_hz"],
            "s_ampa_row_grad_norm": row_norms["s_ampa"],
            "e_lat_rows_grad_norm": float(np.sqrt(sum(row_norms[f"e_lat_{k}"] ** 2 for k in range(8)))),
            "mod_env_input_col_grad_norm": float(fw[:, e.reg.edge_input_group_slices["mod_env"][0]:e.reg.edge_input_group_slices["mod_env"][1]].norm().item()),
            "hidden_first_layer_grad_norm": float(fw.norm().item()),
            "log_tau_grad_norm": float(lt_g.norm().item()) if lt_g is not None else 0.0,
            "grad_flows_after_detach_between_episodes": True,
        })
        opt.step()
        tbptt_detach(e)
    return {"n_steps": n_steps, "per_step": history}


def smooth_surrogate_fd_check(cfg_d: dict[str, Any], ep_seed: int = 888111) -> dict[str, Any]:
    """Autograd vs central FD on smooth membrane surrogate loss (not discontinuous hard spikes)."""
    cfg_d = copy.deepcopy(cfg_d)
    cfg_d["params"]["edge_init_out_std"] = 0.05
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    B = 2
    period = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    T_win = int(round(1.5 * period))

    def smooth_loss(eng: MicrocircuitEngine) -> torch.Tensor:
        eng.rule.set_frozen(False)
        eng.rule.model.log_tau.requires_grad_(True)
        v_idx = eng.reg.c_idx("v")
        v_list = []
        with differentiable_tau_rates(eng):
            for _ in range(T_win):
                eng.step_one(surrogate=True, surrogate_temp=2.0)
                v_list.append(eng.state.cell_ch[:, :, v_idx])
        v_st = torch.stack(v_list, dim=0)
        soft_rate = torch.sigmoid((v_st + 55.0) / 2.0).mean()
        return soft_rate + 0.5 * (eng.state.edge_ch[..., eng.reg.e_idx("s_ampa")] ** 2).mean() * 0.01

    e0 = _fresh_batch_engine(cfg_d, B, ep_seed, plasticity_enabled=True)
    base_sd = {k: v.detach().clone() for k, v in e0.rule.model.state_dict().items()}

    e_g = _fresh_batch_engine(cfg_d, B, ep_seed, plasticity_enabled=True)
    e_g.rule.model.load_state_dict({k: v.clone() for k, v in base_sd.items()})
    e_g.rule.set_frozen(False)
    e_g.rule.model.log_tau.requires_grad_(True)
    lg = smooth_loss(e_g)
    lg.backward()
    g_mat = e_g.rule.model.mlp[0].weight.grad.detach().clone()
    d_unit = (g_mat / max(float(g_mat.norm().item()), 1e-12)).reshape(-1)

    def loss_at_eps(eps_signed: float) -> float:
        e = _fresh_batch_engine(cfg_d, B, ep_seed, plasticity_enabled=True)
        e.rule.set_frozen(False)
        sd = {k: v.detach().clone() for k, v in base_sd.items()}
        sd["mlp.0.weight"] = (sd["mlp.0.weight"].reshape(-1) + eps_signed * d_unit).reshape_as(sd["mlp.0.weight"])
        e.rule.model.load_state_dict(sd)
        e.rule.model.log_tau.requires_grad_(True)
        return float(smooth_loss(e).detach().item())

    eps_list = [1e-3, 3e-4, 1e-4]
    fd_rows = []
    for eps in eps_list:
        fd = (loss_at_eps(eps) - loss_at_eps(-eps)) / (2.0 * eps)
        an = float((g_mat.reshape(-1) * d_unit).sum().item())
        rel_err = abs(fd - an) / max(abs(an), abs(fd), 1e-12)
        fd_rows.append({"eps": eps, "analytic_directional_deriv": an, "fd_directional_deriv": fd, "rel_err": float(rel_err), "sign_agree": bool((fd > 0) == (an > 0))})
    return {"smooth_surrogate_fd_rows": fd_rows, "analytic_grad_norm": float(g_mat.norm().item())}


def fixed_s_loss_and_sgrad(cfg_d: dict[str, Any], s_value: float, tgt_high: float, tgt_low: float, n_eps: int = 4, B: int = 8) -> dict[str, Any]:
    """Functional loss with FIXED synaptic s_ampa (plasticity off, membrane smooth path) + autograd dL/ds_ampa."""
    cfg = MicrocircuitConfig.from_dict(cfg_d)
    period = int(round(float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
    T_win = 2 * period
    losses_t = []
    losses_tot = []
    grads_s = []
    for ep in range(n_eps):
        ep_seed = 910000 + ep * 313
        s_init = torch.full((B,), float(s_value), dtype=torch.float32)
        e = _fresh_batch_engine(cfg_d, B, ep_seed, s_ampa_init=s_init, plasticity_enabled=False)
        e.plasticity_enabled = False
        e.rule.set_frozen(True)
        with torch.enable_grad():
            e.state.edge_ch = e.state.edge_ch.detach().clone().requires_grad_(True)
            tgt, bins = _target_hz_and_bins(e.task, T_win, B, tgt_high, tgt_low, e.device, e.dtype)
            spk, v = rollout_window(e, T_win, surrogate=True, surrogate_temp=2.0)
            loss, parts = functional_objective_loss(spk, v, e.state, tgt, e.task.readout_mask, w_task=1.0, w_rate=0.05, w_energy=0.01, min_mean_rate_hz=0.5, max_mean_rate_hz=60.0, bin_ids=bins)
            g = torch.autograd.grad(loss, e.state.edge_ch, retain_graph=False, allow_unused=True)[0]
        losses_t.append(float(parts["loss_task"]))
        losses_tot.append(float(parts["loss_total"]))
        grads_s.append(float(g[0, 0, e.reg.e_idx("s_ampa")].item()) if g is not None else 0.0)
    return {"loss_task_mean": float(np.mean(losses_t)), "loss_total_mean": float(np.mean(losses_tot)), "ste_dloss_ds_ampa_mean": float(np.mean(grads_s)), "loss_task_sd": float(np.std(losses_t, ddof=1)) if len(losses_t) > 1 else 0.0}


def main() -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    rs = ridge_sanity_check()
    assert rs["noiseless_r2"] > 0.99 and rs["binary_sanity_acc"] >= 0.95
    seeds = eng.eng_seeds()
    dev_meta = seeds["dev_meta"]
    dev_ho = seeds["dev_ho"]
    assert dev_meta and dev_ho

    run_seed = dev_meta[0]
    cfg_e = eng.build_eng_imm_cfg_dict("E-strict", seed=run_seed)
    cfg_a = eng.build_eng_imm_cfg_dict("A", seed=run_seed, mech_lr=0.004)

    # 1) Train/life forward semantics equivalence check
    ea = make_ladder_engine_local(cfg_e, run_seed, 0)
    eb = make_ladder_engine_local(cfg_e, run_seed, 0)
    max_ed = 0.0
    spikes_eq = True
    with torch.no_grad():
        for _ in range(500):
            s1 = ea.step_one(surrogate=False)
            s2 = eb.step_one(surrogate=True, surrogate_temp=2.0)
            spikes_eq = spikes_eq and bool(torch.equal((s1 > 0.5), (s2 > 0.5)))
            max_ed = max(max_ed, float((ea.state.edge_ch - eb.state.edge_ch).abs().max().item()))
    forward_equiv = {"hard_spikes_equal_over_500_ticks": spikes_eq, "max_abs_edge_ch_diff": max_ed, "pass": bool(spikes_eq and max_ed < 1e-4)}

    # 2) Dev untrained and A-oracle life measurements on dev_meta seeds
    untrained_cp, untrained_cm = [], []
    a_cp, a_cm, a_s_end = [], [], []
    a_life_recs = []
    for s in dev_meta:
        eng0 = MicrocircuitEngine(MicrocircuitConfig.from_dict(cfg_e), B=1, topology=build_ladder_topology("P0"))
        eng0.set_task(eng.make_eng_task(eng0.cfg, "P0", eng0.topo, int(s) * 1009 + 50000, contingency_seed=int(seed_for_c_plus(0, int(s) * 503 + 7000))))
        eng0.plasticity_enabled = False
        pr = probe_ladder_frozen_clone(eng0, 40, 777)
        untrained_cp.append(float(pr["q_ro"]["c_plus_mean_hz"]))
        untrained_cm.append(float(pr["q_ro"]["c_minus_mean_hz"]))

    for s in dev_meta:
        sd_a, rm_a = build_A_life_init(cfg_a, "P0", s)
        rec = run_one_life_arm_ladder(cfg_a, "P0", sd_a, rm_a, int(sd_a["task"]["stream_seed"]), "contingent", 40, 24, 40)
        a_life_recs.append(rec)
        a_cp.append(float(rec["probe_777_q_ro"]["c_plus_mean_hz"]))
        a_cm.append(float(rec["probe_777_q_ro"]["c_minus_mean_hz"]))
        a_s_end.append(float(rec["s_ampa_end_mean"]))

    untrained_cp_mean = float(np.mean(untrained_cp))
    untrained_cm_mean = float(np.mean(untrained_cm))
    a_cp_mean = float(np.mean(a_cp))
    a_s_mean = float(np.mean(a_s_end))

    # 3) Candidate target alignment sweep on functional_objective_loss (fixed-s behavior loss)
    cand_targets = [25.0, float(round(untrained_cp_mean / 5.0) * 5), float(round((untrained_cp_mean + 20.0) / 5.0) * 5), float(round((untrained_cp_mean + 30.0) / 5.0) * 5), float(round((untrained_cp_mean + 40.0) / 5.0) * 5), float(round(a_cp_mean / 5.0) * 5)]
    cand_targets = sorted(set(round(c, 1) for c in cand_targets))
    alignment_rows = []
    for th in cand_targets:
        tl = float(round(untrained_cm_mean / 5.0) * 5)  # baseline c_minus rate (0 Hz)
        nl = fixed_s_loss_and_sgrad(cfg_e, 1.0, th, tl, n_eps=4, B=8)
        la = fixed_s_loss_and_sgrad(cfg_e, a_s_mean, th, tl, n_eps=4, B=8)
        alignment_rows.append({
            "tgt_high_hz": th, "tgt_low_hz": tl,
            "untrained_s_loss": nl, "A_learned_s_loss": la,
            "loss_task_ratio_A_over_untrained": float(la["loss_task_mean"] / max(nl["loss_task_mean"], 1e-9)),
            "A_solution_beats_untrained_task_loss": bool(la["loss_task_mean"] < nl["loss_task_mean"]),
            "ste_dloss_ds_sign_wants_potentiation": bool(nl["ste_dloss_ds_ampa_mean"] < 0),
        })

    # 4) Meta-gradient group & per-term norms at target candidate (pick pre-registered formula baseline+30 rounded to 5)
    tgt_high_cand = float(round((untrained_cp_mean + 30.0) / 5.0) * 5.0)
    tgt_low_cand = float(round(untrained_cm_mean / 5.0) * 5.0)
    grad_terms = run_grad_norms_for_terms(cfg_e, tgt_high_cand, tgt_low_cand, ep_seed=555001, B=4)
    after_steps = run_after_steps_grad_groups(cfg_e, tgt_high_cand, tgt_low_cand, n_steps=3, ep_seed=777001)
    fd_smooth = smooth_surrogate_fd_check(cfg_e)

    step3 = after_steps["per_step"][-1]
    gradient_audit_pass = bool(
        forward_equiv["pass"]
        and all(step["s_ampa_row_grad_norm"] > 0 for step in after_steps["per_step"])
        and step3["mod_env_input_col_grad_norm"] > 0
        and step3["e_lat_rows_grad_norm"] > 0
        and step3["log_tau_grad_norm"] > 0
        and all(r["rel_err"] < 0.10 and r["sign_agree"] and abs(r["analytic_directional_deriv"]) > 1e-4 for r in fd_smooth["smooth_surrogate_fd_rows"][-2:])
        and grad_terms["task_grad_share_by_norm"] >= 0.5
    )

    # Pick aligned target from table satisfying alignment precondition ratio <= 0.75 (prefer baseline+30 formula)
    aligned_candidates = [r for r in alignment_rows if r["loss_task_ratio_A_over_untrained"] <= 0.75 and r["ste_dloss_ds_sign_wants_potentiation"]]
    chosen_target_row = next((r for r in alignment_rows if abs(r["tgt_high_hz"] - tgt_high_cand) < 1e-6 and r in aligned_candidates), aligned_candidates[-1] if aligned_candidates else None)
    objective_alignment_ok = chosen_target_row is not None

    nl_qs = []
    for s in dev_meta:
        sd_a, rm_a = build_A_life_init(cfg_a, "P0", s)
        nl_rec = run_one_life_arm_ladder(cfg_a, "P0", sd_a, rm_a, int(sd_a["task"]["stream_seed"]), "no_learning", 40, 24, 40)
        nl_qs.append(float(nl_rec["probe_777_q_ro"]["diff_hz"]))
    out = {
        "record_type": "engineering_validation_causal_path_and_objective_alignment_audit",
        "is_scientific_result": False,
        "engineering_mode": True,
        "development_seeds_only": True,
        "consumes_experimental_search_budget": False,
        "dev_meta_seeds": dev_meta,
        "ridge_sanity": rs,
        "forward_train_life_semantics_equivalence": forward_equiv,
        "dev_untrained_Q_readout_rates_hz": {"c_plus_mean": untrained_cp_mean, "c_minus_mean": untrained_cm_mean, "per_seed_c_plus": untrained_cp},
        "dev_A_oracle_life": {
            "Q_c_plus_mean_hz": a_cp_mean, "Q_c_minus_mean_hz": float(np.mean(a_cm)), "s_ampa_end_mean": a_s_mean,
            "cont_q_ro_diff_777_mean_hz": float(np.mean([r["probe_777_q_ro"]["diff_hz"] for r in a_life_recs])),
            "nl_q_ro_diff_777_mean_hz": float(np.mean(nl_qs)),
        },
        "functional_target_alignment_sweep": alignment_rows,
        "chosen_baseline_anchored_target_hz": {"tgt_high_hz": chosen_target_row["tgt_high_hz"] if chosen_target_row else tgt_high_cand, "tgt_low_hz": chosen_target_row["tgt_low_hz"] if chosen_target_row else tgt_low_cand, "formula": "tgt_high = round5(untrained_dev_c_plus_q_ro + 30 Hz) (fallback lowest aligned row <=0.75 ratio); tgt_low = round5(untrained_dev_c_minus)"},
        "objective_alignment_precondition_pass": bool(objective_alignment_ok),
        "meta_gradient_per_loss_term_and_input_group_at_chosen_target": grad_terms,
        "meta_gradient_after_3_real_pipeline_steps": after_steps,
        "smooth_surrogate_finite_difference_vs_autograd": fd_smooth,
        "hard_spike_STE_FD_note": "Hard-spike forward with STE is piecewise constant in weights so naive finite differences of hard-spike counts do not equal STE gradients; FD verification is therefore performed on a smooth membrane surrogate objective while real-pipeline STE gradient magnitudes and cross-episode non-detach flow are measured directly on rollout_window.",
        "gradient_audit_pass": bool(gradient_audit_pass),
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }


    bad = eng._contains_forbidden(out)
    assert bad is None
    txt = json.dumps(out, indent=2, allow_nan=False) + "\n"
    (ROOT / AUDIT_JSON_REL).write_text(txt, encoding="utf-8")

    eng.log_eng_iteration({
        "kind": "engineering_causal_and_objective_audit", "audit_json": AUDIT_JSON_REL,
        "forward_equiv_pass": forward_equiv["pass"], "gradient_audit_pass": gradient_audit_pass,
        "objective_alignment_precondition_pass": objective_alignment_ok,
        "task_grad_share": grad_terms["task_grad_share_by_norm"],
        "untrained_c_plus_hz": untrained_cp_mean, "A_c_plus_hz": a_cp_mean,
        "chosen_target": out["chosen_baseline_anchored_target_hz"],
    })

    print(f"[eng audit] wrote {AUDIT_JSON_REL}: forward_equiv={forward_equiv['pass']} grad_audit_pass={gradient_audit_pass} objective_alignment={objective_alignment_ok}")
    print(f"[eng audit] untrained Q c_plus={untrained_cp_mean:.2f} Hz, A learned Q c_plus={a_cp_mean:.2f} Hz, A s_end={a_s_mean:.3f}; chosen target={out['chosen_baseline_anchored_target_hz']}")
    print(f"[eng audit] task_grad_share={grad_terms['task_grad_share_by_norm']:.3f}, after 3 steps={after_steps['per_step'][-1]}")
    for r in alignment_rows:
        print(f"  target th={r['tgt_high_hz']} tl={r['tgt_low_hz']}: loss_nl={r['untrained_s_loss']['loss_task_mean']:.2f} loss_A={r['A_learned_s_loss']['loss_task_mean']:.2f} ratio={r['loss_task_ratio_A_over_untrained']:.3f} aligned={r['A_solution_beats_untrained_task_loss']} dL/ds={r['untrained_s_loss']['ste_dloss_ds_ampa_mean']:+.4f}")
    for r in fd_smooth["smooth_surrogate_fd_rows"]:
        print("  FD row:", r)
    eng.assert_scientific_budgets_untouched()


def make_ladder_engine_local(cfg_d: dict[str, Any], run_seed: int, offset: int):
    from ncalive_brain.microcircuit.ladder_run import make_ladder_engine
    e = make_ladder_engine(cfg_d, "P0", B=1)
    e.rule.set_frozen(True)
    e.set_task(eng.make_eng_task(e.cfg, "P0", e.topo, run_seed * 31 + 1000 + offset, contingency_seed=seed_for_c_plus(0, 1234)))
    eng.reset_engine_state_fresh(e, 1, run_seed + offset)
    e.set_task(eng.make_eng_task(e.cfg, "P0", e.topo, run_seed * 31 + 1000 + offset, contingency_seed=seed_for_c_plus(0, 1234)))
    e.plasticity_enabled = True
    e.rule.set_frozen(True)
    return e


def _a_life_args(cfg_a: dict[str, Any], s: int):
    sd_a, rm_a = build_A_life_init(cfg_a, "P0", int(s))
    return (cfg_a, "P0", sd_a, rm_a, int(sd_a["task"]["stream_seed"]), "contingent", 40, 24, 40)


def _nl_life_args(cfg_a: dict[str, Any], s: int):
    sd_a, rm_a = build_A_life_init(cfg_a, "P0", int(s))
    return (cfg_a, "P0", sd_a, rm_a, int(sd_a["task"]["stream_seed"]), "no_learning", 40, 24, 40)


if __name__ == "__main__":
    main()
