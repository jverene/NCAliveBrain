"""Shared-local-event supervised gate training for EG-1 (development seeds ONLY, engineering mode).

Both A (MechanisticRule) and E (LearnedRule, strict E-strict diet unchanged) step through UNCHANGED
apply_plasticity_at_tick with identical local event inputs (exact post-physics spike_ring snapshot,
state.spike_now, state.m_env, arrival_pairs). Touch sets are identical at every tick by construction
(compute_touch_pairs depends on arrivals, spike_now, m_env, m_env_prev, none of which depend on edge
state). Ticks with no touches are skipped exactly: s_ampa has zero decay rate, _has_affine is False,
and m_env_prev is explicitly restored to m_env[t-1] before each active tick (unit-tested bitwise/
allclose against a full non-skipped 0..T-1 tick loop). Ticks with no touches are skipped exactly even
for A's decaying traces because lazy materialization uses elapsed time from edge_last_t.

Per-touch ds_ampa is supervised with a class-balanced loss plus an exact-teacher counterfactual
zero-modulator term: A satisfies f_A(x, M=0) = 0 identically for every local state x (ds = mech_lr *
m_sig * elig), so penalizing E's ds at M_env-input=0 toward 0 on m_nonzero states is exact teacher
regression whose target is the constant 0, never a teacher output tensor. Teacher values appear ONLY
in offline loss, never head inputs. Independent organisms are packed along batch dimension B (both
rules update each organism's rows independently).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import cpu_clone_tree, save_checkpoint_file
from ncalive_brain.microcircuit import eng
from ncalive_brain.microcircuit.config import MicrocircuitConfig, STRICT_E_GROUPS
from ncalive_brain.microcircuit.delivery import compute_arriving_pairs
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import LadderTask, build_ladder_topology
from ncalive_brain.microcircuit.meta import differentiable_tau_rates
from ncalive_brain.microcircuit.plasticity import LearnedRule, MechanisticRule, apply_plasticity_at_tick, compute_touch_pairs
from ncalive_brain.microcircuit.pool_context import boost_self
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.microcircuit.tasks import seed_for_c_plus
from ncalive_brain.rng import RngBundle

ENG_GATE_EVENTS_JSON_REL = "docs/data/mc_eng_gate_events_eval.json"
EVENT_GATE_LOSS_SPEC = (
    "ENG-GATE supervised per-touch shared-local-event ds_ampa loss on dev seeds: "
    "L = [mean_{m!=0}(ds_E - ds_A)^2 + w_leak*mean_{m==0}(ds_E)^2 + w_cf*mean_{m!=0}(ds_E_at_Menv_input0)^2] / D, "
    "D = mean_{m!=0}(ds_A)^2 + 1e-8 (detached per pack); counterfactual term target is exact constant 0 "
    "(A's exact law f_A(x, M=0)=0), not a teacher tensor; E head inputs strictly E-strict 5 groups; "
    "engineering diagnostic only, not E-strict functional, not emergence"
)


def _b_e_from_pre(pre_row: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    b_arr, e_arr = torch.nonzero(pre_row > 0.5, as_tuple=True)
    return b_arr.to(dtype=torch.long), e_arr.to(dtype=torch.long)


def build_shared_event_dataset(
    cfg_seed: int,
    stream_seeds: list[int],
    n_trials: int,
    mech_lr: float = 0.004,
    plasticity_on: bool = False,
    record_s_ampa: bool = False,
    rule_kind: str = "E-strict",
    plant_rule_sd: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record real plant local event arrays on dev streams and exact shared touch mask.

    When plasticity_on=True the recording plant runs with plasticity enabled (teacher closed-loop
    trajectory; use rule_kind='A' so the recording plant itself uses MechanisticRule teacher physics).
    Events recorded are the exact local inputs seen by apply_plasticity_at_tick inside step_one at tick t.
    """
    rule_for_plant = str(rule_kind)
    cfg_e_d = eng.build_eng_imm_cfg_dict(rule_for_plant if rule_for_plant in ("A", "E-strict") else "E-strict", seed=int(cfg_seed), mech_lr=mech_lr)
    cfg_e = MicrocircuitConfig.from_dict(cfg_e_d)
    B = len(stream_seeds)
    period_ticks = int(round(float(cfg_e.task.period_ms) / float(cfg_e.plant.dt_ms)))
    n_ticks = int(n_trials) * period_ticks
    topo = build_ladder_topology("P0")
    e = MicrocircuitEngine(cfg_e, B=B, device="cpu", dtype=torch.float32, topology=topo)
    is_exc = torch.tensor(topo.phenotype_cell["is_exc"], dtype=torch.float32)
    cs_list = [int(seed_for_c_plus(0, 5000 + b * 131 + int(cfg_seed) % 97)) for b in range(B)]
    task = LadderTask(
        cfg_e.task, float(cfg_e.plant.dt_ms), "P0", topo.positions, is_exc,
        stream_seeds=[int(s) for s in stream_seeds], contingency_seeds=cs_list,
        phase_origin_tick=0, reversible=False, contingency_seed=int(cs_list[0]),
    )
    if plant_rule_sd is not None:
        e.rule.load_state_dict(plant_rule_sd)
    eng.reset_engine_state_fresh(e, B, int(cfg_seed))
    e.set_task(task)
    e.plasticity_enabled = bool(plasticity_on)
    e.rule.set_frozen(True)

    pre_arr_np = np.zeros((n_ticks, B, int(topo.E)), dtype=np.float32)
    post_np = np.zeros((n_ticks, B, int(topo.N)), dtype=np.float32)
    m_np = np.zeros((n_ticks, B), dtype=np.float32)
    ring_np = np.zeros((n_ticks, B, int(e.state.spike_ring.shape[1]), int(topo.N)), dtype=np.float32)
    s_before_np = np.zeros((n_ticks, B, int(topo.E)), dtype=np.float32) if record_s_ampa else None

    with torch.no_grad():
        for t in range(n_ticks):
            b_a, e_a = compute_arriving_pairs(e.state, tick=t)
            if b_a.numel():
                pre_arr_np[t, b_a.cpu().numpy(), e_a.cpu().numpy()] = 1.0
            if record_s_ampa:
                s_before_np[t] = e.state.edge_ch[:, :, e.reg.e_idx("s_ampa")].detach().cpu().numpy()
            spk = e.step_one(surrogate=False)
            post_np[t] = spk.detach().cpu().numpy()
            m_np[t] = e.state.m_env.detach().cpu().numpy()
            ring_np[t] = e.state.spike_ring.detach().cpu().numpy()

    pre_t = torch.tensor(pre_arr_np, dtype=torch.float32)
    post_t = torch.tensor(post_np, dtype=torch.float32)
    m_t = torch.tensor(m_np, dtype=torch.float32)
    ring_t = torch.tensor(ring_np, dtype=torch.float32)

    st_probe = MicrocircuitState(cfg_e, e.reg, topo, B, torch.device("cpu"), torch.float32, RngBundle(int(cfg_seed) + 99), init_tick=0)
    touch_np = np.zeros((n_ticks, B, int(topo.E)), dtype=bool)
    arr_b_list, arr_e_list = [], []

    with torch.no_grad():
        for t in range(n_ticks):
            b_arr, e_arr = _b_e_from_pre(pre_t[t])
            arr_b_list.append(b_arr)
            arr_e_list.append(e_arr)
            st_probe.spike_ring = ring_t[t].clone()
            st_probe.spike_now = post_t[t].clone()
            st_probe.m_env = m_t[t].clone()
            st_probe.m_env_prev = m_t[t - 1].clone() if t > 0 else torch.zeros(B)
            st_probe._m_env_prev_last_tick = int(t) - 1
            st_probe.tick = int(t)
            tb, te, _, _ = compute_touch_pairs(
                st_probe, tick=t, plasticity_enabled=True, modulator_gain=1.0,
                touch_m_local=False, touch_m_env=True, arrival_pairs=(b_arr, e_arr),
            )
            if tb.numel():
                touch_np[t, tb.cpu().numpy(), te.cpu().numpy()] = True

    touch_t = torch.tensor(touch_np, dtype=torch.bool)
    active_ticks = torch.nonzero(touch_t.any(dim=2).any(dim=1), as_tuple=False).squeeze(-1).to(dtype=torch.long)
    assert int(active_ticks.numel()) > 0, "no active plasticity ticks recorded"

    out = {
        "pre_arr": pre_t, "post_now": post_t, "m_env": m_t, "ring_snap": ring_t,
        "touch_mask": touch_t, "active_ticks": active_ticks,
        "arr_b": arr_b_list, "arr_e": arr_e_list,
        "B": int(B), "E": int(topo.E), "T": int(n_ticks), "cfg_e_dict": cfg_e_d,
        "period_ticks": int(period_ticks), "stream_seeds_list": [int(s) for s in stream_seeds],
    }
    if record_s_ampa and s_before_np is not None:
        out["s_ampa_before_step"] = torch.tensor(s_before_np, dtype=torch.float32)
    return out


def _assert_replay_exact_for_rule(rule: Any, state: MicrocircuitState, s_idx: int) -> None:
    if isinstance(rule, LearnedRule):
        allowed_no_cell = set(STRICT_E_GROUPS)
        assert set(rule.reg.allowed_groups).issubset(allowed_no_cell), (
            f"learned rule uses input groups outside cell-independent set: {set(rule.reg.allowed_groups) - allowed_no_cell}"
        )
    if isinstance(rule, MechanisticRule):
        assert str(rule.cfg.plasticity.mech_mod_source) == "m_env", "replay assumes mech_mod_source == m_env"
        assert not bool(rule.cfg.mechanisms.synaptic_tag), "replay assumes synaptic_tag disabled"
    assert float(state.fixed_decay_rate[s_idx].item()) == 0.0 and not bool(state._has_affine), (
        "s_ampa must have zero decay rate and no affine target so ds = s_post - s_pre is exact impulse"
    )


def run_rule_on_shared_events(
    eng_obj: MicrocircuitEngine,
    ds_events: dict[str, Any],
    s_ampa_init: torch.Tensor | None = None,
    seed_init_rng: int = 1234,
    train_grad: bool = False,
    compute_cf: bool = False,
) -> dict[str, Any]:
    """Replay fixed shared local events on active ticks through UNCHANGED apply_plasticity_at_tick."""
    B = int(ds_events["B"])
    cfg = eng_obj.cfg
    rule = eng_obj.rule
    eng_obj.plasticity_enabled = True
    eng_obj.modulator_gain = 1.0
    s_idx = int(eng_obj.reg.e_idx("s_ampa"))
    sn_idx = int(eng_obj.reg.e_idx("s_nmda"))

    state = MicrocircuitState(cfg, rule.reg, eng_obj.topo, B, torch.device("cpu"), torch.float32, RngBundle(int(seed_init_rng)), init_tick=0)
    eng_obj.state = state
    rule.sync_tau_to_state(state)
    _assert_replay_exact_for_rule(rule, state, s_idx)
    if compute_cf:
        assert isinstance(rule, LearnedRule), "compute_cf uses assemble_edge_inputs wrapper (LearnedRule only)"

    if s_ampa_init is not None:
        with torch.no_grad():
            new_ec = state.edge_ch.clone()
            cur = new_ec[:, :, s_idx].clone()
            vals = s_ampa_init.view(B, 1).expand_as(cur) if s_ampa_init.dim() == 1 else s_ampa_init.expand_as(cur)
            exc = (eng_obj.topo.edge_src_is_exc > 0.5).view(1, -1)
            cur = torch.where(exc, vals, cur)
            new_ec[:, :, s_idx] = cur
            sn_idx = eng_obj.reg.e_idx("s_nmda")
            new_ec[:, :, sn_idx] = cur * float(cfg.plant.nmda_ratio_init) * eng_obj.topo.edge_src_is_exc.view(1, -1).to(torch.float32)
            state.edge_ch = new_ec
    s0 = state.edge_ch[:, :, s_idx].detach().clone()
    s_sn0 = state.edge_ch[:, :, sn_idx].detach().clone()

    active_list = [int(t) for t in ds_events["active_ticks"].tolist()]
    x_rows: list[torch.Tensor] = []
    b_rows: list[torch.Tensor] = []
    e_rows: list[torch.Tensor] = []
    scur_rows: list[torch.Tensor] = []
    scursn_rows: list[torch.Tensor] = []
    orig_asm = rule.assemble_edge_inputs if compute_cf else None

    if compute_cf:
        def _wrap(state_, b_idx, e_pair, mat_p, pre_p, post_p, modulator_gain=1.0):
            x = orig_asm(state_, b_idx, e_pair, mat_p, pre_p, post_p, modulator_gain=modulator_gain)
            x_rows.append(x)
            b_rows.append(b_idx.detach().clone())
            e_rows.append(e_pair.detach().clone())
            scur_rows.append(mat_p[:, s_idx].detach().clone())
            scursn_rows.append(mat_p[:, sn_idx].detach().clone())
            return x
        rule.assemble_edge_inputs = _wrap  # type: ignore[method-assign]

    s_list: list[torch.Tensor] = []
    ds_list: list[torch.Tensor] = []
    s_sn_list: list[torch.Tensor] = []
    ds_sn_list: list[torch.Tensor] = []
    m_list: list[torch.Tensor] = []
    touch_sub_list: list[torch.Tensor] = []
    try:
        ctx = torch.enable_grad() if train_grad else torch.no_grad()
        with ctx:
            with differentiable_tau_rates(eng_obj):
                for t in active_list:
                    st = eng_obj.state
                    st.spike_ring = ds_events["ring_snap"][t].clone()
                    st.spike_now = ds_events["post_now"][t].clone()
                    st.m_env = ds_events["m_env"][t].clone()
                    st.m_env_prev = (ds_events["m_env"][t - 1] if t > 0 else torch.zeros(B)).clone()
                    st._m_env_prev_last_tick = int(t) - 1
                    st.tick = int(t)
                    s_pre = st.edge_ch[:, :, s_idx].clone()
                    s_sn_pre = st.edge_ch[:, :, sn_idx].clone()
                    apply_plasticity_at_tick(
                        st, rule, tick=int(t), modulator_gain=1.0,
                        touch_m_local=False, touch_m_env=True, plasticity_enabled=True,
                        dense_reference=False, arrival_pairs=(ds_events["arr_b"][t], ds_events["arr_e"][t]),
                        local_mod_channel="m_local",
                    )
                    s_post = eng_obj.state.edge_ch[:, :, s_idx].clone()
                    s_sn_post = eng_obj.state.edge_ch[:, :, sn_idx].clone()
                    s_list.append(s_post)
                    ds_list.append(s_post - s_pre)
                    s_sn_list.append(s_sn_post)
                    ds_sn_list.append(s_sn_post - s_sn_pre)
                    m_list.append(st.m_env.clone())
                    touch_sub_list.append(ds_events["touch_mask"][t])

                touch_sub = torch.stack(touch_sub_list, dim=0)
                ds_full = torch.stack(ds_list, dim=0)
                m_full = torch.stack(m_list, dim=0)
                t_l, b_i, _ = torch.nonzero(touch_sub, as_tuple=True)
                ds_vec = ds_full[touch_sub]
                m_vec = m_full[t_l, b_i]

                ds_sn_full = torch.stack(ds_sn_list, dim=0)
                s_sn_full = torch.stack(s_sn_list, dim=0)
                ds_sn_vec = ds_sn_full[touch_sub]
                ds_cf_sn_vec = None
                ds_cf_vec = None
                max_batched_vs_step_err = 0.0
                if compute_cf:
                    assert len(x_rows) == len(active_list), f"captured {len(x_rows)} x tensors for {len(active_list)} active ticks"
                    X_all = torch.cat(x_rows, dim=0)
                    b_all = torch.cat(b_rows, dim=0)
                    e_all = torch.cat(e_rows, dim=0)
                    t_all = torch.cat([torch.full((int(xr.shape[0]),), li, dtype=torch.long) for li, xr in enumerate(x_rows)], dim=0)
                    assert torch.equal(b_all, b_i) and torch.equal(t_all, t_l) and int(X_all.shape[0]) == int(ds_vec.numel()), "captured x rows misaligned with touch mask rows"
                    pl = cfg.plasticity
                    sl = rule.reg.edge_input_group_slices["mod_env"]
                    amp_i = list(rule.out_names).index("s_ampa")
                    s_pre_mat = torch.cat(scur_rows, dim=0)
                    exc_all = eng_obj.topo.edge_src_is_exc[e_all].to(X_all.dtype)
                    out_all = rule.model(X_all)
                    s_min_v, s_max_a = float(pl.s_min), float(pl.s_max_ampa)
                    ds_pred_b = torch.clamp(s_pre_mat + out_all[:, amp_i] * exc_all, min=s_min_v, max=s_max_a) - s_pre_mat
                    max_batched_vs_step_err = float((ds_pred_b - ds_vec.detach()).abs().max().item())
                    X_cf = X_all.clone()
                    X_cf[:, sl[0]:sl[1]] = 0.0
                    out_cf = rule.model(X_cf)
                    ds_cf_vec = torch.clamp(s_pre_mat + out_cf[:, amp_i] * exc_all, min=s_min_v, max=s_max_a) - s_pre_mat
                    snm_i = list(rule.out_names).index("s_nmda")
                    s_max_sn = float(pl.s_max_nmda)
                    s_pre_sn_mat = torch.cat(scursn_rows, dim=0)
                    ds_sn_pred_b = torch.clamp(s_pre_sn_mat + out_all[:, snm_i] * exc_all, min=s_min_v, max=s_max_sn) - s_pre_sn_mat
                    max_batched_vs_step_err = max(max_batched_vs_step_err, float((ds_sn_pred_b - ds_sn_vec.detach()).abs().max().item()))
                    ds_cf_sn_vec = torch.clamp(s_pre_sn_mat + out_cf[:, snm_i] * exc_all, min=s_min_v, max=s_max_sn) - s_pre_sn_mat
    finally:
        if compute_cf and "assemble_edge_inputs" in rule.__dict__:
            del rule.__dict__["assemble_edge_inputs"]

    return {
        "t_active": torch.tensor(active_list, dtype=torch.long),
        "s": torch.stack(s_list, dim=0),
        "s_sn": s_sn_full,
        "s_sn0": s_sn0,
        "ds_sn_vec": ds_sn_vec,
        "ds_cf_sn_vec": ds_cf_sn_vec,
        "ds": ds_full,
        "m": m_full,
        "touch_sub": touch_sub,
        "ds_vec": ds_vec,
        "ds_cf_vec": ds_cf_vec,
        "m_vec": m_vec,
        "max_batched_vs_step_err": max_batched_vs_step_err,
        "s0": s0,
    }


def supervised_event_loss(
    run_e: dict[str, Any],
    ds_a_vec: torch.Tensor,
    w_leak: float = 1.0,
    w_cf: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    ds_a = ds_a_vec.detach()
    ds_e = run_e["ds_vec"]
    ds_cf = run_e["ds_cf_vec"]
    m_t = run_e["m_vec"].detach()
    m_nz = m_t.abs() > 1e-6
    m_z = ~m_nz
    if int(m_nz.sum().item()) == 0 or int(m_z.sum().item()) == 0:
        raise RuntimeError(f"event batch missing m_nonzero or m_zero touches: {int(m_nz.sum())} vs {int(m_z.sum())}")
    denom = (ds_a[m_nz] ** 2).mean().clamp(min=1e-8).detach()
    fit_mse = ((ds_e[m_nz] - ds_a[m_nz]) ** 2).mean()
    leak_mse = (ds_e[m_z] ** 2).mean()
    cf_mse = (ds_cf[m_nz] ** 2).mean()
    loss = fit_mse / denom + float(w_leak) * leak_mse / denom + float(w_cf) * cf_mse / denom
    parts = {
        "loss_total": float(loss.detach().item()),
        "nmse_fit_mnz": float((fit_mse / denom).detach().item()),
        "nmse_leak_mz": float((leak_mse / denom).detach().item()),
        "nmse_cf_mnz": float((cf_mse / denom).detach().item()),
        "ds_rmse_total_touched": float(((ds_e - ds_a) ** 2).mean().sqrt().detach().item()),
        "teacher_ds_rms_mnz": float(denom.sqrt().detach().item()),
        "n_touch_mnz": int(m_nz.sum().item()),
        "n_touch_mz": int(m_z.sum().item()),
    }
    return loss, parts


def eval_rule_on_events(
    rule_sd: dict[str, Any] | None,
    cfg_e_dict: dict[str, Any],
    cfg_a_dict: dict[str, Any],
    events_list: list[dict[str, Any]],
    s_init_per_dataset: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run frozen E and A teacher on identical shared events and compare ds on identical touches."""
    topo = build_ladder_topology("P0")
    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    eng_e = MicrocircuitEngine(cfg_e, B=int(events_list[0]["B"]), device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=int(events_list[0]["B"]), device="cpu", dtype=torch.float32, topology=topo)
    if rule_sd is not None:
        eng_e.rule.load_state_dict(rule_sd)
    eng_e.rule.set_frozen(True)
    eng_a.rule.set_frozen(True)
    eng_e.rule.model.eval()

    ds_pred_all, ds_tch_all, ds_cf_all, m_all, s_corr_list, s_rmse_list = [], [], [], [], [], []
    max_x_match_err = 0.0

    for di, ev in enumerate(events_list):
        s_init = s_init_per_dataset[di] if s_init_per_dataset is not None else None
        run_a = run_rule_on_shared_events(eng_a, ev, s_ampa_init=s_init, train_grad=False, compute_cf=False)
        run_e = run_rule_on_shared_events(eng_e, ev, s_ampa_init=s_init, train_grad=False, compute_cf=True)
        max_x_match_err = max(max_x_match_err, float(run_e["max_batched_vs_step_err"]))
        tm_sub = run_e["touch_sub"]
        assert torch.equal(tm_sub, run_a["touch_sub"]), "E and A touch masks diverged during replay"

        ds_pred_all.append(run_e["ds_vec"].numpy())
        ds_tch_all.append(run_a["ds_vec"].numpy())
        ds_cf_all.append(run_e["ds_cf_vec"].numpy())
        m_all.append(run_e["m_vec"].numpy())

        sa_tr = run_a["s"].numpy().reshape(-1)
        se_tr = run_e["s"].numpy().reshape(-1)
        s_corr_list.append(float(np.corrcoef(sa_tr, se_tr)[0, 1]) if float(np.std(sa_tr)) > 1e-12 and float(np.std(se_tr)) > 1e-12 else 0.0)
        s_rmse_list.append(float(np.sqrt(np.mean((sa_tr - se_tr) ** 2))))

    assert max_x_match_err < 1e-5, f"batched head ds diverged from committed step ds: {max_x_match_err}"
    return {
        "ds_pred": np.concatenate(ds_pred_all),
        "ds_teacher": np.concatenate(ds_tch_all),
        "ds_cf0": np.concatenate(ds_cf_all),
        "m_val": np.concatenate(m_all),
        "s_traj_corr_mean": float(np.mean(s_corr_list)),
        "s_traj_rmse_mean": float(np.mean(s_rmse_list)),
        "max_head_eval_vs_committed_ds_err": max_x_match_err,
    }


def gate_event_metrics(data: dict[str, Any], train_data: dict[str, Any] | None = None) -> dict[str, Any]:
    base = eng.gate_metrics_from_arrays(data, train_data=train_data)
    base["s_traj_corr_with_A_on_events"] = float(data.get("s_traj_corr_mean", 0.0))
    base["s_traj_rmse_vs_A_on_events"] = float(data.get("s_traj_rmse_mean", 0.0))
    return base


def train_eng_event_gate(job: dict[str, Any]) -> dict[str, Any]:
    """Train LearnedRule on fixed packed shared local event datasets with per-touch gate loss."""
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    label = str(job["label"])
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    group_reps = int(hp.get("group_reps", 4))
    n_train_packs = int(hp.get("n_train_packs", hp.get("n_train_event_batches", 2)))
    n_trials_ev = int(hp.get("n_trials_per_batch", 12))
    s_lo = float(hp.get("s_init_lo", 0.7))
    s_hi = float(hp.get("s_init_hi", 1.3))

    train_packs: list[dict[str, Any]] = []
    for pi in range(n_train_packs):
        stream_seeds = [
            int(s) * 1009 + pi * 65536 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
            for gi in range(group_reps) for s in hp["train_seeds"]
        ]
        ds = build_shared_event_dataset(int(hp["train_run_seed"]), stream_seeds, n_trials=n_trials_ev, mech_lr=float(hp.get("teacher_mech_lr", 0.004)))
        ds["s_init_fixed"] = torch.linspace(s_lo, s_hi, int(ds["B"]), dtype=torch.float32)
        ds["stream_seeds_list"] = list(stream_seeds)
        train_packs.append(ds)

    val_batches: list[dict[str, Any]] = []
    for bi in range(2):
        stream_seeds = [int(s) * 3571 + bi * 5003 + 77 for s in hp["val_seeds"]]
        val_batches.append(build_shared_event_dataset(int(hp["val_seeds"][0]), stream_seeds, n_trials=n_trials_ev, mech_lr=float(hp.get("teacher_mech_lr", 0.004))))

    cfg_e_dict = train_packs[0]["cfg_e_dict"]
    cfg_e_dict["params"]["edge_init_out_std"] = float(hp.get("edge_init_out_std", 0.02))
    cfg_e_dict["params"]["rule_init_seed"] = int(hp["train_run_seed"]) * 1000003 + 55001
    cfg_a_dict = eng.build_eng_imm_cfg_dict("A", int(hp["train_run_seed"]), mech_lr=float(hp.get("teacher_mech_lr", 0.004)))

    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology("P0")
    B = int(train_packs[0]["B"])

    eng_e = MicrocircuitEngine(cfg_e, B=B, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=B, device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.set_frozen(False)
    eng_a.rule.set_frozen(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))

    pack_a_runs = [
        run_rule_on_shared_events(eng_a, ev, s_ampa_init=ev["s_init_fixed"], train_grad=False, compute_cf=False)
        for ev in train_packs
    ]
    pack_a_vecs = [r["ds_vec"].detach().clone() for r in pack_a_runs]

    w_leak = float(hp.get("w_leak", 1.0))
    w_cf = float(hp.get("w_cf", 1.0))

    def eval_batches_loss() -> dict[str, float]:
        s_inits = [torch.full((int(ev["B"]),), 1.0, dtype=torch.float32) for ev in val_batches]
        out = eval_rule_on_events(eng_e.rule.state_dict(), cfg_e_dict, cfg_a_dict, val_batches, s_inits)
        p, t, cf, m = out["ds_pred"], out["ds_teacher"], out["ds_cf0"], out["m_val"]
        mnz = np.abs(m) > 1e-6
        mz = ~mnz
        denom = max(float(np.mean(t[mnz] ** 2)), 1e-8)
        loss = float(
            np.mean((p[mnz] - t[mnz]) ** 2) / denom
            + w_leak * np.mean(p[mz] ** 2) / denom
            + w_cf * np.mean(cf[mnz] ** 2) / denom
        )
        return {
            "val_loss": loss,
            "val_nmse_fit_mnz": float(np.mean((p[mnz] - t[mnz]) ** 2) / denom),
            "val_nmse_leak_mz": float(np.mean(p[mz] ** 2) / denom),
            "val_nmse_cf_mnz": float(np.mean(cf[mnz] ** 2) / denom),
            "val_rmse_leak_mz": float(np.sqrt(np.mean(p[mz] ** 2))),
        }

    base_val = eval_batches_loss()
    best_val = float("inf")
    best_sd = None
    best_update = 0
    val_hist = [base_val["val_loss"]]
    val_curve = [{"update": 0, **base_val}]
    curve = []
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0

    lr_min = float(hp.get("lr_min_frac", 0.2))
    max_updates = int(hp["max_updates"])
    min_updates = int(hp["min_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    mg = float(hp["max_grad_norm"])

    for ep in range(max_updates):
        frac = ep / max(1, max_updates - 1)
        lr_ep = float(hp["lr"]) * (lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr_ep

        pi = ep % len(train_packs)
        opt.zero_grad(set_to_none=True)
        run_e = run_rule_on_shared_events(eng_e, train_packs[pi], s_ampa_init=train_packs[pi]["s_init_fixed"], train_grad=True, compute_cf=True)
        loss, parts = supervised_event_loss(run_e, pack_a_vecs[pi], w_leak=w_leak, w_cf=w_cf)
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
            gn = -1.0
        parts["epoch"] = ep
        parts["gn"] = gn
        parts["lr"] = lr_ep
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_batches_loss()
            vloss = vp["val_loss"]
            val_hist.append(vloss)
            val_curve.append({"update": ep + 1, **vp})
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            if (ep + 1) % max(eval_every * 5, 100) == 0 or ep == 0:
                print(f"[ENG-GATE {label}] ep {ep+1}/{max_updates} train={parts['loss_total']:.4f} (fit={parts['nmse_fit_mnz']:.3f} leak={parts['nmse_leak_mz']:.4f} cf={parts['nmse_cf_mnz']:.4f}) val={vloss:.4f} (fit={vp['val_nmse_fit_mnz']:.3f} leak={vp['val_nmse_leak_mz']:.4f} cf={vp['val_nmse_cf_mnz']:.4f}) best={best_val:.4f}@{best_update} wall={time.perf_counter()-t0:.1f}s", flush=True)
            if len(val_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_hist[-(patience_evals + 1)]
                cur = val_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    b_tr = min(4, int(train_packs[0]["B"]))
    train_eval_ds = build_shared_event_dataset(
        int(hp["train_run_seed"]), list(train_packs[0]["stream_seeds_list"][:b_tr]),
        n_trials=n_trials_ev, mech_lr=float(hp.get("teacher_mech_lr", 0.004)),
    )
    pack0_out = eval_rule_on_events(
        best_sd, cfg_e_dict, cfg_a_dict, [train_eval_ds], [train_packs[0]["s_init_fixed"][:b_tr].clone()]
    )
    train_pack0_arrays = {
        "ds_pred": pack0_out["ds_pred"], "ds_teacher": pack0_out["ds_teacher"],
        "ds_cf0": pack0_out["ds_cf0"], "m_val": pack0_out["m_val"],
    }
    out_dir = eng.ENG_DIR / "sup_events"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_shared_event_gate_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "label": label, "arm": "ENG-SUP", "mechanism_origin": "distilled_from_teacher",
        "training_signal": EVENT_GATE_LOSS_SPEC,
        "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict, "hp": dict(hp),
        "best_sd": best_sd, "best_update": best_update, "best_val_loss": best_val,
        "baseline_untrained_val_loss": base_val["val_loss"], "final_val_loss": val_hist[-1],
        "curve": curve, "val_curve": val_curve,
        "converged_stop": bool(converged_stop), "n_updates_executed": n_done, "nonfinite_steps": nonfinite_steps,
        "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path),
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["val_loss"],
        "final_val_loss": val_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "wall_sec": ckpt["wall_sec"],
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
        "train_pack0_arrays": train_pack0_arrays,
    }


CLOSED_LOOP_SUP_JSON_REL = "docs/data/mc_eng_gate_closed_sup_eval.json"


def slice_event_dataset(ds_full: dict[str, Any], start_tick: int, n_ticks: int) -> dict[str, Any]:
    """Slice [start_tick, start_tick+n_ticks) of a recorded shared-event trajectory into local indices."""
    t0 = int(start_tick)
    t1 = t0 + int(n_ticks)
    assert 0 <= t0 < t1 <= int(ds_full["T"]), f"slice [{t0},{t1}) out of range T={ds_full['T']}"
    touch_sl = ds_full["touch_mask"][t0:t1].clone()
    active_local = torch.nonzero(touch_sl.any(dim=2).any(dim=1), as_tuple=False).squeeze(-1).to(dtype=torch.long)
    assert int(active_local.numel()) > 0, f"slice [{t0},{t1}) has zero active ticks"
    out = {
        "pre_arr": ds_full["pre_arr"][t0:t1].clone(),
        "post_now": ds_full["post_now"][t0:t1].clone(),
        "m_env": ds_full["m_env"][t0:t1].clone(),
        "ring_snap": ds_full["ring_snap"][t0:t1].clone(),
        "touch_mask": touch_sl,
        "active_ticks": active_local,
        "arr_b": list(ds_full["arr_b"][t0:t1]),
        "arr_e": list(ds_full["arr_e"][t0:t1]),
        "B": int(ds_full["B"]), "E": int(ds_full["E"]), "T": int(t1 - t0),
        "period_ticks": int(ds_full.get("period_ticks", 90)),
    }
    if "s_ampa_before_step" in ds_full:
        out["s_init_teacher"] = ds_full["s_ampa_before_step"][t0].clone()
    return out


def _pack_numpy_loss(out: dict[str, Any], w_leak: float, w_cf: float) -> dict[str, float]:
    p, t, cf, m = out["ds_pred"], out["ds_teacher"], out["ds_cf0"], out["m_val"]
    mnz = np.abs(m) > 1e-6
    mz = ~mnz
    denom = max(float(np.mean(t[mnz] ** 2)), 1e-8)
    return {
        "loss": float(
            np.mean((p[mnz] - t[mnz]) ** 2) / denom
            + w_leak * np.mean(p[mz] ** 2) / denom
            + w_cf * np.mean(cf[mnz] ** 2) / denom
        ),
        "nmse_fit_mnz": float(np.mean((p[mnz] - t[mnz]) ** 2) / denom),
        "nmse_leak_mz": float(np.mean(p[mz] ** 2) / denom),
        "nmse_cf_mnz": float(np.mean(cf[mnz] ** 2) / denom),
    }


def train_eng_closed_loop_gate(job: dict[str, Any]) -> dict[str, Any]:
    """Train ENG-SUP LearnedRule from random init on mixed teacher closed-loop-stage slices and open-loop pack.

    Fixed pre-declared protocol (E-N3): 6 closed-loop slices from one 180-trial A closed-loop
    trajectory per train_run_seed at start trials [0,30,60,95,135,165], each 12 trials with
    s_init = A's exact s_ampa at slice start per organism; plus 1 open-loop retention pack (12 trials,
    B=16) with s_init linspace(0.7, 1.3, 16). Validation checkpoint selection uses mean loss over 4
    fixed val packs: 2 open-loop val batches (same formula as v2, s_init=1.0) and 2 closed-loop val
    slices (start trials [30, 120]) from an independent A closed-loop run on val_seeds. All datasets
    are built once per worker before training (deterministic); A replay labels precomputed once.
    """
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    label = str(job["label"])
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    group_reps = int(hp.get("group_reps", 4))
    mech_lr = float(hp.get("teacher_mech_lr", 0.004))
    slice_n_trials = int(hp.get("slice_n_trials", 12))
    s_lo, s_hi = float(hp.get("s_init_lo", 0.7)), float(hp.get("s_init_hi", 1.3))
    cl_total = int(hp.get("closed_loop_total_trials", 180))
    cl_starts = [int(x) for x in hp.get("closed_loop_start_trials", [0, 30, 60, 95, 135, 165])]
    val_cl_total = int(hp.get("val_closed_total_trials", 135))
    val_cl_starts = [int(x) for x in hp.get("val_closed_start_trials", [30, 120])]
    open_n_trials = int(hp.get("open_retention_n_trials", 12))

    period_ticks = 90
    train_cl_streams = [
        int(s) * 1009 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    cl_full = build_shared_event_dataset(
        int(hp["train_run_seed"]), train_cl_streams, n_trials=cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    period_ticks = int(cl_full["period_ticks"])
    assert int(cl_full["active_ticks"].numel()) > 0

    train_packs: list[dict[str, Any]] = []
    for st_tr in cl_starts:
        ev = slice_event_dataset(cl_full, st_tr * period_ticks, slice_n_trials * period_ticks)
        ev["s_init_vec"] = ev["s_init_teacher"]
        ev["pack_kind"] = "closed_loop_teacher_slice"
        train_packs.append(ev)

    open_streams = [
        int(s) * 1009 + gi * 31337 + 777777 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    open_pack = build_shared_event_dataset(int(hp["train_run_seed"]), open_streams, n_trials=open_n_trials, mech_lr=mech_lr)
    open_pack["s_init_vec"] = torch.linspace(s_lo, s_hi, int(open_pack["B"]), dtype=torch.float32)
    open_pack["pack_kind"] = "open_loop_retention"
    train_packs.append(open_pack)

    val_open_packs: list[dict[str, Any]] = []
    for bi in range(2):
        vss = [int(s) * 3571 + bi * 5003 + 77 for s in hp["val_seeds"]]
        vev = build_shared_event_dataset(int(hp["val_seeds"][0]), vss, n_trials=open_n_trials, mech_lr=mech_lr)
        vev["s_init_vec"] = torch.ones(int(vev["B"]), dtype=torch.float32)
        val_open_packs.append(vev)

    val_cl_streams = [int(s) * 3571 + gi * 31337 + 77 for gi in range(group_reps) for s in hp["val_seeds"]]
    val_cl_full = build_shared_event_dataset(
        int(hp["val_seeds"][0]), val_cl_streams, n_trials=val_cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    val_cl_packs: list[dict[str, Any]] = []
    for st_tr in val_cl_starts:
        vev = slice_event_dataset(val_cl_full, st_tr * int(val_cl_full["period_ticks"]), slice_n_trials * int(val_cl_full["period_ticks"]))
        vev["s_init_vec"] = vev["s_init_teacher"]
        val_cl_packs.append(vev)

    cfg_e_dict = eng.build_eng_imm_cfg_dict("E-strict", int(hp["train_run_seed"]), mech_lr=mech_lr)
    cfg_e_dict["params"]["edge_init_out_std"] = float(hp.get("edge_init_out_std", 0.02))
    cfg_e_dict["params"]["rule_init_seed"] = int(hp["train_run_seed"]) * 1000003 + 55001
    assert cfg_e_dict["input_diet"]["mode"] == "E-strict"
    cfg_a_dict = eng.build_eng_imm_cfg_dict("A", int(hp["train_run_seed"]), mech_lr=mech_lr)

    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology("P0")
    eng_e = MicrocircuitEngine(cfg_e, B=int(train_packs[0]["B"]), device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=int(train_packs[0]["B"]), device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.set_frozen(False)
    eng_a.rule.set_frozen(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))

    pack_a_vecs = [
        run_rule_on_shared_events(eng_a, ev, s_ampa_init=ev["s_init_vec"], train_grad=False, compute_cf=False)["ds_vec"].detach().clone()
        for ev in train_packs
    ]
    t_build_done = time.perf_counter()

    w_leak = float(hp.get("w_leak", 4.0))
    w_cf = float(hp.get("w_cf", 4.0))

    def eval_val_all() -> dict[str, float]:
        open_ls, cl_ls = [], []
        for vp in val_open_packs:
            out = eval_rule_on_events(eng_e.rule.state_dict(), cfg_e_dict, cfg_a_dict, [vp], [vp["s_init_vec"]])
            open_ls.append(_pack_numpy_loss(out, w_leak, w_cf))
        for vp in val_cl_packs:
            out = eval_rule_on_events(eng_e.rule.state_dict(), cfg_e_dict, cfg_a_dict, [vp], [vp["s_init_vec"]])
            cl_ls.append(_pack_numpy_loss(out, w_leak, w_cf))
        val_open = float(np.mean([x["loss"] for x in open_ls]))
        val_cl = float(np.mean([x["loss"] for x in cl_ls]))
        return {
            "val_loss": 0.5 * (val_open + val_cl),
            "val_open_loss": val_open,
            "val_cl_loss": val_cl,
            "val_open_nmse_fit_mnz": float(np.mean([x["nmse_fit_mnz"] for x in open_ls])),
            "val_cl_nmse_fit_mnz": float(np.mean([x["nmse_fit_mnz"] for x in cl_ls])),
        }

    base_val = eval_val_all()
    best_val = float("inf")
    best_sd = None
    best_update = 0
    val_hist = [base_val["val_loss"]]
    val_curve = [{"update": 0, **base_val}]
    curve = []
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0

    lr_min = float(hp.get("lr_min_frac", 0.1))
    max_updates = int(hp["max_updates"])
    min_updates = int(hp["min_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    mg = float(hp["max_grad_norm"])
    pack_rng = np.random.default_rng(int(hp["train_run_seed"]) * 7919 + 104729)

    for ep in range(max_updates):
        frac = ep / max(1, max_updates - 1)
        lr_ep = float(hp["lr"]) * (lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr_ep

        pi = int(pack_rng.integers(0, len(train_packs)))
        ev = train_packs[pi]
        opt.zero_grad(set_to_none=True)
        run_e = run_rule_on_shared_events(eng_e, ev, s_ampa_init=ev["s_init_vec"], train_grad=True, compute_cf=True)
        loss, parts = supervised_event_loss(run_e, pack_a_vecs[pi], w_leak=w_leak, w_cf=w_cf)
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
            gn = -1.0
        parts["epoch"] = ep
        parts["pack_idx"] = pi
        parts["pack_kind"] = ev["pack_kind"]
        parts["gn"] = gn
        parts["lr"] = lr_ep
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_val_all()
            vloss = vp["val_loss"]
            val_hist.append(vloss)
            val_curve.append({"update": ep + 1, **vp})
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            if (ep + 1) % max(eval_every * 5, 100) == 0 or ep == 0:
                print(
                    f"[ENG-CL-GATE {label}] ep {ep+1}/{max_updates} train={parts['loss_total']:.4f} ({ev['pack_kind']}) "
                    f"val={vloss:.4f} (open={vp['val_open_loss']:.4f} cl={vp['val_cl_loss']:.4f}) best={best_val:.4f}@{best_update} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(val_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_hist[-(patience_evals + 1)]
                cur = val_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    b_tr = min(4, int(open_pack["B"]))
    train_eval_ds = build_shared_event_dataset(
        int(hp["train_run_seed"]), list(open_streams[:b_tr]), n_trials=open_n_trials, mech_lr=mech_lr,
    )
    pack0_out = eval_rule_on_events(
        best_sd, cfg_e_dict, cfg_a_dict, [train_eval_ds], [open_pack["s_init_vec"][:b_tr].clone()]
    )
    train_pack0_arrays = {
        "ds_pred": pack0_out["ds_pred"], "ds_teacher": pack0_out["ds_teacher"],
        "ds_cf0": pack0_out["ds_cf0"], "m_val": pack0_out["m_val"],
    }
    out_dir = eng.ENG_DIR / "sup_cl"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_closed_loop_sup_gate_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "label": label, "arm": "ENG-SUP", "mechanism_origin": "distilled_from_teacher",
        "training_signal": EVENT_GATE_LOSS_SPEC + "; mixed teacher closed-loop-stage slices + open-loop retention pack (ENG-SUP supervised engineering diagnostic)",
        "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict, "hp": dict(hp),
        "best_sd": best_sd, "best_update": best_update, "best_val_loss": best_val,
        "baseline_untrained_val_loss": base_val["val_loss"], "final_val_loss": val_hist[-1],
        "curve": curve, "val_curve": val_curve,
        "converged_stop": bool(converged_stop), "n_updates_executed": n_done, "nonfinite_steps": nonfinite_steps,
        "dataset_build_wall_sec": t_build_done - t0, "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path),
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["val_loss"],
        "final_val_loss": val_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "dataset_build_wall_sec": ckpt["dataset_build_wall_sec"],
        "wall_sec": ckpt["wall_sec"],
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
        "train_pack0_arrays": train_pack0_arrays,
    }


def _validate_s_init_2d(s_init_vec: torch.Tensor, B: int, E: int) -> torch.Tensor:
    v = s_init_vec
    if v.dim() == 1:
        v = v.view(B, 1).expand(B, E)
    v = v.contiguous().clone()
    assert tuple(v.shape) == (B, E), f"s_init shape {tuple(v.shape)} != {(B, E)}"
    return v


def train_eng_dagger_lineage(job: dict[str, Any]) -> dict[str, Any]:
    """One DAgger round for one ENG-SUP lineage: collect learner closed-loop states, fine-tune warm-start.

    Packs (i.i.d. sampled per update from seeded generator):
      - learner closed-loop slices at hp['learner_start_trials'] (each slice_n_trials long), s_init =
        learner's s_ampa at slice start for even slice index, and clamped * uniform(0.9,1.1) jitter for
        odd slice index (fixed jitter vector per slice drawn before training);
      - hp['teacher_start_trials'] teacher A closed-loop slices with s_init = A s_ampa at slice start;
      - 1 open-loop retention pack with s_init = linspace(0.7, 1.3, B).
    Labels ds_A are computed by replaying A on the exact same slice events from the exact same s_init_vec.
    Validation checkpoint selection uses the fixed E-N3 val set (2 open-loop val batches + 2 A closed-loop
    slices on val_seeds) with val_loss = 0.5*(mean open loss + mean cl loss). Never touches held-out seeds.
    """
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    label = str(job["label"])
    round_idx = int(hp.get("round_idx", 1))
    init_rule_sd = job["init_rule_sd"]
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    group_reps = int(hp.get("group_reps", 4))
    mech_lr = float(hp.get("teacher_mech_lr", 0.004))
    slice_n_trials = int(hp.get("slice_n_trials", 10))
    s_lo, s_hi = float(hp.get("s_init_lo", 0.7)), float(hp.get("s_init_hi", 1.3))
    learner_life_trials = int(hp.get("learner_life_trials", 222))
    learner_starts = [int(x) for x in hp["learner_start_trials"]]
    teacher_total_trials = int(hp.get("teacher_total_trials", 160))
    teacher_starts = [int(x) for x in hp.get("teacher_start_trials", [30, 145])]
    val_cl_total = int(hp.get("val_closed_total_trials", 135))
    val_cl_starts = [int(x) for x in hp.get("val_closed_start_trials", [30, 120])]
    open_n_trials = int(hp.get("open_retention_n_trials", slice_n_trials))

    learner_streams = [
        int(s) * 1009 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101 + round_idx * 1000003
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    learner_full = build_shared_event_dataset(
        int(hp["train_run_seed"]), learner_streams, n_trials=learner_life_trials, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="E-strict", plant_rule_sd=init_rule_sd,
    )
    period_ticks = int(learner_full["period_ticks"])
    B_pack = int(learner_full["B"])
    E_pack = int(learner_full["E"])

    train_packs: list[dict[str, Any]] = []
    s_min_c = 0.0
    s_max_c = 4.0
    for li, st_tr in enumerate(learner_starts):
        ev = slice_event_dataset(learner_full, st_tr * period_ticks, slice_n_trials * period_ticks)
        s_base = ev["s_init_teacher"]
        if li % 2 == 0:
            s_vec = s_base.clone()
        else:
            j_rng = np.random.default_rng(int(hp["train_run_seed"]) * 31 + round_idx * 1009 + li)
            j_vec = torch.tensor(j_rng.uniform(0.9, 1.1, size=B_pack), dtype=torch.float32).view(B_pack, 1).expand(B_pack, E_pack)
            s_vec = torch.clamp(s_base * j_vec, min=s_min_c, max=s_max_c)
        ev["s_init_vec"] = _validate_s_init_2d(s_vec, B_pack, E_pack)
        ev["pack_kind"] = "dagger_learner_slice" if li % 2 == 0 else "dagger_learner_slice_jitter"
        train_packs.append(ev)

    teacher_streams = [
        int(s) * 1009 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    a_full = build_shared_event_dataset(
        int(hp["train_run_seed"]), teacher_streams, n_trials=teacher_total_trials, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    for st_tr in teacher_starts:
        ev = slice_event_dataset(a_full, st_tr * int(a_full["period_ticks"]), slice_n_trials * int(a_full["period_ticks"]))
        ev["s_init_vec"] = _validate_s_init_2d(ev["s_init_teacher"], B_pack, E_pack)
        ev["pack_kind"] = "dagger_teacher_slice"
        train_packs.append(ev)

    open_streams = [
        int(s) * 1009 + gi * 31337 + 777777 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    open_pack = build_shared_event_dataset(int(hp["train_run_seed"]), open_streams, n_trials=open_n_trials, mech_lr=mech_lr)
    open_pack["s_init_vec"] = _validate_s_init_2d(torch.linspace(s_lo, s_hi, B_pack, dtype=torch.float32), B_pack, E_pack)
    open_pack["pack_kind"] = "open_loop_retention"
    train_packs.append(open_pack)

    val_open_packs: list[dict[str, Any]] = []
    for bi in range(2):
        vss = [int(s) * 3571 + bi * 5003 + 77 for s in hp["val_seeds"]]
        vev = build_shared_event_dataset(int(hp["val_seeds"][0]), vss, n_trials=int(hp.get("val_open_n_trials", 12)), mech_lr=mech_lr)
        vev["s_init_vec"] = torch.ones(int(vev["B"]), dtype=torch.float32)
        val_open_packs.append(vev)

    val_cl_streams = [int(s) * 3571 + gi * 31337 + 77 for gi in range(group_reps) for s in hp["val_seeds"]]
    val_cl_full = build_shared_event_dataset(
        int(hp["val_seeds"][0]), val_cl_streams, n_trials=val_cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    val_cl_packs: list[dict[str, Any]] = []
    for st_tr in val_cl_starts:
        vev = slice_event_dataset(val_cl_full, st_tr * int(val_cl_full["period_ticks"]), int(hp.get("val_slice_n_trials", 12)) * int(val_cl_full["period_ticks"]))
        vev["s_init_vec"] = vev["s_init_teacher"]
        val_cl_packs.append(vev)

    cfg_e_dict = eng.build_eng_imm_cfg_dict("E-strict", int(hp["train_run_seed"]), mech_lr=mech_lr)
    cfg_e_dict["params"]["edge_init_out_std"] = float(hp.get("edge_init_out_std", 0.02))
    cfg_e_dict["params"]["rule_init_seed"] = int(hp["train_run_seed"]) * 1000003 + 55001
    cfg_a_dict = eng.build_eng_imm_cfg_dict("A", int(hp["train_run_seed"]), mech_lr=mech_lr)

    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology("P0")
    eng_e = MicrocircuitEngine(cfg_e, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.load_state_dict(init_rule_sd)
    eng_e.rule.set_frozen(False)
    eng_a.rule.set_frozen(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))

    pack_a_vecs = [
        run_rule_on_shared_events(eng_a, ev, s_ampa_init=ev["s_init_vec"], train_grad=False, compute_cf=False)["ds_vec"].detach().clone()
        for ev in train_packs
    ]
    t_build_done = time.perf_counter()

    w_leak = float(hp.get("w_leak", 4.0))
    w_cf = float(hp.get("w_cf", 4.0))

    def eval_val_all() -> dict[str, float]:
        open_ls, cl_ls = [], []
        for vp in val_open_packs:
            out = eval_rule_on_events(eng_e.rule.state_dict(), cfg_e_dict, cfg_a_dict, [vp], [vp["s_init_vec"]])
            open_ls.append(_pack_numpy_loss(out, w_leak, w_cf))
        for vp in val_cl_packs:
            out = eval_rule_on_events(eng_e.rule.state_dict(), cfg_e_dict, cfg_a_dict, [vp], [vp["s_init_vec"]])
            cl_ls.append(_pack_numpy_loss(out, w_leak, w_cf))
        val_open = float(np.mean([x["loss"] for x in open_ls]))
        val_cl = float(np.mean([x["loss"] for x in cl_ls]))
        return {
            "val_loss": 0.5 * (val_open + val_cl),
            "val_open_loss": val_open,
            "val_cl_loss": val_cl,
            "val_open_nmse_fit_mnz": float(np.mean([x["nmse_fit_mnz"] for x in open_ls])),
            "val_cl_nmse_fit_mnz": float(np.mean([x["nmse_fit_mnz"] for x in cl_ls])),
        }

    base_val = eval_val_all()
    best_val = float("inf")
    best_sd = None
    best_update = 0
    val_hist = [base_val["val_loss"]]
    val_curve = [{"update": 0, **base_val}]
    curve = []
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0

    lr_min = float(hp.get("lr_min_frac", 0.1))
    max_updates = int(hp["max_updates"])
    min_updates = int(hp["min_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    mg = float(hp["max_grad_norm"])
    pack_rng = np.random.default_rng(int(hp["train_run_seed"]) * 7919 + 31337 + round_idx * 101)

    for ep in range(max_updates):
        frac = ep / max(1, max_updates - 1)
        lr_ep = float(hp["lr"]) * (lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr_ep

        pi = int(pack_rng.integers(0, len(train_packs)))
        ev = train_packs[pi]
        opt.zero_grad(set_to_none=True)
        run_e = run_rule_on_shared_events(eng_e, ev, s_ampa_init=ev["s_init_vec"], train_grad=True, compute_cf=True)
        loss, parts = supervised_event_loss(run_e, pack_a_vecs[pi], w_leak=w_leak, w_cf=w_cf)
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
            gn = -1.0
        parts["epoch"] = ep
        parts["pack_idx"] = pi
        parts["pack_kind"] = ev["pack_kind"]
        parts["gn"] = gn
        parts["lr"] = lr_ep
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_val_all()
            vloss = vp["val_loss"]
            val_hist.append(vloss)
            val_curve.append({"update": ep + 1, **vp})
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            if (ep + 1) % max(eval_every * 5, 100) == 0 or ep == 0:
                print(
                    f"[ENG-DAGGER r{round_idx} {label}] ep {ep+1}/{max_updates} train={parts['loss_total']:.4f} ({ev['pack_kind']}) "
                    f"val={vloss:.4f} (open={vp['val_open_loss']:.4f} cl={vp['val_cl_loss']:.4f}) best={best_val:.4f}@{best_update} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(val_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_hist[-(patience_evals + 1)]
                cur = val_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    b_tr = min(4, int(open_pack["B"]))
    train_eval_ds = build_shared_event_dataset(
        int(hp["train_run_seed"]), list(open_streams[:b_tr]), n_trials=open_n_trials, mech_lr=mech_lr,
    )
    pack0_out = eval_rule_on_events(
        best_sd, cfg_e_dict, cfg_a_dict, [train_eval_ds], [open_pack["s_init_vec"][:b_tr].clone()]
    )
    train_pack0_arrays = {
        "ds_pred": pack0_out["ds_pred"], "ds_teacher": pack0_out["ds_teacher"],
        "ds_cf0": pack0_out["ds_cf0"], "m_val": pack0_out["m_val"],
    }
    out_dir = eng.ENG_DIR / "sup_dagger"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_dagger_gate_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "label": label, "arm": "ENG-SUP", "mechanism_origin": "distilled_from_teacher",
        "training_signal": EVENT_GATE_LOSS_SPEC + f"; DAgger round {round_idx} warm-start on learner closed-loop slices + teacher slices + open-loop retention (ENG-SUP supervised engineering diagnostic)",
        "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict, "hp": dict(hp),
        "best_sd": best_sd, "best_update": best_update, "best_val_loss": best_val,
        "baseline_untrained_val_loss": base_val["val_loss"], "final_val_loss": val_hist[-1],
        "curve": curve, "val_curve": val_curve,
        "converged_stop": bool(converged_stop), "n_updates_executed": n_done, "nonfinite_steps": nonfinite_steps,
        "dataset_build_wall_sec": t_build_done - t0, "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path),
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["val_loss"],
        "final_val_loss": val_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "dataset_build_wall_sec": ckpt["dataset_build_wall_sec"],
        "wall_sec": ckpt["wall_sec"],
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
        "train_pack0_arrays": train_pack0_arrays,
    }


SUP_V3_JSON_REL = "docs/data/mc_eng_sup_v3_eval.json"
SUP_V3_LOSS_SPEC = (
    "ENG-SUP v3 shared-local-event loss on dev seeds: "
    "L = [mean_{m!=0}(ds_E-ds_A)^2 + w_leak*mean_{m==0}(ds_E)^2 + w_cf*mean_{m!=0}(ds_cf0)^2 "
    "+ w_bias*((bias_{m>0})^2 + (bias_{m<0})^2 + (bias_{m==0})^2)] / D, "
    "D = mean_{m!=0}(ds_A)^2 + 1e-8 (detached per pack), w_leak=4, w_cf=4, w_bias=50; "
    "bias_{m>0}=mean(ds_E-ds_A | m>0), bias_{m<0}=mean(ds_E-ds_A | m<0), bias_{m==0}=mean(ds_E | m==0); "
    "s_init independent U(lo,hi) decoupled from slice stage; exact counterfactual target 0; "
    "E head inputs strict E-strict 5 groups; supervised engineering diagnostic only, not emergence"
)


def supervised_event_loss_v3(
    run_e: dict[str, Any],
    ds_a_vec: torch.Tensor,
    w_leak: float = 4.0,
    w_cf: float = 4.0,
    w_bias: float = 50.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    ds_a = ds_a_vec.detach()
    ds_e = run_e["ds_vec"]
    ds_cf = run_e["ds_cf_vec"]
    m_t = run_e["m_vec"].detach()
    m_pos = m_t > 1e-6
    m_neg = m_t < -1e-6
    mnz = m_pos | m_neg
    mz = m_t.abs() <= 1e-6
    if int(m_pos.sum().item()) == 0 or int(m_neg.sum().item()) == 0 or int(mz.sum().item()) == 0:
        raise RuntimeError("v3 loss requires non-empty m>0, m<0, and m==0 touch sets")
    denom = (ds_a[mnz] ** 2).mean().clamp(min=1e-8).detach()
    fit_mse = ((ds_e[mnz] - ds_a[mnz]) ** 2).mean()
    leak_mse = (ds_e[mz] ** 2).mean()
    cf_mse = (ds_cf[mnz] ** 2).mean()
    b_pos = (ds_e[m_pos] - ds_a[m_pos]).mean()
    b_neg = (ds_e[m_neg] - ds_a[m_neg]).mean()
    b_mz = ds_e[mz].mean()
    bias_sq = b_pos ** 2 + b_neg ** 2 + b_mz ** 2
    loss = (fit_mse + float(w_leak) * leak_mse + float(w_cf) * cf_mse + float(w_bias) * bias_sq) / denom
    parts = {
        "loss_total": float(loss.detach().item()),
        "nmse_fit_mnz": float((fit_mse / denom).detach().item()),
        "nmse_leak_mz": float((leak_mse / denom).detach().item()),
        "nmse_cf_mnz": float((cf_mse / denom).detach().item()),
        "bias_pos": float(b_pos.detach().item()),
        "bias_neg": float(b_neg.detach().item()),
        "bias_mzero": float(b_mz.detach().item()),
        "ds_rmse_total_touched": float(((ds_e - ds_a) ** 2).mean().sqrt().detach().item()),
        "teacher_ds_rms_mnz": float(denom.sqrt().detach().item()),
        "n_touch_mnz": int(mnz.sum().item()),
        "n_touch_mz": int(mz.sum().item()),
    }
    return loss, parts


def _pack_numpy_loss_v3(out: dict[str, Any], w_leak: float, w_cf: float, w_bias: float) -> dict[str, float]:
    p, t, cf, m = out["ds_pred"], out["ds_teacher"], out["ds_cf0"], out["m_val"]
    pos = m > 1e-6
    neg = m < -1e-6
    mnz = pos | neg
    mz = np.abs(m) <= 1e-6
    denom = max(float(np.mean(t[mnz] ** 2)), 1e-8)
    fit = float(np.mean((p[mnz] - t[mnz]) ** 2))
    leak = float(np.mean(p[mz] ** 2))
    cfv = float(np.mean(cf[mnz] ** 2))
    bp = float(np.mean(p[pos] - t[pos]))
    bn = float(np.mean(p[neg] - t[neg]))
    bmz = float(np.mean(p[mz]))
    bias_sq = bp ** 2 + bn ** 2 + bmz ** 2
    return {
        "loss": float((fit + w_leak * leak + w_cf * cfv + w_bias * bias_sq) / denom),
        "nmse_fit_mnz": fit / denom,
        "bias_pos": bp, "bias_neg": bn, "bias_mzero": bmz,
    }


def train_eng_supervised_v3(job: dict[str, Any]) -> dict[str, Any]:
    """Train fresh random-init ENG-SUP on decoupled-s_init packs with class-bias-augmented ds loss (E-N6)."""
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    label = str(job["label"])
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    group_reps = int(hp.get("group_reps", 4))
    mech_lr = float(hp.get("teacher_mech_lr", 0.004))
    slice_n_trials = int(hp.get("slice_n_trials", 12))
    s_lo, s_hi = float(hp.get("s_init_lo", 0.7)), float(hp.get("s_init_hi", 1.3))
    cl_total = int(hp.get("cl_total_trials", 180))
    cl_starts = [int(x) for x in hp.get("cl_start_trials", [0, 45, 90, 140])]
    cl_hi_start = int(hp.get("cl_hi_start_trial", 160))
    n_open_packs = int(hp.get("n_open_packs", 3))
    open_n_trials = int(hp.get("open_n_trials", slice_n_trials))

    train_streams = [
        int(s) * 1009 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    cl_full = build_shared_event_dataset(
        int(hp["train_run_seed"]), train_streams, n_trials=cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    period_ticks = int(cl_full["period_ticks"])
    B_pack = int(cl_full["B"])

    train_packs: list[dict[str, Any]] = []

    def _add_pack(ev: dict[str, Any], lo: float, hi: float, kind: str, pidx: int, base_streams: list[int]) -> None:
        r_s = np.random.default_rng(int(hp["train_run_seed"]) * 1009 + pidx * 7919 + 4242)
        s_vec = torch.tensor(r_s.uniform(lo, hi, size=B_pack), dtype=torch.float32)
        ev["s_init_vec"] = s_vec
        ev["pack_kind"] = kind
        ev["pack_stream_seeds"] = list(base_streams)
        train_packs.append(ev)

    pidx = 0
    for st_tr in cl_starts:
        ev = slice_event_dataset(cl_full, st_tr * period_ticks, slice_n_trials * period_ticks)
        _add_pack(ev, 0.3, 3.9, "A_closed_loop_decoupled_s", pidx, train_streams)
        pidx += 1
    ev_hi = slice_event_dataset(cl_full, cl_hi_start * period_ticks, slice_n_trials * period_ticks)
    _add_pack(ev_hi, 2.5, 4.0, "A_closed_loop_high_s_clamp", pidx, train_streams)
    pidx += 1

    open_pack_first: dict[str, Any] | None = None
    open_streams_first: list[int] | None = None
    for pi in range(n_open_packs):
        ostreams = [
            int(s) * 1009 + (pi + 10) * 65536 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
            for gi in range(group_reps) for s in hp["train_seeds"]
        ]
        oev = build_shared_event_dataset(int(hp["train_run_seed"]), ostreams, n_trials=open_n_trials, mech_lr=mech_lr)
        _add_pack(oev, 0.3, 3.9, "open_loop_decoupled_s", pidx, ostreams)
        if open_pack_first is None:
            open_pack_first = train_packs[-1]
            open_streams_first = list(ostreams)
        pidx += 1

    val_packs: list[dict[str, Any]] = []
    n_val_open = 2
    for bi in range(n_val_open):
        vss = [int(s) * 3571 + bi * 5003 + 77 for s in hp["val_seeds"]]
        vev = build_shared_event_dataset(int(hp["val_seeds"][0]), vss, n_trials=int(hp.get("val_open_n_trials", 12)), mech_lr=mech_lr)
        vev["s_init_vec"] = torch.ones(int(vev["B"]), dtype=torch.float32)
        val_packs.append(vev)

    val_cl_streams = [int(s) * 3571 + gi * 31337 + 77 for gi in range(group_reps) for s in hp["val_seeds"]]
    val_cl_total = int(hp.get("val_cl_total_trials", 180))
    val_cl_full = build_shared_event_dataset(
        int(hp["val_seeds"][0]), val_cl_streams, n_trials=val_cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    val_cl_starts = [int(x) for x in hp.get("val_cl_start_trials", [30, 120])]
    val_slice_n = int(hp.get("val_slice_n_trials", slice_n_trials))
    for vi, st_tr in enumerate(val_cl_starts):
        vev = slice_event_dataset(val_cl_full, st_tr * int(val_cl_full["period_ticks"]), val_slice_n * int(val_cl_full["period_ticks"]))
        rv = np.random.default_rng(777000 + vi * 131)
        vev["s_init_vec"] = torch.tensor(rv.uniform(0.3, 3.9, size=int(vev["B"])), dtype=torch.float32)
        val_packs.append(vev)

    cfg_e_dict = eng.build_eng_imm_cfg_dict("E-strict", int(hp["train_run_seed"]), mech_lr=mech_lr)
    cfg_e_dict["params"]["edge_init_out_std"] = float(hp.get("edge_init_out_std", 0.02))
    cfg_e_dict["params"]["rule_init_seed"] = int(hp["train_run_seed"]) * 1000003 + 55001
    assert cfg_e_dict["input_diet"]["mode"] == "E-strict"
    cfg_a_dict = eng.build_eng_imm_cfg_dict("A", int(hp["train_run_seed"]), mech_lr=mech_lr)

    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology("P0")
    eng_e = MicrocircuitEngine(cfg_e, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.set_frozen(False)
    eng_a.rule.set_frozen(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))

    pack_a_vecs = [
        run_rule_on_shared_events(eng_a, ev, s_ampa_init=ev["s_init_vec"], train_grad=False, compute_cf=False)["ds_vec"].detach().clone()
        for ev in train_packs
    ]
    t_build_done = time.perf_counter()

    w_leak = float(hp.get("w_leak", 4.0))
    w_cf = float(hp.get("w_cf", 4.0))
    w_bias = float(hp.get("w_bias", 50.0))

    def eval_val_all() -> dict[str, float]:
        vals = []
        for vi, vp in enumerate(val_packs):
            out = eval_rule_on_events(eng_e.rule.state_dict(), cfg_e_dict, cfg_a_dict, [vp], [vp["s_init_vec"]])
            d = _pack_numpy_loss_v3(out, w_leak, w_cf, w_bias)
            d["is_open"] = 1.0 if vi < n_val_open else 0.0
            vals.append(d)
        open_l = [x["loss"] for x in vals if x["is_open"] > 0.5]
        cl_l = [x["loss"] for x in vals if x["is_open"] < 0.5]
        return {
            "val_loss": float(np.mean([x["loss"] for x in vals])),
            "val_open_loss": float(np.mean(open_l)),
            "val_cl_loss": float(np.mean(cl_l)) if cl_l else 0.0,
            "val_mean_nmse_fit_mnz": float(np.mean([x["nmse_fit_mnz"] for x in vals])),
        }

    base_val = eval_val_all()
    best_val = float("inf")
    best_sd = None
    best_update = 0
    val_hist = [base_val["val_loss"]]
    val_curve = [{"update": 0, **base_val}]
    curve = []
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0

    lr_min = float(hp.get("lr_min_frac", 0.1))
    max_updates = int(hp["max_updates"])
    min_updates = int(hp["min_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    mg = float(hp["max_grad_norm"])
    pack_rng = np.random.default_rng(int(hp["train_run_seed"]) * 7919 + 777)

    for ep in range(max_updates):
        frac = ep / max(1, max_updates - 1)
        lr_ep = float(hp["lr"]) * (lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr_ep

        pi = int(pack_rng.integers(0, len(train_packs)))
        ev = train_packs[pi]
        opt.zero_grad(set_to_none=True)
        run_e = run_rule_on_shared_events(eng_e, ev, s_ampa_init=ev["s_init_vec"], train_grad=True, compute_cf=True)
        loss, parts = supervised_event_loss_v3(run_e, pack_a_vecs[pi], w_leak=w_leak, w_cf=w_cf, w_bias=w_bias)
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
            gn = -1.0
        parts["epoch"] = ep
        parts["pack_idx"] = pi
        parts["pack_kind"] = ev["pack_kind"]
        parts["gn"] = gn
        parts["lr"] = lr_ep
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_val_all()
            vloss = vp["val_loss"]
            val_hist.append(vloss)
            val_curve.append({"update": ep + 1, **vp})
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            if (ep + 1) % max(eval_every * 5, 100) == 0 or ep == 0:
                print(
                    f"[ENG-SUP-V3 {label}] ep {ep+1}/{max_updates} train={parts['loss_total']:.4f} ({ev['pack_kind']}) "
                    f"val={vloss:.4f} (open={vp['val_open_loss']:.4f} cl={vp['val_cl_loss']:.4f}) best={best_val:.4f}@{best_update} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(val_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_hist[-(patience_evals + 1)]
                cur = val_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    assert open_pack_first is not None and open_streams_first is not None
    b_tr = min(4, int(open_pack_first["B"]))
    train_eval_ds = build_shared_event_dataset(
        int(hp["train_run_seed"]), list(open_streams_first[:b_tr]), n_trials=open_n_trials, mech_lr=mech_lr,
    )
    pack0_out = eval_rule_on_events(
        best_sd, cfg_e_dict, cfg_a_dict, [train_eval_ds], [open_pack_first["s_init_vec"][:b_tr].clone()]
    )
    train_pack0_arrays = {
        "ds_pred": pack0_out["ds_pred"], "ds_teacher": pack0_out["ds_teacher"],
        "ds_cf0": pack0_out["ds_cf0"], "m_val": pack0_out["m_val"],
    }
    out_dir = eng.ENG_DIR / "sup_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_sup_v3_gate_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "label": label, "arm": "ENG-SUP", "mechanism_origin": "distilled_from_teacher",
        "training_signal": SUP_V3_LOSS_SPEC,
        "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict, "hp": dict(hp),
        "best_sd": best_sd, "best_update": best_update, "best_val_loss": best_val,
        "baseline_untrained_val_loss": base_val["val_loss"], "final_val_loss": val_hist[-1],
        "curve": curve, "val_curve": val_curve,
        "converged_stop": bool(converged_stop), "n_updates_executed": n_done, "nonfinite_steps": nonfinite_steps,
        "dataset_build_wall_sec": t_build_done - t0, "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path),
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["val_loss"],
        "final_val_loss": val_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "dataset_build_wall_sec": ckpt["dataset_build_wall_sec"],
        "wall_sec": ckpt["wall_sec"],
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
        "train_pack0_arrays": train_pack0_arrays,
    }


SUP_V4_JSON_REL = "docs/data/mc_eng_sup_v4_eval.json"
SUP_V4_LOSS_SPEC = (
    "ENG-SUP v4 supervised shared-local-event loss on dev seeds: "
    "L = [mean_{m!=0}(ds_E-ds_A)^2 + 4*mean_{m==0}(ds_E)^2 + 4*mean_{m!=0}(ds_cf0)^2] / D "
    "+ w_s * mean_{active_ticks}(s_E - s_A)^2 / D_s, "
    "D = mean_{m!=0}(ds_A)^2 + 1e-8 (detached per pack), D_s = mean((s_A - s_A0)^2) clamped min 0.05 (detached per pack), "
    "w_s=0.5; s trajectory supervised on identical shared events from identical s_init (multi-tick BPTT through s and e_lat); "
    "exact counterfactual target 0; E head inputs strict E-strict 5 groups; supervised engineering diagnostic only, not emergence"
)


def _loss_v4_from_tensors(
    run_e: dict[str, Any],
    ds_a_vec: torch.Tensor,
    s_a_det: torch.Tensor,
    s_a0_det: torch.Tensor,
    w_leak: float,
    w_cf: float,
    w_s: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    ds_e = run_e["ds_vec"]
    ds_cf = run_e["ds_cf_vec"]
    m_t = run_e["m_vec"].detach()
    ds_a = ds_a_vec.detach()
    mnz = m_t.abs() > 1e-6
    mz = ~mnz
    denom = (ds_a[mnz] ** 2).mean().clamp(min=1e-8).detach()
    fit_mse = ((ds_e[mnz] - ds_a[mnz]) ** 2).mean()
    leak_mse = (ds_e[mz] ** 2).mean()
    cf_mse = (ds_cf[mnz] ** 2).mean()
    s_a0_3d = s_a0_det.reshape(1, int(s_a_det.shape[1]), int(s_a_det.shape[2]))
    ds_traj = ((s_a_det - s_a0_3d) ** 2).mean().clamp(min=0.05).detach()
    s_mse = ((run_e["s"] - s_a_det) ** 2).mean()
    loss = fit_mse / denom + float(w_leak) * leak_mse / denom + float(w_cf) * cf_mse / denom + float(w_s) * s_mse / ds_traj
    parts = {
        "loss_total": float(loss.detach().item()),
        "nmse_fit_mnz": float((fit_mse / denom).detach().item()),
        "nmse_leak_mz": float((leak_mse / denom).detach().item()),
        "nmse_cf_mnz": float((cf_mse / denom).detach().item()),
        "nmse_s_traj": float((s_mse / ds_traj).detach().item()),
        "s_rmse_vs_A": float(s_mse.sqrt().detach().item()),
        "ds_rmse_total_touched": float(((ds_e - ds_a) ** 2).mean().sqrt().detach().item()),
        "teacher_ds_rms_mnz": float(denom.sqrt().detach().item()),
    }
    return loss, parts


def train_eng_supervised_v4(job: dict[str, Any]) -> dict[str, Any]:
    """Fresh random-init ENG-SUP with pointwise ds gate loss + shared-event s trajectory loss (E-N7)."""
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    label = str(job["label"])
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    group_reps = int(hp.get("group_reps", 4))
    mech_lr = float(hp.get("teacher_mech_lr", 0.004))
    slice_n_trials = int(hp.get("slice_n_trials", 12))
    s_jit = float(hp.get("s_jitter_abs", 1.0))
    cl_total = int(hp.get("cl_total_trials", 180))
    cl_starts = [int(x) for x in hp.get("cl_start_trials", [0, 30, 60, 95, 135, 165])]
    n_open_packs = int(hp.get("n_open_packs", 2))
    open_n_trials = int(hp.get("open_n_trials", slice_n_trials))
    open_s_lo = float(hp.get("open_s_lo", 0.7))
    open_s_hi = float(hp.get("open_s_hi", 1.3))

    train_streams = [
        int(s) * 1009 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    cl_full = build_shared_event_dataset(
        int(hp["train_run_seed"]), train_streams, n_trials=cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    period_ticks = int(cl_full["period_ticks"])
    B_pack = int(cl_full["B"])

    train_packs: list[dict[str, Any]] = []
    pidx = 0
    for st_tr in cl_starts:
        ev = slice_event_dataset(cl_full, st_tr * period_ticks, slice_n_trials * period_ticks)
        r_j = np.random.default_rng(int(hp["train_run_seed"]) * 1009 + pidx * 7919 + 919)
        jit = torch.tensor(r_j.uniform(-s_jit, s_jit, size=int(ev["s_init_teacher"].shape[0])), dtype=torch.float32).view(-1, 1)
        s_base = ev["s_init_teacher"]
        s_vec = torch.clamp(s_base + jit.expand_as(s_base), min=0.2, max=4.0)
        ev["s_init_vec"] = s_vec
        ev["pack_kind"] = "A_closed_loop_local_jitter_s"
        train_packs.append(ev)
        pidx += 1

    open_pack_first = None
    open_streams_first = None
    for pi in range(n_open_packs):
        ostreams = [
            int(s) * 1009 + (pi + 10) * 65536 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
            for gi in range(group_reps) for s in hp["train_seeds"]
        ]
        oev = build_shared_event_dataset(int(hp["train_run_seed"]), ostreams, n_trials=open_n_trials, mech_lr=mech_lr)
        oev["s_init_vec"] = torch.linspace(open_s_lo, open_s_hi, int(oev["B"]), dtype=torch.float32)
        oev["pack_kind"] = "open_loop_retention"
        train_packs.append(oev)
        if open_pack_first is None:
            open_pack_first = oev
            open_streams_first = list(ostreams)

    val_packs: list[dict[str, Any]] = []
    n_val_open = 2
    for bi in range(n_val_open):
        vss = [int(s) * 3571 + bi * 5003 + 77 for s in hp["val_seeds"]]
        vev = build_shared_event_dataset(int(hp["val_seeds"][0]), vss, n_trials=int(hp.get("val_open_n_trials", 12)), mech_lr=mech_lr)
        vev["s_init_vec"] = torch.ones(int(vev["B"]), dtype=torch.float32)
        val_packs.append(vev)

    val_cl_streams = [int(s) * 3571 + gi * 31337 + 77 for gi in range(group_reps) for s in hp["val_seeds"]]
    val_cl_total = int(hp.get("val_cl_total_trials", 180))
    val_cl_full = build_shared_event_dataset(
        int(hp["val_seeds"][0]), val_cl_streams, n_trials=val_cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    val_cl_starts = [int(x) for x in hp.get("val_cl_start_trials", [30, 120])]
    val_slice_n = int(hp.get("val_slice_n_trials", slice_n_trials))
    for st_tr in val_cl_starts:
        vev = slice_event_dataset(val_cl_full, st_tr * int(val_cl_full["period_ticks"]), val_slice_n * int(val_cl_full["period_ticks"]))
        vev["s_init_vec"] = vev["s_init_teacher"]
        val_packs.append(vev)

    cfg_e_dict = eng.build_eng_imm_cfg_dict("E-strict", int(hp["train_run_seed"]), mech_lr=mech_lr)
    cfg_e_dict["params"]["edge_init_out_std"] = float(hp.get("edge_init_out_std", 0.02))
    cfg_e_dict["params"]["rule_init_seed"] = int(hp["train_run_seed"]) * 1000003 + 55001
    assert cfg_e_dict["input_diet"]["mode"] == "E-strict"
    cfg_a_dict = eng.build_eng_imm_cfg_dict("A", int(hp["train_run_seed"]), mech_lr=mech_lr)

    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology("P0")
    eng_e = MicrocircuitEngine(cfg_e, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.set_frozen(False)
    eng_a.rule.set_frozen(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))

    train_a_runs = [
        run_rule_on_shared_events(eng_a, ev, s_ampa_init=ev["s_init_vec"], train_grad=False, compute_cf=False)
        for ev in train_packs
    ]
    val_a_runs = [
        run_rule_on_shared_events(eng_a, vp, s_ampa_init=vp["s_init_vec"], train_grad=False, compute_cf=False)
        for vp in val_packs
    ]
    t_build_done = time.perf_counter()

    w_leak = float(hp.get("w_leak", 4.0))
    w_cf = float(hp.get("w_cf", 4.0))
    w_s = float(hp.get("w_s", 0.5))

    def eval_val_all() -> dict[str, float]:
        vals = []
        for vi, vp in enumerate(val_packs):
            va = val_a_runs[vi]
            run_e = run_rule_on_shared_events(eng_e, vp, s_ampa_init=vp["s_init_vec"], train_grad=False, compute_cf=True)
            assert torch.equal(run_e["t_active"], va["t_active"])
            _, d = _loss_v4_from_tensors(run_e, va["ds_vec"], va["s"], va["s0"], w_leak, w_cf, w_s)
            d["is_open"] = 1.0 if vi < n_val_open else 0.0
            vals.append(d)
        open_l = [x["loss_total"] for x in vals if x["is_open"] > 0.5]
        cl_l = [x["loss_total"] for x in vals if x["is_open"] < 0.5]
        return {
            "val_loss": float(np.mean([x["loss_total"] for x in vals])),
            "val_open_loss": float(np.mean(open_l)),
            "val_cl_loss": float(np.mean(cl_l)) if cl_l else 0.0,
            "val_mean_s_rmse_vs_A": float(np.mean([x["s_rmse_vs_A"] for x in vals])),
        }

    base_val = eval_val_all()
    best_val = float("inf")
    best_sd = None
    best_update = 0
    val_hist = [base_val["val_loss"]]
    val_curve = [{"update": 0, **base_val}]
    curve = []
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0

    lr_min = float(hp.get("lr_min_frac", 0.1))
    max_updates = int(hp["max_updates"])
    min_updates = int(hp["min_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    mg = float(hp["max_grad_norm"])
    pack_rng = np.random.default_rng(int(hp["train_run_seed"]) * 7919 + 777)

    for ep in range(max_updates):
        frac = ep / max(1, max_updates - 1)
        lr_ep = float(hp["lr"]) * (lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr_ep

        pi = int(pack_rng.integers(0, len(train_packs)))
        ev = train_packs[pi]
        ta = train_a_runs[pi]
        opt.zero_grad(set_to_none=True)
        run_e = run_rule_on_shared_events(eng_e, ev, s_ampa_init=ev["s_init_vec"], train_grad=True, compute_cf=True)
        loss, parts = _loss_v4_from_tensors(run_e, ta["ds_vec"], ta["s"], ta["s0"], w_leak, w_cf, w_s)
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
            gn = -1.0
        parts["epoch"] = ep
        parts["pack_idx"] = pi
        parts["pack_kind"] = ev["pack_kind"]
        parts["gn"] = gn
        parts["lr"] = lr_ep
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_val_all()
            vloss = vp["val_loss"]
            val_hist.append(vloss)
            val_curve.append({"update": ep + 1, **vp})
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            if (ep + 1) % max(eval_every * 5, 100) == 0 or ep == 0:
                print(
                    f"[ENG-SUP-V4 {label}] ep {ep+1}/{max_updates} train={parts['loss_total']:.4f} (fit={parts['nmse_fit_mnz']:.3f} s={parts['nmse_s_traj']:.3f}) "
                    f"val={vloss:.4f} (open={vp['val_open_loss']:.4f} cl={vp['val_cl_loss']:.4f} s_rmse={vp['val_mean_s_rmse_vs_A']:.4f}) best={best_val:.4f}@{best_update} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(val_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_hist[-(patience_evals + 1)]
                cur = val_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    assert open_pack_first is not None and open_streams_first is not None
    b_tr = min(4, int(open_pack_first["B"]))
    train_eval_ds = build_shared_event_dataset(
        int(hp["train_run_seed"]), list(open_streams_first[:b_tr]), n_trials=open_n_trials, mech_lr=mech_lr,
    )
    pack0_out = eval_rule_on_events(
        best_sd, cfg_e_dict, cfg_a_dict, [train_eval_ds], [open_pack_first["s_init_vec"][:b_tr].clone()]
    )
    train_pack0_arrays = {
        "ds_pred": pack0_out["ds_pred"], "ds_teacher": pack0_out["ds_teacher"],
        "ds_cf0": pack0_out["ds_cf0"], "m_val": pack0_out["m_val"],
    }
    out_dir = eng.ENG_DIR / "sup_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_sup_v4_gate_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "label": label, "arm": "ENG-SUP", "mechanism_origin": "distilled_from_teacher",
        "training_signal": SUP_V4_LOSS_SPEC,
        "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict, "hp": dict(hp),
        "best_sd": best_sd, "best_update": best_update, "best_val_loss": best_val,
        "baseline_untrained_val_loss": base_val["val_loss"], "final_val_loss": val_hist[-1],
        "curve": curve, "val_curve": val_curve,
        "converged_stop": bool(converged_stop), "n_updates_executed": n_done, "nonfinite_steps": nonfinite_steps,
        "dataset_build_wall_sec": t_build_done - t0, "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path),
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["val_loss"],
        "final_val_loss": val_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "dataset_build_wall_sec": ckpt["dataset_build_wall_sec"],
        "wall_sec": ckpt["wall_sec"],
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
        "train_pack0_arrays": train_pack0_arrays,
    }


SUP_V5_LOSS_SPEC = (
    "ENG-SUP v5 supervised shared-local-event loss on dev seeds: "
    "L = L_ampa_v4 + w_nmda * [ (mean_{m!=0}(dsE_sn-dsA_sn)^2 + w_leak*mean_{m==0}(dsE_sn)^2 + w_cf*mean_{m!=0}(dsE_cf_sn)^2) / D_sn "
    "+ w_s * mean_{active}(sE_sn - sA_sn)^2 / D_sn_s ], "
    "w_nmda=1.0, w_leak=4, w_cf=4, w_s=0.5; D_sn = mean_{m!=0}(dsA_sn^2)+1e-10 (detached), "
    "D_sn_s = mean((sA_sn - sA_sn0)^2) clamped min 0.01 (detached); "
    "supervises BOTH s_ampa and s_nmda strengths against A so NMDA conductance ratio cannot drift; "
    "strict E-strict 5 input groups unchanged; offline teacher labels only; supervised engineering diagnostic, not emergence"
)


def _loss_v5_from_tensors(
    run_e: dict[str, Any],
    ref_a_run: dict[str, Any],
    w_leak: float,
    w_cf: float,
    w_s: float,
    w_nmda: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss_a, parts_a = _loss_v4_from_tensors(
        run_e, ref_a_run["ds_vec"], ref_a_run["s"], ref_a_run["s0"], w_leak, w_cf, w_s
    )
    ds_sn_e = run_e["ds_sn_vec"]
    ds_sn_a = ref_a_run["ds_sn_vec"].detach()
    m_t = run_e["m_vec"].detach()
    mnz = m_t.abs() > 1e-6
    mz = ~mnz
    denom_sn = (ds_sn_a[mnz] ** 2).mean().clamp(min=1e-10).detach()
    fit_sn = ((ds_sn_e[mnz] - ds_sn_a[mnz]) ** 2).mean()
    leak_sn = (ds_sn_e[mz] ** 2).mean()
    cf_sn = (run_e["ds_cf_sn_vec"][mnz] ** 2).mean()

    s_sn_a = ref_a_run["s_sn"].detach()
    s_sn_a0_3d = ref_a_run["s_sn0"].detach().reshape(1, int(s_sn_a.shape[1]), int(s_sn_a.shape[2]))
    d_sn_s = ((s_sn_a - s_sn_a0_3d) ** 2).mean().clamp(min=0.01).detach()
    s_sn_mse = ((run_e["s_sn"] - s_sn_a) ** 2).mean()

    loss_sn = (fit_sn + float(w_leak) * leak_sn + float(w_cf) * cf_sn) / denom_sn + float(w_s) * s_sn_mse / d_sn_s
    total = loss_a + float(w_nmda) * loss_sn
    parts = dict(parts_a)
    parts["loss_total"] = float(total.detach().item())
    parts["loss_ampa_part"] = float(loss_a.detach().item())
    parts["loss_sn_part"] = float(loss_sn.detach().item())
    parts["nmse_fit_sn"] = float((fit_sn / denom_sn).detach().item())
    parts["nmse_s_sn"] = float((s_sn_mse / d_sn_s).detach().item())
    parts["s_sn_rmse_vs_A"] = float(s_sn_mse.sqrt().detach().item())
    return total, parts


def train_eng_supervised_v5(job: dict[str, Any]) -> dict[str, Any]:
    """Fresh random-init ENG-SUP supervising both s_ampa and s_nmda with v4 packs (E-N8)."""
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    label = str(job["label"])
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    group_reps = int(hp.get("group_reps", 4))
    mech_lr = float(hp.get("teacher_mech_lr", 0.004))
    slice_n_trials = int(hp.get("slice_n_trials", 12))
    s_jit = float(hp.get("s_jitter_abs", 1.0))
    cl_total = int(hp.get("cl_total_trials", 180))
    cl_starts = [int(x) for x in hp.get("cl_start_trials", [0, 30, 60, 95, 135, 165])]
    n_open_packs = int(hp.get("n_open_packs", 2))
    open_n_trials = int(hp.get("open_n_trials", slice_n_trials))
    open_s_lo = float(hp.get("open_s_lo", 0.7))
    open_s_hi = float(hp.get("open_s_hi", 1.3))

    train_streams = [
        int(s) * 1009 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    cl_full = build_shared_event_dataset(
        int(hp["train_run_seed"]), train_streams, n_trials=cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    period_ticks = int(cl_full["period_ticks"])
    B_pack = int(cl_full["B"])

    train_packs: list[dict[str, Any]] = []
    pidx = 0
    for st_tr in cl_starts:
        ev = slice_event_dataset(cl_full, st_tr * period_ticks, slice_n_trials * period_ticks)
        r_j = np.random.default_rng(int(hp["train_run_seed"]) * 1009 + pidx * 7919 + 919)
        jit = torch.tensor(r_j.uniform(-s_jit, s_jit, size=int(ev["s_init_teacher"].shape[0])), dtype=torch.float32).view(-1, 1)
        s_base = ev["s_init_teacher"]
        s_vec = torch.clamp(s_base + jit.expand_as(s_base), min=0.2, max=4.0)
        ev["s_init_vec"] = s_vec
        ev["pack_kind"] = "A_closed_loop_local_jitter_s"
        train_packs.append(ev)
        pidx += 1

    open_pack_first = None
    open_streams_first = None
    for pi in range(n_open_packs):
        ostreams = [
            int(s) * 1009 + (pi + 10) * 65536 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
            for gi in range(group_reps) for s in hp["train_seeds"]
        ]
        oev = build_shared_event_dataset(int(hp["train_run_seed"]), ostreams, n_trials=open_n_trials, mech_lr=mech_lr)
        oev["s_init_vec"] = torch.linspace(open_s_lo, open_s_hi, int(oev["B"]), dtype=torch.float32)
        oev["pack_kind"] = "open_loop_retention"
        train_packs.append(oev)
        if open_pack_first is None:
            open_pack_first = oev
            open_streams_first = list(ostreams)

    val_packs: list[dict[str, Any]] = []
    n_val_open = 2
    for bi in range(n_val_open):
        vss = [int(s) * 3571 + bi * 5003 + 77 for s in hp["val_seeds"]]
        vev = build_shared_event_dataset(int(hp["val_seeds"][0]), vss, n_trials=int(hp.get("val_open_n_trials", 12)), mech_lr=mech_lr)
        vev["s_init_vec"] = torch.ones(int(vev["B"]), dtype=torch.float32)
        val_packs.append(vev)

    val_cl_streams = [int(s) * 3571 + gi * 31337 + 77 for gi in range(group_reps) for s in hp["val_seeds"]]
    val_cl_total = int(hp.get("val_cl_total_trials", 180))
    val_cl_full = build_shared_event_dataset(
        int(hp["val_seeds"][0]), val_cl_streams, n_trials=val_cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    val_cl_starts = [int(x) for x in hp.get("val_cl_start_trials", [30, 120])]
    val_slice_n = int(hp.get("val_slice_n_trials", slice_n_trials))
    for st_tr in val_cl_starts:
        vev = slice_event_dataset(val_cl_full, st_tr * int(val_cl_full["period_ticks"]), val_slice_n * int(val_cl_full["period_ticks"]))
        vev["s_init_vec"] = vev["s_init_teacher"]
        val_packs.append(vev)

    cfg_e_dict = eng.build_eng_imm_cfg_dict("E-strict", int(hp["train_run_seed"]), mech_lr=mech_lr)
    cfg_e_dict["params"]["edge_init_out_std"] = float(hp.get("edge_init_out_std", 0.02))
    cfg_e_dict["params"]["rule_init_seed"] = int(hp["train_run_seed"]) * 1000003 + 55001
    assert cfg_e_dict["input_diet"]["mode"] == "E-strict"
    cfg_a_dict = eng.build_eng_imm_cfg_dict("A", int(hp["train_run_seed"]), mech_lr=mech_lr)

    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology("P0")
    eng_e = MicrocircuitEngine(cfg_e, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.set_frozen(False)
    eng_a.rule.set_frozen(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))

    train_a_runs = [
        run_rule_on_shared_events(eng_a, ev, s_ampa_init=ev["s_init_vec"], train_grad=False, compute_cf=False)
        for ev in train_packs
    ]
    val_a_runs = [
        run_rule_on_shared_events(eng_a, vp, s_ampa_init=vp["s_init_vec"], train_grad=False, compute_cf=False)
        for vp in val_packs
    ]
    t_build_done = time.perf_counter()

    w_leak = float(hp.get("w_leak", 4.0))
    w_cf = float(hp.get("w_cf", 4.0))
    w_s = float(hp.get("w_s", 0.5))
    w_nmda = float(hp.get("w_nmda", 1.0))

    def eval_val_all() -> dict[str, float]:
        vals = []
        for vi, vp in enumerate(val_packs):
            va = val_a_runs[vi]
            run_e = run_rule_on_shared_events(eng_e, vp, s_ampa_init=vp["s_init_vec"], train_grad=False, compute_cf=True)
            assert torch.equal(run_e["t_active"], va["t_active"])
            _, d = _loss_v5_from_tensors(run_e, va, w_leak, w_cf, w_s, w_nmda)
            d["is_open"] = 1.0 if vi < n_val_open else 0.0
            vals.append(d)
        open_l = [x["loss_total"] for x in vals if x["is_open"] > 0.5]
        cl_l = [x["loss_total"] for x in vals if x["is_open"] < 0.5]
        return {
            "val_loss": float(np.mean([x["loss_total"] for x in vals])),
            "val_open_loss": float(np.mean(open_l)),
            "val_cl_loss": float(np.mean(cl_l)) if cl_l else 0.0,
            "val_mean_s_rmse_vs_A": float(np.mean([x["s_rmse_vs_A"] for x in vals])),
            "val_mean_s_sn_rmse_vs_A": float(np.mean([x["s_sn_rmse_vs_A"] for x in vals])),
        }

    base_val = eval_val_all()
    best_val = float("inf")
    best_sd = None
    best_update = 0
    val_hist = [base_val["val_loss"]]
    val_curve = [{"update": 0, **base_val}]
    curve = []
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0

    lr_min = float(hp.get("lr_min_frac", 0.1))
    max_updates = int(hp["max_updates"])
    min_updates = int(hp["min_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    mg = float(hp["max_grad_norm"])
    pack_rng = np.random.default_rng(int(hp["train_run_seed"]) * 7919 + 777)

    for ep in range(max_updates):
        frac = ep / max(1, max_updates - 1)
        lr_ep = float(hp["lr"]) * (lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr_ep

        pi = int(pack_rng.integers(0, len(train_packs)))
        ev = train_packs[pi]
        ta = train_a_runs[pi]
        opt.zero_grad(set_to_none=True)
        run_e = run_rule_on_shared_events(eng_e, ev, s_ampa_init=ev["s_init_vec"], train_grad=True, compute_cf=True)
        loss, parts = _loss_v5_from_tensors(run_e, ta, w_leak, w_cf, w_s, w_nmda)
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
            gn = -1.0
        parts["epoch"] = ep
        parts["pack_idx"] = pi
        parts["pack_kind"] = ev["pack_kind"]
        parts["gn"] = gn
        parts["lr"] = lr_ep
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_val_all()
            vloss = vp["val_loss"]
            val_hist.append(vloss)
            val_curve.append({"update": ep + 1, **vp})
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            if (ep + 1) % max(eval_every * 5, 100) == 0 or ep == 0:
                print(
                    f"[ENG-SUP-V5 {label}] ep {ep+1}/{max_updates} train={parts['loss_total']:.4f} (fit={parts['nmse_fit_mnz']:.3f} sn_fit={parts['nmse_fit_sn']:.3f}) "
                    f"val={vloss:.4f} (open={vp['val_open_loss']:.4f} cl={vp['val_cl_loss']:.4f} s_sn_rmse={vp['val_mean_s_sn_rmse_vs_A']:.4f}) best={best_val:.4f}@{best_update} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(val_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_hist[-(patience_evals + 1)]
                cur = val_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    assert open_pack_first is not None and open_streams_first is not None
    b_tr = min(4, int(open_pack_first["B"]))
    train_eval_ds = build_shared_event_dataset(
        int(hp["train_run_seed"]), list(open_streams_first[:b_tr]), n_trials=open_n_trials, mech_lr=mech_lr,
    )
    pack0_out = eval_rule_on_events(
        best_sd, cfg_e_dict, cfg_a_dict, [train_eval_ds], [open_pack_first["s_init_vec"][:b_tr].clone()]
    )
    train_pack0_arrays = {
        "ds_pred": pack0_out["ds_pred"], "ds_teacher": pack0_out["ds_teacher"],
        "ds_cf0": pack0_out["ds_cf0"], "m_val": pack0_out["m_val"],
    }
    out_dir = eng.ENG_DIR / "sup_v5"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_sup_v5_gate_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "label": label, "arm": "ENG-SUP", "mechanism_origin": "distilled_from_teacher",
        "training_signal": SUP_V5_LOSS_SPEC,
        "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict, "hp": dict(hp),
        "best_sd": best_sd, "best_update": best_update, "best_val_loss": best_val,
        "baseline_untrained_val_loss": base_val["val_loss"], "final_val_loss": val_hist[-1],
        "curve": curve, "val_curve": val_curve,
        "converged_stop": bool(converged_stop), "n_updates_executed": n_done, "nonfinite_steps": nonfinite_steps,
        "dataset_build_wall_sec": t_build_done - t0, "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path),
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["val_loss"],
        "final_val_loss": val_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "dataset_build_wall_sec": ckpt["dataset_build_wall_sec"],
        "wall_sec": ckpt["wall_sec"],
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
        "train_pack0_arrays": train_pack0_arrays,
    }


def train_eng_supervised_v6(job: dict[str, Any]) -> dict[str, Any]:
    """v5 loss with best-val selection and plateau driven by s_ampa trajectory RMSE vs A (E-N9)."""
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    label = str(job["label"])
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    group_reps = int(hp.get("group_reps", 4))
    mech_lr = float(hp.get("teacher_mech_lr", 0.004))
    slice_n_trials = int(hp.get("slice_n_trials", 12))
    s_jit = float(hp.get("s_jitter_abs", 1.0))
    cl_total = int(hp.get("cl_total_trials", 180))
    cl_starts = [int(x) for x in hp.get("cl_start_trials", [0, 30, 60, 95, 135, 165])]
    n_open_packs = int(hp.get("n_open_packs", 2))
    open_n_trials = int(hp.get("open_n_trials", slice_n_trials))
    open_s_lo = float(hp.get("open_s_lo", 0.7))
    open_s_hi = float(hp.get("open_s_hi", 1.3))

    train_streams = [
        int(s) * 1009 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    cl_full = build_shared_event_dataset(
        int(hp["train_run_seed"]), train_streams, n_trials=cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    period_ticks = int(cl_full["period_ticks"])
    B_pack = int(cl_full["B"])

    train_packs: list[dict[str, Any]] = []
    pidx = 0
    for st_tr in cl_starts:
        ev = slice_event_dataset(cl_full, st_tr * period_ticks, slice_n_trials * period_ticks)
        r_j = np.random.default_rng(int(hp["train_run_seed"]) * 1009 + pidx * 7919 + 919)
        jit = torch.tensor(r_j.uniform(-s_jit, s_jit, size=int(ev["s_init_teacher"].shape[0])), dtype=torch.float32).view(-1, 1)
        s_base = ev["s_init_teacher"]
        s_vec = torch.clamp(s_base + jit.expand_as(s_base), min=0.2, max=4.0)
        ev["s_init_vec"] = s_vec
        ev["pack_kind"] = "A_closed_loop_local_jitter_s"
        train_packs.append(ev)
        pidx += 1

    open_pack_first = None
    open_streams_first = None
    for pi in range(n_open_packs):
        ostreams = [
            int(s) * 1009 + (pi + 10) * 65536 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
            for gi in range(group_reps) for s in hp["train_seeds"]
        ]
        oev = build_shared_event_dataset(int(hp["train_run_seed"]), ostreams, n_trials=open_n_trials, mech_lr=mech_lr)
        oev["s_init_vec"] = torch.linspace(open_s_lo, open_s_hi, int(oev["B"]), dtype=torch.float32)
        oev["pack_kind"] = "open_loop_retention"
        train_packs.append(oev)
        if open_pack_first is None:
            open_pack_first = oev
            open_streams_first = list(ostreams)

    val_packs: list[dict[str, Any]] = []
    n_val_open = 2
    for bi in range(n_val_open):
        vss = [int(s) * 3571 + bi * 5003 + 77 for s in hp["val_seeds"]]
        vev = build_shared_event_dataset(int(hp["val_seeds"][0]), vss, n_trials=int(hp.get("val_open_n_trials", 12)), mech_lr=mech_lr)
        vev["s_init_vec"] = torch.ones(int(vev["B"]), dtype=torch.float32)
        val_packs.append(vev)

    val_cl_streams = [int(s) * 3571 + gi * 31337 + 77 for gi in range(group_reps) for s in hp["val_seeds"]]
    val_cl_total = int(hp.get("val_cl_total_trials", 180))
    val_cl_full = build_shared_event_dataset(
        int(hp["val_seeds"][0]), val_cl_streams, n_trials=val_cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    val_cl_starts = [int(x) for x in hp.get("val_cl_start_trials", [30, 120])]
    val_slice_n = int(hp.get("val_slice_n_trials", slice_n_trials))
    for st_tr in val_cl_starts:
        vev = slice_event_dataset(val_cl_full, st_tr * int(val_cl_full["period_ticks"]), val_slice_n * int(val_cl_full["period_ticks"]))
        vev["s_init_vec"] = vev["s_init_teacher"]
        val_packs.append(vev)

    cfg_e_dict = eng.build_eng_imm_cfg_dict("E-strict", int(hp["train_run_seed"]), mech_lr=mech_lr)
    cfg_e_dict["params"]["edge_init_out_std"] = float(hp.get("edge_init_out_std", 0.02))
    cfg_e_dict["params"]["rule_init_seed"] = int(hp["train_run_seed"]) * 1000003 + 55001
    assert cfg_e_dict["input_diet"]["mode"] == "E-strict"
    cfg_a_dict = eng.build_eng_imm_cfg_dict("A", int(hp["train_run_seed"]), mech_lr=mech_lr)

    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology("P0")
    eng_e = MicrocircuitEngine(cfg_e, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.set_frozen(False)
    eng_a.rule.set_frozen(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))

    train_a_runs = [
        run_rule_on_shared_events(eng_a, ev, s_ampa_init=ev["s_init_vec"], train_grad=False, compute_cf=False)
        for ev in train_packs
    ]
    val_a_runs = [
        run_rule_on_shared_events(eng_a, vp, s_ampa_init=vp["s_init_vec"], train_grad=False, compute_cf=False)
        for vp in val_packs
    ]
    t_build_done = time.perf_counter()

    w_leak = float(hp.get("w_leak", 4.0))
    w_cf = float(hp.get("w_cf", 4.0))
    w_s = float(hp.get("w_s", 1.5))
    w_nmda = float(hp.get("w_nmda", 1.0))

    def eval_val_all() -> dict[str, float]:
        vals = []
        for vi, vp in enumerate(val_packs):
            va = val_a_runs[vi]
            run_e = run_rule_on_shared_events(eng_e, vp, s_ampa_init=vp["s_init_vec"], train_grad=False, compute_cf=True)
            assert torch.equal(run_e["t_active"], va["t_active"])
            _, d = _loss_v5_from_tensors(run_e, va, w_leak, w_cf, w_s, w_nmda)
            d["is_open"] = 1.0 if vi < n_val_open else 0.0
            vals.append(d)
        open_l = [x["loss_total"] for x in vals if x["is_open"] > 0.5]
        cl_l = [x["loss_total"] for x in vals if x["is_open"] < 0.5]
        s_rmse_mean = float(np.mean([x["s_rmse_vs_A"] for x in vals]))
        return {
            "val_loss": s_rmse_mean,
            "val_s_ampa_rmse_select": s_rmse_mean,
            "val_combined_loss_diagnostic": float(np.mean([x["loss_total"] for x in vals])),
            "val_open_loss_diagnostic": float(np.mean(open_l)),
            "val_cl_loss_diagnostic": float(np.mean(cl_l)) if cl_l else 0.0,
            "val_mean_s_rmse_vs_A": s_rmse_mean,
            "val_mean_s_sn_rmse_vs_A": float(np.mean([x["s_sn_rmse_vs_A"] for x in vals])),
        }

    base_val = eval_val_all()
    best_val = float("inf")
    best_sd = None
    best_update = 0
    val_hist = [base_val["val_loss"]]
    val_curve = [{"update": 0, **base_val}]
    curve = []
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0

    lr_min = float(hp.get("lr_min_frac", 0.05))
    max_updates = int(hp["max_updates"])
    min_updates = int(hp["min_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    mg = float(hp["max_grad_norm"])
    pack_rng = np.random.default_rng(int(hp["train_run_seed"]) * 7919 + 777)

    for ep in range(max_updates):
        frac = ep / max(1, max_updates - 1)
        lr_ep = float(hp["lr"]) * (lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr_ep

        pi = int(pack_rng.integers(0, len(train_packs)))
        ev = train_packs[pi]
        ta = train_a_runs[pi]
        opt.zero_grad(set_to_none=True)
        run_e = run_rule_on_shared_events(eng_e, ev, s_ampa_init=ev["s_init_vec"], train_grad=True, compute_cf=True)
        loss, parts = _loss_v5_from_tensors(run_e, ta, w_leak, w_cf, w_s, w_nmda)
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
            gn = -1.0
        parts["epoch"] = ep
        parts["pack_idx"] = pi
        parts["pack_kind"] = ev["pack_kind"]
        parts["gn"] = gn
        parts["lr"] = lr_ep
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_val_all()
            vloss = vp["val_s_ampa_rmse_select"]
            val_hist.append(vloss)
            val_curve.append({"update": ep + 1, **vp})
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            if (ep + 1) % max(eval_every * 5, 100) == 0 or ep == 0:
                print(
                    f"[ENG-SUP-V6 {label}] ep {ep+1}/{max_updates} train={parts['loss_total']:.4f} (s_rmse={parts['s_rmse_vs_A']:.4f}) "
                    f"val_s_rmse={vloss:.5f} best={best_val:.5f}@{best_update} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(val_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_hist[-(patience_evals + 1)]
                cur = val_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    assert open_pack_first is not None and open_streams_first is not None
    b_tr = min(4, int(open_pack_first["B"]))
    train_eval_ds = build_shared_event_dataset(
        int(hp["train_run_seed"]), list(open_streams_first[:b_tr]), n_trials=open_n_trials, mech_lr=mech_lr,
    )
    pack0_out = eval_rule_on_events(
        best_sd, cfg_e_dict, cfg_a_dict, [train_eval_ds], [open_pack_first["s_init_vec"][:b_tr].clone()]
    )
    train_pack0_arrays = {
        "ds_pred": pack0_out["ds_pred"], "ds_teacher": pack0_out["ds_teacher"],
        "ds_cf0": pack0_out["ds_cf0"], "m_val": pack0_out["m_val"],
    }
    out_dir = eng.ENG_DIR / "sup_v6"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_sup_v6_gate_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "label": label, "arm": "ENG-SUP", "mechanism_origin": "distilled_from_teacher",
        "training_signal": SUP_V5_LOSS_SPEC + "; best_sd selected on val s_ampa trajectory RMSE vs A (v6)",
        "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict, "hp": dict(hp),
        "best_sd": best_sd, "best_update": best_update, "best_val_loss": best_val,
        "selection_metric": "val_mean_s_rmse_vs_A",
        "baseline_untrained_val_loss": base_val["val_s_ampa_rmse_select"], "final_val_loss": val_hist[-1],
        "curve": curve, "val_curve": val_curve,
        "converged_stop": bool(converged_stop), "n_updates_executed": n_done, "nonfinite_steps": nonfinite_steps,
        "dataset_build_wall_sec": t_build_done - t0, "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path),
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["val_s_ampa_rmse_select"],
        "final_val_loss": val_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "dataset_build_wall_sec": ckpt["dataset_build_wall_sec"],
        "wall_sec": ckpt["wall_sec"], "selection_metric": "val_mean_s_rmse_vs_A",
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
        "train_pack0_arrays": train_pack0_arrays,
    }


def train_eng_supervised_v7(job: dict[str, Any]) -> dict[str, Any]:
    """v5 combined-loss selection with stronger s-trajectory weight w_s=4.0 and finer late lr (E-N10)."""
    boost_self()
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    hp = dict(job["hp"])
    label = str(job["label"])
    torch.set_num_threads(int(hp.get("num_threads_per_worker", 1)))

    group_reps = int(hp.get("group_reps", 4))
    mech_lr = float(hp.get("teacher_mech_lr", 0.004))
    slice_n_trials = int(hp.get("slice_n_trials", 12))
    s_jit = float(hp.get("s_jitter_abs", 1.0))
    cl_total = int(hp.get("cl_total_trials", 180))
    cl_starts = [int(x) for x in hp.get("cl_start_trials", [0, 30, 60, 95, 135, 165])]
    n_open_packs = int(hp.get("n_open_packs", 2))
    open_n_trials = int(hp.get("open_n_trials", slice_n_trials))
    open_s_lo = float(hp.get("open_s_lo", 0.7))
    open_s_hi = float(hp.get("open_s_hi", 1.3))

    train_streams = [
        int(s) * 1009 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
        for gi in range(group_reps) for s in hp["train_seeds"]
    ]
    cl_full = build_shared_event_dataset(
        int(hp["train_run_seed"]), train_streams, n_trials=cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    period_ticks = int(cl_full["period_ticks"])
    B_pack = int(cl_full["B"])

    train_packs: list[dict[str, Any]] = []
    pidx = 0
    for st_tr in cl_starts:
        ev = slice_event_dataset(cl_full, st_tr * period_ticks, slice_n_trials * period_ticks)
        r_j = np.random.default_rng(int(hp["train_run_seed"]) * 1009 + pidx * 7919 + 919)
        jit = torch.tensor(r_j.uniform(-s_jit, s_jit, size=int(ev["s_init_teacher"].shape[0])), dtype=torch.float32).view(-1, 1)
        s_base = ev["s_init_teacher"]
        s_vec = torch.clamp(s_base + jit.expand_as(s_base), min=0.2, max=4.0)
        ev["s_init_vec"] = s_vec
        ev["pack_kind"] = "A_closed_loop_local_jitter_s"
        train_packs.append(ev)
        pidx += 1

    open_pack_first = None
    open_streams_first = None
    for pi in range(n_open_packs):
        ostreams = [
            int(s) * 1009 + (pi + 10) * 65536 + gi * 31337 + int(hp["train_run_seed"]) * 13 + 101
            for gi in range(group_reps) for s in hp["train_seeds"]
        ]
        oev = build_shared_event_dataset(int(hp["train_run_seed"]), ostreams, n_trials=open_n_trials, mech_lr=mech_lr)
        oev["s_init_vec"] = torch.linspace(open_s_lo, open_s_hi, int(oev["B"]), dtype=torch.float32)
        oev["pack_kind"] = "open_loop_retention"
        train_packs.append(oev)
        if open_pack_first is None:
            open_pack_first = oev
            open_streams_first = list(ostreams)

    val_packs: list[dict[str, Any]] = []
    n_val_open = 2
    for bi in range(n_val_open):
        vss = [int(s) * 3571 + bi * 5003 + 77 for s in hp["val_seeds"]]
        vev = build_shared_event_dataset(int(hp["val_seeds"][0]), vss, n_trials=int(hp.get("val_open_n_trials", 12)), mech_lr=mech_lr)
        vev["s_init_vec"] = torch.ones(int(vev["B"]), dtype=torch.float32)
        val_packs.append(vev)

    val_cl_streams = [int(s) * 3571 + gi * 31337 + 77 for gi in range(group_reps) for s in hp["val_seeds"]]
    val_cl_total = int(hp.get("val_cl_total_trials", 180))
    val_cl_full = build_shared_event_dataset(
        int(hp["val_seeds"][0]), val_cl_streams, n_trials=val_cl_total, mech_lr=mech_lr,
        plasticity_on=True, record_s_ampa=True, rule_kind="A",
    )
    val_cl_starts = [int(x) for x in hp.get("val_cl_start_trials", [30, 120])]
    val_slice_n = int(hp.get("val_slice_n_trials", slice_n_trials))
    for st_tr in val_cl_starts:
        vev = slice_event_dataset(val_cl_full, st_tr * int(val_cl_full["period_ticks"]), val_slice_n * int(val_cl_full["period_ticks"]))
        vev["s_init_vec"] = vev["s_init_teacher"]
        val_packs.append(vev)

    cfg_e_dict = eng.build_eng_imm_cfg_dict("E-strict", int(hp["train_run_seed"]), mech_lr=mech_lr)
    cfg_e_dict["params"]["edge_init_out_std"] = float(hp.get("edge_init_out_std", 0.02))
    cfg_e_dict["params"]["rule_init_seed"] = int(hp["train_run_seed"]) * 1000003 + 55001
    assert cfg_e_dict["input_diet"]["mode"] == "E-strict"
    cfg_a_dict = eng.build_eng_imm_cfg_dict("A", int(hp["train_run_seed"]), mech_lr=mech_lr)

    cfg_e = MicrocircuitConfig.from_dict(cfg_e_dict)
    cfg_a = MicrocircuitConfig.from_dict(cfg_a_dict)
    topo = build_ladder_topology("P0")
    eng_e = MicrocircuitEngine(cfg_e, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_a = MicrocircuitEngine(cfg_a, B=B_pack, device="cpu", dtype=torch.float32, topology=topo)
    eng_e.rule.set_frozen(False)
    eng_a.rule.set_frozen(True)
    opt = torch.optim.Adam(eng_e.rule.parameters(), lr=float(hp["lr"]))

    train_a_runs = [
        run_rule_on_shared_events(eng_a, ev, s_ampa_init=ev["s_init_vec"], train_grad=False, compute_cf=False)
        for ev in train_packs
    ]
    val_a_runs = [
        run_rule_on_shared_events(eng_a, vp, s_ampa_init=vp["s_init_vec"], train_grad=False, compute_cf=False)
        for vp in val_packs
    ]
    t_build_done = time.perf_counter()

    w_leak = float(hp.get("w_leak", 4.0))
    w_cf = float(hp.get("w_cf", 4.0))
    w_s = float(hp.get("w_s", 4.0))
    w_nmda = float(hp.get("w_nmda", 1.0))

    def eval_val_all() -> dict[str, float]:
        vals = []
        for vi, vp in enumerate(val_packs):
            va = val_a_runs[vi]
            run_e = run_rule_on_shared_events(eng_e, vp, s_ampa_init=vp["s_init_vec"], train_grad=False, compute_cf=True)
            assert torch.equal(run_e["t_active"], va["t_active"])
            _, d = _loss_v5_from_tensors(run_e, va, w_leak, w_cf, w_s, w_nmda)
            d["is_open"] = 1.0 if vi < n_val_open else 0.0
            vals.append(d)
        open_l = [x["loss_total"] for x in vals if x["is_open"] > 0.5]
        cl_l = [x["loss_total"] for x in vals if x["is_open"] < 0.5]
        s_rmse_mean = float(np.mean([x["s_rmse_vs_A"] for x in vals]))
        return {
            "val_loss": float(np.mean([x["loss_total"] for x in vals])),
            "val_s_ampa_rmse_diagnostic": s_rmse_mean,
            "val_open_loss": float(np.mean(open_l)),
            "val_cl_loss": float(np.mean(cl_l)) if cl_l else 0.0,
            "val_mean_s_rmse_vs_A": s_rmse_mean,
            "val_mean_s_sn_rmse_vs_A": float(np.mean([x["s_sn_rmse_vs_A"] for x in vals])),
        }

    base_val = eval_val_all()
    best_val = float("inf")
    best_sd = None
    best_update = 0
    val_hist = [base_val["val_loss"]]
    val_curve = [{"update": 0, **base_val}]
    curve = []
    nonfinite_steps = 0
    converged_stop = False
    n_done = 0

    lr_min = float(hp.get("lr_min_frac", 0.05))
    max_updates = int(hp["max_updates"])
    min_updates = int(hp["min_updates"])
    eval_every = int(hp["eval_every"])
    patience_evals = int(hp["patience_evals"])
    plateau_rel_tol = float(hp["plateau_rel_tol"])
    mg = float(hp["max_grad_norm"])
    pack_rng = np.random.default_rng(int(hp["train_run_seed"]) * 7919 + 777)

    for ep in range(max_updates):
        frac = ep / max(1, max_updates - 1)
        lr_ep = float(hp["lr"]) * (lr_min + (1.0 - lr_min) * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr_ep

        pi = int(pack_rng.integers(0, len(train_packs)))
        ev = train_packs[pi]
        ta = train_a_runs[pi]
        opt.zero_grad(set_to_none=True)
        run_e = run_rule_on_shared_events(eng_e, ev, s_ampa_init=ev["s_init_vec"], train_grad=True, compute_cf=True)
        loss, parts = _loss_v5_from_tensors(run_e, ta, w_leak, w_cf, w_s, w_nmda)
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
            gn = -1.0
        parts["epoch"] = ep
        parts["pack_idx"] = pi
        parts["pack_kind"] = ev["pack_kind"]
        parts["gn"] = gn
        parts["lr"] = lr_ep
        curve.append(parts)
        n_done = ep + 1

        if (ep + 1) % eval_every == 0 or ep == 0:
            vp = eval_val_all()
            vloss = vp["val_loss"]
            val_hist.append(vloss)
            val_curve.append({"update": ep + 1, **vp})
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_sd = cpu_clone_tree(eng_e.rule.state_dict())
                best_update = ep + 1
            if (ep + 1) % max(eval_every * 5, 100) == 0 or ep == 0:
                print(
                    f"[ENG-SUP-V7 {label}] ep {ep+1}/{max_updates} train={parts['loss_total']:.4f} (fit={parts['nmse_fit_mnz']:.3f} s={parts['nmse_s_traj']:.3f}) "
                    f"val={vloss:.4f} (open={vp['val_open_loss']:.4f} cl={vp['val_cl_loss']:.4f} s_rmse={vp['val_s_ampa_rmse_diagnostic']:.4f}) best={best_val:.4f}@{best_update} "
                    f"wall={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
            if len(val_hist) > patience_evals + 1 and (ep + 1) >= min_updates:
                prev = val_hist[-(patience_evals + 1)]
                cur = val_hist[-1]
                rel_imp = (prev - cur) / max(abs(prev), 1e-8)
                if rel_imp < plateau_rel_tol:
                    converged_stop = True
                    break

    if best_sd is None:
        best_sd = cpu_clone_tree(eng_e.rule.state_dict())
    assert open_pack_first is not None and open_streams_first is not None
    b_tr = min(4, int(open_pack_first["B"]))
    train_eval_ds = build_shared_event_dataset(
        int(hp["train_run_seed"]), list(open_streams_first[:b_tr]), n_trials=open_n_trials, mech_lr=mech_lr,
    )
    pack0_out = eval_rule_on_events(
        best_sd, cfg_e_dict, cfg_a_dict, [train_eval_ds], [open_pack_first["s_init_vec"][:b_tr].clone()]
    )
    train_pack0_arrays = {
        "ds_pred": pack0_out["ds_pred"], "ds_teacher": pack0_out["ds_teacher"],
        "ds_cf0": pack0_out["ds_cf0"], "m_val": pack0_out["m_val"],
    }
    out_dir = eng.ENG_DIR / "sup_v7"
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_path = out_dir / f"{label}.pt"
    ckpt = {
        "kind": "eng_sup_v7_gate_checkpoint",
        "is_scientific_result": False, "engineering_mode": True,
        "label": label, "arm": "ENG-SUP", "mechanism_origin": "distilled_from_teacher",
        "training_signal": SUP_V5_LOSS_SPEC + f"; combined loss best_sd selection with w_s={w_s}",
        "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict, "hp": dict(hp),
        "best_sd": best_sd, "best_update": best_update, "best_val_loss": best_val,
        "selection_metric": "val_combined_loss_total_mean",
        "baseline_untrained_val_loss": base_val["val_loss"], "final_val_loss": val_hist[-1],
        "curve": curve, "val_curve": val_curve,
        "converged_stop": bool(converged_stop), "n_updates_executed": n_done, "nonfinite_steps": nonfinite_steps,
        "dataset_build_wall_sec": t_build_done - t0, "wall_sec": time.perf_counter() - t0,
    }
    save_checkpoint_file(ckpt, str(ck_path))
    eng.assert_scientific_budgets_untouched()
    return {
        "label": label, "ckpt_path": str(ck_path),
        "best_update": best_update, "best_val_loss": best_val, "baseline_untrained_val_loss": base_val["val_loss"],
        "final_val_loss": val_hist[-1], "converged_stop": bool(converged_stop), "n_updates_executed": n_done,
        "nonfinite_steps": nonfinite_steps, "dataset_build_wall_sec": ckpt["dataset_build_wall_sec"],
        "wall_sec": ckpt["wall_sec"], "selection_metric": "val_combined_loss_total_mean",
        "best_sd": best_sd, "cfg_e_dict": cfg_e_dict, "cfg_a_dict": cfg_a_dict,
        "train_pack0_arrays": train_pack0_arrays,
    }
