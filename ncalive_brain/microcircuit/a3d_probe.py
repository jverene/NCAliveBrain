"""Frozen-clone probes, D1-style L0 ridge probe, and paired life arms for arm A on 3D scaffold.

All probe recordings run with `plasticity_enabled=False`, `rule.set_frozen(True)`, and
`torch.no_grad()`. Canonical tensors, tick, RNGs, and task `state_dict()` are verified unchanged
around `probe_a3d_frozen_clone`. Features mirror D1 (`PreOutcomeRecorder` + `o_window_features`):
- `o_preout_bins`: per-cell `O` spike counts in 6 bins over `[0, out_start)` reshaped to
  `[n_trials, 6*n_O]` (`D1` primary L0 ridge view `o_preout_bins` and L1 `ridge` view);
- `o_anticip` contrast: mean rate of `O` in `[anticip_start, out_start)` on `y_target==1` minus
  `y_target==0` trials — **D1 primary L1 behavioural metric (`gain_anticip_diff_hz`)**;
- `o_ro` (`[ro_start, out_start)`, secondary descriptive window) and `o_postcue`
  (`[cue_start, min(out_start, cue_end+30))`) contrasts reported alongside, never hidden.

External `RidgeProbe` is never written into organism synapses and never used during life.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit.a3d_config import Task3DConfig
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import canonical_snapshot, canonical_unchanged, fit_eval_ridge, paired_permutation_p_one_sided
from ncalive_brain.microcircuit.plasticity import MechanisticRule
from ncalive_brain.microcircuit.state import Topology
from ncalive_brain.microcircuit.tasks import RidgeProbe
from ncalive_brain.microcircuit.a3d_task import RegionalCurriculumTask


def build_engine_from_org_sd(organism_sd: dict[str, Any], device: str | torch.device = "cpu") -> MicrocircuitEngine:
    """Build a clean bare `MicrocircuitEngine` + `MechanisticRule` + `RegionalCurriculumTask` from checkpoint dict."""
    mc_cfg = MicrocircuitConfig.from_dict(organism_sd["mc_cfg_dict"])
    mc_cfg.seed = int(organism_sd["organism_seed"])
    dev = torch.device(device) if isinstance(device, str) else device
    mc_cfg.device = dev.type
    dt = torch.float32 if mc_cfg.dtype == "float32" else torch.float64
    eng_sd = organism_sd["engine_sd"]
    topo = Topology.from_state_dict(eng_sd["state"]["topology"], dev, dt)
    eng = MicrocircuitEngine(mc_cfg, B=1, device=dev, dtype=dt, topology=topo)
    eng.rule = MechanisticRule(mc_cfg, eng.reg)
    eng.rule.set_frozen(True)
    task_sd = eng_sd["task"]
    t = RegionalCurriculumTask(
        task_cfg=Task3DConfig(**task_sd["cfg_task_3d"]),
        mc_cfg=mc_cfg,
        topo=topo,
        stream_seed=int(task_sd["stream_seed"]),
        contingency_seed=int(task_sd["contingency_seed"]),
        subset_seed=int(task_sd["subset_seed"]),
    )
    eng.set_task(t)
    eng.load_state_dict(eng_sd)
    eng.state.cfg = eng.cfg
    return eng


def _record_direct(
    engine: MicrocircuitEngine,
    n_trials: int,
    stream_seed: int,
    phase_origin_tick: int | None = None,
    probe_c_plus_override: int | None = None,
    probe_cue_set_override: int | None = None,
    n_bins: int = 6,
    shuffled_reward: bool = False,
    probe_mode_override: str | None = None,
) -> dict[str, Any]:
    """Record continuous full-period ticks on an already-frozen engine (`plasticity_enabled=False`).

    Mutates only the passed engine's activity/time state (caller passes clone or dedicated L0 engine).
    Bin edges match `PreOutcomeRecorder`: `round(linspace(0, out_start, n_bins+1))` ticks.
    """
    if engine.plasticity_enabled:
        raise ValueError("_record_direct requires engine.plasticity_enabled == False")
    t = engine.task
    if not isinstance(t, RegionalCurriculumTask):
        raise ValueError("A3D probes require engine.task to be RegionalCurriculumTask")
    engine.rule.set_frozen(True)

    t.stream_seed = int(stream_seed)
    t.phase_origin_tick = int(engine.tick if phase_origin_tick is None else phase_origin_tick)
    t.probe_c_plus_override = None if probe_c_plus_override is None else int(probe_c_plus_override)
    t.probe_cue_set_override = None if probe_cue_set_override is None else int(probe_cue_set_override)
    t.probe_mode_override = None if probe_mode_override is None else str(probe_mode_override)
    t.shuffled_reward = bool(shuffled_reward)
    t.manual_m_ticks = 0
    t.manual_m_val = 0.0

    n_trials = int(n_trials)
    n_bins = int(n_bins)
    period = int(t.period_ticks)
    origin = int(t.phase_origin_tick)
    if (int(engine.tick) - origin) % period != 0:
        raise ValueError("phase_origin_tick must be an integer multiple of period relative to engine start tick")

    out_start = int(t.out_start_ticks)
    ro_start = int(t.ro_start_ticks)
    ro_end = int(t.ro_end_ticks)
    ant_start = int(t.anticip_start_ticks)
    ant_end = int(t.anticip_end_ticks)
    postcue_end = min(out_start, int(t.cue_end_ticks) + 30)
    cue_start = int(t.cue_start_ticks)

    edges = np.linspace(0, out_start, n_bins + 1).round().astype(np.int64)
    t_rel_arr = np.arange(period, dtype=np.int64)
    bin_of_trel = np.full(period, -1, dtype=np.int64)
    inside = (t_rel_arr >= edges[0]) & (t_rel_arr < edges[-1])
    bin_of_trel[inside] = np.clip(np.searchsorted(edges, t_rel_arr[inside], side="right") - 1, 0, n_bins - 1)
    ro_mask_arr = (t_rel_arr >= ro_start) & (t_rel_arr < ro_end)
    ant_mask_arr = (t_rel_arr >= ant_start) & (t_rel_arr < ant_end)
    postcue_mask_arr = (t_rel_arr >= cue_start) & (t_rel_arr < postcue_end)

    labels = [t.trial_info_at_tick(origin + j * period + 1) for j in range(n_trials)]
    y_target = np.array([int(d["y_target"]) for d in labels], dtype=np.int64)
    y_cue = np.array([int(d["cue"]) for d in labels], dtype=np.int64)
    y_reward = np.array([int(bool(d["rewarded"])) for d in labels], dtype=np.int64)

    o_ids_np = np.asarray(t.readout_ids, dtype=np.int64)
    n_o = max(1, len(o_ids_np))
    is_exc_np = np.asarray(engine.topo.phenotype_cell["is_exc"], dtype=np.float64) > 0.5
    n_exc = max(1, int(is_exc_np.sum()))
    n_inh = max(1, int((~is_exc_np).sum()))

    s_idx = engine.reg.e_idx("s_ampa")
    s_ampa_before = engine.state.edge_ch[:, :, s_idx].detach().clone()

    bins_all = np.zeros((n_trials, n_bins, n_o), dtype=np.float64)
    cur_bins = np.zeros((n_bins, n_o), dtype=np.float64)
    o_ro_counts = np.zeros(n_trials, dtype=np.float64)
    o_ant_counts = np.zeros(n_trials, dtype=np.float64)
    o_postcue_counts = np.zeros(n_trials, dtype=np.float64)
    cur_ro = 0.0
    cur_ant = 0.0
    cur_postcue = 0.0

    e_spk = 0.0
    i_spk = 0.0
    total_ticks = n_trials * period
    dt_ms = float(engine.cfg.plant.dt_ms)

    with torch.no_grad():
        for i in range(total_ticks):
            spk = engine.step_one()[0]
            s_np = spk.detach().cpu().numpy()
            o_s = s_np[o_ids_np]
            s_o_sum = float(o_s.sum())
            tr_mod = i % period
            b_idx = int(bin_of_trel[tr_mod])
            if b_idx >= 0:
                cur_bins[b_idx] += o_s
            if ro_mask_arr[tr_mod]:
                cur_ro += s_o_sum
            if ant_mask_arr[tr_mod]:
                cur_ant += s_o_sum
            if postcue_mask_arr[tr_mod]:
                cur_postcue += s_o_sum
            e_spk += float(s_np[is_exc_np].sum())
            i_spk += float(s_np[~is_exc_np].sum())

            if tr_mod == period - 1:
                j = i // period
                bins_all[j] = cur_bins
                o_ro_counts[j] = cur_ro
                o_ant_counts[j] = cur_ant
                o_postcue_counts[j] = cur_postcue
                cur_bins.fill(0.0)
                cur_ro = 0.0
                cur_ant = 0.0
                cur_postcue = 0.0

    weights_frozen_bitwise = bool(torch.equal(s_ampa_before, engine.state.edge_ch[:, :, s_idx].detach()))
    fin = bool(
        torch.isfinite(engine.state.cell_ch).all().item()
        and torch.isfinite(engine.state.edge_ch).all().item()
    )
    dt_s = dt_ms / 1000.0
    total_dur_s = max(1e-9, total_ticks * dt_s)
    ro_dur_s = max(1e-9, (ro_end - ro_start) * dt_s)
    ant_dur_s = max(1e-9, (ant_end - ant_start) * dt_s)
    postcue_dur_s = max(1e-9, (postcue_end - cue_start) * dt_s)

    o_ro_hz = o_ro_counts / (n_o * ro_dur_s)
    o_ant_hz = o_ant_counts / (n_o * ant_dur_s)
    o_post_hz = o_postcue_counts / (n_o * postcue_dur_s)

    def diff(r: np.ndarray) -> tuple[float, float, float]:
        m1 = y_target == 1
        m0 = y_target == 0
        r1 = float(r[m1].mean()) if m1.any() else 0.0
        r0 = float(r[m0].mean()) if m0.any() else 0.0
        return r1 - r0, r1, r0

    ro_diff, ro1, ro0 = diff(o_ro_hz)
    ant_diff, ant1, ant0 = diff(o_ant_hz)
    post_diff, post1, post0 = diff(o_post_hz)

    centers = 0.5 * (edges[:-1] + edges[1:])
    a_cols = np.where((centers >= ant_start) & (centers < out_start))[0]
    if len(a_cols) == 0:
        a_cols = np.array([n_bins - 1], dtype=np.int64)

    o_preout_bins = bins_all.reshape(n_trials, n_bins * n_o).astype(np.float64)
    o_anticip_bins = bins_all[:, a_cols, :].reshape(n_trials, len(a_cols) * n_o).astype(np.float64)

    return {
        "o_anticip_diff_hz": float(ant_diff),
        "o_anticip_rate_target1_hz": float(ant1),
        "o_anticip_rate_target0_hz": float(ant0),
        "o_ro_diff_hz": float(ro_diff),
        "o_ro_rate_target1_hz": float(ro1),
        "o_ro_rate_target0_hz": float(ro0),
        "o_postcue_diff_hz": float(post_diff),
        "o_postcue_rate_target1_hz": float(post1),
        "o_postcue_rate_target0_hz": float(post0),
        "mean_o_ro_rate_hz": float(o_ro_hz.mean()) if len(o_ro_hz) else 0.0,
        "mean_o_anticip_rate_hz": float(o_ant_hz.mean()) if len(o_ant_hz) else 0.0,
        "mean_e_rate_hz": e_spk / n_exc / total_dur_s,
        "mean_i_rate_hz": i_spk / n_inh / total_dur_s,
        "positive_target_fraction": float(np.mean(y_target)) if len(y_target) else 0.0,
        "o_preout_bins": o_preout_bins,
        "o_anticip_bins": o_anticip_bins,
        "y_target": y_target,
        "y_cue": y_cue,
        "y_reward": y_reward,
        "o_anticip_rate_hz_per_trial": o_ant_hz,
        "nonfinite_ok": fin,
        "weights_frozen_bitwise_on_stream": weights_frozen_bitwise,
        "stream_seed": int(stream_seed),
        "phase_origin_tick": int(origin),
        "start_tick": int(engine.tick - total_ticks),
        "end_tick": int(engine.tick),
        "n_trials": int(n_trials),
        "n_bins": int(n_bins),
        "bin_edges_ticks": edges.tolist(),
        "anticip_window_ticks": [int(ant_start), int(out_start)],
        "ro_window_ticks": [int(ro_start), int(ro_end)],
    }


def run_stream_on_frozen_clone(
    engine: MicrocircuitEngine,
    n_trials: int,
    stream_seed: int,
    probe_c_plus_override: int | None = None,
    probe_cue_set_override: int | None = None,
    phase_origin_tick: int | None = None,
    n_bins: int = 6,
    probe_mode_override: str | None = None,
) -> dict[str, Any]:
    """Run `n_trials` continuous full-period ticks on a fresh frozen branch clone of `engine`."""
    cl = engine.clone()
    cl.plasticity_enabled = False
    cl.rule.set_frozen(True)
    cl.state.cfg = cl.cfg
    return _record_direct(
        cl, n_trials=n_trials, stream_seed=int(stream_seed),
        phase_origin_tick=phase_origin_tick, probe_c_plus_override=probe_c_plus_override,
        probe_cue_set_override=probe_cue_set_override, n_bins=n_bins, shuffled_reward=False,
        probe_mode_override=probe_mode_override,
    )


def _public_stream_summary(s: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "o_anticip_diff_hz", "o_anticip_rate_target1_hz", "o_anticip_rate_target0_hz",
        "o_ro_diff_hz", "o_ro_rate_target1_hz", "o_ro_rate_target0_hz",
        "o_postcue_diff_hz", "mean_o_ro_rate_hz", "mean_o_anticip_rate_hz",
        "mean_e_rate_hz", "mean_i_rate_hz", "positive_target_fraction",
        "nonfinite_ok", "weights_frozen_bitwise_on_stream", "stream_seed", "phase_origin_tick",
        "start_tick", "end_tick", "n_trials", "n_bins", "bin_edges_ticks", "anticip_window_ticks", "ro_window_ticks",
    )
    return {k: s[k] for k in keys}


def probe_a3d_frozen_clone(
    engine: MicrocircuitEngine,
    n_trials: int = 40,
    stream_seed: int = 777,
    n_fit_trials: int = 24,
    fit_stream_seed: int = 778,
    probe_c_plus_override: int | None = None,
    probe_cue_set_override: int | None = None,
    n_bins: int = 6,
    alpha: float = 10.0,
    phase_origin_tick: int | None = None,
    ind_stream_seed: int | None = None,
    ind_n_trials: int | None = None,
    probe_mode_override: str | None = None,
) -> dict[str, Any]:
    """Frozen-clone probe with external ridge on per-cell `O` `o_preout_bins` (D1 view)."""
    snap = canonical_snapshot(engine)
    src_before = engine.topo.edge_src.detach().cpu().clone()
    dst_before = engine.topo.edge_dst.detach().cpu().clone()
    origin = int(engine.tick if phase_origin_tick is None else phase_origin_tick)

    te = run_stream_on_frozen_clone(
        engine, n_trials=n_trials, stream_seed=int(stream_seed),
        probe_c_plus_override=probe_c_plus_override, probe_cue_set_override=probe_cue_set_override,
        phase_origin_tick=origin, n_bins=n_bins, probe_mode_override=probe_mode_override,
    )
    fit = run_stream_on_frozen_clone(
        engine, n_trials=int(n_fit_trials), stream_seed=int(fit_stream_seed),
        probe_c_plus_override=probe_c_plus_override, probe_cue_set_override=probe_cue_set_override,
        phase_origin_tick=origin, n_bins=n_bins, probe_mode_override=probe_mode_override,
    )
    ridge_pre = fit_eval_ridge(fit["o_preout_bins"], fit["y_target"], te["o_preout_bins"], te["y_target"], alpha=float(alpha))
    ridge_ant = fit_eval_ridge(fit["o_anticip_bins"], fit["y_target"], te["o_anticip_bins"], te["y_target"], alpha=float(alpha))
    ridge_out = {
        "view_name": "o_preout_bins",
        "alpha": float(alpha),
        "accuracy": float(ridge_pre["accuracy"]),
        "ci95_low": float(ridge_pre["ci95_low"]),
        "ci95_high": float(ridge_pre["ci95_high"]),
        "majority_baseline_acc": float(ridge_pre["majority_baseline_acc"]),
        "chance_level": 0.5,
        "above_chance": float(ridge_pre["accuracy"]) - 0.5,
        "n_train": int(ridge_pre["n_train"]),
        "n_test": int(ridge_pre["n_test"]),
    }
    ridge_ant_out = {
        "view_name": "o_anticip_bins",
        "accuracy": float(ridge_ant["accuracy"]),
        "ci95_low": float(ridge_ant["ci95_low"]),
        "majority_baseline_acc": float(ridge_ant["majority_baseline_acc"]),
        "n_train": int(ridge_ant["n_train"]),
        "n_test": int(ridge_ant["n_test"]),
    }

    streams_pub: dict[str, Any] = {
        "test": _public_stream_summary(te),
        "fit": _public_stream_summary(fit),
    }
    ind_ant_diff = None
    ind_ro_diff = None
    ind_ridge_acc = None
    if ind_stream_seed is not None:
        n_ind = int(ind_n_trials if ind_n_trials is not None else n_trials)
        ind_s = run_stream_on_frozen_clone(
            engine, n_trials=n_ind, stream_seed=int(ind_stream_seed),
            probe_c_plus_override=probe_c_plus_override, probe_cue_set_override=probe_cue_set_override,
            phase_origin_tick=origin, n_bins=n_bins, probe_mode_override=probe_mode_override,
        )
        ind_ridge = RidgeProbe(alpha=float(alpha)).fit(fit["o_preout_bins"], fit["y_target"])
        ind_ridge_acc = float(ind_ridge.accuracy_binary(ind_s["o_preout_bins"], ind_s["y_target"]))
        ind_pub = _public_stream_summary(ind_s)
        ind_pub["ridge_acc_from_778_fit"] = ind_ridge_acc
        ind_pub["ridge_ci95_low_from_778_fit"] = ind_ridge_acc - 1.96 * math.sqrt(max(ind_ridge_acc * (1 - ind_ridge_acc), 1e-9) / max(1, n_ind))
        streams_pub["ind"] = ind_pub
        ind_ant_diff = float(ind_s["o_anticip_diff_hz"])
        ind_ro_diff = float(ind_s["o_ro_diff_hz"])

    checks = canonical_unchanged(engine, snap)
    checks["edge_src_unchanged"] = bool(torch.equal(engine.topo.edge_src.detach().cpu(), src_before))
    checks["edge_dst_unchanged"] = bool(torch.equal(engine.topo.edge_dst.detach().cpu(), dst_before))
    canonical_all = bool(all(checks.values()))

    nonfinite_ok = bool(te["nonfinite_ok"] and fit["nonfinite_ok"] and ("ind" not in streams_pub or streams_pub["ind"]["nonfinite_ok"]))
    reg = engine.reg
    out = {
        "o_anticip_diff_hz": float(te["o_anticip_diff_hz"]),
        "o_ro_diff_hz": float(te["o_ro_diff_hz"]),
        "o_postcue_diff_hz": float(te["o_postcue_diff_hz"]),
        "o_ro_rate_target1_hz": float(te["o_ro_rate_target1_hz"]),
        "o_ro_rate_target0_hz": float(te["o_ro_rate_target0_hz"]),
        "o_anticip_rate_target1_hz": float(te["o_anticip_rate_target1_hz"]),
        "o_anticip_rate_target0_hz": float(te["o_anticip_rate_target0_hz"]),
        "mean_o_ro_rate_hz": float(te["mean_o_ro_rate_hz"]),
        "mean_o_anticip_rate_hz": float(te["mean_o_anticip_rate_hz"]),
        "mean_e_rate_hz": float(te["mean_e_rate_hz"]),
        "mean_i_rate_hz": float(te["mean_i_rate_hz"]),
        "ridge_ro_bins_o": ridge_out,
        "ridge_o_anticip_bins": ridge_ant_out,
        "weights_frozen_bitwise": bool(te["weights_frozen_bitwise_on_stream"] and fit["weights_frozen_bitwise_on_stream"] and ("ind" not in streams_pub or streams_pub["ind"]["weights_frozen_bitwise_on_stream"])),
        "nonfinite_ok": nonfinite_ok,
        "s_ampa_mean": float(engine.state.edge_ch[0, :, reg.e_idx("s_ampa")].mean().detach().item()),
        "s_gaba_mean": float(engine.state.edge_ch[0, :, reg.e_idx("s_gaba")].mean().detach().item()),
        "canonical_unchanged_all": canonical_all,
        "canonical_checks": checks,
        "plasticity_enabled_on_probe": False,
        "rule_frozen_on_probe": True,
        "bptt_horizon_ms": 0.0,
        "stream_seed": int(stream_seed),
        "fit_stream_seed": int(fit_stream_seed),
        "n_test_trials": int(n_trials),
        "n_fit_trials": int(n_fit_trials),
        "probe_c_plus_override": None if probe_c_plus_override is None else int(probe_c_plus_override),
        "probe_cue_set_override": None if probe_cue_set_override is None else int(probe_cue_set_override),
        "probe_mode_override": None if probe_mode_override is None else str(probe_mode_override),
        "phase_origin_tick_used": int(origin),
        "streams": streams_pub,
    }
    if ind_ant_diff is not None:
        out["ind_o_anticip_diff_hz"] = float(ind_ant_diff)
        out["ind_o_ro_diff_hz"] = float(ind_ro_diff)
        out["ind_ridge_accuracy"] = float(ind_ridge_acc)
        out["ind_ridge_ci95_low"] = float(streams_pub["ind"]["ridge_ci95_low_from_778_fit"])
    return out


def probe_a3d_l0_ridge(
    engine: MicrocircuitEngine,
    n_train_trials: int = 40,
    n_test_trials: int = 60,
    train_stream_seed: int | None = None,
    test_stream_seed: int = 777,
    alpha: float = 10.0,
    n_bins: int = 6,
    probe_c_plus_override: int | None = None,
    probe_cue_set_override: int | None = None,
    probe_mode_override: str | None = None,
) -> dict[str, Any]:
    """Exact D1 `level0_worker` protocol on a dedicated never-plastic L0 engine (`plasticity_enabled=False`).

    Runs `n_train_trials` directly on `engine` (reservoir warms up; weights verified bitwise frozen)
    then `n_test_trials` on `probe_frozen_clone`-equivalent clone with `phase_origin_tick = engine.tick`
    (matches `run_mc_g1_gate.level0_worker` sequencing). Primary view `o_preout_bins` target ridge.
    """
    if engine.plasticity_enabled:
        raise ValueError("probe_a3d_l0_ridge requires never-plastic engine (plasticity_enabled=False)")
    sa_idx = engine.reg.e_idx("s_ampa")
    s_init = engine.state.edge_ch[:, :, sa_idx].detach().clone()
    t_stream = int(engine.task.stream_seed if train_stream_seed is None else train_stream_seed)
    start_tick = int(engine.tick)

    tr = _record_direct(
        engine, n_trials=int(n_train_trials), stream_seed=t_stream,
        phase_origin_tick=start_tick, probe_c_plus_override=probe_c_plus_override, probe_cue_set_override=probe_cue_set_override,
        n_bins=int(n_bins), probe_mode_override=probe_mode_override,
    )
    te = run_stream_on_frozen_clone(
        engine, n_trials=int(n_test_trials), stream_seed=int(test_stream_seed),
        probe_c_plus_override=probe_c_plus_override, probe_cue_set_override=probe_cue_set_override,
        phase_origin_tick=int(engine.tick), n_bins=int(n_bins), probe_mode_override=probe_mode_override,
    )

    views_out: dict[str, Any] = {}
    for vname, key in (("o_preout_bins", "o_preout_bins"), ("o_anticip_bins", "o_anticip_bins")):
        views_out[vname] = {
            "target": fit_eval_ridge(tr[key], tr["y_target"], te[key], te["y_target"], alpha=float(alpha)),
            "cue": fit_eval_ridge(tr[key], tr["y_cue"], te[key], te["y_cue"], alpha=float(alpha)),
        }

    weights_frozen = bool(torch.equal(engine.state.edge_ch[:, :, sa_idx], s_init) and te["weights_frozen_bitwise_on_stream"])
    primary = views_out["o_preout_bins"]["target"]
    l0_pass = bool(
        weights_frozen
        and primary["ci95_low"] > 0.5
        and primary["accuracy"] >= 0.55
        and primary["accuracy"] > primary["majority_baseline_acc"]
    )
    return {
        "seed_stream_train": int(t_stream),
        "stream_seed_test": int(test_stream_seed),
        "n_train_trials": int(n_train_trials),
        "n_test_trials": int(n_test_trials),
        "weights_frozen_bitwise": weights_frozen,
        "mean_e_rate_hz_train": float(tr["mean_e_rate_hz"]),
        "mean_e_rate_hz_test": float(te["mean_e_rate_hz"]),
        "mean_o_ro_rate_hz_test": float(te["mean_o_ro_rate_hz"]),
        "o_anticip_diff_initial_hz": float(te["o_anticip_diff_hz"]),
        "o_ro_diff_initial_hz": float(te["o_ro_diff_hz"]),
        "views": views_out,
        "primary_target_acc": float(primary["accuracy"]),
        "primary_ci95_low": float(primary["ci95_low"]),
        "primary_ci95_high": float(primary["ci95_high"]),
        "primary_majority_baseline_acc": float(primary["majority_baseline_acc"]),
        "ridge_acc": float(primary["accuracy"]),
        "ci95_low": float(primary["ci95_low"]),
        "l0_pass": l0_pass,
        "nonfinite_ok": bool(tr["nonfinite_ok"] and te["nonfinite_ok"]),
        "phase_origin_tick_test": int(te["phase_origin_tick"]),
    }


def probe_a3d_from_state_dict(
    organism_sd: dict[str, Any],
    n_trials: int = 40,
    stream_seed: int = 777,
    n_fit_trials: int = 24,
    fit_stream_seed: int = 778,
    probe_c_plus_override: int | None = None,
    probe_cue_set_override: int | None = None,
    n_bins: int = 6,
    alpha: float = 10.0,
    ind_stream_seed: int | None = None,
    ind_n_trials: int | None = None,
    probe_mode_override: str | None = None,
) -> dict[str, Any]:
    """Probe an organism checkpoint `state_dict` on a clean bare frozen engine without mutating `organism_sd`."""
    eng = build_engine_from_org_sd(organism_sd, device="cpu")
    eng.plasticity_enabled = False
    eng.rule.set_frozen(True)
    return probe_a3d_frozen_clone(
        eng,
        n_trials=n_trials,
        stream_seed=stream_seed,
        n_fit_trials=n_fit_trials,
        fit_stream_seed=fit_stream_seed,
        probe_c_plus_override=probe_c_plus_override,
        probe_cue_set_override=probe_cue_set_override,
        n_bins=n_bins,
        alpha=alpha,
        phase_origin_tick=int(eng.tick),
        ind_stream_seed=ind_stream_seed,
        ind_n_trials=ind_n_trials,
        probe_mode_override=probe_mode_override,
    )


def life_a_control_arm(
    org_init_sd: dict[str, Any],
    mode: str,
    n_life_trials: int,
    structural_enabled: bool | None = None,
    log_dir: str | None = None,
    enable_logging: bool = False,
    window_ticks: int = 4000,
    task_overrides: dict[str, Any] | None = None,
    mech_lr: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one continuous non-reset life arm from a bitwise-identical organism init snapshot.

    Modes: `contingent`, `no_learning`, `shuffled_M_env`, `zero_modulator`.
    Returns `(life_summary, post_organism_state_dict)`. `M_env` and cue schedules are pure hashes
    so pairing hashes verify matched sensory/modulator streams across arms.
    """
    from ncalive_brain.microcircuit.a3d_organism import A3DOrganism

    valid_modes = ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")
    if mode not in valid_modes:
        raise ValueError(f"unknown life arm mode {mode!r}; expected {valid_modes}")

    org = A3DOrganism.from_state_dict(org_init_sd, enable_logging=enable_logging, log_dir=log_dir)
    t = org.engine.task
    t.probe_c_plus_override = None
    t.probe_cue_set_override = None
    t.manual_m_ticks = 0
    t.shuffled_reward = bool(mode == "shuffled_M_env")
    if task_overrides:
        allowed_to = {"cue_amplitude", "readout_tonic_conductance", "reward_amplitude", "m_env_unrewarded_amplitude"}
        unk = set(task_overrides) - allowed_to
        if unk:
            raise ValueError(f"life_a_control_arm unsupported task_overrides keys: {sorted(unk)}")
        for k, v in task_overrides.items():
            setattr(t, k, v)
            if hasattr(org.a3d_cfg.task, k):
                setattr(org.a3d_cfg.task, k, v)
            if hasattr(org.mc_cfg.task, k):
                setattr(org.mc_cfg.task, k, v)
        if "readout_tonic_conductance" in task_overrides:
            t._tonic_cached_val = None
    if mech_lr is not None:
        org.engine.cfg.plasticity.mech_lr = float(mech_lr)
        org.mc_cfg.plasticity.mech_lr = float(mech_lr)
        org.rule.cfg.plasticity.mech_lr = float(mech_lr)
        org.a3d_cfg.task.mech_lr = float(mech_lr)
    org.engine.modulator_gain = 0.0 if mode == "zero_modulator" else 1.0
    org.plasticity_enabled = mode != "no_learning"
    if structural_enabled is not None:
        org.structural_enabled = bool(structural_enabled)
    org.record_life_trial_rates = True
    org.life_trial_o_anticip_rates = []
    org.life_trial_y_target = []

    period = int(t.period_ticks)
    total_ticks = int(n_life_trials) * period
    t0 = int(org.engine.tick)
    sa_idx = org.engine.reg.e_idx("s_ampa")
    sn_idx = org.engine.reg.e_idx("s_nmda")
    sg_idx = org.engine.reg.e_idx("s_gaba")

    s0 = org.engine.state.edge_ch[0, :, sa_idx].detach().cpu().clone()
    s0_s_gaba = org.engine.state.edge_ch[0, :, sg_idx].detach().cpu().clone()
    sn0 = org.engine.state.edge_ch[0, :, sn_idx].detach().cpu().clone()
    e_src_init = org.engine.topo.edge_src.detach().cpu().clone()
    e_dst_init = org.engine.topo.edge_dst.detach().cpu().clone()

    e0_cum = float(org.e_spikes_cum)
    cue_labels_life = np.array([t.trial_info_at_tick(t0 + j * period + 1)["cue"] for j in range(int(n_life_trials))], dtype=np.int64)

    window_summaries: list[dict[str, Any]] = []
    n_done = 0
    prev_e_cum = float(org.e_spikes_cum)
    prev_n_done = 0
    while n_done < total_ticks:
        chunk = min(int(window_ticks), total_ticks - n_done)
        org.step_ticks(chunk)
        n_done += chunk
        st = org.engine.state
        win_sec = max(1e-9, (n_done - prev_n_done) * org.dt_ms / 1000.0)
        win_e_rate = (float(org.e_spikes_cum) - prev_e_cum) / max(1, org.n_exc_cells) / win_sec
        prev_e_cum = float(org.e_spikes_cum)
        prev_n_done = n_done
        window_summaries.append(
            {
                "tick_end": int(org.engine.tick),
                "mean_e_rate_hz_window": float(win_e_rate),
                "s_ampa_mean": float(st.edge_ch[0, :, sa_idx].mean().detach().item()),
                "s_ampa_min": float(st.edge_ch[0, :, sa_idx].min().detach().item()),
                "s_ampa_max": float(st.edge_ch[0, :, sa_idx].max().detach().item()),
            }
        )
        if org.diverged:
            break

    origin_t = int(t.phase_origin_tick)
    ticks_vec = t0 + np.arange(total_ticks, dtype=np.int64) - origin_t
    t_rel_vec = ticks_vec % period
    trial_idx_vec = ticks_vec // period
    uniq_trials = np.unique(trial_idx_vec)
    rew_map = {int(k): bool(t.trial_info_at_tick(origin_t + int(k) * period + 1)["rewarded"]) for k in uniq_trials.tolist()}
    rew_vec = np.array([rew_map[int(k)] for k in trial_idx_vec.tolist()], dtype=bool)
    in_rew_vec = (t_rel_vec >= int(t.out_start_ticks)) & (t_rel_vec < int(t.out_end_ticks))
    m_seq = np.where(in_rew_vec, np.where(rew_vec, np.float32(t.reward_amplitude), np.float32(t.m_env_unrewarded_amplitude)), np.float32(0.0)).astype(np.float32)
    m_sha = hashlib.sha256(m_seq.tobytes()).hexdigest()
    cue_sha = hashlib.sha256(cue_labels_life.tobytes()).hexdigest()

    s1 = org.engine.state.edge_ch[0, :, sa_idx].detach().cpu().clone()
    sn1 = org.engine.state.edge_ch[0, :, sn_idx].detach().cpu().clone()
    ds = (s1 - s0).numpy().astype(np.float64)
    s0_np = s0.numpy().astype(np.float64)
    s1_np = s1.numpy().astype(np.float64)
    sn0_np = sn0.numpy().astype(np.float64)
    sn1_np = sn1.numpy().astype(np.float64)
    is_exc_e = org.engine.topo.edge_src_is_exc > 0.5
    smin, smax = float(org.mc_cfg.plasticity.s_min), float(org.mc_cfg.plasticity.s_max_ampa)
    uncl = is_exc_e.numpy() & (s1_np > smin + 1e-5) & (s1_np < smax - 1e-5) & (s0_np > smin + 1e-5) & (s0_np < smax - 1e-5)
    nmda_r = float(org.mc_cfg.plant.nmda_ratio_init)
    nmda_dev = float(np.max(np.abs((sn1_np - sn0_np)[uncl] - nmda_r * (s1_np - s0_np)[uncl]))) if np.any(uncl) else 0.0

    life_sec = max(1e-9, (int(org.engine.tick) - t0) * org.dt_ms / 1000.0)
    e_rate_life = (float(org.e_spikes_cum) - e0_cum) / max(1, org.n_exc_cells) / life_sec
    topology_changed = not (
        int(org.engine.topo.E) == int(e_src_init.numel())
        and torch.equal(org.engine.topo.edge_src.detach().cpu(), e_src_init)
        and torch.equal(org.engine.topo.edge_dst.detach().cpu(), e_dst_init)
    )

    lrates = np.asarray(org.life_trial_o_anticip_rates, dtype=np.float64)
    lyt = np.asarray(org.life_trial_y_target, dtype=np.int64)
    n_lrec = len(lrates)
    qtr = max(1, n_lrec // 4) if n_lrec else 1

    def dd(rr: np.ndarray, yy: np.ndarray) -> float:
        if len(rr) == 0:
            return 0.0
        m1 = yy == 1
        m0 = yy == 0
        return float(rr[m1].mean() - rr[m0].mean()) if (m1.any() and m0.any()) else 0.0

    init_lc = org_init_sd["organism_extra"]["lifetime_counters"]
    summary = {
        "mode": mode,
        "structural_enabled": bool(org.structural_enabled),
        "plasticity_enabled": bool(org.plasticity_enabled),
        "modulator_gain": float(org.engine.modulator_gain),
        "tick_start": int(t0),
        "tick_end": int(org.engine.tick),
        "lifetime_step_delta": int(org.engine.tick) - int(t0),
        "expected_life_ticks": int(total_ticks),
        "n_episodic_resets": int(org.n_episodic_resets),
        "n_life_trials_requested": int(n_life_trials),
        "c_plus_life_acquisition": int(t.rewarded_cue_in_block(0)),
        "shuffled_reward": bool(t.shuffled_reward),
        "mech_lr": float(org.engine.cfg.plasticity.mech_lr),
        "cue_amplitude": float(t.cue_amplitude),
        "readout_tonic_conductance": float(t.readout_tonic_conductance),
        "period_ticks": int(period),
        "s_ampa_init_mean": float(s0_np.mean()),
        "s_ampa_init_sha256": hashlib.sha256(s0.numpy().tobytes()).hexdigest(),
        "s_ampa_end_mean": float(s1_np.mean()),
        "s_ampa_delta_mean": float(ds.mean()),
        "s_ampa_abs_delta_mean": float(np.abs(ds).mean()),
        "s_ampa_changed_bitwise": bool(not torch.equal(s0, s1)),
        "s_ampa_bitwise_unchanged": bool(torch.equal(s0, s1)),
        "s_ampa_n_changed": int(np.count_nonzero(ds)),
        "s_gaba_init_mean": float(s0_s_gaba.mean().item()),
        "s_gaba_nonzero_on_exc_sources": int(torch.count_nonzero(org.engine.state.edge_ch[0, is_exc_e, sg_idx]).item()),
        "s_ampa_nonzero_on_inh_sources": int(torch.count_nonzero(org.engine.state.edge_ch[0, ~is_exc_e, sa_idx]).item()),
        "max_abs_nmda_ratio_dev_unclamped": nmda_dev,
        "s_ampa_frac_at_min": float(np.mean(s1_np <= smin + 1e-6)),
        "s_ampa_frac_at_max": float(np.mean(s1_np >= smax - 1e-6)),
        "mean_e_rate_hz_life": e_rate_life,
        "life_anticip_diff_first_quarter_hz": dd(lrates[:qtr], lyt[:qtr]) if n_lrec else 0.0,
        "life_anticip_diff_last_quarter_hz": dd(lrates[-qtr:], lyt[-qtr:]) if n_lrec else 0.0,
        "life_anticip_diff_overall_hz": dd(lrates, lyt) if n_lrec else 0.0,
        "life_trial_o_anticip_rates": [float(x) for x in lrates.tolist()],
        "life_trial_y_target": [int(x) for x in lyt.tolist()],
        "window_summaries": window_summaries,
        "m_env_schedule_sha256": m_sha,
        "cue_schedule_sha256": cue_sha,
        "topology_changed_during_life": bool(topology_changed),
        "synapses_created_total_delta": int(org.synapses_created_total - int(init_lc.get("synapses_created_total", 0))),
        "synapses_pruned_total_delta": int(org.synapses_pruned_total - int(init_lc.get("synapses_pruned_total", 0))),
        "E_init": int(e_src_init.numel()),
        "E_end": int(org.engine.E),
        "nonfinite_ok": bool(not org.diverged and org.check_nonfinite()),
        "diverged": bool(org.diverged),
        "rule_state_dict_unchanged": bool(org.rule.state_dict() == {}),
        "rule_parameters_count": int(len(org.rule.parameters())),
        "dense_all_edge_passes_delta": int(org.engine.state.counters.get("dense_all_edge_passes", 0) - int(org_init_sd["engine_sd"]["state"]["counters"].get("dense_all_edge_passes", 0))),
        "edge_rows_materialized_delta": int(org.engine.state.counters.get("edge_rows_materialized", 0) - int(org_init_sd["engine_sd"]["state"]["counters"].get("edge_rows_materialized", 0))),
    }
    post_sd = org.state_dict()
    org.close_logs()
    return summary, post_sd


def build_d1_acq_curve(
    cont_life: dict[str, Any], nl_life: dict[str, Any], n_epochs: int = 6
) -> list[dict[str, Any]]:
    """D1 `level1_worker` 6-epoch acquisition curve from per-trial `o_anticip` rates on life."""
    r_pl = np.asarray(cont_life["life_trial_o_anticip_rates"], dtype=np.float64)
    r_nl = np.asarray(nl_life["life_trial_o_anticip_rates"], dtype=np.float64)
    y_t = np.asarray(cont_life["life_trial_y_target"], dtype=np.int64)
    n_acq = int(min(len(r_pl), len(r_nl)))
    if n_acq == 0:
        return []
    edges = np.linspace(0, n_acq, int(n_epochs) + 1).round().astype(int)
    out = []
    for e in range(int(n_epochs)):
        a, b = int(edges[e]), int(edges[e + 1])
        yy = y_t[a:b]
        rp = r_pl[a:b]
        rn = r_nl[a:b]
        m1 = yy == 1
        m0 = yy == 0
        d_pl = float(rp[m1].mean() - rp[m0].mean()) if (m1.any() and m0.any()) else 0.0
        d_nl = float(rn[m1].mean() - rn[m0].mean()) if (m1.any() and m0.any()) else 0.0
        out.append({"epoch": e, "trials": [a, b], "pl_anticip_diff_hz": d_pl, "nl_anticip_diff_hz": d_nl, "pl_minus_nl_diff_hz": d_pl - d_nl})
    return out


def paired_gain_stats(gains: list[float]) -> dict[str, Any]:
    arr = np.asarray(gains, dtype=np.float64)
    n = int(arr.size)
    return {
        "n": n,
        "mean": float(arr.mean()) if n else 0.0,
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "values": [float(x) for x in arr.tolist()],
        "perm_p_one_sided": float(paired_permutation_p_one_sided(arr)) if 0 < n <= 20 else 1.0,
        "all_positive": bool(np.all(arr > 0)) if n else False,
    }
