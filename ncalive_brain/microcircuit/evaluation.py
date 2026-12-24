"""Frozen-clone probe recording, closed-form observer probes, and paired statistics.

All probes in this module run on branch clones created inside the module and execute with
plasticity disabled and f_theta frozen under torch.no_grad(), so a canonical organism's
weights, state, and RNG streams are never modified by measurement.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.tasks import RidgeProbe


class PreOutcomeRecorder:
    """Per-trial spike-count recorder for B=1 probes; never stores synaptic weights."""

    def __init__(self, engine: MicrocircuitEngine, task: Any, n_trials: int, n_bins: int = 6):
        if engine.B != 1:
            raise ValueError("PreOutcomeRecorder expects B=1 probe engine")
        self.engine = engine
        self.task = task
        self.n_trials = int(n_trials)
        self.n_bins = int(n_bins)
        self.period_ticks = int(task.period_ticks)
        self.out_start = int(task.out_start_ticks)
        self.edges = np.linspace(0, self.out_start, self.n_bins + 1).round().astype(np.int64)

        t_rel = np.arange(self.period_ticks, dtype=np.int64)
        self.bin_idx = np.full(self.period_ticks, -1, dtype=np.int64)
        inside = (t_rel >= self.edges[0]) & (t_rel < self.edges[-1])
        self.bin_idx[inside] = np.clip(np.searchsorted(self.edges, t_rel[inside], side="right") - 1, 0, self.n_bins - 1)
        self.anticip_mask = (t_rel >= int(task.anticip_start_ticks)) & (t_rel < self.out_start)
        self.postcue_mask = (t_rel >= int(task.cue_start_ticks)) & (t_rel < min(self.out_start, int(task.cue_end_ticks) + 30))

        self.trial_labels: list[dict[str, Any]] = []
        for j in range(self.n_trials):
            info = task.trial_info_at_tick(int(task.phase_origin_tick) + j * self.period_ticks)
            tidx = int(info["trial_index"])
            cue = int(info["cue"])
            c_plus = int(task.rewarded_cue_in_block(tidx // max(1, task.block_trials)))
            self.trial_labels.append(
                {
                    "trial_index": tidx,
                    "cue": cue,
                    "c_plus": c_plus,
                    "y_target": int(cue == c_plus),
                    "y_reward": int(bool(info["rewarded"])),
                }
            )

        self.bins = np.zeros((self.n_trials, self.n_bins, int(engine.N)), dtype=np.float32)
        self.cur_bin = np.zeros((self.n_bins, int(engine.N)), dtype=np.float32)
        self.cur_anticip = np.zeros(int(engine.N), dtype=np.float32)
        self.cur_postcue = np.zeros(int(engine.N), dtype=np.float32)
        self.o_anticip_counts = np.zeros(self.n_trials, dtype=np.float64)
        self.o_postcue_counts = np.zeros(self.n_trials, dtype=np.float64)

        is_exc = torch.tensor(engine.topo.phenotype_cell["is_exc"], device=engine.device) > 0.5
        self.exc_np = is_exc.cpu().numpy().astype(bool)
        self.n_exc = max(1, int(self.exc_np.sum()))
        self.n_inh = max(1, int((~self.exc_np).sum()))
        self.o_idx = np.asarray(task.readout_ids, dtype=np.int64)

        self.tick_in_trial = 0
        self.trial_pos = 0

    def record_spike(self, t_tick: int, spike: torch.Tensor) -> None:
        if self.trial_pos >= self.n_trials:
            return
        t_rel = (int(t_tick) - int(self.task.phase_origin_tick)) % self.period_ticks
        s = spike[0].detach().cpu().numpy()
        j = int(self.bin_idx[t_rel])
        if j >= 0:
            self.cur_bin[j] += s
        if self.anticip_mask[t_rel]:
            self.cur_anticip += s
        if self.postcue_mask[t_rel]:
            self.cur_postcue += s

        self.tick_in_trial += 1
        if self.tick_in_trial == self.period_ticks:
            self.bins[self.trial_pos] = self.cur_bin
            self.o_anticip_counts[self.trial_pos] = float(self.cur_anticip[self.o_idx].sum())
            self.o_postcue_counts[self.trial_pos] = float(self.cur_postcue[self.o_idx].sum())
            self.trial_pos += 1
            self.tick_in_trial = 0
            self.cur_bin.fill(0.0)
            self.cur_anticip.fill(0.0)
            self.cur_postcue.fill(0.0)

    def finalize(self) -> dict[str, Any]:
        dt_s = float(self.engine.cfg.plant.dt_ms) / 1000.0
        n_o = max(1, len(self.o_idx))
        anticip_dur_s = max(1e-6, (self.out_start - int(self.task.anticip_start_ticks)) * dt_s)
        postcue_dur_s = max(1e-6, (min(self.out_start, int(self.task.cue_end_ticks) + 30) - int(self.task.cue_start_ticks)) * dt_s)
        period_s = self.period_ticks * dt_s

        o_ant_hz = self.o_anticip_counts / (n_o * anticip_dur_s)
        o_post_hz = self.o_postcue_counts / (n_o * postcue_dur_s)
        y_t = np.array([d["y_target"] for d in self.trial_labels], dtype=np.int64)
        y_c = np.array([d["cue"] for d in self.trial_labels], dtype=np.int64)

        def diff(rate: np.ndarray) -> dict[str, float]:
            m1 = rate[y_t == 1]
            m0 = rate[y_t == 0]
            r1 = float(m1.mean()) if m1.size else 0.0
            r0 = float(m0.mean()) if m0.size else 0.0
            return {"c_plus_mean_hz": r1, "c_minus_mean_hz": r0, "diff_hz": r1 - r0}

        out = {
            "bins": self.bins,
            "bin_edges": self.edges.tolist(),
            "y_target": y_t,
            "y_cue": y_c,
            "y_reward": np.array([d["y_reward"] for d in self.trial_labels], dtype=np.int64),
            "o_anticip_rate_hz_per_trial": o_ant_hz,
            "o_postcue_rate_hz_per_trial": o_post_hz,
            "o_anticip": diff(o_ant_hz),
            "o_postcue": diff(o_post_hz),
            "anticip_window_ticks": [int(self.task.anticip_start_ticks), self.out_start],
            "period_s": period_s,
            "n_trials": int(self.trial_pos),
        }
        return out


def record_frozen_run(
    engine: MicrocircuitEngine,
    n_trials: int,
    stream_seed: int,
    phase_origin_tick: int | None = None,
    n_bins: int = 6,
) -> dict[str, Any]:
    """Run n_trials on an already-frozen engine (asserts plasticity disabled) and record features.

    Mutates only engine's activity/time state (caller passes a clone or an L0 reservoir
    explicitly dedicated to probing). Uses torch.no_grad().
    """
    if engine.plasticity_enabled:
        raise ValueError("record_frozen_run requires engine.plasticity_enabled == False")
    if engine.task is None:
        raise ValueError("record_frozen_run requires engine.task attached")
    engine.rule.set_frozen(True)
    engine.task.stream_seed = int(stream_seed)
    engine.task.phase_origin_tick = int(engine.tick if phase_origin_tick is None else phase_origin_tick)

    rec = PreOutcomeRecorder(engine, engine.task, n_trials=n_trials, n_bins=n_bins)
    total_ticks = int(n_trials) * int(engine.task.period_ticks)
    start_t = engine.tick
    exc_np = rec.exc_np
    e_rate_acc = 0.0
    i_rate_acc = 0.0
    with torch.no_grad():
        for _ in range(total_ticks):
            t_tick = engine.tick
            spk = engine.step_one()
            s_np = spk[0].cpu().numpy()
            e_rate_acc += float(s_np[exc_np].sum())
            i_rate_acc += float(s_np[~exc_np].sum())
            rec.record_spike(t_tick, spk)
    out = rec.finalize()
    dur_s = total_ticks * float(engine.cfg.plant.dt_ms) / 1000.0
    out["mean_e_rate_hz"] = e_rate_acc / max(1, int(exc_np.sum())) / max(1e-9, dur_s)
    out["mean_i_rate_hz"] = i_rate_acc / max(1, int((~exc_np).sum())) / max(1e-9, dur_s)
    out["stream_seed"] = int(stream_seed)
    out["phase_origin_tick"] = int(engine.task.phase_origin_tick)
    out["subset_seed"] = int(engine.task.subset_seed)
    out["readout_ids"] = np.asarray(engine.task.readout_ids, dtype=np.int64).tolist()
    out["sensory_ids"] = np.asarray(engine.task.sensory_ids, dtype=np.int64).tolist()
    out["start_tick"] = int(start_t)
    return out


def probe_frozen_clone(
    engine: MicrocircuitEngine,
    n_trials: int,
    stream_seed: int = 777,
    phase_origin_tick: int | None = None,
    n_bins: int = 6,
) -> dict[str, Any]:
    """Clone engine, freeze f_theta and plasticity, and record n_trials on the branch clone.

    Canonical engine tensors, tick, RNGs, and task state are never modified. If
    phase_origin_tick is None, aligns trial phase origin to the clone's current tick so
    trial 0 begins at offset 0 of the new stream (identical alignment across paired clones).
    """
    cl = engine.clone()
    cl.plasticity_enabled = False
    cl.rule.set_frozen(True)
    return record_frozen_run(
        cl, n_trials=n_trials, stream_seed=stream_seed, phase_origin_tick=phase_origin_tick, n_bins=n_bins
    )


def fit_eval_ridge(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, alpha: float = 10.0
) -> dict[str, Any]:
    probe = RidgeProbe(alpha=float(alpha)).fit(X_tr, y_tr)
    pred = probe.predict(X_te)
    acc = float(((pred >= 0.5).astype(np.int64) == np.asarray(y_te, dtype=np.int64)).mean())
    n_te = int(len(y_te))
    se = math.sqrt(max(acc * (1.0 - acc), 1e-9) / max(1, n_te))
    base_rate = float(np.asarray(y_tr, dtype=np.float64).mean())
    majority_acc = max(float(np.mean(y_te == 1)), float(np.mean(y_te == 0))) if len(y_te) else 0.0
    return {
        "alpha": float(alpha),
        "accuracy": acc,
        "se": se,
        "ci95_low": acc - 1.96 * se,
        "ci95_high": min(1.0, acc + 1.96 * se),
        "majority_baseline_acc": float(majority_acc),
        "train_positive_rate": base_rate,
        "n_train": int(len(y_tr)),
        "n_test": int(n_te),
    }


def o_window_features(probe_out: dict[str, Any], pool_ids: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Binned pre-outcome spike-count feature matrices for ridge observer probes.

    `o_preout_bins` uses all pre-outcome bins on O; `o_anticip_bins` selects bins whose
    centers fall inside [anticip_start, out_start); `pop_preout_bins` uses all pre-outcome
    bins on a fixed pool of non-O cells (pass `pool_ids` computed on the observer population).
    """
    bins = probe_out["bins"]
    edges = np.asarray(probe_out["bin_edges"], dtype=np.int64)
    out_start = int(probe_out["anticip_window_ticks"][1])
    anticip_start = int(probe_out["anticip_window_ticks"][0])
    centers = 0.5 * (edges[:-1] + edges[1:])
    a_cols = np.where((centers >= anticip_start) & (centers < out_start))[0]
    if len(a_cols) == 0:
        a_cols = np.array([bins.shape[1] - 1])
    o_ids = np.asarray(probe_out["readout_ids"], dtype=np.int64)

    views = {
        "o_preout_bins": bins[:, :, o_ids].reshape(bins.shape[0], -1),
        "o_anticip_bins": bins[:, a_cols, :][:, :, o_ids].reshape(bins.shape[0], -1),
    }
    if pool_ids is not None and len(pool_ids) > 0:
        views["pop_preout_bins"] = bins[:, :, pool_ids].reshape(bins.shape[0], -1)
    return views


def sign_test_p_one_sided(n_wins: int, n_non_ties: int) -> float:
    if n_non_ties <= 0:
        return 1.0
    return float(sum(math.comb(n_non_ties, k) for k in range(int(n_wins), int(n_non_ties) + 1)) / (2.0 ** int(n_non_ties)))


def paired_permutation_p_one_sided(values: list[float] | np.ndarray) -> float:
    """Exact paired sign-flip permutation test on per-seed differences (one-sided mean > 0).

    Under the null hypothesis of symmetric zero-centered pairing differences, flipping the
    sign of each seed's paired difference independently has probability 1/2^n. Enumerates all
    2^n sign vectors exactly for n <= 20. Includes observed mean in >= count (standard exact P).
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(v.size)
    if n == 0:
        return 1.0
    if n > 20:
        raise ValueError(f"exact sign-flip enumeration supports n <= 20, got {n}")
    obs_mean = float(v.mean())
    n_perm = 1 << n
    perm_idx = np.arange(n_perm, dtype=np.int64)[:, None]
    bit_shifts = np.arange(n, dtype=np.int64)[None, :]
    signs = 1.0 - 2.0 * (((perm_idx >> bit_shifts) & 1).astype(np.float64))  # +1 or -1
    perm_means = (signs * v[None, :]).mean(axis=1)
    count = int(np.sum(perm_means >= obs_mean - 1e-12))
    return float(count) / float(n_perm)


def summary_stats(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(arr.mean()) if n else 0.0
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std, "sem": std / math.sqrt(n) if n > 1 else 0.0, "values": [float(v) for v in arr]}


def bitwise_state_equal(a: MicrocircuitEngine, b: MicrocircuitEngine) -> dict[str, bool]:
    st_a, st_b = a.state, b.state
    return {
        "tick": a.tick == b.tick,
        "cell_ch": bool(torch.equal(st_a.cell_ch, st_b.cell_ch)),
        "edge_ch": bool(torch.equal(st_a.edge_ch, st_b.edge_ch)),
        "edge_last_t": bool(torch.equal(st_a.edge_last_t, st_b.edge_last_t)),
        "spike_ring": bool(torch.equal(st_a.spike_ring, st_b.spike_ring)),
        "m_env": bool(torch.equal(st_a.m_env, st_b.m_env)),
        "m_env_prev": bool(torch.equal(st_a.m_env_prev, st_b.m_env_prev)),
    }


def canonical_snapshot(engine: MicrocircuitEngine) -> dict[str, Any]:
    st = engine.state
    return {
        "cell_ch": st.cell_ch.clone(),
        "edge_ch": st.edge_ch.clone(),
        "edge_last_t": st.edge_last_t.clone(),
        "spike_ring": st.spike_ring.clone(),
        "m_env": st.m_env.clone(),
        "m_env_prev": st.m_env_prev.clone(),
        "tick": st.tick,
        "rng_bg": engine.rng_bg.torch.get_state().clone(),
        "rng_release": engine.rng_release.torch.get_state().clone(),
        "events_seq": int(engine.events.seq_counter),
        "task_sd": engine.task.state_dict() if engine.task is not None and hasattr(engine.task, "state_dict") else None,
    }


def canonical_unchanged(engine: MicrocircuitEngine, snap: dict[str, Any]) -> dict[str, bool]:
    st = engine.state
    checks = {
        "cell_ch": bool(torch.equal(st.cell_ch, snap["cell_ch"])),
        "edge_ch": bool(torch.equal(st.edge_ch, snap["edge_ch"])),
        "edge_last_t": bool(torch.equal(st.edge_last_t, snap["edge_last_t"])),
        "spike_ring": bool(torch.equal(st.spike_ring, snap["spike_ring"])),
        "m_env": bool(torch.equal(st.m_env, snap["m_env"])),
        "m_env_prev": bool(torch.equal(st.m_env_prev, snap["m_env_prev"])),
        "tick": st.tick == snap["tick"],
        "rng_bg": bool(torch.equal(engine.rng_bg.torch.get_state(), snap["rng_bg"])),
        "rng_release": bool(torch.equal(engine.rng_release.torch.get_state(), snap["rng_release"])),
        "events_seq": int(engine.events.seq_counter) == snap["events_seq"],
    }
    if snap["task_sd"] is not None and engine.task is not None:
        t_sd_now = engine.task.state_dict()
        checks["task_state"] = t_sd_now == snap["task_sd"]
    return checks
