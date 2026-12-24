"""R4 model sensory drive protocol and simulation runner for real-data summary-stat calibration.

Model scaffold: V1-like laminar conductance spiking graph (`graph.substrate='v1_laminar'`),
plasticity OFF during calibration (fixed weights so summary fit measures circuit dynamics,
not within-session drift), L4 excitatory cells driven by external AMPA conductance with
fixed Gaussian orientation preferences (`sigma_ori_deg=25` deg, preferred orientations drawn
uniformly on [0,180) from fixed pref_seed) modulated at stimulus temporal frequency `tf`.

Sensory conductance enters ONLY through `task.prepare_tick` -> `sensory_d_ampa` (external drive,
never membrane current, never M_env). External GCaMP observation (`observation.simulate_gcamp_dff`)
converts simulated spikes on the `n_sub` L2/3E readout subset to dF/F outside the brain.
"""

from __future__ import annotations

import bisect
import copy
import math
import time
from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit.allen_2p import (
    baseline_normalize_dff,
    compute_locomotion_metrics_from_windows,
    compute_summary_from_windows,
)
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.observation import simulate_gcamp_dff

R4_PARAM_NAMES = [
    "background.ext_e_hz",
    "background.q_bg_e",
    "background.q_bg_i",
    "graph.init_s_ampa_mean",
    "sens_drive_gain",
]

R4_PARAM_BOUNDS = {
    "background.ext_e_hz": (2500.0, 10000.0),
    "background.q_bg_e": (0.012, 0.05),
    "background.q_bg_i": (0.008, 0.035),
    "graph.init_s_ampa_mean": (0.4, 2.0),
    "sens_drive_gain": (0.2, 4.0),
}

R4_START_THETA = {
    "background.ext_e_hz": 6200.0,
    "background.q_bg_e": 0.028,
    "background.q_bg_i": 0.018,
    "graph.init_s_ampa_mean": 1.0,
    "sens_drive_gain": 1.0,
}


def _np(a: Any) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def ori_kernel_deg(pref_ori: np.ndarray, ori_stim: float, sigma_ori_deg: float) -> np.ndarray:
    d = np.abs((float(ori_stim) - np.asarray(pref_ori, dtype=np.float64) + 90.0) % 180.0 - 90.0)
    return np.exp(-0.5 * (d / float(sigma_ori_deg)) ** 2)


class OrientationGratingTask:
    """Custom task injecting orientation-tuned external AMPA conductance on L4E somas.

    Deterministic function of engine.tick and fixed parameters (no RNG draws inside prepare_tick),
    so clone and checkpoint save/resume are exact.
    """

    name = "orientation_grating_r4"

    def __init__(
        self,
        N: int,
        l4e_mask: np.ndarray,
        pref_seed: int = 1234,
        t_spont_ms: float = 4000.0,
        trials: list[dict[str, Any]] | None = None,
        trial_period_ms: float = 1200.0,
        grating_on_ms: float = 1100.0,
        sigma_ori_deg: float = 25.0,
        ramp_ms: float = 30.0,
        sens_gain: float = 1.0,
        dt_ms: float = 1.0,
        phase_origin_tick: int = 0,
    ):
        self.N = int(N)
        self.l4e_mask = np.asarray(l4e_mask, dtype=np.float64).reshape(-1)
        if self.l4e_mask.shape[0] != self.N:
            raise ValueError("l4e_mask length must equal N")
        self.pref_seed = int(pref_seed)
        rng = np.random.default_rng(self.pref_seed)
        self.pref_ori_deg = rng.uniform(0.0, 180.0, size=self.N).tolist()
        self.t_spont_ms = float(t_spont_ms)
        self.trials = [dict(t) for t in (trials or [])]
        self.trial_period_ms = float(trial_period_ms)
        self.grating_on_ms = float(grating_on_ms)
        self.sigma_ori_deg = float(sigma_ori_deg)
        self.ramp_ms = float(ramp_ms)
        self.sens_gain = float(sens_gain)
        self.dt_ms = float(dt_ms)
        self.phase_origin_tick = int(phase_origin_tick)

        self._segs: list[dict[str, Any]] = [{"kind": "spont", "duration_ms": self.t_spont_ms}]
        for t in self.trials:
            self._segs.append(
                {
                    "kind": "trial",
                    "duration_ms": float(t.get("period_ms", self.trial_period_ms)),
                    "orientation_deg": float(t["orientation_deg"]),
                    "temporal_frequency_hz": float(t["temporal_frequency_hz"]),
                    "gain_mult": float(t.get("gain_mult", 1.0)),
                }
            )
        self._starts_ms: list[float] = []
        self._ends_ms: list[float] = []
        cur = 0.0
        for s in self._segs:
            self._starts_ms.append(cur)
            cur += float(s["duration_ms"])
            self._ends_ms.append(cur)
        self.total_ms = cur
        self._pref_arr = np.asarray(self.pref_ori_deg, dtype=np.float64)
        self._l4e_arr = np.asarray(self.l4e_mask, dtype=np.float64)

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        rel_ms = (int(engine.tick) - int(self.phase_origin_tick)) * self.dt_ms
        if rel_ms < 0.0 or rel_ms >= self.total_ms:
            return torch.zeros((engine.B, self.N), device=engine.device, dtype=engine.dtype)
        si = bisect.bisect_right(self._ends_ms, rel_ms)
        si = min(max(0, si), len(self._segs) - 1)
        seg = self._segs[si]
        if seg["kind"] != "trial":
            return torch.zeros((engine.B, self.N), device=engine.device, dtype=engine.dtype)
        t_in = rel_ms - self._starts_ms[si]
        if t_in < 0.0 or t_in >= self.grating_on_ms:
            return torch.zeros((engine.B, self.N), device=engine.device, dtype=engine.dtype)
        tune = ori_kernel_deg(self._pref_arr, float(seg["orientation_deg"]), self.sigma_ori_deg) * self._l4e_arr
        ramp = min(1.0, t_in / self.ramp_ms) if self.ramp_ms > 0 else 1.0
        tf = float(seg["temporal_frequency_hz"])
        tm = (0.5 + 0.5 * math.cos(2.0 * math.pi * tf * t_in / 1000.0)) * ramp
        row = self.sens_gain * float(seg.get("gain_mult", 1.0)) * tune * tm
        return torch.tensor(row, device=engine.device, dtype=engine.dtype).unsqueeze(0).expand(engine.B, -1)

    def clone(self) -> "OrientationGratingTask":
        return copy.deepcopy(self)

    def state_dict(self) -> dict[str, Any]:
        return {
            "N": self.N, "pref_seed": self.pref_seed, "t_spont_ms": self.t_spont_ms,
            "trials": copy.deepcopy(self.trials), "trial_period_ms": self.trial_period_ms,
            "grating_on_ms": self.grating_on_ms, "sigma_ori_deg": self.sigma_ori_deg,
            "ramp_ms": self.ramp_ms, "sens_gain": self.sens_gain, "dt_ms": self.dt_ms,
            "phase_origin_tick": self.phase_origin_tick,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.t_spont_ms = float(sd["t_spont_ms"])
        self.trials = copy.deepcopy(sd["trials"])
        self.trial_period_ms = float(sd["trial_period_ms"])
        self.grating_on_ms = float(sd["grating_on_ms"])
        self.sigma_ori_deg = float(sd["sigma_ori_deg"])
        self.ramp_ms = float(sd["ramp_ms"])
        self.sens_gain = float(sd["sens_gain"])
        self.dt_ms = float(sd["dt_ms"])
        self.phase_origin_tick = int(sd["phase_origin_tick"])
        self._segs = [{"kind": "spont", "duration_ms": self.t_spont_ms}]
        for t in self.trials:
            self._segs.append(
                {
                    "kind": "trial", "duration_ms": float(t.get("period_ms", self.trial_period_ms)),
                    "orientation_deg": float(t["orientation_deg"]),
                    "temporal_frequency_hz": float(t["temporal_frequency_hz"]),
                    "gain_mult": float(t.get("gain_mult", 1.0)),
                }
            )
        self._starts_ms, self._ends_ms = [], []
        cur = 0.0
        for s in self._segs:
            self._starts_ms.append(cur)
            cur += float(s["duration_ms"])
            self._ends_ms.append(cur)
        self.total_ms = cur


def build_model_config(
    theta: dict[str, float],
    model_seed: int = 42,
    n_cells: int = 600,
    mean_in_degree: float = 32.0,
) -> MicrocircuitConfig:
    ov = {
        "graph": {
            "substrate": "v1_laminar",
            "num_cells": int(n_cells),
            "mean_in_degree": float(mean_in_degree),
            "init_s_ampa_mean": float(theta["graph.init_s_ampa_mean"]),
        },
        "background": {
            "enabled": True,
            "ext_e_hz": float(theta["background.ext_e_hz"]),
            "q_bg_e": float(theta["background.q_bg_e"]),
            "q_bg_i": float(theta["background.q_bg_i"]),
            "ext_i_hz": 3600.0,
        },
        "plasticity": {
            "plasticity_enabled": False,
        },
    }
    return MicrocircuitConfig.for_arm("A", seed=int(model_seed), overrides=ov)


def theta_to_float_list(theta: dict[str, float]) -> list[float]:
    return [float(theta[k]) for k in R4_PARAM_NAMES]


def float_list_to_theta(vals: list[float]) -> dict[str, float]:
    return {k: float(v) for k, v in zip(R4_PARAM_NAMES, vals)}


def simulate_model_groups(theta: dict[str, float], job: dict[str, Any]) -> dict[str, Any]:
    """Run ONE model simulation for theta and compute dF/F summary per trial group.

    job keys (plain picklable types):
      model_seed, n_cells, mean_in_degree, n_sub, roi_sub_seed,
      t_spont_ms, trial_period_ms, grating_on_ms, response_offset_ms, resp_frames_model,
      frame_hz_cam, obs_cfg {peak_dff_per_spike, f0_photons, read_noise_dff, obs_seed},
      groups: list of {"name": str, "trials": [[ori, tf], ...], "gain_mult": float}
      num_threads (int, default 1)
    """
    t0 = time.perf_counter()
    nt = int(job.get("num_threads", 1))
    torch.set_num_threads(max(1, nt))
    model_seed = int(job.get("model_seed", 42))
    n_cells = int(job.get("n_cells", 600))
    deg = float(job.get("mean_in_degree", 32.0))
    n_sub = int(job.get("n_sub", 100))
    roi_sub_seed = int(job.get("roi_sub_seed", 2024))

    cfg = build_model_config(theta, model_seed=model_seed, n_cells=n_cells, mean_in_degree=deg)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32)
    eng.plasticity_enabled = False
    eng.rule.set_frozen(True)

    pheno = eng.topo.phenotype_cell
    is_exc = _np(pheno["is_exc"]) > 0.5
    c_l4 = _np(pheno["c_L4"]) > 0.5
    c_l23 = _np(pheno["c_L23"]) > 0.5
    l4e_mask = (c_l4 & is_exc).astype(np.float64)
    l23e_ids = np.nonzero(c_l23 & is_exc)[0].astype(np.int64)
    if len(l23e_ids) < n_sub:
        raise ValueError(f"L23E pool size {len(l23e_ids)} < required n_sub {n_sub}")
    sub_perm = np.random.default_rng(roi_sub_seed).choice(len(l23e_ids), size=n_sub, replace=False)
    sub_ids = np.sort(l23e_ids[sub_perm])

    flat_trials: list[dict[str, Any]] = []
    group_trial_ranges: dict[str, tuple[int, int]] = {}
    cursor = 0
    for g in job["groups"]:
        n_g = len(g["trials"])
        group_trial_ranges[str(g["name"])] = (cursor, cursor + n_g)
        for tpair in g["trials"]:
            p_ms = float(tpair[2]) if len(tpair) > 2 else float(job["trial_period_ms"])
            flat_trials.append(
                {
                    "orientation_deg": float(tpair[0]),
                    "temporal_frequency_hz": float(tpair[1]),
                    "period_ms": p_ms,
                    "gain_mult": float(g.get("gain_mult", 1.0)),
                }
            )
        cursor += n_g

    t_spont_ms = float(job["t_spont_ms"])
    dt_ms = float(cfg.plant.dt_ms)
    task = OrientationGratingTask(
        N=eng.N,
        l4e_mask=l4e_mask,
        pref_seed=int(job.get("pref_seed", 1234)),
        t_spont_ms=t_spont_ms,
        trials=flat_trials,
        trial_period_ms=float(job["trial_period_ms"]),
        grating_on_ms=float(job.get("grating_on_ms", 1100.0)),
        sigma_ori_deg=float(job.get("sigma_ori_deg", 25.0)),
        ramp_ms=float(job.get("ramp_ms", 30.0)),
        sens_gain=float(theta["sens_drive_gain"]),
        dt_ms=dt_ms,
        phase_origin_tick=0,
    )
    eng.set_task(task)

    T_ticks = int(round(task.total_ms / dt_ms))
    sub_ids_t = torch.tensor(sub_ids, dtype=torch.long, device=eng.device)
    exc_t = torch.tensor(is_exc, dtype=torch.bool, device=eng.device)
    inh_t = ~exc_t

    spk_sub_list: list[np.ndarray] = []
    e_spk_sum = 0.0
    i_spk_sum = 0.0
    with torch.no_grad():
        for _ in range(T_ticks):
            spk = eng.step_one()
            e_spk_sum += float(spk[0, exc_t].sum().item())
            i_spk_sum += float(spk[0, inh_t].sum().item())
            spk_sub_list.append(spk[0, sub_ids_t].detach().cpu().numpy().astype(np.float64))
    spk_sub = np.stack(spk_sub_list, axis=0)  # [T_ticks, n_sub]

    obs_cfg = job.get("obs_cfg", {})
    period_cam_ms = 1000.0 / float(job["frame_hz_cam"])
    dff_sim = simulate_gcamp_dff(
        spk_sub,
        dt_ms=dt_ms,
        frame_hz=float(job["frame_hz_cam"]),
        peak_dff_per_spike=float(obs_cfg.get("peak_dff_per_spike", 0.2)),
        f0_photons=obs_cfg.get("f0_photons", None),
        read_noise_dff=float(obs_cfg.get("read_noise_dff", 0.0)),
        seed=int(obs_cfg.get("obs_seed", 777)),
    )
    n_frames_cam = int(dff_sim.shape[0])
    finite_dff = bool(np.all(np.isfinite(dff_sim)))

    centers_ms = (np.arange(n_frames_cam, dtype=np.float64) + 0.5) * period_cam_ms
    spont_frames_model = max(20, int(round(t_spont_ms / period_cam_ms)))
    i_sp_end = min(spont_frames_model, max(1, int(np.searchsorted(centers_ms, t_spont_ms, side="left"))))
    if finite_dff and i_sp_end >= 10:
        sp_w_model = (0, int(i_sp_end))
        dff_bn = baseline_normalize_dff(dff_sim, [sp_w_model])

        trial_starts_ms = []
        tcur = t_spont_ms
        for ft in flat_trials:
            trial_starts_ms.append(tcur)
            tcur += float(ft["period_ms"])
        trial_windows: list[tuple[int, int]] = []
        resp_frames = int(job["resp_frames_model"])
        for ts_ms in trial_starts_ms:
            i0 = int(np.searchsorted(centers_ms, ts_ms + float(job.get("response_offset_ms", 150.0)), side="left"))
            i1 = min(n_frames_cam, i0 + resp_frames)
            trial_windows.append((i0, max(i0 + 1, i1)))

        by_group = {}
        for gname, (g0, g1) in group_trial_ranges.items():
            gwins = trial_windows[g0:g1]
            by_ori: dict[float, list[tuple[int, int]]] = {}
            for ft, w in zip(flat_trials[g0:g1], gwins):
                by_ori.setdefault(float(ft["orientation_deg"]), []).append(w)
            sm = compute_summary_from_windows(dff_bn, [sp_w_model], gwins, by_ori)
            by_group[gname] = {
                "summary_dict": sm,
                "summary_vec": sm["vector"],
            }

        # Condition-matched locomotion groups if job provides stat/locom pairing
        loc_pair = job.get("loco_pair")
        locomotion_out = None
        if loc_pair and loc_pair["stat_group"] in by_group and loc_pair["loc_group"] in by_group:
            sg, lg = loc_pair["stat_group"], loc_pair["loc_group"]
            s0, s1 = group_trial_ranges[sg]
            l0, l1 = group_trial_ranges[lg]
            lm = compute_locomotion_metrics_from_windows(dff_bn, trial_windows[s0:s1], trial_windows[l0:l1])
            lm["loc_group_gain_mult"] = float(job.get("loc_group_gain_mult_meta", 1.0))
            locomotion_out = lm

        locomotion_control_out = None
        loc_pair_ctrl = job.get("loco_pair_control")
        if loc_pair_ctrl and loc_pair_ctrl["stat_group"] in by_group and loc_pair_ctrl["loc_group"] in by_group:
            sg, lg = loc_pair_ctrl["stat_group"], loc_pair_ctrl["loc_group"]
            s0, s1 = group_trial_ranges[sg]
            l0, l1 = group_trial_ranges[lg]
            locomotion_control_out = compute_locomotion_metrics_from_windows(dff_bn, trial_windows[s0:s1], trial_windows[l0:l1])

        mean_l23e_sub_rate_hz = float(spk_sub.sum() / max(1, spk_sub.shape[1]) / (T_ticks * dt_ms / 1000.0))
        mean_e_rate_hz = e_spk_sum / max(1, int(is_exc.sum())) / (T_ticks * dt_ms / 1000.0)
        mean_i_rate_hz = i_spk_sum / max(1, int(inh_t.sum())) / (T_ticks * dt_ms / 1000.0)

        return {
            "finite": True,
            "by_group": by_group,
            "locomotion_model": locomotion_out,
            "locomotion_control_model": locomotion_control_out,
            "mean_E_rate_hz_full": mean_e_rate_hz,
            "mean_I_rate_hz_full": mean_i_rate_hz,
            "mean_L23E_sub_spike_rate_hz": mean_l23e_sub_rate_hz,
            "n_sub_cells": int(n_sub),
            "n_frames_cam": n_frames_cam,
            "spont_frames_model": int(i_sp_end),
            "T_sim_ms": float(T_ticks * dt_ms),
            "wall_sec": time.perf_counter() - t0,
            "num_threads": nt,
            "model_seed": model_seed,
            "sub_cell_ids": sub_ids.tolist(),
        }

    return {
        "finite": False,
        "by_group": {},
        "locomotion_model": None,
        "locomotion_control_model": None,
        "mean_E_rate_hz_full": float("0") if not math.isfinite(e_spk_sum) else e_spk_sum / max(1, int(is_exc.sum())) / (T_ticks * dt_ms / 1000.0),
        "mean_I_rate_hz_full": i_spk_sum / max(1, int(inh_t.sum())) / (T_ticks * dt_ms / 1000.0),
        "T_sim_ms": float(T_ticks * dt_ms),
        "wall_sec": time.perf_counter() - t0,
        "num_threads": nt,
        "model_seed": model_seed,
    }


def cal_loss_from_model_out(out: dict[str, Any], target_mean_vec: list[float], scales_vec: list[float]) -> float:
    if not out.get("finite") or "cal" not in out.get("by_group", {}):
        return 1e12
    v = out["by_group"]["cal"]["summary_vec"]
    arr = np.asarray(v, dtype=np.float64)
    tgt = np.asarray(target_mean_vec, dtype=np.float64)
    sc = np.asarray(scales_vec, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return 1e12
    val = float(np.mean(((arr - tgt) / sc) ** 2))
    return val if math.isfinite(val) else 1e12


def cal_worker(job: dict[str, Any]) -> dict[str, Any]:
    from ncalive_brain.microcircuit.pool_context import boost_self
    boost_self()
    theta = float_list_to_theta(job["theta_vals"]) if "theta_vals" in job else dict(job["theta"])
    out = simulate_model_groups(theta, job["sim_job"])
    loss = cal_loss_from_model_out(out, job["target_mean_vec"], job["scales_vec"])
    return {
        "loss": loss,
        "theta": theta,
        "mean_E_rate_hz_full": out.get("mean_E_rate_hz_full"),
        "mean_I_rate_hz_full": out.get("mean_I_rate_hz_full"),
        "finite": out.get("finite"),
        "wall_sec": out.get("wall_sec"),
        "summary_vec_cal": (out.get("by_group", {}).get("cal", {}) or {}).get("summary_vec"),
    }


def eval_worker(job: dict[str, Any]) -> dict[str, Any]:
    from ncalive_brain.microcircuit.pool_context import boost_self
    boost_self()
    out = simulate_model_groups(job["theta"], job["sim_job"])
    return {"theta": job["theta"], "label": job.get("label", ""), "out": out}
