"""Outcome-contingent feedback track (OF) on frozen P0: OF-A4 block-target wrapper task and config builder.

OF-A4 (pre-declared after pilot ofp_v3, before pilot ofp_v4; full rationale and numbers in
docs/OUTCOME_FEEDBACK_TRACK.md §8):
- Active-cue target rate R_target per 4-trial target block (`target_block_trials = 4`):
  - Batched episodes (`task.stream_seeds is not None`: meta-training and validation): hash salt `43` on
    `(stream_seed_b, block_idx)` chooses `r_hi` (`120 Hz`) vs `r_lo` (`40 Hz`) pseudo-randomly per block,
    independent of cue salt `17` and of all E-strict local event inputs until M_env is delivered.
  - Single-stream life (`task.stream_seeds is None`): pre-declared deterministic schedule returning `r_lo`
    on target blocks `b_idx` in `{0, 2, 4}` and `r_hi` on all other blocks (`1,3,5,6,7,8,9` of 10 blocks in
    40-trial life), identical across seeds and all 4 life arms, ending on 4 consecutive `r_hi` blocks.
    On frozen-clone probes `plasticity_enabled=False` so M_env never affects probe activity.
- Observed performance in active M_env: exponentially smoothed `Q` `ro` rate `Q_ema` (`alpha = of_q_ema_alpha
  = 0.5`, initialized to `q_ema_init_hz = 40.0` Hz at fresh task start; updated once per trial at
  `t_rel == out_start_ticks` as `Q_ema <- (1-alpha)*Q_ema + alpha*Q_ro_rate_hz` using that trial's exact `Q`
  `ro` spike count). Active contingent `M_env = (R_target - Q_ema) / m_norm_hz` (`m_norm_hz = 40 Hz`) held
  over `[40,55)` ms. Blank contingent `M_env = (c_lo_blank - Ca_ro_mean)/m_scale_blank` (residual `Q` calcium
  error vs baseline `0.1`, varies in value and sign across blank occurrences).
- Shuffled control (`shuffled_reward=True`): zero-mean `sgn*mag` (`sgn=±1` salt `71`, `mag` from
  `OF_SHUF_MAG_PROBS` salt `53`, mean `|M_shuf| = 0.55`), independent of `cue` and current error.
- `loss_target_rate_hz_and_bins` returns unchanged per-tick `target_rate_hz` (`th`): `R_target` on
  `y_target == 1` `ro` ticks and `tgt_low_hz` (`0 Hz`) on `y_target == 0` `ro` ticks, `0` outside `ro`.
  `bin_ids` groups `in_ro` ticks by **target block** (`trial_idx // target_block_trials`) remapped to
  contiguous `0..n_seg-1` (`-1` outside `in_ro`), so unchanged `functional_objective_loss` computes
  squared error of segment mean `Q` rate vs segment mean target per `(seg, b)` cell (block-level rate
  objective, not single-trial spike-count micro-control).
- `M_env` never enters membrane conductance; sensory drive is `LadderTask.prepare_tick` unchanged.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit import eng
from ncalive_brain.microcircuit.config import MicrocircuitConfig, TaskConfig
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.eng_func import build_func_cfg_dict
from ncalive_brain.microcircuit.ladder import LadderTask, build_ladder_topology
from ncalive_brain.microcircuit.tasks import _hash_uniform_int

OF_RUNG = "P0"
OF_R_TARGET_LO_HZ = 40.0
OF_R_TARGET_HI_HZ = 120.0
OF_TARGET_BLOCK_TRIALS = 4
OF_M_NORM_HZ = 40.0
OF_C_LO_BLANK = 0.1
OF_M_SCALE_BLANK = 1.0
OF_Q_EMA_ALPHA = 0.5
OF_Q_EMA_INIT_HZ = 40.0
OF_LIFE_LO_BLOCKS = (0, 2, 4)
OF_SHUF_MAG_PROBS: tuple[tuple[float, float], ...] = (
    (0.10, 0.25),
    (0.30, 0.25),
    (0.60, 0.25),
    (1.20, 0.25),
)
OF_TGT_HIGH_HZ = 80.0  # nominal mean active target reference 0.5*(40+120)
OF_TGT_LOW_HZ = 0.0
OF_MECH_LR = 0.004

OF_PILOT_META_SEEDS = [3200, 3201, 3202, 3203]
OF_DEV_ACCEPT_META_SEEDS = [3300, 3301, 3302, 3303, 3304, 3305, 3306, 3307]
OF_FRESH_SCI_SEEDS = [3700, 3701, 3702, 3703, 3704, 3705, 3706, 3707]
OF_RETIRED_SCI_CANDIDATE_SEEDS = [3600, 3601, 3602, 3603, 3604, 3605, 3606, 3607]
OF_OLD_RESERVED_UNTOUCHED_SEEDS = [7000, 7001, 7002, 7003, 7004, 7005, 7006, 7007]

OF_TRACK_SPEC_REL = "docs/OUTCOME_FEEDBACK_TRACK.md"
OF_FREEZE_JSON_REL = "docs/data/mc_of_track_freeze.json"
OF_ENG_LEDGER_REL = "docs/data/mc_of_eng_ledger.json"

OF_PILOT_RUN_CAP = 20


def _norm_mag_probs(raw: Any) -> tuple[tuple[float, float], ...]:
    out = tuple((float(v), float(p)) for v, p in raw)
    if len(out) == 0 or any(v <= 0 or p <= 0 for v, p in out):
        raise ValueError("shuf_mag_probs requires positive magnitudes and positive probabilities")
    if abs(sum(p for _v, p in out) - 1.0) > 1e-6:
        raise ValueError("shuf_mag_probs probabilities must sum to 1")
    return out


class OutcomeFeedbackTask(LadderTask):
    """P0 LadderTask subclass: block target rate, smoothed rate-error M_env, block-segment loss bins."""

    def __init__(
        self,
        cfg_task: Any,
        dt_ms: float,
        rung: str = "P0",
        positions: torch.Tensor | None = None,
        is_exc: torch.Tensor | None = None,
        r_lo: float | None = None,
        r_hi: float | None = None,
        target_block_trials: int | None = None,
        m_norm_hz: float | None = None,
        c_lo_blank: float | None = None,
        m_scale_blank: float | None = None,
        shuf_mag_probs: Any | None = None,
        q_ema_alpha: float | None = None,
        q_ema_init_hz: float | None = None,
        m_env_override: float | None = None,
        **kw: Any,
    ):
        if str(rung) != OF_RUNG:
            raise ValueError(f"OutcomeFeedbackTask is defined on frozen P0 only, got rung={rung!r}")
        params = dict(getattr(cfg_task, "params", None) or {})
        super().__init__(cfg_task, dt_ms, OF_RUNG, positions, is_exc, **kw)
        self.cfg = TaskConfig(**asdict(self.cfg))
        self.name = "of_P0_block_target_outcome_feedback_v4"

        self.r_lo = float(params.get("of_r_target_lo_hz", OF_R_TARGET_LO_HZ) if r_lo is None else r_lo)
        self.r_hi = float(params.get("of_r_target_hi_hz", OF_R_TARGET_HI_HZ) if r_hi is None else r_hi)
        self.target_block_trials = int(
            params.get("of_target_block_trials", OF_TARGET_BLOCK_TRIALS) if target_block_trials is None else target_block_trials
        )
        self.m_norm_hz = float(params.get("of_m_norm_hz", OF_M_NORM_HZ) if m_norm_hz is None else m_norm_hz)
        self.c_lo_blank = float(params.get("of_c_lo_blank", OF_C_LO_BLANK) if c_lo_blank is None else c_lo_blank)
        self.m_scale_blank = float(params.get("of_m_scale_blank", OF_M_SCALE_BLANK) if m_scale_blank is None else m_scale_blank)
        raw_mp = shuf_mag_probs if shuf_mag_probs is not None else params.get("of_shuf_mag_probs", OF_SHUF_MAG_PROBS)
        self.shuf_mag_probs = _norm_mag_probs(raw_mp)
        self.q_ema_alpha = float(params.get("of_q_ema_alpha", OF_Q_EMA_ALPHA) if q_ema_alpha is None else q_ema_alpha)
        self.q_ema_init_hz = float(params.get("of_q_ema_init_hz", OF_Q_EMA_INIT_HZ) if q_ema_init_hz is None else q_ema_init_hz)

        if not (self.r_hi > self.r_lo >= 0.0):
            raise ValueError(f"require r_hi > r_lo >= 0, got {self.r_lo}, {self.r_hi}")
        if self.target_block_trials < 1:
            raise ValueError("target_block_trials must be >= 1")
        if not (self.m_norm_hz > 0.0 and self.m_scale_blank > 0.0):
            raise ValueError("m_norm_hz and m_scale_blank must be > 0")
        if not (0.0 < self.q_ema_alpha <= 1.0):
            raise ValueError(f"q_ema_alpha must be in (0,1], got {self.q_ema_alpha}")
        if int(self.cfg.params.get("fixed_c_plus", 0)) != 0:
            raise ValueError("OutcomeFeedbackTask requires fixed_c_plus == 0 on P0")
        if self.ro_end_ticks > self.out_start_ticks:
            raise ValueError("readout window must end at or before M_env outcome window start")

        self.m_env_override = None if m_env_override is None else float(m_env_override)
        self._ca_acc: torch.Tensor | None = None
        self._q_spk_acc: torch.Tensor | None = None
        self._q_rate_ema: torch.Tensor | None = None
        self._m_cur: torch.Tensor | None = None
        self._ca_trial_idx: int = -1

        self.cfg.params = dict(self.cfg.params or {})
        self.cfg.params.update(self._feedback_params_dict())

    def _feedback_params_dict(self) -> dict[str, Any]:
        return {
            "of_r_target_lo_hz": float(self.r_lo),
            "of_r_target_hi_hz": float(self.r_hi),
            "of_target_block_trials": int(self.target_block_trials),
            "of_m_norm_hz": float(self.m_norm_hz),
            "of_c_lo_blank": float(self.c_lo_blank),
            "of_m_scale_blank": float(self.m_scale_blank),
            "of_shuf_mag_probs": [[float(v), float(p)] for v, p in self.shuf_mag_probs],
            "of_q_ema_alpha": float(self.q_ema_alpha),
            "of_q_ema_init_hz": float(self.q_ema_init_hz),
        }

    def reset_observation_state(self, B: int) -> None:
        self._ca_acc = torch.zeros(int(B), dtype=torch.float32)
        self._q_spk_acc = torch.zeros(int(B), dtype=torch.float32)
        self._q_rate_ema = torch.full((int(B),), float(self.q_ema_init_hz), dtype=torch.float32)
        self._m_cur = torch.zeros(int(B), dtype=torch.float32)
        self._ca_trial_idx = -1

    def _ensure_buffers(self, B: int) -> None:
        if self._ca_acc is None or int(self._ca_acc.shape[0]) != int(B):
            self._ca_acc = torch.zeros(int(B), dtype=torch.float32)
        if self._q_spk_acc is None or int(self._q_spk_acc.shape[0]) != int(B):
            self._q_spk_acc = torch.zeros(int(B), dtype=torch.float32)
        if self._q_rate_ema is None or int(self._q_rate_ema.shape[0]) != int(B):
            self._q_rate_ema = torch.full((int(B),), float(self.q_ema_init_hz), dtype=torch.float32)
        if self._m_cur is None or int(self._m_cur.shape[0]) != int(B):
            self._m_cur = torch.zeros(int(B), dtype=torch.float32)

    def block_target_rate_hz(self, trial_idx: int, stream_seed: int) -> float:
        b_idx = int(trial_idx) // int(self.target_block_trials)
        if self.stream_seeds is not None:
            u = _hash_uniform_int(int(stream_seed), b_idx, 43, 2)
            return float(self.r_hi if u == 1 else self.r_lo)
        return float(self.r_lo if b_idx in OF_LIFE_LO_BLOCKS else self.r_hi)

    def _shuffled_feedback_value(self, ss: int, trial_idx: int) -> float:
        sgn = 1.0 if _hash_uniform_int(int(ss), int(trial_idx), 71, 2) == 1 else -1.0
        u = _hash_uniform_int(int(ss), int(trial_idx), 53, 100000) / 100000.0
        acc = 0.0
        mag = self.shuf_mag_probs[-1][0]
        for val, pr in self.shuf_mag_probs:
            acc += float(pr)
            if u < acc:
                mag = float(val)
                break
        return float(sgn * mag)

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        sens = LadderTask.prepare_tick(self, engine)
        B = int(engine.B)
        dev = engine.device
        dtype = engine.dtype
        self._ensure_buffers(B)

        t_local = int(engine.tick) - int(self.phase_origin_tick)
        trial_idx = t_local // self.period_ticks
        t_rel = t_local % self.period_ticks

        if self._ca_trial_idx != trial_idx:
            self._ca_acc.zero_()
            self._q_spk_acc.zero_()
            self._ca_trial_idx = int(trial_idx)

        prev_rel = t_rel - 1
        if t_rel >= 1 and self.ro_start_ticks <= prev_rel < self.ro_end_ticks and (t_local - 1) // self.period_ticks == trial_idx:
            ca_idx = int(engine.reg.c_idx("ca"))
            self._ca_acc = self._ca_acc + engine.state.cell_ch[:, int(self.q_index), ca_idx].detach().to(device="cpu", dtype=torch.float32)
            self._q_spk_acc = self._q_spk_acc + engine.state.spike_now[:, int(self.q_index)].detach().to(device="cpu", dtype=torch.float32)

        m_np = np.zeros(B, dtype=np.float32)
        if self.out_start_ticks <= t_rel < self.out_end_ticks:
            if t_rel == self.out_start_ticks or self._m_cur is None:
                ro_dur_s = float(self.ro_end_ticks - self.ro_start_ticks) * float(self.dt_ms) / 1000.0
                q_rate_t = self._q_spk_acc / float(ro_dur_s)
                self._q_rate_ema = (1.0 - self.q_ema_alpha) * self._q_rate_ema + self.q_ema_alpha * q_rate_t
                q_ema_np = self._q_rate_ema.cpu().numpy()
                ca_mean = (self._ca_acc / float(self.ro_end_ticks - self.ro_start_ticks)).cpu().numpy()
                ss_arr = self.stream_seeds if self.stream_seeds is not None else [self.stream_seed] * B
                cp_seeds = self.contingency_seeds if self.contingency_seeds is not None else None
                for b in range(B):
                    ss = int(ss_arr[b])
                    if self.m_env_override is not None:
                        m_np[b] = float(self.m_env_override)
                    elif self.shuffled_reward:
                        m_np[b] = self._shuffled_feedback_value(ss, trial_idx)
                    else:
                        cs_b = int(cp_seeds[b]) if cp_seeds is not None else int(self.contingency_seed)
                        c_plus_b = self.rewarded_cue_in_block(trial_idx // max(1, self.block_trials), contingency_seed=cs_b)
                        c_b = self.cue_at_trial(trial_idx, stream_seed=ss)
                        if int(c_b) == int(c_plus_b):
                            rt = self.block_target_rate_hz(trial_idx, ss)
                            m_np[b] = (rt - float(q_ema_np[b])) / self.m_norm_hz
                        else:
                            m_np[b] = (self.c_lo_blank - float(ca_mean[b])) / self.m_scale_blank
                self._m_cur = torch.from_numpy(m_np.copy())
            else:
                m_np = self._m_cur.detach().cpu().numpy().astype(np.float32).copy()

        engine.state.m_env = torch.from_numpy(m_np).to(device=dev, dtype=dtype)
        return sens

    def loss_target_rate_hz_and_bins(
        self,
        start_tick: int,
        T: int,
        B: int,
        tgt_high_hz: float,
        tgt_low_hz: float,
        first_scored_trial: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-tick `target_rate_hz` (unchanged values) and target-block `bin_ids` (contiguous `0..n_seg-1`).

        `bin_ids` groups `in_ro` ticks by `trial_idx // target_block_trials` so segment mean `Q` rate is
        compared to segment mean target per `(seg, b)` by unchanged `functional_objective_loss`.
        `tgt_high_hz` argument is nominal mean target reference only (active target is block schedule).
        """
        offsets = np.arange(int(T), dtype=np.int64)
        ticks = int(start_tick) + offsets - int(self.phase_origin_tick)
        rel = np.mod(ticks, self.period_ticks)
        trial_idx = np.floor_divide(ticks, self.period_ticks)
        in_ro = (rel >= self.ro_start_ticks) & (rel < self.ro_end_ticks) & (trial_idx >= int(first_scored_trial))
        blk_idx = np.floor_divide(trial_idx, self.target_block_trials)
        uniq_blks = np.unique(blk_idx[in_ro]) if np.any(in_ro) else np.array([], dtype=np.int64)
        seg_num = np.full(int(T), -1, dtype=np.int64)
        for si, bb in enumerate(uniq_blks):
            seg_num[in_ro & (blk_idx == int(bb))] = int(si)

        tgt_cols = []
        for b in range(int(B)):
            ss, cs = self._ss_cs_for_b(b)
            vals = np.zeros(int(T), dtype=np.float64)
            uniq_trials = np.unique(trial_idx[in_ro]) if np.any(in_ro) else np.array([], dtype=np.int64)
            for k in uniq_trials:
                k_i = int(k)
                c = self.cue_at_trial(k_i, stream_seed=ss)
                cp = self.rewarded_cue_in_block(k_i // max(1, self.block_trials), contingency_seed=cs)
                tval = self.block_target_rate_hz(k_i, ss) if int(c) == int(cp) else float(tgt_low_hz)
                vals[in_ro & (trial_idx == k_i)] = tval
            tgt_cols.append(vals.astype(np.float32))
        target_hz = torch.from_numpy(np.stack(tgt_cols, axis=1).copy())
        return target_hz, torch.from_numpy(seg_num)

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d["name"] = self.name
        d["of_feedback_params"] = self._feedback_params_dict()
        d["of_ca_acc"] = self._ca_acc.detach().cpu().clone() if self._ca_acc is not None else None
        d["of_q_spk_acc"] = self._q_spk_acc.detach().cpu().clone() if self._q_spk_acc is not None else None
        d["of_q_rate_ema"] = self._q_rate_ema.detach().cpu().clone() if self._q_rate_ema is not None else None
        d["of_m_cur"] = self._m_cur.detach().cpu().clone() if self._m_cur is not None else None
        d["of_ca_trial_idx"] = int(self._ca_trial_idx)
        d["of_m_env_override"] = self.m_env_override
        return d

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        super().load_state_dict(sd)
        self.name = str(sd.get("name", "of_P0_block_target_outcome_feedback_v4"))
        fp = sd.get("of_feedback_params") or {}
        pms = self.cfg.params or {}
        self.r_lo = float(fp.get("of_r_target_lo_hz", pms.get("of_r_target_lo_hz", OF_R_TARGET_LO_HZ)))
        self.r_hi = float(fp.get("of_r_target_hi_hz", pms.get("of_r_target_hi_hz", OF_R_TARGET_HI_HZ)))
        self.target_block_trials = int(fp.get("of_target_block_trials", pms.get("of_target_block_trials", OF_TARGET_BLOCK_TRIALS)))
        self.m_norm_hz = float(fp.get("of_m_norm_hz", pms.get("of_m_norm_hz", OF_M_NORM_HZ)))
        self.c_lo_blank = float(fp.get("of_c_lo_blank", pms.get("of_c_lo_blank", OF_C_LO_BLANK)))
        self.m_scale_blank = float(fp.get("of_m_scale_blank", pms.get("of_m_scale_blank", OF_M_SCALE_BLANK)))
        raw_mp = fp.get("of_shuf_mag_probs", pms.get("of_shuf_mag_probs", OF_SHUF_MAG_PROBS))
        self.shuf_mag_probs = _norm_mag_probs(raw_mp)
        self.q_ema_alpha = float(fp.get("of_q_ema_alpha", pms.get("of_q_ema_alpha", OF_Q_EMA_ALPHA)))
        self.q_ema_init_hz = float(fp.get("of_q_ema_init_hz", pms.get("of_q_ema_init_hz", OF_Q_EMA_INIT_HZ)))
        self.cfg.params = dict(pms)
        self.cfg.params.update(self._feedback_params_dict())
        self.m_env_override = sd.get("of_m_env_override")
        self.m_env_override = None if self.m_env_override is None else float(self.m_env_override)
        ca_acc = sd.get("of_ca_acc")
        q_spk_acc = sd.get("of_q_spk_acc")
        q_rate_ema = sd.get("of_q_rate_ema")
        m_cur = sd.get("of_m_cur")
        self._ca_acc = ca_acc.detach().to(device="cpu", dtype=torch.float32).clone() if isinstance(ca_acc, torch.Tensor) else None
        self._q_spk_acc = q_spk_acc.detach().to(device="cpu", dtype=torch.float32).clone() if isinstance(q_spk_acc, torch.Tensor) else None
        self._q_rate_ema = q_rate_ema.detach().to(device="cpu", dtype=torch.float32).clone() if isinstance(q_rate_ema, torch.Tensor) else None
        self._m_cur = m_cur.detach().to(device="cpu", dtype=torch.float32).clone() if isinstance(m_cur, torch.Tensor) else None
        self._ca_trial_idx = int(sd.get("of_ca_trial_idx", -1))

    def clone(self) -> "OutcomeFeedbackTask":
        t = type(self).__new__(type(self))
        t.__dict__.update(self.__dict__.copy())
        t.cfg = TaskConfig(**asdict(self.cfg))
        t.stream_seeds = list(self.stream_seeds) if self.stream_seeds is not None else None
        t.contingency_seeds = list(self.contingency_seeds) if self.contingency_seeds is not None else None
        t.cue_drive_pre_ids = [x.clone() for x in self.cue_drive_pre_ids]
        t._sens_template_np = self._sens_template_np.copy()
        t._ca_acc = self._ca_acc.clone() if self._ca_acc is not None else None
        t._q_spk_acc = self._q_spk_acc.clone() if self._q_spk_acc is not None else None
        t._q_rate_ema = self._q_rate_ema.clone() if self._q_rate_ema is not None else None
        t._m_cur = self._m_cur.clone() if self._m_cur is not None else None
        return t


def build_of_cfg_dict(
    seed: int,
    arm: str = "E-strict",
    mech_lr: float = OF_MECH_LR,
    r_lo: float = OF_R_TARGET_LO_HZ,
    r_hi: float = OF_R_TARGET_HI_HZ,
    target_block_trials: int = OF_TARGET_BLOCK_TRIALS,
    m_norm_hz: float = OF_M_NORM_HZ,
    c_lo_blank: float = OF_C_LO_BLANK,
    m_scale_blank: float = OF_M_SCALE_BLANK,
    shuf_mag_probs: Any = OF_SHUF_MAG_PROBS,
    q_ema_alpha: float = OF_Q_EMA_ALPHA,
    q_ema_init_hz: float = OF_Q_EMA_INIT_HZ,
    mod_env_scale: float = 1.0,
    tau_min_ms: float = 25.0,
    tau_max_ms: float = 250.0,
    latent_tau_prior: str = "log_spaced",
    edge_init_out_std: float = 0.02,
) -> dict[str, Any]:
    """Build MicrocircuitConfig dict on frozen P0 plant/task timing with OF feedback params in task.params."""
    a = str(arm)
    if a == "E-strict":
        cd = build_func_cfg_dict(
            int(seed), mod_env_scale=float(mod_env_scale),
            tau_min_ms=float(tau_min_ms), tau_max_ms=float(tau_max_ms),
            latent_tau_prior=str(latent_tau_prior),
        )
        cd["params"]["edge_init_out_std"] = float(edge_init_out_std)
    elif a == "A":
        cd = eng.build_eng_imm_cfg_dict("A", int(seed), mech_lr=float(mech_lr))
        cd["seed"] = int(seed)
    else:
        raise ValueError(f"OF cfg supports arm 'E-strict' or 'A', got {arm!r}")

    t = cd["task"]
    t["params"] = dict(t.get("params") or {})
    t["params"].update({
        "fixed_c_plus": 0,
        "ro_start_ms": 15.0,
        "ro_end_ms": 40.0,
        "of_r_target_lo_hz": float(r_lo),
        "of_r_target_hi_hz": float(r_hi),
        "of_target_block_trials": int(target_block_trials),
        "of_m_norm_hz": float(m_norm_hz),
        "of_c_lo_blank": float(c_lo_blank),
        "of_m_scale_blank": float(m_scale_blank),
        "of_shuf_mag_probs": [[float(v), float(p)] for v, p in _norm_mag_probs(shuf_mag_probs)],
        "of_q_ema_alpha": float(q_ema_alpha),
        "of_q_ema_init_hz": float(q_ema_init_hz),
    })
    for k, expected in (
        ("period_ms", 90.0), ("sensory_delay_ms", 10.0), ("cue_duration_ms", 30.0),
        ("reward_delay_ms", 0.0), ("reward_duration_ms", 15.0), ("cue_amplitude", 0.7),
        ("shuffled_reward", False), ("reversible", False),
    ):
        assert t[k] == expected, f"frozen P0 task field {k} changed: {t[k]!r} != {expected!r}"

    assert all(bool(v) is False for v in cd["mechanisms"].values()), "all MechanismsConfig flags must stay False"
    assert cd["plasticity"]["mech_mod_source"] == "m_env"
    if a == "A":
        assert float(cd["plasticity"]["mech_lr"]) == float(mech_lr)
    else:
        validate_strict_e_cfg_dict(cd)
        assert len(cd["input_diet"]["allowed_groups"]) == 5
        assert int(cd["input_diet"]["K_latent"]) == 8
    return cd


def make_of_task_for_engine(engine: Any, cfg: MicrocircuitConfig | None = None, task_kwargs: dict[str, Any] | None = None) -> OutcomeFeedbackTask:
    c = cfg if cfg is not None else engine.cfg
    is_exc = torch.tensor(engine.topo.phenotype_cell["is_exc"], dtype=torch.float32, device=engine.topo.positions.device)
    tkw: dict[str, Any] = {
        "stream_seed": int(c.seed) * 31 + 1000,
        "reversible": False,
        "phase_origin_tick": 0,
    }
    if task_kwargs:
        tkw.update(task_kwargs)
    return OutcomeFeedbackTask(c.task, float(c.plant.dt_ms), OF_RUNG, engine.topo.positions, is_exc, **tkw)


def make_of_engine(
    cfg_dict_or_cfg: dict[str, Any] | MicrocircuitConfig,
    B: int = 1,
    topology: Any | None = None,
    task_kwargs: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Any:
    from ncalive_brain.microcircuit.engine import MicrocircuitEngine

    cfg = MicrocircuitConfig.from_dict(cfg_dict_or_cfg) if isinstance(cfg_dict_or_cfg, dict) else cfg_dict_or_cfg
    topo = topology if topology is not None else build_ladder_topology(OF_RUNG, device=device, dtype=dtype)
    e = MicrocircuitEngine(cfg, B=int(B), device=device, dtype=dtype, topology=topo)
    e.set_task(make_of_task_for_engine(e, cfg, task_kwargs=task_kwargs))
    return e


def of_config_sha256(cd: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cd, sort_keys=True).encode("utf-8")).hexdigest()
