"""Outcome-contingent feedback track (OF) on frozen P0: wrapper task, constants, config builder.

Opened after D92 per mentor directive (Option 1: outcome-contingent feedback on existing P0 plant first;
E-strict interface unchanged; separate wrapper without modifying protected P0 LadderTask implementation
or reusing reserved scientific seeds; keep in engineering mode until all DoD checks including a direct
counterfactual feedback check pass, then freeze and run fresh science).

No existing file in ncalive_brain/microcircuit/ is modified. OutcomeFeedbackTask subclasses LadderTask
and overrides ONLY M_env delivery (plus state_dict / load_state_dict / clone to persist its feedback
observation accumulator bitwise).

Feedback observation model (lives OUTSIDE the brain, like the GCaMP observation model):
- Observed readout signal: mean intracellular calcium channel `ca` of readout cell Q (`q_index`) over the
  pre-outcome readout window `ro = [ro_start_ticks, ro_end_ticks)` = `[15, 40)` ticks (25 ticks at dt=1 ms).
  Accumulated from detached `engine.state.cell_ch` of COMPLETED ticks (`t_rel - 1` in `[ro_start, ro_end)`),
  so at `t_rel == out_start_ticks` (`40`, after `ro` has ended and before tick 40 plant physics / plasticity)
  the complete trial `ro` calcium mean is available.
- Why calcium rather than per-trial spike count on frozen P0: on P0 `release_prob = 1.0`, membrane substep
  is deterministic, background is disabled, and cue 1 delivers zero sensory drive, so BOTH `P` and `Q`
  have zero spikes on every blank trial (`cue 1`). A per-trial `Q` spike-count function on blank trials is
  therefore identically `0` on every blank-trial occurrence (constant per-cue feedback). `Q` calcium
  (`tau_ca_ms = 50 ms`) integrates recent `Q` spike history, is history-dependent on blank trials, and
  varies with `s_ampa` and behaviour on active trials.
- Contingent feedback (`shuffled_reward=False`), for `t_rel` in `[out_start_ticks, out_end_ticks)` (`[40,55)`):
      M_env = (Q_target_fb(cue) - Ca_ro_mean) / m_scale
  with `Q_target_fb = c_hi` (`1.8`) on `cue == c_plus` (pinned `fixed_c_plus = 0` -> active cue 0) and
  `c_lo` (`0.1`) on the blank cue (`cue 1`), `m_scale = 1.0`. Computed once at `t_rel == out_start_ticks`
  and held constant over `[40,55)`; `0.0` on every tick outside `[40,55)`. Never enters `sens` or membrane
  conductance (verified by bitwise non-plastic twin test with `M_env` forced to `+5` vs `-5`).
- Shuffled-modulator control (`shuffled_reward=True`): `M_env` uses hash salt `71` for pseudo-target from
  `{c_hi, c_lo}` and salt `53` for pseudo-observed calcium from `OF_OBS_REF_PROBS`, divided by `m_scale`.
  Salts `71` and `53` differ from cue salt `17`, so control `M_env` is independent of current `cue` and
  current `Ca_ro` while sharing units, scale, and pulse window. `zero_modulator` sets `modulator_gain=0`
  (unchanged engine semantics: head `m_env` input is `0` and M_env rising-edge touches do not fire);
  `no_learning` sets `plasticity_enabled=False`.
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
OF_C_HI = 1.8
OF_C_LO = 0.1
OF_M_SCALE = 1.0
OF_OBS_REF_PROBS: tuple[tuple[float, float], ...] = (
    (0.05, 0.08),
    (0.15, 0.12),
    (0.30, 0.12),
    (0.50, 0.12),
    (0.80, 0.12),
    (1.20, 0.14),
    (1.70, 0.15),
    (2.40, 0.15),
)
OF_TGT_HIGH_HZ = 90.0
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


def _norm_ref_probs(raw: Any) -> tuple[tuple[float, float], ...]:
    out = tuple((float(v), float(p)) for v, p in raw)
    if len(out) == 0:
        raise ValueError("obs_ref_probs must be non-empty")
    if any(v < 0 or p <= 0 for v, p in out):
        raise ValueError("obs_ref_probs values must be >=0 and probabilities >0")
    if abs(sum(p for _v, p in out) - 1.0) > 1e-6:
        raise ValueError(f"obs_ref_probs probabilities must sum to 1, got {sum(p for _v, p in out)}")
    return out


class OutcomeFeedbackTask(LadderTask):
    """P0 LadderTask subclass replacing ONLY post-readout M_env with outcome-contingent feedback."""

    def __init__(
        self,
        cfg_task: Any,
        dt_ms: float,
        rung: str = "P0",
        positions: torch.Tensor | None = None,
        is_exc: torch.Tensor | None = None,
        c_hi: float | None = None,
        c_lo: float | None = None,
        m_scale: float | None = None,
        obs_ref_probs: Any | None = None,
        m_env_override: float | None = None,
        **kw: Any,
    ):
        if str(rung) != OF_RUNG:
            raise ValueError(f"OutcomeFeedbackTask is defined on frozen P0 only, got rung={rung!r}")
        params = dict(getattr(cfg_task, "params", None) or {})
        super().__init__(cfg_task, dt_ms, OF_RUNG, positions, is_exc, **kw)
        self.cfg = TaskConfig(**asdict(self.cfg))
        self.name = "of_P0_outcome_feedback"

        self.c_hi = float(params.get("of_c_hi", OF_C_HI) if c_hi is None else c_hi)
        self.c_lo = float(params.get("of_c_lo", OF_C_LO) if c_lo is None else c_lo)
        self.m_scale = float(params.get("of_m_scale", OF_M_SCALE) if m_scale is None else m_scale)
        raw_probs = obs_ref_probs if obs_ref_probs is not None else params.get("of_obs_ref_probs", OF_OBS_REF_PROBS)
        self.obs_ref_probs = _norm_ref_probs(raw_probs)
        if not (self.m_scale > 0.0):
            raise ValueError(f"m_scale must be > 0, got {self.m_scale}")
        if int(self.cfg.params.get("fixed_c_plus", 0)) != 0:
            raise ValueError("OutcomeFeedbackTask requires fixed_c_plus == 0 on P0")
        if self.ro_end_ticks > self.out_start_ticks:
            raise ValueError("readout window must end at or before M_env outcome window start")

        self.m_env_override = None if m_env_override is None else float(m_env_override)
        self._ca_acc: torch.Tensor | None = None
        self._m_cur: torch.Tensor | None = None
        self._ca_trial_idx: int = -1

        self.cfg.params = dict(self.cfg.params or {})
        self.cfg.params.update(self._feedback_params_dict())

    def _feedback_params_dict(self) -> dict[str, Any]:
        return {
            "of_c_hi": float(self.c_hi),
            "of_c_lo": float(self.c_lo),
            "of_m_scale": float(self.m_scale),
            "of_obs_ref_probs": [[float(v), float(p)] for v, p in self.obs_ref_probs],
        }

    def _ensure_buffers(self, B: int) -> None:
        if self._ca_acc is None or int(self._ca_acc.shape[0]) != int(B):
            self._ca_acc = torch.zeros(int(B), dtype=torch.float32)
            self._ca_trial_idx = -1
        if self._m_cur is None or int(self._m_cur.shape[0]) != int(B):
            self._m_cur = torch.zeros(int(B), dtype=torch.float32)

    def _shuffled_feedback_value(self, ss: int, trial_idx: int) -> float:
        t_idx = _hash_uniform_int(int(ss), int(trial_idx), 71, 2)
        tgt_fake = self.c_hi if t_idx == 0 else self.c_lo
        u = _hash_uniform_int(int(ss), int(trial_idx), 53, 100000) / 100000.0
        acc = 0.0
        obs_fake = self.obs_ref_probs[-1][0]
        for val, pr in self.obs_ref_probs:
            acc += float(pr)
            if u < acc:
                obs_fake = float(val)
                break
        return float((tgt_fake - obs_fake) / self.m_scale)

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        sens = super().prepare_tick(engine)
        B = int(engine.B)
        dev = engine.device
        dtype = engine.dtype
        self._ensure_buffers(B)

        t_local = int(engine.tick) - int(self.phase_origin_tick)
        trial_idx = t_local // self.period_ticks
        t_rel = t_local % self.period_ticks

        if self._ca_trial_idx != trial_idx:
            self._ca_acc.zero_()
            self._ca_trial_idx = int(trial_idx)

        prev_rel = t_rel - 1
        if t_rel >= 1 and self.ro_start_ticks <= prev_rel < self.ro_end_ticks and (t_local - 1) // self.period_ticks == trial_idx:
            ca_idx = int(engine.reg.c_idx("ca"))
            ca_prev = engine.state.cell_ch[:, int(self.q_index), ca_idx].detach().to(device="cpu", dtype=torch.float32)
            self._ca_acc = self._ca_acc + ca_prev

        m_np = np.zeros(B, dtype=np.float32)
        if self.out_start_ticks <= t_rel < self.out_end_ticks:
            if t_rel == self.out_start_ticks or self._m_cur is None:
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
                        ct = self.c_hi if int(c_b) == int(c_plus_b) else self.c_lo
                        m_np[b] = (ct - float(ca_mean[b])) / self.m_scale
                self._m_cur = torch.from_numpy(m_np.copy())
            else:
                m_np = self._m_cur.detach().cpu().numpy().astype(np.float32).copy()

        engine.state.m_env = torch.from_numpy(m_np).to(device=dev, dtype=dtype)
        return sens

    def state_dict(self) -> dict[str, Any]:
        d = super().state_dict()
        d["name"] = self.name
        d["of_feedback_params"] = self._feedback_params_dict()
        d["of_ca_acc"] = self._ca_acc.detach().cpu().clone() if self._ca_acc is not None else None
        d["of_m_cur"] = self._m_cur.detach().cpu().clone() if self._m_cur is not None else None
        d["of_ca_trial_idx"] = int(self._ca_trial_idx)
        d["of_m_env_override"] = self.m_env_override
        return d

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        super().load_state_dict(sd)
        self.name = str(sd.get("name", "of_P0_outcome_feedback"))
        fp = sd.get("of_feedback_params") or {}
        self.c_hi = float(fp.get("of_c_hi", self.cfg.params.get("of_c_hi", OF_C_HI)))
        self.c_lo = float(fp.get("of_c_lo", self.cfg.params.get("of_c_lo", OF_C_LO)))
        self.m_scale = float(fp.get("of_m_scale", self.cfg.params.get("of_m_scale", OF_M_SCALE)))
        raw_probs = fp.get("of_obs_ref_probs", self.cfg.params.get("of_obs_ref_probs", OF_OBS_REF_PROBS))
        self.obs_ref_probs = _norm_ref_probs(raw_probs)
        self.cfg.params = dict(self.cfg.params or {})
        self.cfg.params.update(self._feedback_params_dict())
        self.m_env_override = sd.get("of_m_env_override")
        self.m_env_override = None if self.m_env_override is None else float(self.m_env_override)
        ca_acc = sd.get("of_ca_acc")
        m_cur = sd.get("of_m_cur")
        self._ca_acc = ca_acc.detach().to(device="cpu", dtype=torch.float32).clone() if isinstance(ca_acc, torch.Tensor) else None
        self._m_cur = m_cur.detach().to(device="cpu", dtype=torch.float32).clone() if isinstance(m_cur, torch.Tensor) else None
        self._ca_trial_idx = int(sd.get("of_ca_trial_idx", -1))

    def clone(self) -> "OutcomeFeedbackTask":
        t = OutcomeFeedbackTask.__new__(OutcomeFeedbackTask)
        t.__dict__.update(self.__dict__.copy())
        t.cfg = TaskConfig(**asdict(self.cfg))
        t.stream_seeds = list(self.stream_seeds) if self.stream_seeds is not None else None
        t.contingency_seeds = list(self.contingency_seeds) if self.contingency_seeds is not None else None
        t.cue_drive_pre_ids = [x.clone() for x in self.cue_drive_pre_ids]
        t._sens_template_np = self._sens_template_np.copy()
        t._ca_acc = self._ca_acc.clone() if self._ca_acc is not None else None
        t._m_cur = self._m_cur.clone() if self._m_cur is not None else None
        return t


def build_of_cfg_dict(
    seed: int,
    arm: str = "E-strict",
    mech_lr: float = OF_MECH_LR,
    c_hi: float = OF_C_HI,
    c_lo: float = OF_C_LO,
    m_scale: float = OF_M_SCALE,
    obs_ref_probs: Any = OF_OBS_REF_PROBS,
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
        "of_c_hi": float(c_hi),
        "of_c_lo": float(c_lo),
        "of_m_scale": float(m_scale),
        "of_obs_ref_probs": [[float(v), float(p)] for v, p in _norm_ref_probs(obs_ref_probs)],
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
