"""Temporal tasks for microcircuit track and closed-form ridge probe (no sklearn).

DelayedRewardCueTask (trace conditioning with optional block-reversal contingency):
- Trial period P ms (`period_ticks = round(P / dt_ms)`).
- Cue `c in {0, 1}` delivered to two disjoint topographic excitatory sensory patches S_0, S_1
  during trial offsets `[sensory_delay_ms, sensory_delay_ms + cue_duration_ms)`.
- Reward/modulator signal M_env is broadcast globally to synapses (via state.m_env) for
  `reward_duration_ms` starting at `sensory_delay_ms + cue_duration_ms + reward_delay_ms`
  (so `reward_delay_ms` is the cue-offset-to-outcome trace interval): `reward_amplitude`
  on rewarded trials and `m_env_unrewarded_amplitude` (default 0.0; negative for signed
  zero-mean outcome valence) on unrewarded trials. M_env is purely modulatory into plasticity
  and is never injected into membrane conductance.
- Contingency: in block `b = trial_index // block_trials`, `c_plus(b)` is rewarded and the
  other cue is not. If `reversible=True`, `c_plus` alternates each block so no single static
  mapping solves all blocks without relearning; lifetime clock never resets.
- `shuffled_reward=True` (control): each trial receives a reward pulse with marginal
  probability `base_reward_prob` at the SAME `t_out` timing, independent of cue identity.
- Schedule is a deterministic function of `(stream_seed, trial_index, local_tick)` so
  checkpoint resume is exact and frozen clones can be given common probe seed 777.

Offline meta-training functional target (`target_trace` for readout population O):
- Desired conditioned firing-rate target (converted from Hz to per-tick spike probability
  `rate_hz * dt_ms / 1000`) on O during the pre-outcome anticipation window
  `[anticip_start_ticks, out_start_ticks)` — strictly BEFORE `M_env` onset, so reward itself
  cannot drive O inside the scored window. High on trials with `cue == c_plus(block)`.
  Never exposed as a channel or input to f_theta during life.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit.config import TaskConfig


def _hash_uniform_int(seed: int, key: int, salt: int, mod: int) -> int:
    h = hashlib.blake2b(f"{int(seed)}:{int(key)}:{int(salt)}".encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(h, "little")
    return int(val % int(mod))


class DelayedRewardCueTask:
    name = "delayed_reward_cue"
    supports_reward_delay_shift = True

    def __init__(
        self,
        cfg_task: TaskConfig,
        dt_ms: float,
        positions: torch.Tensor,
        is_exc: torch.Tensor,
        stream_seed: int = 1000,
        subset_seed: int = 2000,
        phase_origin_tick: int = 0,
        reversible: bool | None = None,
        shuffled_reward: bool | None = None,
        base_reward_prob: float | None = None,
        block_trials: int | None = None,
        readout_tonic_conductance: float | None = None,
        anticip_start_fraction: float = 0.5,
    ):
        self.cfg = cfg_task
        self.dt_ms = float(dt_ms)
        self.stream_seed = int(stream_seed)
        self.subset_seed = int(subset_seed)
        self.phase_origin_tick = int(phase_origin_tick)
        self.reversible = bool(cfg_task.reversible if reversible is None else reversible)
        self.shuffled_reward = bool(cfg_task.shuffled_reward if shuffled_reward is None else shuffled_reward)
        self.base_reward_prob = float(cfg_task.base_reward_prob if base_reward_prob is None else base_reward_prob)
        self.block_trials = int(cfg_task.block_trials if block_trials is None else block_trials)
        self.readout_tonic_conductance = float(
            cfg_task.readout_tonic_conductance if readout_tonic_conductance is None else readout_tonic_conductance
        )
        self.anticip_start_fraction = float(anticip_start_fraction)
        self.extra_reward_delay_ms = float(cfg_task.extra_reward_delay_ms)
        self.m_local_inject: torch.Tensor | None = None
        self._positions = positions
        self._is_exc = is_exc
        self.contingency_seed = int(self.cfg.contingency_seed) if int(self.cfg.contingency_seed) >= 0 else int(self.subset_seed)

        self._compute_schedule()
        self._init_populations()

    def _compute_schedule(self) -> None:
        dt = self.dt_ms
        self.period_ticks = max(1, int(round(float(self.cfg.period_ms) / dt)))
        self.sensory_delay_ticks = max(0, int(round(float(self.cfg.sensory_delay_ms) / dt)))
        self.cue_ticks = max(1, int(round(float(self.cfg.cue_duration_ms) / dt)))
        self.cue_start_ticks = self.sensory_delay_ticks
        self.cue_end_ticks = self.cue_start_ticks + self.cue_ticks
        self.reward_ticks = max(1, int(round(float(self.cfg.reward_duration_ms) / dt)))
        base_out_ms = float(self.cfg.sensory_delay_ms) + float(self.cfg.cue_duration_ms) + float(self.cfg.reward_delay_ms)
        self.out_start_ticks = int(round(base_out_ms / dt)) + int(round(self.extra_reward_delay_ms / dt))
        self.out_end_ticks = self.out_start_ticks + self.reward_ticks
        if self.out_start_ticks < self.cue_end_ticks or self.out_end_ticks > self.period_ticks:
            raise ValueError(
                f"task phases overlap or exceed period: cue_end={self.cue_end_ticks}, "
                f"out_start={self.out_start_ticks}, out_end={self.out_end_ticks}, period={self.period_ticks} ticks"
            )
        self.anticip_start_ticks = int(
            round(self.cue_end_ticks + self.anticip_start_fraction * max(0, self.out_start_ticks - self.cue_end_ticks))
        )

    @property
    def anticip_end_ticks(self) -> int:
        return self.out_start_ticks

    def _init_populations(self) -> None:
        positions = self._positions
        is_exc = self._is_exc
        n = int(positions.shape[0])
        self.N = n
        exc_ids = torch.nonzero(is_exc > 0.5, as_tuple=True)[0].cpu().numpy().astype(np.int64)
        need = int(self.cfg.sensory_cells_per_cue)
        if len(exc_ids) < 2 * need:
            raise ValueError(f"not enough excitatory cells ({len(exc_ids)}) for 2 sensory sets of {need}")

        rng = np.random.default_rng(np.random.SeedSequence([self.subset_seed, 101]))
        pos_np = positions.detach().cpu().numpy()
        perm_centers = rng.permutation(len(exc_ids))
        c0 = pos_np[exc_ids[perm_centers[0]]]
        min_sep_um = float(self.cfg.min_patch_sep_um)
        c1 = None
        for idx in perm_centers[1:]:
            cand = pos_np[exc_ids[idx]]
            if np.linalg.norm(cand - c0) > min_sep_um:
                c1 = cand
                break
        if c1 is None:
            c1 = pos_np[exc_ids[perm_centers[1]]]

        d0 = np.linalg.norm(pos_np[exc_ids] - c0[None, :], axis=1)
        s0 = exc_ids[np.argsort(d0)[:need]]
        s0_set = set(s0.tolist())
        avail = np.array([e for e in exc_ids if e not in s0_set], dtype=np.int64)
        d1 = np.linalg.norm(pos_np[avail] - c1[None, :], axis=1)
        s1 = avail[np.argsort(d1)[:need]]
        self.sensory_ids = np.stack([s0, s1], axis=0)

        sens_all = s0_set | set(s1.tolist())
        pool = np.array([int(e) for e in exc_ids if int(e) not in sens_all], dtype=np.int64)
        if len(pool) < int(self.cfg.readout_cells_per_group):
            pool = exc_ids.copy()
        rng_r = np.random.default_rng(np.random.SeedSequence([self.subset_seed, 202]))
        r_out = rng_r.choice(pool, size=min(int(self.cfg.readout_cells_per_group), len(pool)), replace=False)
        self.readout_ids = np.asarray(r_out, dtype=np.int64)

        dev = positions.device
        self.sensory_tensor = torch.tensor(self.sensory_ids.reshape(-1), dtype=torch.long, device=dev)
        self.sensory_cue_idx = torch.tensor(
            np.concatenate([np.zeros(len(s0), dtype=np.int64), np.ones(len(s1), dtype=np.int64)]),
            dtype=torch.long,
            device=dev,
        )
        self.readout_tensor = torch.tensor(self.readout_ids, dtype=torch.long, device=dev)
        self.readout_mask = torch.zeros(n, dtype=torch.bool, device=dev)
        self.readout_mask[self.readout_tensor] = True
        self.sensory_mask = torch.zeros(n, dtype=torch.bool, device=dev)
        self.sensory_mask[self.sensory_tensor] = True

    def delay_reward(self, extra_delay_ms: float) -> None:
        old = self.extra_reward_delay_ms
        self.extra_reward_delay_ms = float(extra_delay_ms)
        try:
            self._compute_schedule()
        except ValueError:
            self.extra_reward_delay_ms = old
            self._compute_schedule()
            raise

    def cue_at_trial(self, trial_idx: int) -> int:
        return _hash_uniform_int(self.stream_seed, trial_idx, 17, 2)

    def rewarded_cue_in_block(self, block_idx: int) -> int:
        # Contingency identity c_plus depends on contingency_seed (fixed per organism), NOT stream_seed:
        # a new probe stream_seed generates new random cue sequences with the SAME stimulus-reward mapping.
        base_c_plus = _hash_uniform_int(self.contingency_seed, 0, 31, 2)
        if not self.reversible:
            return base_c_plus
        return base_c_plus ^ (int(block_idx) & 1)

    def trial_rewarded(self, trial_idx: int) -> bool:
        if self.shuffled_reward:
            u = _hash_uniform_int(self.stream_seed, trial_idx, 53, 100000) / 100000.0
            return u < self.base_reward_prob
        c_plus = self.rewarded_cue_in_block(trial_idx // max(1, self.block_trials))
        return self.cue_at_trial(trial_idx) == c_plus

    def trial_info_at_tick(self, tick: int) -> dict[str, Any]:
        t_local = int(tick) - self.phase_origin_tick
        trial_idx = t_local // self.period_ticks
        t_rel = t_local % self.period_ticks
        cue = self.cue_at_trial(trial_idx)
        reward = self.trial_rewarded(trial_idx)
        return {
            "trial_index": int(trial_idx),
            "t_rel_ticks": int(t_rel),
            "cue": int(cue),
            "rewarded": bool(reward),
            "in_cue": bool(self.cue_start_ticks <= t_rel < self.cue_end_ticks),
            "in_reward": bool(self.out_start_ticks <= t_rel < self.out_end_ticks),
            "anticip_active": bool(self.anticip_start_ticks <= t_rel < self.out_start_ticks),
        }

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        st = engine.state
        B = engine.B
        dev = engine.device
        dtype = engine.dtype
        inf = self.trial_info_at_tick(engine.tick)
        sens = torch.zeros((B, self.N), device=dev, dtype=dtype)
        if inf["in_cue"]:
            cids = self.sensory_tensor[self.sensory_cue_idx == inf["cue"]]
            sens[:, cids] += float(self.cfg.cue_amplitude)
        if inf["in_reward"]:
            m_val = float(self.cfg.reward_amplitude) if inf["rewarded"] else float(self.cfg.m_env_unrewarded_amplitude)
        else:
            m_val = 0.0
        st.m_env = torch.full((B,), m_val, device=dev, dtype=dtype)
        if self.readout_tonic_conductance != 0.0:
            sens[:, self.readout_tensor] += self.readout_tonic_conductance
        return sens

    def target_and_menv_matrix(
        self,
        start_tick: int,
        T: int,
        B: int,
        target_high_rate_hz: float | None = None,
        target_high_prob: float | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized functional target [T, B] and environment M_env [T, B] for shared-phase batch.

        `m_env` is tick-for-tick identical to `prepare_tick` at ticks `start_tick .. start_tick+T-1`.
        `target` is per-tick readout spike probability (rate_hz * dt_ms / 1000) strictly before M_env.
        """
        if target_high_prob is None:
            hz = float(self.cfg.target_high_rate_hz if target_high_rate_hz is None else target_high_rate_hz)
            prob = hz * self.dt_ms / 1000.0
        else:
            prob = float(target_high_prob)

        offsets = np.arange(int(T), dtype=np.int64)
        ticks = int(start_tick) + offsets - int(self.phase_origin_tick)
        rel = np.mod(ticks, self.period_ticks)
        trial_idx = np.floor_divide(ticks, self.period_ticks)
        cue = np.array([self.cue_at_trial(int(k)) for k in trial_idx], dtype=np.int64)
        c_plus = np.array(
            [self.rewarded_cue_in_block(int(k) // max(1, self.block_trials)) for k in trial_idx], dtype=np.int64
        )
        rew = np.array([1 if self.trial_rewarded(int(k)) else 0 for k in trial_idx], dtype=np.int64)
        is_plus = cue == c_plus

        tgt_col = np.where(
            (rel >= self.anticip_start_ticks) & (rel < self.out_start_ticks) & is_plus, prob, 0.0
        ).astype(np.float32)
        m_in_win = (rel >= self.out_start_ticks) & (rel < self.out_end_ticks)
        m_val_col = np.where(rew == 1, float(self.cfg.reward_amplitude), float(self.cfg.m_env_unrewarded_amplitude))
        m_col = np.where(m_in_win, m_val_col, 0.0).astype(np.float32)

        target = torch.empty((int(T), int(B)), dtype=torch.float32).copy_(torch.from_numpy(tgt_col).unsqueeze(1))
        m_env = torch.empty((int(T), int(B)), dtype=torch.float32).copy_(torch.from_numpy(m_col).unsqueeze(1))
        if device is not None or dtype is not None:
            target = target.to(device=device, dtype=dtype)
            m_env = m_env.to(device=device, dtype=dtype)
        return target, m_env

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "stream_seed": self.stream_seed,
            "subset_seed": self.subset_seed,
            "phase_origin_tick": self.phase_origin_tick,
            "reversible": self.reversible,
            "shuffled_reward": self.shuffled_reward,
            "base_reward_prob": self.base_reward_prob,
            "block_trials": self.block_trials,
            "readout_tonic_conductance": self.readout_tonic_conductance,
            "anticip_start_fraction": self.anticip_start_fraction,
            "extra_reward_delay_ms": self.extra_reward_delay_ms,
            "contingency_seed": self.contingency_seed,
            "cfg_task": asdict(self.cfg),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        cfg_t = TaskConfig(**sd["cfg_task"])
        prev_subset = self.subset_seed
        self.cfg = cfg_t
        self.stream_seed = int(sd["stream_seed"])
        self.subset_seed = int(sd["subset_seed"])
        self.phase_origin_tick = int(sd["phase_origin_tick"])
        self.reversible = bool(sd["reversible"])
        self.shuffled_reward = bool(sd["shuffled_reward"])
        self.base_reward_prob = float(sd["base_reward_prob"])
        self.block_trials = int(sd["block_trials"])
        self.readout_tonic_conductance = float(sd.get("readout_tonic_conductance", cfg_t.readout_tonic_conductance))
        self.anticip_start_fraction = float(sd.get("anticip_start_fraction", self.anticip_start_fraction))
        self.extra_reward_delay_ms = float(sd["extra_reward_delay_ms"])
        default_cont = int(cfg_t.contingency_seed) if int(cfg_t.contingency_seed) >= 0 else int(self.subset_seed)
        self.contingency_seed = int(sd.get("contingency_seed", default_cont))
        self._compute_schedule()
        if self.subset_seed != prev_subset or self.N != int(self._positions.shape[0]):
            self._init_populations()

    def clone(self) -> "DelayedRewardCueTask":
        t = DelayedRewardCueTask.__new__(DelayedRewardCueTask)
        t.__dict__.update(self.__dict__.copy())
        t.cfg = TaskConfig(**asdict(self.cfg))
        return t


def create_task_for_engine(cfg: Any, topo: Any, kind: str | None = None) -> DelayedRewardCueTask | None:
    tname = kind or cfg.task.name
    if tname == "none":
        return None
    if tname == "delayed_reward_cue":
        pos = topo.positions
        is_exc = torch.tensor(topo.phenotype_cell["is_exc"], dtype=pos.dtype, device=pos.device)
        return DelayedRewardCueTask(
            cfg.task,
            cfg.plant.dt_ms,
            pos,
            is_exc,
            stream_seed=int(cfg.seed) * 31 + 1000,
            subset_seed=int(cfg.seed) * 31 + 2000,
            phase_origin_tick=0,
        )
    raise ValueError(f"unknown task name {tname!r}")


class RidgeProbe:
    """Closed-form ridge regression with feature standardization and unpenalized intercept."""

    def __init__(self, alpha: float = 10.0):
        self.alpha = float(alpha)
        self.mean_x: np.ndarray | None = None
        self.std_x: np.ndarray | None = None
        self.w: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeProbe":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y sample counts mismatch")
        n, d = X.shape
        self.mean_x = X.mean(axis=0)
        self.std_x = X.std(axis=0)
        self.std_x[self.std_x < 1e-12] = 1.0
        Z = (X - self.mean_x) / self.std_x
        y_mean = float(y.mean())
        yc = y - y_mean
        if d <= n:
            A = Z.T @ Z + self.alpha * np.eye(d)
            w_z = np.linalg.solve(A, Z.T @ yc)
        else:
            K = Z @ Z.T + self.alpha * np.eye(n)
            alpha_dual = np.linalg.solve(K, yc)
            w_z = Z.T @ alpha_dual
        self.w = w_z / self.std_x
        self.b = np.array([y_mean - float(np.dot(self.mean_x, self.w))])
        self._y_mean = y_mean
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None or self.b is None:
            raise RuntimeError("RidgeProbe not fitted")
        X = np.asarray(X, dtype=np.float64)
        return X @ self.w + self.b[0]

    def accuracy_binary(self, X: np.ndarray, y: np.ndarray) -> float:
        pred = (self.predict(X) >= 0.5).astype(np.int64)
        return float((pred == np.asarray(y).astype(np.int64)).mean())

    def r2(self, X: np.ndarray, y: np.ndarray) -> float:
        pred = self.predict(X)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0


def ridge_sanity_check() -> dict[str, float]:
    rng = np.random.default_rng(2026)
    n, d = 200, 20
    X = rng.normal(size=(n, d))
    true_w = rng.normal(size=d)
    y_clean = X @ true_w
    probe_clean = RidgeProbe(alpha=1e-6).fit(X, y_clean)
    r2_clean = probe_clean.r2(X, y_clean)
    y_cls = (y_clean + rng.normal(scale=0.1, size=n) > 0).astype(np.int64)
    probe_cls = RidgeProbe(alpha=1.0).fit(X, y_cls)
    acc = probe_cls.accuracy_binary(X, y_cls)
    return {"noiseless_r2": float(r2_clean), "binary_sanity_acc": float(acc)}
