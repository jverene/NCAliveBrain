"""RegionalCurriculumTask: non-reset regional sensory/cue/outcome schedule for arm A in 3D.

Standalone clean task attached via `engine.set_task` (engine only calls `prepare_tick(engine)`).
- Coarse designated regions (charter M8): `sens` (0) holds cue sets 0 and 2 (`S_0,S_1` and
  alternate-encoding `S_0_alt,S_1_alt`); `vis2` (3) holds cue sets 1 and 3; `outp` (2) holds
  readout pool `O` (`readout_ids`) and alternate pool `O_alt` (`readout_ids_alt`).
- `M_env` is purely modulatory (`state.m_env`), NEVER added to sensory/membrane drive `sens`.
  `m_env = +reward_amplitude` on rewarded trials and `m_env_unrewarded_amplitude` on unrewarded
  trials during `[out_start, out_end)` ticks and `0.0` on every other tick (never stale).
- Deterministic open-loop schedule: cue and reward draws are pure hashes of
  `(stream_seed, trial_index, salt)` and `contingency_seed` — independent of organism spikes,
  `rng_bg`, and `rng_struct`. Identical `stream_seed` gives bitwise-identical sensory and
  `M_env` schedules across paired arms even after their spikes diverge.
- Probe-only overrides (`probe_c_plus_override`, `probe_cue_set_override`): when
  `probe_cue_set_override` is set, EVERY trial of the probe stream draws from that cue set;
  when `probe_c_plus_override` is set, `c_plus` on every probe trial equals it so
  `y_target = int(cue == c_plus)` is an unambiguous historical-mapping label.
- All `state_dict()` values are pure Python primitives, lists, dicts, and `None` (no tensors
  or numpy arrays) so equality checks and `torch.save` serialization are clean and exact.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit.a3d_config import Task3DConfig
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.state import Topology
from ncalive_brain.microcircuit.tasks import _hash_uniform_int

TASK_MODES = ("curriculum", "cue_response", "delayed_reward_cue", "source_localization", "sequence", "none")


def _pick_center_avoiding(
    pool: np.ndarray,
    pos_np: np.ndarray,
    prior_centers: np.ndarray,
    min_dist: float,
    rng: np.random.Generator,
) -> int:
    if pool.size == 0:
        raise ValueError("empty candidate pool for sensory patch center")
    if prior_centers.size == 0 or min_dist <= 0.0:
        return int(pool[int(rng.integers(0, pool.size))])
    cand_pos = pos_np[pool]
    dmat = np.linalg.norm(cand_pos[:, None, :] - prior_centers[None, :, :], axis=-1)
    dmin = dmat.min(axis=1)
    ok = np.where(dmin >= float(min_dist))[0]
    if ok.size > 0:
        return int(pool[int(rng.choice(ok))])
    return int(pool[int(np.argmax(dmin))])


def compute_regional_populations(
    pos_np: np.ndarray,
    region_idx: np.ndarray,
    is_exc_np: np.ndarray,
    sensory_cells_per_cue: int,
    readout_cells_per_group: int,
    min_patch_sep_um: float,
    subset_seed: int,
) -> dict[str, Any]:
    """Pure deterministic sensory-patch and readout cell layout from positions and coarse regions.

    Single source of truth shared by `build_scaffold_3d` (initial sensory->readout prior) and
    `RegionalCurriculumTask` (task drive & readout windows), guaranteeing exact id identity.
    """
    pos_np = np.asarray(pos_np, dtype=np.float64)
    region_idx = np.asarray(region_idx, dtype=np.int64)
    is_exc_np = np.asarray(is_exc_np, dtype=bool)
    need_s = int(sensory_cells_per_cue)
    need_o = int(readout_cells_per_group)
    min_sep = float(min_patch_sep_um)
    sens_region_for_set = (0, 3, 0, 3)

    region_exc = [np.where((region_idx == r) & is_exc_np)[0].astype(np.int64) for r in range(6)]
    for r in (0, 2, 3):
        if region_exc[r].size < (4 * need_s if r in (0, 3) else 2 * need_o):
            raise ValueError(f"region {r} has too few excitatory cells ({region_exc[r].size}) for patches/readout")

    used_sens: set[int] = set()
    centers_by_region: dict[int, list[np.ndarray]] = {0: [], 3: []}
    patches: list[list[list[int]]] = []
    for k in range(4):
        r = sens_region_for_set[k]
        pool0 = np.asarray([int(c) for c in region_exc[r].tolist() if int(c) not in used_sens], dtype=np.int64)
        rng_k = np.random.default_rng(np.random.SeedSequence([int(subset_seed), 3100 + k]))
        prior_centers = np.asarray(centers_by_region[r], dtype=np.float64).reshape(-1, 3)

        c0 = _pick_center_avoiding(pool0, pos_np, prior_centers, 0.8 * min_sep, rng_k)
        c0_um = pos_np[c0]

        avail_after_c0 = np.asarray([int(x) for x in pool0.tolist() if int(x) != int(c0)], dtype=np.int64)
        d_from_c0 = np.linalg.norm(pos_np[avail_after_c0] - c0_um[None, :], axis=1)
        far_mask = d_from_c0 >= min_sep
        if far_mask.any():
            cand_far = avail_after_c0[far_mask]
        else:
            cand_far = avail_after_c0[np.argsort(-d_from_c0)[: max(1, min(16, len(avail_after_c0)))]]
        c1 = _pick_center_avoiding(cand_far, pos_np, prior_centers, 0.8 * min_sep, rng_k)
        c1_um = pos_np[c1]
        centers_by_region[r].append(c0_um.copy())
        centers_by_region[r].append(c1_um.copy())

        d0 = np.linalg.norm(pos_np[pool0] - c0_um[None, :], axis=1)
        s0 = pool0[np.argsort(d0, kind="stable")[:need_s]].astype(np.int64)
        s0_set = set(s0.tolist())
        pool1 = np.asarray([int(x) for x in pool0.tolist() if int(x) not in s0_set], dtype=np.int64)
        d1 = np.linalg.norm(pos_np[pool1] - c1_um[None, :], axis=1)
        s1 = pool1[np.argsort(d1, kind="stable")[:need_s]].astype(np.int64)
        used_sens.update(s0.tolist())
        used_sens.update(s1.tolist())
        patches.append([[int(x) for x in s0.tolist()], [int(x) for x in s1.tolist()]])

    rng_o = np.random.default_rng(np.random.SeedSequence([int(subset_seed), 202]))
    o_pool = region_exc[2]
    perm_o = rng_o.permutation(o_pool)
    o_ids = np.sort(perm_o[:need_o].astype(np.int64))
    o_alt_ids = np.sort(perm_o[need_o : 2 * need_o].astype(np.int64))

    return {
        "patch_ids": patches,
        "readout_ids": [int(x) for x in o_ids.tolist()],
        "readout_ids_alt": [int(x) for x in o_alt_ids.tolist()],
    }


class RegionalCurriculumTask:
    name = "regional_curriculum"
    supports_reward_delay_shift = True

    def __init__(
        self,
        task_cfg: Task3DConfig,
        mc_cfg: MicrocircuitConfig,
        topo: Topology,
        stream_seed: int = 1_006_000,
        contingency_seed: int = 1_006_002,
        subset_seed: int | None = None,
        reversible: bool | None = None,
        shuffled_reward: bool | None = None,
        drive_enabled: bool = True,
        mode: str = "cue_response",
    ):
        self.cfg_t = Task3DConfig(**asdict(task_cfg))
        self.dt_ms = float(mc_cfg.plant.dt_ms)
        self.dtype = torch.float32
        self.N = int(topo.N)
        self._positions = topo.positions
        self._pos_np = topo.positions.detach().cpu().numpy().astype(np.float64)
        self._region_idx = np.asarray(topo.phenotype_cell["region_idx"], dtype=np.int64)
        self._is_exc_np = np.asarray(topo.phenotype_cell["is_exc"], dtype=np.float64) > 0.5

        self.stream_seed = int(stream_seed)
        self.subset_seed = int(task_cfg.subset_seed if subset_seed is None else subset_seed)
        self.contingency_seed = int(contingency_seed)
        self.phase_origin_tick = 0
        self.reversible = bool(task_cfg.reversible if reversible is None else reversible)
        self.shuffled_reward = bool(task_cfg.shuffled_reward if shuffled_reward is None else shuffled_reward)
        self.base_reward_prob = float(task_cfg.base_reward_prob)
        self.block_trials = int(task_cfg.block_trials)
        self.extra_reward_delay_ms = 0.0

        self.cue_amplitude = float(task_cfg.cue_amplitude)
        self.readout_tonic_conductance = float(task_cfg.readout_tonic_conductance)
        self.reward_amplitude = float(task_cfg.reward_amplitude)
        self.m_env_unrewarded_amplitude = float(task_cfg.m_env_unrewarded_amplitude)

        self.mode = str(mode) if str(mode) in TASK_MODES else "cue_response"
        if self.mode == "delayed_reward_cue":
            self.mode = "cue_response"
        self.drive_enabled = bool(drive_enabled)
        self.cue_set = 0
        self.secondary_cue_set: int | None = None
        self.secondary_cue_prob = 0.0
        self.secondary_c_plus = 1
        self.source_localization_c_plus = 1
        self.probe_c_plus_override: int | None = None
        self.probe_cue_set_override: int | None = None
        self.c_plus_stage_override: int | None = None
        self.probe_mode_override: str | None = None
        self.seq_cue_set: int = 3
        self.seq_inter_gap_ms: float = 5.0

        self.manual_m_val = 0.0
        self.manual_m_ticks = 0
        self.m_local_inject: torch.Tensor | None = None

        self._sens_buf: torch.Tensor | None = None
        self._tonic_cached_val: float | None = None
        self._tonic_vals: torch.Tensor | None = None

        self._compute_schedule()
        self._init_populations()
        self._rebuild_tensors(self._positions.device)

    # ------------------------------------------------------------------ schedule & populations

    def _compute_schedule(self) -> None:
        t = self.cfg_t
        dt = self.dt_ms
        self.period_ticks = max(1, int(round(float(t.period_ms) / dt)))
        self.cue_start_ticks = max(0, int(round(float(t.sensory_delay_ms) / dt)))
        self.cue_ticks = max(1, int(round(float(t.cue_duration_ms) / dt)))
        self.cue_end_ticks = self.cue_start_ticks + self.cue_ticks
        self.reward_ticks = max(1, int(round(float(t.reward_duration_ms) / dt)))
        base_out_ms = float(t.sensory_delay_ms) + float(t.cue_duration_ms) + float(t.reward_delay_ms) + float(self.extra_reward_delay_ms)
        self.out_start_ticks = int(round(base_out_ms / dt))
        self.out_end_ticks = self.out_start_ticks + self.reward_ticks
        self.ro_start_ticks = int(round(float(t.ro_start_ms) / dt))
        self.ro_end_ticks = self.out_start_ticks
        self.anticip_start_fraction = float(t.anticip_start_fraction)
        self.anticip_start_ticks = int(
            round(self.cue_end_ticks + self.anticip_start_fraction * max(0, self.out_start_ticks - self.cue_end_ticks))
        )
        self.anticip_end_ticks = self.out_start_ticks
        if not (0 <= self.cue_start_ticks < self.cue_end_ticks <= self.out_start_ticks < self.out_end_ticks <= self.period_ticks):
            raise ValueError("RegionalCurriculumTask phase windows overlap or exceed period")
        if not (0 <= self.ro_start_ticks < self.ro_end_ticks and self.anticip_start_ticks < self.anticip_end_ticks):
            raise ValueError("RegionalCurriculumTask ro/anticip windows invalid")

    def delay_reward(self, extra_delay_ms: float) -> None:
        old = self.extra_reward_delay_ms
        self.extra_reward_delay_ms = float(extra_delay_ms)
        try:
            self._compute_schedule()
        except ValueError:
            self.extra_reward_delay_ms = old
            self._compute_schedule()
            raise

    def _init_populations(self) -> None:
        pop = compute_regional_populations(
            pos_np=self._pos_np,
            region_idx=self._region_idx,
            is_exc_np=self._is_exc_np,
            sensory_cells_per_cue=int(self.cfg_t.sensory_cells_per_cue),
            readout_cells_per_group=int(self.cfg_t.readout_cells_per_group),
            min_patch_sep_um=float(self.cfg_t.min_patch_sep_um),
            subset_seed=int(self.subset_seed),
        )
        patches = pop["patch_ids"]
        self.patch_ids: list[list[list[int]]] = patches
        self.readout_ids = np.asarray(pop["readout_ids"], dtype=np.int64)
        self.readout_ids_alt = np.asarray(pop["readout_ids_alt"], dtype=np.int64)
        self.sensory_ids = np.stack([np.asarray(patches[0][0], dtype=np.int64), np.asarray(patches[0][1], dtype=np.int64)], axis=0)
        self.readout_tensor = torch.tensor(self.readout_ids, dtype=torch.long, device=self._positions.device)
        self.readout_mask = torch.zeros(self.N, dtype=torch.bool, device=self._positions.device)
        self.readout_mask[self.readout_tensor] = True

    def _rebuild_tensors(self, device: torch.device) -> None:
        self._patch_tensors: list[list[torch.Tensor]] = [
            [torch.tensor(p[c], dtype=torch.long, device=device) for c in (0, 1)] for p in self.patch_ids
        ]
        self.readout_tensor = torch.tensor(np.asarray(self.readout_ids, dtype=np.int64), dtype=torch.long, device=device)
        self.readout_mask = torch.zeros(self.N, dtype=torch.bool, device=device)
        if self.readout_tensor.numel() > 0:
            self.readout_mask[self.readout_tensor] = True
        self._sens_buf = None
        self._tonic_cached_val = None
        self._tonic_vals = None

    # ------------------------------------------------------------------ schedule queries

    def rewarded_cue_in_block(self, block_idx: int, contingency_seed: int | None = None) -> int:
        cs = self.contingency_seed if contingency_seed is None else int(contingency_seed)
        base_c_plus = _hash_uniform_int(cs, 0, 31, 2)
        if not self.reversible:
            return int(base_c_plus)
        return int(base_c_plus ^ (int(block_idx) & 1))

    def cue_at_trial(self, trial_idx: int, stream_seed: int | None = None) -> int:
        ss = self.stream_seed if stream_seed is None else int(stream_seed)
        return int(_hash_uniform_int(ss, int(trial_idx), 17, 2))

    def sequence_window_ticks(self) -> tuple[int, int, int, int]:
        dt = float(self.dt_ms)
        c1_s = max(0, int(round(float(self.cfg_t.sensory_delay_ms) / dt)))
        sub_t = max(1, int(round(float(self.cfg_t.seq_sub_cue_ms) / dt)))
        gap_t = max(0, int(round(float(self.seq_inter_gap_ms) / dt)))
        c1_e = c1_s + sub_t
        c2_s = c1_e + gap_t
        c2_e = c2_s + sub_t
        return int(c1_s), int(c1_e), int(c2_s), int(c2_e)

    def trial_info_at_tick(
        self, tick: int, stream_seed: int | None = None, contingency_seed: int | None = None
    ) -> dict[str, Any]:
        ss = self.stream_seed if stream_seed is None else int(stream_seed)
        t_local = int(tick) - int(self.phase_origin_tick)
        trial_idx = int(t_local // self.period_ticks)
        t_rel = int(t_local % self.period_ticks)
        mode_eff = str(self.probe_mode_override) if self.probe_mode_override is not None else str(self.mode)

        c_plus_main = (
            int(self.c_plus_stage_override)
            if self.c_plus_stage_override is not None
            else self.rewarded_cue_in_block(trial_idx // max(1, self.block_trials), contingency_seed=contingency_seed)
        )

        c1 = 0
        c2 = 0
        if mode_eff == "sequence":
            cue_set_used = int(self.probe_cue_set_override) if self.probe_cue_set_override is not None else int(self.seq_cue_set)
            c1 = int(_hash_uniform_int(ss, trial_idx, 71, 2))
            c2 = int(_hash_uniform_int(ss, trial_idx, 73, 2))
            cue = int(c1)
            c_plus_base = int(self.c_plus_stage_override) if self.c_plus_stage_override is not None else 0
            c_plus_eff = int(self.probe_c_plus_override) if self.probe_c_plus_override is not None else int(c_plus_base)
            y_target = int(int(c1 == c2) ^ int(bool(c_plus_eff)))
            rewarded = bool(int(c1 == c2) ^ int(bool(c_plus_base)))
        else:
            if self.probe_cue_set_override is not None:
                cue_set_used = int(self.probe_cue_set_override)
                is_sec = False
            else:
                cue_set_used = int(self.cue_set)
                is_sec = False
                if self.secondary_cue_set is not None and float(self.secondary_cue_prob) > 0.0:
                    u_mix = _hash_uniform_int(ss, trial_idx, 61, 100000) / 100000.0
                    is_sec = bool(u_mix < float(self.secondary_cue_prob))
                    if is_sec:
                        cue_set_used = int(self.secondary_cue_set)

            cue = self.cue_at_trial(trial_idx, stream_seed=ss)
            if is_sec and self.probe_cue_set_override is None:
                c_plus_base = int(self.secondary_c_plus)
            elif mode_eff == "source_localization":
                c_plus_base = int(self.source_localization_c_plus)
            else:
                c_plus_base = int(c_plus_main)

            c_plus_eff = int(self.probe_c_plus_override) if self.probe_c_plus_override is not None else int(c_plus_base)
            y_target = int(cue == c_plus_eff)

            if self.shuffled_reward:
                u = _hash_uniform_int(ss, trial_idx, 53, 100000) / 100000.0
                rewarded = bool(u < float(self.base_reward_prob))
            else:
                rewarded = bool(cue == c_plus_base)

        s1_s, s1_e, s2_s, s2_e = self.sequence_window_ticks()
        in_seq_c1 = bool(mode_eff == "sequence" and s1_s <= t_rel < s1_e)
        in_seq_c2 = bool(mode_eff == "sequence" and s2_s <= t_rel < s2_e)
        if mode_eff == "sequence":
            in_cue = bool(in_seq_c1 or in_seq_c2)
        else:
            in_cue = bool(self.cue_start_ticks <= t_rel < self.cue_end_ticks)
        in_reward = bool(self.out_start_ticks <= t_rel < self.out_end_ticks)
        in_ro = bool(self.ro_start_ticks <= t_rel < self.ro_end_ticks)
        in_anticip = bool(self.anticip_start_ticks <= t_rel < self.anticip_end_ticks)
        if mode_eff == "sequence":
            if in_cue:
                t_phase = "cue"
            elif in_reward:
                t_phase = "outcome"
            elif s1_s <= t_rel < self.out_start_ticks:
                t_phase = "delay"
            else:
                t_phase = "intertrial"
        else:
            if in_cue:
                t_phase = "cue"
            elif in_reward:
                t_phase = "outcome"
            elif self.cue_end_ticks <= t_rel < self.out_start_ticks:
                t_phase = "delay"
            else:
                t_phase = "intertrial"

        return {
            "trial_index": int(trial_idx),
            "t_rel_ticks": int(t_rel),
            "cue": int(cue),
            "cue_set": int(cue_set_used),
            "c_plus": int(c_plus_eff),
            "y_target": int(y_target),
            "rewarded": bool(rewarded),
            "in_cue": in_cue,
            "in_reward": in_reward,
            "in_ro": in_ro,
            "in_anticip": in_anticip,
            "anticip_active": in_anticip,
            "task_phase": t_phase,
            "c1": int(c1),
            "c2": int(c2),
            "seq_class": int(2 * c1 + c2 if mode_eff == "sequence" else 0),
            "mode_used": str(mode_eff),
            "in_seq_c1": bool(in_seq_c1),
            "in_seq_c2": bool(in_seq_c2),
        }

    def trial_rewarded(self, trial_idx: int, stream_seed: int | None = None) -> bool:
        ss = self.stream_seed if stream_seed is None else int(stream_seed)
        return bool(self.trial_info_at_tick(int(trial_idx) * self.period_ticks + int(self.phase_origin_tick) + 1, stream_seed=ss)["rewarded"])

    def trial_end_tick(self, trial_idx: int) -> int:
        return int(self.phase_origin_tick) + (int(trial_idx) + 1) * int(self.period_ticks)

    @property
    def task_phase(self) -> str:
        return str(self.trial_info_at_tick(self._last_engine_tick)["task_phase"]) if hasattr(self, "_last_engine_tick") else "intertrial"

    # ------------------------------------------------------------------ engine hook

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        st = engine.state
        B = int(engine.B)
        dev = engine.device
        dtype = engine.dtype
        self._last_engine_tick = int(engine.tick)
        if self._sens_buf is None or tuple(self._sens_buf.shape) != (B, self.N) or self._sens_buf.device != dev or self._sens_buf.dtype != dtype:
            self._sens_buf = torch.zeros((B, self.N), device=dev, dtype=dtype)
        sens = self._sens_buf
        sens.zero_()
        m_vals = torch.zeros(B, device=dev, dtype=dtype)

        mode_eff = str(self.probe_mode_override) if self.probe_mode_override is not None else str(self.mode)
        if self.drive_enabled and mode_eff != "none":
            for b in range(B):
                inf = self.trial_info_at_tick(int(engine.tick))
                if mode_eff == "sequence":
                    cs_used = int(inf["cue_set"])
                    if inf["in_seq_c1"]:
                        sens[b].index_fill_(0, self._patch_tensors[cs_used][int(inf["c1"])], float(self.cue_amplitude))
                    if inf["in_seq_c2"]:
                        sens[b].index_fill_(0, self._patch_tensors[cs_used][int(inf["c2"])], float(self.cue_amplitude))
                elif inf["in_cue"]:
                    pt = self._patch_tensors[inf["cue_set"]][inf["cue"]]
                    sens[b].index_fill_(0, pt, float(self.cue_amplitude))
                if self.readout_tonic_conductance != 0.0:
                    if self._tonic_vals is None or self._tonic_cached_val != float(self.readout_tonic_conductance):
                        self._tonic_vals = torch.full(
                            (int(self.readout_tensor.numel()),), float(self.readout_tonic_conductance), device=dev, dtype=dtype
                        )
                        self._tonic_cached_val = float(self.readout_tonic_conductance)
                    sens[b].index_add_(0, self.readout_tensor, self._tonic_vals)
                if inf["in_reward"]:
                    m_vals[b] = float(self.reward_amplitude) if inf["rewarded"] else float(self.m_env_unrewarded_amplitude)

        if self.manual_m_ticks > 0:
            m_vals.fill_(float(self.manual_m_val))
            self.manual_m_ticks -= 1

        st.m_env = m_vals
        self.m_local_inject = None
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
        target_low_rate_hz: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if target_high_prob is None:
            hz = float(self.cfg_t.__dict__.get("target_high_rate_hz", 8.0) if target_high_rate_hz is None else target_high_rate_hz)
            prob = hz * self.dt_ms / 1000.0
        else:
            prob = float(target_high_prob)
        low_prob = float(target_low_rate_hz) * self.dt_ms / 1000.0
        target = torch.zeros((int(T), int(B)), dtype=torch.float32)
        m_env = torch.zeros((int(T), int(B)), dtype=torch.float32)
        for b in range(int(B)):
            for i in range(int(T)):
                t = int(start_tick) + i
                inf = self.trial_info_at_tick(t)
                if inf["in_anticip"]:
                    target[i, b] = prob if inf["y_target"] == 1 else low_prob
                if inf["in_reward"]:
                    m_env[i, b] = float(self.reward_amplitude) if inf["rewarded"] else float(self.m_env_unrewarded_amplitude)
        if device is not None or dtype is not None:
            target = target.to(device=device, dtype=dtype)
            m_env = m_env.to(device=device, dtype=dtype)
        return target, m_env

    # ------------------------------------------------------------------ state / clone

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "anticip_start_fraction": float(self.anticip_start_fraction),
            "drive_enabled": bool(self.drive_enabled),
            "stream_seed": int(self.stream_seed),
            "subset_seed": int(self.subset_seed),
            "contingency_seed": int(self.contingency_seed),
            "phase_origin_tick": int(self.phase_origin_tick),
            "reversible": bool(self.reversible),
            "shuffled_reward": bool(self.shuffled_reward),
            "base_reward_prob": float(self.base_reward_prob),
            "block_trials": int(self.block_trials),
            "extra_reward_delay_ms": float(self.extra_reward_delay_ms),
            "cue_amplitude": float(self.cue_amplitude),
            "readout_tonic_conductance": float(self.readout_tonic_conductance),
            "reward_amplitude": float(self.reward_amplitude),
            "m_env_unrewarded_amplitude": float(self.m_env_unrewarded_amplitude),
            "cue_set": int(self.cue_set),
            "secondary_cue_set": self.secondary_cue_set if self.secondary_cue_set is None else int(self.secondary_cue_set),
            "secondary_cue_prob": float(self.secondary_cue_prob),
            "secondary_c_plus": int(self.secondary_c_plus),
            "source_localization_c_plus": int(self.source_localization_c_plus),
            "probe_c_plus_override": None if self.probe_c_plus_override is None else int(self.probe_c_plus_override),
            "probe_cue_set_override": None if self.probe_cue_set_override is None else int(self.probe_cue_set_override),
            "c_plus_stage_override": None if self.c_plus_stage_override is None else int(self.c_plus_stage_override),
            "probe_mode_override": None if self.probe_mode_override is None else str(self.probe_mode_override),
            "seq_cue_set": int(self.seq_cue_set),
            "seq_inter_gap_ms": float(self.seq_inter_gap_ms),
            "manual_m_val": float(self.manual_m_val),
            "manual_m_ticks": int(self.manual_m_ticks),
            "cfg_task_3d": asdict(self.cfg_t),
            "populations": {
                "patch_ids": [[list(p[0]), list(p[1])] for p in self.patch_ids],
                "readout_ids": [int(x) for x in np.asarray(self.readout_ids).tolist()],
                "readout_ids_alt": [int(x) for x in np.asarray(self.readout_ids_alt).tolist()],
            },
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        cfg_dict = {k: v for k, v in sd["cfg_task_3d"].items() if k in Task3DConfig.__dataclass_fields__}
        self.cfg_t = Task3DConfig(**cfg_dict)
        self.anticip_start_fraction = float(sd.get("anticip_start_fraction", self.cfg_t.anticip_start_fraction))
        self.cfg_t.anticip_start_fraction = self.anticip_start_fraction
        self.mode = str(sd["mode"])
        self.drive_enabled = bool(sd["drive_enabled"])
        self.stream_seed = int(sd["stream_seed"])
        self.subset_seed = int(sd["subset_seed"])
        self.contingency_seed = int(sd["contingency_seed"])
        self.phase_origin_tick = int(sd["phase_origin_tick"])
        self.reversible = bool(sd["reversible"])
        self.shuffled_reward = bool(sd["shuffled_reward"])
        self.base_reward_prob = float(sd["base_reward_prob"])
        self.block_trials = int(sd["block_trials"])
        self.extra_reward_delay_ms = float(sd.get("extra_reward_delay_ms", 0.0))
        self.cue_amplitude = float(sd["cue_amplitude"])
        self.readout_tonic_conductance = float(sd["readout_tonic_conductance"])
        self.reward_amplitude = float(sd["reward_amplitude"])
        self.m_env_unrewarded_amplitude = float(sd["m_env_unrewarded_amplitude"])
        self.cue_set = int(sd.get("cue_set", 0))
        self.secondary_cue_set = None if sd.get("secondary_cue_set") is None else int(sd["secondary_cue_set"])
        self.secondary_cue_prob = float(sd.get("secondary_cue_prob", 0.0))
        self.secondary_c_plus = int(sd.get("secondary_c_plus", 1))
        self.source_localization_c_plus = int(sd.get("source_localization_c_plus", 1))
        self.probe_c_plus_override = None if sd.get("probe_c_plus_override") is None else int(sd["probe_c_plus_override"])
        self.probe_cue_set_override = None if sd.get("probe_cue_set_override") is None else int(sd["probe_cue_set_override"])
        self.c_plus_stage_override = None if sd.get("c_plus_stage_override") is None else int(sd["c_plus_stage_override"])
        self.probe_mode_override = None if sd.get("probe_mode_override") is None else str(sd["probe_mode_override"])
        self.seq_cue_set = int(sd.get("seq_cue_set", 3))
        self.seq_inter_gap_ms = float(sd.get("seq_inter_gap_ms", 5.0))
        self.manual_m_val = float(sd.get("manual_m_val", 0.0))
        self.manual_m_ticks = int(sd.get("manual_m_ticks", 0))

        pop = sd["populations"]
        self.patch_ids = [[list(map(int, p[0])), list(map(int, p[1]))] for p in pop["patch_ids"]]
        self.readout_ids = np.asarray(pop["readout_ids"], dtype=np.int64)
        self.readout_ids_alt = np.asarray(pop["readout_ids_alt"], dtype=np.int64)
        self.sensory_ids = np.stack(
            [np.asarray(self.patch_ids[0][0], dtype=np.int64), np.asarray(self.patch_ids[0][1], dtype=np.int64)], axis=0
        )
        self._compute_schedule()
        self._rebuild_tensors(self._positions.device)

    def clone(self) -> "RegionalCurriculumTask":
        t = RegionalCurriculumTask.__new__(RegionalCurriculumTask)
        t.__dict__.update(self.__dict__.copy())
        t.cfg_t = Task3DConfig(**asdict(self.cfg_t))
        t.patch_ids = [[list(p[0]), list(p[1])] for p in self.patch_ids]
        t.readout_ids = np.asarray(self.readout_ids, dtype=np.int64).copy()
        t.readout_ids_alt = np.asarray(self.readout_ids_alt, dtype=np.int64).copy()
        t.sensory_ids = self.sensory_ids.copy()
        t.m_local_inject = None
        t._rebuild_tensors(self._positions.device)
        return t

    def set_mode(self, mode: str, engine: Any | None = None) -> None:
        m = str(mode)
        if m not in TASK_MODES:
            raise ValueError(f"unknown regional task mode {m!r}; expected one of {TASK_MODES}")
        if m == "none":
            self.mode = "none"
            self.drive_enabled = False
            self.manual_m_ticks = 0
            if engine is not None:
                engine.state.m_env.zero_()
        else:
            self.mode = "cue_response" if m == "delayed_reward_cue" else m
            self.drive_enabled = True
            if m == "source_localization":
                self.cue_set = 0
            if m == "sequence":
                self.cue_set = int(self.seq_cue_set)
            if engine is not None:
                self.phase_origin_tick = int(engine.tick)
