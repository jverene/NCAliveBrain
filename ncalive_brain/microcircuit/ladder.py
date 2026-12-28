"""Minimal plasticity ladder (P0-P3) on the fixed microcircuit plant and LocalRuleInterface.

Rungs (all use MicrocircuitEngine, step_plant_physics, exact lazy plasticity, Dale's law, and
unchanged LocalRuleInterface subclasses A / E-strict LearnedRule):
- P0: one excitatory synapse P(0)->Q(1), immediate reward (reward_delay_ms = 0).
- P1: one excitatory synapse P(0)->Q(1), delayed reward (reward_delay_ms > 0).
- P2: four excitatory synapses onto one post neuron Q(4): two cue-driven pre pathways P_0(0)->Q,
  P_1(1)->Q and two tonically driven cue-uncorrelated pre pathways U_0(2)->Q, U_1(3)->Q.
  Tests selectivity (only cue-relevant synapse changes appropriately; tonically active irrelevant
  synapses remain comparatively unaffected despite having pre activity).
- P3: minimal recurrent circuit N=6 (P_0, P_1 cue pre inputs -> H_0, H_1 recurrent excitatory pair
  H_0<->H_1 -> readout Q and inhibitory G with feedback inhibition G->H). No direct P->Q edges, so
  Q readout requires hidden recurrent dynamics. Also provides strictly feedforward-cut control
  topology `P3_ff` (P->H->Q plus constant externally driven tonic G->H inhibition, no paths from
  H back to H/G) for L0 recurrence-dependence context.

External sensory/modulatory drive enters ONLY via task.prepare_tick (sensory AMPA conductance +
state.m_env modulator scalar). M_env never enters membrane conductance. No runtime backprop or
decoder writes into synapses.
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import fit_eval_ridge, summary_stats
from ncalive_brain.microcircuit.interventions import set_modulator_gain
from ncalive_brain.microcircuit.state import Topology
from ncalive_brain.microcircuit.tasks import _hash_uniform_int, ridge_sanity_check, seed_for_c_plus
from ncalive_brain.rng import RngBundle

LOW_CONV_LABEL = "low-convergence / anecdotal — weak evidence for constraint-driven generality"
CANONICAL_ABC_LABEL = "distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"
EMERGENCE_CEILING_SENTENCE = (
    "Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of "
    "functionally optimized artificial networks."
)

LADDER_RUNG_NAMES = ("P0", "P1", "P2", "P3")


def _pheno_dict(is_exc: np.ndarray, c_pv_indices: tuple[int, ...] = ()) -> dict[str, np.ndarray]:
    n = int(is_exc.shape[0])
    is_exc = np.asarray(is_exc, dtype=np.float64)
    is_gaba = 1.0 - is_exc
    c_pv = np.zeros(n, dtype=np.float64)
    for i in c_pv_indices:
        c_pv[int(i)] = 1.0
    c_5ht = np.clip(is_gaba - c_pv, 0.0, 1.0)
    return {
        "is_exc": is_exc,
        "is_gaba": is_gaba,
        "c_PV": c_pv,
        "c_SST": np.zeros(n, dtype=np.float64),
        "c_5HT3aR": c_5ht,
        "vip_expr": np.zeros(n, dtype=np.float64),
        "layer_idx": np.zeros(n, dtype=np.int64),
        "pop8_idx": np.where(is_exc > 0.5, 0, 1).astype(np.int64),
    }


def build_ladder_topology(rung: str, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> Topology:
    """Deterministic explicit topology for a rung (shared across seeds/batch elements)."""
    dev = torch.device(device)
    r = str(rung)
    if r in ("P0", "P1"):
        pos = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], dtype=np.float64)
        pairs = [(0, 1)]
        delays = [2]
        lens = [100.0]
        src_exc = [1.0]
        pheno = _pheno_dict(np.array([1.0, 1.0]))
    elif r == "P2":
        pos = np.array(
            [[0.0, 0.0, 0.0], [0.0, 120.0, 0.0], [120.0, -120.0, 0.0], [120.0, 120.0, 0.0], [300.0, 0.0, 0.0]],
            dtype=np.float64,
        )
        pairs = [(0, 4), (1, 4), (2, 4), (3, 4)]
        delays = [2, 2, 2, 2]
        lens = [300.0, 290.0, 290.0, 300.0]
        src_exc = [1.0, 1.0, 1.0, 1.0]
        pheno = _pheno_dict(np.array([1.0, 1.0, 1.0, 1.0, 1.0]))
    elif r in ("P3", "P3_ff"):
        pos = np.array(
            [
                [0.0, -50.0, 0.0],
                [0.0, 50.0, 0.0],
                [120.0, -40.0, 0.0],
                [120.0, 40.0, 0.0],
                [260.0, 0.0, 0.0],
                [180.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        if r == "P3":
            pairs = [(0, 2), (1, 3), (2, 3), (3, 2), (2, 4), (3, 4), (2, 5), (3, 5), (5, 2), (5, 3)]
            delays = [2, 2, 2, 2, 2, 2, 2, 2, 1, 1]
        else:
            # Strictly feedforward P->H->Q with tonic external drive on G and tonic G->H inhibition.
            pairs = [(0, 2), (1, 3), (2, 4), (3, 4), (5, 2), (5, 3)]
            delays = [2, 2, 2, 2, 1, 1]
        lens = [float(np.linalg.norm(pos[s] - pos[d])) for (s, d) in pairs]
        src_exc = [1.0 if s != 5 else 0.0 for (s, _d) in pairs]
        pheno = _pheno_dict(np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]), c_pv_indices=(5,))
    else:
        raise ValueError(f"unknown ladder topology rung {rung!r}")

    src = np.array([p[0] for p in pairs], dtype=np.int64)
    dst = np.array([p[1] for p in pairs], dtype=np.int64)
    return Topology.from_arrays(
        pos, src, dst, np.array(delays, dtype=np.int64), np.array(lens, dtype=np.float64),
        np.array(src_exc, dtype=np.float64), pheno, dev, dtype,
    )


def ladder_cell_roles(rung: str) -> dict[str, Any]:
    r = str(rung)
    if r in ("P0", "P1"):
        return {
            "pre_ids": [0], "cue_pre_ids": [[0], []], "cue0_pre_ids": [0], "uncorr_pre_ids": [],
            "hidden_ids": [], "readout_ids": [1], "readout_mask_idx": 1, "inh_ids": [],
            "edge_role_by_pair": {(0, 1): "synapse_0"},
        }
    if r == "P2":
        return {
            "pre_ids": [0, 1, 2, 3], "cue_pre_ids": [[0], [1]], "cue0_pre_ids": [0], "uncorr_pre_ids": [2, 3],
            "hidden_ids": [], "readout_ids": [4], "readout_mask_idx": 4, "inh_ids": [],
            "edge_role_by_pair": {(0, 4): "cue0_syn", (1, 4): "cue1_syn", (2, 4): "uncorr0_syn", (3, 4): "uncorr1_syn"},
        }
    if r in ("P3", "P3_ff"):
        return {
            "pre_ids": [0, 1], "cue_pre_ids": [[0], [1]], "cue0_pre_ids": [0], "uncorr_pre_ids": [],
            "hidden_ids": [2, 3], "readout_ids": [4], "readout_mask_idx": 4, "inh_ids": [5],
            "edge_role_by_pair": {
                (0, 2): "sens0_syn", (1, 3): "sens1_syn", (2, 3): "rec_0to1", (3, 2): "rec_1to0",
                (2, 4): "read_0", (3, 4): "read_1", (2, 5): "toG_0", (3, 5): "toG_1",
                (5, 2): "inh_0", (5, 3): "inh_1",
            },
        }
    raise ValueError(f"unknown rung {rung!r}")


def topology_sha256(topo: Topology) -> str:
    import hashlib
    h = hashlib.sha256()
    for arr in (topo.positions.numpy(), topo.edge_src.numpy(), topo.edge_dst.numpy(), topo.edge_delay.numpy()):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def ladder_edge_roles_for_topo(rung: str, topo: Topology) -> list[str]:
    m = ladder_cell_roles(rung)["edge_role_by_pair"]
    roles = []
    for s, d in zip(topo.edge_src.tolist(), topo.edge_dst.tolist()):
        key = (int(s), int(d))
        if key not in m:
            raise ValueError(f"edge {(s, d)} not found in edge_role_by_pair for rung {rung}")
        roles.append(m[key])
    return roles


class LadderTask:
    """Deterministic schedule task for P0-P3 with common pre-outcome readout window and M_env pulses."""

    def __init__(
        self,
        cfg_task: Any,
        dt_ms: float,
        rung: str,
        positions: torch.Tensor | None = None,
        is_exc: torch.Tensor | None = None,
        stream_seed: int = 1000,
        subset_seed: int = 2000,
        phase_origin_tick: int = 0,
        reversible: bool | None = None,
        shuffled_reward: bool | None = None,
        base_reward_prob: float | None = None,
        block_trials: int | None = None,
        readout_tonic_conductance: float | None = None,
        stream_seeds: list[int] | None = None,
        contingency_seeds: list[int] | None = None,
        contingency_seed: int | None = None,
    ):
        self.cfg = cfg_task
        self.dt_ms = float(dt_ms)
        self.rung = str(rung)
        self.roles = ladder_cell_roles(self.rung)
        self.name = f"ladder_{self.rung}"
        self.N = 6 if self.rung in ("P3", "P3_ff") else (5 if self.rung == "P2" else 2)
        self.stream_seed = int(stream_seed)
        self.subset_seed = int(subset_seed)
        self.phase_origin_tick = int(phase_origin_tick)
        self.reversible = bool(False if reversible is None else reversible)
        self.shuffled_reward = bool(cfg_task.shuffled_reward if shuffled_reward is None else shuffled_reward)
        self.base_reward_prob = float(cfg_task.base_reward_prob if base_reward_prob is None else base_reward_prob)
        self.block_trials = int(cfg_task.block_trials if block_trials is None else block_trials)
        self.readout_tonic_conductance = float(
            cfg_task.readout_tonic_conductance if readout_tonic_conductance is None else readout_tonic_conductance
        )
        self.extra_reward_delay_ms = float(cfg_task.extra_reward_delay_ms)
        self.contingency_seed = int(contingency_seed) if contingency_seed is not None else (
            int(cfg_task.contingency_seed) if int(cfg_task.contingency_seed) >= 0 else 4242
        )
        self.stream_seeds = [int(s) for s in stream_seeds] if stream_seeds is not None else None
        self.contingency_seeds = [int(s) for s in contingency_seeds] if contingency_seeds is not None else None
        if self.stream_seeds is not None and self.contingency_seeds is not None and len(self.stream_seeds) != len(self.contingency_seeds):
            raise ValueError("stream_seeds and contingency_seeds lengths differ")

        params = dict(cfg_task.params or {})
        self.fixed_c_plus = params.get("fixed_c_plus", 0)
        self.u_tonic_amp = float(params.get("u_tonic_amp", 0.0))
        self.g_tonic_amp = float(params.get("g_tonic_amp", 0.0))
        self.ro_start_ms = float(params.get("ro_start_ms", cfg_task.sensory_delay_ms + 0.5 * cfg_task.cue_duration_ms))
        self.ro_end_ms = float(params.get("ro_end_ms", cfg_task.sensory_delay_ms + cfg_task.cue_duration_ms))
        self.m_local_inject: torch.Tensor | None = None
        self._positions = positions
        self._is_exc = is_exc
        self._compute_schedule()
        self._init_population_tensors()
        self._rebuild_sens_template()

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
        self.ro_start_ticks = int(round(self.ro_start_ms / dt))
        self.ro_end_ticks = int(round(self.ro_end_ms / dt))
        self.anticip_start_ticks = self.ro_start_ticks
        if self.out_start_ticks < self.cue_end_ticks or self.out_end_ticks > self.period_ticks:
            raise ValueError(
                f"ladder task phases invalid: cue_end={self.cue_end_ticks}, out_start={self.out_start_ticks}, "
                f"out_end={self.out_end_ticks}, period={self.period_ticks}"
            )
        if not (0 <= self.ro_start_ticks < self.ro_end_ticks <= self.out_start_ticks):
            raise ValueError(
                f"readout window [{self.ro_start_ticks}, {self.ro_end_ticks}) must be non-empty and <= out_start {self.out_start_ticks}"
            )

    def _init_population_tensors(self) -> None:
        self.readout_ids = np.asarray(self.roles["readout_ids"], dtype=np.int64)
        self.readout_tensor = torch.tensor(self.readout_ids, dtype=torch.long)
        self.readout_mask = torch.zeros(self.N, dtype=torch.bool)
        self.readout_mask[self.readout_tensor] = True
        sids = self.roles["cue_pre_ids"]
        flat_sids = [int(i) for sub in sids for i in sub]
        self.sensory_ids = np.asarray(flat_sids, dtype=np.int64)
        self.sensory_cue_idx = torch.tensor([0] * len(sids[0]) + [1] * len(sids[1]), dtype=torch.long)
        self.sensory_tensor = torch.tensor(flat_sids, dtype=torch.long)
        self.sensory_mask = torch.zeros(self.N, dtype=torch.bool)
        self.sensory_mask[self.sensory_tensor] = True
        self.cue_drive_pre_ids = [
            torch.tensor(ids, dtype=torch.long) for ids in self.roles["cue_pre_ids"]
        ]
        self.uncorr_pre_tensor = torch.tensor(self.roles["uncorr_pre_ids"], dtype=torch.long)
        self.q_index = int(self.roles["readout_mask_idx"])
        self.inh_index = int(self.roles["inh_ids"][0]) if self.roles["inh_ids"] else None

    def _rebuild_sens_template(self) -> None:
        arr = np.zeros((2, self.period_ticks, self.N), dtype=np.float32)
        ca = float(self.cfg.cue_amplitude)
        cs, ce = self.cue_start_ticks, self.cue_end_ticks
        for cue in (0, 1):
            if ce > cs:
                ids = np.asarray(self.roles["cue_pre_ids"][cue], dtype=np.int64)
                if ids.size > 0:
                    arr[cue, cs:ce][:, ids] = ca
        for cid in self.roles["uncorr_pre_ids"]:
            arr[:, :, int(cid)] += self.u_tonic_amp
        if self.g_tonic_amp != 0.0 and self.inh_index is not None:
            arr[:, :, self.inh_index] += self.g_tonic_amp
        if self.readout_tonic_conductance != 0.0:
            arr[:, :, self.readout_ids] += self.readout_tonic_conductance
        self._sens_template_np = arr

    def delay_reward(self, extra_delay_ms: float) -> None:
        old = self.extra_reward_delay_ms
        self.extra_reward_delay_ms = float(extra_delay_ms)
        try:
            self._compute_schedule()
            self._rebuild_sens_template()
        except ValueError:
            self.extra_reward_delay_ms = old
            self._compute_schedule()
            self._rebuild_sens_template()
            raise

    def cue_at_trial(self, trial_idx: int, stream_seed: int | None = None) -> int:
        ss = self.stream_seed if stream_seed is None else int(stream_seed)
        return _hash_uniform_int(ss, int(trial_idx), 17, 2)

    def rewarded_cue_in_block(self, block_idx: int, contingency_seed: int | None = None) -> int:
        if self.fixed_c_plus is not None:
            return int(self.fixed_c_plus)
        cs = self.contingency_seed if contingency_seed is None else int(contingency_seed)
        base_c_plus = _hash_uniform_int(cs, 0, 31, 2)
        if not self.reversible:
            return base_c_plus
        return base_c_plus ^ (int(block_idx) & 1)

    def trial_rewarded(
        self, trial_idx: int, stream_seed: int | None = None, contingency_seed: int | None = None
    ) -> bool:
        ss = self.stream_seed if stream_seed is None else int(stream_seed)
        if self.shuffled_reward:
            u = _hash_uniform_int(ss, int(trial_idx), 53, 100000) / 100000.0
            return u < self.base_reward_prob
        c_plus = self.rewarded_cue_in_block(int(trial_idx) // max(1, self.block_trials), contingency_seed=contingency_seed)
        return self.cue_at_trial(trial_idx, stream_seed=ss) == c_plus

    def trial_info_at_tick(self, tick: int, stream_seed: int | None = None, contingency_seed: int | None = None) -> dict[str, Any]:
        t_local = int(tick) - self.phase_origin_tick
        trial_idx = t_local // self.period_ticks
        t_rel = t_local % self.period_ticks
        cue = self.cue_at_trial(trial_idx, stream_seed=stream_seed)
        c_plus = self.rewarded_cue_in_block(trial_idx // max(1, self.block_trials), contingency_seed=contingency_seed)
        reward = self.trial_rewarded(trial_idx, stream_seed=stream_seed, contingency_seed=contingency_seed)
        return {
            "trial_index": int(trial_idx),
            "t_rel_ticks": int(t_rel),
            "cue": int(cue),
            "c_plus": int(c_plus),
            "y_target": int(cue == c_plus),
            "rewarded": bool(reward),
            "in_cue": bool(self.cue_start_ticks <= t_rel < self.cue_end_ticks),
            "in_reward": bool(self.out_start_ticks <= t_rel < self.out_end_ticks),
            "in_readout": bool(self.ro_start_ticks <= t_rel < self.ro_end_ticks),
        }

    def _ss_cs_for_b(self, b: int) -> tuple[int, int]:
        ss = self.stream_seeds[b] if self.stream_seeds is not None else self.stream_seed
        cs = self.contingency_seeds[b] if self.contingency_seeds is not None else self.contingency_seed
        return int(ss), int(cs)

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        B = engine.B
        dev = engine.device
        dtype = engine.dtype
        t_local = int(engine.tick) - self.phase_origin_tick
        trial_idx = t_local // self.period_ticks
        t_rel = t_local % self.period_ticks

        ss_arr = self.stream_seeds if self.stream_seeds is not None else [self.stream_seed] * B
        cues = np.array([self.cue_at_trial(trial_idx, stream_seed=int(ss_arr[b])) for b in range(B)], dtype=np.int64)
        sens = torch.from_numpy(self._sens_template_np[cues, t_rel].copy()).to(device=dev, dtype=dtype)

        m_np = np.zeros(B, dtype=np.float32)
        if self.out_start_ticks <= t_rel < self.out_end_ticks:
            ram = float(self.cfg.reward_amplitude)
            uam = float(self.cfg.m_env_unrewarded_amplitude)
            cp_seeds = self.contingency_seeds if self.contingency_seeds is not None else None
            for b in range(B):
                cs_b = int(cp_seeds[b]) if cp_seeds is not None else int(self.contingency_seed)
                if self.shuffled_reward:
                    u = _hash_uniform_int(int(ss_arr[b]), trial_idx, 53, 100000) / 100000.0
                    rew = u < self.base_reward_prob
                else:
                    cp = self.rewarded_cue_in_block(trial_idx // max(1, self.block_trials), contingency_seed=cs_b)
                    rew = bool(cues[b] == cp)
                m_np[b] = ram if rew else uam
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
        """Segment target (Hz) and segment bin_ids [T] for readout window on trials >= first_scored_trial."""
        offsets = np.arange(int(T), dtype=np.int64)
        ticks = int(start_tick) + offsets - int(self.phase_origin_tick)
        rel = np.mod(ticks, self.period_ticks)
        trial_idx = np.floor_divide(ticks, self.period_ticks)
        in_ro = (rel >= self.ro_start_ticks) & (rel < self.ro_end_ticks) & (trial_idx >= int(first_scored_trial))
        min_seg = int(first_scored_trial)
        seg_num = np.where(in_ro, trial_idx - min_seg, -1).astype(np.int64)

        tgt_cols = []
        for b in range(int(B)):
            ss, cs = self._ss_cs_for_b(b)
            vals = np.zeros(int(T), dtype=np.float64)
            uniq_trials = np.unique(trial_idx[in_ro]) if np.any(in_ro) else np.array([], dtype=np.int64)
            y_map: dict[int, float] = {}
            for k in uniq_trials:
                k_i = int(k)
                c = self.cue_at_trial(k_i, stream_seed=ss)
                cp = self.rewarded_cue_in_block(k_i // max(1, self.block_trials), contingency_seed=cs)
                y_map[k_i] = float(tgt_high_hz if c == cp else tgt_low_hz)
            if y_map and np.any(in_ro):
                vals[in_ro] = np.array([y_map[int(k)] for k in trial_idx[in_ro]], dtype=np.float64)
            tgt_cols.append(vals.astype(np.float32))
        target_hz = torch.from_numpy(np.stack(tgt_cols, axis=1).copy())
        return target_hz, torch.from_numpy(seg_num)

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rung": self.rung,
            "stream_seed": self.stream_seed,
            "subset_seed": self.subset_seed,
            "phase_origin_tick": self.phase_origin_tick,
            "reversible": self.reversible,
            "shuffled_reward": self.shuffled_reward,
            "base_reward_prob": self.base_reward_prob,
            "block_trials": self.block_trials,
            "readout_tonic_conductance": self.readout_tonic_conductance,
            "extra_reward_delay_ms": self.extra_reward_delay_ms,
            "contingency_seed": self.contingency_seed,
            "stream_seeds": list(self.stream_seeds) if self.stream_seeds is not None else None,
            "contingency_seeds": list(self.contingency_seeds) if self.contingency_seeds is not None else None,
            "cfg_task": asdict(self.cfg),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        from ncalive_brain.microcircuit.config import TaskConfig
        self.cfg = TaskConfig(**sd["cfg_task"])
        self.stream_seed = int(sd["stream_seed"])
        self.subset_seed = int(sd["subset_seed"])
        self.phase_origin_tick = int(sd["phase_origin_tick"])
        self.reversible = bool(sd["reversible"])
        self.shuffled_reward = bool(sd["shuffled_reward"])
        self.base_reward_prob = float(sd["base_reward_prob"])
        self.block_trials = int(sd["block_trials"])
        self.readout_tonic_conductance = float(sd["readout_tonic_conductance"])
        self.extra_reward_delay_ms = float(sd["extra_reward_delay_ms"])
        self.contingency_seed = int(sd["contingency_seed"])
        self.stream_seeds = list(sd["stream_seeds"]) if sd["stream_seeds"] is not None else None
        self.contingency_seeds = list(sd["contingency_seeds"]) if sd["contingency_seeds"] is not None else None
        params = dict(self.cfg.params or {})
        self.u_tonic_amp = float(params.get("u_tonic_amp", 0.0))
        self.g_tonic_amp = float(params.get("g_tonic_amp", 0.0))
        self.ro_start_ms = float(params.get("ro_start_ms", self.ro_start_ms))
        self.ro_end_ms = float(params.get("ro_end_ms", self.ro_end_ms))
        self.fixed_c_plus = params.get("fixed_c_plus", self.fixed_c_plus)
        self._compute_schedule()
        self._rebuild_sens_template()

    def clone(self) -> "LadderTask":
        t = LadderTask.__new__(LadderTask)
        t.__dict__.update(self.__dict__.copy())
        t.cfg = type(self.cfg)(**asdict(self.cfg))
        t.stream_seeds = list(self.stream_seeds) if self.stream_seeds is not None else None
        t.contingency_seeds = list(self.contingency_seeds) if self.contingency_seeds is not None else None
        t.cue_drive_pre_ids = [x.clone() for x in self.cue_drive_pre_ids]
        t._sens_template_np = self._sens_template_np.copy()
        return t


def build_ladder_cfg_and_rule_task(
    rung: str,
    arm: str,
    seed: int,
    overrides: dict[str, Any],
    task_kwargs: dict[str, Any] | None = None,
    B: int = 1,
    topology: Topology | None = None,
) -> MicrocircuitEngine:
    cfg = MicrocircuitConfig.for_arm(arm, seed=int(seed), overrides=overrides)
    topo = topology if topology is not None else build_ladder_topology(rung)
    eng = MicrocircuitEngine(cfg, B=int(B), device="cpu", dtype=torch.float32, topology=topo)
    tkw = dict(task_kwargs or {})
    tkw.setdefault("stream_seed", int(seed) * 31 + 1000)
    eng.set_task(LadderTask(cfg.task, float(cfg.plant.dt_ms), rung, eng.topo.positions, torch.tensor(eng.topo.phenotype_cell["is_exc"]), **tkw))
    return eng


def balanced_contingency_seeds_ladder(rung: str, B: int, base_seed: int, fixed_c_plus: int | None = None) -> list[int]:
    if fixed_c_plus is not None:
        return [seed_for_c_plus(int(fixed_c_plus), int(base_seed) + 131 * b) for b in range(B)]
    out = []
    for b in range(B):
        target = b % 2
        out.append(seed_for_c_plus(target, int(base_seed) + 131 * b))
    return out


def run_fixed_window_recording(
    engine: MicrocircuitEngine,
    n_trials: int,
    stream_seed: int,
    n_bins: int = 4,
    n_ro_bins: int = 2,
) -> dict[str, Any]:
    """Record pre-outcome bins and readout-window rates on an already non-plastic B=1 engine."""
    if engine.B != 1:
        raise ValueError("run_fixed_window_recording expects B=1")
    if engine.plasticity_enabled:
        raise ValueError("run_fixed_window_recording requires plasticity_enabled=False")
    engine.rule.set_frozen(True)
    task: LadderTask = engine.task
    task.reversible = False
    task.stream_seed = int(stream_seed)
    task.shuffled_reward = False
    task.extra_reward_delay_ms = 0.0
    task._compute_schedule()
    task._rebuild_sens_template()
    task.phase_origin_tick = int(engine.tick)

    period = int(task.period_ticks)
    out_start = int(task.out_start_ticks)
    ro_s, ro_e = int(task.ro_start_ticks), int(task.ro_end_ticks)
    N = int(engine.N)
    dt_s = float(task.dt_ms) / 1000.0
    ro_mask_rel = (np.arange(period) >= ro_s) & (np.arange(period) < ro_e)
    ant_mask_rel = (np.arange(period) >= ro_s) & (np.arange(period) < out_start)
    bin_edges = np.linspace(0, out_start, n_bins + 1).round().astype(np.int64)
    bin_idx_of_rel = np.full(period, -1, dtype=np.int64)
    for j in range(n_bins):
        bin_idx_of_rel[(np.arange(period) >= bin_edges[j]) & (np.arange(period) < bin_edges[j + 1])] = j

    ro_edges = np.linspace(ro_s, ro_e, n_ro_bins + 1).round().astype(np.int64)
    ro_bin_idx_of_rel = np.full(period, -1, dtype=np.int64)
    for j in range(n_ro_bins):
        ro_bin_idx_of_rel[(np.arange(period) >= ro_edges[j]) & (np.arange(period) < ro_edges[j + 1])] = j

    bins = np.zeros((n_trials, n_bins, N), dtype=np.float32)
    ro_bins = np.zeros((n_trials, n_ro_bins, N), dtype=np.float32)
    e_spk_total = 0.0
    q_all_acc = np.zeros(n_trials, dtype=np.float64)
    exc_np = np.asarray(engine.topo.phenotype_cell["is_exc"]) > 0.5
    n_exc = max(1, int(exc_np.sum()))

    y_target = np.zeros(n_trials, dtype=np.int64)
    y_cue = np.zeros(n_trials, dtype=np.int64)
    y_reward = np.zeros(n_trials, dtype=np.int64)
    for j in range(n_trials):
        inf = task.trial_info_at_tick(int(task.phase_origin_tick) + j * period)
        y_target[j] = int(inf["y_target"])
        y_cue[j] = int(inf["cue"])
        y_reward[j] = int(bool(inf["rewarded"]))

    q_ro_acc = np.zeros(n_trials, dtype=np.float64)
    q_ant_acc = np.zeros(n_trials, dtype=np.float64)
    cur_bin = np.zeros((n_bins, N), dtype=np.float64)
    cur_ro_bin = np.zeros((n_ro_bins, N), dtype=np.float64)

    with torch.no_grad():
        for _ in range(n_trials * period):
            t_tick = int(engine.tick)
            tl = t_tick - int(task.phase_origin_tick)
            tr = tl % period
            j = tl // period
            spk = engine.step_one()[0].detach().cpu().numpy().astype(np.float64)
            e_spk_total += float(spk[exc_np].sum())
            q_all_acc[j] += spk[task.q_index]
            bj = int(bin_idx_of_rel[tr])
            if bj >= 0:
                cur_bin[bj] += spk
            rbj = int(ro_bin_idx_of_rel[tr])
            if rbj >= 0:
                cur_ro_bin[rbj] += spk
            if ro_mask_rel[tr]:
                q_ro_acc[j] += spk[task.q_index]
            if ant_mask_rel[tr]:
                q_ant_acc[j] += spk[task.q_index]
            if tr == period - 1:
                bins[j] = cur_bin
                ro_bins[j] = cur_ro_bin
                cur_bin.fill(0.0)
                cur_ro_bin.fill(0.0)

    q_ro_rate = q_ro_acc / (dt_s * (ro_e - ro_s))
    q_ant_rate = q_ant_acc / (dt_s * (out_start - ro_s))
    q_mean_rate = q_all_acc / (period * dt_s)
    r1 = q_ro_rate[y_target == 1]
    r0 = q_ro_rate[y_target == 0]
    a1 = q_ant_rate[y_target == 1]
    a0 = q_ant_rate[y_target == 0]
    total_dur_s = n_trials * period * dt_s
    return {
        "bins": bins,
        "ro_bins": ro_bins,
        "q_index": int(task.q_index),
        "bin_edges": bin_edges.tolist(),
        "ro_bin_edges": ro_edges.tolist(),
        "y_target": y_target,
        "y_cue": y_cue,
        "y_reward": y_reward,
        "q_ro_rate_hz_per_trial": q_ro_rate,
        "q_ro": {
            "c_plus_mean_hz": float(r1.mean()) if r1.size else 0.0,
            "c_minus_mean_hz": float(r0.mean()) if r0.size else 0.0,
            "diff_hz": float(r1.mean() - r0.mean()) if (r1.size and r0.size) else 0.0,
        },
        "q_ant_rate_hz_per_trial": q_ant_rate,
        "q_anticip": {
            "c_plus_mean_hz": float(a1.mean()) if a1.size else 0.0,
            "c_minus_mean_hz": float(a0.mean()) if a0.size else 0.0,
            "diff_hz": float(a1.mean() - a0.mean()) if (a1.size and a0.size) else 0.0,
        },
        "mean_e_rate_hz": float(e_spk_total / max(1, n_exc) / max(1e-9, total_dur_s)),
        "q_mean_rate_hz": float(q_mean_rate.mean()),
        "q_mean_rate_hz_summary": summary_stats(q_mean_rate.tolist()),
        "q_ro_window_ticks": [ro_s, ro_e],
        "stream_seed": int(stream_seed),
        "phase_origin_tick": int(task.phase_origin_tick),
    }


def ladder_feature_views(rec: dict[str, Any]) -> dict[str, np.ndarray]:
    bins = rec["bins"]
    ro_bins = rec["ro_bins"]
    q_idx = int(rec["q_index"])
    return {
        "ro_bins_all": ro_bins.reshape(ro_bins.shape[0], -1),
        "ro_bins_q": ro_bins[:, :, q_idx].reshape(ro_bins.shape[0], -1),
        "preout_bins_all": bins.reshape(bins.shape[0], -1),
        "preout_bins_q": bins[:, :, q_idx].reshape(bins.shape[0], -1),
    }


def probe_ladder_frozen_clone(
    engine: MicrocircuitEngine,
    n_trials: int,
    stream_seed: int = 777,
) -> dict[str, Any]:
    """Branch clone probe: plasticity OFF, f_theta frozen, modulator_gain reset to 1, clean schedule.

    Canonical engine state, weights, tick, RNGs, and task state are left bit-identical.
    """
    cl = engine.clone()
    cl.plasticity_enabled = False
    cl.rule.set_frozen(True)
    cl.modulator_gain = 1.0
    cl.task.shuffled_reward = False
    cl.task.stream_seeds = None
    cl.task.contingency_seeds = None
    out = run_fixed_window_recording(cl, n_trials, int(stream_seed))
    out["q_index"] = int(engine.task.q_index)
    return out


def ladder_ridge_suite(
    fit_rec: dict[str, Any], test_rec: dict[str, Any], alpha: float = 10.0
) -> dict[str, Any]:
    f_fit = ladder_feature_views(fit_rec)
    f_te = ladder_feature_views(test_rec)
    views = {}
    for v in sorted(f_fit):
        views[v] = {
            "target": fit_eval_ridge(f_fit[v], fit_rec["y_target"], f_te[v], test_rec["y_target"], alpha=alpha),
            "cue": fit_eval_ridge(f_fit[v], fit_rec["y_cue"], f_te[v], test_rec["y_cue"], alpha=alpha),
        }
    return views
