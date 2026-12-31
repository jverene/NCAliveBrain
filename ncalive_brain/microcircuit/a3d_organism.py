"""A3DOrganism: one canonical non-reset arm A persistent 3D organism wrapper (B=1).

Wraps `MicrocircuitEngine` (conductance plant, Dale delivery, causal delays, lazy A plasticity)
without touching any byte-pinned module. Owns:
- fixed soma positions and fixed `N` (`positions` never modified by life, rewiring, lesions, or resume);
- fixed-soma `SpatialIndex` (`geometry_version == 1` constant during fixed-soma life, separate from
  synaptic `Topology`; `engine.synapses_revision` increments ONLY on synaptic topology changes);
- auxiliary per-edge arrays `edge_birth_step` and `edge_last_active` (int64 `[E]` on device) kept
  aligned through ONE canonical reassembly permutation (`a3d_topology_edit.reassemble_edges`);
- `rng_struct` (`RngBundle`) dedicated to structural/rewiring draws — never shares background,
  release, or task stream RNGs;
- bounded rotating JSONL logging of every synapse creation, every synapse deletion, and every
  above-threshold weight impulse (`major_weight_ds_threshold` with `abs(ds) > 0`), plus viewer
  `EventBus` summary events and bounded `_pending_created` / `_pending_pruned` deltas;
- full lifetime `state_dict` / `load_state_dict` / `save_checkpoint` / `from_checkpoint` and
  independent `clone_branch` (never mutates canonical organism);
- automatic halt on nonfinite `cell_ch` / `edge_ch` (`diverged=True`, `running=False`,
  `numerical_warning` `cause="non_finite_state"` with `checkpoint_restored=False`) — never silently
  restores a checkpoint and never steps further while `diverged=True`.
"""

from __future__ import annotations

import copy
import math
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import load_checkpoint_file, save_checkpoint_file, cpu_clone_tree
from ncalive_brain.devices import resolve_device, resolve_dtype
from ncalive_brain.microcircuit.a3d_common import CANONICAL_ABC_LABEL
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config
from ncalive_brain.microcircuit.a3d_hashes import canonical_json_sha256, topology_arrays_sha256
from ncalive_brain.microcircuit.a3d_logging import InstrumentedMechanisticRule, RotatingJsonlLogger
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d, build_spatial_index_for_topology
from ncalive_brain.microcircuit.a3d_seeds import (
    A3D_DEFAULT_SCAFFOLD_SEED,
    contingency_seed as a3d_contingency_seed,
    life_stream_seed,
    structural_rng_seed,
)
from ncalive_brain.microcircuit.a3d_task import RegionalCurriculumTask
from ncalive_brain.microcircuit.a3d_topology_edit import reassemble_edges
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.delivery import compute_arriving_pairs
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.state import Topology
from ncalive_brain.rng import RngBundle


CONDITION_FLAGS = {
    "no_learning": (False, False),
    "weight_only": (True, False),
    "weight_plus_structure": (True, True),
}


def condition_name_from_flags(plasticity_enabled: bool, structural_enabled: bool) -> str:
    if not plasticity_enabled and not structural_enabled:
        return "no_learning"
    if plasticity_enabled and not structural_enabled:
        return "weight_only"
    if plasticity_enabled and structural_enabled:
        return "weight_plus_structure"
    return "structural_only_custom"


class A3DOrganism:
    kind = "a3d_organism"
    mechanism_flags_all_false = True

    def __init__(
        self,
        a3d_cfg: A3DConfig | None = None,
        seed: int | None = None,
        mc_cfg: MicrocircuitConfig | None = None,
        topology: Any | None = None,
        topology_meta: dict[str, Any] | None = None,
        condition: str | None = None,
        enable_logging: bool | None = None,
        log_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        major_weight_logging: bool = True,
        speed_steps_per_sec: float = 500.0,
    ):
        self.a3d_cfg = copy.deepcopy(a3d_cfg) if a3d_cfg is not None else A3DConfig()
        self.a3d_cfg.validate()
        self.organism_seed = int(A3D_DEFAULT_SCAFFOLD_SEED if seed is None else int(seed))
        self.mc_cfg = (
            build_mc_config(self.a3d_cfg, organism_seed=self.organism_seed) if mc_cfg is None else copy.deepcopy(mc_cfg)
        )
        self.mc_cfg.validate()
        dev_req = device.type if isinstance(device, torch.device) else (device if device is not None else self.a3d_cfg.runtime.device)
        self.device = resolve_device(str(dev_req), strict=False)
        self.dtype = resolve_dtype(self.mc_cfg.dtype)
        self.dt_ms = float(self.mc_cfg.plant.dt_ms)

        if topology is None:
            topology, topology_meta = build_scaffold_3d(self.a3d_cfg, self.mc_cfg, device=self.device, dtype=self.dtype)
        else:
            topology = topology.to(self.device, self.dtype) if topology.positions.device != self.device else topology

        self.topology_meta = dict(topology_meta or {})
        self.topology_sha256_initial = topology_arrays_sha256(topology)

        self.engine = MicrocircuitEngine(
            self.mc_cfg,
            B=1,
            device=self.device,
            dtype=self.dtype,
            topology=topology,
        )
        self.rule = InstrumentedMechanisticRule(
            self.mc_cfg,
            self.engine.reg,
            major_weight_ds_threshold=float(self.a3d_cfg.structural.major_weight_ds_threshold),
            recording_enabled=bool(major_weight_logging),
        )
        self.engine.rule = self.rule
        self.engine.rule.set_frozen(True)
        self.engine.state.cfg = self.engine.cfg
        self.engine.plasticity_enabled = bool(self.mc_cfg.plasticity.plasticity_enabled)
        self.engine.modulator_gain = 1.0

        s_cfg = self.a3d_cfg.scaffold
        t_cfg = self.a3d_cfg.task
        c_plus_target = int(t_cfg.fixed_plus_cue)
        cs_seed = a3d_contingency_seed(self.organism_seed, target_c_plus=c_plus_target)
        task = RegionalCurriculumTask(
            task_cfg=t_cfg,
            mc_cfg=self.mc_cfg,
            topo=self.engine.topo,
            stream_seed=life_stream_seed(self.organism_seed),
            contingency_seed=cs_seed,
            subset_seed=int(t_cfg.subset_seed),
            reversible=bool(t_cfg.reversible),
            shuffled_reward=bool(t_cfg.shuffled_reward),
            drive_enabled=True,
            mode="cue_response",
        )
        task.phase_origin_tick = int(self.engine.tick)
        self.engine.set_task(task)
        if self.topology_meta.get("population_layout_sha256"):
            task_pop_obj = {
                "patch_ids": task.patch_ids,
                "readout_ids": [int(x) for x in np.asarray(task.readout_ids).tolist()],
                "readout_ids_alt": [int(x) for x in np.asarray(task.readout_ids_alt).tolist()],
            }
            if canonical_json_sha256(task_pop_obj) != self.topology_meta["population_layout_sha256"]:
                raise RuntimeError("task population layout does not match scaffold prior population layout")

        self.N = int(self.engine.N)
        self.n_exc_cells = int(np.sum(np.asarray(self.engine.topo.phenotype_cell["is_exc"], dtype=np.float64) > 0.5))
        self.is_exc_mask = np.asarray(self.engine.topo.phenotype_cell["is_exc"], dtype=np.float64) > 0.5
        self.region_idx_np = np.asarray(self.engine.topo.phenotype_cell["region_idx"], dtype=np.int64)
        self.region_names = list(s_cfg.region_names)

        self.alive_mask = np.ones(self.N, dtype=bool)
        self.silenced_mask = np.zeros(self.N, dtype=bool)
        self.lesioned_cell_mask = np.zeros(self.N, dtype=bool)
        self.spatial = build_spatial_index_for_topology(
            self.engine.topo,
            self.alive_mask,
            float(s_cfg.geometric_sensing_radius_um),
            int(s_cfg.max_geometric_neighbors),
        )

        dev = self.engine.device
        e_now = int(self.engine.E)
        self.edge_birth_step = torch.zeros(e_now, dtype=torch.long, device=dev)
        self.edge_last_active = torch.zeros(e_now, dtype=torch.long, device=dev)
        self.rule.bind_edge_last_active(self.edge_last_active)

        self.rng_struct = RngBundle(structural_rng_seed(self.organism_seed))
        self.structural_operator: Any | None = None
        self._try_attach_default_structural_operator()
        self._structural_enabled = False

        cond = str(condition if condition is not None else self.a3d_cfg.structural.condition_default)
        if cond != "weight_only" or condition is not None:
            self.set_runtime_condition(cond)
        else:
            self._apply_condition_flags("weight_only")

        self._record_major_flag = bool(major_weight_logging)
        self.rule.recording_enabled = bool(self._record_major_flag)

        self._major_flush_interval_ticks = max(1, int(self.a3d_cfg.runtime.major_weight_summary_interval_ticks))
        self.nonfinite_check_interval = max(1, int(self.a3d_cfg.runtime.nonfinite_check_interval_ticks))

        self.logger: RotatingJsonlLogger | None = None
        want_log = bool(self.a3d_cfg.runtime.event_log_enabled if enable_logging is None else enable_logging)
        if want_log:
            ldir = (
                Path(log_dir)
                if log_dir is not None
                else Path(self.a3d_cfg.runtime.event_log_dir) / f"org_s{self.organism_seed}_{uuid.uuid4().hex[:8]}"
            )
            self.logger = RotatingJsonlLogger(
                directory=ldir,
                prefix="synapse_events",
                max_bytes_per_file=int(self.a3d_cfg.runtime.event_log_max_bytes_per_file),
                max_files=int(self.a3d_cfg.runtime.event_log_max_files),
            )

        # Fixed-size viewer / online activity buffers (never grow with lifetime).
        self._rate_alpha = 1.0 - math.exp(-self.dt_ms / 100.0)
        self.rate_ema_hz = np.zeros(self.N, dtype=np.float64)
        self._last_spike_tick = np.full(self.N, -1, dtype=np.int64)
        self._act_ring = np.zeros((120, self.N), dtype=np.float32)
        self._act_ring_ptr = 0
        self._act_ring_count = 0
        self._trace_stride = 5
        self.e_spikes_cum = 0.0
        self.i_spikes_cum = 0.0
        self.e_spikes_since_100ms = 0.0

        self.n_exc_cells_max = self.n_exc_cells
        self._o_ids_np = np.asarray(task.readout_ids, dtype=np.int64)
        self.o_ro_ewma_t1 = 0.0
        self.o_ro_ewma_t0 = 0.0
        self.o_ro_ewma_count = 0
        self._cur_y_target = 0
        self._cur_trial_o_ro_sum = 0.0
        self._cur_trial_o_ant_sum = 0.0
        self.record_life_trial_rates = False
        self.life_trial_o_anticip_rates: list[float] = []
        self.life_trial_y_target: list[int] = []
        self.life_trial_o_ro_rates: list[float] = []
        self.life_trial_active_cells: list[int] = []
        self.life_trial_ro_active_cells: list[int] = []
        self.life_trial_erows: list[int] = []
        self.life_trial_plast_updates: list[int] = []
        self._trial_spk_any = np.zeros(self.N, dtype=bool)
        self._trial_ro_spk_any = np.zeros(self.N, dtype=bool)
        self._trial_erows0 = 0
        self._trial_epupd0 = 0
        self.last_checkpoint_step = 0
        self._win_o_sum_t1 = 0.0
        self._win_n_t1 = 0
        self._win_o_sum_t0 = 0.0
        self._win_n_t0 = 0

        self.synapses_created_total = 0
        self.synapses_pruned_total = 0
        self.cumulative_pruned_by_cause: dict[str, int] = {}
        self.cumulative_born_by_cause: dict[str, int] = {}
        self.last_structural_tick = 0
        self.major_weight_events_total = 0
        self.major_weight_abs_max_total = 0.0

        self._pending_created: list[list[int]] = []
        self._pending_pruned: list[list[int]] = []
        self._pending_created_dropped = 0
        self._pending_pruned_dropped = 0

        self.lesion_cases: list[dict[str, Any]] = []
        self._lesion_next_id = 1

        self.n_episodic_resets = 0
        self.nonfinite_events_total = 0
        self.diverged = False
        self.running = False
        self.speed_steps_per_sec = float(speed_steps_per_sec)
        self.state_epoch = 0
        self.curriculum_extra_state: dict[str, Any] = {}
        self.curriculum_controller: Any | None = None
        self.curriculum_stage_name = "assoc_A"
        self.curriculum_stage_index = 0
        self.curriculum_stage_start_tick = int(self.engine.tick)
        self.curriculum_stage_transitions = 0
        self.curriculum_stage_history: list[dict[str, Any]] = []

        self.checkpoint_count = 0
        self.last_checkpoint_ms = 0.0
        self.created_wall_time = time.time()

    # ------------------------------------------------------------------ basic properties

    @property
    def tick(self) -> int:
        return int(self.engine.tick)

    @property
    def lifetime_step(self) -> int:
        return int(self.engine.tick)

    @property
    def E(self) -> int:
        return int(self.engine.E)

    @property
    def plasticity_enabled(self) -> bool:
        return bool(self.engine.plasticity_enabled)

    @plasticity_enabled.setter
    def plasticity_enabled(self, v: bool) -> None:
        self.engine.plasticity_enabled = bool(v)

    @property
    def structural_enabled(self) -> bool:
        return bool(self._structural_enabled)

    @structural_enabled.setter
    def structural_enabled(self, v: bool) -> None:
        v = bool(v)
        if v and self.structural_operator is None:
            raise ValueError("cannot enable structural rewiring before a structural operator is attached")
        self._structural_enabled = v

    @property
    def condition(self) -> str:
        return condition_name_from_flags(self.plasticity_enabled, self._structural_enabled)

    @property
    def task(self) -> RegionalCurriculumTask:
        return self.engine.task

    def _try_attach_default_structural_operator(self) -> None:
        try:
            from ncalive_brain.microcircuit.a3d_structural import A3DStructuralOperator
        except ImportError:
            self.structural_operator = None
            return
        self.structural_operator = A3DStructuralOperator(self.a3d_cfg.structural)

    def attach_structural_operator(self, op: Any | None) -> None:
        self.structural_operator = op
        if op is not None and hasattr(op, "bind_organism"):
            op.bind_organism(self)

    def _apply_condition_flags(self, condition: str) -> None:
        if condition not in CONDITION_FLAGS:
            raise ValueError(f"unknown runtime condition {condition!r}; expected {sorted(CONDITION_FLAGS)}")
        pl, st = CONDITION_FLAGS[condition]
        if st and self.structural_operator is None:
            raise ValueError(f"condition {condition!r} requires attached structural operator (Step 3)")
        self.engine.plasticity_enabled = bool(pl)
        self._structural_enabled = bool(st)

    def set_runtime_condition(self, condition: str) -> dict[str, Any]:
        old = self.condition
        self._apply_condition_flags(condition)
        new = self.condition
        self.engine.events.emit(
            self.lifetime_step, "control", "set_runtime_condition",
            values={"old_condition": old, "new_condition": new, "plasticity_enabled": self.plasticity_enabled, "structural_enabled": self.structural_enabled},
        )
        return {"condition": new, "plasticity_enabled": self.plasticity_enabled, "structural_enabled": self.structural_enabled}

    def close_logs(self) -> None:
        if self.logger is not None:
            self.logger.close()

    # ------------------------------------------------------------------ life stepping

    def check_nonfinite(self) -> bool:
        with torch.no_grad():
            return bool(
                torch.isfinite(self.engine.state.cell_ch).all().item()
                and torch.isfinite(self.engine.state.edge_ch).all().item()
            )

    def _halt_diverged(self, t_tick: int) -> None:
        self.diverged = True
        self.running = False
        self.nonfinite_events_total += 1
        self.engine.n_nan_events = int(self.engine.n_nan_events) + 1
        self.engine.events.emit(
            int(t_tick),
            "numerical_warning",
            "non_finite_state",
            values={
                "checkpoint_restored": False,
                "halted": True,
                "lifetime_step": int(self.engine.tick),
                "message": "non-finite state detected; organism halted without checkpoint restore",
            },
        )

    def materialize_to_current_tick(self) -> None:
        with torch.no_grad():
            self.engine.state.materialize_all_in_place(t=int(self.engine.tick), explicit_bulk=True)

    def flush_major_weight_events(self, emit_event: bool = True) -> int:
        batches = self.rule.drain_pending_weight_batches()
        if not batches:
            return 0
        n_total = sum(len(b[1]) for b in batches)
        if n_total == 0:
            return 0
        sa0 = np.concatenate([b[2] for b in batches])
        sa1 = np.concatenate([b[3] for b in batches])
        dsa = np.concatenate([b[4] for b in batches])
        sg0 = np.concatenate([b[5] for b in batches])
        sg1 = np.concatenate([b[6] for b in batches])
        dsg = np.concatenate([b[7] for b in batches])
        me = np.concatenate([b[8] for b in batches])
        ticks = np.concatenate([np.full(len(b[1]), int(b[0]), dtype=np.int64) for b in batches])
        ep = np.concatenate([b[1] for b in batches]).astype(np.int64)

        self.major_weight_events_total += int(n_total)
        abs_max = float(max(np.max(np.abs(dsa)) if len(dsa) else 0.0, np.max(np.abs(dsg)) if len(dsg) else 0.0))
        self.major_weight_abs_max_total = max(float(self.major_weight_abs_max_total), abs_max)

        eng = self.engine
        topo = eng.topo
        src_arr = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst_arr = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        sa_np = eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)

        if self.logger is not None and self.logger.enabled:
            ebs_np = self.edge_birth_step.detach().cpu().numpy().astype(np.int64)
            ela_np = self.edge_last_active.detach().cpu().numpy().astype(np.int64)
            src_l = src_arr[ep]
            dst_l = dst_arr[ep]
            r_src = self.region_idx_np[src_l]
            r_dst = self.region_idx_np[dst_l]
            ebs_l = ebs_np[ep]
            ela_l = ela_np[ep]
            mg = float(eng.modulator_gain)
            thr = float(self.rule.major_weight_ds_threshold)
            records = []
            for k in range(n_total):
                records.append(
                    {
                        "event_type": "weight_change",
                        "tick": int(ticks[k]),
                        "lifetime_step": int(ticks[k]),
                        "eid_at_log": int(ep[k]),
                        "src": int(src_l[k]),
                        "dst": int(dst_l[k]),
                        "region_src": int(r_src[k]),
                        "region_dst": int(r_dst[k]),
                        "cause": "mechanistic_A_m_env_impulse",
                        "s_ampa_before": float(sa0[k]),
                        "s_ampa_after": float(sa1[k]),
                        "ds_ampa": float(dsa[k]),
                        "s_gaba_before": float(sg0[k]),
                        "s_gaba_after": float(sg1[k]),
                        "ds_gaba": float(dsg[k]),
                        "m_env": float(me[k]),
                        "modulator_gain": mg,
                        "edge_birth_step": int(ebs_l[k]),
                        "edge_age_ticks": int(ticks[k]) - int(ebs_l[k]),
                        "edge_last_active": int(ela_l[k]),
                        "major_weight_ds_threshold": thr,
                    }
                )
            self.logger.write_records(records)
            self.logger.flush()
            _ = sa_np

        if emit_event:
            sample_e = min(64, n_total)
            pairs_sample = [[int(src_arr[ep[i]]), int(dst_arr[ep[i]])] for i in range(sample_e)]
            eng.events.emit(
                int(eng.tick),
                "weight_change",
                "mechanistic_A_m_env_impulse",
                ids={"count": int(n_total), "edges": pairs_sample},
                values={"threshold": float(self.rule.major_weight_ds_threshold), "ds_abs_max": abs_max},
            )
        return int(n_total)

    def step_ticks(self, n: int, emit_weight_events: bool = False) -> int:
        n = int(n)
        if n <= 0 or self.diverged:
            return 0
        eng = self.engine
        st = eng.state
        t_cfg = self.a3d_cfg.task
        s_cfg = self.a3d_cfg.scaffold
        reg = eng.reg
        v_idx = reg.c_idx("v")
        v_leak = float(self.mc_cfg.plant.v_leak)
        v_theta = float(self.mc_cfg.plant.v_theta)
        inv_dv = 1.0 / max(1e-6, v_theta - v_leak)
        dt_s = self.dt_ms / 1000.0
        rate_inst_scale = 1.0 / max(1e-9, dt_s)
        a_rate = self._rate_alpha
        ro_start = int(self.task.ro_start_ticks)
        ro_end = int(self.task.ro_end_ticks)
        ant_start = int(self.task.anticip_start_ticks)
        ant_end = int(self.task.anticip_end_ticks)
        period = int(self.task.period_ticks)
        origin = int(self.task.phase_origin_tick)
        n_o = max(1, len(self._o_ids_np))
        ro_dur_s = max(1e-9, (ro_end - ro_start) * dt_s)
        ant_dur_s = max(1e-9, (ant_end - ant_start) * dt_s)
        o_ids_np = self._o_ids_np
        exc_mask = self.is_exc_mask
        inh_mask = ~exc_mask
        o_mask_bool = np.zeros(self.N, dtype=bool)
        o_mask_bool[o_ids_np] = True

        done = 0
        pending_weight_ticks = 0
        with torch.no_grad():
            while done < n and not self.diverged:
                t_next = int(eng.tick)
                if (
                    self._structural_enabled
                    and self.structural_operator is not None
                    and t_next > 0
                    and t_next >= int(self.a3d_cfg.structural.start_tick)
                    and (t_next % int(self.a3d_cfg.structural.interval_ticks)) == 0
                ):
                    self.flush_major_weight_events(emit_event=emit_weight_events)
                    self.structural_operator.run_at_tick(self, t_next)

                if self.curriculum_controller is not None and hasattr(self.curriculum_controller, "before_tick"):
                    self.curriculum_controller.before_tick(self, t_next)
                    origin = int(self.task.phase_origin_tick)
                    ro_start = int(self.task.ro_start_ticks)
                    ro_end = int(self.task.ro_end_ticks)
                    ant_start = int(self.task.anticip_start_ticks)
                    ant_end = int(self.task.anticip_end_ticks)
                    period = int(self.task.period_ticks)
                    ro_dur_s = max(1e-9, (ro_end - ro_start) * dt_s)
                    ant_dur_s = max(1e-9, (ant_end - ant_start) * dt_s)

                spk = eng.step_one()[0]
                s_np = spk.detach().cpu().numpy()
                t_now = t_next + 1

                self.e_spikes_cum += float(s_np[exc_mask].sum())
                self.i_spikes_cum += float(s_np[inh_mask].sum())
                self.rate_ema_hz *= (1.0 - a_rate)
                self.rate_ema_hz += (a_rate * rate_inst_scale) * s_np

                spk_mask = s_np > 0.5
                fired = np.nonzero(spk_mask)[0]
                if fired.size:
                    self._last_spike_tick[fired] = t_now

                t_rel = (t_now - 1 - origin) % period
                if t_rel == 0:
                    inf0 = self.task.trial_info_at_tick(t_now - 1)
                    self._cur_y_target = int(inf0["y_target"])
                    self._cur_trial_o_ro_sum = 0.0
                    self._cur_trial_o_ant_sum = 0.0
                    if self.record_life_trial_rates:
                        self._trial_spk_any.fill(False)
                        self._trial_ro_spk_any.fill(False)
                        self._trial_erows0 = int(st.counters.get("edge_rows_materialized", 0))
                        self._trial_epupd0 = int(st.counters.get("edge_plasticity_rows_updated", 0))
                if self.record_life_trial_rates:
                    self._trial_spk_any |= spk_mask
                    if ro_start <= t_rel < ro_end:
                        self._trial_ro_spk_any |= spk_mask
                if (ro_start <= t_rel < ro_end) or (ant_start <= t_rel < ant_end):
                    o_sum_tick = float(s_np[o_ids_np].sum())
                    if ro_start <= t_rel < ro_end:
                        self._cur_trial_o_ro_sum += o_sum_tick
                    if ant_start <= t_rel < ant_end:
                        self._cur_trial_o_ant_sum += o_sum_tick
                if t_rel == period - 1:
                    rate_hz = self._cur_trial_o_ro_sum / max(1e-9, n_o * ro_dur_s)
                    if self.record_life_trial_rates:
                        self.life_trial_o_anticip_rates.append(float(self._cur_trial_o_ant_sum / max(1e-9, n_o * ant_dur_s)))
                        self.life_trial_o_ro_rates.append(float(rate_hz))
                        self.life_trial_y_target.append(int(self._cur_y_target))
                        self.life_trial_active_cells.append(int(np.count_nonzero(self._trial_spk_any)))
                        self.life_trial_ro_active_cells.append(int(np.count_nonzero(self._trial_ro_spk_any)))
                        self.life_trial_erows.append(int(st.counters.get("edge_rows_materialized", 0)) - int(self._trial_erows0))
                        self.life_trial_plast_updates.append(int(st.counters.get("edge_plasticity_rows_updated", 0)) - int(self._trial_epupd0))
                    a_ew = 0.1 if self.o_ro_ewma_count > 0 else 1.0
                    if self._cur_y_target == 1:
                        self.o_ro_ewma_t1 = (1.0 - a_ew) * self.o_ro_ewma_t1 + a_ew * rate_hz
                        self._win_o_sum_t1 += rate_hz
                        self._win_n_t1 += 1
                    else:
                        self.o_ro_ewma_t0 = (1.0 - a_ew) * self.o_ro_ewma_t0 + a_ew * rate_hz
                        self._win_o_sum_t0 += rate_hz
                        self._win_n_t0 += 1
                    self.o_ro_ewma_count += 1

                if (done + 1) % self._trace_stride == 0 or done + 1 == n:
                    v_np = st.cell_ch[0, :, v_idx].detach().cpu().numpy().astype(np.float32)
                    v_norm = np.clip((v_np - v_leak) * inv_dv, -1.0, 2.0) * 0.5
                    act = np.clip(0.6 * v_norm + 0.4 * np.tanh(self.rate_ema_hz / 20.0), -1.0, 1.0).astype(np.float32)
                    self._act_ring[self._act_ring_ptr] = act
                    self._act_ring_ptr = (self._act_ring_ptr + 1) % self._act_ring.shape[0]
                    self._act_ring_count = min(self._act_ring.shape[0], self._act_ring_count + 1)

                if not self.plasticity_enabled and self._structural_enabled:
                    # Keep exact pre-arrival edge_last_active semantics when plasticity is off and rewiring is active.
                    _, e_arr = compute_arriving_pairs(st, tick=t_next)
                    if e_arr.numel() > 0:
                        self.edge_last_active[e_arr] = t_next

                pending_weight_ticks += 1
                if pending_weight_ticks >= self._major_flush_interval_ticks:
                    self.flush_major_weight_events(emit_event=emit_weight_events)
                    pending_weight_ticks = 0

                if t_now % self.nonfinite_check_interval == 0:
                    if not self.check_nonfinite():
                        self._halt_diverged(t_next)
                        done += 1
                        break

                done += 1

        self.flush_major_weight_events(emit_event=emit_weight_events)
        _ = t_cfg, s_cfg, o_mask_bool
        return done

    def snapshot_online_window(self, reset: bool = True) -> dict[str, Any]:
        r1 = self._win_o_sum_t1 / self._win_n_t1 if self._win_n_t1 else 0.0
        r0 = self._win_o_sum_t0 / self._win_n_t0 if self._win_n_t0 else 0.0
        out = {
            "tick": int(self.engine.tick),
            "o_ro_diff_hz_online_window": float(r1 - r0),
            "o_ro_t1_hz": float(r1),
            "o_ro_t0_hz": float(r0),
            "n_target1_trials": int(self._win_n_t1),
            "n_target0_trials": int(self._win_n_t0),
            "edge_rows_materialized_cum": int(self.engine.state.counters.get("edge_rows_materialized", 0)),
        }
        if reset:
            self._win_o_sum_t1 = 0.0
            self._win_n_t1 = 0
            self._win_o_sum_t0 = 0.0
            self._win_n_t0 = 0
        return out

    def online_o_ro_diff_hz(self) -> float:
        return float(self.o_ro_ewma_t1 - self.o_ro_ewma_t0) if self.o_ro_ewma_count > 0 else 0.0

    def episodic_reset_control(self, cause: str = "episodic_reset_control") -> dict[str, Any]:
        """Control-only cell-state reset (never resets weights, topology, positions, or lifetime clock)."""
        st = self.engine.state
        p = self.mc_cfg.plant
        with torch.no_grad():
            v_idx = st.reg.c_idx("v")
            st.cell_ch[..., v_idx] = float(p.v_reset)
            for name in ("g_ampa", "g_nmda", "g_gaba"):
                st.cell_ch[..., st.reg.c_idx(name)] = 0.0
            st.cell_ch[..., st.reg.c_idx("refrac")] = 0.0
            st.spike_now.zero_()
            st.spike_ring.zero_()
            st.m_env.zero_()
            st.m_env_prev.zero_()
        self.n_episodic_resets += 1
        self.engine.events.emit(
            self.lifetime_step, "control", cause,
            values={"reset_index": int(self.n_episodic_resets), "brain_state_reset": True, "control_only": True, "weights_reset": False, "topology_reset": False, "clock_reset": False},
        )
        return {"n_episodic_resets": int(self.n_episodic_resets), "lifetime_step": self.lifetime_step}

    # ------------------------------------------------------------------ structural & lesion commit path

    def commit_rewire(
        self,
        new_src: np.ndarray,
        new_dst: np.ndarray,
        new_delay: np.ndarray,
        new_len_um: np.ndarray,
        new_ec_rows: np.ndarray,
        new_ebs: np.ndarray,
        new_ela: np.ndarray,
        new_init_rows: np.ndarray,
        born_records: list[dict[str, Any]] | None = None,
        pruned_records: list[dict[str, Any]] | None = None,
        birth_cause_counts: dict[str, int] | None = None,
        prune_cause_counts: dict[str, int] | None = None,
        update_engine_structural_counters: bool = False,
        t: int | None = None,
    ) -> dict[str, Any]:
        t_now = int(self.engine.tick if t is None else t)
        # Flush pending weight observations BEFORE topology permutes so old eids map to correct (src, dst).
        self.flush_major_weight_events(emit_event=True)

        topo_before = self.engine.topo
        src_before = topo_before.edge_src.detach().cpu().numpy().astype(np.int64)
        dst_before = topo_before.edge_dst.detach().cpu().numpy().astype(np.int64)
        e_before = len(src_before)

        info = reassemble_edges(
            self.engine,
            new_src=new_src,
            new_dst=new_dst,
            new_delay=new_delay,
            new_len_um=new_len_um,
            new_edge_ch_rows=new_ec_rows,
            new_edge_birth_step=new_ebs,
            new_edge_last_active=new_ela,
            new_edge_ch_init_rows=new_init_rows,
            t=t_now,
        )
        self.edge_birth_step = info["edge_birth_step"]
        self.edge_last_active = info["edge_last_active"]
        self.rule.bind_edge_last_active(self.edge_last_active)
        self.rule.clear_pending()

        born_records = born_records or []
        pruned_records = pruned_records or []
        n_born = len(born_records)
        n_pruned = len(pruned_records)

        self.synapses_created_total += n_born
        self.synapses_pruned_total += n_pruned
        bcc = birth_cause_counts or {}
        pcc = prune_cause_counts or {}
        for c, k in bcc.items():
            self.cumulative_born_by_cause[c] = int(self.cumulative_born_by_cause.get(c, 0) + int(k))
        for c, k in pcc.items():
            self.cumulative_pruned_by_cause[c] = int(self.cumulative_pruned_by_cause.get(c, 0) + int(k))

        if update_engine_structural_counters and (n_born or n_pruned):
            self.last_structural_tick = t_now
            self.engine.state.counters["structural_edges_born"] = int(self.engine.state.counters.get("structural_edges_born", 0)) + n_born
            self.engine.state.counters["structural_edges_pruned"] = int(self.engine.state.counters.get("structural_edges_pruned", 0)) + n_pruned
            self.engine.state.counters["structural_rewire_events"] = int(self.engine.state.counters.get("structural_rewire_events", 0)) + 1

        if self.logger is not None and self.logger.enabled and (born_records or pruned_records):
            b_lines = []
            for rec in born_records:
                r = dict(rec)
                r["event_type"] = "synapse_created"
                r.setdefault("tick", t_now)
                r.setdefault("lifetime_step", t_now)
                b_lines.append(r)
            p_lines = []
            for rec in pruned_records:
                r = dict(rec)
                r["event_type"] = "synapse_pruned"
                r.setdefault("tick", t_now)
                r.setdefault("lifetime_step", t_now)
                p_lines.append(r)
            self.logger.write_records(b_lines)
            self.logger.write_records(p_lines)
            self.logger.flush()

        # EventBus summary per (type, cause) with exact count and <=64 sample edges, plus viewer delta lists.
        b_by_cause: dict[str, list[dict[str, Any]]] = {}
        for r in born_records:
            b_by_cause.setdefault(str(r.get("cause", "create")), []).append(r)
        for c, recs in b_by_cause.items():
            sample = [[int(x["src"]), int(x["dst"])] for x in recs[:64]]
            self.engine.events.emit(
                t_now, "synapse_creation", c,
                ids={"count": len(recs), "edges": sample},
                values={"birth_step": t_now, "n_synapses_total": int(self.engine.E)},
            )
        p_by_cause: dict[str, list[dict[str, Any]]] = {}
        for r in pruned_records:
            p_by_cause.setdefault(str(r.get("cause", "prune")), []).append(r)
        for c, recs in p_by_cause.items():
            sample = [[int(x["src"]), int(x["dst"])] for x in recs[:64]]
            self.engine.events.emit(
                t_now, "synapse_pruning", c,
                ids={"count": len(recs), "edges": sample},
                values={"n_synapses_total": int(self.engine.E)},
            )

        cap_delta = 20_000
        new_pairs = [[int(x["src"]), int(x["dst"])] for x in born_records]
        prn_pairs = [[int(x["src"]), int(x["dst"])] for x in pruned_records]
        self._pending_created.extend(new_pairs)
        self._pending_pruned.extend(prn_pairs)
        if len(self._pending_created) > cap_delta:
            drop = len(self._pending_created) - cap_delta
            self._pending_created = self._pending_created[drop:]
            self._pending_created_dropped += drop
        if len(self._pending_pruned) > cap_delta:
            drop = len(self._pending_pruned) - cap_delta
            self._pending_pruned = self._pending_pruned[drop:]
            self._pending_pruned_dropped += drop

        return {
            **{k: v for k, v in info.items() if k not in ("edge_birth_step", "edge_last_active", "src_sorted", "dst_sorted")},
            "n_born": int(n_born),
            "n_pruned": int(n_pruned),
            "E_before": int(e_before),
            "E_after": int(self.engine.E),
            "sum_born_cause_counts": int(sum(bcc.values())),
            "sum_prune_cause_counts": int(sum(pcc.values())),
            "pruned_by_cause": {k: int(v) for k, v in pcc.items()},
            "born_by_cause": {k: int(v) for k, v in bcc.items()},
            "accounting_identity_ok": bool(sum(pcc.values()) == n_pruned and sum(bcc.values()) == n_born),
            "removed_minus_added_net_check": int(e_before - n_pruned + n_born) == int(self.engine.E),
        }

    def prune_edges_keep_mask(self, keep_mask: np.ndarray, cause: str = "prune_external", extra_fields: dict[str, Any] | None = None) -> dict[str, Any]:
        self.materialize_to_current_tick()
        eng = self.engine
        st = eng.state
        topo = eng.topo
        t_now = int(eng.tick)
        n = int(topo.N)
        e_before = int(topo.E)
        km = np.asarray(keep_mask, dtype=bool).reshape(-1)
        if km.shape[0] != e_before:
            raise ValueError(f"keep_mask length {km.shape[0]} != E {e_before}")
        rem_ids = np.where(~km)[0].astype(np.int64)
        keep_ids = np.where(km)[0].astype(np.int64)
        if len(keep_ids) == 0:
            raise ValueError("lesion/reassembly would remove all synapses; refusing empty topology")
        if len(rem_ids) == 0:
            return {"n_pruned": 0, "E_before": e_before, "E_after": e_before, "changed": False, "pruned_by_cause": {}}

        src_np = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst_np = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        delay_np = topo.edge_delay.detach().cpu().numpy().astype(np.int64)
        len_np = topo.edge_len_um.detach().cpu().numpy().astype(np.float64)
        ec_np = st.edge_ch[0].detach().cpu().numpy().astype(np.float64)
        init_np = st.edge_ch_init_cpu[0].detach().cpu().numpy().astype(np.float64)
        ebs_np = self.edge_birth_step.detach().cpu().numpy().astype(np.int64)
        ela_np = self.edge_last_active.detach().cpu().numpy().astype(np.int64)
        sa_idx = eng.reg.e_idx("s_ampa")
        sg_idx = eng.reg.e_idx("s_gaba")

        extra_fields = extra_fields or {}
        pruned_records: list[dict[str, Any]] = []
        lost_keys: list[int] = []
        for eid in rem_ids.tolist():
            s = int(src_np[eid])
            d = int(dst_np[eid])
            sa_b = float(ec_np[eid, sa_idx])
            sg_b = float(ec_np[eid, sg_idx])
            lost_keys.append(int(s * n + d))
            rec = {
                "src": s, "dst": d, "region_src": int(self.region_idx_np[s]), "region_dst": int(self.region_idx_np[d]),
                "cause": str(cause),
                "s_ampa_before": sa_b, "s_ampa_after": 0.0, "s_gaba_before": sg_b, "s_gaba_after": 0.0,
                "s_eff_before": float(sa_b if self.is_exc_mask[s] else sg_b), "s_eff_after": 0.0,
                "delay_ticks": int(delay_np[eid]), "len_um": float(len_np[eid]),
                "edge_birth_step": int(ebs_np[eid]), "edge_age_ticks": int(t_now - int(ebs_np[eid])),
                "edge_last_active": int(ela_np[eid]),
            }
            rec.update(extra_fields)
            pruned_records.append(rec)

        res = self.commit_rewire(
            new_src=src_np[keep_ids],
            new_dst=dst_np[keep_ids],
            new_delay=delay_np[keep_ids],
            new_len_um=len_np[keep_ids],
            new_ec_rows=ec_np[keep_ids],
            new_ebs=ebs_np[keep_ids],
            new_ela=ela_np[keep_ids],
            new_init_rows=init_np[keep_ids],
            born_records=[],
            pruned_records=pruned_records,
            birth_cause_counts={},
            prune_cause_counts={str(cause): len(pruned_records)},
            update_engine_structural_counters=False,
            t=t_now,
        )
        lost_arr = np.sort(np.unique(np.asarray(lost_keys, dtype=np.int64)))
        res["lost_keys_sorted"] = [int(x) for x in lost_arr.tolist()]
        res["lost_pairs_sample"] = [[int(src_np[i]), int(dst_np[i])] for i in rem_ids[:64].tolist()]
        return res

    def remove_edge_indices(self, eids: list[int] | np.ndarray, cause: str = "prune_external", extra_fields: dict[str, Any] | None = None) -> dict[str, Any]:
        e_before = int(self.engine.E)
        km = np.ones(e_before, dtype=bool)
        ids = np.asarray(eids, dtype=np.int64).reshape(-1)
        ids = ids[(ids >= 0) & (ids < e_before)]
        km[ids] = False
        return self.prune_edges_keep_mask(km, cause=cause, extra_fields=extra_fields)

    def cut_incident_synapses(
        self,
        cell_ids: list[int] | np.ndarray,
        direction: str = "both",
        cause: str = "prune_dead_endpoint",
        extra_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        topo = self.engine.topo
        src_np = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst_np = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        cset = np.zeros(self.N, dtype=bool)
        ids = np.asarray(cell_ids, dtype=np.int64).reshape(-1)
        ids = ids[(ids >= 0) & (ids < self.N)]
        cset[ids] = True
        if direction == "out":
            cut = cset[src_np]
        elif direction == "in":
            cut = cset[dst_np]
        else:
            cut = cset[src_np] | cset[dst_np]
        return self.prune_edges_keep_mask(~cut, cause=cause, extra_fields=extra_fields)

    def apply_lesion_edges(
        self,
        edge_ids: list[int] | np.ndarray,
        lesion_class: str,
        kind: str = "synapse_cut",
        cause: str = "prune_lesion_cut",
        lesion_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        e_before = int(self.engine.E)
        km = np.ones(e_before, dtype=bool)
        eids = np.unique(np.asarray(edge_ids, dtype=np.int64).reshape(-1))
        eids = eids[(eids >= 0) & (eids < e_before)]
        km[eids] = False
        topo = self.engine.topo
        src_np = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst_np = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        lost_pairs_arr = np.sort(src_np[eids] * np.int64(self.N) + dst_np[eids]) if len(eids) else np.zeros(0, dtype=np.int64)

        res = self.prune_edges_keep_mask(km, cause=cause, extra_fields={"lesion_class": str(lesion_class)})
        n_lost = int(len(eids))
        lm = lesion_meta or {}
        case = {
            "id": int(self._lesion_next_id),
            "applied_step": int(self.lifetime_step),
            "steps_since_lesion": 0,
            "lesion_class": str(lesion_class),
            "kind": str(kind),
            "lesion_size": {
                "lost_cells": int(lm.get("lost_cells", 0)),
                "silenced_cells": int(lm.get("silenced_cells", 0)),
                "lost_synapses": n_lost,
                "radius": lm.get("radius"),
                "region": lm.get("region"),
                "center": lm.get("center"),
            },
            "pre_task_accuracy": float(lm.get("pre_task_accuracy", 1.0)),
            "initial_post_task_accuracy": float(lm.get("initial_post_task_accuracy", 1.0)),
            "immediate_functional_deficit": float(lm.get("immediate_functional_deficit", 0.0)),
            "current_task_accuracy": float(lm.get("current_task_accuracy", 1.0)),
            "current_functional_deficit": float(lm.get("current_functional_deficit", 0.0)),
            "task_loss_current": float(lm.get("task_loss_current", 0.0)),
            "pre_mean_abs_activation": float(lm.get("pre_mean_abs_activation", 0.0)),
            "current_mean_abs_activation": float(lm.get("current_mean_abs_activation", 0.0)),
            "activity_compensation_delta": 0.0,
            "activity_recovery_ratio": 1.0,
            "anatomical": {
                "alive_cells_now": int(np.sum(self.alive_mask)),
                "anatomical_cell_regrowth": 0,
                "synapses_now": int(self.engine.E),
                "synapses_immediately_after_lesion": int(self.engine.E),
                "net_synapses_added_since_lesion": 0,
                "gross_synapses_created_since_lesion": 0,
                "exact_lost_edge_reformation_fraction": 0.0,
            },
            "functional_recovery_time_steps": None,
            "currently_recovered": False,
            "recovery_threshold": float(lm.get("recovery_threshold", 0.9)),
            "jaccard_with_pre_lesion": None,
            "original_lost_edges_reformed": 0,
            "synaptic_regrowth_fraction_of_lost": 0.0,
            "still_missing_lesion_edges": n_lost,
            "comparison_type": "in_silico_model_reliance_only",
            "biological_claim_ceiling": "algorithmic_level_only",
            "metric_note": str(
                lm.get(
                    "metric_note",
                    "Synaptic-cut lesion on fixed somas: lost_cells=0 unless cell ablation; viewer card accuracy fields use normalized mean-abs-activation display proxy (metric_source explicitly labelled); functional recovery claims require frozen-clone task probes. exact_lost_edge_reformation_fraction tracks exact unique lost (src,dst) pairs.",
                )
            ),
            "metric_source": str(lm.get("metric_source", "online_activation_proxy_card_only")),
            "_lost_keys": [int(x) for x in lost_keys_list(lost_pairs_arr)],
            "_syn_created_at_lesion": int(self.synapses_created_total),
            "_alive_at_lesion": int(np.sum(self.alive_mask)),
            "_baseline_abs_act": float(lm.get("pre_mean_abs_activation", 0.01)) or 0.01,
            "_pre_o_ro_diff_hz": lm.get("pre_o_ro_diff_hz"),
            "_imm_o_ro_diff_hz": lm.get("imm_o_ro_diff_hz"),
            "_pre_ridge_acc": lm.get("pre_ridge_acc"),
            "_imm_ridge_acc": lm.get("imm_ridge_acc"),
        }
        self._lesion_next_id += 1
        self.lesion_cases.append(case)
        self.refresh_lesion_cases()

        self.engine.events.emit(
            self.lifetime_step, "lesion", cause,
            ids={"cells": [int(x) for x in (lm.get("target_cell_ids", [])[:64])], "lost_synapses": n_lost},
            values={
                "lesion_class": str(lesion_class),
                "kind": str(kind),
                "lost_synapses": n_lost,
                "lost_cells": int(case["lesion_size"]["lost_cells"]),
                "silenced_cells": int(case["lesion_size"]["silenced_cells"]),
                "synapses_before": e_before,
                "synapses_after": int(self.engine.E),
                "comparison_type": "in_silico_model_reliance_only",
                "biological_claim_ceiling": "algorithmic_level_only",
                "lifetime_step_continuous": True,
            },
        )
        return {
            "case_id": case["id"],
            "lesion": case["lesion_size"],
            "lost_synapses": n_lost,
            "synapses_before": e_before,
            "synapses_after": int(self.engine.E),
            "comparison_type": "in_silico_model_reliance_only",
            "biological_claim_ceiling": "algorithmic_level_only",
            "lifetime_step": int(self.lifetime_step),
            "accounting": res,
        }

    def apply_cell_lesion(
        self,
        cell_ids: list[int] | np.ndarray,
        kind: str = "ablate",
        mode_label: str = "random",
        cause: str = "command_apply_lesion",
        seed: int | None = None,
    ) -> dict[str, Any]:
        ids = np.unique(np.asarray(cell_ids, dtype=np.int64).reshape(-1))
        ids = ids[(ids >= 0) & (ids < self.N)]
        if ids.size == 0:
            raise ValueError("cell lesion selected zero cells")
        kind = str(kind)
        if kind not in ("ablate", "silence"):
            raise ValueError("cell lesion kind must be 'ablate' or 'silence'")

        topo = self.engine.topo
        src_np = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst_np = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        cmask = np.zeros(self.N, dtype=bool)
        cmask[ids] = True
        if kind == "ablate":
            self.alive_mask[ids] = False
            self.lesioned_cell_mask[ids] = True
            cut_mask = cmask[src_np] | cmask[dst_np]
            st = self.engine.state
            lm_t = st.lesioned_mask.clone()
            lm_t[ids_torch(ids, st.lesioned_mask.device)] = True
            st.lesioned_mask = lm_t
        else:
            self.silenced_mask[ids] = True
            self.lesioned_cell_mask[ids] = True
            cut_mask = cmask[src_np]  # cut outgoing synapses so silence is real in delivery.py

        self.materialize_to_current_tick()
        km = ~cut_mask
        if not np.any(km):
            raise ValueError("cell lesion would remove all synapses")
        e_before = int(self.engine.E)
        # Remove cut edges through commit path while logging lesion cause on cut edges and dead_endpoint separation.
        km_keep = km
        res = self._prune_with_dual_cause(km_keep, cut_mask, cmask, src_np, dst_np, kind)
        lost_pairs = src_np[cut_mask] * np.int64(self.N) + dst_np[cut_mask]
        lost_keys_unique = np.sort(np.unique(lost_pairs)) if len(lost_pairs) else np.zeros(0, dtype=np.int64)

        lost_cells = int(len(ids)) if kind == "ablate" else 0
        sil_cells = int(len(ids)) if kind == "silence" else 0
        lm = {
            "lost_cells": lost_cells,
            "silenced_cells": sil_cells,
            "region": None,
            "target_cell_ids": [int(x) for x in ids.tolist()],
        }
        # Build lesion case from already-cut state (reuse case bookkeeping without cutting twice):
        eids_dummy = np.zeros(0, dtype=np.int64)
        case = {
            "id": int(self._lesion_next_id),
            "applied_step": int(self.lifetime_step),
            "steps_since_lesion": 0,
            "lesion_class": "cell_ablation" if kind == "ablate" else "cell_silence",
            "kind": kind,
            "mode": mode_label,
            "lesion_size": {
                "lost_cells": lost_cells, "silenced_cells": sil_cells, "lost_synapses": int(len(ids)) * 0 + int(cut_mask.sum()),
                "radius": None, "region": None, "center": None,
            },
            "pre_task_accuracy": 1.0, "initial_post_task_accuracy": 1.0, "immediate_functional_deficit": 0.0,
            "current_task_accuracy": 1.0, "current_functional_deficit": 0.0, "task_loss_current": 0.0,
            "pre_mean_abs_activation": float(np.mean(np.abs(self._last_act_np()))),
            "current_mean_abs_activation": float(np.mean(np.abs(self._last_act_np()))),
            "activity_compensation_delta": 0.0, "activity_recovery_ratio": 1.0,
            "anatomical": {
                "alive_cells_now": int(np.sum(self.alive_mask)), "anatomical_cell_regrowth": 0,
                "synapses_now": int(self.engine.E), "synapses_immediately_after_lesion": int(self.engine.E),
                "net_synapses_added_since_lesion": 0, "gross_synapses_created_since_lesion": 0,
                "exact_lost_edge_reformation_fraction": 0.0,
            },
            "functional_recovery_time_steps": None, "currently_recovered": False, "recovery_threshold": 0.9,
            "jaccard_with_pre_lesion": None, "original_lost_edges_reformed": 0, "synaptic_regrowth_fraction_of_lost": 0.0,
            "still_missing_lesion_edges": int(cut_mask.sum()),
            "comparison_type": "in_silico_model_reliance_only", "biological_claim_ceiling": "algorithmic_level_only",
            "metric_note": "Cell lesion cuts real synaptic transmission edges (ablate cuts in+out and sets alive_mask=False; silence cuts outgoing synapses only because plant/delivery ignore lesioned_mask). Viewer card fields use activation display proxy; validated functional recovery uses frozen-clone probes.",
            "metric_source": "online_activation_proxy_card_only",
            "_lost_keys": [int(x) for x in lost_keys_unique.tolist()],
            "_syn_created_at_lesion": int(self.synapses_created_total),
            "_alive_at_lesion": int(np.sum(self.alive_mask)),
            "_baseline_abs_act": float(np.mean(np.abs(self._last_act_np()))) or 0.01,
        }
        _ = lm, eids_dummy
        self._lesion_next_id += 1
        self.lesion_cases.append(case)
        self.refresh_lesion_cases()
        self.engine.events.emit(
            self.lifetime_step, "lesion", cause,
            ids={"cells": [int(x) for x in ids[:64].tolist()], "lost_synapses": int(cut_mask.sum())},
            values={
                "kind": kind, "lost_cells": lost_cells, "silenced_cells": sil_cells,
                "lost_synapses": int(cut_mask.sum()), "synapses_before": e_before, "synapses_after": int(self.engine.E),
                "comparison_type": "in_silico_model_reliance_only", "biological_claim_ceiling": "algorithmic_level_only",
            },
        )
        _ = res, seed
        return {
            "lesion": case["lesion_size"], "lesion_case_id": case["id"],
            "lost_synapses": int(cut_mask.sum()), "lost_cells": lost_cells, "silenced_cells": sil_cells,
            "synapses_before": e_before, "synapses_after": int(self.engine.E),
            "comparison_type": "in_silico_model_reliance_only", "biological_claim_ceiling": "algorithmic_level_only",
            "lifetime_step": int(self.lifetime_step),
        }

    def _prune_with_dual_cause(
        self,
        keep_mask: np.ndarray,
        cut_mask: np.ndarray,
        cmask: np.ndarray,
        src_np: np.ndarray,
        dst_np: np.ndarray,
        kind: str,
    ) -> dict[str, Any]:
        # All cut edges of cell lesions are labelled with lesion cause for clear audit; dead-endpoint natural prune
        # remains reserved for operator's own endpoint checks.
        cause = "prune_lesion_cell_ablate" if kind == "ablate" else "prune_lesion_cell_silence"
        return self.prune_edges_keep_mask(keep_mask, cause=cause, extra_fields={"cell_lesion_kind": kind})

    def _last_act_np(self) -> np.ndarray:
        if self._act_ring_count > 0:
            return self._act_ring[(self._act_ring_ptr - 1) % self._act_ring.shape[0]]
        return np.zeros(self.N, dtype=np.float32)

    def refresh_lesion_cases(self) -> None:
        e_now = int(self.engine.E)
        alive_now = int(np.sum(self.alive_mask))
        mean_abs_act = float(np.mean(np.abs(self._last_act_np())))
        keys_cur = None
        for lc in self.lesion_cases:
            t_step = int(self.lifetime_step)
            lc["steps_since_lesion"] = max(0, t_step - int(lc["applied_step"]))
            an = lc["anatomical"]
            an["alive_cells_now"] = alive_now
            an["synapses_now"] = e_now
            e_imm = int(an["synapses_immediately_after_lesion"])
            an["net_synapses_added_since_lesion"] = int(e_now - e_imm)
            an["gross_synapses_created_since_lesion"] = int(self.synapses_created_total - int(lc.get("_syn_created_at_lesion", self.synapses_created_total)))
            an["anatomical_cell_regrowth"] = 0

            lost_keys = lc.get("_lost_keys") or []
            if lost_keys and e_now > 0:
                if keys_cur is None:
                    topo = self.engine.topo
                    src_np = topo.edge_src.detach().cpu().numpy().astype(np.int64)
                    dst_np = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
                    keys_cur = np.sort(np.unique(src_np * np.int64(self.N) + dst_np))
                lost_arr = np.asarray(lost_keys, dtype=np.int64)
                reformed = int(np.intersect1d(lost_arr, keys_cur, assume_unique=True).size)
                frac = float(reformed) / max(1, len(lost_arr))
                lc["original_lost_edges_reformed"] = reformed
                an["exact_lost_edge_reformation_fraction"] = frac
                lc["synaptic_regrowth_fraction_of_lost"] = frac
                lc["still_missing_lesion_edges"] = int(len(lost_arr) - reformed)

            lc["current_mean_abs_activation"] = mean_abs_act
            base_act = float(lc.get("_baseline_abs_act", 0.01)) or 0.01
            ratio = mean_abs_act / base_act
            lc["activity_recovery_ratio"] = float(ratio)
            if lc.get("metric_source") == "online_activation_proxy_card_only":
                pre_p = max(1e-6, float(lc.get("pre_task_accuracy", 1.0)))
                cur_p = min(1.0, max(0.0, pre_p * ratio))
                lc["current_task_accuracy"] = cur_p
                lc["current_functional_deficit"] = float(1.0 - cur_p)

    # ------------------------------------------------------------------ full checkpoint & branch clones

    def state_dict(self) -> dict[str, Any]:
        self.flush_major_weight_events(emit_event=False)
        logger_sd = self.logger.state_dict() if self.logger is not None else None
        extra = {
            "edge_birth_step": self.edge_birth_step.detach().cpu().clone(),
            "edge_last_active": self.edge_last_active.detach().cpu().clone(),
            "alive_mask": np.asarray(self.alive_mask, dtype=bool).copy(),
            "silenced_mask": np.asarray(self.silenced_mask, dtype=bool).copy(),
            "lesioned_cell_mask": np.asarray(self.lesioned_cell_mask, dtype=bool).copy(),
            "rng_struct": cpu_clone_tree(self.rng_struct.state_dict()),
            "lifetime_counters": {
                "ticks": int(self.engine.tick),
                "n_episodic_resets": int(self.n_episodic_resets),
                "nonfinite_events_total": int(self.nonfinite_events_total),
                "major_weight_events_total": int(self.major_weight_events_total),
                "major_weight_abs_max_total": float(self.major_weight_abs_max_total),
                "synapses_created_total": int(self.synapses_created_total),
                "synapses_pruned_total": int(self.synapses_pruned_total),
                "diverged": bool(self.diverged),
            },
            "cumulative_pruned_by_cause": dict(self.cumulative_pruned_by_cause),
            "cumulative_born_by_cause": dict(self.cumulative_born_by_cause),
            "last_structural_tick": int(self.last_structural_tick),
            "structural_state": {
                "condition": self.condition,
                "plasticity_enabled": bool(self.plasticity_enabled),
                "structural_enabled": bool(self.structural_enabled),
                "modulator_gain": float(self.engine.modulator_gain),
                "_structural_enabled_flag": bool(self._structural_enabled),
            },
            "curriculum_state": {
                "stage_name": str(self.curriculum_stage_name),
                "stage_index": int(self.curriculum_stage_index),
                "stage_start_tick": int(self.curriculum_stage_start_tick),
                "n_stage_transitions": int(self.curriculum_stage_transitions),
                "stage_history": copy.deepcopy(self.curriculum_stage_history[-64:]),
                "controller_extra": copy.deepcopy(self.curriculum_extra_state),
            },
            "lesion_cases": copy.deepcopy(self.lesion_cases),
            "lesion_next_id": int(self._lesion_next_id),
            "online_state": {
                "rate_ema_hz": torch.from_numpy(self.rate_ema_hz.astype(np.float64)).clone(),
                "last_spike_tick": torch.from_numpy(self._last_spike_tick.astype(np.int64)).clone(),
                "act_ring": torch.from_numpy(self._act_ring.copy()),
                "act_ring_ptr": int(self._act_ring_ptr),
                "act_ring_count": int(self._act_ring_count),
                "e_spikes_cum": float(self.e_spikes_cum),
                "i_spikes_cum": float(self.i_spikes_cum),
                "o_ro_ewma_t1": float(self.o_ro_ewma_t1),
                "o_ro_ewma_t0": float(self.o_ro_ewma_t0),
                "o_ro_ewma_count": int(self.o_ro_ewma_count),
                "cur_y_target": int(self._cur_y_target),
                "cur_trial_o_ro_sum": float(self._cur_trial_o_ro_sum),
                "cur_trial_o_ant_sum": float(self._cur_trial_o_ant_sum),
                "record_life_trial_rates": bool(self.record_life_trial_rates),
                "life_trial_o_anticip_rates": [float(x) for x in self.life_trial_o_anticip_rates],
                "life_trial_o_ro_rates": [float(x) for x in self.life_trial_o_ro_rates],
                "life_trial_y_target": [int(x) for x in self.life_trial_y_target],
                "life_trial_active_cells": [int(x) for x in self.life_trial_active_cells],
                "life_trial_ro_active_cells": [int(x) for x in self.life_trial_ro_active_cells],
                "life_trial_erows": [int(x) for x in self.life_trial_erows],
                "life_trial_plast_updates": [int(x) for x in self.life_trial_plast_updates],
                "trial_spk_any": torch.tensor(self._trial_spk_any, dtype=torch.bool),
                "trial_ro_spk_any": torch.tensor(self._trial_ro_spk_any, dtype=torch.bool),
                "trial_erows0": int(self._trial_erows0),
                "trial_epupd0": int(self._trial_epupd0),
                "win_o_sum_t1": float(self._win_o_sum_t1),
                "win_n_t1": int(self._win_n_t1),
                "win_o_sum_t0": float(self._win_o_sum_t0),
                "win_n_t0": int(self._win_n_t0),
            },
            "logger_state": logger_sd,
            "config_sha256": self.a3d_cfg.config_sha256(),
            "topology_sha256_current": topology_arrays_sha256(self.engine.topo),
        }
        return {
            "kind": "mc_a3d_organism",
            "format_version": 1,
            "created_wall_time": float(self.created_wall_time),
            "a3d_config_dict": self.a3d_cfg.to_dict(),
            "a3d_config_sha256": self.a3d_cfg.config_sha256(),
            "mc_cfg_dict": self.mc_cfg.to_dict(),
            "organism_seed": int(self.organism_seed),
            "engine_sd": self.engine.state_dict(),
            "rule_sd": self.rule.state_dict(),
            "organism_extra": cpu_clone_tree(extra),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if sd.get("kind") != "mc_a3d_organism":
            raise ValueError(f"not an A3DOrganism checkpoint: kind={sd.get('kind')!r}")
        self.a3d_cfg = A3DConfig.from_dict(sd["a3d_config_dict"])
        self.mc_cfg = MicrocircuitConfig.from_dict(sd["mc_cfg_dict"])
        self.organism_seed = int(sd["organism_seed"])

        self.engine.cfg = self.mc_cfg
        self.engine.load_state_dict(sd["engine_sd"])
        self.engine.state.cfg = self.engine.cfg
        self.engine.rule.cfg = self.engine.cfg
        self.engine.rule.reg = self.engine.reg
        if not isinstance(self.engine.rule, InstrumentedMechanisticRule):
            new_rule = InstrumentedMechanisticRule(
                self.mc_cfg, self.engine.reg, major_weight_ds_threshold=float(self.a3d_cfg.structural.major_weight_ds_threshold)
            )
            self.engine.rule = new_rule
        self.rule = self.engine.rule
        self.N = int(self.engine.N)
        self.is_exc_mask = np.asarray(self.engine.topo.phenotype_cell["is_exc"], dtype=np.float64) > 0.5
        self.region_idx_np = np.asarray(self.engine.topo.phenotype_cell["region_idx"], dtype=np.int64)
        self.n_exc_cells = int(np.sum(self.is_exc_mask))
        self._o_ids_np = np.asarray(self.task.readout_ids, dtype=np.int64)

        ex = sd["organism_extra"]
        dev = self.engine.device
        self.edge_birth_step = ex["edge_birth_step"].to(device=dev, dtype=torch.long).clone()
        self.edge_last_active = ex["edge_last_active"].to(device=dev, dtype=torch.long).clone()
        self.alive_mask = np.asarray(ex["alive_mask"], dtype=bool).copy()
        self.silenced_mask = np.asarray(ex["silenced_mask"], dtype=bool).copy()
        self.lesioned_cell_mask = np.asarray(ex["lesioned_cell_mask"], dtype=bool).copy()
        self.rng_struct.load_state_dict(cpu_clone_tree(ex["rng_struct"]))

        lc = ex["lifetime_counters"]
        self.n_episodic_resets = int(lc["n_episodic_resets"])
        self.nonfinite_events_total = int(lc["nonfinite_events_total"])
        self.major_weight_events_total = int(lc["major_weight_events_total"])
        self.major_weight_abs_max_total = float(lc["major_weight_abs_max_total"])
        self.synapses_created_total = int(lc["synapses_created_total"])
        self.synapses_pruned_total = int(lc["synapses_pruned_total"])
        self.diverged = bool(lc["diverged"])
        self.cumulative_pruned_by_cause = {str(k): int(v) for k, v in ex["cumulative_pruned_by_cause"].items()}
        self.cumulative_born_by_cause = {str(k): int(v) for k, v in ex["cumulative_born_by_cause"].items()}
        self.last_structural_tick = int(ex["last_structural_tick"])
        ss = ex["structural_state"]
        self.engine.plasticity_enabled = bool(ss["plasticity_enabled"])
        self._structural_enabled = bool(ss["_structural_enabled_flag"])
        self.engine.modulator_gain = float(ss["modulator_gain"])

        cs = ex["curriculum_state"]
        self.curriculum_stage_name = str(cs["stage_name"])
        self.curriculum_stage_index = int(cs["stage_index"])
        self.curriculum_stage_start_tick = int(cs["stage_start_tick"])
        self.curriculum_stage_transitions = int(cs["n_stage_transitions"])
        self.curriculum_stage_history = copy.deepcopy(list(cs["stage_history"]))
        self.curriculum_extra_state = copy.deepcopy(cs["controller_extra"])

        self.lesion_cases = copy.deepcopy(list(ex["lesion_cases"]))
        self._lesion_next_id = int(ex["lesion_next_id"])

        ons = ex["online_state"]
        self.rate_ema_hz = ons["rate_ema_hz"].detach().cpu().numpy().astype(np.float64).copy()
        self._last_spike_tick = ons["last_spike_tick"].detach().cpu().numpy().astype(np.int64).copy()
        self._act_ring = ons["act_ring"].detach().cpu().numpy().astype(np.float32).copy()
        self._act_ring_ptr = int(ons["act_ring_ptr"])
        self._act_ring_count = int(ons["act_ring_count"])
        self.e_spikes_cum = float(ons["e_spikes_cum"])
        self.i_spikes_cum = float(ons["i_spikes_cum"])
        self.o_ro_ewma_t1 = float(ons["o_ro_ewma_t1"])
        self.o_ro_ewma_t0 = float(ons["o_ro_ewma_t0"])
        self.o_ro_ewma_count = int(ons["o_ro_ewma_count"])
        self._cur_y_target = int(ons["cur_y_target"])
        self._cur_trial_o_ro_sum = float(ons["cur_trial_o_ro_sum"])
        self._cur_trial_o_ant_sum = float(ons.get("cur_trial_o_ant_sum", 0.0))
        self.record_life_trial_rates = bool(ons.get("record_life_trial_rates", False))
        self.life_trial_o_anticip_rates = [float(x) for x in ons.get("life_trial_o_anticip_rates", [])]
        self.life_trial_o_ro_rates = [float(x) for x in ons.get("life_trial_o_ro_rates", [])]
        self.life_trial_y_target = [int(x) for x in ons.get("life_trial_y_target", [])]
        self.life_trial_active_cells = [int(x) for x in ons.get("life_trial_active_cells", [])]
        self.life_trial_ro_active_cells = [int(x) for x in ons.get("life_trial_ro_active_cells", [])]
        self.life_trial_erows = [int(x) for x in ons.get("life_trial_erows", [])]
        self.life_trial_plast_updates = [int(x) for x in ons.get("life_trial_plast_updates", [])]
        tsa = ons.get("trial_spk_any")
        self._trial_spk_any = (
            tsa.detach().cpu().numpy().astype(bool).reshape(-1).copy()
            if isinstance(tsa, torch.Tensor) else np.zeros(self.N, dtype=bool)
        )
        tro = ons.get("trial_ro_spk_any")
        self._trial_ro_spk_any = (
            tro.detach().cpu().numpy().astype(bool).reshape(-1).copy()
            if isinstance(tro, torch.Tensor) else np.zeros(self.N, dtype=bool)
        )
        self._trial_erows0 = int(ons.get("trial_erows0", 0))
        self._trial_epupd0 = int(ons.get("trial_epupd0", 0))
        self._win_o_sum_t1 = float(ons["win_o_sum_t1"])
        self._win_n_t1 = int(ons["win_n_t1"])
        self._win_o_sum_t0 = float(ons["win_o_sum_t0"])
        self._win_n_t0 = int(ons["win_n_t0"])

        self.rule.clear_pending()
        self.rule.bind_edge_last_active(self.edge_last_active)
        self.rule.cfg = self.engine.cfg
        self.rule.reg = self.engine.reg
        self.rule.recording_enabled = bool(self._record_major_flag)
        self.task._rebuild_tensors(self.engine.device)
        self.task._positions = self.engine.topo.positions
        self.task._pos_np = self.engine.topo.positions.detach().cpu().numpy().astype(np.float64)
        if isinstance(self.curriculum_extra_state, dict) and self.curriculum_extra_state.get("step4_curriculum_cfg") is not None:
            from ncalive_brain.microcircuit.a3d_curriculum import ensure_step4_controller

            ensure_step4_controller(self)

        self.spatial = build_spatial_index_for_topology(
            self.engine.topo,
            self.alive_mask,
            float(self.a3d_cfg.scaffold.geometric_sensing_radius_um),
            int(self.a3d_cfg.scaffold.max_geometric_neighbors),
        )
        if self.logger is not None and ex.get("logger_state") is not None:
            self.logger.load_state_dict(ex["logger_state"])

        self._pending_created = []
        self._pending_pruned = []
        self.running = False
        self.state_epoch = int(self.state_epoch) + 1
        self.engine.events.emit(
            int(self.engine.tick), "checkpoint", "checkpoint_resumed",
            values={"lifetime_step": int(self.engine.tick), "state_epoch": int(self.state_epoch), "running_after_resume": False},
        )

    @classmethod
    def from_state_dict(
        cls,
        sd: dict[str, Any],
        enable_logging: bool = False,
        log_dir: str | Path | None = None,
        device: str | torch.device | None = None,
        attach_structural: bool = True,
    ) -> "A3DOrganism":
        if sd.get("kind") != "mc_a3d_organism":
            raise ValueError(f"not an A3DOrganism checkpoint: kind={sd.get('kind')!r}")
        a3d_cfg = A3DConfig.from_dict(sd["a3d_config_dict"])
        mc_cfg = MicrocircuitConfig.from_dict(sd["mc_cfg_dict"])
        dev_req = device.type if isinstance(device, torch.device) else (device if device is not None else mc_cfg.device)
        dev = resolve_device(str(dev_req), strict=False)
        dt = resolve_dtype(mc_cfg.dtype)
        eng_sd = sd["engine_sd"]
        topo = Topology.from_state_dict(eng_sd["state"]["topology"], dev, dt)
        org = cls(
            a3d_cfg=a3d_cfg,
            seed=int(sd["organism_seed"]),
            mc_cfg=mc_cfg,
            topology=topo,
            condition=None,
            enable_logging=enable_logging,
            log_dir=log_dir,
            device=dev,
            major_weight_logging=True,
            speed_steps_per_sec=500.0,
        )
        org.load_state_dict(cpu_clone_tree(sd))
        if not attach_structural:
            org.structural_operator = None
            org._structural_enabled = False
        return org

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        self.last_checkpoint_step = int(self.engine.tick)
        if self.logger is not None:
            self.logger.flush()
        payload = self.state_dict()
        if extra:
            payload["extra"] = cpu_clone_tree(extra)
        ms = save_checkpoint_file(payload, str(path))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_checkpoint_ms = float(dt_ms)
        self.checkpoint_count += 1
        self.engine.events.emit(
            int(self.engine.tick), "checkpoint", "save",
            values={"path": str(path), "ms": float(ms), "lifetime_step": int(self.engine.tick)},
        )
        return {
            "ok": True,
            "path": str(path),
            "lifetime_step": int(self.engine.tick),
            "ms": float(ms),
            "save_ms_total": float(dt_ms),
        }

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        enable_logging: bool = False,
        log_dir: str | Path | None = None,
        device: str | torch.device | None = None,
    ) -> "A3DOrganism":
        payload = load_checkpoint_file(str(path), map_location="cpu")
        return cls.from_state_dict(payload, enable_logging=enable_logging, log_dir=log_dir, device=device)

    def clone_branch(self, name: str = "branch", enable_logging: bool = False, log_dir: str | Path | None = None) -> "A3DOrganism":
        sd = self.state_dict()
        br = A3DOrganism.from_state_dict(sd, enable_logging=enable_logging, log_dir=log_dir, device=self.device)
        br._record_major_flag = bool(enable_logging)
        br.rule.recording_enabled = bool(enable_logging)
        br.curriculum_extra_state["branch_name"] = str(name)
        br.curriculum_extra_state["branched_from_lifetime_step"] = int(self.lifetime_step)
        return br

    def bitwise_state_report(self, other: "A3DOrganism") -> dict[str, bool]:
        self.flush_major_weight_events(emit_event=False)
        other.flush_major_weight_events(emit_event=False)
        a = self.engine.state
        b = other.engine.state
        out = {
            "tick": int(a.tick) == int(b.tick),
            "lifetime_step": self.lifetime_step == other.lifetime_step,
            "E": int(self.engine.E) == int(other.engine.E),
            "cell_ch": bool(torch.equal(a.cell_ch, b.cell_ch)),
            "edge_ch": bool(torch.equal(a.edge_ch, b.edge_ch)),
            "edge_last_t": bool(torch.equal(a.edge_last_t, b.edge_last_t)),
            "spike_ring": bool(torch.equal(a.spike_ring, b.spike_ring)),
            "m_env": bool(torch.equal(a.m_env, b.m_env)),
            "m_env_prev": bool(torch.equal(a.m_env_prev, b.m_env_prev)),
            "edge_birth_step": bool(torch.equal(self.edge_birth_step, other.edge_birth_step)),
            "edge_last_active": bool(torch.equal(self.edge_last_active, other.edge_last_active)),
            "positions": bool(torch.equal(self.engine.topo.positions, other.engine.topo.positions)),
            "edge_src": bool(torch.equal(self.engine.topo.edge_src, other.engine.topo.edge_src)),
            "edge_dst": bool(torch.equal(self.engine.topo.edge_dst, other.engine.topo.edge_dst)),
            "edge_delay": bool(torch.equal(self.engine.topo.edge_delay, other.engine.topo.edge_delay)),
            "edge_len_um": bool(torch.equal(self.engine.topo.edge_len_um, other.engine.topo.edge_len_um)),
            "rng_bg_torch": bool(torch.equal(self.engine.rng_bg.torch.get_state(), other.engine.rng_bg.torch.get_state())),
            "rng_release_torch": bool(torch.equal(self.engine.rng_release.torch.get_state(), other.engine.rng_release.torch.get_state())),
            "rng_struct_torch": bool(torch.equal(self.rng_struct.torch.get_state(), other.rng_struct.torch.get_state())),
            "rng_struct_np": self.rng_struct.np.bit_generator.state == other.rng_struct.np.bit_generator.state,
            "task_state_dict": self.task.state_dict() == other.task.state_dict(),
            "life_trial_o_anticip_rates": self.life_trial_o_anticip_rates == other.life_trial_o_anticip_rates,
            "life_trial_o_ro_rates": self.life_trial_o_ro_rates == other.life_trial_o_ro_rates,
            "life_trial_y_target": self.life_trial_y_target == other.life_trial_y_target,
            "life_trial_active_cells": self.life_trial_active_cells == other.life_trial_active_cells,
            "life_trial_ro_active_cells": self.life_trial_ro_active_cells == other.life_trial_ro_active_cells,
            "life_trial_erows": self.life_trial_erows == other.life_trial_erows,
            "life_trial_plast_updates": self.life_trial_plast_updates == other.life_trial_plast_updates,
            "alive_mask": bool(np.array_equal(self.alive_mask, other.alive_mask)),
            "rate_ema_hz": bool(np.array_equal(self.rate_ema_hz, other.rate_ema_hz)),
            "n_episodic_resets": int(self.n_episodic_resets) == int(other.n_episodic_resets),
            "state_counters": a.counters == b.counters,
            "major_weight_events_total": int(self.major_weight_events_total) == int(other.major_weight_events_total),
            "synapses_created_total": int(self.synapses_created_total) == int(other.synapses_created_total),
            "synapses_pruned_total": int(self.synapses_pruned_total) == int(other.synapses_pruned_total),
        }
        out["all_equal"] = bool(all(out.values()))
        return out

    def manifest_summary_fields(self) -> dict[str, Any]:
        return {
            "arm": "A",
            "rule_class": type(self.rule).__name__,
            "mechanism_origin": "mechanistic_teacher",
            "training_signal": str(self.rule.training_signal),
            "input_diet": {
                "mode": self.mc_cfg.input_diet.mode,
                "allowed_groups": list(self.engine.reg.allowed_groups),
                "K_latent": int(self.mc_cfg.input_diet.K_latent),
            },
            "latent_tau_prior": self.mc_cfg.input_diet.latent_tau_prior,
            "bptt_horizon_ms": 0.0,
            "biological_claim_ceiling": "algorithmic_level_only",
            "canonical_abc_label": CANONICAL_ABC_LABEL,
            "mechanisms_all_false": all(v is False for v in self.mc_cfg.mechanisms.__dict__.values()),
            "config_sha256": self.a3d_cfg.config_sha256(),
            "mc_cfg_sha256": canonical_json_sha256(self.mc_cfg.to_dict()),
        }


def lost_keys_list(arr: np.ndarray) -> list[int]:
    return [int(x) for x in np.asarray(arr).tolist()]


def ids_torch(ids: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(ids, dtype=torch.long, device=device)
