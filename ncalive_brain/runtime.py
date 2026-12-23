"""Canonical persistent simulation engine owning the organism lifetime.

Implements PRD §8.5 canonical step order (documented in docs/STEP_ORDER.md):
  1. environment_write_sensory
  2. fast_activity_propagate
  3. read_output_ports
  4. environment_feedback
  5. weight_plasticity            (every plasticity_interval steps, when enabled)
  6. online_parameter_update     (TBPTT window steps when online learning enabled)
  7. structural_rewiring         (every structural.interval steps, when enabled)
  8. development_update          (every development.interval steps in developing phase)
  9. metrics_and_events          (nonfinite check, metrics ticks, trace, lesion tracking)
 10. emit_deltas_and_checkpoints (delta scheduling flags, auto-checkpoint if configured)

The lifetime clock `state.lifetime_step` starts at 0 and increments by 1 at the start
of each step to s = lifetime_step + 1; every event, cadence modulo, stimulus window,
and metric of that step uses s. Episodes and viewer rendering never reset it.
"""

from __future__ import annotations

import copy
import heapq
import math
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
import torch

from ncalive_brain.activity import ActivityEngine
from ncalive_brain.checkpoint import (
    build_runtime_payload,
    load_checkpoint_file,
    load_payload_into_runtime,
    save_checkpoint_file,
)
from ncalive_brain.config import BrainConfig, apply_overrides, load_config
from ncalive_brain.development import DevelopmentEngine
from ncalive_brain.devices import resolve_device, resolve_dtype
from ncalive_brain.events import EventBus
from ncalive_brain.lesions import LesionTracker, apply_lesion, edge_keys_sorted, resolve_region_id
from ncalive_brain.learner import OnlineLearner
from ncalive_brain.metrics import MetricsCollector
from ncalive_brain.plasticity import PlasticityEngine
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state, compute_geometric_graph
from ncalive_brain.spatial_index import SpatialIndex
from ncalive_brain.state import OrganismState
from ncalive_brain.structural import StructuralEngine
from ncalive_brain.tasks import TASK_NAMES, create_task

STAGE_NAMES = [
    "environment_write_sensory",
    "fast_activity_propagate",
    "read_output_ports",
    "environment_feedback",
    "weight_plasticity",
    "online_parameter_update",
    "structural_rewiring",
    "development_update",
    "metrics_and_events",
    "emit_deltas_and_checkpoints",
]

# Command schemas: type -> (allowed keys, required keys). Validated strictly so a typo
# (e.g. 'radiu') cannot silently trigger a full-brain lesion.
COMMAND_SCHEMAS: dict[str, tuple[set[str], set[str]]] = {
    "start": ({"type", "speed"}, {"type"}),
    "pause": ({"type"}, {"type"}),
    "set_speed": ({"type", "speed"}, {"type", "speed"}),
    "stimulate": (
        {"type", "cell_ids", "region", "center", "radius", "value", "duration", "kind", "channel", "fraction"},
        {"type"},
    ),
    "select_task": ({"type", "name", "params"}, {"type", "name"}),
    "set_plasticity": ({"type", "enabled"}, {"type", "enabled"}),
    "set_structural_plasticity": ({"type", "enabled"}, {"type", "enabled"}),
    "apply_lesion": (
        {
            "type",
            "target",
            "mode",
            "kind",
            "center",
            "radius",
            "region",
            "src_region",
            "dst_region",
            "fraction",
        },
        {"type"},
    ),
    "create_snapshot": ({"type", "name", "path"}, {"type"}),
    "resume_checkpoint": ({"type", "path", "snapshot_name"}, {"type"}),
    "request_cell_details": ({"type", "cell_id"}, {"type", "cell_id"}),
    "request_pathways": (
        {"type", "source_id", "target_id", "mode", "max_depth", "max_nodes", "max_paths", "metric"},
        {"type"},
    ),
    "save_checkpoint": ({"type", "path"}, {"type"}),
    "evaluate_snapshot": ({"type", "snapshot_name", "steps", "task", "seed", "probe_mappings"}, {"type"}),
    "set_online_learning": ({"type", "enabled"}, {"type", "enabled"}),
    "report_viewer_metrics": ({"type", "fps"}, {"type", "fps"}),
}


class CommandValidationError(ValueError):
    pass


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def validate_command(
    cmd: Any, n_allocated: int, region_names: list[str]
) -> dict[str, Any]:
    """Validate command schema and values; return normalized command dict.

    Raises CommandValidationError with a clear message on any violation.
    """
    if not isinstance(cmd, dict):
        raise CommandValidationError("Command must be a JSON object")
    ctype = cmd.get("type")
    if not isinstance(ctype, str) or ctype not in COMMAND_SCHEMAS:
        raise CommandValidationError(f"Unknown command type {ctype!r}; expected one of {sorted(COMMAND_SCHEMAS)}")
    allowed, required = COMMAND_SCHEMAS[ctype]
    keys = set(cmd.keys())
    unknown = keys - allowed
    if unknown:
        raise CommandValidationError(f"Unknown field(s) for {ctype}: {sorted(unknown)}")
    missing = required - keys
    if missing:
        raise CommandValidationError(f"Missing required field(s) for {ctype}: {sorted(missing)}")

    out = dict(cmd)

    if ctype == "start":
        if "speed" in out and (not _is_num(out["speed"]) or out["speed"] < 0):
            raise CommandValidationError("start.speed must be a finite number >= 0 (steps/s, 0 = unlimited)")
    elif ctype == "set_speed":
        if not _is_num(out["speed"]) or out["speed"] < 0 or out["speed"] > 1e8:
            raise CommandValidationError("set_speed.speed must be in [0, 1e8] steps/s")
    elif ctype in ("set_plasticity", "set_structural_plasticity", "set_online_learning"):
        if not isinstance(out["enabled"], bool):
            raise CommandValidationError(f"{ctype}.enabled must be a boolean")
    elif ctype == "stimulate":
        selectors = [k for k in ("cell_ids", "region", "center") if k in out]
        if not selectors:
            raise CommandValidationError("stimulate requires one of cell_ids, region, or center (+radius)")
        if "cell_ids" in out:
            ids = out["cell_ids"]
            if not isinstance(ids, list) or len(ids) == 0:
                raise CommandValidationError("stimulate.cell_ids must be a non-empty list of cell ids")
            if len(ids) > 100000:
                raise CommandValidationError("stimulate.cell_ids too large (max 100000)")
            for cid in ids:
                if not _is_int(cid) or cid < 0 or cid >= n_allocated:
                    raise CommandValidationError(f"stimulate cell id {cid!r} out of range [0, {n_allocated})")
        if "region" in out:
            rid = resolve_region_id(out["region"], region_names)  # raises ValueError -> wrapped below
            out["region_id"] = rid
        if "center" in out:
            c = out["center"]
            if not isinstance(c, list) or len(c) != 3 or not all(_is_num(v) for v in c):
                raise CommandValidationError("stimulate.center must be [x, y, z] finite numbers")
            if "radius" not in out or not _is_num(out["radius"]) or out["radius"] <= 0:
                raise CommandValidationError("stimulate with center requires radius > 0")
        if "radius" in out and (not _is_num(out["radius"]) or out["radius"] <= 0):
            raise CommandValidationError("stimulate.radius must be > 0")
        val = out.get("value", 1.5)
        if not _is_num(val) or abs(val) > 100.0:
            raise CommandValidationError("stimulate.value must be finite with |value| <= 100")
        out["value"] = float(val)
        dur = out.get("duration", 10)
        if not _is_int(dur) or dur < 1 or dur > 1_000_000:
            raise CommandValidationError("stimulate.duration must be an integer in [1, 1000000]")
        out["duration"] = dur
        kind = out.get("kind", "activation")
        if kind not in ("activation", "sensory"):
            raise CommandValidationError("stimulate.kind must be 'activation' or 'sensory'")
        out["kind"] = kind
        ch = out.get("channel", 0)
        if not _is_int(ch) or ch < 0 or ch > 64:
            raise CommandValidationError("stimulate.channel must be an integer in [0, 64]")
        out["channel"] = ch
        frac = out.get("fraction")
        if frac is not None and (not _is_num(frac) or not (0.0 < frac <= 1.0)):
            raise CommandValidationError("stimulate.fraction must be in (0, 1]")
    elif ctype == "select_task":
        if out["name"] not in TASK_NAMES:
            raise CommandValidationError(f"select_task.name must be one of {list(TASK_NAMES)}")
        if "params" in out and not isinstance(out["params"], dict):
            raise CommandValidationError("select_task.params must be an object")
    elif ctype == "apply_lesion":
        target = out.get("target", "cells")
        if target not in ("cells", "synapses"):
            raise CommandValidationError("apply_lesion.target must be 'cells' or 'synapses'")
        mode = out.get("mode", "sphere")
        valid_modes = ("sphere", "region", "between", "random") if target == "synapses" else ("sphere", "region", "random")
        if mode not in valid_modes:
            raise CommandValidationError(f"apply_lesion.mode must be one of {valid_modes} for target={target}")
        if mode == "sphere":
            c = out.get("center")
            if not isinstance(c, list) or len(c) != 3 or not all(_is_num(v) for v in c):
                raise CommandValidationError("sphere lesion requires center [x, y, z] finite numbers")
            if "radius" not in out or not _is_num(out["radius"]) or out["radius"] <= 0 or out["radius"] > 10.0:
                raise CommandValidationError("sphere lesion requires radius in (0, 10]")
        if mode == "region":
            if "region" not in out:
                raise CommandValidationError("region lesion requires region")
            try:
                out["region"] = resolve_region_id(out["region"], region_names)
            except ValueError as e:
                raise CommandValidationError(str(e))
        if mode == "between":
            if "src_region" not in out:
                raise CommandValidationError("between lesion requires src_region")
            try:
                out["src_region"] = resolve_region_id(out["src_region"], region_names)
                if out.get("dst_region") is not None:
                    out["dst_region"] = resolve_region_id(out["dst_region"], region_names)
            except ValueError as e:
                raise CommandValidationError(str(e))
        frac = out.get("fraction", 1.0)
        if not _is_num(frac) or not (0.0 < frac <= 1.0):
            raise CommandValidationError("apply_lesion.fraction must be in (0, 1]")
        out["fraction"] = float(frac)
        kind = out.get("kind", "ablate")
        if kind not in ("ablate", "silence"):
            raise CommandValidationError("apply_lesion.kind must be 'ablate' or 'silence'")
        out["kind"] = kind
    elif ctype == "create_snapshot":
        if "name" in out and (not isinstance(out["name"], str) or not out["name"] or len(out["name"]) > 128):
            raise CommandValidationError("create_snapshot.name must be a non-empty string (<=128 chars)")
        if "path" in out and (not isinstance(out["path"], str) or not out["path"]):
            raise CommandValidationError("create_snapshot.path must be a non-empty string")
    elif ctype == "resume_checkpoint":
        has_path = "path" in out and out["path"] is not None
        has_snap = "snapshot_name" in out and out["snapshot_name"] is not None
        if has_path == has_snap:
            raise CommandValidationError("resume_checkpoint requires exactly one of path or snapshot_name")
        if has_path and (not isinstance(out["path"], str) or not out["path"]):
            raise CommandValidationError("resume_checkpoint.path must be a non-empty string")
        if has_snap and not isinstance(out["snapshot_name"], str):
            raise CommandValidationError("resume_checkpoint.snapshot_name must be a string")
    elif ctype == "request_cell_details":
        cid = out["cell_id"]
        if not _is_int(cid) or cid < 0 or cid >= n_allocated:
            raise CommandValidationError(f"cell_id {cid!r} out of range [0, {n_allocated})")
    elif ctype == "request_pathways":
        has_src = "source_id" in out and out["source_id"] is not None
        has_tgt = "target_id" in out and out["target_id"] is not None
        if not has_src:
            raise CommandValidationError("request_pathways requires source_id")
        if not _is_int(out["source_id"]) or not (0 <= out["source_id"] < n_allocated):
            raise CommandValidationError(f"source_id out of range [0, {n_allocated})")
        if has_tgt and (not _is_int(out["target_id"]) or not (0 <= out["target_id"] < n_allocated)):
            raise CommandValidationError(f"target_id out of range [0, {n_allocated})")
        mode = out.get("mode")
        if mode is None:
            mode = "between" if has_tgt else "both"
            out["mode"] = mode
        if mode not in ("upstream", "downstream", "both", "between"):
            raise CommandValidationError("mode must be upstream, downstream, both, or between")
        if mode == "between" and not has_tgt:
            raise CommandValidationError("mode='between' requires target_id")
        md = out.get("max_depth", 4 if mode != "between" else 8)
        if not _is_int(md) or md < 1 or md > 32:
            raise CommandValidationError("max_depth must be integer in [1, 32]")
        out["max_depth"] = md
        mn = out.get("max_nodes", 300)
        if not _is_int(mn) or mn < 1 or mn > 20000:
            raise CommandValidationError("max_nodes must be integer in [1, 20000]")
        out["max_nodes"] = mn
        mp = out.get("max_paths", 5)
        if not _is_int(mp) or mp < 1 or mp > 50:
            raise CommandValidationError("max_paths must be integer in [1, 50]")
        out["max_paths"] = mp
        metric = out.get("metric", "strongest")
        if metric not in ("strongest", "length", "hops"):
            raise CommandValidationError("metric must be strongest, length, or hops")
        out["metric"] = metric
    elif ctype == "save_checkpoint":
        if "path" in out and (not isinstance(out["path"], str) or not out["path"]):
            raise CommandValidationError("save_checkpoint.path must be a non-empty string")
    elif ctype == "evaluate_snapshot":
        if "snapshot_name" in out and not isinstance(out["snapshot_name"], str):
            raise CommandValidationError("snapshot_name must be a string")
        if "steps" in out and (not _is_int(out["steps"]) or out["steps"] < 1 or out["steps"] > 200000):
            raise CommandValidationError("evaluate_snapshot.steps must be integer in [1, 200000]")
        if "task" in out and out["task"] not in TASK_NAMES:
            raise CommandValidationError(f"evaluate_snapshot.task must be one of {list(TASK_NAMES)}")
        if "seed" in out and not _is_int(out["seed"]):
            raise CommandValidationError("evaluate_snapshot.seed must be an integer")
        if "probe_mappings" in out and not isinstance(out["probe_mappings"], bool):
            raise CommandValidationError("probe_mappings must be boolean")
    elif ctype == "report_viewer_metrics":
        if not _is_num(out["fps"]) or out["fps"] < 0 or out["fps"] > 10000:
            raise CommandValidationError("fps must be in [0, 10000]")

    return out


class BrainRuntime:
    """Owns canonical organism state and advances one continuous lifetime."""

    def __init__(
        self,
        cfg: BrainConfig | dict[str, Any] | str | Path | None = None,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
        event_log_path: str | None = None,
        build: bool = True,
    ):
        if cfg is None:
            cfg_obj = BrainConfig.from_dict({})
        elif isinstance(cfg, BrainConfig):
            cfg_obj = cfg
        elif isinstance(cfg, (str, Path)):
            cfg_obj = load_config(cfg)
        elif isinstance(cfg, dict):
            cfg_obj = BrainConfig.from_dict(cfg)
        else:
            raise TypeError(f"Unsupported cfg type {type(cfg)}")

        self.cfg: BrainConfig = cfg_obj
        dev_req = str(device) if device is not None else cfg_obj.device
        self.device: torch.device = resolve_device(dev_req)
        self.cfg.device = str(self.device)
        if dtype is None:
            self.dtype: torch.dtype = resolve_dtype(cfg_obj.dtype)
        elif isinstance(dtype, str):
            self.dtype = resolve_dtype(dtype)
        else:
            self.dtype = dtype

        self.lock = threading.RLock()
        self.events = EventBus(jsonl_path=event_log_path)
        self.metrics = MetricsCollector(len(cfg_obj.geometry.region_names), cfg_obj.budgets.max_cells)
        self.lesion_tracker = LesionTracker()

        self.running = False
        self.speed_steps_per_sec = float(cfg_obj.default_speed_steps_per_sec)
        self.plasticity_enabled = bool(cfg_obj.plasticity.enabled)
        self.structural_enabled = bool(cfg_obj.structural.enabled)
        self.online_learning_enabled = bool(cfg_obj.learner.enabled)
        self.is_evaluation_clone = False
        self.state_epoch = 1
        self.diverged = False
        self.nonfinite_events_total = 0
        self.checkpoint_count = 0
        self.synapses_revision = 1

        self.state: OrganismState | None = None
        self.spatial: SpatialIndex | None = None
        self.activity_engine: ActivityEngine | None = None
        self.plasticity_engine: PlasticityEngine | None = None
        self.structural_engine: StructuralEngine | None = None
        self.development_engine: DevelopmentEngine | None = None
        self.learner: OnlineLearner | None = None
        self.task = None
        self.rng: RngBundle = RngBundle(cfg_obj.seed)

        self.delay_buffer: torch.Tensor | None = None
        self.active_stimuli: list[dict[str, Any]] = []
        self._stim_counter = 0
        self.saved_snapshots: dict[str, dict[str, Any]] = {}
        self.command_log: deque[dict[str, Any]] = deque(maxlen=500)

        self.trace_buf = torch.zeros(
            (cfg_obj.budgets.max_cells, cfg_obj.trace_length), dtype=torch.float32, device="cpu"
        )
        self.trace_steps = torch.full((cfg_obj.trace_length,), -1, dtype=torch.long, device="cpu")
        self.trace_idx = 0
        self.trace_filled = 0

        self._geom_cache_version: int | None = None
        self._geom_edge_index: torch.Tensor | None = None
        self._geom_mean_edge_feat: torch.Tensor | None = None
        self._geom_msg_cache: torch.Tensor | None = None
        self._geom_act_cache: torch.Tensor | None = None
        self._geom_msg_cache_step = -1

        self._adj_cache_key: tuple[int, int] | None = None
        self._adj_cache: dict[str, np.ndarray] | None = None
        self._last_struct_metrics: dict[str, Any] | None = None
        self._conn_cache_by_case: dict[int, dict[str, Any]] = {}
        self._last_fb = None
        self._last_outputs: torch.Tensor | None = None
        self._last_outputs_detached: torch.Tensor | None = None
        self._cur_sensory: torch.Tensor | None = None
        self._cur_external_drive: torch.Tensor | None = None
        self._cur_context: dict[str, Any] = {}
        self._pending_episode_reset = False
        self._last_task_metrics: dict[str, Any] = {}
        self._last_dev_report: dict[str, Any] = {}
        self._last_learner_info: dict[str, Any] = {}
        self._pending_created_pairs: list[list[int]] = []
        self._pending_pruned_pairs: list[list[int]] = []
        self._pending_created_truncated = False
        self._pending_pruned_truncated = False
        self._new_task_samples: list[tuple[int, float, float]] = []
        self._stage_time_accum: dict[str, float] = {}
        self._stage_time_count = 0
        self._viewer_fps = 0.0
        self.reward_ema = 0.0
        self.latency_ema: float | None = None
        self._prev_metric_input_abs: float | None = None
        self._prev_metric_out_abs: float | None = None
        self._last_sensory_jump_step: int | None = None
        self._process = psutil.Process()

        self.last_step_stage_trace: list[str] = []
        self.stage_observer: Callable[[str, "BrainRuntime", int], None] | None = None
        self._divergence_warn_step = -1

        if build:
            self._build_initial()

    def _build_initial(self) -> None:
        cfg = self.cfg
        self.state, self.spatial, build_info = build_fixed_organism_state(
            cfg, self.device, self.dtype, self.rng
        )
        self.build_info = build_info
        self.activity_engine = ActivityEngine(cfg, self.device, self.dtype)
        self.activity_engine.refresh_topology_scales(self.state.synapses, cfg)
        self.plasticity_engine = PlasticityEngine(cfg)
        self.structural_engine = StructuralEngine(cfg)
        self.development_engine = DevelopmentEngine(cfg, self.device, self.dtype)
        self.learner = OnlineLearner(cfg, self.activity_engine.rule, self.device)
        self.task = create_task(cfg, self.state.cells, self.rng)
        if cfg.activity.max_delay > 0:
            self.delay_buffer = torch.zeros(
                (cfg.activity.max_delay + 1, cfg.budgets.max_cells), dtype=self.dtype, device=self.device
            )
        self._ensure_geometric_cache()
        with torch.no_grad():
            self._refresh_metrics(force_structure=True)

    @property
    def n_allocated(self) -> int:
        return self.state.cells.n_allocated if self.state is not None else 0

    @property
    def lifetime_step(self) -> int:
        return int(self.state.lifetime_step) if self.state is not None else 0

    @classmethod
    def from_checkpoint(
        cls,
        source: str | Path | dict[str, Any],
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
    ) -> "BrainRuntime":
        payload = load_checkpoint_file(source, map_location="cpu") if isinstance(source, (str, Path)) else source
        cfg = BrainConfig.from_dict(payload["config"])
        if device is not None:
            cfg.device = str(resolve_device(str(device)))
        rt = cls(cfg, device=device, dtype=dtype, build=False)
        with rt.lock:
            load_payload_into_runtime(rt, payload)
            rt._ensure_geometric_cache()
            rt._refresh_metrics(force_structure=True)
        return rt

    # ------------------------------------------------------------------ stepping

    def _run_stage(self, name: str, fn: Callable[[], None], s: int) -> None:
        t0 = time.perf_counter()
        self.last_step_stage_trace.append(name)
        fn()
        dt = time.perf_counter() - t0
        self._stage_time_accum[name] = self._stage_time_accum.get(name, 0.0) + dt
        if self.stage_observer is not None:
            self.stage_observer(name, self, s)

    def _step_one(self) -> None:
        s = int(self.state.lifetime_step) + 1
        self.state.lifetime_step = s
        self.last_step_stage_trace = []
        self._stage_time_count += 1
        learner_active = self.online_learning_enabled

        t_step0 = time.perf_counter()
        self._run_stage(STAGE_NAMES[0], lambda: self._stage_env_inputs(s), s)
        if learner_active:
            with torch.enable_grad():
                self._run_stage(STAGE_NAMES[1], lambda: self._stage_activity(s), s)
        else:
            with torch.no_grad():
                self._run_stage(STAGE_NAMES[1], lambda: self._stage_activity(s), s)
        self._run_stage(STAGE_NAMES[2], lambda: self._stage_read_outputs(s), s)
        if learner_active:
            with torch.enable_grad():
                self._run_stage(STAGE_NAMES[3], lambda: self._stage_feedback(s), s)
        else:
            with torch.no_grad():
                self._run_stage(STAGE_NAMES[3], lambda: self._stage_feedback(s), s)
        with torch.no_grad():
            self._run_stage(STAGE_NAMES[4], lambda: self._stage_plasticity(s), s)
        if learner_active:
            with torch.enable_grad():
                self._run_stage(STAGE_NAMES[5], lambda: self._stage_online_learner(s), s)
        else:
            self._run_stage(STAGE_NAMES[5], lambda: self._stage_online_learner_noop(s), s)
        with torch.no_grad():
            self._run_stage(STAGE_NAMES[6], lambda: self._stage_structural(s), s)
        with torch.no_grad():
            self._run_stage(STAGE_NAMES[7], lambda: self._stage_development(s), s)
        with torch.no_grad():
            self._run_stage(STAGE_NAMES[8], lambda: self._stage_metrics(s), s)
        self._run_stage(STAGE_NAMES[9], lambda: self._stage_emit(s), s)

        dt_step = max(time.perf_counter() - t_step0, 1e-7)
        inst_sps = 1.0 / dt_step
        m = self.metrics.steps_per_second_ema
        self.metrics.steps_per_second_ema = inst_sps if m <= 0 else (0.95 * m + 0.05 * inst_sps)

    def step(self, n: int = 1) -> dict[str, Any]:
        if not isinstance(n, int) or n < 0:
            raise ValueError("n must be a non-negative integer")
        with self.lock:
            for _ in range(n):
                self._step_one()
            if n > 0:
                with torch.no_grad():
                    self._refresh_metrics(force_structure=False)
            return dict(self.metrics.latest)

    def step_batch(self, max_steps: int, max_duration_ms: float = 12.0) -> int:
        """Run up to max_steps or until wall-time budget exceeded (releases lock after).

        Used by server simulation worker so viewer remains responsive even when
        individual simulation steps are slow.
        """
        done = 0
        with self.lock:
            if not self.running or self.state is None:
                return 0
            t0 = time.perf_counter()
            budget_s = max_duration_ms / 1000.0
            while done < max_steps:
                self._step_one()
                done += 1
                if (time.perf_counter() - t0) >= budget_s and done >= 1:
                    break
        return done

    def _flush_learner_boundary(self, s: int) -> None:
        if self.learner is not None and self.learner.steps_in_window > 0:
            with torch.enable_grad():
                self.learner.flush(s, self.state.cells, self.state.synapses, self.events)
        self.state.detach()

    # ------------------------------------------------------------------ stages

    def _stage_env_inputs(self, s: int) -> None:
        cells = self.state.cells
        n_alloc = cells.n_allocated
        if self._pending_episode_reset:
            # Explicit control experiment only (task.episodic_reset_control=True):
            # resets hidden & activation, NEVER weights, topology, positions or clock.
            cells.hidden = torch.zeros_like(cells.hidden)
            cells.activation = torch.zeros_like(cells.activation)
            self.events.emit(
                s,
                "control",
                "episodic_reset_control",
                values={"episode_index": self.task.episode_index if self.task else None, "lifetime_step": s},
            )
            self._pending_episode_reset = False

        pkg = self.task.write_inputs(s, cells)
        sensory = pkg.sensory
        ext_drive = pkg.external_drive

        # Expire finished external stimuli
        self.active_stimuli = [st for st in self.active_stimuli if int(st["end_step"]) >= s]
        if self.active_stimuli:
            st_sens = torch.zeros_like(sensory)
            st_drive = torch.zeros_like(ext_drive)
            for st in self.active_stimuli:
                if int(st["start_step"]) <= s <= int(st["end_step"]):
                    idx = torch.as_tensor(st["cells"], dtype=torch.long, device=self.device)
                    val = float(st["value"])
                    if st["kind"] == "activation":
                        st_drive[idx] += val
                    else:
                        ch = int(st["channel"]) % sensory.shape[1]
                        st_sens[idx, ch] += val
            sensory = sensory + st_sens
            ext_drive = ext_drive + st_drive

        self._cur_sensory = sensory
        self._cur_external_drive = ext_drive
        self._cur_context = pkg.context

    def _ensure_geometric_cache(self) -> None:
        gv = self.state.geometry_version
        if self._geom_cache_version == gv and self._geom_edge_index is not None:
            return
        cells = self.state.cells
        gidx, _ = compute_geometric_graph(
            self.cfg, cells, self.spatial, gv, self.device, self.dtype
        )
        self._geom_edge_index = gidx
        self._geom_mean_edge_feat = self.activity_engine.compute_mean_geom_edge_feat(
            cells.position, gidx, cells.n_allocated
        )
        self._geom_cache_version = gv
        self._geom_msg_cache = None
        self._geom_act_cache = None
        self._geom_msg_cache_step = -1

    def _stage_activity(self, s: int) -> None:
        self._ensure_geometric_cache()
        a_cfg = self.cfg.activity
        cells = self.state.cells
        n_alloc = cells.n_allocated
        # Presynaptic activity BEFORE this step's update: the exact a(t-1) driving
        # this step's synaptic messages and synaptic-potential readout.
        self._last_pre_act_full = (cells.activation * cells.alpha).detach().clone()

        use_geom_cache = a_cfg.geom_interval > 1 and self._geom_msg_cache is not None and (s - self._geom_msg_cache_step) < a_cfg.geom_interval
        res = self.activity_engine.fast_step(
            cells=cells,
            synapses=self.state.synapses,
            geom_edge_index=self._geom_edge_index,
            geom_mean_edge_feat=self._geom_mean_edge_feat,
            sensory=self._cur_sensory,
            external_drive=self._cur_external_drive,
            delay_buffer=self.delay_buffer,
            lifetime_step=s,
            rng=self.rng,
            geom_msg_cached=self._geom_msg_cache if use_geom_cache else None,
            geom_act_cached=self._geom_act_cache if use_geom_cache else None,
        )
        cells.hidden = res["hidden"]
        cells.activation = res["activation"]
        cells.alpha = res["alpha"]
        self.delay_buffer = res["delay_buffer"]
        self._last_syn_msg = res["syn_msg"]
        pad_len = self.cfg.budgets.max_cells - int(res["syn_msg"].shape[0])
        self._last_syn_msg_full = (
            torch.cat([res["syn_msg"], torch.zeros(pad_len, dtype=res["syn_msg"].dtype, device=res["syn_msg"].device)], dim=0)
            if pad_len > 0
            else res["syn_msg"]
        )
        if a_cfg.geom_interval > 1 and (not use_geom_cache):
            self._geom_msg_cache = res["geom_msg"].detach()
            self._geom_act_cache = res["geom_act"].detach()
            self._geom_msg_cache_step = s

        # Cell age and last_active bookkeeping (always update regardless of plasticity toggle)
        alive = cells.alive[:n_alloc]
        new_age = cells.age[:n_alloc] + alive.long()
        cells.age = torch.cat([new_age, cells.age[n_alloc:]], dim=0)
        last_act_val = (cells.activation[:n_alloc] * cells.alpha[:n_alloc]).abs() > self.cfg.structural.active_edge_threshold
        la_new = torch.where(
            last_act_val,
            torch.full_like(cells.last_active[:n_alloc], float(s)),
            cells.last_active[:n_alloc],
        )
        cells.last_active = torch.cat([la_new, cells.last_active[n_alloc:]], dim=0)

        # Synapse age / last_active bookkeeping (always runs; see D7)
        self.state.synapses = self.plasticity_engine.update_bookkeeping(
            self.state.synapses, cells.activation, cells.alpha, s
        )
        self.metrics.update_ema_activity(cells.activation, cells.alive)

    def _stage_read_outputs(self, s: int) -> None:
        if self.cfg.task.readout_mode == "synaptic_potential":
            # Linear synaptic membrane current at output port cells (linear in weights)
            pot_ports = self._last_syn_msg_full[self.task.ports.output_port_cells]
            if self.plasticity_engine.rls_initialized and self.plasticity_engine.rls_bias is not None:
                rb = self.plasticity_engine.rls_bias
                expected_shape = (self.task.ports.num_output_channels, self.task.ports.ports_per_channel)
                if rb.numel() == expected_shape[0] * expected_shape[1] and self.plasticity_engine.rls_out_cells is not None and bool(torch.equal(self.plasticity_engine.rls_out_cells, self.task.ports.output_port_cells.reshape(-1))):
                    pot_ports = pot_ports + rb.view(expected_shape)
            alive_ports = self.state.cells.alive[self.task.ports.output_port_cells]
            denom = alive_ports.sum(dim=1).clamp(min=1).to(pot_ports.dtype)
            self._last_outputs = torch.where(
                alive_ports.any(dim=1),
                (pot_ports * alive_ports.to(pot_ports.dtype)).sum(dim=1) / denom,
                torch.zeros_like(denom),
            )
        else:
            self._last_outputs = self.task.read_outputs(self.state.cells.activation)
        self._last_outputs_detached = self._last_outputs.detach().clone()

    def _stage_feedback(self, s: int) -> None:
        fb = self.task.compute_feedback(s, self._cur_context, self._last_outputs, self.events)
        if fb.modulator.shape[0] != self.state.cells.max_cells:
            raise RuntimeError(f"Task returned modulator of length {fb.modulator.shape[0]}, expected {self.state.cells.max_cells}")
        self._last_fb = fb
        self.metrics.record_task_sample(s, fb.loss_value, fb.correct, counted=fb.loss_active)
        if fb.loss_active:
            self._new_task_samples.append((s, fb.loss_value, fb.correct))
        self.reward_ema = 0.95 * self.reward_ema + 0.05 * float(fb.reward)
        self._last_task_metrics = dict(fb.metrics)
        if fb.episode_ended and self.cfg.task.episodic_reset_control:
            self._pending_episode_reset = True

    def _stage_plasticity(self, s: int) -> None:
        if not self.plasticity_enabled or (s % self.cfg.plasticity_interval) != 0:
            return
        syn = self.plasticity_engine.update_eligibility(
            self.state.synapses, self.state.cells.activation, self.state.cells.alpha
        )
        rls_ctx = None
        if self._last_fb is not None and self._last_fb.loss_active and self._last_fb.targets is not None:
            rls_ctx = {
                "targets": self._last_fb.targets,
                "pre_act": self._last_pre_act_full,
                "out_port_groups": self.task.ports.output_port_cells,
                "output_cell_channel": self.task.ports.output_cell_to_channel,
                "readout_scale": self.cfg.activity.synaptic_gain * self.activity_engine.in_degree_scale,
                "n_slots": self.state.cells.n_allocated,
            }
        syn, stats = self.plasticity_engine.apply_weight_update(
            syn,
            self._last_fb.modulator,
            s,
            self.events,
            global_signal=self._last_fb.reward,
            rls_context=rls_ctx,
        )
        self.state.synapses = syn
        self.metrics.last_weight_delta_mean = stats["weight_delta_mean"]
        self.metrics.last_weight_delta_abs_max = stats["weight_delta_abs_max"]

    def _stage_online_learner(self, s: int) -> None:
        info = self.learner.step_window(
            self._last_fb.loss_tensor if self._last_fb is not None else None,
            s,
            self.state.cells,
            self.state.synapses,
            self.events,
        )
        self._last_learner_info = info

    def _stage_online_learner_noop(self, s: int) -> None:
        if self.learner is not None and self.learner.steps_in_window > 0:
            self.state.detach()
            self.learner.reset_window()

    def _stage_structural(self, s: int) -> None:
        sc = self.cfg.structural
        if not self.structural_enabled or (s % sc.interval) != 0:
            return
        if self.state.phase != "mature" and not self.cfg.development.structural_during_development:
            return
        self._flush_learner_boundary(s)
        syn, rep = self.structural_engine.structural_step(
            self.state.cells, self.state.synapses, self.spatial, s, self.rng, self.events
        )
        self.state.synapses = syn
        self.metrics.cumulative_created += int(rep["created"])
        self.metrics.cumulative_pruned += int(rep["pruned"])
        self._record_delta_pairs(rep["created_pairs"], rep["pruned_pairs"])
        if rep["topology_changed"]:
            self.synapses_revision += 1
            self.activity_engine.refresh_topology_scales(syn, self.cfg)
            self._adj_cache_key = None

    def _record_delta_pairs(self, created: list, pruned: list) -> None:
        cap = 20000
        if created:
            room = max(0, cap - len(self._pending_created_pairs))
            if len(created) > room:
                self._pending_created_truncated = True
            self._pending_created_pairs.extend(created[:room])
        if pruned:
            room = max(0, cap - len(self._pending_pruned_pairs))
            if len(pruned) > room:
                self._pending_pruned_truncated = True
            self._pending_pruned_pairs.extend(pruned[:room])

    def _stage_development(self, s: int) -> None:
        d_cfg = self.cfg.development
        if (s % d_cfg.interval) != 0:
            return
        if self.state.phase != "developing" and not d_cfg.regeneration_enabled:
            return
        self._flush_learner_boundary(s)
        rep = self.development_engine.step(self.state, self.spatial, self.rng, self.events)
        self._last_dev_report = rep
        self.metrics.cumulative_created += int(rep.get("synapses_added", 0))
        self.metrics.cumulative_pruned += int(rep.get("synapses_removed_with_dead", 0))
        if (
            rep.get("births", 0)
            or rep.get("deaths", 0)
            or rep.get("synapses_added", 0)
            or rep.get("synapses_removed_with_dead", 0)
        ):
            self.synapses_revision += 1
            self.activity_engine.refresh_topology_scales(self.state.synapses, self.cfg)
            self._adj_cache_key = None
        if rep.get("active"):
            self._ensure_geometric_cache()

    def _record_trace(self, s: int) -> None:
        idx = self.trace_idx
        self.trace_buf[:, idx].copy_(self.state.cells.activation.detach().to("cpu", dtype=torch.float32))
        self.trace_steps[idx] = int(s)
        self.trace_idx = (idx + 1) % self.cfg.trace_length
        self.trace_filled = min(self.trace_filled + 1, self.cfg.trace_length)

    def _trace_history(self, cell_id: int) -> dict[str, list]:
        L = self.cfg.trace_length
        if self.trace_filled == 0:
            return {"steps": [], "activation": []}
        slots = [(self.trace_idx - self.trace_filled + k) % L for k in range(self.trace_filled)]
        steps_t = self.trace_steps[slots].tolist()
        vals_t = self.trace_buf[cell_id, slots].tolist()
        return {"steps": [int(x) for x in steps_t], "activation": [round(float(x), 5) for x in vals_t]}

    def _stage_metrics(self, s: int) -> None:
        cells = self.state.cells
        n_alloc = cells.n_allocated
        if s % self.cfg.nonfinite_check_interval == 0 or s == 1:
            nonfinite = int((~torch.isfinite(cells.activation[:n_alloc])).sum().item()) + int(
                (~torch.isfinite(cells.hidden[:n_alloc])).sum().item()
            )
            if nonfinite > 0:
                self.nonfinite_events_total += 1
                self.diverged = True
                halted = False
                if self.cfg.halt_on_nonfinite and self.running:
                    self.running = False
                    halted = True
                elif self.cfg.halt_on_nonfinite:
                    halted = True
                if (s - self._divergence_warn_step) >= self.cfg.metrics_interval or self._divergence_warn_step < 0:
                    self._divergence_warn_step = s
                    self.events.emit(
                        s,
                        "numerical_warning",
                        "non_finite_state",
                        values={
                            "nonfinite_values": nonfinite,
                            "nonfinite_events_total": self.nonfinite_events_total,
                            "halted": halted,
                            "checkpoint_restored": False,
                        },
                    )
                if self.cfg.halt_on_nonfinite:
                    self.running = False

        if s % self.cfg.trace_interval == 0 or s == 1:
            self._record_trace(s)

        if s % self.cfg.metrics_interval == 0 or s == 1:
            if self.lesion_tracker.cases:
                am_pre = self.metrics.activity_metrics(cells)
                tm_pre = self.metrics.task_metrics(self.task.chance_level if self.task else 0.5)
                self.lesion_tracker.update_from_sample(
                    s,
                    cells,
                    self.state.synapses,
                    list(self._new_task_samples),
                    tm_pre["task_accuracy_rolling"],
                    tm_pre["task_loss_rolling"],
                    am_pre["mean_abs_activation"],
                    int(self.metrics.cumulative_created),
                )
            self._new_task_samples.clear()
            self._refresh_metrics(force_structure=False)
            am = self.metrics.latest
            self.metrics.history.append(
                {
                    "step": s,
                    "loss": am.get("task_loss_rolling", 0.0),
                    "acc": am.get("task_accuracy_rolling", 0.0),
                    "abs_act": am.get("mean_abs_activation", 0.0),
                    "synapses": am.get("synapse_count", 0),
                    "created": self.metrics.cumulative_created,
                    "pruned": self.metrics.cumulative_pruned,
                    "alive": am.get("alive_cells", 0),
                }
            )

    def _stage_emit(self, s: int) -> None:
        auto_int = self.cfg.checkpoints.auto_interval
        if auto_int > 0 and (s % auto_int) == 0:
            path = Path(self.cfg.checkpoints.dir) / f"auto_step_{s}.pt"
            self.save_checkpoint(path, emit_event=True, is_auto=True)

    def _refresh_metrics(self, force_structure: bool = False) -> None:
        s = int(self.state.lifetime_step)
        cfg = self.cfg
        cells = self.state.cells
        syn = self.state.synapses
        act_m = self.metrics.activity_metrics(cells)
        task_m = self.metrics.task_metrics(self.task.chance_level if self.task else 0.5)

        do_struct = force_structure or self._last_struct_metrics is None or (s % cfg.structure_metrics_interval) == 0
        if do_struct:
            self._last_struct_metrics = self.metrics.structure_metrics(cells, syn, s, compute_components=True)
            self._last_struct_metrics["step_computed"] = s
            # Update connectivity caches per lesion case on structure cadence
            full_ls = self.lesion_tracker.summary(s, compute_connectivity=True)
            for c in full_ls:
                self._conn_cache_by_case[c["id"]] = {
                    k: c[k]
                    for k in (
                        "jaccard_with_pre_lesion",
                        "edges_shared_with_pre_lesion",
                        "pre_lesion_edges_no_longer_present",
                        "original_lost_edges_reformed",
                        "still_missing_lesion_edges",
                        "synaptic_regrowth_fraction_of_lost",
                    )
                    if k in c
                }
        st_m = dict(self._last_struct_metrics)
        st_m["synapse_count"] = int(len(syn))
        st_m["connected_components_computed_at_step"] = self._last_struct_metrics.get("step_computed")

        # lesion summaries (connectivity from cache, scalar recovery fields fresh)
        case_summaries = self.lesion_tracker.summary(s, compute_connectivity=False)
        for c in case_summaries:
            conn = self._conn_cache_by_case.get(c["id"])
            if conn:
                c.update(conn)
                if "anatomical" in c:
                    c["anatomical"]["exact_lost_edge_reformation_fraction"] = conn.get("synaptic_regrowth_fraction_of_lost")

        timings = {}
        if self._stage_time_count > 0:
            timings = {
                k: round(v / self._stage_time_count * 1000.0, 4)
                for k, v in self._stage_time_accum.items()
            }
        self._stage_time_accum = {}
        self._stage_time_count = 0

        rss_mb = self._process.memory_info().rss / (1024.0 * 1024.0)
        tensors = [
            cells.hidden,
            cells.position,
            cells.activation,
            syn.weight,
            syn.eligibility,
            syn.structural_strength,
        ]
        t_mem_mb = self.metrics.tensor_memory_mb(tensors)

        merged = {
            **act_m,
            **task_m,
            **st_m,
            "lifetime_step": s,
            "phase": self.state.phase,
            "dev_ticks": int(self.state.dev_ticks),
            "running": bool(self.running),
            "speed_steps_per_sec": float(self.speed_steps_per_sec),
            "plasticity_enabled": bool(self.plasticity_enabled),
            "structural_enabled": bool(self.structural_enabled),
            "online_learning_enabled": bool(self.online_learning_enabled),
            "sim_steps_per_second": round(float(self.metrics.steps_per_second_ema), 3),
            "viewer_fps": round(float(self._viewer_fps), 3),
            "event_queue_size": int(self.events.pending_count()),
            "memory_rss_mb": round(rss_mb, 3),
            "tensor_state_mb": round(t_mem_mb, 4),
            "spatial_index_rebuild_ms": round(float(self.spatial.last_rebuild_ms), 4),
            "spatial_index_rebuilds": int(self.spatial.rebuild_count),
            "checkpoint_duration_ms": round(float(self.metrics.checkpoint_duration_ms), 3),
            "checkpoint_count": int(self.checkpoint_count),
            "numerical_warnings": int(self.events.cause_counts.get("non_finite_state", 0))
            + int(self.events.cause_counts.get("non_finite_gradient", 0)),
            "nonfinite_events_total": int(self.nonfinite_events_total),
            "synapses_created_total": int(self.metrics.cumulative_created),
            "synapses_pruned_total": int(self.metrics.cumulative_pruned),
            "synapses_revision": int(self.synapses_revision),
            "geometry_version": int(self.state.geometry_version),
            "compute_per_correct_response_steps": (
                round(self.task.compute_steps_per_correct(), 4)
                if self.task and self.task.compute_steps_per_correct() is not None
                else None
            ),
            "sensory_output_latency_steps": self.latency_ema,
            "online_updates_total": int(self.learner.updates_total) if self.learner else 0,
            "online_grad_norm": round(float(self.learner.last_grad_norm), 6) if self.learner else 0.0,
            "online_window_loss": round(float(self.learner.last_window_loss), 6) if self.learner else 0.0,
            "lesions": case_summaries,
            "max_cells_budget": int(cfg.budgets.max_cells),
            "max_synapses_budget": int(cfg.budgets.max_synapses),
            "max_in_degree_budget": int(cfg.budgets.max_in_degree),
            "max_out_degree_budget": int(cfg.budgets.max_out_degree),
            "step_timings_ms": timings if timings else dict(self.metrics.latest.get("step_timings_ms", {})),
            "task_details": self._last_task_metrics,
            "reward_ema": round(float(self.reward_ema), 6),
            "latest_event_seq": int(self.events.seq_counter),
        }
        self.metrics.latest = merged

    # ------------------------------------------------------------------ checkpoints & clones

    def save_checkpoint(
        self, path: str | Path | None = None, emit_event: bool = True, is_auto: bool = False
    ) -> dict[str, Any]:
        with self.lock:
            self._flush_learner_boundary(self.lifetime_step)
            t0 = time.perf_counter()
            payload = build_runtime_payload(self)
            if path is None:
                path = Path(self.cfg.checkpoints.dir) / f"checkpoint_step_{self.lifetime_step}.pt"
            path = Path(path)
            save_ms = save_checkpoint_file(payload, path)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.metrics.checkpoint_duration_ms = dt_ms
            self.checkpoint_count += 1
            if is_auto:
                self._auto_ckpt_paths = getattr(self, "_auto_ckpt_paths", [])
                self._auto_ckpt_paths.append(str(path))
                keep = max(1, int(self.cfg.checkpoints.keep_last))
                while len(self._auto_ckpt_paths) > keep:
                    old = self._auto_ckpt_paths.pop(0)
                    try:
                        Path(old).unlink(missing_ok=True)
                    except OSError:
                        pass
            if emit_event:
                self.events.emit(
                    self.lifetime_step,
                    "checkpoint",
                    "checkpoint_saved",
                    ids={"path": str(path)},
                    values={"lifetime_step": self.lifetime_step, "duration_ms": round(dt_ms, 3), "auto": is_auto},
                )
            return {"ok": True, "path": str(path), "lifetime_step": self.lifetime_step, "duration_ms": round(dt_ms, 3)}

    def create_snapshot(self, name: str | None = None, path: str | None = None) -> dict[str, Any]:
        with self.lock:
            self._flush_learner_boundary(self.lifetime_step)
            s = self.lifetime_step
            snap_name = name or f"snap_step_{s}"
            payload = build_runtime_payload(self)
            self.saved_snapshots[snap_name] = payload
            saved_path = None
            if path is not None:
                save_checkpoint_file(payload, path)
                saved_path = str(path)
            self.events.emit(
                s,
                "snapshot",
                "snapshot_created",
                ids={"name": snap_name, "path": saved_path},
                values={"lifetime_step": s, "saved_to_disk": saved_path is not None},
            )
            return {"ok": True, "snapshot_name": snap_name, "path": saved_path, "lifetime_step": s}

    def resume_checkpoint(
        self, path: str | None = None, snapshot_name: str | None = None
    ) -> dict[str, Any]:
        with self.lock:
            if snapshot_name is not None:
                if snapshot_name not in self.saved_snapshots:
                    raise ValueError(f"Snapshot {snapshot_name!r} not found; available: {sorted(self.saved_snapshots)}")
                payload = self.saved_snapshots[snapshot_name]
                source_desc = f"snapshot:{snapshot_name}"
            elif path is not None:
                payload = load_checkpoint_file(path, map_location="cpu")
                source_desc = str(path)
            else:
                raise ValueError("resume_checkpoint needs path or snapshot_name")

            old_epoch = self.state_epoch
            self._flush_learner_boundary(self.lifetime_step)
            load_payload_into_runtime(self, payload)
            self.state_epoch = max(old_epoch, self.state_epoch) + 1
            self._ensure_geometric_cache()
            s = self.lifetime_step  # restored lifetime clock (NOT reset to 0)
            self.events.emit(
                s,
                "checkpoint",
                "checkpoint_resumed",
                values={"source": source_desc, "lifetime_step": s, "reset_to_zero": False},
            )
            self._refresh_metrics(force_structure=True)
            return {"ok": True, "lifetime_step": s, "phase": self.state.phase, "source": source_desc}

    def clone_for_evaluation(self, device: str | torch.device | None = None) -> "BrainRuntime":
        """Deep independent clone on CPU (or given device) with plasticity disabled.

        Canonical organism parameters, state, and RNG are never touched (does not
        even flush canonical learner windows).
        """
        with self.lock:
            payload = build_runtime_payload(self)  # pure read of canonical state
            origin_step = self.lifetime_step
        clone = BrainRuntime.from_checkpoint(payload, device=str(device or "cpu"))
        with clone.lock:
            clone.plasticity_enabled = False
            clone.structural_enabled = False
            clone.online_learning_enabled = False
            clone.cfg.plasticity.enabled = False
            clone.cfg.structural.enabled = False
            clone.cfg.learner.enabled = False
            clone.is_evaluation_clone = True
            clone.origin_lifetime_step = origin_step
            clone.running = False
            clone.events = EventBus()  # isolated event log for clone experiments
        return clone

    def evaluate_snapshot(
        self,
        snapshot_name: str | None = None,
        steps: int | None = None,
        task_name: str | None = None,
        seed: int | None = None,
        probe_mappings: bool = False,
        payload_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            canonical_step_before = self.lifetime_step
            if payload_override is not None:
                payload = payload_override
            elif snapshot_name is not None:
                if snapshot_name not in self.saved_snapshots:
                    raise ValueError(f"Snapshot {snapshot_name!r} not found")
                payload = self.saved_snapshots[snapshot_name]
            else:
                payload = build_runtime_payload(self)

        eval_steps = int(steps) if steps is not None else int(self.cfg.task.evaluation_steps)
        if eval_steps < 1:
            raise ValueError("steps must be >= 1")

        def run_one_payload(pl: dict[str, Any], tname: str | None, mapping_override: list[int] | None) -> dict[str, Any]:
            clone = BrainRuntime.from_checkpoint(pl, device="cpu")
            with clone.lock:
                clone.plasticity_enabled = False
                clone.structural_enabled = False
                clone.online_learning_enabled = False
                clone.cfg.plasticity.enabled = False
                clone.cfg.structural.enabled = False
                clone.cfg.learner.enabled = False
                clone.is_evaluation_clone = True
                clone.running = False
                clone.events = EventBus()
                if tname is not None and tname != clone.task.name:
                    clone.cfg.task.name = tname
                    clone.task = create_task(clone.cfg, clone.state.cells, clone.rng, task_name=tname)
                if seed is not None:
                    clone.rng = RngBundle(int(seed))
                    clone.task.rng = RngBundle(int(seed) + 101)
                if mapping_override is not None:
                    clone.task.mapping = list(mapping_override)
                    clone.cfg.task.warmup_steps = 0

                warmup = min(int(clone.cfg.task.warmup_steps), max(0, eval_steps // 5))
                if warmup > 0:
                    clone.step(warmup)
                # reset task sample accumulators after warmup so evaluation measures post-settling only
                clone.metrics._task_window.clear()
                clone.metrics._loss_sum = 0.0
                clone.metrics._correct_sum = 0.0
                clone.metrics._task_samples = 0
                clone.state.lifetime_step = canonical_step_before  # keep reporting origin clock
                clone.step(eval_steps)
                tm = clone.metrics.task_metrics(clone.task.chance_level)
                res = {
                    "task": clone.task.name,
                    "accuracy": round(tm["task_accuracy_rolling"], 6),
                    "loss": round(tm["task_loss_rolling"], 6),
                    "chance_level": float(clone.task.chance_level),
                    "samples": tm["task_samples"],
                    "eval_steps": eval_steps,
                    "warmup_steps_skipped": warmup,
                }
                return res

        main_res = run_one_payload(payload, task_name, None)
        result = {
            **main_res,
            "above_chance": round(main_res["accuracy"] - main_res["chance_level"], 6),
            "plasticity_enabled": False,
            "canonical_lifetime_step_before": canonical_step_before,
            "canonical_lifetime_step_after": self.lifetime_step,
            "snapshot_name": snapshot_name,
        }

        if probe_mappings:
            hist_maps: list[tuple[str, list[int]]] = []
            task_obj = self.task
            if hasattr(task_obj, "mapping_history"):
                for entry in task_obj.mapping_history:
                    hist_maps.append((f"v{entry['version']}", list(entry["mapping"])))
            per_map = {}
            for label, m_list in hist_maps:
                r = run_one_payload(payload, task_name, m_list)
                per_map[label] = {"accuracy": r["accuracy"], "loss": r["loss"], "mapping": m_list}
            result["probe_by_mapping"] = per_map
            if len(hist_maps) >= 2:
                cur_v = hist_maps[-1][0]
                old_accs = [per_map[k]["accuracy"] for k, _ in hist_maps[:-1] if k in per_map]
                result["retention_old_mean_accuracy"] = round(sum(old_accs) / max(len(old_accs), 1), 6)
                result["current_mapping_probe_accuracy"] = per_map[cur_v]["accuracy"]

        self.events.emit(
            canonical_step_before,
            "eval",
            "snapshot_evaluation",
            ids={"snapshot_name": snapshot_name},
            values={
                "task": result["task"],
                "accuracy": result["accuracy"],
                "loss": result["loss"],
                "chance_level": result["chance_level"],
                "canonical_untouched": self.lifetime_step == canonical_step_before,
            },
        )
        self.metrics.latest_task_eval = result
        return result

    # ------------------------------------------------------------------ inspection

    def _get_adj_cache(self) -> dict[str, np.ndarray]:
        key = (int(self.synapses_revision), int(self.n_allocated))
        if self._adj_cache_key == key and self._adj_cache is not None:
            return self._adj_cache
        syn = self.state.synapses
        n = max(int(self.n_allocated), 1)
        src = syn.source.detach().cpu().numpy().astype(np.int64)
        tgt = syn.target.detach().cpu().numpy().astype(np.int64)
        w = syn.weight.detach().cpu().numpy()
        E = len(src)
        eidx = np.arange(E, dtype=np.int64)

        out_order = np.lexsort((tgt, src)) if E else np.empty(0, dtype=np.int64)
        in_order = np.lexsort((src, tgt)) if E else np.empty(0, dtype=np.int64)
        in_count = np.bincount(tgt, minlength=n) if E else np.zeros(n, dtype=np.int64)
        out_count = np.bincount(src, minlength=n) if E else np.zeros(n, dtype=np.int64)
        in_ptr = np.zeros(n + 1, dtype=np.int64)
        out_ptr = np.zeros(n + 1, dtype=np.int64)
        in_ptr[1:] = np.cumsum(in_count)
        out_ptr[1:] = np.cumsum(out_count)

        cache = {
            "in_ptr": in_ptr,
            "in_src": src[in_order] if E else np.empty(0, dtype=np.int64),
            "in_w": w[in_order] if E else np.empty(0, dtype=np.float32),
            "in_eidx": eidx[in_order] if E else np.empty(0, dtype=np.int64),
            "out_ptr": out_ptr,
            "out_dst": tgt[out_order] if E else np.empty(0, dtype=np.int64),
            "out_w": w[out_order] if E else np.empty(0, dtype=np.float32),
            "out_eidx": eidx[out_order] if E else np.empty(0, dtype=np.int64),
            "in_count": in_count,
            "out_count": out_count,
            "syn_w": w,
        }
        self._adj_cache_key = key
        self._adj_cache = cache
        return cache

    def cell_details(self, cell_id: int) -> dict[str, Any]:
        with self.lock:
            cid = int(cell_id)
            n_alloc = self.n_allocated
            if cid < 0 or cid >= n_alloc:
                raise ValueError(f"cell_id {cid} out of range [0, {n_alloc})")
            cells = self.state.cells
            syn = self.state.synapses
            adj = self._get_adj_cache()
            r_names = self.cfg.geometry.region_names

            ip0, ip1 = int(adj["in_ptr"][cid]), int(adj["in_ptr"][cid + 1])
            op0, op1 = int(adj["out_ptr"][cid]), int(adj["out_ptr"][cid + 1])
            in_eidx = adj["in_eidx"][ip0:ip1]
            out_eidx = adj["out_eidx"][op0:op1]

            def top_syn(eidx_arr: np.ndarray, k: int = 10) -> list[dict[str, Any]]:
                if len(eidx_arr) == 0:
                    return []
                w_all = syn.weight.detach().cpu().numpy()[eidx_arr]
                order = np.argsort(-np.abs(w_all), kind="stable")[:k]
                sel = eidx_arr[order]
                s_l = syn.source[sel].tolist()
                d_l = syn.target[sel].tolist()
                w_l = syn.weight[sel].tolist()
                a_l = syn.age[sel].tolist()
                ss_l = syn.structural_strength[sel].tolist()
                e_l = syn.eligibility[sel].tolist()
                return [
                    {
                        "source": int(s),
                        "target": int(d),
                        "weight": round(float(w), 5),
                        "age": int(a),
                        "structural_strength": round(float(ss), 4),
                        "eligibility": round(float(e), 5),
                    }
                    for s, d, w, a, ss, e in zip(s_l, d_l, w_l, a_l, ss_l, e_l)
                ]

            gn_ids, gn_dist = self.spatial.neighbors_of(cid) if self.spatial else (np.array([]), np.array([]))
            in_deg = ip1 - ip0
            out_deg = op1 - op0
            mean_elig = float(syn.eligibility[in_eidx].abs().mean().item()) if len(in_eidx) else 0.0
            rid = int(cells.region_id[cid].item())

            recent_syn_events = self.events.recent_for_cell(
                cid, limit=12, types=["synapse_creation", "synapse_pruning"]
            )
            return {
                "id": cid,
                "region": r_names[rid] if 0 <= rid < len(r_names) else str(rid),
                "region_id": rid,
                "position": [round(float(x), 5) for x in cells.position[cid].tolist()],
                "alive": bool(cells.alive[cid].item()),
                "lesioned": bool(cells.lesioned[cid].item()),
                "alpha": round(float(cells.alpha[cid].item()), 5),
                "activation": round(float(cells.activation[cid].item()), 5),
                "hidden": [round(float(x), 5) for x in cells.hidden[cid].tolist()],
                "cell_type": int(cells.cell_type[cid].item()),
                "age": int(cells.age[cid].item()),
                "last_active": round(float(cells.last_active[cid].item()), 2),
                "birth_step": int(cells.birth_step[cid].item()),
                "resources": round(float(cells.resources[cid].item()), 5),
                "development_signal": [round(float(x), 5) for x in cells.development_signal[cid].tolist()],
                "geom_neighbor_count": int(len(gn_ids)),
                "geometric_neighbors": [int(x) for x in gn_ids[:32].tolist()],
                "geometric_neighbor_distances": [round(float(x), 4) for x in gn_dist[:32].tolist()],
                "in_degree": int(in_deg),
                "out_degree": int(out_deg),
                "mean_abs_incoming_eligibility": round(mean_elig, 6),
                "strongest_incoming": top_syn(in_eidx, 10),
                "strongest_outgoing": top_syn(out_eidx, 10),
                "recent_synapse_events": recent_syn_events,
                "recent_events": self.events.recent_for_cell(cid, limit=10),
                "activity_trace": self._trace_history(cid),
                "lifetime_step": self.lifetime_step,
            }

    def pathways(
        self,
        source_id: int,
        target_id: int | None = None,
        mode: str = "both",
        max_depth: int = 4,
        max_nodes: int = 300,
        max_paths: int = 5,
        metric: str = "strongest",
    ) -> dict[str, Any]:
        with self.lock:
            adj = self._get_adj_cache()
            n_alloc = self.n_allocated
            sid = int(source_id)
            if not (0 <= sid < n_alloc):
                raise ValueError(f"source_id {sid} out of range [0, {n_alloc})")

            def bfs(start: int, direction: str) -> dict[str, Any]:
                ptr = adj["out_ptr"] if direction == "downstream" else adj["in_ptr"]
                nbr = adj["out_dst"] if direction == "downstream" else adj["in_src"]
                w_arr = adj["out_w"] if direction == "downstream" else adj["in_w"]
                eidx_arr = adj["out_eidx"] if direction == "downstream" else adj["in_eidx"]
                visited = {start: 0}
                q: deque[int] = deque([start])
                used_eidx: set[int] = set()
                truncated = False
                while q:
                    cur = q.popleft()
                    dcur = visited[cur]
                    if dcur >= max_depth:
                        continue
                    p0, p1 = int(ptr[cur]), int(ptr[cur + 1])
                    for k in range(p0, p1):
                        nb = int(nbr[k])
                        if nb not in visited:
                            if len(visited) >= max_nodes:
                                truncated = True
                                break
                            visited[nb] = dcur + 1
                            q.append(nb)
                        used_eidx.add(int(eidx_arr[k]))
                nodes_sorted = sorted(visited.keys())
                if len(used_eidx) > 20000:
                    used_list = sorted(used_eidx)[:20000]
                    truncated = True
                else:
                    used_list = sorted(used_eidx)
                edges = [
                    [int(self.state.synapses.source[e].item()), int(self.state.synapses.target[e].item()), round(float(adj["syn_w"][e]), 5)]
                    for e in used_list
                ]
                return {
                    "nodes": nodes_sorted,
                    "edges": edges,
                    "node_depths": {str(k): v for k, v in visited.items()},
                    "truncated": truncated,
                    "direction": direction,
                }

            if mode in ("upstream", "downstream"):
                sub = bfs(sid, mode)
                return {
                    "mode": mode,
                    "source_id": sid,
                    "nodes": sub["nodes"],
                    "edges": sub["edges"],
                    "node_depths": sub["node_depths"],
                    "truncated": sub["truncated"],
                }
            if mode == "both":
                up = bfs(sid, "upstream")
                down = bfs(sid, "downstream")
                nodes = sorted(set(up["nodes"]) | set(down["nodes"]))
                edge_map = {tuple(e[:2]): e for e in (up["edges"] + down["edges"])}
                return {
                    "mode": "both",
                    "source_id": sid,
                    "nodes": nodes,
                    "edges": sorted(edge_map.values(), key=lambda e: (e[0], e[1]))[:20000],
                    "upstream_nodes": [n for n in up["nodes"] if n != sid],
                    "downstream_nodes": [n for n in down["nodes"] if n != sid],
                    "truncated": bool(up["truncated"] or down["truncated"]),
                }
            # mode == between
            if target_id is None:
                raise ValueError("mode='between' requires target_id")
            tid = int(target_id)
            if not (0 <= tid < n_alloc):
                raise ValueError(f"target_id {tid} out of range [0, {n_alloc})")

            pos_np = self.state.cells.position[:n_alloc].detach().cpu().numpy()
            ptr, dst_arr, w_arr = adj["out_ptr"], adj["out_dst"], adj["out_w"]
            paths_found = []
            counter = 0
            pops = 0
            max_pops = min(25000, max(2000, max_nodes * 40))
            heap: list[tuple[float, int, int, tuple[int, ...]]] = [(0.0, counter, sid, (sid,))]
            best_cost_to: dict[int, float] = {}

            while heap and len(paths_found) < max_paths and pops < max_pops:
                cost, _, cur, path_t = heapq.heappop(heap)
                pops += 1
                if cur == tid and len(path_t) > 1:
                    edges = []
                    wlen = 0.0
                    for a, b_ in zip(path_t[:-1], path_t[1:]):
                        # find weight among outgoing of a to b_
                        p0, p1 = int(ptr[a]), int(ptr[a + 1])
                        ws = w_arr[p0:p1][dst_arr[p0:p1] == b_]
                        wv = float(ws[0]) if len(ws) else 0.0
                        edges.append([int(a), int(b_), round(wv, 5)])
                        wlen += float(np.linalg.norm(pos_np[a] - pos_np[b_]))
                    paths_found.append(
                        {"nodes": list(path_t), "edges": edges, "cost": round(float(cost), 5), "wire_length": round(wlen, 5)}
                    )
                    continue
                if len(path_t) - 1 >= max_depth:
                    continue
                p0, p1 = int(ptr[cur]), int(ptr[cur + 1])
                for k in range(p0, p1):
                    nb = int(dst_arr[k])
                    if nb in path_t:  # simple paths only (no cycles)
                        continue
                    wv = float(w_arr[k])
                    if metric == "hops":
                        ec = 1.0
                    elif metric == "length":
                        ec = float(np.linalg.norm(pos_np[cur] - pos_np[nb]))
                    else:
                        ec = 1.0 / (abs(wv) + 0.05)
                    ncost = cost + ec
                    if nb in best_cost_to and len(path_t) > max_depth // 2 and ncost > best_cost_to[nb] * 3.0:
                        continue
                    best_cost_to[nb] = min(best_cost_to.get(nb, float("inf")), ncost)
                    counter += 1
                    heapq.heappush(heap, (ncost, counter, nb, path_t + (nb,)))

            all_nodes = sorted({n for p in paths_found for n in p["nodes"]})
            emap = {}
            for p in paths_found:
                for e in p["edges"]:
                    emap[(e[0], e[1])] = e
            return {
                "mode": "between",
                "source_id": sid,
                "target_id": tid,
                "metric": metric,
                "paths": paths_found,
                "nodes": all_nodes,
                "edges": sorted(emap.values(), key=lambda e: (e[0], e[1]))[:20000],
                "truncated": pops >= max_pops,
            }

    def list_synapses(
        self,
        max_edges: int = 20000,
        region_ids: list[int] | None = None,
        src_region: int | None = None,
        dst_region: int | None = None,
        min_abs_weight: float = 0.0,
        min_activity: float = 0.0,
        min_degree: float = 0.0,
    ) -> dict[str, Any]:
        with self.lock:
            syn = self.state.synapses
            cells = self.state.cells
            total = len(syn)
            max_edges = max(1, int(max_edges))
            if total == 0:
                return {
                    "edges": [],
                    "matched_edges": 0,
                    "total_synapses": 0,
                    "sampled": False,
                    "synapses_revision": self.synapses_revision,
                    "step": self.lifetime_step,
                }
            src, tgt, w = syn.source, syn.target, syn.weight
            mask = torch.ones(total, dtype=torch.bool, device=w.device)
            reg = cells.region_id
            if region_ids is not None and len(region_ids) > 0:
                rset = torch.as_tensor(list(region_ids), dtype=torch.long, device=w.device)
                rmask = torch.isin(reg[src], rset) & torch.isin(reg[tgt], rset)
                mask = mask & rmask
            if src_region is not None:
                mask = mask & (reg[src] == int(src_region))
            if dst_region is not None:
                mask = mask & (reg[tgt] == int(dst_region))
            if min_abs_weight > 0:
                mask = mask & (w.abs() >= float(min_abs_weight))
            if min_activity > 0:
                act_abs = cells.activation.abs()
                pre_a = act_abs[src] >= float(min_activity)
                post_a = act_abs[tgt] >= float(min_activity)
                mask = mask & (pre_a | post_a)
            if min_degree > 0:
                adj = self._get_adj_cache()
                deg_np = adj["in_count"] + adj["out_count"]
                deg_t = torch.as_tensor(deg_np, dtype=torch.float32, device=w.device)
                mask = mask & (deg_t[src] >= float(min_degree)) & (deg_t[dst] >= float(min_degree))

            match_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            matched = int(match_idx.numel())
            sampled = matched > max_edges
            if sampled:
                pos_sel = torch.linspace(0, matched - 1, steps=max_edges, device=w.device).round().long()
                chosen = match_idx[pos_sel]
            else:
                chosen = match_idx

            s_np = syn.source[chosen].detach().cpu().numpy()
            d_np = syn.target[chosen].detach().cpu().numpy()
            w_np = syn.weight[chosen].detach().cpu().numpy()
            b_np = syn.birth_step[chosen].detach().cpu().numpy()
            edges = [
                [int(s), int(d), round(float(ww), 5), int(bb)]
                for s, d, ww, bb in zip(s_np.tolist(), d_np.tolist(), w_np.tolist(), b_np.tolist())
            ]
            return {
                "edges": edges,
                "matched_edges": matched,
                "total_synapses": total,
                "sampled": bool(sampled),
                "synapses_revision": int(self.synapses_revision),
                "step": self.lifetime_step,
            }

    def region_bundles(self) -> dict[str, Any]:
        with self.lock:
            cells = self.state.cells
            syn = self.state.synapses
            n_alloc = cells.n_allocated
            r = len(self.cfg.geometry.region_names)
            pos = cells.position[:n_alloc]
            alive = cells.alive[:n_alloc]
            reg = cells.region_id[:n_alloc]
            centroids = torch.zeros((r, 3), dtype=self.dtype, device=pos.device)
            cnt = torch.zeros(r, dtype=self.dtype, device=pos.device)
            centroids = torch.index_add(centroids, 0, reg[alive], pos[alive])
            cnt = torch.index_add(cnt, 0, reg[alive], torch.ones_like(reg[alive], dtype=self.dtype))
            # fallback to prototype center if a region currently has 0 alive cells
            proto_c = torch.as_tensor(
                [p["center"] for p in self.cfg.geometry.region_prototypes], dtype=self.dtype, device=pos.device
            )
            centroids = torch.where((cnt > 0).unsqueeze(-1), centroids / cnt.clamp(min=1).unsqueeze(-1), proto_c)

            out = {
                "region_names": list(self.cfg.geometry.region_names),
                "centroids": [[round(float(x), 5) for x in row] for row in centroids.detach().cpu().tolist()],
                "counts": [0] * (r * r),
                "abs_weight_sum": [0.0] * (r * r),
                "synapses_revision": int(self.synapses_revision),
            }
            if len(syn) > 0:
                pair = reg[syn.source].clamp(0, r - 1) * r + reg[syn.target].clamp(0, r - 1)
                counts = torch.bincount(pair, minlength=r * r)
                ws = torch.zeros(r * r, dtype=self.dtype, device=pos.device).index_add_(0, pair, syn.weight.abs())
                out["counts"] = [int(x) for x in counts.tolist()]
                out["abs_weight_sum"] = [round(float(x), 4) for x in ws.tolist()]
            return out

    def snapshot_message(
        self,
        include_positions: bool = True,
        include_synapses: bool = False,
        max_edges: int = 20000,
        since_event_seq: int = 0,
        event_limit: int = 400,
    ) -> dict[str, Any]:
        with self.lock:
            if not self.metrics.latest:
                self._refresh_metrics(force_structure=True)
            cells = self.state.cells
            n = cells.n_allocated
            evs_plus = self.events.query(since_seq=since_event_seq, limit=event_limit + 1)
            msg: dict[str, Any] = {
                "type": "snapshot",
                "step": self.lifetime_step,
                "phase": self.state.phase,
                "running": bool(self.running),
                "speed": self.speed_steps_per_sec,
                "plasticity_enabled": self.plasticity_enabled,
                "structural_enabled": self.structural_enabled,
                "online_learning_enabled": self.online_learning_enabled,
                "geometry_version": self.state.geometry_version,
                "state_epoch": self.state_epoch,
                "synapses_revision": self.synapses_revision,
                "n_allocated": n,
                "region_names": list(self.cfg.geometry.region_names),
                "metrics": dict(self.metrics.latest),
                "metrics_history": list(self.metrics.history)[-200:],
                "events": evs_plus[:event_limit],
                "events_truncated": len(evs_plus) > event_limit,
                "latest_event_seq": int(self.events.seq_counter),
                "saved_snapshots": sorted(self.saved_snapshots.keys()),
                "config_summary": {
                    "seed": self.cfg.seed,
                    "device": str(self.device),
                    "hidden_channels": self.cfg.state.hidden_channels,
                    "plasticity_interval": self.cfg.plasticity_interval,
                    "structural_interval": self.cfg.structural.interval,
                    "task": self.cfg.task.name,
                },
            }
            if include_positions:
                pos = cells.position[:n].detach().cpu().numpy()
                msg["positions"] = np.round(pos, 4).tolist()
                msg["region_id"] = cells.region_id[:n].detach().cpu().tolist()
            msg["alive"] = cells.alive[:n].detach().cpu().to(torch.int8).tolist()
            msg["alpha"] = [round(float(x), 3) for x in cells.alpha[:n].detach().cpu().tolist()]
            msg["activation"] = [round(float(x), 4) for x in cells.activation[:n].detach().cpu().tolist()]
            bundles = self.region_bundles()
            msg["region_centroids"] = bundles["centroids"]
            if include_synapses:
                msg["synapses"] = self.list_synapses(max_edges=max_edges)
            self.events.advance_consumed(self.events.seq_counter)
            return msg

    def delta_message(
        self, since_event_seq: int = 0, event_limit: int = 300, include_activation: bool = True
    ) -> dict[str, Any]:
        with self.lock:
            if not self.metrics.latest:
                self._refresh_metrics(force_structure=False)
            cells = self.state.cells
            n = cells.n_allocated
            latest_seq = int(self.events.seq_counter)
            evs_plus = self.events.query(since_seq=since_event_seq, limit=event_limit + 1)
            events_trunc = len(evs_plus) > event_limit
            evs = evs_plus[:event_limit]
            new_pairs = self._pending_created_pairs
            pruned_pairs = self._pending_pruned_pairs
            self._pending_created_pairs = []
            self._pending_pruned_pairs = []
            created_trunc = self._pending_created_truncated
            pruned_trunc = self._pending_pruned_truncated
            self._pending_created_truncated = False
            self._pending_pruned_truncated = False

            msg = {
                "type": "delta",
                "step": self.lifetime_step,
                "phase": self.state.phase,
                "running": bool(self.running),
                "speed": self.speed_steps_per_sec,
                "plasticity_enabled": self.plasticity_enabled,
                "structural_enabled": self.structural_enabled,
                "online_learning_enabled": self.online_learning_enabled,
                "geometry_version": self.state.geometry_version,
                "state_epoch": self.state_epoch,
                "synapses_revision": self.synapses_revision,
                "metrics": dict(self.metrics.latest),
                "metrics_point": list(self.metrics.history)[-1] if self.metrics.history else None,
                "events": evs,
                "events_truncated": events_trunc,
                "latest_event_seq": latest_seq,
                "created_edges": new_pairs[:20000],
                "pruned_edges": pruned_pairs[:20000],
                "created_truncated": created_trunc or len(new_pairs) > 20000,
                "pruned_truncated": pruned_trunc or len(pruned_pairs) > 20000,
            }
            if include_activation:
                msg["activation"] = [round(float(x), 4) for x in cells.activation[:n].detach().cpu().tolist()]
                msg["alpha"] = [round(float(x), 3) for x in cells.alpha[:n].detach().cpu().tolist()]
            self.events.advance_consumed(latest_seq)
            return msg

    # ------------------------------------------------------------------ commands

    def apply_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            n_alloc = self.n_allocated
            region_names = self.cfg.geometry.region_names
            raw_type = cmd.get("type") if isinstance(cmd, dict) else None
            try:
                clean = validate_command(cmd, n_alloc, region_names)
            except (CommandValidationError, ValueError) as e:
                msg = str(e)
                ev = self.events.emit(
                    self.lifetime_step,
                    "command",
                    "command_rejected",
                    values={"command": str(raw_type), "error": msg},
                )
                self.command_log.append({"step": self.lifetime_step, "type": raw_type, "ok": False, "error": msg})
                return {
                    "ok": False,
                    "error": msg,
                    "command": raw_type,
                    "step": self.lifetime_step,
                    "event_seq": ev["seq"],
                }

            ctype = clean["type"]
            try:
                result = self._dispatch_command(clean)
            except (ValueError, KeyError, FileNotFoundError, RuntimeError) as e:
                msg = str(e)
                self.events.emit(
                    self.lifetime_step,
                    "command",
                    "command_rejected",
                    values={"command": ctype, "error": msg, "note": "execution failed"},
                )
                self.command_log.append({"step": self.lifetime_step, "type": ctype, "ok": False, "error": msg})
                return {"ok": False, "error": msg, "command": ctype, "step": self.lifetime_step}

            if ctype == "report_viewer_metrics":
                return {"ok": True, "command": ctype, "step": self.lifetime_step, "result": result}

            # Log accepted command with lifetime step and sanitized params (bounded lists)
            params_log: dict[str, Any] = {}
            for k, v in clean.items():
                if k == "type":
                    continue
                if isinstance(v, list) and len(v) > 64 and k == "cell_ids":
                    params_log[k] = v[:64]
                    params_log["cell_ids_count"] = len(v)
                else:
                    params_log[k] = v
            ev = self.events.emit(
                self.lifetime_step,
                "command",
                ctype,
                values={"command": ctype, "params": params_log},
            )
            self.command_log.append({"step": self.lifetime_step, "type": ctype, "ok": True})
            return {"ok": True, "command": ctype, "step": self.lifetime_step, "event_seq": ev["seq"], "result": result}

    def _dispatch_command(self, c: dict[str, Any]) -> dict[str, Any]:
        t = c["type"]
        s = self.lifetime_step

        if t == "start":
            self.running = True
            if "speed" in c:
                self.speed_steps_per_sec = float(c["speed"])
            return {"running": True, "speed": self.speed_steps_per_sec}

        if t == "pause":
            self.running = False
            return {"running": False}

        if t == "set_speed":
            self.speed_steps_per_sec = float(c["speed"])
            return {"speed": self.speed_steps_per_sec}

        if t == "stimulate":
            cells = self.state.cells
            n_alloc = cells.n_allocated
            device = self.device
            target_ids: list[int]
            if "cell_ids" in c:
                ids_np = np.asarray(sorted(set(c["cell_ids"])), dtype=np.int64)
                alive_np = cells.alive[:n_alloc].detach().cpu().numpy()
                ids_np = ids_np[alive_np[ids_np]]
                if len(ids_np) == 0:
                    raise ValueError("stimulate matched 0 alive cells")
                frac = c.get("fraction")
                if frac is not None and frac < 1.0:
                    k = max(1, int(round(len(ids_np) * frac)))
                    ids_np = np.sort(self.rng.np.choice(ids_np, size=k, replace=False))
                target_ids = [int(x) for x in ids_np.tolist()]
            else:
                mask = cells.alive[:n_alloc].clone()
                if "region_id" in c:
                    mask = mask & (cells.region_id[:n_alloc] == int(c["region_id"]))
                if "center" in c:
                    cp = torch.as_tensor(c["center"], dtype=self.dtype, device=device)
                    dist = (cells.position[:n_alloc] - cp).norm(dim=-1)
                    mask = mask & (dist <= float(c["radius"]))
                idx_t = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                ids_np = idx_t.detach().cpu().numpy()
                if len(ids_np) == 0:
                    raise ValueError("stimulate selector matched 0 alive cells")
                frac = float(c["fraction"]) if c.get("fraction") is not None else (0.25 if "region_id" in c and "center" not in c else 1.0)
                if frac < 1.0:
                    k = max(1, int(round(len(ids_np) * frac)))
                    ids_np = np.sort(self.rng.np.choice(ids_np, size=k, replace=False))
                target_ids = [int(x) for x in ids_np.tolist()]

            self._stim_counter += 1
            st = {
                "stim_id": self._stim_counter,
                "kind": c["kind"],
                "cells": target_ids,
                "value": float(c["value"]),
                "channel": int(c["channel"]),
                "start_step": int(s + 1),
                "end_step": int(s + int(c["duration"])),
            }
            self.active_stimuli.append(st)
            self.events.emit(
                s,
                "stimulation",
                "external_stimulation",
                ids={"stim_id": st["stim_id"], "cells": target_ids[:64], "count": len(target_ids)},
                values={
                    "kind": st["kind"],
                    "value": st["value"],
                    "channel": st["channel"],
                    "start_step": st["start_step"],
                    "end_step": st["end_step"],
                    "duration": int(c["duration"]),
                },
            )
            return {"stimulus": {k: (v if k != "cells" else v[:32]) for k, v in st.items()}, "target_count": len(target_ids)}

        if t == "select_task":
            return self._set_task(c["name"], c.get("params"))

        if t == "set_plasticity":
            self.plasticity_enabled = bool(c["enabled"])
            self.cfg.plasticity.enabled = self.plasticity_enabled
            self.events.emit(s, "control", "plasticity_toggled", values={"enabled": self.plasticity_enabled})
            return {"plasticity_enabled": self.plasticity_enabled}

        if t == "set_structural_plasticity":
            self.structural_enabled = bool(c["enabled"])
            self.cfg.structural.enabled = self.structural_enabled
            self.events.emit(s, "control", "structural_plasticity_toggled", values={"enabled": self.structural_enabled})
            return {"structural_enabled": self.structural_enabled}

        if t == "set_online_learning":
            new_val = bool(c["enabled"])
            if not new_val and self.learner.steps_in_window > 0:
                with torch.enable_grad():
                    self.learner.flush(s, self.state.cells, self.state.synapses, self.events)
            self.online_learning_enabled = new_val
            self.cfg.learner.enabled = new_val
            self.events.emit(s, "control", "online_learning_toggled", values={"enabled": new_val})
            return {"online_learning_enabled": new_val}

        if t == "apply_lesion":
            spec = {k: v for k, v in c.items() if k != "type"}
            # Pre-validate without mutation by resolving target cells/mode on current state
            target = spec.get("target", "cells")
            mode = spec.get("mode", "sphere")
            # Dry-run validation via validate_lesion_spec helper on cloned inputs
            self._flush_learner_boundary(s)
            pre_syn = self.state.synapses
            pre_cells = self.state.cells
            pre_keys = edge_keys_sorted(pre_syn, pre_cells.max_cells)
            n_before_syn = len(pre_syn)
            n_before_alive = int(pre_cells.alive[: pre_cells.n_allocated].sum().item())

            am = self.metrics.activity_metrics(pre_cells)
            tm = self.metrics.task_metrics(self.task.chance_level if self.task else 0.5)
            pre_acc = tm["task_accuracy_rolling"] if tm["task_samples"] > 0 else self.metrics.latest.get("task_accuracy_lifetime", 0.0)
            pre_loss = tm["task_loss_rolling"]
            chance = self.task.chance_level if self.task else 0.5
            chance = chance if am["alive_cells"] > 0 else chance

            new_cells, new_syn, info, lost_keys_np = apply_lesion(
                pre_cells, pre_syn, spec, s, self.rng, self.events, self.cfg
            )
            self.state.cells = new_cells
            self.state.synapses = new_syn
            self.state.detach()
            if info["target"] == "cells":
                self.state.geometry_version += 1
                self._ensure_geometric_cache()
            if len(new_syn) != len(pre_syn):
                self.synapses_revision += 1
                self.activity_engine.refresh_topology_scales(new_syn, self.cfg)
                self._adj_cache_key = None
                # convert lost keys to pair list for ghost pruned edge display
                if len(lost_keys_np):
                    stride = int(pre_cells.max_cells)
                    pruned_pairs = [[int(k // stride), int(k % stride)] for k in lost_keys_np[:10000].tolist()]
                    self._record_delta_pairs([], pruned_pairs)
            self.metrics.cumulative_pruned += int(info["lost_synapses"])

            self.lesion_tracker.record_lesion(
                s, info, lost_keys_np, pre_keys, new_cells, new_syn, pre_acc, pre_loss, chance,
                structural_created_total=int(self.metrics.cumulative_created),
            )
            self._refresh_metrics(force_structure=True)
            return {"lesion": info, "synapses_lost": n_before_syn - len(new_syn), "alive_lost": n_before_alive - info["post_alive_cells"]}

        if t == "create_snapshot":
            return self.create_snapshot(name=c.get("name"), path=c.get("path"))

        if t == "resume_checkpoint":
            res = self.resume_checkpoint(path=c.get("path"), snapshot_name=c.get("snapshot_name"))
            return res

        if t == "save_checkpoint":
            return self.save_checkpoint(c.get("path"))

        if t == "evaluate_snapshot":
            return self.evaluate_snapshot(
                snapshot_name=c.get("snapshot_name"),
                steps=c.get("steps"),
                task_name=c.get("task"),
                seed=c.get("seed"),
                probe_mappings=bool(c.get("probe_mappings", False)),
            )

        if t == "request_cell_details":
            return {"cell": self.cell_details(int(c["cell_id"]))}

        if t == "request_pathways":
            return {
                "pathways": self.pathways(
                    source_id=int(c["source_id"]),
                    target_id=c.get("target_id"),
                    mode=c["mode"],
                    max_depth=c["max_depth"],
                    max_nodes=c["max_nodes"],
                    max_paths=c["max_paths"],
                    metric=c["metric"],
                )
            }

        if t == "report_viewer_metrics":
            self._viewer_fps = float(c["fps"])
            self.metrics.latest["viewer_fps"] = round(self._viewer_fps, 3)
            return {"viewer_fps": self._viewer_fps, "_skip_command_log": True}

        raise ValueError(f"Unhandled command type {t!r}")

    def _set_task(self, name: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        prev_name = self.task.name if self.task else None
        overrides: dict[str, Any] = {"task": {"name": name}}
        if params:
            overrides["task"]["params"] = params
        new_cfg = apply_overrides(self.cfg, overrides)
        self.cfg = new_cfg
        self.task = create_task(new_cfg, self.state.cells, self.rng, task_name=name)
        self.plasticity_engine.reset_rls_state()
        self._last_outputs = None
        self._last_outputs_detached = None
        s = self.lifetime_step
        self.events.emit(
            s,
            "task_transition",
            "task_selected",
            ids={"task": name, "previous_task": prev_name},
            values={"lifetime_step": s, "brain_state_reset": False, "params": params or {}},
        )
        # Refresh task details in metrics on next tick
        self.metrics._task_window.clear()
        return {"task": name, "previous_task": prev_name, "brain_state_reset": False, "lifetime_step": s}

    # ------------------------------------------------------------------ background loop helper

    def simulation_tick_wall_clock(self) -> int:
        """Advance steps due according to wall clock and speed_steps_per_sec.

        Bounded-latency lock scheduling (viewer responsiveness guarantee):
        - Carries ONLY fractional sub-step remainder between slices (< 1 step), never
          whole-step debt. Process suspension or slow compute therefore cannot create
          multi-second catch-up bursts.
        - Clamps wall-clock credit per slice to 50 ms and limits each lock hold to at most
          16 steps OR 15 ms of compute, whichever comes first, so viewer/API threads can
          always acquire the runtime lock within milliseconds even at max speed.
        """
        now = time.perf_counter()
        with self.lock:
            if not self.running or self.state is None:
                self._last_loop_t = now
                self._step_accum = 0.0
                return 0
            last_t = getattr(self, "_last_loop_t", now)
            self._last_loop_t = now
            elapsed = min(max(0.0, now - last_t), 0.05)

            if self.speed_steps_per_sec <= 0:
                t0 = time.perf_counter()
                done = 0
                while done < 16 and (time.perf_counter() - t0) < 0.015:
                    self._step_one()
                    done += 1
                if done == 0:
                    self._step_one()
                    done = 1
                return done

            acc = getattr(self, "_step_accum", 0.0) + elapsed * self.speed_steps_per_sec
            due = min(int(acc), 16)
            self._step_accum = acc - int(acc)  # fractional remainder only, < 1 step
            done = 0
            t0 = time.perf_counter()
            for _ in range(due):
                self._step_one()
                done += 1
                if (time.perf_counter() - t0) >= 0.015:
                    break
            return done
