"""Complete lifetime checkpoint serialization and atomic storage."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from ncalive_brain import __version__
from ncalive_brain.config import BrainConfig
from ncalive_brain.state import CellState, SynapseState

CHECKPOINT_FORMAT_VERSION = 1


def code_version() -> str:
    try:
        root = Path(__file__).resolve().parent.parent
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ).stdout.strip()
        return f"{sha}{'+dirty' if dirty else ''}"
    except Exception:
        return f"ncalive-brain-{__version__}"


def save_checkpoint_file(payload: dict[str, Any], path: str | Path) -> float:
    """Atomically write checkpoint payload via temp file + os.replace. Returns ms."""
    t0 = time.perf_counter()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    return (time.perf_counter() - t0) * 1000.0


def load_checkpoint_file(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    # weights_only=False required because we store numpy/python RNG tuples and config dicts
    return torch.load(path, map_location=map_location, weights_only=False)


def scaffold_state_to_payload(
    cells: CellState,
    synapses: SynapseState,
    cfg: BrainConfig,
    step: int = 0,
    phase: str | None = None,
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "kind": "scaffold",
        "config": cfg.to_dict(),
        "code_version": code_version(),
        "lifetime_step": int(step),
        "phase": phase or "mature",
        "cells": cells.state_dict(),
        "synapses": synapses.state_dict(),
    }


def scaffold_state_from_payload(
    payload: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[CellState, SynapseState, dict[str, Any]]:
    cfg = BrainConfig.from_dict(payload["config"])
    cells = CellState.from_state_dict(payload["cells"], device, dtype)
    synapses = SynapseState.from_state_dict(payload["synapses"], device, dtype)
    meta = {
        "lifetime_step": int(payload["lifetime_step"]),
        "phase": payload.get("phase", "mature"),
        "config": cfg,
    }
    return cells, synapses, meta


def cpu_clone_tree(obj: Any) -> Any:
    """Recursively deep-copy tensors to CPU clones so payloads never alias live state."""
    import numpy as np

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: cpu_clone_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_clone_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_clone_tree(v) for v in obj)
    if isinstance(obj, np.ndarray):
        return obj.copy()
    return obj


def build_runtime_payload(rt: Any) -> dict[str, Any]:
    """Complete lifetime checkpoint payload (caller holds rt.lock and flushed windows)."""
    from collections import deque

    cfg = rt.cfg
    m = rt.metrics
    payload = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "kind": "full_lifetime",
        "package_version": __version__,
        "code_version": code_version(),
        "created_wall_time": time.time(),
        "config": cfg.to_dict(),
        "lifetime_step": int(rt.state.lifetime_step),
        "phase": rt.state.phase,
        "dev_ticks": int(rt.state.dev_ticks),
        "geometry_version": int(rt.state.geometry_version),
        "synapses_revision": int(rt.synapses_revision),
        "cells": rt.state.cells.state_dict(),
        "synapses": rt.state.synapses.state_dict(),
        "geometric_index": {
            "type": "kdtree_cKDTree_radius",
            "radius": cfg.geometry.geometric_radius,
            "max_neighbors": cfg.geometry.max_geometric_neighbors,
            "rebuild_count": rt.spatial.rebuild_count,
            "note": "Reconstructed deterministically from restored positions and alive mask.",
        },
        "model": {k: v for k, v in rt.activity_engine.rule.state_dict().items()},
        "activity_scales": {
            "mean_in_degree": rt.activity_engine.mean_in_degree,
            "in_degree_scale": rt.activity_engine.in_degree_scale,
        },
        "plasticity_state": {
            "plasticity_enabled": rt.plasticity_enabled,
            "structural_enabled": rt.structural_enabled,
            "online_learning_enabled": rt.online_learning_enabled,
            "lr_weight": cfg.plasticity.lr,
            "eligibility_decay": cfg.plasticity.eligibility_decay,
            "decay": cfg.plasticity.decay,
            "engine_state": rt.plasticity_engine.state_dict(),
        },
        "learner": rt.learner.state_dict() if rt.learner is not None else None,
        "task": rt.task.state_dict() if rt.task is not None else None,
        "rng_state": rt.rng.state_dict(),
        "active_stimuli": rt.active_stimuli,
        "delay_buffer": rt.delay_buffer,
        "events": rt.events.state_dict(),
        "event_counters": dict(rt.events.type_counts),
        "metrics": {
            **m.state_dict(),
            "latest": dict(m.latest),
            "history": list(m.history)[-500:],
            "last_struct_metrics": dict(rt._last_struct_metrics or {}),
            "last_weight_delta_mean": m.last_weight_delta_mean,
            "last_weight_delta_abs_max": m.last_weight_delta_abs_max,
            "steps_per_second_ema": m.steps_per_second_ema,
            "checkpoint_duration_ms": m.checkpoint_duration_ms,
            "ema_act": m._ema_act,
            "last_struct_created": m._last_struct_created,
            "last_struct_pruned": m._last_struct_pruned,
            "last_struct_step": m._last_struct_step,
        },
        "lesion_tracker": rt.lesion_tracker.state_dict(),
        "trace": {
            "trace_buf": rt.trace_buf,
            "trace_steps": rt.trace_steps,
            "trace_idx": rt.trace_idx,
            "trace_filled": rt.trace_filled,
        },
        "runtime_scalars": {
            "speed_steps_per_sec": rt.speed_steps_per_sec,
            "diverged": rt.diverged,
            "nonfinite_events_total": rt.nonfinite_events_total,
            "reward_ema": rt.reward_ema,
            "latency_ema": rt.latency_ema,
            "command_log": list(rt.command_log)[-200:],
            "viewer_fps": rt._viewer_fps,
            "checkpoint_count": rt.checkpoint_count,
            "new_task_samples": rt._new_task_samples[-5000:],
            "was_running": bool(rt.running),
        },
        "saved_at_lifetime_step": int(rt.state.lifetime_step),
    }
    # Keep compact history container type on restore handled by caller
    payload["metrics"]["history_type"] = "deque"
    return cpu_clone_tree(payload)


def load_payload_into_runtime(rt: Any, raw_payload: dict[str, Any]) -> None:
    """Restore complete lifetime into an existing BrainRuntime (caller holds rt.lock).

    Restores lifetime clock, cell/synapse tensors, model parameters, plasticity and
    optimizer state, environment/task state, RNG state, event counters and trace.
    Never resets lifetime clock or creates a fresh random organism.
    """
    from collections import deque

    from ncalive_brain.activity import ActivityEngine
    from ncalive_brain.lesions import LesionTracker
    from ncalive_brain.learner import OnlineLearner
    from ncalive_brain.plasticity import PlasticityEngine
    from ncalive_brain.rng import RngBundle
    from ncalive_brain.spatial_index import SpatialIndex
    from ncalive_brain.state import OrganismState
    from ncalive_brain.structural import StructuralEngine
    from ncalive_brain.tasks import create_task
    from ncalive_brain.development import DevelopmentEngine

    payload = cpu_clone_tree(raw_payload)
    if payload.get("kind") != "full_lifetime":
        raise ValueError(f"Unsupported checkpoint kind {payload.get('kind')!r}; expected 'full_lifetime'")

    cfg = BrainConfig.from_dict(payload["config"])
    device = rt.device
    dtype = rt.dtype

    rt.cfg = cfg
    cells = CellState.from_state_dict(payload["cells"], device, dtype)
    syn = SynapseState.from_state_dict(payload["synapses"], device, dtype)
    rt.state = OrganismState(
        cells=cells,
        synapses=syn,
        lifetime_step=int(payload["lifetime_step"]),
        phase=str(payload["phase"]),
        geometry_version=int(payload["geometry_version"]),
        dev_ticks=int(payload.get("dev_ticks", 0)),
    )

    rt.spatial = SpatialIndex(cfg.geometry.geometric_radius, cfg.geometry.max_geometric_neighbors)
    rt.spatial.rebuild_if_needed(
        cells.position[: cells.n_allocated].detach().cpu().numpy(),
        cells.alive[: cells.n_allocated].detach().cpu().numpy(),
        rt.state.geometry_version,
    )

    rt.activity_engine = ActivityEngine(cfg, device, dtype)
    rt.activity_engine.rule.load_state_dict(payload["model"])
    rt.activity_engine.mean_in_degree = float(payload["activity_scales"]["mean_in_degree"])
    rt.activity_engine.in_degree_scale = float(payload["activity_scales"]["in_degree_scale"])
    rt.plasticity_engine = PlasticityEngine(cfg)
    rt.plasticity_engine.load_state_dict(payload.get("plasticity_state", {}).get("engine_state"), device, dtype)
    rt.structural_engine = StructuralEngine(cfg)
    rt.development_engine = DevelopmentEngine(cfg, device, dtype)

    rt.learner = OnlineLearner(cfg, rt.activity_engine.rule, device)
    if payload.get("learner") is not None:
        rt.learner.load_state_dict(payload["learner"], device)

    if payload.get("task") is not None:
        # throwaway RNG for task construction so runtime RNG is not consumed before restore
        rt.task = create_task(cfg, cells, RngBundle(cfg.seed + 424242))
        rt.task.load_state_dict(payload["task"], device, dtype)
    else:
        rt.task = None

    rt.rng = RngBundle(cfg.seed)
    rt.rng.load_state_dict(payload["rng_state"])

    ps = payload["plasticity_state"]
    rt.plasticity_enabled = bool(ps["plasticity_enabled"])
    rt.structural_enabled = bool(ps["structural_enabled"])
    rt.online_learning_enabled = bool(ps["online_learning_enabled"])
    rt.cfg.plasticity.enabled = rt.plasticity_enabled
    rt.cfg.structural.enabled = rt.structural_enabled
    rt.cfg.learner.enabled = rt.online_learning_enabled

    rt.events.load_state_dict(payload["events"])

    mstate = payload["metrics"]
    m = rt.metrics
    m.load_state_dict(mstate)
    m.latest = dict(mstate.get("latest", {}))
    m.history = deque(mstate.get("history", []), maxlen=m.history.maxlen)
    rt._last_struct_metrics = dict(mstate.get("last_struct_metrics", {}))
    m.last_weight_delta_mean = float(mstate.get("last_weight_delta_mean", 0.0))
    m.last_weight_delta_abs_max = float(mstate.get("last_weight_delta_abs_max", 0.0))
    m.steps_per_second_ema = float(mstate.get("steps_per_second_ema", 0.0))
    m.checkpoint_duration_ms = float(mstate.get("checkpoint_duration_ms", 0.0))
    ema_act = mstate.get("ema_act")
    m._ema_act = ema_act.to(device=device, dtype=dtype).clone() if ema_act is not None else None
    m._last_struct_created = int(mstate.get("last_struct_created", 0))
    m._last_struct_pruned = int(mstate.get("last_struct_pruned", 0))
    m._last_struct_step = int(mstate.get("last_struct_step", 0))

    rt.lesion_tracker = LesionTracker()
    rt.lesion_tracker.load_state_dict(payload["lesion_tracker"])

    tr = payload["trace"]
    rt.trace_buf = tr["trace_buf"].to(device="cpu", dtype=torch.float32).clone()
    rt.trace_steps = tr["trace_steps"].to(device="cpu", dtype=torch.long).clone()
    rt.trace_idx = int(tr["trace_idx"])
    rt.trace_filled = int(tr["trace_filled"])

    sc = payload["runtime_scalars"]
    rt.speed_steps_per_sec = float(sc["speed_steps_per_sec"])
    rt.diverged = bool(sc["diverged"])
    rt.nonfinite_events_total = int(sc["nonfinite_events_total"])
    rt.reward_ema = float(sc.get("reward_ema", 0.0))
    rt.latency_ema = sc.get("latency_ema")
    rt.command_log = deque(sc.get("command_log", []), maxlen=500)
    rt._viewer_fps = float(sc.get("viewer_fps", 0.0))
    rt.checkpoint_count = int(sc.get("checkpoint_count", 0))
    rt._new_task_samples = list(sc.get("new_task_samples", []))

    rt.active_stimuli = list(payload.get("active_stimuli") or [])
    dbuf = payload.get("delay_buffer")
    rt.delay_buffer = dbuf.to(device=device, dtype=dtype).clone() if dbuf is not None else None

    rt.synapses_revision = int(payload.get("synapses_revision", 0)) + 1
    rt.running = False
    rt._geom_cache_version = None
    rt._geom_edge_index = None
    rt._geom_mean_edge_feat = None
    rt._adj_cache_key = None
    rt._adj_cache = None
    rt._last_fb = None
    rt._last_outputs = None
    rt._pending_episode_reset = False
    rt._pending_created_pairs = []
    rt._pending_pruned_pairs = []
    rt.last_step_stage_trace = []
    rt._metric_window_steps = 0
    rt._metric_window_t0 = time.perf_counter()

    rt.state.validate(rt.cfg)
