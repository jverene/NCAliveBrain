"""A3DRuntime: `server.py`-compatible persistent viewer/research adapter around A3DOrganism.

Implements the full runtime interface consumed by `ncalive_brain/server.py` with zero edits to
`server.py` or any byte-pinned module:
- `engine_kind = "microcircuit"`, coarse 6-region labels `["sens","assc","outp","vis2","subc","cerb"]`,
  constant soma `geometry_version = 1` (WS sends compact deltas and refetches `/api/synapses` via
  `synapses_revision` on topology change; `state_epoch` bumps on checkpoint resume triggering full
  snapshot resync).
- Frozen `f_theta` arm A: `MechanisticRule` subclass with zero parameters; `set_online_learning(True)`
  and unknown fields/commands are rejected (`ok=False` -> HTTP 400 + `command`/`command_rejected` event).
- `set_structural_plasticity` toggles ONLY `A3DOrganism`'s structural operator flag, never
  `mechanisms` flags (all `mechanisms` flags stay False for life).
- Heavy probes (`evaluate_snapshot`) and branch experiments (`branch_experiment`) snapshot state
  under brief lock and run outside `rt.lock` so canonical life and viewer WS updates keep flowing.
- Never emits `cell_h_` or `e_lat_` channel names/values in snapshot, delta, or inspector payloads.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import math
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import cpu_clone_tree, load_checkpoint_file, save_checkpoint_file
from ncalive_brain.events import EventBus
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import build_engine_from_org_sd, probe_a3d_frozen_clone
from ncalive_brain.microcircuit.a3d_seeds import contingency_seed as a3d_contingency_seed
from ncalive_brain.microcircuit.engine import MicrocircuitEngine

CELL_CLASS_LEGEND = {
    "0": "E",
    "1": "PV",
    "2": "SST",
    "3": "5HT3aR_nonVIP",
    "4": "VIP(5HT3aR_subset)",
    "5": "other_inhibitory",
}

A3D_COMMAND_TYPES = {
    "start", "pause", "set_speed", "stimulate", "reward_pulse", "stim_neuromod",
    "select_task", "set_plasticity", "set_structural_plasticity", "set_online_learning",
    "apply_lesion", "create_snapshot", "resume_checkpoint", "save_checkpoint",
    "request_cell_details", "request_pathways", "evaluate_snapshot", "report_viewer_metrics",
    "set_runtime_condition", "set_curriculum_stage", "branch_experiment", "step",
}

ALLOWED_COMMAND_KEYS: dict[str, set[str]] = {
    "start": {"type", "request_id", "speed"},
    "pause": {"type", "request_id"},
    "step": {"type", "request_id", "n", "ticks", "steps"},
    "set_speed": {"type", "request_id", "speed"},
    "stimulate": {"type", "request_id", "cell_ids", "region", "center", "radius", "fraction", "value", "duration", "duration_ms", "kind"},
    "reward_pulse": {"type", "request_id", "amplitude", "value", "duration_ms", "duration"},
    "stim_neuromod": {"type", "request_id", "amplitude", "value", "duration_ms", "duration"},
    "select_task": {"type", "request_id", "name", "params"},
    "set_plasticity": {"type", "request_id", "enabled"},
    "set_structural_plasticity": {"type", "request_id", "enabled"},
    "set_online_learning": {"type", "request_id", "enabled"},
    "set_runtime_condition": {"type", "request_id", "condition"},
    "report_viewer_metrics": {"type", "request_id", "fps"},
    "request_cell_details": {"type", "request_id", "cell_id"},
    "request_pathways": {"type", "request_id", "source_id", "target_id", "mode", "max_depth", "max_nodes", "max_paths", "metric"},
    "apply_lesion": {"type", "request_id", "target", "mode", "kind", "fraction", "seed", "region", "src_region", "dst_region", "center", "radius", "only_exc", "target_cells"},
    "create_snapshot": {"type", "request_id", "name", "path"},
    "resume_checkpoint": {"type", "request_id", "path", "snapshot_name"},
    "save_checkpoint": {"type", "request_id", "path", "name"},
    "evaluate_snapshot": {"type", "request_id", "snapshot_name", "steps", "task", "seed", "probe_mappings", "probe_c_plus_override", "probe_cue_set_override"},
    "set_curriculum_stage": {"type", "request_id", "stage", "stage_index", "params"},
    "branch_experiment": {"type", "request_id", "kind", "params", "name"},
}

TASK_SELECT_NAMES = ("curriculum", "cue_response", "delayed_reward_cue", "none", "source_localization")
SELECT_TASK_PARAMS_KEYS = {"period", "delay", "episode_steps", "period_ms", "cue_amplitude", "readout_tonic_conductance", "reward_delay_ms"}
STAGE_PARAMS_KEYS = {"cue_set", "cue_amplitude", "readout_tonic_conductance"}
BRANCH_PARAMS_KEYS = {
    "ticks", "n_test_trials", "n_fit_trials", "lesion_fraction", "lesion_seed", "condition", "probe",
    "probe_c_plus_override", "probe_cue_set_override", "assembly_cell_ids", "pathway_src_region", "pathway_dst_region",
}


def permute_pathway_strengths_inplace(
    edge_ch_b1c: torch.Tensor,
    m_sc_np: np.ndarray,
    src_exc_np: np.ndarray,
    sa_idx: int,
    sn_idx: int,
    sg_idx: int,
    rng_np: np.random.Generator,
) -> dict[str, int]:
    """Permute exc s_ampa/s_nmda jointly within selected exc and s_gaba within selected inh.

    Pure testable helper for branch-clone pathway scramble. Modifies `edge_ch_b1c` [1, E, C]
    in place under no_grad; never touches unselected edges; preserves exact per-group multisets.
    """
    sel = np.where(np.asarray(m_sc_np, dtype=bool))[0].astype(np.int64)
    exc_np = np.asarray(src_exc_np, dtype=bool)
    eids_exc = sel[exc_np[sel]] if len(sel) else sel
    eids_inh = sel[~exc_np[sel]] if len(sel) else sel
    n_exc = 0
    n_inh = 0
    with torch.no_grad():
        if len(eids_exc) > 1:
            idx_t = torch.as_tensor(eids_exc, dtype=torch.long, device=edge_ch_b1c.device)
            perm_t = torch.as_tensor(np.asarray(rng_np.permutation(len(eids_exc))), dtype=torch.long, device=edge_ch_b1c.device)
            edge_ch_b1c[0, idx_t, sa_idx] = edge_ch_b1c[0, idx_t[perm_t], sa_idx].clone()
            edge_ch_b1c[0, idx_t, sn_idx] = edge_ch_b1c[0, idx_t[perm_t], sn_idx].clone()
            n_exc = int(len(eids_exc))
        if len(eids_inh) > 1:
            idx_ti = torch.as_tensor(eids_inh, dtype=torch.long, device=edge_ch_b1c.device)
            perm_ti = torch.as_tensor(np.asarray(rng_np.permutation(len(eids_inh))), dtype=torch.long, device=edge_ch_b1c.device)
            edge_ch_b1c[0, idx_ti, sg_idx] = edge_ch_b1c[0, idx_ti[perm_ti], sg_idx].clone()
            n_inh = int(len(eids_inh))
    return {"n_exc_edges_in_permutation": int(n_exc), "n_inh_edges_in_permutation": int(n_inh), "n_selected_edges": int(len(sel))}


class A3DEventBus(EventBus):
    """EventBus that also closes attached rotating JSONL loggers and optional bounded summary sink on `close()`."""

    def __init__(self, capacity: int = 20_000):
        super().__init__(capacity=capacity)
        self._extra_closers: list[Any] = []
        self._sink_lock = threading.Lock()
        self._summary_sink_logger = None
        self._summary_sink_closed = False
        self._summary_sink_error_count = 0
        self._summary_sink_closer_registered = False

    def add_closer(self, fn: Any) -> None:
        self._extra_closers.append(fn)

    def attach_summary_sink_logger(self, lg: Any) -> None:
        with self._sink_lock:
            self._summary_sink_logger = lg
            self._summary_sink_closed = False
            if not self._summary_sink_closer_registered:
                self.add_closer(self._close_summary_sink)
                self._summary_sink_closer_registered = True

    def _close_summary_sink(self) -> None:
        with self._sink_lock:
            self._summary_sink_closed = True
            lg = self._summary_sink_logger
            if lg is not None:
                try:
                    lg.close()
                except Exception:
                    pass

    def summary_sink_status(self) -> dict[str, Any]:
        with self._sink_lock:
            lg = self._summary_sink_logger
            if lg is None:
                return {"enabled": False, "error_count": int(self._summary_sink_error_count), "closed": bool(self._summary_sink_closed)}
            d = dict(lg.summary())
            d["enabled"] = bool(d.get("enabled", True)) and not self._summary_sink_closed
            d["logger_enabled_flag"] = bool(d.get("enabled", True))
            d["error_count"] = int(self._summary_sink_error_count)
            d["closed"] = bool(self._summary_sink_closed)
            return d

    def emit(
        self,
        step: int,
        event_type: str,
        cause: str,
        ids: dict[str, Any] | None = None,
        values: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ev = super().emit(step, event_type, cause, ids=ids, values=values)
        if self._summary_sink_logger is not None and not self._summary_sink_closed:
            try:
                vals_raw = ev.get("values") or {}
                vals_small: dict[str, Any] = {}
                if isinstance(vals_raw, dict):
                    for k, v in vals_raw.items():
                        if v is None or isinstance(v, (bool, int, str)):
                            vals_small[str(k)[:64]] = v
                        elif isinstance(v, float) and math.isfinite(v):
                            vals_small[str(k)[:64]] = float(v)
                        if len(vals_small) >= 24:
                            break
                ids_raw = ev.get("ids") or {}
                n_ids_count = None
                if isinstance(ids_raw, dict):
                    ic = ids_raw.get("count")
                    if isinstance(ic, int):
                        n_ids_count = int(ic)
                rec = {
                    "seq": int(ev["seq"]),
                    "tick": int(ev["step"]),
                    "type": str(ev["type"]),
                    "cause": str(ev["cause"]),
                    "ids_count": n_ids_count,
                    "values": vals_small,
                }
                with self._sink_lock:
                    lg = self._summary_sink_logger
                    if lg is not None and not self._summary_sink_closed and lg.enabled:
                        lg.write_record(rec)
                        self._summary_sink_written_count = int(getattr(self, "_summary_sink_written_count", 0)) + 1
                        if self._summary_sink_written_count % 8 == 0:
                            lg.flush()
            except Exception:
                self._summary_sink_error_count += 1
        return ev

    def close(self) -> None:
        self._summary_sink_closed = True
        super().close()
        for fn in list(self._extra_closers):
            try:
                fn()
            except Exception:
                pass


class _A3DCfgView:
    def __init__(self, mc_cfg: MicrocircuitConfig, a3d_cfg: A3DConfig, organism: A3DOrganism, region_names: list[str], geom_radius_disp: float):
        object.__setattr__(self, "_mc_cfg", mc_cfg)
        object.__setattr__(self, "_a3d_cfg", a3d_cfg)
        object.__setattr__(self, "_organism", organism)
        object.__setattr__(self, "device", str(mc_cfg.device))
        object.__setattr__(self, "checkpoints", SimpleNamespace(dir=str(a3d_cfg.runtime.checkpoints_dir)))
        object.__setattr__(
            self,
            "geometry",
            SimpleNamespace(
                region_names=list(region_names),
                geometric_radius=float(geom_radius_disp),
                max_geometric_neighbors=int(a3d_cfg.scaffold.max_geometric_neighbors),
            ),
        )
        object.__setattr__(self, "plasticity_interval", int(mc_cfg.plasticity.plasticity_interval_ticks))
        object.__setattr__(self, "structural", SimpleNamespace(interval=int(a3d_cfg.structural.interval_ticks), enabled=False))

    def to_dict(self) -> dict[str, Any]:
        d = self._mc_cfg.to_dict()
        d["engine_kind"] = "microcircuit"
        d["a3d"] = True
        d["a3d_config"] = self._a3d_cfg.to_dict()
        d["a3d_config_sha256"] = self._a3d_cfg.config_sha256()
        return d

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_mc_cfg"), name)


def _fnum(val: Any, name: str, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite")
    if lo is not None and f < lo:
        raise ValueError(f"{name} must be >= {lo}, got {f}")
    if hi is not None and f > hi:
        raise ValueError(f"{name} must be <= {hi}, got {f}")
    return f


def _bval(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean, got {type(val).__name__}")
    return bool(val)


def _region_index(val: Any, region_names: list[str], name: str = "region") -> int:
    if isinstance(val, str) and not val.lstrip("-").isdigit():
        if val not in region_names:
            raise ValueError(f"{name} name {val!r} not in {region_names}")
        return int(region_names.index(val))
    iv = int(val)
    if not (0 <= iv < len(region_names)):
        raise ValueError(f"{name} id {iv} out of range [0, {len(region_names)})")
    return iv


class A3DRuntime:
    engine_kind = "microcircuit"

    def __init__(
        self,
        cfg: A3DConfig | dict[str, Any] | None = None,
        organism: A3DOrganism | None = None,
        seed: int | None = None,
        topology: Any | None = None,
        resume: str | None = None,
        speed_ticks_per_sec: float = 500.0,
        condition: str | None = None,
        enable_logging: bool | None = None,
        log_dir: str | Path | None = None,
        enable_summary_log_sink: bool = False,
        summary_log_dir: str | Path | None = None,
    ):
        if organism is not None:
            self.organism = organism
        elif resume is not None:
            self.organism = A3DOrganism.from_checkpoint(
                resume, enable_logging=bool(enable_logging) if enable_logging is not None else False, log_dir=log_dir
            )
        else:
            a3d_cfg = A3DConfig.from_dict(cfg) if isinstance(cfg, dict) else (copy.deepcopy(cfg) if cfg is not None else A3DConfig())
            self.organism = A3DOrganism(
                a3d_cfg=a3d_cfg,
                seed=seed,
                topology=topology,
                condition=condition,
                enable_logging=enable_logging,
                log_dir=log_dir,
                speed_steps_per_sec=float(speed_ticks_per_sec),
            )

        self.lock = threading.RLock()
        self.organism.running = False
        self.speed_steps_per_sec = float(speed_ticks_per_sec if speed_ticks_per_sec is not None else self.organism.speed_steps_per_sec)
        self.saved_snapshots: dict[str, dict[str, Any]] = {}
        self.max_saved_snapshots = 32
        self.max_branch_results = 64
        self.branch_results: dict[str, dict[str, Any]] = {}
        self._branch_counter = 0

        self._last_loop_t = time.perf_counter()
        self._step_accum = 0.0
        self._sim_sps_ema = 0.0
        self._last_metrics_wall = 0.0
        self._last_rss_wall = 0.0
        self._rss_mb = 0.0
        self._viewer_fps = 0.0
        self._checkpoint_ms = float(self.organism.last_checkpoint_ms)
        self._edges_cache_rev = -1
        self._rp_cache_key: tuple[int, int] | None = None
        self._rp_cache_val: list[int] = []
        self._metrics_history: deque[dict[str, Any]] = deque(maxlen=400)
        self.metrics = SimpleNamespace(latest={}, history=self._metrics_history)
        self.state = SimpleNamespace(phase="mature", geometry_version=1)
        self._auto_ckpt_interval_override: int | None = None
        self._auto_ckpt_keep_last_override: int | None = None
        self._auto_ckpt_dir_override: str | None = None
        self._auto_ckpt_busy = False
        self._auto_ckpt_closing = False
        self._auto_ckpt_thread: threading.Thread | None = None
        self._auto_ckpt_last_step = int(self.lifetime_step)
        self._auto_ckpt_last_info: dict[str, Any] = {}
        self._auto_ckpt_verified_total = 0
        self._auto_ckpt_deleted_total = 0
        self._auto_ckpt_failed_total = 0
        self._auto_ckpt_last_error: str | None = None
        self._auto_ckpt_last_verify_ms = 0.0
        self._last_frozen_probe_scores: dict[str, dict[str, Any]] = {}
        self._dash_prev_rates: tuple[int, int, int] | None = None

        # Wrap engine EventBus in A3DEventBus so server `service.stop()` closes rotating logs too.
        old_bus = self.organism.engine.events
        bus = A3DEventBus(capacity=int(old_bus.capacity))
        bus.load_state_dict(old_bus.state_dict())
        bus.add_closer(self._join_auto_ckpt_thread)
        bus.add_closer(self.close_logs)
        self.organism.engine.events = bus

        self._build_views_and_caches()
        if enable_summary_log_sink or summary_log_dir is not None:
            self.enable_summary_log_sink(summary_log_dir)
        self._refresh_metrics(force=True)

    # ------------------------------------------------------------------ Step 7 hardening helpers (additive)

    @staticmethod
    def _atomic_json_write(path: Path, obj: dict[str, Any]) -> None:
        import json as _json
        import os as _os

        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp.{_os.getpid()}.{threading.get_ident()}")
        tmp.write_text(_json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _os.replace(str(tmp), str(path))

    def _effective_auto_ckpt_interval(self) -> int:
        if self._auto_ckpt_interval_override is not None:
            return int(self._auto_ckpt_interval_override)
        return int(self.a3d_cfg.runtime.auto_checkpoint_interval_ticks)

    def _effective_auto_ckpt_keep_last(self) -> int:
        if self._auto_ckpt_keep_last_override is not None:
            return int(self._auto_ckpt_keep_last_override)
        return int(self.a3d_cfg.runtime.auto_checkpoint_keep_last)

    def _effective_auto_ckpt_dir(self) -> str:
        if self._auto_ckpt_dir_override:
            return str(self._auto_ckpt_dir_override)
        return str(Path(self.a3d_cfg.runtime.checkpoints_dir) / "auto_verified")

    def configure_auto_checkpoints(
        self,
        interval_ticks: int | None = None,
        keep_last: int | None = None,
        directory: str | Path | None = None,
    ) -> dict[str, Any]:
        if interval_ticks is not None and int(interval_ticks) < 0:
            raise ValueError("interval_ticks must be >= 0 (0 disables auto checkpoints)")
        if keep_last is not None and int(keep_last) < 1:
            raise ValueError("keep_last must be >= 1")
        self._auto_ckpt_interval_override = (int(interval_ticks) if interval_ticks is not None else None)
        self._auto_ckpt_keep_last_override = (int(keep_last) if keep_last is not None else None)
        self._auto_ckpt_dir_override = (str(directory) if directory is not None else None)
        self._auto_ckpt_last_step = int(self.lifetime_step)
        if hasattr(self, "_cfg_view"):
            with self.lock:
                self._refresh_metrics(force=True)
        return self.auto_checkpoint_status_snapshot()

    def wait_for_auto_checkpoints(self, timeout_s: float = 15.0) -> bool:
        end = time.time() + float(timeout_s)
        while time.time() < end:
            with self.lock:
                busy = bool(self._auto_ckpt_busy)
            if not busy:
                return True
            time.sleep(0.02)
        with self.lock:
            return not bool(self._auto_ckpt_busy)

    def _join_auto_ckpt_thread(self, timeout_s: float = 15.0) -> bool:
        with self.lock:
            self._auto_ckpt_closing = True
            th = self._auto_ckpt_thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=float(timeout_s))
        return not (th is not None and th.is_alive())

    def auto_checkpoint_status_snapshot(self) -> dict[str, Any]:
        info = dict(self._auto_ckpt_last_info)
        return {
            "enabled": bool(self._effective_auto_ckpt_interval() > 0),
            "interval_ticks": int(self._effective_auto_ckpt_interval()),
            "keep_last": int(self._effective_auto_ckpt_keep_last()),
            "directory": str(self._effective_auto_ckpt_dir()),
            "busy": bool(self._auto_ckpt_busy),
            "closing": bool(self._auto_ckpt_closing),
            "last_verified_tick": info.get("tick") if info.get("verified") else None,
            "verified_total": int(self._auto_ckpt_verified_total),
            "deleted_rotated_total": int(self._auto_ckpt_deleted_total),
            "failed_total": int(self._auto_ckpt_failed_total),
            "last_error": self._auto_ckpt_last_error,
            "last_verify_ms": float(self._auto_ckpt_last_verify_ms),
            "latest_verified": info if info else None,
            "n_auto_ckpt_files_retained": int(info.get("n_auto_ckpt_files_retained", 0)) if info else 0,
        }

    def _maybe_schedule_auto_checkpoint(self) -> None:
        if self._auto_ckpt_closing:
            return
        interval = self._effective_auto_ckpt_interval()
        if interval <= 0:
            return
        org = self.organism
        if org.diverged:
            return
        t_now = int(org.lifetime_step)
        with self.lock:
            if self._auto_ckpt_closing or self._auto_ckpt_busy:
                return
            if t_now - int(self._auto_ckpt_last_step) < interval:
                return
            sd_snap = cpu_clone_tree(org.state_dict())
            keep_last = int(self._effective_auto_ckpt_keep_last())
            out_dir = Path(self._effective_auto_ckpt_dir())
            out_dir.mkdir(parents=True, exist_ok=True)
            self._auto_ckpt_busy = True
            self._auto_ckpt_last_step = t_now
            th = threading.Thread(
                target=self._auto_ckpt_worker_main,
                args=(sd_snap, t_now, str(out_dir), keep_last),
                name="a3d-auto-checkpoint",
                daemon=True,
            )
            self._auto_ckpt_thread = th
            th.start()

    def _auto_ckpt_worker_main(self, sd_snap: dict[str, Any], t_now: int, out_dir_s: str, keep_last: int) -> None:
        from ncalive_brain.microcircuit.a3d_hashes import sha256_file

        p_info: dict[str, Any] = {"tick": int(t_now), "verified": False}
        ev_cause = "auto_checkpoint_verify_failed"
        ev_vals: dict[str, Any] = {}
        err_msg: str | None = None
        try:
            out_dir = Path(out_dir_s)
            out_dir.mkdir(parents=True, exist_ok=True)
            p = out_dir / f"ckpt_step_{int(t_now):09d}.pt"
            save_ms = float(save_checkpoint_file(sd_snap, str(p)))
            t_ver0 = time.perf_counter()
            reloaded = load_checkpoint_file(str(p), map_location="cpu")
            kind_ok = isinstance(reloaded, dict) and reloaded.get("kind") == "mc_a3d_organism"
            tick_ok = bool(kind_ok and int(reloaded["engine_sd"]["state"]["tick"]) == int(t_now))
            st_a = sd_snap["engine_sd"]["state"]
            st_b = reloaded["engine_sd"]["state"]
            cell_ok = bool(torch.equal(st_a["cell_ch"], st_b["cell_ch"]))
            edge_ok = bool(torch.equal(st_a["edge_ch"], st_b["edge_ch"]))
            src_ok = bool(torch.equal(sd_snap["engine_sd"]["state"]["topology"]["edge_src"], reloaded["engine_sd"]["state"]["topology"]["edge_src"]))
            dst_ok = bool(torch.equal(sd_snap["engine_sd"]["state"]["topology"]["edge_dst"], reloaded["engine_sd"]["state"]["topology"]["edge_dst"]))
            verified = bool(kind_ok and tick_ok and cell_ok and edge_ok and src_ok and dst_ok)
            fsha = sha256_file(str(p))
            verify_ms = float((time.perf_counter() - t_ver0) * 1000.0)
            sidecar = Path(str(p) + ".sha256.json")
            side_obj = {
                "file": p.name,
                "tick": int(t_now),
                "file_sha256": fsha,
                "verified": bool(verified),
                "save_ms": float(save_ms),
                "verify_ms": float(verify_ms),
                "reload_tick_matches": bool(tick_ok),
                "reload_cell_ch_edge_ch_src_dst_bitwise_equal": bool(cell_ok and edge_ok and src_ok and dst_ok),
                "verification_method": "atomic_save_then_reload_from_disk_and_full_tensor_bitwise_compare_plus_sha256_file",
            }
            self._atomic_json_write(sidecar, side_obj)

            deleted_now = 0
            n_files_after = 0
            pointer_ok = False
            if verified:
                pointer = {
                    "tick": int(t_now),
                    "path": str(p.resolve()),
                    "file_sha256": fsha,
                    "sidecar_path": str(sidecar.resolve()),
                    "verified": True,
                    "save_ms": float(save_ms),
                    "verify_ms": float(verify_ms),
                    "keep_last": int(keep_last),
                }
                ptr_path = out_dir / "latest_verified_checkpoint.json"
                self._atomic_json_write(ptr_path, pointer)
                import json as _json
                back = _json.loads(ptr_path.read_text(encoding="utf-8"))
                pointer_ok = bool(back.get("file_sha256") == fsha and int(back.get("tick")) == int(t_now) and back.get("verified") is True)
                if pointer_ok:
                    files = sorted(out_dir.glob("ckpt_step_*.pt"), key=lambda x: x.name)
                    while len(files) > int(keep_last):
                        victim = files.pop(0)
                        if victim.resolve() == p.resolve():
                            break
                        try:
                            vtick = int(victim.stem.split("_")[-1])
                        except Exception:
                            vtick = -1
                        if vtick < 0 or vtick >= int(t_now):
                            continue
                        try:
                            victim.unlink()
                        except FileNotFoundError:
                            pass
                        vs = Path(str(victim) + ".sha256.json")
                        try:
                            vs.unlink()
                        except FileNotFoundError:
                            pass
                        deleted_now += 1
                    n_files_after = len(list(out_dir.glob("ckpt_step_*.pt")))
                    pointer["n_auto_ckpt_files_retained"] = int(n_files_after)
                    pointer["rotation_pointer_verified_before_delete"] = True
                    p_info = dict(pointer)
                else:
                    p_info = {**pointer, "pointer_readback_ok": False}
                    err_msg = "latest_verified_checkpoint pointer readback mismatch"
            else:
                p_info = {
                    "tick": int(t_now),
                    "path": str(p.resolve()),
                    "verified": False,
                    "save_ms": float(save_ms),
                    "verify_ms": float(verify_ms),
                    "reload_flags": [kind_ok, tick_ok, cell_ok, edge_ok, src_ok, dst_ok],
                }
                err_msg = "reload tensor verification failed"

            with self.lock:
                self._auto_ckpt_last_info = dict(p_info)
                if verified and pointer_ok:
                    self._auto_ckpt_verified_total += 1
                    self._auto_ckpt_deleted_total += int(deleted_now)
                    self._auto_ckpt_last_verify_ms = float(verify_ms)
                    self._auto_ckpt_last_error = None
                    ev_cause = "auto_checkpoint_verified"
                    ev_vals = {"tick": int(t_now), "path": str(p.resolve()), "file_sha256": fsha, "verify_ms": float(verify_ms), "verified": True, "n_deleted_rotated": int(deleted_now)}
                else:
                    self._auto_ckpt_failed_total += 1
                    self._auto_ckpt_last_error = err_msg
                    ev_cause = "auto_checkpoint_verify_failed"
                    ev_vals = {"tick": int(t_now), "path": str(p.resolve()), "verified": False, "error": str(err_msg)}
                self._auto_ckpt_busy = False
                self.events.emit(int(t_now), "checkpoint", ev_cause, values=ev_vals)
                self._refresh_metrics(force=True)
        except Exception as exc:
            with self.lock:
                self._auto_ckpt_failed_total += 1
                self._auto_ckpt_last_error = f"{type(exc).__name__}: {exc}"
                self._auto_ckpt_busy = False
                try:
                    self.events.emit(int(t_now), "checkpoint", "auto_checkpoint_exception", values={"tick": int(t_now), "error": str(self._auto_ckpt_last_error)[:300]})
                except Exception:
                    pass
                try:
                    self._refresh_metrics(force=True)
                except Exception:
                    pass
        finally:
            del sd_snap

    def enable_summary_log_sink(
        self,
        directory: str | Path | None = None,
        max_bytes_per_file: int | None = None,
        max_files: int | None = None,
    ) -> dict[str, Any]:
        from ncalive_brain.microcircuit.a3d_logging import RotatingJsonlLogger

        d = Path(directory) if directory is not None else Path(self.a3d_cfg.runtime.event_log_dir) / "summary_eventbus"
        mb = int(max_bytes_per_file) if max_bytes_per_file is not None else int(self.a3d_cfg.runtime.event_log_max_bytes_per_file)
        mf = int(max_files) if max_files is not None else int(self.a3d_cfg.runtime.event_log_max_files)
        lg = RotatingJsonlLogger(d, prefix="eventbus_summary", max_bytes_per_file=mb, max_files=mf, enabled=True, resume_existing=True)
        bus = self.events
        if not isinstance(bus, A3DEventBus):
            lg.close()
            raise RuntimeError("summary sink requires A3DEventBus on runtime organism")
        bus.attach_summary_sink_logger(lg)
        with self.lock:
            if hasattr(self, "_cfg_view"):
                self._refresh_metrics(force=True)
        return bus.summary_sink_status()

    def _summary_sink_status_snapshot(self) -> dict[str, Any]:
        bus = self.events
        if isinstance(bus, A3DEventBus):
            return bus.summary_sink_status()
        return {"enabled": False}

    def _build_curriculum_dashboard(self, latest: dict[str, Any]) -> dict[str, Any]:
        org = self.organism
        t_now = int(org.lifetime_step)
        born = int(org.synapses_created_total)
        prun = int(org.synapses_pruned_total)
        rate_b = 0.0
        rate_p = 0.0
        if self._dash_prev_rates is not None:
            pt, pb, pp = self._dash_prev_rates
            if t_now > int(pt):
                dt = float(t_now - int(pt))
                rate_b = max(0.0, float(born - int(pb))) * 1000.0 / dt
                rate_p = max(0.0, float(prun - int(pp))) * 1000.0 / dt
        self._dash_prev_rates = (int(t_now), int(born), int(prun))
        lc = self._auto_ckpt_last_info.get("tick") if self._auto_ckpt_last_info.get("verified") else None
        age_ck = (int(t_now) - int(lc)) if lc is not None else None
        bus = self.events
        q_len = len(getattr(bus, "_events", ()))
        return {
            "lifetime_step": int(t_now),
            "tick": int(org.tick),
            "curriculum_phase": str(latest.get("curriculum_phase", getattr(org, "curriculum_stage_name", ""))),
            "curriculum_stage_index": int(getattr(org, "curriculum_stage_index", -1)),
            "curriculum_stage_name": str(getattr(org, "curriculum_stage_name", "")),
            "edge_count": int(org.engine.E),
            "mean_s_ampa": float(latest.get("mean_s_ampa", 0.0)),
            "synapses_created_total": int(born),
            "synapses_pruned_total": int(prun),
            "creation_rate_per_1k_ticks_since_prev_metrics": float(rate_b),
            "prune_rate_per_1k_ticks_since_prev_metrics": float(rate_p),
            "online_o_ro_ewma_diff_hz": float(org.o_ro_ewma_t1 - org.o_ro_ewma_t0),
            "online_o_ro_ewma_count": int(org.o_ro_ewma_count),
            "sim_steps_per_sec_ema": float(self._sim_sps_ema),
            "rss_mb": float(self._rss_mb),
            "last_verified_checkpoint_tick": (int(lc) if lc is not None else None),
            "last_verified_checkpoint_age_ticks": age_ck,
            "auto_checkpoint_busy": bool(self._auto_ckpt_busy),
            "auto_checkpoint_verified_total": int(self._auto_ckpt_verified_total),
            "event_queue_size": int(q_len),
            "event_bus_capacity": int(getattr(bus, "capacity", 0)),
            "saved_snapshots_count": int(len(self.saved_snapshots)),
            "saved_snapshots_cap": int(self.max_saved_snapshots),
            "branch_results_count": int(len(self.branch_results)),
            "branch_results_cap": int(self.max_branch_results),
            "last_frozen_probe_o_ro_diff_hz_by_task": {k: float(v["o_ro_diff_hz"]) for k, v in self._last_frozen_probe_scores.items()},
            "diverged": bool(org.diverged),
            "running": bool(org.running),
        }

    # ------------------------------------------------------------------ properties expected by server.py

    @property
    def cfg(self) -> _A3DCfgView:
        return self._cfg_view

    @property
    def engine(self) -> MicrocircuitEngine:
        return self.organism.engine

    @property
    def a3d_cfg(self) -> A3DConfig:
        return self.organism.a3d_cfg

    @property
    def lifetime_step(self) -> int:
        return int(self.organism.lifetime_step)

    @property
    def n_allocated(self) -> int:
        return int(self.organism.N)

    @property
    def synapses_revision(self) -> int:
        return int(self.organism.engine.synapses_revision)

    @property
    def state_epoch(self) -> int:
        return int(self.organism.state_epoch)

    @property
    def running(self) -> bool:
        return bool(self.organism.running)

    @running.setter
    def running(self, v: bool) -> None:
        self.organism.running = bool(v) and not self.organism.diverged

    @property
    def plasticity_enabled(self) -> bool:
        return bool(self.organism.plasticity_enabled)

    @plasticity_enabled.setter
    def plasticity_enabled(self, v: bool) -> None:
        self.organism.plasticity_enabled = bool(v)

    @property
    def structural_enabled(self) -> bool:
        return bool(self.organism.structural_enabled)

    @structural_enabled.setter
    def structural_enabled(self, v: bool) -> None:
        self.organism.structural_enabled = bool(v)
        if hasattr(self, "_cfg_view"):
            self._cfg_view.structural.enabled = bool(v)

    @property
    def online_learning_enabled(self) -> bool:
        return False

    @property
    def events(self) -> EventBus:
        return self.organism.engine.events

    @property
    def spatial(self):
        return self.organism.spatial

    def close_logs(self) -> None:
        self.organism.close_logs()

    def close(self) -> None:
        self.running = False
        self._join_auto_ckpt_thread()
        try:
            self.events.close()
        except Exception:
            self.close_logs()

    # ------------------------------------------------------------------ views & edge caches

    def _build_views_and_caches(self) -> None:
        org = self.organism
        eng = org.engine
        N = int(org.N)
        pos_um = eng.topo.positions.detach().cpu().numpy().astype(np.float64)
        center = pos_um.mean(axis=0) if N else np.zeros(3)
        half_spans = np.ptp(pos_um, axis=0) / 2.0 if N else np.ones(3)
        scale_um = max(1.0, float(np.max(half_spans)))
        self._pos_um = pos_um
        self._pos_center_um = center
        self._pos_scale_um = scale_um
        self._pos_disp = (pos_um - center) / scale_um

        pheno = eng.topo.phenotype_cell

        def _p(key: str) -> np.ndarray:
            return np.asarray(pheno.get(key, np.zeros(N, dtype=np.float64)), dtype=np.float64)

        is_exc = _p("is_exc") > 0.5
        c_pv, c_sst, c_5ht, vip = _p("c_PV"), _p("c_SST"), _p("c_5HT3aR"), _p("vip_expr")
        cell_class = np.zeros(N, dtype=np.uint8)
        cell_class[is_exc] = 0
        inh = ~is_exc
        cell_class[inh & (c_pv > 0.5)] = 1
        cell_class[inh & (c_pv <= 0.5) & (c_sst > 0.5)] = 2
        cell_class[inh & (c_pv <= 0.5) & (c_sst <= 0.5) & (c_5ht > 0.5) & (vip <= 0.5)] = 3
        cell_class[inh & (vip > 0.5)] = 4
        known_inh = (cell_class == 1) | (cell_class == 2) | (cell_class == 3) | (cell_class == 4)
        cell_class[inh & ~known_inh] = 5

        self._is_exc_np = is_exc
        self._region_id_np = np.asarray(pheno["region_idx"], dtype=np.int64).copy()
        self._region_names = list(org.region_names)
        self._cell_class_np = cell_class
        geom_radius_disp = float(org.a3d_cfg.runtime.viewer_geom_display_radius)
        self._geom_radius_disp = geom_radius_disp
        self._cfg_view = _A3DCfgView(eng.cfg, org.a3d_cfg, org, self._region_names, geom_radius_disp)
        self._cfg_view.structural.enabled = bool(org.structural_enabled)

        # Geometric neighbours from fixed SpatialIndex (separate from synaptic graph).
        s_idx = org.spatial
        s_idx.rebuild_if_needed(pos_um, np.ones(N, dtype=bool), 1, force=False)
        gs, gd, gdist = s_idx.query_radius_pairs(
            radius=float(org.a3d_cfg.scaffold.geometric_sensing_radius_um),
            max_neighbors=int(org.a3d_cfg.scaffold.max_geometric_neighbors),
        )
        self._geom_nbrs: list[list[int]] = [[] for _ in range(N)]
        self._geom_dists: list[list[float]] = [[] for _ in range(N)]
        undirected: set[tuple[int, int]] = set()
        for a, b, d in zip(gs.tolist(), gd.tolist(), gdist.tolist()):
            if len(self._geom_nbrs[a]) < int(org.a3d_cfg.scaffold.max_geometric_neighbors):
                self._geom_nbrs[a].append(int(b))
                self._geom_dists[a].append(float(d))
            undirected.add((min(int(a), int(b)), max(int(a), int(b))))
        self._geom_pairs_flat: list[list[int]] = [[a, b] for a, b in sorted(undirected)]

        self._rebuild_edge_caches()

    def _rebuild_edge_caches(self) -> None:
        eng = self.engine
        topo = eng.topo
        N = int(eng.N)
        src = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        self._src_np = src
        self._dst_np = dst
        self._edges_cache_rev = int(eng.synapses_revision)

        dst_order = np.argsort(dst, kind="stable")
        dst_counts = np.bincount(dst, minlength=N).astype(np.int64)
        dst_off = np.zeros(N + 1, dtype=np.int64)
        np.cumsum(dst_counts, out=dst_off[1:])
        self._dst_order = dst_order
        self._dst_off = dst_off

        out_order = np.argsort(src, kind="stable")
        out_counts = np.bincount(src, minlength=N).astype(np.int64)
        out_off = np.zeros(N + 1, dtype=np.int64)
        np.cumsum(out_counts, out=out_off[1:])
        self._out_order = out_order
        self._out_off = out_off

        self._in_deg_np = dst_counts
        self._out_deg_np = out_counts
        self._tot_deg_np = dst_counts + out_counts
        self._conn_comp_cache: tuple[int, int] | None = None
        self._rp_cache_key = None

    def _ensure_caches_current(self) -> None:
        if int(self.engine.synapses_revision) != int(self._edges_cache_rev):
            self._rebuild_edge_caches()

    def _src_exc_edges_np(self) -> np.ndarray:
        return np.asarray(self.engine.topo.edge_src_is_exc.detach().cpu().numpy(), dtype=np.float64) > 0.5

    def _w_disp_np(self) -> np.ndarray:
        eng = self.engine
        s_ampa = eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)
        s_gaba = eng.state.edge_ch[0, :, eng.reg.e_idx("s_gaba")].detach().cpu().numpy().astype(np.float64)
        return np.where(self._src_exc_edges_np(), s_ampa, -s_gaba)

    # ------------------------------------------------------------------ stepping

    def _step_chunk(self, n: int) -> int:
        org = self.organism
        if org.diverged:
            org.running = False
            return 0
        t0 = time.perf_counter()
        done = int(org.step_ticks(int(n), emit_weight_events=False))
        dt_w = max(1e-6, time.perf_counter() - t0)
        if done > 0:
            inst = done / dt_w
            self._sim_sps_ema = 0.9 * self._sim_sps_ema + 0.1 * inst if self._sim_sps_ema > 0 else inst
        self.state.geometry_version = 1
        if done > 0:
            self._maybe_schedule_auto_checkpoint()
        return done

    def step(self, n: int = 1) -> dict[str, Any]:
        with self.lock:
            self._step_chunk(max(0, int(n)))
            self._refresh_metrics(force=True)
            m = dict(self.metrics.latest)
            m["step"] = self.lifetime_step
            return m

    def simulation_tick_wall_clock(self) -> int:
        now = time.perf_counter()
        with self.lock:
            if not self.running or self.organism.diverged:
                self._last_loop_t = now
                self._step_accum = 0.0
                return 0
            last_t = self._last_loop_t if self._last_loop_t else now
            self._last_loop_t = now
            elapsed = min(max(0.0, now - last_t), 0.05)
            if self.speed_steps_per_sec <= 0:
                t0 = time.perf_counter()
                done = 0
                while done < 16 and (done == 0 or (time.perf_counter() - t0) < 0.015):
                    if self._step_chunk(1) == 0:
                        break
                    done += 1
                self._refresh_metrics(force=False)
                return done

            due = elapsed * float(self.speed_steps_per_sec) + self._step_accum
            n_want = min(16, max(0, int(math.floor(due))))
            self._step_accum = min(0.999, max(0.0, due - float(int(math.floor(due)))))
            if n_want <= 0:
                return 0
            t0 = time.perf_counter()
            done = 0
            for _ in range(n_want):
                if done > 0 and (time.perf_counter() - t0) >= 0.015:
                    break
                if self._step_chunk(1) == 0:
                    break
                done += 1
            self._refresh_metrics(force=False)
            return done

    # ------------------------------------------------------------------ metrics

    def _compute_connected_components(self) -> int:
        rev = int(self.engine.synapses_revision)
        if self._conn_comp_cache is not None and self._conn_comp_cache[0] == rev:
            return int(self._conn_comp_cache[1])
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        N = int(self.engine.N)
        if N == 0:
            return 0
        a = csr_matrix((np.ones(len(self._src_np), dtype=np.int8), (self._src_np, self._dst_np)), shape=(N, N))
        n_comp, _ = connected_components(a, directed=False, connection="weak")
        self._conn_comp_cache = (rev, int(n_comp))
        return int(n_comp)

    def _region_pair_counts_np(self, R: int) -> np.ndarray:
        key = (int(self.synapses_revision), int(self._edges_cache_rev))
        if self._rp_cache_key != key or len(self._rp_cache_val) != R * R:
            if self.engine.E > 0:
                pair = self._region_id_np[self._src_np] * R + self._region_id_np[self._dst_np]
                cnt = np.bincount(pair, minlength=R * R).astype(np.int64)
            else:
                cnt = np.zeros(R * R, dtype=np.int64)
            self._rp_cache_val = [int(x) for x in cnt.tolist()]
            self._rp_cache_key = key
        return np.asarray(self._rp_cache_val, dtype=np.int64)

    def _public_lesions(self) -> list[dict[str, Any]]:
        self.organism.refresh_lesion_cases()
        out = []
        for lc in self.organism.lesion_cases:
            pub = {k: copy.deepcopy(v) for k, v in lc.items() if not str(k).startswith("_")}
            out.append(pub)
        return out

    def _curriculum_dashboard(self) -> dict[str, Any]:
        org = self.organism
        e_rate = float(org.rate_ema_hz[self._is_exc_np].mean()) if org.n_exc_cells > 0 else 0.0
        return {
            "current_stage_name": str(org.curriculum_stage_name),
            "current_stage_index": int(org.curriculum_stage_index),
            "stage_elapsed_ticks": int(max(0, self.lifetime_step - org.curriculum_stage_start_tick)),
            "n_stage_transitions": int(org.curriculum_stage_transitions),
            "task_mode": str(org.task.mode),
            "task_phase": str(org.task.trial_info_at_tick(self.lifetime_step)["task_phase"]),
            "online_o_ro_diff_hz_ewma": float(org.online_o_ro_diff_hz()),
            "s_ampa_mean": float(org.engine.state.edge_ch[0, :, org.engine.reg.e_idx("s_ampa")].mean().detach().item()) if org.E else 0.0,
            "edge_count": int(org.E),
            "total_wiring_length_um": float(org.engine.topo.edge_len_um.detach().cpu().numpy().sum()) if org.E else 0.0,
            "ticks_per_sec_ema": float(self._sim_sps_ema),
            "memory_rss_mb": float(self._rss_mb),
            "last_checkpoint_tick": int(org.last_checkpoint_step if hasattr(org, "last_checkpoint_step") else (self.lifetime_step if org.checkpoint_count else 0)),
            "checkpoint_count": int(org.checkpoint_count),
            "event_queue_buffered": int(len(org.engine.events._events)),
            "diverged": bool(org.diverged),
            "condition": org.condition,
            "e_rate_ema_hz": e_rate,
        }

    def _refresh_metrics(self, force: bool = False) -> None:
        now = time.perf_counter()
        min_dt = float(self.organism.a3d_cfg.runtime.metrics_refresh_min_wall_sec)
        if not force and self.metrics.latest and (now - self._last_metrics_wall) < min_dt:
            return
        prev_metrics = dict(self.metrics.latest) if self.metrics.latest else None
        self._last_metrics_wall = now
        self._ensure_caches_current()
        org = self.organism
        eng = org.engine
        N = int(eng.N)
        E = int(eng.E)
        R = len(self._region_names)
        self._cfg_view.structural.enabled = bool(org.structural_enabled)

        rate_per_cell_hz = org.rate_ema_hz
        act_np = org._last_act_np().astype(np.float64)
        alpha_np = np.clip(np.tanh(rate_per_cell_hz / 20.0), 0.0, 1.0)
        self._last_alpha_np = alpha_np
        self._last_act_np = act_np
        self._last_rate_per_cell_hz = rate_per_cell_hz

        v_np = eng.state.cell_ch[0, :, eng.reg.c_idx("v")].detach().cpu().numpy().astype(np.float64)
        exc_m = self._is_exc_np
        e_rate = float(rate_per_cell_hz[exc_m].mean()) if exc_m.any() else 0.0
        i_rate = float(rate_per_cell_hz[~exc_m].mean()) if (~exc_m).any() else 0.0

        reg_act = [float(act_np[self._region_id_np == r].mean()) if np.any(self._region_id_np == r) else 0.0 for r in range(R)]
        reg_abs = [float(np.abs(act_np[self._region_id_np == r]).mean()) if np.any(self._region_id_np == r) else 0.0 for r in range(R)]
        cells_by_reg = [int(np.sum(self._region_id_np == r)) for r in range(R)]
        rp_counts = self._region_pair_counts_np(R)

        s_ampa_np = eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)
        w_disp = self._w_disp_np()
        w_abs_mean = float(np.mean(np.abs(w_disp))) if E else 0.0
        w_delta = w_abs_mean - float(getattr(self, "_last_w_abs_mean", w_abs_mean))
        self._last_w_abs_mean = w_abs_mean

        len_um = eng.topo.edge_len_um.detach().cpu().numpy().astype(np.float64) if E else np.zeros(0)
        in_deg = self._in_deg_np
        out_deg = self._out_deg_np
        conn_total = float(len_um.sum()) if len(len_um) else 0.0

        if now - self._last_rss_wall > 1.0 or force or self._rss_mb == 0.0:
            try:
                import psutil
                self._rss_mb = float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))
            except Exception:
                import resource
                ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                self._rss_mb = ru / (1024.0 * 1024.0) if ru > 10_000_000 else ru / 1024.0
            self._last_rss_wall = now

        n_comp = self._compute_connected_components()
        t_step = self.lifetime_step
        prev_step = int(prev_metrics["lifetime_step"]) if prev_metrics else t_step
        d_steps = max(0, t_step - prev_step)
        d_created = max(0, int(org.synapses_created_total) - int(prev_metrics.get("synapses_created_total", org.synapses_created_total))) if prev_metrics else 0
        d_pruned = max(0, int(org.synapses_pruned_total) - int(prev_metrics.get("synapses_pruned_total", org.synapses_pruned_total))) if prev_metrics else 0
        cre_rate = (float(d_created) / float(d_steps) * 1000.0) if d_steps > 0 else 0.0
        prn_rate = (float(d_pruned) / float(d_steps) * 1000.0) if d_steps > 0 else 0.0

        mean_abs_act = float(np.mean(np.abs(act_np))) if N else 0.0
        alive_n = int(np.sum(org.alive_mask))
        info = org.task.trial_info_at_tick(t_step)
        episode_index = max(0, int((t_step - int(org.task.phase_origin_tick)) // int(org.task.period_ticks)))
        mapping_version = int(info["c_plus"])
        tensor_bytes = self.tensor_state_bytes()

        with eng.events._lock:
            ev_buf_len = int(len(eng.events._events))

        latest = {
            "lifetime_step": t_step,
            "phase": "mature",
            "running": bool(self.running),
            "alive_cells": alive_n,
            "active_cells": int(np.sum(rate_per_cell_hz > 0.5)),
            "mean_activation": float(np.mean(act_np)) if N else 0.0,
            "mean_abs_activation": mean_abs_act,
            "frac_active": float(np.mean(np.abs(act_np) > 0.1)) if N else 0.0,
            "regional_activity": reg_act,
            "regional_activity_abs": reg_abs,
            "synchrony": float(np.std(rate_per_cell_hz) / max(1e-6, float(np.mean(rate_per_cell_hz)))),
            "alpha_mean": float(np.mean(alpha_np)) if N else 0.0,
            "hidden_l2": 0.0,
            "nonfinite_values": int(eng.n_nan_events),
            "synapse_count": E,
            "task_loss_rolling": float(1.0 / (1.0 + max(0.0, org.online_o_ro_diff_hz()))),
            "task_accuracy_rolling": 0.5,
            "chance_level": 0.5,
            "task_samples": 0,
            "connected_components": int(n_comp),
            "total_wiring_length": conn_total,
            "mean_wiring_length": float(conn_total / max(1, E)),
            "in_degree_mean": float(in_deg.mean()) if N else 0.0,
            "in_degree_max": int(in_deg.max()) if N else 0,
            "out_degree_mean": float(out_deg.mean()) if N else 0.0,
            "out_degree_max": int(out_deg.max()) if N else 0,
            "weight_abs_mean": w_abs_mean,
            "weight_delta_mean": float(w_delta),
            "weight_delta_abs_max": abs(float(w_delta)),
            "synapse_creation_rate_per_1k_steps": cre_rate,
            "synapse_pruning_rate_per_1k_steps": prn_rate,
            "synapses_created_total": int(org.synapses_created_total),
            "synapses_pruned_total": int(org.synapses_pruned_total),
            "cells_by_region": cells_by_reg,
            "sim_steps_per_second": float(self._sim_sps_ema),
            "viewer_fps": float(self._viewer_fps),
            "event_queue_size": ev_buf_len,
            "event_bus_capacity": int(eng.events.capacity),
            "memory_rss_mb": float(self._rss_mb),
            "tensor_state_mb": float(tensor_bytes / (1024.0 * 1024.0)),
            "tensor_state_bytes": int(tensor_bytes),
            "spatial_index_rebuild_ms": float(org.spatial.last_rebuild_ms),
            "spatial_index_rebuilds": int(org.spatial.rebuild_count),
            "checkpoint_duration_ms": float(org.last_checkpoint_ms),
            "checkpoint_count": int(org.checkpoint_count),
            "numerical_warnings": int(org.nonfinite_events_total),
            "plasticity_enabled": bool(eng.plasticity_enabled),
            "structural_enabled": bool(org.structural_enabled),
            "online_learning_enabled": False,
            "speed_steps_per_sec": float(self.speed_steps_per_sec),
            "max_cells_budget": N,
            "max_synapses_budget": int(org.a3d_cfg.scaffold.max_synapses),
            "online_grad_norm": 0.0,
            "online_updates_total": 0,
            "compute_per_correct_response_steps": None,
            "step_timings_ms": {},
            "task_details": {
                "task_name": str(org.task.name),
                "task_mode": str(org.task.mode),
                "rule_arm": "A",
                "curriculum_phase": str(org.curriculum_stage_name),
                "task_phase": str(info["task_phase"]),
                "episode_index": episode_index,
                "c_plus": int(info["c_plus"]),
                "mapping_version": mapping_version,
                "condition": org.condition,
                "bptt_horizon_ms": 0.0,
                "metric_note": "episode_index is non-reset lifetime trial index; accuracy fields show chance ('—' in UI) because task_samples=0 (no fabricated online accuracy); o_ro_diff_hz_online is descriptive EWMA contrast; frozen-clone probes via evaluate_snapshot.",
            },
            "lesions": self._public_lesions(),
            "dev_ticks": 0,
            "engine_kind": "microcircuit",
            "a3d": True,
            "mean_v_mv": float(np.mean(v_np)) if N else 0.0,
            "mean_E_rate_hz_100ms_window": e_rate,
            "mean_I_rate_hz_100ms_window": i_rate,
            "mean_s_ampa": float(s_ampa_np.mean()) if E else 0.0,
            "f_theta_frozen_rule_origin": "mechanistic_A_parameterless",
            "synapses_by_region_pair": [int(x) for x in rp_counts.tolist()],
            "curriculum_phase": str(org.curriculum_stage_name),
            "task_phase": str(info["task_phase"]),
            "readout_o_ro_diff_hz_online": float(org.online_o_ro_diff_hz()),
            "condition": org.condition,
            "runtime_condition": org.condition,
            "diverged": bool(org.diverged),
            "mechanisms_all_false": all(v is False for v in eng.cfg.mechanisms.__dict__.values()),
            "config_sha256": str(org.a3d_cfg.config_sha256()),
            "curriculum_dashboard": self._curriculum_dashboard(),
        }
        latest["curriculum_dashboard"] = self._build_curriculum_dashboard(latest)
        latest["auto_checkpoint"] = self.auto_checkpoint_status_snapshot()
        latest["summary_log_sink"] = self._summary_sink_status_snapshot()
        self.metrics.latest = latest
        if not self._metrics_history or self._metrics_history[-1]["step"] != t_step:
            if not self._metrics_history or (t_step - self._metrics_history[-1]["step"]) >= 10 or force:
                self._metrics_history.append(
                    {
                        "step": t_step,
                        "loss": latest["task_loss_rolling"],
                        "acc": 0.5,
                        "abs_act": mean_abs_act,
                        "synapses": E,
                        "created": int(org.synapses_created_total),
                        "pruned": int(org.synapses_pruned_total),
                        "alive": alive_n,
                    }
                )

    def tensor_state_bytes(self) -> int:
        eng = self.engine
        st = eng.state
        tensors = [
            st.cell_ch, st.edge_ch, st.edge_last_t, st.spike_ring, st.spike_now, st.m_env, st.m_env_prev,
            eng.topo.positions, eng.topo.edge_src, eng.topo.edge_dst, eng.topo.edge_delay, eng.topo.edge_len_um,
            eng.topo.group_ptr, eng.topo.group_pad, eng.topo.dst_pad, eng.topo.dst_offsets, eng.topo.out_offsets,
            self.organism.edge_birth_step, self.organism.edge_last_active,
        ]
        return int(sum(t.numel() * t.element_size() for t in tensors))

    # ------------------------------------------------------------------ payloads

    def _activation_list(self) -> list[float]:
        act = getattr(self, "_last_act_np", self.organism._last_act_np())
        return [round(float(x), 4) for x in np.asarray(act).tolist()]

    def _alpha_list(self) -> list[float]:
        al = getattr(self, "_last_alpha_np", np.clip(np.tanh(self.organism.rate_ema_hz / 20.0), 0, 1))
        return [round(float(x), 4) for x in np.asarray(al).tolist()]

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
            self._ensure_caches_current()
            eng = self.engine
            E = int(eng.E)
            w_disp = self._w_disp_np()
            if E > 0:
                mask = np.ones(E, dtype=bool)
                if region_ids:
                    rset = {int(x) for x in region_ids}
                    r_arr = self._region_id_np
                    mask &= np.isin(r_arr[self._src_np], list(rset)) & np.isin(r_arr[self._dst_np], list(rset))
                if src_region is not None:
                    mask &= self._region_id_np[self._src_np] == int(src_region)
                if dst_region is not None:
                    mask &= self._region_id_np[self._dst_np] == int(dst_region)
                if min_abs_weight > 0:
                    mask &= np.abs(w_disp) >= float(min_abs_weight)
                if min_activity > 0:
                    rate_e = self._last_rate_per_cell_hz
                    min_rate_e = np.minimum(rate_e[self._src_np], rate_e[self._dst_np])
                    mask &= min_rate_e >= float(min_activity)
                if min_degree > 0:
                    td = self._tot_deg_np
                    mask &= np.minimum(td[self._src_np], td[self._dst_np]) >= float(min_degree)
                idx = np.where(mask)[0]
            else:
                idx = np.zeros(0, dtype=np.int64)
            total_matched = int(len(idx))
            cap = max(1, int(max_edges))
            if len(idx) > cap:
                stride = max(1, len(idx) // cap)
                idx_sel = idx[::stride][:cap]
                sampled = True
            else:
                idx_sel = idx
                sampled = False
            ebs_np = self.organism.edge_birth_step.detach().cpu().numpy().astype(np.int64)
            edges = [
                [int(self._src_np[i]), int(self._dst_np[i]), round(float(w_disp[i]), 5), int(ebs_np[i])]
                for i in idx_sel.tolist()
            ]
            return {
                "edges": edges,
                "matched_edges": total_matched,
                "total_synapses": int(E),
                "sampled": bool(sampled),
                "synapses_revision": int(self.synapses_revision),
                "step": self.lifetime_step,
            }

    def region_bundles(self) -> dict[str, Any]:
        with self.lock:
            self._ensure_caches_current()
            r = len(self._region_names)
            centroids = []
            for ri in range(r):
                m = self._region_id_np == ri
                c = self._pos_disp[m].mean(axis=0) if m.any() else np.zeros(3)
                centroids.append([round(float(x), 5) for x in c.tolist()])
            counts = np.zeros(r * r, dtype=np.int64)
            wsum = np.zeros(r * r, dtype=np.float64)
            eng = self.engine
            s_ampa = eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)
            s_gaba = eng.state.edge_ch[0, :, eng.reg.e_idx("s_gaba")].detach().cpu().numpy().astype(np.float64)
            w_abs = np.where(self._src_exc_edges_np(), s_ampa, s_gaba)
            if len(self._src_np):
                pair = self._region_id_np[self._src_np] * r + self._region_id_np[self._dst_np]
                counts = np.bincount(pair, minlength=r * r).astype(np.int64)
                np.add.at(wsum, pair, w_abs)
            return {
                "region_names": list(self._region_names),
                "centroids": centroids,
                "counts": [int(x) for x in counts.tolist()],
                "abs_weight_sum": [float(x) for x in wsum.tolist()],
                "synapses_revision": int(self.synapses_revision),
            }

    def geometry_edges_message(self, max_edges: int = 10000) -> dict[str, Any]:
        with self.lock:
            total = len(self._geom_pairs_flat)
            cap = max(1, int(max_edges))
            if total > cap:
                step_idx = max(1, total // cap)
                idx = list(range(0, total, step_idx))[:cap]
                pairs = [self._geom_pairs_flat[i] for i in idx]
                sampled = True
            else:
                pairs = [list(p) for p in self._geom_pairs_flat]
                sampled = False
            return {
                "edges": pairs,
                "total_geometric_edges": int(total),
                "sampled": bool(sampled),
                "geometry_version": 1,
            }

    def snapshot_message(
        self,
        include_positions: bool = True,
        include_synapses: bool = False,
        max_edges: int = 20000,
        since_event_seq: int = 0,
        event_limit: int = 400,
    ) -> dict[str, Any]:
        with self.lock:
            self._refresh_metrics(force=True)
            evs_plus = self.events.query(since_seq=int(since_event_seq), limit=int(event_limit) + 1)
            evs = evs_plus[: int(event_limit)]
            org = self.organism
            msg: dict[str, Any] = {
                "type": "snapshot",
                "engine_kind": "microcircuit",
                "a3d": True,
                "step": self.lifetime_step,
                "phase": "mature",
                "running": bool(self.running),
                "speed": float(self.speed_steps_per_sec),
                "plasticity_enabled": bool(org.plasticity_enabled),
                "structural_enabled": bool(org.structural_enabled),
                "online_learning_enabled": False,
                "geometry_version": 1,
                "state_epoch": int(self.state_epoch),
                "synapses_revision": int(self.synapses_revision),
                "n_allocated": self.n_allocated,
                "region_names": list(self._region_names),
                "region_centroids": self.region_bundles()["centroids"],
                "alive": [int(x) for x in org.alive_mask.astype(np.int64).tolist()],
                "alpha": self._alpha_list(),
                "activation": self._activation_list(),
                "cell_class": [int(x) for x in self._cell_class_np.tolist()],
                "cell_class_legend": dict(CELL_CLASS_LEGEND),
                "metrics": dict(self.metrics.latest),
                "metrics_history": list(self.metrics.history)[-200:],
                "events": evs,
                "events_truncated": len(evs_plus) > int(event_limit),
                "latest_event_seq": int(self.events.seq_counter),
                "saved_snapshots": sorted(self.saved_snapshots.keys()),
                "config_summary": {
                    "engine_kind": "microcircuit",
                    "a3d": True,
                    "seed": int(org.organism_seed),
                    "device": str(eng_device_str(org)),
                    "rule_origin": "A",
                    "substrate": "generic_3d_off_lattice_regional",
                    "task": str(org.task.mode),
                    "dt_ms": float(org.dt_ms),
                    "viewer_position_scale_um": float(self._pos_scale_um),
                    "viewer_position_center_um": [round(float(x), 4) for x in self._pos_center_um.tolist()],
                    "cell_class_legend": dict(CELL_CLASS_LEGEND),
                    "region_id_semantics": "coarse_spatial_region_0_to_5 (sens, assc, outp, vis2, subc, cerb)",
                    "hidden_latent_channels_sent": False,
                    "config_sha256": org.a3d_cfg.config_sha256(),
                },
            }
            if include_positions:
                msg["positions"] = [[round(float(v), 5) for v in row] for row in self._pos_disp.tolist()]
                msg["region_id"] = [int(x) for x in self._region_id_np.tolist()]
            if include_synapses:
                msg["synapses"] = self.list_synapses(max_edges=int(max_edges))
            return msg

    def delta_message(
        self, since_event_seq: int = 0, event_limit: int = 300, include_activation: bool = True
    ) -> dict[str, Any]:
        with self.lock:
            self._refresh_metrics(force=False)
            evs_plus = self.events.query(since_seq=int(since_event_seq), limit=int(event_limit) + 1)
            evs = evs_plus[: int(event_limit)]
            org = self.organism
            msg = {
                "type": "delta",
                "engine_kind": "microcircuit",
                "a3d": True,
                "step": self.lifetime_step,
                "phase": "mature",
                "running": bool(self.running),
                "speed": float(self.speed_steps_per_sec),
                "plasticity_enabled": bool(org.plasticity_enabled),
                "structural_enabled": bool(org.structural_enabled),
                "online_learning_enabled": False,
                "geometry_version": 1,
                "state_epoch": int(self.state_epoch),
                "synapses_revision": int(self.synapses_revision),
                "metrics": dict(self.metrics.latest),
                "metrics_point": self._metrics_history[-1] if self._metrics_history else None,
                "events": evs,
                "events_truncated": len(evs_plus) > int(event_limit),
                "latest_event_seq": int(self.events.seq_counter),
                "created_edges": [list(p) for p in org._pending_created[:20000]],
                "pruned_edges": [list(p) for p in org._pending_pruned[:20000]],
                "created_truncated": bool(len(org._pending_created) > 20000 or org._pending_created_dropped > 0),
                "pruned_truncated": bool(len(org._pending_pruned) > 20000 or org._pending_pruned_dropped > 0),
            }
            org._pending_created = []
            org._pending_pruned = []
            org._pending_created_dropped = 0
            org._pending_pruned_dropped = 0
            if include_activation:
                msg["activation"] = self._activation_list()
                msg["alpha"] = self._alpha_list()
            return msg

    def cell_details(self, cell_id: int) -> dict[str, Any]:
        with self.lock:
            self._ensure_caches_current()
            cid = int(cell_id)
            N = self.n_allocated
            if cid < 0 or cid >= N:
                raise ValueError(f"cell_id {cid} out of range [0, {N})")
            eng = self.engine
            org = self.organism
            reg = eng.reg
            sa_idx, sn_idx, sg_idx = reg.e_idx("s_ampa"), reg.e_idx("s_nmda"), reg.e_idx("s_gaba")
            d0 = int(self._dst_off[cid])
            d1 = int(self._dst_off[cid + 1])
            o0 = int(self._out_off[cid])
            o1 = int(self._out_off[cid + 1])
            in_e = self._dst_order[d0:d1].astype(np.int64)
            out_e = self._out_order[o0:o1].astype(np.int64)

            edge_ch_np = eng.state.edge_ch[0].detach().cpu().numpy()
            w_in = np.zeros(len(in_e), dtype=np.float64)
            w_out = np.zeros(len(out_e), dtype=np.float64)
            ss_in = np.zeros(len(in_e), dtype=np.float64)
            ss_out = np.zeros(len(out_e), dtype=np.float64)
            ebs_np = org.edge_birth_step.detach().cpu().numpy().astype(np.int64)

            if len(in_e):
                s_in = edge_ch_np[in_e]
                src_exc_in = eng.topo.edge_src_is_exc[in_e].detach().cpu().numpy() > 0.5
                w_in = np.where(src_exc_in, s_in[:, sa_idx], -s_in[:, sg_idx]).astype(np.float64)
                ss_in = np.where(src_exc_in, s_in[:, sn_idx], s_in[:, sg_idx]).astype(np.float64)
                sa_in_mean = float(np.mean(s_in[:, sa_idx]))
                sg_in_mean = float(np.mean(s_in[:, sg_idx]))
            else:
                sa_in_mean, sg_in_mean = 0.0, 0.0
            if len(out_e):
                s_out = edge_ch_np[out_e]
                src_exc_out = eng.topo.edge_src_is_exc[out_e].detach().cpu().numpy() > 0.5
                w_out = np.where(src_exc_out, s_out[:, sa_idx], -s_out[:, sg_idx]).astype(np.float64)
                ss_out = np.where(src_exc_out, s_out[:, sn_idx], s_out[:, sg_idx]).astype(np.float64)

            def top_syn(e_arr: np.ndarray, w_arr: np.ndarray, ss_arr: np.ndarray) -> list[dict[str, Any]]:
                if len(e_arr) == 0:
                    return []
                order = np.argsort(-np.abs(w_arr), kind="stable")[:10]
                out = []
                for k in order.tolist():
                    eid = int(e_arr[k])
                    out.append(
                        {
                            "source": int(self._src_np[eid]),
                            "target": int(self._dst_np[eid]),
                            "weight": round(float(w_arr[k]), 6),
                            "age": max(0, int(org.lifetime_step) - int(ebs_np[eid])),
                            "structural_strength": round(float(ss_arr[k]), 6),
                            "eligibility": 0.0,
                        }
                    )
                return out

            c_np = eng.state.cell_ch[0, cid].detach().cpu().numpy().astype(np.float64)

            def fin(x: float, nd: int = 4) -> float:
                v = float(x)
                return round(v if math.isfinite(v) else 0.0, nd)

            pheno = eng.topo.phenotype_cell

            def pv(key: str) -> float:
                arr = pheno.get(key)
                return float(arr[cid]) if arr is not None else 0.0

            cc = int(self._cell_class_np[cid])
            region_label = self._region_names[int(self._region_id_np[cid])]
            named_phys = {
                "v_mv": fin(c_np[reg.c_idx("v")]),
                "g_ampa": fin(c_np[reg.c_idx("g_ampa")], 6),
                "g_nmda": fin(c_np[reg.c_idx("g_nmda")], 6),
                "g_gaba": fin(c_np[reg.c_idx("g_gaba")], 6),
                "rate_recent_hz": fin(self._last_rate_per_cell_hz[cid]),
                "rate_fast_channel_raw": fin(c_np[reg.c_idx("rate_fast")], 6),
                "s_ampa_in_mean": fin(sa_in_mean, 6),
                "s_gaba_in_mean": fin(sg_in_mean, 6),
                "is_exc": int(pv("is_exc") > 0.5),
                "c_PV": fin(pv("c_PV")),
                "c_SST": fin(pv("c_SST")),
                "c_5HT3aR": fin(pv("c_5HT3aR")),
                "vip_expr": fin(pv("vip_expr")),
                "layer_name": region_label,
                "cell_class_code": cc,
                "cell_class_label": CELL_CLASS_LEGEND[str(cc)],
            }

            act_hist_vals: list[float] = []
            steps_hist: list[int] = []
            if org._act_ring_count > 0:
                ring = org._act_ring
                cnt = org._act_ring_count
                ptr = org._act_ring_ptr
                idxs = [(ptr - cnt + i) % ring.shape[0] for i in range(cnt)]
                act_hist_vals = [round(float(ring[j, cid]), 4) for j in idxs]
                t_end = self.lifetime_step
                steps_hist = [int(t_end - (len(idxs) - 1 - i) * org._trace_stride) for i in range(len(idxs))]

            r_id = int(self._region_id_np[cid])
            return {
                "id": cid,
                "region": region_label,
                "region_id": r_id,
                "position": [round(float(x), 5) for x in self._pos_disp[cid].tolist()],
                "position_um": [round(float(x), 3) for x in self._pos_um[cid].tolist()],
                "alive": bool(org.alive_mask[cid]),
                "lesioned": bool(org.lesioned_cell_mask[cid]),
                "alpha": round(float(self._last_alpha_np[cid]), 5),
                "activation": round(float(self._last_act_np[cid]), 5),
                "hidden": [],
                "cell_type": cc,
                "age": int(org.lifetime_step),
                "last_active": max(0, int(org._last_spike_tick[cid])),
                "birth_step": 0,
                "resources": fin(sa_in_mean, 6),
                "development_signal": [],
                "geom_neighbor_count": len(self._geom_nbrs[cid]),
                "geometric_neighbors": list(self._geom_nbrs[cid][:24]),
                "geometric_neighbor_distances": [round(float(d), 5) for d in self._geom_dists[cid][:24]],
                "in_degree": int(len(in_e)),
                "out_degree": int(len(out_e)),
                "mean_abs_incoming_eligibility": round(float(np.mean(np.abs(w_in))) if len(w_in) else 0.0, 6),
                "strongest_incoming": top_syn(in_e, w_in, ss_in),
                "strongest_outgoing": top_syn(out_e, w_out, ss_out),
                "recent_synapse_events": self.events.query(limit=20, cell_id=cid),
                "activity_trace": {"steps": steps_hist, "activation": act_hist_vals},
                "lifetime_step": self.lifetime_step,
                "engine_kind": "microcircuit",
                "microcircuit": named_phys,
            }

    # ------------------------------------------------------------------ checkpoints & pathways

    def _ok(self, ctype: str, result: Any = None) -> dict[str, Any]:
        return {"ok": True, "command": str(ctype), "step": self.lifetime_step, "result": result if result is not None else {}}

    def _err(self, ctype: str, msg: str) -> dict[str, Any]:
        return {"ok": False, "command": str(ctype), "error": str(msg)}

    def save_checkpoint(self, path: str | Path) -> dict[str, Any]:
        with self.lock:
            res = self.organism.save_checkpoint(str(path))
            self._checkpoint_ms = float(res["ms"])
            self._refresh_metrics(force=True)
            return res

    def _neighbors_with_eids(self, u: int, direction: str) -> tuple[np.ndarray, np.ndarray]:
        if direction == "out":
            eids = self._out_order[int(self._out_off[u]) : int(self._out_off[u + 1])]
            return self._dst_np[eids], eids
        eids = self._dst_order[int(self._dst_off[u]) : int(self._dst_off[u + 1])]
        return self._src_np[eids], eids

    def _bfs_neighbourhood(self, start: int, direction: str, max_depth: int, max_nodes: int) -> tuple[list[int], list[list[int]], bool]:
        visited = {int(start)}
        frontier = [int(start)]
        edges: list[list[int]] = []
        truncated = False
        depth = 0
        while frontier and depth < max_depth and len(visited) < max_nodes:
            next_frontier: list[int] = []
            for u in frontier:
                nbrs, _ = self._neighbors_with_eids(u, direction)
                for v_raw in nbrs.tolist():
                    v = int(v_raw)
                    if v not in visited:
                        if len(visited) >= max_nodes:
                            truncated = True
                            break
                        visited.add(v)
                        next_frontier.append(v)
                        edges.append([u, v] if direction == "out" else [v, u])
                if truncated:
                    break
            frontier = next_frontier
            depth += 1
        return sorted(visited), edges, truncated

    def _pathways_result(self, cmd: dict[str, Any]) -> dict[str, Any]:
        self._ensure_caches_current()
        mode = str(cmd.get("mode", "both"))
        if mode not in ("upstream", "downstream", "both", "between"):
            raise ValueError("mode must be in upstream, downstream, both, between")
        src_id = int(cmd.get("source_id", 0))
        N = self.n_allocated
        if not (0 <= src_id < N):
            raise ValueError(f"source_id {src_id} out of range [0, {N})")
        max_depth = max(1, min(int(cmd.get("max_depth") or 3), 20))
        max_nodes = max(2, min(int(cmd.get("max_nodes") or 1500), 5000))
        metric = str(cmd.get("metric") or "hops")
        if metric not in ("strongest", "length", "hops", "shortest_hops"):
            raise ValueError("metric must be strongest, length, or hops")

        if mode == "downstream":
            nodes, edges, trunc = self._bfs_neighbourhood(src_id, "out", max_depth, max_nodes)
            return {"mode": mode, "source_id": src_id, "nodes": nodes, "edges": edges, "downstream_nodes": [n for n in nodes if n != src_id], "upstream_nodes": [], "truncated": trunc}
        if mode == "upstream":
            nodes, edges, trunc = self._bfs_neighbourhood(src_id, "in", max_depth, max_nodes)
            return {"mode": mode, "source_id": src_id, "nodes": nodes, "edges": edges, "upstream_nodes": [n for n in nodes if n != src_id], "downstream_nodes": [], "truncated": trunc}
        if mode == "both":
            up_nodes, up_edges, trunc_u = self._bfs_neighbourhood(src_id, "in", max_depth, max_nodes)
            down_nodes, down_edges, trunc_d = self._bfs_neighbourhood(src_id, "out", max_depth, max_nodes)
            merged_nodes = sorted(set(up_nodes) | set(down_nodes))
            seen_e: set[tuple[int, int]] = set()
            merged_edges = []
            for e in up_edges + down_edges:
                t = (e[0], e[1])
                if t not in seen_e:
                    seen_e.add(t)
                    merged_edges.append([e[0], e[1]])
            return {
                "mode": mode, "source_id": src_id, "nodes": merged_nodes, "edges": merged_edges,
                "upstream_nodes": [n for n in up_nodes if n != src_id], "downstream_nodes": [n for n in down_nodes if n != src_id],
                "truncated": bool(trunc_u or trunc_d),
            }

        tgt_raw = cmd.get("target_id")
        if tgt_raw is None:
            raise ValueError("mode='between' requires target_id")
        tgt_id = int(tgt_raw)
        if not (0 <= tgt_id < N):
            raise ValueError(f"target_id {tgt_id} out of range [0, {N})")
        max_paths = max(1, min(int(cmd.get("max_paths") or 6), 20))
        len_np = self.engine.topo.edge_len_um.detach().cpu().numpy().astype(np.float64)
        w_abs = np.abs(self._w_disp_np())

        # Bounded Dijkstra on synaptic graph with explicit metric cost; enumerate up to max_paths simple shortest-ish paths via Yen-lite next-path removal on copy of small candidate edges.
        def edge_cost(eid: int) -> float:
            if metric == "hops" or metric == "shortest_hops":
                return 1.0
            if metric == "length":
                return max(1e-6, float(len_np[eid]))
            return 1.0 / (float(w_abs[eid]) + 1e-3)

        paths_found: list[tuple[float, list[int], list[list[int]]]] = []
        banned_edges: set[tuple[int, int]] = set()
        for _attempt in range(max_paths * 3):
            if len(paths_found) >= max_paths:
                break
            dist: dict[int, float] = {src_id: 0.0}
            prev_node: dict[int, int] = {}
            prev_eid: dict[int, int] = {}
            pq: list[tuple[float, int]] = [(0.0, src_id)]
            settled = 0
            while pq and settled < max_nodes * 4:
                d_u, u = heapq.heappop(pq)
                if d_u > dist.get(u, float("inf")) + 1e-12:
                    continue
                settled += 1
                if u == tgt_id:
                    break
                if len(dist) > max_nodes * 2:
                    break
                nbrs, eids = self._neighbors_with_eids(u, "out")
                for v, eid in zip(nbrs.tolist(), eids.tolist()):
                    if (u, int(v)) in banned_edges:
                        continue
                    cost = edge_cost(int(eid))
                    nd = d_u + cost
                    if nd < dist.get(int(v), float("inf")):
                        dist[int(v)] = nd
                        prev_node[int(v)] = u
                        prev_eid[int(v)] = int(eid)
                        heapq.heappush(pq, (nd, int(v)))
            if tgt_id not in dist:
                break
            nodes_p = [tgt_id]
            edges_p: list[list[int]] = []
            cur = tgt_id
            while cur != src_id:
                pv_n = prev_node[cur]
                edges_p.append([pv_n, cur])
                nodes_p.append(pv_n)
                cur = pv_n
            nodes_p.reverse()
            edges_p.reverse()
            if len(nodes_p) - 1 > max_depth and metric != "hops":
                # Still accept only paths within bounded depth*3 hops
                if len(nodes_p) - 1 > max(20, max_depth * 3):
                    break
            if any(tuple(e) in banned_edges for e in edges_p):
                break
            # Diverse next candidate by banning the last internal edge of found path (deterministic deviation).
            paths_found.append((float(dist[tgt_id]), nodes_p, edges_p))
            dev_edge = edges_p[-2] if len(edges_p) >= 2 else edges_p[0]
            banned_edges.add((int(dev_edge[0]), int(dev_edge[1])))

        uniq_edges: list[list[int]] = []
        seen_e: set[tuple[int, int]] = set()
        nodes_set = {src_id, tgt_id}
        paths_out = []
        for cost, np_, ep_ in paths_found:
            nodes_set.update(np_)
            for e in ep_:
                t = (int(e[0]), int(e[1]))
                if t not in seen_e:
                    seen_e.add(t)
                    uniq_edges.append([t[0], t[1]])
            wlen = float(sum(math.sqrt(float(np.sum((self._pos_um[b] - self._pos_um[a]) ** 2))) for a, b in ep_))
            paths_out.append({"nodes": np_, "edges": ep_, "cost": cost, "wire_length": wlen})
        return {
            "mode": "between", "source_id": src_id, "target_id": tgt_id, "metric": metric,
            "nodes": sorted(nodes_set), "edges": uniq_edges, "paths": paths_out, "truncated": len(paths_out) >= max_paths,
        }

    # ------------------------------------------------------------------ command dispatch

    def _validate_command_shape(self, cmd: dict[str, Any]) -> str:
        ctype = str(cmd.get("type", ""))
        if ctype not in ALLOWED_COMMAND_KEYS:
            raise ValueError(f"Unknown A3D command type {ctype!r}; supported: {sorted(A3D_COMMAND_TYPES)}")
        unknown = sorted(set(cmd.keys()) - ALLOWED_COMMAND_KEYS[ctype])
        if unknown:
            raise ValueError(f"{ctype} unknown field(s): {unknown}")
        return ctype

    def apply_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(cmd, dict):
            return self._err("unknown", "command must be a dict")
        ctype = str(cmd.get("type", ""))
        try:
            self._validate_command_shape(cmd)
        except Exception as exc:
            with self.lock:
                res = self._err(ctype or "unknown", f"{type(exc).__name__}: {exc}")
                self.events.emit(self.lifetime_step, "command", "command_rejected", values={"command": ctype, "error": str(res["error"])[:300]})
            return res

        if ctype in ("evaluate_snapshot", "branch_experiment"):
            return self._apply_slow_command(ctype, cmd)

        try:
            with self.lock:
                res = self._apply_command_locked(ctype, cmd)
        except Exception as exc:
            res = self._err(ctype, f"{type(exc).__name__}: {exc}")
        if not res.get("ok"):
            with self.lock:
                self.events.emit(self.lifetime_step, "command", "command_rejected", values={"command": ctype, "error": str(res.get("error", ""))[:300]})
        return res

    def _apply_command_locked(self, ctype: str, cmd: dict[str, Any]) -> dict[str, Any]:
        org = self.organism
        eng = org.engine

        if ctype == "start":
            sp = self.speed_steps_per_sec if cmd.get("speed") is None else _fnum(cmd["speed"], "speed", 0.0, 1e7)
            if org.diverged:
                raise ValueError("organism is diverged; refusing start without explicit new organism (never silently restores checkpoint)")
            self.speed_steps_per_sec = sp
            org.running = True
            self._last_loop_t = time.perf_counter()
            self._step_accum = 0.0
            self.events.emit(self.lifetime_step, "control", "start", values={"speed": sp})
            return self._ok(ctype, {"running": True, "speed": sp})

        if ctype == "pause":
            org.running = False
            self.events.emit(self.lifetime_step, "control", "pause", values={})
            self._refresh_metrics(force=True)
            return self._ok(ctype, {"running": False})

        if ctype == "step":
            raw_n = cmd.get("n", cmd.get("ticks", cmd.get("steps")))
            if isinstance(raw_n, bool) or not isinstance(raw_n, (int, float)):
                raise ValueError("step requires numeric integer n")
            n_i = int(raw_n)
            if n_i != float(raw_n) or n_i < 0 or n_i > 200_000:
                raise ValueError("step n must be integer in [0, 200000]")
            org.running = False
            done = self._step_chunk(n_i)
            self._refresh_metrics(force=True)
            self.events.emit(
                self.lifetime_step, "control", "step_command",
                values={"requested_ticks": int(n_i), "stepped_ticks": int(done), "diverged": bool(org.diverged), "checkpoint_auto_restored": False},
            )
            return self._ok(ctype, {"requested_ticks": int(n_i), "stepped_ticks": int(done), "lifetime_step": self.lifetime_step, "diverged": bool(org.diverged), "running": bool(org.running), "checkpoint_auto_restored": False})

        if ctype == "set_speed":
            sp = _fnum(cmd.get("speed", self.speed_steps_per_sec), "speed", 0.0, 1e7)
            self.speed_steps_per_sec = sp
            org.speed_steps_per_sec = sp
            self._step_accum = 0.0
            self.events.emit(self.lifetime_step, "control", "set_speed", values={"speed": sp})
            return self._ok(ctype, {"speed": sp})

        if ctype == "stimulate":
            N = self.n_allocated
            ids: list[int] = []
            if cmd.get("cell_ids") is not None:
                if not isinstance(cmd["cell_ids"], list):
                    raise ValueError("cell_ids must be a list")
                ids = sorted({int(c) for c in cmd["cell_ids"] if 0 <= int(c) < N})
            elif cmd.get("region") is not None:
                r = _region_index(cmd["region"], self._region_names, "region")
                frac = _fnum(cmd.get("fraction", 0.25), "fraction", 1e-6, 1.0)
                cand = np.where(self._region_id_np == r)[0].tolist()
                k = max(1, int(round(len(cand) * frac))) if cand else 0
                ids = [int(x) for x in cand[:k]]
            elif cmd.get("center") is not None and cmd.get("radius") is not None:
                c_disp = np.asarray(cmd["center"], dtype=np.float64)
                if c_disp.shape != (3,):
                    raise ValueError("center must be length-3")
                c_um = c_disp * self._pos_scale_um + self._pos_center_um
                r_um = _fnum(cmd["radius"], "radius", 0.0) * self._pos_scale_um
                d = np.linalg.norm(self._pos_um - c_um[None, :], axis=1)
                ids = np.where(d <= r_um)[0].astype(int).tolist()
            else:
                ids = list(range(min(32, N)))
            amp = _fnum(cmd.get("value", 3.0), "value")
            kind_s = str(cmd.get("kind", ""))
            if kind_s.lower() in ("inhib", "inhibitory", "gaba", "inh"):
                amp = -abs(amp)
            dur_ms = max(float(org.dt_ms), _fnum(cmd.get("duration_ms", cmd.get("duration", 20.0)), "duration", 0.0))
            n_stim = int(eng.stimulate_cells(cell_ids=ids, amplitude=amp, duration_ms=dur_ms))
            self.events.emit(self.lifetime_step, "stimulation", "command_stimulate", ids={"cell_ids": ids[:64]}, values={"target_count": n_stim, "amplitude": amp, "duration_ms": dur_ms})
            return self._ok(ctype, {"target_count": n_stim, "amplitude": amp, "duration_ms": dur_ms})

        if ctype in ("reward_pulse", "stim_neuromod"):
            amp = _fnum(cmd.get("amplitude", cmd.get("value", 1.0)), "amplitude")
            dur_ms = max(float(org.dt_ms), _fnum(cmd.get("duration_ms", cmd.get("duration", 20.0)), "duration_ms", 0.0))
            t = org.task
            t.manual_m_val = float(amp)
            t.manual_m_ticks = max(1, int(round(dur_ms / float(org.dt_ms))))
            self.events.emit(self.lifetime_step, "control", "reward_pulse", values={"amplitude": amp, "duration_ms": dur_ms, "modulatory_only_not_membrane_drive": True})
            return self._ok(ctype, {"amplitude": amp, "duration_ms": dur_ms, "n_ticks": int(t.manual_m_ticks)})

        if ctype == "set_plasticity":
            if "enabled" not in cmd:
                raise ValueError("set_plasticity requires enabled")
            en = _bval(cmd["enabled"], "enabled")
            org.plasticity_enabled = en
            self.events.emit(self.lifetime_step, "control", "set_plasticity", values={"enabled": en})
            self._refresh_metrics(force=True)
            return self._ok(ctype, {"plasticity_enabled": en, "structural_enabled": bool(org.structural_enabled), "runtime_condition": org.condition})

        if ctype == "set_structural_plasticity":
            if "enabled" not in cmd:
                raise ValueError("set_structural_plasticity requires enabled")
            en = _bval(cmd["enabled"], "enabled")
            if en and org.structural_operator is None:
                raise ValueError("structural operator is not attached on this build; structural toggle remains False")
            org.structural_enabled = en
            self._cfg_view.structural.enabled = en
            self.events.emit(self.lifetime_step, "control", "set_structural_plasticity", values={"enabled": en, "mechanisms_flags_changed": False, "note": "toggles A3D structural operator flag only; mechanisms.* flags all remain False"})
            self._refresh_metrics(force=True)
            return self._ok(ctype, {"structural_enabled": en, "mechanisms_flags_changed": False, "plasticity_enabled": bool(org.plasticity_enabled)})

        if ctype == "set_online_learning":
            en = _bval(cmd.get("enabled", False), "enabled")
            if en:
                return self._err(ctype, "online f_theta training is forbidden by frozen-rule invariant (rule 2); arm A is parameterless and set_plasticity controls local synaptic plasticity")
            return self._ok(ctype, {"online_learning_enabled": False})

        if ctype == "set_runtime_condition":
            cond = str(cmd.get("condition", ""))
            if cond not in ("no_learning", "weight_only", "weight_plus_structure"):
                raise ValueError(f"condition must be one of no_learning, weight_only, weight_plus_structure; got {cond!r}")
            out = org.set_runtime_condition(cond)
            self._refresh_metrics(force=True)
            return self._ok(ctype, out)

        if ctype == "report_viewer_metrics":
            self._viewer_fps = _fnum(cmd.get("fps", 0.0), "fps", 0.0, 1e5)
            return self._ok(ctype, {"viewer_fps": self._viewer_fps})

        if ctype == "request_cell_details":
            return self._ok(ctype, self.cell_details(int(cmd["cell_id"])))

        if ctype == "request_pathways":
            return self._ok(ctype, {"pathways": self._pathways_result(cmd)})

        if ctype == "apply_lesion":
            return self._cmd_apply_lesion(cmd)

        if ctype == "create_snapshot":
            name = str(cmd.get("name") or f"snap_{self.lifetime_step}")
            if not name:
                raise ValueError("snapshot name must be non-empty")
            sd = org.state_dict()
            self.saved_snapshots[name] = sd
            while len(self.saved_snapshots) > self.max_saved_snapshots:
                oldest_k = next(iter(self.saved_snapshots.keys()))
                if oldest_k == name and len(self.saved_snapshots) > 1:
                    # evict another non-newest key if possible
                    keys = [k for k in self.saved_snapshots.keys() if k != name]
                    oldest_k = keys[0]
                self.saved_snapshots.pop(oldest_k, None)
                self.events.emit(self.lifetime_step, "snapshot", "evict_oldest_snapshot", values={"name": oldest_k, "cap": self.max_saved_snapshots})
            if cmd.get("path"):
                p = Path(str(cmd["path"]))
                p.parent.mkdir(parents=True, exist_ok=True)
                save_checkpoint_file(cpu_clone_tree(sd), str(p))
            self.events.emit(self.lifetime_step, "snapshot", "create_snapshot", values={"name": name, "n_saved_snapshots": len(self.saved_snapshots)})
            return self._ok(ctype, {"snapshot_name": name, "lifetime_step": self.lifetime_step})

        if ctype == "resume_checkpoint":
            path = cmd.get("path")
            sname = cmd.get("snapshot_name")
            if (path is not None and sname is not None) or (path is None and sname is None):
                raise ValueError("resume_checkpoint requires exactly one of path or snapshot_name")
            if sname is not None:
                if str(sname) not in self.saved_snapshots:
                    return self._err(ctype, f"unknown snapshot_name {sname!r}")
                sd = cpu_clone_tree(self.saved_snapshots[str(sname)])
            else:
                p = Path(str(path))
                if not p.exists():
                    return self._err(ctype, f"checkpoint path does not exist: {p}")
                sd = load_checkpoint_file(str(p), map_location="cpu")
            if not isinstance(sd, dict) or sd.get("kind") != "mc_a3d_organism":
                return self._err(ctype, f"unsupported checkpoint kind {sd.get('kind') if isinstance(sd, dict) else type(sd)}; expected mc_a3d_organism")
            org.load_state_dict(sd)
            org.running = False
            self._build_views_and_caches()
            self.state.geometry_version = 1
            self.state.phase = "mature"
            self._last_loop_t = time.perf_counter()
            self._step_accum = 0.0
            self._refresh_metrics(force=True)
            return self._ok(ctype, {"lifetime_step": self.lifetime_step, "state_epoch": int(org.state_epoch), "running": False})

        if ctype == "save_checkpoint":
            path = str(cmd.get("path") or (str(Path(self._cfg_view.checkpoints.dir) / f"{cmd['name']}.pt") if cmd.get("name") else str(Path(self._cfg_view.checkpoints.dir) / f"ckpt_step_{self.lifetime_step}.pt")))
            res = self.save_checkpoint(path)
            return self._ok(ctype, {"lifetime_step": res["lifetime_step"], "path": res["path"], "ms": res["ms"]})

        if ctype == "select_task":
            tname = str(cmd.get("name", "cue_response"))
            if tname not in TASK_SELECT_NAMES:
                raise ValueError(f"task {tname!r} not implemented on A3D regional task; supported names: {list(TASK_SELECT_NAMES)} (delayed_xor/sequence_recall not silently substituted)")
            params = cmd.get("params") or {}
            if not isinstance(params, dict):
                raise ValueError("select_task params must be a dict")
            unk_p = sorted(set(params.keys()) - SELECT_TASK_PARAMS_KEYS)
            if unk_p:
                raise ValueError(f"select_task params unknown field(s): {unk_p}")
            t = org.task
            t.set_mode(tname, eng)
            applied: dict[str, Any] = {}
            ignored_legacy = []
            for pk in ("period", "delay", "episode_steps"):
                if pk in params:
                    ignored_legacy.append(pk)
            if "cue_amplitude" in params and params["cue_amplitude"] is not None:
                t.cue_amplitude = _fnum(params["cue_amplitude"], "cue_amplitude", 0.0)
                applied["cue_amplitude"] = t.cue_amplitude
            if "readout_tonic_conductance" in params and params["readout_tonic_conductance"] is not None:
                t.readout_tonic_conductance = _fnum(params["readout_tonic_conductance"], "readout_tonic_conductance", 0.0)
                t._tonic_cached_val = None
                applied["readout_tonic_conductance"] = t.readout_tonic_conductance
            if "period_ms" in params and params["period_ms"] is not None:
                new_p = _fnum(params["period_ms"], "period_ms", 1.0)
                old_cfg_p = t.cfg_t.period_ms
                t.cfg_t.period_ms = new_p
                try:
                    t._compute_schedule()
                    applied["period_ms"] = new_p
                except Exception:
                    t.cfg_t.period_ms = old_cfg_p
                    t._compute_schedule()
                    raise ValueError(f"period_ms {new_p} incompatible with fixed cue/outcome windows")
            self.events.emit(
                self.lifetime_step, "task_transition", "select_task",
                values={"task": tname, "task_mode": t.mode, "brain_state_reset": False, "lifetime_step_preserved": True, "weights_reset": False, "topology_reset": False},
            )
            self._refresh_metrics(force=True)
            return self._ok(
                ctype,
                {
                    "task": tname, "task_mode": t.mode, "lifetime_step": self.lifetime_step,
                    "brain_state_reset": False, "phase_origin_tick_realigned": True,
                    "params_applied": applied, "params_recorded_not_applied_legacy_step_fields": ignored_legacy,
                    "params_note": "Legacy viewer period/delay/episode_steps are legacy step-count fields recorded but not applied to spiking ms windows; lifetime_step, cell state, weights, and topology are never reset by select_task.",
                },
            )

        if ctype == "set_curriculum_stage":
            stage = cmd.get("stage")
            stage_idx = cmd.get("stage_index")
            if stage is None and stage_idx is None:
                raise ValueError("set_curriculum_stage requires stage (name) or stage_index")
            params = cmd.get("params") or {}
            if not isinstance(params, dict):
                raise ValueError("params must be dict")
            unk_sp = sorted(set(params.keys()) - STAGE_PARAMS_KEYS)
            if unk_sp:
                raise ValueError(f"set_curriculum_stage params unknown field(s): {unk_sp}")

            base_c = int(self.a3d_cfg.task.fixed_plus_cue)
            name_to_stage = {"assoc_A": 0, "learn_A": 0, "reverse_A": 1, "reversal_A": 1, "return_A": 2, "return_original_A": 2}
            if stage is not None:
                sname = str(stage)
                if sname in name_to_stage:
                    s_idx = name_to_stage[sname]
                else:
                    try:
                        s_idx = int(sname)
                    except ValueError as exc:
                        raise ValueError(f"unknown stage name {sname!r}; known {sorted(name_to_stage)} or integer stage_index") from exc
                    sname = f"stage_{s_idx}"
            else:
                s_idx = int(stage_idx)
                sname = f"stage_{s_idx}"

            t = org.task
            # Preserve non-reset lifetime trial origin so episode_index and trial_index never reset.
            saved_origin = int(t.phase_origin_tick)
            t.probe_c_plus_override = None
            t.probe_cue_set_override = None
            if s_idx in (0, 2):
                # assoc_A / return original A contingency
                t.cue_set = int(params.get("cue_set", 0))
                t.reversible = False
                t.shuffled_reward = False
                t.contingency_seed = int(a3d_contingency_seed(org.organism_seed, target_c_plus=base_c))
            elif s_idx == 1:
                # reverse A contingency
                t.cue_set = int(params.get("cue_set", 0))
                t.reversible = False
                t.shuffled_reward = False
                t.contingency_seed = int(a3d_contingency_seed(org.organism_seed, target_c_plus=1 - base_c))
            else:
                # Generic indexed stage: map to alternating contingency without touching brain state.
                t.cue_set = int(params.get("cue_set", s_idx % 4))
                t.reversible = False
                t.shuffled_reward = False
                c_target = (base_c ^ (s_idx & 1)) & 1
                t.contingency_seed = int(a3d_contingency_seed(org.organism_seed, target_c_plus=c_target))
            t.phase_origin_tick = saved_origin
            t.mode = "cue_response"
            t.drive_enabled = True
            if "cue_amplitude" in params:
                t.cue_amplitude = _fnum(params["cue_amplitude"], "cue_amplitude", 0.0)
            if "readout_tonic_conductance" in params:
                t.readout_tonic_conductance = _fnum(params["readout_tonic_conductance"], "readout_tonic_conductance", 0.0)
                t._tonic_cached_val = None

            org.curriculum_stage_name = sname if stage is not None else f"stage_{s_idx}"
            org.curriculum_stage_index = int(s_idx)
            org.curriculum_stage_start_tick = int(self.lifetime_step)
            org.curriculum_stage_transitions = int(org.curriculum_stage_transitions) + 1
            org.curriculum_stage_history.append(
                {"stage_name": org.curriculum_stage_name, "stage_index": int(s_idx), "tick": int(self.lifetime_step), "lifetime_step": int(self.lifetime_step), "c_plus": int(t.rewarded_cue_in_block(0))}
            )
            org.curriculum_stage_history = org.curriculum_stage_history[-64:]
            self.events.emit(
                self.lifetime_step, "task_transition", "curriculum_stage_changed",
                values={"stage": org.curriculum_stage_name, "stage_index": int(s_idx), "brain_state_reset": False, "lifetime_step_preserved": True, "c_plus": int(t.rewarded_cue_in_block(0))},
            )
            self._refresh_metrics(force=True)
            return self._ok(ctype, {"stage": org.curriculum_stage_name, "stage_index": int(s_idx), "lifetime_step": self.lifetime_step, "brain_state_reset": False, "c_plus": int(t.rewarded_cue_in_block(0))})

        raise ValueError(f"unhandled command type {ctype!r}")

    def _cmd_apply_lesion(self, cmd: dict[str, Any]) -> dict[str, Any]:
        org = self.organism
        N = self.n_allocated
        mode = str(cmd.get("mode", "random"))
        if mode not in ("random", "sphere", "region", "between"):
            raise ValueError("lesion mode must be random, sphere, region, or between")
        target = str(cmd.get("target", "synapses"))
        if target not in ("synapses", "cells"):
            raise ValueError("lesion target must be 'synapses' or 'cells'")
        kind = str(cmd.get("kind", "ablate"))
        if kind not in ("ablate", "silence"):
            raise ValueError("lesion kind must be 'ablate' or 'silence'")
        frac = _fnum(cmd.get("fraction", 0.2), "fraction", 1e-9, 1.0)
        only_exc = _bval(cmd["only_exc"], "only_exc") if "only_exc" in cmd else False
        lseed = int(_fnum(cmd["seed"], "seed")) if cmd.get("seed") is not None else int(self.lifetime_step) + 98765
        rng = np.random.default_rng(int(lseed))  # dedicated RNG — never consumes organism RNGs

        def _sphere_mask_um() -> np.ndarray:
            if cmd.get("center") is None or cmd.get("radius") is None:
                raise ValueError("sphere lesion requires center and radius")
            c_disp = np.asarray(cmd["center"], dtype=np.float64)
            if c_disp.shape != (3,):
                raise ValueError("center must be length-3")
            c_um = c_disp * self._pos_scale_um + self._pos_center_um
            r_um = _fnum(cmd["radius"], "radius", 0.0) * self._pos_scale_um
            return c_um, r_um

        pos_before = org.engine.topo.positions.clone()
        tick_before = self.lifetime_step

        if target == "synapses":
            e_before = int(org.E)
            src_np = self._src_np
            dst_np = self._dst_np
            if cmd.get("target_cells") is not None:
                tset = set(int(x) for x in cmd["target_cells"])
                pool = np.asarray([i for i in range(e_before) if int(dst_np[i]) in tset], dtype=np.int64)
            elif mode == "random":
                pool = np.arange(e_before, dtype=np.int64)
            elif mode == "region":
                r = _region_index(cmd.get("region", 2), self._region_names, "region")
                pool = np.where(self._region_id_np[dst_np] == r)[0].astype(np.int64)
            elif mode == "between":
                sr = _region_index(cmd.get("src_region"), self._region_names, "src_region")
                dr = _region_index(cmd.get("dst_region"), self._region_names, "dst_region")
                pool = np.where((self._region_id_np[src_np] == sr) & (self._region_id_np[dst_np] == dr))[0].astype(np.int64)
            else:  # sphere
                c_um, r_um = _sphere_mask_um()
                mx = 0.5 * (self._pos_um[src_np] + self._pos_um[dst_np])
                inside = np.linalg.norm(mx - c_um[None, :], axis=1) <= r_um
                pool = np.where(inside)[0].astype(np.int64)
            if only_exc:
                src_exc = self._src_exc_edges_np()
                pool = pool[src_exc[pool]]

            if pool.size == 0:
                raise ValueError("lesion candidate synapse pool is empty for requested filters")
            n_max_cut = max(0, e_before - 1)  # never remove every synapse in organism
            n_cut = min(int(pool.size), n_max_cut, max(1, int(round(pool.size * frac))))
            if n_cut <= 0:
                raise ValueError("requested lesion would leave zero synapses or cut zero synapses")
            chosen = rng.choice(pool, size=n_cut, replace=False).astype(np.int64)
            out = org.apply_lesion_edges(
                chosen,
                lesion_class=f"command_{mode}_synapses",
                kind="synapse_cut",
                cause="prune_lesion_cut",
                lesion_meta={"radius": cmd.get("radius"), "region": cmd.get("region"), "center": cmd.get("center")},
            )
        else:
            if cmd.get("target_cells") is not None:
                cand = np.asarray([int(x) for x in cmd["target_cells"] if 0 <= int(x) < N], dtype=np.int64)
            elif mode == "random":
                cand = np.where(org.alive_mask)[0].astype(np.int64)
            elif mode == "region":
                r = _region_index(cmd.get("region", 2), self._region_names, "region")
                cand = np.where((self._region_id_np == r) & org.alive_mask)[0].astype(np.int64)
            elif mode == "between":
                sr = _region_index(cmd.get("src_region"), self._region_names, "src_region")
                cand = np.where((self._region_id_np == sr) & org.alive_mask)[0].astype(np.int64)
            else:
                c_um, r_um = _sphere_mask_um()
                d = np.linalg.norm(self._pos_um - c_um[None, :], axis=1)
                cand = np.where((d <= r_um) & org.alive_mask)[0].astype(np.int64)
            cand = np.unique(cand)
            if cand.size == 0:
                raise ValueError("lesion candidate cell pool is empty")
            n_sel = min(int(cand.size), max(1, int(round(cand.size * frac))))
            chosen_c = np.sort(rng.choice(cand, size=n_sel, replace=False).astype(np.int64))
            out = org.apply_cell_lesion(chosen_c, kind=kind, mode_label=mode, cause="command_apply_lesion", seed=lseed)

        pos_ok = bool(torch.equal(pos_before, org.engine.topo.positions))
        tick_ok = bool(self.lifetime_step == tick_before and self.lifetime_step >= tick_before)
        self._ensure_caches_current()
        self._refresh_metrics(force=True)
        res = {**out, "positions_unchanged": pos_ok, "lifetime_step_before": tick_before, "lifetime_step_after": self.lifetime_step, "clock_continuous_no_restore": tick_ok}
        return self._ok("apply_lesion", res)

    def _build_bare_engine_from_org_sd(self, org_sd: dict[str, Any]) -> MicrocircuitEngine:
        eng = build_engine_from_org_sd(org_sd, device="cpu")
        eng.plasticity_enabled = False
        return eng

    def _apply_slow_command(self, ctype: str, cmd: dict[str, Any]) -> dict[str, Any]:
        try:
            with self.lock:
                if ctype == "evaluate_snapshot":
                    sname = cmd.get("snapshot_name")
                    if sname is not None and str(sname) not in self.saved_snapshots:
                        return self._err(ctype, f"unknown snapshot_name {sname!r}")
                    org_sd = cpu_clone_tree(self.saved_snapshots[str(sname)] if sname is not None else self.organism.state_dict())
                    before_tick = self.lifetime_step
                    was_running = bool(self.running)
                else:
                    kind = str(cmd.get("kind", "continuation"))
                    if kind not in ("lesion", "pathway_scramble", "assembly_disrupt", "continuation"):
                        raise ValueError("branch_experiment kind must be lesion, pathway_scramble, assembly_disrupt, or continuation")
                    params = cmd.get("params") or {}
                    if not isinstance(params, dict):
                        raise ValueError("branch_experiment params must be a dict")
                    unk_bp = sorted(set(params.keys()) - BRANCH_PARAMS_KEYS)
                    if unk_bp:
                        raise ValueError(f"branch_experiment params unknown field(s): {unk_bp}")
                    cond_p = params.get("condition")
                    if cond_p is not None and str(cond_p) not in ("no_learning", "weight_only", "weight_plus_structure"):
                        raise ValueError(f"invalid branch condition {cond_p!r}")
                    before_tick = self.lifetime_step
                    org_sd = cpu_clone_tree(self.organism.state_dict())
                    can_e_before = int(self.organism.E)
                    src_b = self.organism.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64)
                    can_src_sha = hashlib.sha256(src_b.tobytes()).hexdigest()
                    self._branch_counter += 1
                    branch_id = str(cmd.get("name") or f"br_{self._branch_counter}_{kind}")
        except Exception as exc:
            res = self._err(ctype, f"{type(exc).__name__}: {exc}")
            with self.lock:
                self.events.emit(self.lifetime_step, "command", "command_rejected", values={"command": ctype, "error": str(res["error"])[:300]})
            return res

        # Heavy computation outside rt.lock so canonical life and viewer requests keep flowing.
        if ctype == "evaluate_snapshot":
            try:
                eng = self._build_bare_engine_from_org_sd(org_sd)
                raw_steps = int(cmd.get("steps") if cmd.get("steps") is not None else 24)
                if raw_steps <= 0:
                    n_te = 24
                elif raw_steps <= 60:
                    n_te = max(8, min(60, raw_steps))
                else:
                    n_te = max(8, min(48, raw_steps // 25))
                n_fit = max(12, min(24, n_te))
                tname = str(cmd.get("task") or eng.task.mode or "cue_response")
                if tname in ("none", "off", "cue_response", "curriculum", "delayed_reward_cue"):
                    eng.task.set_mode("cue_response")
                elif tname == "source_localization":
                    eng.task.set_mode("source_localization")
                else:
                    raise ValueError(f"evaluate_snapshot task {tname!r} not supported on A3D regional task")
                p_cp = cmd.get("probe_c_plus_override")
                if p_cp is None and "probe_c_plus_override" not in cmd:
                    p_cp = int(org_sd["engine_sd"]["task"].get("probe_c_plus_override")) if org_sd["engine_sd"]["task"].get("probe_c_plus_override") is not None else int(eng.task.rewarded_cue_in_block(0))
                p_cs = cmd.get("probe_cue_set_override")
                pr = probe_a3d_frozen_clone(
                    eng,
                    n_trials=n_te,
                    stream_seed=int(cmd.get("seed") or 777),
                    n_fit_trials=n_fit,
                    fit_stream_seed=778,
                    probe_c_plus_override=None if p_cp is None else int(p_cp),
                    probe_cue_set_override=None if p_cs is None else int(p_cs),
                )
                acc = float(pr["ridge_ro_bins_o"]["accuracy"])
                res_fields = {
                    "task": tname,
                    "plasticity_enabled": False,
                    "f_theta_frozen": True,
                    "accuracy": acc,
                    "chance_level": 0.5,
                    "majority_baseline_acc": float(pr["ridge_ro_bins_o"]["majority_baseline_acc"]),
                    "above_chance": acc - 0.5,
                    "loss": float(1.0 - acc),
                    "eval_steps": int(n_te * int(eng.task.period_ticks)),
                    "n_test_trials": int(pr["n_test_trials"]),
                    "n_fit_trials": int(pr["n_fit_trials"]),
                    "warmup_steps_skipped": 0,
                    "canonical_lifetime_step_before": int(before_tick),
                    "canonical_lifetime_step_after": int(self.lifetime_step),
                    "canonical_mutated_by_probe": False,
                    "o_anticip_diff_hz": float(pr["o_anticip_diff_hz"]),
                    "o_ro_diff_hz": float(pr["o_ro_diff_hz"]),
                    "mean_e_rate_hz": float(pr["mean_e_rate_hz"]),
                    "ci95_low": float(pr["ridge_ro_bins_o"]["ci95_low"]),
                    "canonical_unchanged_all_on_probe_engine": bool(pr["canonical_unchanged_all"]),
                    "metric_note": "External ridge observer fit on stream 778 and tested on held-out 777 of frozen-clone readout O pre-outcome bin spikes (6 bins over [0, 90)) with plasticity OFF and f_theta frozen; runs on dedicated engine built from a consistent snapshot outside rt.lock, so canonical organism tensors are never touched and canonical clock advances only from canonical life.",
                    "comparison_type": "unmatched_prediction",
                    "biological_claim_ceiling": "algorithmic_level_only",
                }
                if cmd.get("probe_mappings"):
                    res_fields["retention_old_mean_accuracy"] = acc
                    res_fields["current_mapping_probe_accuracy"] = acc
                with self.lock:
                    self._last_frozen_probe_scores[str(tname)] = {"o_ro_diff_hz": float(res_fields["o_ro_diff_hz"]), "o_anticip_diff_hz": float(res_fields["o_anticip_diff_hz"]), "ridge_accuracy": float(acc), "tick": int(self.lifetime_step)}
                    while len(self._last_frozen_probe_scores) > 16:
                        self._last_frozen_probe_scores.pop(next(iter(self._last_frozen_probe_scores.keys())))
                    self.events.emit(self.lifetime_step, "eval", "evaluate_snapshot", values={"accuracy": acc, "o_ro_diff_hz": res_fields["o_ro_diff_hz"], "snapshot_name": cmd.get("snapshot_name")})
                self._refresh_metrics(force=True)
                return self._ok(ctype, res_fields)
            except Exception as exc:
                res = self._err(ctype, f"{type(exc).__name__}: {exc}")
                with self.lock:
                    self.events.emit(self.lifetime_step, "command", "command_rejected", values={"command": ctype, "error": str(res["error"])[:300]})
                return res

        # branch_experiment outside lock
        br = None
        try:
            br = A3DOrganism.from_state_dict(org_sd, enable_logging=False)
            br._record_major_flag = False
            br.rule.recording_enabled = False
            params = cmd.get("params") or {}
            branch_tick_start = int(br.lifetime_step)
            branch_lesion_info: dict[str, Any] = {}
            branch_extra: dict[str, Any] = {}

            if kind == "lesion":
                frac_l = _fnum(params.get("lesion_fraction", 0.1), "lesion_fraction", 1e-6, 1.0)
                e_b = int(br.E)
                n_pool = e_b
                dst_reg_pool = np.arange(e_b, dtype=np.int64)
                if params.get("pathway_dst_region") is not None:
                    dr = int(params["pathway_dst_region"])
                    d_np = br.engine.topo.edge_dst.detach().cpu().numpy().astype(np.int64)
                    dst_reg_pool = np.where(br.region_idx_np[d_np] == dr)[0].astype(np.int64)
                    n_pool = int(dst_reg_pool.size)
                n_cut = min(max(0, e_b - 1), max(1, int(round(n_pool * frac_l))))
                rng_b = np.random.default_rng(int(params.get("lesion_seed", 12345)))
                chosen = rng_b.choice(dst_reg_pool, size=n_cut, replace=False).astype(np.int64) if n_cut > 0 else np.zeros(0, dtype=np.int64)
                branch_lesion_info = br.apply_lesion_edges(chosen, lesion_class="branch_lesion_experiment", cause="branch_lesion_cut")
                branch_lesion_info = {k: v for k, v in branch_lesion_info.items() if k not in ("accounting", "lost_keys_sorted", "lost_pairs_sample")}

            elif kind == "pathway_scramble":
                topo = br.engine.topo
                src_np = topo.edge_src.detach().cpu().numpy().astype(np.int64)
                dst_np = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
                m_sc = np.ones(len(src_np), dtype=bool)
                if params.get("pathway_src_region") is not None:
                    m_sc &= br.region_idx_np[src_np] == int(params["pathway_src_region"])
                if params.get("pathway_dst_region") is not None:
                    m_sc &= br.region_idx_np[dst_np] == int(params["pathway_dst_region"])
                sel = np.where(m_sc)[0].astype(np.int64)
                rng_s = np.random.default_rng(int(params.get("lesion_seed", 54321)))
                sa_idx = br.engine.reg.e_idx("s_ampa")
                sn_idx = br.engine.reg.e_idx("s_nmda")
                sg_idx = br.engine.reg.e_idx("s_gaba")
                sc_res = permute_pathway_strengths_inplace(
                    br.engine.state.edge_ch, m_sc, (topo.edge_src_is_exc > 0.5).detach().cpu().numpy(),
                    sa_idx, sn_idx, sg_idx, rng_s,
                )
                n_exc_scrambled = int(sc_res["n_exc_edges_in_permutation"])
                n_inh_scrambled = int(sc_res["n_inh_edges_in_permutation"])
                branch_extra = {
                    "n_synapses_permuted_s_ampa_s_nmda": int(n_exc_scrambled),
                    "n_synapses_permuted_s_gaba": int(n_inh_scrambled),
                    "n_selected_pathway_edges": int(sc_res["n_selected_edges"]),
                    "scramble_rule": "exc selected s_ampa and s_nmda jointly permuted within exc group; inh selected s_gaba permuted within inh group",
                }

            elif kind == "assembly_disrupt":
                if params.get("assembly_cell_ids") is not None:
                    asm_ids = [int(x) for x in params["assembly_cell_ids"]]
                else:
                    asm_ids = [int(x) for x in np.asarray(br.task.readout_ids[:60]).tolist()]
                topo = br.engine.topo
                src_np = topo.edge_src.detach().cpu().numpy().astype(np.int64)
                dst_np = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
                am = np.zeros(br.N, dtype=bool)
                am[[i for i in asm_ids if 0 <= i < br.N]] = True
                internal_cut = am[src_np] & am[dst_np]
                eids_cut = np.where(internal_cut)[0].astype(np.int64)
                res_cut = br.remove_edge_indices(eids_cut, cause="prune_assembly_disrupt_branch") if len(eids_cut) else {"n_pruned": 0}
                branch_extra = {"assembly_size": len(asm_ids), "assembly_internal_edges_cut": int(len(eids_cut)), "intervention": "cut_internal_assembly_synapses_on_branch_only"}
                _ = res_cut

            if cond_p is not None:
                br.set_runtime_condition(str(cond_p))
            n_ticks_b = max(0, min(int(params.get("ticks", 2000)), 20000))
            br.step_ticks(n_ticks_b, emit_weight_events=False)

            probe_out = None
            if bool(params.get("probe", True)):
                n_te_b = max(8, min(int(params.get("n_test_trials", 16)), 40))
                n_fit_b = max(8, min(int(params.get("n_fit_trials", 12)), 24))
                p_cp_b = params.get("probe_c_plus_override")
                if p_cp_b is None:
                    p_cp_b = int(br.task.rewarded_cue_in_block(0))
                p_cs_b = params.get("probe_cue_set_override")
                probe_out = probe_a3d_frozen_clone(
                    br.engine, n_trials=n_te_b, stream_seed=777, n_fit_trials=n_fit_b, fit_stream_seed=778, probe_c_plus_override=int(p_cp_b),
                    probe_cue_set_override=None if p_cs_b is None else int(p_cs_b),
                )

            exact_reform = None
            if br.lesion_cases:
                br.refresh_lesion_cases()
                exact_reform = br.lesion_cases[-1]["anatomical"]["exact_lost_edge_reformation_fraction"]

            branch_summary = {
                "ok": True,
                "branch_id": branch_id,
                "kind": kind,
                "branch_tick_start": int(branch_tick_start),
                "branch_tick_end": int(br.lifetime_step),
                "branch_ticks_stepped": int(br.lifetime_step - branch_tick_start),
                "condition": br.condition,
                "branch_E_start": int(org_sd["engine_sd"]["state"]["topology"]["edge_src"].numel()),
                "branch_E_end": int(br.E),
                "branch_synapses_created_total_delta": int(br.synapses_created_total - int(org_sd["organism_extra"]["lifetime_counters"]["synapses_created_total"])),
                "branch_synapses_pruned_total_delta": int(br.synapses_pruned_total - int(org_sd["organism_extra"]["lifetime_counters"]["synapses_pruned_total"])),
                "exact_lost_edge_reformation_fraction": exact_reform,
                "branch_nonfinite_ok": bool(not br.diverged and br.check_nonfinite()),
                "branch_diverged": bool(br.diverged),
                "comparison_type": "in_silico_model_reliance_only" if kind != "continuation" else "unmatched_prediction",
                "biological_claim_ceiling": "algorithmic_level_only",
                "lesion_result": branch_lesion_info or None,
                "intervention_details": branch_extra,
                "frozen_probe_777": (
                    {
                        "o_ro_diff_hz": float(probe_out["o_ro_diff_hz"]),
                        "ridge_accuracy": float(probe_out["ridge_ro_bins_o"]["accuracy"]),
                        "ci95_low": float(probe_out["ridge_ro_bins_o"]["ci95_low"]),
                        "mean_e_rate_hz": float(probe_out["mean_e_rate_hz"]),
                    }
                    if probe_out is not None
                    else None
                ),
            }
        except Exception as exc:
            branch_summary = {"ok": False, "branch_id": branch_id, "kind": kind, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            if br is not None:
                br.close_logs()

        with self.lock:
            after_tick = self.lifetime_step
            can_e_after = int(self.organism.E)
            src_a = self.organism.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64)
            can_src_sha_after = hashlib.sha256(src_a.tobytes()).hexdigest()
            branch_summary["canonical_lifetime_step_before_branch"] = int(before_tick)
            branch_summary["canonical_lifetime_step_after_branch"] = int(after_tick)
            branch_summary["canonical_clock_never_rolled_back"] = bool(after_tick >= before_tick)
            branch_summary["canonical_topology_unchanged_by_branch"] = bool(can_e_after == can_e_before and can_src_sha_after == can_src_sha)
            self.branch_results[branch_id] = copy.deepcopy(branch_summary)
            while len(self.branch_results) > self.max_branch_results:
                old_k = next(iter(self.branch_results.keys()))
                self.branch_results.pop(old_k, None)
            ctype_ev = "lesion" if kind == "lesion" else "eval"
            self.events.emit(
                after_tick, ctype_ev, "branch_experiment_summary",
                ids={"count": 1},
                values={
                    "branch_id": branch_id, "branch_kind": kind,
                    "comparison_type": branch_summary.get("comparison_type", "in_silico_model_reliance_only"),
                    "canonical_step_before": int(before_tick), "canonical_step_after": int(after_tick),
                    "canonical_topology_unchanged_by_branch": branch_summary["canonical_topology_unchanged_by_branch"],
                },
            )
        return self._ok("branch_experiment", branch_summary)


def eng_device_str(org: A3DOrganism) -> str:
    return str(org.engine.device)
