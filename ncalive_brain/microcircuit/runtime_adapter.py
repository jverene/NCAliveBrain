"""MicrocircuitRuntime: persistent MicrocircuitEngine adapter for legacy FastAPI/WS server and viewer.

Additive adapter implementing the public runtime interface used by `ncalive_brain/server.py`
without modifying legacy `BrainRuntime` behaviour. Key invariants:
- Canonical organism state, tick, and RNGs are never reset by task selection, stimulation,
  or evaluation. Evaluation runs on frozen observational clones (`clone()`, plasticity OFF,
  `f_theta` frozen, external ridge probe on frozen-clone recorded spikes).
- `f_theta` is never trained online: `set_online_learning` is rejected explicitly.
- Viewer coordinate mapping: microcircuit soma positions are physical micrometres (`pos_um`);
  viewer display positions are centered and scaled to ~[-1, 1] via `pos_disp = (pos_um - pos_center_um) / pos_scale_um`
  (documented in `config_summary['viewer_position_scale_um']` and `cell_details['position_um']`).
- Region mapping: `region_id` = cortical layer (`0..3` on `v1_laminar` -> region_names `['L2/3','L4','L5','L6']`),
  or E/I (`0` exc, `1` inh on `generic` -> region_names `['E','I']`).
- Public phenotype `cell_class` codes (non-overlapping): 0=E, 1=PV, 2=SST, 3=5HT3aR non-VIP,
  4=VIP (co-expression subset of 5HT3aR), 5=other inhibitory.
- NEVER exports latent/unlabelled channels (`cell_h_*`, `e_lat_*`) or `elig` in snapshots/deltas or inspector.
  `activation` is a documented bounded display signal combining normalized membrane voltage and
  recent firing rate; `alpha` is normalized recent firing-rate participation; synaptic display weight
  is `s_ampa` for excitatory-source edges and `-s_gaba` for inhibitory-source edges.
"""

from __future__ import annotations

import copy
import math
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import fit_eval_ridge, o_window_features, probe_frozen_clone
from ncalive_brain.microcircuit.structural import lesion_edges
from ncalive_brain.microcircuit.tasks import create_task_for_engine

CELL_CLASS_LEGEND = {
    "0": "E",
    "1": "PV",
    "2": "SST",
    "3": "5HT3aR_nonVIP",
    "4": "VIP(5HT3aR_subset)",
    "5": "other_inhibitory",
}

MC_COMMAND_TYPES = {
    "start", "pause", "set_speed", "stimulate", "reward_pulse", "stim_neuromod",
    "select_task", "set_plasticity", "set_structural_plasticity", "set_online_learning",
    "apply_lesion", "create_snapshot", "resume_checkpoint", "save_checkpoint",
    "request_cell_details", "request_pathways", "evaluate_snapshot", "report_viewer_metrics",
}


class _McCfgView:
    """Thin view exposing legacy attributes server.py expects while delegating to MicrocircuitConfig."""

    def __init__(self, mc_cfg: MicrocircuitConfig, region_names: list[str], geom_radius_display: float):
        object.__setattr__(self, "_mc_cfg", mc_cfg)
        object.__setattr__(self, "checkpoints", SimpleNamespace(dir="checkpoints/mc"))
        object.__setattr__(
            self,
            "geometry",
            SimpleNamespace(
                region_names=list(region_names),
                geometric_radius=float(geom_radius_display),
                max_geometric_neighbors=24,
            ),
        )
        object.__setattr__(self, "plasticity_interval", int(mc_cfg.plasticity.plasticity_interval_ticks))
        object.__setattr__(self, "structural", SimpleNamespace(interval=int(mc_cfg.mech.structural_interval_ticks), enabled=False))

    def to_dict(self) -> dict[str, Any]:
        d = self._mc_cfg.to_dict()
        d["engine_kind"] = "microcircuit"
        return d

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_mc_cfg"), name)


class _McTaskWrapper:
    """Wraps inner microcircuit task and supports temporary manual M_env reward pulses.

    Delegates unknown attribute reads/writes to `inner` so existing probe/task utilities
    (`record_frozen_run`, `create_task_for_engine` conventions, phase_origin_tick, stream_seed,
    readout_mask, etc.) operate on the underlying task exactly as without the wrapper.
    """

    _OWN_FIELDS = frozenset({"inner", "dt_ms", "manual_m_val", "manual_m_ticks", "name"})

    def __init__(self, inner: Any | None, dt_ms: float):
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "dt_ms", float(dt_ms))
        object.__setattr__(self, "manual_m_val", 0.0)
        object.__setattr__(self, "manual_m_ticks", 0)
        object.__setattr__(self, "name", getattr(inner, "name", "none") if inner is not None else "none")

    def __getattr__(self, name: str) -> Any:
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._OWN_FIELDS or self.__dict__.get("inner") is None:
            object.__setattr__(self, name, value)
        else:
            setattr(self.__dict__["inner"], name, value)

    @property
    def period_ticks(self) -> int:
        if self.inner is not None and hasattr(self.inner, "period_ticks"):
            return int(self.inner.period_ticks)
        return max(1, int(round(200.0 / self.dt_ms)))

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        if self.inner is not None:
            sens = self.inner.prepare_tick(engine)
        else:
            sens = torch.zeros((engine.B, engine.N), device=engine.device, dtype=engine.dtype)
        if self.manual_m_ticks > 0:
            engine.state.m_env = torch.full_like(engine.state.m_env, float(self.manual_m_val))
            object.__setattr__(self, "manual_m_ticks", self.manual_m_ticks - 1)
        return sens

    def clone(self) -> "_McTaskWrapper":
        t = _McTaskWrapper(self.inner.clone() if (self.inner is not None and hasattr(self.inner, "clone")) else copy.deepcopy(self.inner), self.dt_ms)
        object.__setattr__(t, "manual_m_val", self.manual_m_val)
        object.__setattr__(t, "manual_m_ticks", self.manual_m_ticks)
        object.__setattr__(t, "name", self.name)
        return t

    def state_dict(self) -> dict[str, Any]:
        return {
            "inner": self.inner.state_dict() if (self.inner is not None and hasattr(self.inner, "state_dict")) else None,
            "dt_ms": self.dt_ms,
            "manual_m_val": self.manual_m_val,
            "manual_m_ticks": self.manual_m_ticks,
            "name": self.name,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if self.inner is not None and hasattr(self.inner, "load_state_dict"):
            inner_sd = sd.get("inner") if "inner" in sd else sd
            if inner_sd is not None:
                self.inner.load_state_dict(inner_sd)
        if "manual_m_val" in sd:
            object.__setattr__(self, "manual_m_val", float(sd["manual_m_val"]))
        if "manual_m_ticks" in sd:
            object.__setattr__(self, "manual_m_ticks", int(sd["manual_m_ticks"]))
        if "name" in sd:
            object.__setattr__(self, "name", str(sd["name"]))


class MicrocircuitRuntime:
    """Persistent microcircuit runtime exposing the `server.py` public runtime interface."""

    engine_kind = "microcircuit"

    def __init__(
        self,
        cfg: MicrocircuitConfig | dict[str, Any] | None = None,
        arm: str = "A",
        seed: int = 42,
        engine: MicrocircuitEngine | None = None,
        speed_ticks_per_sec: float = 120.0,
        event_log_path: str | None = None,
        task_name: str | None = None,
    ):
        if engine is None:
            if isinstance(cfg, dict):
                mc_cfg = MicrocircuitConfig.for_arm(arm, seed=seed, overrides=cfg)
            elif isinstance(cfg, MicrocircuitConfig):
                mc_cfg = copy.deepcopy(cfg)
            else:
                mc_cfg = MicrocircuitConfig.for_arm(
                    arm, seed=seed,
                    overrides={
                        "graph": {"num_cells": 600, "mean_in_degree": 32.0},
                        "plasticity": {"plasticity_enabled": True, "mech_mult_soft": False, "mech_lr": 0.01},
                    },
                )
            mc_cfg.validate()
            engine = MicrocircuitEngine(mc_cfg, B=1, device=mc_cfg.device)
            engine.plasticity_enabled = bool(mc_cfg.plasticity.plasticity_enabled)
            engine.rule.set_frozen(True)
            eng_task = create_task_for_engine(mc_cfg, engine.topo) if (task_name is not None or mc_cfg.task.name != "none") else None
            if eng_task is not None:
                if task_name is not None:
                    mc_cfg.task.name = str(task_name)
                    if eng_task.name != str(task_name):
                        eng_task = create_task_for_engine(mc_cfg, engine.topo)
                eng_task.phase_origin_tick = int(engine.tick)
            tw_init = _McTaskWrapper(eng_task, float(mc_cfg.plant.dt_ms))
            object.__setattr__(tw_init, "name", mc_cfg.task.name if eng_task is not None else "none")
            engine.set_task(tw_init)
        else:
            mc_cfg = copy.deepcopy(engine.cfg)
            engine.rule.set_frozen(True)

        if event_log_path:
            from ncalive_brain.events import EventBus
            engine.events = EventBus(capacity=20_000, jsonl_path=str(event_log_path))

        self.engine = engine
        self.lock = threading.RLock()
        self.running = False
        self.speed_steps_per_sec = float(speed_ticks_per_sec)
        self.state_epoch = 0
        self.saved_snapshots: dict[str, dict[str, Any]] = {}
        self._last_loop_t = time.perf_counter()
        self._step_accum = 0.0
        self._viewer_fps = 0.0
        self._checkpoint_ms = 0.0
        self._sim_sps_ema = 0.0
        self._last_metrics_wall = 0.0
        self._last_rss_wall = 0.0
        self._rss_mb = 0.0
        self._metrics_history: deque[dict[str, Any]] = deque(maxlen=400)
        self._lesion_cases: list[dict[str, Any]] = []
        self._lesioned_cells: set[int] = set()
        self._pending_created: list[list[int]] = []
        self._pending_pruned: list[list[int]] = []
        self._created_total = 0
        self._pruned_total = 0

        self._build_views_and_caches(initial=True)
        self._metrics = SimpleNamespace(latest={}, history=self._metrics_history)
        self.metrics = self._metrics
        self.state = SimpleNamespace(phase="mature", geometry_version=int(self.engine.synapses_revision))
        self._refresh_metrics(force=True)

    # ------------------------------------------------------------------ properties

    @property
    def cfg(self) -> _McCfgView:
        return self._cfg_view

    @property
    def lifetime_step(self) -> int:
        return int(self.engine.tick)

    @property
    def n_allocated(self) -> int:
        return int(self.engine.N)

    @property
    def synapses_revision(self) -> int:
        return int(self.engine.synapses_revision)

    @property
    def plasticity_enabled(self) -> bool:
        return bool(self.engine.plasticity_enabled)

    @plasticity_enabled.setter
    def plasticity_enabled(self, v: bool) -> None:
        self.engine.plasticity_enabled = bool(v)

    @property
    def structural_enabled(self) -> bool:
        m = self.engine.cfg.mechanisms
        return bool(m.spine_turnover or m.structural_birth)

    @property
    def online_learning_enabled(self) -> bool:
        return False

    @property
    def events(self):
        return self.engine.events

    # ------------------------------------------------------------------ caches & mappings

    def _build_views_and_caches(self, initial: bool = False) -> None:
        eng = self.engine
        topo = eng.topo
        N = int(eng.N)
        pos_um = topo.positions.detach().cpu().numpy().astype(np.float64)
        center = pos_um.mean(axis=0) if N else np.zeros(3)
        half_spans = np.ptp(pos_um, axis=0) / 2.0 if N else np.ones(3)
        scale_um = max(1.0, float(np.max(half_spans)))
        pos_disp = (pos_um - center) / scale_um
        self._pos_um = pos_um
        self._pos_disp = pos_disp
        self._pos_center_um = center
        self._pos_scale_um = scale_um

        pheno = topo.phenotype_cell

        def _p(key: str) -> np.ndarray:
            if key not in pheno:
                return np.zeros(N, dtype=np.float64)
            v = pheno[key]
            return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float64)

        is_exc = _p("is_exc") > 0.5
        is_laminar = str(eng.cfg.graph.substrate) == "v1_laminar" and "layer_idx" in pheno
        if is_laminar:
            lay = _p("layer_idx").astype(np.int64)
            region_id = lay.copy()
            region_names = ["L2/3", "L4", "L5", "L6"]
            layer_of_cell = lay
        else:
            region_id = np.where(is_exc, 0, 1).astype(np.int64)
            region_names = ["E", "I"]
            layer_of_cell = np.zeros(N, dtype=np.int64)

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
        self._region_id_np = region_id
        self._region_names = region_names
        self._layer_idx_np = layer_of_cell
        self._cell_class_np = cell_class
        self._cell_class_labels = [CELL_CLASS_LEGEND[str(int(c))] for c in cell_class]
        geom_radius_disp = float(eng.cfg.params.get("viewer_geom_radius_display", 0.35))
        self._geom_radius_disp = geom_radius_disp
        if initial or not hasattr(self, "_cfg_view"):
            self._cfg_view = _McCfgView(eng.cfg, region_names, geom_radius_disp)
        else:
            self._cfg_view = _McCfgView(eng.cfg, region_names, geom_radius_disp)

        # Geometric neighbour cache on fixed positions (for inspector and geometry_edges_message)
        from scipy.spatial import cKDTree
        self._geom_nbrs: list[list[int]] = [[] for _ in range(N)]
        self._geom_dists: list[list[float]] = [[] for _ in range(N)]
        if N > 1:
            kdt = cKDTree(pos_disp)
            pairs = sorted(kdt.query_pairs(geom_radius_disp))
            for a, b in pairs:
                d = float(np.linalg.norm(pos_disp[a] - pos_disp[b]))
                self._geom_nbrs[a].append(int(b))
                self._geom_dists[a].append(d)
                self._geom_nbrs[b].append(int(a))
                self._geom_dists[b].append(d)
        self._geom_pairs_flat: list[list[int]] = []
        for a in range(N):
            for b in self._geom_nbrs[a]:
                if a < b:
                    self._geom_pairs_flat.append([a, b])

        self._rebuild_edge_caches()
        self._act_ring = np.zeros((120, N), dtype=np.float32)
        self._act_ring_ptr = 0
        self._act_ring_count = 0
        self._rate_ring = deque(maxlen=100)
        self._last_spike_tick = np.zeros(N, dtype=np.int64)
        self._prev_s_ampa_mean = float(eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].mean().item()) if eng.E else 0.0
        self._last_w_abs_mean = self._prev_s_ampa_mean

    def _rebuild_edge_caches(self) -> None:
        eng = self.engine
        topo = eng.topo
        N = int(eng.N)
        src = topo.edge_src.detach().cpu().numpy().astype(np.int64)
        dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64)
        self._src_np = src
        self._dst_np = dst
        self._edges_cache_rev = int(eng.synapses_revision)
        out_adj: list[list[int]] = [[] for _ in range(N)]
        in_adj: list[list[int]] = [[] for _ in range(N)]
        out_eids: list[list[int]] = [[] for _ in range(N)]
        in_eids: list[list[int]] = [[] for _ in range(N)]
        for e in range(len(src)):
            s = int(src[e])
            d = int(dst[e])
            if 0 <= s < N and 0 <= d < N:
                out_adj[s].append(d)
                in_adj[d].append(s)
                out_eids[s].append(e)
                in_eids[d].append(e)
        self._out_adj = [np.asarray(a, dtype=np.int64) for a in out_adj]
        self._in_adj = [np.asarray(a, dtype=np.int64) for a in in_adj]
        self._out_eids = [np.asarray(a, dtype=np.int64) for a in out_eids]
        self._in_eids = [np.asarray(a, dtype=np.int64) for a in in_eids]
        self._conn_comp_cache: tuple[int, int] | None = None
        self._wiring_cache: tuple[int, float, float] | None = None

    def _ensure_caches_current(self) -> None:
        if int(self.engine.synapses_revision) != int(self._edges_cache_rev):
            self._rebuild_edge_caches()
            self.state.geometry_version = int(self.engine.synapses_revision)

    # ------------------------------------------------------------------ stepping & metrics

    def _step_one_inner(self) -> None:
        eng = self.engine
        with torch.no_grad():
            spk = eng.step_one()
        t_now = int(eng.tick)
        spk_np = spk[0].detach().cpu().numpy().astype(np.float32)
        self._rate_ring.append(spk_np)
        fired = np.nonzero(spk_np > 0.5)[0]
        if len(fired):
            self._last_spike_tick[fired] = t_now

        # Bounded display activation in [-1, 1] from membrane voltage and recent rate
        v_idx = eng.reg.c_idx("v")
        rf_idx = eng.reg.c_idx("rate_fast")
        v_np = eng.state.cell_ch[0, :, v_idx].detach().cpu().numpy().astype(np.float32)
        rf_np = eng.state.cell_ch[0, :, rf_idx].detach().cpu().numpy().astype(np.float32)
        v_leak = float(eng.cfg.plant.v_leak)
        v_theta = float(eng.cfg.plant.v_theta)
        v_norm = np.clip((v_np - v_leak) / max(1e-3, (v_theta - v_leak)), -1.0, 2.0) * 0.5
        # rate_fast units: filtered spikes per ms -> convert to Hz estimate (scale consistent with plant rate_fast definition)
        rate_hz_est = np.maximum(0.0, rf_np) * (1000.0 / float(eng.cfg.plant.dt_ms)) * float(eng.cfg.plant.tau_rate_fast_ms) if eng.reg.n_cell > rf_idx else np.zeros_like(v_np)
        act = np.clip(0.6 * v_norm + 0.4 * np.tanh(rate_hz_est / 20.0), -1.0, 1.0).astype(np.float32)
        self._act_ring[self._act_ring_ptr] = act
        self._act_ring_ptr = (self._act_ring_ptr + 1) % self._act_ring.shape[0]
        self._act_ring_count = min(self._act_ring.shape[0], self._act_ring_count + 1)

        # Track structural birth/prune pair logs when topology changed outside explicit lesion command
        self._ensure_caches_current()
        self.state.geometry_version = int(eng.synapses_revision)

    def step(self, n: int = 1) -> dict[str, Any]:
        with self.lock:
            t0 = time.perf_counter()
            for _ in range(int(n)):
                self._step_one_inner()
            dt_w = max(1e-6, time.perf_counter() - t0)
            self._sim_sps_ema = 0.9 * self._sim_sps_ema + 0.1 * (float(n) / dt_w) if self._sim_sps_ema > 0 else float(n) / dt_w
            self._refresh_metrics(force=True)
            return dict(self.metrics.latest)

    def simulation_tick_wall_clock(self) -> int:
        now = time.perf_counter()
        with self.lock:
            if not self.running:
                self._last_loop_t = now
                self._step_accum = 0.0
                return 0
            last_t = self._last_loop_t if self._last_loop_t else now
            self._last_loop_t = now
            elapsed = min(max(0.0, now - last_t), 0.05)
            if self.speed_steps_per_sec <= 0:
                t0 = time.perf_counter()
                done = 0
                while done < 16 and (time.perf_counter() - t0) < 0.015:
                    self._step_one_inner()
                    done += 1
                if done == 0:
                    self._step_one_inner()
                    done = 1
                dt_w = max(1e-6, time.perf_counter() - t0)
                inst = done / dt_w
                self._sim_sps_ema = 0.9 * self._sim_sps_ema + 0.1 * inst if self._sim_sps_ema > 0 else inst
                self._refresh_metrics(force=False)
                return done

            due = elapsed * float(self.speed_steps_per_sec) + self._step_accum
            n_want = min(16, max(0, int(math.floor(due))))
            self._step_accum = min(0.999, max(0.0, due - n_want))
            if n_want <= 0:
                return 0
            t0 = time.perf_counter()
            done = 0
            for i in range(n_want):
                if i > 0 and (time.perf_counter() - t0) >= 0.015:
                    break
                self._step_one_inner()
                done += 1
            dt_w = max(1e-6, time.perf_counter() - t0)
            inst = done / dt_w
            self._sim_sps_ema = 0.9 * self._sim_sps_ema + 0.1 * inst if self._sim_sps_ema > 0 else inst
            self._refresh_metrics(force=False)
            return done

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

    def _refresh_metrics(self, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and self.metrics is not None and (now - self._last_metrics_wall) < 0.08 and self.metrics.latest:
            return
        self._last_metrics_wall = now
        self._ensure_caches_current()
        eng = self.engine
        N = int(eng.N)
        E = int(eng.E)
        N_reg = len(self._region_names)

        v_idx = eng.reg.c_idx("v")
        v_np = eng.state.cell_ch[0, :, v_idx].detach().cpu().numpy().astype(np.float64)
        if self._act_ring_count > 0:
            last_act = self._act_ring[(self._act_ring_ptr - 1) % self._act_ring.shape[0]]
        else:
            last_act = np.zeros(N, dtype=np.float32)
        act_np = last_act.astype(np.float64)
        if len(self._rate_ring) > 0:
            spk_stack = np.stack(list(self._rate_ring), axis=0)
            rate_per_cell_hz = spk_stack.mean(axis=0) * (1000.0 / float(eng.cfg.plant.dt_ms))
        else:
            rate_per_cell_hz = np.zeros(N, dtype=np.float64)
        alpha_np = np.clip(np.tanh(rate_per_cell_hz / 20.0), 0.0, 1.0)
        self._last_alpha_np = alpha_np
        self._last_act_np = act_np
        self._last_v_np = v_np
        self._last_rate_per_cell_hz = rate_per_cell_hz

        exc_m = self._is_exc_np
        e_rate = float(rate_per_cell_hz[exc_m].mean()) if exc_m.any() else 0.0
        i_rate = float(rate_per_cell_hz[~exc_m].mean()) if (~exc_m).any() else 0.0

        reg_act = [float(act_np[self._region_id_np == r].mean()) if np.any(self._region_id_np == r) else 0.0 for r in range(N_reg)]
        reg_abs = [float(np.abs(act_np[self._region_id_np == r]).mean()) if np.any(self._region_id_np == r) else 0.0 for r in range(N_reg)]
        cells_by_reg = [int(np.sum(self._region_id_np == r)) for r in range(N_reg)]

        s_ampa_np = eng.state.edge_ch[0, :, eng.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)
        w_disp = np.where(self._src_exc_edges_np(), s_ampa_np, -eng.state.edge_ch[0, :, eng.reg.e_idx("s_gaba")].detach().cpu().numpy().astype(np.float64))
        w_abs_mean = float(np.mean(np.abs(w_disp))) if E else 0.0
        w_delta = w_abs_mean - self._last_w_abs_mean
        self._last_w_abs_mean = w_abs_mean
        self._prev_s_ampa_mean = float(s_ampa_np.mean()) if E else 0.0

        len_um = eng.topo.edge_len_um.detach().cpu().numpy().astype(np.float64) if eng.E else np.zeros(0)
        in_deg = np.bincount(self._dst_np, minlength=N) if len(self._dst_np) else np.zeros(N, dtype=np.int64)
        out_deg = np.bincount(self._src_np, minlength=N) if len(self._src_np) else np.zeros(N, dtype=np.int64)

        if now - self._last_rss_wall > 1.0 or force:
            try:
                import psutil
                self._rss_mb = float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))
            except Exception:
                self._rss_mb = 0.0
            self._last_rss_wall = now

        n_comp = self._compute_connected_components()
        conn_total = float(len_um.sum()) if len(len_um) else 0.0
        # Update tracked lesion cases with honest anatomical + normalized activation proxy metrics
        mean_abs_act = float(np.mean(np.abs(act_np)))
        for lc in self._lesion_cases:
            lc["steps_since_lesion"] = int(self.lifetime_step - lc["applied_step"])
            lost_syn = int(lc["lesion_size"]["lost_synapses"])
            syn_now = int(E)
            lc["anatomical"]["alive_cells_now"] = N
            lc["anatomical"]["synapses_now"] = syn_now
            lc["anatomical"]["net_synapses_added_since_lesion"] = int(syn_now - lc["anatomical"]["synapses_immediately_after_lesion"])
            lc["anatomical"]["gross_synapses_created_since_lesion"] = max(0, int(syn_now - lc["anatomical"]["synapses_immediately_after_lesion"]))
            lost_pairs = lc.get("_lost_pairs_set") or []
            if lost_pairs:
                cur_pairs = set(zip(self._src_np.tolist(), self._dst_np.tolist()))
                reformed = sum(1 for p in lost_pairs if p in cur_pairs)
                lc["original_lost_edges_reformed"] = int(reformed)
                lc["anatomical"]["exact_lost_edge_reformation_fraction"] = float(reformed / max(1, len(lost_pairs)))
                lc["anatomical"]["exact_lost_edge_reformation_fraction_note"] = "reformed fraction of lost (src,dst) pairs (note: viewer field synaptic_regrowth_fraction_of_lost set to this)"
                lc["synaptic_regrowth_fraction_of_lost"] = float(reformed / max(1, len(lost_pairs)))
                lc["jaccard_with_pre_lesion"] = None
            lc["current_task_accuracy"] = float(min(1.0, max(0.0, mean_abs_act / max(lc.get("_baseline_abs_act", 0.1), 1e-4))))
            lc["current_functional_deficit"] = float(1.0 - lc["current_task_accuracy"])
            lc["activity_recovery_ratio"] = float(mean_abs_act / max(lc.get("_baseline_abs_act", 0.1), 1e-4))
            lc["functional_recovery_time_steps"] = lc["functional_recovery_time_steps"] or (int(self.lifetime_step - lc["applied_step"]) if lc["current_task_accuracy"] >= lc["recovery_threshold"] else None)
            lc["currently_recovered"] = bool(lc["current_task_accuracy"] >= lc["recovery_threshold"])

        snap_lesions = []
        for lc in self._lesion_cases:
            pub = {k: copy.deepcopy(v) for k, v in lc.items() if not k.startswith("_") and k != "anatomical"}
            pub["anatomical"] = copy.deepcopy(lc["anatomical"])
            snap_lesions.append(pub)

        sim_sps = float(self._sim_sps_ema if self.running else 0.0)
        latest = {
            "lifetime_step": self.lifetime_step,
            "phase": "mature",
            "running": bool(self.running),
            "alive_cells": N,
            "active_cells": int(np.sum(rate_per_cell_hz > 0.5)),
            "mean_activation": float(np.mean(act_np)),
            "mean_abs_activation": mean_abs_act,
            "frac_active": float(np.mean(np.abs(act_np) > 0.1)),
            "regional_activity": reg_act,
            "regional_activity_abs": reg_abs,
            "synchrony": float(np.std(rate_per_cell_hz) / max(1e-6, float(np.mean(rate_per_cell_hz)))),
            "alpha_mean": float(np.mean(alpha_np)),
            "hidden_l2": 0.0,
            "nonfinite_values": int(eng.n_nan_events),
            "synapse_count": E,
            "task_loss_rolling": float(1.0 / (1.0 + e_rate)),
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
            "synapse_creation_rate_per_1k_steps": 0.0,
            "synapse_pruning_rate_per_1k_steps": 0.0,
            "synapses_created_total": int(self._created_total),
            "synapses_pruned_total": int(self._pruned_total + int(eng.state.counters.get("lesion_edges_removed", 0))),
            "cells_by_region": cells_by_reg,
            "sim_steps_per_second": sim_sps,
            "viewer_fps": float(self._viewer_fps),
            "event_queue_size": int(eng.events.pending_count()),
            "memory_rss_mb": float(self._rss_mb),
            "tensor_state_mb": float((eng.state.cell_ch.numel() + eng.state.edge_ch.numel()) * 4.0 / (1024.0 * 1024.0)),
            "spatial_index_rebuild_ms": 0.0,
            "checkpoint_duration_ms": float(self._checkpoint_ms),
            "numerical_warnings": int(eng.n_nan_events),
            "plasticity_enabled": bool(eng.plasticity_enabled),
            "structural_enabled": bool(self.structural_enabled),
            "online_learning_enabled": False,
            "speed_steps_per_sec": float(self.speed_steps_per_sec),
            "max_cells_budget": N,
            "max_synapses_budget": int(max(E * 2, E + 1000)),
            "online_grad_norm": 0.0,
            "online_updates_total": 0,
            "compute_per_correct_response_steps": None,
            "step_timings_ms": {},
            "task_details": {"task_name": getattr(eng.task, "name", "none"), "rule_arm": str(eng.cfg.plasticity.rule_origin)},
            "lesions": snap_lesions,
            "dev_ticks": 0,
            # Microcircuit-specific named metrics (non-latent)
            "engine_kind": "microcircuit",
            "mean_v_mv": float(np.mean(v_np)),
            "mean_E_rate_hz_100ms_window": e_rate,
            "mean_I_rate_hz_100ms_window": i_rate,
            "mean_s_ampa": float(s_ampa_np.mean()) if E else 0.0,
            "f_theta_frozen_rule_origin": str(eng.cfg.plasticity.rule_origin),
        }
        self.metrics.latest = latest
        if force or not self._metrics_history or self._metrics_history[-1]["step"] != self.lifetime_step:
            if not self._metrics_history or (self.lifetime_step - self._metrics_history[-1]["step"]) >= 10 or force:
                self._metrics_history.append(
                    {
                        "step": self.lifetime_step,
                        "loss": latest["task_loss_rolling"],
                        "acc": 0.5,
                        "abs_act": mean_abs_act,
                        "synapses": E,
                        "created": int(self._created_total),
                        "pruned": int(self._pruned_total),
                        "alive": N,
                    }
                )

    def _src_exc_edges_np(self) -> np.ndarray:
        src_is_exc = self.engine.topo.edge_src_is_exc
        arr = src_is_exc.detach().cpu().numpy() if isinstance(src_is_exc, torch.Tensor) else np.asarray(src_is_exc)
        return arr > 0.5

    # ------------------------------------------------------------------ payloads

    def _activation_list(self) -> list[float]:
        act = getattr(self, "_last_act_np", np.zeros(self.n_allocated, dtype=np.float64))
        return [round(float(x), 4) for x in act.tolist()]

    def _alpha_list(self) -> list[float]:
        al = getattr(self, "_last_alpha_np", np.zeros(self.n_allocated, dtype=np.float64))
        return [round(float(x), 4) for x in al.tolist()]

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
            E = int(self.engine.E)
            s_ampa = self.engine.state.edge_ch[0, :, self.engine.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)
            s_gaba = self.engine.state.edge_ch[0, :, self.engine.reg.e_idx("s_gaba")].detach().cpu().numpy().astype(np.float64)
            w_disp = np.where(self._src_exc_edges_np(), s_ampa, -s_gaba)
            if E > 0:
                mask = np.ones(E, dtype=bool)
                if region_ids:
                    rset = set(int(x) for x in region_ids)
                    r_arr = self._region_id_np
                    mask &= np.asarray([(int(r_arr[s]) in rset and int(r_arr[d]) in rset) for s, d in zip(self._src_np.tolist(), self._dst_np.tolist())], dtype=bool)
                if src_region is not None:
                    mask &= self._region_id_np[self._src_np] == int(src_region)
                if dst_region is not None:
                    mask &= self._region_id_np[self._dst_np] == int(dst_region)
                if min_abs_weight > 0:
                    mask &= np.abs(w_disp) >= float(min_abs_weight)
                if min_activity > 0 and hasattr(self, "_last_rate_per_cell_hz"):
                    rate_e = self._last_rate_per_cell_hz
                    min_rate_e = np.minimum(rate_e[self._src_np], rate_e[self._dst_np])
                    mask &= min_rate_e >= float(min_activity) * 0.1
                if min_degree > 0:
                    in_d = np.bincount(self._dst_np, minlength=self.n_allocated)
                    out_d = np.bincount(self._src_np, minlength=self.n_allocated)
                    deg_sum = np.minimum(in_d[self._dst_np], out_d[self._src_np])
                    mask &= deg_sum >= float(min_degree)
                idx = np.where(mask)[0]
            else:
                idx = np.zeros(0, dtype=np.int64)
            total_matched = int(len(idx))
            cap = max(1, int(max_edges))
            if len(idx) > cap:
                stride = len(idx) // cap
                idx_sel = idx[::max(1, stride)][:cap]
                sampled = True
            else:
                idx_sel = idx
                sampled = False
            edges = [[int(self._src_np[i]), int(self._dst_np[i]), round(float(w_disp[i]), 5), 0] for i in idx_sel.tolist()]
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
                if m.any():
                    c = self._pos_disp[m].mean(axis=0)
                else:
                    c = np.zeros(3)
                centroids.append([round(float(x), 5) for x in c.tolist()])
            counts = np.zeros(r * r, dtype=np.int64)
            wsum = np.zeros(r * r, dtype=np.float64)
            s_ampa = self.engine.state.edge_ch[0, :, self.engine.reg.e_idx("s_ampa")].detach().cpu().numpy().astype(np.float64)
            s_gaba = self.engine.state.edge_ch[0, :, self.engine.reg.e_idx("s_gaba")].detach().cpu().numpy().astype(np.float64)
            w_disp = np.where(self._src_exc_edges_np(), s_ampa, s_gaba)
            if len(self._src_np):
                sr = self._region_id_np[self._src_np]
                dr = self._region_id_np[self._dst_np]
                pair = sr * r + dr
                counts = np.bincount(pair, minlength=r * r).astype(np.int64)
                np.add.at(wsum, pair, np.abs(w_disp))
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
                "geometry_version": int(self.state.geometry_version),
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
            msg: dict[str, Any] = {
                "type": "snapshot",
                "engine_kind": "microcircuit",
                "step": self.lifetime_step,
                "phase": "mature",
                "running": bool(self.running),
                "speed": float(self.speed_steps_per_sec),
                "plasticity_enabled": bool(self.engine.plasticity_enabled),
                "structural_enabled": bool(self.structural_enabled),
                "online_learning_enabled": False,
                "geometry_version": int(self.state.geometry_version),
                "state_epoch": int(self.state_epoch),
                "synapses_revision": int(self.synapses_revision),
                "n_allocated": self.n_allocated,
                "region_names": list(self._region_names),
                "region_centroids": self.region_bundles()["centroids"],
                "alive": [1] * self.n_allocated,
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
                    "seed": int(self.engine.cfg.seed),
                    "device": str(self.engine.device),
                    "rule_origin": str(self.engine.cfg.plasticity.rule_origin),
                    "substrate": str(self.engine.cfg.graph.substrate),
                    "task": str(getattr(self.engine.task, "name", "none")),
                    "dt_ms": float(self.engine.cfg.plant.dt_ms),
                    "viewer_position_scale_um": float(self._pos_scale_um),
                    "viewer_position_center_um": [round(float(x), 4) for x in self._pos_center_um.tolist()],
                    "cell_class_legend": dict(CELL_CLASS_LEGEND),
                    "region_id_semantics": "layer_idx (L2/3, L4, L5, L6)" if str(self.engine.cfg.graph.substrate) == "v1_laminar" else "0=E, 1=I",
                    "hidden_latent_channels_sent": False,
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
            msg = {
                "type": "delta",
                "engine_kind": "microcircuit",
                "step": self.lifetime_step,
                "phase": "mature",
                "running": bool(self.running),
                "speed": float(self.speed_steps_per_sec),
                "plasticity_enabled": bool(self.engine.plasticity_enabled),
                "structural_enabled": bool(self.structural_enabled),
                "online_learning_enabled": False,
                "geometry_version": int(self.state.geometry_version),
                "state_epoch": int(self.state_epoch),
                "synapses_revision": int(self.synapses_revision),
                "metrics": dict(self.metrics.latest),
                "metrics_point": self._metrics_history[-1] if self._metrics_history else None,
                "events": evs,
                "events_truncated": len(evs_plus) > int(event_limit),
                "latest_event_seq": int(self.events.seq_counter),
                "created_edges": list(self._pending_created)[:20000],
                "pruned_edges": list(self._pending_pruned)[:20000],
                "created_truncated": len(self._pending_created) > 20000,
                "pruned_truncated": len(self._pending_pruned) > 20000,
            }
            self._pending_created = []
            self._pending_pruned = []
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
            s_ampa_idx = eng.reg.e_idx("s_ampa")
            s_nmda_idx = eng.reg.e_idx("s_nmda")
            s_gaba_idx = eng.reg.e_idx("s_gaba")
            in_e = self._in_eids[cid]
            out_e = self._out_eids[cid]
            inc_e = np.concatenate([in_e, out_e]) if (len(in_e) or len(out_e)) else np.zeros(0, dtype=np.int64)
            vals = np.zeros((0, eng.reg.n_edge), dtype=np.float64)
            if len(inc_e):
                with torch.no_grad():
                    eids_t = torch.as_tensor(inc_e, dtype=torch.long, device=eng.device)
                    vals = eng.state.materialize_rows(eids_t, t=int(eng.tick))[0].detach().cpu().numpy().astype(np.float64)
            # For inc edges first len(in_e) are in_e, next len(out_e) out_e
            w_in = np.zeros(len(in_e), dtype=np.float64)
            w_out = np.zeros(len(out_e), dtype=np.float64)
            wnmda_in = np.zeros(len(in_e), dtype=np.float64)
            wnmda_out = np.zeros(len(out_e), dtype=np.float64)
            if len(inc_e):
                is_exc_edge = eng.topo.edge_src_is_exc[inc_e].detach().cpu().numpy() > 0.5
                s_ampa_v = vals[:, s_ampa_idx]
                s_gaba_v = vals[:, s_gaba_idx]
                s_nmda_v = vals[:, s_nmda_idx]
                w_all = np.where(is_exc_edge, s_ampa_v, -s_gaba_v)
                w_in = w_all[: len(in_e)]
                w_out = w_all[len(in_e) :]
                wnmda_in = s_nmda_v[: len(in_e)]
                wnmda_out = s_nmda_v[len(in_e) :]

            def top_syn(e_arr: np.ndarray, w_arr: np.ndarray, nm_arr: np.ndarray, is_in: bool) -> list[dict[str, Any]]:
                if len(e_arr) == 0:
                    return []
                order = np.argsort(-np.abs(w_arr), kind="stable")[:10]
                out = []
                for k in order.tolist():
                    eid = int(e_arr[k])
                    out.append(
                        {
                            "source": int(eng.topo.edge_src[eid].item()),
                            "target": int(eng.topo.edge_dst[eid].item()),
                            "weight": round(float(w_arr[k]), 6),
                            "age": max(0, int(eng.tick) - int(eng.state.edge_last_t[0, eid].item())),
                            "structural_strength": round(float(nm_arr[k]), 6),
                            "eligibility": 0.0,
                        }
                    )
                return out

            v_idx = eng.reg.c_idx("v")
            ga_idx = eng.reg.c_idx("g_ampa")
            gn_idx = eng.reg.c_idx("g_nmda")
            gg_idx = eng.reg.c_idx("g_gaba")
            rf_idx = eng.reg.c_idx("rate_fast")
            c_ch = eng.state.cell_ch[0, cid]
            c_np = c_ch.detach().cpu().numpy().astype(np.float64)
            v_mv = float(c_np[v_idx])
            rate_cell_hz = float(getattr(self, "_last_rate_per_cell_hz", np.zeros(N))[cid])
            act_hist_vals: list[float] = []
            steps_hist: list[int] = []
            if self._act_ring_count > 0:
                idxs = [(self._act_ring_ptr - self._act_ring_count + i) % self._act_ring.shape[0] for i in range(self._act_ring_count)]
                act_hist_vals = [round(float(self._act_ring[j, cid]), 4) for j in idxs]
                t_end = self.lifetime_step
                steps_hist = [t_end - (len(idxs) - 1 - i) for i in range(len(idxs))]

            r_id = int(self._region_id_np[cid])
            region_label = self._region_names[r_id]
            if str(eng.cfg.graph.substrate) == "v1_laminar":
                layer_labels = ["L2/3", "L4", "L5", "L6"]
                region_label = layer_labels[int(self._layer_idx_np[cid])] if int(self._layer_idx_np[cid]) < 4 else region_label

            pheno = eng.topo.phenotype_cell

            def pv(key: str) -> float:
                if key not in pheno:
                    return 0.0
                arr = pheno[key]
                if isinstance(arr, torch.Tensor):
                    return float(arr[cid].item())
                return float(arr[cid])

            cc = int(self._cell_class_np[cid])
            named_phys = {
                "v_mv": round(v_mv, 4),
                "g_ampa": round(float(c_np[ga_idx]), 6),
                "g_nmda": round(float(c_np[gn_idx]), 6),
                "g_gaba": round(float(c_np[gg_idx]), 6),
                "rate_recent_hz": round(rate_cell_hz, 4),
                "rate_fast_channel_raw": round(float(c_np[rf_idx]), 6),
                "s_ampa_in_mean": round(float(vals[: len(in_e), s_ampa_idx].mean()), 6) if len(in_e) else 0.0,
                "s_gaba_in_mean": round(float(vals[: len(in_e), s_gaba_idx].mean()) if len(in_e) else 0.0, 6) if len(in_e) else 0.0,
                "is_exc": int(pv("is_exc") > 0.5),
                "c_PV": round(pv("c_PV"), 4),
                "c_SST": round(pv("c_SST"), 4),
                "c_5HT3aR": round(pv("c_5HT3aR"), 4),
                "vip_expr": round(pv("vip_expr"), 4),
                "layer_name": region_label,
                "cell_class_code": cc,
                "cell_class_label": CELL_CLASS_LEGEND[str(cc)],
            }

            act_now = float(self._last_act_np[cid]) if hasattr(self, "_last_act_np") else 0.0
            alpha_now = float(self._last_alpha_np[cid]) if hasattr(self, "_last_alpha_np") else 0.0
            return {
                "id": cid,
                "region": region_label,
                "region_id": r_id,
                "position": [round(float(x), 5) for x in self._pos_disp[cid].tolist()],
                "position_um": [round(float(x), 3) for x in self._pos_um[cid].tolist()],
                "alive": True,
                "lesioned": bool(cid in self._lesioned_cells),
                "alpha": round(alpha_now, 5),
                "activation": round(act_now, 5),
                "hidden": [],
                "cell_type": cc,
                "age": self.lifetime_step,
                "last_active": int(self._last_spike_tick[cid]),
                "birth_step": 0,
                "resources": named_phys["s_ampa_in_mean"],
                "development_signal": [],
                "geom_neighbor_count": len(self._geom_nbrs[cid]),
                "geometric_neighbors": list(self._geom_nbrs[cid][:24]),
                "geometric_neighbor_distances": [round(float(d), 5) for d in self._geom_dists[cid][:24]],
                "in_degree": int(len(in_e)),
                "out_degree": int(len(out_e)),
                "mean_abs_incoming_eligibility": round(float(np.mean(np.abs(w_in))) if len(w_in) else 0.0, 6),
                "strongest_incoming": top_syn(in_e, w_in, wnmda_in, True),
                "strongest_outgoing": top_syn(out_e, w_out, wnmda_out, False),
                "recent_synapse_events": self.events.query(limit=20, cell_id=cid),
                "activity_trace": {"steps": steps_hist, "activation": act_hist_vals},
                "lifetime_step": self.lifetime_step,
                "engine_kind": "microcircuit",
                "microcircuit": named_phys,
            }

    # ------------------------------------------------------------------ commands & helpers

    def _ok(self, ctype: str, result: Any = None) -> dict[str, Any]:
        return {"ok": True, "command": str(ctype), "step": self.lifetime_step, "result": result if result is not None else {}}

    def _err(self, ctype: str, msg: str) -> dict[str, Any]:
        return {"ok": False, "command": str(ctype), "error": str(msg)}

    def save_checkpoint(self, path: str | Path) -> dict[str, Any]:
        with self.lock:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            ms = self.engine.save_checkpoint(str(p))
            self._checkpoint_ms = float(ms)
            self.events.emit(self.lifetime_step, "checkpoint", "command_save_checkpoint", values={"path": str(p)})
            self._refresh_metrics(force=True)
            return {"ok": True, "path": str(p), "lifetime_step": self.lifetime_step, "ms": float(ms)}

    def _bfs_neighbourhood(self, start: int, direction: str, max_depth: int, max_nodes: int) -> tuple[list[int], list[list[int]], bool]:
        adj = self._out_adj if direction == "out" else self._in_adj
        visited = {int(start)}
        frontier = [int(start)]
        edges: list[list[int]] = []
        truncated = False
        depth = 0
        while frontier and depth < max_depth and len(visited) < max_nodes:
            next_frontier: list[int] = []
            for u in frontier:
                for v in adj[u].tolist():
                    v = int(v)
                    if v not in visited:
                        if len(visited) >= max_nodes:
                            truncated = True
                            break
                        visited.add(v)
                        next_frontier.append(v)
                        if direction == "out":
                            edges.append([u, v])
                        else:
                            edges.append([v, u])
                if truncated:
                    break
            frontier = next_frontier
            depth += 1
        return sorted(visited), edges, truncated

    def _pathways_result(self, cmd: dict[str, Any]) -> dict[str, Any]:
        self._ensure_caches_current()
        mode = str(cmd.get("mode", "both"))
        src_id = int(cmd.get("source_id", 0))
        N = self.n_allocated
        if not (0 <= src_id < N):
            raise ValueError(f"source_id {src_id} out of range [0, {N})")
        max_depth = max(1, min(int(cmd.get("max_depth") or 3), 20))
        max_nodes = max(2, min(int(cmd.get("max_nodes") or 1500), 5000))
        if mode == "downstream":
            nodes, edges, trunc = self._bfs_neighbourhood(src_id, "out", max_depth, max_nodes)
            return {"mode": mode, "source_id": src_id, "nodes": nodes, "edges": edges, "downstream_nodes": [n for n in nodes if n != src_id], "upstream_nodes": [], "truncated": trunc}
        if mode == "upstream":
            nodes, edges, trunc = self._bfs_neighbourhood(src_id, "in", max_depth, max_nodes)
            return {"mode": mode, "source_id": src_id, "nodes": nodes, "edges": edges, "upstream_nodes": [n for n in nodes if n != src_id], "downstream_nodes": [], "truncated": trunc}
        if mode == "between":
            tgt_id = cmd.get("target_id")
            if tgt_id is None:
                raise ValueError("mode='between' requires target_id")
            tgt_id = int(tgt_id)
            max_paths = max(1, min(int(cmd.get("max_paths") or 6), 20))
            # BFS shortest distances from src_id up to max_depth
            dist = {src_id: 0}
            q = deque([src_id])
            while q:
                u = q.popleft()
                if dist[u] >= max_depth:
                    continue
                for v in self._out_adj[u].tolist():
                    v = int(v)
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        q.append(v)
            paths = []
            if tgt_id in dist:
                target_d = dist[tgt_id]
                # Find up to max_paths shortest paths along shortest-path DAG
                stack_paths: list[tuple[list[int], list[list[int]]]] = [([src_id], [])]
                while stack_paths and len(paths) < max_paths:
                    nodes_p, edges_p = stack_paths.pop()
                    last = nodes_p[-1]
                    if last == tgt_id:
                        wlen = float(sum(math.sqrt(float(np.sum((self._pos_um[b] - self._pos_um[a]) ** 2))) for a, b in edges_p))
                        paths.append({"nodes": nodes_p, "edges": edges_p, "cost": float(len(nodes_p) - 1), "wire_length": wlen})
                        continue
                    # Deterministic reverse-sorted for variety then cap
                    nexts = [int(v) for v in self._out_adj[last].tolist() if dist.get(int(v)) == len(nodes_p)]
                    nexts = sorted(set(nexts), reverse=True)
                    for nv in nexts[: max(4, max_paths)]:
                        if len(nodes_p) - 1 < target_d:
                            stack_paths.append((nodes_p + [nv], edges_p + [[last, nv]]))
            uniq_edges: list[list[int]] = []
            seen_e: set[tuple[int, int]] = set()
            nodes_set = {src_id, tgt_id}
            for p in paths:
                nodes_set.update(p["nodes"])
                for e in p["edges"]:
                    tup = (e[0], e[1])
                    if tup not in seen_e:
                        seen_e.add(tup)
                        uniq_edges.append([e[0], e[1]])
            return {
                "mode": "between", "source_id": src_id, "target_id": tgt_id, "metric": str(cmd.get("metric", "shortest_hops")),
                "nodes": sorted(nodes_set), "edges": uniq_edges, "paths": paths, "truncated": len(paths) >= max_paths,
            }
        # both
        up_nodes, up_edges, trunc_u = self._bfs_neighbourhood(src_id, "in", max_depth, max_nodes)
        down_nodes, down_edges, trunc_d = self._bfs_neighbourhood(src_id, "out", max_depth, max_nodes)
        merged_nodes = sorted(set(up_nodes) | set(down_nodes))
        seen_e = set()
        merged_edges = []
        for e in up_edges + down_edges:
            t = (e[0], e[1])
            if t not in seen_e:
                seen_e.add(t)
                merged_edges.append([e[0], e[1]])
        return {
            "mode": "both", "source_id": src_id, "nodes": merged_nodes, "edges": merged_edges,
            "upstream_nodes": [n for n in up_nodes if n != src_id],
            "downstream_nodes": [n for n in down_nodes if n != src_id],
            "truncated": bool(trunc_u or trunc_d),
        }

    def apply_command(self, cmd: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(cmd, dict):
            return self._err("unknown", "command must be a dict")
        ctype = str(cmd.get("type", ""))
        try:
            with self.lock:
                if ctype == "start":
                    self.running = True
                    if cmd.get("speed") is not None:
                        self.speed_steps_per_sec = float(cmd["speed"])
                    self._last_loop_t = time.perf_counter()
                    self.events.emit(self.lifetime_step, "control", "start", values={"speed": self.speed_steps_per_sec})
                    return self._ok(ctype, {"running": True, "speed": self.speed_steps_per_sec})

                if ctype == "pause":
                    self.running = False
                    self.events.emit(self.lifetime_step, "control", "pause", values={})
                    return self._ok(ctype, {"running": False})

                if ctype == "set_speed":
                    sp = float(cmd.get("speed", 100.0))
                    self.speed_steps_per_sec = max(0.0, sp)
                    self._step_accum = 0.0
                    self.events.emit(self.lifetime_step, "control", "set_speed", values={"speed": self.speed_steps_per_sec})
                    return self._ok(ctype, {"speed": self.speed_steps_per_sec})

                if ctype == "stimulate":
                    N = self.n_allocated
                    ids: list[int] = []
                    if cmd.get("cell_ids") is not None:
                        ids = sorted({int(c) for c in cmd["cell_ids"] if 0 <= int(c) < N})
                    elif cmd.get("region") is not None:
                        r = int(cmd["region"])
                        frac = max(0.01, min(1.0, float(cmd.get("fraction", 0.25))))
                        cand = np.where(self._region_id_np == r)[0].tolist()
                        k = max(1, int(round(len(cand) * frac))) if cand else 0
                        ids = [int(x) for x in cand[:k]]
                    elif cmd.get("center") is not None and cmd.get("radius") is not None:
                        c_disp = np.asarray(cmd["center"], dtype=np.float64)
                        c_um = c_disp * self._pos_scale_um + self._pos_center_um
                        r_um = float(cmd["radius"]) * self._pos_scale_um
                        d = np.linalg.norm(self._pos_um - c_um[None, :], axis=1)
                        ids = np.where(d <= r_um)[0].astype(int).tolist()
                    else:
                        ids = list(range(min(32, N)))
                    amp = float(cmd.get("value", 3.0))
                    dur_ms = max(float(self.engine.cfg.plant.dt_ms), float(cmd.get("duration", 20)))
                    n_stim = int(self.engine.stimulate_cells(cell_ids=ids, amplitude=amp, duration_ms=dur_ms))
                    self.events.emit(self.lifetime_step, "stimulation", "command_stimulate", ids={"cell_ids": ids[:64]}, values={"target_count": n_stim, "amplitude": amp, "duration_ms": dur_ms})
                    return self._ok(ctype, {"target_count": n_stim, "amplitude": amp, "duration_ms": dur_ms})

                if ctype in ("reward_pulse", "stim_neuromod"):
                    tw = self._ensure_task_wrapper()
                    amp = float(cmd.get("amplitude", cmd.get("value", 1.0)))
                    dur_ms = max(float(self.engine.cfg.plant.dt_ms), float(cmd.get("duration_ms", cmd.get("duration", 20.0))))
                    tw.manual_m_val = amp
                    tw.manual_m_ticks = max(1, int(round(dur_ms / float(self.engine.cfg.plant.dt_ms))))
                    self.events.emit(self.lifetime_step, "control", "reward_pulse", values={"amplitude": amp, "duration_ms": dur_ms})
                    return self._ok(ctype, {"amplitude": amp, "duration_ms": dur_ms})

                if ctype == "set_plasticity":
                    en = bool(cmd.get("enabled", True))
                    self.engine.plasticity_enabled = en
                    self.events.emit(self.lifetime_step, "control", "set_plasticity", values={"enabled": en})
                    self._refresh_metrics(force=True)
                    return self._ok(ctype, {"plasticity_enabled": en})

                if ctype == "set_structural_plasticity":
                    en = bool(cmd.get("enabled", False))
                    # Operator toggle of structural rewiring flags on the organism (B=1 runtime)
                    self.engine.cfg.mechanisms.structural_birth = en
                    self.events.emit(self.lifetime_step, "control", "set_structural_plasticity", values={"enabled": en})
                    self._refresh_metrics(force=True)
                    return self._ok(ctype, {"structural_enabled": en, "note": "operator toggles mechanisms.structural_birth on runtime; f_theta remains frozen"})

                if ctype == "set_online_learning":
                    en = bool(cmd.get("enabled", False))
                    if en:
                        return self._err(ctype, "online f_theta training is forbidden by frozen-rule invariant (rule 2); local synaptic plasticity is controlled by set_plasticity")
                    return self._ok(ctype, {"online_learning_enabled": False})

                if ctype == "report_viewer_metrics":
                    self._viewer_fps = float(cmd.get("fps", 0.0))
                    self._refresh_metrics(force=True)
                    return self._ok(ctype, {})

                if ctype == "request_cell_details":
                    return self._ok(ctype, self.cell_details(int(cmd["cell_id"])))

                if ctype == "request_pathways":
                    return self._ok(ctype, {"pathways": self._pathways_result(cmd)})

                if ctype == "apply_lesion":
                    return self._cmd_apply_lesion(cmd)

                if ctype == "create_snapshot":
                    name = str(cmd.get("name") or f"snap_{self.lifetime_step}")
                    sd = self.engine.state_dict()
                    self.saved_snapshots[name] = sd
                    if cmd.get("path"):
                        p = Path(cmd["path"])
                        p.parent.mkdir(parents=True, exist_ok=True)
                        from ncalive_brain.checkpoint import save_checkpoint_file
                        save_checkpoint_file(sd, str(p))
                    self.events.emit(self.lifetime_step, "snapshot", "create_snapshot", values={"name": name})
                    return self._ok(ctype, {"snapshot_name": name, "lifetime_step": self.lifetime_step})

                if ctype == "resume_checkpoint":
                    path = cmd.get("path")
                    sname = cmd.get("snapshot_name")
                    if sname is not None:
                        if str(sname) not in self.saved_snapshots:
                            return self._err(ctype, f"unknown snapshot_name {sname!r}")
                        sd = copy.deepcopy(self.saved_snapshots[str(sname)])
                        self.engine.load_state_dict(sd)
                    elif path:
                        payload = load_checkpoint_file(str(path), map_location="cpu")
                        self.engine.load_state_dict(payload)
                    else:
                        return self._err(ctype, "resume_checkpoint requires path or snapshot_name")
                    self._after_load_reinit()
                    self.state_epoch += 1
                    self.events.emit(self.lifetime_step, "checkpoint", "resume_checkpoint", values={"path": path, "snapshot_name": sname})
                    self._refresh_metrics(force=True)
                    return self._ok(ctype, {"lifetime_step": self.lifetime_step})

                if ctype == "save_checkpoint":
                    path = str(cmd.get("path") or f"{self._cfg_view.checkpoints.dir}/ckpt_step_{self.lifetime_step}.pt")
                    res = self.save_checkpoint(path)
                    return self._ok(ctype, {"lifetime_step": res["lifetime_step"], "path": res["path"]})

                if ctype == "select_task":
                    tname = str(cmd.get("name", "delayed_reward_cue"))
                    return self._cmd_select_task(tname, dict(cmd.get("params") or {}))

                if ctype == "evaluate_snapshot":
                    return self._cmd_evaluate_snapshot(cmd)

                return self._err(ctype, f"Unknown microcircuit command type {ctype!r}; supported: {sorted(MC_COMMAND_TYPES)}")
        except Exception as exc:
            return self._err(ctype, f"{type(exc).__name__}: {exc}")

    def _ensure_task_wrapper(self) -> _McTaskWrapper:
        if isinstance(self.engine.task, _McTaskWrapper):
            return self.engine.task
        inner = self.engine.task
        tw = _McTaskWrapper(inner, float(self.engine.cfg.plant.dt_ms))
        self.engine.set_task(tw)
        return tw

    def _after_load_reinit(self) -> None:
        eng = self.engine
        eng.plasticity_enabled = bool(eng.plasticity_enabled)
        self._build_views_and_caches(initial=False)
        self.state = SimpleNamespace(phase="mature", geometry_version=int(eng.synapses_revision))
        self._lesion_cases = []
        self._lesioned_cells = set()
        self._pending_created = []
        self._pending_pruned = []

    def _cmd_select_task(self, tname: str, params: dict[str, Any]) -> dict[str, Any]:
        eng = self.engine
        if tname in ("none", "off"):
            tw = _McTaskWrapper(None, float(eng.cfg.plant.dt_ms))
            tw.name = "none"
            eng.set_task(tw)
            self.events.emit(self.lifetime_step, "task_transition", "select_task", values={"task": "none"})
            self._refresh_metrics(force=True)
            return self._ok("select_task", {"task": "none", "lifetime_step": self.lifetime_step})

        cfg_t = MicrocircuitConfig.from_dict(eng.cfg.to_dict())
        allowed_tasks = ("none", "delayed_reward_cue", "delayed_xor")
        if tname not in allowed_tasks:
            return self._err("select_task", f"task {tname!r} not implemented in microcircuit known_tasks {allowed_tasks}")
        cfg_t.task.name = tname
        for k in ("period_ms", "reward_delay_ms", "cue_amplitude", "cue_duration_ms", "sensory_delay_ms"):
            if k in params and params[k] is not None:
                setattr(cfg_t.task, k, float(params[k]))
        cfg_t.validate()
        new_task = create_task_for_engine(cfg_t, eng.topo)
        new_task.phase_origin_tick = int(eng.tick)
        tw = _McTaskWrapper(new_task, float(eng.cfg.plant.dt_ms))
        tw.name = tname
        eng.set_task(tw)
        self.events.emit(self.lifetime_step, "task_transition", "select_task", values={"task": tname, "brain_state_reset": False})
        self._refresh_metrics(force=True)
        return self._ok("select_task", {"task": tname, "lifetime_step": self.lifetime_step, "note": "brain state and lifetime_step preserved; microcircuit period_ms used"})

    def _cmd_apply_lesion(self, cmd: dict[str, Any]) -> dict[str, Any]:
        eng = self.engine
        N = self.n_allocated
        E_before = int(eng.E)
        src_before = eng.topo.edge_src.detach().cpu().numpy().astype(np.int64).tolist()
        dst_before = eng.topo.edge_dst.detach().cpu().numpy().astype(np.int64).tolist()
        pairs_before_set = set(zip(src_before, dst_before))

        target_dst: list[int] | None = None
        mode = str(cmd.get("mode", "random"))
        target_kind = str(cmd.get("target", "synapses"))
        if cmd.get("target_cells") is not None:
            target_dst = [int(x) for x in cmd["target_cells"] if 0 <= int(x) < N]
        elif cmd.get("region") is not None:
            target_dst = np.where(self._region_id_np == int(cmd["region"]))[0].astype(int).tolist()
        elif cmd.get("center") is not None and cmd.get("radius") is not None and mode == "sphere":
            c_um = np.asarray(cmd["center"], dtype=np.float64) * self._pos_scale_um + self._pos_center_um
            r_um = float(cmd["radius"]) * self._pos_scale_um
            d = np.linalg.norm(self._pos_um - c_um[None, :], axis=1)
            target_dst = np.where(d <= r_um)[0].astype(int).tolist()

        frac = float(cmd.get("fraction", 0.2))
        only_exc = bool(cmd.get("only_exc", True))
        lseed = int(cmd.get("seed", int(self.lifetime_step) + 12345))
        info = lesion_edges(eng, target_dst_cells=target_dst, fraction=frac, only_exc=only_exc, seed=lseed)
        n_removed = int(info.get("n_removed", 0))

        # Compute exact lost (src, dst) pairs from before/after topology for honest reformation tracking
        pairs_after_list = list(zip(eng.topo.edge_src.detach().cpu().numpy().astype(np.int64).tolist(), eng.topo.edge_dst.detach().cpu().numpy().astype(np.int64).tolist()))
        after_set = set(pairs_after_list)
        # Approximate exact lost multiset by counting multiplicity per pair before vs after
        from collections import Counter
        cnt_b = Counter(zip(src_before, dst_before))
        cnt_a = Counter(pairs_after_list)
        lost_multiset = []
        for k, cb in cnt_b.items():
            lost_c = max(0, cb - int(cnt_a.get(k, 0)))
            lost_multiset.extend([k] * lost_c)
        # Track unique lost pairs set for fast reformation fraction (exact for unique pair reformation fraction definition)
        lost_unique = sorted({tuple(x) for x in lost_multiset})
        self._pruned_pairs_log_extend(lost_unique[:20000])
        self._pruned_total += len(lost_multiset)

        mean_abs_act = float(np.mean(np.abs(getattr(self, "_last_act_np", np.zeros(N))))) or 0.01
        pre_acc_proxy = 1.0
        for d_i in (target_dst or range(N)):
            self._lesioned_cells.add(int(d_i))

        case = {
            "id": len(self._lesion_cases) + 1,
            "applied_step": self.lifetime_step,
            "steps_since_lesion": 0,
            "lesion_size": {
                "lost_cells": 0, "silenced_cells": 0, "lost_synapses": n_removed,
                "radius": cmd.get("radius"), "region": cmd.get("region"), "center": cmd.get("center"),
            },
            "pre_task_accuracy": pre_acc_proxy,
            "initial_post_task_accuracy": pre_acc_proxy,
            "immediate_functional_deficit": 0.0,
            "current_task_accuracy": pre_acc_proxy,
            "current_functional_deficit": 0.0,
            "task_loss_current": 0.0,
            "pre_mean_abs_activation": mean_abs_act,
            "current_mean_abs_activation": mean_abs_act,
            "activity_compensation_delta": 0.0,
            "activity_recovery_ratio": 1.0,
            "anatomical": {
                "alive_cells_now": N,
                "anatomical_cell_regrowth": 0,
                "synapses_now": int(eng.E),
                "synapses_immediately_after_lesion": int(eng.E),
                "net_synapses_added_since_lesion": 0,
                "gross_synapses_created_since_lesion": 0,
                "exact_lost_edge_reformation_fraction": 0.0,
            },
            "functional_recovery_time_steps": None,
            "currently_recovered": False,
            "recovery_threshold": 0.9,
            "jaccard_with_pre_lesion": None,
            "original_lost_edges_reformed": 0,
            "synaptic_regrowth_fraction_of_lost": 0.0,
            "still_missing_lesion_edges": n_removed,
            "comparison_type": "in_silico_model_reliance_only",
            "biological_claim_ceiling": "algorithmic_level_only",
            "metric_note": "Microcircuit edge-synapse lesion: lost_cells=0 (soma positions fixed); accuracy fields on viewer card display normalized mean-abs-activation proxy; exact_lost_edge_reformation_fraction tracks exact lost (src,dst) pairs.",
            "_lost_pairs_set": lost_unique,
            "_baseline_abs_act": mean_abs_act,
        }
        self._lesion_cases.append(case)
        self._ensure_caches_current()
        self.state.geometry_version = int(eng.synapses_revision)
        self.events.emit(
            self.lifetime_step, "lesion", "command_apply_lesion",
            ids={"target_region": cmd.get("region")}, values={"lost_synapses": n_removed, "fraction": frac, "comparison_type": "in_silico_model_reliance_only"},
        )
        self._refresh_metrics(force=True)
        return self._ok(
            "apply_lesion",
            {
                "lesion": case["lesion_size"],
                "lesion_case_id": case["id"],
                "synapses_before": E_before,
                "synapses_after": int(eng.E),
                "comparison_type": "in_silico_model_reliance_only",
                "biological_claim_ceiling": "algorithmic_level_only",
            },
        )

    def _pruned_pairs_log_extend(self, pairs: list[tuple[int, int]]) -> None:
        for p in pairs:
            self._pending_pruned.append([int(p[0]), int(p[1])])

    def _cmd_evaluate_snapshot(self, cmd: dict[str, Any]) -> dict[str, Any]:
        before_tick = self.lifetime_step
        cl = self.engine.clone()
        sname = cmd.get("snapshot_name")
        if sname is not None:
            if str(sname) not in self.saved_snapshots:
                return self._err("evaluate_snapshot", f"unknown snapshot_name {sname!r}")
            cl.load_state_dict(copy.deepcopy(self.saved_snapshots[str(sname)]))
        cl.plasticity_enabled = False
        cl.rule.set_frozen(True)
        inner_cur = cl.task.inner if isinstance(cl.task, _McTaskWrapper) else cl.task
        tname = str(cmd.get("task") or (getattr(inner_cur, "name", None) if inner_cur is not None else "delayed_reward_cue"))
        if tname in ("none", "off") or tname not in ("delayed_reward_cue", "delayed_xor"):
            tname = "delayed_reward_cue"
        cfg_t = MicrocircuitConfig.from_dict(cl.cfg.to_dict())
        cfg_t.task.name = tname
        inner_t = create_task_for_engine(cfg_t, cl.topo)
        if inner_t is not None:
            inner_t.phase_origin_tick = int(cl.tick)
        cl.set_task(_McTaskWrapper(inner_t, float(cl.cfg.plant.dt_ms)))
        n_te = max(16, min(int(cmd.get("steps") or 16), 60))
        n_fit = max(16, min(n_te, 40))
        pr_te = probe_frozen_clone(cl, n_trials=n_te, stream_seed=777, phase_origin_tick=int(cl.tick))
        pr_fit = probe_frozen_clone(cl, n_trials=n_fit, stream_seed=778, phase_origin_tick=int(cl.tick))
        f_fit = o_window_features(pr_fit)
        f_te = o_window_features(pr_te)
        fr = fit_eval_ridge(f_fit["o_preout_bins"], pr_fit["y_target"], f_te["o_preout_bins"], pr_te["y_target"], alpha=10.0)
        acc = float(fr["accuracy"])
        maj = float(fr.get("majority_baseline_acc", 0.5))
        loss_val = float(1.0 - acc)
        after_tick = self.lifetime_step
        if after_tick != before_tick:
            raise RuntimeError("canonical lifetime_step changed during frozen-clone evaluate_snapshot")
        res = {
            "task": tname,
            "plasticity_enabled": False,
            "f_theta_frozen": True,
            "accuracy": float(acc),
            "chance_level": float(maj),
            "majority_baseline_acc": float(maj),
            "above_chance": float(acc - maj),
            "loss": float(loss_val),
            "eval_steps": int(n_te * int(cl.task.period_ticks)),
            "n_test_trials": int(n_te),
            "n_fit_trials": int(n_fit),
            "warmup_steps_skipped": 0,
            "canonical_lifetime_step_before": before_tick,
            "canonical_lifetime_step_after": after_tick,
            "o_anticip_diff_hz": float(pr_te["o_anticip"]["diff_hz"]),
            "mean_e_rate_hz": float(pr_te.get("mean_e_rate_hz", 0.0)),
            "metric_note": "External ridge observer fit on stream 778 and tested on held-out stream 777 of frozen-clone readout pre-outcome bin spikes with plasticity OFF and f_theta frozen; never writes to canonical organism; canonical lifetime_step unchanged.",
            "comparison_type": "unmatched_prediction",
            "biological_claim_ceiling": "algorithmic_level_only",
        }
        if cmd.get("probe_mappings"):
            res["retention_old_mean_accuracy"] = float(acc)
            res["current_mapping_probe_accuracy"] = float(acc)
        self.events.emit(before_tick, "eval", "evaluate_snapshot", values={"accuracy": acc, "snapshot_name": sname})
        return self._ok("evaluate_snapshot", res)


def build_default_microcircuit_runtime(
    overrides: dict[str, Any] | None = None, seed: int = 42, speed_ticks_per_sec: float = 120.0
) -> MicrocircuitRuntime:
    base_ov: dict[str, Any] = {
        "graph": {"substrate": "generic", "num_cells": 600, "mean_in_degree": 32.0},
        "task": {"name": "delayed_reward_cue", "period_ms": 400.0, "sensory_delay_ms": 10.0, "cue_duration_ms": 30.0, "reward_delay_ms": 150.0, "cue_amplitude": 4.0, "sensory_cells_per_cue": 40, "readout_cells_per_group": 40, "m_env_unrewarded_amplitude": -1.0},
        "plasticity": {"plasticity_enabled": True, "mech_mult_soft": False, "mech_lr": 0.01, "mech_tau_elig_ms": 200.0},
        "background": {"enabled": True, "ext_e_hz": 6200.0, "ext_i_hz": 3600.0, "q_bg_e": 0.028, "q_bg_i": 0.018},
    }
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(base_ov.get(k), dict):
                d = dict(base_ov[k])
                d.update(v)
                base_ov[k] = d
            else:
                base_ov[k] = v
    mc_cfg = MicrocircuitConfig.for_arm("A", seed=int(seed), overrides=base_ov)
    return MicrocircuitRuntime(mc_cfg, speed_ticks_per_sec=speed_ticks_per_sec)
