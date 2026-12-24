"""FastAPI / WebSocket runtime API and simulation worker service.

Simulation and viewer are separate: this module owns an HTTP/WS service and a
background simulation worker thread calling BrainRuntime's public interface.
Core simulation modules never import this module or any viewer code.

Responsiveness design:
- All state-mutating commands, checkpoints, snapshot serialization, and diagnostic
  evaluations run in worker threads via asyncio.to_thread so the asyncio event loop
  never blocks on slow simulation or file I/O.
- The simulation thread advances at most bounded time slices (simulation_tick_wall_clock)
  and releases the runtime RLock between slices, allowing viewer requests to interleave.
- WebSocket uses one sender task per client (no interleaved concurrent socket writes)
  and sends full sync snapshots + compact deltas + events (never hidden channels per frame).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ncalive_brain.checkpoint import code_version
from ncalive_brain.devices import report_devices
from ncalive_brain.runtime import COMMAND_SCHEMAS, BrainRuntime

MC_WS_EXTRA_TYPES = {"reward_pulse", "stim_neuromod"}


class SimulationService:
    def __init__(self, rt: BrainRuntime):
        self.rt = rt
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.devices_info = report_devices(rt.cfg)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="ncalive-brain-sim", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        with contextlib.suppress(Exception):
            self.rt.events.close()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                done = self.rt.simulation_tick_wall_clock()
            except Exception as exc:  # never die silently; record numerical/runtime warning
                with self.rt.lock:
                    self.rt.running = False
                    self.rt.events.emit(
                        self.rt.lifetime_step,
                        "numerical_warning",
                        "worker_exception",
                        values={"error": str(exc)},
                    )
                done = 0
            time.sleep(0.004 if done > 0 else 0.015)


def create_app(
    runtime: BrainRuntime | None = None,
    config: Any = None,
    viewer_dist: str | Path | None = None,
    start_worker: bool = True,
) -> FastAPI:
    rt = runtime if runtime is not None else BrainRuntime(config)
    service = SimulationService(rt)
    dist_path = Path(viewer_dist) if viewer_dist is not None else Path(__file__).resolve().parent.parent / "viewer" / "dist"

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker:
            service.start()
        yield
        service.stop()

    app = FastAPI(title="NCAlive Brain Runtime API", version="0.1.0", lifespan=lifespan)
    app.state.runtime = rt
    app.state.service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    async def run_cmd(cmd: dict[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(rt.apply_command, cmd)

    # ------------------------------------------------------------------ HTTP API

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, "step": rt.lifetime_step, "phase": rt.state.phase}

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        def _collect() -> dict[str, Any]:
            with rt.lock:
                metrics = dict(rt.metrics.latest)
                step = rt.lifetime_step
                phase = rt.state.phase
                running = rt.running
                cfg_dict = rt.cfg.to_dict()
                snaps = sorted(rt.saved_snapshots.keys())
            return {
                "ok": True,
                "step": step,
                "phase": phase,
                "running": running,
                "metrics": metrics,
                "config": cfg_dict,
                "code_version": code_version(),
                "viewer_dist_exists": dist_path.exists(),
                "saved_snapshots": snaps,
            }

        return await asyncio.to_thread(_collect)

    @app.get("/api/devices")
    async def devices() -> dict[str, Any]:
        return service.devices_info

    @app.get("/api/snapshot")
    async def get_snapshot(
        synapses: bool = True,
        max_edges: int = 20000,
        since_seq: int = 0,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            rt.snapshot_message,
            include_positions=True,
            include_synapses=synapses,
            max_edges=max(1, min(int(max_edges), 200000)),
            since_event_seq=max(0, int(since_seq)),
        )

    @app.get("/api/synapses")
    async def get_synapses(
        max_edges: int = 20000,
        region_ids: str | None = None,
        src_region: int | None = None,
        dst_region: int | None = None,
        min_abs_weight: float = 0.0,
        min_activity: float = 0.0,
        min_degree: float = 0.0,
    ) -> dict[str, Any]:
        rids = None
        if region_ids:
            try:
                parsed = json.loads(region_ids)
                rids = [int(x) for x in parsed] if isinstance(parsed, list) else None
            except Exception:
                rids = [int(x) for x in region_ids.split(",") if x.strip()]
        return await asyncio.to_thread(
            rt.list_synapses,
            max_edges=max(1, min(int(max_edges), 200000)),
            region_ids=rids,
            src_region=src_region,
            dst_region=dst_region,
            min_abs_weight=float(min_abs_weight),
            min_activity=float(min_activity),
            min_degree=float(min_degree),
        )

    @app.get("/api/bundles")
    async def get_bundles() -> dict[str, Any]:
        return await asyncio.to_thread(rt.region_bundles)

    @app.get("/api/geometry_edges")
    async def get_geometry_edges(max_edges: int = 10000) -> dict[str, Any]:
        if getattr(rt, "engine_kind", "legacy") != "legacy" and hasattr(rt, "geometry_edges_message"):
            return await asyncio.to_thread(rt.geometry_edges_message, max(1, min(int(max_edges), 200000)))

        def _q() -> dict[str, Any]:
            with rt.lock:
                rt.spatial.rebuild_if_needed(
                    rt.state.cells.position[: rt.n_allocated].detach().cpu().numpy(),
                    rt.state.cells.alive[: rt.n_allocated].detach().cpu().numpy(),
                    rt.state.geometry_version,
                )
                s, d, _ = rt.spatial.query_radius_pairs(
                    radius=rt.cfg.geometry.geometric_radius,
                    max_neighbors=rt.cfg.geometry.max_geometric_neighbors,
                )
                total = int(len(s))
                cap = max(1, min(int(max_edges), 200000))
                if total > cap:
                    step_idx = (total // cap)
                    idx = list(range(0, total, step_idx))[:cap]
                    pairs = [[int(s[i]), int(d[i])] for i in idx]
                    sampled = True
                else:
                    pairs = [[int(a), int(b)] for a, b in zip(s.tolist(), d.tolist())]
                    sampled = False
                return {
                    "edges": pairs,
                    "total_geometric_edges": total,
                    "sampled": sampled,
                    "geometry_version": rt.state.geometry_version,
                }

        return await asyncio.to_thread(_q)

    @app.get("/api/regions")
    async def get_regions() -> dict[str, Any]:
        b = await asyncio.to_thread(rt.region_bundles)
        return {"region_names": b["region_names"], "centroids": b["centroids"]}

    @app.get("/api/cell/{cell_id}")
    async def get_cell(cell_id: int) -> Any:
        try:
            return await asyncio.to_thread(rt.cell_details, int(cell_id))
        except ValueError as e:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})

    @app.post("/api/cell_details")
    async def post_cell_details(payload: dict[str, Any] = Body(...)) -> Any:
        ids = payload.get("cell_ids", [])
        if not isinstance(ids, list) or len(ids) > 200:
            return JSONResponse(status_code=400, content={"ok": False, "error": "cell_ids must be a list of at most 200 ids"})
        try:
            out = []
            for cid in ids:
                out.append(await asyncio.to_thread(rt.cell_details, int(cid)))
            return {"cells": out}
        except (ValueError, TypeError) as e:
            return JSONResponse(status_code=400, content={"ok": False, "error": str(e)})

    @app.post("/api/pathways")
    async def post_pathways(payload: dict[str, Any] = Body(...)) -> Any:
        cmd = dict(payload)
        cmd["type"] = "request_pathways"
        res = await run_cmd(cmd)
        if not res["ok"]:
            return JSONResponse(status_code=400, content=res)
        return res["result"]["pathways"]

    @app.get("/api/events")
    async def get_events(
        since_seq: int = 0,
        types: str | None = None,
        causes: str | None = None,
        limit: int = 500,
        cell_id: int | None = None,
    ) -> dict[str, Any]:
        t_list = [t for t in types.split(",") if t] if types else None
        c_list = [c for c in causes.split(",") if c] if causes else None

        def _q() -> list:
            return rt.events.query(
                since_seq=max(0, since_seq), types=t_list, causes=c_list, limit=max(1, min(limit, 10000)), cell_id=cell_id
            )

        evs = await asyncio.to_thread(_q)
        return {"events": evs, "latest_event_seq": rt.events.seq_counter}

    @app.post("/api/command")
    async def post_command(cmd: dict[str, Any] = Body(...)) -> Any:
        res = await run_cmd(cmd)
        if not res["ok"]:
            return JSONResponse(status_code=400, content=res)
        return res

    @app.post("/api/checkpoint")
    async def post_checkpoint(payload: dict[str, Any] = Body(default={})) -> Any:
        path = payload.get("path")
        name = payload.get("name")
        if path is not None and (not isinstance(path, str) or not path):
            return JSONResponse(status_code=400, content={"ok": False, "error": "path must be a non-empty string"})
        if path is None:
            label = str(name) if name else f"step_{rt.lifetime_step}"
            label = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in label)
            path = str(Path(rt.cfg.checkpoints.dir) / f"{label}.pt")
        res = await asyncio.to_thread(rt.save_checkpoint, path)
        return res

    @app.post("/api/resume")
    async def post_resume(payload: dict[str, Any] = Body(...)) -> Any:
        cmd: dict[str, Any] = {"type": "resume_checkpoint"}
        if "path" in payload:
            cmd["path"] = payload["path"]
        if "snapshot_name" in payload:
            cmd["snapshot_name"] = payload["snapshot_name"]
        return await post_command(cmd)

    @app.post("/api/snapshot")
    async def post_snapshot(payload: dict[str, Any] = Body(default={})) -> Any:
        cmd: dict[str, Any] = {"type": "create_snapshot"}
        for k in ("name", "path"):
            if k in payload:
                cmd[k] = payload[k]
        return await post_command(cmd)

    @app.post("/api/evaluate")
    async def post_evaluate(payload: dict[str, Any] = Body(default={})) -> Any:
        cmd: dict[str, Any] = {"type": "evaluate_snapshot"}
        mapping = {
            "snapshot_name": "snapshot_name",
            "steps": "steps",
            "task": "task",
            "seed": "seed",
            "probe_mappings": "probe_mappings",
        }
        for src, dst in mapping.items():
            if src in payload:
                cmd[dst] = payload[src]
        res = await run_cmd(cmd)
        if not res["ok"]:
            return JSONResponse(status_code=400, content=res)
        return res["result"]

    # ------------------------------------------------------------------ WebSocket

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        await ws.accept()
        outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        state = {
            "last_seq": 0,
            "last_geo": -1,
            "last_epoch": -1,
            "last_syn_rev": -1,
            "last_step": -1,
            "last_sent_wall": 0.0,
            "want_full": True,
            "closed": False,
        }

        async def put_out(msg: dict[str, Any]) -> None:
            try:
                outbox.put_nowait(msg)
            except asyncio.QueueFull:
                # Drop oldest queued message (never block runtime or starve command replies)
                with contextlib.suppress(asyncio.QueueEmpty):
                    outbox.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    outbox.put_nowait(msg)

        async def reader() -> None:
            try:
                while True:
                    raw = await ws.receive_text()
                    try:
                        data = json.loads(raw)
                    except Exception:
                        await put_out({"type": "command_result", "ok": False, "error": "Invalid JSON message"})
                        continue
                    if not isinstance(data, dict):
                        await put_out({"type": "command_result", "ok": False, "error": "Message must be an object"})
                        continue
                    mtype = data.get("type")
                    req_id = data.get("request_id")
                    if mtype == "ping":
                        await put_out({"type": "pong", "step": rt.lifetime_step, "request_id": req_id})  # scalar read
                        continue
                    if mtype == "get_snapshot":
                        state["want_full"] = True
                        continue
                    if mtype == "command" and isinstance(data.get("command"), dict):
                        cmd = dict(data["command"])
                    elif isinstance(mtype, str) and (
                        mtype in COMMAND_SCHEMAS
                        or (getattr(rt, "engine_kind", "legacy") != "legacy" and mtype in MC_WS_EXTRA_TYPES)
                    ):
                        cmd = {k: v for k, v in data.items() if k not in ("request_id",)}
                    else:
                        await put_out({"type": "command_result", "ok": False, "error": f"Unknown WS message type {mtype!r}", "request_id": req_id})
                        continue
                    res = await run_cmd(cmd)
                    res_msg = dict(res)
                    res_msg["type"] = "command_result"
                    if req_id is not None:
                        res_msg["request_id"] = req_id
                    if res.get("command") == "resume_checkpoint" and res.get("ok"):
                        state["want_full"] = True
                    if res.get("command") in ("create_snapshot", "select_task") and res.get("ok"):
                        state["want_full"] = True
                    await put_out(res_msg)
            except WebSocketDisconnect:
                state["closed"] = True
            except Exception:
                state["closed"] = True

        async def sender() -> None:
            last_heartbeat = 0.0
            try:
                while not state["closed"]:
                    # 1. Flush immediate replies (command results, pongs)
                    while not outbox.empty():
                        msg = outbox.get_nowait()
                        await ws.send_text(json.dumps(msg, separators=(",", ":")))

                    # 2. Sync snapshots on demand or state discontinuity
                    # Atomic scalar attribute reads (no lock acquisition on event loop)
                    cur_step = rt.lifetime_step
                    need_snap = state["want_full"] or (cur_step < state["last_step"])
                    cur_epoch = rt.state_epoch
                    cur_geo = rt.state.geometry_version
                    if cur_epoch != state["last_epoch"] and state["last_epoch"] != -1:
                        need_snap = True
                    if cur_geo != state["last_geo"] and state["last_geo"] != -1:
                        need_snap = True

                    now = time.perf_counter()
                    if need_snap:
                        snap = await asyncio.to_thread(
                            rt.snapshot_message,
                            include_positions=True,
                            include_synapses=True,
                            max_edges=20000,
                            since_event_seq=state["last_seq"],
                            event_limit=1000,
                        )
                        await ws.send_text(json.dumps(snap, separators=(",", ":")))
                        state["last_seq"] = snap["latest_event_seq"]
                        state["last_geo"] = snap["geometry_version"]
                        state["last_epoch"] = snap["state_epoch"]
                        state["last_syn_rev"] = snap["synapses_revision"]
                        state["last_step"] = snap["step"]
                        state["last_sent_wall"] = now
                        state["want_full"] = False
                        last_heartbeat = now
                    else:
                        # 3. Compact deltas at up to ~15 Hz when running or events/metrics changed
                        if now - state["last_sent_wall"] >= 0.066:
                            delta = await asyncio.to_thread(
                                rt.delta_message,
                                since_event_seq=state["last_seq"],
                                event_limit=300,
                                include_activation=True,
                            )
                            changed = (
                                delta["step"] != state["last_step"]
                                or len(delta["events"]) > 0
                                or delta["synapses_revision"] != state["last_syn_rev"]
                                or (now - last_heartbeat) > 1.0
                            )
                            if changed or (now - last_heartbeat) > 1.0:
                                await ws.send_text(json.dumps(delta, separators=(",", ":")))
                                state["last_step"] = delta["step"]
                                state["last_syn_rev"] = delta["synapses_revision"]
                                state["last_geo"] = delta["geometry_version"]
                                state["last_seq"] = delta["latest_event_seq"]
                                state["last_sent_wall"] = now
                                last_heartbeat = now
                            else:
                                # advance seq consumption without losing unsent events (we queried them already)
                                state["last_seq"] = max(state["last_seq"], delta["latest_event_seq"])
                    await asyncio.sleep(0.02)
            except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
                state["closed"] = True

        t_read = asyncio.create_task(reader())
        t_send = asyncio.create_task(sender())
        try:
            await asyncio.wait({t_read, t_send}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            pass
        finally:
            state["closed"] = True
            t_read.cancel()
            t_send.cancel()
            await asyncio.gather(t_read, t_send, return_exceptions=True)
            with contextlib.suppress(Exception):
                await ws.close()

    # ------------------------------------------------------------------ static viewer

    if dist_path.exists():
        assets = dist_path / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")
        index_file = dist_path / "index.html"

        @app.get("/")
        async def index() -> Any:
            return FileResponse(str(index_file))

        @app.get("/{full_path:path}")
        async def spa_fallback(full_path: str) -> Any:
            candidate = dist_path / full_path
            if full_path and candidate.exists() and candidate.is_file() and candidate.resolve().is_relative_to(dist_path.resolve()):
                return FileResponse(str(candidate))
            return FileResponse(str(index_file))

    else:

        @app.get("/")
        async def no_viewer() -> dict[str, Any]:
            return {
                "message": "NCAlive Brain API is running. Build the viewer with `cd viewer && npm install && npm run build`, then restart (or use `npm run dev` with API proxy).",
                "api_docs": "/docs",
            }

    return app
