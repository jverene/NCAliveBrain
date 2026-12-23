"""Command-line entry point (`ncalive-brain` console script or `python -m ncalive_brain.cli`)."""

from __future__ import annotations

import argparse
import json
import runpy
import sys
from pathlib import Path
from typing import Any

from ncalive_brain.config import apply_overrides, load_config, parse_override_pairs
from ncalive_brain.devices import report_devices

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_cfg(args: argparse.Namespace):
    cfg_path = args.config
    if cfg_path is None:
        default_p = REPO_ROOT / "configs" / "smoke.yaml"
        cfg = load_config(default_p) if default_p.exists() else load_config(Path("configs/smoke.yaml"))
    else:
        cfg = load_config(cfg_path)
    if args.set:
        cfg = apply_overrides(cfg, parse_override_pairs(args.set))
    if getattr(args, "device", None):
        cfg = apply_overrides(cfg, {"device": args.device})
    return cfg


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ncalive-brain", description="NCAlive Brain persistent 3D graph NCA platform")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Run simulation service + web viewer API")
    p_serve.add_argument("--config", default=None, help="YAML config path (default: configs/smoke.yaml)")
    p_serve.add_argument("--set", action="append", default=[], help="Override key=value (repeatable)")
    p_serve.add_argument("--device", default=None, choices=["cpu", "cuda", "mps", "auto"])
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--resume", default=None, help="Checkpoint .pt to resume before serving (preserves lifetime step)")
    p_serve.add_argument("--event-log", default=None, help="Optional JSONL path for complete event persistence")
    p_serve.add_argument("--speed", type=float, default=None, help="Simulation speed in steps/s (0 = unlimited)")
    p_serve.add_argument("--autostart", action="store_true", help="Start running immediately (default starts paused)")

    p_head = sub.add_parser("headless", help="Run a headless benchmark or experiment lifetime")
    p_head.add_argument("--config", default=None)
    p_head.add_argument("--set", action="append", default=[])
    p_head.add_argument("--device", default=None, choices=["cpu", "cuda", "mps", "auto"])
    p_head.add_argument("--steps", type=int, default=2000)
    p_head.add_argument("--resume", default=None, help="Resume from checkpoint instead of creating new organism")
    p_head.add_argument("--save", default=None, help="Save complete lifetime checkpoint at end to path")
    p_head.add_argument("--task", default=None, help="Select task before running (does not reset existing brain)")
    p_head.add_argument("--print-interval", type=int, default=200)
    p_head.add_argument("--event-log", default=None)

    p_prof = sub.add_parser("profile", help="Run scripts/profile_runtime.py (see --help via ncalive-brain profile --help)")
    p_prof.add_argument("rest", nargs=argparse.REMAINDER)

    sub.add_parser("devices", help="Report CPU / CUDA / MPS availability")

    args = ap.parse_args(argv)

    if args.cmd == "devices":
        print(json.dumps(report_devices(), indent=2))
        return 0

    if args.cmd == "profile":
        script = REPO_ROOT / "scripts" / "profile_runtime.py"
        sys.argv = [str(script)] + list(args.rest)
        runpy.run_path(str(script), run_name="__main__")
        return 0

    if args.cmd == "serve":
        import uvicorn

        from ncalive_brain.runtime import BrainRuntime
        from ncalive_brain.server import create_app

        cfg = _load_cfg(args)
        if args.speed is not None:
            cfg.default_speed_steps_per_sec = args.speed
        rt = BrainRuntime(cfg, event_log_path=args.event_log)
        if args.resume:
            rt.resume_checkpoint(path=args.resume)
        if args.speed is not None:
            rt.speed_steps_per_sec = args.speed
        if args.autostart:
            rt.running = True

        dist = REPO_ROOT / "viewer" / "dist"
        app = create_app(runtime=rt, viewer_dist=dist if dist.exists() else None, start_worker=True)
        print(f"NCAlive Brain server: http://{args.host}:{args.port}  (API docs: /docs)", flush=True)
        if not dist.exists():
            print("NOTE: viewer/dist not built yet. Run: cd viewer && npm install && npm run build", flush=True)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info", access_log=False)
        return 0

    if args.cmd == "headless":
        from ncalive_brain.runtime import BrainRuntime

        cfg = _load_cfg(args)
        if args.resume:
            rt = BrainRuntime.from_checkpoint(args.resume, device=args.device)
        else:
            rt = BrainRuntime(cfg, event_log_path=args.event_log)
        if args.task:
            rt.apply_command({"type": "select_task", "name": args.task})

        interval = max(1, args.print_interval)
        done = 0
        while done < args.steps:
            chunk = min(interval, args.steps - done)
            m = rt.step(chunk)
            done += chunk
            print(
                f"step={m['lifetime_step']} phase={m['phase']} alive={m['alive_cells']} syn={m['synapse_count']} "
                f"|act|={m['mean_abs_activation']:.4f} acc={m['task_accuracy_rolling']:.4f} loss={m['task_loss_rolling']:.4f} "
                f"+syn={m['synapses_created_total']} -syn={m['synapses_pruned_total']} sps={m['sim_steps_per_second']:.1f}",
                flush=True,
            )
        summary: dict[str, Any] = {
            "lifetime_step": rt.lifetime_step,
            "phase": rt.state.phase,
            "alive_cells": rt.state.cells.n_alive(),
            "synapse_count": len(rt.state.synapses),
            "metrics": rt.metrics.latest,
        }
        if args.save:
            ck = rt.save_checkpoint(args.save)
            summary["checkpoint"] = ck["path"]
        print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "metrics"}), flush=True)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
