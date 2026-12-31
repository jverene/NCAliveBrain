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


def _apply_a3d_curriculum_lock(rt, lock_path: str, condition: str | None, resumed: bool) -> None:
    import json as _json
    from ncalive_brain.microcircuit.a3d_curriculum import ensure_step4_controller, set_step4_arm

    lock_doc = _json.loads(Path(lock_path).read_text(encoding="utf-8"))
    spec_params = lock_doc["spec_params"]
    extra = rt.organism.curriculum_extra_state
    if resumed and isinstance(extra, dict) and extra.get("step4_curriculum_cfg") is not None:
        ensure_step4_controller(rt.organism)
    else:
        arm_labels = ("no_learning", "episodic_reset", "weight_only", "weight_plus_structure")
        arm_label = str(condition) if condition in arm_labels else str(lock_doc.get("default_arm_label", "weight_plus_structure"))
        set_step4_arm(rt.organism, spec_params, arm_label)
    rt._refresh_metrics(force=True)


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

    p_serve_mc = sub.add_parser("serve-mc", help="Run microcircuit engine-track service + viewer API (additive track; legacy serve unchanged)")
    p_serve_mc.add_argument("--config", default=None, help="Microcircuit YAML config path (default: configs/microcircuit/smoke.yaml)")
    p_serve_mc.add_argument("--arm", default="A", help="Rule arm (default A; also B, C, E-strict, E-assisted)")
    p_serve_mc.add_argument("--n-cells", type=int, default=None, help="Override graph.num_cells")
    p_serve_mc.add_argument("--substrate", default=None, choices=["generic", "v1_laminar"], help="Override graph.substrate")
    p_serve_mc.add_argument("--host", default="127.0.0.1")
    p_serve_mc.add_argument("--port", type=int, default=8011)
    p_serve_mc.add_argument("--speed", type=float, default=120.0, help="Simulation speed in ms ticks/s (0 = unlimited bounded slices)")
    p_serve_mc.add_argument("--resume", default=None, help="Microcircuit checkpoint .pt to resume before serving")
    p_serve_mc.add_argument("--autostart", action="store_true", help="Start running immediately (default starts paused)")

    p_head_mc = sub.add_parser("headless-mc", help="Run microcircuit engine-track runtime headless")
    p_head_mc.add_argument("--config", default=None, help="Microcircuit YAML config path (default: configs/microcircuit/smoke.yaml)")
    p_head_mc.add_argument("--arm", default="A")
    p_head_mc.add_argument("--n-cells", type=int, default=None)
    p_head_mc.add_argument("--substrate", default=None, choices=["generic", "v1_laminar"])
    p_head_mc.add_argument("--steps", type=int, default=2000)
    p_head_mc.add_argument("--resume", default=None)
    p_head_mc.add_argument("--save", default=None)
    p_head_mc.add_argument("--print-interval", type=int, default=200)

    p_serve_a3d = sub.add_parser("serve-a3d", help="Run A3D arm A persistent 3D organism service + viewer API (additive; legacy serve unchanged)")
    p_serve_a3d.add_argument("--config", default="configs/microcircuit/a3d_fixed_4k.yaml")
    p_serve_a3d.add_argument("--host", default="127.0.0.1")
    p_serve_a3d.add_argument("--port", type=int, default=8021)
    p_serve_a3d.add_argument("--speed", type=float, default=300.0)
    p_serve_a3d.add_argument("--resume", default=None)
    p_serve_a3d.add_argument("--autostart", action="store_true")
    p_serve_a3d.add_argument("--n-cells", type=int, default=None)
    p_serve_a3d.add_argument("--condition", default=None, choices=["no_learning", "weight_only", "weight_plus_structure"])
    p_serve_a3d.add_argument("--log-dir", default=None)
    p_serve_a3d.add_argument("--curriculum-lock", default=None, help="Optional A3D Step 4 curriculum lock JSON path (additive controller attach)")
    p_serve_a3d.add_argument("--auto-checkpoint-interval", type=int, default=None, help="Additive Step 7 auto-checkpoint interval in ticks (0 disables; overrides instance setting only, YAML unchanged)")
    p_serve_a3d.add_argument("--auto-checkpoint-keep-last", type=int, default=None, help="Additive Step 7 verified auto-checkpoint rotation keep_last")
    p_serve_a3d.add_argument("--auto-checkpoint-dir", default=None, help="Additive Step 7 verified auto-checkpoint directory")
    p_serve_a3d.add_argument("--summary-log-dir", default=None, help="Optional Step 7 bounded rotating EventBus summary JSONL directory")
    p_serve_a3d.add_argument("--summary-log-max-files", type=int, default=None, help="Optional summary sink max retained files cap")

    p_head_a3d = sub.add_parser("headless-a3d", help="Run A3D arm A persistent 3D organism headless (additive)")
    p_head_a3d.add_argument("--config", default="configs/microcircuit/a3d_fixed_4k.yaml")
    p_head_a3d.add_argument("--steps", type=int, default=2000)
    p_head_a3d.add_argument("--resume", default=None)
    p_head_a3d.add_argument("--save", default=None)
    p_head_a3d.add_argument("--print-interval", type=int, default=200)
    p_head_a3d.add_argument("--condition", default=None, choices=["no_learning", "weight_only", "weight_plus_structure"])
    p_head_a3d.add_argument("--n-cells", type=int, default=None)
    p_head_a3d.add_argument("--curriculum-lock", default=None, help="Optional A3D Step 4 curriculum lock JSON path (additive controller attach)")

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

    if args.cmd in ("serve-mc", "headless-mc"):
        import yaml

        from ncalive_brain.microcircuit.config import MicrocircuitConfig
        from ncalive_brain.microcircuit.runtime_adapter import MicrocircuitRuntime

        cfg_path = Path(args.config) if args.config else (REPO_ROOT / "configs" / "microcircuit" / "smoke.yaml")
        ov: dict[str, Any] = {}
        if cfg_path.exists():
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if isinstance(raw, dict):
                if isinstance(raw.get("overrides"), dict):
                    ov = dict(raw["overrides"])
                else:
                    ov = {k: v for k, v in raw.items() if k in ("seed", "device", "dtype", "plant", "graph", "background", "plasticity", "input_diet", "channels", "mechanisms", "mech", "task", "params") and isinstance(v, (dict, str, int, float))}
        seed = int(ov.get("seed", 42))
        mc_cfg = MicrocircuitConfig.for_arm(args.arm, seed=seed, overrides=ov)
        if args.n_cells is not None:
            mc_cfg.graph.num_cells = int(args.n_cells)
        if args.substrate is not None:
            mc_cfg.graph.substrate = str(args.substrate)
        if args.n_cells is not None and mc_cfg.task.name != "none":
            exc_est = max(16, int(round(mc_cfg.graph.num_cells * (mc_cfg.graph.e_fraction if mc_cfg.graph.substrate == "generic" else 0.80))))
            max_sens = max(2, exc_est // 6)
            if mc_cfg.task.sensory_cells_per_cue > max_sens:
                mc_cfg.task.sensory_cells_per_cue = max_sens
            if mc_cfg.task.readout_cells_per_group > max_sens:
                mc_cfg.task.readout_cells_per_group = max_sens
        mc_cfg.validate()

        if args.cmd == "serve-mc":
            import uvicorn

            from ncalive_brain.server import create_app

            rt = MicrocircuitRuntime(mc_cfg, speed_ticks_per_sec=float(args.speed))
            if args.resume:
                res = rt.apply_command({"type": "resume_checkpoint", "path": args.resume})
                if not res.get("ok"):
                    raise SystemExit(f"Failed to resume checkpoint: {res.get('error')}")
            if args.autostart:
                rt.running = True
            dist = REPO_ROOT / "viewer" / "dist"
            app = create_app(runtime=rt, viewer_dist=dist if dist.exists() else None, start_worker=True)
            print(f"NCAlive Brain microcircuit server: http://{args.host}:{args.port}  (engine_kind=microcircuit, API docs: /docs)", flush=True)
            uvicorn.run(app, host=args.host, port=int(args.port), log_level="info", access_log=False)
            return 0

        # headless-mc
        rt = MicrocircuitRuntime(mc_cfg)
        if args.resume:
            res = rt.apply_command({"type": "resume_checkpoint", "path": args.resume})
            if not res.get("ok"):
                raise SystemExit(f"Failed to resume checkpoint: {res.get('error')}")
        total_steps = max(0, int(args.steps))
        interval = max(1, int(args.print_interval))
        done = 0
        while done < total_steps:
            chunk = min(interval, total_steps - done)
            m = rt.step(chunk)
            done += chunk
            print(
                f"step={rt.lifetime_step} phase=mature N={rt.n_allocated} syn={m.get('synapse_count')} "
                f"E_rate_Hz={m.get('mean_E_rate_hz_100ms_window', 0.0):.2f} mean_v={m.get('mean_v_mv', 0.0):.2f} "
                f"mean_s_ampa={m.get('mean_s_ampa', 0.0):.4f} sps={m.get('sim_steps_per_second', 0.0):.1f}",
                flush=True,
            )
        summary_mc = {
            "engine_kind": "microcircuit",
            "lifetime_step": rt.lifetime_step,
            "n_cells": rt.n_allocated,
            "synapse_count": int(rt.engine.E),
            "rule_origin": str(mc_cfg.plasticity.rule_origin),
        }
        if args.save:
            ck = rt.save_checkpoint(args.save)
            summary_mc["checkpoint"] = ck["path"]
        print("SUMMARY " + json.dumps(summary_mc), flush=True)
        return 0

    if args.cmd in ("serve-a3d", "headless-a3d"):
        from ncalive_brain.microcircuit.a3d_config import A3DConfig, scale_a3d_scaffold_size
        from ncalive_brain.microcircuit.a3d_runtime import A3DRuntime

        cfg_path = Path(args.config)
        if not cfg_path.is_absolute() and not cfg_path.exists():
            cfg_path = REPO_ROOT / cfg_path
        a3d_cfg = A3DConfig.from_yaml(cfg_path)
        if args.n_cells is not None and int(args.n_cells) != int(a3d_cfg.scaffold.num_cells):
            a3d_cfg = scale_a3d_scaffold_size(a3d_cfg, int(args.n_cells))
        a3d_cfg.validate()

        if args.cmd == "serve-a3d":
            import uvicorn

            from ncalive_brain.server import create_app

            rt = A3DRuntime(
                cfg=a3d_cfg,
                speed_ticks_per_sec=float(args.speed),
                condition=args.condition,
                enable_logging=bool(args.log_dir),
                log_dir=args.log_dir,
            )
            if args.resume:
                res = rt.apply_command({"type": "resume_checkpoint", "path": args.resume})
                if not res.get("ok"):
                    raise SystemExit(f"Failed to resume A3D checkpoint: {res.get('error')}")
            if getattr(args, "curriculum_lock", None):
                _apply_a3d_curriculum_lock(rt, str(args.curriculum_lock), args.condition, bool(args.resume))
            if any(v is not None for v in (args.auto_checkpoint_interval, args.auto_checkpoint_keep_last, args.auto_checkpoint_dir)):
                rt.configure_auto_checkpoints(
                    interval_ticks=args.auto_checkpoint_interval,
                    keep_last=args.auto_checkpoint_keep_last,
                    directory=args.auto_checkpoint_dir,
                )
            if getattr(args, "summary_log_dir", None):
                rt.enable_summary_log_sink(str(args.summary_log_dir), max_files=(int(args.summary_log_max_files) if args.summary_log_max_files else None))
            rt.speed_steps_per_sec = float(args.speed)
            if args.autostart:
                rt.running = True
            dist = REPO_ROOT / "viewer" / "dist"
            app = create_app(runtime=rt, viewer_dist=dist if dist.exists() else None, start_worker=True)
            print(f"NCAlive Brain A3D server: http://{args.host}:{args.port}  (engine_kind=microcircuit, arm A 3D, API docs: /docs)", flush=True)
            uvicorn.run(app, host=args.host, port=int(args.port), log_level="info", access_log=False)
            return 0

        rt = A3DRuntime(cfg=a3d_cfg, speed_ticks_per_sec=500.0, condition=args.condition, enable_logging=False)
        if args.resume:
            res = rt.apply_command({"type": "resume_checkpoint", "path": args.resume})
            if not res.get("ok"):
                raise SystemExit(f"Failed to resume A3D checkpoint: {res.get('error')}")
        if getattr(args, "curriculum_lock", None):
            _apply_a3d_curriculum_lock(rt, str(args.curriculum_lock), args.condition, bool(args.resume))
        total_steps = max(0, int(args.steps))
        interval = max(1, int(args.print_interval))
        done = 0
        while done < total_steps and not rt.organism.diverged:
            chunk = min(interval, total_steps - done)
            m = rt.step(chunk)
            done += chunk
            print(
                f"step={rt.lifetime_step} N={rt.n_allocated} syn={m.get('synapse_count')} "
                f"E_rate_Hz={m.get('mean_E_rate_hz_100ms_window', 0.0):.2f} mean_s_ampa={m.get('mean_s_ampa', 0.0):.4f} "
                f"phase={m.get('curriculum_phase')} t_phase={m.get('task_phase')} sps={m.get('sim_steps_per_second', 0.0):.1f}",
                flush=True,
            )
        summary_a3d = {
            "engine_kind": "microcircuit",
            "a3d": True,
            "lifetime_step": rt.lifetime_step,
            "n_cells": rt.n_allocated,
            "synapse_count": int(rt.organism.E),
            "rule_origin": "A",
            "diverged": bool(rt.organism.diverged),
        }
        if args.save:
            ck = rt.save_checkpoint(args.save)
            summary_a3d["checkpoint"] = ck["path"]
        rt.close()
        print("SUMMARY " + json.dumps(summary_a3d), flush=True)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
