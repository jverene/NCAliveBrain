#!/usr/bin/env python3
"""Diagnostic evaluation of a lifetime checkpoint on cloned snapshots (PRD §11.4).

Loads a checkpoint once, then for each held-out seed runs a fresh evaluation clone
with plasticity, structural rewiring, and online parameter updates disabled. The
canonical loaded lifetime (and any on-disk checkpoint file) is never modified.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.runtime import BrainRuntime


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Lifetime checkpoint .pt file")
    ap.add_argument("--steps", type=int, default=800, help="Eval activity steps per clone")
    ap.add_argument("--seeds", default="101,102,103", help="Comma-separated held-out evaluation seeds")
    ap.add_argument("--task", default=None, help="Optional task override on the clone only")
    ap.add_argument("--probe-mappings", action="store_true", help="Probe historical cue mappings for retention")
    ap.add_argument("--out", default=None, help="Output JSON manifest path")
    args = ap.parse_args()

    t0 = time.time()
    canonical = BrainRuntime.from_checkpoint(args.checkpoint, device="cpu")
    canonical_step = canonical.lifetime_step
    canonical_task = canonical.task.name
    ck_sha_before = Path(args.checkpoint).stat().st_mtime_ns

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    runs = []
    for sd in seeds:
        res = canonical.evaluate_snapshot(
            steps=args.steps,
            task_name=args.task,
            seed=sd,
            probe_mappings=args.probe_mappings,
        )
        runs.append(res)
        print(
            f"seed {sd}: acc={res['accuracy']:.4f} chance={res['chance_level']:.4f} "
            f"above={res['above_chance']:+.4f} loss={res['loss']:.4f}",
            flush=True,
        )

    assert canonical.lifetime_step == canonical_step, "canonical clone source advanced during evaluation!"
    assert Path(args.checkpoint).stat().st_mtime_ns == ck_sha_before, "checkpoint file modified!"

    accs = [r["accuracy"] for r in runs]
    losses = [r["loss"] for r in runs]
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_lifetime_step": canonical_step,
        "task": runs[0]["task"] if runs else args.task,
        "plasticity_during_eval": False,
        "held_out_seeds": seeds,
        "steps_per_eval": args.steps,
        "accuracy_mean": round(statistics.mean(accs), 6) if accs else None,
        "accuracy_std": round(statistics.stdev(accs), 6) if len(accs) > 1 else 0.0,
        "loss_mean": round(statistics.mean(losses), 6) if losses else None,
        "chance_level": runs[0]["chance_level"] if runs else None,
        "wall_time_s": round(time.time() - t0, 3),
        "runs": runs,
    }
    if runs and "retention_old_mean_accuracy" in runs[0]:
        summary["retention_old_mean_accuracy_mean"] = round(statistics.mean([r["retention_old_mean_accuracy"] for r in runs]), 6)

    out = Path(args.out) if args.out else ROOT / "results" / "evals" / f"eval_{Path(args.checkpoint).stem}_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary: acc={summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f} (chance {summary['chance_level']})")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
