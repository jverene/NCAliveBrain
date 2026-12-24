"""macOS scheduler-safe multiprocessing spawn context.

Multiprocessing `spawn` starts bare `sys.executable` workers which on macOS get default
non-app QoS (Mach priority ~31, `PRIO_DARWIN` base user) and get starved to ~0.2 CPU-s/s
when desktop applications run at foreground QoS. Wrapping `sys.executable` with
`taskpolicy -a` at exec time starts every spawned worker with macOS application resource
policy (~0.75+ CPU-s/s per worker measured under load). `boost_self()` removes any
PRIO_DARWIN_BG nice boost inherited in background job control (`taskpolicy -B -p pid`).
"""

from __future__ import annotations

import multiprocessing as mp
import os
import subprocess
from pathlib import Path

WRAPPER_PATH = Path(__file__).resolve().parents[2] / "scripts" / "taskpolicy_python_wrapper.sh"


def boost_self() -> None:
    try:
        subprocess.run(["taskpolicy", "-B", "-p", str(os.getpid())], capture_output=True, check=False)
    except Exception:
        pass


def make_spawn_context():
    ctx = mp.get_context("spawn")
    wp = Path(WRAPPER_PATH)
    if not wp.exists():
        raise FileNotFoundError(f"taskpolicy wrapper script missing: {wp}")
    if not os.access(wp, os.X_OK):
        raise PermissionError(f"taskpolicy wrapper script is not executable: {wp}")
    ctx.set_executable(str(wp))
    return ctx
