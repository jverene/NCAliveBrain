from __future__ import annotations

import os
from pathlib import Path

import pytest

from ncalive_brain.microcircuit.pool_context import WRAPPER_PATH, make_spawn_context


def _worker_info(_: int) -> tuple[int, str | None]:
    return os.getpid(), os.environ.get("NC_TASKPOLICY_WRAPPER_HIT")


def test_spawn_wrapper_invoked_for_pool_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    marker = tmp_path / "wrapper_pids.txt"
    monkeypatch.setenv("NC_TASKPOLICY_WRAPPER_MARKER", str(marker))
    ctx = make_spawn_context()
    with ctx.Pool(1) as pool:
        res = pool.map(_worker_info, [0])
    assert marker.exists()
    pids = {int(x) for x in marker.read_text().split()}
    assert len(pids) >= 1
    assert res[0][1] == "1"


def test_wrapper_script_exists_and_executable():
    assert WRAPPER_PATH.exists()
    assert os.access(WRAPPER_PATH, os.X_OK)
