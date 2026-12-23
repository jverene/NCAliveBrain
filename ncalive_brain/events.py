"""Rewindable/filterable runtime event log with lifetime counters."""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any, Iterable


EVENT_TYPES = (
    "synapse_creation",
    "synapse_pruning",
    "weight_change",
    "stimulation",
    "task_transition",
    "lesion",
    "cell_birth",
    "cell_death",
    "checkpoint",
    "numerical_warning",
    "command",
    "phase_transition",
    "snapshot",
    "eval",
    "control",
    "development",
)


class EventBus:
    """In-memory bounded ring buffer plus monotonic counters and optional JSONL log.

    Batch rewiring emits one summary event per category/cause containing the exact
    count and a bounded sample of affected edges; full edge deltas are delivered on
    the viewer delta stream so the timeline stays readable and complete.
    """

    def __init__(self, capacity: int = 20_000, jsonl_path: str | None = None, sample_limit: int = 64):
        self.capacity = int(capacity)
        self.sample_limit = int(sample_limit)
        self._events: deque[dict[str, Any]] = deque(maxlen=self.capacity)
        self.seq_counter = 0
        self.type_counts: dict[str, int] = {}
        self.cause_counts: dict[str, int] = {}
        self._unflushed_jsonl = 0
        self._consumed_seq: int = 0
        self._lock = threading.RLock()
        self._jsonl_path = jsonl_path
        self._jsonl_file = None
        if jsonl_path:
            Path(jsonl_path).parent.mkdir(parents=True, exist_ok=True)
            self._jsonl_file = open(jsonl_path, "a", encoding="utf-8")

    def emit(
        self,
        step: int,
        event_type: str,
        cause: str,
        ids: dict[str, Any] | None = None,
        values: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.seq_counter += 1
            ev = {
                "seq": self.seq_counter,
                "step": int(step),
                "type": str(event_type),
                "cause": str(cause),
                "ids": _to_jsonable(ids or {}),
                "values": _to_jsonable(values or {}),
            }
            self._events.append(ev)
            self.type_counts[event_type] = self.type_counts.get(event_type, 0) + 1
            self.cause_counts[cause] = self.cause_counts.get(cause, 0) + 1
            self._unflushed_jsonl += 1
            if self._jsonl_file is not None:
                self._jsonl_file.write(json.dumps(ev, separators=(",", ":")) + "\n")
                if self._unflushed_jsonl >= 100:
                    self._jsonl_file.flush()
                    self._unflushed_jsonl = 0
            return ev

    def pending_count(self) -> int:
        with self._lock:
            return max(0, self.seq_counter - self._consumed_seq)

    def advance_consumed(self, seq: int) -> None:
        with self._lock:
            self._consumed_seq = min(self.seq_counter, max(self._consumed_seq, int(seq)))

    def query(
        self,
        since_seq: int = 0,
        types: Iterable[str] | None = None,
        causes: Iterable[str] | None = None,
        limit: int = 500,
        cell_id: int | None = None,
    ) -> list[dict[str, Any]]:
        tset = set(types) if types is not None else None
        cset = set(causes) if causes is not None else None
        out: list[dict[str, Any]] = []
        with self._lock:
            for ev in self._events:
                if ev["seq"] <= since_seq:
                    continue
                if tset is not None and ev["type"] not in tset:
                    continue
                if cset is not None and ev["cause"] not in cset:
                    continue
                if cell_id is not None and not _event_mentions_cell(ev, cell_id):
                    continue
                out.append(ev)
            if limit > 0 and len(out) > limit:
                out = out[-limit:]
        return out

    def recent_for_cell(
        self, cell_id: int, limit: int = 20, types: Iterable[str] | None = None
    ) -> list[dict[str, Any]]:
        tset = set(types) if types is not None else None
        out: list[dict[str, Any]] = []
        with self._lock:
            for ev in reversed(self._events):
                if tset is not None and ev["type"] not in tset:
                    continue
                if _event_mentions_cell(ev, cell_id):
                    out.append(ev)
                    if len(out) >= limit:
                        break
        return out

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "seq_counter": self.seq_counter,
                "type_counts": dict(self.type_counts),
                "cause_counts": dict(self.cause_counts),
                "recent_events": list(self._events)[-2000:],
                "consumed_seq": self._consumed_seq,
            }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        with self._lock:
            self.seq_counter = int(state["seq_counter"])
            self.type_counts = dict(state["type_counts"])
            self.cause_counts = dict(state["cause_counts"])
            self._events = deque(state["recent_events"], maxlen=self.capacity)
            self._consumed_seq = int(state.get("consumed_seq", 0))

    def close(self) -> None:
        if self._jsonl_file is not None:
            self._jsonl_file.flush()
            self._jsonl_file.close()
            self._jsonl_file = None


def _event_mentions_cell(ev: dict[str, Any], cell_id: int) -> bool:
    cid = int(cell_id)
    ids = ev["ids"]
    for key in ("cell", "cell_id", "source", "target", "src", "dst"):
        if key in ids:
            try:
                if int(ids[key]) == cid:
                    return True
            except (TypeError, ValueError):
                pass
    for key in ("cells", "sources", "targets"):
        if key in ids and isinstance(ids[key], list):
            if cid in ids[key][:500]:
                return True
    if "edges" in ids and isinstance(ids["edges"], list):
        for pair in ids["edges"][:200]:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2 and (pair[0] == cid or pair[1] == cid):
                return True
    return False


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "item") and callable(getattr(obj, "item")):
        try:
            return obj.item()
        except Exception:
            pass
    if hasattr(obj, "tolist") and callable(getattr(obj, "tolist")):
        return obj.tolist()
    return obj
