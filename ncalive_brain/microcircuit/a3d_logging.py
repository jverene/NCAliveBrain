"""Bounded size-rotating plain-text JSONL logger and instrumented mechanistic A rule.

`RotatingJsonlLogger` uses stdlib + pathlib only. `InstrumentedMechanisticRule` subclasses
the byte-pinned `MechanisticRule` and calls `super().compute_delta_pairs(...)` unchanged,
observing ONLY the already pair-compacted touched rows (`O(|touched|)`, never an `O(E)` scan):
- updates `edge_last_active` on true presynaptic spike arrivals (`pre_event_p > 0.5`, unique
  edge indices so assignment is deterministic);
- collects committed `s_ampa` impulses satisfying `abs(ds_ampa) >= threshold` AND `abs(ds_ampa) > 0`
  (zero changes are never logged at any threshold >= 0) into small numpy batches drained
  each tick by the organism logger. Never consumes RNGs and never alters returned deltas.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.microcircuit.plasticity import MechanisticRule


class RotatingJsonlLogger:
    def __init__(
        self,
        directory: str | Path,
        prefix: str = "events",
        max_bytes_per_file: int = 16_777_216,
        max_files: int = 8,
        flush_record_threshold: int = 256,
        enabled: bool = True,
        resume_existing: bool = True,
    ):
        self.directory = Path(directory)
        self.prefix = str(prefix)
        self.max_bytes_per_file = int(max_bytes_per_file)
        self.max_files = int(max_files)
        self.flush_record_threshold = max(1, int(flush_record_threshold))
        self.enabled = bool(enabled)
        if self.max_bytes_per_file < 1024:
            raise ValueError("max_bytes_per_file must be >= 1024")
        if self.max_files < 1:
            raise ValueError("max_files must be >= 1")

        self.records_written_total = 0
        self.bytes_written_total = 0
        self.segments_dropped_total = 0
        self.records_dropped_oldest_total = 0
        self.bytes_dropped_est_total = 0
        self.segment_index = 0
        self.bytes_in_segment = 0
        self._file = None
        self._buf: list[str] = []
        self._buf_bytes = 0
        self._closed = False

        if self.enabled:
            self.directory.mkdir(parents=True, exist_ok=True)
            if resume_existing:
                self._adopt_existing_segments_on_open()
            else:
                self._open_new_segment(0)

    def _seg_path(self, idx: int) -> Path:
        return self.directory / f"{self.prefix}.{int(idx):06d}.jsonl"

    def _existing_segment_paths(self) -> list[Path]:
        out: list[tuple[int, Path]] = []
        if self.directory.exists():
            for p in self.directory.glob(f"{self.prefix}.*.jsonl"):
                stem_tail = p.name[len(self.prefix) + 1 : -len(".jsonl")]
                if stem_tail.isdigit():
                    out.append((int(stem_tail), p))
        out.sort(key=lambda t: t[0])
        return [p for _, p in out]

    def _adopt_existing_segments_on_open(self) -> None:
        paths = self._existing_segment_paths()
        if not paths:
            self._open_new_segment(self.segment_index)
            return
        newest = paths[-1]
        idx = int(newest.name[len(self.prefix) + 1 : -len(".jsonl")])
        self.segment_index = idx
        if newest.stat().st_size >= self.max_bytes_per_file:
            self._open_new_segment(idx + 1)
        else:
            self._file = open(newest, "a", encoding="utf-8")
            self.bytes_in_segment = int(newest.stat().st_size)
            self._enforce_file_cap()

    def _open_new_segment(self, idx: int) -> None:
        self._close_file_only()
        self.segment_index = int(idx)
        p = self._seg_path(self.segment_index)
        self._file = open(p, "a", encoding="utf-8")
        self.bytes_in_segment = int(p.stat().st_size) if p.exists() else 0

    def _close_file_only(self) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None

    def _rotate(self) -> None:
        self._flush_buffer_locked()
        self._close_file_only()
        self._open_new_segment(self.segment_index + 1)
        self._enforce_file_cap()

    def _estimate_records_in_file(self, path: Path) -> int:
        try:
            with open(path, "rb") as f:
                data = f.read()
            return data.count(b"\n")
        except OSError:
            return 0

    def _enforce_file_cap(self) -> None:
        paths = self._existing_segment_paths()
        while len(paths) > self.max_files:
            victim = paths.pop(0)
            try:
                sz = int(victim.stat().st_size)
            except OSError:
                sz = 0
            n_rec = self._estimate_records_in_file(victim)
            try:
                victim.unlink()
            except FileNotFoundError:
                pass
            self.segments_dropped_total += 1
            self.bytes_dropped_est_total += int(sz)
            self.records_dropped_oldest_total += int(n_rec)

    def _flush_buffer_locked(self) -> None:
        if not self._buf:
            return
        if self._file is None:
            self._file = open(self._seg_path(self.segment_index), "a", encoding="utf-8")
            self.bytes_in_segment = int(self._seg_path(self.segment_index).stat().st_size)
        text = "".join(self._buf)
        n_bytes = len(text.encode("utf-8"))
        self._file.write(text)
        self.bytes_in_segment += n_bytes
        self.bytes_written_total += n_bytes
        self._buf.clear()
        self._buf_bytes = 0
        if self.bytes_in_segment >= self.max_bytes_per_file:
            self._rotate()

    def write_record(self, record: dict[str, Any]) -> None:
        self.write_records([record])

    def write_records(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        if not self.enabled or self._closed:
            self.records_written_total += len(records)
            return
        for rec in records:
            line = json.dumps(rec, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"
            self._buf.append(line)
            self._buf_bytes += len(line.encode("utf-8"))
            if len(self._buf) >= self.flush_record_threshold or self._buf_bytes >= 65536:
                self.flush()
        self.records_written_total += len(records)

    def flush(self) -> None:
        if self._closed:
            return
        self._flush_buffer_locked()
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if self._closed:
            return
        if self.enabled:
            self.flush()
            self._close_file_only()
        self._closed = True

    def state_dict(self) -> dict[str, Any]:
        self.flush()
        return {
            "prefix": self.prefix,
            "max_bytes_per_file": self.max_bytes_per_file,
            "max_files": self.max_files,
            "records_written_total": int(self.records_written_total),
            "bytes_written_total": int(self.bytes_written_total),
            "segments_dropped_total": int(self.segments_dropped_total),
            "records_dropped_oldest_total": int(self.records_dropped_oldest_total),
            "bytes_dropped_est_total": int(self.bytes_dropped_est_total),
            "segment_index": int(self.segment_index),
            "bytes_in_segment": int(self.bytes_in_segment),
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if self._closed:
            self._closed = False
        if not self.enabled:
            for k in (
                "records_written_total", "bytes_written_total", "segments_dropped_total",
                "records_dropped_oldest_total", "bytes_dropped_est_total", "segment_index", "bytes_in_segment",
            ):
                setattr(self, k, int(sd.get(k, getattr(self, k))))
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        self._flush_buffer_locked()
        self._close_file_only()
        self._buf.clear()
        self._buf_bytes = 0
        self.records_written_total = int(sd["records_written_total"])
        self.bytes_written_total = int(sd["bytes_written_total"])
        self.segments_dropped_total = int(sd["segments_dropped_total"])
        self.records_dropped_oldest_total = int(sd["records_dropped_oldest_total"])
        self.bytes_dropped_est_total = int(sd["bytes_dropped_est_total"])
        self.segment_index = int(sd["segment_index"])
        p = self._seg_path(self.segment_index)
        if p.exists():
            self._file = open(p, "a", encoding="utf-8")
            self.bytes_in_segment = int(p.stat().st_size)
        else:
            self._open_new_segment(self.segment_index)
        if self.bytes_in_segment >= self.max_bytes_per_file:
            self._rotate()
        self._enforce_file_cap()

    def retained_paths(self) -> list[Path]:
        return self._existing_segment_paths()

    def total_retained_bytes(self) -> int:
        return sum(int(p.stat().st_size) for p in self.retained_paths() if p.exists())

    def summary(self) -> dict[str, Any]:
        paths = self.retained_paths()
        return {
            "enabled": bool(self.enabled),
            "directory": str(self.directory),
            "prefix": self.prefix,
            "n_retained_files": len(paths),
            "max_files": self.max_files,
            "max_bytes_per_file": self.max_bytes_per_file,
            "total_retained_bytes": sum(int(p.stat().st_size) for p in paths if p.exists()),
            "records_written_total": int(self.records_written_total),
            "bytes_written_total": int(self.bytes_written_total),
            "segments_dropped_total": int(self.segments_dropped_total),
            "records_dropped_oldest_total": int(self.records_dropped_oldest_total),
            "current_segment_index": int(self.segment_index),
            "current_segment_bytes": int(self.bytes_in_segment),
            "max_total_log_bytes_bound": int(self.max_files * self.max_bytes_per_file),
        }

    def __enter__(self) -> "RotatingJsonlLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __getstate__(self):
        raise TypeError("RotatingJsonlLogger cannot be deep-copied/pickled with open file handles; use state_dict()")


class InstrumentedMechanisticRule(MechanisticRule):
    """Exact `MechanisticRule` subclass adding nonintrusive observation hooks only."""

    def __init__(
        self,
        cfg: Any,
        reg: Any,
        major_weight_ds_threshold: float = 0.02,
        recording_enabled: bool = True,
    ):
        super().__init__(cfg, reg)
        self.major_weight_ds_threshold = float(major_weight_ds_threshold)
        self.recording_enabled = bool(recording_enabled)
        self._edge_last_active_ref: torch.Tensor | None = None
        self._pending_batches: list[tuple[int, np.ndarray, ...]] = []

    def bind_edge_last_active(self, tensor: torch.Tensor | None) -> None:
        self._edge_last_active_ref = tensor

    def clear_pending(self) -> None:
        self._pending_batches = []

    def compute_delta_pairs(
        self,
        state: Any,
        b_idx: torch.Tensor,
        e_pair: torch.Tensor,
        mat_p: torch.Tensor,
        pre_event_p: torch.Tensor,
        post_spike_p: torch.Tensor,
        tick: int,
        modulator_gain: float,
    ) -> torch.Tensor:
        delta = super().compute_delta_pairs(
            state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, tick, modulator_gain
        )
        m = int(e_pair.numel())
        if m == 0:
            return delta

        ref = self._edge_last_active_ref
        if ref is not None and int(state.B) == 1:
            pre_arr = pre_event_p > 0.5
            if bool(pre_arr.any().item()):
                ep_pre = e_pair[pre_arr]
                ref[ep_pre] = int(tick)

        if self.recording_enabled:
            sa_idx = self.reg.e_idx("s_ampa")
            sg_idx = self.reg.e_idx("s_gaba")
            dsa = delta[:, sa_idx]
            dsg = delta[:, sg_idx]
            any_abs = torch.maximum(dsa.abs(), dsg.abs())
            qual = (any_abs >= float(self.major_weight_ds_threshold)) & (any_abs > 0.0)
            if bool(qual.any().item()):
                sa0 = mat_p[:, sa_idx][qual]
                sg0 = mat_p[:, sg_idx][qual]
                dsa_q = dsa[qual]
                dsg_q = dsg[qual]
                sa1 = sa0 + dsa_q
                sg1 = sg0 + dsg_q
                me_t = state.m_env[b_idx][qual]
                ep_np = e_pair[qual].detach().cpu().numpy().astype(np.int64)
                self._pending_batches.append(
                    (
                        int(tick),
                        ep_np,
                        sa0.detach().cpu().numpy().astype(np.float64),
                        sa1.detach().cpu().numpy().astype(np.float64),
                        dsa_q.detach().cpu().numpy().astype(np.float64),
                        sg0.detach().cpu().numpy().astype(np.float64),
                        sg1.detach().cpu().numpy().astype(np.float64),
                        dsg_q.detach().cpu().numpy().astype(np.float64),
                        me_t.detach().cpu().numpy().astype(np.float64),
                    )
                )
        return delta

    def drain_pending_weight_batches(
        self,
    ) -> list[tuple[int, np.ndarray, ...]]:
        out = self._pending_batches
        self._pending_batches = []
        return out

    def __deepcopy__(self, memo):
        new = InstrumentedMechanisticRule(
            self.cfg,
            self.reg,
            major_weight_ds_threshold=self.major_weight_ds_threshold,
            recording_enabled=False,
        )
        memo[id(self)] = new
        new._edge_last_active_ref = None
        new._pending_batches = []
        return new
