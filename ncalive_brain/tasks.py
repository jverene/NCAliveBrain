"""Structured tasks and environment engine for one persistent lifetime.

Episodes end and restart, but canonical brain state is never reset by default.
Ports are fixed spatial cell groups chosen inside configured input/output regions;
outputs are mean activation over each output channel's port group. Sensory inputs
are written to sensory channels of input ports (or spatial Gaussian fields for the
localization task). Local modulatory feedback at output ports uses signed error
(target - output), so `delta_w = lr * eligibility * modulator[target]` implements
local error descent at plastic synapses without differentiating through topology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ncalive_brain.config import BrainConfig, TaskConfig
from ncalive_brain.events import EventBus
from ncalive_brain.geometry import BrainVolume
from ncalive_brain.rng import RngBundle
from ncalive_brain.state import CellState

TASK_NAMES = ("none", "delayed_xor", "cue_response", "source_localization", "sequence_recall")


@dataclass
class PortLayout:
    input_port_cells: torch.Tensor  # [C_in, P]
    output_port_cells: torch.Tensor  # [C_out, P]
    input_cell_to_channel: torch.Tensor  # [max_cells] (-1 if not an input port)
    output_cell_to_channel: torch.Tensor  # [max_cells] (-1 if not an output port)
    num_input_channels: int
    num_output_channels: int
    ports_per_channel: int

    def state_dict(self) -> dict[str, Any]:
        return {
            "input_port_cells": self.input_port_cells.detach().cpu(),
            "output_port_cells": self.output_port_cells.detach().cpu(),
            "input_cell_to_channel": self.input_cell_to_channel.detach().cpu(),
            "output_cell_to_channel": self.output_cell_to_channel.detach().cpu(),
            "num_input_channels": self.num_input_channels,
            "num_output_channels": self.num_output_channels,
            "ports_per_channel": self.ports_per_channel,
        }

    @classmethod
    def from_state_dict(cls, d: dict[str, Any], device: torch.device) -> "PortLayout":
        return cls(
            input_port_cells=d["input_port_cells"].to(device).long(),
            output_port_cells=d["output_port_cells"].to(device).long(),
            input_cell_to_channel=d["input_cell_to_channel"].to(device).long(),
            output_cell_to_channel=d["output_cell_to_channel"].to(device).long(),
            num_input_channels=int(d["num_input_channels"]),
            num_output_channels=int(d["num_output_channels"]),
            ports_per_channel=int(d["ports_per_channel"]),
        )


@dataclass
class SensoryPackage:
    sensory: torch.Tensor  # [max_cells, S_sens]
    external_drive: torch.Tensor  # [max_cells]
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class FeedbackPackage:
    loss_value: float
    correct: float
    reward: float
    loss_tensor: torch.Tensor | None  # differentiable wrt outputs if learner needs it
    modulator: torch.Tensor  # [max_cells]
    loss_active: bool
    chance_level: float
    episode_ended: bool
    episode_index: int
    transition_cause: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    errors: torch.Tensor | None = None  # detached (target - output) per output channel
    targets: torch.Tensor | None = None  # detached target tensor [C_out] for supervised local rules


def build_port_layout(
    tcfg: TaskConfig,
    full_cfg: BrainConfig,
    cells: CellState,
    rng: RngBundle,
    n_in: int,
    n_out: int,
) -> PortLayout:
    n_alloc = cells.n_allocated
    max_cells = cells.max_cells
    P = tcfg.ports_per_channel
    region_names = full_cfg.geometry.region_names

    def resolve_regions(names: list[str]) -> list[int]:
        ids = []
        for r in names:
            if isinstance(r, str) and r in region_names:
                ids.append(region_names.index(r))
            elif isinstance(r, int) and 0 <= r < len(region_names):
                ids.append(int(r))
        return ids if ids else list(range(len(region_names)))

    in_regs = resolve_regions(tcfg.input_regions)
    out_regs = resolve_regions(tcfg.output_regions)
    pos = cells.position[:n_alloc].detach().cpu().numpy()
    reg = cells.region_id[:n_alloc].detach().cpu().numpy()

    used: set[int] = set()

    def pick_group(pool: np.ndarray, prefer_near: np.ndarray | None) -> np.ndarray:
        pool_arr = [int(x) for x in pool.tolist() if int(x) not in used]
        if len(pool_arr) < P:
            # fall back to any unused alive cells
            pool_arr = [int(x) for x in np.nonzero(cells.alive[:n_alloc].detach().cpu().numpy())[0].tolist() if int(x) not in used]
        pool_arr = pool_arr[: max(P * 40, P)]
        if prefer_near is not None and len(pool_arr) > P:
            # spatially local patch: anchor random cell in pool, pick nearest P to anchor
            anchor = pos[int(prefer_near[0])]
            order = np.argsort(np.sum((pos[pool_arr] - anchor) ** 2, axis=1), kind="stable")
            chosen = [pool_arr[i] for i in order[:P]]
        elif prefer_near is not None:
            chosen = pool_arr[:P]
        else:
            chosen_idx = rng.np.choice(len(pool_arr), size=min(P, len(pool_arr)), replace=False)
            chosen = [pool_arr[int(i)] for i in chosen_idx]
        for c in chosen:
            used.add(c)
        return np.asarray(chosen, dtype=np.int64)

    in_cells = np.empty((n_in, P), dtype=np.int64)
    for c in range(n_in):
        pool = np.nonzero(np.isin(reg, in_regs))[0]
        anchor_pool = pool if len(pool) else np.arange(n_alloc)
        anchor = int(anchor_pool[rng.np.integers(0, len(anchor_pool))])
        chosen = pick_group(pool, np.array([anchor]))
        if len(chosen) < P:
            raise ValueError("Not enough cells to allocate task ports; increase num_cells")
        in_cells[c, : len(chosen)] = chosen

    out_cells = np.empty((n_out, P), dtype=np.int64)
    for c in range(n_out):
        pool = np.nonzero(np.isin(reg, out_regs))[0]
        anchor_pool = pool if len(pool) else np.arange(n_alloc)
        anchor = int(anchor_pool[rng.np.integers(0, len(anchor_pool))])
        chosen = pick_group(pool, np.array([anchor]))
        if len(chosen) < P:
            raise ValueError("Not enough cells to allocate task ports; increase num_cells")
        out_cells[c, : len(chosen)] = chosen

    device = cells.position.device
    in_map = torch.full((max_cells,), -1, dtype=torch.long, device=device)
    out_map = torch.full((max_cells,), -1, dtype=torch.long, device=device)
    in_t = torch.as_tensor(in_cells, dtype=torch.long, device=device)
    out_t = torch.as_tensor(out_cells, dtype=torch.long, device=device)
    for c in range(n_in):
        in_map[in_t[c]] = c
    for c in range(n_out):
        out_map[out_t[c]] = c
    return PortLayout(in_t, out_t, in_map, out_map, n_in, n_out, P)


class BaseTask:
    name = "base"
    fixed_channels: tuple[int, int] | None = None

    def __init__(self, cfg: BrainConfig, cells: CellState, rng: RngBundle):
        self.full_cfg = cfg
        self.tcfg: TaskConfig = cfg.task
        self.rng = RngBundle(rng.py.getrandbits(64))  # dedicated environment RNG
        self.episode_index = 0
        self.episode_step = 0
        self._next_transition_cause: str | None = None
        self._extra_transition_values: dict[str, Any] = {}
        self.steps_since_start = 0
        self.correct_steps_total = 0
        self.counted_steps_total = 0
        n_in, n_out = self.channel_arity()
        self.ports = build_port_layout(self.tcfg, cfg, cells, self.rng, n_in, n_out)
        self.sensory_channels = cfg.state.sensory_channels
        self.max_cells = cells.max_cells
        self.dtype = cells.position.dtype
        self.device = cells.position.device
        self.feedback_seed = self.rng.py.getrandbits(64)
        self.channel_codes = self._make_channel_codes(n_in, self.feedback_seed)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.feedback_seed)
        self.fb_matrix = (torch.randn((self.max_cells, n_out), generator=gen) / np.sqrt(max(n_out, 1))).to(
            device=cells.position.device, dtype=cells.position.dtype
        )
        self.chance_level = 0.5
        self.episode_length = int(self.tcfg.params.get("episode_steps", 400))
    def _make_channel_codes(self, n_in: int, seed: int) -> torch.Tensor:
        gen_codes = torch.Generator(device="cpu")
        gen_codes.manual_seed(seed + 12345)
        return torch.randn((n_in, max(self.sensory_channels - 1, 1)), generator=gen_codes) * 0.2

    def channel_arity(self) -> tuple[int, int]:
        t = self.tcfg
        n_in = t.num_input_channels if t.num_input_channels > 0 else 2
        n_out = t.num_output_channels if t.num_output_channels > 0 else 1
        return n_in, n_out

    def _base_sensory(self) -> tuple[torch.Tensor, torch.Tensor]:
        dev = self.device
        return (
            torch.zeros((self.max_cells, self.sensory_channels), dtype=self.dtype, device=dev),
            torch.zeros((self.max_cells,), dtype=self.dtype, device=dev),
        )

    def _apply_channel_drives(self, sensory: torch.Tensor, drives: np.ndarray, amplitude: float) -> None:
        for c in range(self.ports.num_input_channels):
            v = float(drives[c])
            if v == 0.0:
                continue
            cols = self.ports.input_port_cells[c]
            sensory[cols, 0] = v * amplitude
            if self.sensory_channels > 1:
                code = self.channel_codes[c].to(device=sensory.device, dtype=sensory.dtype)
                sensory[cols, 1:] = (v * amplitude) * code[None, : self.sensory_channels - 1]

    def _modulator_from_error(
        self,
        err_vec: torch.Tensor,
        amplitude_scale: float = 1.0,
        extra_global_reward: float = 0.0,
    ) -> torch.Tensor:
        tcfg = self.tcfg
        dev = err_vec.device
        dtype = err_vec.dtype
        mod = torch.zeros(self.max_cells, dtype=dtype, device=dev)
        gain = tcfg.feedback_gain * amplitude_scale
        for o in range(self.ports.num_output_channels):
            val = gain * err_vec[o]
            mod[self.ports.output_port_cells[o]] = mod[self.ports.output_port_cells[o]] + val
        fa = tcfg.feedback_alignment_scale
        if fa > 0 and self.ports.num_output_channels > 0:
            # Broadcast error to non-port internal neurons via fixed random feedback
            internal_signal = self.fb_matrix.to(dtype=dtype) @ err_vec
            non_port = (self.ports.output_cell_to_channel < 0) & (self.ports.input_cell_to_channel < 0)
            mod = torch.where(non_port, mod + fa * gain * internal_signal, mod)
        if extra_global_reward != 0.0 and self.full_cfg.plasticity.global_reward_gain != 0.0:
            mod = mod + self.full_cfg.plasticity.global_reward_gain * extra_global_reward
        return mod

    def read_outputs(self, activation: torch.Tensor) -> torch.Tensor:
        cols = self.ports.output_port_cells
        return activation[cols].mean(dim=1)

    def compute_feedback(
        self,
        lifetime_step: int,
        context: dict[str, Any],
        outputs: torch.Tensor,
        events: EventBus | None = None,
    ) -> FeedbackPackage:
        raise NotImplementedError

    def _maybe_end_episode(self, lifetime_step: int, events: EventBus | None) -> tuple[bool, str | None]:
        self.steps_since_start += 1
        self.episode_step += 1
        ended = self.episode_step >= self.episode_length
        if ended:
            self.episode_index += 1
            self.episode_step = 0
            self._extra_transition_values = {}
            self.on_episode_end()
            cause = getattr(self, "_next_transition_cause", None) or "episode_boundary"
            extra_vals = getattr(self, "_extra_transition_values", {}) or {}
            self._next_transition_cause = None
            self._extra_transition_values = {}
            if events is not None:
                vals = {"brain_state_reset": False, "episode_length": self.episode_length}
                vals.update(extra_vals)
                events.emit(
                    lifetime_step,
                    "task_transition",
                    cause,
                    ids={"task": self.name, "episode_index": self.episode_index},
                    values=vals,
                )
            return True, cause
        return False, None

    def on_episode_end(self) -> None:
        pass

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "episode_index": self.episode_index,
            "episode_step": self.episode_step,
            "steps_since_start": self.steps_since_start,
            "correct_steps_total": self.correct_steps_total,
            "counted_steps_total": self.counted_steps_total,
            "rng_state": self.rng.state_dict(),
            "feedback_seed": self.feedback_seed,
            "ports": self.ports.state_dict(),
            "chance_level": self.chance_level,
            "episode_length": self.episode_length,
            "extra": self.extra_state(),
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device, dtype: torch.dtype) -> None:
        self.episode_index = int(state["episode_index"])
        self.episode_step = int(state["episode_step"])
        self.steps_since_start = int(state["steps_since_start"])
        self.correct_steps_total = int(state["correct_steps_total"])
        self.counted_steps_total = int(state["counted_steps_total"])
        self.rng.load_state_dict(state["rng_state"])
        self.feedback_seed = int(state["feedback_seed"])
        self.ports = PortLayout.from_state_dict(state["ports"], device)
        self.chance_level = float(state["chance_level"])
        self.episode_length = int(state["episode_length"])
        self.load_extra_state(state.get("extra", {}))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.feedback_seed)
        self.fb_matrix = (torch.randn((self.max_cells, self.ports.num_output_channels), generator=gen) / np.sqrt(max(self.ports.num_output_channels, 1))).to(device=device, dtype=dtype)
        self.channel_codes = self._make_channel_codes(self.ports.num_input_channels, self.feedback_seed)

    def extra_state(self) -> dict[str, Any]:
        return {}

    def load_extra_state(self, extra: dict[str, Any]) -> None:
        pass

    def compute_steps_per_correct(self) -> float | None:
        if self.counted_steps_total == 0:
            return None
        # activity steps per correct response (among counted response steps)
        return float(self.steps_since_start) / float(self.correct_steps_total) if self.correct_steps_total > 0 else None


# Override BaseTask channel_codes init to use deterministic generator (consistent across save/load)


class NoneTask(BaseTask):
    name = "none"

    def channel_arity(self) -> tuple[int, int]:
        return (0, 0)

    def write_inputs(self, lifetime_step: int, cells: CellState) -> SensoryPackage:
        s, d = self._base_sensory()
        return SensoryPackage(s, d, {"loss_active": False})

    def compute_feedback(
        self, lifetime_step: int, context: dict[str, Any], outputs: torch.Tensor, events: EventBus | None = None
    ) -> FeedbackPackage:
        loss_t = outputs.pow(2).mean() * 0.0
        ended, cause = self._maybe_end_episode(lifetime_step, events)
        mod = self._modulator_from_error(torch.zeros(self.max_cells, dtype=outputs.dtype, device=outputs.device), 0.0)
        return FeedbackPackage(0.0, 0.0, 0.0, loss_t, mod, False, 0.5, ended, self.episode_index, cause)


class DelayedXORTask(BaseTask):
    """Target at symbol t is bipolar XOR of inputs from `delay` symbols ago.

    Inputs are bits {0, 1} mapped bipolarly u = 2*b - 1 in {-1, +1}; for bipolar inputs
    XOR=1 (differing bits) corresponds to target = -u1_delayed * u2_delayed in {-1, +1}.
    """

    name = "delayed_xor"

    def __init__(self, cfg: BrainConfig, cells: CellState, rng: RngBundle):
        super().__init__(cfg, cells, rng)
        self.chance_level = 0.5
        self.episode_length = int(self.tcfg.params.get("episode_steps", 400))
        self.input_mode = str(self.tcfg.params.get("input_mode", "field"))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.feedback_seed + 999)
        fmean = float(self.tcfg.params.get("field_mean", 0.3))
        fspread = float(self.tcfg.params.get("field_spread", 0.7))
        field_cpu = torch.randn((self.max_cells, 2), generator=gen) * fspread + fmean
        self.sensory_field_weights = field_cpu.to(device=self.device, dtype=self.dtype)
        self._reset_stream_history()

    def channel_arity(self) -> tuple[int, int]:
        return 2, 1

    def _reset_stream_history(self) -> None:
        self.hist_u1: list[float] = []
        self.hist_u2: list[float] = []
        self.cur_u1: float = 1.0
        self.cur_u2: float = -1.0

    def on_episode_end(self) -> None:
        # New random bit sequence for next environmental episode; brain NOT reset.
        # History of past inputs is kept for continuity of the stream (stream delay
        # is physical; optional fresh history per episode configurable).
        if self.tcfg.params.get("fresh_history_per_episode", False):
            self.hist_u1.clear()
            self.hist_u2.clear()

    def write_inputs(self, lifetime_step: int, cells: CellState) -> SensoryPackage:
        period = self.tcfg.period
        if self.episode_step % period == 0:
            b1 = int(self.rng.np.integers(0, 2))
            b2 = int(self.rng.np.integers(0, 2))
            # Unipolar {0, 1} inputs break tanh odd symmetry so XOR (an even function) is learnable
            self.cur_u1 = float(b1)
            self.cur_u2 = float(b2)
            self.hist_u1.append(self.cur_u1)
            self.hist_u2.append(self.cur_u2)
            if len(self.hist_u1) > 200:
                self.hist_u1.pop(0)
                self.hist_u2.pop(0)

        s, d = self._base_sensory()
        if self.input_mode == "field":
            # Distributed random sensory receptive field x_i^t per cell (PRD §8.3)
            alive = cells.alive[: self.max_cells].to(dtype=s.dtype)
            s[:, 0] = (self.cur_u1 * self.sensory_field_weights[:, 0] * self.tcfg.sensory_amplitude) * alive
            s[:, 1] = (self.cur_u2 * self.sensory_field_weights[:, 1] * self.tcfg.sensory_amplitude) * alive
        else:
            # Localized bipolar port drive (ablation option)
            self._apply_channel_drives(s, np.array([2.0 * self.cur_u1 - 1.0, 2.0 * self.cur_u2 - 1.0]), self.tcfg.sensory_amplitude)

        delay = self.tcfg.delay
        have_hist = len(self.hist_u1) > delay
        target_val = 0.0
        if have_hist:
            u1_d = self.hist_u1[-1 - delay]
            u2_d = self.hist_u2[-1 - delay]
            target_val = 2.0 * (u1_d + u2_d - 2.0 * u1_d * u2_d) - 1.0  # bipolar XOR target
        warmed = self.steps_since_start >= self.tcfg.warmup_steps
        loss_active = bool(have_hist and warmed)
        target = torch.tensor([target_val], dtype=s.dtype, device=s.device)
        ctx = {"target": target, "loss_active": loss_active, "delay": delay, "hist_len": len(self.hist_u1)}
        return SensoryPackage(s, d, ctx)

    def compute_feedback(
        self, lifetime_step: int, context: dict[str, Any], outputs: torch.Tensor, events: EventBus | None = None
    ) -> FeedbackPackage:
        target = context["target"]
        loss_t = F.mse_loss(outputs, target)
        out_val = float(outputs.detach()[0].item())
        tgt_val = float(target.detach()[0].item())
        loss_active = bool(context["loss_active"])
        correct = 1.0 if (out_val * tgt_val > 0.0) else 0.0
        if loss_active:
            self.counted_steps_total += 1
            self.correct_steps_total += int(correct)
        err_vec = (target - outputs).detach()
        mod = self._modulator_from_error(err_vec, amplitude_scale=1.0, extra_global_reward=(2.0 * correct - 1.0)) if loss_active else torch.zeros(self.max_cells, dtype=outputs.dtype, device=outputs.device)
        ended, cause = self._maybe_end_episode(lifetime_step, events)
        metrics = {
            "xor_target": tgt_val,
            "xor_output": out_val,
            "xor_loss_active": loss_active,
            "hist_len": context["hist_len"],
        }
        return FeedbackPackage(
            float(loss_t.detach().item()),
            correct,
            2.0 * correct - 1.0,
            loss_t if loss_active else None,
            mod,
            loss_active,
            self.chance_level,
            ended,
            self.episode_index,
            cause,
            metrics,
            errors=err_vec if loss_active else None,
            targets=target.detach() if loss_active else None,
        )

    def extra_state(self) -> dict[str, Any]:
        return {
            "hist_u1": list(self.hist_u1),
            "hist_u2": list(self.hist_u2),
            "cur_u1": self.cur_u1,
            "cur_u2": self.cur_u2,
            "input_mode": self.input_mode,
            "feedback_seed": self.feedback_seed,
        }

    def load_extra_state(self, extra: dict[str, Any]) -> None:
        self.hist_u1 = list(extra.get("hist_u1", []))
        self.hist_u2 = list(extra.get("hist_u2", []))
        self.cur_u1 = float(extra.get("cur_u1", 1.0))
        self.cur_u2 = float(extra.get("cur_u2", 1.0))
        self.input_mode = str(extra.get("input_mode", "field"))
        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.feedback_seed + 999)
        fmean = float(self.tcfg.params.get("field_mean", 0.3))
        fspread = float(self.tcfg.params.get("field_spread", 0.7))
        field_cpu = torch.randn((self.max_cells, 2), generator=gen) * fspread + fmean
        self.sensory_field_weights = field_cpu.to(device=self.device, dtype=self.dtype)


class CueResponseTask(BaseTask):
    """Continual cue-response associations whose mapping changes between blocks.

    4 cues (one-hot sensory over 4 input channel groups) map to 2 bipolar responses
    (2 output groups). Mapping version increments every `mapping_change_episodes`
    episodes (default 2). Per-mapping-version statistics are kept for adaptation
    and forgetting analysis, and snapshot evaluation can probe each past mapping.
    """

    name = "cue_response"

    def __init__(self, cfg: BrainConfig, cells: CellState, rng: RngBundle):
        super().__init__(cfg, cells, rng)
        self.chance_level = 0.5
        self.episode_length = int(self.tcfg.params.get("episode_steps", 300))
        self.mapping_change_episodes = int(self.tcfg.params.get("mapping_change_episodes", 2))
        self.num_cues = 4
        self.mapping: list[int] = [0, 1, 0, 1]
        self.mapping_version = 0
        self.mapping_history: list[dict[str, Any]] = [{"version": 0, "mapping": list(self.mapping), "start_step": 0, "end_step": None}]
        self.mapping_stats: dict[str, dict[str, float]] = {"0": {"n": 0, "correct": 0.0, "loss": 0.0}}
        self.cur_cue = 0
        self._sample_cue()

    def channel_arity(self) -> tuple[int, int]:
        return 4, 2

    def _sample_cue(self) -> None:
        self.cur_cue = int(self.rng.np.integers(0, self.num_cues))

    def _sample_new_mapping(self) -> None:
        # Random derangement/new mapping different from current (ensures association change)
        old = list(self.mapping)
        while True:
            cand = [int(self.rng.np.integers(0, 2)) for _ in range(self.num_cues)]
            if cand != old and sum(1 for a, b in zip(cand, old) if a != b) >= 2:
                self.mapping = cand
                return

    def on_episode_end(self) -> None:
        self._next_transition_cause = None
        self._extra_transition_values = {}
        if self.episode_index % self.mapping_change_episodes == 0:
            self.mapping_version += 1
            self.mapping_history[-1]["end_step"] = self.steps_since_start
            self._sample_new_mapping()
            self.mapping_history.append(
                {
                    "version": self.mapping_version,
                    "mapping": list(self.mapping),
                    "start_step": self.steps_since_start,
                    "end_step": None,
                }
            )
            self.mapping_stats[str(self.mapping_version)] = {"n": 0, "correct": 0.0, "loss": 0.0}
            self._next_transition_cause = "mapping_changed"
            self._extra_transition_values = {"mapping_version": self.mapping_version, "mapping": list(self.mapping)}
        self._sample_cue()

    def write_inputs(self, lifetime_step: int, cells: CellState) -> SensoryPackage:
        period = self.tcfg.period
        settle = int(self.tcfg.params.get("settle_steps", 2))
        if self.episode_step % period == 0:
            self._sample_cue()
        s, d = self._base_sensory()
        drives = np.zeros(self.num_cues)
        drives[self.cur_cue] = 1.0
        self._apply_channel_drives(s, drives, self.tcfg.sensory_amplitude)

        resp = self.mapping[self.cur_cue]
        # response bipolar pair: (+1, -1) for response 0, (-1, +1) for response 1
        t0 = 1.0 if resp == 0 else -1.0
        target = torch.tensor([t0, -t0], dtype=s.dtype, device=s.device)
        in_symbol_pos = self.episode_step % period
        warmed = self.steps_since_start >= self.tcfg.warmup_steps
        loss_active = bool(warmed and in_symbol_pos >= settle)
        return SensoryPackage(s, d, {"target": target, "loss_active": loss_active, "cue": self.cur_cue, "mapping_version": self.mapping_version})

    def compute_feedback(
        self, lifetime_step: int, context: dict[str, Any], outputs: torch.Tensor, events: EventBus | None = None
    ) -> FeedbackPackage:
        target = context["target"]
        loss_t = F.mse_loss(outputs, target)
        out_list = outputs.detach().tolist()
        # classify response 0 if out0 > out1
        pred_resp = 0 if out_list[0] > out_list[1] else 1
        true_resp = self.mapping[context["cue"]]
        correct = 1.0 if pred_resp == true_resp else 0.0
        loss_active = bool(context["loss_active"])
        if loss_active:
            self.counted_steps_total += 1
            self.correct_steps_total += int(correct)
            st = self.mapping_stats.setdefault(str(context["mapping_version"]), {"n": 0, "correct": 0.0, "loss": 0.0})
            st["n"] += 1
            st["correct"] += correct
            st["loss"] += float(loss_t.detach().item())
        err_vec = (target - outputs).detach() if loss_active else torch.zeros_like(outputs)
        mod = self._modulator_from_error(err_vec, extra_global_reward=(2.0 * correct - 1.0)) if loss_active else torch.zeros(self.max_cells, dtype=outputs.dtype, device=outputs.device)
        ended, cause = self._maybe_end_episode(lifetime_step, events)
        final_cause = cause
        by_mapping = {
            mv: (st["correct"] / st["n"] if st["n"] > 0 else None)
            for mv, st in self.mapping_stats.items()
        }
        metrics = {
            "cue": context["cue"],
            "mapping_version": self.mapping_version,
            "mapping": list(self.mapping),
            "accuracy_by_mapping_version": by_mapping,
        }
        return FeedbackPackage(
            float(loss_t.detach().item()),
            correct,
            2.0 * correct - 1.0,
            loss_t if loss_active else None,
            mod,
            loss_active,
            self.chance_level,
            ended,
            self.episode_index,
            final_cause if ended else None,
            metrics,
            errors=err_vec if loss_active else None,
            targets=target.detach() if loss_active else None,
        )

    def extra_state(self) -> dict[str, Any]:
        return {
            "mapping": list(self.mapping),
            "mapping_version": self.mapping_version,
            "mapping_history": self.mapping_history,
            "mapping_stats": self.mapping_stats,
            "cur_cue": self.cur_cue,
            "mapping_change_episodes": self.mapping_change_episodes,
        }

    def load_extra_state(self, extra: dict[str, Any]) -> None:
        self.mapping = list(extra.get("mapping", [0, 1, 0, 1]))
        self.mapping_version = int(extra.get("mapping_version", 0))
        self.mapping_history = list(extra.get("mapping_history", []))
        self.mapping_stats = dict(extra.get("mapping_stats", {"0": {"n": 0, "correct": 0.0, "loss": 0.0}}))
        self.cur_cue = int(extra.get("cur_cue", 0))
        self.mapping_change_episodes = int(extra.get("mapping_change_episodes", 2))


class SourceLocalizationTask(BaseTask):
    """Spatial source localization: Gaussian sensory field -> region of source.

    A spatial Gaussian bump is placed at a random point inside the outer brain volume
    every `period` steps. Sensory channel 0 carries field intensity `exp(-r^2 / 2 sigma^2)`
    at each cell position (plus small spatial gradient channels). Target output is
    bipolar one-hot over coarse region IDs; correctness = argmax(output) == true region.
    Chance = 1 / num_regions.
    """

    name = "source_localization"

    def __init__(self, cfg: BrainConfig, cells: CellState, rng: RngBundle):
        self.volume = BrainVolume(cfg.geometry.volume)
        super().__init__(cfg, cells, rng)
        self.chance_level = 1.0 / max(len(cfg.geometry.region_names), 1)
        self.episode_length = int(self.tcfg.params.get("episode_steps", 500))
        self.num_regions = len(cfg.geometry.region_names)
        self.sigma = float(self.tcfg.params.get("sigma", 0.25))
        self.src_pos = np.array([0.0, 0.1, 0.1], dtype=np.float64)
        self.true_region = 0
        self._sample_source(cells)

    def channel_arity(self) -> tuple[int, int]:
        return 1, len(self.full_cfg.geometry.region_names)

    def extra_state(self) -> dict[str, Any]:
        return {"src_pos": self.src_pos.tolist(), "true_region": self.true_region, "sigma": self.sigma}

    def load_extra_state(self, extra: dict[str, Any]) -> None:
        if "src_pos" in extra:
            self.src_pos = np.asarray(extra["src_pos"], dtype=np.float64)
        if "true_region" in extra:
            self.true_region = int(extra["true_region"])
        if "sigma" in extra:
            self.sigma = float(extra["sigma"])

    def _sample_source(self, cells: CellState) -> None:
        lo, hi = self.volume.bounds()
        for _ in range(200):
            cand = self.rng.np.uniform(lo, hi)
            if bool(self.volume.contains_np(cand[None, :])[0]):
                self.src_pos = cand
                break
        from ncalive_brain.geometry import assign_regions

        self.true_region = int(assign_regions(self.src_pos[None, :], self.full_cfg.geometry)[0])

    def on_episode_end(self) -> None:
        pass

    def write_inputs(self, lifetime_step: int, cells: CellState) -> SensoryPackage:
        period = max(1, self.tcfg.period)
        if self.episode_step % period == 0:
            self._sample_source(cells)
        s, d = self._base_sensory()
        pos = cells.position[: self.max_cells].to(dtype=s.dtype, device=s.device)
        sp = torch.as_tensor(self.src_pos, dtype=s.dtype, device=s.device)
        r2 = (pos - sp).pow(2).sum(dim=-1)
        field = torch.exp(-r2 / (2.0 * self.sigma * self.sigma)) * self.tcfg.sensory_amplitude
        alive = cells.alive[: self.max_cells]
        s[:, 0] = field * alive.to(s.dtype)
        if self.sensory_channels >= 4:
            rel = (pos - sp) / self.sigma
            for ax in range(min(3, self.sensory_channels - 1)):
                s[:, 1 + ax] = field * rel[:, ax].clamp(-2.0, 2.0) * alive.to(s.dtype)
        target = torch.full((self.ports.num_output_channels,), -1.0, dtype=s.dtype, device=s.device)
        tr = min(self.true_region, self.ports.num_output_channels - 1)
        target[tr] = 1.0
        warmed = self.steps_since_start >= self.tcfg.warmup_steps
        loss_active = bool(warmed)
        return SensoryPackage(s, d, {"target": target, "loss_active": loss_active, "true_region": self.true_region, "src_pos": self.src_pos.tolist()})

    def compute_feedback(
        self, lifetime_step: int, context: dict[str, Any], outputs: torch.Tensor, events: EventBus | None = None
    ) -> FeedbackPackage:
        target = context["target"]
        loss_t = F.mse_loss(outputs, target)
        n_out = outputs.shape[0]
        true_r = context["true_region"]
        pred_r = int(torch.argmax(outputs.detach()).item()) if n_out == self.num_regions else int(torch.argmax(outputs.detach()).item()) % self.num_regions
        correct = 1.0 if pred_r == true_r else 0.0
        loss_active = bool(context["loss_active"])
        if loss_active:
            self.counted_steps_total += 1
            self.correct_steps_total += int(correct)
        err_vec = (target - outputs).detach() if loss_active else torch.zeros_like(outputs)
        mod = self._modulator_from_error(err_vec, extra_global_reward=(2.0 * correct - 1.0)) if loss_active else torch.zeros(self.max_cells, dtype=outputs.dtype, device=outputs.device)
        ended, cause = self._maybe_end_episode(lifetime_step, events)
        return FeedbackPackage(
            float(loss_t.detach().item()),
            correct,
            2.0 * correct - 1.0,
            loss_t if loss_active else None,
            mod,
            loss_active,
            self.chance_level,
            ended,
            self.episode_index,
            cause,
            {"true_region": true_r, "pred_region": pred_r, "src_pos": context["src_pos"]},
            errors=err_vec,
            targets=target.detach() if loss_active else None,
        )


class SequenceRecallTask(BaseTask):
    """Present a sequence of V symbols, delay, then recall it in order with no input.

    Input: V one-hot channels during presentation. Output: V bipolar one-hot channels
    evaluated ONLY during recall steps (argmax match). Chance = 1/V.
    """

    name = "sequence_recall"

    def __init__(self, cfg: BrainConfig, cells: CellState, rng: RngBundle):
        super().__init__(cfg, cells, rng)
        self.vocab_size = int(self.tcfg.params.get("vocab_size", 4))
        self.seq_len = int(self.tcfg.params.get("seq_len", 3))
        self.delay_steps_param = int(self.tcfg.params.get("delay_steps", 2 * self.tcfg.period))
        self.chance_level = 1.0 / max(self.vocab_size, 1)
        self.present_len = self.seq_len * self.tcfg.period
        self.recall_start = self.present_len + self.delay_steps_param
        self.recall_len = self.seq_len * self.tcfg.period
        self.episode_length = self.recall_start + self.recall_len
        self.seq: list[int] = [int(x) for x in self.rng.np.integers(0, self.vocab_size, size=self.seq_len)]

    def channel_arity(self) -> tuple[int, int]:
        v = int(self.tcfg.params.get("vocab_size", 4))
        return v, v

    def on_episode_end(self) -> None:
        self.seq = [int(x) for x in self.rng.np.integers(0, self.vocab_size, size=self.seq_len)]

    def write_inputs(self, lifetime_step: int, cells: CellState) -> SensoryPackage:
        s, d = self._base_sensory()
        ep = self.episode_step
        period = self.tcfg.period
        symbol = -1
        target = torch.zeros(self.ports.num_output_channels, dtype=s.dtype, device=s.device)
        loss_active = False

        if ep < self.present_len:
            symbol = self.seq[ep // period]
            drives = np.zeros(self.vocab_size)
            drives[symbol] = 1.0
            self._apply_channel_drives(s, drives, self.tcfg.sensory_amplitude)
        elif ep >= self.recall_start and ep < self.episode_length:
            idx = (ep - self.recall_start) // period
            symbol = self.seq[idx]
            for k in range(self.vocab_size):
                target[k] = 1.0 if k == symbol else -1.0
            loss_active = bool(self.steps_since_start >= self.tcfg.warmup_steps and ((ep - self.recall_start) % period) >= int(self.tcfg.params.get("settle_steps", 2)))

        return SensoryPackage(
            s,
            d,
            {"target": target, "loss_active": loss_active, "symbol": symbol, "phase": "present" if ep < self.present_len else ("delay" if ep < self.recall_start else "recall")},
        )

    def compute_feedback(
        self, lifetime_step: int, context: dict[str, Any], outputs: torch.Tensor, events: EventBus | None = None
    ) -> FeedbackPackage:
        target = context["target"]
        loss_t = F.mse_loss(outputs, target)
        loss_active = bool(context["loss_active"])
        correct = 0.0
        if loss_active:
            pred = int(torch.argmax(outputs.detach()).item())
            correct = 1.0 if pred == context["symbol"] else 0.0
            self.counted_steps_total += 1
            self.correct_steps_total += int(correct)
        err_vec = (target - outputs).detach() if loss_active else torch.zeros_like(outputs)
        mod = self._modulator_from_error(err_vec, extra_global_reward=(2.0 * correct - 1.0)) if loss_active else torch.zeros(self.max_cells, dtype=outputs.dtype, device=outputs.device)
        ended, cause = self._maybe_end_episode(lifetime_step, events)
        return FeedbackPackage(
            float(loss_t.detach().item()),
            correct,
            2.0 * correct - 1.0 if loss_active else 0.0,
            loss_t if loss_active else None,
            mod,
            loss_active,
            self.chance_level,
            ended,
            self.episode_index,
            cause,
            {"sequence_phase": context["phase"], "symbol": context["symbol"]},
            errors=err_vec,
            targets=target.detach() if loss_active else None,
        )

    def extra_state(self) -> dict[str, Any]:
        return {"seq": list(self.seq), "vocab_size": self.vocab_size, "seq_len": self.seq_len, "delay_steps_param": self.delay_steps_param}

    def load_extra_state(self, extra: dict[str, Any]) -> None:
        self.seq = list(extra.get("seq", self.seq))
        self.vocab_size = int(extra.get("vocab_size", self.vocab_size))
        self.seq_len = int(extra.get("seq_len", self.seq_len))
        self.delay_steps_param = int(extra.get("delay_steps_param", self.delay_steps_param))
        self.present_len = self.seq_len * self.tcfg.period
        self.recall_start = self.present_len + self.delay_steps_param
        self.recall_len = self.seq_len * self.tcfg.period
        self.episode_length = self.recall_start + self.recall_len


TASK_CLASSES = {
    "none": NoneTask,
    "delayed_xor": DelayedXORTask,
    "cue_response": CueResponseTask,
    "source_localization": SourceLocalizationTask,
    "sequence_recall": SequenceRecallTask,
}


def create_task(
    cfg: BrainConfig,
    cells: CellState,
    rng: RngBundle,
    task_name: str | None = None,
) -> BaseTask:
    name = task_name or cfg.task.name
    if name not in TASK_CLASSES:
        raise ValueError(f"Unknown task {name!r}; expected one of {list(TASK_CLASSES)}")
    if task_name is not None and task_name != cfg.task.name:
        import copy

        cfg = copy.deepcopy(cfg)
        cfg.task.name = task_name
    cls = TASK_CLASSES[name]
    return cls(cfg, cells, rng)
