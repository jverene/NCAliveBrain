"""Cell, synapse, and global organism state containers.

Design conventions:
- Cell tensors are capacity-allocated with shape [max_cells, ...] and only the prefix
  [:n_allocated] has ever been born. Cell index == stable lifetime identifier and is
  never recycled.
- Only active edges are stored in SynapseState (compact COO-like parallel arrays).
  Structural edits create new compact tensors rather than resizing in place.
- Fast-loop state updates assign new tensors (out-of-place) rather than mutating
  tensors in place, so autograd windows never hit version-counter errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class CellState:
    position: torch.Tensor
    region_id: torch.Tensor
    cell_type: torch.Tensor
    alpha: torch.Tensor
    hidden: torch.Tensor
    activation: torch.Tensor
    input_bias: torch.Tensor
    resources: torch.Tensor
    development_signal: torch.Tensor
    age: torch.Tensor
    last_active: torch.Tensor
    alive: torch.Tensor
    lesioned: torch.Tensor
    birth_step: torch.Tensor
    n_allocated: int
    max_cells: int

    @property
    def hidden_channels(self) -> int:
        return int(self.hidden.shape[1])

    def alive_mask_allocated(self) -> torch.Tensor:
        return self.alive[: self.n_allocated]

    def n_alive(self) -> int:
        return int(self.alive[: self.n_allocated].sum().item())

    def active_indices(self) -> torch.Tensor:
        return torch.nonzero(self.alive[: self.n_allocated], as_tuple=False).squeeze(-1)

    def ensure_capacity(self, max_cells: int) -> None:
        if max_cells <= self.max_cells:
            return
        cur = self.max_cells

        def pad(t: torch.Tensor, fill: float | int | bool = 0) -> torch.Tensor:
            shape = (max_cells,) + tuple(t.shape[1:])
            out = torch.full(shape, fill, dtype=t.dtype, device=t.device)
            out[:cur] = t
            return out

        self.position = pad(self.position, 0.0)
        self.region_id = pad(self.region_id, 0)
        self.cell_type = pad(self.cell_type, 0)
        self.alpha = pad(self.alpha, 0.0)
        self.hidden = pad(self.hidden, 0.0)
        self.activation = pad(self.activation, 0.0)
        self.input_bias = pad(self.input_bias, 0.0)
        self.resources = pad(self.resources, 0.0)
        self.development_signal = pad(self.development_signal, 0.0)
        self.age = pad(self.age, 0)
        self.last_active = pad(self.last_active, 0.0)
        self.alive = pad(self.alive, False)
        self.lesioned = pad(self.lesioned, False)
        self.birth_step = pad(self.birth_step, -1)
        self.max_cells = max_cells

    def detach(self) -> None:
        for name in (
            "position",
            "region_id",
            "cell_type",
            "alpha",
            "hidden",
            "activation",
            "input_bias",
            "resources",
            "development_signal",
            "age",
            "last_active",
            "alive",
            "lesioned",
            "birth_step",
        ):
            setattr(self, name, getattr(self, name).detach())

    def clone(self, device: torch.device | None = None) -> "CellState":
        """Detached deep copy (used for snapshots, lesions, and developmental updates)."""
        dev = device or self.position.device
        return CellState(
            position=self.position.detach().to(dev).clone(),
            region_id=self.region_id.detach().to(dev).clone(),
            cell_type=self.cell_type.detach().to(dev).clone(),
            alpha=self.alpha.detach().to(dev).clone(),
            hidden=self.hidden.detach().to(dev).clone(),
            activation=self.activation.detach().to(dev).clone(),
            input_bias=self.input_bias.detach().to(dev).clone(),
            resources=self.resources.detach().to(dev).clone(),
            development_signal=self.development_signal.detach().to(dev).clone(),
            age=self.age.detach().to(dev).clone(),
            last_active=self.last_active.detach().to(dev).clone(),
            alive=self.alive.detach().to(dev).clone(),
            lesioned=self.lesioned.detach().to(dev).clone(),
            birth_step=self.birth_step.detach().to(dev).clone(),
            n_allocated=self.n_allocated,
            max_cells=self.max_cells,
        )

    def state_dict(self) -> dict[str, Any]:
        n = self.n_allocated
        return {
            "n_allocated": self.n_allocated,
            "max_cells": self.max_cells,
            "position": self.position[:n].detach().cpu(),
            "region_id": self.region_id[:n].detach().cpu(),
            "cell_type": self.cell_type[:n].detach().cpu(),
            "alpha": self.alpha[:n].detach().cpu(),
            "hidden": self.hidden[:n].detach().cpu(),
            "activation": self.activation[:n].detach().cpu(),
            "input_bias": self.input_bias[:n].detach().cpu(),
            "resources": self.resources[:n].detach().cpu(),
            "development_signal": self.development_signal[:n].detach().cpu(),
            "age": self.age[:n].detach().cpu(),
            "last_active": self.last_active[:n].detach().cpu(),
            "alive": self.alive[:n].detach().cpu(),
            "lesioned": self.lesioned[:n].detach().cpu(),
            "birth_step": self.birth_step[:n].detach().cpu(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any], device: torch.device, dtype: torch.dtype) -> "CellState":
        n = int(state["n_allocated"])
        max_cells = max(int(state["max_cells"]), n)
        shape1 = (max_cells,)
        shape_c = (max_cells, int(state["hidden"].shape[1]))
        shape_d = (max_cells, int(state["development_signal"].shape[1]))

        def f(name: str, shape: tuple[int, ...]) -> torch.Tensor:
            out = torch.zeros(shape, dtype=dtype, device=device)
            out[:n] = state[name].to(device=device, dtype=dtype)
            return out

        def l(name: str) -> torch.Tensor:
            out = torch.zeros(shape1, dtype=torch.long, device=device)
            out[:n] = state[name].to(device=device, dtype=torch.long)
            return out

        def b(name: str, fill: bool) -> torch.Tensor:
            out = torch.full(shape1, fill, dtype=torch.bool, device=device)
            out[:n] = state[name].to(device=device, dtype=torch.bool)
            return out

        def bf(name: str) -> torch.Tensor:
            out = torch.full(shape1, -1, dtype=torch.long, device=device)
            out[:n] = state[name].to(device=device, dtype=torch.long)
            return out

        return cls(
            position=f("position", (max_cells, 3)),
            region_id=l("region_id"),
            cell_type=l("cell_type"),
            alpha=f("alpha", shape1),
            hidden=f("hidden", shape_c),
            activation=f("activation", shape1),
            input_bias=f("input_bias", shape_c),
            resources=f("resources", shape1),
            development_signal=f("development_signal", shape_d),
            age=l("age"),
            last_active=f("last_active", shape1),
            alive=b("alive", False),
            lesioned=b("lesioned", False),
            birth_step=bf("birth_step"),
            n_allocated=n,
            max_cells=max_cells,
        )


SYNAPSE_FLOAT_FIELDS = (
    "weight",
    "eligibility",
    "last_active",
    "structural_strength",
)
SYNAPSE_LONG_FIELDS = ("source", "target", "delay", "age", "birth_step")


@dataclass
class SynapseState:
    source: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor
    delay: torch.Tensor
    age: torch.Tensor
    eligibility: torch.Tensor
    last_active: torch.Tensor
    structural_strength: torch.Tensor
    birth_step: torch.Tensor

    def __len__(self) -> int:
        return int(self.source.shape[0])

    @staticmethod
    def empty(device: torch.device, dtype: torch.dtype) -> "SynapseState":
        f = torch.empty(0, dtype=dtype, device=device)
        l = torch.empty(0, dtype=torch.long, device=device)
        return SynapseState(
            source=l,
            target=l.clone(),
            weight=f,
            delay=l.clone(),
            age=l.clone(),
            eligibility=f.clone(),
            last_active=f.clone(),
            structural_strength=f.clone(),
            birth_step=l.clone(),
        )

    def detach(self) -> None:
        for name in SYNAPSE_FLOAT_FIELDS + SYNAPSE_LONG_FIELDS:
            setattr(self, name, getattr(self, name).detach())

    def index_select(self, idx: torch.Tensor) -> "SynapseState":
        return SynapseState(
            **{name: getattr(self, name).index_select(0, idx) for name in SYNAPSE_FLOAT_FIELDS + SYNAPSE_LONG_FIELDS}
        )

    def replace(self, **kwargs: torch.Tensor) -> "SynapseState":
        from dataclasses import replace

        return replace(self, **kwargs)

    def mask_select(self, mask: torch.Tensor) -> "SynapseState":
        return self.index_select(torch.nonzero(mask, as_tuple=False).squeeze(-1))

    def clone(self, device: torch.device | None = None) -> "SynapseState":
        dev = device or self.weight.device
        return SynapseState(
            **{name: getattr(self, name).detach().to(dev).clone() for name in SYNAPSE_FLOAT_FIELDS + SYNAPSE_LONG_FIELDS}
        )

    def to(self, device: torch.device, dtype: torch.dtype | None = None) -> "SynapseState":
        dt = dtype or self.weight.dtype
        out = {}
        for name in SYNAPSE_FLOAT_FIELDS:
            out[name] = getattr(self, name).to(device=device, dtype=dt)
        for name in SYNAPSE_LONG_FIELDS:
            out[name] = getattr(self, name).to(device=device, dtype=torch.long)
        return SynapseState(**out)

    def state_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name).detach().cpu() for name in SYNAPSE_FLOAT_FIELDS + SYNAPSE_LONG_FIELDS}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any], device: torch.device, dtype: torch.dtype) -> "SynapseState":
        return cls(
            **{
                name: state[name].to(device=device, dtype=(torch.long if name in SYNAPSE_LONG_FIELDS else dtype)).clone()
                for name in SYNAPSE_FLOAT_FIELDS + SYNAPSE_LONG_FIELDS
            }
        )

    @staticmethod
    def concatenate(items: list["SynapseState"], device: torch.device, dtype: torch.dtype) -> "SynapseState":
        non_empty = [s for s in items if len(s) > 0]
        if not non_empty:
            return SynapseState.empty(device, dtype)
        kwargs = {}
        for name in SYNAPSE_FLOAT_FIELDS + SYNAPSE_LONG_FIELDS:
            kwargs[name] = torch.cat([getattr(s, name) for s in non_empty], dim=0)
        return SynapseState(**kwargs)


@dataclass
class OrganismState:
    cells: CellState
    synapses: SynapseState
    lifetime_step: int
    phase: str
    geometry_version: int
    dev_ticks: int = 0

    def detach(self) -> None:
        self.cells.detach()
        self.synapses.detach()

    def clone(self, device: torch.device | None = None) -> "OrganismState":
        return OrganismState(
            cells=self.cells.clone(device),
            synapses=self.synapses.clone(device),
            lifetime_step=self.lifetime_step,
            phase=self.phase,
            geometry_version=self.geometry_version,
            dev_ticks=self.dev_ticks,
        )

    def validate(self, cfg, check_unique: bool = True) -> None:
        c = self.cells
        s = self.synapses
        n_alloc = c.n_allocated
        assert c.max_cells == cfg.budgets.max_cells or c.max_cells >= n_alloc, "cell capacity inconsistent"
        assert n_alloc <= c.max_cells <= cfg.budgets.max_cells, "n_allocated exceeds max_cells budget"
        assert self.phase in ("developing", "mature"), f"unknown phase {self.phase}"
        assert len(s) <= cfg.budgets.max_synapses, f"synapse budget exceeded: {len(s)}"
        if len(s) > 0:
            assert int(s.source.min()) >= 0 and int(s.target.min()) >= 0, "negative synapse index"
            assert int(s.source.max()) < n_alloc and int(s.target.max()) < n_alloc, "synapse index out of range"
            assert not torch.any(s.source == s.target), "self-loop synapse found"
            alive = c.alive[:n_alloc]
            assert bool(torch.all(alive[s.source])) and bool(torch.all(alive[s.target])), "synapse touches dead cell"
            # degree checks via bincount (O(N + E), never dense N x N)
            in_deg = torch.bincount(s.target, minlength=n_alloc)
            out_deg = torch.bincount(s.source, minlength=n_alloc)
            assert int(in_deg.max()) <= cfg.budgets.max_in_degree, "max_in_degree exceeded"
            assert int(out_deg.max()) <= cfg.budgets.max_out_degree, "max_out_degree exceeded"
            for t in (s.weight, s.eligibility, s.structural_strength):
                assert bool(torch.isfinite(t).all()), "non-finite synapse tensor"
            if check_unique:
                keys = s.source * n_alloc + s.target
                uniq = torch.unique(keys)
                assert uniq.numel() == keys.numel(), "duplicate (source, target) synapse found"
        assert bool(torch.isfinite(c.hidden[:n_alloc]).all()), "non-finite hidden state"
        assert bool(torch.isfinite(c.activation[:n_alloc]).all()), "non-finite activation"
