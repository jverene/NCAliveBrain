"""Coupled tick stepper for the microcircuit engine (pure torch/numpy, no FastAPI)."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch

from ncalive_brain.checkpoint import CHECKPOINT_FORMAT_VERSION, code_version, cpu_clone_tree
from ncalive_brain.devices import resolve_device, resolve_dtype
from ncalive_brain.events import EventBus
from ncalive_brain.microcircuit.channels import ChannelRegistry
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.delivery import (
    compute_arriving_pairs,
    compute_extended_delivery,
    compute_synaptic_delivery,
)
from ncalive_brain.microcircuit.plant import sample_background_conductances, step_plant_physics
from ncalive_brain.microcircuit.plasticity import LocalRuleInterface, apply_plasticity_at_tick, build_local_rule
from ncalive_brain.microcircuit.state import MicrocircuitState, Topology, build_topology_for_config
from ncalive_brain.rng import RngBundle


class MicrocircuitEngine:
    engine_kind = "microcircuit"

    def __init__(
        self,
        cfg: MicrocircuitConfig,
        B: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        topology: Topology | None = None,
        rule: LocalRuleInterface | None = None,
        init_tick: int = 0,
    ):
        cfg.validate()
        self.cfg = cfg
        self.B = int(B)
        self.device = resolve_device(device, strict=False) if isinstance(device, str) else (device or resolve_device(cfg.device, strict=False))
        self.dtype = dtype or resolve_dtype(cfg.dtype)
        self.reg = ChannelRegistry(cfg)

        topo_rng = RngBundle(cfg.seed + 7919)
        self.topo = (
            topology.to(self.device, self.dtype)
            if topology is not None
            else build_topology_for_config(cfg, topo_rng.np, self.device, self.dtype)
        )

        self.master_rng = RngBundle(cfg.seed)
        self.rng_state_init = self.master_rng.fork("mc_state_init")
        self.rng_bg = self.master_rng.fork("mc_bg")
        self.rng_release = self.master_rng.fork("mc_release")
        self.rng_interv = self.master_rng.fork("mc_intervention")

        self.state = MicrocircuitState(
            cfg, self.reg, self.topo, self.B, self.device, self.dtype, self.rng_state_init, init_tick=init_tick
        )
        self.rule = rule or build_local_rule(cfg, self.reg, self.device, self.dtype)
        self.rule.sync_tau_to_state(self.state)

        self.events = EventBus(capacity=20_000)
        if (cfg.mechanisms.spine_turnover or cfg.mechanisms.structural_birth) and self.B != 1:
            raise ValueError("mechanisms.spine_turnover / structural_birth require B=1 runtime engine")
        self.synapses_revision = 0
        self._neuro_drive_source = torch.zeros((self.B, 3), device=self.device, dtype=self.dtype)
        self._neuro_drive_ticks = torch.zeros((3,), dtype=torch.long, device=self.device)
        self._neuro_spatial_source = torch.zeros((self.B, self.N, 3), device=self.device, dtype=self.dtype)
        self._neuro_spatial_ticks = torch.zeros((3,), dtype=torch.long, device=self.device)
        self.plasticity_enabled = bool(cfg.plasticity.plasticity_enabled)
        self.modulator_gain = 1.0
        self.dense_reference = False
        self.task: Any = None
        self.stim_buffer = torch.zeros((self.B, self.N), device=self.device, dtype=self.dtype)
        self.last_sensory_drive = torch.zeros((self.B, self.N), device=self.device, dtype=self.dtype)
        self.n_nan_events = 0
        self._nonfinite_checked_ticks = 0

    @property
    def N(self) -> int:
        return int(self.topo.N)

    @property
    def E(self) -> int:
        return int(self.topo.E)

    @property
    def tick(self) -> int:
        return int(self.state.tick)

    def set_task(self, task: Any | None) -> None:
        self.task = task

    def stim_neuromodulator(
        self,
        field: str,
        amount_per_tick: float,
        duration_ms: float = 50.0,
        cell_ids: list[int] | None = None,
    ) -> None:
        """Inject source drive `amount_per_tick` into neuromodulator field (DA/ACh/NE) for duration_ms.

        If cell_ids is None, source is global per organism (`state.neuro_ext_drive`); if cell_ids
        given, source is spatially localized to those soma cells (`state.neuro_spatial_drive`)
        and then diffuses/decays physically. Checkpointed/cloned schedule. Requires
        mechanisms.neuromod_fields=True.
        """
        if not self.cfg.mechanisms.neuromod_fields:
            raise ValueError("stim_neuromodulator requires mechanisms.neuromod_fields=True")
        slot = {"DA": 0, "ACh": 1, "NE": 2}.get(str(field))
        if slot is None:
            raise ValueError(f"unknown neuromodulator field {field!r}; expected DA, ACh, or NE")
        n_ticks = max(1, int(round(float(duration_ms) / float(self.cfg.plant.dt_ms))))
        if cell_ids is None:
            self._neuro_drive_source[:, slot] = float(amount_per_tick)
            self._neuro_drive_ticks[slot] = n_ticks
        else:
            ids = sorted(set(int(i) for i in cell_ids))
            if any(i < 0 or i >= self.N for i in ids):
                raise ValueError(f"cell_ids out of range in [0, {self.N})")
            idx_t = torch.tensor(ids, dtype=torch.long, device=self.device)
            self._neuro_spatial_source[:, idx_t, slot] = float(amount_per_tick)
            self._neuro_spatial_ticks[slot] = n_ticks
        self.events.emit(
            self.tick, "neuromodulation", f"stim_{field}",
            values={"field": field, "amount_per_tick": float(amount_per_tick), "duration_ms": float(duration_ms), "n_ticks": n_ticks, "spatial": cell_ids is not None},
        )

    def stimulate_cells(self, cell_ids: list[int] | None = None, amplitude: float | None = None, duration_ms: float = 20.0) -> int:
        """Add external excitatory drive to selected cells (sensory/stimulation input, not synaptic edit)."""
        amp = float(amplitude if amplitude is not None else self.cfg.task.cue_amplitude)
        dur = max(float(duration_ms), self.cfg.plant.dt_ms)
        tau_stim = float(self.cfg.params.get("stim_tau_ms", 15.0))
        peak_scale = dur / tau_stim if dur > tau_stim else dur / float(self.cfg.plant.dt_ms)
        bump = amp * max(1.0, peak_scale * 0.2)
        if cell_ids is None:
            self.stim_buffer += bump
            n = self.N
        else:
            idx = torch.tensor([int(c) for c in cell_ids], dtype=torch.long, device=self.device)
            for b in range(self.B):
                self.stim_buffer[b].index_add_(0, idx, torch.full((len(idx),), bump, device=self.device, dtype=self.dtype))
            n = len(cell_ids)
        self.events.emit(self.tick, "stimulation", "external_drive", ids={"cell_count": int(n)}, values={"amplitude": amp, "duration_ms": dur})
        return int(n)

    def step_one(self, surrogate: bool = False, surrogate_temp: float = 2.0) -> torch.Tensor:
        st = self.state
        t = int(st.tick)
        cfg = self.cfg

        if cfg.mechanisms.neuromod_fields:
            active = (self._neuro_drive_ticks > 0).to(device=self.device, dtype=self.dtype).unsqueeze(0)
            st.neuro_ext_drive = self._neuro_drive_source.to(device=st.neuro_ext_drive.device, dtype=st.neuro_ext_drive.dtype) * active
            self._neuro_drive_ticks = torch.clamp(self._neuro_drive_ticks - 1, min=0)
            sp_active = (self._neuro_spatial_ticks > 0).to(device=self.device, dtype=self.dtype).view(1, 1, 3)
            st.neuro_spatial_drive = self._neuro_spatial_source.to(device=st.neuro_spatial_drive.device, dtype=st.neuro_spatial_drive.dtype) * sp_active
            self._neuro_spatial_ticks = torch.clamp(self._neuro_spatial_ticks - 1, min=0)

        task_sensory: torch.Tensor | None = None
        m_local_inject: torch.Tensor | None = None
        if self.task is not None:
            task_sensory = self.task.prepare_tick(self)
            m_local_inject = getattr(self.task, "m_local_inject", None)

        if (cfg.mechanisms.spine_turnover or cfg.mechanisms.structural_birth) and t > 0 and (t % int(cfg.mech.structural_interval_ticks)) == 0:
            from ncalive_brain.microcircuit.structural import run_structural_rewire
            run_structural_rewire(self, rng_np=self.rng_interv.np)

        rp = float(cfg.plasticity.release_prob)
        b_arr, e_arr = compute_arriving_pairs(st, tick=t)
        syn_gb = None
        if cfg.mechanisms.stp or cfg.mechanisms.gabab:
            syn_a, syn_n, syn_g, syn_gb = compute_extended_delivery(
                st,
                tick=t,
                release_rng=self.rng_release if rp < 1.0 else None,
                release_prob=rp,
                arrival_pairs=(b_arr, e_arr),
            )
        else:
            syn_a, syn_n, syn_g, _, _ = compute_synaptic_delivery(
                st,
                tick=t,
                release_rng=self.rng_release if rp < 1.0 else None,
                release_prob=rp,
                arrival_pairs=(b_arr, e_arr),
            )
        bg_a, bg_i = sample_background_conductances(cfg, self.B, self.N, self.device, self.dtype, self.rng_bg)
        if float(cfg.graph.thalamic_input_hz) > 0.0 and float(cfg.graph.thalamic_input_q) > 0.0:
            from ncalive_brain.microcircuit.laminar import thalamic_rate_factor_per_cell
            fac = torch.tensor(
                thalamic_rate_factor_per_cell(self.topo.phenotype_cell),
                device=self.device,
                dtype=torch.float32,
            )
            lam_th = float(cfg.graph.thalamic_input_hz) * fac * float(cfg.plant.dt_ms) / 1000.0
            lam_b = lam_th.unsqueeze(0).expand(self.B, -1).cpu().to(torch.float32)
            k_th = torch.poisson(lam_b, generator=self.rng_bg.torch).to(device=self.device, dtype=self.dtype)
            bg_a = bg_a + k_th * float(cfg.graph.thalamic_input_q)
        bg_n = torch.zeros_like(bg_a)

        sensory = self.stim_buffer + (task_sensory if task_sensory is not None else 0.0)
        self.last_sensory_drive = sensory.detach() if torch.is_grad_enabled() else sensory

        spike_out = step_plant_physics(
            st,
            syn_a,
            syn_n,
            syn_g,
            bg_a,
            bg_n,
            bg_i,
            sensory_d_ampa=sensory,
            m_local_inject=m_local_inject,
            surrogate=surrogate,
            surrogate_temp=surrogate_temp,
            syn_d_gabab=syn_gb,
        )

        touch_m_local = cfg.plasticity.mech_mod_source in ("m_local", "DA")
        local_mod_ch = "DA" if cfg.plasticity.mech_mod_source == "DA" else "m_local"
        touch_m_env = "mod_env" in self.reg.allowed_groups
        apply_plasticity_at_tick(
            st,
            self.rule,
            tick=t,
            modulator_gain=self.modulator_gain,
            touch_m_local=touch_m_local,
            touch_m_env=touch_m_env,
            plasticity_enabled=self.plasticity_enabled,
            dense_reference=self.dense_reference,
            arrival_pairs=(b_arr, e_arr),
            local_mod_channel=local_mod_ch,
        )

        tau_stim = float(cfg.params.get("stim_tau_ms", 15.0))
        self.stim_buffer = self.stim_buffer * math.exp(-float(cfg.plant.dt_ms) / tau_stim)
        st.tick = t + 1
        st.counters["ticks"] += 1
        return spike_out

    def step(self, n: int = 1, check_nonfinite: bool = True) -> None:
        for _ in range(int(n)):
            self.step_one()
        if check_nonfinite:
            self.check_nonfinite()

    def check_nonfinite(self) -> bool:
        with torch.no_grad():
            ok = bool(
                torch.isfinite(self.state.cell_ch).all().item()
                and torch.isfinite(self.state.edge_ch).all().item()
            )
        if not ok:
            self.n_nan_events += 1
            self.events.emit(self.tick, "numerical_warning", "nonfinite_detected")
        self._nonfinite_checked_ticks += 1
        return ok

    def materialized_edge_ch(self, t: int | None = None) -> torch.Tensor:
        """Return full [B, E, C_edge] edge channel values materialized at tick t (does not mutate)."""
        t_now = self.state.tick if t is None else int(t)
        elapsed_ms = (t_now - self.state.edge_last_t).to(self.dtype) * self.state.dt_ms
        rates = self.state.effective_decay_rates()
        with torch.no_grad():
            fac = torch.exp(-elapsed_ms.unsqueeze(-1) * rates.view(1, 1, -1))
            if self.state._has_affine:
                tgt = self.state.equilibrium_target.view(1, 1, -1)
                return tgt + (self.state.edge_ch - tgt) * fac
            return self.state.edge_ch * fac

    def rule_manifest_fields(self) -> dict[str, Any]:
        return {
            "arm": getattr(self.rule, "arm", self.cfg.plasticity.rule_origin),
            "mechanism_origin": getattr(self.rule, "mechanism_origin", "unknown"),
            "training_signal": getattr(self.rule, "training_signal", "unknown"),
            "input_diet": {
                "mode": self.cfg.input_diet.mode,
                "allowed_groups": list(self.reg.allowed_groups),
                "K_latent": int(self.cfg.input_diet.K_latent),
            },
            "latent_tau_prior": self.cfg.input_diet.latent_tau_prior,
            "f_theta_frozen": all(
                (not p.requires_grad) for m in self.rule.trainable_modules() for p in m.parameters()
            ),
        }

    def clone(self, detach_task_rng: bool = False) -> "MicrocircuitEngine":
        other = MicrocircuitEngine.__new__(MicrocircuitEngine)
        other.cfg = copy.deepcopy(self.cfg)
        other.B = self.B
        other.device = self.device
        other.dtype = self.dtype
        other.reg = self.reg
        other.topo = self.topo  # topology tensors treated read-only in clone
        other.master_rng = self.master_rng.clone()
        other.rng_state_init = self.rng_state_init.clone()
        other.rng_bg = self.rng_bg.clone()
        other.rng_release = self.rng_release.clone()
        other.rng_interv = self.rng_interv.clone()
        other.state = self.state.clone_shallow_tensors()
        other.rule = copy.deepcopy(self.rule)
        other.events = EventBus(capacity=self.events.capacity)
        other.events.load_state_dict(self.events.state_dict())
        other.plasticity_enabled = bool(self.plasticity_enabled)
        other.synapses_revision = int(self.synapses_revision)
        other._neuro_drive_source = self._neuro_drive_source.clone()
        other._neuro_drive_ticks = self._neuro_drive_ticks.clone()
        other._neuro_spatial_source = self._neuro_spatial_source.clone()
        other._neuro_spatial_ticks = self._neuro_spatial_ticks.clone()
        other.modulator_gain = float(self.modulator_gain)
        other.dense_reference = bool(self.dense_reference)
        if self.task is None:
            other.task = None
        elif hasattr(self.task, "clone"):
            other.task = self.task.clone()
        else:
            other.task = copy.deepcopy(self.task)
        other.stim_buffer = self.stim_buffer.clone()
        other.last_sensory_drive = self.last_sensory_drive.clone()
        other.n_nan_events = int(self.n_nan_events)
        other._nonfinite_checked_ticks = int(self._nonfinite_checked_ticks)
        return other

    def state_dict(self) -> dict[str, Any]:
        return cpu_clone_tree(
            {
                "kind": "mc_engine",
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "code_version": code_version(),
                "config": self.cfg.to_dict(),
                "B": self.B,
                "state": self.state.state_dict(),
                "rule": self.rule.state_dict(),
                "master_rng": self.master_rng.state_dict(),
                "rng_state_init": self.rng_state_init.state_dict(),
                "rng_bg": self.rng_bg.state_dict(),
                "rng_release": self.rng_release.state_dict(),
                "rng_interv": self.rng_interv.state_dict(),
                "events": self.events.state_dict(),
                "plasticity_enabled": self.plasticity_enabled,
                "synapses_revision": self.synapses_revision,
                "neuro_drive_source": self._neuro_drive_source,
                "neuro_drive_ticks": self._neuro_drive_ticks,
                "neuro_spatial_source": self._neuro_spatial_source,
                "neuro_spatial_ticks": self._neuro_spatial_ticks,
                "modulator_gain": self.modulator_gain,
                "dense_reference": self.dense_reference,
                "stim_buffer": self.stim_buffer,
                "task": self.task.state_dict() if self.task is not None and hasattr(self.task, "state_dict") else None,
                "n_nan_events": self.n_nan_events,
            }
        )

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        if sd.get("kind") != "mc_engine":
            raise ValueError(f"not a microcircuit engine checkpoint: kind={sd.get('kind')!r}")
        self.rule.load_state_dict(sd["rule"])
        self.state.load_state_dict(sd["state"])
        self.topo = self.state.topo
        self.master_rng.load_state_dict(sd["master_rng"])
        self.rng_state_init.load_state_dict(sd["rng_state_init"])
        self.rng_bg.load_state_dict(sd["rng_bg"])
        self.rng_release.load_state_dict(sd["rng_release"])
        self.rng_interv.load_state_dict(sd["rng_interv"])
        self.events.load_state_dict(sd["events"])
        self.plasticity_enabled = bool(sd["plasticity_enabled"])
        self.synapses_revision = int(sd.get("synapses_revision", 0))
        if "neuro_drive_source" in sd:
            self._neuro_drive_source = sd["neuro_drive_source"].to(device=self.device, dtype=self.dtype).clone()
            self._neuro_drive_ticks = sd["neuro_drive_ticks"].to(device=self.device, dtype=torch.long).clone()
        if "neuro_spatial_source" in sd:
            self._neuro_spatial_source = sd["neuro_spatial_source"].to(device=self.device, dtype=self.dtype).clone()
            self._neuro_spatial_ticks = sd["neuro_spatial_ticks"].to(device=self.device, dtype=torch.long).clone()
        self.modulator_gain = float(sd["modulator_gain"])
        self.dense_reference = bool(sd.get("dense_reference", False))
        self.stim_buffer = sd["stim_buffer"].to(device=self.device, dtype=self.dtype).clone()
        if self.task is not None and sd.get("task") is not None and hasattr(self.task, "load_state_dict"):
            self.task.load_state_dict(sd["task"])
        self.n_nan_events = int(sd.get("n_nan_events", 0))

    def save_checkpoint(self, path: str, extra: dict[str, Any] | None = None) -> float:
        from ncalive_brain.checkpoint import save_checkpoint_file
        payload = self.state_dict()
        if extra:
            payload["extra"] = cpu_clone_tree(extra)
        ms = save_checkpoint_file(payload, path)
        self.events.emit(self.tick, "checkpoint", "save", values={"path": str(path), "ms": ms})
        return ms

    def load_checkpoint(self, path: str, map_location: str | torch.device = "cpu") -> dict[str, Any]:
        from ncalive_brain.checkpoint import load_checkpoint_file
        payload = load_checkpoint_file(path, map_location=map_location)
        self.load_state_dict(payload)
        self.events.emit(self.tick, "checkpoint", "load", values={"path": str(path)})
        return payload
