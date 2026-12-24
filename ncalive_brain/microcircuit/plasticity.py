"""Local rule interface, mechanistic A, learned f_theta heads (B/E), hybrid C, and touch sets.

Locality and noninterference guarantees:
- Edge deltas for eids depend ONLY on mat_vals for those eids, local pre/post event
  indicators for those eids, and (if group 'mod_env' is allowed) environmental m_env.
  Plain Linear layers only (no BatchNorm across edges/organisms).
- Masked input groups are never read in assemble_edge_inputs, and M_env never drives
  touch_mask when 'mod_env' is not an allowed input group (prevents reward-timing
  side-channel leakage through update scheduling).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from ncalive_brain.microcircuit.channels import ChannelRegistry, initial_latent_taus_ms
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.delivery import compute_arriving_edges
from ncalive_brain.microcircuit.state import MicrocircuitState, csr_select_data


def learned_out_names(cfg: MicrocircuitConfig) -> list[str]:
    names = ["s_ampa", "s_nmda", "s_gaba"]
    if cfg.plasticity.rule_origin == "B" and cfg.channels.mech_edge_traces:
        names += ["pre_trace", "post_trace", "elig"]
    names += [f"e_lat_{k}" for k in range(int(cfg.input_diet.K_latent))]
    return names


class EdgePlasticityNet(nn.Module):
    """Shared local edge MLP producing per-event impulse deltas (strictly per-edge inputs)."""

    def __init__(
        self,
        cfg: MicrocircuitConfig,
        reg: ChannelRegistry,
        out_names: list[str],
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.out_names = list(out_names)
        d = cfg.input_diet
        in_dim = reg.n_edge_in
        hid = int(d.edge_hidden)
        act_cls = {"tanh": nn.Tanh, "silu": nn.SiLU, "relu": nn.ReLU}[d.edge_activation]
        rule_seed = int(cfg.params.get("rule_init_seed", int(cfg.seed) * 1000003 + 55001)) % (2**63 - 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(rule_seed)
            layers: list[nn.Module] = [nn.Linear(in_dim, hid), act_cls()]
            for _ in range(int(d.edge_layers) - 1):
                layers += [nn.Linear(hid, hid), act_cls()]
            last = nn.Linear(hid, len(self.out_names))
            init_std = float(cfg.params.get("edge_init_out_std", 0.0))
            if init_std > 0:
                nn.init.normal_(last.weight, mean=0.0, std=init_std)
            else:
                nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
            layers.append(last)
            self.mlp = nn.Sequential(*layers).to(dtype=dtype)

        tau_init = initial_latent_taus_ms(cfg)
        log_tau = np.log(tau_init) if len(tau_init) > 0 else np.zeros(0, dtype=np.float64)
        self.log_tau = nn.Parameter(
            torch.tensor(log_tau, dtype=dtype),
            requires_grad=bool(d.learn_log_tau),
        )

        gains = []
        for name in self.out_names:
            if name in ("s_ampa", "s_nmda", "s_gaba"):
                gains.append(float(cfg.plasticity.learn_ds_gain))
            elif name.startswith("e_lat_"):
                gains.append(float(cfg.plasticity.learn_lat_gain))
            else:
                gains.append(float(cfg.params.get("trace_out_gain", 2.0)))
        self.register_buffer("out_gains", torch.tensor(gains, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.mlp(x)
        return torch.tanh(raw) * self.out_gains


class LocalRuleInterface:
    arm: str = "A"
    mechanism_origin: str = "mechanistic_teacher"
    training_signal: str = "none_mechanistic"

    def __init__(self, cfg: MicrocircuitConfig, reg: ChannelRegistry):
        self.cfg = cfg
        self.reg = reg

    def parameters(self) -> list[nn.Parameter]:
        return []

    def trainable_modules(self) -> list[nn.Module]:
        return []

    def set_frozen(self, frozen: bool) -> None:
        for m in self.trainable_modules():
            if frozen:
                m.eval()
            else:
                m.train()
            for p in m.parameters():
                p.requires_grad_(not frozen)

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        return

    def sync_tau_to_state(self, state: MicrocircuitState) -> None:
        return

    def assemble_edge_inputs(
        self,
        state: MicrocircuitState,
        eids: torch.Tensor,
        mat_vals: torch.Tensor,
        pre_event: torch.Tensor,
        post_spike: torch.Tensor,
        modulator_gain: float = 1.0,
    ) -> torch.Tensor:
        reg = self.reg
        topo = state.topo
        d = self.cfg.input_diet
        src_e = topo.edge_src[eids]
        dst_e = topo.edge_dst[eids]
        B, K = mat_vals.shape[0], mat_vals.shape[1]
        cols: list[torch.Tensor] = []
        for grp in reg.allowed_groups:
            if grp == "edge_strength":
                cols.append(mat_vals[..., reg.strength_indices] / float(d.strength_scale))
            elif grp == "pre_event":
                cols.append(pre_event.unsqueeze(-1))
            elif grp == "post_event":
                cols.append(post_spike.unsqueeze(-1))
            elif grp == "pre_rate":
                rf = state.cell_ch[:, src_e, reg.c_idx("rate_fast")] * float(d.rate_scale_ms)
                cols.append(rf.unsqueeze(-1))
            elif grp == "post_rate":
                rf = state.cell_ch[:, dst_e, reg.c_idx("rate_fast")] * float(d.rate_scale_ms)
                cols.append(rf.unsqueeze(-1))
            elif grp == "post_v":
                vv = (state.cell_ch[:, dst_e, reg.c_idx("v")] - float(self.cfg.plant.v_leak)) / float(d.post_v_scale)
                cols.append(vv.unsqueeze(-1))
            elif grp == "edge_latent":
                if len(reg.latent_indices) > 0:
                    cols.append(mat_vals[..., reg.latent_indices])
            elif grp == "mod_env":
                m = state.m_env * float(modulator_gain) * float(d.mod_env_scale)
                cols.append(m.unsqueeze(-1).expand(B, K).unsqueeze(-1))
            elif grp in ("pre_trace", "post_trace", "elig"):
                cols.append(mat_vals[..., reg.mech_trace_indices[grp]].unsqueeze(-1))
            else:
                raise ValueError(f"unhandled input group {grp!r}")
        if not cols:
            return torch.zeros((B, K, 0), device=state.device, dtype=state.dtype)
        return torch.cat(cols, dim=-1)

    def compute_delta(
        self,
        state: MicrocircuitState,
        eids: torch.Tensor,
        mat_vals: torch.Tensor,
        pre_event: torch.Tensor,
        post_spike: torch.Tensor,
        tick: int,
        modulator_gain: float,
        touched_b: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


class MechanisticRule(LocalRuleInterface):
    """Arm A: local pre/post traces + STDP-window eligibility modulated by M_env (or m_local).

    Lazy event-driven equations (exact between touches via exponential decay on
    pre_trace/post_trace/elig, with impulses applied at touches):
      pre arrival at synapse:   pre_trace += 1,  elig += -a_minus * post_trace_old
      post spike at cell:       post_trace += 1, elig += +a_plus * (pre_trace_old + pre_event)
      on any touch with M != 0: relative strength update ds_rel = mech_lr * M * elig_now,
                                applied multiplicatively to s_* (mech_mult_soft) and clamped.
    """

    arm = "A"
    mechanism_origin = "mechanistic_teacher"
    training_signal = "none_mechanistic_local_equations"

    def __init__(self, cfg: MicrocircuitConfig, reg: ChannelRegistry):
        super().__init__(cfg, reg)
        for name in ("pre_trace", "post_trace", "elig"):
            if name not in reg.mech_trace_indices:
                raise ValueError(f"MechanisticRule requires edge channel {name} (set mech_edge_traces=True)")

    def compute_delta(
        self,
        state: MicrocircuitState,
        eids: torch.Tensor,
        mat_vals: torch.Tensor,
        pre_event: torch.Tensor,
        post_spike: torch.Tensor,
        tick: int,
        modulator_gain: float,
        touched_b: torch.Tensor,
    ) -> torch.Tensor:
        pl = self.cfg.plasticity
        reg = self.reg
        B, K = pre_event.shape
        zeros = torch.zeros_like(pre_event)

        pre_old = mat_vals[..., reg.mech_trace_indices["pre_trace"]]
        post_old = mat_vals[..., reg.mech_trace_indices["post_trace"]]
        elig_old = mat_vals[..., reg.mech_trace_indices["elig"]]

        d_pre = pre_event
        d_post = post_spike
        d_elig = (
            float(pl.mech_a_plus) * post_spike * (pre_old + pre_event)
            - float(pl.mech_a_minus) * pre_event * post_old
        )
        elig_now = elig_old + d_elig

        if pl.mech_mod_source == "m_env":
            m_sig = (state.m_env * float(modulator_gain)).unsqueeze(1).expand(B, K)
        else:
            dst_e = state.topo.edge_dst[eids]
            m_sig = state.cell_ch[:, dst_e, reg.c_idx("m_local")] * float(modulator_gain)

        ds = float(pl.mech_lr) * m_sig * elig_now
        exc = state.topo.edge_src_is_exc[eids].unsqueeze(0)

        s_ampa0 = mat_vals[..., reg.e_idx("s_ampa")]
        s_nmda0 = mat_vals[..., reg.e_idx("s_nmda")]
        s_gaba0 = mat_vals[..., reg.e_idx("s_gaba")]
        if pl.mech_mult_soft:
            d_ampa = ds * exc * s_ampa0
            d_nmda = ds * exc * s_nmda0
            d_gaba = ds * (1.0 - exc) * s_gaba0
        else:
            d_ampa = ds * exc
            d_nmda = ds * exc
            d_gaba = ds * (1.0 - exc)

        s_ampa1 = torch.clamp(s_ampa0 + d_ampa, min=float(pl.s_min), max=float(pl.s_max_ampa))
        s_nmda1 = torch.clamp(s_nmda0 + d_nmda, min=float(pl.s_min), max=float(pl.s_max_nmda))
        s_gaba1 = torch.clamp(s_gaba0 + d_gaba, min=float(pl.s_min), max=float(pl.s_max_gaba))

        d_map = {
            "s_ampa": s_ampa1 - s_ampa0,
            "s_nmda": s_nmda1 - s_nmda0,
            "s_gaba": s_gaba1 - s_gaba0,
            "pre_trace": d_pre,
            "post_trace": d_post,
            "elig": d_elig,
        }
        mask_2d = touched_b.to(pre_event.dtype)
        cols = [(d_map.get(name, zeros) * mask_2d).unsqueeze(-1) for name in reg.edge_names]
        return torch.cat(cols, dim=-1)


class LearnedRule(LocalRuleInterface):
    """Arm E (or standalone B learned head): pure learned edge impulses from diet-permitted inputs."""

    def __init__(
        self,
        cfg: MicrocircuitConfig,
        reg: ChannelRegistry,
        device: torch.device,
        dtype: torch.dtype,
        out_names: list[str] | None = None,
    ):
        super().__init__(cfg, reg)
        self.arm = cfg.input_diet.mode if cfg.plasticity.rule_origin == "E" else cfg.plasticity.rule_origin
        self.mechanism_origin = (
            "meta_learned_functional_objective"
            if cfg.plasticity.rule_origin == "E"
            else "distilled_from_teacher"
        )
        self.training_signal = (
            "functional_objective_only" if cfg.plasticity.rule_origin == "E" else "teacher_transition_regression"
        )
        self.out_names = list(out_names) if out_names is not None else learned_out_names(cfg)
        self.model = EdgePlasticityNet(cfg, reg, self.out_names, dtype=dtype).to(device=device)
        if self.model.log_tau.device != device:
            self.model.to(device=device)

    def parameters(self) -> list[nn.Parameter]:
        return list(self.model.parameters())

    def trainable_modules(self) -> list[nn.Module]:
        return [self.model]

    def state_dict(self) -> dict[str, Any]:
        from ncalive_brain.checkpoint import cpu_clone_tree
        return cpu_clone_tree({"model": self.model.state_dict(), "out_names": list(self.out_names)})

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.model.load_state_dict(sd["model"])

    def sync_tau_to_state(self, state: MicrocircuitState) -> None:
        if self.model.log_tau.numel() > 0:
            state.tau_base_ms = self.model.log_tau.detach().exp().to(device=state.device, dtype=state.dtype).clone()

    def raw_output_map(
        self,
        state: MicrocircuitState,
        eids: torch.Tensor,
        mat_vals: torch.Tensor,
        pre_event: torch.Tensor,
        post_spike: torch.Tensor,
        modulator_gain: float,
    ) -> dict[str, torch.Tensor]:
        B, K = pre_event.shape
        x = self.assemble_edge_inputs(state, eids, mat_vals, pre_event, post_spike, modulator_gain=modulator_gain)
        out = self.model(x)
        state.counters["edge_head_rows_evaluated"] += int(B * K)
        exc = state.topo.edge_src_is_exc[eids].unsqueeze(0).to(out.dtype)
        by_name: dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.out_names):
            col = out[..., i]
            if name in ("s_ampa", "s_nmda"):
                col = col * exc
            elif name == "s_gaba":
                col = col * (1.0 - exc)
            by_name[name] = col
        return by_name

    def compute_delta(
        self,
        state: MicrocircuitState,
        eids: torch.Tensor,
        mat_vals: torch.Tensor,
        pre_event: torch.Tensor,
        post_spike: torch.Tensor,
        tick: int,
        modulator_gain: float,
        touched_b: torch.Tensor,
    ) -> torch.Tensor:
        B, K = pre_event.shape
        C = self.reg.n_edge
        if K == 0:
            return torch.zeros((B, 0, C), device=state.device, dtype=state.dtype)
        by_name = self.raw_output_map(state, eids, mat_vals, pre_event, post_spike, modulator_gain)
        pl = self.cfg.plasticity
        mask_2d = touched_b.to(mat_vals.dtype)
        cols = []
        for ch_name in self.reg.edge_names:
            if ch_name in by_name:
                val = mat_vals[..., self.reg.e_idx(ch_name)]
                if ch_name in ("s_ampa", "s_nmda", "s_gaba"):
                    smax = pl.s_max_ampa if ch_name == "s_ampa" else (pl.s_max_nmda if ch_name == "s_nmda" else pl.s_max_gaba)
                    new_s = torch.clamp(val + by_name[ch_name], min=float(pl.s_min), max=float(smax))
                    cols.append(((new_s - val) * mask_2d).unsqueeze(-1))
                else:
                    cols.append((by_name[ch_name] * mask_2d).unsqueeze(-1))
            else:
                cols.append(torch.zeros((B, K, 1), device=mat_vals.device, dtype=mat_vals.dtype))
        return torch.cat(cols, dim=-1)


class HybridRule(LocalRuleInterface):
    """Arm C: mechanistic A baseline increments + learned local residual on s_* and e_lat_*."""

    arm = "C"
    mechanism_origin = "hybrid_residual"
    training_signal = "hybrid_base_plus_residual"

    def __init__(self, cfg: MicrocircuitConfig, reg: ChannelRegistry, device: torch.device, dtype: torch.dtype):
        super().__init__(cfg, reg)
        self.mech = MechanisticRule(cfg, reg)
        keep_names = [
            n for n in learned_out_names(cfg)
            if n in ("s_ampa", "s_nmda", "s_gaba") or n.startswith("e_lat_")
        ]
        self.residual = LearnedRule(cfg, reg, device, dtype, out_names=keep_names)
        self.residual.training_signal = "hybrid_functional_residual"
        self.residual.mechanism_origin = "hybrid_residual"

    def parameters(self) -> list[nn.Parameter]:
        return self.residual.parameters()

    def trainable_modules(self) -> list[nn.Module]:
        return [self.residual.model]

    def state_dict(self) -> dict[str, Any]:
        return self.residual.state_dict()

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.residual.load_state_dict(sd)

    def sync_tau_to_state(self, state: MicrocircuitState) -> None:
        self.residual.sync_tau_to_state(state)

    def assemble_edge_inputs(self, *args, **kwargs) -> torch.Tensor:
        return self.residual.assemble_edge_inputs(*args, **kwargs)

    def compute_delta(self, state: MicrocircuitState, eids: torch.Tensor, mat_vals: torch.Tensor, pre_event: torch.Tensor, post_spike: torch.Tensor, tick: int, modulator_gain: float, touched_b: torch.Tensor) -> torch.Tensor:
        pl = self.cfg.plasticity
        reg = self.reg
        B, K = pre_event.shape
        d_base = self.mech.compute_delta(state, eids, mat_vals, pre_event, post_spike, tick, modulator_gain, touched_b)
        if K == 0:
            return torch.zeros_like(d_base)
        by_name = self.residual.raw_output_map(state, eids, mat_vals, pre_event, post_spike, modulator_gain)
        mask_2d = touched_b.to(mat_vals.dtype)
        cols = []
        for ch_name in reg.edge_names:
            base_c = d_base[..., reg.e_idx(ch_name)]
            rcol = by_name.get(ch_name, torch.zeros_like(base_c))
            if ch_name in ("s_ampa", "s_nmda", "s_gaba"):
                cur = mat_vals[..., reg.e_idx(ch_name)]
                smax = pl.s_max_ampa if ch_name == "s_ampa" else (pl.s_max_nmda if ch_name == "s_nmda" else pl.s_max_gaba)
                new_s = torch.clamp(cur + base_c + rcol, min=float(pl.s_min), max=float(smax))
                cols.append(((new_s - cur) * mask_2d).unsqueeze(-1))
            else:
                cols.append(((base_c + rcol) * mask_2d).unsqueeze(-1))
        return torch.cat(cols, dim=-1)


def build_local_rule(cfg: MicrocircuitConfig, reg: ChannelRegistry, device: torch.device, dtype: torch.dtype) -> LocalRuleInterface:
    origin = cfg.plasticity.rule_origin
    if origin == "A":
        return MechanisticRule(cfg, reg)
    if origin in ("B", "E"):
        return LearnedRule(cfg, reg, device, dtype)
    if origin == "C":
        return HybridRule(cfg, reg, device, dtype)
    raise ValueError(f"unknown rule_origin {origin!r}")


def compute_touch_set(
    state: MicrocircuitState,
    tick: int,
    plasticity_enabled: bool = True,
    modulator_gain: float = 1.0,
    touch_m_local: bool = False,
    touch_m_env: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (eids unique [K], touched_b [B,K] bool, pre_event [B,K], post_spike [B,K])."""
    B, E = state.B, state.E
    device = state.device
    dtype = state.dtype
    pl = state.cfg.plasticity

    empty = (
        torch.zeros(0, dtype=torch.long, device=device),
        torch.zeros((B, 0), dtype=torch.bool, device=device),
        torch.zeros((B, 0), dtype=dtype, device=device),
        torch.zeros((B, 0), dtype=dtype, device=device),
    )
    if not plasticity_enabled or E == 0:
        return empty

    topo = state.topo
    pieces: list[torch.Tensor] = []

    _, e_arrive = compute_arriving_edges(state, tick=tick)
    if e_arrive.numel() > 0:
        pieces.append(e_arrive)

    post_now = state.spike_now
    post_cells = torch.nonzero((post_now > 0.5).any(dim=0), as_tuple=True)[0]
    if post_cells.numel() > 0:
        pieces.append(csr_select_data(topo.dst_offsets, topo.dst_order, post_cells))

    eps = float(pl.modulator_touch_eps)
    m_env_eff = state.m_env * float(modulator_gain)
    is_plast_tick = (int(tick) % int(pl.plasticity_interval_ticks)) == 0
    ml = state.cell_ch[..., state.reg.c_idx("m_local")]

    if is_plast_tick:
        if touch_m_env and bool((m_env_eff.abs() > eps).any().item()):
            pieces.append(topo.dst_order)
        if touch_m_local and bool((ml.abs() > eps).any().item()):
            ml_cells = torch.nonzero((ml.abs() > eps).any(dim=0), as_tuple=True)[0]
            pieces.append(csr_select_data(topo.dst_offsets, topo.dst_order, ml_cells))

    if not pieces:
        return empty

    eids = torch.unique(torch.cat(pieces, dim=0), sorted=True)
    K = int(eids.numel())
    L = int(state.spike_ring.shape[1])
    d_e = topo.edge_delay[eids]
    t_idx = (int(tick) - d_e) % L
    src_e = topo.edge_src[eids]
    dst_e = topo.edge_dst[eids]

    pre_ring = state.spike_ring[:, t_idx, src_e]
    if pre_ring.shape != (B, K):
        raise RuntimeError(f"unexpected pre_ring shape {tuple(pre_ring.shape)} != {(B, K)}")
    pre_event = (pre_ring > 0.5).to(dtype)
    post_spike = post_now[:, dst_e]

    touched_b = (pre_event > 0.5) | (post_spike > 0.5)
    if is_plast_tick:
        if touch_m_env:
            touched_b = touched_b | (m_env_eff.abs() > eps).unsqueeze(1)
        if touch_m_local:
            touched_b = touched_b | (ml[:, dst_e].abs() > eps)
    return eids, touched_b, pre_event, post_spike


def apply_plasticity_at_tick(
    state: MicrocircuitState,
    rule: LocalRuleInterface,
    tick: int,
    modulator_gain: float = 1.0,
    touch_m_local: bool = False,
    touch_m_env: bool = True,
    plasticity_enabled: bool = True,
    dense_reference: bool = False,
) -> None:
    """One plasticity update step in exact lazy mode or exact dense reference mode."""
    if dense_reference:
        rates = state.effective_decay_rates()
        decay_vec = torch.exp(-state.dt_ms * rates)
        new_edge = (state.edge_ch * decay_vec.view(1, 1, -1)) if tick > 0 else state.edge_ch.clone()
        state.counters["dense_all_edge_passes"] += 1
        state.counters["edge_rows_materialized"] += int(state.B * state.E)
        state.edge_last_t.fill_(int(tick))
        if plasticity_enabled:
            eids, touched_b, pre_event, post_spike = compute_touch_set(
                state, tick, plasticity_enabled=True, modulator_gain=modulator_gain,
                touch_m_local=touch_m_local, touch_m_env=touch_m_env,
            )
            if eids.numel() > 0:
                mat = new_edge[:, eids, :]
                delta = rule.compute_delta(state, eids, mat, pre_event, post_spike, tick, modulator_gain, touched_b)
                upd = torch.where(touched_b.unsqueeze(-1), mat + delta, mat)
                new_edge = new_edge.index_copy(1, eids, upd)
            state.counters["edge_plasticity_rows_updated"] += int(touched_b.sum().item()) if eids.numel() > 0 else 0
        state.edge_ch = new_edge
        return

    if not plasticity_enabled:
        return
    eids, touched_b, pre_event, post_spike = compute_touch_set(
        state, tick, plasticity_enabled=True, modulator_gain=modulator_gain,
        touch_m_local=touch_m_local, touch_m_env=touch_m_env,
    )
    if eids.numel() == 0:
        return
    mat = state.materialize_rows(eids, t=tick)
    delta = rule.compute_delta(state, eids, mat, pre_event, post_spike, tick, modulator_gain, touched_b)
    state.commit_lazy_rows(eids, mat, delta, touched_b, t=tick)
