"""Local rule interface, mechanistic A, learned f_theta heads (B/E), hybrid C, and touch sets.

All rule impulses are computed on pair-compacted inputs: one row per actually touched
(batch, edge) pair. Consequently the MLP and trace equations are evaluated on exactly
M = number of touched pairs (never on the cross-batch union of edges).

Locality and noninterference guarantees:
- Impulses for a pair (b, e=(src->dst)) depend ONLY on materialized edge channels of e
  in organism b, local pre/post event indicators for e at tick t, and (if group
  'mod_env' is allowed) environmental m_env of organism b. Plain Linear layers only
  (no BatchNorm/LayerNorm across edges or organisms).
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
from ncalive_brain.microcircuit.delivery import compute_arriving_pairs
from ncalive_brain.microcircuit.state import MicrocircuitState


def learned_out_names(cfg: MicrocircuitConfig) -> list[str]:
    names = ["s_ampa", "s_nmda", "s_gaba"]
    if cfg.plasticity.rule_origin == "B" and cfg.channels.mech_edge_traces:
        names += ["pre_trace", "post_trace", "elig"]
    names += [f"e_lat_{k}" for k in range(int(cfg.input_diet.K_latent))]
    return names


class EdgePlasticityNet(nn.Module):
    """Shared local edge MLP producing per-event impulse deltas (strictly per-pair inputs)."""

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
        self.log_tau = nn.Parameter(torch.tensor(log_tau, dtype=dtype), requires_grad=bool(d.learn_log_tau))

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
        b_idx: torch.Tensor,
        e_pair: torch.Tensor,
        mat_p: torch.Tensor,
        pre_event_p: torch.Tensor,
        post_spike_p: torch.Tensor,
        modulator_gain: float = 1.0,
    ) -> torch.Tensor:
        """Assemble [M, n_edge_in] local input rows from allowed groups ONLY."""
        reg = self.reg
        topo = state.topo
        d = self.cfg.input_diet
        src_e = topo.edge_src[e_pair]
        dst_e = topo.edge_dst[e_pair]
        M = int(e_pair.numel())
        cols: list[torch.Tensor] = []
        for grp in reg.allowed_groups:
            if grp == "edge_strength":
                cols.append(mat_p[:, reg.strength_indices] / float(d.strength_scale))
            elif grp == "pre_event":
                cols.append(pre_event_p.unsqueeze(-1))
            elif grp == "post_event":
                cols.append(post_spike_p.unsqueeze(-1))
            elif grp == "pre_rate":
                rf = state.cell_ch[b_idx, src_e, reg.c_idx("rate_fast")] * float(d.rate_scale_ms)
                cols.append(rf.unsqueeze(-1))
            elif grp == "post_rate":
                rf = state.cell_ch[b_idx, dst_e, reg.c_idx("rate_fast")] * float(d.rate_scale_ms)
                cols.append(rf.unsqueeze(-1))
            elif grp == "post_v":
                vv = (state.cell_ch[b_idx, dst_e, reg.c_idx("v")] - float(self.cfg.plant.v_leak)) / float(d.post_v_scale)
                cols.append(vv.unsqueeze(-1))
            elif grp == "edge_latent":
                if len(reg.latent_indices) > 0:
                    cols.append(mat_p[:, reg.latent_indices])
            elif grp == "mod_env":
                m = state.m_env[b_idx] * float(modulator_gain) * float(d.mod_env_scale)
                cols.append(m.unsqueeze(-1))
            elif grp in ("pre_trace", "post_trace", "elig"):
                cols.append(mat_p[:, reg.mech_trace_indices[grp]].unsqueeze(-1))
            else:
                raise ValueError(f"unhandled input group {grp!r}")
        if not cols:
            return torch.zeros((M, 0), device=state.device, dtype=state.dtype)
        return torch.cat(cols, dim=-1)

    def compute_delta_pairs(
        self,
        state: MicrocircuitState,
        b_idx: torch.Tensor,
        e_pair: torch.Tensor,
        mat_p: torch.Tensor,
        pre_event_p: torch.Tensor,
        post_spike_p: torch.Tensor,
        tick: int,
        modulator_gain: float,
    ) -> torch.Tensor:
        raise NotImplementedError


class MechanisticRule(LocalRuleInterface):
    """Arm A: local pre/post traces + STDP-window eligibility modulated by M_env (or m_local).

    Lazy event-driven equations (exact between touches via exponential decay on
    pre_trace/post_trace/elig, with impulses applied at touches):
      pre arrival at synapse:   pre_trace += 1,  elig += -a_minus * post_trace_old
      post spike at cell:       post_trace += 1, elig += +a_plus * (pre_trace_old + pre_event)
      on any touch with M != 0: weight increment ds = mech_lr * M * elig_now. With mech_mult_soft=True
      applied multiplicatively (ds*s_*); with mech_mult_soft=False applied additively to s_ampa
      (and s_nmda scaled by nmda_ratio_init so receptor conductance ratio stays fixed), clamped
      to [s_min, s_max_*]. With zero-mean signed M_env (+A rewarded, -A unrewarded outcome) the
      expected update is proportional to cov(local trace, outcome), suppressing non-specific drift.
    """

    arm = "A"
    mechanism_origin = "mechanistic_teacher"
    training_signal = "none_mechanistic_local_equations"

    def __init__(self, cfg: MicrocircuitConfig, reg: ChannelRegistry):
        super().__init__(cfg, reg)
        for name in ("pre_trace", "post_trace", "elig"):
            if name not in reg.mech_trace_indices:
                raise ValueError(f"MechanisticRule requires edge channel {name} (set mech_edge_traces=True)")

    def compute_delta_pairs(
        self,
        state: MicrocircuitState,
        b_idx: torch.Tensor,
        e_pair: torch.Tensor,
        mat_p: torch.Tensor,
        pre_event_p: torch.Tensor,
        post_spike_p: torch.Tensor,
        tick: int,
        modulator_gain: float,
    ) -> torch.Tensor:
        pl = self.cfg.plasticity
        reg = self.reg
        M = int(e_pair.numel())
        zeros = torch.zeros(M, device=state.device, dtype=state.dtype)

        pre_old = mat_p[:, reg.mech_trace_indices["pre_trace"]]
        post_old = mat_p[:, reg.mech_trace_indices["post_trace"]]
        elig_old = mat_p[:, reg.mech_trace_indices["elig"]]

        d_pre = pre_event_p
        d_post = post_spike_p
        d_elig = (
            float(pl.mech_a_plus) * post_spike_p * (pre_old + pre_event_p)
            - float(pl.mech_a_minus) * pre_event_p * post_old
        )
        elig_now = elig_old + d_elig

        if pl.mech_mod_source == "m_env":
            m_sig = state.m_env[b_idx] * float(modulator_gain)
        elif pl.mech_mod_source == "DA":
            dst_e = state.topo.edge_dst[e_pair]
            m_sig = state.cell_ch[b_idx, dst_e, reg.c_idx("DA")] * float(modulator_gain)
        else:
            dst_e = state.topo.edge_dst[e_pair]
            m_sig = state.cell_ch[b_idx, dst_e, reg.c_idx("m_local")] * float(modulator_gain)

        d_tag = None
        if self.cfg.mechanisms.synaptic_tag and "tag" in reg.edge_index:
            tag_idx = reg.e_idx("tag")
            tag_old = mat_p[:, tag_idx]
            tag_now = tag_old + d_elig
            d_tag = d_elig
            eff_trace_for_ds = elig_now + float(self.cfg.mech.tag_capture_gain) * tag_now
        else:
            eff_trace_for_ds = elig_now

        ds = float(pl.mech_lr) * m_sig * eff_trace_for_ds
        exc = state.topo.edge_src_is_exc[e_pair]

        s_ampa0 = mat_p[:, reg.e_idx("s_ampa")]
        s_nmda0 = mat_p[:, reg.e_idx("s_nmda")]
        s_gaba0 = mat_p[:, reg.e_idx("s_gaba")]
        if pl.mech_mult_soft:
            d_ampa = ds * exc * s_ampa0
            d_nmda = ds * exc * s_nmda0
            d_gaba = ds * (1.0 - exc) * s_gaba0
        else:
            # Additive mode scales NMDA increment by nmda_ratio_init so receptor ratio is preserved
            nmda_r = float(self.cfg.plant.nmda_ratio_init)
            d_ampa = ds * exc
            d_nmda = ds * nmda_r * exc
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
        if d_tag is not None:
            d_map["tag"] = d_tag
        cols = [d_map.get(name, zeros).unsqueeze(-1) for name in reg.edge_names]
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
            "meta_learned_functional_objective" if cfg.plasticity.rule_origin == "E" else "distilled_from_teacher"
        )
        self.training_signal = (
            "functional_objective_only" if cfg.plasticity.rule_origin == "E" else "teacher_transition_regression"
        )
        self.out_names = list(out_names) if out_names is not None else learned_out_names(cfg)
        self.model = EdgePlasticityNet(cfg, reg, self.out_names, dtype=dtype).to(device=device)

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
        b_idx: torch.Tensor,
        e_pair: torch.Tensor,
        mat_p: torch.Tensor,
        pre_event_p: torch.Tensor,
        post_spike_p: torch.Tensor,
        modulator_gain: float,
    ) -> dict[str, torch.Tensor]:
        x = self.assemble_edge_inputs(state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, modulator_gain=modulator_gain)
        out = self.model(x)
        state.counters["edge_head_rows_evaluated"] += int(e_pair.numel())
        exc = state.topo.edge_src_is_exc[e_pair].to(out.dtype)
        by_name: dict[str, torch.Tensor] = {}
        for i, name in enumerate(self.out_names):
            col = out[:, i]
            if name in ("s_ampa", "s_nmda"):
                col = col * exc
            elif name == "s_gaba":
                col = col * (1.0 - exc)
            by_name[name] = col
        return by_name

    def compute_delta_pairs(
        self,
        state: MicrocircuitState,
        b_idx: torch.Tensor,
        e_pair: torch.Tensor,
        mat_p: torch.Tensor,
        pre_event_p: torch.Tensor,
        post_spike_p: torch.Tensor,
        tick: int,
        modulator_gain: float,
    ) -> torch.Tensor:
        M = int(e_pair.numel())
        C = self.reg.n_edge
        if M == 0:
            return torch.zeros((0, C), device=state.device, dtype=state.dtype)
        by_name = self.raw_output_map(state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, modulator_gain)
        pl = self.cfg.plasticity
        cols = []
        for ch_name in self.reg.edge_names:
            if ch_name in by_name:
                val = mat_p[:, self.reg.e_idx(ch_name)]
                if ch_name in ("s_ampa", "s_nmda", "s_gaba"):
                    smax = pl.s_max_ampa if ch_name == "s_ampa" else (pl.s_max_nmda if ch_name == "s_nmda" else pl.s_max_gaba)
                    new_s = torch.clamp(val + by_name[ch_name], min=float(pl.s_min), max=float(smax))
                    cols.append((new_s - val).unsqueeze(-1))
                else:
                    cols.append(by_name[ch_name].unsqueeze(-1))
            else:
                cols.append(torch.zeros((M, 1), device=mat_p.device, dtype=mat_p.dtype))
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

    def compute_delta_pairs(
        self,
        state: MicrocircuitState,
        b_idx: torch.Tensor,
        e_pair: torch.Tensor,
        mat_p: torch.Tensor,
        pre_event_p: torch.Tensor,
        post_spike_p: torch.Tensor,
        tick: int,
        modulator_gain: float,
    ) -> torch.Tensor:
        pl = self.cfg.plasticity
        reg = self.reg
        d_base = self.mech.compute_delta_pairs(state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, tick, modulator_gain)
        M = int(e_pair.numel())
        if M == 0:
            return torch.zeros_like(d_base)
        by_name = self.residual.raw_output_map(state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, modulator_gain)
        cols = []
        for ch_name in reg.edge_names:
            base_c = d_base[:, reg.e_idx(ch_name)]
            rcol = by_name.get(ch_name, torch.zeros_like(base_c))
            if ch_name in ("s_ampa", "s_nmda", "s_gaba"):
                cur = mat_p[:, reg.e_idx(ch_name)]
                smax = pl.s_max_ampa if ch_name == "s_ampa" else (pl.s_max_nmda if ch_name == "s_nmda" else pl.s_max_gaba)
                new_s = torch.clamp(cur + base_c + rcol, min=float(pl.s_min), max=float(smax))
                cols.append((new_s - cur).unsqueeze(-1))
            else:
                cols.append((base_c + rcol).unsqueeze(-1))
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


def compute_touch_pairs(
    state: MicrocircuitState,
    tick: int,
    plasticity_enabled: bool = True,
    modulator_gain: float = 1.0,
    touch_m_local: bool = False,
    touch_m_env: bool = True,
    arrival_pairs: tuple[torch.Tensor, torch.Tensor] | None = None,
    local_mod_channel: str = "m_local",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact compacted unique touched pairs (b_idx [M], e_pair [M], pre_event_p [M], post_spike_p [M]).

    Touch set = union of (1) delayed pre arrivals at tick, (2) incoming edges of cells
    spiking at tick, (3) phasic M_env rising-edge consolidation ticks (organisms where
    |M_env * modulator_gain| crosses modulator_touch_eps from inactive to active since
    previous tick: all E edges of that organism touched ONCE at pulse onset so stored lazy
    traces are consolidated into s_*/e_lat impulses; during the M_env plateau only pre/post
    active edges are touched, still receiving M_env in their head inputs), and (4) on
    plasticity_interval_ticks boundaries, incoming edges of cells with |m_local| > eps.
    touch_m_env is gated on 'mod_env' being an allowed input group. Rising-edge detection
    uses only task/environment m_env booleans (no internal float trace thresholds), so
    lazy and dense touch sets are bitwise identical and head inputs remain strictly local.
    Uses static padded table gathers and ONE unique on linear pair ids.
    """
    B, E = state.B, state.E
    device = state.device
    dtype = state.dtype
    pl = state.cfg.plasticity
    empty4 = (
        torch.zeros(0, dtype=torch.long, device=device),
        torch.zeros(0, dtype=torch.long, device=device),
        torch.zeros(0, dtype=dtype, device=device),
        torch.zeros(0, dtype=dtype, device=device),
    )
    if not plasticity_enabled or E == 0:
        return empty4

    topo = state.topo
    pieces: list[torch.Tensor] = []

    if arrival_pairs is None:
        b_arr, e_arr = compute_arriving_pairs(state, tick=tick)
    else:
        b_arr, e_arr = arrival_pairs
    if b_arr.numel() > 0:
        pieces.append(b_arr * E + e_arr)

    post_now = state.spike_now
    pb, pn = torch.nonzero(post_now > 0.5, as_tuple=True)
    if pb.numel() > 0:
        rows = topo.dst_pad[pn, :]  # [P_post, F_dst] global edge ids or -1
        p_post = torch.where(rows >= 0, (pb * E).unsqueeze(1) + rows, -1).reshape(-1)
        pieces.append(p_post)

    eps = float(pl.modulator_touch_eps)
    if touch_m_env:
        m_env_eff = state.m_env * float(modulator_gain)
        act = m_env_eff.abs() > eps
        prev_act = (state.m_env_prev * float(modulator_gain)).abs() > eps
        rise_b = torch.nonzero(act & (~prev_act), as_tuple=True)[0]
        if rise_b.numel() > 0:
            pieces.append(((rise_b * E).unsqueeze(1) + topo.all_edge_ids.unsqueeze(0)).reshape(-1))
            state.counters["modulator_onset_consolidations"] += int(rise_b.numel())

    is_plast_tick = (int(tick) % int(pl.plasticity_interval_ticks)) == 0
    if is_plast_tick and touch_m_local:
        ml = state.cell_ch[..., state.reg.c_idx(local_mod_channel)]
        lb, ln = torch.nonzero(ml.abs() > eps, as_tuple=True)
        if lb.numel() > 0:
            rows_l = topo.dst_pad[ln, :]
            pieces.append(torch.where(rows_l >= 0, (lb * E).unsqueeze(1) + rows_l, -1).reshape(-1))

    if not pieces:
        return empty4

    p_u = torch.unique(torch.cat(pieces, dim=0), sorted=True)
    p_u = p_u[p_u >= 0]
    if p_u.numel() == 0:
        return empty4

    b_idx = torch.div(p_u, E, rounding_mode="floor")
    e_pair = p_u - b_idx * E
    L = int(state.spike_ring.shape[1])
    t_idx = (int(tick) - topo.edge_delay[e_pair]) % L
    src_e = topo.edge_src[e_pair]
    pre_event_p = (state.spike_ring[b_idx, t_idx, src_e] > 0.5).to(dtype)
    post_spike_p = post_now[b_idx, topo.edge_dst[e_pair]]
    return b_idx, e_pair, pre_event_p, post_spike_p


def _record_m_env_for_next_tick(state: MicrocircuitState, tick: int) -> None:
    if state._m_env_prev_last_tick != int(tick):
        state.m_env_prev = state.m_env.detach().clone()
        state._m_env_prev_last_tick = int(tick)


def _with_spine_delta(
    state: MicrocircuitState,
    mat_p: torch.Tensor,
    delta_p: torch.Tensor,
    pre_event_p: torch.Tensor,
    post_spike_p: torch.Tensor,
) -> torch.Tensor:
    if not state.cfg.mechanisms.spine_turnover:
        return delta_p
    sp_idx = state.reg.e_idx("spine")
    sp_old = mat_p[:, sp_idx]
    d_sp = float(state.cfg.mech.spine_activity_gain) * (pre_event_p + post_spike_p)
    sp_new = torch.clamp(sp_old + d_sp, min=0.0, max=1.0)
    return torch.cat(
        [((sp_new - sp_old) if j == sp_idx else delta_p[:, j]).unsqueeze(-1) for j in range(state.reg.n_edge)],
        dim=-1,
    )


def apply_plasticity_at_tick(
    state: MicrocircuitState,
    rule: LocalRuleInterface,
    tick: int,
    modulator_gain: float = 1.0,
    touch_m_local: bool = False,
    touch_m_env: bool = True,
    plasticity_enabled: bool = True,
    dense_reference: bool = False,
    arrival_pairs: tuple[torch.Tensor, torch.Tensor] | None = None,
    local_mod_channel: str = "m_local",
) -> None:
    """One plasticity update step in exact pair-compacted lazy mode or exact dense reference mode."""
    try:
        if not dense_reference and not plasticity_enabled:
            return
        b_idx, e_pair, pre_event_p, post_spike_p = compute_touch_pairs(
            state, tick, plasticity_enabled=plasticity_enabled, modulator_gain=modulator_gain,
            touch_m_local=touch_m_local, touch_m_env=touch_m_env, arrival_pairs=arrival_pairs,
            local_mod_channel=local_mod_channel,
        )
        has_t = b_idx.numel() > 0

        if dense_reference:
            # Dense reference materializes ALL rows to current tick from their edge_last_t
            # (handles STP/intervention rows that were already advanced to tick t).
            rates = state.effective_decay_rates()
            elapsed_ms = (int(tick) - state.edge_last_t).to(state.dtype) * state.dt_ms
            fac = torch.exp(-elapsed_ms.unsqueeze(-1) * rates.view(1, 1, -1))
            if state._has_affine:
                tgt = state.equilibrium_target.view(1, 1, -1)
                new_edge = tgt + (state.edge_ch - tgt) * fac
            else:
                new_edge = state.edge_ch * fac
            state.counters["dense_all_edge_passes"] += 1
            state.counters["edge_rows_materialized"] += int(state.B * state.E)
            state.edge_last_t.fill_(int(tick))
            if has_t:
                mat_p = new_edge[b_idx, e_pair, :]
                delta_p = rule.compute_delta_pairs(
                    state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, tick, modulator_gain
                )
                delta_p = _with_spine_delta(state, mat_p, delta_p, pre_event_p, post_spike_p)
                b_lin = b_idx * state.E + e_pair
                new_edge = new_edge.reshape(state.B * state.E, state.reg.n_edge).index_copy(
                    0, b_lin, mat_p + delta_p
                ).view(state.B, state.E, state.reg.n_edge)
                state.counters["edge_plasticity_rows_updated"] += int(b_idx.numel())
            state.edge_ch = new_edge
            return

        if not has_t:
            return
        b_lin = b_idx * state.E + e_pair
        stored = state.edge_ch.reshape(state.B * state.E, state.reg.n_edge)[b_lin]
        last_t = state.edge_last_t.reshape(state.B * state.E)[b_lin]
        elapsed_ms = (int(tick) - last_t).to(state.dtype) * state.dt_ms
        rates = state.effective_decay_rates()
        fac = torch.exp(-elapsed_ms.unsqueeze(-1) * rates.unsqueeze(0))
        if state._has_affine:
            tgt = state.equilibrium_target.unsqueeze(0)
            mat_p = tgt + (stored - tgt) * fac
        else:
            mat_p = stored * fac
        delta_p = rule.compute_delta_pairs(
            state, b_idx, e_pair, mat_p, pre_event_p, post_spike_p, tick, modulator_gain
        )
        delta_p = _with_spine_delta(state, mat_p, delta_p, pre_event_p, post_spike_p)
        state.commit_compacted_pairs(b_lin, mat_p + delta_p, int(tick))
    finally:
        _record_m_env_for_next_tick(state, tick)
