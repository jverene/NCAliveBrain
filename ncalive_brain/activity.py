"""Sparse synaptic activity propagation, geometric sensing, and shared NCA update rule."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ncalive_brain.config import BrainConfig
from ncalive_brain.rng import RngBundle
from ncalive_brain.state import CellState, SynapseState


class NCARule(nn.Module):
    """Shared off-lattice NCA update network.

    Inputs: [hidden, activation, geom_msg, syn_msg, tanh(syn_msg), sensory,
    region_embedding, cell_type_embedding, development_signal].
    Outputs: hidden target channels, alpha logit, and sensory activation drive.
    """

    def __init__(self, cfg: BrainConfig, gen: torch.Generator | None = None):
        super().__init__()
        self.cfg = cfg
        h = cfg.state.hidden_channels
        r_emb = cfg.state.region_embedding_dim
        c_emb = 4
        s_emb = cfg.state.sensory_channels
        d_dev = cfg.state.development_channels

        def randn(shape: tuple[int, ...], std: float) -> torch.Tensor:
            if gen is None:
                return torch.randn(shape) * std
            return torch.randn(shape, generator=gen) * std

        self.region_embedding = nn.Embedding(len(cfg.geometry.region_names), r_emb)
        self.cell_type_embedding = nn.Embedding(8, c_emb)
        with torch.no_grad():
            self.region_embedding.weight.copy_(randn(self.region_embedding.weight.shape, 0.3))
            self.cell_type_embedding.weight.copy_(randn(self.cell_type_embedding.weight.shape, 0.2))

        # Factorized linear geometric phi(h_src, rel_pos, dist) = W_h h_src + W_g [dx,dy,dz,dist].
        # Mean aggregation commutes with a linear map, so mean pooling runs on N rows.
        self.geom_h_weight = nn.Parameter(randn((h, h), 1.0 / math.sqrt(h)) * 0.5)
        self.geom_geom_weight = nn.Parameter(randn((h, 4), 0.1))

        in_dim = h + 1 + h + 2 + s_emb + r_emb + c_emb + d_dev
        hid_dim = 64
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, hid_dim),
            nn.GELU(),
            nn.Linear(hid_dim, h + 1),
        )
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                with torch.no_grad():
                    layer.weight.copy_(randn(layer.weight.shape, 1.0 / math.sqrt(layer.in_features)))
                    layer.bias.zero_()
        last: nn.Linear = self.mlp[-1]
        with torch.no_grad():
            last.weight.copy_(randn(last.weight.shape, 0.03))
            last.bias[h] = 2.0  # alpha logit starts near sigmoid(2) ~ 0.88

        self.sensory_to_act = nn.Linear(s_emb, 1, bias=True)
        with torch.no_grad():
            self.sensory_to_act.weight.copy_(randn(self.sensory_to_act.weight.shape, 0.03))
            for ch in range(min(s_emb, 16)):
                self.sensory_to_act.weight[0, ch] = 1.0
            self.sensory_to_act.bias.zero_()
        self.hidden_to_act = nn.Linear(h, 1, bias=False)
        with torch.no_grad():
            self.hidden_to_act.weight.copy_(randn(self.hidden_to_act.weight.shape, 0.2 / math.sqrt(h)))

    def forward(
        self,
        hidden: torch.Tensor,
        activation: torch.Tensor,
        geom_msg: torch.Tensor,
        syn_msg: torch.Tensor,
        sensory: torch.Tensor,
        region_id: torch.Tensor,
        cell_type: torch.Tensor,
        dev_signal: torch.Tensor,
        input_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        reg_e = self.region_embedding(region_id)
        ctype_e = self.cell_type_embedding(cell_type)
        feats = torch.cat(
            [
                hidden,
                activation[:, None],
                geom_msg,
                syn_msg[:, None],
                torch.tanh(syn_msg)[:, None],
                sensory,
                reg_e,
                ctype_e,
                dev_signal,
            ],
            dim=-1,
        )
        out = self.mlp(feats)
        h = self.hidden_channels
        h_target = torch.tanh(out[:, :h] + input_bias)
        alpha_logit = out[:, h]
        sensory_drive = self.sensory_to_act(sensory).squeeze(-1)
        hidden_drive = self.hidden_to_act(hidden).squeeze(-1)
        return h_target, alpha_logit, sensory_drive, hidden_drive

    @property
    def hidden_channels(self) -> int:
        return self.cfg.state.hidden_channels


class ActivityEngine:
    def __init__(self, cfg: BrainConfig, device: torch.device, dtype: torch.dtype):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(cfg.seed) + 777)
        self.rule = NCARule(cfg, gen).to(device=device, dtype=dtype)
        self.mean_in_degree = 1.0
        self.in_degree_scale = 1.0
        self.refresh_topology_scales(None, cfg)

    def refresh_topology_scales(self, synapses: SynapseState | None, cfg: BrainConfig | None = None) -> None:
        cfg = cfg or self.cfg
        if synapses is not None and len(synapses) > 0:
            deg = torch.bincount(synapses.target).float()
            nz = deg > 0
            mean_d = float(deg[nz].mean().item()) if bool(nz.any()) else float(deg.mean().item())
            self.mean_in_degree = max(mean_d, 1.0)
        else:
            self.mean_in_degree = 1.0
        self.in_degree_scale = (
            1.0 / math.sqrt(max(self.mean_in_degree, 1.0)) if cfg.activity.in_degree_norm else 1.0
        )

    def synaptic_message(
        self,
        activation: torch.Tensor,
        alpha: torch.Tensor,
        synapses: SynapseState,
        delay_buffer: torch.Tensor | None,
        lifetime_step: int,
        n_slots: int,
    ) -> torch.Tensor:
        """Compute m_i^N = synaptic_gain * in_deg_scale * sum_{j->i} w_ji * a_j(step - delay_ji)."""
        out = torch.zeros(n_slots, dtype=self.dtype, device=self.device)
        if len(synapses) == 0:
            return out
        a_pre = activation * alpha
        src = synapses.source
        tgt = synapses.target
        if delay_buffer is not None and bool((synapses.delay > 0).any()):
            L = delay_buffer.shape[0]
            d = synapses.delay.clamp(min=0, max=L - 1)
            hist_vals = delay_buffer[(int(lifetime_step) - d) % L, src]
            vals_pre = torch.where(synapses.delay > 0, hist_vals, a_pre[src])
        else:
            vals_pre = a_pre[src]
        out = torch.index_add(out, 0, tgt, vals_pre * synapses.weight)
        return out * (self.cfg.activity.synaptic_gain * self.in_degree_scale)

    def geometric_messages(
        self,
        hidden: torch.Tensor,
        activation: torch.Tensor,
        geom_edge_index: torch.Tensor,
        geom_mean_edge_feat: torch.Tensor,
        n_slots: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean geometric messages: perm-invariant mean of linear phi(h_j, geom) and mean act."""
        h = hidden.shape[1]
        if geom_edge_index.shape[1] == 0:
            return (
                torch.zeros((n_slots, h), dtype=self.dtype, device=self.device),
                torch.zeros(n_slots, dtype=self.dtype, device=self.device),
            )
        src = geom_edge_index[0]
        dst = geom_edge_index[1]
        counts = torch.bincount(dst, minlength=n_slots).to(dtype=self.dtype).clamp(min=1.0)
        h_sum = torch.index_add(
            torch.zeros((n_slots, h), dtype=self.dtype, device=self.device), 0, dst, hidden[src]
        )
        h_mean = h_sum / counts[:, None]
        geom_msg = (
            h_mean @ self.rule.geom_h_weight.to(self.dtype).t()
            + geom_mean_edge_feat @ self.rule.geom_geom_weight.to(self.dtype).t()
        )
        act_sum = torch.index_add(
            torch.zeros(n_slots, dtype=self.dtype, device=self.device), 0, dst, activation[src]
        )
        geom_act_mean = act_sum / counts
        return geom_msg, geom_act_mean

    def compute_mean_geom_edge_feat(
        self, position: torch.Tensor, geom_edge_index: torch.Tensor, n_slots: int
    ) -> torch.Tensor:
        """Mean [dx, dy, dz, dist] per target cell (constant while geometry is fixed)."""
        if geom_edge_index.shape[1] == 0:
            return torch.zeros((n_slots, 4), dtype=self.dtype, device=self.device)
        src, dst = geom_edge_index[0], geom_edge_index[1]
        rel = position[src] - position[dst]
        dist = rel.norm(dim=-1, keepdim=True)
        feat = torch.cat([rel, dist], dim=-1)
        counts = torch.bincount(dst, minlength=n_slots).to(dtype=self.dtype).clamp(min=1.0)[:, None]
        s = torch.index_add(torch.zeros((n_slots, 4), dtype=self.dtype, device=self.device), 0, dst, feat)
        return s / counts

    def fast_step(
        self,
        cells: CellState,
        synapses: SynapseState,
        geom_edge_index: torch.Tensor,
        geom_mean_edge_feat: torch.Tensor,
        sensory: torch.Tensor,
        external_drive: torch.Tensor,
        delay_buffer: torch.Tensor | None,
        lifetime_step: int,
        rng: RngBundle,
        geom_msg_cached: torch.Tensor | None = None,
        geom_act_cached: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """One fast activity update. Returns new tensors (never mutates inputs in place)."""
        cfg = self.cfg
        a_cfg = cfg.activity
        n_slots = cells.n_allocated
        n_max = cells.max_cells
        dtype, device = self.dtype, self.device

        syn_msg = self.synaptic_message(
            cells.activation[:n_slots], cells.alpha[:n_slots], synapses, delay_buffer, lifetime_step, n_slots
        )
        if geom_msg_cached is None:
            geom_msg, geom_act = self.geometric_messages(
                cells.hidden[:n_slots],
                cells.activation[:n_slots],
                geom_edge_index,
                geom_mean_edge_feat,
                n_slots,
            )
        else:
            geom_msg = geom_msg_cached
            geom_act = geom_act_cached if geom_act_cached is not None else torch.zeros_like(syn_msg)

        act_pre = cells.activation[:n_slots]
        hid_pre = cells.hidden[:n_slots]
        alive = cells.alive[:n_slots]

        h_target, alpha_logit, sensory_drive, hidden_drive = self.rule(
            hid_pre,
            act_pre,
            geom_msg * a_cfg.geom_hidden_gain,
            syn_msg,
            sensory[:n_slots],
            cells.region_id[:n_slots],
            cells.cell_type[:n_slots],
            cells.development_signal[:n_slots],
            cells.input_bias[:n_slots],
        )

        noise_h = rng.randn((n_slots, hid_pre.shape[1]), device, dtype) * a_cfg.noise_std if a_cfg.noise_std > 0 else torch.zeros_like(hid_pre)
        noise_a = rng.randn((n_slots,), device, dtype) * a_cfg.noise_std if a_cfg.noise_std > 0 else torch.zeros_like(act_pre)

        act_drive = (
            syn_msg
            + a_cfg.sensory_gain * sensory_drive
            + a_cfg.geom_act_gain * geom_act
            + a_cfg.input_bias_gain * cells.input_bias[:n_slots].mean(dim=-1)
            + a_cfg.hidden_drive_gain * hidden_drive
            + external_drive[:n_slots]
            + noise_a
        )
        act_new = (1.0 - a_cfg.leak) * act_pre + a_cfg.leak * torch.tanh(act_drive)
        hid_new = ((1.0 - a_cfg.hidden_leak) * hid_pre + a_cfg.hidden_leak * (h_target + noise_h)).clamp(-1.0, 1.0)
        alpha_new = (
            (1.0 - a_cfg.alpha_rate) * cells.alpha[:n_slots] + a_cfg.alpha_rate * torch.sigmoid(alpha_logit)
        ).clamp(0.0, 1.0)

        if cfg.budgets.max_active_cell_updates > 0 and int(alive.sum().item()) > cfg.budgets.max_active_cell_updates:
            k = cfg.budgets.max_active_cell_updates
            score = (act_pre.abs() + external_drive[:n_slots].abs() + sensory[:n_slots].abs().mean(dim=-1)) * alive.to(dtype)
            top_idx = torch.topk(score, k=k).indices
            sel = torch.zeros(n_slots, dtype=torch.bool, device=device)
            sel = torch.scatter(sel, 0, top_idx, torch.ones_like(top_idx, dtype=torch.bool))
            update_mask = alive & sel
        else:
            update_mask = alive

        if a_cfg.update_prob < 1.0:
            u = rng.uniform((n_slots,), device, dtype)
            update_mask = update_mask & (u < a_cfg.update_prob)

        act_next = torch.where(update_mask, act_new, act_pre * (1.0 - a_cfg.leak))
        hid_next = torch.where(update_mask.unsqueeze(-1), hid_new, hid_pre * (1.0 - a_cfg.hidden_leak))
        alpha_allowed = alive & (~cells.lesioned[:n_slots])
        alpha_next = torch.where(alpha_allowed, alpha_new, torch.zeros_like(alpha_new))
        act_next = torch.where(alive, act_next, torch.zeros_like(act_next))
        hid_next = hid_next * alive.to(dtype).unsqueeze(-1)

        pad1 = (n_max - n_slots,)
        act_full_new = torch.cat([act_next, torch.zeros(pad1, dtype=dtype, device=device)], dim=0)
        hid_full_new = torch.cat(
            [hid_next, torch.zeros((n_max - n_slots, hid_pre.shape[1]), dtype=dtype, device=device)], dim=0
        )
        alpha_full_new = torch.cat([alpha_next, torch.zeros(pad1, dtype=dtype, device=device)], dim=0)

        new_delay_buffer = delay_buffer
        if delay_buffer is not None:
            L = delay_buffer.shape[0]
            slot = int(lifetime_step) % L
            row_mask = torch.zeros(L, dtype=dtype, device=device)
            row_mask = torch.scatter(row_mask, 0, torch.tensor([slot], device=device), torch.tensor([1.0], dtype=dtype, device=device))
            keep = (1.0 - row_mask).unsqueeze(1)
            a_out_full = torch.cat([act_next * alpha_next, torch.zeros(pad1, dtype=dtype, device=device)], dim=0)
            new_delay_buffer = delay_buffer * keep + row_mask.unsqueeze(1) * a_out_full.detach().unsqueeze(0)

        return {
            "hidden": hid_full_new,
            "activation": act_full_new,
            "alpha": alpha_full_new,
            "delay_buffer": new_delay_buffer,
            "syn_msg": syn_msg,
            "geom_msg": geom_msg,
            "geom_act": geom_act,
        }
