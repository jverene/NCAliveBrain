"""Topology construction, batched lazy edge state, and exact CSR layout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from ncalive_brain.checkpoint import cpu_clone_tree
from ncalive_brain.microcircuit.channels import ChannelRegistry
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.rng import RngBundle


def expand_index_ranges(starts: torch.Tensor, lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (expanded_start_offsets, within_segment_positions) for CSR row slices."""
    device = starts.device
    total = int(lens.sum().item()) if lens.numel() > 0 else 0
    if total == 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty
    cum = torch.cumsum(lens, dim=0) - lens
    within = torch.arange(total, device=device, dtype=torch.long) - torch.repeat_interleave(cum, lens)
    bases = torch.repeat_interleave(starts, lens)
    return bases + within, within


def csr_select_data(ptr: torch.Tensor, data: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
    if row_ids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=data.device)
    starts = ptr[row_ids]
    lens = ptr[row_ids + 1] - starts
    flat_idx, _ = expand_index_ranges(starts, lens)
    return data[flat_idx]


@dataclass
class Topology:
    positions: torch.Tensor  # [N, 3] float, um
    edge_src: torch.Tensor  # [E] int64, sorted by (delay_ticks, src)
    edge_dst: torch.Tensor  # [E] int64
    edge_delay: torch.Tensor  # [E] int64 (ticks)
    edge_len_um: torch.Tensor  # [E] float
    edge_src_is_exc: torch.Tensor  # [E] float (1.0 exc, 0.0 inh)
    group_ptr: torch.Tensor  # [L, N+1] int64, group_ptr[d, s]:group_ptr[d, s+1] slice in edge arrays
    nonempty_delays: list[int]
    group_pad: torch.Tensor  # [D_non, N, F_max] int64 global edge ids or -1, rows align with nonempty_delays
    dst_pad: torch.Tensor  # [N, F_dst_max] int64 global edge ids or -1 for incoming edges per target neuron
    all_edge_ids: torch.Tensor  # [E] int64 precomputed 0..E-1
    dst_offsets: torch.Tensor  # [N+1] int64
    dst_order: torch.Tensor  # [E] int64 global edge indices grouped by dst
    out_offsets: torch.Tensor  # [N+1] int64
    out_order: torch.Tensor  # [E] int64 global edge indices grouped by src
    L: int  # ring buffer length = max_delay_observed + 1 (min_delay >= 1)
    phenotype_cell: dict[str, np.ndarray]

    @property
    def N(self) -> int:
        return int(self.positions.shape[0])

    @property
    def E(self) -> int:
        return int(self.edge_src.shape[0])

    def to(self, device: torch.device, dtype: torch.dtype) -> "Topology":
        f = lambda t: t.to(device=device)
        ff = lambda t: t.to(device=device, dtype=dtype)
        return Topology(
            positions=ff(self.positions),
            edge_src=f(self.edge_src),
            edge_dst=f(self.edge_dst),
            edge_delay=f(self.edge_delay),
            edge_len_um=ff(self.edge_len_um),
            edge_src_is_exc=ff(self.edge_src_is_exc),
            group_ptr=f(self.group_ptr),
            nonempty_delays=list(self.nonempty_delays),
            group_pad=f(self.group_pad),
            dst_pad=f(self.dst_pad),
            all_edge_ids=f(self.all_edge_ids),
            dst_offsets=f(self.dst_offsets),
            dst_order=f(self.dst_order),
            out_offsets=f(self.out_offsets),
            out_order=f(self.out_order),
            L=self.L,
            phenotype_cell=self.phenotype_cell,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "positions": self.positions.detach().cpu().clone(),
            "edge_src": self.edge_src.detach().cpu().clone(),
            "edge_dst": self.edge_dst.detach().cpu().clone(),
            "edge_delay": self.edge_delay.detach().cpu().clone(),
            "edge_len_um": self.edge_len_um.detach().cpu().clone(),
            "edge_src_is_exc": self.edge_src_is_exc.detach().cpu().clone(),
            "L": self.L,
            "phenotype_cell": {k: np.asarray(v).copy() for k, v in self.phenotype_cell.items()},
        }

    @classmethod
    def from_arrays(
        cls,
        positions: np.ndarray,
        src: np.ndarray,
        dst: np.ndarray,
        delay: np.ndarray,
        len_um: np.ndarray,
        src_is_exc: np.ndarray,
        phenotype_cell: dict[str, np.ndarray],
        device: torch.device,
        dtype: torch.dtype,
        sort_canonically: bool = True,
        ring_L: int | None = None,
    ) -> "Topology":
        n = int(positions.shape[0])
        src = np.asarray(src, dtype=np.int64)
        dst = np.asarray(dst, dtype=np.int64)
        delay = np.asarray(delay, dtype=np.int64)
        len_um = np.asarray(len_um, dtype=np.float64)
        src_is_exc = np.asarray(src_is_exc, dtype=np.float64)

        key_in = delay * n + src
        if sort_canonically:
            perm = np.argsort(key_in, kind="stable")
            src, dst, delay, len_um, src_is_exc = (
                a[perm] for a in (src, dst, delay, len_um, src_is_exc)
            )
        key = delay * n + src
        if not np.all(np.diff(key) >= 0):
            raise ValueError("edge arrays must be sorted by (delay_ticks, src)")

        e_count = len(src)
        if e_count == 0:
            raise ValueError("topology requires at least one synaptic edge")
        max_d = int(delay.max())
        L = int(ring_L) if ring_L is not None else (max_d + 1)
        if L < max_d + 1:
            raise ValueError(f"ring_L {L} smaller than max_delay + 1 {max_d + 1}")
        if L > 4096:
            raise ValueError(f"delay ring length {L} unreasonably large; check delay units")
        query = (np.arange(L, dtype=np.int64)[:, None] * n + np.arange(n + 1, dtype=np.int64)[None, :]).ravel()
        gp = np.searchsorted(key, query, side="left").astype(np.int64).reshape(L, n + 1)
        gp[-1, -1] = e_count

        dst_order_np = np.argsort(dst, kind="stable").astype(np.int64)
        dst_counts = np.bincount(dst, minlength=n).astype(np.int64)
        dst_offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(dst_counts, out=dst_offsets[1:])

        out_order_np = np.argsort(src, kind="stable").astype(np.int64)
        out_counts = np.bincount(src, minlength=n).astype(np.int64)
        out_offsets = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(out_counts, out=out_offsets[1:])

        nonempty = sorted(int(d) for d in np.unique(delay))
        glens = gp[:, 1:] - gp[:, :-1]
        f_max = max(1, int(glens.max(initial=0)))
        group_pad_np = np.full((len(nonempty), n, f_max), -1, dtype=np.int64)
        d_vals = delay
        pos_in_group = np.arange(e_count, dtype=np.int64) - gp[d_vals, src]
        nonempty_pos = np.searchsorted(np.asarray(nonempty, dtype=np.int64), d_vals)
        group_pad_np[nonempty_pos, src, pos_in_group] = np.arange(e_count, dtype=np.int64)

        dlens = dst_offsets[1:] - dst_offsets[:-1]
        f_dst = max(1, int(dlens.max(initial=0)))
        dst_pad_np = np.full((n, f_dst), -1, dtype=np.int64)
        dst_of_dord = dst[dst_order_np]
        pos_in_dst = np.arange(e_count, dtype=np.int64) - dst_offsets[dst_of_dord]
        dst_pad_np[dst_of_dord, pos_in_dst] = dst_order_np

        t = lambda a, dt=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        return cls(
            positions=t(positions.astype(np.float64), dtype),
            edge_src=t(src, torch.long),
            edge_dst=t(dst, torch.long),
            edge_delay=t(delay, torch.long),
            edge_len_um=t(len_um, dtype),
            edge_src_is_exc=t(src_is_exc, dtype),
            group_ptr=t(gp, torch.long),
            nonempty_delays=nonempty,
            group_pad=t(group_pad_np, torch.long),
            dst_pad=t(dst_pad_np, torch.long),
            all_edge_ids=torch.arange(e_count, dtype=torch.long, device=device),
            dst_offsets=t(dst_offsets, torch.long),
            dst_order=t(dst_order_np, torch.long),
            out_offsets=t(out_offsets, torch.long),
            out_order=t(out_order_np, torch.long),
            L=L,
            phenotype_cell=phenotype_cell,
        )

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any], device: torch.device, dtype: torch.dtype) -> "Topology":
        pos = sd["positions"].cpu().numpy().astype(np.float64)
        src = sd["edge_src"].cpu().numpy().astype(np.int64)
        dst = sd["edge_dst"].cpu().numpy().astype(np.int64)
        delay = sd["edge_delay"].cpu().numpy().astype(np.int64)
        length = sd["edge_len_um"].cpu().numpy().astype(np.float64)
        src_exc = sd["edge_src_is_exc"].cpu().numpy().astype(np.float64)
        pheno = {k: np.asarray(v).copy() for k, v in sd["phenotype_cell"].items()}
        return cls.from_arrays(
            pos, src, dst, delay, length, src_exc, pheno, device, dtype,
            sort_canonically=False, ring_L=int(sd["L"]),
        )


def _assign_phenotypes(cfg: MicrocircuitConfig, rng_np: np.random.Generator) -> dict[str, np.ndarray]:
    n = int(cfg.graph.num_cells)
    perm = rng_np.permutation(n)
    n_exc = int(round(n * cfg.graph.e_fraction))
    n_exc = min(max(n_exc, 1), n - 1)
    is_exc = np.zeros(n, dtype=np.float64)
    is_exc[perm[:n_exc]] = 1.0
    is_gaba = 1.0 - is_exc

    gaba_ids = np.where(is_gaba > 0.5)[0]
    gaba_shuf = rng_np.permutation(gaba_ids)
    n_in = len(gaba_ids)
    n_pv = int(round(n_in * cfg.graph.pv_fraction_of_in))
    n_sst = int(round(n_in * cfg.graph.sst_fraction_of_in))
    n_sst = min(n_sst, max(0, n_in - n_pv))
    n_pv = min(n_pv, max(0, n_in - n_sst))
    c_pv = np.zeros(n, dtype=np.float64)
    c_sst = np.zeros(n, dtype=np.float64)
    c_5ht = np.zeros(n, dtype=np.float64)
    c_pv[gaba_shuf[:n_pv]] = 1.0
    c_sst[gaba_shuf[n_pv : n_pv + n_sst]] = 1.0
    rest5 = gaba_shuf[n_pv + n_sst :]
    c_5ht[rest5] = 1.0

    vip_expr = np.zeros(n, dtype=np.float64)
    n_vip = int(round(len(rest5) * cfg.graph.vip_fraction_of_5ht3ar))
    vip_ids = rng_np.permutation(rest5)[:n_vip] if n_vip > 0 else np.array([], dtype=np.int64)
    vip_expr[vip_ids] = 1.0
    vip_expr[c_5ht < 0.5] = 0.0

    layer_idx = np.zeros(n, dtype=np.int64)
    return {
        "is_exc": is_exc,
        "is_gaba": is_gaba,
        "c_PV": c_pv,
        "c_SST": c_sst,
        "c_5HT3aR": c_5ht,
        "vip_expr": vip_expr,
        "layer_idx": layer_idx,
    }


def build_generic_topology(cfg: MicrocircuitConfig, rng_np: np.random.Generator, device: torch.device, dtype: torch.dtype) -> Topology:
    n = int(cfg.graph.num_cells)
    ext = np.asarray(cfg.graph.extent_um, dtype=np.float64)
    positions = (rng_np.uniform(-0.5, 0.5, size=(n, 3)) * ext[None, :]).astype(np.float64)
    pheno = _assign_phenotypes(cfg, rng_np)
    is_exc = pheno["is_exc"]
    pheno["layer_idx"] = np.zeros(n, dtype=np.int64)
    pheno["pop8_idx"] = np.where(is_exc > 0.5, 0, 1).astype(np.int64)  # generic non-layered label: 0 for exc, 1 for inh

    tree = cKDTree(positions)
    r_max = float(cfg.graph.r_max_um) if cfg.graph.r_max_um > 0 else 3.0 * float(cfg.graph.sigma_um)
    sigma2 = float(cfg.graph.sigma_um) ** 2

    srcs_all: list[np.ndarray] = []
    dsts_all: list[np.ndarray] = []
    for i in range(n):
        cands = np.asarray(tree.query_ball_point(positions[i], r_max), dtype=np.int64)
        if not cfg.graph.allow_autapses:
            cands = cands[cands != i]
        k = int(rng_np.poisson(cfg.graph.mean_in_degree))
        if k <= 0 or cands.size == 0:
            continue
        k = min(k, int(cands.size))
        diff = positions[cands] - positions[i][None, :]
        d2 = np.sum(diff * diff, axis=1)
        w = np.exp(-d2 / (2.0 * sigma2))
        wsum = float(w.sum())
        if wsum <= 0.0:
            chosen = rng_np.choice(cands.size, size=k, replace=False)
        else:
            chosen = rng_np.choice(cands.size, size=k, replace=False, p=w / wsum)
        chosen_src = cands[chosen]
        srcs_all.append(chosen_src)
        dsts_all.append(np.full(k, i, dtype=np.int64))

    src_np = np.concatenate(srcs_all).astype(np.int64)
    dst_np = np.concatenate(dsts_all).astype(np.int64)
    src_exc = is_exc[src_np]
    diff = positions[src_np] - positions[dst_np]
    len_um = np.sqrt(np.sum(diff * diff, axis=1))
    delay_ticks = compute_delay_ticks(cfg, src_exc, len_um, rng_np)
    return Topology.from_arrays(
        positions, src_np, dst_np, delay_ticks, len_um, src_exc, pheno, device, dtype
    )


def compute_delay_ticks(
    cfg: MicrocircuitConfig,
    src_is_exc: np.ndarray,
    len_um: np.ndarray,
    rng_np: np.random.Generator,
) -> np.ndarray:
    """Shared edge delay formula (ms mean + length/CV + Gaussian jitter, rounded to ticks)."""
    src_exc = np.asarray(src_is_exc, dtype=np.float64)
    length = np.asarray(len_um, dtype=np.float64)
    mean_delay = np.where(src_exc > 0.5, cfg.graph.synaptic_delay_e_ms, cfg.graph.synaptic_delay_i_ms)
    delay_ms = mean_delay + length / float(cfg.graph.cv_um_per_ms) + rng_np.normal(
        0.0, cfg.graph.delay_jitter_ms, size=len(src_exc)
    )
    delay_ticks = np.maximum(
        int(cfg.graph.min_delay_ticks),
        np.rint(np.maximum(delay_ms, 0.0) / float(cfg.plant.dt_ms)).astype(np.int64),
    )
    if delay_ticks.size > 0 and int(delay_ticks.max(initial=0)) > int(cfg.graph.max_delay_ticks):
        raise ValueError(
            f"max delay {int(delay_ticks.max())} ticks exceeds graph.max_delay_ticks {cfg.graph.max_delay_ticks}; "
            "increase max_delay_ticks or adjust cv/delays"
        )
    return delay_ticks


def build_topology_for_config(
    cfg: MicrocircuitConfig, rng_np: np.random.Generator, device: torch.device, dtype: torch.dtype
) -> Topology:
    if cfg.graph.substrate == "v1_laminar":
        from ncalive_brain.microcircuit.laminar import build_laminar_topology
        return build_laminar_topology(cfg, rng_np, device, dtype)
    return build_generic_topology(cfg, rng_np, device, dtype)


class MicrocircuitState:
    def __init__(
        self,
        cfg: MicrocircuitConfig,
        reg: ChannelRegistry,
        topo: Topology,
        B: int,
        device: torch.device,
        dtype: torch.dtype,
        rng: RngBundle,
        init_tick: int = 0,
    ):
        self.cfg = cfg
        self.reg = reg
        self.topo = topo
        self.B = int(B)
        self.N = int(topo.N)
        self.E = int(topo.E)
        self.device = device
        self.dtype = dtype
        self.dt_ms = float(cfg.plant.dt_ms)
        self.tick = int(init_tick)

        p = cfg.plant
        cell_ch = torch.zeros((self.B, self.N, reg.n_cell), device=device, dtype=dtype)
        spread = float(p.v_init_spread_mv)
        if spread > 0:
            cell_ch[..., reg.c_idx("v")] = p.v_reset + rng.uniform(
                (self.B, self.N), device, dtype, low=-spread, high=spread
            )
        else:
            cell_ch[..., reg.c_idx("v")] = p.v_reset
        for name in ("is_exc", "is_gaba", "c_PV", "c_SST", "c_5HT3aR", "vip_expr", "c_L23", "c_L4", "c_L5", "c_L6"):
            if name in topo.phenotype_cell and name in reg.cell_index:
                arr = torch.tensor(topo.phenotype_cell[name], device=device, dtype=dtype)
                cell_ch[..., reg.c_idx(name)] = arr.unsqueeze(0).expand(self.B, -1)
        self.cell_ch = cell_ch

        edge_ch = torch.zeros((self.B, self.E, reg.n_edge), device=device, dtype=dtype)
        s_ampa = torch.clamp(
            torch.normal(
                mean=float(cfg.graph.init_s_ampa_mean),
                std=float(cfg.graph.init_s_ampa_std),
                size=(self.B, self.E),
                generator=rng.torch,
                dtype=torch.float32,
            ).to(device=device, dtype=dtype),
            min=float(cfg.graph.s_init_min),
        )
        s_gaba = torch.clamp(
            torch.normal(
                mean=float(cfg.graph.init_s_gaba_mean),
                std=float(cfg.graph.init_s_gaba_std),
                size=(self.B, self.E),
                generator=rng.torch,
                dtype=torch.float32,
            ).to(device=device, dtype=dtype),
            min=float(cfg.graph.s_init_min),
        )
        exc = topo.edge_src_is_exc.unsqueeze(0)
        nmda_ratio = float(p.nmda_ratio_init)
        edge_ch[..., reg.e_idx("s_ampa")] = s_ampa * exc
        edge_ch[..., reg.e_idx("s_nmda")] = s_ampa * nmda_ratio * exc
        edge_ch[..., reg.e_idx("s_gaba")] = s_gaba * (1.0 - exc)
        if cfg.mechanisms.gabab:
            edge_ch[..., reg.e_idx("s_gabab")] = edge_ch[..., reg.e_idx("s_gaba")] * float(cfg.mech.gabab_ratio_init)
        if cfg.mechanisms.stp:
            edge_ch[..., reg.e_idx("stp_u")] = 0.0
            edge_ch[..., reg.e_idx("stp_x")] = 1.0
        if cfg.mechanisms.spine_turnover:
            edge_ch[..., reg.e_idx("spine")] = float(cfg.mech.spine_init)

        k_lat = len(reg.latent_indices)
        if k_lat > 0 and cfg.input_diet.latent_init_std > 0:
            edge_ch[..., reg.latent_indices] = rng.randn(
                (self.B, self.E, k_lat), device, dtype
            ) * float(cfg.input_diet.latent_init_std)
        self.edge_ch = edge_ch
        self.edge_ch_init_cpu = edge_ch.detach().cpu().clone()
        self.edge_last_t = torch.full(
            (self.B, self.E), int(init_tick), dtype=torch.long, device=device
        )

        self.tau_base_ms = torch.tensor(
            reg.tau_base_ms[reg.latent_indices], device=device, dtype=dtype
        ) if k_lat > 0 else torch.zeros(0, device=device, dtype=dtype)
        self.tau_factor = torch.ones(k_lat, device=device, dtype=dtype)
        self.fixed_decay_rate = reg.base_tau_rate_tensor(device, dtype).clone()
        self._decay_rates_override: torch.Tensor | None = None
        eq_target = torch.zeros(reg.n_edge, device=device, dtype=dtype)
        if cfg.mechanisms.stp:
            eq_target[reg.e_idx("stp_x")] = 1.0
        if cfg.mechanisms.spine_turnover:
            eq_target[reg.e_idx("spine")] = float(cfg.mech.spine_rest)
        self.equilibrium_target = eq_target
        self._has_affine = bool((eq_target != 0).any().item())
        self.neuro_ext_drive = torch.zeros((self.B, 3), device=device, dtype=dtype)
        self.neuro_spatial_drive = torch.zeros((self.B, self.N, 3), device=device, dtype=dtype)
        self._diff_cache: dict[Any, Any] = {}

        self.m_env = torch.zeros(self.B, device=device, dtype=dtype)
        self.m_env_prev = torch.zeros(self.B, device=device, dtype=dtype)
        self._m_env_prev_last_tick = int(init_tick) - 1
        self.spike_now = torch.zeros(self.B, self.N, device=device, dtype=dtype)
        self.spike_ring = torch.zeros(
            self.B, int(topo.L), self.N, device=device, dtype=dtype
        )
        self.counters: dict[str, int] = {
            "edge_rows_gathered": 0,
            "edge_rows_touched": 0,
            "edge_rows_materialized": 0,
            "edge_plasticity_rows_updated": 0,
            "edge_head_rows_evaluated": 0,
            "explicit_bulk_materializations": 0,
            "dense_all_edge_passes": 0,
            "modulator_onset_consolidations": 0,
            "stp_release_updates": 0,
            "structural_rewire_events": 0,
            "structural_edges_pruned": 0,
            "structural_edges_born": 0,
            "ticks": 0,
        }
        self.lesioned_mask = torch.zeros(self.N, dtype=torch.bool, device=device)

    def effective_decay_rates(self) -> torch.Tensor:
        if self._decay_rates_override is not None:
            return self._decay_rates_override
        rates = self.fixed_decay_rate.clone()
        k_lat = len(self.reg.latent_indices)
        if k_lat > 0:
            eff_tau = self.tau_base_ms * self.tau_factor
            rates[self.reg.latent_indices] = 1.0 / eff_tau
        return rates

    def materialize_rows(self, eids: torch.Tensor, t: int | None = None) -> torch.Tensor:
        """Read materialized values at tick t for edge ids eids without mutating state."""
        t_now = self.tick if t is None else int(t)
        idx_e = self.edge_last_t[:, eids]
        elapsed_ms = (t_now - idx_e).to(self.dtype) * self.dt_ms
        rates = self.effective_decay_rates()
        stored = self.edge_ch[:, eids, :]
        fac = torch.exp(-elapsed_ms.unsqueeze(-1) * rates.unsqueeze(0))
        if self._has_affine:
            tgt = self.equilibrium_target.unsqueeze(0).unsqueeze(0)
            return tgt + (stored - tgt) * fac
        return stored * fac

    def materialize_all_in_place(self, t: int | None = None, explicit_bulk: bool = True) -> None:
        """Explicit bulk materialization (never called in normal step())."""
        t_now = self.tick if t is None else int(t)
        elapsed_ms = (t_now - self.edge_last_t).to(self.dtype) * self.dt_ms
        rates = self.effective_decay_rates()
        fac = torch.exp(-elapsed_ms.unsqueeze(-1) * rates.unsqueeze(0).unsqueeze(0))
        if self._has_affine:
            tgt = self.equilibrium_target.view(1, 1, -1)
            new_ch = tgt + (self.edge_ch - tgt) * fac
        else:
            new_ch = self.edge_ch * fac
        if torch.is_grad_enabled() and self.edge_ch.requires_grad:
            self.edge_ch = new_ch
        else:
            self.edge_ch.copy_(new_ch)
        self.edge_last_t.fill_(t_now)
        if explicit_bulk:
            self.counters["explicit_bulk_materializations"] += 1

    def commit_lazy_rows(
        self,
        eids: torch.Tensor,
        mat: torch.Tensor,
        delta: torch.Tensor,
        touched_b: torch.Tensor,
        t: int | None = None,
    ) -> None:
        """Write materialized values + impulse deltas on touched rows only (eids unique)."""
        t_now = self.tick if t is None else int(t)
        if eids.numel() == 0:
            return
        last_t = self.edge_last_t[:, eids]
        stored = self.edge_ch[:, eids, :]
        tb = touched_b.unsqueeze(-1)
        new_vals = torch.where(tb, mat + delta, stored)
        new_last = torch.where(touched_b, torch.full_like(last_t, t_now), last_t)
        if torch.is_grad_enabled() and (delta.requires_grad or self.edge_ch.requires_grad):
            self.edge_ch = self.edge_ch.index_copy(1, eids, new_vals)
            self.edge_last_t = self.edge_last_t.index_copy(1, eids, new_last)
        else:
            self.edge_ch[:, eids, :] = new_vals
            self.edge_last_t[:, eids] = new_last
        self.counters["edge_rows_gathered"] += int(self.B * eids.numel())
        self.counters["edge_rows_touched"] += int(touched_b.sum().item())
        self.counters["edge_rows_materialized"] += int(touched_b.sum().item())
        self.counters["edge_plasticity_rows_updated"] += int(touched_b.sum().item())

    def apply_lazy_impulses(
        self, eids: torch.Tensor, delta: torch.Tensor, touched_b: torch.Tensor, t: int | None = None
    ) -> torch.Tensor:
        """Apply impulses on touched rows; untouched (b, e) rows remain bit-identical."""
        t_now = self.tick if t is None else int(t)
        mat = self.materialize_rows(eids, t=t_now)
        self.commit_lazy_rows(eids, mat, delta, touched_b, t=t_now)
        return mat

    def commit_compacted_pairs(self, b_lin: torch.Tensor, new_vals: torch.Tensor, t: int) -> None:
        """Write new_vals [M, C_edge] to unique flattened row indices b*E + e."""
        m = int(b_lin.numel())
        if m == 0:
            return
        ec_flat = self.edge_ch.reshape(self.B * self.E, self.reg.n_edge)
        lt_flat = self.edge_last_t.reshape(self.B * self.E)
        new_lt = torch.full_like(b_lin, int(t), dtype=torch.long, device=self.device)
        if torch.is_grad_enabled() and new_vals.requires_grad:
            self.edge_ch = ec_flat.index_copy(0, b_lin, new_vals).view(self.B, self.E, self.reg.n_edge)
            self.edge_last_t = lt_flat.index_copy(0, b_lin, new_lt).view(self.B, self.E)
        else:
            ec_flat[b_lin] = new_vals
            lt_flat[b_lin] = new_lt
        self.counters["edge_rows_gathered"] += m
        self.counters["edge_rows_touched"] += m
        self.counters["edge_rows_materialized"] += m
        self.counters["edge_plasticity_rows_updated"] += m

    def clone_shallow_tensors(self) -> "MicrocircuitState":
        other = MicrocircuitState.__new__(MicrocircuitState)
        other.cfg = self.cfg
        other.reg = self.reg
        other.topo = self.topo
        other.B = self.B
        other.N = self.N
        other.E = self.E
        other.device = self.device
        other.dtype = self.dtype
        other.dt_ms = self.dt_ms
        other.tick = int(self.tick)
        other.cell_ch = self.cell_ch.clone()
        other.edge_ch = self.edge_ch.clone()
        other.edge_ch_init_cpu = self.edge_ch_init_cpu.clone()
        other.edge_last_t = self.edge_last_t.clone()
        other.tau_base_ms = self.tau_base_ms.clone()
        other.tau_factor = self.tau_factor.clone()
        other.fixed_decay_rate = self.fixed_decay_rate.clone()
        other._decay_rates_override = None
        other.equilibrium_target = self.equilibrium_target.clone()
        other._has_affine = bool(self._has_affine)
        other.neuro_ext_drive = self.neuro_ext_drive.clone()
        other.neuro_spatial_drive = self.neuro_spatial_drive.clone()
        other._diff_cache = {}
        other.m_env = self.m_env.clone()
        other.m_env_prev = self.m_env_prev.clone()
        other._m_env_prev_last_tick = int(self._m_env_prev_last_tick)
        other.spike_now = self.spike_now.clone()
        other.spike_ring = self.spike_ring.clone()
        other.counters = dict(self.counters)
        other.lesioned_mask = self.lesioned_mask.clone()
        return other

    def state_dict(self) -> dict[str, Any]:
        return cpu_clone_tree(
            {
                "tick": int(self.tick),
                "cell_ch": self.cell_ch,
                "edge_ch": self.edge_ch,
                "edge_last_t": self.edge_last_t,
                "tau_base_ms": self.tau_base_ms,
                "tau_factor": self.tau_factor,
                "m_env": self.m_env,
                "m_env_prev": self.m_env_prev,
                "spike_now": self.spike_now,
                "spike_ring": self.spike_ring,
                "counters": dict(self.counters),
                "lesioned_mask": self.lesioned_mask,
                "edge_ch_init": self.edge_ch_init_cpu,
                "neuro_ext_drive": self.neuro_ext_drive,
                "neuro_spatial_drive": self.neuro_spatial_drive,
                "topology": self.topo.state_dict(),
            }
        )

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.tick = int(sd["tick"])
        self.cell_ch = sd["cell_ch"].to(device=self.device, dtype=self.dtype).clone()
        self.edge_ch = sd["edge_ch"].to(device=self.device, dtype=self.dtype).clone()
        self.edge_last_t = sd["edge_last_t"].to(device=self.device, dtype=torch.long).clone()
        self.tau_base_ms = sd["tau_base_ms"].to(device=self.device, dtype=self.dtype).clone()
        self.tau_factor = sd["tau_factor"].to(device=self.device, dtype=self.dtype).clone()
        self.m_env = sd["m_env"].to(device=self.device, dtype=self.dtype).clone()
        self.m_env_prev = (
            sd["m_env_prev"].to(device=self.device, dtype=self.dtype).clone()
            if "m_env_prev" in sd
            else self.m_env.clone()
        )
        self._m_env_prev_last_tick = int(self.tick) - 1
        self.spike_now = sd["spike_now"].to(device=self.device, dtype=self.dtype).clone()
        self.spike_ring = sd["spike_ring"].to(device=self.device, dtype=self.dtype).clone()
        self.counters = {k: int(v) for k, v in sd["counters"].items()}
        self.lesioned_mask = sd["lesioned_mask"].to(device=self.device).clone()
        self.edge_ch_init_cpu = sd["edge_ch_init"].cpu().clone()
        if "neuro_ext_drive" in sd:
            self.neuro_ext_drive = sd["neuro_ext_drive"].to(device=self.device, dtype=self.dtype).clone()
        else:
            self.neuro_ext_drive = torch.zeros((self.B, 3), device=self.device, dtype=self.dtype)
        if "neuro_spatial_drive" in sd:
            self.neuro_spatial_drive = sd["neuro_spatial_drive"].to(device=self.device, dtype=self.dtype).clone()
        else:
            self.neuro_spatial_drive = torch.zeros((self.B, self.N, 3), device=self.device, dtype=self.dtype)
        if "topology" in sd:
            new_topo = Topology.from_state_dict(sd["topology"], self.device, self.dtype)
            self.topo = new_topo
            self.N = int(new_topo.N)
            self.E = int(new_topo.E)
            self._diff_cache = {}
        self._decay_rates_override = None
