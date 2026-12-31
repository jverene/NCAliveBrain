"""Bounded, inspectable local structural rewiring operator for arm-A A3D organisms.

Stateless across events: holds only immutable `st_cfg` copy and `caps` dict. All mutable
state lives on `org` (`edge_birth_step`, `edge_last_active`, `rng_struct.np`,
`curriculum_extra_state` pure-Python counters/history) so checkpoint resume into a fresh
default operator is bitwise exact on CPU. Never imports E/meta modules or FastAPI/server.
Never calls k-NN truncation: local candidates use `cKDTree.query_ball_point` radius balls
weighted by Gaussian P(d) * projection_weights (never `cKDTree.query`). Never forms N x N
arrays or matrices.
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from ncalive_brain.microcircuit.a3d_config import Structural3DConfig
from ncalive_brain.microcircuit.a3d_topology_edit import (
    compute_delay_ticks_exact,
    is_present_in_sorted_keys,
    make_new_edge_ch_rows,
    pair_keys,
)

BIRTH_CAUSES = ("create_local_activity", "create_long_range_projection")

PRUNE_CAUSES = (
    "prune_dead_endpoint",
    "prune_forbidden_projection",
    "prune_negligible_weight",
    "prune_weak_strength",
    "prune_prolonged_inactivity",
    "prune_degree_budget",
    "prune_synapse_budget",
    "prune_wiring_budget",
)
PC_DEAD = 0
PC_FORB = 1
PC_NEG = 2
PC_WEAK = 3
PC_INACT = 4
PC_DEG = 5
PC_SYN = 6
PC_WL = 7

INVARIANT_PRUNE_CAUSES = PRUNE_CAUSES[0:2]
NATURAL_PRUNE_CAUSES = PRUNE_CAUSES[2:5]
BUDGET_PRUNE_CAUSES = PRUNE_CAUSES[5:8]

DEFAULT_STRUCTURAL_CAPS: dict[str, int | float] = {
    "max_synapses_cap": 159921,
    "max_in_degree_cap": 72,
    "max_out_degree_cap": 72,
    "max_wiring_length_um_cap": 49119621.068172075,
}

HISTORY_CAP = 256
BIRTH_SCORE_RATE_SCALE_HZ = 40.0


def compute_survival_scores(
    s_eff: np.ndarray,
    ela: np.ndarray,
    t: int,
    activity_score_weight: float,
    survival_recency_weight: float,
) -> np.ndarray:
    se = np.asarray(s_eff, dtype=np.float64)
    el = np.asarray(ela, dtype=np.float64)
    dt_act = np.maximum(0.0, float(int(t)) - np.minimum(el, float(int(t))))
    return (
        se
        + float(activity_score_weight) * np.exp(-dt_act / 5000.0)
        + float(survival_recency_weight) / (1.0 + dt_act / 1000.0)
    )


def compute_birth_scores(
    rate_ema_hz: np.ndarray,
    src_c: np.ndarray,
    dst_c: int | np.ndarray,
    len_um: np.ndarray,
    activity_score_weight: float,
    wiring_length_penalty_weight: float,
) -> np.ndarray:
    r = np.asarray(rate_ema_hz, dtype=np.float64)
    sc = np.asarray(src_c, dtype=np.int64)
    if np.isscalar(dst_c):
        dst_rates = float(r[int(dst_c)])
    else:
        dst_rates = r[np.asarray(dst_c, dtype=np.int64)]
    act_term = np.tanh((r[sc] + dst_rates) / BIRTH_SCORE_RATE_SCALE_HZ)
    return float(activity_score_weight) * act_term - float(wiring_length_penalty_weight) * (np.asarray(len_um, dtype=np.float64) / 1000.0)


def lowest_survival_order(surv: np.ndarray, src: np.ndarray, dst: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Edge ids from `idx` ordered by surv ascending, tie src ascending, tie dst ascending."""
    ii = np.asarray(idx, dtype=np.int64)
    if ii.size == 0:
        return np.zeros(0, dtype=np.int64)
    ord_local = np.lexsort((dst[ii], src[ii], surv[ii]))
    return ii[ord_local]


def natural_prune_count(pruned_by_cause: dict[str, int]) -> int:
    return int(sum(int(pruned_by_cause.get(c, 0)) for c in NATURAL_PRUNE_CAUSES))


def budget_prune_count(pruned_by_cause: dict[str, int]) -> int:
    return int(sum(int(pruned_by_cause.get(c, 0)) for c in BUDGET_PRUNE_CAUSES))


def invariant_prune_count(pruned_by_cause: dict[str, int]) -> int:
    return int(sum(int(pruned_by_cause.get(c, 0)) for c in INVARIANT_PRUNE_CAUSES))


def compute_prune_phase1(
    src: np.ndarray,
    dst: np.ndarray,
    ebs: np.ndarray,
    ela: np.ndarray,
    s_eff: np.ndarray,
    surv: np.ndarray,
    alive: np.ndarray,
    region_idx: np.ndarray,
    proj_w: np.ndarray,
    t: int,
    st_cfg: Structural3DConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure Phase 1 prune partition. Returns (keep_idx, pruned_idx, pruned_codes) indexing PRUNE_CAUSES."""
    e0 = int(len(src))
    cause_code = np.full(e0, -1, dtype=np.int64)

    m_dead = (~alive[src]) | (~alive[dst])
    cause_code[m_dead] = PC_DEAD

    pw_e = proj_w[region_idx[src], region_idx[dst]]
    m_forb = (cause_code < 0) & (pw_e <= 0.0)
    cause_code[m_forb] = PC_FORB

    grace_ok = (int(t) - ebs) >= int(st_cfg.grace_ticks)
    rem_nat = int(st_cfg.max_prune_natural_per_event)

    pools = (
        (PC_NEG, (s_eff < float(st_cfg.prune_negligible_weight))),
        (PC_WEAK, (s_eff < float(st_cfg.prune_min_strength))),
        (PC_INACT, ((int(t) - ela) >= int(st_cfg.inactivity_source_silence_ticks))),
    )
    for code, cond in pools:
        if rem_nat <= 0:
            break
        mask = (cause_code < 0) & grace_ok & cond
        cand = np.where(mask)[0].astype(np.int64)
        if cand.size == 0:
            continue
        ordered = lowest_survival_order(surv, src, dst, cand)
        take = ordered[: min(int(ordered.size), rem_nat)]
        cause_code[take] = int(code)
        rem_nat -= int(take.size)

    pruned_idx = np.where(cause_code >= 0)[0].astype(np.int64)
    keep_idx = np.where(cause_code < 0)[0].astype(np.int64)
    return keep_idx, pruned_idx, cause_code[pruned_idx].astype(np.int64)


def compute_hard_budget_prunes(
    c_src: np.ndarray,
    c_dst: np.ndarray,
    c_len: np.ndarray,
    c_surv: np.ndarray,
    caps: dict[str, int | float],
    n_cells: int,
) -> np.ndarray:
    """Pure Phase 3 hard budget prunes. Returns cause code array (-1 keep, else PC_DEG/PC_SYN/PC_WL)."""
    n_edges = int(len(c_src))
    n_c = int(n_cells)
    keep = np.ones(n_edges, dtype=bool)
    codes = np.full(n_edges, -1, dtype=np.int64)

    in_cap = int(caps["max_in_degree_cap"])
    out_cap = int(caps["max_out_degree_cap"])
    syn_cap = int(caps["max_synapses_cap"])
    wl_cap = float(caps["max_wiring_length_um_cap"])

    in_deg = np.bincount(c_dst, minlength=n_c).astype(np.int64)
    viol_in = np.where(in_deg > in_cap)[0].astype(np.int64)
    if viol_in.size:
        keep_ids = np.where(keep)[0].astype(np.int64)
        ord_dst = keep_ids[np.lexsort((c_src[keep_ids], c_dst[keep_ids]))]
        cnt = np.bincount(c_dst[keep], minlength=n_c).astype(np.int64)
        off = np.zeros(n_c + 1, dtype=np.int64)
        np.cumsum(cnt, out=off[1:])
        for cj in viol_in.tolist():
            s0, s1 = int(off[cj]), int(off[cj + 1])
            if s1 - s0 <= in_cap:
                continue
            slice_ids = ord_dst[s0:s1]
            low = lowest_survival_order(c_surv, c_src, c_dst, slice_ids)
            take = low[: (s1 - s0) - in_cap]
            keep[take] = False
            codes[take] = PC_DEG

    out_deg = np.bincount(c_src[keep], minlength=n_c).astype(np.int64)
    viol_out = np.where(out_deg > out_cap)[0].astype(np.int64)
    if viol_out.size:
        keep_ids = np.where(keep)[0].astype(np.int64)
        ord_src = keep_ids[np.lexsort((c_dst[keep_ids], c_src[keep_ids]))]
        cnt = np.bincount(c_src[keep], minlength=n_c).astype(np.int64)
        off = np.zeros(n_c + 1, dtype=np.int64)
        np.cumsum(cnt, out=off[1:])
        for cs in viol_out.tolist():
            s0, s1 = int(off[cs]), int(off[cs + 1])
            if s1 - s0 <= out_cap:
                continue
            slice_ids = ord_src[s0:s1]
            low = lowest_survival_order(c_surv, c_src, c_dst, slice_ids)
            take = low[: (s1 - s0) - out_cap]
            keep[take] = False
            codes[take] = PC_DEG

    n_rem = int(np.sum(keep))
    if n_rem > syn_cap:
        rem_ids = np.where(keep)[0].astype(np.int64)
        low = lowest_survival_order(c_surv, c_src, c_dst, rem_ids)
        take = low[: n_rem - syn_cap]
        keep[take] = False
        codes[take] = PC_SYN

    wl_rem = float(np.sum(c_len[keep], dtype=np.float64))
    if wl_rem > wl_cap:
        rem_ids = np.where(keep)[0].astype(np.int64)
        if rem_ids.size > 1:
            low = lowest_survival_order(c_surv, c_src, c_dst, rem_ids)
            cum_len = np.cumsum(c_len[low], dtype=np.float64)
            excess = wl_rem - wl_cap
            k_pr = int(np.searchsorted(cum_len, excess, side="left")) + 1
            k_pr = min(k_pr, int(rem_ids.size) - 1)
            take = low[:k_pr]
            keep[take] = False
            codes[take] = PC_WL

    return codes


def make_newborn_edge_arrays(
    mc_cfg: Any,
    n_new: int,
    src_exc_cell_np: np.ndarray,
    sa_idx: int,
    sn_idx: int,
    sg_idx: int,
    n_edge_channels: int,
    s_ampa_init: float,
    s_gaba_init: float,
    nmda_ratio: float,
) -> np.ndarray:
    if int(n_new) == 0:
        return np.zeros((0, int(n_edge_channels)), dtype=np.float32)
    rows_t = make_new_edge_ch_rows(
        mc_cfg,
        int(n_new),
        np.asarray(src_exc_cell_np, dtype=np.float64),
        int(sa_idx),
        int(sn_idx),
        int(sg_idx),
        int(n_edge_channels),
        float(s_ampa_init),
        float(s_gaba_init),
        float(nmda_ratio),
        dtype=torch.float32,
    )
    return rows_t.detach().cpu().numpy().astype(np.float32)


class A3DStructuralOperator:
    """Stateless local structural rewiring operator invoked between ticks by A3DOrganism."""

    def __init__(self, st_cfg: Structural3DConfig | dict[str, Any], caps: dict[str, Any] | None = None):
        if isinstance(st_cfg, dict):
            self.st_cfg = Structural3DConfig(**copy.deepcopy(st_cfg))
        else:
            self.st_cfg = copy.deepcopy(st_cfg)
        merged = dict(DEFAULT_STRUCTURAL_CAPS)
        if caps is not None:
            unknown = set(caps.keys()) - set(DEFAULT_STRUCTURAL_CAPS.keys())
            if unknown:
                raise ValueError(f"unknown structural cap override keys: {sorted(unknown)}")
            merged.update(caps)
        self.caps = {
            "max_synapses_cap": int(merged["max_synapses_cap"]),
            "max_in_degree_cap": int(merged["max_in_degree_cap"]),
            "max_out_degree_cap": int(merged["max_out_degree_cap"]),
            "max_wiring_length_um_cap": float(merged["max_wiring_length_um_cap"]),
        }
        for k in ("max_synapses_cap", "max_in_degree_cap", "max_out_degree_cap"):
            if self.caps[k] < 1:
                raise ValueError(f"{k} must be >= 1")
        if self.caps["max_wiring_length_um_cap"] <= 0.0:
            raise ValueError("max_wiring_length_um_cap must be > 0")

    def bind_organism(self, org: Any) -> None:
        return None

    def state_dict(self) -> dict[str, Any]:
        return {"st_cfg": copy.deepcopy(self.st_cfg.__dict__), "caps": dict(self.caps)}

    def run_at_tick(self, org: Any, t: int) -> dict[str, Any]:
        with torch.no_grad():
            return self._run_at_tick_inner(org, int(t))

    def _run_at_tick_inner(self, org: Any, t_now: int) -> dict[str, Any]:
        t_start_wall = time.perf_counter()
        if int(org.engine.tick) != int(t_now):
            raise ValueError(f"run_at_tick called at t={t_now} but org.engine.tick={int(org.engine.tick)}")
        st_cfg = self.st_cfg
        caps = self.caps

        org.flush_major_weight_events(emit_event=True)
        org.materialize_to_current_tick()

        eng = org.engine
        st = eng.state
        topo = eng.topo
        reg = eng.reg
        n = int(topo.N)
        e0 = int(topo.E)
        l_ring = int(st.spike_ring.shape[1])
        sa_idx, sn_idx, sg_idx = reg.e_idx("s_ampa"), reg.e_idx("s_nmda"), reg.e_idx("s_gaba")

        src = topo.edge_src.detach().cpu().numpy().astype(np.int64).copy()
        dst = topo.edge_dst.detach().cpu().numpy().astype(np.int64).copy()
        delay = topo.edge_delay.detach().cpu().numpy().astype(np.int64).copy()
        len_um = topo.edge_len_um.detach().cpu().numpy().astype(np.float64).copy()
        ec = st.edge_ch[0].detach().cpu().numpy().copy().astype(np.float32)
        init_np = st.edge_ch_init_cpu[0].detach().cpu().numpy().copy().astype(np.float32)
        ebs = org.edge_birth_step.detach().cpu().numpy().astype(np.int64).copy()
        ela = org.edge_last_active.detach().cpu().numpy().astype(np.int64).copy()

        alive = np.asarray(org.alive_mask, dtype=bool).copy()
        region_idx = np.asarray(org.region_idx_np, dtype=np.int64).copy()
        exc_cell_f = np.asarray(topo.phenotype_cell["is_exc"], dtype=np.float64)
        is_exc_cell_b = exc_cell_f > 0.5
        proj_w = np.asarray(org.a3d_cfg.scaffold.projection_weights, dtype=np.float64)
        rate_ema = np.asarray(org.rate_ema_hz, dtype=np.float64).copy()
        pos_np = topo.positions.detach().cpu().numpy().astype(np.float64)

        if np.any(ela > t_now) or np.any(ebs > t_now):
            raise RuntimeError("edge_last_active or edge_birth_step exceeds current tick before rewire")
        if np.any(src == dst):
            raise RuntimeError("pre-existing autapse in graph before rewire")
        keys0 = pair_keys(src, dst, n)
        if int(np.unique(keys0).size) != e0:
            raise RuntimeError("pre-existing duplicate (src,dst) before rewire")

        src_exc_b = is_exc_cell_b[src]
        s_eff = np.where(src_exc_b, ec[:, sa_idx], ec[:, sg_idx]).astype(np.float64)
        surv = compute_survival_scores(
            s_eff, ela, t_now, float(st_cfg.activity_score_weight), float(st_cfg.survival_recency_weight)
        )

        kept1_idx, pruned1_idx, p1_codes = compute_prune_phase1(
            src, dst, ebs, ela, s_eff, surv, alive, region_idx, proj_w, t_now, st_cfg
        )

        kept_keys_sorted = np.sort(pair_keys(src[kept1_idx], dst[kept1_idx], n))
        blocked_keys_sorted = np.sort(pair_keys(src[pruned1_idx], dst[pruned1_idx], n))

        in_deg = np.bincount(dst[kept1_idx], minlength=n).astype(np.int64)
        out_deg = np.bincount(src[kept1_idx], minlength=n).astype(np.int64)
        wl_kept1 = float(np.sum(len_um[kept1_idx], dtype=np.float64))
        e_kept1 = int(len(kept1_idx))

        max_in_cap = int(caps["max_in_degree_cap"])
        max_out_cap = int(caps["max_out_degree_cap"])
        max_syn_cap = int(caps["max_synapses_cap"])
        max_wl_cap = float(caps["max_wiring_length_um_cap"])
        cand_cap_total = int(st_cfg.max_candidates_per_update)
        pool_sz = int(st_cfg.candidate_pool_size)
        max_birth = int(st_cfg.max_birth_per_event)

        n_regions = int(proj_w.shape[0])
        region_members_alive = [np.where((region_idx == r) & alive)[0].astype(np.int64) for r in range(n_regions)]
        reg_pool: list[np.ndarray] = []
        reg_p: list[np.ndarray] = []
        for rj in range(n_regions):
            src_regs_ok = [r for r in range(n_regions) if float(proj_w[r, rj]) > 0.0 and region_members_alive[r].size > 0]
            pool = (
                np.sort(np.concatenate([region_members_alive[r] for r in src_regs_ok]).astype(np.int64))
                if src_regs_ok
                else np.zeros(0, dtype=np.int64)
            )
            reg_pool.append(pool)
            if pool.size:
                w = proj_w[region_idx[pool], rj].astype(np.float64)
                reg_p.append(w / float(np.sum(w)))
            else:
                reg_p.append(np.zeros(0, dtype=np.float64))

        tree = cKDTree(pos_np)
        n_targets_max = max(1, cand_cap_total // pool_sz)
        interval = int(st_cfg.interval_ticks)
        start_idx = int(((t_now // interval) * n_targets_max) % n)
        win = (start_idx + np.arange(n_targets_max, dtype=np.int64)) % n
        targets_arr = win[alive[win]]
        if targets_arr.size > 1:
            _, first_t = np.unique(targets_arr, return_index=True)
            targets = targets_arr[np.sort(first_t)].astype(np.int64).tolist()
        else:
            targets = targets_arr.astype(np.int64).tolist()

        k_loc_target = min(pool_sz, max(0, int(round(float(st_cfg.local_candidate_fraction) * pool_sz))))
        k_reg_target = max(0, pool_sz - k_loc_target)
        k_accept_target = max(1, int(math.ceil(max_birth / max(1, n_targets_max))))

        candidates_evaluated = 0
        n_born_phase2 = 0
        acc_wl = 0.0
        out_added = np.zeros(n, dtype=np.int64)
        accepted_keys_set: set[int] = set()

        born_src_l: list[int] = []
        born_dst_l: list[int] = []
        born_delay_l: list[int] = []
        born_len_l: list[float] = []
        born_score_l: list[float] = []
        born_is_local_l: list[bool] = []

        sigma_b = float(st_cfg.sigma_birth_um)
        sigma_b2 = max(1e-12, 2.0 * sigma_b * sigma_b)
        r_loc_um = float(st_cfg.local_birth_radius_um)
        min_delay = int(org.mc_cfg.graph.min_delay_ticks)
        max_delay = int(org.mc_cfg.graph.max_delay_ticks)
        dt_ms = float(org.mc_cfg.plant.dt_ms)
        cv_um_ms = float(org.mc_cfg.graph.cv_um_per_ms)
        delay_e_ms = float(org.mc_cfg.graph.synaptic_delay_e_ms)
        delay_i_ms = float(org.mc_cfg.graph.synaptic_delay_i_ms)

        rng = org.rng_struct.np

        for j in targets:
            if n_born_phase2 >= max_birth or candidates_evaluated >= cand_cap_total:
                break
            if e_kept1 + n_born_phase2 >= max_syn_cap or (wl_kept1 + acc_wl) > max_wl_cap:
                break
            if int(in_deg[j]) >= max_in_cap:
                continue

            rj = int(region_idx[j])
            ball = np.asarray(tree.query_ball_point(pos_np[j], r=r_loc_um), dtype=np.int64)
            if ball.size:
                loc_ok = (
                    (ball != j)
                    & alive[ball]
                    & (proj_w[region_idx[ball], rj] > 0.0)
                    & (out_deg[ball] < max_out_cap)
                )
                loc_pool = np.sort(ball[loc_ok].astype(np.int64))
            else:
                loc_pool = np.zeros(0, dtype=np.int64)

            wl_loc = np.zeros(0, dtype=np.float64)
            if loc_pool.size and k_loc_target > 0:
                dl = np.linalg.norm(pos_np[loc_pool] - pos_np[j][None, :], axis=1)
                wl_loc = proj_w[region_idx[loc_pool], rj] * np.exp(-(dl * dl) / sigma_b2)
                pos_w = wl_loc > 0.0
                loc_pool = loc_pool[pos_w]
                wl_loc = wl_loc[pos_w]
            if loc_pool.size and k_loc_target > 0 and float(np.sum(wl_loc)) > 0.0:
                k_l = min(int(k_loc_target), int(loc_pool.size))
                p_l = wl_loc / float(np.sum(wl_loc))
                sel_l = rng.choice(loc_pool.size, size=k_l, replace=False, p=p_l)
                loc_draw = loc_pool[np.asarray(sel_l, dtype=np.int64)]
            else:
                loc_draw = np.zeros(0, dtype=np.int64)

            if k_reg_target > 0 and reg_pool[rj].size > 0:
                rp = reg_pool[rj]
                k_r = min(int(k_reg_target), int(rp.size))
                sel_r = rng.choice(rp.size, size=k_r, replace=False, p=reg_p[rj])
                reg_draw = rp[np.asarray(sel_r, dtype=np.int64)]
            else:
                reg_draw = np.zeros(0, dtype=np.int64)

            if loc_draw.size == 0 and reg_draw.size == 0:
                continue
            raw_src = np.concatenate([loc_draw, reg_draw]).astype(np.int64)
            raw_local = np.concatenate(
                [np.ones(int(loc_draw.size), dtype=bool), np.zeros(int(reg_draw.size), dtype=bool)]
            )

            # Exact first-occurrence order and origin via np.unique first indices (vectorized, no dict loop).
            u_vals, first_idx = np.unique(raw_src, return_index=True)
            order_by_first = np.argsort(first_idx, kind="stable")
            first_sorted = first_idx[order_by_first]
            cand_src_ord = u_vals[order_by_first]
            cand_loc_ord = raw_local[first_sorted]

            rem_cand_budget = int(cand_cap_total) - int(candidates_evaluated)
            if rem_cand_budget <= 0:
                break
            k_take = min(int(cand_src_ord.size), int(rem_cand_budget))
            cand_src = cand_src_ord[:k_take]
            cand_local = cand_loc_ord[:k_take]
            candidates_evaluated += int(k_take)

            d_um_c = np.linalg.norm(pos_np[cand_src] - pos_np[j][None, :], axis=1).astype(np.float64)
            len_um_c32 = d_um_c.astype(np.float32).astype(np.float64)
            mean_delay_ms = np.where(exc_cell_f[cand_src] > 0.5, delay_e_ms, delay_i_ms)
            max_len_for_delay = (float(max_delay) * dt_ms - mean_delay_ms - 0.5 * dt_ms) * cv_um_ms
            keys_c = cand_src.astype(np.int64) * np.int64(n) + np.int64(j)

            exist_c = is_present_in_sorted_keys(keys_c, kept_keys_sorted)
            blocked_c = is_present_in_sorted_keys(keys_c, blocked_keys_sorted)
            accepted_c = np.asarray([int(kk) in accepted_keys_set for kk in keys_c.tolist()], dtype=bool)

            base_ok = (
                (cand_src != j)
                & alive[cand_src]
                & bool(alive[j])
                & (proj_w[region_idx[cand_src], rj] > 0.0)
                & (~exist_c)
                & (~blocked_c)
                & (~accepted_c)
                & ((out_deg[cand_src] + out_added[cand_src]) < max_out_cap)
                & (d_um_c <= max_len_for_delay)
            )
            cand_idx_pre = np.where(base_ok)[0].astype(np.int64)
            if cand_idx_pre.size == 0:
                continue

            delay_pre = compute_delay_ticks_exact(org.mc_cfg, exc_cell_f[cand_src[cand_idx_pre]], d_um_c[cand_idx_pre])
            delay_full_c = np.full(k_take, -1, dtype=np.int64)
            delay_full_c[cand_idx_pre] = delay_pre
            delay_ok_pre = (
                (delay_pre >= min_delay)
                & (delay_pre <= max_delay)
                & (delay_pre >= 1)
                & (delay_pre < l_ring)
            )
            cand_idx_ok = cand_idx_pre[delay_ok_pre]
            if cand_idx_ok.size == 0:
                continue

            scores_ok = compute_birth_scores(
                rate_ema,
                cand_src[cand_idx_ok],
                j,
                len_um_c32[cand_idx_ok],
                float(st_cfg.activity_score_weight),
                float(st_cfg.wiring_length_penalty_weight),
            )
            ord_b = np.lexsort((cand_src[cand_idx_ok], -scores_ok))

            j_acc = 0
            for pos_in_ok in ord_b.tolist():
                if j_acc >= k_accept_target or n_born_phase2 >= max_birth:
                    break
                if int(in_deg[j]) + j_acc >= max_in_cap:
                    break
                ci = int(cand_idx_ok[int(pos_in_ok)])
                sc_src = int(cand_src[ci])
                if int(out_deg[sc_src]) + int(out_added[sc_src]) >= max_out_cap:
                    continue
                ln32 = float(len_um_c32[ci])
                if wl_kept1 + acc_wl + ln32 > max_wl_cap:
                    continue
                if e_kept1 + n_born_phase2 >= max_syn_cap:
                    continue
                key_i = int(keys_c[ci])
                if key_i in accepted_keys_set:
                    continue
                d_this = int(delay_full_c[ci])
                if not (min_delay <= d_this <= max_delay and 1 <= d_this < l_ring):
                    continue

                born_src_l.append(sc_src)
                born_dst_l.append(int(j))
                born_delay_l.append(d_this)
                born_len_l.append(ln32)
                born_score_l.append(float(scores_ok[int(pos_in_ok)]))
                born_is_local_l.append(bool(cand_local[ci]))
                accepted_keys_set.add(key_i)
                out_added[sc_src] += 1
                j_acc += 1
                n_born_phase2 += 1
                acc_wl += ln32

        n_b = len(born_src_l)
        if n_b != n_born_phase2:
            raise RuntimeError("internal birth count mismatch")

        src_b = np.asarray(born_src_l, dtype=np.int64)
        dst_b = np.asarray(born_dst_l, dtype=np.int64)
        delay_b = np.asarray(born_delay_l, dtype=np.int64)
        len_b = np.asarray(born_len_l, dtype=np.float64)
        ec_b = make_newborn_edge_arrays(
            org.mc_cfg,
            n_b,
            exc_cell_f[src_b] if n_b else np.zeros(0),
            sa_idx,
            sn_idx,
            sg_idx,
            int(ec.shape[1]),
            float(st_cfg.weak_init_s_ampa),
            float(st_cfg.weak_init_s_gaba),
            float(org.mc_cfg.plant.nmda_ratio_init),
        )
        init_b = ec_b.copy()
        ebs_b = np.full(n_b, t_now, dtype=np.int64)
        ela_b = np.full(n_b, t_now, dtype=np.int64)
        seff_b = (
            np.where(is_exc_cell_b[src_b], float(st_cfg.weak_init_s_ampa), float(st_cfg.weak_init_s_gaba)).astype(np.float64)
            if n_b
            else np.zeros(0, dtype=np.float64)
        )
        surv_b = (
            compute_survival_scores(
                seff_b, ela_b, t_now, float(st_cfg.activity_score_weight), float(st_cfg.survival_recency_weight)
            )
            if n_b
            else np.zeros(0, dtype=np.float64)
        )
        bscore_b = np.asarray(born_score_l, dtype=np.float64)
        blocal_b = np.asarray(born_is_local_l, dtype=bool)

        n_k1 = int(len(kept1_idx))
        c_src = np.concatenate([src[kept1_idx], src_b]).astype(np.int64)
        c_dst = np.concatenate([dst[kept1_idx], dst_b]).astype(np.int64)
        c_delay = np.concatenate([delay[kept1_idx], delay_b]).astype(np.int64)
        c_len = np.concatenate([len_um[kept1_idx], len_b]).astype(np.float64)
        c_ec = np.ascontiguousarray(np.concatenate([ec[kept1_idx], ec_b], axis=0).astype(np.float32))
        c_init = np.ascontiguousarray(np.concatenate([init_np[kept1_idx], init_b], axis=0).astype(np.float32))
        c_ebs = np.concatenate([ebs[kept1_idx], ebs_b]).astype(np.int64)
        c_ela = np.concatenate([ela[kept1_idx], ela_b]).astype(np.int64)
        c_surv = np.concatenate([surv[kept1_idx], surv_b]).astype(np.float64)
        c_bscore = np.concatenate([np.zeros(n_k1, dtype=np.float64), bscore_b])
        c_blocal = np.concatenate([np.zeros(n_k1, dtype=bool), blocal_b])
        c_is_born = np.concatenate([np.zeros(n_k1, dtype=bool), np.ones(n_b, dtype=bool)])
        c_orig_eid = np.concatenate([kept1_idx.astype(np.int64), np.full(n_b, -1, dtype=np.int64)])

        p3_codes = compute_hard_budget_prunes(c_src, c_dst, c_len, c_surv, caps, n)
        keep_comb = p3_codes < 0

        fin_idx = np.where(keep_comb)[0].astype(np.int64)
        if fin_idx.size == 0:
            raise RuntimeError("structural event would empty topology; refusing commit")

        fin_born_comb_idx = fin_idx[c_is_born[fin_idx]]
        n_born_commit = int(fin_born_comb_idx.size)
        if n_born_commit > 1:
            ord_b_fin = np.lexsort((c_dst[fin_born_comb_idx], c_src[fin_born_comb_idx]))
            fin_born_comb_idx = fin_born_comb_idx[ord_b_fin]

        born_records: list[dict[str, Any]] = []
        born_cause_counts = {c: 0 for c in BIRTH_CAUSES}
        for ci in fin_born_comb_idx.tolist():
            s_i = int(c_src[ci])
            d_i = int(c_dst[ci])
            cause_b = "create_local_activity" if bool(c_blocal[ci]) else "create_long_range_projection"
            born_cause_counts[cause_b] += 1
            sa_aft = float(c_ec[ci, sa_idx])
            sg_aft = float(c_ec[ci, sg_idx])
            seff_aft = float(sa_aft if is_exc_cell_b[s_i] else sg_aft)
            born_records.append(
                {
                    "tick": int(t_now),
                    "lifetime_step": int(t_now),
                    "src": s_i,
                    "dst": d_i,
                    "region_src": int(region_idx[s_i]),
                    "region_dst": int(region_idx[d_i]),
                    "cause": cause_b,
                    "s_ampa_before": 0.0,
                    "s_ampa_after": sa_aft,
                    "s_gaba_before": 0.0,
                    "s_gaba_after": sg_aft,
                    "s_eff_before": 0.0,
                    "s_eff_after": seff_aft,
                    "delay_ticks": int(c_delay[ci]),
                    "len_um": float(c_len[ci]),
                    "edge_birth_step": int(c_ebs[ci]),
                    "edge_age_ticks": 0,
                    "edge_last_active": int(c_ela[ci]),
                    "birth_score": float(c_bscore[ci]),
                }
            )

        p3_old_comb_idx = np.where((~keep_comb) & (~c_is_born))[0].astype(np.int64)
        p3_old_eids = c_orig_eid[p3_old_comb_idx].astype(np.int64)
        p3_old_codes = p3_codes[p3_old_comb_idx].astype(np.int64)

        all_pr_eids = np.concatenate([pruned1_idx.astype(np.int64), p3_old_eids])
        all_pr_codes = np.concatenate([p1_codes.astype(np.int64), p3_old_codes])
        if all_pr_eids.size:
            ord_pr = np.argsort(all_pr_eids, kind="stable")
            all_pr_eids = all_pr_eids[ord_pr]
            all_pr_codes = all_pr_codes[ord_pr]

        pruned_records: list[dict[str, Any]] = []
        prune_cause_counts = {c: 0 for c in PRUNE_CAUSES}
        for k, eid in enumerate(all_pr_eids.tolist()):
            s_i = int(src[eid])
            d_i = int(dst[eid])
            cause_p = PRUNE_CAUSES[int(all_pr_codes[k])]
            prune_cause_counts[cause_p] += 1
            sa_b = float(ec[eid, sa_idx])
            sg_b = float(ec[eid, sg_idx])
            pruned_records.append(
                {
                    "tick": int(t_now),
                    "lifetime_step": int(t_now),
                    "src": s_i,
                    "dst": d_i,
                    "region_src": int(region_idx[s_i]),
                    "region_dst": int(region_idx[d_i]),
                    "cause": cause_p,
                    "s_ampa_before": sa_b,
                    "s_ampa_after": 0.0,
                    "s_gaba_before": sg_b,
                    "s_gaba_after": 0.0,
                    "s_eff_before": float(s_eff[eid]),
                    "s_eff_after": 0.0,
                    "delay_ticks": int(delay[eid]),
                    "len_um": float(len_um[eid]),
                    "edge_birth_step": int(ebs[eid]),
                    "edge_age_ticks": int(t_now - int(ebs[eid])),
                    "edge_last_active": int(ela[eid]),
                    "surv_score": float(surv[eid]),
                }
            )

        n_pruned_commit = len(pruned_records)
        e_before = int(e0)
        e_expected_after = e_before - n_pruned_commit + n_born_commit
        if e_expected_after != int(fin_idx.size):
            raise RuntimeError(
                f"net transition identity failed pre-commit: {e_before} - {n_pruned_commit} + {n_born_commit} != {int(fin_idx.size)}"
            )

        new_src = np.ascontiguousarray(c_src[fin_idx])
        new_dst = np.ascontiguousarray(c_dst[fin_idx])
        new_delay = np.ascontiguousarray(c_delay[fin_idx])
        new_len = np.ascontiguousarray(c_len[fin_idx])
        new_ec = np.ascontiguousarray(c_ec[fin_idx])
        new_init = np.ascontiguousarray(c_init[fin_idx])
        new_ebs = np.ascontiguousarray(c_ebs[fin_idx])
        new_ela = np.ascontiguousarray(c_ela[fin_idx])

        pre_checks = self._compute_invariant_checks(
            new_src, new_dst, new_delay, new_len, new_ec, new_ebs, new_ela, n, l_ring, alive,
            region_idx, proj_w, is_exc_cell_b, sa_idx, sn_idx, sg_idx, org, t_now, caps,
        )
        if not all(pre_checks.values()):
            raise RuntimeError(f"pre-commit structural invariants failed: {[k for k, v in pre_checks.items() if not v]}")

        res_c = org.commit_rewire(
            new_src=new_src,
            new_dst=new_dst,
            new_delay=new_delay,
            new_len_um=new_len,
            new_ec_rows=new_ec,
            new_ebs=new_ebs,
            new_ela=new_ela,
            new_init_rows=new_init,
            born_records=born_records,
            pruned_records=pruned_records,
            birth_cause_counts=born_cause_counts,
            prune_cause_counts=prune_cause_counts,
            update_engine_structural_counters=True,
            t=t_now,
        )

        post_e_ok = int(org.engine.E) == e_expected_after and int(res_c["E_after"]) == e_expected_after
        post_checks = dict(pre_checks)
        post_checks["commit_e_after_matches_expected"] = bool(post_e_ok)
        post_checks["commit_accounting_flags_ok"] = bool(res_c["accounting_identity_ok"] and res_c["removed_minus_added_net_check"])
        post_event_invariants_ok = bool(all(post_checks.values()))

        n_nat_pruned = natural_prune_count(prune_cause_counts)
        n_bud_pruned = budget_prune_count(prune_cause_counts)
        n_inv_pruned = invariant_prune_count(prune_cause_counts)
        same_event_cancelled = int(n_born_phase2 - n_born_commit)

        wl_after = float(np.sum(org.engine.topo.edge_len_um.detach().cpu().numpy().astype(np.float64), dtype=np.float64))
        in_deg_after = np.bincount(org.engine.topo.edge_dst.detach().cpu().numpy().astype(np.int64), minlength=n).astype(np.int64)
        out_deg_after = np.bincount(org.engine.topo.edge_src.detach().cpu().numpy().astype(np.int64), minlength=n).astype(np.int64)
        in_max_after = int(in_deg_after.max(initial=0))
        out_max_after = int(out_deg_after.max(initial=0))

        wall_ms = (time.perf_counter() - t_start_wall) * 1000.0

        extra = org.curriculum_extra_state
        totals = extra.setdefault("a3d_structural_totals", {})
        _init_totals_defaults(totals)
        totals["n_structural_ticks_invoked"] = int(totals["n_structural_ticks_invoked"]) + 1
        totals["candidates_evaluated_total"] = int(totals["candidates_evaluated_total"]) + int(candidates_evaluated)
        totals["born_candidates_accepted_pre_budget_total"] = int(totals["born_candidates_accepted_pre_budget_total"]) + int(n_born_phase2)
        totals["same_event_birth_budget_cancelled_total"] = int(totals["same_event_birth_budget_cancelled_total"]) + int(same_event_cancelled)
        totals["max_candidates_per_event_observed"] = max(int(totals["max_candidates_per_event_observed"]), int(candidates_evaluated))
        totals["max_born_per_event_observed"] = max(int(totals["max_born_per_event_observed"]), int(n_born_commit))
        totals["max_natural_pruned_per_event_observed"] = max(int(totals["max_natural_pruned_per_event_observed"]), int(n_nat_pruned))
        totals["max_synapses_observed"] = max(int(totals["max_synapses_observed"]), int(org.engine.E))
        totals["max_wiring_length_um_observed"] = max(float(totals["max_wiring_length_um_observed"]), float(wl_after))
        totals["max_in_degree_observed"] = max(int(totals["max_in_degree_observed"]), int(in_max_after))
        totals["max_out_degree_observed"] = max(int(totals["max_out_degree_observed"]), int(out_max_after))
        totals["all_post_event_invariants_ok"] = bool(totals["all_post_event_invariants_ok"] and post_event_invariants_ok)

        ev_summary = {
            "tick": int(t_now),
            "E_before": int(e_before),
            "E_after": int(org.engine.E),
            "n_born": int(n_born_commit),
            "n_pruned": int(n_pruned_commit),
            "n_pruned_natural": int(n_nat_pruned),
            "n_pruned_budget": int(n_bud_pruned),
            "n_pruned_invariant": int(n_inv_pruned),
            "born_candidates_accepted_pre_budget": int(n_born_phase2),
            "same_event_birth_budget_cancelled": int(same_event_cancelled),
            "candidates_evaluated": int(candidates_evaluated),
            "born_by_cause": dict(born_cause_counts),
            "pruned_by_cause": dict(prune_cause_counts),
            "total_wiring_length_um": float(wl_after),
            "max_in_deg": int(in_max_after),
            "max_out_deg": int(out_max_after),
            "accounting_identity_ok": bool(res_c["accounting_identity_ok"]),
            "removed_minus_added_net_check": bool(res_c["removed_minus_added_net_check"]),
            "post_event_invariants_ok": bool(post_event_invariants_ok),
            "post_event_checks": dict(post_checks),
            "synapses_revision": int(org.engine.synapses_revision),
            "topology_changed": bool(res_c["topology_changed"]),
            "explicit_bulk_materializations_cum": int(st.counters.get("explicit_bulk_materializations", 0)),
        }
        hist = extra.setdefault("structural_event_history", [])
        hist.append(ev_summary)
        if len(hist) > HISTORY_CAP:
            drop = len(hist) - HISTORY_CAP
            del hist[:drop]
            totals["history_entries_dropped_total"] = int(totals["history_entries_dropped_total"]) + int(drop)

        # Wall-clock telemetry is intentionally kept OUT of checkpointed state (non-deterministic).
        wtail = getattr(org, "_structural_wall_ms_tail", None)
        if wtail is None:
            wtail = []
            org._structural_wall_ms_tail = wtail
        wtail.append((int(t_now), float(wall_ms)))
        if len(wtail) > HISTORY_CAP:
            del wtail[: len(wtail) - HISTORY_CAP]

        return {
            "tick": int(t_now),
            "E_before": int(e_before),
            "E_after": int(org.engine.E),
            "n_born": int(n_born_commit),
            "n_pruned": int(n_pruned_commit),
            "n_pruned_natural": int(n_nat_pruned),
            "n_pruned_budget": int(n_bud_pruned),
            "n_pruned_invariant": int(n_inv_pruned),
            "born_candidates_accepted_pre_budget": int(n_born_phase2),
            "same_event_birth_budget_cancelled": int(same_event_cancelled),
            "candidates_evaluated": int(candidates_evaluated),
            "born_by_cause": dict(born_cause_counts),
            "pruned_by_cause": dict(prune_cause_counts),
            "created": born_records,
            "pruned": pruned_records,
            "accounting_identity_ok": bool(res_c["accounting_identity_ok"]),
            "removed_minus_added_net_check": bool(res_c["removed_minus_added_net_check"]),
            "post_event_invariants_ok": bool(post_event_invariants_ok),
            "post_event_checks": dict(post_checks),
            "synapses_revision": int(org.engine.synapses_revision),
            "topology_changed": bool(res_c["topology_changed"]),
            "total_wiring_length_um_after": float(wl_after),
            "max_in_deg_after": int(in_max_after),
            "max_out_deg_after": int(out_max_after),
            "wall_ms": float(wall_ms),
            "L_ring_unchanged": int(org.engine.topo.L) == l_ring,
        }

    @staticmethod
    def _compute_invariant_checks(
        new_src: np.ndarray,
        new_dst: np.ndarray,
        new_delay: np.ndarray,
        new_len: np.ndarray,
        new_ec: np.ndarray,
        new_ebs: np.ndarray,
        new_ela: np.ndarray,
        n: int,
        l_ring: int,
        alive: np.ndarray,
        region_idx: np.ndarray,
        proj_w: np.ndarray,
        is_exc_cell_b: np.ndarray,
        sa_idx: int,
        sn_idx: int,
        sg_idx: int,
        org: Any,
        t_now: int,
        caps: dict[str, Any],
    ) -> dict[str, bool]:
        e = len(new_src)
        keys = pair_keys(new_src, new_dst, n)
        src_exc = is_exc_cell_b[new_src]
        sa = new_ec[:, sa_idx].astype(np.float64)
        sn = new_ec[:, sn_idx].astype(np.float64)
        sg = new_ec[:, sg_idx].astype(np.float64)
        in_deg = np.bincount(new_dst, minlength=n)
        out_deg = np.bincount(new_src, minlength=n)
        wl = float(np.sum(new_len, dtype=np.float64))
        pl = org.mc_cfg.plasticity
        delay_min_ok = bool(np.all(new_delay >= int(org.mc_cfg.graph.min_delay_ticks))) and bool(np.all(new_delay >= 1))
        delay_max_ok = bool(np.all(new_delay < l_ring)) and bool(np.all(new_delay <= int(org.mc_cfg.graph.max_delay_ticks)))
        return {
            "no_duplicates": bool(len(np.unique(keys)) == e),
            "no_autapses": bool(np.all(new_src != new_dst)),
            "endpoints_in_range": bool(np.all((new_src >= 0) & (new_src < n) & (new_dst >= 0) & (new_dst < n))),
            "synapse_count_cap_ok": bool(e <= int(caps["max_synapses_cap"])),
            "in_degree_cap_ok": bool(int(in_deg.max(initial=0)) <= int(caps["max_in_degree_cap"])),
            "out_degree_cap_ok": bool(int(out_deg.max(initial=0)) <= int(caps["max_out_degree_cap"])),
            "wiring_length_cap_ok": bool(wl <= float(caps["max_wiring_length_um_cap"]) + 1e-6),
            "no_forbidden_projection_edges": bool(np.all(proj_w[region_idx[new_src], region_idx[new_dst]] > 0.0)),
            "no_dead_endpoint_edges": bool(np.all(alive[new_src]) and np.all(alive[new_dst])),
            "delays_in_ring_range": bool(delay_min_ok and delay_max_ok),
            "dale_gating_ok": bool(
                np.all(sa[~src_exc] == 0.0)
                and np.all(sn[~src_exc] == 0.0)
                and np.all(sg[src_exc] == 0.0)
            ),
            "strengths_finite_nonneg_bounded": bool(
                np.all(np.isfinite(sa))
                and np.all(np.isfinite(sn))
                and np.all(np.isfinite(sg))
                and np.all(sa >= 0.0)
                and np.all(sn >= 0.0)
                and np.all(sg >= 0.0)
                and np.all(sa <= float(pl.s_max_ampa) + 1e-6)
                and np.all(sn <= float(pl.s_max_nmda) + 1e-6)
                and np.all(sg <= float(pl.s_max_gaba) + 1e-6)
            ),
            "bookkeeping_ranges_ok": bool(np.all(new_ebs <= t_now) and np.all(new_ela <= t_now) and np.all(new_ela >= 0)),
            "nonempty_graph": bool(e >= 1),
        }


def _init_totals_defaults(totals: dict[str, Any]) -> None:
    defaults: dict[str, Any] = {
        "n_structural_ticks_invoked": 0,
        "candidates_evaluated_total": 0,
        "born_candidates_accepted_pre_budget_total": 0,
        "same_event_birth_budget_cancelled_total": 0,
        "max_candidates_per_event_observed": 0,
        "max_born_per_event_observed": 0,
        "max_natural_pruned_per_event_observed": 0,
        "max_synapses_observed": 0,
        "max_wiring_length_um_observed": 0.0,
        "max_in_degree_observed": 0,
        "max_out_degree_observed": 0,
        "all_post_event_invariants_ok": True,
        "history_entries_dropped_total": 0,
    }
    for k, v in defaults.items():
        if k not in totals:
            totals[k] = v
