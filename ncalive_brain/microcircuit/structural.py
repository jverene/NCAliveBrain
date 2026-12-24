"""Structural synapse turnover and birth on fixed soma positions (R1, B=1 runtime only).

Invariants:
- Soma positions and soma phenotypes NEVER change (adult cortical plasticity is synapse/spine
  turnover, not soma neurogenesis; soma positions fixed).
- Runs ONLY on explicit structural interval ticks (engine calls when `t % structural_interval_ticks == 0`),
  never in per-ms decay paths. Materializes all edge channels to current tick once (counted in
  `explicit_bulk_materializations` and `edge_rows_materialized` counters via explicit path) before
  reindexing, so lazy timestamps stay exact (`edge_last_t = t` for every row after reassembly).
- Ring buffer length `L` is held FIXED (`ring_L = old L`): births whose delay ticks >= L are rejected
  so `spike_ring` shape and modulo slot mapping never change mid-life.
- Edge order reindexing uses ONE explicit `np.argsort(delay*N + src, kind='stable')` permutation
  applied identically to `Topology` arrays (passed with `sort_canonically=False`) and to all
  `[E, C_edge]` rows of `edge_ch` and `edge_ch_init_cpu`, so synaptic strengths and traces stay
  attached to their `(src, dst)` synapse identity (verified by unit tests).
- Birth candidates use `cKDTree.query_ball_point` radius queries (`mech.structural_birth_radius_um`),
  weighted by 3D Gaussian P(d) = exp(-d_um^2 / (2*sigma^2)) — never k-NN truncation. New synapses
  are excitatory-only (documented structural rule), no autapses unless `allow_autapses`, and no
  duplicate `(src, dst)` pairs (neither within existing surviving graph, within this birth batch,
  nor immediately re-birthing a pair pruned in this same event).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import torch

from ncalive_brain.microcircuit.state import Topology, compute_delay_ticks


def run_structural_rewire(engine: Any, rng_np: np.random.Generator) -> dict[str, Any]:
    if engine.B != 1:
        raise ValueError("run_structural_rewire requires B=1 engine")
    st = engine.state
    topo = engine.topo
    cfg = engine.cfg
    mech = cfg.mech
    reg = engine.reg
    t = int(st.tick)
    L_ring = int(st.spike_ring.shape[1])

    with torch.no_grad():
        st.materialize_all_in_place(t=t, explicit_bulk=True)

        E_before = int(topo.E)
        N = int(topo.N)
        positions_np = topo.positions.detach().cpu().numpy().astype(np.float64)
        src_all = topo.edge_src.cpu().numpy().astype(np.int64)
        dst_all = topo.edge_dst.cpu().numpy().astype(np.int64)
        delay_all = topo.edge_delay.cpu().numpy().astype(np.int64)
        len_all = topo.edge_len_um.detach().cpu().numpy().astype(np.float64)
        edge_np = st.edge_ch[0].detach().cpu().numpy().copy()  # [E, C]
        init_np = st.edge_ch_init_cpu[0].detach().cpu().numpy().copy()  # [E, C]

        prune_ids = np.zeros(0, dtype=np.int64)
        if cfg.mechanisms.spine_turnover and int(mech.structural_max_prune_per_event) > 0:
            sp_idx = reg.e_idx("spine")
            sp_vals = edge_np[:, sp_idx]
            s_ampa_vals = edge_np[:, reg.e_idx("s_ampa")]
            # Candidate prune pool: lowest spine stability first, tie-break lowest s_ampa and index
            order_all = np.lexsort((np.arange(E_before), s_ampa_vals, sp_vals))
            below = [int(i) for i in order_all if float(sp_vals[i]) < float(mech.spine_prune_threshold)]
            min_keep_floor = max(10, int(0.2 * E_before))
            max_prune = min(
                int(mech.structural_max_prune_per_event),
                len(below),
                max(0, E_before - min_keep_floor),
            )
            if max_prune > 0:
                prune_ids = np.asarray(sorted(below[:max_prune]), dtype=np.int64)

        keep_mask = np.ones(E_before, dtype=bool)
        keep_mask[prune_ids] = False
        keep_idx = np.where(keep_mask)[0]

        src_k = src_all[keep_idx].copy()
        dst_k = dst_all[keep_idx].copy()
        delay_k = delay_all[keep_idx].copy()
        len_k = len_all[keep_idx].copy()
        edge_k = edge_np[keep_idx].copy()
        init_k = init_np[keep_idx].copy()

        existing_pairs = set((int(s), int(d)) for s, d in zip(src_k.tolist(), dst_k.tolist()))
        pruned_pairs = set((int(src_all[i]), int(dst_all[i])) for i in prune_ids.tolist())
        blocked_pairs = existing_pairs | pruned_pairs

        new_src: list[int] = []
        new_dst: list[int] = []
        new_delay: list[int] = []
        new_len: list[float] = []
        new_rows: list[np.ndarray] = []

        max_birth = int(mech.structural_max_birth_per_event) if cfg.mechanisms.structural_birth else 0
        if max_birth > 0 and N > 0:
            tree = cKDTree(positions_np)
            r_birth = float(mech.structural_birth_radius_um)
            sig_b = float(mech.structural_birth_sigma_um)
            sig2_b = sig_b * sig_b
            is_exc_np = np.asarray(topo.phenotype_cell["is_exc"]) > 0.5
            target_pool = (
                np.unique(dst_all[prune_ids]) if prune_ids.size > 0 else np.arange(N, dtype=np.int64)
            )
            max_attempts = max(100, 25 * max_birth)
            n_attempts = 0
            nmda_r = float(cfg.plant.nmda_ratio_init)
            while len(new_src) < max_birth and n_attempts < max_attempts:
                n_attempts += 1
                i = int(rng_np.choice(target_pool))
                cands = np.asarray(tree.query_ball_point(positions_np[i], r_birth), dtype=np.int64)
                if not cfg.graph.allow_autapses:
                    cands = cands[cands != i]
                # Excitatory presynaptic sources only for structural birth (documented)
                cands = cands[is_exc_np[cands]]
                if cands.size == 0:
                    continue
                pair_mask = np.array(
                    [(int(s), i) not in blocked_pairs for s in cands.tolist()], dtype=bool
                )
                cands = cands[pair_mask]
                if cands.size == 0:
                    continue
                diff = positions_np[cands] - positions_np[i][None, :]
                d_um = np.sqrt(np.sum(diff * diff, axis=1))
                w = np.exp(-(d_um * d_um) / (2.0 * sig2_b))
                wsum = float(w.sum())
                if wsum <= 0.0:
                    continue
                pick = int(rng_np.choice(cands.size, p=w / wsum))
                s_src = int(cands[pick])
                len_b = float(d_um[pick])
                try:
                    dt_arr = compute_delay_ticks(
                        cfg, np.array([1.0], dtype=np.float64), np.array([len_b], dtype=np.float64), rng_np
                    )
                except ValueError:
                    continue
                d_ticks = int(dt_arr[0])
                if d_ticks < int(cfg.graph.min_delay_ticks) or d_ticks >= L_ring:
                    # Keep ring length L fixed: never introduce delay >= ring capacity
                    continue

                new_src.append(s_src)
                new_dst.append(i)
                new_delay.append(d_ticks)
                new_len.append(len_b)
                existing_pairs.add((s_src, i))
                blocked_pairs.add((s_src, i))

                row = np.zeros(reg.n_edge, dtype=np.float64)
                s_a = float(rng_np.normal(float(cfg.graph.init_s_ampa_mean), float(cfg.graph.init_s_ampa_std)))
                s_a = max(float(cfg.graph.s_init_min), s_a)
                row[reg.e_idx("s_ampa")] = s_a
                row[reg.e_idx("s_nmda")] = s_a * nmda_r
                row[reg.e_idx("s_gaba")] = 0.0
                if cfg.mechanisms.gabab:
                    row[reg.e_idx("s_gabab")] = 0.0
                if cfg.mechanisms.stp:
                    row[reg.e_idx("stp_u")] = 0.0
                    row[reg.e_idx("stp_x")] = 1.0
                if cfg.mechanisms.spine_turnover:
                    row[reg.e_idx("spine")] = float(mech.spine_init)
                # e_lat and mech traces remain 0 at birth; edge_ch_init stores this birth row
                new_rows.append(row)

        n_pruned = int(prune_ids.size)
        n_born = len(new_src)
        if n_pruned == 0 and n_born == 0:
            return {
                "tick": t,
                "n_pruned": 0,
                "n_born": 0,
                "E_before": E_before,
                "E_after": E_before,
                "changed": False,
            }

        if n_born > 0:
            src_cat = np.concatenate([src_k, np.asarray(new_src, dtype=np.int64)])
            dst_cat = np.concatenate([dst_k, np.asarray(new_dst, dtype=np.int64)])
            delay_cat = np.concatenate([delay_k, np.asarray(new_delay, dtype=np.int64)])
            len_cat = np.concatenate([len_k, np.asarray(new_len, dtype=np.float64)])
            edge_cat = np.concatenate([edge_k, np.asarray(new_rows, dtype=np.float64)], axis=0)
            init_cat = np.concatenate([init_k, np.asarray(new_rows, dtype=np.float64)], axis=0)
        else:
            src_cat, dst_cat, delay_cat, len_cat = src_k, dst_k, delay_k, len_k
            edge_cat, init_cat = edge_k, init_k

        info = _commit_reassembled(
            engine, src_cat, dst_cat, delay_cat, len_cat, edge_cat, init_cat, L_ring, t
        )
        st.counters["structural_rewire_events"] = st.counters.get("structural_rewire_events", 0) + 1
        st.counters["structural_edges_pruned"] = st.counters.get("structural_edges_pruned", 0) + n_pruned
        st.counters["structural_edges_born"] = st.counters.get("structural_edges_born", 0) + n_born
        info.update({"n_pruned": n_pruned, "n_born": n_born, "changed": True})
        engine.events.emit(t, "structural", "rewire", values=info)
        return info


def _commit_reassembled(
    engine: Any,
    src_cat: np.ndarray,
    dst_cat: np.ndarray,
    delay_cat: np.ndarray,
    len_cat: np.ndarray,
    edge_cat: np.ndarray,
    init_cat: np.ndarray,
    L_ring: int,
    t: int,
) -> dict[str, Any]:
    """Canonical sort by (delay, src) with ONE stable permutation applied to all edge arrays and state rows."""
    st = engine.state
    topo = engine.topo
    N = int(topo.N)
    E_before = int(topo.E)
    if len(src_cat) == 0:
        raise ValueError("edge reassembly requires at least one remaining synapse")
    perm = np.argsort(delay_cat * N + src_cat, kind="stable")
    src_s = src_cat[perm]
    dst_s = dst_cat[perm]
    delay_s = delay_cat[perm]
    len_s = len_cat[perm]
    edge_s = edge_cat[perm]
    init_s = init_cat[perm]

    positions_np = topo.positions.detach().cpu().numpy().astype(np.float64)
    is_exc_cell = np.asarray(topo.phenotype_cell["is_exc"], dtype=np.float64)
    src_exc_s = is_exc_cell[src_s]

    new_topo = Topology.from_arrays(
        positions_np,
        src_s,
        dst_s,
        delay_s,
        len_s,
        src_exc_s,
        topo.phenotype_cell,
        engine.device,
        st.dtype,
        sort_canonically=False,
        ring_L=L_ring,
    )
    new_edge_t = torch.tensor(edge_s, dtype=st.dtype, device=engine.device).unsqueeze(0)
    new_edge_init_t = torch.tensor(init_s, dtype=st.dtype, device=torch.device("cpu")).unsqueeze(0)

    st.edge_ch = new_edge_t
    st.edge_ch_init_cpu = new_edge_init_t
    st.edge_last_t = torch.full((st.B, new_topo.E), int(t), dtype=torch.long, device=engine.device)
    st.topo = new_topo
    st.N = int(new_topo.N)
    st.E = int(new_topo.E)
    engine.topo = new_topo
    engine.synapses_revision = int(getattr(engine, "synapses_revision", 0)) + 1
    return {
        "tick": int(t),
        "E_before": int(E_before),
        "E_after": int(new_topo.E),
        "L_ring_unchanged": int(new_topo.L) == int(L_ring),
        "synapses_revision": int(engine.synapses_revision),
    }


def lesion_edges(
    engine: Any,
    target_dst_cells: list[int] | None = None,
    fraction: float = 0.5,
    only_exc: bool = True,
    seed: int = 12345,
    source_cell_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Explicitly remove a fraction of synapses (optionally restricted to target/source cells and exc sources).

    Uses a dedicated numpy Generator seeded by `seed` (never consumes organism RNG streams so
    subsequent environmental/background RNG stays paired across branches). Rebuilds topology and
    edge state via `_commit_reassembled` preserving surviving synapse weights and ring length L,
    emits a logged `lesion` event, and returns removal summary. `source_cell_ids=None` (default)
    leaves eligibility and RNG consumption bitwise identical to the original signature.
    """
    if engine.B != 1:
        raise ValueError("lesion_edges requires B=1 engine")
    frac = float(fraction)
    if not (0.0 <= frac <= 1.0):
        raise ValueError("lesion fraction must be in [0, 1]")
    st = engine.state
    topo = engine.topo
    t = int(st.tick)
    L_ring = int(st.spike_ring.shape[1])
    with torch.no_grad():
        st.materialize_all_in_place(t=t, explicit_bulk=True)
    E_before = int(topo.E)
    dst_np = topo.edge_dst.cpu().numpy()
    src_exc_np = np.asarray(topo.phenotype_cell["is_exc"]) > 0.5
    tset = set(int(c) for c in target_dst_cells) if target_dst_cells is not None else None
    src_np = topo.edge_src.cpu().numpy()
    exc_src_edge = src_exc_np[src_np] if only_exc else np.ones(E_before, dtype=bool)
    dst_mask = np.array([(tset is None or int(d) in tset) for d in dst_np.tolist()], dtype=bool)
    if source_cell_ids is not None:
        sset = set(int(c) for c in source_cell_ids)
        src_mask = np.array([int(s) in sset for s in src_np.tolist()], dtype=bool)
        elig_mask = dst_mask & src_mask & exc_src_edge
    else:
        elig_mask = dst_mask & exc_src_edge
    eligible = np.where(elig_mask)[0].astype(np.int64).tolist()
    rng = np.random.default_rng(int(seed))
    n_remove = min(len(eligible), int(round(len(eligible) * frac)))
    if n_remove > 0:
        rem_ids = np.asarray(rng.choice(np.asarray(eligible, dtype=np.int64), size=n_remove, replace=False), dtype=np.int64)
    else:
        rem_ids = np.zeros(0, dtype=np.int64)
    rem_set = set(rem_ids.tolist())
    keep = np.array([i for i in range(E_before) if i not in rem_set], dtype=np.int64)

    src_all = topo.edge_src.cpu().numpy()[keep]
    dst_k = dst_np[keep]
    delay_k = topo.edge_delay.cpu().numpy()[keep]
    len_k = topo.edge_len_um.detach().cpu().numpy()[keep].astype(np.float64)
    edge_k = st.edge_ch[0].detach().cpu().numpy()[keep].copy()
    init_k = st.edge_ch_init_cpu[0].detach().cpu().numpy()[keep].copy()

    info = _commit_reassembled(
        engine, src_all, dst_k, delay_k, len_k, edge_k, init_k, L_ring, t
    )
    st.counters["lesion_edges_removed"] = st.counters.get("lesion_edges_removed", 0) + int(n_remove)
    info.update({"n_removed": int(n_remove), "fraction": frac, "only_exc": bool(only_exc), "seed": int(seed)})
    if source_cell_ids is not None:
        info["source_cell_ids_count"] = int(len(set(int(c) for c in source_cell_ids)))
    engine.events.emit(t, "intervention", "synapse_lesion", values=info)
    return info
