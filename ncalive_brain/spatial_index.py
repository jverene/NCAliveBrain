"""Scalable sparse geometric neighbourhood index backed by a k-d tree."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree


class SpatialIndex:
    """Maintains local geometric neighbourhoods for active (alive) cells only.

    Rebuilt lazily only when geometry_version changes. Neighbour queries use bounded
    k-d tree lookups, never an all-pairs distance matrix.
    """

    def __init__(self, default_radius: float, max_neighbors: int = 24):
        self.default_radius = float(default_radius)
        self.max_neighbors = int(max_neighbors)
        self.tree: cKDTree | None = None
        self.active_cell_ids: np.ndarray = np.empty(0, dtype=np.int64)
        self.positions_active: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.geometry_version: int = -1
        self.rebuild_count: int = 0
        self.last_rebuild_ms: float = 0.0
        self.total_rebuild_ms: float = 0.0

    def rebuild_if_needed(
        self,
        positions_all: np.ndarray,
        alive_mask: np.ndarray,
        geometry_version: int,
        force: bool = False,
    ) -> bool:
        if not force and self.tree is not None and self.geometry_version == geometry_version:
            return False
        t0 = time.perf_counter()
        pos_np = np.asarray(positions_all, dtype=np.float64)
        alive_np = np.asarray(alive_mask, dtype=bool)
        active_ids = np.nonzero(alive_np)[0].astype(np.int64)
        self.active_cell_ids = active_ids
        self.positions_active = np.ascontiguousarray(pos_np[active_ids], dtype=np.float64)
        self.tree = cKDTree(self.positions_active) if len(active_ids) > 0 else None
        self.geometry_version = int(geometry_version)
        self.rebuild_count += 1
        self.last_rebuild_ms = (time.perf_counter() - t0) * 1000.0
        self.total_rebuild_ms += self.last_rebuild_ms
        return True

    def query_radius_pairs(
        self,
        radius: float | None = None,
        max_neighbors: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return global-id directed edges (src, dst, dist) among active cells.

        For every cell only its nearest max_neighbors neighbours within radius are
        returned, bounding memory by O(N * max_neighbors).
        """
        r = float(self.default_radius if radius is None else radius)
        cap = int(self.max_neighbors if max_neighbors is None else max_neighbors)
        m = len(self.active_cell_ids)
        if self.tree is None or m == 0 or cap <= 0:
            empty_i = np.empty(0, dtype=np.int64)
            empty_f = np.empty(0, dtype=np.float64)
            return empty_i, empty_i.copy(), empty_f
        k = min(cap + 1, m)
        dists, idxs = self.tree.query(
            self.positions_active, k=k, distance_upper_bound=r, workers=1
        )
        if k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        local_src = np.arange(m, dtype=np.int64)[:, None]
        valid = (idxs < m) & np.isfinite(dists) & (dists <= r) & (idxs != local_src)
        src_local, col_local = np.nonzero(valid)
        dst_local = idxs[src_local, col_local]
        edge_dist = dists[src_local, col_local]
        # Cap degree deterministically by (src, dist, dst)
        order = np.lexsort((dst_local, edge_dist, src_local))
        src_local = src_local[order]
        dst_local = dst_local[order]
        edge_dist = edge_dist[order]
        if len(src_local):
            starts = np.flatnonzero(np.r_[True, src_local[1:] != src_local[:-1]])
            counts = np.diff(np.r_[starts, len(src_local)])
            ranks = np.arange(len(src_local)) - np.repeat(starts, counts)
            keep = ranks < cap
            src_local = src_local[keep]
            dst_local = dst_local[keep]
            edge_dist = edge_dist[keep]
        src_global = self.active_cell_ids[src_local]
        dst_global = self.active_cell_ids[dst_local]
        final_order = np.lexsort((dst_global, src_global))
        return src_global[final_order], dst_global[final_order], edge_dist[final_order]

    def query_radius_for_cells(
        self,
        cell_ids: np.ndarray,
        radius: float,
        max_neighbors: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bounded radius query for a specific subset of global cell ids."""
        if self.tree is None or len(cell_ids) == 0 or max_neighbors <= 0:
            e_i = np.empty(0, dtype=np.int64)
            return e_i, e_i.copy(), np.empty(0, dtype=np.float64)
        pos = self.positions_active
        # map global ids to tree rows
        rows = np.searchsorted(self.active_cell_ids, cell_ids)
        rows_clipped = np.clip(rows, 0, max(len(self.active_cell_ids) - 1, 0))
        valid_row = (len(self.active_cell_ids) > 0) & (rows < len(self.active_cell_ids)) & (
            self.active_cell_ids[rows_clipped] == cell_ids
        )
        query_pos = np.empty((len(cell_ids), 3), dtype=np.float64)
        query_pos[valid_row] = self.positions_active[rows_clipped[valid_row]]
        k = min(max_neighbors + 1, len(self.active_cell_ids))
        dists, idxs = self.tree.query(query_pos, k=k, distance_upper_bound=radius, workers=1)
        if k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        q_src, col = np.nonzero((idxs < len(self.active_cell_ids)) & np.isfinite(dists) & (dists <= radius))
        src_g = np.asarray(cell_ids, dtype=np.int64)[q_src]
        dst_local = idxs[q_src, col]
        dst_g = self.active_cell_ids[dst_local]
        edge_d = dists[q_src, col]
        not_self = src_g != dst_g
        src_g, dst_g, edge_d = src_g[not_self], dst_g[not_self], edge_d[not_self]
        # cap per original query cell by (query_index, dist, dst)
        order = np.lexsort((dst_g, edge_d, q_src[not_self]))
        q_s = q_src[not_self][order]
        src_g, dst_g, edge_d = src_g[order], dst_g[order], edge_d[order]
        if len(q_s):
            starts = np.flatnonzero(np.r_[True, q_s[1:] != q_s[:-1]])
            counts = np.diff(np.r_[starts, len(q_s)])
            ranks = np.arange(len(q_s)) - np.repeat(starts, counts)
            keep = ranks < max_neighbors
            src_g, dst_g, edge_d = src_g[keep], dst_g[keep], edge_d[keep]
        return src_g, dst_g, edge_d

    def neighbors_of(self, cell_id: int, radius: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.tree is None:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        r = float(self.default_radius if radius is None else radius)
        # find local row if active
        matches = np.flatnonzero(self.active_cell_ids == int(cell_id))
        if len(matches) == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        row = int(matches[0])
        pts = self.positions_active[row : row + 1]
        dists, idxs = self.tree.query(pts, k=min(self.max_neighbors + 1, len(self.active_cell_ids)), distance_upper_bound=r)
        d = np.atleast_1d(dists[0])
        ix = np.atleast_1d(idxs[0])
        mask = (ix < len(self.active_cell_ids)) & np.isfinite(d) & (ix != row) & (d <= r)
        return self.active_cell_ids[ix[mask]].astype(np.int64), d[mask].astype(np.float64)

    def stats(self) -> dict[str, Any]:
        return {
            "active_points": int(len(self.active_cell_ids)),
            "geometry_version": self.geometry_version,
            "rebuild_count": self.rebuild_count,
            "last_rebuild_ms": self.last_rebuild_ms,
            "total_rebuild_ms": self.total_rebuild_ms,
        }
