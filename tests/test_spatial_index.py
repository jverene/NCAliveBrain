import numpy as np
from scipy.spatial import cKDTree

from ncalive_brain.spatial_index import SpatialIndex


def test_radius_neighbours_match_bruteforce_on_tiny_case():
    rng = np.random.default_rng(0)
    pos = rng.uniform(-0.5, 0.5, size=(40, 3))
    alive = np.ones(40, dtype=bool)
    alive[[3, 11]] = False
    idx = SpatialIndex(default_radius=0.2, max_neighbors=8)
    rebuilt = idx.rebuild_if_needed(pos, alive, geometry_version=0)
    assert rebuilt
    src, dst, dist = idx.query_radius_pairs()

    active_ids = np.nonzero(alive)[0]
    expected_pairs = set()
    # Brute force only on tiny 40-cell diagnostic case (PRD allows tiny diagnostic dense checks)
    dmat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    for i in active_ids:
        neigh = [j for j in active_ids if j != i and dmat[i, j] <= 0.2]
        neigh.sort(key=lambda j: (dmat[i, j], j))
        for j in neigh[:8]:
            expected_pairs.add((int(i), int(j)))
    got_pairs = set(zip(src.tolist(), dst.tolist()))
    assert got_pairs == expected_pairs
    for s, d, dd in zip(src, dst, dist):
        assert np.isclose(dd, dmat[s, d])


def test_rebuild_only_when_geometry_version_changes():
    rng = np.random.default_rng(1)
    pos = rng.uniform(-1, 1, size=(200, 3))
    alive = np.ones(200, dtype=bool)
    idx = SpatialIndex(default_radius=0.3, max_neighbors=10)
    assert idx.rebuild_if_needed(pos, alive, 0)
    assert not idx.rebuild_if_needed(pos, alive, 0)
    assert not idx.rebuild_if_needed(pos, alive, 0)
    assert idx.rebuild_count == 1
    assert idx.rebuild_if_needed(pos, alive, 1)
    assert idx.rebuild_count == 2


def test_degree_cap_bounds_edge_count_without_dense_allocation():
    rng = np.random.default_rng(2)
    pos = rng.normal(0, 0.15, size=(500, 3))
    alive = np.ones(500, dtype=bool)
    idx = SpatialIndex(default_radius=0.6, max_neighbors=6)
    idx.rebuild_if_needed(pos, alive, 0)
    src, dst, _ = idx.query_radius_pairs()
    assert len(src) <= 500 * 6
    out_counts = np.bincount(src, minlength=500)
    assert out_counts.max() <= 6
