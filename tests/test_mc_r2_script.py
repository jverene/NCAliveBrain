from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_mc_r2_stats import compute_realized_conn_probs, null_worker


def test_null_worker_preserves_degrees_and_distance_bins_on_small_graph():
    rng = np.random.default_rng(4)
    n = 120
    src = rng.integers(0, n, size=900).tolist()
    dst = rng.integers(0, n, size=900).tolist()
    # Remove autapses and duplicates via simple filter
    pairs = sorted({(a, b) for a, b in zip(src, dst) if a != b})
    src = [p[0] for p in pairs]
    dst = [p[1] for p in pairs]
    pos = rng.uniform(0, 400, size=(n, 3))
    out = null_worker(
        {
            "kind": "spatial", "src": src, "dst": dst, "positions": pos,
            "n_swap_attempts": 5000, "null_seed": 99, "null_index": 0, "substrate": "test",
            "graph_seed": 1, "bin_width_um": 50.0, "verify_preservation": True,
        }
    )
    assert out["degrees_preserved_exact"] is True
    assert out["distance_bins_preserved_exact"] is True
    assert out["stats"]["E"] == len(src)


def test_compute_realized_conn_probs_orientation_target_source():
    # pop8: node0 src pop 2, node1 src pop 0; targets: node1 pop 1, node2 pop 1
    src = np.array([0, 0, 2])
    dst = np.array([1, 2, 1])
    pop8 = np.array([2, 1, 0])
    # Build clean explicit case: nodes 0,1 are pop A (say pop idx 0, two nodes), node 2 pop idx 2 (one node)
    pop8 = np.array([0, 0, 2])
    # edges: (0 -> 2) and (1 -> 2): target pop = 2, source pop = 0 (two edges)
    src = np.array([0, 1])
    dst = np.array([2, 2])
    m = compute_realized_conn_probs(src, dst, pop8, 3)
    # N_pop0 = 2, N_pop2 = 1 -> denom for target pop 2 row, source pop 0 col = 1*2 = 2, count = 2 -> 1.0
    assert abs(m[2, 0] - 1.0) < 1e-12
    assert abs(m[0, 2] - 0.0) < 1e-12
