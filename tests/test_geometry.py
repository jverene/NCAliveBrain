import numpy as np
import pytest
from scipy.spatial import cKDTree

from ncalive_brain.config import BrainConfig
from ncalive_brain.geometry import (
    BrainVolume,
    minimum_pair_distance,
    sample_poisson_disk,
    sample_scaffold_positions,
)
from ncalive_brain.rng import RngBundle


def test_cells_are_continuous_and_inside_volume_and_reproducible():
    cfg = BrainConfig.from_dict({"geometry": {"num_cells": 600}})
    p1, meta1 = sample_scaffold_positions(cfg.geometry, 600, np.random.default_rng(42))
    p2, _ = sample_scaffold_positions(cfg.geometry, 600, np.random.default_rng(42))
    p3, _ = sample_scaffold_positions(cfg.geometry, 600, np.random.default_rng(43))
    vol = BrainVolume(cfg.geometry.volume)
    assert vol.contains_np(p1).all()
    assert np.array_equal(p1, p2)
    assert not np.array_equal(p1, p3)
    frac_non_integer = np.mean(np.abs(p1 - np.round(p1)) > 1e-4)
    assert frac_non_integer > 0.99


def test_poisson_min_distance_is_respected():
    cfg = BrainConfig.from_dict({"geometry": {"num_cells": 400}})
    vol = BrainVolume(cfg.geometry.volume)
    r = 0.1
    pts = sample_poisson_disk(vol, 300, r, np.random.default_rng(7))
    assert len(pts) == 300
    assert vol.contains_np(pts).all()
    assert minimum_pair_distance(pts) >= r * 0.97


def test_box_volume_sampling():
    cfg = BrainConfig.from_dict(
        {"geometry": {"volume": {"type": "box", "box_min": [-1, -1, -1], "box_max": [1, 1, 1]}, "num_cells": 100}}
    )
    vol = BrainVolume(cfg.geometry.volume)
    pts = vol.sample_uniform(100, np.random.default_rng(0))
    assert pts.shape == (100, 3)
    assert vol.contains_np(pts).all()


def test_region_assignment_covers_regions():
    cfg = BrainConfig.from_dict({"geometry": {"num_cells": 1000}})
    pos, _ = sample_scaffold_positions(cfg.geometry, 1000, np.random.default_rng(1))
    from ncalive_brain.geometry import assign_regions

    reg = assign_regions(pos, cfg.geometry)
    assert reg.min() >= 0 and reg.max() < len(cfg.geometry.region_names)
    counts = np.bincount(reg, minlength=len(cfg.geometry.region_names))
    assert np.all(counts > 0), f"some region empty: {counts}"
