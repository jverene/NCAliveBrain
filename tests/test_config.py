import pytest
import yaml

from ncalive_brain.config import BrainConfig, apply_overrides, parse_override_pairs
from ncalive_brain.devices import report_devices, resolve_device, resolve_dtype


def test_default_config_validates_and_resolves_budgets():
    cfg = BrainConfig.from_dict({})
    assert cfg.budgets.max_cells == cfg.geometry.num_cells
    assert cfg.budgets.max_synapses > 0
    assert cfg.plasticity.w_min < cfg.plasticity.w_max
    assert len(cfg.geometry.projection_weights) == len(cfg.geometry.region_names)


def test_yaml_roundtrip_and_unknown_key_rejection(tmp_path):
    cfg = BrainConfig.from_dict({"seed": 7, "geometry": {"num_cells": 123}})
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg.to_dict()))
    loaded = yaml.safe_load(p.read_text())
    cfg2 = BrainConfig.from_dict(loaded)
    assert cfg2.to_dict() == cfg.to_dict()
    with pytest.raises(ValueError, match="Unknown config key"):
        BrainConfig.from_dict({"geometry": {"num_cellz": 5}})


def test_overrides_and_validation():
    pairs = parse_override_pairs(["geometry.num_cells=2000", "plasticity.enabled=false", "task.name=delayed_xor"])
    cfg = apply_overrides(BrainConfig.from_dict({}), pairs)
    assert cfg.geometry.num_cells == 2000
    assert cfg.plasticity.enabled is False
    assert cfg.task.name == "delayed_xor"
    with pytest.raises(ValueError):
        apply_overrides(cfg, {"plasticity": {"w_min": 5.0, "w_max": -5.0}})


def test_devices_report_and_resolution():
    rep = report_devices(BrainConfig.from_dict({}))
    assert rep["cpu"]["available"] is True
    assert rep["resolved"] == "cpu"
    assert str(resolve_device("cpu")) == "cpu"
    assert str(resolve_device("auto")) in ("cpu", "cuda", "mps")
    assert resolve_dtype("float32") is not None
