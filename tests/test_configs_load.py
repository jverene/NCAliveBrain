from pathlib import Path

from ncalive_brain.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def test_all_shipped_yaml_configs_load_and_validate():
    files = sorted((ROOT / "configs").glob("*.yaml"))
    assert len(files) >= 5
    for f in files:
        cfg = load_config(f)
        assert cfg.state.hidden_channels == 16
        assert cfg.budgets.max_synapses >= 1
        assert cfg.budgets.max_cells >= 1
