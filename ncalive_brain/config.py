"""Configuration dataclasses, YAML loading, overrides, and validation."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


def default_brain_ellipsoids() -> list[dict[str, Any]]:
    return [
        {"name": "left_hemisphere", "center": [-0.28, 0.05, 0.10], "radii": [0.37, 0.72, 0.62]},
        {"name": "right_hemisphere", "center": [0.28, 0.05, 0.10], "radii": [0.37, 0.72, 0.62]},
        {"name": "cerebellum", "center": [0.0, -0.58, -0.45], "radii": [0.42, 0.26, 0.26]},
        {"name": "brainstem", "center": [0.0, -0.18, -0.62], "radii": [0.17, 0.19, 0.30]},
    ]


DEFAULT_REGION_NAMES = [
    "frontal_l",
    "frontal_r",
    "parietal_l",
    "parietal_r",
    "temporal_l",
    "temporal_r",
    "occipital_l",
    "occipital_r",
    "cerebellum",
    "brainstem",
]


def default_region_prototypes() -> list[dict[str, Any]]:
    centers_radii = {
        "frontal_l": ([-0.28, 0.44, 0.14], [0.34, 0.40, 0.54]),
        "frontal_r": ([0.28, 0.44, 0.14], [0.34, 0.40, 0.54]),
        "parietal_l": ([-0.33, -0.04, 0.38], [0.32, 0.36, 0.36]),
        "parietal_r": ([0.33, -0.04, 0.38], [0.32, 0.36, 0.36]),
        "temporal_l": ([-0.46, 0.04, -0.20], [0.24, 0.36, 0.26]),
        "temporal_r": ([0.46, 0.04, -0.20], [0.24, 0.36, 0.26]),
        "occipital_l": ([-0.28, -0.46, 0.10], [0.32, 0.30, 0.42]),
        "occipital_r": ([0.28, -0.46, 0.10], [0.32, 0.30, 0.42]),
        "cerebellum": ([0.0, -0.60, -0.46], [0.42, 0.26, 0.26]),
        "brainstem": ([0.0, -0.18, -0.64], [0.17, 0.19, 0.28]),
    }
    return [
        {"name": name, "center": centers_radii[name][0], "radii": centers_radii[name][1]}
        for name in DEFAULT_REGION_NAMES
    ]


def default_projection_weights(num_regions: int) -> list[list[float]]:
    """Sparse-friendly default region-pair weights for long-range projections.

    Every entry is strictly positive by default so all regions stay reachable unless
    a user explicitly sets an entry to 0.0 (which forbids that projection).
    """
    return [[0.0 if i == j else 1.0 for j in range(num_regions)] for i in range(num_regions)]


@dataclass
class VolumeConfig:
    type: str = "ellipsoids"
    ellipsoids: list[dict[str, Any]] = field(default_factory=default_brain_ellipsoids)
    box_min: list[float] = field(default_factory=lambda: [-0.6, -0.6, -0.6])
    box_max: list[float] = field(default_factory=lambda: [0.6, 0.6, 0.6])


@dataclass
class GeometryConfig:
    volume: VolumeConfig = field(default_factory=VolumeConfig)
    region_names: list[str] = field(default_factory=lambda: list(DEFAULT_REGION_NAMES))
    region_prototypes: list[dict[str, Any]] = field(default_factory=default_region_prototypes)
    projection_weights: list[list[float]] | None = None
    num_cells: int = 1000
    sampling: str = "poisson"
    poisson_min_distance: float = 0.0
    geometric_radius: float = 0.16
    max_geometric_neighbors: int = 24
    initial_synapses_per_cell: int = 30
    initial_local_fraction: float = 0.75
    local_synaptic_radius: float = 0.26
    initial_projection_bias: str = "default"


@dataclass
class StateConfig:
    hidden_channels: int = 16
    development_channels: int = 4
    region_embedding_dim: int = 8
    sensory_channels: int = 8


@dataclass
class ActivityConfig:
    leak: float = 0.25
    hidden_leak: float = 0.20
    synaptic_gain: float = 1.2
    geom_hidden_gain: float = 0.5
    geom_act_gain: float = 0.05
    sensory_gain: float = 2.0
    input_bias_gain: float = 1.0
    hidden_drive_gain: float = 0.0
    noise_std: float = 0.015
    alpha_rate: float = 0.10
    in_degree_norm: bool = True
    geom_interval: int = 1
    max_delay: int = 0
    update_prob: float = 1.0


@dataclass
class PlasticityConfig:
    enabled: bool = True
    lr: float = 0.005
    eligibility_decay: float = 0.85
    trace_form: str = "pre"
    decay: float = 0.0001
    w_min: float = -4.0
    w_max: float = 4.0
    max_in_weight_sum: float = 0.0
    max_weight_delta: float = 0.5
    modulator: str = "local"
    global_reward_gain: float = 0.0
    large_weight_change_threshold: float = 0.15
    weight_init_std: float = 0.8
    weight_init_mean: float = 0.0
    readout_rls_enabled: bool = True
    rls_prior_p: float = 2.0
    rls_alpha: float = 0.999


@dataclass
class StructuralConfig:
    enabled: bool = True
    interval: int = 50
    max_created_per_step: int = 24
    max_pruned_per_step: int = 256
    local_fraction: float = 0.6
    candidate_pool_size: int = 512
    local_radius: float = 0.24
    init_weight_std: float = 0.30
    init_weight_mean: float = 0.0
    structural_strength_init: float = 0.5
    ss_max: float = 2.0
    ss_grow: float = 0.16
    ss_decay: float = 0.05
    prune_min_strength: float = 0.15
    prune_weight_threshold: float = 0.008
    prune_inactive_steps: int = 1500
    active_edge_threshold: float = 0.02
    maturity_grace_steps: int = 200
    wiring_length_penalty: float = 0.4
    selection_temperature: float = 0.1


@dataclass
class DevelopmentConfig:
    mode: str = "fixed"
    seed_cells: int = 24
    target_cells: int = 1500
    seed_spread: float = 0.15
    seed_mode: str = "center"
    interval: int = 4
    min_division_age_steps: int = 8
    daughter_distance: float = 0.08
    crowding_radius: float = 0.10
    max_local_density: int = 20
    max_divisions_per_tick: int = 48
    apoptosis_enabled: bool = True
    crowding_apoptosis_count: int = 45
    apoptosis_min_age_steps: int = 40
    min_development_steps: int = 100
    maturation_target_fraction: float = 0.97
    min_region_count: int = 4
    inherit_weight_noise: float = 0.05
    connect_parent_daughter: bool = True
    regeneration_enabled: bool = False
    structural_during_development: bool = True
    division_resource_cost: float = 0.35
    resource_replenish: float = 0.20
    max_apoptosis_per_tick: int = 32
    max_placement_tries: int = 8
    min_spacing_factor: float = 0.40
    synapses_per_daughter_local: int = 6
    migration_rate: float = 0.5
    max_migration_step: float = 0.06


@dataclass
class BudgetConfig:
    max_cells: int = 0
    max_synapses: int = 0
    max_in_degree: int = 64
    max_out_degree: int = 64
    max_candidates_per_update: int = 1024
    max_active_cell_updates: int = 0
    max_total_wiring_length: float = 0.0
    max_activity_steps_per_response: int = 0


@dataclass
class TaskConfig:
    name: str = "none"
    input_regions: list[str] = field(default_factory=lambda: ["frontal_l", "frontal_r", "parietal_l", "parietal_r"])
    output_regions: list[str] = field(default_factory=lambda: ["occipital_l", "occipital_r", "frontal_l", "frontal_r"])
    num_input_channels: int = 0
    num_output_channels: int = 0
    ports_per_channel: int = 8
    period: int = 8
    delay: int = 1
    feedback_gain: float = 1.0
    feedback_alignment_scale: float = 0.0
    sensory_amplitude: float = 1.0
    readout_mode: str = "synaptic_potential"
    warmup_steps: int = 100
    episodic_reset_control: bool = False
    evaluation_episodes: int = 6
    evaluation_steps: int = 600
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class LearnerConfig:
    enabled: bool = False
    lr: float = 1e-3
    tbptt_steps: int = 16
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    retention_lambda: float = 0.01
    anchor_decay: float = 0.99


@dataclass
class CheckpointConfig:
    auto_interval: int = 0
    dir: str = "checkpoints"
    keep_last: int = 3


@dataclass
class BrainConfig:
    seed: int = 42
    device: str = "cpu"
    dtype: str = "float32"
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    state: StateConfig = field(default_factory=StateConfig)
    activity: ActivityConfig = field(default_factory=ActivityConfig)
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)
    structural: StructuralConfig = field(default_factory=StructuralConfig)
    development: DevelopmentConfig = field(default_factory=DevelopmentConfig)
    budgets: BudgetConfig = field(default_factory=BudgetConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    learner: LearnerConfig = field(default_factory=LearnerConfig)
    checkpoints: CheckpointConfig = field(default_factory=CheckpointConfig)
    plasticity_interval: int = 2
    metrics_interval: int = 10
    structure_metrics_interval: int = 50
    trace_length: int = 128
    trace_interval: int = 2
    delta_interval: int = 2
    default_speed_steps_per_sec: float = 200.0
    nonfinite_check_interval: int = 1
    halt_on_nonfinite: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "BrainConfig":
        merged = _deep_merge(_defaults_dict(cls), data or {}, path="")
        cfg = _build_dataclass(cls, merged, path="")
        cfg.resolve_defaults()
        cfg.validate()
        return cfg

    def resolve_defaults(self) -> None:
        if self.geometry.projection_weights is None:
            self.geometry.projection_weights = default_projection_weights(
                len(self.geometry.region_names)
            )
        if self.budgets.max_cells <= 0:
            if self.development.mode == "grown":
                self.budgets.max_cells = max(
                    self.development.target_cells,
                    self.geometry.num_cells if self.geometry.num_cells > 0 else 0,
                    self.development.seed_cells,
                )
            else:
                self.budgets.max_cells = self.geometry.num_cells
        if self.budgets.max_synapses <= 0:
            ref_cells = (
                max(self.geometry.num_cells, self.development.target_cells)
                if self.development.mode == "grown"
                else self.geometry.num_cells
            )
            self.budgets.max_synapses = max(
                ref_cells * self.geometry.initial_synapses_per_cell * 2,
                self.budgets.max_in_degree * max(ref_cells // 4, 1),
            )

    def validate(self) -> None:
        def check(cond: bool, msg: str) -> None:
            if not cond:
                raise ValueError(f"Invalid config: {msg}")

        check(self.device in ("cpu", "cuda", "mps", "auto"), f"unknown device {self.device}")
        check(self.dtype in ("float32", "float64"), f"unknown dtype {self.dtype}")
        g = self.geometry
        check(g.num_cells >= 1, "geometry.num_cells must be >= 1")
        check(g.sampling in ("poisson", "uniform"), f"unknown sampling {g.sampling}")
        check(g.volume.type in ("ellipsoids", "box"), f"unknown volume type {g.volume.type}")
        if g.volume.type == "ellipsoids":
            check(len(g.volume.ellipsoids) >= 1, "volume needs at least one ellipsoid")
            for e in g.volume.ellipsoids:
                check(len(e["center"]) == 3 and len(e["radii"]) == 3, "ellipsoid shape")
                check(all(r > 0 for r in e["radii"]), "ellipsoid radii must be > 0")
        check(len(g.region_names) >= 1, "need at least one region")
        check(len(set(g.region_names)) == len(g.region_names), "region_names must be unique")
        check(
            len(g.region_prototypes) == len(g.region_names),
            "region_prototypes must align with region_names",
        )
        for name, proto in zip(g.region_names, g.region_prototypes):
            check(proto.get("name", name) == name, f"prototype name mismatch for {name}")
            check(all(r > 0 for r in proto["radii"]), f"bad prototype radii for {name}")
        r_count = len(g.region_names)
        check(
            g.projection_weights is not None
            and len(g.projection_weights) == r_count
            and all(len(row) == r_count for row in g.projection_weights),
            "projection_weights must be square [num_regions, num_regions]",
        )
        check(
            all(w >= 0 for row in g.projection_weights for w in row),
            "projection_weights must be non-negative",
        )
        check(g.geometric_radius > 0, "geometric_radius must be > 0")
        check(g.max_geometric_neighbors >= 1, "max_geometric_neighbors >= 1")
        check(g.initial_synapses_per_cell >= 0, "initial_synapses_per_cell >= 0")
        check(0.0 <= g.initial_local_fraction <= 1.0, "initial_local_fraction in [0, 1]")

        s = self.state
        check(s.hidden_channels >= 1, "hidden_channels >= 1")
        check(s.development_channels >= 1, "development_channels >= 1")
        check(s.region_embedding_dim >= 1, "region_embedding_dim >= 1")
        check(s.sensory_channels >= 1, "sensory_channels >= 1")

        a = self.activity
        check(0.0 < a.leak <= 1.0, "activity.leak in (0, 1]")
        check(0.0 < a.hidden_leak <= 1.0, "activity.hidden_leak in (0, 1]")
        check(0.0 < a.alpha_rate <= 1.0, "activity.alpha_rate in (0, 1]")
        check(a.geom_interval >= 1, "activity.geom_interval >= 1")
        check(a.max_delay >= 0, "activity.max_delay >= 0")
        check(0.0 < a.update_prob <= 1.0, "activity.update_prob in (0, 1]")

        p = self.plasticity
        check(p.trace_form in ("pre", "pre_post"), "plasticity.trace_form must be pre or pre_post")
        check(p.modulator in ("local", "global"), "plasticity.modulator must be local or global")
        check(p.w_min < p.w_max, "plasticity.w_min must be < w_max")
        check(p.max_weight_delta > 0, "plasticity.max_weight_delta > 0")
        check(0.0 <= p.eligibility_decay < 1.0, "plasticity.eligibility_decay in [0, 1)")

        st = self.structural
        check(st.interval >= 1, "structural.interval >= 1")
        check(0.0 <= st.local_fraction <= 1.0, "structural.local_fraction in [0, 1]")
        check(st.candidate_pool_size >= 1, "structural.candidate_pool_size >= 1")
        check(
            st.candidate_pool_size <= self.budgets.max_candidates_per_update,
            "candidate_pool_size must not exceed budgets.max_candidates_per_update",
        )
        check(st.local_radius > 0, "structural.local_radius > 0")
        check(st.max_created_per_step >= 0, "structural.max_created_per_step >= 0")
        check(st.max_pruned_per_step >= 0, "structural.max_pruned_per_step >= 0")

        d = self.development
        check(d.mode in ("fixed", "grown"), "development.mode must be fixed or grown")
        check(d.interval >= 1, "development.interval >= 1")
        if d.mode == "grown":
            check(d.seed_cells >= 1, "development.seed_cells >= 1")
            check(d.target_cells >= d.seed_cells, "target_cells must be >= seed_cells")
            check(self.budgets.max_cells >= d.target_cells, "max_cells must be >= target_cells")
        check(d.maturation_target_fraction > 0.5 and d.maturation_target_fraction <= 1.0,
              "maturation_target_fraction in (0.5, 1]")
        check(0.0 < d.division_resource_cost <= 1.0, "division_resource_cost in (0, 1]")
        check(d.max_placement_tries >= 1 and d.min_spacing_factor >= 0.0, "invalid placement settings")
        if d.mode == "grown":
            check(self.state.development_channels >= 3, "grown mode needs development_channels >= 3 for target positions")
            check(d.migration_rate > 0 and d.max_migration_step > 0, "migration rates must be > 0")

        b = self.budgets
        check(b.max_in_degree >= 1 and b.max_out_degree >= 1, "degree caps must be >= 1")
        check(b.max_synapses >= 1, "max_synapses must be >= 1")
        check(b.max_cells >= 1, "max_cells must be >= 1")
        if d.mode == "fixed":
            check(g.num_cells <= b.max_cells, "geometry.num_cells exceeds budgets.max_cells")

        check(self.plasticity_interval >= 1, "plasticity_interval >= 1")
        check(self.metrics_interval >= 1, "metrics_interval >= 1")
        check(self.structure_metrics_interval >= 1, "structure_metrics_interval >= 1")
        check(self.trace_length >= 2 and self.trace_interval >= 1, "invalid trace settings")
        check(self.delta_interval >= 1 and self.nonfinite_check_interval >= 1, "delta/nonfinite intervals must be >= 1")
        check(self.default_speed_steps_per_sec >= 0.0, "default_speed_steps_per_sec >= 0")
        check(self.checkpoints.auto_interval >= 0, "checkpoints.auto_interval >= 0")
        _validate_task(self.task, r_count)


def _validate_task(t: TaskConfig, num_regions: int) -> None:
    known = ("none", "delayed_xor", "cue_response", "source_localization", "sequence_recall")
    if t.name not in known:
        raise ValueError(f"Invalid config: unknown task name {t.name!r}; expected one of {known}")
    if t.period < 1 or t.delay < 0:
        raise ValueError("Invalid config: task.period must be >= 1 and task.delay >= 0")
    if t.ports_per_channel < 1:
        raise ValueError("Invalid config: task.ports_per_channel must be >= 1")
    if t.num_input_channels < 0 or t.num_output_channels < 0:
        raise ValueError("Invalid config: task channel counts must be >= 0")
    if t.readout_mode not in ("synaptic_potential", "activation"):
        raise ValueError("Invalid config: task.readout_mode must be synaptic_potential or activation")


def _defaults_dict(cls: type) -> dict[str, Any]:
    return asdict(cls())


OPEN_DICT_FIELDS = frozenset({"params"})


def _deep_merge(
    base: dict[str, Any], override: dict[str, Any], path: str, check_unknown: bool = True
) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, val in override.items():
        cur_path = f"{path}.{key}" if path else str(key)
        if check_unknown and key not in out:
            raise ValueError(f"Unknown config key: {cur_path}")
        child_open = check_unknown and key not in OPEN_DICT_FIELDS
        if isinstance(out.get(key), dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val, cur_path, check_unknown=child_open)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _build_dataclass(cls: type, data: dict[str, Any], path: str) -> Any:
    from typing import get_type_hints

    kwargs: dict[str, Any] = {}
    field_types = get_type_hints(cls)
    for f in fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        cur_path = f"{path}.{f.name}" if path else f.name
        sub_type = field_types.get(f.name, f.type)
        if isinstance(sub_type, type) and is_dataclass(sub_type):
            if not isinstance(val, dict):
                raise ValueError(f"Expected mapping for {cur_path}")
            kwargs[f.name] = _build_dataclass(sub_type, val, cur_path)
        else:
            kwargs[f.name] = copy.deepcopy(val)
    return cls(**kwargs)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> BrainConfig:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if overrides:
        raw = _deep_merge(raw, overrides, "")
    return BrainConfig.from_dict(raw)


def save_config(cfg: BrainConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)


def apply_overrides(cfg: BrainConfig, overrides: dict[str, Any]) -> BrainConfig:
    merged = _deep_merge(cfg.to_dict(), overrides, "")
    b_over = overrides.get("budgets") or {}
    g_over = overrides.get("geometry") or {}
    d_over = overrides.get("development") or {}
    if "max_cells" not in b_over and ("num_cells" in g_over or "mode" in d_over or "target_cells" in d_over):
        merged["budgets"]["max_cells"] = 0
    if "max_synapses" not in b_over and (
        "num_cells" in g_over or "initial_synapses_per_cell" in g_over or "target_cells" in d_over
    ):
        merged["budgets"]["max_synapses"] = 0
    return BrainConfig.from_dict(merged)


def parse_override_pairs(pairs: list[str]) -> dict[str, Any]:
    """Parse CLI 'a.b=value' pairs into a nested dict using YAML scalar parsing."""
    out: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Override must be key=value, got {pair!r}")
        key, raw_val = pair.split("=", 1)
        keys = [k.strip() for k in key.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"Empty override key in {pair!r}")
        val = yaml.safe_load(raw_val)
        node = out
        for k in keys[:-1]:
            node = node.setdefault(k, {})
            if not isinstance(node, dict):
                raise ValueError(f"Conflicting override prefix {k!r} in {pair!r}")
        node[keys[-1]] = val
    return out
