"""Strict A3D configuration dataclasses, canonical SHA-256, and A-only MicrocircuitConfig builder.

Pure config module: imports no E training/meta modules and no FastAPI/server modules.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ncalive_brain.config import _deep_merge
from ncalive_brain.microcircuit.a3d_common import (
    A3D_MECHANISM_FLAGS_ALL_FALSE,
    A3D_REGION_NAMES,
    A_MECHANISTIC_GROUPS,
    default_projection_weights_6x6,
)
from ncalive_brain.microcircuit.a3d_hashes import canonical_json_sha256
from ncalive_brain.microcircuit.a3d_seeds import (
    A3D_DEFAULT_SCAFFOLD_SEED,
    COMMON_RIDGE_FIT_STREAM_SEED,
    COMMON_PROBE_STREAM_SEED,
    FIXED_SUBSET_SEED,
)
from ncalive_brain.microcircuit.config import MicrocircuitConfig


def _strict_dataclass_from_dict(cls, data: dict[str, Any], nested: dict[str, Any] | None = None, path: str = "a3d"):
    if not isinstance(data, dict):
        raise ValueError(f"{path} must be a mapping, got {type(data).__name__}")
    fmap = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data.keys()) - set(fmap.keys()))
    if unknown:
        raise ValueError(f"{path} unknown field(s): {unknown}")
    nested = nested or {}
    kwargs: dict[str, Any] = {}
    for name, f in fmap.items():
        if name not in data:
            continue
        val = data[name]
        if name in nested:
            if isinstance(val, dict):
                sub_cls, sub_nested = nested[name]
                kwargs[name] = _strict_dataclass_from_dict(sub_cls, val, sub_nested, f"{path}.{name}")
            else:
                raise ValueError(f"{path}.{name} must be mapping")
        elif isinstance(val, list) and name in ("ellipsoids", "region_prototypes", "projection_weights"):
            kwargs[name] = [dict(x) if isinstance(x, dict) else (list(x) if isinstance(x, list) else x) for x in val]
        else:
            kwargs[name] = val
    return cls(**kwargs)


DEFAULT_ELLIPSOIDS_UM = [
    {"center": [-260.0, 30.0, 40.0], "radii": [380.0, 520.0, 400.0]},
    {"center": [260.0, 30.0, 40.0], "radii": [380.0, 520.0, 400.0]},
    {"center": [0.0, -420.0, -300.0], "radii": [300.0, 260.0, 220.0]},
    {"center": [0.0, -250.0, -560.0], "radii": [150.0, 180.0, 220.0]},
]

DEFAULT_REGION_PROTOTYPES_UM = [
    {"name": "sens", "center": [-180.0, 50.0, 60.0], "radii": [260.0, 260.0, 260.0]},
    {"name": "assc", "center": [0.0, 100.0, 70.0], "radii": [320.0, 320.0, 320.0]},
    {"name": "outp", "center": [170.0, 165.0, 80.0], "radii": [260.0, 260.0, 260.0]},
    {"name": "vis2", "center": [-80.0, -170.0, 100.0], "radii": [250.0, 250.0, 250.0]},
    {"name": "subc", "center": [40.0, -50.0, -150.0], "radii": [250.0, 250.0, 250.0]},
    {"name": "cerb", "center": [0.0, -420.0, -330.0], "radii": [250.0, 250.0, 250.0]},
]


@dataclass
class Scaffold3DConfig:
    num_cells: int = 4000
    scaffold_seed: int = A3D_DEFAULT_SCAFFOLD_SEED
    e_fraction: float = 0.8
    sampling: str = "poisson"
    poisson_min_distance_um: float = 0.0  # 0 -> auto 0.72 * (V_est / N)^(1/3)
    ellipsoids: list[dict[str, Any]] = field(default_factory=lambda: [dict(x) for x in DEFAULT_ELLIPSOIDS_UM])
    region_names: list[str] = field(default_factory=lambda: list(A3D_REGION_NAMES))
    region_prototypes: list[dict[str, Any]] = field(
        default_factory=lambda: [dict(x) for x in DEFAULT_REGION_PROTOTYPES_UM]
    )
    projection_weights: list[list[float]] = field(default_factory=default_projection_weights_6x6)
    mean_in_degree: float = 32.0
    sigma_um: float = 150.0
    r_max_um: float = 450.0
    local_init_fraction: float = 0.8
    sensory_readout_direct_per_o: int = 12
    long_range_cand_cap: int = 64
    allow_autapses: bool = False
    max_in_degree: int = 72
    max_out_degree: int = 72
    max_synapses: int = 240000
    max_total_wiring_length_um: float = 45000000.0
    cv_um_per_ms: float = 100.0
    synaptic_delay_e_ms: float = 1.2
    synaptic_delay_i_ms: float = 0.8
    delay_jitter_ms: float = 0.0
    min_delay_ticks: int = 1
    max_delay_ticks: int = 23
    ring_L: int = 24
    init_s_ampa_mean: float = 0.8
    init_s_ampa_std: float = 0.2
    init_s_gaba_mean: float = 1.0
    init_s_gaba_std: float = 0.1
    s_init_min: float = 0.05
    geometric_sensing_radius_um: float = 120.0
    max_geometric_neighbors: int = 24
    min_patch_sep_um: float = 130.0
    min_region_cells: int = 300


@dataclass
class Task3DConfig:
    period_ms: float = 120.0
    sensory_delay_ms: float = 5.0
    cue_duration_ms: float = 20.0
    reward_delay_ms: float = 65.0
    reward_duration_ms: float = 15.0
    ro_start_ms: float = 40.0
    anticip_start_fraction: float = 0.5
    reward_amplitude: float = 1.0
    m_env_unrewarded_amplitude: float = -1.0
    cue_amplitude: float = 3.0
    readout_tonic_conductance: float = 0.005
    mech_lr: float = 0.03
    sensory_cells_per_cue: int = 80
    readout_cells_per_group: int = 120
    base_reward_prob: float = 0.5
    block_trials: int = 20
    reversible: bool = False
    shuffled_reward: bool = False
    fixed_plus_cue: int = 0  # base c_plus for stage 0 (0 or 1)
    subset_seed: int = FIXED_SUBSET_SEED
    min_patch_sep_um: float = 120.0
    seq_gap_ms: float = 30.0
    seq_sub_cue_ms: float = 15.0
    mech_tau_elig_ms: float = 200.0
    mech_tau_pre_ms: float = 20.0
    mech_tau_post_ms: float = 20.0


@dataclass
class Structural3DConfig:
    condition_default: str = "weight_only"  # no_learning | weight_only | weight_plus_structure
    interval_ticks: int = 1000
    start_tick: int = 2000
    max_birth_per_event: int = 500
    max_prune_natural_per_event: int = 500
    max_candidates_per_update: int = 20000
    candidate_pool_size: int = 64
    local_birth_radius_um: float = 240.0
    sigma_birth_um: float = 80.0
    weak_init_s_ampa: float = 0.05
    weak_init_s_gaba: float = 0.05
    local_candidate_fraction: float = 0.8
    grace_ticks: int = 4000
    prune_min_strength: float = 0.15
    prune_negligible_weight: float = 0.02
    inactivity_source_silence_ticks: int = 20000
    major_weight_ds_threshold: float = 0.02
    wiring_length_penalty_weight: float = 1.0
    activity_score_weight: float = 0.5
    survival_recency_weight: float = 0.2


@dataclass
class Runtime3DConfig:
    device: str = "cpu"
    dtype: str = "float32"
    checkpoints_dir: str = "checkpoints/mc_a3d"
    auto_checkpoint_interval_ticks: int = 0
    auto_checkpoint_keep_last: int = 5
    event_log_dir: str = "results/mc_a3d/logs"
    event_log_enabled: bool = True
    event_log_max_bytes_per_file: int = 16777216
    event_log_max_files: int = 8
    nonfinite_check_interval_ticks: int = 10
    major_weight_summary_interval_ticks: int = 100
    metrics_refresh_min_wall_sec: float = 0.1
    viewer_geom_display_radius: float = 0.35


@dataclass
class A3DConfig:
    scaffold: Scaffold3DConfig = field(default_factory=Scaffold3DConfig)
    task: Task3DConfig = field(default_factory=Task3DConfig)
    structural: Structural3DConfig = field(default_factory=Structural3DConfig)
    runtime: Runtime3DConfig = field(default_factory=Runtime3DConfig)
    mc_overrides: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "A3DConfig":
        nested = {
            "scaffold": (Scaffold3DConfig, {}),
            "task": (Task3DConfig, {}),
            "structural": (Structural3DConfig, {}),
            "runtime": (Runtime3DConfig, {}),
        }
        cfg = _strict_dataclass_from_dict(cls, data, nested, "a3d")
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> "A3DConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and isinstance(raw.get("a3d"), dict) and len(raw) == 1:
            raw = raw["a3d"]
        cfg = cls.from_dict(raw)
        cfg.validate()
        return cfg

    def save_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    def config_sha256(self) -> str:
        return canonical_json_sha256(self.to_dict())

    def with_task_updates(self, updates: dict[str, Any]) -> "A3DConfig":
        d = self.to_dict()
        unknown = set(updates.keys()) - {f.name for f in fields(Task3DConfig)}
        if unknown:
            raise ValueError(f"with_task_updates unknown task field(s): {sorted(unknown)}")
        d["task"].update(updates)
        return A3DConfig.from_dict(d)

    def with_structural_updates(self, updates: dict[str, Any]) -> "A3DConfig":
        d = self.to_dict()
        unknown = set(updates.keys()) - {f.name for f in fields(Structural3DConfig)}
        if unknown:
            raise ValueError(f"with_structural_updates unknown structural field(s): {sorted(unknown)}")
        d["structural"].update(updates)
        return A3DConfig.from_dict(d)

    def validate(self) -> None:
        s = self.scaffold
        t = self.task
        st = self.structural
        rt = self.runtime
        if s.num_cells < 64:
            raise ValueError("scaffold.num_cells must be >= 64")
        if list(s.region_names) != list(A3D_REGION_NAMES) or len(s.region_prototypes) != 6:
            raise ValueError("scaffold region_names/prototypes must be the 6 canonical A3D regions")
        if s.ellipsoids is None or len(s.ellipsoids) < 1:
            raise ValueError("scaffold.ellipsoids must be non-empty")
        for e in s.ellipsoids:
            if len(e.get("center", [])) != 3 or len(e.get("radii", [])) != 3 or any(float(x) <= 0 for x in e["radii"]):
                raise ValueError("each ellipsoid needs center[3] and positive radii[3]")
        for p in s.region_prototypes:
            if len(p.get("center", [])) != 3 or len(p.get("radii", [])) != 3 or any(float(x) <= 0 for x in p["radii"]):
                raise ValueError("each region prototype needs center[3] and positive radii[3]")
        pw = np.asarray(s.projection_weights, dtype=np.float64)
        if pw.shape != (6, 6) or not np.all(np.isfinite(pw)) or np.any(pw < 0):
            raise ValueError("projection_weights must be finite non-negative 6x6 matrix")
        if s.sampling not in ("poisson", "uniform"):
            raise ValueError("scaffold.sampling must be 'poisson' or 'uniform'")
        if s.mean_in_degree <= 0 or s.sigma_um <= 0 or s.r_max_um <= 0:
            raise ValueError("scaffold mean_in_degree, sigma_um, r_max_um must be > 0")
        if not (0.0 <= s.local_init_fraction <= 1.0):
            raise ValueError("local_init_fraction must be in [0, 1]")
        if s.long_range_cand_cap < 1 or s.max_in_degree < 1 or s.max_out_degree < 1 or s.max_synapses < 1:
            raise ValueError("degree and synapse caps must be positive integers")
        if int(s.sensory_readout_direct_per_o) < 0 or int(s.sensory_readout_direct_per_o) >= int(s.max_in_degree):
            raise ValueError("sensory_readout_direct_per_o must be >= 0 and < max_in_degree")
        if s.max_total_wiring_length_um <= 0 or s.geometric_sensing_radius_um <= 0 or s.max_geometric_neighbors < 1:
            raise ValueError("wiring length cap, geometric radius and max geometric neighbors must be > 0")
        if s.min_delay_ticks < 1 or s.max_delay_ticks < s.min_delay_ticks:
            raise ValueError("invalid delay bounds")
        if s.ring_L < s.max_delay_ticks + 1 or s.ring_L < 2 or s.ring_L > 4096:
            raise ValueError("ring_L must exceed max_delay_ticks and be in [2, 4096]")
        if s.cv_um_per_ms <= 0 or s.delay_jitter_ms < 0 or s.min_patch_sep_um < 0 or s.min_region_cells < 1:
            raise ValueError("invalid cv, jitter, patch sep, or min_region_cells")

        # Validate task timing via MicrocircuitConfig's task phase validator below too.
        dt = 1.0
        cue_s = t.sensory_delay_ms
        cue_e = cue_s + t.cue_duration_ms
        out_s = cue_e + t.reward_delay_ms
        out_e = out_s + t.reward_duration_ms
        ro_e = out_s
        if not (0 <= cue_s < cue_e <= out_s < out_e <= t.period_ms):
            raise ValueError("task phases must satisfy 0 <= cue_start < cue_end <= out_start < out_end <= period")
        if not (0.0 <= t.ro_start_ms < ro_e):
            raise ValueError("require 0 <= ro_start_ms < out_start (ro_end = out_start)")
        if not (0.0 < t.anticip_start_fraction < 1.0):
            raise ValueError("task.anticip_start_fraction must be in (0, 1) so anticip window lies inside [cue_end, out_start)")
        if t.fixed_plus_cue not in (0, 1) or t.sensory_cells_per_cue < 1 or t.readout_cells_per_group < 1:
            raise ValueError("fixed_plus_cue must be 0/1 and cell counts positive")
        if t.mech_lr < 0 or t.cue_amplitude < 0 or t.readout_tonic_conductance < 0:
            raise ValueError("mech_lr, cue_amplitude, readout_tonic_conductance must be >= 0")
        if not (0.0 < t.base_reward_prob <= 1.0) or t.block_trials < 1:
            raise ValueError("base_reward_prob in (0,1], block_trials >= 1")

        if st.condition_default not in ("no_learning", "weight_only", "weight_plus_structure"):
            raise ValueError("structural.condition_default invalid")
        for name in ("interval_ticks", "max_birth_per_event", "max_candidates_per_update", "candidate_pool_size"):
            if int(getattr(st, name)) < 1:
                raise ValueError(f"structural.{name} must be >= 1")
        for name in (
            "local_birth_radius_um", "sigma_birth_um", "weak_init_s_ampa", "weak_init_s_gaba",
            "grace_ticks", "prune_min_strength", "prune_negligible_weight",
            "inactivity_source_silence_ticks", "major_weight_ds_threshold",
        ):
            if float(getattr(st, name)) < 0:
                raise ValueError(f"structural.{name} must be >= 0")
        if not (0.0 <= st.local_candidate_fraction <= 1.0) or st.max_prune_natural_per_event < 0:
            raise ValueError("local_candidate_fraction in [0,1] and max_prune_natural_per_event >= 0")
        if st.prune_negligible_weight > st.prune_min_strength:
            raise ValueError("require prune_negligible_weight <= prune_min_strength so disjoint bins are ordered")

        if rt.nonfinite_check_interval_ticks < 1 or rt.major_weight_summary_interval_ticks < 1:
            raise ValueError("runtime check intervals must be >= 1")
        if rt.event_log_max_bytes_per_file < 1024 or rt.event_log_max_files < 1 or rt.auto_checkpoint_keep_last < 1:
            raise ValueError("runtime log/checkpoint caps invalid")

        mc_cfg = build_mc_config(self, organism_seed=int(s.scaffold_seed))
        _ = mc_cfg  # validates merged MicrocircuitConfig strictly


def scale_a3d_scaffold_size(a3d_cfg: A3DConfig, n_cells: int) -> A3DConfig:
    """Scale fixed-scaffold size for dev smoke / profiling size ladders (pure config transform)."""
    n_new = int(n_cells)
    base_n = int(a3d_cfg.scaffold.num_cells)
    scale = float(n_new) / float(max(1, base_n))
    d = a3d_cfg.to_dict()
    d["scaffold"]["num_cells"] = n_new
    d["scaffold"]["min_region_cells"] = max(5, int(round(float(a3d_cfg.scaffold.min_region_cells) * scale * 0.8)))
    d["task"]["sensory_cells_per_cue"] = max(4, int(round(float(a3d_cfg.task.sensory_cells_per_cue) * scale)))
    d["task"]["readout_cells_per_group"] = max(6, int(round(float(a3d_cfg.task.readout_cells_per_group) * scale)))
    d["task"]["min_patch_sep_um"] = max(25.0, float(a3d_cfg.task.min_patch_sep_um) * (max(scale, 1e-6) ** (1.0 / 3.0)))
    d["scaffold"]["min_patch_sep_um"] = float(d["task"]["min_patch_sep_um"])
    d["scaffold"]["sensory_readout_direct_per_o"] = max(
        1, min(int(a3d_cfg.scaffold.max_in_degree) - 1, int(round(float(a3d_cfg.scaffold.sensory_readout_direct_per_o) * scale)))
    )
    d["scaffold"]["mean_in_degree"] = max(6.0, min(float(a3d_cfg.scaffold.mean_in_degree), float(a3d_cfg.scaffold.mean_in_degree) * max(0.5, min(1.0, scale))))
    out = A3DConfig.from_dict(d)
    out.validate()
    return out


def build_mc_config(a3d_cfg: A3DConfig, organism_seed: int | None = None) -> MicrocircuitConfig:
    """Build validated arm-A MicrocircuitConfig with K_latent=0 and all mechanisms False."""
    s = a3d_cfg.scaffold
    t = a3d_cfg.task
    rt = a3d_cfg.runtime

    ov: dict[str, Any] = {
        "seed": int(s.scaffold_seed if organism_seed is None else int(organism_seed)),
        "device": str(rt.device),
        "dtype": str(rt.dtype),
        "graph": {
            "num_cells": int(s.num_cells),
            "e_fraction": float(s.e_fraction),
            "mean_in_degree": float(s.mean_in_degree),
            "sigma_um": float(s.sigma_um),
            "r_max_um": float(s.r_max_um),
            "allow_autapses": bool(s.allow_autapses),
            "substrate": "generic",
            "cv_um_per_ms": float(s.cv_um_per_ms),
            "synaptic_delay_e_ms": float(s.synaptic_delay_e_ms),
            "synaptic_delay_i_ms": float(s.synaptic_delay_i_ms),
            "delay_jitter_ms": float(s.delay_jitter_ms),
            "min_delay_ticks": int(s.min_delay_ticks),
            "max_delay_ticks": int(s.max_delay_ticks),
            "init_s_ampa_mean": float(s.init_s_ampa_mean),
            "init_s_ampa_std": float(s.init_s_ampa_std),
            "init_s_gaba_mean": float(s.init_s_gaba_mean),
            "init_s_gaba_std": float(s.init_s_gaba_std),
            "s_init_min": float(s.s_init_min),
            "thalamic_input_hz": 0.0,
            "thalamic_input_q": 0.0,
        },
        "plant": {
            "q_ampa": 0.012,
            "q_nmda": 0.004,
            "q_gaba": 0.025,
        },
        "background": {
            "enabled": True,
            "ext_e_hz": 6200.0,
            "ext_i_hz": 3600.0,
            "q_bg_e": 0.028,
            "q_bg_i": 0.018,
        },
        "plasticity": {
            "rule_origin": "A",
            "plasticity_enabled": True,
            "plasticity_interval_ticks": 5,
            "mech_lr": float(t.mech_lr),
            "mech_mult_soft": False,
            "mech_mod_source": "m_env",
            "mech_tau_elig_ms": float(t.mech_tau_elig_ms),
            "mech_tau_pre_ms": float(t.mech_tau_pre_ms),
            "mech_tau_post_ms": float(t.mech_tau_post_ms),
            "mech_a_plus": 1.0,
            "mech_a_minus": 0.5,
            "s_min": 0.0,
            "s_max_ampa": 4.0,
            "s_max_nmda": 4.0,
            "s_max_gaba": 4.0,
            "release_prob": 1.0,
        },
        "input_diet": {
            "mode": "mechanistic",
            "K_latent": 0,
            "allowed_groups": list(A_MECHANISTIC_GROUPS),
            "mod_env_scale": 1.0,
        },
        "channels": {"cell_hidden": 4, "mech_edge_traces": True},
        "mechanisms": dict(A3D_MECHANISM_FLAGS_ALL_FALSE),
        "task": {
            "name": "delayed_reward_cue",
            "period_ms": float(t.period_ms),
            "sensory_delay_ms": float(t.sensory_delay_ms),
            "cue_duration_ms": float(t.cue_duration_ms),
            "reward_delay_ms": float(t.reward_delay_ms),
            "reward_duration_ms": float(t.reward_duration_ms),
            "reward_amplitude": float(t.reward_amplitude),
            "m_env_unrewarded_amplitude": float(t.m_env_unrewarded_amplitude),
            "cue_amplitude": float(t.cue_amplitude),
            "sensory_cells_per_cue": int(t.sensory_cells_per_cue),
            "readout_cells_per_group": int(t.readout_cells_per_group),
            "readout_tonic_conductance": float(t.readout_tonic_conductance),
            "reversible": bool(t.reversible),
            "shuffled_reward": bool(t.shuffled_reward),
            "base_reward_prob": float(t.base_reward_prob),
            "block_trials": int(t.block_trials),
            "contingency_seed": -1,
            "params": {
                "a3d_regional_task": True,
                "ro_start_ms": float(t.ro_start_ms),
                "anticip_start_fraction": float(t.anticip_start_fraction),
            },
        },
    }
    if a3d_cfg.mc_overrides:
        # Reject attempts to enable mechanisms or switch away from pure A before merging.
        mo = a3d_cfg.mc_overrides
        if "mechanisms" in mo:
            for k, v in mo["mechanisms"].items():
                if v:
                    raise ValueError(f"A3D forbids enabling mechanism flag {k}")
        if "input_diet" in mo:
            if "K_latent" in mo["input_diet"] and int(mo["input_diet"]["K_latent"]) != 0:
                raise ValueError("A3D mainline arm A requires K_latent = 0")
            if "mode" in mo["input_diet"] and mo["input_diet"]["mode"] != "mechanistic":
                raise ValueError("A3D input_diet.mode must remain 'mechanistic'")
        if "plasticity" in mo:
            for pk, pv in mo["plasticity"].items():
                if pk == "rule_origin" and pv != "A":
                    raise ValueError("A3D rule_origin must remain 'A'")
                if pk in ("mech_mult_soft",) and pv is not False:
                    raise ValueError("A3D uses additive mech_mult_soft=False")
        ov = _deep_merge(ov, mo, "")
        ov["mechanisms"] = dict(A3D_MECHANISM_FLAGS_ALL_FALSE)
        ov["input_diet"]["K_latent"] = 0
        ov["input_diet"]["mode"] = "mechanistic"
        ov["input_diet"]["allowed_groups"] = list(A_MECHANISTIC_GROUPS)
        ov["plasticity"]["rule_origin"] = "A"
        ov["plasticity"]["mech_mod_source"] = "m_env"
        ov["plasticity"]["mech_mult_soft"] = False

    cfg = MicrocircuitConfig.for_arm("A", seed=int(ov["seed"]), overrides=ov)
    cfg.input_diet.K_latent = 0
    cfg.input_diet.allowed_groups = list(A_MECHANISTIC_GROUPS)
    cfg.mechanisms = MicrocircuitConfig().mechanisms.__class__(**A3D_MECHANISM_FLAGS_ALL_FALSE)
    cfg.validate()
    if cfg.input_diet.K_latent != 0 or cfg.channels.mech_edge_traces is not True:
        raise RuntimeError("internal A3D config assembly violated A-only edge layout")
    if any(v is not False for v in asdict(cfg.mechanisms).values()):
        raise RuntimeError("A3D mechanism flags must all be False")
    return cfg
