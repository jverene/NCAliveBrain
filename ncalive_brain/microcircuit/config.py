"""Strict configuration schema for the microcircuit engine track."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ncalive_brain.config import _build_dataclass, _deep_merge

STRICT_E_GROUPS = ("edge_strength", "pre_event", "post_event", "edge_latent", "mod_env")
ASSISTED_EXTRA_GROUPS = ("pre_rate", "post_rate", "post_v")
MECH_TRACE_GROUPS = ("pre_trace", "post_trace", "elig")
ALL_EDGE_INPUT_GROUPS = (
    "edge_strength",
    "pre_event",
    "post_event",
    "pre_rate",
    "post_rate",
    "post_v",
    "edge_latent",
    "mod_env",
    "pre_trace",
    "post_trace",
    "elig",
)

RULE_ORIGINS = ("A", "B", "C", "E")
DIET_MODES = ("E-strict", "E-assisted", "E-noLatent", "mechanistic")
TAU_PRIORS = ("log_spaced", "uniform_tau", "random_loguniform")


@dataclass
class PlantConfig:
    dt_ms: float = 1.0
    v_reset: float = -65.0
    v_theta: float = -50.0
    v_leak: float = -65.0
    tau_m_ms: float = 10.0
    tau_ref_ms: float = 2.0
    e_ampa: float = 0.0
    e_nmda: float = 0.0
    e_gaba: float = -70.0
    mg_mM: float = 1.0
    tau_ampa_ms: float = 2.0
    tau_nmda_ms: float = 100.0
    tau_gaba_ms: float = 5.0
    q_ampa: float = 0.012
    q_nmda: float = 0.004
    q_gaba: float = 0.025
    nmda_ratio_init: float = 0.33
    tau_ca_ms: float = 50.0
    ca_jump: float = 1.0
    tau_rate_fast_ms: float = 20.0
    tau_m_local_ms: float = 20.0
    v_init_spread_mv: float = 2.0
    integrate_during_refractory: bool = False
    leak_conductance: float = 1.0
    hidden_cell_tau_ms: list[float] = field(default_factory=lambda: [20.0, 50.0, 120.0, 300.0])
    hidden_cell_drive_gain: float = 0.05


@dataclass
class GraphConfig:
    num_cells: int = 1200
    extent_um: list[float] = field(default_factory=lambda: [500.0, 500.0, 350.0])
    e_fraction: float = 0.8
    mean_in_degree: float = 40.0
    sigma_um: float = 150.0
    r_max_um: float = 0.0
    allow_autapses: bool = False
    substrate: str = "generic"
    thalamic_input_hz: float = 0.0
    thalamic_input_q: float = 0.0
    cv_um_per_ms: float = 300.0
    synaptic_delay_e_ms: float = 0.8
    synaptic_delay_i_ms: float = 0.5
    delay_jitter_ms: float = 0.4
    min_delay_ticks: int = 1
    max_delay_ticks: int = 64
    init_s_ampa_mean: float = 1.0
    init_s_ampa_std: float = 0.2
    init_s_gaba_mean: float = 1.0
    init_s_gaba_std: float = 0.2
    s_init_min: float = 0.05
    vip_fraction_of_5ht3ar: float = 0.4
    pv_fraction_of_in: float = 0.4
    sst_fraction_of_in: float = 0.3


@dataclass
class BackgroundConfig:
    enabled: bool = True
    ext_e_hz: float = 6200.0
    ext_i_hz: float = 3600.0
    q_bg_e: float = 0.028
    q_bg_i: float = 0.018


@dataclass
class PlasticityConfig:
    rule_origin: str = "E"
    plasticity_enabled: bool = True
    plasticity_interval_ticks: int = 5
    modulator_touch_eps: float = 1e-4
    s_min: float = 0.0
    s_max_ampa: float = 4.0
    s_max_nmda: float = 4.0
    s_max_gaba: float = 4.0
    mech_a_plus: float = 1.0
    mech_a_minus: float = 0.5
    mech_tau_pre_ms: float = 20.0
    mech_tau_post_ms: float = 20.0
    mech_tau_elig_ms: float = 200.0
    mech_lr: float = 0.01
    mech_mult_soft: bool = True
    mech_mod_source: str = "m_env"
    learn_ds_gain: float = 0.05
    learn_lat_gain: float = 0.2
    release_prob: float = 1.0


@dataclass
class InputDietConfig:
    mode: str = "E-strict"
    K_latent: int = 8
    allowed_groups: list[str] = field(default_factory=list)
    latent_tau_prior: str = "log_spaced"
    tau_min_ms: float = 5.0
    tau_max_ms: float = 2000.0
    uniform_tau_ms: float = 50.0
    learn_log_tau: bool = True
    latent_init_std: float = 0.0
    mod_env_scale: float = 1.0
    rate_scale_ms: float = 20.0
    post_v_scale: float = 15.0
    strength_scale: float = 1.0
    edge_hidden: int = 32
    edge_layers: int = 2
    edge_activation: str = "tanh"


@dataclass
class ChannelsConfig:
    cell_hidden: int = 4
    mech_edge_traces: bool = False

    def validate(self, parent: "MicrocircuitConfig") -> None:
        if self.cell_hidden < 0:
            raise ValueError("channels.cell_hidden must be >= 0")


@dataclass
class MechanismParams:
    # Short-term plasticity (Tsodyks-Markram): u utilization relaxes to 0 with tau_facil; x resources relax to 1 with tau_rec
    stp_U0: float = 0.3
    stp_tau_rec_ms: float = 300.0
    stp_tau_facil_ms: float = 100.0
    # GABA_B slow inhibitory conductance (effective 1-state tail tau from gabab.mod ODE fit; Erev literature -95 mV)
    tau_gabab_ms: float = 192.6
    e_gabab_mv: float = -95.0
    q_gabab: float = 0.004
    gabab_ratio_init: float = 0.3
    s_max_gabab: float = 4.0
    # Spike-frequency adaptation conductance g_adapt
    tau_adapt_ms: float = 100.0
    delta_g_adapt_exc: float = 0.006
    delta_g_adapt_pv: float = 0.0005
    delta_g_adapt_sst: float = 0.003
    e_adapt_mv: float = -75.0
    # Neuromodulator fields (cell-level concentrations with decay, local diffusion, and depolarizing excitability coupling)
    tau_DA_ms: float = 200.0
    tau_ACh_ms: float = 100.0
    tau_NE_ms: float = 300.0
    neuro_diffusion_radius_um: float = 120.0
    neuro_diffusion_alpha: float = 0.02
    neuro_DA_dep_gain: float = 0.002
    neuro_ACh_dep_gain: float = 0.006
    neuro_NE_dep_gain: float = 0.004
    neuro_dep_e_rev_mv: float = -30.0
    # Extracellular potassium excess field (mM above baseline) with release, clearance, diffusion, and Nernst shift on E_GABA
    k_ext_base_mM: float = 3.0
    k_ext_tau_clear_ms: float = 80.0
    k_ext_release_per_spike: float = 0.003
    k_ext_diffusion_radius_um: float = 100.0
    k_ext_diffusion_alpha: float = 0.03
    k_ext_gaba_shift_fraction: float = 0.5
    nernst_rt_over_f_mv: float = 26.73
    # Synaptic tagging & capture (Reference arm A only; never in E diets)
    tau_tag_ms: float = 3000.0
    tag_capture_gain: float = 1.0
    # Spine stability, turnover pruning, and structural birth (fixed soma positions, radius Gaussian P(d) births)
    spine_init: float = 0.8
    spine_rest: float = 0.1
    tau_spine_relax_ms: float = 5000.0
    spine_activity_gain: float = 0.05
    spine_prune_threshold: float = 0.25
    structural_interval_ticks: int = 5000
    structural_max_prune_per_event: int = 100
    structural_max_birth_per_event: int = 100
    structural_birth_radius_um: float = 150.0
    structural_birth_sigma_um: float = 80.0

    def validate(self, parent: "MicrocircuitConfig") -> None:
        pos_fields = (
            "stp_tau_rec_ms", "stp_tau_facil_ms", "tau_gabab_ms", "tau_adapt_ms",
            "tau_DA_ms", "tau_ACh_ms", "tau_NE_ms", "tau_tag_ms", "tau_spine_relax_ms",
            "k_ext_tau_clear_ms", "k_ext_base_mM", "nernst_rt_over_f_mv", "structural_interval_ticks",
        )
        for f in pos_fields:
            if float(getattr(self, f)) <= 0:
                raise ValueError(f"mech.{f} must be > 0")
        if not (0.0 < self.stp_U0 < 1.0):
            raise ValueError("mech.stp_U0 must be in (0, 1)")
        if self.q_gabab < 0 or self.gabab_ratio_init < 0 or self.s_max_gabab < 0:
            raise ValueError("mech GABA_B conductance parameters must be >= 0")
        for f in (
            "neuro_diffusion_radius_um", "structural_birth_radius_um", "k_ext_diffusion_radius_um",
            "structural_birth_sigma_um", "neuro_diffusion_alpha", "k_ext_diffusion_alpha",
        ):
            if float(getattr(self, f)) <= 0:
                raise ValueError(f"mech.{f} must be > 0")
        for f in (
            "delta_g_adapt_exc", "delta_g_adapt_pv", "delta_g_adapt_sst", "neuro_DA_dep_gain",
            "neuro_ACh_dep_gain", "neuro_NE_dep_gain", "k_ext_release_per_spike", "tag_capture_gain",
            "spine_activity_gain",
        ):
            if float(getattr(self, f)) < 0:
                raise ValueError(f"mech.{f} must be >= 0")
        if not (0.0 <= self.k_ext_gaba_shift_fraction <= 1.0):
            raise ValueError("mech.k_ext_gaba_shift_fraction must be in [0, 1]")
        if not (0.0 <= self.spine_rest < 1.0 and 0.0 <= self.spine_init <= 1.0 and 0.0 <= self.spine_prune_threshold <= 1.0):
            raise ValueError("spine parameters must be in [0, 1] with spine_rest < 1")
        if self.structural_max_prune_per_event < 0 or self.structural_max_birth_per_event < 0:
            raise ValueError("structural max prune/birth per event must be >= 0")


@dataclass
class MechanismsConfig:
    stp: bool = False
    gabab: bool = False
    neuromod_fields: bool = False
    extracellular_k: bool = False
    synaptic_tag: bool = False
    spine_turnover: bool = False
    structural_birth: bool = False
    adaptation: bool = False

    def validate(self, parent: "MicrocircuitConfig") -> None:
        if self.synaptic_tag and parent.plasticity.rule_origin != "A":
            raise ValueError("mechanisms.synaptic_tag is Reference-only and allowed only with rule_origin 'A'")
        if self.synaptic_tag and parent.plasticity.mech_mod_source != "m_env":
            raise ValueError("mechanisms.synaptic_tag capture requires plasticity.mech_mod_source='m_env'")
        if parent.plasticity.mech_mod_source == "DA" and not self.neuromod_fields:
            raise ValueError("plasticity.mech_mod_source='DA' requires mechanisms.neuromod_fields=True")


@dataclass
class TaskConfig:
    name: str = "none"
    period_ms: float = 1000.0
    cue_duration_ms: float = 50.0
    reward_delay_ms: float = 200.0
    reward_duration_ms: float = 20.0
    reward_amplitude: float = 1.0
    m_env_unrewarded_amplitude: float = 0.0
    cue_amplitude: float = 3.0
    sensory_cells_per_cue: int = 30
    readout_cells_per_group: int = 30
    sensory_delay_ms: float = 10.0
    reversible: bool = True
    shuffled_reward: bool = False
    base_reward_prob: float = 0.5
    block_trials: int = 20
    readout_tonic_conductance: float = 0.03
    target_high_rate_hz: float = 8.0
    min_patch_sep_um: float = 150.0
    extra_reward_delay_ms: float = 0.0
    contingency_seed: int = -1
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class MicrocircuitConfig:
    seed: int = 0
    device: str = "cpu"
    dtype: str = "float32"
    plant: PlantConfig = field(default_factory=PlantConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)
    input_diet: InputDietConfig = field(default_factory=InputDietConfig)
    channels: ChannelsConfig = field(default_factory=ChannelsConfig)
    mechanisms: MechanismsConfig = field(default_factory=MechanismsConfig)
    mech: MechanismParams = field(default_factory=MechanismParams)
    task: TaskConfig = field(default_factory=TaskConfig)
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MicrocircuitConfig":
        if not isinstance(data, dict):
            raise ValueError("microcircuit config must be a mapping")
        defaults = cls().to_dict()
        merged = _deep_merge(defaults, data, "")
        cfg = _build_dataclass(cls, merged, "microcircuit")
        cfg.validate()
        return cfg

    @classmethod
    def for_arm(cls, arm: str, seed: int = 0, overrides: dict[str, Any] | None = None) -> "MicrocircuitConfig":
        cfg = cls(seed=int(seed))
        if arm == "A":
            cfg.plasticity.rule_origin = "A"
            cfg.input_diet.mode = "mechanistic"
            cfg.channels.mech_edge_traces = True
            if cfg.input_diet.allowed_groups == []:
                cfg.input_diet.allowed_groups = list(
                    STRICT_E_GROUPS + ASSISTED_EXTRA_GROUPS + MECH_TRACE_GROUPS
                )
        elif arm == "E-strict":
            cfg.plasticity.rule_origin = "E"
            cfg.input_diet.mode = "E-strict"
            cfg.channels.mech_edge_traces = False
            cfg.input_diet.allowed_groups = list(STRICT_E_GROUPS)
        elif arm == "E-assisted":
            cfg.plasticity.rule_origin = "E"
            cfg.input_diet.mode = "E-assisted"
            cfg.channels.mech_edge_traces = False
            cfg.input_diet.allowed_groups = list(STRICT_E_GROUPS) + ["pre_rate", "post_rate"]
        elif arm == "E-noLatent":
            cfg.plasticity.rule_origin = "E"
            cfg.input_diet.mode = "E-noLatent"
            cfg.input_diet.K_latent = 0
            cfg.channels.mech_edge_traces = False
            cfg.input_diet.allowed_groups = [
                "edge_strength", "pre_event", "post_event", "mod_env"
            ]
        elif arm in ("B", "C"):
            cfg.plasticity.rule_origin = arm
            cfg.input_diet.mode = "mechanistic"
            cfg.channels.mech_edge_traces = True
            cfg.input_diet.allowed_groups = list(
                STRICT_E_GROUPS + ASSISTED_EXTRA_GROUPS + MECH_TRACE_GROUPS
            )
        else:
            raise ValueError(f"Unknown arm {arm!r}")
        cfg.validate()
        if overrides:
            return apply_mc_overrides(cfg, overrides)
        return cfg

    @classmethod
    def reference_profile(
        cls,
        seed: int = 0,
        ledger_path: str | Path | None = None,
        rule_origin: str = "A",
        overrides: dict[str, Any] | None = None,
    ) -> "MicrocircuitConfig":
        """Reference lane profile enabling ONLY mechanisms admitted in the admission ledger.

        Mechanism flags are set strictly from `MechanismAdmissionLedger.is_admitted` (default-deny
        for unregistered or rejected mechanisms) after applying non-mechanism overrides, then validated.
        """
        from ncalive_brain.microcircuit.provenance import MechanismAdmissionLedger

        cfg = cls.for_arm(rule_origin, seed=int(seed), overrides=overrides)
        lp = Path(ledger_path) if ledger_path is not None else (Path(__file__).resolve().parents[2] / "docs" / "data" / "mechanism_admissions.json")
        ledger = MechanismAdmissionLedger.load(lp)
        for name in asdict(cfg.mechanisms).keys():
            setattr(cfg.mechanisms, name, ledger.is_admitted(name))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        p = self.plant
        if p.dt_ms <= 0:
            raise ValueError("plant.dt_ms must be > 0")
        if p.tau_m_ms <= 0 or p.tau_ampa_ms <= 0 or p.tau_nmda_ms <= 0 or p.tau_gaba_ms <= 0:
            raise ValueError("all membrane/receptor time constants must be > 0 ms")
        if p.tau_ref_ms < 0 or p.mg_mM <= 0 or p.leak_conductance <= 0:
            raise ValueError("invalid refractory, Mg2+, or leak conductance value")
        if not (p.v_reset <= p.v_theta and p.v_reset < p.e_ampa and p.e_gaba <= p.v_reset):
            raise ValueError("require v_reset <= v_theta, e_gaba <= v_reset < e_ampa")
        for tau in (p.tau_ca_ms, p.tau_rate_fast_ms, p.tau_m_local_ms):
            if tau <= 0:
                raise ValueError("cell trace time constants must be > 0")
        if len(p.hidden_cell_tau_ms) < self.channels.cell_hidden or any(
            t <= 0 for t in p.hidden_cell_tau_ms[: self.channels.cell_hidden]
        ):
            raise ValueError("hidden_cell_tau_ms must provide positive taus for all cell_hidden channels")

        g = self.graph
        if g.num_cells < 2:
            raise ValueError("graph.num_cells must be >= 2")
        if len(g.extent_um) != 3 or any(x <= 0 for x in g.extent_um):
            raise ValueError("graph.extent_um must be 3 positive lengths in um")
        if not (0.0 < g.e_fraction < 1.0):
            raise ValueError("graph.e_fraction must be in (0, 1)")
        if g.mean_in_degree < 0 or g.sigma_um <= 0:
            raise ValueError("graph.mean_in_degree must be >= 0 and sigma_um > 0")
        if g.cv_um_per_ms <= 0 or g.min_delay_ticks < 1 or g.max_delay_ticks < g.min_delay_ticks:
            raise ValueError("require cv_um_per_ms > 0 and 1 <= min_delay_ticks <= max_delay_ticks")
        if g.substrate not in ("generic", "v1_laminar"):
            raise ValueError("graph.substrate must be 'generic' or 'v1_laminar'")
        if g.thalamic_input_hz < 0 or g.thalamic_input_q < 0:
            raise ValueError("graph.thalamic_input_hz and thalamic_input_q must be >= 0")
        if self.plasticity.release_prob <= 0 or self.plasticity.release_prob > 1.0:
            raise ValueError("plasticity.release_prob must be in (0, 1]")
        if not (0.0 <= g.pv_fraction_of_in <= 1.0 and 0.0 <= g.sst_fraction_of_in <= 1.0):
            raise ValueError("PV/SST fractions must be in [0, 1]")
        if g.pv_fraction_of_in + g.sst_fraction_of_in > 1.0 + 1e-9:
            raise ValueError("pv_fraction_of_in + sst_fraction_of_in must be <= 1")
        if not (0.0 <= g.vip_fraction_of_5ht3ar <= 1.0):
            raise ValueError("vip_fraction_of_5ht3ar must be in [0, 1]")

        bg = self.background
        if bg.ext_e_hz < 0 or bg.ext_i_hz < 0 or bg.q_bg_e < 0 or bg.q_bg_i < 0:
            raise ValueError("background rates and quanta must be non-negative")

        pl = self.plasticity
        if pl.rule_origin not in RULE_ORIGINS:
            raise ValueError(f"plasticity.rule_origin must be one of {RULE_ORIGINS}")
        if pl.plasticity_interval_ticks < 1:
            raise ValueError("plasticity.plasticity_interval_ticks must be >= 1")
        if pl.mech_tau_pre_ms <= 0 or pl.mech_tau_post_ms <= 0 or pl.mech_tau_elig_ms <= 0:
            raise ValueError("mechanistic trace time constants must be > 0")
        if pl.mech_mod_source not in ("m_env", "m_local", "DA"):
            raise ValueError("plasticity.mech_mod_source must be 'm_env', 'm_local', or 'DA'")
        if pl.s_min < 0 or pl.s_max_ampa < pl.s_min or pl.s_max_nmda < pl.s_min or pl.s_max_gaba < pl.s_min:
            raise ValueError("invalid synaptic strength bounds")
        if pl.modulator_touch_eps < 0:
            raise ValueError("modulator_touch_eps must be >= 0")

        d = self.input_diet
        if d.mode not in DIET_MODES:
            raise ValueError(f"input_diet.mode must be one of {DIET_MODES}")
        if d.latent_tau_prior not in TAU_PRIORS:
            raise ValueError(f"input_diet.latent_tau_prior must be one of {TAU_PRIORS}")
        if d.K_latent < 0 or d.tau_min_ms <= 0 or d.tau_max_ms < d.tau_min_ms or d.uniform_tau_ms <= 0:
            raise ValueError("invalid latent channel count or tau prior bounds")
        if d.edge_layers not in (1, 2) or d.edge_hidden < 1:
            raise ValueError("input_diet.edge_layers must be 1 or 2 and edge_hidden >= 1")
        if d.edge_activation not in ("tanh", "silu", "relu"):
            raise ValueError("input_diet.edge_activation must be tanh, silu, or relu")

        unknown = [grp for grp in d.allowed_groups if grp not in ALL_EDGE_INPUT_GROUPS]
        if unknown:
            raise ValueError(f"unknown edge input groups: {unknown}")
        if not d.allowed_groups:
            if d.mode == "E-strict":
                d.allowed_groups = list(STRICT_E_GROUPS)
            elif d.mode == "E-noLatent":
                d.allowed_groups = ["edge_strength", "pre_event", "post_event", "mod_env"]
            elif d.mode == "E-assisted":
                d.allowed_groups = list(STRICT_E_GROUPS) + ["pre_rate", "post_rate"]
            else:
                d.allowed_groups = list(
                    STRICT_E_GROUPS + ASSISTED_EXTRA_GROUPS + MECH_TRACE_GROUPS
                )
        if len(set(d.allowed_groups)) != len(d.allowed_groups):
            raise ValueError("input_diet.allowed_groups contains duplicate groups")

        if pl.rule_origin == "A" and d.mode != "mechanistic":
            raise ValueError("rule_origin 'A' requires input_diet.mode='mechanistic'")
        if pl.rule_origin == "E" and d.mode == "mechanistic":
            raise ValueError("rule_origin 'E' requires an E diet mode, not 'mechanistic'")

        if d.mode == "E-strict":
            if pl.rule_origin != "E":
                raise ValueError("E-strict diet is only valid with rule_origin 'E'")
            if self.channels.mech_edge_traces:
                raise ValueError("E-strict forbids mechanistic edge trace channels (pre_trace/post_trace/elig)")
            if d.K_latent < 1:
                raise ValueError("E-strict requires K_latent >= 1 (use E-noLatent for K_latent=0)")
            if set(d.allowed_groups) != set(STRICT_E_GROUPS):
                raise ValueError(
                    f"E-strict allowed_groups must be exactly {set(STRICT_E_GROUPS)}, got {set(d.allowed_groups)}"
                )
        elif d.mode == "E-noLatent":
            if d.K_latent != 0 or self.channels.mech_edge_traces:
                raise ValueError("E-noLatent requires K_latent=0 and mech_edge_traces=False")
            expected = {"edge_strength", "pre_event", "post_event", "mod_env"}
            if set(d.allowed_groups) != expected:
                raise ValueError(f"E-noLatent allowed_groups must be {expected}")
        elif d.mode == "E-assisted":
            if self.channels.mech_edge_traces:
                raise ValueError("E-assisted uses cell rate/v observations; mech_edge_traces must be False")
            if d.K_latent < 1 or not set(STRICT_E_GROUPS).issubset(set(d.allowed_groups)):
                raise ValueError("E-assisted requires strict groups and K_latent >= 1")
            extras = set(d.allowed_groups) - set(STRICT_E_GROUPS)
            if not extras or not extras.issubset(set(ASSISTED_EXTRA_GROUPS)):
                raise ValueError(
                    f"E-assisted extras must be a non-empty subset of {ASSISTED_EXTRA_GROUPS}, got {extras}"
                )
        elif d.mode == "mechanistic":
            if set(MECH_TRACE_GROUPS).intersection(d.allowed_groups) and not self.channels.mech_edge_traces:
                raise ValueError("mechanistic trace input groups require channels.mech_edge_traces=True")
            if "edge_latent" in d.allowed_groups and d.K_latent == 0:
                raise ValueError("edge_latent group requested with K_latent=0")

        self.channels.validate(self)
        self.mech.validate(self)
        self.mechanisms.validate(self)
        t = self.task
        known_tasks = ("none", "delayed_reward_cue", "delayed_xor")
        if t.name not in known_tasks:
            raise ValueError(f"task.name must be one of {known_tasks}")
        if t.period_ms <= 0 or t.cue_duration_ms <= 0 or t.reward_delay_ms < 0 or t.reward_duration_ms <= 0:
            raise ValueError("invalid task timing parameters (ms)")
        if t.sensory_cells_per_cue < 1 or t.readout_cells_per_group < 1 or t.sensory_delay_ms < 0:
            raise ValueError("invalid task cell counts or sensory delay")
        if t.block_trials < 1 or not (0.0 <= t.base_reward_prob <= 1.0):
            raise ValueError("task.block_trials must be >= 1 and base_reward_prob in [0, 1]")
        if t.readout_tonic_conductance < 0 or t.target_high_rate_hz < 0 or t.min_patch_sep_um < 0:
            raise ValueError("task conductance, target rate, and min_patch_sep_um must be >= 0")
        if t.name == "delayed_reward_cue":
            dt = float(p.dt_ms)
            cue_start = int(round(t.sensory_delay_ms / dt))
            cue_end = cue_start + max(1, int(round(t.cue_duration_ms / dt)))
            out_start = int(round((t.sensory_delay_ms + t.cue_duration_ms + t.reward_delay_ms) / dt)) + int(
                round(t.extra_reward_delay_ms / dt)
            )
            out_end = out_start + max(1, int(round(t.reward_duration_ms / dt)))
            period_ticks = max(1, int(round(t.period_ms / dt)))
            if out_start < cue_end or out_end > period_ticks:
                raise ValueError(
                    f"delayed_reward_cue phases must satisfy cue_end ({cue_end}) <= out_start ({out_start}) "
                    f"and out_end ({out_end}) <= period_ticks ({period_ticks})"
                )
        if t.name == "delayed_xor":
            dt = float(p.dt_ms)
            cue1_start = int(round(t.sensory_delay_ms / dt))
            cue1_end = cue1_start + max(1, int(round(t.cue_duration_ms / dt)))
            cue_gap_ms = float(t.params.get("cue_gap_ms", 30.0))
            if cue_gap_ms <= 0:
                raise ValueError("task.params.cue_gap_ms must be > 0 for delayed_xor")
            cue2_start = cue1_start + max(1, int(round(cue_gap_ms / dt)))
            cue2_end = cue2_start + max(1, int(round(t.cue_duration_ms / dt)))
            out_start = int(round((t.sensory_delay_ms + cue_gap_ms + t.cue_duration_ms + t.reward_delay_ms) / dt)) + int(
                round(t.extra_reward_delay_ms / dt)
            )
            out_end = out_start + max(1, int(round(t.reward_duration_ms / dt)))
            period_ticks = max(1, int(round(t.period_ms / dt)))
            if cue1_end > cue2_start or out_start < cue2_end or out_end > period_ticks:
                raise ValueError(
                    f"delayed_xor phases must satisfy cue1_end ({cue1_end}) <= cue2_start ({cue2_start}), "
                    f"cue2_end ({cue2_end}) <= out_start ({out_start}) and out_end ({out_end}) <= period_ticks ({period_ticks})"
                )

    def canonical_allowed_groups(self) -> list[str]:
        aset = set(self.input_diet.allowed_groups)
        return [g for g in ALL_EDGE_INPUT_GROUPS if g in aset]


def load_mc_config(path: str | Path, overrides: dict[str, Any] | None = None) -> MicrocircuitConfig:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if overrides:
        raw = _deep_merge(raw, overrides, "")
    return MicrocircuitConfig.from_dict(raw)


def save_mc_config(cfg: MicrocircuitConfig, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False)


def apply_mc_overrides(cfg: MicrocircuitConfig, overrides: dict[str, Any]) -> MicrocircuitConfig:
    merged = _deep_merge(cfg.to_dict(), overrides, "")
    return MicrocircuitConfig.from_dict(merged)
