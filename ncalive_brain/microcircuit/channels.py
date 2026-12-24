"""Channel registries and initial latent time-constant priors."""

from __future__ import annotations

import numpy as np
import torch

from ncalive_brain.microcircuit.config import ALL_EDGE_INPUT_GROUPS, MicrocircuitConfig

BASE_CELL_CHANNELS = (
    "v",
    "g_ampa",
    "g_nmda",
    "g_gaba",
    "refrac",
    "is_exc",
    "is_gaba",
    "c_PV",
    "c_SST",
    "c_5HT3aR",
    "vip_expr",
    "m_local",
    "ca",
    "rate_fast",
)


def initial_latent_taus_ms(cfg: MicrocircuitConfig) -> np.ndarray:
    d = cfg.input_diet
    k = int(d.K_latent)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    if d.latent_tau_prior == "log_spaced":
        if k == 1:
            return np.array([np.sqrt(d.tau_min_ms * d.tau_max_ms)], dtype=np.float64)
        return np.geomspace(d.tau_min_ms, d.tau_max_ms, k).astype(np.float64)
    if d.latent_tau_prior == "uniform_tau":
        return np.full(k, d.uniform_tau_ms, dtype=np.float64)
    if d.latent_tau_prior == "random_loguniform":
        ss = np.random.SeedSequence([int(cfg.seed), 99173])
        rng = np.random.default_rng(ss)
        return np.exp(rng.uniform(np.log(d.tau_min_ms), np.log(d.tau_max_ms), size=k)).astype(np.float64)
    raise ValueError(f"unknown latent_tau_prior {d.latent_tau_prior!r}")


class ChannelRegistry:
    def __init__(self, cfg: MicrocircuitConfig):
        self.cfg = cfg
        cell_names = list(BASE_CELL_CHANNELS) + [
            f"cell_h_{k}" for k in range(int(cfg.channels.cell_hidden))
        ]
        # Optional channels appended after all base channels so base indices never shift
        if cfg.graph.substrate == "v1_laminar":
            cell_names += ["c_L23", "c_L4", "c_L5", "c_L6"]
        if cfg.mechanisms.adaptation:
            cell_names.append("g_adapt")
        if cfg.mechanisms.gabab:
            cell_names.append("g_gabab")
        if cfg.mechanisms.neuromod_fields:
            cell_names += ["DA", "ACh", "NE"]
        if cfg.mechanisms.extracellular_k:
            cell_names.append("K_ext")
        self.cell_names: list[str] = cell_names
        self.cell_index = {name: i for i, name in enumerate(self.cell_names)}
        self.n_cell = len(self.cell_names)

        edge_names = ["s_ampa", "s_nmda", "s_gaba"]
        edge_names += [f"e_lat_{k}" for k in range(int(cfg.input_diet.K_latent))]
        if cfg.channels.mech_edge_traces:
            edge_names += ["pre_trace", "post_trace", "elig"]
        if cfg.mechanisms.gabab:
            edge_names.append("s_gabab")
        if cfg.mechanisms.stp:
            edge_names += ["stp_u", "stp_x"]
        if cfg.mechanisms.synaptic_tag:
            edge_names.append("tag")
        if cfg.mechanisms.spine_turnover:
            edge_names.append("spine")
        self.edge_names: list[str] = edge_names
        self.edge_index = {name: i for i, name in enumerate(self.edge_names)}
        self.n_edge = len(self.edge_names)

        self.strength_indices = [self.edge_index["s_ampa"], self.edge_index["s_nmda"], self.edge_index["s_gaba"]]
        self.latent_indices = [self.edge_index[f"e_lat_{k}"] for k in range(int(cfg.input_diet.K_latent))]
        self.mech_trace_indices = {
            name: self.edge_index[name]
            for name in ("pre_trace", "post_trace", "elig")
            if name in self.edge_index
        }
        self.nonlatent_indices = [
            i for i in range(self.n_edge) if i not in set(self.latent_indices)
        ]

        taus = initial_latent_taus_ms(cfg)
        self.tau_base_ms = np.full(self.n_edge, np.inf, dtype=np.float64)
        base_rate = np.zeros(self.n_edge, dtype=np.float64)
        for j, t in enumerate(taus):
            self.tau_base_ms[self.latent_indices[j]] = t
            base_rate[self.latent_indices[j]] = 1.0 / float(t)
        pl = cfg.plasticity
        if "pre_trace" in self.mech_trace_indices:
            base_rate[self.edge_index["pre_trace"]] = 1.0 / pl.mech_tau_pre_ms
        if "post_trace" in self.mech_trace_indices:
            base_rate[self.edge_index["post_trace"]] = 1.0 / pl.mech_tau_post_ms
        if "elig" in self.mech_trace_indices:
            base_rate[self.edge_index["elig"]] = 1.0 / pl.mech_tau_elig_ms
        if cfg.mechanisms.stp:
            base_rate[self.edge_index["stp_u"]] = 1.0 / cfg.mech.stp_tau_facil_ms
            base_rate[self.edge_index["stp_x"]] = 1.0 / cfg.mech.stp_tau_rec_ms
        if cfg.mechanisms.synaptic_tag:
            base_rate[self.edge_index["tag"]] = 1.0 / cfg.mech.tau_tag_ms
        if cfg.mechanisms.spine_turnover:
            base_rate[self.edge_index["spine"]] = 1.0 / cfg.mech.tau_spine_relax_ms
        self.base_tau_rate_np = base_rate

        self.mutable_strength_indices = [0, 1, 2]
        self.allowed_groups = cfg.canonical_allowed_groups()
        self.edge_input_features: list[str] = []
        self.edge_input_group_slices: dict[str, tuple[int, int]] = {}
        pos = 0
        for grp in self.allowed_groups:
            if grp not in ALL_EDGE_INPUT_GROUPS:
                raise ValueError(f"unknown input group {grp!r}")
            cols = self._group_feature_names(grp)
            self.edge_input_group_slices[grp] = (pos, pos + len(cols))
            self.edge_input_features.extend(cols)
            pos += len(cols)
        self.n_edge_in = pos

    def _group_feature_names(self, grp: str) -> list[str]:
        if grp == "edge_strength":
            return ["s_ampa", "s_nmda", "s_gaba"]
        if grp == "pre_event":
            return ["pre_event"]
        if grp == "post_event":
            return ["post_event"]
        if grp == "pre_rate":
            return ["pre_rate"]
        if grp == "post_rate":
            return ["post_rate"]
        if grp == "post_v":
            return ["post_v"]
        if grp == "edge_latent":
            return [f"e_lat_{k}" for k in range(int(self.cfg.input_diet.K_latent))]
        if grp == "mod_env":
            return ["m_env"]
        if grp in ("pre_trace", "post_trace", "elig"):
            if grp not in self.mech_trace_indices:
                raise ValueError(f"input group {grp} requested but edge channel not allocated")
            return [grp]
        raise ValueError(f"unknown input group {grp!r}")

    def c_idx(self, name: str) -> int:
        return self.cell_index[name]

    def e_idx(self, name: str) -> int:
        return self.edge_index[name]

    def base_tau_rate_tensor(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor(self.base_tau_rate_np, device=device, dtype=dtype)
