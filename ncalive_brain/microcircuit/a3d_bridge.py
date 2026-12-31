"""Step 1 bridge: invoke mechanistic A on an off-lattice 3D multi-region MicrocircuitEngine.

Pure engine/local-rule bridge: imports NO E training, meta, ladder, engineering, OF, FastAPI,
or server modules. Uses unchanged `MicrocircuitEngine`, `MechanisticRule` (via `LocalRuleInterface`
dispatch on `rule_origin="A"`), `Topology`, `compute_delay_ticks`, `DelayedRewardCueTask`, and
`set_modulator_gain`.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from ncalive_brain.checkpoint import load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.a3d_common import (
    A3D_REGION_NAMES,
    A_MECHANISTIC_GROUPS,
    build_phenotype_dict,
    default_projection_weights_6x6,
    forbidden_region_pairs,
)
from ncalive_brain.microcircuit.a3d_hashes import (
    canonical_json_sha256,
    engine_physics_sha256,
    engine_sd_physics_sha256,
    sha256_file,
    topology_arrays_sha256,
)
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import bitwise_state_equal
from ncalive_brain.microcircuit.interventions import set_modulator_gain
from ncalive_brain.microcircuit.plasticity import MechanisticRule
from ncalive_brain.microcircuit.state import Topology, compute_delay_ticks
from ncalive_brain.microcircuit.tasks import DelayedRewardCueTask


def build_bridge_mc_config(seed: int = 1_000_010, n_cells: int = 120, overrides: dict[str, Any] | None = None) -> MicrocircuitConfig:
    ov: dict[str, Any] = {
        "graph": {
            "num_cells": int(n_cells),
            "e_fraction": 0.8,
            "mean_in_degree": 16.0,
            "sigma_um": 100.0,
            "r_max_um": 360.0,
            "allow_autapses": False,
            "substrate": "generic",
            "init_s_ampa_mean": 0.8,
            "init_s_ampa_std": 0.05,
            "init_s_gaba_mean": 1.0,
            "init_s_gaba_std": 0.05,
            "cv_um_per_ms": 300.0,
            "synaptic_delay_e_ms": 0.8,
            "synaptic_delay_i_ms": 0.5,
            "delay_jitter_ms": 0.0,
            "min_delay_ticks": 1,
            "max_delay_ticks": 64,
        },
        "plasticity": {
            "mech_lr": 0.02,
            "mech_mult_soft": False,
            "mech_tau_elig_ms": 200.0,
            "mech_tau_pre_ms": 20.0,
            "mech_tau_post_ms": 20.0,
            "mech_mod_source": "m_env",
            "s_min": 0.0,
            "s_max_ampa": 4.0,
            "s_max_nmda": 4.0,
            "s_max_gaba": 4.0,
            "release_prob": 1.0,
        },
        "input_diet": {
            "K_latent": 0,
            "allowed_groups": list(A_MECHANISTIC_GROUPS),
        },
        "background": {
            "enabled": True,
            "ext_e_hz": 6200.0,
            "ext_i_hz": 3600.0,
            "q_bg_e": 0.028,
            "q_bg_i": 0.018,
        },
        "plant": {"v_init_spread_mv": 1.0},
        "task": {
            "name": "delayed_reward_cue",
            "period_ms": 200.0,
            "sensory_delay_ms": 5.0,
            "cue_duration_ms": 20.0,
            "reward_delay_ms": 65.0,
            "reward_duration_ms": 15.0,
            "reward_amplitude": 1.0,
            "m_env_unrewarded_amplitude": -1.0,
            "cue_amplitude": 3.0,
            "sensory_cells_per_cue": 10,
            "readout_cells_per_group": 16,
            "readout_tonic_conductance": 0.01,
            "min_patch_sep_um": 150.0,
            "reversible": False,
            "shuffled_reward": False,
        },
        "mechanisms": dict(asdict(MicrocircuitConfig().mechanisms)),
    }
    for k, v in asdict(MicrocircuitConfig().mechanisms).items():
        ov["mechanisms"][k] = False
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and isinstance(ov.get(k), dict):
                ov[k].update(v)
            else:
                ov[k] = v
    cfg = MicrocircuitConfig.for_arm("A", seed=int(seed), overrides=ov)
    cfg.validate()
    return cfg


BRIDGE_REGION_CENTERS_UM = np.array(
    [
        [-380.0, 220.0, 60.0],
        [-60.0, 260.0, 120.0],
        [360.0, 220.0, 60.0],
        [-340.0, -220.0, -40.0],
        [20.0, -180.0, -80.0],
        [360.0, -220.0, -180.0],
    ],
    dtype=np.float64,
)


def build_small_3d_bridge_topology(
    cfg: MicrocircuitConfig,
    scaffold_seed: int,
    budgets: dict[str, float] | None = None,
) -> tuple[Topology, list[str]]:
    n = int(cfg.graph.num_cells)
    b = {
        "max_synapses": int(4.0 * n * cfg.graph.mean_in_degree),
        "max_in_degree": 40,
        "max_out_degree": 40,
        "max_total_wiring_length_um": 1.0e9,
    }
    if budgets:
        b.update(budgets)

    rng = np.random.default_rng(int(scaffold_seed))
    r_idx_assign = np.arange(n, dtype=np.int64) % 6
    r_idx_assign = rng.permutation(r_idx_assign)
    pos = BRIDGE_REGION_CENTERS_UM[r_idx_assign] + rng.normal(0.0, 85.0, size=(n, 3))
    dmat = np.sum((pos[:, None, :] - BRIDGE_REGION_CENTERS_UM[None, :, :]) ** 2, axis=-1)
    region_idx = np.argmin(dmat, axis=1).astype(np.int64)
    if len(np.unique(region_idx)) != 6:
        raise RuntimeError("bridge scaffold did not populate all 6 regions")

    pheno = build_phenotype_dict(
        n,
        float(cfg.graph.e_fraction),
        rng,
        region_idx,
        pv_fraction_of_in=float(cfg.graph.pv_fraction_of_in),
        sst_fraction_of_in=float(cfg.graph.sst_fraction_of_in),
        vip_fraction_of_5ht3ar=float(cfg.graph.vip_fraction_of_5ht3ar),
    )
    is_exc = pheno["is_exc"]
    proj_w = np.asarray(default_projection_weights_6x6(), dtype=np.float64)

    tree = cKDTree(pos)
    sigma_um = float(cfg.graph.sigma_um)
    r_local = float(cfg.graph.r_max_um) if float(cfg.graph.r_max_um) > 0 else 3.0 * sigma_um
    max_in_deg = int(b["max_in_degree"])
    max_out_deg = int(b["max_out_degree"])
    max_syn = int(b["max_synapses"])
    max_wl = float(b["max_total_wiring_length_um"])

    in_deg = np.zeros(n, dtype=np.int64)
    out_deg = np.zeros(n, dtype=np.int64)
    total_wl = 0.0
    src_list: list[int] = []
    dst_list: list[int] = []
    existing: set[int] = set()
    region_members = [np.where(region_idx == r)[0].astype(np.int64) for r in range(6)]

    target_order = rng.permutation(n)
    for j_raw in target_order.tolist():
        j = int(j_raw)
        if int(in_deg[j]) >= max_in_deg or len(src_list) >= max_syn:
            continue
        k_want = int(rng.poisson(float(cfg.graph.mean_in_degree)))
        if k_want <= 0:
            continue
        rj = int(region_idx[j])

        local_c = np.asarray(tree.query_ball_point(pos[j], r_local), dtype=np.int64)
        local_c = local_c[(local_c != j) & (out_deg[local_c] < max_out_deg)]
        local_c = np.asarray(
            [s for s in local_c.tolist() if float(proj_w[int(region_idx[s])][rj]) > 0.0], dtype=np.int64
        )

        reg_pool = np.concatenate([region_members[r] for r in range(6) if float(proj_w[r][rj]) > 0.0]).astype(np.int64)
        reg_pool = reg_pool[(reg_pool != j) & (out_deg[reg_pool] < max_out_deg)]
        if reg_pool.size > 24:
            reg_c = rng.choice(reg_pool, size=24, replace=False).astype(np.int64)
        else:
            reg_c = reg_pool

        cand_all = np.concatenate([local_c, reg_c]) if local_c.size > 0 else reg_c
        if cand_all.size == 0:
            continue
        cand_u = np.unique(cand_all).astype(np.int64)
        cand_u = np.asarray(
            [s for s in cand_u.tolist() if (int(s) * n + j) not in existing], dtype=np.int64
        )
        if cand_u.size == 0:
            continue
        diffs = pos[cand_u] - pos[j][None, :]
        d_um = np.sqrt(np.sum(diffs * diffs, axis=1))
        is_local = d_um <= r_local
        prior_w = np.array([float(proj_w[int(region_idx[s])][rj]) for s in cand_u.tolist()], dtype=np.float64)
        w = prior_w * np.exp(-(d_um * d_um) / (2.0 * sigma_um * sigma_um)) * np.where(is_local, 1.0, 0.25)
        wsum = float(w.sum())
        if wsum <= 0.0:
            w = prior_w.copy()
            wsum = float(w.sum())
        if wsum <= 0.0:
            continue
        k_eff = min(k_want, int(cand_u.size), max_in_deg - int(in_deg[j]), max_syn - len(src_list))
        if k_eff <= 0:
            continue
        # Respect remaining total wiring-length budget among candidates.
        order_w = np.argsort(-w, kind="stable")
        chosen: list[int] = []
        for oi in order_w.tolist():
            if len(chosen) >= k_eff:
                break
            s_c = int(cand_u[oi])
            dl = float(d_um[oi])
            if total_wl + dl <= max_wl:
                chosen.append(s_c)
                total_wl += dl
        if not chosen:
            continue
        for s_c in chosen:
            key = s_c * n + j
            if key in existing or s_c == j:
                continue
            existing.add(key)
            src_list.append(s_c)
            dst_list.append(j)
            in_deg[j] += 1
            out_deg[s_c] += 1

    src_np = np.asarray(src_list, dtype=np.int64)
    dst_np = np.asarray(dst_list, dtype=np.int64)
    diffs = pos[src_np] - pos[dst_np]
    len_um = np.sqrt(np.sum(diffs * diffs, axis=1))
    delay_ticks = compute_delay_ticks(cfg, is_exc[src_np], len_um, rng)
    ring_l = 32
    if int(delay_ticks.max()) >= ring_l:
        raise RuntimeError(f"bridge delay {int(delay_ticks.max())} exceeds ring_l {ring_l}")

    topo = Topology.from_arrays(
        pos,
        src_np,
        dst_np,
        delay_ticks,
        len_um,
        is_exc[src_np],
        pheno,
        torch.device("cpu"),
        torch.float32,
        sort_canonically=True,
        ring_L=ring_l,
    )
    return topo, list(A3D_REGION_NAMES)


def _make_bridge_task(cfg: MicrocircuitConfig, eng: MicrocircuitEngine, life_init_sd: dict[str, Any] | None = None) -> DelayedRewardCueTask:
    pos = eng.topo.positions
    is_exc = torch.tensor(eng.topo.phenotype_cell["is_exc"], dtype=torch.float32)
    t = DelayedRewardCueTask(
        cfg.task,
        float(cfg.plant.dt_ms),
        pos,
        is_exc,
        stream_seed=int(cfg.seed) * 31 + 1000,
        subset_seed=int(cfg.seed) * 31 + 2000,
        contingency_seed=int(cfg.seed) * 31 + 3000,
        phase_origin_tick=0,
        reversible=False,
    )
    return t


def build_bridge_life_init(cfg: MicrocircuitConfig, topo: Topology, life_stream_seed: int, contingency_seed: int) -> dict[str, Any]:
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    eng.set_task(_make_bridge_task(cfg, eng))
    eng.task.stream_seed = int(life_stream_seed)
    eng.task.contingency_seed = int(contingency_seed)
    eng.task.reversible = False
    eng.task.shuffled_reward = False
    eng.task.phase_origin_tick = 0
    eng.task.stream_seeds = None
    eng.task.contingency_seeds = None
    eng.plasticity_enabled = True
    eng.modulator_gain = 1.0
    eng.rule.set_frozen(True)
    return eng.state_dict()


def _configure_bridge_arm_eng(eng: MicrocircuitEngine, life_init_sd: dict[str, Any], mode: str) -> None:
    eng.load_state_dict(life_init_sd)
    t = eng.task
    t.stream_seed = int(life_init_sd["task"]["stream_seed"])
    t.contingency_seed = int(life_init_sd["task"]["contingency_seed"])
    t.stream_seeds = None
    t.contingency_seeds = None
    t.reversible = False
    t.shuffled_reward = bool(mode == "shuffled_M_env")
    t.phase_origin_tick = 0
    t._compute_schedule()
    eng.plasticity_enabled = bool(mode != "no_learning")
    eng.modulator_gain = 1.0
    if mode == "zero_modulator":
        set_modulator_gain(eng, 0.0)
    eng.rule.set_frozen(True)
    eng.state.cfg = eng.cfg


def _run_plain_ticks(eng: MicrocircuitEngine, n_ticks: int) -> float:
    is_exc = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    e_spk = 0.0
    with torch.no_grad():
        for _ in range(int(n_ticks)):
            spk = eng.step_one()
            e_spk += float(spk[0].detach().numpy()[is_exc].sum())
    return e_spk


def run_a_bridge_life_arm(
    cfg: MicrocircuitConfig,
    topo: Topology,
    life_init_sd: dict[str, Any],
    mode: str,
    n_life_trials: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    eng.set_task(_make_bridge_task(cfg, eng))
    _configure_bridge_arm_eng(eng, life_init_sd, mode)
    s_idx = eng.reg.e_idx("s_ampa")
    sn_idx = eng.reg.e_idx("s_nmda")
    s0 = eng.state.edge_ch[0, :, s_idx].detach().clone()
    sn0 = eng.state.edge_ch[0, :, sn_idx].detach().clone()
    period = int(eng.task.period_ticks)
    total_ticks = int(n_life_trials) * period
    t0 = int(eng.tick)
    e_spk = _run_plain_ticks(eng, total_ticks)
    s1 = eng.state.edge_ch[0, :, s_idx].detach().clone()
    sn1 = eng.state.edge_ch[0, :, sn_idx].detach().clone()
    ds = (s1 - s0).cpu().numpy().astype(np.float64)
    is_exc_e = eng.topo.edge_src_is_exc > 0.5
    smin, smax = float(cfg.plasticity.s_min), float(cfg.plasticity.s_max_ampa)
    s0_np = s0.cpu().numpy().astype(np.float64)
    s1_np = s1.cpu().numpy().astype(np.float64)
    sn0_np = sn0.cpu().numpy().astype(np.float64)
    sn1_np = sn1.cpu().numpy().astype(np.float64)
    uncl = is_exc_e.cpu().numpy() & (s1_np > smin + 1e-5) & (s1_np < smax - 1e-5) & (s0_np > smin + 1e-5) & (s0_np < smax - 1e-5)
    nmda_r = float(cfg.plant.nmda_ratio_init)
    nmda_dev = float(np.max(np.abs((sn1_np - sn0_np)[uncl] - nmda_r * (s1_np - s0_np)[uncl]))) if np.any(uncl) else 0.0

    post_sd = eng.state_dict()
    end_sha = engine_physics_sha256(eng)
    n_exc_cells = int(np.sum(np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5))
    summary = {
        "mode": mode,
        "tick_start": t0,
        "tick_end": int(eng.tick),
        "lifetime_step_delta": int(eng.tick) - t0,
        "s_ampa_init_mean": float(s0_np.mean()),
        "s_ampa_end_mean": float(s1_np.mean()),
        "s_ampa_delta_mean": float(ds.mean()),
        "s_ampa_abs_delta_mean": float(np.abs(ds).mean()),
        "s_ampa_changed_bitwise": bool(not torch.equal(s0, s1)),
        "s_ampa_n_changed": int(np.count_nonzero(np.abs(ds) > 0.0)),
        "s_gaba_nonzero_on_exc_sources": int(torch.count_nonzero(eng.state.edge_ch[0, is_exc_e, eng.reg.e_idx("s_gaba")]).item()),
        "s_ampa_nonzero_on_inh_sources": int(torch.count_nonzero(eng.state.edge_ch[0, ~is_exc_e, s_idx]).item()),
        "max_abs_nmda_ratio_dev_unclamped": nmda_dev,
        "mean_e_rate_hz": float(e_spk / max(1, n_exc_cells) / max(1e-9, total_ticks * float(cfg.plant.dt_ms) / 1000.0)),
        "nonfinite_ok": bool(eng.check_nonfinite()),
        "rule_parameters_count": len(list(eng.rule.parameters())),
        "post_life_physics_sha256": end_sha,
    }
    return summary, post_sd


def run_a_bridge_experiment(seed: int = 1_000_010, n_life_trials: int = 40, ckpt_dir: str | None = None) -> dict[str, Any]:
    cfg = build_bridge_mc_config(seed=seed)
    topo, region_names = build_small_3d_bridge_topology(cfg, scaffold_seed=seed)
    life_stream = 1_006_000
    cont_seed = 1_006_002
    life_init_sd = build_bridge_life_init(cfg, topo, life_stream, cont_seed)
    life_init_physics_sha = engine_sd_physics_sha256(life_init_sd)

    # Pristine engines loaded from life_init_sd must be bitwise equal at start.
    start_engs = []
    for _ in range(4):
        e = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
        e.set_task(_make_bridge_task(cfg, e))
        e.load_state_dict(life_init_sd)
        start_engs.append(e)
    init_eq = all(all(bitwise_state_equal(start_engs[0], se).values()) for se in start_engs[1:])

    modes = ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")
    arm_summaries = {}
    arm_sds = {}
    for m in modes:
        s, sd = run_a_bridge_life_arm(cfg, topo, life_init_sd, m, n_life_trials)
        arm_summaries[m] = s
        arm_sds[m] = sd

    # Mid-life checkpoint/resume bitwise continuation on contingent arm (uninterrupted vs resumed at mid-trial tick).
    period = int(start_engs[0].task.period_ticks)
    total_ticks = int(n_life_trials) * period
    split_tick = int(total_ticks // 2 + 37)  # deliberately off trial boundary
    eng_u = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    eng_u.set_task(_make_bridge_task(cfg, eng_u))
    _configure_bridge_arm_eng(eng_u, life_init_sd, "contingent")
    _run_plain_ticks(eng_u, total_ticks)

    eng_a = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    eng_a.set_task(_make_bridge_task(cfg, eng_a))
    _configure_bridge_arm_eng(eng_a, life_init_sd, "contingent")
    _run_plain_ticks(eng_a, split_tick)
    mid_tick = int(eng_a.tick)
    mid_sd = eng_a.state_dict()

    tmp_ctx = tempfile.TemporaryDirectory() if ckpt_dir is None else None
    base_ck = Path(ckpt_dir) if ckpt_dir is not None else Path(tmp_ctx.name)
    base_ck.mkdir(parents=True, exist_ok=True)
    mid_path = base_ck / f"bridge_seed{seed}_mid_ckpt.pt"
    end_path = base_ck / f"bridge_seed{seed}_post_life_cont.pt"
    save_checkpoint_file(mid_sd, str(mid_path))
    save_checkpoint_file(arm_sds["contingent"], str(end_path))

    mid_file_sha = sha256_file(mid_path)
    end_file_sha = sha256_file(end_path)

    eng_b = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    eng_b.set_task(_make_bridge_task(cfg, eng_b))
    eng_b.load_checkpoint(str(mid_path))
    resumed_tick = int(eng_b.tick)
    _run_plain_ticks(eng_b, total_ticks - split_tick)
    resume_beq = bitwise_state_equal(eng_u, eng_b)
    resume_all = all(resume_beq.values())
    resume_physics_hash_equal = engine_physics_sha256(eng_u) == engine_physics_sha256(eng_b)
    s_ampa_u = eng_u.state.edge_ch[0, :, eng_u.reg.e_idx("s_ampa")]
    s_ampa_main = arm_sds["contingent"]["state"]["edge_ch"][0, :, eng_u.reg.e_idx("s_ampa")]
    resume_matches_main_s_ampa = bool(torch.equal(s_ampa_u, s_ampa_main))
    ckpt_files_persisted = ckpt_dir is not None
    if tmp_ctx is not None:
        tmp_ctx.cleanup()

    # M_env must not enter membrane physics when plasticity is OFF: shuffled vs clean M_env schedules
    # produce different M_env but bitwise identical sensory drive and cell state on non-plastic engines.
    e_nl1 = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    e_nl1.set_task(_make_bridge_task(cfg, e_nl1))
    _configure_bridge_arm_eng(e_nl1, life_init_sd, "no_learning")
    e_nl2 = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    e_nl2.set_task(_make_bridge_task(cfg, e_nl2))
    _configure_bridge_arm_eng(e_nl2, life_init_sd, "shuffled_M_env")
    e_nl1.plasticity_enabled = False
    e_nl2.plasticity_enabled = False
    m_diff_seen = False
    with torch.no_grad():
        for _ in range(1200):
            e_nl1.step_one()
            e_nl2.step_one()
            if not torch.equal(e_nl1.state.m_env, e_nl2.state.m_env):
                m_diff_seen = True
    m_env_non_plastic_invariant = bool(torch.equal(e_nl1.state.cell_ch, e_nl2.state.cell_ch) and torch.equal(e_nl1.state.spike_ring, e_nl2.state.spike_ring) and m_diff_seen)

    src_np = topo.edge_src.cpu().numpy()
    dst_np = topo.edge_dst.cpu().numpy()
    reg_idx = np.asarray(topo.phenotype_cell["region_idx"])
    proj_w = np.asarray(default_projection_weights_6x6())
    forbidden = forbidden_region_pairs(default_projection_weights_6x6())
    forbidden_count = int(sum(1 for s, d in zip(src_np.tolist(), dst_np.tolist()) if float(proj_w[int(reg_idx[s])][int(reg_idx[d])]) == 0.0))
    keys = src_np.astype(np.int64) * int(topo.N) + dst_np.astype(np.int64)
    unique_keys = len(np.unique(keys)) == len(keys)
    no_autapses = bool(np.all(src_np != dst_np))
    delays_np = topo.edge_delay.cpu().numpy()
    lens_np = topo.edge_len_um.cpu().numpy()
    pos_np = topo.positions.cpu().numpy()
    non_integer_frac = float(np.mean(np.abs(pos_np - np.round(pos_np)) > 1e-6))
    delay_len_r = float(np.corrcoef(delays_np, lens_np)[0, 1]) if delays_np.std() > 0 else 0.0

    dense_all_edge_passes = int(arm_sds["contingent"]["state"]["counters"]["dense_all_edge_passes"])
    edge_mat = int(arm_sds["contingent"]["state"]["counters"]["edge_rows_materialized"])
    E_n = int(topo.E)

    return {
        "bridge_type": "small_off_lattice_3d_multi_region_A_local_rule_bridge",
        "seed": int(seed),
        "N": int(topo.N),
        "E": E_n,
        "region_names": region_names,
        "region_cell_counts": [int(np.sum(reg_idx == r)) for r in range(len(region_names))],
        "all_6_regions_populated": all(int(np.sum(reg_idx == r)) > 0 for r in range(6)),
        "non_integer_position_fraction": non_integer_frac,
        "topology_sha256": topology_arrays_sha256(topo),
        "life_init_physics_sha256": life_init_physics_sha,
        "life_init_bitwise_equal_across_arms": bool(init_eq),
        "cfg_sha256": canonical_json_sha256(cfg.to_dict()),
        "cfg_dict": cfg.to_dict(),
        "rule_class": type(start_engs[0].rule).__name__,
        "is_mechanistic_A_rule": isinstance(start_engs[0].rule, MechanisticRule),
        "rule_parameter_count": len(list(start_engs[0].rule.parameters())),
        "K_latent": int(cfg.input_diet.K_latent),
        "latent_channel_count": len(start_engs[0].reg.latent_indices),
        "mechanisms_all_false": all(v is False for v in asdict(cfg.mechanisms).values()),
        "bptt_horizon_ms": 0.0,
        "mechanism_origin": "mechanistic_teacher",
        "training_signal": "none_mechanistic_local_equations",
        "arm": "A",
        "n_life_trials_per_arm": int(n_life_trials),
        "life_arms": arm_summaries,
        "mid_life_resume": {
            "split_tick": split_tick,
            "saved_tick": mid_tick,
            "resumed_tick": resumed_tick,
            "lifetime_step_restored_not_zero": bool(resumed_tick == mid_tick and mid_tick > 0),
            "end_tick_uninterrupted": int(eng_u.tick),
            "end_tick_resumed": int(eng_b.tick),
            "bitwise_state_equal_fields": resume_beq,
            "bitwise_resume_all": bool(resume_all and resume_physics_hash_equal),
            "resume_matches_main_life_s_ampa_bitwise": bool(resume_matches_main_s_ampa),
            "mid_checkpoint_file_sha256": mid_file_sha,
            "end_checkpoint_file_sha256": end_file_sha,
        },
        "m_env_non_plastic_bitwise_invariance": bool(m_env_non_plastic_invariant),
        "no_duplicate_edges": bool(unique_keys),
        "no_autapses": bool(no_autapses),
        "forbidden_region_pairs_count_in_config": len(forbidden),
        "forbidden_projection_edges_present": forbidden_count,
        "max_in_degree_observed": int(np.bincount(dst_np, minlength=int(topo.N)).max()),
        "max_out_degree_observed": int(np.bincount(src_np, minlength=int(topo.N)).max()),
        "delay_ticks_min": int(delays_np.min()),
        "delay_ticks_max": int(delays_np.max()),
        "ring_L": int(topo.L),
        "delay_length_pearson_r": delay_len_r,
        "dense_all_edge_passes": dense_all_edge_passes,
        "edge_rows_materialized_per_edge_tick": float(edge_mat) / max(1.0, float(E_n * n_life_trials * period)),
        "checkpoints_written_paths": [str(mid_path), str(end_path)] if ckpt_files_persisted else [],
        "checkpoints_persisted_on_disk": ckpt_files_persisted,
        "note_checkpoint_files_gitignored": True,
    }
