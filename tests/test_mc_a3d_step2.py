"""Fast unit & integration tests for A3D Step 2 (4,000-cell scaffold, arm A, viewer runtime adapter).

Heavy official multi-seed calibration/gates and 100,000-tick longruns run via
`scripts/run_mc_a3d_step2.py`; committed artifact integrity tests live at the bottom and are
added alongside each measured artifact so pytest never launches multi-seed Pools.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from ncalive_brain.config import VolumeConfig
from ncalive_brain.geometry import BrainVolume
from ncalive_brain.microcircuit.a3d_common import A_MECHANISTIC_GROUPS, LOW_CONVERGENCE_LABEL_VERBATIM, PROTECTED_SEED_SETS
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config
from ncalive_brain.microcircuit.a3d_gates import (
    A3D_L0_GRID,
    A3D_MECH_LR_GRID,
    eval_l0_official,
    eval_l1_official,
    low_convergence_label_if_low,
    select_l0_calib_bundle,
    select_l1_mech_lr,
)
from ncalive_brain.microcircuit.a3d_hashes import (
    assert_no_dense_node_pair_tensors,
    canonical_json_sha256,
    verify_repo_freezes,
)
from ncalive_brain.microcircuit.a3d_logging import RotatingJsonlLogger
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import (
    probe_a3d_frozen_clone,
    probe_a3d_l0_ridge,
)
from ncalive_brain.microcircuit.a3d_runtime import A3DRuntime
from ncalive_brain.microcircuit.a3d_scaffold import build_a3d_volume_and_geo_cfg, build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import (
    A3D_CALIB_SEEDS,
    A3D_GATE_SEEDS,
    A3D_LIFE_SEEDS,
    ORGANISM_SEEDS_ALL,
    validate_a3d_seed_plan,
)
from ncalive_brain.microcircuit.a3d_task import compute_regional_populations
from ncalive_brain.microcircuit.channels import ChannelRegistry
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.plasticity import MechanisticRule
from ncalive_brain.microcircuit.state import Topology, compute_delay_ticks
from ncalive_brain.rng import RngBundle


def _small_cfg(n: int = 360, **task_over) -> A3DConfig:
    raw = A3DConfig().to_dict()
    raw["scaffold"].update(
        {
            "num_cells": n,
            "mean_in_degree": 16.0,
            "r_max_um": 350.0,
            "max_in_degree": 36,
            "max_out_degree": 36,
            "max_synapses": 40000,
            "min_region_cells": 15,
            "min_patch_sep_um": 40.0,
            "sensory_readout_direct_per_o": 4,
            "max_total_wiring_length_um": 1.0e8,
            "geometric_sensing_radius_um": 90.0,
        }
    )
    raw["task"].update(
        {
            "sensory_cells_per_cue": 8,
            "readout_cells_per_group": 12,
            "min_patch_sep_um": 40.0,
        }
    )
    raw["task"].update(task_over)
    raw["runtime"].update({"checkpoints_dir": "results/mc_a3d/test_ckpts", "event_log_enabled": False})
    return A3DConfig.from_dict(raw)


@pytest.fixture(scope="module")
def scaffold_4k():
    cfg = A3DConfig()
    mc_cfg = build_mc_config(cfg, organism_seed=int(cfg.scaffold.scaffold_seed))
    topo, meta = build_scaffold_3d(cfg, mc_cfg)
    return cfg, mc_cfg, topo, meta


def test_seed_plan_and_protected_disjoint():
    v = validate_a3d_seed_plan()
    assert v["protected_seed_disjoint"] and v["n_organism_seeds"] == 39 and v["n_slot_integers"] == 507
    prot = {int(x) for vals in PROTECTED_SEED_SETS.values() for x in vals}
    assert not (set(ORGANISM_SEEDS_ALL) & prot)
    assert set(A3D_CALIB_SEEDS).isdisjoint(set(A3D_GATE_SEEDS))
    assert set(A3D_CALIB_SEEDS).isdisjoint(set(A3D_LIFE_SEEDS))
    assert set(A3D_GATE_SEEDS).isdisjoint(set(A3D_LIFE_SEEDS))


def test_config_strict_and_A_only():
    cfg = A3DConfig()
    cfg.validate()
    sha0 = cfg.config_sha256()
    sha1 = cfg.with_task_updates({"mech_lr": 0.02}).config_sha256()
    assert sha0 != sha1 and len(sha0) == 64
    d = cfg.to_dict()
    d["scaffold"]["bogus_key"] = 1
    with pytest.raises(ValueError):
        A3DConfig.from_dict(d)
    with pytest.raises(ValueError):
        cfg.with_task_updates({"nonexistent_task_field": 1})
    with pytest.raises(ValueError):
        A3DConfig.from_dict({"task": {"K_latent": 8}})

    mc = build_mc_config(cfg, organism_seed=1000301)
    reg = ChannelRegistry(mc)
    assert mc.input_diet.K_latent == 0 and reg.latent_indices == [] and len(reg.latent_indices) == 0
    assert mc.plasticity.rule_origin == "A" and mc.input_diet.mode == "mechanistic" and mc.channels.mech_edge_traces is True
    assert all(v is False for v in vars(mc.mechanisms).values())
    assert "mod_env" in reg.allowed_groups and "elig" in reg.allowed_groups

    for bad_ov in (
        {"mechanisms": {"stp": True}},
        {"input_diet": {"K_latent": 4}},
        {"input_diet": {"mode": "E-strict"}},
        {"plasticity": {"rule_origin": "E"}},
        {"plasticity": {"mech_mult_soft": True}},
    ):
        c2 = A3DConfig(mc_overrides=bad_ov)
        with pytest.raises(ValueError):
            build_mc_config(c2, organism_seed=1000301)


def test_4k_scaffold_geometry_prior_delays_phenotype(scaffold_4k):
    cfg, mc_cfg, topo, meta = scaffold_4k
    assert topo.N == 4000 and meta["N"] == 4000 and meta["E"] > 20000
    assert meta["E"] / float(topo.N * topo.N) < 0.02  # sparse fraction of all possible directed pairs, never all-to-all
    assert 25.0 < meta["E"] / float(topo.N) < 36.0  # mean fan-in around mean_in_degree=32
    assert meta["all_positions_inside_volume"] and meta["non_integer_position_fraction"] == 1.0
    assert min(meta["region_cell_counts"]) >= 300
    assert meta["key_regions_exc_ge_250"]
    assert meta["all_region_prototype_centers_inside_volume"]
    assert meta["no_duplicate_edges"] and meta["no_autapses"]
    assert meta["forbidden_projection_edges_present"] == 0
    assert meta["sensory_readout_prior_all_present_in_topology"]
    assert meta["sensory_patches_all_excitatory"]
    assert all(m >= 1.0 for row in meta["mean_in_degree_from_each_cue_patch_per_O_matrix_4x2"] for m in row)
    assert int(meta["in_degree_max"]) <= int(cfg.scaffold.max_in_degree)
    assert int(meta["out_degree_max"]) <= int(cfg.scaffold.max_out_degree)
    assert float(meta["total_wiring_length_um"]) <= float(cfg.scaffold.max_total_wiring_length_um) + 1e-6
    assert meta["delay_ticks_max"] < int(cfg.scaffold.ring_L) and meta["ring_L_fixed_match"]
    assert len(meta["delay_ticks_distinct_values"]) >= 4 and meta["delay_length_pearson_r"] > 0.8
    assert meta["geometric_edges_equal_synaptic_edges"] is False
    assert meta["spatial_index_rebuild_count"] == 1

    # Phenotype taxonomy rule 14: PV, SST, 5HT3aR non-overlapping partition of IN; VIP subset of 5HT3aR.
    p = topo.phenotype_cell
    in_sum = p["c_PV"] + p["c_SST"] + p["c_5HT3aR"]
    assert np.allclose(in_sum, p["is_gaba"], atol=1e-9)
    assert np.all(p["vip_expr"] <= p["c_5HT3aR"] + 1e-9)
    assert np.allclose(p["is_exc"] + p["is_gaba"], 1.0)

    assert_no_dense_node_pair_tensors(topo.state_dict(), topo.N, "topo_sd")
    org = A3DOrganism(cfg, seed=int(cfg.scaffold.scaffold_seed), topology=topo, topology_meta=meta, condition="weight_only", enable_logging=False)
    assert_no_dense_node_pair_tensors(org.engine.state.state_dict(), topo.N, "state_sd")
    assert org.spatial.rebuild_count == 1 and org.state_epoch == 0
    assert org.spatial.rebuild_if_needed(topo.positions.cpu().numpy(), org.alive_mask, 1) is False
    org.close_logs()


def test_scaffold_artifact_integrity():
    from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

    p = Path("docs/data/mc_a3d_step2_scaffold.json")
    assert p.exists(), "committed Step 2 scaffold artifact must exist"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["stage_pass"] and all(doc["checks"].values())
    assert doc["scaffold_meta"]["N"] == 4000 and doc["scaffold_meta"]["sensory_readout_prior_all_present_in_topology"]
    assert doc["scaffold_meta"]["forbidden_projection_edges_present"] == 0
    assert doc["config_sha256"] == canonical_json_sha256(doc["a3d_config_dict"])
    assert doc["topology_sha256"] and len(doc["topology_sha256"]) == 64
    assert _contains_forbidden(doc) is None
    for m in doc["manifests"]:
        validate_manifest(m)


def test_calib_artifact_integrity_and_frozen_yaml():
    from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

    p = Path("docs/data/mc_a3d_step2_calib.json")
    assert p.exists(), "committed Step 2 calib artifact must exist"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["gate_seeds_untouched_by_calib"]
    assert set(doc["calib_seeds"]).isdisjoint(set(doc["gate_seeds_reserved"]))
    assert doc["l0_l1_initial_physical_state_bitwise_identical_per_seed"]
    assert len(doc["l0_grid_summaries"]) == len(A3D_L0_GRID) and len(doc["l1_grid_summaries"]) == len(A3D_MECH_LR_GRID)

    best_l0 = select_l0_calib_bundle(doc["l0_grid_summaries"])
    assert float(best_l0["cue_amplitude"]) == float(doc["selected_l0_bundle"]["cue_amplitude"])
    assert float(best_l0["readout_tonic_conductance"]) == float(doc["selected_l0_bundle"]["readout_tonic_conductance"])
    best_l1 = select_l1_mech_lr(doc["l1_grid_summaries"])
    assert float(best_l1["mech_lr"]) == float(doc["selected_mech_lr"])

    yml = A3DConfig.from_yaml("configs/microcircuit/a3d_fixed_4k.yaml")
    assert yml.config_sha256() == doc["frozen_config_sha256"]
    assert float(yml.task.cue_amplitude) == float(doc["selected_l0_bundle"]["cue_amplitude"])
    assert float(yml.task.readout_tonic_conductance) == float(doc["selected_l0_bundle"]["readout_tonic_conductance"])
    assert float(yml.task.mech_lr) == float(doc["selected_mech_lr"])
    assert _contains_forbidden(doc) is None
    for m in doc["summary_manifests"]:
        validate_manifest(m)


def test_official_gates_artifact_integrity():
    from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

    p = Path("docs/data/mc_a3d_step2_gates.json")
    assert p.exists(), "committed official Step 2 gates artifact must exist"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["is_official"] is True
    assert doc["step2_l0_l1_pass"] is True and doc["official_l0"]["passed"] is True and doc["official_l1"]["passed"] is True
    assert doc["gate_seeds"] == list(A3D_GATE_SEEDS) and doc["gate_seeds_count"] == 6
    assert doc["frozen_config_sha256"] == A3DConfig.from_yaml("configs/microcircuit/a3d_fixed_4k.yaml").config_sha256()
    assert doc["frozen_config_sha_all_match"] and doc["topology_sha_all_match"] and doc["l0_l1_initial_physical_state_bitwise_identical_per_seed"]
    assert doc["assembly_provenance"]["no_simulation_rerun"] is True
    assert len(doc["l1_ckpt_bitwise_checks"]) == 1 and next(iter(doc["l1_ckpt_bitwise_checks"].values()))["all_bitwise_after_200_more_ticks"]
    assert doc["official_l1"]["summary"]["low_convergence_label_5part"] is None
    assert _contains_forbidden(doc) is None
    for m in doc["summary_manifests"]:
        validate_manifest(m)
    for r in doc["l0_per_seed_records"]:
        if "manifest" in r:
            validate_manifest(r["manifest"])


def test_longrun_artifact_integrity():
    from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

    p = Path("docs/data/mc_a3d_step2_longrun.json")
    assert p.exists(), "committed Step 2 longrun artifact must exist"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["step2_longrun_pass"] and doc["stability_u_pass"] and doc["stability_r_pass"]
    assert doc["resume_and_continuation_bitwise_pass"] and doc["sparse_scaling_pass"] and doc["extra_resume_audit"]["all_pass"]
    u = doc["longrun_u"]
    assert u["lifetime_step_end"] == 100000
    assert doc["total_ms_target"] == 100000.0 and u["n_episodic_resets"] == 0 and u["spatial_index_rebuild_count"] == 1
    assert doc["final_checkpoint_bitwise_comparison"]["all_bitwise"] and doc["final_checkpoint_bitwise_comparison"]["mismatch_fields"] == []
    assert _contains_forbidden(doc) is None
    for m in doc["summary_manifests"]:
        validate_manifest(m)


def test_freeze_pins_unchanged():
    fz = verify_repo_freezes()
    assert fz["all_pins_ok"] and fz["expected_19_code_files_pinned"] and fz["code_pins_ok"] and fz["append_only_prefixes_ok"]


def test_activity_propagates_via_synapses_not_spatial_proximity():
    mc_cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=777001,
        overrides={
            "graph": {"num_cells": 40, "mean_in_degree": 4.0, "substrate": "generic"},
            "background": {"enabled": False},
            "plant": {"v_init_spread_mv": 0.0},
            "input_diet": {"K_latent": 0, "allowed_groups": list(A_MECHANISTIC_GROUPS)},
            "plasticity": {"plasticity_enabled": False},
        },
    )
    mc_cfg.plasticity.plasticity_enabled = False
    rng = np.random.default_rng(12345)
    pos = rng.uniform(-40, 40, size=(40, 3))
    # Put A (0..7) and B (8..15) spatially interleaved within 2 um so geometric neighbours overlap strongly.
    for k in range(8):
        pos[8 + k] = pos[k] + np.array([0.5, 0.3, 0.2])
    pheno = {
        "is_exc": np.ones(40, dtype=np.float64),
        "is_gaba": np.zeros(40, dtype=np.float64),
        "c_PV": np.zeros(40), "c_SST": np.zeros(40), "c_5HT3aR": np.zeros(40), "vip_expr": np.zeros(40),
        "layer_idx": np.zeros(40, dtype=np.int64), "region_idx": np.zeros(40, dtype=np.int64),
    }
    rng_t = RngBundle(555)
    # Within-group synapses only: A->A and B->B, ZERO A<->B edges.
    src_l, dst_l = [], []
    for g0 in (0, 8):
        for s in range(g0, g0 + 8):
            for d in range(g0, g0 + 8):
                if s != d:
                    src_l.append(s)
                    dst_l.append(d)
    src = np.asarray(src_l, dtype=np.int64)
    dst = np.asarray(dst_l, dtype=np.int64)
    lengths = np.sqrt(np.sum((pos[src] - pos[dst]) ** 2, axis=1))
    delays = compute_delay_ticks(mc_cfg, np.ones(len(src)), lengths, rng_t.np)
    L_ring = int(delays.max()) + 4
    topo_iso = Topology.from_arrays(pos, src, dst, delays, lengths, np.ones(len(src)), pheno, torch.device("cpu"), torch.float32, True, L_ring)

    A_ids = list(range(8))
    B_ids = list(range(8, 16))

    def _run_quiet(stimulate: bool) -> MicrocircuitEngine:
        eng = MicrocircuitEngine(mc_cfg, B=1, device="cpu", dtype=torch.float32, topology=topo_iso)
        eng.plasticity_enabled = False
        with torch.no_grad():
            for t in range(150):
                if stimulate and t == 5:
                    eng.stimulate_cells(cell_ids=A_ids, amplitude=50.0, duration_ms=100.0)
                eng.step_one()
        return eng

    e_quiet = _run_quiet(False)
    e_stim = _run_quiet(True)
    assert torch.equal(e_quiet.state.cell_ch[0, B_ids, :], e_stim.state.cell_ch[0, B_ids, :])
    assert torch.equal(e_quiet.state.spike_ring[:, :, B_ids], e_stim.state.spike_ring[:, :, B_ids])
    ca_idx = e_stim.reg.c_idx("ca")
    assert float(e_stim.state.cell_ch[0, A_ids, ca_idx].sum().item()) > float(e_quiet.state.cell_ch[0, A_ids, ca_idx].sum().item()) + 1e-4  # A activated/spiked

    # Now add real A->B synapses -> B receives synaptic conductance and diverges from quiet twin.
    pairs = set(zip(src.tolist(), dst.tolist()))
    extra_s, extra_d = [], []
    for ai, a in enumerate(A_ids):
        for bi, b in enumerate(B_ids):
            if (ai + bi) % 3 == 0 and (a, b) not in pairs:
                extra_s.append(a)
                extra_d.append(b)
    s_all = np.concatenate([src, np.asarray(extra_s, dtype=np.int64)])
    d_all = np.concatenate([dst, np.asarray(extra_d, dtype=np.int64)])
    len_all = np.sqrt(np.sum((pos[s_all] - pos[d_all]) ** 2, axis=1))
    dly_all = compute_delay_ticks(mc_cfg, np.ones(len(s_all)), len_all, np.random.default_rng(999))
    topo_linked = Topology.from_arrays(pos, s_all, d_all, dly_all, len_all, np.ones(len(s_all)), pheno, torch.device("cpu"), torch.float32, True, max(L_ring, int(dly_all.max()) + 4))
    e_linked = MicrocircuitEngine(mc_cfg, B=1, device="cpu", dtype=torch.float32, topology=topo_linked)
    e_linked.plasticity_enabled = False
    with torch.no_grad():
        for t in range(150):
            if t == 5:
                e_linked.stimulate_cells(cell_ids=A_ids, amplitude=50.0, duration_ms=100.0)
            e_linked.step_one()
    assert not torch.equal(e_linked.state.cell_ch[0, B_ids, :], e_quiet.state.cell_ch[0, B_ids, :])
    assert len(extra_s) > 0


def test_small_organism_controls_checkpoint_branch_and_halt(tmp_path):
    cfg = _small_cfg()
    org = A3DOrganism(cfg, seed=int(A3D_LIFE_SEEDS[0]), condition="weight_only", enable_logging=False, log_dir=tmp_path / "u_log")
    sa = org.engine.reg.e_idx("s_ampa")
    init_sd = org.state_dict()

    # Contingent plasticity changes s_ampa; no_learning and zero_modulator leave it bitwise unchanged.
    org.step_ticks(1200)
    s_cont = org.engine.state.edge_ch[0, :, sa].clone()
    s0 = init_sd["engine_sd"]["state"]["edge_ch"][0, :, sa]
    assert not torch.equal(s0, s_cont) and org.lifetime_step == 1200 and org.n_episodic_resets == 0
    assert org.rule.parameters() == [] and org.rule.state_dict() == {}

    nl = A3DOrganism.from_state_dict(init_sd, enable_logging=False)
    nl.set_runtime_condition("no_learning")
    nl.step_ticks(1200)
    assert torch.equal(nl.engine.state.edge_ch[0, :, sa], s0)

    zm = A3DOrganism.from_state_dict(init_sd, enable_logging=False)
    zm.plasticity_enabled = True
    zm.engine.modulator_gain = 0.0
    zm.step_ticks(1200)
    assert torch.equal(zm.engine.state.edge_ch[0, :, sa], s0)

    # M_env never enters membrane drive: non-plastic twins with opposite forced manual M_env have bitwise cell state.
    m1 = A3DOrganism.from_state_dict(init_sd, enable_logging=False)
    m2 = A3DOrganism.from_state_dict(init_sd, enable_logging=False)
    m1.set_runtime_condition("no_learning")
    m2.set_runtime_condition("no_learning")
    m1.task.manual_m_val, m1.task.manual_m_ticks = -5.0, 200
    m2.task.manual_m_val, m2.task.manual_m_ticks = 5.0, 200
    saw_m_diff = False
    with torch.no_grad():
        for _ in range(200):
            m1.engine.step_one()
            m2.engine.step_one()
            if not torch.equal(m1.engine.state.m_env, m2.engine.state.m_env):
                saw_m_diff = True
    assert saw_m_diff and torch.equal(m1.engine.state.cell_ch, m2.engine.state.cell_ch) and torch.equal(m1.engine.state.spike_ring, m2.engine.state.spike_ring)

    # Manual M_env also never added to sensory conductance tensor directly.
    m1.task.manual_m_ticks = 0
    sens_base = m1.task.prepare_tick(m1.engine).clone()
    m1.task.manual_m_val, m1.task.manual_m_ticks = 9.0, 5
    sens_pulse = m1.task.prepare_tick(m1.engine).clone()
    assert torch.equal(sens_base, sens_pulse) and abs(float(m1.engine.state.m_env[0].item()) - 9.0) < 1e-6
    m1.task.manual_m_ticks = 0

    # Mid-life checkpoint to file -> fresh from_checkpoint and in-place load_state_dict both bitwise identical continuation.
    ck_path = tmp_path / "mid.pt"
    org.save_checkpoint(str(ck_path))
    r_fresh = A3DOrganism.from_checkpoint(str(ck_path), enable_logging=False)
    r_inplace = A3DOrganism.from_state_dict(init_sd, enable_logging=False)
    r_inplace.load_state_dict(load_checkpoint_payload(ck_path))
    assert int(r_fresh.lifetime_step) == int(org.lifetime_step) == 1200 and not r_fresh.running and not r_inplace.running
    assert r_fresh.state_epoch >= 1 and r_fresh.spatial.rebuild_count == 1
    org.step_ticks(800)
    r_fresh.step_ticks(800)
    r_inplace.step_ticks(800)
    assert org.bitwise_state_report(r_fresh)["all_equal"]
    assert org.bitwise_state_report(r_inplace)["all_equal"]
    assert org.spatial.rebuild_count == 1

    # Independent branch clone never mutates canonical.
    e_can_before = int(org.E)
    sa_can_before = org.engine.state.edge_ch[0, :, sa].clone()
    tick_can_before = int(org.lifetime_step)
    br = org.clone_branch("branch_test")
    br.step_ticks(300)
    br.remove_edge_indices(list(range(20)), cause="branch_only_cut")
    assert int(org.E) == e_can_before and int(org.lifetime_step) == tick_can_before
    assert torch.equal(org.engine.state.edge_ch[0, :, sa], sa_can_before)

    # Nonfinite halt: branch-only NaN halts with numerical_warning, never restores checkpoint, never steps further.
    br_div = org.clone_branch("div_branch")
    v_idx = br_div.engine.reg.c_idx("v")
    br_div.engine.state.cell_ch[0, 0, v_idx] = float("nan")
    br_div.running = True
    br_div.step_ticks(50)
    assert br_div.diverged and not br_div.running and br_div.nonfinite_events_total == 1
    evs = br_div.engine.events.query(types=["numerical_warning"], limit=20)
    assert len(evs) >= 1 and evs[-1]["cause"] == "non_finite_state" and evs[-1]["values"]["checkpoint_restored"] is False
    t_halt = int(br_div.lifetime_step)
    br_div.step_ticks(100)
    assert int(br_div.lifetime_step) == t_halt and int(org.lifetime_step) == tick_can_before

    for o in (org, nl, zm, m1, m2, r_fresh, r_inplace, br, br_div):
        o.close_logs()


def load_checkpoint_payload(p: Path) -> dict:
    from ncalive_brain.checkpoint import load_checkpoint_file

    return load_checkpoint_file(str(p), map_location="cpu")


def test_frozen_probes_immutable_and_task_overrides(tmp_path):
    cfg = _small_cfg()
    org = A3DOrganism(cfg, seed=int(A3D_LIFE_SEEDS[1]), condition="weight_only", enable_logging=False)
    org.step_ticks(600)
    t = org.task
    t.probe_cue_set_override = 1
    t.probe_c_plus_override = 1
    for k in range(50):
        inf = t.trial_info_at_tick(int(org.lifetime_step) + k)
        assert inf["cue_set"] == 1 and inf["c_plus"] == 1 and inf["y_target"] == int(inf["cue"] == 1)
    t.probe_cue_set_override = None
    t.probe_c_plus_override = None

    pr = probe_a3d_frozen_clone(org.engine, n_trials=8, n_fit_trials=8, ind_stream_seed=1006500)
    assert pr["canonical_unchanged_all"] and pr["nonfinite_ok"] and pr["weights_frozen_bitwise"]
    assert 0.0 <= pr["ridge_ro_bins_o"]["accuracy"] <= 1.0
    assert pr["ridge_ro_bins_o"]["ci95_low"] <= pr["ridge_ro_bins_o"]["accuracy"] <= pr["ridge_ro_bins_o"]["ci95_high"]
    assert math.isfinite(pr["o_anticip_diff_hz"]) and math.isfinite(pr["o_ro_diff_hz"])

    l0_eng = org.engine.clone()
    l0_eng.plasticity_enabled = False
    l0_eng.task.phase_origin_tick = 0
    pr_l0 = probe_a3d_l0_ridge(l0_eng, n_train_trials=6, n_test_trials=8, train_stream_seed=12345)
    assert isinstance(pr_l0["l0_pass"], bool) and pr_l0["weights_frozen_bitwise"]
    org.close_logs()


def test_run_one_life_and_probes_end_to_end_and_reuse_guard(tmp_path):
    from ncalive_brain.microcircuit.a3d_step2_workers import _validate_reused_l0_rows, run_one_life_and_probes

    cfg = _small_cfg(240, sensory_cells_per_cue=5, readout_cells_per_group=8)
    org = A3DOrganism(cfg, seed=int(A3D_LIFE_SEEDS[2]), condition="weight_only", enable_logging=False)
    init_sd = org.state_dict()
    org.close_logs()

    out = run_one_life_and_probes(
        init_sd,
        modes=["contingent", "no_learning", "shuffled_M_env", "zero_modulator"],
        n_life_trials=3, n_test=4, n_fit=4, secondary_probe_trials=4,
        check_ckpt=True, mech_lr=0.01,
    )
    json.dumps(out, allow_nan=False)
    assert out["controls_ok"] and out["schedule_pairing_ok"] and out["lifetime_monotonic_no_reset"]
    assert out["no_learning_s_ampa_unchanged"] and out["zero_modulator_s_ampa_unchanged"]
    assert out["ckpt_bitwise"]["checked"] and out["ckpt_bitwise"]["all_bitwise_after_200_more_ticks"] and out["ckpt_bitwise"]["mismatched_fields"] == []
    period_ticks_expected = int(round(float(cfg.task.period_ms)))
    assert out["life"]["no_learning"]["tick_end"] == 3 * period_ticks_expected

    runner_jobs = [
        {"kind": "l0_calib", "grid_index": 0, "seed": 11, "cfg_sha256_expected": "sha_a"},
        {"kind": "l0_calib", "grid_index": 0, "seed": 12, "cfg_sha256_expected": "sha_a"},
    ]
    rows_ok = [
        {"grid_index": 0, "seed": 11, "cfg_sha256": "sha_a", "topology_sha256": "topo1"},
        {"grid_index": 0, "seed": 12, "cfg_sha256": "sha_a", "topology_sha256": "topo1"},
    ]
    assert _validate_reused_l0_rows(rows_ok, runner_jobs, "topo1") is True
    with pytest.raises(ValueError):
        _validate_reused_l0_rows(rows_ok[:1], runner_jobs, "topo1")
    bad = [dict(rows_ok[0], cfg_sha256="wrong"), rows_ok[1]]
    with pytest.raises(ValueError):
        _validate_reused_l0_rows(bad, runner_jobs, "topo1")
    with pytest.raises(ValueError):
        _validate_reused_l0_rows(rows_ok, runner_jobs, "topo_OTHER")


def test_longrun_workers_and_pure_parent_evaluator_tiny_n(tmp_path):
    from ncalive_brain.checkpoint import save_checkpoint_file
    from ncalive_brain.microcircuit.a3d_step2_workers import (
        evaluate_longrun_summaries,
        worker_extra_resume_audit,
        worker_longrun_r,
        worker_longrun_u,
        worker_sparse_scaling,
    )

    prev_threads = torch.get_num_threads()
    try:
        cfg = _small_cfg(360, sensory_cells_per_cue=6, readout_cells_per_group=8)
        seed = int(A3D_LIFE_SEEDS[0])
        org = A3DOrganism(cfg, seed=seed, condition="weight_only", enable_logging=False)
        init_sd = org.state_dict()
        org.close_logs()
        init_p = tmp_path / "init_lr.pt"
        save_checkpoint_file(init_sd, str(init_p))

        u_job = {
            "kind": "longrun_u", "a3d_cfg_dict": cfg.to_dict(), "seed": seed,
            "init_org_sd_path": str(init_p), "total_ticks": 600, "window_ticks": 200, "split_tick": 200,
            "u_periodic_ckpt_ticks": [], "probe_trials": 4, "probe_fit_trials": 4,
            "ckpt_dir": str(tmp_path / "U"), "num_threads": 1,
        }
        r_job = {
            "kind": "longrun_r", "a3d_cfg_dict": cfg.to_dict(), "seed": seed,
            "init_org_sd_path": str(init_p), "total_ticks": 600, "window_ticks": 200, "split_tick": 200,
            "probe_trials": 4, "probe_fit_trials": 4,
            "ckpt_dir": str(tmp_path / "R"), "num_threads": 1,
        }
        u = worker_longrun_u(u_job)
        r = worker_longrun_r(r_job)
        u_fin = load_checkpoint_payload(Path(u["final_checkpoint_path"]))
        r_fin = load_checkpoint_payload(Path(r["final_checkpoint_path"]))
        u_mid = load_checkpoint_payload(tmp_path / "U" / "U_step_200.pt")
        r_mid = load_checkpoint_payload(Path(r["mid_checkpoint_path"]))
        ev = evaluate_longrun_summaries(u, r, {"linear_in_E_bytes_check_ok": True, "all_no_dense_node_pair_tensors": True, "all_spatial_rebuild_once": True, "E_over_N_spread_frac": 0.01}, {"all_pass": True}, u_mid, r_mid, u_fin, r_fin, 600, 200)
        assert ev["resume_and_continuation_bitwise_pass"] is True
        assert ev["mid_split_checkpoint_bitwise_comparison"]["all_bitwise"] and ev["final_checkpoint_bitwise_comparison"]["all_bitwise"]
        assert ev["stability_u_pass"] and ev["stability_r_pass"] and ev["step2_longrun_pass"] is True
        json.dumps(ev, allow_nan=False)

        cfg_s = _small_cfg(800, sensory_cells_per_cue=8, readout_cells_per_group=10)
        sc = worker_sparse_scaling({"a3d_cfg_dict": cfg_s.to_dict(), "seed": seed, "timed_ticks": 60, "scaling_n_values": [400, 600, 800], "num_threads": 1})
        assert len(sc["rows"]) == 3 and sc["all_no_dense_node_pair_tensors"] and sc["all_spatial_rebuild_once"]
        assert abs(sc["mean_in_degree_held_fixed"] - cfg_s.scaffold.mean_in_degree) < 1e-9

        ex = worker_extra_resume_audit({"a3d_cfg_dict": cfg.to_dict(), "init_org_sd_path": str(init_p), "extra_resume_total_ticks": 400, "num_threads": 1})
        assert ex["all_pass"] and len(ex["cases"]) == 3
    finally:
        torch.set_num_threads(prev_threads)


def test_rotating_logger_caps_and_resume_and_major_weight_jsonl(tmp_path):
    # Logger rotation caps: plain .jsonl segments, bounded count & bytes, exact cumulative counters, resume continuation.
    np_state_before = np.random.get_state()[1].copy()
    log_dir = tmp_path / "rot"
    lg = RotatingJsonlLogger(log_dir, prefix="ev", max_bytes_per_file=2048, max_files=3, flush_record_threshold=8)
    for i in range(300):
        lg.write_record({"i": i, "payload": "x" * 60})
    lg.flush()
    paths = lg.retained_paths()
    assert 1 <= len(paths) <= 3
    assert lg.segments_dropped_total > 0
    assert lg.records_written_total == 300
    assert lg.total_retained_bytes() <= 3 * 2048 * 2
    assert all(p.suffix == ".jsonl" for p in paths)
    np_state_after = np.random.get_state()[1].copy()
    assert np.array_equal(np_state_before, np_state_after)

    st = lg.state_dict()
    lg.close()
    lg2 = RotatingJsonlLogger(log_dir, prefix="ev", max_bytes_per_file=2048, max_files=3)
    lg2.load_state_dict(st)
    next_idx_before = lg2.segment_index
    for i in range(100):
        lg2.write_record({"j": i, "payload": "y" * 60})
    lg2.flush()
    assert lg2.segment_index >= next_idx_before and lg2.records_written_total == 400
    assert len(lg2.retained_paths()) <= 3
    lg2.close()

    # Major weight JSONL completeness and zero-delta never logged on no_learning / zero_modulator even at threshold 0.
    cfg0 = _small_cfg()
    cfg0.structural.major_weight_ds_threshold = 0.0
    for mode in ("no_learning", "zero_modulator"):
        o = A3DOrganism(cfg0, seed=int(A3D_LIFE_SEEDS[0]), condition="no_learning" if mode == "no_learning" else "weight_only", enable_logging=True, log_dir=tmp_path / f"wlog_{mode}", major_weight_logging=True)
        o.rule.major_weight_ds_threshold = 0.0
        if mode == "zero_modulator":
            o.plasticity_enabled = True
            o.engine.modulator_gain = 0.0
        o.step_ticks(600, emit_weight_events=True)
        o.logger.flush()
        files = o.logger.retained_paths()
        recs = [json.loads(line) for f in files for line in open(f) if line.strip()]
        wrecs = [r for r in recs if r["event_type"] == "weight_change"]
        assert o.major_weight_events_total == 0 and len(wrecs) == 0
        o.close_logs()

    o = A3DOrganism(cfg0, seed=int(A3D_LIFE_SEEDS[0]), condition="weight_only", enable_logging=True, log_dir=tmp_path / "wlog_cont", major_weight_logging=True)
    o.rule.major_weight_ds_threshold = 0.0
    o.step_ticks(1200, emit_weight_events=True)
    o.logger.flush()
    recs = [json.loads(line) for f in o.logger.retained_paths() for line in open(f) if line.strip()]
    wrecs = [r for r in recs if r["event_type"] == "weight_change"]
    assert len(wrecs) == o.major_weight_events_total > 0
    assert all(abs(r["ds_ampa"]) >= 0.0 and (abs(r["ds_ampa"]) > 0.0 or abs(r["ds_gaba"]) > 0.0) for r in wrecs)
    assert all(abs((r["s_ampa_after"] - r["s_ampa_before"]) - r["ds_ampa"]) < 1e-4 for r in wrecs)
    ev_w = o.engine.events.query(types=["weight_change"], limit=10000)
    assert sum(int(e["ids"]["count"]) for e in ev_w) == o.major_weight_events_total
    o.close_logs()


def test_runtime_adapter_http_commands_filters_lesions_and_resume(tmp_path):
    from fastapi.testclient import TestClient
    from ncalive_brain.server import create_app

    cfg = _small_cfg()
    cfg.runtime.checkpoints_dir = str(tmp_path / "ckpts")
    cfg.runtime.event_log_enabled = False
    rt = A3DRuntime(cfg=cfg, seed=int(A3D_LIFE_SEEDS[0]), speed_ticks_per_sec=2000.0, enable_logging=False)
    app = create_app(runtime=rt, start_worker=False)

    with TestClient(app) as client:
        st = client.get("/api/status")
        assert st.status_code == 200
        j = st.json()
        assert j["config"]["engine_kind"] == "microcircuit" and j["config"]["a3d"] is True
        assert j["metrics"]["curriculum_phase"] and j["metrics"]["task_phase"] in ("cue", "delay", "outcome", "intertrial")

        snap = client.get("/api/snapshot?synapses=true&max_edges=2000").json()
        assert snap["engine_kind"] == "microcircuit" and snap["n_allocated"] == cfg.scaffold.num_cells
        assert snap["region_names"] == ["sens", "assc", "outp", "vis2", "subc", "cerb"]
        assert len(snap["region_id"]) == snap["n_allocated"] and min(snap["region_id"]) >= 0 and max(snap["region_id"]) <= 5
        assert all(len(p) == 3 and all(-1.5 <= x <= 1.5 for x in p) for p in snap["positions"][:50])
        assert len(snap["synapses"]["edges"]) > 0 and all(len(e) == 4 for e in snap["synapses"]["edges"][:50])
        snap_txt = json.dumps(snap)
        assert "e_lat_" not in snap_txt and "cell_h_" not in snap_txt

        bundles = client.get("/api/bundles").json()
        assert bundles["region_names"] == snap["region_names"] and sum(bundles["counts"]) == int(rt.organism.E)

        geom = client.get("/api/geometry_edges?max_edges=5000").json()
        assert geom["geometry_version"] == 1 and geom["total_geometric_edges"] > 0

        # Monotonic synapse filters by strength and activity and real birth_step field.
        s_all = client.get("/api/synapses?max_edges=200000&min_abs_weight=0").json()
        s_w1 = client.get("/api/synapses?max_edges=200000&min_abs_weight=0.6").json()
        s_w2 = client.get("/api/synapses?max_edges=200000&min_abs_weight=1.2").json()
        assert s_all["matched_edges"] >= s_w1["matched_edges"] >= s_w2["matched_edges"]
        s_a1 = client.get("/api/synapses?max_edges=200000&min_activity=0.5").json()
        s_a2 = client.get("/api/synapses?max_edges=200000&min_activity=50.0").json()
        assert s_all["matched_edges"] >= s_a1["matched_edges"] >= s_a2["matched_edges"]
        s_sr = client.get("/api/synapses?max_edges=200000&src_region=0&dst_region=2").json()
        assert s_sr["matched_edges"] <= s_all["matched_edges"]
        if s_sr["edges"]:
            assert all(snap["region_id"][e[0]] == 0 and snap["region_id"][e[1]] == 2 for e in s_sr["edges"][:50])

        # Cell inspector.
        cd = client.get("/api/cell/10").json()
        assert cd["engine_kind"] == "microcircuit" and cd["hidden"] == [] and "v_mv" in cd["microcircuit"]
        assert "cell_h_" not in json.dumps(cd) and "e_lat_" not in json.dumps(cd)
        assert all(set(("source", "target", "weight", "age", "structural_strength", "eligibility")).issubset(set(s.keys())) for s in cd["strongest_incoming"])
        assert client.get(f"/api/cell/{cfg.scaffold.num_cells}").status_code == 400

        # Direct apply_command returns must also be strict JSON-serializable (no numpy arrays/tensors leak).
        for c in (
            {"type": "set_plasticity", "enabled": True},
            {"type": "set_runtime_condition", "condition": "weight_only"},
            {"type": "request_cell_details", "cell_id": 3},
            {"type": "apply_lesion", "target": "synapses", "mode": "random", "fraction": 0.005, "seed": 5},
        ):
            json.dumps(rt.apply_command(c), allow_nan=False)

        # Strict command rejection (unknown fields, unknown command, online training forbidden) -> HTTP 400 and rejection events.
        r1 = client.post("/api/command", json={"type": "set_online_learning", "enabled": True})
        assert r1.status_code == 400 and r1.json()["ok"] is False
        r2 = client.post("/api/command", json={"type": "pause", "unknown_key": 1})
        assert r2.status_code == 400 and r2.json()["ok"] is False
        r3 = client.post("/api/command", json={"type": "no_such_command_xyz"})
        assert r3.status_code == 400 and r3.json()["ok"] is False
        rej = client.get("/api/events?types=command&causes=command_rejected&limit=50").json()["events"]
        assert len(rej) >= 3

        # Pathways via HTTP (server wraps and returns result["pathways"]).
        p_down = client.post("/api/pathways", json={"source_id": 10, "mode": "downstream", "max_depth": 2, "max_nodes": 50})
        assert p_down.status_code == 200 and "nodes" in p_down.json() and "edges" in p_down.json()
        p_bet = client.post("/api/pathways", json={"source_id": 10, "target_id": 20, "mode": "between", "metric": "strongest", "max_depth": 5, "max_paths": 3})
        assert p_bet.status_code == 200 and "paths" in p_bet.json()
        for pth in p_bet.json()["paths"]:
            assert set(("nodes", "edges", "cost", "wire_length")).issubset(set(pth.keys()))

        # Task selection never resets brain weights/tick/topology and accepts legacy viewer params; unsupported name rejected cleanly.
        s_before_sel = rt.organism.engine.state.edge_ch[0, :, rt.engine.reg.e_idx("s_ampa")].clone()
        step_before_sel = rt.lifetime_step
        res_nt = client.post("/api/command", json={"type": "select_task", "name": "none"})
        assert res_nt.status_code == 200 and res_nt.json()["result"]["brain_state_reset"] is False
        assert rt.lifetime_step == step_before_sel and torch.equal(s_before_sel, rt.organism.engine.state.edge_ch[0, :, rt.engine.reg.e_idx("s_ampa")])
        rt.step(20)
        assert torch.all(rt.organism.engine.state.m_env == 0)
        res_cr = client.post("/api/command", json={"type": "select_task", "name": "cue_response", "params": {"period": 8, "delay": 1, "episode_steps": 400}})
        assert res_cr.status_code == 200
        assert client.post("/api/command", json={"type": "select_task", "name": "delayed_xor"}).status_code == 400
        assert client.post("/api/command", json={"type": "select_task", "name": "source_localization"}).status_code == 200

        # set_structural_plasticity never changes mechanisms flags; all False throughout.
        r_st = client.post("/api/command", json={"type": "set_structural_plasticity", "enabled": True})
        if rt.organism.structural_operator is None:
            assert r_st.status_code == 400 and rt.structural_enabled is False
        else:
            assert r_st.status_code == 200 and rt.structural_enabled is True
        assert all(v is False for v in rt.engine.cfg.mechanisms.__dict__.values())

        # Play / bounded slices / lock responsiveness / pause.
        assert client.post("/api/command", json={"type": "start", "speed": 0}).status_code == 200
        lock_acq_ms = []

        def _probe_lock():
            t0 = time.perf_counter()
            with rt.lock:
                lock_acq_ms.append((time.perf_counter() - t0) * 1000.0)

        th = threading.Thread(target=_probe_lock)
        th.start()
        for _ in range(5):
            rt.simulation_tick_wall_clock()
        th.join(timeout=2.0)
        assert lock_acq_ms and lock_acq_ms[0] < 200.0
        client.post("/api/command", json={"type": "pause"})

        # Simulate explicit step and snapshots / curriculum stage non-reset.
        rt.step(50)
        step_s = rt.lifetime_step
        assert client.post("/api/command", json={"type": "create_snapshot", "name": "s_before"}).status_code == 200
        r_stage = client.post("/api/command", json={"type": "set_curriculum_stage", "stage": "reverse_A"}).json()
        assert r_stage["ok"] and r_stage["result"]["lifetime_step"] == step_s and r_stage["result"]["brain_state_reset"] is False
        rt.step(30)
        assert client.post("/api/command", json={"type": "resume_checkpoint", "snapshot_name": "s_before"}).status_code == 200
        assert rt.lifetime_step == step_s and not rt.running and rt.state.geometry_version == 1

        # Lesions: synapse random & cell silence/ablate; positions and clock unchanged, tagged in_silico_model_reliance_only.
        pos_um_before = rt.organism.engine.topo.positions.clone()
        step_l0 = rt.lifetime_step
        rl = client.post("/api/command", json={"type": "apply_lesion", "target": "synapses", "mode": "random", "fraction": 0.02, "seed": 42})
        assert rl.status_code == 200 and rl.json()["result"]["lost_synapses"] > 0
        assert torch.equal(pos_um_before, rt.organism.engine.topo.positions) and rt.lifetime_step == step_l0
        m_now = client.get("/api/status").json()["metrics"]
        assert m_now["lesions"][-1]["comparison_type"] == "in_silico_model_reliance_only"
        assert m_now["lesions"][-1]["anatomical"]["anatomical_cell_regrowth"] == 0

        rc_sil = client.post("/api/command", json={"type": "apply_lesion", "target": "cells", "mode": "random", "kind": "silence", "fraction": 0.01, "seed": 43})
        assert rc_sil.status_code == 200 and rc_sil.json()["result"]["silenced_cells"] > 0
        assert torch.equal(pos_um_before, rt.organism.engine.topo.positions) and rt.spatial.rebuild_count == 1

        # Save & resume via HTTP /api/checkpoint and /api/resume restores exact lifetime step.
        ck_p = tmp_path / "http_ck.pt"
        r_ck = client.post("/api/checkpoint", json={"path": str(ck_p)})
        assert r_ck.status_code == 200 and r_ck.json()["ok"] and ck_p.exists()
        saved_step = int(r_ck.json()["lifetime_step"])
        rt.step(40)
        assert rt.lifetime_step > saved_step
        r_rs = client.post("/api/resume", json={"path": str(ck_p)})
        assert r_rs.status_code == 200 and r_rs.json()["ok"] and rt.lifetime_step == saved_step

        # Frozen-clone evaluate_snapshot: canonical clock and weights untouched when paused.
        sa_eval0 = rt.organism.engine.state.edge_ch[0, :, rt.engine.reg.e_idx("s_ampa")].clone()
        r_ev = client.post("/api/evaluate", json={"steps": 8})
        assert r_ev.status_code == 200
        ev_j = r_ev.json()
        assert ev_j["plasticity_enabled"] is False and "accuracy" in ev_j and "n_test_trials" in ev_j and "o_anticip_diff_hz" in ev_j
        assert rt.lifetime_step == saved_step and torch.equal(sa_eval0, rt.organism.engine.state.edge_ch[0, :, rt.engine.reg.e_idx("s_ampa")])

        # Branch experiment on branch clones only: canonical topology & clock untouched (paused).
        e_before_br = int(rt.organism.E)
        r_br = client.post("/api/command", json={"type": "branch_experiment", "kind": "lesion", "params": {"ticks": 40, "probe": False, "lesion_fraction": 0.01}})
        assert r_br.status_code == 200 and r_br.json()["ok"]
        br_res = r_br.json()["result"]
        assert br_res["canonical_topology_unchanged_by_branch"] and br_res["canonical_clock_never_rolled_back"]
        assert br_res["comparison_type"] == "in_silico_model_reliance_only"
        assert int(rt.organism.E) == e_before_br and rt.lifetime_step == saved_step

    rt.close()


def test_subprocess_no_E_and_no_fastapi_imports_on_organism():
    code = r'''
import sys, torch
torch.set_num_threads(1)
from ncalive_brain.microcircuit.a3d_config import A3DConfig
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.plasticity import MechanisticRule, LocalRuleInterface

raw = A3DConfig().to_dict()
raw["scaffold"].update({"num_cells": 180, "mean_in_degree": 10.0, "r_max_um": 400.0, "max_in_degree": 24, "max_out_degree": 24, "min_region_cells": 5, "min_patch_sep_um": 30.0, "sensory_readout_direct_per_o": 3})
raw["task"].update({"sensory_cells_per_cue": 4, "readout_cells_per_group": 6, "min_patch_sep_um": 30.0})
org = A3DOrganism(A3DConfig.from_dict(raw), seed=1000302, enable_logging=False)
org.step_ticks(300)
assert isinstance(org.rule, MechanisticRule) and isinstance(org.rule, LocalRuleInterface)
assert len(org.rule.parameters()) == 0 and org.rule.state_dict() == {}
for m in (
    "ncalive_brain.microcircuit.meta", "ncalive_brain.microcircuit.ladder_run",
    "ncalive_brain.microcircuit.ladder", "ncalive_brain.microcircuit.eng_func",
    "ncalive_brain.microcircuit.eng_gate", "ncalive_brain.microcircuit.of_func",
    "ncalive_brain.microcircuit.of_task", "fastapi", "ncalive_brain.server",
):
    assert m not in sys.modules, m
assert org.mc_cfg.input_diet.K_latent == 0 and org.engine.reg.latent_indices == []
assert all(v is False for v in vars(org.mc_cfg.mechanisms).values())
print("OK_CLEAN_A_RUNTIME")
'''
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-1500:]
    assert "OK_CLEAN_A_RUNTIME" in out.stdout


def test_gate_consistency_hex_sha_strings_unit():
    from ncalive_brain.microcircuit.a3d_gates import check_gate_consistency

    fsha = "cd6b0d" + "a" * 58
    tsha = "e6945a" + "b" * 58
    seeds = [1000201 + i for i in range(6)]
    l0 = [{"seed": s, "cfg_sha256": fsha, "topology_sha256": tsha, "init_phys_state_sha256": f"s{s}"} for s in seeds]
    l1 = [
        {
            "seed": s, "frozen_config_sha_match": True, "effective_a3d_cfg_sha256": fsha,
            "a3d_cfg_sha256_nominal": fsha, "topology_sha256": tsha, "init_phys_state_sha256": f"s{s}",
        }
        for s in seeds
    ]
    c = check_gate_consistency(l0, l1, fsha, tsha, seeds)
    assert c["all_consistent"] and c["gate_seeds_exact_match_no_duplicates"]
    assert not check_gate_consistency(l0[:-1], l1, fsha, tsha, seeds)["all_consistent"]
    bad = [dict(r) for r in l0]
    bad[0]["cfg_sha256"] = "0" * 64
    assert not check_gate_consistency(bad, l1, fsha, tsha, seeds)["frozen_config_sha_all_match"]
    dup = list(l0) + [dict(l0[0])]
    assert not check_gate_consistency(dup, l1, fsha, tsha, seeds)["gate_seeds_exact_match_no_duplicates"]


def test_gate_pure_rules_and_low_convergence_label():
    assert len(A3D_L0_GRID) == 4 and A3D_MECH_LR_GRID == [0.005, 0.015, 0.03]
    assert low_convergence_label_if_low(2, 5) == LOW_CONVERGENCE_LABEL_VERBATIM
    assert low_convergence_label_if_low(1, 3) == LOW_CONVERGENCE_LABEL_VERBATIM
    assert low_convergence_label_if_low(3, 5) is None
    assert low_convergence_label_if_low(0, 0) is None

    # L0 group selection prefers more passing seeds then higher mean acc (D1 rule).
    groups = [
        {"grid_index": 0, "n_seeds_pass": 2, "mean_acc_target_o_preout": 0.90},
        {"grid_index": 1, "n_seeds_pass": 3, "mean_acc_target_o_preout": 0.70},
        {"grid_index": 2, "n_seeds_pass": 3, "mean_acc_target_o_preout": 0.75},
    ]
    assert select_l0_calib_bundle(groups)["grid_index"] == 2

    l1_g = [
        {"mech_lr": 0.005, "mean_gain_777": 2.0, "mean_gain_ind": 2.0},
        {"mech_lr": 0.03, "mean_gain_777": 5.0, "mean_gain_ind": 4.0},
        {"mech_lr": 0.015, "mean_gain_777": 5.0, "mean_gain_ind": 4.0},
    ]
    assert select_l1_mech_lr(l1_g)["mech_lr"] == 0.015  # tie on sum -> smaller mech_lr (-mech_lr larger)

    # Official L1 pass requires all declared criteria; all-positive equal gains give exact p = 1/2^6 = 0.015625.
    per_seed = []
    for i in range(6):
        per_seed.append(
            {
                "gain_777": 5.0, "gain_ind": 4.0, "cont_mean_e_rate_hz": 20.0,
                "no_learning_s_ampa_unchanged": True, "zero_modulator_s_ampa_unchanged": True,
                "life_nonfinite_ok": True, "probe_nonfinite_ok": True, "canonical_unchanged_all": True,
                "schedule_pairing_ok": True, "lifetime_monotonic_no_reset": True,
                "cont_777_anticip_diff_hz": 8.0, "nl_777_anticip_diff_hz": 3.0,
                "cont_ind_anticip_diff_hz": 8.0, "nl_ind_anticip_diff_hz": 4.0,
                "shuffled_777_anticip_diff_hz": 3.5, "zero_mod_777_anticip_diff_hz": 3.2,
            }
        )
    off_l1 = eval_l1_official(per_seed)
    assert off_l1["passed"] and abs(off_l1["summary"]["perm_p_777"] - 0.015625) < 1e-12
    bad_seed = [dict(d) for d in per_seed]
    bad_seed[0]["zero_modulator_s_ampa_unchanged"] = False
    assert not eval_l1_official(bad_seed)["passed"]

    # Official L0 D1 rule: mean acc >= 0.55, n_pass >= ceil(0.6*n), all weights frozen, ridge sanity.
    l0_rows = [
        {"seed": i, "primary_target_acc": 0.7 if i < 4 else 0.45, "primary_ci95_low": 0.55, "weights_frozen_bitwise": True, "nonfinite_ok": True, "l0_pass": bool(i < 4)}
        for i in range(6)
    ]
    off_l0 = eval_l0_official(l0_rows)
    assert off_l0["passed"]


def test_viewer_e2e_artifacts():
    import json
    from pathlib import Path

    from ncalive_brain.microcircuit.provenance import _contains_forbidden

    a3d = json.loads(Path("docs/data/mc_a3d_viewer_e2e_summary.json").read_text())
    assert a3d["all_passed"] and a3d["passed"] == a3d["total_checks"] and a3d["total_checks"] >= 20
    assert a3d["engine_kind"] == "microcircuit"
    assert len(a3d["uncaught_js_exceptions"]) == 0 and len(a3d["console_errors"]) == 0
    assert _contains_forbidden(json.dumps(a3d)) is None

    rec = json.loads(Path("docs/data/mc_a3d_viewer_rechecks.json").read_text())
    assert rec["all_passed"]
    assert rec["mc_recheck"]["all_passed"] and rec["mc_recheck"]["passed"] == rec["mc_recheck"]["total_checks"]
    assert rec["legacy_recheck"]["all_passed"] and rec["legacy_recheck"]["passed"] == 15
    assert _contains_forbidden(json.dumps(rec)) is None
