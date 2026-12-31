"""Tests for A3D Step 4 continuous lifelong curriculum (Amendment A3.7 lock)."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.a3d_config import A3DConfig, Task3DConfig, build_mc_config, scale_a3d_scaffold_size
from ncalive_brain.microcircuit.a3d_curriculum import (
    STEP4_ARM_LABELS,
    STEP4_CONFIG_SHA256,
    apply_stage_spec_to_task,
    compute_curriculum_schedule,
    curriculum_spec_sha256,
    curriculum_total_ticks,
    default_step4_spec_params,
    ensure_step4_controller,
    expected_episodic_resets,
    set_step4_arm,
    stage_name,
)
from ncalive_brain.microcircuit.a3d_hashes import topology_arrays_sha256, verify_repo_freezes
from ncalive_brain.microcircuit.a3d_logging import RotatingJsonlLogger
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import (
    build_engine_from_org_sd,
    probe_a3d_frozen_clone,
    probe_a3d_l0_ridge,
    run_stream_on_frozen_clone,
)
from ncalive_brain.microcircuit.a3d_runtime import A3DRuntime, permute_pathway_strengths_inplace
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import A3D_LIFE_SEEDS
from ncalive_brain.microcircuit.a3d_step2_workers import _init_phys_state_sha
from ncalive_brain.microcircuit.a3d_step3_analysis import expected_rewire_ticks, exact_signflip_perm_p
from ncalive_brain.microcircuit.a3d_step4_analysis import (
    STAGE_NUMERIC_KEYS,
    STREAM_PROBE_NUMERIC_KEYS,
    altA_probe_stage_indices,
    assemble_step4_summary,
    assoc3rd_probe_stage_indices,
    config_leaf_diff_paths,
    compute_stage_metrics_for_one_stage,
    compute_step4_derived_metrics,
    decide_sequence_variant,
    eval_step4_behavioral_gate,
    eval_step4_mechanical_gate,
    expected_stream_probes_count,
    make_curriculum_lock_doc,
    revA_probe_stage_indices,
    rev_calib_stage_indices,
    row_mechanical_checks_step4,
    snapshot_physics_tensor_sha256,
    summarize_rev_calib_rows,
    trials_to_adapt_from_rates,
)
from ncalive_brain.microcircuit.a3d_step4_workers import run_curriculum_resume_audit
from ncalive_brain.microcircuit.a3d_task import RegionalCurriculumTask, compute_regional_populations
from ncalive_brain.microcircuit.a3d_structural import BIRTH_CAUSES, DEFAULT_STRUCTURAL_CAPS, PRUNE_CAUSES
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

ROOT = Path(__file__).resolve().parent.parent
STEP2_YAML = ROOT / "configs/microcircuit/a3d_fixed_4k.yaml"
STEP3_YAML = ROOT / "configs/microcircuit/a3d_structural_4k.yaml"
STEP4_YAML = ROOT / "configs/microcircuit/a3d_curriculum_4k.yaml"


@pytest.fixture(scope="module")
def small4():
    cfg4 = A3DConfig.from_yaml(str(STEP4_YAML))
    cs = scale_a3d_scaffold_size(cfg4, 400)
    topo, meta = build_scaffold_3d(cs, build_mc_config(cs, int(cs.scaffold.scaffold_seed)))
    return cfg4, cs, topo, meta


def _fast_s4_cfg(cs: A3DConfig, **overrides) -> A3DConfig:
    base = {
        "interval_ticks": 100, "start_tick": 100, "grace_ticks": 100,
        "max_birth_per_event": 40, "max_prune_natural_per_event": 40,
        "max_candidates_per_update": 2000, "candidate_pool_size": 32,
        "inactivity_source_silence_ticks": 5000,
    }
    base.update(overrides)
    c = cs.with_structural_updates(base)
    c.validate()
    return c


def _init_sd(cfg: A3DConfig, topo, seed: int = 1_000_301) -> dict:
    o = A3DOrganism(cfg, seed=int(seed), topology=topo, condition="weight_only", enable_logging=False)
    sd = o.state_dict()
    o.close_logs()
    return sd


# ------------------------------------------------------------------ config / imports / patch disjointness


def test_config_freezes_patch_disjoint_and_subprocess_clean(small4):
    cfg2 = A3DConfig.from_yaml(str(STEP2_YAML))
    cfg3 = A3DConfig.from_yaml(str(STEP3_YAML))
    cfg4 = A3DConfig.from_yaml(str(STEP4_YAML))
    assert cfg2.config_sha256() == "cd6b0d3423feaa4fc077f7dd20c485d5853404f874f3cf704c0a8a220c804c58"
    assert cfg3.config_sha256() == "57461a97bf5125af639bb275f7566dca59494a196aa3952876963139fe64819b"
    assert cfg4.config_sha256() == STEP4_CONFIG_SHA256 == "844a81c47ad923dab9c9aeaaa7c5b23c4daaf50be0bb66ee221038a7ac1719c5"
    assert cfg4.structural.major_weight_ds_threshold == 0.5
    assert cfg4.runtime.event_log_max_files == 320 and cfg4.runtime.event_log_max_bytes_per_file == 16777216
    assert cfg4.to_dict()["task"] == cfg3.to_dict()["task"]
    assert cfg4.to_dict()["scaffold"] == cfg3.to_dict()["scaffold"]
    assert set(Task3DConfig.__dataclass_fields__.keys()) == set(cfg4.to_dict()["task"].keys())  # Task3DConfig fields unchanged
    assert default_step4_spec_params()["c_A"] == 0

    # Synthetic position patch layout disjointness + size check (pure function, fast, no cached file needed).
    rng = np.random.default_rng(7)
    n = 4000
    pos = rng.uniform(-300.0, 300.0, size=(n, 3)).astype(np.float64)
    reg_idx = np.arange(n) % 6
    # Ensure regions 0, 2, 3 have enough excitatory cells for patches: override phenotype mask via is_exc all True.
    is_exc = np.ones(n, dtype=bool)
    pop = compute_regional_populations(pos, reg_idx, is_exc, 80, 120, 120.0, 1_006_001)
    patches = pop["patch_ids"]
    assert len(patches) == 4 and all(len(p[0]) == 80 and len(p[1]) == 80 for p in patches)
    sets = [set(p[0]) | set(p[1]) for p in patches]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (sets[i] & sets[j]), f"patches {i} and {j} overlap"

    # Real small scaffold patch pairs also pairwise disjoint.
    _, cs_s, topo_s, _ = small4
    pop_s = compute_regional_populations(
        topo_s.positions.numpy(), np.asarray(topo_s.phenotype_cell["region_idx"], dtype=np.int64),
        np.asarray(topo_s.phenotype_cell["is_exc"], dtype=np.float64) > 0.5,
        int(cs_s.task.sensory_cells_per_cue), int(cs_s.task.readout_cells_per_group), float(cs_s.task.min_patch_sep_um), int(cs_s.task.subset_seed),
    )
    ssets = [set(p[0]) | set(p[1]) for p in pop_s["patch_ids"]]
    for i in range(4):
        for j in range(i + 1, 4):
            assert not (ssets[i] & ssets[j])

    fz = verify_repo_freezes()
    assert fz["all_pins_ok"], fz

    code = """
import sys
import ncalive_brain.microcircuit.a3d_curriculum
import ncalive_brain.microcircuit.a3d_step4_analysis
import ncalive_brain.microcircuit.a3d_step4_workers
bad = [m for m in ('ncalive_brain.microcircuit.meta', 'ncalive_brain.microcircuit.ladder', 'ncalive_brain.microcircuit.ladder_run', 'fastapi', 'ncalive_brain.server') if m in sys.modules]
assert not bad, bad
print('S4_IMPORTS_CLEAN')
"""
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-1000:]
    assert "S4_IMPORTS_CLEAN" in out.stdout


def test_default_task_fields_unchanged_and_state_roundtrip(small4):
    _, cs, topo, _ = small4
    mc = build_mc_config(cs, 1000301)
    t = RegionalCurriculumTask(cs.task, mc, topo, stream_seed=1_006_000, contingency_seed=1_006_002)
    legacy_keys = ("trial_index", "t_rel_ticks", "cue", "cue_set", "c_plus", "y_target", "rewarded", "in_cue", "in_reward", "in_ro", "in_anticip", "anticip_active", "task_phase")
    # Expected values from legacy formula (c_plus_stage_override None -> rewarded_cue_in_block).
    for tick in range(0, 6000, 37):
        d = t.trial_info_at_tick(tick)
        trial_idx = tick // int(t.period_ticks)
        c_plus_main = t.rewarded_cue_in_block(trial_idx // max(1, t.block_trials), contingency_seed=t.contingency_seed)
        c_plus_base = int(t.source_localization_c_plus) if t.mode == "source_localization" else int(c_plus_main)
        expected_y = int(d["cue"] == c_plus_base)
        assert d["y_target"] == expected_y
        assert d["c_plus"] == c_plus_base
        assert d["rewarded"] == bool(d["cue"] == c_plus_base)
        for k in legacy_keys:
            assert k in d

    t.c_plus_stage_override = 1
    t.probe_mode_override = "sequence"
    t.seq_cue_set = 3
    t.seq_inter_gap_ms = 5.0
    t.mode = "sequence"
    sd = t.state_dict()
    t2 = t.clone()
    t2.load_state_dict(sd)
    assert t2.c_plus_stage_override == 1 and t2.probe_mode_override == "sequence" and t2.mode == "sequence"
    assert t2.trial_info_at_tick(123) == t.trial_info_at_tick(123)
    # Defaults also load from old state dict missing new keys cleanly.
    sd_old = dict(sd)
    for k in ("c_plus_stage_override", "probe_mode_override", "seq_cue_set", "seq_inter_gap_ms"):
        sd_old.pop(k)
    t3 = t.clone()
    t3.load_state_dict(sd_old)
    assert t3.c_plus_stage_override is None and t3.probe_mode_override is None and t3.seq_cue_set == 3 and t3.seq_inter_gap_ms == 5.0


# ------------------------------------------------------------------ sequence spec details


def test_sequence_windows_marginals_drive_and_overrides(small4):
    _, cs, topo, _ = small4
    mc = build_mc_config(cs, 1000301)
    t = RegionalCurriculumTask(cs.task, mc, topo, stream_seed=1_006_000, contingency_seed=1_006_002, mode="sequence")
    s1s, s1e, s2s, s2e = t.sequence_window_ticks()
    assert (s1s, s1e, s2s, s2e) == (5, 20, 25, 40)
    assert s1e < s2s and s2e <= int(t.ro_start_ticks)

    t.c_plus_stage_override = int(t.rewarded_cue_in_block(0))  # c_plus_seq = 0 expected via default below
    t.c_plus_stage_override = 0
    period = int(t.period_ticks)
    n_trials = 10000
    ys = np.zeros(n_trials, dtype=np.int64)
    c1s = np.zeros(n_trials, dtype=np.int64)
    c2s = np.zeros(n_trials, dtype=np.int64)
    for i in range(n_trials):
        inf = t.trial_info_at_tick(i * period + 1)
        assert inf["mode_used"] == "sequence"
        ys[i] = int(inf["y_target"])
        c1s[i] = int(inf["c1"])
        c2s[i] = int(inf["c2"])
        assert inf["c_plus"] == 0 and inf["cue_set"] == int(t.seq_cue_set)
    assert 0.45 < float(ys.mean()) < 0.55
    for arr in (c1s, c2s):
        for v in (0, 1):
            cond_rate = float(ys[arr == v].mean())
            assert 0.45 < cond_rate < 0.55

    # probe_c_plus_override flips sequence labels and probe_mode_override works without mutating task.mode.
    t.probe_c_plus_override = 1
    y_over = np.array([int(t.trial_info_at_tick(i * period + 1)["y_target"]) for i in range(200)])
    assert np.all(y_over[:200] == (1 - ys[:200]))
    t.probe_c_plus_override = None
    t.probe_mode_override = "cue_response"
    t.cue_set = 0
    inf_c = t.trial_info_at_tick(11)
    assert inf_c["mode_used"] == "cue_response" and t.mode == "sequence"

    # Direct sensory tensor check via prepare_tick on stub engine object (pure tensor return).
    t.probe_mode_override = "sequence"
    t.probe_cue_set_override = None
    t.c_plus_stage_override = 0
    N = t.N
    stub = SimpleNamespace(tick=0, B=1, N=N, device=torch.device("cpu"), dtype=torch.float32, state=SimpleNamespace(m_env=torch.zeros(1)))
    p0 = t.patch_ids[3][0]
    p1 = t.patch_ids[3][1]
    p0_set, p1_set = set(p0), set(p1)
    read_set = set(int(x) for x in np.asarray(t.readout_ids).tolist())

    # Find a tick in c1 window with c1 == 0 and a tick in c2 window with known c1/c2.
    found_c1 = None
    for trial in range(50):
        inf0 = t.trial_info_at_tick(trial * period + 10)
        if inf0["c1"] == 0:
            found_c1 = (trial * period + 10, int(inf0["c1"]), int(inf0["c2"]))
            break
    assert found_c1 is not None
    tick_c1, c1_val, _ = found_c1
    stub.tick = tick_c1
    sens = t.prepare_tick(stub)
    assert sens.shape == (1, N)
    for c in p0:
        assert float(sens[0, int(c)].item()) == float(t.cue_amplitude)
    for c in p1:
        assert float(sens[0, int(c)].item()) == 0.0  # c1 != c2 guaranteed when c1 == 0 patch p1 inactive during c1 window
    _ = (p0_set, p1_set, read_set)

    found_c2 = None
    for trial in range(50):
        inf2 = t.trial_info_at_tick(trial * period + 30)
        if inf2["c1"] != inf2["c2"]:
            found_c2 = (trial * period + 30, int(inf2["c1"]), int(inf2["c2"]))
            break
    assert found_c2 is not None
    tkc, c1_v, c2_v = found_c2
    stub.tick = tkc
    sens2 = t.prepare_tick(stub)
    active_patches = set()
    for ci, vals in ((0, p0), (1, p1)):
        if any(float(sens2[0, int(c)].item()) == float(t.cue_amplitude) for c in vals):
            active_patches.add(ci)
    assert active_patches == {c2_v}, f"expected only c2 patch {c2_v} active in c2 window, got {active_patches}"


# ------------------------------------------------------------------ full 4-arm small life + m_env per-tick exact


def test_episodic_reset_per_tick_menv_matches_pure_schedule_and_reset_counts(small4):
    _, cs, topo, _ = small4
    cfg = _fast_s4_cfg(cs)
    spec = default_step4_spec_params(variant="sequence", c_A=0, stage_trials=4, episode_reset_ticks=240, n_stages=12)
    sd_init = _init_sd(cfg, topo)
    o_m = A3DOrganism.from_state_dict(sd_init, enable_logging=False)
    set_step4_arm(o_m, spec, "episodic_reset")
    ref = compute_curriculum_schedule(o_m.task, spec, 1500)
    m_env_vec = ref["m_env_vec"]
    mism = 0
    for t_i in range(1500):
        o_m.step_ticks(1)
        got = float(o_m.engine.state.m_env[0].item())
        if got != float(m_env_vec[t_i]):
            mism += 1
    exp_reset_at_1500 = expected_episodic_resets(1500, int(spec["episode_reset_ticks"]))
    assert mism == 0, f"actual m_env differed from pure schedule on {mism}/1500 ticks"
    assert int(o_m.n_episodic_resets) == exp_reset_at_1500 and exp_reset_at_1500 > 0
    assert int(o_m.curriculum_stage_index) == min(11, 1499 // (int(spec["stage_trials"]) * int(o_m.task.period_ticks)))
    assert int(o_m.task.phase_origin_tick) == 0 and int(o_m.engine.tick) == 1500
    o_m.close_logs()


def test_4arm_tensor_toggles_and_resume_across_multiple_stages(small4, tmp_path):
    _, cs, topo, _ = small4
    cfg = _fast_s4_cfg(cs)
    spec = default_step4_spec_params(variant="sequence", c_A=0, stage_trials=4, episode_reset_ticks=240, n_stages=12)
    sd_init = _init_sd(cfg, topo)
    T_life = curriculum_total_ticks(spec, 120)
    T_int = int(T_life)

    objs = {}
    base_sa = None
    base_src = None
    for arm in STEP4_ARM_LABELS:
        o = A3DOrganism.from_state_dict(sd_init, enable_logging=False)
        set_step4_arm(o, spec, arm)
        o.step_ticks(T_life)
        sa = o.engine.state.edge_ch[0, :, o.engine.reg.e_idx("s_ampa")].detach().cpu().clone()
        src = o.engine.topo.edge_src.detach().cpu().clone()
        if base_sa is None:
            base_sa, base_src = sa.clone(), src.clone()
        objs[arm] = (o, sa, src)

    assert torch.equal(objs["no_learning"][1], base_sa) and torch.equal(objs["no_learning"][2], base_src)
    assert torch.equal(objs["weight_only"][2], base_src) and not torch.equal(objs["weight_only"][1], base_sa)
    for arm in ("weight_plus_structure", "episodic_reset"):
        o, sa, _ = objs[arm]
        assert int(o.synapses_created_total) > 0 and int(o.synapses_pruned_total) > 0
        assert not torch.equal(sa, base_sa)
    eo = objs["episodic_reset"][0]
    exp_res = expected_episodic_resets(T_int, int(spec["episode_reset_ticks"]))
    assert int(eo.n_episodic_resets) == exp_res and exp_res > 0
    rev_ev = eo.engine.events.query(types=["control"], causes=["episodic_reset_curriculum_control"], limit=0)
    assert len(rev_ev) == int(eo.n_episodic_resets)
    assert all(ev["values"]["brain_state_reset"] is True and ev["values"]["control_only"] is True and ev["values"]["clock_reset"] is False for ev in rev_ev)
    for o, _, _ in objs.values():
        o.close_logs()

    # Bitwise checkpoint resume across >=2 stage transitions on ALL 4 arm labels (controller auto-attached on load).
    for arm in STEP4_ARM_LABELS:
        u = A3DOrganism.from_state_dict(sd_init, enable_logging=False)
        u.rule.recording_enabled = False
        u._record_major_flag = False
        set_step4_arm(u, spec, arm)
        u.rule.recording_enabled = False
        u._record_major_flag = False
        ck_t = 1_020  # mid-trial and mid-stage (stage 2 starts at 960)
        u.step_ticks(ck_t)
        p = tmp_path / f"ck_{arm}.pt"
        u.save_checkpoint(str(p))
        r = A3DOrganism.from_checkpoint(str(p), enable_logging=False)
        r.rule.recording_enabled = False
        r._record_major_flag = False
        assert r.curriculum_controller is not None, "load_state_dict hook must auto-attach Step 4 controller"
        assert r.curriculum_controller.arm_kind == arm
        end_t = 2_600  # crosses boundaries at 1440 (stage 3) and 1920 (stage 4) -> >= 2 stage transitions
        u.step_ticks(end_t - u.tick)
        r.step_ticks(end_t - r.tick)
        rep = u.bitwise_state_report(r)
        assert rep["all_equal"], [k for k, v in rep.items() if not v]
        assert u.curriculum_extra_state == r.curriculum_extra_state
        assert u.curriculum_stage_transitions == r.curriculum_stage_transitions
        u.close_logs()
        r.close_logs()


def test_runtime_resume_re_attaches_step4_controller(small4, tmp_path):
    _, cs, topo, _ = small4
    cfg = _fast_s4_cfg(cs)
    spec = default_step4_spec_params(variant="sequence", c_A=0, stage_trials=4, episode_reset_ticks=240, n_stages=12)
    rt = A3DRuntime(cfg=cfg, seed=1_000_301, speed_ticks_per_sec=5000.0, enable_logging=False, condition="weight_plus_structure")
    try:
        set_step4_arm(rt.organism, spec, "weight_plus_structure")
        rt._refresh_metrics(force=True)
        assert rt.metrics.latest.get("curriculum_phase") == stage_name(0, spec)
        rt._step_chunk(500)
        p = tmp_path / "rt_ck.pt"
        rt.save_checkpoint(str(p))
        assert rt.organism.curriculum_controller is not None
        res = rt.apply_command({"type": "resume_checkpoint", "path": str(p)})
        assert res["ok"] is True
        assert rt.organism.curriculum_controller is not None
        assert rt.organism.curriculum_extra_state.get("step4_curriculum_cfg") is not None
        rt._step_chunk(300)
        assert int(rt.lifetime_step) == 800
    finally:
        rt.close()


# ------------------------------------------------------------------ logging threshold physics invariance & L0/probe overrides


def test_logging_threshold_never_changes_physics(small4, tmp_path):
    _, cs, topo, _ = small4
    cfg = _fast_s4_cfg(cs, major_weight_ds_threshold=0.5)
    cfg_lo = _fast_s4_cfg(cs, major_weight_ds_threshold=0.02)
    sd_hi = _init_sd(cfg, topo)
    sd_lo = _init_sd(cfg_lo, topo)

    a = A3DOrganism.from_state_dict(sd_hi, enable_logging=True, log_dir=tmp_path / "hi")
    b = A3DOrganism.from_state_dict(sd_lo, enable_logging=True, log_dir=tmp_path / "lo")
    a.set_runtime_condition("weight_plus_structure")
    b.set_runtime_condition("weight_plus_structure")
    a.rule.major_weight_ds_threshold = 0.5
    b.rule.major_weight_ds_threshold = 0.02
    a.rule.recording_enabled = True
    b.rule.recording_enabled = True
    a.step_ticks(1200)
    b.step_ticks(1200)
    rep = a.bitwise_state_report(b)
    mism = [k for k, v in rep.items() if not v]
    assert set(mism) == {"major_weight_events_total", "all_equal"}, mism  # ONLY major-event count differs (threshold definition), all physics bitwise equal
    assert int(b.major_weight_events_total) > int(a.major_weight_events_total)
    for o in (a, b):
        assert int(o.logger.records_written_total) == int(o.major_weight_events_total) + int(o.synapses_created_total) + int(o.synapses_pruned_total)
        o.close_logs()


def test_probe_and_l0_overrides_and_branch_scramble_and_runtime_param(small4):
    _, cs, topo, _ = small4
    cfg = _fast_s4_cfg(cs)
    sd = _init_sd(cfg, topo)
    o = A3DOrganism.from_state_dict(sd, enable_logging=False)
    phys0 = _init_phys_state_sha(o.engine.state)
    top0 = topology_arrays_sha256(o.engine.topo)

    st_seq = run_stream_on_frozen_clone(
        o.engine, n_trials=8, stream_seed=777, probe_c_plus_override=0, probe_cue_set_override=3,
        probe_mode_override="sequence",
    )
    assert st_seq["weights_frozen_bitwise_on_stream"] and st_seq["nonfinite_ok"]

    pr = probe_a3d_frozen_clone(
        o.engine, n_trials=10, stream_seed=777, n_fit_trials=10, fit_stream_seed=778,
        probe_c_plus_override=0, probe_cue_set_override=3, probe_mode_override="sequence",
    )
    assert pr["weights_frozen_bitwise"] and pr["canonical_unchanged_all"]
    assert pr["probe_mode_override"] == "sequence"

    eng_l0 = build_engine_from_org_sd(sd, device="cpu")
    eng_l0.plasticity_enabled = False
    eng_l0.rule.set_frozen(True)
    l0 = probe_a3d_l0_ridge(
        eng_l0, n_train_trials=12, n_test_trials=14, train_stream_seed=1_006_000, test_stream_seed=777,
        probe_c_plus_override=0, probe_cue_set_override=3, probe_mode_override="sequence",
    )
    assert l0["weights_frozen_bitwise"] and np.isfinite(l0["primary_target_acc"])
    assert _init_phys_state_sha(o.engine.state) == phys0
    assert topology_arrays_sha256(o.engine.topo) == top0
    o.close_logs()
    # Pure pathway scramble permutation helper test.
    rng = np.random.default_rng(123)
    E = 200
    ec = torch.zeros((1, E, 6), dtype=torch.float32)
    ec[0, :, 0] = torch.arange(E, dtype=torch.float32) + 10.0  # s_ampa distinctive
    ec[0, :, 1] = torch.arange(E, dtype=torch.float32) * 0.5 + 1.0  # s_nmda tied to sa
    ec[0, :, 2] = torch.arange(E, dtype=torch.float32) + 100.0  # s_gaba
    m_sc = np.zeros(E, dtype=bool)
    m_sc[:80] = True
    src_exc = np.zeros(E, dtype=bool)
    src_exc[::2] = True  # 50% exc sources
    before = ec.clone()
    info = permute_pathway_strengths_inplace(ec, m_sc, src_exc, 0, 1, 2, np.random.default_rng(55))
    assert info["n_exc_edges_in_permutation"] == 40 and info["n_inh_edges_in_permutation"] == 40
    # Unselected edges bitwise unchanged.
    unsel = np.where(~m_sc)[0]
    assert torch.equal(ec[0, unsel, :], before[0, unsel, :])
    sel_exc = np.where(m_sc & src_exc)[0]
    sel_inh = np.where(m_sc & ~src_exc)[0]
    # Exc pairs (sa, sn) multiset preserved (joint permutation).
    pairs_before = sorted(zip(before[0, sel_exc, 0].tolist(), before[0, sel_exc, 1].tolist()))
    pairs_after = sorted(zip(ec[0, sel_exc, 0].tolist(), ec[0, sel_exc, 1].tolist()))
    assert pairs_before == pairs_after
    sg_before = sorted(before[0, sel_inh, 2].tolist())
    sg_after = sorted(ec[0, sel_inh, 2].tolist())
    assert sg_before == sg_after

    # Full runtime branch_experiment pathway_scramble with probe_cue_set_override -> ok, canonical weights untouched.
    rt_cfg = _fast_s4_cfg(cs)
    rt = A3DRuntime(cfg=rt_cfg, seed=1_000_301, speed_ticks_per_sec=5000.0, enable_logging=False)
    try:
        ec_rt = rt.organism.engine.state.edge_ch
        sa0 = ec_rt[0, :, rt.organism.engine.reg.e_idx("s_ampa")].detach().clone()
        sg0 = ec_rt[0, :, rt.organism.engine.reg.e_idx("s_gaba")].detach().clone()
        cmd = {
            "type": "branch_experiment", "kind": "pathway_scramble", "name": "b_test",
            "params": {
                "pathway_src_region": 0, "pathway_dst_region": 2, "ticks": 50, "probe": True,
                "n_test_trials": 8, "n_fit_trials": 8, "probe_c_plus_override": 0, "probe_cue_set_override": 1,
                "lesion_seed": 77,
            },
        }
        res = rt.apply_command(cmd)
        assert res["ok"] is True, res
        b = res["result"]
        assert b["ok"] and b["comparison_type"] == "in_silico_model_reliance_only"
        assert b["canonical_topology_unchanged_by_branch"] and b["canonical_clock_never_rolled_back"]
        assert torch.equal(ec_rt[0, :, rt.organism.engine.reg.e_idx("s_ampa")], sa0)
        assert torch.equal(ec_rt[0, :, rt.organism.engine.reg.e_idx("s_gaba")], sg0)
    finally:
        rt.close()


# ------------------------------------------------------------------ CLI lock builder and pure scramble residue


def test_cli_lock_headless_builder(small4, tmp_path):
    from ncalive_brain import cli as cli_mod

    _, cs, topo, _ = small4
    cfg_small = _fast_s4_cfg(cs)
    spec = default_step4_spec_params(variant="sequence", c_A=0, stage_trials=40, episode_reset_ticks=1200, n_stages=12)
    lock_doc = make_curriculum_lock_doc(
        spec, True, cfg_small.config_sha256(), [1_000_301], {"sequence_variant_used": True, "variant": "sequence"},
    )
    yml_p = tmp_path / "small_s4.yaml"
    cfg_small.save_yaml(str(yml_p))
    lock_p = tmp_path / "lock.json"
    lock_p.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")

    rc = cli_mod.main(["headless-a3d", "--config", str(yml_p), "--curriculum-lock", str(lock_p), "--steps", "60", "--print-interval", "60", "--condition", "weight_plus_structure"])
    assert rc == 0
    # Also test resume-lock branch of helper via runtime object directly.
    rt = A3DRuntime(cfg=cfg_small, speed_ticks_per_sec=1000.0, enable_logging=False)
    try:
        cli_mod._apply_a3d_curriculum_lock(rt, str(lock_p), "episodic_reset", False)
        assert rt.organism.curriculum_extra_state.get("step4_arm_kind") == "episodic_reset"
        assert rt.organism.curriculum_stage_name == stage_name(0, spec)
        cli_mod._apply_a3d_curriculum_lock(rt, str(lock_p), None, True)  # resumed=True path calls ensure_step4_controller
        assert rt.organism.curriculum_controller is not None
    finally:
        rt.close()


# ------------------------------------------------------------------ pure formulas and mock schema gates


def test_pure_adaptation_and_sequence_decision_formulas():
    # Alternating labels [0,1]; rates jump from 0 on y1 to 10 on y1 after trial index 8.
    ys = [i % 2 for i in range(40)]
    rates = [10.0 if (y == 1 and i >= 8) else 0.0 for i, y in enumerate(ys)]
    out = trials_to_adapt_from_rates(rates, ys, W=10, threshold_hz=3.0)
    # Brute compute expected first j with diff(j)>=3 and diff(j+1)>=3:
    from ncalive_brain.microcircuit.a3d_step4_analysis import sliding_window_diffs

    ds = sliding_window_diffs(rates, ys, 10)
    exp_j = next((j for j in range(len(rates) - 10) if ds[j] is not None and ds[j + 1] is not None and ds[j] >= 3.0 and ds[j + 1] >= 3.0), None)
    assert exp_j is not None
    assert out["trials_to_adapt"] == exp_j and out["censored"] is False

    z = trials_to_adapt_from_rates([0.0] * 40, ys, W=10, threshold_hz=3.0)
    assert z["censored"] is True and z["trials_to_adapt"] == 40

    l0_ok = [{"primary_target_acc": 0.7} for _ in range(3)]
    l1_two_pos = [{"gain_ro_diff_777": 5.0}, {"gain_ro_diff_777": 3.0}, {"gain_ro_diff_777": -1.0}]
    d_keep = decide_sequence_variant(l0_ok, l1_two_pos)
    assert d_keep["sequence_variant_used"] and d_keep["variant"] == "sequence" and d_keep["n_l1_pos_required"] == 2
    l1_one_pos = [{"gain_ro_diff_777": 5.0}, {"gain_ro_diff_777": -3.0}, {"gain_ro_diff_777": -1.0}]
    assert not decide_sequence_variant(l0_ok, l1_one_pos)["sequence_variant_used"]
    l0_low = [{"primary_target_acc": 0.4} for _ in range(3)]
    assert not decide_sequence_variant(l0_low, l1_two_pos)["sequence_variant_used"]


def _mock_stage_list(spec_params: dict, period: int) -> tuple[list[dict], dict]:
    n_stages = int(spec_params["n_stages"])
    st_trials = int(spec_params["stage_trials"])
    dt = 1.0
    stages = []
    for s in range(n_stages):
        n_loc = st_trials
        ys = [i % 2 for i in range(n_loc)]
        ra = [12.0 if y == 1 else 2.0 for y in ys]
        rr = [14.0 if y == 1 else 3.0 for y in ys]
        st_m = compute_stage_metrics_for_one_stage(
            s, spec_params, period, dt, ra, rr, ys,
            [200] * n_loc, [80] * n_loc, [500] * n_loc, [120] * n_loc,
            15.0, 11.0, 0.6, 1000, 0, 0, 0, 100000.0, True,
        )
        # Controlled behavioral defaults for pass-path mock: last10 > 0 all stages, first10 = 1 -> reversal improves +4.
        st_m["life_o_anticip_last10_diff_hz"] = 5.0
        st_m["life_o_anticip_first10_diff_hz"] = 1.0
        stages.append(st_m)
    per_trial = {
        "n_trials": n_stages * st_trials,
        "o_anticip": [12.0 if i % 2 == 1 else 2.0 for i in range(n_stages * st_trials)],
        "o_ro": [14.0 if i % 2 == 1 else 3.0 for i in range(n_stages * st_trials)],
        "y_target": [i % 2 for i in range(n_stages * st_trials)],
        "active_all": [200] * (n_stages * st_trials),
        "active_ro": [80] * (n_stages * st_trials),
        "erows": [500] * (n_stages * st_trials),
        "plast": [120] * (n_stages * st_trials),
    }
    return stages, per_trial


def _mock_s4_row(arm: str, seed: int, spec: dict, cfg: A3DConfig) -> dict:
    caps = dict(DEFAULT_STRUCTURAL_CAPS)
    period = 120
    T = curriculum_total_ticks(spec, period)
    stages, per_trial = _mock_stage_list(spec, period)
    n_stages = int(spec["n_stages"])
    is_st = arm in ("weight_plus_structure", "episodic_reset")
    exp_rewire = len(expected_rewire_ticks(T, int(cfg.structural.interval_ticks), int(cfg.structural.start_tick)))

    if is_st:
        hist = []
        for t_r in expected_rewire_ticks(T, int(cfg.structural.interval_ticks), int(cfg.structural.start_tick)):
            hist.append(
                {
                    "tick": int(t_r), "E_before": 1000, "E_after": 1000, "n_born": 1, "n_pruned": 1,
                    "n_pruned_natural": 1, "n_pruned_budget": 0, "n_pruned_invariant": 0,
                    "born_candidates_accepted_pre_budget": 1, "same_event_birth_budget_cancelled": 0,
                    "candidates_evaluated": 64,
                    "born_by_cause": {"create_local_activity": 1, "create_long_range_projection": 0},
                    "pruned_by_cause": {c: (1 if c == "prune_weak_strength" else 0) for c in PRUNE_CAUSES},
                    "total_wiring_length_um": 100000.0, "max_in_deg": 20, "max_out_deg": 20,
                    "accounting_identity_ok": True, "removed_minus_added_net_check": True,
                    "post_event_invariants_ok": True, "post_event_checks": {"no_duplicates": True},
                    "synapses_revision": len(hist) + 1, "topology_changed": True, "explicit_bulk_materializations_cum": len(hist) + 1,
                }
            )
        bc_tot = {"create_local_activity": exp_rewire, "create_long_range_projection": 0}
        pc_tot = {c: (exp_rewire if c == "prune_weak_strength" else 0) for c in PRUNE_CAUSES}
        n_cr, n_pr = exp_rewire, exp_rewire
    else:
        hist = []
        bc_tot = {c: 0 for c in BIRTH_CAUSES}
        pc_tot = {c: 0 for c in PRUNE_CAUSES}
        n_cr, n_pr = 0, 0

    is_nl = arm == "no_learning"
    expected_resets = expected_episodic_resets(T, int(spec["episode_reset_ticks"]))
    n_resets = int(expected_resets if arm == "episodic_reset" else 0)
    rec_written = int((50 if arm == "weight_only" else (100 if is_st else 0)) + n_cr + n_pr)

    stage_probes = []
    a_ro_base = {"no_learning": 0.0, "weight_only": 5.0, "weight_plus_structure": 6.0, "episodic_reset": 4.0}[arm]

    def add_sp(mapping: str, s_i: int, ro_val: float) -> None:
        sp_d = {k: 1.0 for k in STREAM_PROBE_NUMERIC_KEYS}
        sp_d.update(
            {
                "stage_index": int(s_i), "stage_end_tick": int((s_i + 1) * stages[0]["ticks"]), "mapping": mapping, "mapping_variant": None,
                "o_ro_diff_hz": float(ro_val), "o_anticip_diff_hz": float(ro_val),
                "nonfinite_ok": True, "weights_frozen_bitwise": True, "canonical_unchanged_all": True,
            }
        )
        stage_probes.append(sp_d)

    for s_i in range(n_stages):
        if is_nl:
            a_ro_val = 0.3
        elif s_i % 6 == 0:
            a_ro_val = a_ro_base + 2.0
        elif s_i % 6 == 1:
            a_ro_val = a_ro_base - 4.0
        else:
            a_ro_val = a_ro_base
        add_sp("A_orig", s_i, a_ro_val)
        add_sp("B_map", s_i, a_ro_base + 1.0)
    for s_i in altA_probe_stage_indices(spec):
        add_sp("altA_map", s_i, a_ro_base + 0.5)
    for s_i in assoc3rd_probe_stage_indices(spec):
        add_sp("seq_or_route", s_i, a_ro_base + 0.2)

    ridge_probes = []
    for s_i, mname in ((0, "A_orig"), (n_stages - 1, "A_orig"), (n_stages - 1, "B_map"), (n_stages - 1, "seq_or_route")):
        ridge_probes.append(
            {
                "stage_index": int(s_i), "stage_end_tick": int((s_i + 1) * stages[0]["ticks"]), "mapping": mname, "mapping_variant": None,
                "o_anticip_diff_hz": a_ro_base + 1.0, "o_ro_diff_hz": a_ro_base + 1.0, "o_postcue_diff_hz": a_ro_base,
                "ridge_acc": 0.8, "ridge_ci95_low": 0.7, "mean_e_rate_hz": 12.0, "mean_o_ro_rate_hz": 10.0, "s_ampa_mean": 0.6,
                "nonfinite_ok": True, "weights_frozen_bitwise": True, "canonical_unchanged_all": True,
                "ind_o_anticip_diff_hz": (a_ro_base if s_i == n_stages - 1 and mname == "A_orig" else None),
                "ind_o_ro_diff_hz": None, "ind_ridge_accuracy": None,
            }
        )

    derived = compute_step4_derived_metrics(stages, stage_probes, n_cr, n_pr, T, spec)

    h64 = lambda tag: __import__("hashlib").sha256(f"{tag}_{seed}".encode()).hexdigest()
    life = {
        "tick_start": 0, "lifetime_step_start": 0, "lifetime_step_end": T, "ticks_stepped_total": T, "expected_T_ticks": T,
        "lifetime_monotonic": True, "n_episodic_resets": n_resets, "diverged": False, "nonfinite_ok": True,
        "curriculum_stage_transitions": n_stages - 1, "curriculum_stage_index": n_stages - 1, "curriculum_stage_name": stage_name(n_stages - 1, spec),
        "modulator_gain_is_one_all_checks": True, "reset_events_flagged_control_only_all": True,
        "all_window_invariants_ok": True, "windows": [{"start_tick": s["start_tick"], "end_tick": s["end_tick"], "invariants_ok": True} for s in stages],
        "mean_e_rate_overall": 12.0, "explicit_bulk_materializations_delta": (exp_rewire if is_st else 0),
        "spatial_index_rebuild_count": 1, "dense_all_edge_passes_delta": 0,
    }
    env = {
        "rule_class": "InstrumentedMechanisticRule", "rule_parameters_count": 0, "K_latent": 0, "mechanisms_all_false": True,
        "bptt_horizon_ms": 0.0, "major_weight_ds_threshold_used": 0.5, "spatial_index_rebuild_count": 1, "dense_all_edge_passes_delta": 0,
        "phase_origin_tick_end": 0, "stream_seed_unchanged": True, "contingency_seed_unchanged": True,
        "m_env_per_tick_sha256": h64("menv"), "trial_schedule_sha256": h64("tr"), "schedule_shas_match_parent_expected": True,
        "rng_bg_state_sha_end": h64("bg"), "initial_physics_sha256": h64("initp"), "init_s_ampa_sha256": h64("sa0"),
        "topology_sha256_initial": "topo_init", "topology_sha256_end": "topo_end" if is_st else "topo_init",
        "topology_unchanged": not is_st, "synapses_revision_delta": (exp_rewire if is_st else 0),
    }
    weights = {
        "s_ampa_unchanged_bitwise": is_nl, "s_nmda_unchanged_bitwise": is_nl, "s_gaba_unchanged_bitwise": is_nl,
        "s_ampa_changed_bitwise": not is_nl, "s_ampa_n_changed": (0 if is_nl else 50),
        "edge_src_unchanged_bitwise": not is_st, "edge_dst_unchanged_bitwise": not is_st,
        "edge_delay_unchanged_bitwise": not is_st, "edge_len_unchanged_bitwise": not is_st,
    }
    structure = {
        "E_init": 1000, "E_end": 1000, "synapses_created_total": int(n_cr), "synapses_pruned_total": int(n_pr),
        "born_by_cause_total": bc_tot, "pruned_by_cause_total": pc_tot, "n_structural_ticks_invoked": len(hist),
        "expected_n_structural_ticks_invoked": exp_rewire, "len_structural_event_history": len(hist),
        "history_entries_dropped_total": 0, "all_post_event_invariants_ok_cum": True, "structural_history": hist,
    }
    logging = {
        "logger_enabled": True, "logger_records_written_total": rec_written, "logger_segments_dropped_total": 0,
        "logger_records_dropped_oldest_total": 0, "logger_newline_count": rec_written, "logger_n_retained_files": 1,
        "logger_max_files": int(cfg.runtime.event_log_max_files), "logger_max_bytes_per_file": int(cfg.runtime.event_log_max_bytes_per_file),
        "logger_total_retained_bytes": 10000, "logger_accounting_identity_ok": True,
        "logger_newline_accounting_exact": True, "logger_retained_file_cap_ok": True, "logger_byte_cap_bound_ok": True,
    }
    if is_st:
        resume = {"applicable": True, "all_bitwise_and_extra_equal": True, "case1": {"passed": True}, "case2": {"passed": True}}
    else:
        resume = {"applicable": False, "skipped_ok": True, "all_bitwise_and_extra_equal": True}

    snap_stages = sorted({0, 5, n_stages - 1}) if n_stages == 12 else sorted({0, n_stages // 2, n_stages - 1})
    snap_idx = [
        {"arm_label": arm, "seed": int(seed), "stage_index": int(ss), "tick": int((ss + 1) * stages[0]["ticks"]), "path": f"/tmp/mock_{arm}_{seed}_{ss}.pt", "file_sha256": "0" * 64}
        for ss in snap_stages
    ]
    # Ensure snap count == 3 distinct stage entries required by meta check: official uses (0,5,11) explicit.
    if n_stages == 12:
        snap_idx = [
            {"arm_label": arm, "seed": int(seed), "stage_index": int(ss), "tick": int((ss + 1) * stages[0]["ticks"]), "path": f"/tmp/mock_{arm}_{seed}_{ss}.pt", "file_sha256": "0" * 64}
            for ss in (0, 5, 11)
        ]

    return {
        "kind": "mock_s4_row", "role": "main", "smoke_mode": False, "arm_label": arm,
        "runtime_toggles_condition": ("weight_plus_structure" if arm == "episodic_reset" else arm), "condition": arm,
        "seed": int(seed), "organism_seed": int(seed), "code_version": "mock_s4_commit", "config_sha256": cfg.config_sha256(),
        "a3d_config_dict": cfg.to_dict(), "structural_cfg": dict(cfg.structural.__dict__), "structural_caps": caps,
        "spec_params": dict(spec), "curriculum_spec_sha256": curriculum_spec_sha256(spec), "sequence_variant_used": spec["variant"] == "sequence",
        "expected_T_ticks": int(T), "task_period_ticks": 120, "life": life, "env": env, "weights": weights,
        "structure": structure, "rng": {"rng_struct_unchanged": not is_st}, "stages": stages,
        "stage_probes": stage_probes, "ridge_probes": ridge_probes, "derived": derived, "per_trial": per_trial,
        "snapshot_index": snap_idx, "reset_eventbus_count": n_resets, "positions_unchanged_bitwise": True,
        "canonical_physics_unchanged_by_probes": True, "probe_bare_engine_untouched_all": True,
        "resume_audit": resume, "logging": logging, "r1_structural_birth_admission_used_as_evidence": False,
    }


def test_mock_row_mechanical_gate_behavioral_and_assembly_all_pass_and_corruptions():
    cfg = A3DConfig.from_yaml(str(STEP4_YAML))
    spec = default_step4_spec_params(variant="sequence", c_A=0, stage_trials=40, episode_reset_ticks=1200, n_stages=12)
    seeds = [int(s) for s in A3D_LIFE_SEEDS]

    # Sanity on locked default constants.
    assert expected_stream_probes_count(spec) == 33
    assert assoc3rd_probe_stage_indices(spec) == [0, 4, 5, 6, 11]
    assert altA_probe_stage_indices(spec) == [3, 4, 9, 10]
    assert revA_probe_stage_indices(spec) == [1, 7]
    assert rev_calib_stage_indices(spec) == [0, 1, 6, 7]
    assert expected_episodic_resets(57600, 1200) == 47
    assert len(expected_rewire_ticks(57600, 1000, 2000)) == 56
    assert curriculum_total_ticks(spec, 120) == 57600

    main_rows = [_mock_s4_row(a, s, spec, cfg) for s in seeds for a in STEP4_ARM_LABELS]
    for r in main_rows:
        chk = row_mechanical_checks_step4(r)
        assert all(chk.values()), (r["arm_label"], [k for k, v in chk.items() if not v])

    beh = eval_step4_behavioral_gate(main_rows, spec)
    assert beh["step4_behavioral_gate_pass"], beh["failed_checks"]

    # A3b: NOT requiring wps > wo, online last10 positivity, zero forgetting, or altA retention;
    # original A3.8 online last10 diagnostics still recorded in details as NOT gated.
    mr_mixed = copy.deepcopy(main_rows)
    for r in mr_mixed:
        if r["arm_label"] == "weight_plus_structure":
            for st in r["stages"]:
                st["life_o_anticip_last10_diff_hz"] = -80.0
                st["life_o_anticip_first10_diff_hz"] = 20.0
            for p in r["stage_probes"]:
                if p["mapping"] == "altA_map" or (p["mapping"] == "B_map" and int(p["stage_index"]) >= 9):
                    p["o_ro_diff_hz"] = -80.0 if p["mapping"] == "altA_map" else 0.0
    beh_mixed = eval_step4_behavioral_gate(mr_mixed, spec)
    assert beh_mixed["step4_behavioral_gate_pass"], beh_mixed["failed_checks"]
    assert beh_mixed["details"]["original_A3_8_online_last10_diagnostic_NOT_gated"]["original_A3_8_repeated_late_window_check_would_be"] is False
    assert beh_mixed["details"]["original_A3_8_online_last10_diagnostic_NOT_gated"]["original_A3_8_reversal_check_would_be"] is False

    # Behavioral failures triggered when each A3b criterion broken individually (exact failed_checks identity).
    mr_b1 = copy.deepcopy(main_rows)
    mr_b1[0]["life"]["mean_e_rate_overall"] = 80.0
    b1 = eval_step4_behavioral_gate(mr_b1, spec)
    assert b1["failed_checks"] == ["behav_stability_overall_e_rate_bounds_all_rows"]

    mr_b2 = copy.deepcopy(main_rows)
    for r in mr_b2:
        if r["arm_label"] == "weight_only":
            for p in r["stage_probes"]:
                if p["mapping"] == "A_orig" and int(p["stage_index"]) == 0:
                    p["o_ro_diff_hz"] = -10.0
    b2 = eval_step4_behavioral_gate(mr_b2, spec)
    assert b2["failed_checks"] == ["behav_stage1_A_stream_learning_vs_no_learning_both_learners"]

    mr_b3 = copy.deepcopy(main_rows)
    for r in mr_b3:
        if r["arm_label"] == "weight_plus_structure":
            for p in r["stage_probes"]:
                if p["mapping"] == "A_orig" and int(p["stage_index"]) not in (0, 1, 6, 7):
                    p["o_ro_diff_hz"] = -2.0
    b3 = eval_step4_behavioral_gate(mr_b3, spec)
    assert b3["failed_checks"] == ["behav_persistent_A_mapping_frozen_probes"]

    b4_cases = [
        ("rev_did", lambda m, s: m == "A_orig" and s in (1, 7), 16.0),
        ("B_map", lambda m, s: m == "B_map" and s == 2, -20.0),
        ("seq_or_route", lambda m, s: m == "seq_or_route" and s == 11, -20.0),
    ]
    for tag, pred, val in b4_cases:
        mr_b4 = copy.deepcopy(main_rows)
        for r in mr_b4:
            if r["arm_label"] == "weight_plus_structure":
                for p in r["stage_probes"]:
                    if pred(p["mapping"], int(p["stage_index"])):
                        p["o_ro_diff_hz"] = val
        b4 = eval_step4_behavioral_gate(mr_b4, spec)
        assert b4["failed_checks"] == ["behav_frozen_reversal_B_and_routing_adaptation_vs_no_learning"], (tag, b4["failed_checks"])

    # Assemble full summary with mock calib/lock/viewer/run_meta.
    lock_doc = make_curriculum_lock_doc(spec, True, cfg.config_sha256(), seeds, decide_sequence_variant([{"primary_target_acc": 0.7}] * 3, [{"gain_ro_diff_777": 4.0}] * 3), calib_life_sanity={"logger_zero_drop_calib_ok": True})
    calib_doc = {
        "seeds_used": [1000101, 1000102, 1000103],
        "l0_records": [{"primary_target_acc": 0.7}] * 3, "l1_records": [{"gain_ro_diff_777": 4.0}] * 3,
        "summary_manifests": [], "calib_controls_all_ok": True,
    }
    viewer_block = {"all_passed": True, "is_official": True, "checks": [{"name": "v", "passed": True}]}
    run_meta = {
        "smoke_mode": False, "is_official": True, "expected_seeds": seeds, "period_ticks": 120,
        "pool_code_versions": ["mock_s4_commit"], "git_head_at_pool": "mock_s4_commit", "clean_working_tree_at_pool": True,
        "yaml_config_sha256_actual": cfg.config_sha256(), "curriculum_spec_sha256": curriculum_spec_sha256(spec),
        "r1_admission_evidence_flag_false": True, "raw_jsonl_sha256": "0" * 64, "pool_wall_time_sec": 100.0,
    }
    doc = assemble_step4_summary(main_rows, viewer_block, run_meta, calib_doc, lock_doc, True, "mock_assembly_cv", True)
    assert doc["step4_mechanical_gate_pass"] and doc["step4_behavioral_gate_pass"] and doc["step4_advance_gate_pass"], doc["step4_advance_gate_failed_checks"]
    assert doc["step4_advance_gate_failed_checks"] == []
    assert doc["manifests_all_valid"] and not doc["manifest_validation_errors"]
    for m in doc["summary_manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(doc) is None
    assert len(doc["snapshot_index"]) == 72
    assert all("per_trial" not in rv for rv in doc["row_compact_records"])
    assert len(doc["condition_summaries"]["weight_plus_structure"]["stage_means"]) == 12
    assert len([k for k in doc["paired_contrasts_descriptive"] if isinstance(doc["paired_contrasts_descriptive"][k], dict)]) == 5

    # Mechanical corruptions each fail mechanical gate.
    def _gate_on(rows_mod, meta_over=None):
        mt = {
            "expected_seeds": seeds, "arm_labels": list(STEP4_ARM_LABELS), "expected_cfg_sha": cfg.config_sha256(),
            "curriculum_spec_sha256_expected": curriculum_spec_sha256(spec), "sequence_variant_used_expected": True,
            "expected_T_ticks": 57600, "is_official": True, "pool_code_versions": ["mock_s4_commit"],
            "git_head_at_pool": "mock_s4_commit", "clean_working_tree_at_pool": True, "smoke_mode": False,
            "snapshot_index_flat": [e for r in rows_mod for e in r.get("snapshot_index", [])], "snapshots_verified_at_assemble": True,
            "curriculum_lock_verified": True, "sequence_decision_rule_verified": True, "calib_artifact_clean_and_valid": True,
            "viewer_pass": True, "r1_admission_evidence_flag_false": True, "freeze_all_pins_ok": True,
            "manifests_valid": True, "contains_forbidden_is_none": True,
        }
        if meta_over:
            mt.update(meta_over)
        return eval_step4_mechanical_gate(rows_mod, mt)

    assert _gate_on(main_rows)["step4_mechanical_gate_pass"]
    corrs = []
    m1 = copy.deepcopy(main_rows)
    m1.pop(0)
    corrs.append(m1)
    m2 = copy.deepcopy(main_rows)
    next(r for r in m2 if r["arm_label"] == "no_learning")["weights"]["s_ampa_unchanged_bitwise"] = False
    corrs.append(m2)
    m3 = copy.deepcopy(main_rows)
    next(r for r in m3 if r["arm_label"] == "episodic_reset")["life"]["n_episodic_resets"] = 0
    corrs.append(m3)
    m4 = copy.deepcopy(main_rows)
    m4[0]["logging"]["logger_segments_dropped_total"] = 1
    corrs.append(m4)
    m5 = copy.deepcopy(main_rows)
    next(r for r in m5 if r["arm_label"] == "weight_plus_structure")["resume_audit"]["all_bitwise_and_extra_equal"] = False
    corrs.append(m5)
    m6 = copy.deepcopy(main_rows)
    m6[0]["code_version"] = "other_commit"
    corrs.append(m6)
    m7 = copy.deepcopy(main_rows)
    next(r for r in m7 if r["condition"] == "weight_only")["env"]["m_env_per_tick_sha256"] = "f" * 64
    corrs.append(m7)
    for idx, mc_rows in enumerate(corrs):
        g = _gate_on(mc_rows)
        assert not g["step4_mechanical_gate_pass"], f"corruption {idx} unexpectedly passed mechanical gate"


# ------------------------------------------------------------------ official artifact integrity (post-assemble)


def test_step4_official_artifact_integrity():
    p = ROOT / "docs/data/mc_a3d_step4_curriculum.json"
    assert p.exists(), "committed Step 4 official artifact must exist"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["is_official"] is True
    assert doc["step4_advance_gate_pass"] is True
    assert doc["step4_advance_gate_failed_checks"] == []
    assert all(doc["step4_advance_gate_checks"].values())
    assert doc["step4_per_row_check_failures"] == {}
    assert doc["step4_gate_requires_zero_forgetting_or_wps_superiority"] is False
    assert doc["r1_structural_birth_admission_used_as_evidence"] is False
    assert doc["e_experiments_run"] == 0
    assert doc["viewer_curriculum"]["all_passed"] is True
    assert doc["manifests_all_valid"] is True and doc["freeze_all_pins_ok"] is True
    for m in doc["summary_manifests"]:
        validate_manifest(m)
    assert _contains_forbidden(doc) is None
    assert verify_repo_freezes()["all_pins_ok"] is True


def test_part_assemble_cli_wrapper_sha_and_immutability(tmp_path, monkeypatch):
    import argparse
    import importlib.util
    from ncalive_brain.microcircuit.a3d_hashes import sha256_file

    spec_loader = importlib.util.spec_from_file_location("run_mc_a3d_step4_mod", str(ROOT / "scripts/run_mc_a3d_step4.py"))
    mod = importlib.util.module_from_spec(spec_loader)
    spec_loader.loader.exec_module(mod)

    cfg = A3DConfig.from_yaml(str(STEP4_YAML))
    spec = default_step4_spec_params(variant="sequence", c_A=0)
    seeds = [int(s) for s in A3D_LIFE_SEEDS]
    rows = [_mock_s4_row(a, s, spec, cfg) for s in seeds for a in STEP4_ARM_LABELS]

    # Write real fake snapshot files and patch snapshot_index to exact paths + sha.
    for r in rows:
        for e in r["snapshot_index"]:
            fp = tmp_path / f"ck_{e['arm_label']}_{e['seed']}_{e['stage_index']}.pt"
            fp.write_bytes(f"mock_ckpt_{fp.name}".encode())
            e["path"] = str(fp)
            e["file_sha256"] = sha256_file(fp)

    raw_p = tmp_path / "raw.jsonl"
    raw_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    lock_doc = make_curriculum_lock_doc(spec, True, cfg.config_sha256(), seeds, decide_sequence_variant([{"primary_target_acc": 0.7}] * 3, [{"gain_ro_diff_777": 4.0}] * 3))
    lock_p = tmp_path / "lock.json"
    calib_p = tmp_path / "calib.json"
    yml_p = tmp_path / "cfg.yaml"
    cfg.save_yaml(str(yml_p))
    calib_doc = {
        "seeds_used": [1000101, 1000102, 1000103],
        "l0_records": [{"primary_target_acc": 0.7}] * 3, "l1_records": [{"gain_ro_diff_777": 4.0}] * 3,
        "summary_manifests": [], "calib_controls_all_ok": True,
    }
    lock_p.write_text(json.dumps(lock_doc), encoding="utf-8")
    calib_p.write_text(json.dumps(calib_doc), encoding="utf-8")
    viewer_p = tmp_path / "viewer.json"
    viewer_p.write_text(json.dumps({"all_passed": True, "is_official": True, "checks": [{"name": "v", "passed": True}]}), encoding="utf-8")

    monkeypatch.setattr(mod, "LOCK_JSON", lock_p)
    monkeypatch.setattr(mod, "SEQ_CALIB_JSON", calib_p)
    monkeypatch.setattr(mod, "STEP4_YAML", yml_p)
    monkeypatch.setattr(mod, "REV_CALIB_JSON", tmp_path / "absent_rev_calib.json")
    monkeypatch.setattr(mod, "ATTEMPT1_SUMMARY_JSON", tmp_path / "absent_attempt1_summary.json")
    out_off = tmp_path / "official_out.json"
    monkeypatch.setattr(mod, "OFFICIAL_JSON", out_off)

    part_done = {
        "smoke_mode": False, "is_official": True, "raw_jsonl_path": str(raw_p), "raw_jsonl_sha256": sha256_file(raw_p),
        "raw_row_count": len(rows), "expected_seeds": seeds, "pool_code_versions": ["mock_s4_commit"],
        "git_head_at_pool": "mock_s4_commit", "clean_working_tree_at_pool": True,
        "yaml_config_sha256_actual": cfg.config_sha256(), "period_ticks": 120,
        "input_json_sha256": {"lock": sha256_file(lock_p), "seq_calib": sha256_file(calib_p), "yaml": sha256_file(yml_p)},
    }
    pd_p = tmp_path / "part_done.json"
    pd_p.write_text(json.dumps(part_done), encoding="utf-8")

    args = argparse.Namespace(
        part_done=str(pd_p), viewer_json=str(viewer_p), out_json=str(out_off), replace_pre_official=False,
    )
    doc = mod.part_assemble(args)
    assert out_off.exists() and doc["is_official"] and doc["step4_advance_gate_pass"]
    # Second call must refuse overwrite of immutable official output.
    with pytest.raises(SystemExit):
        mod.part_assemble(args)
    # Raw tamper must be detected before writing anything.
    out_off.unlink()
    with open(raw_p, "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(SystemExit):
        mod.part_assemble(args)
    assert not out_off.exists()


# ------------------------------------------------------------------ A3b logger inner-flush & rev-calib pairing


def test_logger_inner_flush_tight_segments_and_resume(tmp_path):
    recs = [{"event_type": "weight_change", "i": i, "pad": "x" * 60} for i in range(20000)]
    max_line = max(len(json.dumps(r, separators=(",", ":"), ensure_ascii=False)) + 1 for r in recs)
    mb = 65536
    d1 = tmp_path / "caseA"
    lg = RotatingJsonlLogger(d1, prefix="ev", max_bytes_per_file=mb, max_files=5, flush_record_threshold=100000)
    lg.write_records(recs)
    lg.close()
    assert lg._file is None
    paths = lg.retained_paths()
    assert len(paths) == 5
    sizes = [p.stat().st_size for p in paths]
    # Every non-active segment rotated because bytes_in_segment >= max_bytes, with overshoot < one inner-flush chunk.
    for sz in sizes[:-1]:
        assert mb <= sz <= mb + 65536 + max_line, sz
    assert sizes[-1] <= mb + 65536 + max_line
    idxs = [int(p.name[len("ev.") : -len(".jsonl")]) for p in paths]
    assert idxs == list(range(idxs[0], idxs[-1] + 1))
    assert idxs[-1] == lg.segment_index
    assert lg.segments_dropped_total == (lg.segment_index + 1 - len(paths))
    assert lg.segments_dropped_total > 0
    nl_retained = sum(p.read_bytes().count(b"\n") for p in paths)
    assert nl_retained + lg.records_dropped_oldest_total == lg.records_written_total == 20000
    for p in paths:
        raw_b = p.read_bytes()
        assert raw_b.endswith(b"\n")
        for line in raw_b.splitlines():
            json.loads(line.decode("utf-8"))
    # Nominal byte cap + bounded inner-flush overshoot per retained file.
    assert lg.total_retained_bytes() <= 5 * (mb + 65536 + max_line)

    # Same-directory checkpoint resume appends without truncating and preserves exact newline conservation.
    d2 = tmp_path / "caseB"
    lg2 = RotatingJsonlLogger(d2, prefix="ev", max_bytes_per_file=32768, max_files=4, flush_record_threshold=64)
    lg2.write_records([{"k": i} for i in range(2000)])
    sd = lg2.state_dict()
    lg2.close()

    lg3 = RotatingJsonlLogger(d2, prefix="ev", max_bytes_per_file=32768, max_files=4, flush_record_threshold=64, resume_existing=True)
    lg3.load_state_dict(sd)
    assert lg3.records_written_total == sd["records_written_total"] == 2000
    lg3.write_records([{"k": 10000 + i} for i in range(3000)])
    lg3.close()
    p3 = lg3.retained_paths()
    assert len(p3) <= 4
    assert json.loads(p3[0].read_text(encoding="utf-8").splitlines()[0])["k"] == 0
    assert sum(p.read_bytes().count(b"\n") for p in p3) + lg3.records_dropped_oldest_total == lg3.records_written_total == 5000


def test_summarize_rev_calib_rows_pairing_and_integrity():
    spec = default_step4_spec_params(variant="fallback_routing", c_A=0)
    assert spec["variant"] == "fallback_routing"
    st = revA_probe_stage_indices(spec)
    cal_st = rev_calib_stage_indices(spec)
    assert cal_st == [0, 1, 6, 7]
    cal = [1000101, 1000102]
    raw = []
    # wps A_orig: high at pre-reversal (0, 6), drops at post-reversal (1, 7) by (8 + seed_off + s_i/7).
    # nl A_orig: flat 0.3 everywhere -> drop_nl = 0.
    for s in cal:
        s_off = s - cal[0]
        for arm in ("weight_plus_structure", "no_learning"):
            ps = {}
            for c_i in cal_st:
                if arm == "no_learning":
                    ro = 0.3
                else:
                    ro = (12.0 + s_off) if c_i in (0, 6) else (4.0 - s_off - 0.5 * (c_i // 7))
                ps[str(c_i)] = {
                    "A_orig_o_ro_diff_hz": ro,
                    "A_orig_o_ant_diff_hz": ro,
                    "weights_frozen_bitwise": True,
                    "probe_engine_untouched": True,
                    "nonfinite_ok": True,
                    "life_nonfinite_ok": True,
                }
            raw.append({"seed": s, "arm_label": arm, "per_stage": ps, "lifetime_step_end": 38400, "max_target_tick": 38400})
    shuffled = [raw[3], raw[1], raw[2], raw[0]]
    per_seed, summ = summarize_rev_calib_rows(shuffled, cal, spec)
    assert [r["seed"] for r in per_seed] == cal
    assert summ["n_calib_seeds_reversal_drop_all_positive"] == 2
    assert summ["all_calib_seeds_reversal_drop_positive"] is True
    assert summ["mean_reversal_drop_positive_at_both_stages"] is True
    assert summ["probe_integrity_all_ok"] is True
    # seed0 drops: s1: 12-4=8, s7: 12-3.5=8.5; seed1: s1: 13-3=10, s7: 13-2.5=10.5 -> means [9.0, 9.5].
    assert summ["mean_reversal_drop_vs_nl_by_stage"] == {str(st[0]): 9.0, str(st[1]): 9.5}
    assert per_seed[0]["reversal_drop_vs_nl_by_stage"] == {str(st[0]): 8.0, str(st[1]): 8.5}
    assert per_seed[1]["reversal_drop_vs_nl_by_stage"] == {str(st[0]): 10.0, str(st[1]): 10.5}

    bad_int = copy.deepcopy(raw)
    bad_int[0]["per_stage"][str(cal_st[0])]["weights_frozen_bitwise"] = False
    _, s_bad = summarize_rev_calib_rows(bad_int, cal, spec)
    assert s_bad["probe_integrity_all_ok"] is False

    bad_T = copy.deepcopy(raw)
    bad_T[1]["lifetime_step_end"] = 38399
    _, s_bad2 = summarize_rev_calib_rows(bad_T, cal, spec)
    assert s_bad2["probe_integrity_all_ok"] is False

    with pytest.raises(ValueError):
        summarize_rev_calib_rows(raw[:3], cal, spec)


def test_probe_c_plus_override_is_pure_label_mirror_guard(small4):
    # Locks the exact mathematical fact behind A3c: probe_c_plus_override flips ONLY y_target
    # labels on identical sensory/m_env trajectories, so mirrored probes are exact negatives of
    # o_ro_diff/o_anticip_diff and must NEVER be treated as independent evidence.
    _, cs, topo, _ = small4
    sd = _init_sd(cs, topo, seed=1000101)
    eng = build_engine_from_org_sd(sd, device="cpu")
    eng.plasticity_enabled = False
    eng.rule.set_frozen(True)
    p0 = run_stream_on_frozen_clone(
        eng, n_trials=6, stream_seed=777, probe_c_plus_override=0, probe_cue_set_override=0,
        phase_origin_tick=None, probe_mode_override="cue_response",
    )
    p1 = run_stream_on_frozen_clone(
        eng, n_trials=6, stream_seed=777, probe_c_plus_override=1, probe_cue_set_override=0,
        phase_origin_tick=None, probe_mode_override="cue_response",
    )
    assert abs(float(p0["o_ro_diff_hz"]) + float(p1["o_ro_diff_hz"])) < 1e-8
    assert abs(float(p0["o_anticip_diff_hz"]) + float(p1["o_anticip_diff_hz"])) < 1e-8
    assert abs(float(p0["mean_o_ro_rate_hz"]) - float(p1["mean_o_ro_rate_hz"])) < 1e-6
    assert np.array_equal(np.asarray(p0["y_target"]), 1 - np.asarray(p1["y_target"]))


def test_config_leaf_diff_and_snapshot_tensor_sha_helpers(tmp_path):
    d0 = {"runtime": {"event_log_max_files": 96, "major": 0.5}, "task": {"period_ms": 120.0}}
    d1 = {"runtime": {"event_log_max_files": 320, "major": 0.5}, "task": {"period_ms": 120.0}}
    assert config_leaf_diff_paths(d0, d1) == ["runtime.event_log_max_files"]
    d2 = {"runtime": {"event_log_max_files": 320}, "task": {"period_ms": 121.0}}
    assert "task.period_ms" in config_leaf_diff_paths(d0, d2)

    cfg_small = scale_a3d_scaffold_size(A3DConfig.from_yaml(str(STEP4_YAML)), 400)
    from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d as _bs3
    topo_s, _ = _bs3(cfg_small, build_mc_config(cfg_small, int(cfg_small.scaffold.scaffold_seed)))
    o = A3DOrganism(cfg_small, seed=1000301, topology=topo_s, condition="weight_only", enable_logging=False)
    sd = o.state_dict()
    o.close_logs()
    from ncalive_brain.checkpoint import save_checkpoint_file as _scf, load_checkpoint_file as _lcf
    p1 = tmp_path / "a.pt"
    p2 = tmp_path / "b.pt"
    _scf(sd, str(p1))
    _scf(sd, str(p2))
    s1 = snapshot_physics_tensor_sha256(_lcf(str(p1), map_location="cpu"))
    s2 = snapshot_physics_tensor_sha256(_lcf(str(p2), map_location="cpu"))
    assert s1 == s2 and len(s1) == 64
    sd_mod = _lcf(str(p1), map_location="cpu")
    sd_mod["engine_sd"]["state"]["cell_ch"][0, 0, 0] = sd_mod["engine_sd"]["state"]["cell_ch"][0, 0, 0] + 1.0
    p3 = tmp_path / "c.pt"
    _scf(sd_mod, str(p3))
    s3 = snapshot_physics_tensor_sha256(_lcf(str(p3), map_location="cpu"))
    assert s3 != s1



def test_part_assemble_official_cross_attempt_handles_nested_input_sha(tmp_path, monkeypatch):
    import argparse
    import importlib.util
    from ncalive_brain.microcircuit.a3d_hashes import sha256_file

    spec_loader = importlib.util.spec_from_file_location("run_mc_a3d_step4_cross_mod", str(ROOT / "scripts/run_mc_a3d_step4.py"))
    mod = importlib.util.module_from_spec(spec_loader)
    spec_loader.loader.exec_module(mod)

    cfg = A3DConfig.from_yaml(str(STEP4_YAML))
    lock_p = tmp_path / "lock.json"
    lock_p.write_text("{}", encoding="utf-8")
    calib_p = tmp_path / "calib.json"
    calib_p.write_text("{}", encoding="utf-8")
    yml_p = tmp_path / "cfg.yaml"
    cfg.save_yaml(str(yml_p))
    viewer_p = tmp_path / "viewer.json"
    viewer_p.write_text('{"all_passed": true}', encoding="utf-8")
    snap_f = tmp_path / "snap.pt"
    snap_f.write_bytes(b"fake_snap_bytes")
    snap_sha = sha256_file(snap_f)
    a1_cfg = cfg.to_dict()
    a1_cfg["runtime"]["event_log_max_files"] = 96
    a1_sum = {
        "snapshot_physics_tensor_sha256_by_key": {"weight_plus_structure|1|0": "t1"},
        "a3d_config_dict_at_attempt1": a1_cfg,
        "raw_results_jsonl_backup_gitignored_path": None,
    }
    a1_p = tmp_path / "a1.json"
    a1_p.write_text(json.dumps(a1_sum), encoding="utf-8")
    raw_p = tmp_path / "raw.jsonl"
    row0 = {"role": "main", "arm_label": "weight_plus_structure", "seed": 1, "snapshot_index": [{"path": str(snap_f), "file_sha256": snap_sha, "arm_label": "weight_plus_structure", "seed": 1, "stage_index": 0}], "stage_probes": [], "ridge_probes": []}
    raw_p.write_text(json.dumps(row0) + "\n", encoding="utf-8")
    part_done = {
        "smoke_mode": False, "is_official": True, "raw_jsonl_path": str(raw_p), "raw_jsonl_sha256": sha256_file(raw_p),
        "raw_row_count": 1, "input_json_sha256": {"lock": sha256_file(lock_p), "seq_calib": sha256_file(calib_p), "yaml": sha256_file(yml_p)},
        "git_head_at_pool": "pool_sha",
    }
    pd_p = tmp_path / "pd.json"
    pd_p.write_text(json.dumps(part_done), encoding="utf-8")

    fake_doc = {
        "is_official": True, "step4_mechanical_gate_pass": True, "step4_behavioral_gate_pass": True,
        "step4_advance_gate_pass": True, "step4_advance_gate_failed_checks": [], "step4_per_row_check_failures": {},
        "manifests_all_valid": True, "freeze_all_pins_ok": True,
        "assembly_provenance": {"input_json_sha256": {"lock": "l", "seq_calib": "c", "yaml": "y", "rev_calib": None, "viewer": "v"}},
    }
    monkeypatch.setattr(mod, "LOCK_JSON", lock_p)
    monkeypatch.setattr(mod, "SEQ_CALIB_JSON", calib_p)
    monkeypatch.setattr(mod, "STEP4_YAML", yml_p)
    monkeypatch.setattr(mod, "REV_CALIB_JSON", tmp_path / "no_rev.json")
    monkeypatch.setattr(mod, "ATTEMPT1_SUMMARY_JSON", a1_p)
    out_off = tmp_path / "official_out.json"
    monkeypatch.setattr(mod, "OFFICIAL_JSON", out_off)
    monkeypatch.setattr(mod, "assemble_step4_summary", lambda *a, **kw: json.loads(json.dumps(fake_doc)))
    monkeypatch.setattr(mod, "verify_repo_freezes", lambda *a, **kw: {"all_pins_ok": True})
    monkeypatch.setattr(mod, "code_version", lambda: "asm_sha")
    monkeypatch.setattr(mod, "load_checkpoint_file", lambda *a, **kw: {"fake": 1})
    monkeypatch.setattr(mod, "snapshot_physics_tensor_sha256", lambda sd: "t1")

    args = argparse.Namespace(part_done=str(pd_p), viewer_json=str(viewer_p), out_json=str(out_off), replace_pre_official=False)
    doc = mod.part_assemble(args)
    assert out_off.exists() and doc["is_official"] is True
    assert doc["input_json_sha256"]["attempt1_summary"] == sha256_file(a1_p)
    assert doc["assembly_provenance"]["input_json_sha256"]["attempt1_summary"] == sha256_file(a1_p)
    assert doc["input_json_sha256"]["lock"] == "l"
    assert doc["cross_attempt_1_2_invariance"]["only_event_log_max_files_changed_in_config"] is True
