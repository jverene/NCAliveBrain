"""Tests for delayed_reward_cue task schedule, ridge probe, provenance and claim ceilings."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.state import build_generic_topology
from ncalive_brain.microcircuit.provenance import (
    MechanismAdmissionLedger,
    ParameterProvenanceLedger,
    build_base_manifest,
    claim_scope_label,
    validate_manifest,
)
from ncalive_brain.microcircuit.tasks import (
    DelayedRewardCueTask,
    RidgeProbe,
    create_task_for_engine,
    ridge_sanity_check,
)
from ncalive_brain.rng import RngBundle


def _make_task(reversible: bool = True, shuffled: bool = False):
    cfg = MicrocircuitConfig.for_arm("A", seed=7)
    cfg.task.name = "delayed_reward_cue"
    cfg.task.period_ms = 400.0
    cfg.task.cue_duration_ms = 30.0
    cfg.task.reward_delay_ms = 150.0
    cfg.task.reward_duration_ms = 20.0
    cfg.task.sensory_cells_per_cue = 10
    cfg.task.readout_cells_per_group = 15
    cfg.validate()
    topo = build_generic_topology(cfg, RngBundle(7).np, torch.device("cpu"), torch.float32)
    is_exc = torch.tensor(topo.phenotype_cell["is_exc"])
    t = DelayedRewardCueTask(
        cfg.task,
        cfg.plant.dt_ms,
        topo.positions,
        is_exc,
        stream_seed=1234,
        subset_seed=5678,
        reversible=reversible,
        shuffled_reward=shuffled,
        block_trials=10,
        phase_origin_tick=0,
    )
    return cfg, topo, t


def test_ridge_probe_closed_form_sanity():
    s = ridge_sanity_check()
    assert s["noiseless_r2"] > 1.0 - 1e-8
    assert s["binary_sanity_acc"] >= 0.95
    # Underdetermined dual branch also works (d > n)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 100))
    w = rng.normal(size=100)
    y = X @ w
    p = RidgeProbe(alpha=1e-4).fit(X, y)
    assert p.r2(X, y) > 0.98


def test_delayed_reward_schedule_invariants_and_disjoint_target_menv():
    cfg, topo, t = _make_task(reversible=True, shuffled=False)
    P = t.period_ticks
    # Check every tick of 2 full periods via engine stub
    class Stub:
        pass

    st_stub = Stub()
    st_stub.tick = 0
    st_stub.m_env = torch.zeros(1)
    st_stub.device = torch.device("cpu")
    st_stub.dtype = torch.float32
    engine = Stub()
    engine.B = 1
    engine.N = topo.N
    engine.state = st_stub
    engine.device = torch.device("cpu")
    engine.dtype = torch.float32

    for tick in range(3 * P + 20):
        engine.tick = tick
        t.prepare_tick(engine)
        inf = t.trial_info_at_tick(tick)
        if inf["in_reward"] and inf["rewarded"]:
            assert float(st_stub.m_env[0].item()) == cfg.task.reward_amplitude
        else:
            assert float(st_stub.m_env[0].item()) == 0.0
        # Sensory drive only during cue window and only on cue-specific population
        sens = t.prepare_tick(engine)
        if inf["in_cue"]:
            cids = t.sensory_ids[inf["cue"]]
            assert float(sens[0, cids].min().item()) >= cfg.task.cue_amplitude
        else:
            # Only readout tonic conductance may be nonzero outside cue
            non_readout = torch.ones(topo.N, dtype=torch.bool)
            non_readout[t.readout_tensor] = False
            assert float(sens[0, non_readout].abs().max().item()) == 0.0

    target, m_env = t.target_and_menv_matrix(start_tick=0, T=4 * P, B=2, target_high_prob=0.06)
    assert torch.all((target == 0) | (m_env == 0)), "target trace and M_env must be disjoint in time"
    assert float(target.sum().item()) > 0
    assert float(m_env.sum().item()) > 0
    assert target.shape == (4 * P, 2)


def test_task_matrix_matches_prepare_tick_and_sensory_delay_and_delay_reward_rollback():
    cfg, topo, t = _make_task(reversible=True, shuffled=False)
    # sensory_delay_ms default 10 -> cue starts at tick 10, cue ends at 40, out_start = 10+30+150 = 190
    assert t.cue_start_ticks == 10 and t.cue_end_ticks == 40
    assert t.out_start_ticks == 190
    assert t.out_start_ticks - t.cue_end_ticks == round(cfg.task.reward_delay_ms / cfg.plant.dt_ms)

    t.delay_reward(30.0)  # out_start -> 220
    k_plus = next(k for k in range(40) if t.cue_at_trial(k) == t.rewarded_cue_in_block(k // t.block_trials))
    start = k_plus * t.period_ticks
    target, m_env = t.target_and_menv_matrix(start, 2 * t.period_ticks, 1)
    expected_prob = cfg.task.target_high_rate_hz * cfg.plant.dt_ms / 1000.0
    assert abs(float(target.max().item()) - expected_prob) < 1e-7

    class E:
        B = 1
        N = topo.N
        device = torch.device("cpu")
        dtype = torch.float32
        class state:
            m_env = torch.zeros(1)
        tick = 0

    e = E()
    for i in range(2 * t.period_ticks):
        tick = start + i
        e.tick = tick
        t.prepare_tick(e)
        assert abs(float(e.state.m_env[0].item()) - float(m_env[i, 0].item())) < 1e-7
        inf = t.trial_info_at_tick(tick)
        c_plus = t.rewarded_cue_in_block(inf["trial_index"] // t.block_trials)
        exp_t = expected_prob if (inf["anticip_active"] and inf["cue"] == c_plus) else 0.0
        assert abs(float(target[i, 0].item()) - exp_t) < 1e-7

    out_before = t.out_start_ticks
    try:
        t.delay_reward(10000.0)
        raise AssertionError("expected ValueError for reward beyond trial period")
    except ValueError:
        pass
    assert t.out_start_ticks == out_before

    # Changing subset_seed via load_state_dict rebuilds populations to match fresh task
    t2 = DelayedRewardCueTask(
        cfg.task, cfg.plant.dt_ms, topo.positions, torch.tensor(topo.phenotype_cell["is_exc"]),
        stream_seed=999, subset_seed=424242,
    )
    t.load_state_dict(t2.state_dict())
    assert np.array_equal(t.sensory_ids, t2.sensory_ids)
    assert np.array_equal(t.readout_ids, t2.readout_ids)


def test_contingency_reversal_and_shuffled_control_marginals():
    _, _, t_rev = _make_task(reversible=True, shuffled=False)
    n_trials = 2000
    c_plus_b0 = t_rev.rewarded_cue_in_block(0)
    c_plus_b1 = t_rev.rewarded_cue_in_block(1)
    assert c_plus_b0 != c_plus_b1  # reversible flips per block
    for k in range(200):
        expected_rew = (t_rev.cue_at_trial(k) == t_rev.rewarded_cue_in_block(k // t_rev.block_trials))
        assert t_rev.trial_rewarded(k) == expected_rew

    _, _, t_shuf = _make_task(reversible=False, shuffled=True)
    rewards = np.array([1 if t_shuf.trial_rewarded(k) else 0 for k in range(n_trials)])
    c_plus = t_shuf.rewarded_cue_in_block(0)
    is_cplus = np.array([1 if t_shuf.cue_at_trial(k) == c_plus else 0 for k in range(n_trials)])
    frac = rewards.mean()
    corr = np.corrcoef(rewards, is_cplus)[0, 1]
    assert 0.46 < frac < 0.54
    assert abs(float(corr)) < 0.06

    # Clone probe with common seed 777 keeps same sensory/readout populations and SAME contingency c_plus,
    # while generating new random cue sequences (c_plus must never coin-flip with probe stream_seed!)
    probe = t_rev.clone()
    probe.stream_seed = 777
    assert np.array_equal(probe.sensory_ids, t_rev.sensory_ids)
    assert np.array_equal(probe.readout_ids, t_rev.readout_ids)
    streams_differ = any(t_rev.cue_at_trial(k) != probe.cue_at_trial(k) for k in range(20))
    assert streams_differ
    assert probe.rewarded_cue_in_block(0) == t_rev.rewarded_cue_in_block(0)
    assert probe.rewarded_cue_in_block(1) == t_rev.rewarded_cue_in_block(1)

    # Non-reversible task: y_target label must be either y_cue or 1 - y_cue on every stream
    _, _, t_fixed = _make_task(reversible=False, shuffled=False)
    for s in (123, 777, 778, 99999):
        t_fixed.stream_seed = s
        ys = np.array([t_fixed.trial_info_at_tick(k)["cue"] for k in range(0, 50 * t_fixed.period_ticks, t_fixed.period_ticks)])
        yt = np.array(
            [
                int(t_fixed.trial_info_at_tick(k)["cue"] == t_fixed.rewarded_cue_in_block(0))
                for k in range(0, 50 * t_fixed.period_ticks, t_fixed.period_ticks)
            ]
        )
        assert np.array_equal(yt, ys) or np.array_equal(yt, 1 - ys)


def test_delayed_reward_extra_delay_shifts_menv_onset():
    cfg, topo, t = _make_task()
    k_rew = next(k for k in range(20) if t.trial_rewarded(k))
    k_unr = next(k for k in range(20) if not t.trial_rewarded(k))

    class E:
        B = 1
        N = topo.N
        device = torch.device("cpu")
        dtype = torch.float32
        class state:
            m_env = torch.zeros(1)
        tick = 0

    e = E()
    base_rew = k_rew * t.period_ticks + t.out_start_ticks
    e.tick = base_rew - 1
    t.prepare_tick(e)
    assert float(e.state.m_env[0].item()) == 0.0
    e.tick = base_rew
    t.prepare_tick(e)
    assert float(e.state.m_env[0].item()) == cfg.task.reward_amplitude

    base_unr = k_unr * t.period_ticks + t.out_start_ticks
    e.tick = base_unr
    t.prepare_tick(e)
    assert float(e.state.m_env[0].item()) == 0.0  # default m_env_unrewarded_amplitude = 0.0

    t.delay_reward(40.0)  # +40 ms extra delay on rewarded trial outcome onset
    e.tick = base_rew + 20
    t.prepare_tick(e)
    assert float(e.state.m_env[0].item()) == 0.0
    e.tick = base_rew + 40
    t.prepare_tick(e)
    assert float(e.state.m_env[0].item()) == cfg.task.reward_amplitude


def test_manifest_validation_and_claim_scope_rules():
    cfg = MicrocircuitConfig.for_arm("E-strict", seed=3)
    m = build_base_manifest(cfg, None, seed=3, code_version="abc123", comparison_type="unmatched_prediction")
    assert m["biological_claim_ceiling"] == "algorithmic_level_only"
    assert "claim_scope" in m and "Algorithmic" in m["claim_scope"]

    with pytest.raises(ValueError, match="missing required fields"):
        bad = dict(m)
        del bad["training_signal"]
        validate_manifest(bad)

    with pytest.raises(ValueError):
        bad2 = dict(m)
        bad2["comparison_type"] = "causal_loco"  # invalid enum
        validate_manifest(bad2)

    with pytest.raises(ValueError, match="forbidden"):
        bad3 = dict(m)
        bad3["summary"] = "This shows evolution did not have to be handed an eligibility equation"
        validate_manifest(bad3)

    with pytest.raises(ValueError, match="claim ceiling"):
        bad4 = dict(m)
        bad4["comparison_type"] = "out_of_condition_natural"
        bad4["biological_claim_ceiling"] = "matched_perturbation_supported"
        validate_manifest(bad4)

    loco = claim_scope_label("out_of_condition_natural")
    assert "NOT a clean causal perturbation" in loco
    in_sil = claim_scope_label("in_silico_model_reliance_only")
    assert "model only" in in_sil


def test_provenance_and_admission_ledgers(tmp_path):
    led = ParameterProvenanceLedger()
    led.set("plant.tau_m_ms", "literature", "https://pmc.ncbi.nlm.nih.gov/articles/PMC3920768/ Table 5", "membrane time constant", 10.0)
    led.set("background.q_bg_e", "inferred", "plant sweep run mc_bg_initial", "constrains E rate and CV", 0.028)
    assert led.counts()["literature"] == 1 and led.counts()["inferred"] == 1
    p = tmp_path / "prov.json"
    led.save(p)
    led2 = ParameterProvenanceLedger.load(p)
    assert led2.to_dict() == led.to_dict()
    with pytest.raises(ValueError):
        led.set("x", "measured_but_made_up", "src", "c")
    with pytest.raises(ValueError):
        led.set("x", "measured", "", "c")

    adm = MechanismAdmissionLedger()
    assert not adm.is_admitted("stp")  # default deny when unregistered
    adm.propose(
        "stp",
        question="Does STP improve temporal filtering?",
        expected_gain={"metric": "temporal_filter_score", "threshold_vs_without": "+10%"},
        kill_criterion="closed-loop rate doubles or NaN",
        paired_ablation="same seed, stp True vs False",
    )
    assert not adm.is_admitted("stp")
    adm.record_result("stp", passed=False, measured_summary={"gain": -0.02}, evidence_ref="run1")
    assert not adm.is_admitted("stp")
    adm.record_result("stp", passed=True, measured_summary={"gain": 0.15})
    assert adm.is_admitted("stp")
    # Kill criterion overrides positive gain
    adm.record_result("stp", passed=True, kill_triggered=True, measured_summary={"gain": 0.2, "seizure": True})
    assert not adm.is_admitted("stp")
    adm.save(tmp_path / "adm.json")
    assert not MechanismAdmissionLedger.load(tmp_path / "adm.json").is_admitted("stp")
