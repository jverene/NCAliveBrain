"""Unit tests for OF OutcomeFeedbackTask wrapper, config, freeze hashes, seeds, and ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ncalive_brain.checkpoint import load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit import eng, of_ledger
from ncalive_brain.microcircuit.config import MicrocircuitConfig, STRICT_E_GROUPS
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.evaluation import bitwise_state_equal
from ncalive_brain.microcircuit.ladder import LadderTask, probe_ladder_frozen_clone
from ncalive_brain.microcircuit.of_task import (
    OF_C_HI,
    OF_C_LO,
    OF_DEV_ACCEPT_META_SEEDS,
    OF_FRESH_SCI_SEEDS,
    OF_M_SCALE,
    OF_OLD_RESERVED_UNTOUCHED_SEEDS,
    OF_PILOT_META_SEEDS,
    OF_PILOT_RUN_CAP,
    OF_TGT_HIGH_HZ,
    OF_TGT_LOW_HZ,
    OutcomeFeedbackTask,
    build_of_cfg_dict,
    make_of_engine,
)
from ncalive_brain.microcircuit.tasks import _hash_uniform_int

ROOT = Path(__file__).resolve().parent.parent


def _seed_for_cue0_at_trial0() -> int:
    for ss in range(900001, 900100):
        if _hash_uniform_int(ss, 0, 17, 2) == 0:
            return ss
    raise RuntimeError("no cue0 seed found")


def _seed_for_cue1_at_trial0() -> int:
    for ss in range(900101, 900200):
        if _hash_uniform_int(ss, 0, 17, 2) == 1:
            return ss
    raise RuntimeError("no cue1 seed found")


def test_of_freeze_pins_budgets_and_seed_disjointness() -> None:
    fz = json.loads((ROOT / "docs/data/mc_of_track_freeze.json").read_text(encoding="utf-8"))
    for rel, sha in fz["protected_and_prior_code_sha256"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, f"code file modified that OF pins as frozen: {rel}"
    for rel, sha in fz["frozen_scientific_files_sha256"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, f"frozen scientific file modified: {rel}"

    eng.assert_scientific_budgets_untouched()
    for flag in vars(MicrocircuitConfig().mechanisms).values():
        assert flag is False

    groups = [
        set(OF_PILOT_META_SEEDS),
        set(OF_DEV_ACCEPT_META_SEEDS),
        set(OF_FRESH_SCI_SEEDS),
        set(OF_OLD_RESERVED_UNTOUCHED_SEEDS),
        set(fz["prior_dev_seeds"]),
    ]
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            assert a.isdisjoint(b)
    assert OF_FRESH_SCI_SEEDS == list(range(3700, 3708))
    from ncalive_brain.microcircuit.of_task import OF_RETIRED_SCI_CANDIDATE_SEEDS
    assert OF_RETIRED_SCI_CANDIDATE_SEEDS == list(range(3600, 3608))
    assert set(OF_FRESH_SCI_SEEDS).isdisjoint(set(OF_RETIRED_SCI_CANDIDATE_SEEDS))
    assert OF_OLD_RESERVED_UNTOUCHED_SEEDS == list(range(7000, 7008))


def test_feedback_truth_table_timing_sens_and_blank_nonconstancy() -> None:
    cd = build_of_cfg_dict(3300, "E-strict")
    ss0 = _seed_for_cue0_at_trial0()
    ss1 = _seed_for_cue1_at_trial0()

    assert _hash_uniform_int(ss0, 0, 17, 2) == 0
    assert _hash_uniform_int(ss1, 0, 17, 2) == 1

    def drive_ca_profile(ss: int, ro_ca_target: float, n_trials: int = 1) -> list[dict]:
        e = make_of_engine(cd, B=1, task_kwargs={"stream_seed": int(ss)})
        t: OutcomeFeedbackTask = e.task
        ca_idx = int(e.reg.c_idx("ca"))
        out = []
        for tick in range(n_trials * t.period_ticks):
            e.state.tick = int(tick)
            rel = tick % t.period_ticks
            # Set ca AFTER tick tick-1 completed: for tick in ro we set cell_ch ca that will be read at tick+1.
            # prepare_tick at tick reads ca for tick-1, so set cell_ch ca BEFORE calling prepare_tick to value for tick-1.
            if tick >= 1:
                prev_rel = (tick - 1) % t.period_ticks
                val = float(ro_ca_target) if t.ro_start_ticks <= prev_rel < t.ro_end_ticks else 0.0
                with torch.no_grad():
                    e.state.cell_ch[:, t.q_index, ca_idx] = val
            sens = t.prepare_tick(e)
            expected_sens = t._sens_template_np[e.task.cue_at_trial(tick // t.period_ticks, stream_seed=ss), rel]
            assert np.array_equal(sens.numpy()[0], expected_sens), "sensory drive changed by wrapper"
            m = float(e.state.m_env.item())
            in_out = t.out_start_ticks <= rel < t.out_end_ticks
            if not in_out:
                assert m == 0.0, f"M_env nonzero outside outcome window at rel={rel}: {m}"
            out.append({"rel": rel, "m": m, "sens": sens.numpy().copy()})
        return out

    lo = drive_ca_profile(ss0, 0.4)
    hi = drive_ca_profile(ss0, 2.6)
    for a, b in zip(lo, hi):
        assert np.array_equal(a["sens"], b["sens"]), "sens differs across ca counterfactual"
        if t_in(a["rel"]):
            assert abs(a["m"] - (OF_C_HI - 0.4) / OF_M_SCALE) < 1e-5
            assert abs(b["m"] - (OF_C_HI - 2.6) / OF_M_SCALE) < 1e-5
    m_lo_out = [r["m"] for r in lo if t_in(r["rel"])]
    m_hi_out = [r["m"] for r in hi if t_in(r["rel"])]
    assert all(m > 0 for m in m_lo_out) and all(m < 0 for m in m_hi_out)
    assert m_lo_out[0] > 0.0 and m_hi_out[0] < 0.0 and len(set(m_lo_out)) == 1

    # Blank cue 1: two different residual calcium histories -> different feedback, opposite signs.
    b1 = drive_ca_profile(ss1, 0.05)
    b2 = drive_ca_profile(ss1, 0.60)
    m1_b = [r["m"] for r in b1 if t_in(r["rel"])]
    m2_b = [r["m"] for r in b2 if t_in(r["rel"])]
    assert abs(m1_b[0] - (OF_C_LO - 0.05) / OF_M_SCALE) < 1e-5
    assert abs(m2_b[0] - (OF_C_LO - 0.60) / OF_M_SCALE) < 1e-5
    assert m1_b[0] > 0.0 and m2_b[0] < 0.0 and abs(m1_b[0] - m2_b[0]) > 0.4


def t_in(rel: int) -> bool:
    return 40 <= int(rel) < 55


def test_m_env_never_enters_membrane_physics_bitwise() -> None:
    cd = build_of_cfg_dict(3300, "E-strict")
    engines = []
    for override in (None, 5.0, -5.0):
        e = make_of_engine(cd, B=1, task_kwargs={"stream_seed": 77777, "m_env_override": override})
        e.plasticity_enabled = False
        e.rule.set_frozen(True)
        eng.reset_engine_state_fresh(e, 1, 555001)
        engines.append(e)
    period = int(engines[0].task.period_ticks)
    seen_m_diff = False
    with torch.no_grad():
        for _ in range(12 * period):
            outs = [e.step_one(surrogate=False) for e in engines]
            assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
            assert torch.equal(engines[0].state.cell_ch, engines[1].state.cell_ch)
            assert torch.equal(engines[0].state.cell_ch, engines[2].state.cell_ch)
            assert torch.equal(engines[0].state.edge_ch, engines[1].state.edge_ch)
            assert torch.equal(engines[0].state.spike_ring, engines[1].state.spike_ring)
            assert torch.equal(engines[0].stim_buffer, engines[1].stim_buffer)
            assert torch.equal(engines[0].last_sensory_drive, engines[1].last_sensory_drive)
            if float(engines[0].state.m_env.abs().max()) > 0.5:
                seen_m_diff = True
                assert float(engines[1].state.m_env.item()) == 5.0
                assert float(engines[2].state.m_env.item()) == -5.0
    assert seen_m_diff


def test_closed_loop_m_env_varies_on_blank_and_active_and_shuf_independence() -> None:
    cd = build_of_cfg_dict(3300, "A", mech_lr=0.004)
    e = make_of_engine(cd, B=1, task_kwargs={"stream_seed": 88123})
    eng.reset_engine_state_fresh(e, 1, 9123)
    e.plasticity_enabled = True
    e.rule.set_frozen(True)
    period = int(e.task.period_ticks)
    ms, cs = [], []
    with torch.no_grad():
        for _ in range(30 * period):
            e.step_one(surrogate=False)
            rel = int(e.tick) % period  # m_env after tick just stepped (tick-1 rel)
            rel_prev = (int(e.tick) - 1) % period
            if rel_prev == 42:
                ms.append(float(e.state.m_env.item()))
                cs.append(e.task.cue_at_trial((int(e.tick) - 1) // period, stream_seed=e.task.stream_seed))
            elif not (e.task.out_start_ticks <= rel_prev < e.task.out_end_ticks):
                assert float(e.state.m_env.item()) == 0.0
    m0 = [m for m, c in zip(ms, cs) if c == 0]
    m1 = [m for m, c in zip(ms, cs) if c == 1]
    assert len(m0) > 5 and len(m1) > 5
    assert float(np.std(m0)) > 0.1, f"active M_env too constant: std={np.std(m0)}"
    assert float(np.std(m1)) > 0.03, f"blank M_env too constant: std={np.std(m1)}"
    assert max(m0) > 0 and min(m1) < 0

    # Shuffled control M_env independence from cue and comparable nonzero activity on hashes.
    t = e.task
    m_sh = np.array([t._shuffled_feedback_value(424242, k) for k in range(3000)])
    cues = np.array([t.cue_at_trial(k, stream_seed=424242) for k in range(3000)])
    corr_c = float(np.corrcoef(m_sh, cues)[0, 1])
    assert abs(corr_c) < 0.04, f"shuffled M_env correlates with cue: {corr_c}"
    assert float(np.std(m_sh)) > 0.3
    frac_nz = float((np.abs(m_sh) > float(e.cfg.plasticity.modulator_touch_eps)).mean())
    assert frac_nz > 0.8, f"shuffled M_env pulses too sparse: {frac_nz}"


def test_checkpoint_resume_bitwise_mid_outcome_and_clone_independence(tmp_path: Path) -> None:
    cd = build_of_cfg_dict(3300, "E-strict")
    e = make_of_engine(cd, B=1, task_kwargs={"stream_seed": 33001})
    eng.reset_engine_state_fresh(e, 1, 44001)
    e.plasticity_enabled = True
    e.rule.set_frozen(True)
    period = int(e.task.period_ticks)
    stop_tick = 20 * period + 43  # mid outcome window, after onset tick 40 already touched
    with torch.no_grad():
        for _ in range(stop_tick):
            e.step_one(surrogate=False)
    assert float(e.state.m_env.item()) != 0.0 or e.task._m_cur is not None

    p = tmp_path / "of_mid.pt"
    save_checkpoint_file(e.state_dict(), str(p))

    e2 = make_of_engine(cd, B=1)
    e2.set_task(make_of_task_for_engine_local(cd, e2))
    e2.load_checkpoint(str(p), map_location="cpu")
    assert isinstance(e2.task, OutcomeFeedbackTask)
    assert e2.task._ca_trial_idx == e.task._ca_trial_idx
    assert torch.equal(e2.task._ca_acc, e.task._ca_acc)
    assert torch.equal(e2.task._m_cur, e.task._m_cur)

    n_rem = 30 * period - stop_tick
    with torch.no_grad():
        for _ in range(n_rem):
            e.step_one(surrogate=False)
            e2.step_one(surrogate=False)
    beq = bitwise_state_equal(e, e2)
    assert all(beq.values()), beq
    assert torch.equal(e.rng_bg.torch.get_state(), e2.rng_bg.torch.get_state())
    assert torch.equal(e.rng_release.torch.get_state(), e2.rng_release.torch.get_state())
    assert torch.equal(e.task._ca_acc, e2.task._ca_acc)

    p0 = probe_ladder_frozen_clone(e, 10, stream_seed=777)
    p1 = probe_ladder_frozen_clone(e2, 10, stream_seed=777)
    assert np.array_equal(np.asarray(p0["q_ro_rate_hz_per_trial"]), np.asarray(p1["q_ro_rate_hz_per_trial"]))

    # Clone independence of mutable fields
    cl = e.task.clone()
    assert isinstance(cl, OutcomeFeedbackTask)
    cl._ca_acc += 10.0
    cl.cfg.params["of_c_hi"] = 99.0
    cl.c_hi = 99.0
    cl.shuffled_reward = True
    assert not np.allclose(e.task._ca_acc.numpy(), cl._ca_acc.numpy())
    assert e.task.c_hi != 99.0 and float(e.task.cfg.params["of_c_hi"]) != 99.0
    assert e.task.shuffled_reward is False


def make_of_task_for_engine_local(cd: dict, e) -> OutcomeFeedbackTask:
    from ncalive_brain.microcircuit.of_task import make_of_task_for_engine
    return make_of_task_for_engine(e, MicrocircuitConfig.from_dict(cd))


def test_cfg_strict_e_targets_and_no_reserved_files() -> None:
    cd = build_of_cfg_dict(3300, "E-strict")
    validate_strict_e_cfg_dict(cd)
    assert set(cd["input_diet"]["allowed_groups"]) == set(STRICT_E_GROUPS)
    assert cd["plasticity"]["mech_lr"] == 0.004 or float(cd["plasticity"]["mech_lr"]) > 0
    assert cd["task"]["params"]["of_c_hi"] == OF_C_HI and cd["task"]["params"]["of_c_lo"] == OF_C_LO

    cd_a = build_of_cfg_dict(3300, "A")
    assert float(cd_a["plasticity"]["mech_lr"]) == 0.004
    assert cd_a["task"]["params"]["fixed_c_plus"] == 0

    e = make_of_engine(cd, B=1)
    t = e.task
    T = 8 * t.period_ticks
    th, bids = t.loss_target_rate_hz_and_bins(0, T, 1, OF_TGT_HIGH_HZ, OF_TGT_LOW_HZ, first_scored_trial=0)
    assert int(bids.max()) == 7 and sorted(int(x) for x in bids[bids >= 0].unique().tolist()) == list(range(8))
    for tick in range(T):
        rel = tick % t.period_ticks
        if not (t.ro_start_ticks <= rel < t.ro_end_ticks):
            assert float(th[tick, 0]) == 0.0
        else:
            assert rel < t.out_start_ticks

    # Old protocol files and reserved fresh seeds remain untouched.
    assert not Path("docs/POST_ENG_SCI_PREREG.md").exists()
    assert list(Path("docs/data").glob("mc_post_eng_sci*")) == []
    assert not Path("docs/OUTCOME_FEEDBACK_SCI_PREREG.md").exists()
    assert list(Path("docs/data").glob("mc_of_sci_*")) == []


def test_ledger_hard_caps_and_no_completed_acceptance_rerun(tmp_path: Path) -> None:
    lp = tmp_path / "ledger.json"
    doc = of_ledger.load_ledger(lp)
    assert of_ledger.pilot_entry_count(doc) == 0
    jobs = [{"seed": OF_PILOT_META_SEEDS[i % 4], "hp": {"lr": 1e-3}} for i in range(OF_PILOT_RUN_CAP)]
    idxs = of_ledger.reserve_pilot_runs(jobs, "ut_cap_fill", path=lp)
    assert len(idxs) == OF_PILOT_RUN_CAP and of_ledger.pilot_entry_count(of_ledger.load_ledger(lp)) == OF_PILOT_RUN_CAP
    with pytest.raises(RuntimeError):
        of_ledger.reserve_pilot_runs([{"seed": OF_PILOT_META_SEEDS[0], "hp": {}}], "ut_over_cap", path=lp)
    # Failed pilot still counted until completed and after completion
    of_ledger.complete_reserved_pilot_run(idxs[:1], [{"converged_stop": False}], path=lp)
    with pytest.raises(RuntimeError):
        of_ledger.reserve_pilot_runs([{"seed": OF_PILOT_META_SEEDS[1], "hp": {}}], "ut_over_cap2", path=lp)

    bad_jobs = [{"seed": 99999, "hp": {}}]
    lp2 = tmp_path / "ledger2.json"
    with pytest.raises(ValueError):
        of_ledger.reserve_pilot_runs(bad_jobs, "ut_bad_seed", path=lp2)

    lp3 = tmp_path / "ledger3.json"
    of_ledger.record_official_dev_run({"seed": OF_DEV_ACCEPT_META_SEEDS[0], "completed": True}, path=lp3)
    with pytest.raises(RuntimeError):
        of_ledger.record_official_dev_run({"seed": OF_DEV_ACCEPT_META_SEEDS[0], "completed": True}, path=lp3)
    with pytest.raises(ValueError):
        of_ledger.record_official_dev_run({"seed": 3700, "completed": True}, path=lp3)
    # Reserved fresh sci seeds must NOT appear in ledger file used by tests
    real_lp = ROOT / of_ledger.OF_ENG_LEDGER_REL
    if real_lp.exists():
        txt = real_lp.read_text(encoding="utf-8")
        from ncalive_brain.microcircuit.of_task import OF_RETIRED_SCI_CANDIDATE_SEEDS
        for s in OF_FRESH_SCI_SEEDS + OF_OLD_RESERVED_UNTOUCHED_SEEDS + OF_RETIRED_SCI_CANDIDATE_SEEDS:
            assert f'"seed": {s}' not in txt
