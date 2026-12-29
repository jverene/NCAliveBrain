"""Unit tests for OF OutcomeFeedbackTask block-target wrapper, config, freeze hashes, seeds, and ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ncalive_brain.checkpoint import save_checkpoint_file
from ncalive_brain.microcircuit import eng, of_ledger
from ncalive_brain.microcircuit.config import MicrocircuitConfig, STRICT_E_GROUPS
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.evaluation import bitwise_state_equal
from ncalive_brain.microcircuit.ladder import probe_ladder_frozen_clone
from ncalive_brain.microcircuit.of_task import (
    OF_C_LO_BLANK,
    OF_DEV_ACCEPT_META_SEEDS,
    OF_FRESH_SCI_SEEDS,
    OF_M_NORM_HZ,
    OF_M_SCALE_BLANK,
    OF_OLD_RESERVED_UNTOUCHED_SEEDS,
    OF_PILOT_META_SEEDS,
    OF_PILOT_RUN_CAP,
    OF_R_TARGET_HI_HZ,
    OF_R_TARGET_LO_HZ,
    OF_TGT_HIGH_HZ,
    OF_TGT_LOW_HZ,
    OutcomeFeedbackTask,
    build_of_cfg_dict,
    make_of_engine,
)
from ncalive_brain.microcircuit.tasks import _hash_uniform_int

ROOT = Path(__file__).resolve().parent.parent


def _seed_for_trial0_cue(cue_val: int, start: int) -> int:
    for ss in range(start, start + 1000):
        if _hash_uniform_int(ss, 0, 17, 2) == cue_val:
            return ss
    raise RuntimeError("no seed found for cue")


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

    from ncalive_brain.microcircuit.of_task import OF_RETIRED_SCI_CANDIDATE_SEEDS
    groups = [
        set(OF_PILOT_META_SEEDS), set(OF_DEV_ACCEPT_META_SEEDS), set(OF_FRESH_SCI_SEEDS),
        set(OF_OLD_RESERVED_UNTOUCHED_SEEDS), set(fz["prior_dev_seeds"]), set(OF_RETIRED_SCI_CANDIDATE_SEEDS),
    ]
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            assert a.isdisjoint(b)
    assert OF_FRESH_SCI_SEEDS == list(range(3700, 3708))


def test_block_target_independence_from_cue_and_feedback_truth_table() -> None:
    cd = build_of_cfg_dict(3300, "E-strict")
    e0 = make_of_engine(cd, B=1, task_kwargs={"stream_seed": 88123})
    t0: OutcomeFeedbackTask = e0.task
    rt_seq = np.array([t0.block_target_rate_hz(b, 88123) for b in range(400)])
    # block_target_rate_hz indexed by trial_idx -> build across trials directly
    rt_tr = np.array([t0.block_target_rate_hz(k, 88123) for k in range(2000)])
    cue_tr = np.array([t0.cue_at_trial(k, stream_seed=88123) for k in range(2000)])
    assert set(np.unique(rt_tr).tolist()) == {OF_R_TARGET_LO_HZ, OF_R_TARGET_HI_HZ}
    assert abs(float(np.corrcoef(rt_tr, cue_tr)[0, 1])) < 0.05
    # Same block shares target across all target_block_trials trials
    for blk in range(10):
        vals = {t0.block_target_rate_hz(k, 88123) for k in range(blk * t0.target_block_trials, (blk + 1) * t0.target_block_trials)}
        assert len(vals) == 1

    # Single-stream life mode: alternating r_lo on even blocks, r_hi on odd blocks, last of 10 blocks = r_hi
    t_life = make_of_engine(cd, B=1, task_kwargs={"stream_seed": 55501}).task
    assert t_life.stream_seeds is None
    life_targets = [t_life.block_target_rate_hz(k, t_life.stream_seed) for k in range(40)]
    expected_alt = [OF_R_TARGET_LO_HZ if (k // t_life.target_block_trials) in (0, 2, 4) else OF_R_TARGET_HI_HZ for k in range(40)]
    assert life_targets == expected_alt
    assert life_targets[-1] == OF_R_TARGET_HI_HZ

    # Batched mode (stream_seeds list provided): hash salt 43 pseudo-random per block, differs from alternating
    t_batch = make_of_engine(cd, B=2, task_kwargs={"stream_seed": 55501, "stream_seeds": [55501, 55502]}).task
    assert t_batch.stream_seeds is not None
    batch_t0 = [t_batch.block_target_rate_hz(k, 55501) for k in range(40)]
    assert batch_t0 != life_targets
    from ncalive_brain.microcircuit.tasks import _hash_uniform_int as _hui
    for k in (0, 3, 4, 7, 8):
        exp_v = OF_R_TARGET_HI_HZ if _hui(55501, k // t_batch.target_block_trials, 43, 2) == 1 else OF_R_TARGET_LO_HZ
        assert t_batch.block_target_rate_hz(k, 55501) == exp_v

    ss0 = _seed_for_trial0_cue(0, 900001)
    ss1 = _seed_for_trial0_cue(1, 900101)

    def drive(ss: int, q_spikes_ro: int, ca_ro: float, n_trials: int = 1) -> list[dict]:
        e = make_of_engine(cd, B=1, task_kwargs={"stream_seed": int(ss)})
        t: OutcomeFeedbackTask = e.task
        ca_idx = int(e.reg.c_idx("ca"))
        q_idx = int(t.q_index)
        out = []
        for tick in range(n_trials * t.period_ticks):
            e.state.tick = int(tick)
            rel = tick % t.period_ticks
            if tick >= 1:
                prev_rel = (tick - 1) % t.period_ticks
                in_prev_ro = t.ro_start_ticks <= prev_rel < t.ro_end_ticks
                ca_v = float(ca_ro) if in_prev_ro else 0.0
                spk_v = 1.0 if (in_prev_ro and (prev_rel - t.ro_start_ticks) < int(q_spikes_ro)) else 0.0
                with torch.no_grad():
                    e.state.cell_ch[:, q_idx, ca_idx] = ca_v
                    e.state.spike_now[:, q_idx] = spk_v
            sens = t.prepare_tick(e)
            expected_sens = t._sens_template_np[e.task.cue_at_trial(tick // t.period_ticks, stream_seed=ss), rel]
            assert np.array_equal(sens.numpy()[0], expected_sens), "sensory drive changed by wrapper"
            m = float(e.state.m_env.item())
            in_out = t.out_start_ticks <= rel < t.out_end_ticks
            if not in_out:
                assert m == 0.0, f"M_env nonzero outside outcome window at rel={rel}: {m}"
            out.append({"rel": rel, "m": m, "sens": sens.numpy().copy()})
        return out

    lo = drive(ss0, q_spikes_ro=0, ca_ro=0.4)
    hi = drive(ss0, q_spikes_ro=5, ca_ro=2.6)
    rt0 = t0.block_target_rate_hz(0, ss0)
    ema_lo = (1.0 - t0.q_ema_alpha) * t0.q_ema_init_hz + t0.q_ema_alpha * 0.0
    ema_hi = (1.0 - t0.q_ema_alpha) * t0.q_ema_init_hz + t0.q_ema_alpha * 200.0
    for a, b in zip(lo, hi):
        assert np.array_equal(a["sens"], b["sens"])
        if 40 <= a["rel"] < 55:
            assert abs(a["m"] - (rt0 - ema_lo) / OF_M_NORM_HZ) < 1e-5
            assert abs(b["m"] - (rt0 - ema_hi) / OF_M_NORM_HZ) < 1e-5
    assert lo[40]["m"] > 0.0 and hi[40]["m"] < 0.0

    b1 = drive(ss1, q_spikes_ro=0, ca_ro=0.05)
    b2 = drive(ss1, q_spikes_ro=0, ca_ro=0.60)
    m1b, m2b = b1[40]["m"], b2[40]["m"]
    assert abs(m1b - (OF_C_LO_BLANK - 0.05) / OF_M_SCALE_BLANK) < 1e-5
    assert abs(m2b - (OF_C_LO_BLANK - 0.60) / OF_M_SCALE_BLANK) < 1e-5
    assert m1b > 0.0 and m2b < 0.0 and abs(m1b - m2b) > 0.4
    assert all(np.array_equal(a["sens"], b["sens"]) for a, b in zip(b1, b2))


def test_m_env_active_equals_loss_target_minus_observed_on_real_rollout() -> None:
    cd = build_of_cfg_dict(3300, "E-strict")
    ss_b = [_seed_for_trial0_cue(0, 900001), _seed_for_trial0_cue(1, 900101)]
    e = make_of_engine(cd, B=2, task_kwargs={"stream_seed": ss_b[0], "stream_seeds": ss_b})
    eng.reset_engine_state_fresh(e, 2, 778899)
    e.plasticity_enabled = False
    e.rule.set_frozen(True)
    t: OutcomeFeedbackTask = e.task
    period = int(t.period_ticks)
    T = 12 * period
    q_spk = np.zeros((12, 2), dtype=np.float64)
    m_at_out = {}
    with torch.no_grad():
        for tick in range(T):
            rel = tick % period
            tri = tick // period
            spk = e.step_one(surrogate=False).detach().numpy()
            if t.ro_start_ticks <= rel < t.ro_end_ticks:
                q_spk[tri] += spk[:, int(t.q_index)]
            if rel == t.out_start_ticks:
                m_at_out[tri] = e.state.m_env.detach().numpy().copy()
    th, _ = t.loss_target_rate_hz_and_bins(0, T, 2, OF_TGT_HIGH_HZ, OF_TGT_LOW_HZ, first_scored_trial=0)
    ro_dur_s = (t.ro_end_ticks - t.ro_start_ticks) * float(t.dt_ms) / 1000.0
    n_checked = 0
    ema_exp = np.full(2, t.q_ema_init_hz, dtype=np.float64)
    for tri in range(12):
        ema_exp = (1.0 - t.q_ema_alpha) * ema_exp + t.q_ema_alpha * (q_spk[tri] / ro_dur_s)
        for b in range(2):
            inf = t.trial_info_at_tick(tri * period, stream_seed=ss_b[b])
            if int(inf["y_target"]) == 1:
                target_hz = float(th[tri * period + t.ro_start_ticks, b])
                assert target_hz == t.block_target_rate_hz(tri, ss_b[b])
                expected_m = (target_hz - ema_exp[b]) / OF_M_NORM_HZ
                assert abs(float(m_at_out[tri][b]) - expected_m) < 1e-4
                n_checked += 1
    assert n_checked >= 5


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


def test_closed_loop_m_env_varies_and_shuf_zero_mean_matched_scale() -> None:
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
            rel_prev = (int(e.tick) - 1) % period
            if rel_prev == 42:
                ms.append(float(e.state.m_env.item()))
                cs.append(e.task.cue_at_trial((int(e.tick) - 1) // period, stream_seed=e.task.stream_seed))
            elif not (e.task.out_start_ticks <= rel_prev < e.task.out_end_ticks):
                assert float(e.state.m_env.item()) == 0.0
    m0 = [m for m, c in zip(ms, cs) if c == 0]
    m1 = [m for m, c in zip(ms, cs) if c == 1]
    assert len(m0) > 5 and len(m1) > 5
    assert float(np.std(m0)) > 0.15 and len({round(m, 4) for m in m0}) >= 2
    assert float(np.std(m1)) > 0.02

    t = e.task
    m_sh = np.array([t._shuffled_feedback_value(424242, k) for k in range(3000)])
    cues = np.array([t.cue_at_trial(k, stream_seed=424242) for k in range(3000)])
    assert abs(float(np.corrcoef(m_sh, cues)[0, 1])) < 0.04
    assert abs(float(np.mean(m_sh))) < 0.05, f"shuffled M_env must be zero-mean: {np.mean(m_sh)}"
    assert abs(float(np.mean(np.abs(m_sh))) - 0.55) < 0.05
    frac_nz = float((np.abs(m_sh) > float(e.cfg.plasticity.modulator_touch_eps)).mean())
    assert frac_nz > 0.99


def test_checkpoint_resume_bitwise_mid_outcome_and_clone_independence(tmp_path: Path) -> None:
    cd = build_of_cfg_dict(3300, "E-strict")
    e = make_of_engine(cd, B=1, task_kwargs={"stream_seed": 33001})
    eng.reset_engine_state_fresh(e, 1, 44001)
    e.plasticity_enabled = True
    e.rule.set_frozen(True)
    period = int(e.task.period_ticks)
    stop_tick = 20 * period + 43
    with torch.no_grad():
        for _ in range(stop_tick):
            e.step_one(surrogate=False)

    p = tmp_path / "of_mid.pt"
    save_checkpoint_file(e.state_dict(), str(p))

    e2 = make_of_engine(cd, B=1)
    from ncalive_brain.microcircuit.of_task import make_of_task_for_engine
    e2.set_task(make_of_task_for_engine(e2, MicrocircuitConfig.from_dict(cd)))
    e2.load_checkpoint(str(p), map_location="cpu")
    assert isinstance(e2.task, OutcomeFeedbackTask)
    assert e2.task._ca_trial_idx == e.task._ca_trial_idx
    assert torch.equal(e2.task._ca_acc, e.task._ca_acc)
    assert torch.equal(e2.task._q_spk_acc, e.task._q_spk_acc)
    assert torch.equal(e2.task._m_cur, e.task._m_cur)
    assert torch.equal(e2.task._q_rate_ema, e.task._q_rate_ema)

    n_rem = 30 * period - stop_tick
    with torch.no_grad():
        for _ in range(n_rem):
            e.step_one(surrogate=False)
            e2.step_one(surrogate=False)
    assert all(bitwise_state_equal(e, e2).values())
    assert torch.equal(e.rng_bg.torch.get_state(), e2.rng_bg.torch.get_state())
    assert torch.equal(e.rng_release.torch.get_state(), e2.rng_release.torch.get_state())
    assert torch.equal(e.task._ca_acc, e2.task._ca_acc)
    assert torch.equal(e.task._q_spk_acc, e2.task._q_spk_acc)
    assert torch.equal(e.task._q_rate_ema, e2.task._q_rate_ema)

    p0 = probe_ladder_frozen_clone(e, 10, stream_seed=777)
    p1 = probe_ladder_frozen_clone(e2, 10, stream_seed=777)
    assert np.array_equal(np.asarray(p0["q_ro_rate_hz_per_trial"]), np.asarray(p1["q_ro_rate_hz_per_trial"]))

    cl = e.task.clone()
    assert isinstance(cl, OutcomeFeedbackTask)
    cl._ca_acc += 10.0
    cl._q_spk_acc += 3.0
    cl.cfg.params["of_m_norm_hz"] = 99.0
    cl.m_norm_hz = 99.0
    cl.shuffled_reward = True
    assert not np.allclose(e.task._ca_acc.numpy(), cl._ca_acc.numpy())
    assert e.task.m_norm_hz != 99.0 and float(e.task.cfg.params["of_m_norm_hz"]) != 99.0
    assert e.task.shuffled_reward is False


def test_cfg_strict_e_targets_and_no_reserved_files() -> None:
    cd = build_of_cfg_dict(3300, "E-strict")
    validate_strict_e_cfg_dict(cd)
    assert set(cd["input_diet"]["allowed_groups"]) == set(STRICT_E_GROUPS)
    assert cd["task"]["params"]["of_r_target_lo_hz"] == OF_R_TARGET_LO_HZ
    assert cd["task"]["params"]["of_r_target_hi_hz"] == OF_R_TARGET_HI_HZ

    cd_a = build_of_cfg_dict(3300, "A")
    assert float(cd_a["plasticity"]["mech_lr"]) == 0.004
    assert cd_a["task"]["params"]["fixed_c_plus"] == 0

    e = make_of_engine(cd, B=1)
    t = e.task
    T = 8 * t.period_ticks
    th, bids = t.loss_target_rate_hz_and_bins(0, T, 1, OF_TGT_HIGH_HZ, OF_TGT_LOW_HZ, first_scored_trial=0)
    assert int(bids.max()) == 1 and sorted(int(x) for x in bids[bids >= 0].unique().tolist()) == [0, 1]
    # bin_ids group by target block (trials 0-3 -> bin 0, trials 4-7 -> bin 1) while per-tick th stays exact
    assert int(bids[t.ro_start_ticks]) == 0 and int(bids[4 * t.period_ticks + t.ro_start_ticks]) == 1
    for tick in range(T):
        rel = tick % t.period_ticks
        tr_i = tick // t.period_ticks
        yt = t.trial_info_at_tick(tick)["y_target"]
        if not (t.ro_start_ticks <= rel < t.ro_end_ticks):
            assert float(th[tick, 0]) == 0.0
        elif yt == 1:
            assert float(th[tick, 0]) == t.block_target_rate_hz(tr_i, t.stream_seed) and float(th[tick, 0]) > 0.0
            assert rel < t.out_start_ticks
        else:
            assert float(th[tick, 0]) == OF_TGT_LOW_HZ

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
    of_ledger.complete_reserved_pilot_run(idxs[:1], [{"converged_stop": False}], path=lp)
    with pytest.raises(RuntimeError):
        of_ledger.reserve_pilot_runs([{"seed": OF_PILOT_META_SEEDS[1], "hp": {}}], "ut_over_cap2", path=lp)

    lp2 = tmp_path / "ledger2.json"
    with pytest.raises(ValueError):
        of_ledger.reserve_pilot_runs([{"seed": 99999, "hp": {}}], "ut_bad_seed", path=lp2)

    lp3 = tmp_path / "ledger3.json"
    of_ledger.record_official_dev_run({"seed": OF_DEV_ACCEPT_META_SEEDS[0], "completed": True}, path=lp3)
    with pytest.raises(RuntimeError):
        of_ledger.record_official_dev_run({"seed": OF_DEV_ACCEPT_META_SEEDS[0], "completed": True}, path=lp3)
    with pytest.raises(ValueError):
        of_ledger.record_official_dev_run({"seed": 3700, "completed": True}, path=lp3)
    real_lp = ROOT / of_ledger.OF_ENG_LEDGER_REL
    if real_lp.exists():
        txt = real_lp.read_text(encoding="utf-8")
        from ncalive_brain.microcircuit.of_task import OF_RETIRED_SCI_CANDIDATE_SEEDS
        for s in OF_FRESH_SCI_SEEDS + OF_OLD_RESERVED_UNTOUCHED_SEEDS + OF_RETIRED_SCI_CANDIDATE_SEEDS:
            assert f'"seed": {s}' not in txt
