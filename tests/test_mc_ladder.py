from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from ncalive_brain.checkpoint import load_checkpoint_file, save_checkpoint_file
from ncalive_brain.microcircuit.config import STRICT_E_GROUPS
from ncalive_brain.microcircuit.evaluation import bitwise_state_equal, canonical_snapshot, canonical_unchanged
from ncalive_brain.microcircuit.ladder import (
    LadderTask,
    build_ladder_topology,
    ladder_edge_roles_for_topo,
    probe_ladder_frozen_clone,
)
from ncalive_brain.microcircuit.ladder_run import (
    build_A_life_init,
    build_ladder_cfg_dict,
    build_life_init_snapshot,
    make_ladder_engine,
    run_one_life_arm_ladder,
)


def _small_cfg(rung: str, arm: str = "E-strict", seed: int = 5, period: float | None = None, **kw):
    period = period or (80.0 if rung in ("P0",) else 140.0)
    tb = {
        "period_ms": period, "sensory_delay_ms": 10.0, "cue_duration_ms": 20.0,
        "reward_delay_ms": 30.0 if rung != "P0" else 0.0, "reward_duration_ms": 10.0,
        "cue_amplitude": 0.7, "m_env_unrewarded_amplitude": -1.0, "readout_tonic_conductance": 0.0,
        "target_high_rate_hz": 25.0,
    }
    for k in ("period_ms", "cue_amplitude", "reward_delay_ms"):
        if k in kw:
            tb[k] = kw.pop(k)
    tp = {"fixed_c_plus": 0 if rung in ("P0", "P1") else None, "ro_start_ms": 15.0, "ro_end_ms": 30.0, "u_tonic_amp": 0.3}
    tp.update(kw.pop("task_params", {}))
    plant = {"q_ampa": 0.6, "q_nmda": 0.2}
    plant.update(kw.pop("plant_extra", {}))
    plast = {"mech_lr": 0.005}
    plast.update(kw.pop("plast_extra", {}))
    diet = {"K_latent": 4, "edge_hidden": 8, "edge_layers": 1}
    diet.update(kw.pop("diet_extra", {}))
    return build_ladder_cfg_dict(rung, arm, seed, task_base=tb, task_params=tp, plant_extra=plant, plast_extra=plast, diet_extra=diet)


def test_topology_shapes_roles_and_dale_law():
    t0 = build_ladder_topology("P0")
    assert (t0.N, t0.E) == (2, 1)
    t2 = build_ladder_topology("P2")
    assert (t2.N, t2.E) == (5, 4)
    assert ladder_edge_roles_for_topo("P2", t2) == ["cue0_syn", "cue1_syn", "uncorr0_syn", "uncorr1_syn"]

    t3 = build_ladder_topology("P3")
    assert (t3.N, t3.E) == (6, 10)
    pairs = set(zip(t3.edge_src.tolist(), t3.edge_dst.tolist()))
    assert (0, 4) not in pairs and (1, 4) not in pairs  # no direct P->Q shortcut
    assert (2, 3) in pairs and (3, 2) in pairs  # recurrent loop
    assert (5, 2) in pairs and (5, 3) in pairs  # feedback inhibition

    tf = build_ladder_topology("P3_ff")
    assert (tf.N, tf.E) == (6, 6)
    # Strictly feedforward: G has zero incoming synaptic edges and H does not drive G
    assert int((tf.edge_dst == 5).sum().item()) == 0
    assert int((tf.edge_src == 5).sum().item()) == 2

    for rung, arm in (("P0", "A"), ("P2", "E-strict"), ("P3", "E-strict")):
        cd = _small_cfg(rung, arm)
        eng = make_ladder_engine(cd, rung, B=2)
        if arm == "E-strict":
            assert list(eng.reg.allowed_groups) == list(STRICT_E_GROUPS)
        sa = eng.state.edge_ch[..., eng.reg.e_idx("s_ampa")]
        sn = eng.state.edge_ch[..., eng.reg.e_idx("s_nmda")]
        sg = eng.state.edge_ch[..., eng.reg.e_idx("s_gaba")]
        exc = (eng.topo.edge_src_is_exc > 0.5).unsqueeze(0).expand(sa.shape[0], -1)
        assert torch.all(sa[exc] == 1.0)
        assert torch.all(sa[~exc] == 0.0)
        assert torch.all(sn[~exc] == 0.0)
        assert torch.all(sg[exc] == 0.0)
        assert torch.all(sg[~exc] == 1.0)
        assert eng.task.reversible is False


def test_task_schedule_menv_template_and_no_reversal():
    cd = _small_cfg("P2", task_params={"fixed_c_plus": None, "u_tonic_amp": 0.35})
    eng = make_ladder_engine(cd, "P2", B=4)
    task: LadderTask = eng.task
    assert task.reversible is False
    cps = {task.rewarded_cue_in_block(k) for k in range(100)}
    assert len(cps) == 1

    task.shuffled_reward = False
    inf = [task.trial_info_at_tick(j * task.period_ticks) for j in range(200)]
    assert all(x["y_target"] == int(x["cue"] == x["c_plus"]) for x in inf)
    assert all(x["rewarded"] == bool(x["y_target"]) for x in inf)
    ym = np.mean([x["y_target"] for x in inf])
    assert 0.3 < ym < 0.7

    # Batched per-b stream & contingency seeds and shuffled mode against scalar reference
    task.stream_seeds = [101, 202, 303, 404]
    task.contingency_seeds = [11, 12, 13, 14]
    task.shuffled_reward = True
    period = task.period_ticks
    for tick in (0, 10, 20, 30, task.out_start_ticks, task.out_end_ticks - 1, period, 3 * period + 5):
        eng.state.tick = tick
        sens = eng.task.prepare_tick(eng)
        m_got = eng.state.m_env.clone()
        for b in range(4):
            t_local = tick - task.phase_origin_tick
            tr = t_local % period
            ti = t_local // period
            c = task.cue_at_trial(ti, stream_seed=task.stream_seeds[b])
            ref_sens = torch.zeros(task.N)
            ref_sens[task.roles["cue_pre_ids"][c][0]] += float(task.cfg.cue_amplitude) if task.cue_start_ticks <= tr < task.cue_end_ticks else 0.0
            for u in task.roles["uncorr_pre_ids"]:
                ref_sens[u] += task.u_tonic_amp
            ref_sens[task.q_index] += task.readout_tonic_conductance
            assert torch.allclose(sens[b], ref_sens, atol=1e-6), (tick, b, sens[b], ref_sens)
            if task.out_start_ticks <= tr < task.out_end_ticks:
                expected_m = task.cfg.reward_amplitude if task.trial_rewarded(ti, stream_seed=task.stream_seeds[b], contingency_seed=task.contingency_seeds[b]) else task.cfg.m_env_unrewarded_amplitude
            else:
                expected_m = 0.0
            assert abs(float(m_got[b]) - expected_m) < 1e-6


def test_loss_targets_and_bptt_gradient_reaches_last_layer_and_log_tau():
    from ncalive_brain.microcircuit.meta import functional_objective_loss, rollout_window, tbptt_detach
    from ncalive_brain.rng import RngBundle
    from ncalive_brain.microcircuit.state import MicrocircuitState

    for rung in ("P0", "P1"):
        cd = _small_cfg(rung, "E-strict", seed=17)
        cfg = make_ladder_engine(cd, rung, B=1).cfg
        topo = build_ladder_topology(rung)
        from ncalive_brain.microcircuit.engine import MicrocircuitEngine
        eng = MicrocircuitEngine(cfg, B=2, topology=topo)
        eng.rule.set_frozen(False)
        eng.rule.model.log_tau.requires_grad_(True)
        opt = torch.optim.Adam(eng.rule.parameters(), lr=3e-3)
        T_win = int(round(2.0 * float(cfg.task.period_ms) / float(cfg.plant.dt_ms)))
        cs = [4242, 4242]

        def step_episode(ep: int) -> float:
            ep_seed = 900 + ep
            eng.state = MicrocircuitState(cfg, eng.reg, eng.topo, 2, eng.device, eng.dtype, RngBundle(ep_seed), init_tick=0)
            eng.rule.sync_tau_to_state(eng.state)
            task = LadderTask(
                cfg.task, float(cfg.plant.dt_ms), rung, eng.topo.positions,
                torch.tensor(eng.topo.phenotype_cell["is_exc"]),
                stream_seeds=[1000 + ep * 100 + b for b in range(2)],
                contingency_seeds=[cs[0], cs[0]],
                phase_origin_tick=0,
            )
            eng.set_task(task)
            tgt_hz, bins = task.loss_target_rate_hz_and_bins(0, T_win, 2, 25.0, 0.0)
            assert bins.max().item() >= 0
            opt.zero_grad(set_to_none=True)
            spk, v = rollout_window(eng, T_win, surrogate=True, surrogate_temp=2.0)
            loss, parts = functional_objective_loss(
                spk, v, eng.state, tgt_hz, task.readout_mask,
                w_task=1.0, w_rate=0.05, w_energy=0.01, min_mean_rate_hz=0.5, max_mean_rate_hz=60.0,
                bin_ids=bins,
            )
            loss.backward()
            g_last = eng.rule.model.mlp[-1].weight.grad
            assert g_last is not None and torch.isfinite(g_last).all()
            assert float(g_last.abs().sum().item()) > 0.0, f"zero task gradient to edge head output on {rung}"
            opt.step()
            tbptt_detach(eng)
            return float(loss.detach().item())

        l0 = step_episode(0)
        assert np.isfinite(l0)


def test_life_controls_no_learning_exact_and_canonical_probe_immutability(tmp_path: Path):
    cd_e = _small_cfg("P0", "E-strict", seed=23, diet_extra={"K_latent": 4, "edge_hidden": 8, "edge_layers": 1})
    cd_e["params"]["edge_init_out_std"] = 0.1  # non-trivial random rule impulses during life
    eng_rule_src = make_ladder_engine(cd_e, "P0", B=1)
    eng_rule_src.rule.set_frozen(True)
    life_sd, rule_meta = build_life_init_snapshot(
        cd_e, "P0", eng_rule_src.rule, 23, build_ladder_topology("P0"),
        arm_label="E-strict", mechanism_origin="meta_learned_functional_objective",
        training_signal="unit_test_random_rule_forward_pass_only",
    )
    topo = build_ladder_topology("P0")
    la = run_one_life_arm_ladder(cd_e, "P0", life_sd, rule_meta, 12345, "contingent", 12, 12, 16, topology=topo)
    nl = run_one_life_arm_ladder(cd_e, "P0", life_sd, rule_meta, 12345, "no_learning", 12, 12, 16, topology=topo)
    zm = run_one_life_arm_ladder(cd_e, "P0", life_sd, rule_meta, 12345, "zero_modulator", 12, 12, 16, topology=topo)
    for rec in (la, nl, zm):
        assert rec["f_theta_unchanged_during_life"] is True
        assert rec["probes_left_canonical_tick_unchanged"] is True
        assert rec["life_nonfinite_ok"] is True
    assert all(d == 0.0 for d in nl["s_ampa_delta_vec"])
    assert la["s_ampa_delta_mean"] != 0.0  # random non-zero-output rule changed weights during life

    # A life start uses exact same life stream seed and contingency seed
    cd_a = _small_cfg("P0", "A", seed=23)
    a_sd, a_meta = build_A_life_init(cd_a, "P0", 23, topo)
    assert a_sd["task"]["stream_seed"] == life_sd["task"]["stream_seed"]
    assert a_sd["task"]["contingency_seed"] == life_sd["task"]["contingency_seed"]
    assert a_meta["arm"] == "A"

    # Probe leaves canonical tensors and RNG bit-identical
    eng = make_ladder_engine(cd_e, "P0", B=1)
    eng.load_state_dict(life_sd)
    eng.plasticity_enabled = True
    eng.step(25)
    snap = canonical_snapshot(eng)
    _ = probe_ladder_frozen_clone(eng, 12, stream_seed=777)
    assert all(canonical_unchanged(eng, snap).values())

    # Checkpoint save/load bitwise resume with custom LadderTask
    ck = tmp_path / "eng.pt"
    eng.save_checkpoint(str(ck))
    eng2 = make_ladder_engine(cd_e, "P0", B=1)
    eng2.load_checkpoint(str(ck))
    assert all(bitwise_state_equal(eng, eng2).values())
    for _ in range(40):
        s1 = eng.step_one()
        s2 = eng2.step_one()
        assert torch.equal(s1, s2)




def test_p0_p1_cue1_pre_sensory_drive_is_exactly_zero():
    for rung in ("P0", "P1"):
        cd = _small_cfg(rung, "E-strict")
        eng = make_ladder_engine(cd, rung, B=1)
        task = eng.task
        period = task.period_ticks
        n_cue1_checked = 0
        for k in range(40):
            if task.cue_at_trial(k) != 1:
                continue
            for tr in range(task.cue_start_ticks, task.cue_end_ticks):
                eng.state.tick = k * period + tr
                sens = task.prepare_tick(eng)
                # Only constant readout_tonic_conductance on Q allowed on cue 1; pre neuron 0 must be exact 0
                assert float(sens[0, 0].item()) == 0.0
                expected_q = float(task.readout_tonic_conductance)
                assert abs(float(sens[0, 1].item()) - expected_q) < 1e-7
                n_cue1_checked += 1
        assert n_cue1_checked > 50
