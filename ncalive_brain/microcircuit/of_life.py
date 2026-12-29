"""Life evaluation, frozen-clone probes, and paired mechanistic A reference for OF track on P0.

All life arms run on fresh OutcomeFeedbackTask instances from bitwise-identical life_init_sd with
f_theta frozen (rule.set_frozen(True)) and life rules mirroring ladder_run.run_one_life_arm_ladder:
- contingent: plasticity_enabled=True, modulator_gain=1.0, shuffled_reward=False
- no_learning: plasticity_enabled=False
- shuffled_M_env: plasticity_enabled=True, modulator_gain=1.0, shuffled_reward=True
- zero_modulator: plasticity_enabled=True, modulator_gain=0 via set_modulator_gain(eng, 0.0)

Summaries use unchanged summarize_ladder_arm_life_runs and eng_func.compute_eg3_gate / compute_eg4_gate
(EG-3 and EG-4 thresholds are not modified). Legacy summary key
`emergent_reward_gated_credit_assignment_supported` is removed by summarize_of_life_records.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.eng_func import summarize_func_life_records
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.evaluation import bitwise_state_equal, canonical_unchanged, canonical_snapshot
from ncalive_brain.microcircuit.interventions import set_modulator_gain
from ncalive_brain.microcircuit.ladder import (
    build_ladder_topology,
    ladder_ridge_suite,
    probe_ladder_frozen_clone,
)
from ncalive_brain.microcircuit.ladder_run import (
    LIFE_DEFAULTS,
    _rule_sd_equal,
)
from ncalive_brain.microcircuit.of_task import (
    OF_RUNG,
    build_of_cfg_dict,
    make_of_engine,
)
from ncalive_brain.microcircuit.pool_context import boost_self
from ncalive_brain.microcircuit.provenance import (
    _contains_forbidden,
    build_base_manifest,
    validate_manifest,
)
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.microcircuit.tasks import seed_for_c_plus
from ncalive_brain.rng import RngBundle

LIFE_MODES = ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")


def prepare_of_engine_from_life_init(
    cfg_dict: dict[str, Any],
    life_init_sd: dict[str, Any],
    rule_meta: dict[str, Any],
    mode: str,
    topology: Any | None = None,
    device: torch.device | str = "cpu",
) -> MicrocircuitEngine:
    topo = topology if topology is not None else build_ladder_topology(OF_RUNG, device=device, dtype=torch.float32)
    e = make_of_engine(cfg_dict, B=1, topology=topo, device=device, dtype=torch.float32)
    e.load_state_dict(life_init_sd)
    e.rule.arm = rule_meta["arm"]
    e.rule.mechanism_origin = rule_meta["mechanism_origin"]
    e.rule.training_signal = rule_meta["training_signal"]
    e.rule.set_frozen(True)

    e.task.stream_seed = int(life_init_sd["task"]["stream_seed"])
    e.task.contingency_seed = int(life_init_sd["task"]["contingency_seed"])
    e.task.contingency_seeds = None
    e.task.stream_seeds = None
    e.task.reversible = False
    e.task.phase_origin_tick = 0
    e.task.shuffled_reward = bool(mode == "shuffled_M_env")
    e.task.extra_reward_delay_ms = 0.0
    e.task.m_env_override = None
    e.task._compute_schedule()
    e.task._rebuild_sens_template()
    e.task._ca_acc = torch.zeros(1, dtype=torch.float32)
    e.task._m_cur = torch.zeros(1, dtype=torch.float32)
    e.task._ca_trial_idx = -1

    e.plasticity_enabled = bool(mode != "no_learning")
    e.modulator_gain = 1.0
    if mode == "zero_modulator":
        set_modulator_gain(e, 0.0)
    return e


def build_of_life_init_snapshot(
    cfg_dict: dict[str, Any],
    rung: str,
    trained_rule: Any,
    seed: int,
    topology: Any,
    arm_label: str,
    mechanism_origin: str,
    training_signal: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if str(rung) != OF_RUNG:
        raise ValueError(f"OF life init supports P0 only, got {rung}")
    cfg_b1 = MicrocircuitConfig.from_dict(cfg_dict)
    life_eng = make_of_engine(cfg_b1, B=1, topology=topology)
    life_eng.rule.load_state_dict(trained_rule.state_dict())
    life_eng.rule.set_frozen(True)
    life_eng.rule.arm = arm_label
    life_eng.rule.mechanism_origin = mechanism_origin
    life_eng.rule.training_signal = training_signal
    life_eng.rule.sync_tau_to_state(life_eng.state)

    cont_seed_life = seed_for_c_plus(int(seed) % 2, int(seed) * 503 + 7000)
    life_eng.task.contingency_seed = int(cont_seed_life)
    life_eng.task.reversible = False
    life_eng.task.shuffled_reward = False
    life_eng.task.stream_seed = int(seed) * 1009 + int(LIFE_DEFAULTS["life_stream_seed_offset"])
    life_eng.task.stream_seeds = None
    life_eng.task.contingency_seeds = None
    life_eng.task.phase_origin_tick = 0
    life_eng.task.extra_reward_delay_ms = 0.0
    life_eng.task.m_env_override = None
    life_eng.task._compute_schedule()
    life_eng.task._rebuild_sens_template()
    life_eng.task._ca_acc = torch.zeros(1, dtype=torch.float32)
    life_eng.task._m_cur = torch.zeros(1, dtype=torch.float32)
    life_eng.task._ca_trial_idx = -1

    life_state = MicrocircuitState(
        cfg_b1, life_eng.reg, life_eng.topo, 1, life_eng.device, life_eng.dtype,
        RngBundle(int(seed) * 31337 + 999), init_tick=0,
    )
    life_eng.state = life_state
    life_eng.rule.sync_tau_to_state(life_eng.state)
    life_eng.state.tick = 0
    life_eng.rng_bg = RngBundle(int(seed) * 31337 + 111)
    life_eng.rng_release = RngBundle(int(seed) * 31337 + 222)
    life_eng.stim_buffer = torch.zeros_like(life_eng.stim_buffer)
    life_eng.state.m_env = torch.zeros(1)
    life_eng.state.m_env_prev = torch.zeros(1)
    life_eng.state._m_env_prev_last_tick = -1
    life_eng.plasticity_enabled = True
    life_eng.modulator_gain = 1.0
    life_eng.dense_reference = False

    sd = life_eng.state_dict()
    rule_meta = {
        "arm": str(arm_label),
        "mechanism_origin": str(mechanism_origin),
        "training_signal": str(training_signal),
    }
    return sd, rule_meta


def record_of_life_acquisition(eng: MicrocircuitEngine, n_life_trials: int) -> dict[str, Any]:
    task = eng.task
    period = int(task.period_ticks)
    ro_s, ro_e = int(task.ro_start_ticks), int(task.ro_end_ticks)
    dt_s = float(task.dt_ms) / 1000.0
    y_target = np.zeros(n_life_trials, dtype=np.int64)
    for j in range(n_life_trials):
        inf = task.trial_info_at_tick(int(task.phase_origin_tick) + j * period)
        y_target[j] = int(inf["y_target"])
    exc_np = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
    n_exc = max(1, int(exc_np.sum()))
    e_spk = 0.0
    q_spk = np.zeros(n_life_trials, dtype=np.float64)
    ro_w = (ro_e - ro_s) * dt_s
    nonfinite_ok = True
    m_abs_sum = 0.0
    m_nz_trials = 0

    with torch.no_grad():
        for _ in range(n_life_trials * period):
            t_tick = int(eng.tick)
            tl = t_tick - int(task.phase_origin_tick)
            tr = tl % period
            j = tl // period
            spk = eng.step_one(surrogate=False)[0].detach().cpu().numpy()
            e_spk += float(spk[exc_np].sum())
            if ro_s <= tr < ro_e:
                q_spk[j] += float(spk[task.q_index])
            mv = float(eng.state.m_env.detach().cpu().abs().max().item())
            m_abs_sum += abs(mv)
            if tr == period - 1 and mv > 1e-6:
                m_nz_trials += 1
            if not eng.check_nonfinite():
                nonfinite_ok = False
    q_ro_rate = q_spk / max(1e-12, ro_w)
    dur_s = n_life_trials * period * dt_s
    quarter = max(1, n_life_trials // 4)

    def _diff(r: np.ndarray, y: np.ndarray) -> float:
        m1 = r[y == 1]
        m0 = r[y == 0]
        return float(m1.mean() - m0.mean()) if (m1.size and m0.size) else 0.0

    return {
        "q_ro_rate_per_trial": q_ro_rate,
        "y_target": y_target,
        "first_quarter_diff_hz": _diff(q_ro_rate[:quarter], y_target[:quarter]),
        "last_quarter_diff_hz": _diff(q_ro_rate[-quarter:], y_target[-quarter:]),
        "overall_life_diff_hz": _diff(q_ro_rate, y_target),
        "mean_e_rate_hz": float(e_spk / max(1, n_exc) / max(1e-9, dur_s)),
        "nonfinite_ok": bool(nonfinite_ok),
        "m_env_abs_mean": float(m_abs_sum / max(1, n_life_trials * period)),
        "m_nz_trial_frac": float(m_nz_trials / max(1, n_life_trials)),
    }


def run_one_of_life_arm(
    cfg_dict: dict[str, Any],
    life_init_sd: dict[str, Any],
    rule_meta: dict[str, Any],
    life_stream_seed: int,
    mode: str,
    n_life_trials: int,
    n_fit: int,
    n_test: int,
    topology: Any | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    eng = prepare_of_engine_from_life_init(cfg_dict, life_init_sd, rule_meta, mode, topology=topology, device=device)
    eng.task.stream_seed = int(life_stream_seed)
    eng.task.phase_origin_tick = 0
    eng.task._compute_schedule()
    eng.task._rebuild_sens_template()
    eng.task._ca_acc = torch.zeros(1, dtype=torch.float32)
    eng.task._m_cur = torch.zeros(1, dtype=torch.float32)
    eng.task._ca_trial_idx = -1

    r_sd0 = copy.deepcopy(eng.rule.state_dict())
    req_grad_any = any(bool(p.requires_grad) for p in eng.rule.parameters())
    s_idx = int(eng.reg.e_idx("s_ampa"))
    sn_idx = int(eng.reg.e_idx("s_nmda"))
    sg_idx = int(eng.reg.e_idx("s_gaba"))
    s_init_vec = eng.state.edge_ch[0, :, s_idx].detach().clone()
    counters0 = dict(eng.state.counters)

    life_rec = record_of_life_acquisition(eng, int(n_life_trials))

    f_theta_unchanged = bool(_rule_sd_equal(r_sd0, eng.rule.state_dict()) and not req_grad_any)
    s_end_vec = eng.state.edge_ch[0, :, s_idx].detach().clone()
    ds_vec = (s_end_vec - s_init_vec).detach().cpu().numpy().astype(np.float64)

    eng.modulator_gain = 1.0
    eng.task.shuffled_reward = False
    eng.task.m_env_override = None
    tick_before_probes = int(eng.tick)
    snap_before_probes = canonical_snapshot(eng)

    p_777 = probe_ladder_frozen_clone(eng, n_test, stream_seed=777)
    p_ind = probe_ladder_frozen_clone(eng, n_test, stream_seed=int(life_stream_seed) + 90001)
    p_fit = probe_ladder_frozen_clone(eng, n_fit, stream_seed=778)

    probes_left_canonical_untouched = bool(int(eng.tick) == tick_before_probes)
    canon_checks = canonical_unchanged(eng, snap_before_probes)
    probes_left_canonical_state_ok = bool(all(canon_checks.values()))

    ridge = ladder_ridge_suite(p_fit, p_777)
    return {
        "mode": str(mode),
        "n_life_trials": int(n_life_trials),
        "f_theta_unchanged_during_life": bool(f_theta_unchanged),
        "probes_left_canonical_tick_unchanged": probes_left_canonical_untouched,
        "probes_left_canonical_state_unchanged": probes_left_canonical_state_ok,
        "life_q_ro_diff_first_quarter_hz": life_rec["first_quarter_diff_hz"],
        "life_q_ro_diff_last_quarter_hz": life_rec["last_quarter_diff_hz"],
        "life_q_ro_diff_overall_hz": life_rec["overall_life_diff_hz"],
        "life_mean_e_rate_hz": life_rec["mean_e_rate_hz"],
        "s_ampa_init_mean": float(s_init_vec.mean().item()),
        "s_ampa_end_mean": float(s_end_vec.mean().item()),
        "s_ampa_delta_mean": float(ds_vec.mean()),
        "s_ampa_init_vec": [float(x) for x in s_init_vec.detach().cpu().numpy()],
        "s_ampa_end_vec": [float(x) for x in s_end_vec.detach().cpu().numpy()],
        "s_ampa_delta_vec": [float(x) for x in ds_vec],
        "s_nmda_end_mean": float(eng.state.edge_ch[0, :, sn_idx].mean().item()),
        "s_gaba_end_mean": float(eng.state.edge_ch[0, :, sg_idx].mean().item()),
        "selectivity": {},
        "probe_777_q_ro": p_777["q_ro"],
        "probe_ind_q_ro": p_ind["q_ro"],
        "probe_777_q_anticip": p_777["q_anticip"],
        "probe_ind_q_anticip": p_ind["q_anticip"],
        "probe_777_mean_e_rate_hz": float(p_777["mean_e_rate_hz"]),
        "probe_ind_mean_e_rate_hz": float(p_ind["mean_e_rate_hz"]),
        "probe_777_q_mean_rate_hz": float(p_777["q_mean_rate_hz"]),
        "ridge_777": {
            v: {
                "target": {"accuracy": float(ridge[v]["target"]["accuracy"]), "se": float(ridge[v]["target"]["se"])},
                "cue": {"accuracy": float(ridge[v]["cue"]["accuracy"]), "se": float(ridge[v]["cue"]["se"])},
            }
            for v in ridge
        },
        "life_nonfinite_ok": bool(life_rec["nonfinite_ok"] and eng.check_nonfinite()),
        "modulator_onset_consolidations_life": int(eng.state.counters.get("modulator_onset_consolidations", 0) - counters0.get("modulator_onset_consolidations", 0)),
        "edge_rows_touched_life": int(eng.state.counters.get("edge_rows_touched", 0) - counters0.get("edge_rows_touched", 0)),
        "m_env_abs_mean_life": float(life_rec["m_env_abs_mean"]),
        "m_env_nonzero_trial_frac_life": float(life_rec["m_nz_trial_frac"]),
    }


def compute_meta_stream_seed_set(seed: int, B: int, n_episodes_run: int) -> set[int]:
    out: set[int] = set()
    for ep in range(int(n_episodes_run)):
        for b in range(int(B)):
            out.add(int(seed) * 1009 + int(ep) * 100000 + b * 37 + 1000)
    return out


def verify_life_streams_disjoint_from_meta_and_val(
    seed: int,
    life_stream_seed: int,
    B_meta: int,
    n_episodes_run: int,
    val_stream_seeds: list[int],
) -> bool:
    meta_set = compute_meta_stream_seed_set(seed, B_meta, n_episodes_run)
    check_streams = {int(life_stream_seed), 777, int(life_stream_seed) + 90001, 778}
    if check_streams & meta_set:
        return False
    if check_streams & {int(x) for x in val_stream_seeds}:
        return False
    return True


def run_life_arms_for_snapshot(
    cfg_dict: dict[str, Any],
    life_init_sd: dict[str, Any],
    rule_meta: dict[str, Any],
    life_stream_seed: int,
    n_life: int,
    n_fit: int,
    n_test: int,
    topology: Any | None = None,
) -> dict[str, dict[str, Any]]:
    return {
        m: run_one_of_life_arm(
            cfg_dict, life_init_sd, rule_meta, int(life_stream_seed), m,
            int(n_life), int(n_fit), int(n_test), topology=topology,
        )
        for m in LIFE_MODES
    }


def finalize_life_record(
    cfg_dict: dict[str, Any],
    rung: str,
    seed: int,
    arm_label: str,
    base_arm: str,
    rule_meta: dict[str, Any],
    life_init_sd: dict[str, Any],
    life_arms: dict[str, dict[str, Any]],
    start_eq_ok: bool,
    bptt_horizon_ms: float,
    loss_mode: str,
    t0: float,
    causal_desc: str,
    extra_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    f_all = bool(all(v["f_theta_unchanged_during_life"] for v in life_arms.values()))
    extra = {
        "arm": arm_label,
        "mechanism_origin": rule_meta["mechanism_origin"],
        "training_signal": rule_meta["training_signal"],
        "ladder_rung": rung,
        "bptt_horizon_ms": float(bptt_horizon_ms),
        "f_theta_frozen_during_life_bitwise_verified": f_all,
        "life_init_snapshot_bitwise_equal": bool(start_eq_ok),
        "device": "cpu",
        "wall_time_sec": time.perf_counter() - t0,
        "of_feedback_task": "OutcomeFeedbackTask",
    }
    if extra_manifest:
        extra.update(extra_manifest)
    manifest = build_base_manifest(
        MicrocircuitConfig.from_dict(cfg_dict),
        None,
        seed=int(seed),
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence="evaluated_in_results_json",
        causal_ablation_evidence=causal_desc,
        extra=extra,
    )
    manifest = validate_manifest(manifest)
    assert _contains_forbidden(manifest) is None
    c_plus_eng = make_of_engine(cfg_dict, B=1, topology=build_ladder_topology(rung))
    c_plus_eng.load_state_dict(life_init_sd)
    return {
        "rung": rung,
        "arm": arm_label,
        "base_arm": base_arm,
        "seed": int(seed),
        "c_plus": int(c_plus_eng.task.rewarded_cue_in_block(0)),
        "life_init_bitwise_equal_all_arms": bool(start_eq_ok),
        "f_theta_unchanged_all_life_arms": f_all,
        "bptt_horizon_ms": float(bptt_horizon_ms),
        "loss_mode": str(loss_mode),
        "life_arms": life_arms,
        "manifest": manifest,
        "wall_sec": float(time.perf_counter() - t0),
    }


def eval_of_trained_seed_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    ckpt = load_checkpoint_file(job["ckpt_path"], map_location="cpu")
    rung = str(ckpt.get("rung", "P0"))
    cfg_dict = ckpt["cfg_dict"]
    life_init_sd = ckpt["life_init_engine_sd"]
    rule_meta = ckpt["rule_meta"]
    life_stream_seed = int(ckpt["life_stream_seed"])
    topology = build_ladder_topology(rung)

    e0 = make_of_engine(cfg_dict, B=1, topology=topology)
    e0.load_state_dict(life_init_sd)
    e1 = make_of_engine(cfg_dict, B=1, topology=topology)
    e1.load_state_dict(life_init_sd)
    start_eq = bitwise_state_equal(e0, e1)
    start_eq_ok = bool(all(start_eq.values()))

    stream_ok = True
    if job.get("check_stream_disjoint", True):
        stream_ok = bool(ckpt.get("stream_disjoint_verified", False)) and verify_life_streams_disjoint_from_meta_and_val(
            seed=int(ckpt["seed"]),
            life_stream_seed=life_stream_seed,
            B_meta=int(ckpt["meta_params"]["B"]),
            n_episodes_run=int(ckpt["n_updates_executed"]),
            val_stream_seeds=[int(x) for x in ckpt["val_stream_seeds_flat"]],
        )

    lp = job.get("life_params") or {}
    n_life = int(lp.get("n_life_trials", LIFE_DEFAULTS["n_life_trials"]))
    n_fit = int(lp.get("n_probe_fit_trials", LIFE_DEFAULTS["n_probe_fit_trials"]))
    n_test = int(lp.get("n_probe_test_trials", LIFE_DEFAULTS["n_probe_test_trials"]))

    life_arms = run_life_arms_for_snapshot(cfg_dict, life_init_sd, rule_meta, life_stream_seed, n_life, n_fit, n_test, topology=topology)
    arm_label = str(job.get("arm_label_override") or ckpt["arm_label"])
    out = finalize_life_record(
        cfg_dict, rung, int(ckpt["seed"]), arm_label, str(ckpt.get("base_arm", "E-strict")),
        rule_meta, life_init_sd, life_arms, start_eq_ok, float(ckpt["bptt_horizon_ms"]),
        str(ckpt.get("meta_params", {}).get("loss_mode", "segment_rate")), t0,
        "paired life clones from bitwise-identical life-start state with no_learning, shuffled_M_env, zero_modulator",
        extra_manifest={"life_streams_disjoint_from_meta_and_val_verified": bool(stream_ok)},
    )
    out["life_streams_disjoint_from_meta_and_val_verified"] = bool(stream_ok)
    out["life_nonfinite_all_arms_ok"] = bool(all(v["life_nonfinite_ok"] for v in life_arms.values()))
    return out


def build_of_A_life_init(cfg_dict_a: dict[str, Any], seed: int, topology: Any = None) -> tuple[dict[str, Any], dict[str, str]]:
    topo = topology if topology is not None else build_ladder_topology(OF_RUNG)
    cd_a = copy.deepcopy(cfg_dict_a)
    cd_a["seed"] = int(seed)
    e = make_of_engine(cd_a, B=1, topology=topo)
    e.rule.set_frozen(True)
    return build_of_life_init_snapshot(
        cd_a, OF_RUNG, e.rule, int(seed), topo,
        arm_label="A", mechanism_origin="mechanistic_teacher",
        training_signal="none_mechanistic_local_equations",
    )


def eval_of_A_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    seed = int(job["seed"])
    topology = build_ladder_topology(OF_RUNG)
    cfg_a = copy.deepcopy(job["cfg_dict"]) if "cfg_dict" in job else build_of_cfg_dict(seed, "A")
    cfg_a["seed"] = seed
    life_init_sd, rule_meta_a = build_of_A_life_init(cfg_a, seed, topology)
    life_stream_seed = int(life_init_sd["task"]["stream_seed"])
    lp = job.get("life_params") or {}
    n_life = int(lp.get("n_life_trials", LIFE_DEFAULTS["n_life_trials"]))
    n_fit = int(lp.get("n_probe_fit_trials", LIFE_DEFAULTS["n_probe_fit_trials"]))
    n_test = int(lp.get("n_probe_test_trials", LIFE_DEFAULTS["n_probe_test_trials"]))
    life_arms = run_life_arms_for_snapshot(cfg_a, life_init_sd, rule_meta_a, life_stream_seed, n_life, n_fit, n_test, topology=topology)
    out = finalize_life_record(
        cfg_a, OF_RUNG, seed, "A", "A", rule_meta_a, life_init_sd, life_arms,
        True, 0.0, "mechanistic", t0,
        "mechanistic A paired life controls on OF task (no_learning, shuffled_M_env, zero_modulator)",
    )
    out["life_nonfinite_all_arms_ok"] = bool(all(v["life_nonfinite_ok"] for v in life_arms.values()))
    return out


def summarize_of_life_records(records: list[dict[str, Any]], rung: str = "P0") -> dict[str, Any]:
    return summarize_func_life_records(records, rung)


def eval_of_life_dispatch(item: dict[str, Any]) -> dict[str, Any]:
    kind = str(item["kind"])
    if kind == "A":
        rec = eval_of_A_worker(item["payload"])
    elif kind in ("OF", "OF-ext80", "E-OF"):
        rec = eval_of_trained_seed_worker(item["payload"])
    else:
        raise ValueError(f"unknown OF life dispatch kind {kind!r}")
    m = validate_manifest(rec.pop("manifest"))
    assert _contains_forbidden(m) is None
    return {"tag": list(item["tag"]), "kind": kind, "rec": rec, "manifest": m}
