"""Pool worker functions for A3D Step 2 scaffold / L0-L1 calibration / gates / longrun / scaling.

Module-level pure package functions so `make_spawn_context()` pickles them by qualified module
name (never `__main__`). Workers set `torch.set_num_threads(1)` and `boost_self()`. Imports NO E
training/meta modules and NO FastAPI/server modules.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit.a3d_config import A3DConfig, build_mc_config
from ncalive_brain.microcircuit.a3d_gates import l0_per_seed_record_from_probe
from ncalive_brain.microcircuit.a3d_hashes import (
    assert_no_dense_node_pair_tensors,
    canonical_json_sha256,
    state_tree_sha256,
    topology_arrays_sha256,
)


def _init_phys_state_sha(state: Any) -> str:
    return state_tree_sha256(
        {
            "cell_ch": state.cell_ch,
            "edge_ch": state.edge_ch,
            "edge_last_t": state.edge_last_t,
            "spike_ring": state.spike_ring,
            "m_env": state.m_env,
            "tick": state.tick,
        }
    )
from ncalive_brain.microcircuit.a3d_organism import A3DOrganism
from ncalive_brain.microcircuit.a3d_probe import (
    build_d1_acq_curve,
    build_engine_from_org_sd,
    life_a_control_arm,
    probe_a3d_frozen_clone,
    probe_a3d_l0_ridge,
    run_stream_on_frozen_clone,
)
from ncalive_brain.microcircuit.a3d_scaffold import build_scaffold_3d
from ncalive_brain.microcircuit.a3d_seeds import contingency_seed as a3d_contingency_seed
from ncalive_brain.microcircuit.a3d_seeds import ind_probe_stream_seed, life_stream_seed
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.plasticity import MechanisticRule
from ncalive_brain.microcircuit.pool_context import boost_self
from ncalive_brain.microcircuit.provenance import build_base_manifest
from ncalive_brain.microcircuit.a3d_task import RegionalCurriculumTask
from ncalive_brain.microcircuit.state import Topology


_TOPO_CACHE: dict[str, Any] = {}


def _setup_worker(num_threads: int = 1) -> None:
    boost_self()
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _load_topo_cached(path: str, device: torch.device | None = None) -> Any:
    dev = device or torch.device("cpu")
    key = f"{path}:{str(dev)}"
    if key not in _TOPO_CACHE:
        sd = torch.load(path, map_location="cpu", weights_only=False)
        _TOPO_CACHE[key] = Topology.from_state_dict(sd, dev, torch.float32)
    return _TOPO_CACHE[key]


def _compact_life(l: dict[str, Any]) -> dict[str, Any]:
    keep = {k: v for k, v in l.items() if k not in ("window_summaries", "life_trial_o_anticip_rates", "life_trial_y_target")}
    keep["window_e_rates_hz"] = [float(w["mean_e_rate_hz_window"]) for w in l.get("window_summaries", [])]
    keep["window_s_ampa_means"] = [float(w["s_ampa_mean"]) for w in l.get("window_summaries", [])]
    return keep


def _compact_probe(pr: dict[str, Any]) -> dict[str, Any]:
    return {
        "o_anticip_diff_hz": float(pr["o_anticip_diff_hz"]),
        "o_ro_diff_hz": float(pr["o_ro_diff_hz"]),
        "o_postcue_diff_hz": float(pr["o_postcue_diff_hz"]),
        "mean_o_ro_rate_hz": float(pr["mean_o_ro_rate_hz"]),
        "mean_e_rate_hz": float(pr["mean_e_rate_hz"]),
        "mean_i_rate_hz": float(pr["mean_i_rate_hz"]),
        "ridge_acc": float(pr["ridge_ro_bins_o"]["accuracy"]),
        "ridge_ci95_low": float(pr["ridge_ro_bins_o"]["ci95_low"]),
        "ridge_majority_baseline_acc": float(pr["ridge_ro_bins_o"]["majority_baseline_acc"]),
        "s_ampa_mean": float(pr["s_ampa_mean"]),
        "nonfinite_ok": bool(pr["nonfinite_ok"]),
        "canonical_unchanged_all": bool(pr["canonical_unchanged_all"]),
        "weights_frozen_bitwise": bool(pr["weights_frozen_bitwise"]),
        "ind_o_anticip_diff_hz": (float(pr["ind_o_anticip_diff_hz"]) if pr.get("ind_o_anticip_diff_hz") is not None else None),
        "ind_o_ro_diff_hz": (float(pr["ind_o_ro_diff_hz"]) if pr.get("ind_o_ro_diff_hz") is not None else None),
        "ind_ridge_accuracy": (float(pr["ind_ridge_accuracy"]) if pr.get("ind_ridge_accuracy") is not None else None),
        "n_test_trials": int(pr["n_test_trials"]),
        "n_fit_trials": int(pr["n_fit_trials"]),
        "stream_seed": int(pr["stream_seed"]),
    }


def _make_l0_engine(a3d_cfg: A3DConfig, seed: int, topo: Any) -> MicrocircuitEngine:
    mc_cfg = build_mc_config(a3d_cfg, organism_seed=int(seed))
    eng = MicrocircuitEngine(mc_cfg, B=1, device="cpu", dtype=torch.float32, topology=topo)
    eng.rule = MechanisticRule(mc_cfg, eng.reg)
    eng.rule.set_frozen(True)
    t = RegionalCurriculumTask(
        task_cfg=a3d_cfg.task,
        mc_cfg=mc_cfg,
        topo=topo,
        stream_seed=life_stream_seed(int(seed)),
        contingency_seed=a3d_contingency_seed(int(seed), target_c_plus=int(a3d_cfg.task.fixed_plus_cue)),
        subset_seed=int(a3d_cfg.task.subset_seed),
        reversible=False,
        shuffled_reward=False,
        drive_enabled=True,
        mode="cue_response",
    )
    t.phase_origin_tick = 0
    eng.set_task(t)
    eng.plasticity_enabled = False
    eng.modulator_gain = 1.0
    eng.state.cfg = eng.cfg
    return eng


def worker_l0_seed(job: dict[str, Any]) -> dict[str, Any]:
    _setup_worker(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    c0 = time.process_time()
    a3d_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    a3d_cfg.validate()
    seed = int(job["seed"])
    topo = _load_topo_cached(str(job["topo_path"])) if job.get("topo_path") else None
    if topo is None:
        mc_cfg = build_mc_config(a3d_cfg, organism_seed=int(seed))
        topo, _ = build_scaffold_3d(a3d_cfg, mc_cfg)

    eng = _make_l0_engine(a3d_cfg, seed, topo)
    eng.task.stream_seed = life_stream_seed(seed)
    init_phys_sha = _init_phys_state_sha(eng.state)
    pr = probe_a3d_l0_ridge(
        eng,
        n_train_trials=int(job.get("n_train_trials", 40)),
        n_test_trials=int(job.get("n_test_trials", 60)),
        train_stream_seed=life_stream_seed(seed),
        test_stream_seed=int(job.get("test_stream_seed", 777)),
        alpha=float(job.get("alpha", 10.0)),
    )
    rec = l0_per_seed_record_from_probe(seed, pr, kind=str(job.get("kind", "l0")))
    cfg_sha = a3d_cfg.config_sha256()
    topo_sha = topology_arrays_sha256(eng.topo)
    manifest = build_base_manifest(
        eng,
        eng.rule,
        seed=seed,
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence=f"L0 o_preout_bins ridge target acc={rec['primary_target_acc']:.4f}, ci95_low={rec['primary_ci95_low']:.4f}",
        causal_ablation_evidence="never-plastic frozen initial organism (plasticity=False from tick 0); s_ampa bitwise unchanged verified",
        extra={
            "arm": "L0_oracle_ridge",
            "mechanism_origin": "hardcoded_physics",
            "training_signal": "nonlocal_ridge_probe_only_not_synaptic_write",
            "bptt_horizon_ms": 0.0,
            "config_sha256": cfg_sha,
            "topology_sha256": topo_sha,
            "stage": str(job.get("stage", "l0")),
            "device": "cpu",
            "wall_time_sec": time.perf_counter() - t0,
            "cpu_time_sec": time.process_time() - c0,
        },
    )
    return {
        **rec,
        "kind": str(job.get("kind", "l0")),
        "grid_index": job.get("grid_index"),
        "init_phys_state_sha256": init_phys_sha,
        "cfg_sha256": cfg_sha,
        "mc_cfg_sha256": canonical_json_sha256(eng.cfg.to_dict()),
        "topology_sha256": topo_sha,
        "wall_sec": float(time.perf_counter() - t0),
        "cpu_sec": float(time.process_time() - c0),
        "manifest": manifest,
    }


def run_one_life_and_probes(
    org_init_sd: dict[str, Any],
    modes: list[str],
    n_life_trials: int,
    n_test: int,
    n_fit: int,
    secondary_probe_trials: int,
    full_probe_modes: tuple[str, ...] = ("contingent", "no_learning"),
    task_overrides: dict[str, Any] | None = None,
    mech_lr: float | None = None,
    check_ckpt: bool = False,
) -> dict[str, Any]:
    life: dict[str, dict[str, Any]] = {}
    post_sd: dict[str, dict[str, Any]] = {}
    probes: dict[str, dict[str, Any]] = {}
    acq_plus = None

    period_ticks_init = int(
        round(float(org_init_sd["engine_sd"]["task"]["cfg_task_3d"]["period_ms"]) / float(org_init_sd["mc_cfg_dict"]["plant"]["dt_ms"]))
    )
    window_ticks = max(1, int(n_life_trials * period_ticks_init // 10))
    for m in modes:
        s_l, sd_l = life_a_control_arm(
            org_init_sd, m, n_life_trials,
            enable_logging=False, window_ticks=window_ticks,
            task_overrides=task_overrides, mech_lr=mech_lr,
        )
        life[m] = s_l
        post_sd[m] = sd_l
        if acq_plus is None:
            eng_tmp = build_engine_from_org_sd(sd_l, device="cpu")
            acq_plus = int(eng_tmp.task.rewarded_cue_in_block(0))
            eng_tmp = None

    for m in modes:
        eng = build_engine_from_org_sd(post_sd[m], device="cpu")
        eng.plasticity_enabled = False
        eng.rule.set_frozen(True)
        if m in full_probe_modes:
            pr = probe_a3d_frozen_clone(
                eng,
                n_trials=int(n_test),
                stream_seed=777,
                n_fit_trials=int(n_fit),
                fit_stream_seed=778,
                probe_c_plus_override=int(acq_plus) if acq_plus is not None else None,
                phase_origin_tick=int(eng.tick),
                ind_stream_seed=ind_probe_stream_seed(int(org_init_sd["organism_seed"])),
            )
            probes[m] = _compact_probe(pr)
        else:
            sa_idx = eng.reg.e_idx("s_ampa")
            sa0 = eng.state.edge_ch[0, :, sa_idx].detach().clone()
            tick_b = int(eng.tick)
            st_p = run_stream_on_frozen_clone(
                eng,
                n_trials=int(secondary_probe_trials),
                stream_seed=777,
                probe_c_plus_override=int(acq_plus) if acq_plus is not None else None,
                phase_origin_tick=int(eng.tick),
            )
            sa1 = eng.state.edge_ch[0, :, sa_idx].detach()
            probes[m] = {
                "o_anticip_diff_hz": float(st_p["o_anticip_diff_hz"]),
                "o_ro_diff_hz": float(st_p["o_ro_diff_hz"]),
                "mean_e_rate_hz": float(st_p["mean_e_rate_hz"]),
                "nonfinite_ok": bool(st_p["nonfinite_ok"]),
                "canonical_unchanged_all": bool(tick_b == int(eng.tick) and torch.equal(sa0, sa1)),
                "weights_frozen_bitwise": bool(st_p["weights_frozen_bitwise_on_stream"]),
                "n_test_trials": int(secondary_probe_trials),
                "secondary_stream_only": True,
            }
        eng = None

    acq_curve = build_d1_acq_curve(life["contingent"], life["no_learning"]) if ("contingent" in life and "no_learning" in life) else []

    ckpt_check: dict[str, Any] = {"checked": False}
    if check_ckpt and "contingent" in post_sd:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="a3d_ckpt_")
        try:
            pth = Path(tmp_ctx.name) / "mid_life_ckpt.pt"
            org_post = A3DOrganism.from_state_dict(post_sd["contingent"], enable_logging=False)
            org_post.save_checkpoint(str(pth))
            r_org = A3DOrganism.from_checkpoint(str(pth), enable_logging=False)
            resumed_tick_ok = bool(int(r_org.lifetime_step) == int(org_post.lifetime_step) and int(r_org.lifetime_step) > 0 and not r_org.running)
            org_post.step_ticks(200)
            r_org.step_ticks(200)
            rep = org_post.bitwise_state_report(r_org)
            org_post.close_logs()
            r_org.close_logs()
            ckpt_check = {
                "checked": True,
                "resumed_tick_restored_not_zero_and_paused": resumed_tick_ok,
                "all_bitwise_after_200_more_ticks": bool(rep["all_equal"] and resumed_tick_ok),
                "mismatched_fields": [k for k, v in rep.items() if k != "all_equal" and not v],
            }
        finally:
            tmp_ctx.cleanup()

    cue_shas = {life[m]["cue_schedule_sha256"] for m in modes}
    m_env_main = [m for m in ("contingent", "no_learning", "zero_modulator") if m in life]
    m_env_shas = {life[m]["m_env_schedule_sha256"] for m in m_env_main}
    s_init_shas = {life[m].get("s_ampa_init_sha256") for m in modes if life[m].get("s_ampa_init_sha256") is not None}
    lifetime_monotonic = bool(
        all(life[m]["lifetime_step_delta"] == life[m]["expected_life_ticks"] and life[m]["n_episodic_resets"] == 0 and life[m]["tick_end"] > life[m]["tick_start"] for m in modes)
        and len({life[m]["tick_end"] for m in modes}) == 1
    )
    schedule_pairing = bool(len(cue_shas) == 1 and len(m_env_shas) == 1 and (len(s_init_shas) <= 1))

    out = {
        "life": {m: _compact_life(life[m]) for m in modes},
        "probes": probes,
        "acq_curve": acq_curve,
        "ckpt_bitwise": ckpt_check,
        "schedule_pairing_ok": schedule_pairing,
        "lifetime_monotonic_no_reset": lifetime_monotonic,
        "no_learning_s_ampa_unchanged": bool(life["no_learning"]["s_ampa_bitwise_unchanged"]) if "no_learning" in life else True,
        "zero_modulator_s_ampa_unchanged": bool(life["zero_modulator"]["s_ampa_bitwise_unchanged"]) if "zero_modulator" in life else True,
        "life_nonfinite_ok": bool(all(life[m]["nonfinite_ok"] for m in modes)),
        "probe_nonfinite_ok": bool(all(probes[m]["nonfinite_ok"] for m in probes)),
        "canonical_unchanged_all": bool(all(probes[m].get("canonical_unchanged_all", True) for m in probes)),
    }
    if "contingent" in probes and "no_learning" in probes:
        c_p, n_p = probes["contingent"], probes["no_learning"]
        out["cont_777_anticip_diff_hz"] = float(c_p["o_anticip_diff_hz"])
        out["nl_777_anticip_diff_hz"] = float(n_p["o_anticip_diff_hz"])
        out["cont_ind_anticip_diff_hz"] = float(c_p["ind_o_anticip_diff_hz"]) if c_p.get("ind_o_anticip_diff_hz") is not None else 0.0
        out["nl_ind_anticip_diff_hz"] = float(n_p["ind_o_anticip_diff_hz"]) if n_p.get("ind_o_anticip_diff_hz") is not None else 0.0
        out["cont_777_ro_diff_hz"] = float(c_p["o_ro_diff_hz"])
        out["nl_777_ro_diff_hz"] = float(n_p["o_ro_diff_hz"])
        out["gain_777"] = float(c_p["o_anticip_diff_hz"] - n_p["o_anticip_diff_hz"])
        out["gain_ind"] = float(out["cont_ind_anticip_diff_hz"] - out["nl_ind_anticip_diff_hz"])
        out["cont_mean_e_rate_hz"] = float(c_p["mean_e_rate_hz"])
        out["s_ampa_end_mean_cont"] = float(life["contingent"]["s_ampa_end_mean"])
        out["s_ampa_end_mean_nl"] = float(life["no_learning"]["s_ampa_end_mean"])
    if "shuffled_M_env" in probes:
        out["shuffled_777_anticip_diff_hz"] = float(probes["shuffled_M_env"]["o_anticip_diff_hz"])
    if "zero_modulator" in probes:
        out["zero_mod_777_anticip_diff_hz"] = float(probes["zero_modulator"]["o_anticip_diff_hz"])
    out["controls_ok"] = bool(
        out["no_learning_s_ampa_unchanged"] and schedule_pairing and lifetime_monotonic
        and out["life_nonfinite_ok"] and out["canonical_unchanged_all"]
    )
    return out


def worker_l1_seed(job: dict[str, Any]) -> dict[str, Any]:
    _setup_worker(int(job.get("num_threads", 1)))
    t0 = time.perf_counter()
    c0 = time.process_time()
    a3d_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    seed = int(job["seed"])
    init_org_sd = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
    st_sd0 = init_org_sd["engine_sd"]["state"]
    init_phys_sha = state_tree_sha256(
        {
            "cell_ch": st_sd0["cell_ch"], "edge_ch": st_sd0["edge_ch"], "edge_last_t": st_sd0["edge_last_t"],
            "spike_ring": st_sd0["spike_ring"], "m_env": st_sd0["m_env"], "tick": st_sd0["tick"],
        }
    )

    modes = list(job.get("modes", ["contingent", "no_learning"]))
    full_pm = tuple(job.get("full_probe_modes", ("contingent", "no_learning")))
    mech_lr = float(job["mech_lr"]) if job.get("mech_lr") is not None else float(a3d_cfg.task.mech_lr)

    res = run_one_life_and_probes(
        init_org_sd,
        modes=modes,
        n_life_trials=int(job.get("n_life_trials", 50)),
        n_test=int(job.get("n_test", 40)),
        n_fit=int(job.get("n_fit", 24)),
        secondary_probe_trials=int(job.get("secondary_probe_trials", 24)),
        full_probe_modes=full_pm,
        task_overrides={
            "cue_amplitude": float(a3d_cfg.task.cue_amplitude),
            "readout_tonic_conductance": float(a3d_cfg.task.readout_tonic_conductance),
        },
        mech_lr=mech_lr,
        check_ckpt=bool(job.get("check_ckpt", False)),
    )

    res["kind"] = str(job.get("kind", "l1"))
    res["grid_index"] = job.get("grid_index")
    res["init_phys_state_sha256"] = init_phys_sha
    res["seed"] = seed
    res["mech_lr"] = float(mech_lr)
    res["n_life_trials"] = int(job.get("n_life_trials", 50))
    res["n_episodic_resets"] = 0
    cfg_sha_eff = canonical_json_sha256(init_org_sd["a3d_config_dict"]) if job.get("stage") == "gate" else None
    a3d_cfg_eff = a3d_cfg.with_task_updates({"mech_lr": mech_lr})
    eff_cfg_sha = a3d_cfg_eff.config_sha256()
    res["a3d_cfg_sha256_nominal"] = a3d_cfg.config_sha256()
    res["effective_a3d_cfg_sha256"] = eff_cfg_sha
    res["expected_frozen_config_sha256"] = job.get("expected_frozen_config_sha256")
    if job.get("expected_frozen_config_sha256") is not None:
        # Official gate: nominal frozen config must equal expected and effective overrides must be no-ops.
        res["frozen_config_sha_match"] = bool(
            a3d_cfg.config_sha256() == str(job["expected_frozen_config_sha256"])
            and eff_cfg_sha == str(job["expected_frozen_config_sha256"])
        )
    else:
        res["frozen_config_sha_match"] = True
    _ = cfg_sha_eff

    eng0 = build_engine_from_org_sd(init_org_sd, device="cpu")
    topo_sha = topology_arrays_sha256(eng0.topo)
    res["topology_sha256"] = topo_sha
    res["wall_sec"] = float(time.perf_counter() - t0)
    res["cpu_sec"] = float(time.process_time() - c0)

    conv_ev = (
        f"mean paired gain vs no_learning on o_anticip: 777={res.get('gain_777', 0.0):.3f} Hz, ind={res.get('gain_ind', 0.0):.3f} Hz"
        if "gain_777" in res else "life arms completed"
    )
    manifest = build_base_manifest(
        eng0,
        eng0.rule,
        seed=seed,
        code_version=code_version(),
        comparison_type="unmatched_prediction",
        convergence_evidence=conv_ev,
        causal_ablation_evidence="mechanistic A paired life controls (no_learning, shuffled_M_env, zero_modulator); frozen clones plasticity=False",
        extra={
            "bptt_horizon_ms": 0.0,
            "effective_a3d_config_sha256": eff_cfg_sha,
            "expected_frozen_config_sha256": job.get("expected_frozen_config_sha256"),
            "topology_sha256": topo_sha,
            "stage": str(job.get("stage", "l1")),
            "device": "cpu",
            "wall_time_sec": res["wall_sec"],
            "cpu_time_sec": res["cpu_sec"],
        },
    )
    res["manifest"] = manifest
    eng0 = None
    gc.collect()
    return res


def _window_life_stats(org: A3DOrganism, prev_e_cum: float, window_start_tick: int) -> dict[str, Any]:
    st = org.engine.state
    sa_idx = org.engine.reg.e_idx("s_ampa")
    sg_idx = org.engine.reg.e_idx("s_gaba")
    sa = st.edge_ch[0, :, sa_idx]
    dt = org.dt_ms
    n_t = max(1, int(org.engine.tick) - int(window_start_tick))
    e_rate = (float(org.e_spikes_cum) - float(prev_e_cum)) / max(1, org.n_exc_cells) / max(1e-9, n_t * dt / 1000.0)
    try:
        import psutil
        rss_mb = float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))
    except Exception:
        rss_mb = 0.0
    return {
        "tick_end": int(org.engine.tick),
        "window_e_rate_hz": float(e_rate),
        "s_ampa_mean": float(sa.mean().detach().item()),
        "s_ampa_min": float(sa.min().detach().item()),
        "s_ampa_max": float(sa.max().detach().item()),
        "s_gaba_mean": float(st.edge_ch[0, :, sg_idx].mean().detach().item()),
        "rss_mb": float(rss_mb),
    }


def worker_longrun_u(job: dict[str, Any]) -> dict[str, Any]:
    _setup_worker(int(job.get("num_threads", 1)))
    a3d_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    seed = int(job["seed"])
    init_org_sd = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
    org = A3DOrganism.from_state_dict(init_org_sd, enable_logging=False)
    org._record_major_flag = True
    org.rule.recording_enabled = True

    total_ticks = int(job.get("total_ticks", 100000))
    window = int(job.get("window_ticks", 10000))
    u_ckpt_ticks = {int(x) for x in job.get("u_periodic_ckpt_ticks", [20000, 40000, 60000, 80000])}
    u_ckpt_ticks.add(int(job.get("split_tick", 40000)))
    u_ckpt_ticks = {t for t in u_ckpt_ticks if 0 < t <= total_ticks}
    probe_trials = int(job.get("probe_trials", 40))
    probe_fit_trials = int(job.get("probe_fit_trials", 24))
    ckpt_dir = Path(job["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dense0 = int(org.engine.state.counters.get("dense_all_edge_passes", 0))
    erows0 = int(org.engine.state.counters.get("edge_rows_materialized", 0))
    sa_idx = org.engine.reg.e_idx("s_ampa")
    s0_hash = hashlib.sha256(org.engine.state.edge_ch[0, :, sa_idx].detach().cpu().numpy().tobytes()).hexdigest()
    topo_src0 = org.engine.topo.edge_src.detach().cpu().clone()
    tb_bytes0 = int(sum(t.numel() * t.element_size() for t in (org.engine.state.cell_ch, org.engine.state.edge_ch, org.engine.state.spike_ring)))

    windows: list[dict[str, Any]] = []
    step_wall = 0.0
    step_cpu = 0.0
    save_ms_total = 0.0
    prev_e = float(org.e_spikes_cum)
    t_mark = int(org.engine.tick)
    n_done = 0
    t_start_all = time.perf_counter()
    while n_done < total_ticks:
        chunk = min(window, total_ticks - n_done)
        w_start_tick = int(org.engine.tick)
        ta = time.perf_counter()
        ca = time.process_time()
        org.step_ticks(chunk)
        step_cpu += time.process_time() - ca
        step_wall += time.perf_counter() - ta
        w = _window_life_stats(org, prev_e, w_start_tick)
        prev_e = float(org.e_spikes_cum)
        windows.append(w)
        n_done += chunk
        if int(org.engine.tick) in u_ckpt_ticks:
            ms_ck = org.save_checkpoint(str(ckpt_dir / f"U_step_{int(org.engine.tick)}.pt"))["ms"]
            save_ms_total += float(ms_ck)
        if org.diverged:
            break

    t_life_end = time.perf_counter() - t_start_all
    u_ck_path = ckpt_dir / f"U_final_{int(org.engine.tick)}.pt"
    ms_ck = org.save_checkpoint(str(u_ck_path))["ms"]
    save_ms_total += float(ms_ck)

    acq_c_plus = int(org.task.rewarded_cue_in_block(0))
    tp = time.perf_counter()
    pr = probe_a3d_frozen_clone(org.engine, n_trials=probe_trials, stream_seed=777, n_fit_trials=probe_fit_trials, fit_stream_seed=778, probe_c_plus_override=acq_c_plus, phase_origin_tick=int(org.engine.tick))
    probe_wall = time.perf_counter() - tp

    st = org.engine.state
    e_rates = [float(w["window_e_rate_hz"]) for w in windows]
    e_total_rate = float(org.e_spikes_cum) / max(1, org.n_exc_cells) / max(1e-9, (int(org.engine.tick)) * org.dt_ms / 1000.0)
    tb_bytes1 = int(sum(t.numel() * t.element_size() for t in (org.engine.state.cell_ch, org.engine.state.edge_ch, org.engine.state.spike_ring)))
    topo_unchanged = bool(torch.equal(topo_src0, org.engine.topo.edge_src.detach().cpu()) and int(topo_src0.numel()) == int(org.engine.E))

    summary = {
        "role": "U_uninterrupted",
        "seed": seed,
        "condition": org.condition,
        "lifetime_step_end": int(org.engine.tick),
        "tick_monotonic_expected": int(org.engine.tick) == int(total_ticks),
        "n_episodic_resets": int(org.n_episodic_resets),
        "nonfinite_ok": bool(not org.diverged and org.check_nonfinite()),
        "diverged": bool(org.diverged),
        "mean_e_rate_hz_overall": float(e_total_rate),
        "first_10k_e_rate_hz": float(e_rates[0]) if e_rates else 0.0,
        "last_10k_e_rate_hz": float(e_rates[-1]) if e_rates else 0.0,
        "last_to_first_10k_e_rate_ratio": float(e_rates[-1] / max(1e-9, e_rates[0])) if e_rates else 0.0,
        "window_e_rates_hz": e_rates,
        "window_s_ampa_means": [float(w["s_ampa_mean"]) for w in windows],
        "s_ampa_mean_overall_end": float(org.engine.state.edge_ch[0, :, sa_idx].mean().detach().item()),
        "s_ampa_window_min_of_means": min(float(w["s_ampa_mean"]) for w in windows) if windows else 0.0,
        "s_ampa_window_max_of_means": max(float(w["s_ampa_mean"]) for w in windows) if windows else 0.0,
        "s_min_bound": float(org.mc_cfg.plasticity.s_min),
        "s_max_ampa": float(org.mc_cfg.plasticity.s_max_ampa),
        "s_ampa_mean_within_bounds": bool(all(org.mc_cfg.plasticity.s_min <= float(w["s_ampa_mean"]) <= org.mc_cfg.plasticity.s_max_ampa and float(w["s_ampa_mean"]) < 0.98 * org.mc_cfg.plasticity.s_max_ampa for w in windows)),
        "spatial_index_rebuild_count": int(org.spatial.rebuild_count),
        "geometry_version": 1,
        "dense_all_edge_passes_delta": int(st.counters.get("dense_all_edge_passes", 0)) - dense0,
        "edge_rows_materialized_delta": int(st.counters.get("edge_rows_materialized", 0)) - erows0,
        "E_fixed": int(org.engine.E),
        "edge_rows_materialized_fraction_of_edge_ticks": float((int(st.counters.get("edge_rows_materialized", 0)) - erows0) / max(1.0, float(org.engine.E) * float(max(1, org.engine.tick)))),
        "tensor_state_bytes_constant": bool(tb_bytes0 == tb_bytes1),
        "s_ampa_initial_hash": s0_hash,
        "topology_unchanged_weight_only": topo_unchanged,
        "rss_mb_max_observed": max(float(w["rss_mb"]) for w in windows) if windows else 0.0,
        "rss_mb_end": float(windows[-1]["rss_mb"]) if windows else 0.0,
        "wall_total_s_excluding_final_probe": float(t_life_end),
        "pure_step_wall_s": float(step_wall),
        "pure_step_cpu_s": float(step_cpu),
        "pure_ticks_per_wall_s": float((int(org.engine.tick)) / max(1e-9, step_wall)),
        "checkpoint_save_ms_total": float(save_ms_total),
        "probe_wall_s": float(probe_wall),
        "final_checkpoint_path": str(u_ck_path),
        "probe_777": _compact_probe(pr),
        "windows": windows,
        "config_sha256": a3d_cfg.config_sha256(),
        "topology_sha256": topology_arrays_sha256(org.engine.topo),
        "bptt_horizon_ms": 0.0,
        "bptt_note": "Arm A has zero parameters and zero backprop/BPTT horizon (bptt_horizon_ms=0.0); 100,000 ms life is orders of magnitude longer than any prior 20,000 ms closed-loop training rollout.",
    }
    summary["kind"] = str(job.get("kind", "longrun_u"))
    org.close_logs()
    return summary


def worker_longrun_r(job: dict[str, Any]) -> dict[str, Any]:
    _setup_worker(int(job.get("num_threads", 1)))
    a3d_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    seed = int(job["seed"])
    init_org_sd = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
    org_r = A3DOrganism.from_state_dict(init_org_sd, enable_logging=False)
    org_r._record_major_flag = True
    org_r.rule.recording_enabled = True

    split_tick = int(job.get("split_tick", 40000))
    total_ticks = int(job.get("total_ticks", 100000))
    window = int(job.get("window_ticks", 10000))
    ckpt_dir = Path(job["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    erows0 = int(org_r.engine.state.counters.get("edge_rows_materialized", 0))
    dense0 = int(org_r.engine.state.counters.get("dense_all_edge_passes", 0))
    windows: list[dict[str, Any]] = []
    step_wall = 0.0
    step_cpu = 0.0
    save_ms_total = 0.0
    prev_e = float(org_r.e_spikes_cum)
    probe_trials = int(job.get("probe_trials", 40))
    probe_fit_trials = int(job.get("probe_fit_trials", 24))

    def run_to(target_tick: int) -> None:
        nonlocal step_wall, step_cpu, prev_e
        while int(org_r.engine.tick) < target_tick and not org_r.diverged:
            chunk = min(window, target_tick - int(org_r.engine.tick))
            w_start_tick = int(org_r.engine.tick)
            ta = time.perf_counter()
            ca = time.process_time()
            org_r.step_ticks(chunk)
            step_cpu += time.process_time() - ca
            step_wall += time.perf_counter() - ta
            w = _window_life_stats(org_r, prev_e, w_start_tick)
            prev_e = float(org_r.e_spikes_cum)
            windows.append(w)

    t0_all = time.perf_counter()
    run_to(split_tick)
    r_mid_path = ckpt_dir / f"R_mid_{split_tick}.pt"
    save_ms_total += float(org_r.save_checkpoint(str(r_mid_path))["ms"])
    tick_at_save = int(org_r.engine.tick)

    # Fresh organism from checkpoint file (exact lifetime restore, paused after resume, never tick 0).
    r_resumed = A3DOrganism.from_checkpoint(str(r_mid_path), enable_logging=False, device="cpu")
    r_resumed._record_major_flag = True
    r_resumed.rule.recording_enabled = True
    resume_tick_restored = int(r_resumed.engine.tick) == tick_at_save and tick_at_save == split_tick and tick_at_save > 0
    running_false_after_resume = not bool(r_resumed.running)
    # Step the RESUMED object (swap reference only after verifying resume fields).
    org_r.close_logs()
    org_r = r_resumed
    run_to(total_ticks)

    t_life_end = time.perf_counter() - t0_all
    r_fin_path = ckpt_dir / f"R_final_{int(org_r.engine.tick)}.pt"
    save_ms_total += float(org_r.save_checkpoint(str(r_fin_path))["ms"])

    acq_c_plus = int(org_r.task.rewarded_cue_in_block(0))
    tp = time.perf_counter()
    pr = probe_a3d_frozen_clone(org_r.engine, n_trials=probe_trials, stream_seed=777, n_fit_trials=probe_fit_trials, fit_stream_seed=778, probe_c_plus_override=acq_c_plus, phase_origin_tick=int(org_r.engine.tick))
    probe_wall = time.perf_counter() - tp

    st = org_r.engine.state
    sa_idx = org_r.engine.reg.e_idx("s_ampa")
    summary = {
        "role": "R_resumed_at_mid_life",
        "seed": seed,
        "condition": org_r.condition,
        "split_tick": split_tick,
        "tick_at_checkpoint_save": tick_at_save,
        "lifetime_step_end": int(org_r.engine.tick),
        "tick_monotonic_expected": int(org_r.engine.tick) == int(total_ticks),
        "resume_tick_restored_exact_not_zero": bool(resume_tick_restored),
        "running_false_after_resume": bool(running_false_after_resume),
        "r_s_ampa_after_mid_step_equal_before_resume_check_tick": int(tick_at_save),
        "n_episodic_resets": int(org_r.n_episodic_resets),
        "nonfinite_ok": bool(not org_r.diverged and org_r.check_nonfinite()),
        "diverged": bool(org_r.diverged),
        "mean_e_rate_hz_overall": float(org_r.e_spikes_cum / max(1, org_r.n_exc_cells) / max(1e-9, total_ticks * org_r.dt_ms / 1000.0)),
        "window_e_rates_hz": [float(w["window_e_rate_hz"]) for w in windows],
        "window_s_ampa_means": [float(w["s_ampa_mean"]) for w in windows],
        "spatial_index_rebuild_count": int(org_r.spatial.rebuild_count),
        "s_min_bound": float(org_r.mc_cfg.plasticity.s_min),
        "s_max_ampa": float(org_r.mc_cfg.plasticity.s_max_ampa),
        "s_ampa_window_min_of_means": min(float(w["s_ampa_mean"]) for w in windows) if windows else 0.0,
        "s_ampa_window_max_of_means": max(float(w["s_ampa_mean"]) for w in windows) if windows else 0.0,
        "dense_all_edge_passes_delta": int(st.counters.get("dense_all_edge_passes", 0)) - dense0,
        "edge_rows_materialized_delta": int(st.counters.get("edge_rows_materialized", 0)) - erows0,
        "E_end": int(org_r.engine.E),
        "rss_mb_max_observed": max(float(w["rss_mb"]) for w in windows) if windows else 0.0,
        "wall_total_s_excluding_final_probe": float(t_life_end),
        "pure_step_wall_s": float(step_wall),
        "pure_step_cpu_s": float(step_cpu),
        "checkpoint_save_ms_total": float(save_ms_total),
        "probe_wall_s": float(probe_wall),
        "mid_checkpoint_path": str(r_mid_path),
        "final_checkpoint_path": str(r_fin_path),
        "probe_777": _compact_probe(pr),
        "config_sha256": a3d_cfg.config_sha256(),
        "topology_sha256": topology_arrays_sha256(org_r.engine.topo),
        "bptt_horizon_ms": 0.0,
    }
    org_r.close_logs()
    summary["kind"] = str(job.get("kind", "longrun_r"))
    return summary


def compare_org_payloads_bitwise(sd_a: dict[str, Any], sd_b: dict[str, Any]) -> dict[str, Any]:
    """Pure payload-level bitwise comparison of two `A3DOrganism.state_dict()` payloads (excludes EventBus log buffer)."""
    mismatches: list[str] = []
    ea, eb = sd_a["engine_sd"], sd_b["engine_sd"]
    sa, sb = ea["state"], eb["state"]
    for k in ("tick",):
        if int(sa[k]) != int(sb[k]):
            mismatches.append(f"state.{k}")
    for k in ("cell_ch", "edge_ch", "edge_last_t", "spike_ring", "m_env", "m_env_prev"):
        if not torch.equal(sa[k], sb[k]):
            mismatches.append(f"state.{k}")
    if sa.get("counters") != sb.get("counters"):
        mismatches.append("state.counters")
    ta, tb = sa["topology"], sb["topology"]
    for k in ("positions", "edge_src", "edge_dst", "edge_delay", "edge_len_um", "edge_src_is_exc"):
        if not torch.equal(ta[k], tb[k]):
            mismatches.append(f"topology.{k}")
    if int(ta["L"]) != int(tb["L"]):
        mismatches.append("topology.L")
    for rk in ("rng_bg", "rng_release"):
        if not torch.equal(ea[rk]["torch_state"], eb[rk]["torch_state"]):
            mismatches.append(f"{rk}.torch_state")
    exa, exb = sd_a["organism_extra"], sd_b["organism_extra"]
    for k in ("edge_birth_step", "edge_last_active"):
        if not torch.equal(exa[k], exb[k]):
            mismatches.append(f"organism_extra.{k}")
    for k in ("alive_mask", "silenced_mask"):
        if not np.array_equal(exa[k], exb[k]):
            mismatches.append(f"organism_extra.{k}")
    if not torch.equal(exa["rng_struct"]["torch_state"], exb["rng_struct"]["torch_state"]):
        mismatches.append("rng_struct.torch_state")
    if exa["rng_struct"]["np_state"] != exb["rng_struct"]["np_state"]:
        mismatches.append("rng_struct.np_state")
    for k in ("lifetime_counters", "cumulative_pruned_by_cause", "cumulative_born_by_cause"):
        if exa[k] != exb[k]:
            mismatches.append(f"organism_extra.{k}")
    if ea.get("task") != eb.get("task"):
        mismatches.append("task.state_dict")
    if exa["online_state"]["rate_ema_hz"].tolist() != exb["online_state"]["rate_ema_hz"].tolist():
        mismatches.append("online_state.rate_ema_hz")
    if exa["online_state"]["life_trial_o_anticip_rates"] != exb["online_state"]["life_trial_o_anticip_rates"]:
        mismatches.append("online_state.life_trial_o_anticip_rates")
    return {
        "all_bitwise": len(mismatches) == 0,
        "mismatch_fields": mismatches,
        "n_fields_checked": 22,
        "excluded_nonphysics_fields": ["engine_sd.events (EventBus ring bookkeeping; checkpoint save/resume events differ by design)"],
    }


def worker_extra_resume_audit(job: dict[str, Any]) -> dict[str, Any]:
    """Extra resume checks at off-trial tick, right after M_env onset, and after manual reward_pulse command."""
    _setup_worker(int(job.get("num_threads", 1)))
    a3d_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    init_org_sd = load_checkpoint_file(str(job["init_org_sd_path"]), map_location="cpu")
    end_total = int(job.get("extra_resume_total_ticks", 9000))
    mc_cfg_e = build_mc_config(a3d_cfg, organism_seed=int(init_org_sd["organism_seed"]))
    dt_ms = float(mc_cfg_e.plant.dt_ms)
    period_ticks = max(1, int(round(float(a3d_cfg.task.period_ms) / dt_ms)))
    out_start_ticks = int(round((float(a3d_cfg.task.sensory_delay_ms) + float(a3d_cfg.task.cue_duration_ms) + float(a3d_cfg.task.reward_delay_ms)) / dt_ms))
    onset_after_tick = min(max(10, period_ticks + out_start_ticks + 1), max(12, end_total - 20))
    case_specs = (
        ("off_trial_tick", min(4321, max(10, end_total // 3)), False),
        ("post_m_env_onset_consolidation_tick", onset_after_tick, False),
        ("manual_reward_pulse_active", min(5123, max(10, end_total // 2)), True),
    )
    out_cases = []
    with tempfile.TemporaryDirectory(prefix="a3d_extra_resume_") as td:
        for label, split_t_raw, pulse_before_save in case_specs:
            split_t = int(min(int(split_t_raw), max(5, end_total - 10)))
            u = A3DOrganism.from_state_dict(init_org_sd, enable_logging=False)
            r = A3DOrganism.from_state_dict(init_org_sd, enable_logging=False)
            if pulse_before_save:
                for o in (u, r):
                    o.task.manual_m_val = 0.75
                    o.task.manual_m_ticks = 30
            u.step_ticks(split_t)
            ck_path = str(Path(td) / f"{label}.pt")
            u.save_checkpoint(ck_path)
            r_fresh = A3DOrganism.from_checkpoint(ck_path, enable_logging=False)
            # Also compare direct load_state_dict into second prebuilt organism.
            r.load_state_dict(load_checkpoint_file(ck_path, map_location="cpu"))
            rem = max(0, end_total - split_t)
            u.step_ticks(rem)
            r.step_ticks(rem)
            r_fresh.step_ticks(rem)
            rep1 = compare_org_payloads_bitwise(u.state_dict(), r.state_dict())
            rep2 = compare_org_payloads_bitwise(u.state_dict(), r_fresh.state_dict())
            out_cases.append(
                {
                    "case": label,
                    "split_tick": int(split_t),
                    "end_tick": int(u.lifetime_step),
                    "resume_into_existing_all_bitwise": bool(rep1["all_bitwise"]),
                    "resume_from_file_fresh_all_bitwise": bool(rep2["all_bitwise"]),
                    "lifetime_step_monotonic": bool(int(u.lifetime_step) == split_t + rem),
                }
            )
            u.close_logs()
            r.close_logs()
            r_fresh.close_logs()
    return {
        "kind": "extra_resume_audit",
        "cases": out_cases,
        "all_pass": bool(all(c["resume_into_existing_all_bitwise"] and c["resume_from_file_fresh_all_bitwise"] and c["lifetime_step_monotonic"] for c in out_cases)),
    }


def _validate_reused_l0_rows(l0_raw: list[dict[str, Any]], expected_jobs: list[dict[str, Any]], topology_sha: str) -> bool:
    """Validate persisted L0 rows match every expected (grid_index, seed) job with exact cfg & topology SHA."""
    expected_keys = {(int(j["grid_index"]), int(j["seed"])): str(j["cfg_sha256_expected"]) for j in expected_jobs}
    got_keys: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in l0_raw:
        k = (int(r["grid_index"]), int(r["seed"]))
        got_keys.setdefault(k, []).append(r)
    if set(got_keys.keys()) != set(expected_keys.keys()):
        raise ValueError(f"persisted L0 keys mismatch expected: missing={set(expected_keys) - set(got_keys)}, extra={set(got_keys) - set(expected_keys)}")
    for k, exp_sha in expected_keys.items():
        rs = got_keys[k]
        if len(rs) != 1:
            raise ValueError(f"duplicate persisted L0 rows for key {k}: {len(rs)}")
        r = rs[0]
        if str(r.get("cfg_sha256")) != exp_sha:
            raise ValueError(f"cfg_sha256 mismatch on reused L0 row {k}: {r.get('cfg_sha256')} != {exp_sha}")
        if str(r.get("topology_sha256")) != str(topology_sha):
            raise ValueError(f"topology_sha256 mismatch on reused L0 row {k}")
    return True


def worker_step2_dispatch(job: dict[str, Any]) -> dict[str, Any]:
    kind = str(job.get("dispatch", job.get("kind", "")))
    if kind in ("l0", "l0_calib", "l0_official"):
        return worker_l0_seed(job)
    if kind in ("l1", "l1_calib", "l1_official"):
        return worker_l1_seed(job)
    if kind == "longrun_u":
        return worker_longrun_u(job)
    if kind == "longrun_r":
        return worker_longrun_r(job)
    if kind == "sparse_scaling":
        return worker_sparse_scaling(job)
    if kind == "extra_resume_audit":
        return worker_extra_resume_audit(job)
    raise ValueError(f"unknown Step 2 dispatch kind {kind!r}")


def worker_sparse_scaling(job: dict[str, Any]) -> dict[str, Any]:
    from ncalive_brain.microcircuit.a3d_config import scale_a3d_scaffold_size

    _setup_worker(int(job.get("num_threads", 1)))
    base_cfg = A3DConfig.from_dict(job["a3d_cfg_dict"])
    seed = int(job.get("seed", 1000301))
    rows: list[dict[str, Any]] = []
    n_values = [int(x) for x in job.get("scaling_n_values", [1000, 2000, 4000])]
    base_n = int(base_cfg.scaffold.num_cells)
    base_mean_in_deg = float(base_cfg.scaffold.mean_in_degree)
    for n_cells in n_values:
        gc.collect()
        cfg = scale_a3d_scaffold_size(base_cfg, n_cells) if n_cells != base_n else A3DConfig.from_dict(base_cfg.to_dict())
        cfg.scaffold.mean_in_degree = base_mean_in_deg  # mean_in_degree prior held fixed across N (charter Step 2 scaling rule)
        cfg.validate()
        tb0 = time.perf_counter()
        org = A3DOrganism(a3d_cfg=cfg, seed=seed, condition="weight_only", enable_logging=False, major_weight_logging=False)
        build_s = time.perf_counter() - tb0
        org.plasticity_enabled = True
        org.step_ticks(100)
        e_rows0 = int(org.engine.state.counters.get("edge_rows_materialized", 0))
        n_timed = int(job.get("timed_ticks", 2000))
        ta = time.perf_counter()
        ca = time.process_time()
        org.step_ticks(n_timed)
        wall = time.perf_counter() - ta
        cpu = time.process_time() - ca

        try:
            import psutil
            rss_mb = float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))
        except Exception:
            rss_mb = 0.0

        st = org.engine.state
        topo = org.engine.topo
        tb_bytes = int(sum(t.numel() * t.element_size() for t in (st.cell_ch, st.edge_ch, st.edge_last_t, st.spike_ring)))
        topo_t = [topo.positions, topo.edge_src, topo.edge_dst, topo.edge_delay, topo.edge_len_um, topo.edge_src_is_exc, topo.group_ptr, topo.group_pad, topo.dst_pad, topo.dst_offsets, topo.dst_order, topo.out_offsets, topo.out_order]
        topo_bytes = int(sum(t.numel() * t.element_size() for t in topo_t))
        no_dense = True
        try:
            assert_no_dense_node_pair_tensors(st.state_dict(), int(n_cells), path=f"state_{n_cells}")
            assert_no_dense_node_pair_tensors({k: getattr(topo, k) for k in ("positions", "group_ptr", "group_pad", "dst_pad", "dst_offsets")}, int(n_cells), path=f"topo_{n_cells}")
        except AssertionError:
            no_dense = False

        rows.append(
            {
                "N": int(n_cells),
                "E": int(org.engine.E),
                "E_over_N": float(org.engine.E / max(1, n_cells)),
                "scaffold_build_wall_s": float(build_s),
                "timed_ticks": n_timed,
                "ticks_per_wall_s": float(n_timed / max(1e-9, wall)),
                "ticks_per_cpu_s": float(n_timed / max(1e-9, cpu)),
                "ms_cpu_per_tick": float(cpu / max(1, n_timed) * 1000.0),
                "cell_edge_state_tensor_bytes": tb_bytes,
                "state_tensor_bytes_per_edge": float(tb_bytes / max(1, org.engine.E)),
                "topo_tensor_bytes": topo_bytes,
                "topo_bytes_per_edge": float(topo_bytes / max(1, org.engine.E)),
                "rss_mb": float(rss_mb),
                "no_dense_node_pair_tensors": bool(no_dense),
                "spatial_index_rebuild_count": int(org.spatial.rebuild_count),
                "edge_rows_materialized_delta": int(st.counters.get("edge_rows_materialized", 0)) - e_rows0,
                "mean_in_degree_target": float(cfg.scaffold.mean_in_degree),
            }
        )
        org.close_logs()
        del org
        gc.collect()

    rows_sorted = sorted(rows, key=lambda r: int(r["N"]))
    r_min = rows_sorted[0] if rows_sorted else None
    r_max = rows_sorted[-1] if rows_sorted else None
    ratios = {}
    if r_min is not None and r_max is not None and r_max["N"] != r_min["N"]:
        ratios = {
            "n_min": int(r_min["N"]), "n_max": int(r_max["N"]),
            "E_max_over_E_min": float(r_max["E"] / max(1, r_min["E"])),
            "state_bytes_max_over_min": float(r_max["cell_edge_state_tensor_bytes"] / max(1, r_min["cell_edge_state_tensor_bytes"])),
            "state_bytes_per_edge_ratio_max_to_min": float(r_max["state_tensor_bytes_per_edge"] / max(1e-9, r_min["state_tensor_bytes_per_edge"])),
            "topo_bytes_per_edge_ratio_max_to_min": float(r_max["topo_bytes_per_edge"] / max(1e-9, r_min["topo_bytes_per_edge"])),
            "rss_ratio_max_to_min": float(r_max["rss_mb"] / max(1e-9, r_min["rss_mb"])) if r_min["rss_mb"] > 0 else None,
        }
    e_over_n_vals = [float(r["E_over_N"]) for r in rows_sorted]
    return {
        "kind": "sparse_scaling",
        "rows": rows_sorted,
        "ratios_max_vs_min": ratios,
        "mean_in_degree_held_fixed": float(base_mean_in_deg),
        "E_over_N_spread_frac": float((max(e_over_n_vals) - min(e_over_n_vals)) / max(1e-9, sum(e_over_n_vals) / len(e_over_n_vals))) if e_over_n_vals else 1.0,
        "all_no_dense_node_pair_tensors": bool(all(r["no_dense_node_pair_tensors"] for r in rows)),
        "all_spatial_rebuild_once": bool(all(r["spatial_index_rebuild_count"] == 1 for r in rows)),
        "linear_in_E_bytes_check_ok": bool(ratios and abs(ratios["state_bytes_per_edge_ratio_max_to_min"] - 1.0) < 0.05 and abs(ratios["topo_bytes_per_edge_ratio_max_to_min"] - 1.0) < 0.20),
    }


def evaluate_longrun_summaries(
    u: dict[str, Any],
    r: dict[str, Any],
    sc: dict[str, Any],
    extra_res: dict[str, Any],
    u_mid_sd: dict[str, Any] | None,
    r_mid_sd: dict[str, Any] | None,
    u_fin_sd: dict[str, Any],
    r_fin_sd: dict[str, Any],
    total_ticks: int,
    split_tick: int,
) -> dict[str, Any]:
    """Pure parent aggregation of Step 2 longrun Pool results (unit-tested in-process on tiny N)."""
    fin_cmp = compare_org_payloads_bitwise(u_fin_sd, r_fin_sd)
    mid_cmp = {"checked": False, "all_bitwise": False}
    if u_mid_sd is not None and r_mid_sd is not None:
        mid_cmp = compare_org_payloads_bitwise(u_mid_sd, r_mid_sd)
        mid_cmp["checked"] = True

    probe_keys = ("o_anticip_diff_hz", "o_ro_diff_hz", "o_postcue_diff_hz", "mean_e_rate_hz", "ridge_acc")
    probe_identical = bool(all(float(u["probe_777"][k]) == float(r["probe_777"][k]) for k in probe_keys))

    def _stab_pass(s: dict[str, Any]) -> tuple[bool, dict[str, bool]]:
        smin, smax = float(s["s_min_bound"]), float(s["s_max_ampa"])
        win_means = list(s["window_s_ampa_means"])
        chk = {
            "nonfinite_ok": bool(s["nonfinite_ok"]) and not bool(s["diverged"]),
            "lifetime_step_end_matches_target": int(s["lifetime_step_end"]) == int(total_ticks) and bool(s["tick_monotonic_expected"]),
            "zero_episodic_resets": int(s["n_episodic_resets"]) == 0,
            "mean_e_rate_overall_in_0_5_to_45": 0.5 <= float(s["mean_e_rate_hz_overall"]) <= 45.0,
            "last_window_e_rate_in_0_5_to_45": 0.5 <= float(s["window_e_rates_hz"][-1]) <= 45.0,
            "spatial_index_rebuild_count_is_1": int(s["spatial_index_rebuild_count"]) == 1,
            "zero_dense_all_edge_passes": int(s["dense_all_edge_passes_delta"]) == 0,
            "s_ampa_window_means_within_bounds_not_saturated": bool(win_means) and all(smin <= m <= smax and m < 0.98 * smax for m in win_means),
        }
        if s["role"] == "U_uninterrupted":
            chk["last_10k_e_rate_in_0_5_to_45"] = 0.5 <= float(s["last_10k_e_rate_hz"]) <= 45.0
            chk["last_to_first_10k_ratio_in_bounds"] = 0.25 <= float(s["last_to_first_10k_e_rate_ratio"]) <= 4.0
            chk["s_ampa_means_within_bounds_not_saturated"] = bool(s["s_ampa_mean_within_bounds"])
            chk["edge_materialization_fraction_lt_0_05"] = float(s["edge_rows_materialized_fraction_of_edge_ticks"]) < 0.05
            chk["tensor_state_bytes_constant"] = bool(s["tensor_state_bytes_constant"])
            chk["topology_unchanged_weight_only"] = bool(s["topology_unchanged_weight_only"])
        return bool(all(chk.values())), chk

    stab_u_ok, stab_u_chk = _stab_pass(u)
    stab_r_ok, stab_r_chk = _stab_pass(r)
    resume_ok = bool(
        r["resume_tick_restored_exact_not_zero"] and r["running_false_after_resume"]
        and bool(mid_cmp.get("checked")) and bool(mid_cmp.get("all_bitwise"))
        and fin_cmp["all_bitwise"] and probe_identical
    )
    scaling_ok = bool(
        sc["linear_in_E_bytes_check_ok"] and sc["all_no_dense_node_pair_tensors"]
        and sc["all_spatial_rebuild_once"] and float(sc["E_over_N_spread_frac"]) < 0.05
    )
    longrun_pass = bool(stab_u_ok and stab_r_ok and resume_ok and scaling_ok and extra_res["all_pass"])
    return {
        "stability_u_checks": stab_u_chk,
        "stability_r_checks": stab_r_chk,
        "stability_u_pass": stab_u_ok,
        "stability_r_pass": stab_r_ok,
        "mid_split_checkpoint_bitwise_comparison": mid_cmp,
        "final_checkpoint_bitwise_comparison": fin_cmp,
        "final_frozen_probe_777_metrics_identical_U_vs_R": probe_identical,
        "resume_and_continuation_bitwise_pass": resume_ok,
        "sparse_scaling_pass": scaling_ok,
        "step2_longrun_pass": longrun_pass,
    }
