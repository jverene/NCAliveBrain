#!/usr/bin/env python3
"""R1 mechanism admission experiments under pre-registered complexity-budget contracts.

Protocol (AGENTS.md rule 11, UNIFIED_MICROCIRCUIT.md sec 10, D35):
1. `--part preregister` writes all 8 contracts with status='proposed' to
   docs/data/mechanism_admissions.json BEFORE any ablation is run (commit this file first).
2. `--part run --mech <name|all>` runs paired ablations (flag True vs False from same seed and
   identical initial plant/graph except the flag; joint spine/birth arms explicitly labelled
   joint) on >=5 seeds via self-boosted spawn workers, checks pre-registered expected_gain and
   kill_criterion, and calls MechanismAdmissionLedger.record_result (kill overrides pass).
   Rejected mechanisms are left default False and reported honestly.
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.provenance import MechanismAdmissionLedger
from ncalive_brain.microcircuit.structural import lesion_edges


def boost_self() -> None:
    try:
        subprocess.run(["taskpolicy", "-B", "-p", str(__import__("os").getpid())], capture_output=True, check=False)
    except Exception:
        pass


MECHANISM_CONTRACTS: list[dict[str, Any]] = [
    {
        "mechanism": "adaptation",
        "question": "Does spike-frequency adaptation produce firing-rate adaptation (early-to-late driven rate drop) beyond passive/refractory transients without silencing or destabilizing the circuit?",
        "expected_gain": {
            "metric": "adaptation_index_early_minus_late_over_early (paired True minus False mean on driven probe)",
            "threshold_vs_without": 0.05,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "any nonfinite state OR mean E rate outside [0.2, 60] Hz during 800 ms post-onset measurement",
        "paired_ablation": "same seed, identical initial graph/state, mechanisms.adaptation True vs False (plasticity OFF kinetic isolation), seeds [21,22,23,24,25]",
    },
    {
        "mechanism": "stp",
        "question": "Does Tsodyks-Markram short-term plasticity provide presynaptic temporal filtering (depression/facilitation modulation of release relative to static synapses) without destabilizing background activity?",
        "expected_gain": {
            "metric": "paired_pulse_depression_50ms (1 - A2_g_ampa_peak / A1_g_ampa_peak difference vs False control, paired mean)",
            "threshold_vs_without": 0.05,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "any nonfinite state OR spontaneous E rate outside [0.2, 60] Hz in a separate 1000 ms free-running window",
        "paired_ablation": "same seed, mechanisms.stp True vs False on paired controlled pre-train stimulus and identical background seed",
    },
    {
        "mechanism": "gabab",
        "question": "Does slow GABA_B conductance add a measurable slow inhibitory hyperpolarizing tail beyond GABA_A (temporal integration of inhibition) without suppressing population rates to silence?",
        "expected_gain": {
            "metric": "late_post_inhibitory_hyperpolarization_mv (mean (v_baseline - v(t)) over [20, 100] ms after inhibitory burst, True minus False paired)",
            "threshold_vs_without": 0.15,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "any nonfinite state OR mean E rate < 0.2 Hz or > 60 Hz over post-burst probe window",
        "paired_ablation": "same seed, mechanisms.gabab True vs False, matched inhibitory burst drive and RNG",
    },
    {
        "mechanism": "neuromod_fields",
        "question": "Do neuromodulator concentration fields with local diffusion provide spatially localized state-dependent excitability gain modulation (focal field injection changes local rate more than distant rate) while preserving baseline stability?",
        "expected_gain": {
            "metric": "local_gain_spatial_contrast_hz ((rate change in stimulated patch vs distant cells on True) minus (same rate-change contrast on False control))",
            "threshold_vs_without": 0.5,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "any nonfinite state OR global mean E rate outside [0.2, 50] Hz",
        "paired_ablation": "same seed, mechanisms.neuromod_fields True vs False, focal patch ACh/NE bolus at matched location on branch clones",
    },
    {
        "mechanism": "extracellular_k",
        "question": "Does extracellular K_ext accumulation under spiking create a dynamic mM potassium signal that weakens GABA inhibition via Nernst shift without causing runaway seizure/disinhibition?",
        "expected_gain": {
            "metric": "k_ext_dynamic_signal_mM (mean K_ext excess above baseline during driven burst minus pre-burst baseline on True; False has no K_ext field = 0.0)",
            "threshold_vs_without": 0.05,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "any nonfinite state OR driven mean E rate exceeds 3.5x paired False-control driven rate + 5 Hz OR exceeds 50 Hz (runaway K-disinhibition)",
        "paired_ablation": "same seed, mechanisms.extracellular_k True vs False, matched strong external drive and RNG",
    },
    {
        "mechanism": "synaptic_tag",
        "question": "Does slow synaptic tag trace with M_env capture improve long-delay credit assignment relative to short-eligibility A alone when fast eligibility has decayed before reward?",
        "expected_gain": {
            "metric": "long_delay_L1_gain_hz_difference (A_anticipation_diff after long-delay acquisition vs paired no_learning, True minus False paired)",
            "threshold_vs_without": 0.5,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "any nonfinite state OR post-acquisition probe mean E rate outside [0.3, 45] Hz",
        "paired_ablation": "same seed, mechanisms.synaptic_tag True vs False on arm A with short mech_tau_elig_ms=50 and long reward delay; frozen-clone probes with plasticity OFF",
    },
    {
        "mechanism": "spine_turnover",
        "question": "Does spine stability + turnover prune less-active synapses preferentially over more-active synapses (positive activity-survival selectivity) without collapsing synapse number?",
        "expected_gain": {
            "metric": "pruning_activity_selectivity_corr (correlation of pre-prune local spine/activity proxy with edge survival; False with 0 pruning = 0.0)",
            "threshold_vs_without": 0.05,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "graph edge count drops below 50% of initial E OR nonfinite state OR E rate outside [0.2, 60] Hz",
        "paired_ablation": "same seed, mechanisms.spine_turnover True vs False (structural_birth=False both to isolate turnover pruning)",
    },
    {
        "mechanism": "structural_birth",
        "question": "Does structural synapse birth after an excitatory synapse lesion restore readout population function better than no birth (functional recovery, not just edge count growth)?",
        "expected_gain": {
            "metric": "post_lesion_functional_recovery_fraction (O rate recovery toward pre-lesion rate normalized by lesion-induced drop, True minus False paired)",
            "threshold_vs_without": 0.05,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "any nonfinite state OR post-recovery E rate > 40 Hz OR total edge count exceeds 1.25x initial pre-lesion E",
        "paired_ablation": "same seed, mechanisms.structural_birth True vs False (spine_turnover=False both to isolate birth) after identical 50% incoming excitatory synapse lesion to O",
    },
]


# ----------------------------- Tasks & evaluation probes -----------------------------


class _ConstSensoryTask:
    """Constant excitatory sensory conductance on a fixed subset of cells; M_env=0."""

    name = "const_sensory"

    def __init__(self, target_ids: np.ndarray, amp: float, burst_start: int = 0, burst_end: int = 100000, N: int = 0, dt_ms: float = 1.0):
        self.ids = torch.tensor(np.asarray(target_ids, dtype=np.int64), dtype=torch.long)
        self.amp = float(amp)
        self.burst_start = int(burst_start)
        self.burst_end = int(burst_end)
        self.N = int(N)

    def prepare_tick(self, engine: Any) -> torch.Tensor:
        sens = torch.zeros((engine.B, engine.N), device=engine.device, dtype=engine.dtype)
        if self.burst_start <= engine.tick < self.burst_end and float(self.amp) != 0.0:
            ids = self.ids.to(device=engine.device)
            sens[:, ids] += self.amp
        engine.state.m_env = torch.zeros(engine.B, device=engine.device, dtype=engine.dtype)
        return sens

    def clone(self) -> "_ConstSensoryTask":
        t = _ConstSensoryTask.__new__(_ConstSensoryTask)
        t.__dict__.update(self.__dict__.copy())
        return t

    def state_dict(self) -> dict[str, Any]:
        return {"amp": self.amp, "burst_start": self.burst_start, "burst_end": self.burst_end, "N": self.N}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        self.amp = float(sd["amp"])
        self.burst_start = int(sd["burst_start"])
        self.burst_end = int(sd["burst_end"])


def _make_cfg_and_eng(seed: int, mech_flags: dict[str, bool], extra_ov: dict[str, Any] | None = None, arm: str = "A") -> MicrocircuitEngine:
    ov: dict[str, Any] = {
        "graph": {"num_cells": 600, "mean_in_degree": 30.0},
        "mechanisms": dict(mech_flags),
    }
    if extra_ov:
        from ncalive_brain.microcircuit.config import apply_mc_overrides
        # Deep merge handled by MicrocircuitConfig.from_dict on dict merge below
        base_ov = ov
        merged: dict[str, Any] = copy.deepcopy(base_ov)
        for k, v in extra_ov.items():
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                d = dict(merged[k])
                for k2, v2 in v.items():
                    d[k2] = v2
                merged[k] = d
            else:
                merged[k] = v
        ov = merged
    cfg = MicrocircuitConfig.for_arm(arm, seed=seed, overrides=ov)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.plasticity_enabled = False
    return eng


def _rate_over_window(eng: MicrocircuitEngine, ticks: int, mask: np.ndarray | None = None) -> tuple[float, bool]:
    exc = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5 if mask is None else mask
    cnt = 0.0
    finite_ok = True
    with torch.no_grad():
        for _ in range(ticks):
            spk = eng.step_one()
            cnt += float(spk[0, exc].sum().item())
    rate = cnt / max(1, int(np.sum(exc))) / (ticks * float(eng.cfg.plant.dt_ms) / 1000.0)
    finite_ok = eng.check_nonfinite()
    return rate, finite_ok


def _ablate_adaptation(seed: int) -> dict[str, Any]:
    # Adaptation True vs False on identical excitatory population drive (plasticity OFF)
    out = {}
    for flag in (False, True):
        eng = _make_cfg_and_eng(
            seed, {"adaptation": flag},
            extra_ov={"background": {"enabled": False}, "mech": {"delta_g_adapt_exc": 0.05, "tau_adapt_ms": 120.0}},
        )
        eng.plasticity_enabled = False
        exc_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5)[0]
        eng.set_task(_ConstSensoryTask(exc_ids, amp=0.4, burst_start=0, burst_end=100000, N=eng.N))
        r_early, ok1 = _rate_over_window(eng, 200)
        _rate_over_window(eng, 400)
        r_late, ok2 = _rate_over_window(eng, 200)
        out[flag] = {
            "r_early": r_early,
            "r_late": r_late,
            "ai": (r_early - r_late) / max(r_early, 1e-6),
            "finite_ok": ok1 and ok2,
        }
    diff = out[True]["ai"] - out[False]["ai"]
    kill = (not (out[True]["finite_ok"] and out[False]["finite_ok"])) or not (
        0.2 <= out[True]["r_late"] <= 60.0
    )
    return {"true_summary": out[True], "false_summary": out[False], "metric_value": diff, "kill_triggered": kill}


def _ablate_stp(seed: int) -> dict[str, Any]:
    from ncalive_brain.microcircuit.delivery import apply_stp_plant_at_tick

    pp = {}
    free_rates = {}
    kills = {}
    for flag in (False, True):
        # Fresh engine per flag for clean initial u=0, x=1 on fixed 20 excitatory-source synapses
        eng2 = _make_cfg_and_eng(seed, {"stp": flag})
        eng2.plasticity_enabled = False
        st2 = eng2.state
        exc_edge2 = torch.tensor(np.where(np.asarray(st2.topo.edge_src_is_exc) > 0.5)[0][:20], dtype=torch.long)
        bz = torch.zeros(len(exc_edge2), dtype=torch.long)
        r0 = apply_stp_plant_at_tick(st2, 0, bz, exc_edge2) if flag else None
        rel1_sum = float(r0.sum().item()) if flag else float(len(exc_edge2))
        r1 = apply_stp_plant_at_tick(st2, 50, bz, exc_edge2) if flag else None
        rel2_sum = float(r1.sum().item()) if flag else float(len(exc_edge2))
        pp_ratio = rel2_sum / max(rel1_sum, 1e-12) if flag else 1.0
        pp[flag] = 1.0 - pp_ratio

        # Free-running stability with background over 1000 ms
        eng3 = _make_cfg_and_eng(seed, {"stp": flag})
        eng3.plasticity_enabled = False
        r_e, fin = _rate_over_window(eng3, 1000)
        free_rates[flag] = r_e
        kills[flag] = (not fin) or not (0.2 <= r_e <= 60.0)
    diff = pp[True] - pp[False]
    return {
        "true_summary": {"depression_amount": pp[True], "free_E_rate_hz": free_rates[True]},
        "false_summary": {"depression_amount": pp[False], "free_E_rate_hz": free_rates[False]},
        "metric_value": diff,
        "kill_triggered": kills[True] or kills[False],
        "note": "PP ratio uses STP normalized release sum at t=0 and t=50 on fixed 20 synapses from rest; passive False gives PP ratio 1.0",
    }


def _ablate_gabab(seed: int) -> dict[str, Any]:
    # Inhibitory burst from GABAergic neurons -> measure hyperpolarization in [20,100] ms after burst end on GABA-target postsynaptic cells
    res = {}
    for flag in (False, True):
        eng = _make_cfg_and_eng(
            seed, {"gabab": flag},
            extra_ov={"background": {"enabled": False}, "mech": {"q_gabab": 0.006}},
        )
        eng.plasticity_enabled = False
        gaba_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_gaba"]) > 0.5)[0]
        eng.set_task(_ConstSensoryTask(gaba_ids, amp=0.5, burst_start=10, burst_end=60, N=eng.N))
        # Run through burst (60 ms), then measure v of non-GABA? Measure on GABA-driven neighbours: use all cells that are NOT in stimulated gaba_ids or measure whole population mean v change
        # Measure mean v across all neurons (global network inhibitory effect) and v of excitatory cells
        v0_samples = []
        v_late_samples = []
        exc = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
        v_idx = eng.reg.c_idx("v")
        with torch.no_grad():
            for t in range(220):
                eng.step_one()
                if 0 <= t < 10:
                    v0_samples.append(eng.state.cell_ch[0, :, v_idx].numpy()[exc].mean())
                if 80 <= t < 160:  # burst ends at tick 60 -> [20, 100] ms after burst end = ticks [80, 160)
                    v_late_samples.append(eng.state.cell_ch[0, :, v_idx].numpy()[exc].mean())
        v_base = float(np.mean(v0_samples))
        v_late = float(np.mean(v_late_samples))
        hyper = v_base - v_late  # positive when post-burst v lower than baseline
        r_probe, fin = _rate_over_window(eng, 200)
        res[flag] = {"hyper_mv": hyper, "v_late_mv": v_late, "e_rate_hz": r_probe, "finite_ok": fin}
    diff = res[True]["hyper_mv"] - res[False]["hyper_mv"]
    kill = (not (res[True]["finite_ok"] and res[False]["finite_ok"])) or not (0.2 <= res[True]["e_rate_hz"] <= 60.0)
    return {"true_summary": res[True], "false_summary": res[False], "metric_value": diff, "kill_triggered": kill}


def _ablate_neuromod_fields(seed: int) -> dict[str, Any]:
    # Focal ACh bolus into a local patch of cells via stim_neuromodulator(cell_ids=...) -> compare rate change in patch vs distant cells
    res = {}
    for flag in (False, True):
        eng = _make_cfg_and_eng(seed, {"neuromod_fields": flag})
        eng.plasticity_enabled = False
        pos = eng.topo.positions.numpy()
        center = pos[np.argmax(pos[:, 0])]  # lateral edge patch
        d = np.linalg.norm(pos - center[None, :], axis=1)
        patch = np.where(d < 80.0)[0]
        far = np.where(d > 300.0)[0]
        if len(patch) < 10:
            patch = np.argsort(d)[:20]
        base_rate = np.zeros(eng.N)
        with torch.no_grad():
            for _ in range(300):
                spk = eng.step_one()
                base_rate += spk[0].numpy()
        base_rate /= 0.3  # Hz
        if flag:
            eng.stim_neuromodulator("ACh", amount_per_tick=0.5, duration_ms=200.0, cell_ids=[int(i) for i in patch])
        # Step 200 ms during drive then compute rates during next 300 ms window (or during drive)
        # Measure during [0, 300) ticks after bolus start (or source active window)
        stim_rate = np.zeros(eng.N)
        with torch.no_grad():
            for _ in range(300):
                spk = eng.step_one()
                stim_rate += spk[0].numpy()
        stim_rate /= 0.3
        d_patch = float(stim_rate[patch].mean() - base_rate[patch].mean())
        d_far = float(stim_rate[far].mean() - base_rate[far].mean())
        e_all = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
        mean_e_rate = float(stim_rate[e_all].mean())
        fin = eng.check_nonfinite()
        res[flag] = {
            "patch_rate_change_hz": d_patch, "far_rate_change_hz": d_far,
            "contrast": d_patch - d_far, "mean_e_rate_hz": mean_e_rate, "finite_ok": fin,
        }
    diff = res[True]["contrast"] - res[False]["contrast"]
    kill = (not (res[True]["finite_ok"] and res[False]["finite_ok"])) or not (0.2 <= res[True]["mean_e_rate_hz"] <= 50.0)
    return {"true_summary": res[True], "false_summary": res[False], "metric_value": diff, "kill_triggered": kill}


def _ablate_extracellular_k(seed: int) -> dict[str, Any]:
    res = {}
    for flag in (False, True):
        eng = _make_cfg_and_eng(
            seed, {"extracellular_k": flag},
            extra_ov={"background": {"enabled": False}, "mech": {"k_ext_release_per_spike": 0.01}},
        )
        eng.plasticity_enabled = False
        exc_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5)[0]
        k_idx = eng.reg.c_idx("K_ext") if flag else 0
        k_base = eng.state.cell_ch[:, :, k_idx].mean().item() if flag else 0.0
        r_pre, fin0 = _rate_over_window(eng, 100)
        # Apply strong constant sensory drive for 400 ms
        eng.set_task(_ConstSensoryTask(exc_ids, amp=0.8, burst_start=0, burst_end=100000, N=eng.N))
        r_driven, fin1 = _rate_over_window(eng, 400)
        k_mean = float(eng.state.cell_ch[:, :, k_idx].mean().item()) if flag else 0.0
        k_peak = float(eng.state.cell_ch[:, :, k_idx].max().item()) if flag else 0.0
        res[flag] = {
            "k_mean_excess_mM": k_mean - k_base, "k_peak_excess_mM": k_peak - k_base,
            "r_driven_e_hz": r_driven, "r_pre_e_hz": r_pre, "finite_ok": fin0 and fin1,
        }
    diff = res[True]["k_mean_excess_mM"] - res[False]["k_mean_excess_mM"]
    kill = bool(
        (not (res[True]["finite_ok"] and res[False]["finite_ok"]))
        or (res[True]["r_driven_e_hz"] > 3.5 * res[False]["r_driven_e_hz"] + 5.0)
        or (res[True]["r_driven_e_hz"] > 50.0)
    )
    return {"true_summary": res[True], "false_summary": res[False], "metric_value": diff, "kill_triggered": kill}


def _ablate_synaptic_tag(seed: int) -> dict[str, Any]:
    from run_mc_g1_gate import level1_worker
    base_ov = {
        "graph": {"num_cells": 600, "mean_in_degree": 35.0},
        "task": {
            "name": "delayed_reward_cue",
            "period_ms": 600.0,
            "sensory_delay_ms": 10.0,
            "cue_duration_ms": 30.0,
            "reward_delay_ms": 300.0,  # long trace interval vs short elig tau 50 ms
            "reward_duration_ms": 20.0,
            "reward_amplitude": 1.0,
            "m_env_unrewarded_amplitude": -1.0,
            "cue_amplitude": 4.0,
            "sensory_cells_per_cue": 40,
            "readout_cells_per_group": 40,
            "reversible": False,
            "readout_tonic_conductance": 0.01,
        },
        "plasticity": {"mech_lr": 0.03, "mech_tau_elig_ms": 50.0, "mech_tau_pre_ms": 15.0, "mech_tau_post_ms": 15.0, "mech_mult_soft": False, "mech_mod_source": "m_env"},
        "mech": {"tau_tag_ms": 3000.0, "tag_capture_gain": 1.0},
        "mechanisms": {"synaptic_tag": True},
    }
    from ncalive_brain.microcircuit.config import MicrocircuitConfig as MC
    # Build True and False via MicrocircuitConfig overrides cleanly
    out = {}
    for flag in (True, False):
        ov = copy.deepcopy(base_ov)
        ov["mechanisms"]["synaptic_tag"] = flag
        cfg = MC.for_arm("A", seed=seed, overrides=ov)
        # Use level1_worker with same overrides (it sets mech_lr and tau_elig)
        res = level1_worker(
            {
                "seed": seed, "overrides": ov, "mech_lr": 0.03, "mech_tau_elig_ms": 50.0,
                "n_acq_trials": 50, "n_probe_fit_trials": 16, "n_probe_test_trials": 30, "check_ckpt": False,
            }
        )
        out[flag] = {
            "gain_hz": res["probe_777"]["gain_anticip_diff_hz"],
            "pl_e_rate_hz": res["probe_777"]["pl_mean_e_rate_hz"],
            "nonfinite": res["nonfinite_checks_failed"],
            "nl_untouched": res["nl_weights_untouched_bitwise"],
        }
    diff = out[True]["gain_hz"] - out[False]["gain_hz"]
    kill = (out[True]["nonfinite"] > 0 or out[False]["nonfinite"] > 0) or not (0.3 <= out[True]["pl_e_rate_hz"] <= 45.0)
    return {"true_summary": out[True], "false_summary": out[False], "metric_value": diff, "kill_triggered": kill}


def _ablate_spine_turnover(seed: int) -> dict[str, Any]:
    # Pruning activity selectivity from spine_turnover True vs False (structural_birth False both, mech_lr=0)
    metrics_out = {}
    for flag in (False, True):
        eng = _make_cfg_and_eng(
            seed,
            {"spine_turnover": flag, "structural_birth": False},
            extra_ov={
                "graph": {"num_cells": 400, "mean_in_degree": 20.0},
                "plasticity": {"plasticity_enabled": True, "mech_lr": 0.0},
                "mech": {
                    "structural_interval_ticks": 200,
                    "structural_max_prune_per_event": 80,
                    "structural_max_birth_per_event": 0,
                    "spine_init": 0.4,
                    "spine_rest": 0.1,
                    "tau_spine_relax_ms": 80.0,
                    "spine_activity_gain": 0.3,
                    "spine_prune_threshold": 0.5,
                },
            },
        )
        e_init = eng.E
        with torch.no_grad():
            eng.step(195)
        st = eng.state
        rf_idx = eng.reg.c_idx("rate_fast")
        src_pre = st.topo.edge_src.cpu().numpy().copy()
        dst_pre = st.topo.edge_dst.cpu().numpy().copy()
        act_pre = (st.cell_ch[0, st.topo.edge_src, rf_idx] + st.cell_ch[0, st.topo.edge_dst, rf_idx]).numpy().astype(np.float64)
        with torch.no_grad():
            eng.step(5)  # reaches tick 200 rewire
        after_keys = set((int(s), int(d)) for s, d in zip(st.topo.edge_src.cpu().numpy().tolist(), st.topo.edge_dst.cpu().numpy().tolist()))
        survived = np.array([1.0 if (int(s), int(d)) in after_keys else 0.0 for s, d in zip(src_pre.tolist(), dst_pre.tolist())])
        n_pruned = int(np.sum(survived == 0.0))
        if flag and n_pruned > 0 and n_pruned < len(survived) and np.std(act_pre) > 1e-12:
            corr = float(np.corrcoef(act_pre, survived)[0, 1])
        else:
            corr = 0.0
        # Measure mean rate over 200 ticks post-rewire for stability
        r_post, fin = _rate_over_window(eng, 200)
        metrics_out[flag] = {"corr": corr, "n_pruned": n_pruned, "e_frac_remaining": float(eng.E) / max(1, e_init), "post_e_rate_hz": r_post, "finite_ok": fin}
    diff = metrics_out[True]["corr"] - metrics_out[False]["corr"]
    kill = (
        metrics_out[True]["e_frac_remaining"] < 0.5
        or (not metrics_out[True]["finite_ok"])
        or not (0.2 <= metrics_out[True]["post_e_rate_hz"] <= 60.0)
    )
    return {"true_summary": metrics_out[True], "false_summary": metrics_out[False], "metric_value": diff, "kill_triggered": kill}


def _ablate_structural_birth(seed: int) -> dict[str, Any]:
    # Functional recovery after 50% incoming excitatory lesion to readout population O
    res = {}
    for flag in (False, True):
        ov = {
            "graph": {"num_cells": 500, "mean_in_degree": 30.0},
            "mechanisms": {"structural_birth": flag, "spine_turnover": False},
            "mech": {
                "structural_interval_ticks": 300,
                "structural_max_prune_per_event": 0,
                "structural_max_birth_per_event": 120,
                "structural_birth_radius_um": 180.0,
                "structural_birth_sigma_um": 100.0,
            },
            "plasticity": {"plasticity_enabled": False},
            "task": {"name": "delayed_reward_cue", "period_ms": 200.0, "sensory_delay_ms": 5.0, "cue_duration_ms": 20.0, "reward_delay_ms": 65.0, "reward_duration_ms": 15.0, "sensory_cells_per_cue": 20, "readout_cells_per_group": 30, "reversible": False, "readout_tonic_conductance": 0.03},
        }
        cfg = MicrocircuitConfig.for_arm("A", seed=seed, overrides=ov)
        eng = MicrocircuitEngine(cfg, B=1, device="cpu")
        eng.set_task(__import__("ncalive_brain.microcircuit.tasks", fromlist=["create_task_for_engine"]).create_task_for_engine(cfg, eng.topo))
        eng.plasticity_enabled = False
        o_ids = np.asarray(eng.task.readout_ids, dtype=np.int64)
        o_mask = np.zeros(eng.N, dtype=bool)
        o_mask[o_ids] = True
        # Measure pre-lesion O rate over 150 ms
        r_pre_list = []
        with torch.no_grad():
            for _ in range(150):
                spk = eng.step_one()
                r_pre_list.append(float(spk[0, o_ids].mean().item()) * 1000.0)
        r_pre = float(np.mean(r_pre_list))
        # Lesion 50% of incoming excitatory synapses to O
        lesion_edges(eng, target_dst_cells=[int(i) for i in o_ids], fraction=0.5, only_exc=True, seed=int(seed))
        e_after_lesion = eng.E
        with torch.no_grad():
            eng.step(50)
        r_post_lesion = 0.0
        with torch.no_grad():
            for _ in range(150):
                spk = eng.step_one()
                r_post_lesion += float(spk[0, o_ids].mean().item()) * 1000.0
        r_post_lesion /= 150.0
        # Recovery period with structural birth enabled (every 300 ticks up to 1500 ms)
        r_rec_samples = []
        with torch.no_grad():
            for t0 in range(0, 1500, 150):
                acc = 0.0
                for _ in range(150):
                    spk = eng.step_one()
                    acc += float(spk[0, o_ids].mean().item()) * 1000.0
                r_rec_samples.append(acc / 150.0)
        r_rec_late = float(np.mean(r_rec_samples[-4:]))  # last 600 ms of recovery
        rec_frac = (r_rec_late - r_post_lesion) / max(1e-3, r_pre - r_post_lesion) if r_pre > r_post_lesion + 1e-3 else 0.0
        e_rate_all = r_rec_late  # O exc rate used as readout exc rate proxy; also compute global E rate
        exc_all = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
        r_e, fin = _rate_over_window(eng, 200)
        res[flag] = {
            "r_pre_o_hz": r_pre, "r_post_lesion_o_hz": r_post_lesion, "r_rec_o_hz": r_rec_late,
            "recovery_fraction": float(rec_frac), "e_after_lesion": e_after_lesion, "e_final": eng.E,
            "e_init_growth_ratio": float(eng.E) / max(1, e_after_lesion), "global_e_rate_hz": r_e, "finite_ok": fin,
        }
    diff = res[True]["recovery_fraction"] - res[False]["recovery_fraction"]
    # Kill: E exceeds 1.25x initial pre-lesion E -> track pre-lesion E estimate = e_after_lesion / (1 - 0.5*0.8)? Use explicit stored E_init
    # Recompute exact initial E via fresh config topology E:
    cfg_tmp = MicrocircuitConfig.for_arm("A", seed=seed, overrides={"graph": {"num_cells": 500, "mean_in_degree": 30.0}})
    e_pre_lesion = MicrocircuitEngine(cfg_tmp, B=1, device="cpu").E
    for k in (True, False):
        res[k]["E_pre_lesion"] = e_pre_lesion
        res[k]["e_vs_pre_lesion_ratio"] = res[k]["e_final"] / max(1, e_pre_lesion)
    kill = (not (res[True]["finite_ok"] and res[False]["finite_ok"])) or res[True]["global_e_rate_hz"] > 40.0 or res[True]["e_vs_pre_lesion_ratio"] > 1.25
    return {"true_summary": res[True], "false_summary": res[False], "metric_value": diff, "kill_triggered": kill}


ABLATION_FNS = {
    "adaptation": _ablate_adaptation,
    "stp": _ablate_stp,
    "gabab": _ablate_gabab,
    "neuromod_fields": _ablate_neuromod_fields,
    "extracellular_k": _ablate_extracellular_k,
    "synaptic_tag": _ablate_synaptic_tag,
    "spine_turnover": _ablate_spine_turnover,
    "structural_birth": _ablate_structural_birth,
}


def _ablation_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    mech = job["mechanism"]
    seed = int(job["seed"])
    fn = ABLATION_FNS[mech]
    try:
        r = fn(seed)
        r["seed"] = seed
        r["mechanism"] = mech
        r["wall_sec"] = time.perf_counter() - t0
        return r
    except Exception as e:
        import traceback
        return {
            "mechanism": mech,
            "seed": seed,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
            "metric_value": -1e9,
            "kill_triggered": True,
            "wall_sec": time.perf_counter() - t0,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("preregister", "run"), default="preregister")
    ap.add_argument("--mech", type=str, default="all")
    ap.add_argument("--seeds", type=str, default="21,22,23,24,25")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ledger", type=str, default="docs/data/mechanism_admissions.json")
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/r1_admissions")
    args = ap.parse_args()

    ledger_path = ROOT / args.ledger
    work_dir = ROOT / args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    ledger = MechanismAdmissionLedger.load(ledger_path)

    if args.part == "preregister":
        for c in MECHANISM_CONTRACTS:
            ledger.propose(
                c["mechanism"],
                question=c["question"],
                expected_gain=c["expected_gain"],
                kill_criterion=c["kill_criterion"],
                paired_ablation=c["paired_ablation"],
            )
        ledger.save(ledger_path)
        print(f"Proposed {len(MECHANISM_CONTRACTS)} contracts -> {ledger_path}; COMMIT before running ablations", flush=True)
        return

    mechs = list(ABLATION_FNS.keys()) if args.mech == "all" else [m.strip() for m in args.mech.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    workers = max(1, int(args.workers))
    ctx = mp.get_context("spawn")

    for mech in mechs:
        # Ensure contract registered as proposed (propose fresh if rerun -> resets history? Keep history by proposing only if absent or updating question fields carefully)
        spec = next(c for c in MECHANISM_CONTRACTS if c["mechanism"] == mech)
        ledger = MechanismAdmissionLedger.load(ledger_path)
        if mech not in ledger.entries or ledger.entries[mech].get("status") != "proposed":
            # Propose preserves entry only via propose() reset; use propose once for clean run record and append prior to history if existed
            prior = ledger.entries.get(mech)
            entry = ledger.propose(mech, spec["question"], spec["expected_gain"], spec["kill_criterion"], spec["paired_ablation"])
            if prior is not None and prior.get("history"):
                entry["history"] = list(prior["history"])
        ledger.save(ledger_path)  # persist proposal before running

        jobs = [{"mechanism": mech, "seed": s} for s in seeds]
        results = []
        with ctx.Pool(workers) as pool:
            for r in pool.imap(_ablation_worker, jobs, chunksize=1):
                results.append(r)
                print(f"[admit {mech}] done {len(results)}/{len(jobs)} seed={r['seed']} metric={r.get('metric_value')} kill={r.get('kill_triggered')} wall={r.get('wall_sec'):.1f}s", flush=True)

        errs = [r for r in results if "error" in r]
        metric_vals = [float(r["metric_value"]) for r in results]
        thr = float(spec["expected_gain"]["threshold_vs_without"])
        passed = bool(
            not errs
            and len(results) >= 5
            and (float(np.mean(metric_vals)) >= thr)
        )
        kill_any = any(bool(r.get("kill_triggered", True)) for r in results) or bool(errs)
        measured = {
            "seeds": seeds,
            "n_seeds": len(results),
            "metric_name": spec["expected_gain"]["metric"],
            "mean_metric_value": float(np.mean(metric_vals)),
            "std_metric_value": float(np.std(metric_vals, ddof=1)) if len(metric_vals) > 1 else 0.0,
            "per_seed_metric_values": metric_vals,
            "per_seed_kill_flags": [bool(r.get("kill_triggered", True)) for r in results],
            "kill_any_seed_triggered": bool(kill_any),
            "threshold_vs_without": thr,
            "errors": [r["error"] for r in errs],
            "per_seed_details": [{k: v for k, v in r.items() if k not in ("traceback", "edge_act")} for r in results],
        }
        res_file = work_dir / f"ablation_{mech}.json"
        res_file.write_text(json.dumps({"code_version": code_version(), "summary": measured}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        # Evidence ref: committed summary will be written under docs/data/mc_r1_admissions_summary.json by summarize step; reference ablation file name + values
        ev_ref = f"results/r1_admissions/ablation_{mech}.json (docs/data/mc_r1_admissions_summary.json)"
        ledger = MechanismAdmissionLedger.load(ledger_path)
        ledger.record_result(mech, passed=passed, measured_summary=measured, evidence_ref=ev_ref, kill_triggered=kill_any)
        ledger.save(ledger_path)
        # Write/merge committed compact summary table JSON in docs/data
        summary_doc_path = ROOT / "docs" / "data" / "mc_r1_admissions_summary.json"
        existing = json.loads(summary_doc_path.read_text()) if summary_doc_path.exists() else {}
        existing.setdefault("mechanisms", {})[mech] = {
            "status": ledger.entries[mech]["status"],
            "passed_expected_gain": passed,
            "kill_triggered": kill_any,
            "threshold": thr,
            "mean_metric_value": measured["mean_metric_value"],
            "per_seed_metric_values": metric_vals,
            "kill_criterion": spec["kill_criterion"],
            "expected_gain": spec["expected_gain"],
            "evidence_file": f"docs/data/mc_r1_admissions_summary.json",
            "code_version": code_version(),
        }
        summary_doc_path.write_text(json.dumps(existing, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"[admit {mech}] status={ledger.entries[mech]['status']} mean_metric={measured['mean_metric_value']:.4f} threshold={thr} kill={kill_any}", flush=True)


if __name__ == "__main__":
    main()
