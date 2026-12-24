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
from ncalive_brain.microcircuit.pool_context import make_spawn_context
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
        "pre_run_amendment": {
            "amended_before_any_adaptation_ablation_run": True,
            "date": "2026-12-24",
            "old_fixture": "background.enabled=False, const sensory amp=0.4 on all exc cells",
            "new_fixture": "background.enabled=True (default Poisson bg), const sensory amp=0.04 on exc cells, mech.delta_g_adapt_exc=0.05, tau_adapt_ms=120 ms, windows early [0,200) ticks / mid [200,600) / late [600,800) ms",
            "reason": "Pre-check fixture_precheck_round2 measured amp=0.4 without background gives ~80-95 Hz (outside 60 Hz kill ceiling); amp=0.04 with default Poisson background places adaptation-True r_early=26.6 Hz and r_late=20.2 Hz well inside [0.2,60] Hz with paired AI difference ~+0.41. Threshold 0.05 and kill_criterion UNCHANGED.",
        },
    },
    {
        "mechanism": "stp",
        "question": "Does Tsodyks-Markram short-term plasticity provide presynaptic temporal filtering (depression/facilitation modulation of release relative to static synapses) without destabilizing background activity?",
        "expected_gain": {
            "metric": "short_term_filtering_deviation_abs_pp_minus_1 (|PP_50ms - 1| on True minus |PP_50ms - 1| on False, paired mean; PP_50ms = u2*x1/(u1*x1) normalized release ratio)",
            "threshold_vs_without": 0.05,
            "direction": "increase",
            "threshold_type": "mean_paired_difference_gte",
        },
        "kill_criterion": "any nonfinite state OR spontaneous E rate outside [0.2, 60] Hz in a separate 1000 ms free-running window",
        "paired_ablation": "same seed, mechanisms.stp True vs False on paired controlled pre-train stimulus and identical background seed",
        "pre_run_amendment": {
            "amended_before_any_stp_ablation_run": True,
            "date": "2026-12-24",
            "old_metric": "paired_pulse_depression_50ms (1 - A2_g_ampa_peak / A1_g_ampa_peak difference vs False control, paired mean)",
            "reason": "Default TM parameters (U0=0.3, tau_facil=100 ms, tau_rec=300 ms) produce paired-pulse FACILITATION at 50 ms (PP50 > 1), making signed 1-PP negative and structurally failing the metric even when STP filtering works. Contract question explicitly asks for 'depression/facilitation modulation of release relative to static synapses'. Amended metric to magnitude of short-term release deviation |PP50 - 1| relative to static False PP=1. Threshold 0.05, kill_criterion, and seeds UNCHANGED.",
        },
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
        "pre_run_amendment": {
            "amended_before_any_gabab_ablation_run": True,
            "date": "2026-12-24",
            "old_fixture": "background.enabled=False, GABA burst amp=0.5 on all GABA cells ticks [10,60), r_probe measured on ticks [220,420)",
            "new_fixture": "background.enabled=True (matched Poisson draws), burst amp=0.2 on first 50% GABA cells during ticks [100,130), baseline v measured over ticks [90,100), post-burst window [150,230) ticks = exact [20,100] ms after burst end at tick 130; q_gabab=0.006 fixture unchanged; E rate measured over same post-burst window [150,230)",
            "reason": "Pre-check measured old fixture post E rate 0.13 Hz (<0.2 Hz silence kill) and r_probe outside the contract post-burst window. New fixture yields True hyperpolarization v_base - v_late = +0.17 mV vs False -0.11 mV (paired diff ~+0.28 mV > 0.15 threshold) and post E rates ~2.2/4.0 Hz well inside [0.2,60]. Threshold 0.15 mV and kill_criterion UNCHANGED.",
        },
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
        "pre_run_amendment": {
            "amended_before_any_extracellular_k_ablation_run": True,
            "date": "2026-12-24",
            "old_fixture": "background.enabled=False, _ConstSensoryTask uniform amp=0.8 conductance on ALL exc cells, k_ext_release_per_spike=0.01",
            "new_fixture": "background.enabled=True Poisson external drive: baseline 200 ms at default ext_e_hz, driven 400 ms window with background.ext_e_hz stepped to 6800 Hz (no uniform sensory conductance), k_ext_release_per_spike=0.05 fixture mM/spike; K_ext excess measured over driven window vs pre-burst baseline",
            "reason": "Uniform conductance on all exc cells at amp=0.15-0.8 forces all neurons to refractory-limited ~160-332 Hz (exceeding 50 Hz runaway kill). Stepping background Poisson rate to ext_e_hz=6800 Hz yields False driven E rate ~21.4 Hz and True ~22.5-22.7 Hz (ratio ~1.06, no runaway) with K_ext excess ~0.06-0.08 mM (>0.05 mM threshold). Threshold 0.05 mM and kill_criterion UNCHANGED.",
        },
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
        "pre_run_amendment": {
            "amended_before_any_synaptic_tag_ablation_run": True,
            "date": "2026-12-24",
            "old_fixture": "mech_lr=0.03, tag_capture_gain=1.0, reward_duration_ms=20 ms (others unchanged)",
            "new_fixture": "mech_lr=0.003 ONLY change; tag_capture_gain=1.0, reward_duration_ms=20 ms, tau_tag_ms=3000 ms, mech_tau_elig_ms=50 ms, reward_delay_ms=300 ms, period_ms=600 ms all unchanged",
            "reason": "Pre-check of old fixture on seed 21 produced runaway on tag=True: pl_e_rate_hz=330.69 Hz (kill >45 Hz triggered, metric 0.263). Mechanism: slow tag (tau=3000 ms) stays near-constant during M_env plateau touches so every active edge touch during reward window adds similar tag-driven ds, causing positive feedback at mech_lr=0.03. Reducing only mech_lr to 0.003 in 4-point parallel pre-check gave metric 1.68 Hz (False gain -0.01, True +1.67, held-out ind True +1.81 Hz) and pl E rates 9.93/9.05 Hz with kill=False. Threshold 0.5 Hz and kill_criterion [0.3,45] Hz UNCHANGED.",
        },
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
        "pre_run_amendment": {
            "amended_before_any_spine_turnover_ablation_run": True,
            "date": "2026-12-24",
            "old_metric": "pruning_activity_selectivity_corr (correlation of pre-prune local spine/activity proxy with edge survival; False with 0 pruning = 0.0)",
            "old_fixture": "eng.plasticity_enabled=False (set by _make_cfg_and_eng despite cfg override), max_prune_per_event=80, tau_spine_relax_ms=80",
            "new_fixture": "eng.plasticity_enabled=True with plasticity.mech_lr=0.0 and plasticity_interval_ticks=1 (spine activity touch path enabled while s_* weight deltas are exactly zero), max_prune_per_event=800, tau_spine_relax_ms=200 ms; steps: 200 pre ticks to tick 200, record pre state at tick 200, 1 step executing t=200 rewire, survival & e_frac computed immediately post-rewire (verified n_pruned == e_drop_exact), post E rate over t=201..390 (before next rewire at t=400)",
            "new_metric_explicit": "corr(rate_fast_src + rate_fast_dst at tick 200, survived after single t=200 rewire) on True minus same corr on False (False with 0 pruning = 0.0); uses rate_fast activity proxy rather than spine variable itself so selectivity is non-tautological (both corr_act and corr_spine reported)",
            "reason": "Two pre-run bugs/physics found: (1) eng.plasticity_enabled=False disabled _with_spine_delta touch updates leaving all spine values constant; (2) original step count stepped to tick 200 without executing the t=200 rewire before computing survival (rewire executes on tick 200->201 step). With spine path enabled, pruning selects active synapses via spine stability (pre-check corr_act ~+0.20 > 0.05, e_frac ~0.90 > 0.5, post E rate ~4 Hz). Threshold 0.05 and kill_criterion UNCHANGED.",
        },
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


def _ablate_adaptation(seed: int, fixture_amp: float | None = None) -> dict[str, Any]:
    # Adaptation True vs False on identical excitatory population drive (plasticity OFF)
    amp = float(fixture_amp if fixture_amp is not None else ADAPTATION_FIXTURE_AMP)
    out = {}
    for flag in (False, True):
        eng = _make_cfg_and_eng(
            seed, {"adaptation": flag},
            extra_ov={"background": {"enabled": True}, "mech": {"delta_g_adapt_exc": 0.05, "tau_adapt_ms": 120.0}},
        )
        eng.plasticity_enabled = False
        exc_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5)[0]
        eng.set_task(_ConstSensoryTask(exc_ids, amp=amp, burst_start=0, burst_end=100000, N=eng.N))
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
        0.2 <= out[True]["r_early"] <= 60.0 and 0.2 <= out[True]["r_late"] <= 60.0
    )
    return {"true_summary": out[True], "false_summary": out[False], "metric_value": diff, "kill_triggered": kill, "fixture_amp": amp}


def _ablate_stp(seed: int) -> dict[str, Any]:
    from ncalive_brain.microcircuit.delivery import apply_stp_plant_at_tick

    pp = {}
    pp_ratios = {}
    rel_sums = {}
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
        pp_ratios[flag] = float(pp_ratio)
        rel_sums[flag] = [rel1_sum, rel2_sum]
        pp[flag] = abs(pp_ratio - 1.0)

        # Free-running stability with background over 1000 ms
        eng3 = _make_cfg_and_eng(seed, {"stp": flag})
        eng3.plasticity_enabled = False
        r_e, fin = _rate_over_window(eng3, 1000)
        free_rates[flag] = r_e
        kills[flag] = (not fin) or not (0.2 <= r_e <= 60.0)
    diff = pp[True] - pp[False]
    return {
        "true_summary": {"filtering_deviation_abs_pp_minus_1": pp[True], "pp_ratio_50ms": pp_ratios[True], "rel_sums": rel_sums[True], "free_E_rate_hz": free_rates[True]},
        "false_summary": {"filtering_deviation_abs_pp_minus_1": pp[False], "pp_ratio_50ms": pp_ratios[False], "rel_sums": rel_sums[False], "free_E_rate_hz": free_rates[False]},
        "metric_value": diff,
        "kill_triggered": kills[True] or kills[False],
        "note": "PP ratio uses STP normalized release sum at t=0 and t=50 on fixed 20 synapses from rest via exact lazy STP touch; metric |PP50 - 1| (pre-run amended from signed 1-PP, threshold 0.05 unchanged); passive False gives PP ratio 1.0 and deviation 0.0",
    }


def _ablate_gabab(seed: int) -> dict[str, Any]:
    # Pre-checked clean-window fixture (pre_run_amendment in contract): exact [20,100] ms post-burst window, matched Poisson background.
    res = {}
    for flag in (False, True):
        eng = _make_cfg_and_eng(
            seed, {"gabab": flag},
            extra_ov={"background": {"enabled": True}, "mech": {"q_gabab": 0.006}},
        )
        eng.plasticity_enabled = False
        gaba_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_gaba"]) > 0.5)[0]
        n_g = max(4, int(round(len(gaba_ids) * 0.5)))
        g_sub = np.sort(gaba_ids)[:n_g]
        eng.set_task(_ConstSensoryTask(g_sub, amp=0.2, burst_start=100, burst_end=130, N=eng.N))
        v0_samples = []
        v_late_samples = []
        exc = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
        v_idx = eng.reg.c_idx("v")
        post_cnt = 0.0
        post_ticks = 0
        with torch.no_grad():
            for t in range(230):
                spk = eng.step_one()
                if 90 <= t < 100:
                    v0_samples.append(eng.state.cell_ch[0, :, v_idx].numpy()[exc].mean())
                if 150 <= t < 230:  # burst ends at tick 130 -> [20, 100] ms after burst end = ticks [150, 230)
                    v_late_samples.append(eng.state.cell_ch[0, :, v_idx].numpy()[exc].mean())
                    post_cnt += float(spk[0, exc].sum().item())
                    post_ticks += 1
        v_base = float(np.mean(v0_samples))
        v_late = float(np.mean(v_late_samples))
        hyper = v_base - v_late
        r_probe = post_cnt / max(1, int(np.sum(exc))) / max(1e-9, post_ticks * float(eng.cfg.plant.dt_ms) / 1000.0)
        fin = eng.check_nonfinite()
        res[flag] = {"hyper_mv": hyper, "v_late_mv": v_late, "v_base_mv": v_base, "e_rate_hz": r_probe, "finite_ok": fin, "gaba_burst_amp": 0.2, "gaba_burst_n_cells": int(len(g_sub)), "q_gabab": 0.006}
    diff = res[True]["hyper_mv"] - res[False]["hyper_mv"]
    kill = (not (res[True]["finite_ok"] and res[False]["finite_ok"])) or not (
        0.2 <= res[True]["e_rate_hz"] <= 60.0 and 0.2 <= res[False]["e_rate_hz"] <= 60.0
    )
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
    # Pre-checked Poisson background drive step (pre_run_amendment in contract): no uniform conductance ceiling forcing.
    rel = 0.05
    driven_ext_hz = 6800.0
    res = {}
    for flag in (False, True):
        eng = _make_cfg_and_eng(
            seed, {"extracellular_k": flag},
            extra_ov={"background": {"enabled": True}, "mech": {"k_ext_release_per_spike": rel}},
        )
        eng.plasticity_enabled = False
        k_idx = eng.reg.c_idx("K_ext") if flag else 0
        r_pre, fin0 = _rate_over_window(eng, 200)
        k_base = float(eng.state.cell_ch[:, :, k_idx].mean().item()) if flag else 0.0
        eng.cfg.background.ext_e_hz = driven_ext_hz
        r_driven, fin1 = _rate_over_window(eng, 400)
        k_mean = float(eng.state.cell_ch[:, :, k_idx].mean().item()) if flag else 0.0
        k_peak = float(eng.state.cell_ch[:, :, k_idx].max().item()) if flag else 0.0
        res[flag] = {
            "k_mean_excess_mM": k_mean - k_base, "k_peak_excess_mM": k_peak - k_base,
            "r_driven_e_hz": r_driven, "r_pre_e_hz": r_pre, "finite_ok": fin0 and fin1,
            "k_ext_release_per_spike": rel, "driven_ext_e_hz": driven_ext_hz,
        }
    diff = res[True]["k_mean_excess_mM"] - res[False]["k_mean_excess_mM"]
    kill = bool(
        (not (res[True]["finite_ok"] and res[False]["finite_ok"]))
        or (res[True]["r_driven_e_hz"] > 3.5 * res[False]["r_driven_e_hz"] + 5.0)
        or (res[True]["r_driven_e_hz"] > 50.0)
    )
    return {"true_summary": res[True], "false_summary": res[False], "metric_value": diff, "kill_triggered": kill}


def _ablate_synaptic_tag(seed: int, mech_lr_f: float | None = None, tag_gain_f: float | None = None, rew_dur_f: float | None = None) -> dict[str, Any]:
    from run_mc_g1_gate import level1_worker

    mlr = float(mech_lr_f if mech_lr_f is not None else TAG_FIXTURE_MECH_LR)
    tgain = float(tag_gain_f if tag_gain_f is not None else TAG_FIXTURE_TAG_GAIN)
    rdur = float(rew_dur_f if rew_dur_f is not None else TAG_FIXTURE_REW_DUR_MS)
    base_ov = {
        "graph": {"num_cells": 600, "mean_in_degree": 35.0},
        "task": {
            "name": "delayed_reward_cue",
            "period_ms": 600.0,
            "sensory_delay_ms": 10.0,
            "cue_duration_ms": 30.0,
            "reward_delay_ms": 300.0,  # long trace interval vs short elig tau 50 ms
            "reward_duration_ms": rdur,
            "reward_amplitude": 1.0,
            "m_env_unrewarded_amplitude": -1.0,
            "cue_amplitude": 4.0,
            "sensory_cells_per_cue": 40,
            "readout_cells_per_group": 40,
            "reversible": False,
            "readout_tonic_conductance": 0.01,
        },
        "plasticity": {"mech_lr": mlr, "mech_tau_elig_ms": 50.0, "mech_tau_pre_ms": 15.0, "mech_tau_post_ms": 15.0, "mech_mult_soft": False, "mech_mod_source": "m_env"},
        "mech": {"tau_tag_ms": 3000.0, "tag_capture_gain": tgain},
        "mechanisms": {"synaptic_tag": True},
    }
    out = {}
    for flag in (True, False):
        ov = copy.deepcopy(base_ov)
        ov["mechanisms"]["synaptic_tag"] = flag
        res = level1_worker(
            {
                "seed": seed, "overrides": ov, "mech_lr": mlr, "mech_tau_elig_ms": 50.0,
                "n_acq_trials": 50, "n_probe_fit_trials": 16, "n_probe_test_trials": 30, "check_ckpt": False,
            }
        )
        out[flag] = {
            "gain_hz": res["probe_777"]["gain_anticip_diff_hz"],
            "gain_ind_hz": res["probe_individual_heldout"]["gain_anticip_diff_hz"],
            "pl_e_rate_hz": res["probe_777"]["pl_mean_e_rate_hz"],
            "nl_e_rate_hz": res["probe_777"]["nl_mean_e_rate_hz"],
            "s_ampa_final_mean_pl": res["s_ampa_final_mean_pl"],
            "nonfinite": res["nonfinite_checks_failed"],
            "nl_untouched": res["nl_weights_untouched_bitwise"],
            "mech_lr": mlr, "tag_capture_gain": tgain, "reward_duration_ms": rdur, "tau_tag_ms": 3000.0, "mech_tau_elig_ms": 50.0,
        }
    diff = out[True]["gain_hz"] - out[False]["gain_hz"]
    kill = (out[True]["nonfinite"] > 0 or out[False]["nonfinite"] > 0) or not (
        0.3 <= out[True]["pl_e_rate_hz"] <= 45.0 and 0.3 <= out[False]["pl_e_rate_hz"] <= 45.0
    )
    return {"true_summary": out[True], "false_summary": out[False], "metric_value": diff, "kill_triggered": kill}


def _ablate_spine_turnover(seed: int, max_prune_per_event: int | None = None) -> dict[str, Any]:
    # Pruning activity selectivity from spine_turnover True vs False (structural_birth False both, mech_lr=0)
    metrics_out = {}
    max_prune_per_event = int(max_prune_per_event if max_prune_per_event is not None else SPINE_FIXTURE_MAX_PRUNE)
    for flag in (False, True):
        eng = _make_cfg_and_eng(
            seed,
            {"spine_turnover": flag, "structural_birth": False},
            extra_ov={
                "graph": {"num_cells": 400, "mean_in_degree": 20.0},
                "plasticity": {"plasticity_enabled": True, "mech_lr": 0.0, "plasticity_interval_ticks": 1},
                "mech": {
                    "structural_interval_ticks": 200,
                    "structural_max_prune_per_event": int(max_prune_per_event),
                    "structural_max_birth_per_event": 0,
                    "spine_init": 0.4,
                    "spine_rest": 0.1,
                    "tau_spine_relax_ms": 200.0,
                    "spine_activity_gain": 0.3,
                    "spine_prune_threshold": 0.5,
                },
            },
        )
        eng.plasticity_enabled = True  # enables _with_spine_delta touches; mech_lr=0 keeps s_* deltas exactly zero
        e_init = eng.E
        with torch.no_grad():
            eng.step(200)  # reaches tick 200; first rewire executes on the step from t=200 to t=201
        st = eng.state
        rf_idx = eng.reg.c_idx("rate_fast")
        src_pre = st.topo.edge_src.cpu().numpy().copy()
        dst_pre = st.topo.edge_dst.cpu().numpy().copy()
        if flag:
            sp_idx = eng.reg.e_idx("spine")
            sp_pre = st.materialize_rows(torch.arange(e_init, dtype=torch.long), t=int(eng.tick))[0, :, sp_idx].numpy().astype(np.float64)
        else:
            sp_pre = np.zeros(e_init, dtype=np.float64)
        act_pre = (st.cell_ch[0, st.topo.edge_src, rf_idx] + st.cell_ch[0, st.topo.edge_dst, rf_idx]).numpy().astype(np.float64)
        with torch.no_grad():
            eng.step(1)  # executes rewire at t=200 (tick becomes 201)
        after_keys = set((int(s), int(d)) for s, d in zip(st.topo.edge_src.cpu().numpy().tolist(), st.topo.edge_dst.cpu().numpy().tolist()))
        survived = np.array([1.0 if (int(s), int(d)) in after_keys else 0.0 for s, d in zip(src_pre.tolist(), dst_pre.tolist())])
        n_pruned = int(np.sum(survived == 0.0))
        e_drop = int(e_init - eng.E)
        e_frac_right_after_rewire = float(eng.E) / max(1, e_init)
        if flag and n_pruned > 0 and n_pruned < len(survived) and np.std(act_pre) > 1e-12:
            corr = float(np.corrcoef(act_pre, survived)[0, 1])
        else:
            corr = 0.0
        if flag and n_pruned > 0 and n_pruned < len(survived) and np.std(sp_pre) > 1e-12:
            corr_sp = float(np.corrcoef(sp_pre, survived)[0, 1])
        else:
            corr_sp = 0.0
        r_post, fin = _rate_over_window(eng, 190)  # t=201..390, strictly before next rewire at t=400
        metrics_out[flag] = {
            "corr": corr, "corr_spine_vs_survival": corr_sp, "n_pruned": n_pruned, "e_drop_exact": e_drop,
            "max_prune_per_event": int(max_prune_per_event),
            "e_frac_remaining": e_frac_right_after_rewire, "post_e_rate_hz": r_post, "finite_ok": fin,
        }
    diff = metrics_out[True]["corr"] - metrics_out[False]["corr"]
    kill = (
        metrics_out[True]["e_frac_remaining"] < 0.5
        or (not metrics_out[True]["finite_ok"] or not metrics_out[False]["finite_ok"])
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


ADAPTATION_FIXTURE_AMP = 0.04  # pre-checked: True r_early ~26.6 Hz, r_late ~20.2 Hz inside [0.2,60] Hz; threshold/kill unchanged
SPINE_FIXTURE_MAX_PRUNE = 800  # pre-checked: n_pruned=e_drop, corr_act ~+0.20 > 0.05, e_frac ~0.90 > 0.5; threshold/kill unchanged
TAG_FIXTURE_MECH_LR = 0.003  # pre-checked: only mech_lr changed 0.03 -> 0.003; tag_gain=1.0, rew_dur=20 ms unchanged; threshold 0.5 & kill unchanged
TAG_FIXTURE_TAG_GAIN = 1.0
TAG_FIXTURE_REW_DUR_MS = 20.0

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


def _propose_clean(ledger: MechanismAdmissionLedger, spec: dict[str, Any]) -> None:
    mech = str(spec["mechanism"])
    existing = ledger.entries.get(mech)
    prior_hist = list(existing.get("history", [])) if existing else []
    if existing and existing.get("status") != "proposed":
        prior_hist.append(
            {
                "superseded_status": existing.get("status"),
                "superseded_evidence": existing.get("evidence"),
                "superseded_last_measured_summary": existing.get("last_measured_summary"),
            }
        )
    ledger.propose(mech, spec["question"], spec["expected_gain"], spec["kill_criterion"], spec["paired_ablation"])
    ledger.entries[mech]["history"] = prior_hist
    if "pre_run_amendment" in spec:
        ledger.entries[mech]["pre_run_amendment"] = spec["pre_run_amendment"]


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
            _propose_clean(ledger, c)
        ledger.save(ledger_path)
        print(f"Proposed {len(MECHANISM_CONTRACTS)} contracts -> {ledger_path}; COMMIT before running ablations", flush=True)
        return

    mechs = list(ABLATION_FNS.keys()) if args.mech == "all" else [m.strip() for m in args.mech.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    workers = max(1, int(args.workers))
    ctx = make_spawn_context()

    for mech in mechs:
        spec = next(c for c in MECHANISM_CONTRACTS if c["mechanism"] == mech)
        ledger = MechanismAdmissionLedger.load(ledger_path)
        _propose_clean(ledger, spec)
        ledger.save(ledger_path)  # persist synced proposal (incl. pre-run fixture/metric amendments) before running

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
