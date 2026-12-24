#!/usr/bin/env python3
"""Round-2 R1 fixture pre-checks (adaptation, GABA_B, extracellular K, spine turnover, structural birth)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch

import run_mc_r1_admissions as r1


def probe_adapt_bg(amp: float, seed: int = 21) -> dict:
    out = {}
    for flag in (False, True):
        eng = r1._make_cfg_and_eng(seed, {"adaptation": flag}, extra_ov={"background": {"enabled": True}, "mech": {"delta_g_adapt_exc": 0.05, "tau_adapt_ms": 120.0}})
        eng.plasticity_enabled = False
        exc_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5)[0]
        eng.set_task(r1._ConstSensoryTask(exc_ids, amp=amp, burst_start=0, burst_end=100000, N=eng.N))
        r_early, ok1 = r1._rate_over_window(eng, 200)
        _r_mid, okm = r1._rate_over_window(eng, 400)
        r_late, ok2 = r1._rate_over_window(eng, 200)
        out[flag] = {"r_early": r_early, "r_late": r_late, "ai": (r_early - r_late) / max(r_early, 1e-6), "finite_ok": ok1 and okm and ok2}
    diff = out[True]["ai"] - out[False]["ai"]
    kill = not (0.2 <= out[True]["r_early"] <= 60 and 0.2 <= out[True]["r_late"] <= 60 and 0.2 <= out[False]["r_early"] <= 60 and 0.2 <= out[False]["r_late"] <= 60)
    return {"true": out[True], "false": out[False], "metric": diff, "kill_both_arms": kill}


def probe_gabab_clean(gaba_amp: float, q_gabab: float = 0.006, frac_gaba: float = 0.5, seed: int = 21) -> dict:
    out = {}
    for flag in (False, True):
        eng = r1._make_cfg_and_eng(seed, {"gabab": flag}, extra_ov={"background": {"enabled": True}, "mech": {"q_gabab": q_gabab}})
        eng.plasticity_enabled = False
        gaba_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_gaba"]) > 0.5)[0]
        n_g = max(4, int(round(len(gaba_ids) * frac_gaba)))
        g_sub = np.sort(gaba_ids)[:n_g]
        eng.set_task(r1._ConstSensoryTask(g_sub, amp=gaba_amp, burst_start=100, burst_end=130, N=eng.N))
        v_idx = eng.reg.c_idx("v")
        exc = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
        v0, vl, cnt, nt = [], [], 0.0, 0
        with torch.no_grad():
            for t in range(230):
                spk = eng.step_one()
                if 90 <= t < 100:
                    v0.append(eng.state.cell_ch[0, :, v_idx].numpy()[exc].mean())
                if 150 <= t < 230:  # burst ends tick 130 -> [20, 100] ms after burst = ticks [150, 230)
                    vl.append(eng.state.cell_ch[0, :, v_idx].numpy()[exc].mean())
                    cnt += float(spk[0, exc].sum().item())
                    nt += 1
        hyper = float(np.mean(v0) - np.mean(vl))
        r_post = cnt / max(1, int(exc.sum())) / (nt * 0.001)
        out[flag] = {"hyper_mv": hyper, "e_rate_post_hz": r_post}
    metric = out[True]["hyper_mv"] - out[False]["hyper_mv"]
    kill = not (0.2 <= out[True]["e_rate_post_hz"] <= 60 and 0.2 <= out[False]["e_rate_post_hz"] <= 60)
    return {"true": out[True], "false": out[False], "metric": metric, "kill": kill}


def probe_k_clean(rel: float, amp: float, bg_on: bool, seed: int = 21) -> dict:
    res = {}
    for flag in (False, True):
        eng = r1._make_cfg_and_eng(seed, {"extracellular_k": flag}, extra_ov={"background": {"enabled": bg_on}, "mech": {"k_ext_release_per_spike": rel}})
        eng.plasticity_enabled = False
        exc_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5)[0]
        k_idx = eng.reg.c_idx("K_ext") if flag else 0
        k_base = float(eng.state.cell_ch[:, :, k_idx].mean().item()) if flag else 0.0
        r_pre, fin0 = r1._rate_over_window(eng, 100)
        eng.set_task(r1._ConstSensoryTask(exc_ids, amp=amp, burst_start=0, burst_end=100000, N=eng.N))
        r_driven, fin1 = r1._rate_over_window(eng, 400)
        k_mean = float(eng.state.cell_ch[:, :, k_idx].mean().item()) if flag else 0.0
        res[flag] = {"k_ex": k_mean - k_base, "r_dr": r_driven, "r_pre": r_pre, "fin": fin0 and fin1}
    diff = res[True]["k_ex"] - res[False]["k_ex"]
    kill = (not (res[True]["fin"] and res[False]["fin"])) or (res[True]["r_dr"] > 3.5 * res[False]["r_dr"] + 5.0) or (res[True]["r_dr"] > 50.0)
    return {"true": res[True], "false": res[False], "metric": diff, "kill": kill}


def main() -> None:
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    out = {}

    print("=== Adaptation with background ON ===", flush=True)
    ad = {}
    for amp in (0.04, 0.06, 0.08, 0.10):
        r = probe_adapt_bg(amp, 21)
        ad[str(amp)] = r
        print(f"amp={amp}: r_early T/F={r['true']['r_early']:.2f}/{r['false']['r_early']:.2f} r_late T/F={r['true']['r_late']:.2f}/{r['false']['r_late']:.2f} metric={r['metric']:.4f} kill_both={r['kill_both_arms']}", flush=True)
    out["adapt_bg"] = ad

    print("=== GABA_B clean windows and sub-silencing burst ===", flush=True)
    gb = {}
    for amp, qgb, fg in ((0.2, 0.006, 0.5), (0.3, 0.006, 0.5), (0.2, 0.004, 0.4), (0.12, 0.006, 0.4), (0.15, 0.004, 0.3)):
        r = probe_gabab_clean(amp, qgb, fg, 21)
        gb[f"{amp}_{qgb}_{fg}"] = r
        print(f"amp={amp} qgb={qgb} fg={fg}: metric={r['metric']:.4f} hyper T/F={r['true']['hyper_mv']:.4f}/{r['false']['hyper_mv']:.4f} Er_post T/F={r['true']['e_rate_post_hz']:.2f}/{r['false']['e_rate_post_hz']:.2f} kill={r['kill']}", flush=True)
    out["gabab_clean"] = gb

    print("=== Extracellular K sub-seizure drive ===", flush=True)
    ek = {}
    for rel, amp, bg in ((0.01, 0.18, True), (0.02, 0.16, True), (0.02, 0.20, True), (0.03, 0.15, True), (0.02, 0.05, False)):
        r = probe_k_clean(rel, amp, bg, 21)
        ek[f"{rel}_{amp}_{bg}"] = r
        print(f"rel={rel} amp={amp} bg={bg}: k_ex={r['metric']:.4f} r_dr T/F={r['true']['r_dr']:.2f}/{r['false']['r_dr']:.2f} r_pre T={r['true']['r_pre']:.2f} kill={r['kill']}", flush=True)
    out["k_clean"] = ek

    print("=== Spine turnover prune sweep (fixed) ===", flush=True)
    sp = {}
    for mp in (80, 400, 1000, 2000):
        r = r1._ablate_spine_turnover(21, max_prune_per_event=mp)
        sp[str(mp)] = r
        print(f"mp={mp}: corr_act={r['true_summary']['corr']:.4f} corr_sp={r['true_summary']['corr_spine_vs_survival']:.4f} n_pruned={r['true_summary']['n_pruned']} e_frac={r['true_summary']['e_frac_remaining']:.3f} post_E_rate={r['true_summary']['post_e_rate_hz']:.2f} kill={r['kill_triggered']}", flush=True)
    out["spine_sweep"] = sp

    print("=== Structural birth pre-check ===", flush=True)
    sb = r1._ablate_structural_birth(21)
    out["structural_birth"] = sb
    print(f"birth metric={sb['metric_value']:.4f} rec_frac T/F={sb['true_summary']['recovery_fraction']:.3f}/{sb['false_summary']['recovery_fraction']:.3f} global_E_rate T={sb['true_summary']['global_e_rate_hz']:.2f} E_ratio T={sb['true_summary']['e_vs_pre_lesion_ratio']:.3f} kill={sb['kill_triggered']}", flush=True)

    p = ROOT / "results" / "mc_experiments" / "r1_admissions" / "fixture_precheck_round2.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"wall_sec": time.perf_counter() - t0, "results": out}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[r1 precheck r2] wrote {p} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
