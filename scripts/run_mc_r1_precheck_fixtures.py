#!/usr/bin/env python3
"""Pre-execution R1 fixture pre-checks (NOT admission experiments; never calls record_result).

Runs single-seed probes of ablation fixtures to choose fixture drive/budget parameters so
pre-registered kill_criterion windows are physically well-posed. expected_gain thresholds and
kill_criterion strings are never modified by this script.
"""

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


def main() -> None:
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    out: dict = {"seed": 21, "note": "fixture pre-check only, not admission evidence", "checks": {}}

    print("=== STP amended metric |PP-1| ===", flush=True)
    stp = r1._ablate_stp(21)
    out["checks"]["stp_current"] = stp
    print(json.dumps({k: stp[k] for k in ("metric_value", "kill_triggered")}, indent=2), stp["true_summary"]["pp_ratio_50ms"], flush=True)

    print("=== Adaptation amp sweep ===", flush=True)
    ad = {}
    for amp in (0.10, 0.15, 0.20, 0.25, 0.30):
        r = r1._ablate_adaptation(21, fixture_amp=amp)
        ad[str(amp)] = r
        print(f"amp={amp}: r_early F/T={r['false_summary']['r_early']:.2f}/{r['true_summary']['r_early']:.2f} r_late F/T={r['false_summary']['r_late']:.2f}/{r['true_summary']['r_late']:.2f} ai F/T={r['false_summary']['ai']:.3f}/{r['true_summary']['ai']:.3f} metric={r['metric_value']:.4f} kill={r['kill_triggered']}", flush=True)
    out["checks"]["adaptation_amp_sweep"] = ad

    print("=== GABA_B amended probe window ===", flush=True)
    gb = r1._ablate_gabab(21)
    out["checks"]["gabab_current"] = gb
    print(f"gabab metric={gb['metric_value']:.4f} hyper T/F={gb['true_summary']['hyper_mv']:.4f}/{gb['false_summary']['hyper_mv']:.4f} Er T/F={gb['true_summary']['e_rate_hz']:.2f}/{gb['false_summary']['e_rate_hz']:.2f} kill={gb['kill_triggered']}", flush=True)

    print("=== Neuromod fields amount sweep ===", flush=True)
    nm = {}
    for amt in (0.5, 1.0, 2.0, 4.0):
        # replicate _ablate_neuromod_fields with custom amount_per_tick on fixture only
        res = {}
        for flag in (False, True):
            eng = r1._make_cfg_and_eng(21, {"neuromod_fields": flag})
            eng.plasticity_enabled = False
            pos = eng.topo.positions.numpy()
            center = pos[np.argmax(pos[:, 0])]
            d = np.linalg.norm(pos - center[None, :], axis=1)
            patch = np.where(d < 80.0)[0]
            far = np.where(d > 300.0)[0]
            if len(patch) < 10:
                patch = np.argsort(d)[:20]
            if len(far) < 10:
                far = np.argsort(-d)[:20]
            base_rate = np.zeros(eng.N)
            with torch.no_grad():
                for _ in range(300):
                    spk = eng.step_one()
                    base_rate += spk[0].numpy()
            base_rate /= 0.3
            if flag:
                eng.stim_neuromodulator("ACh", amount_per_tick=float(amt), duration_ms=200.0, cell_ids=[int(i) for i in patch])
            stim_rate = np.zeros(eng.N)
            with torch.no_grad():
                for _ in range(300):
                    spk = eng.step_one()
                    stim_rate += spk[0].numpy()
            stim_rate /= 0.3
            d_patch = float(stim_rate[patch].mean() - base_rate[patch].mean())
            d_far = float(stim_rate[far].mean() - base_rate[far].mean())
            e_all = np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5
            res[flag] = {"patch_rate_change_hz": d_patch, "far_rate_change_hz": d_far, "contrast": d_patch - d_far, "mean_e_rate_hz": float(stim_rate[e_all].mean()), "base_e_rate_hz": float(base_rate[e_all].mean()), "n_patch": int(len(patch)), "n_far": int(len(far))}
        diff = res[True]["contrast"] - res[False]["contrast"]
        kill = not (0.2 <= res[True]["mean_e_rate_hz"] <= 50.0)
        nm[str(amt)] = {"true": res[True], "false": res[False], "metric_value": diff, "kill_triggered": kill}
        print(f"amt={amt}: contrast T/F={res[True]['contrast']:.3f}/{res[False]['contrast']:.3f} metric={diff:.3f} E_rate T={res[True]['mean_e_rate_hz']:.2f} (base {res[True]['base_e_rate_hz']:.2f}) n_patch={res[True]['n_patch']} n_far={res[True]['n_far']} kill={kill}", flush=True)
    out["checks"]["neuromod_amount_sweep"] = nm

    print("=== Extracellular K amp/release sweep ===", flush=True)
    ek = {}
    for rel, amp in ((0.01, 0.8), (0.02, 0.8), (0.03, 1.0), (0.05, 1.0)):
        res = {}
        for flag in (False, True):
            eng = r1._make_cfg_and_eng(21, {"extracellular_k": flag}, extra_ov={"background": {"enabled": False}, "mech": {"k_ext_release_per_spike": rel}})
            eng.plasticity_enabled = False
            exc_ids = np.where(np.asarray(eng.topo.phenotype_cell["is_exc"]) > 0.5)[0]
            k_idx = eng.reg.c_idx("K_ext") if flag else 0
            k_base = eng.state.cell_ch[:, :, k_idx].mean().item() if flag else 0.0
            r_pre, fin0 = r1._rate_over_window(eng, 100)
            eng.set_task(r1._ConstSensoryTask(exc_ids, amp=amp, burst_start=0, burst_end=100000, N=eng.N))
            r_driven, fin1 = r1._rate_over_window(eng, 400)
            k_mean = float(eng.state.cell_ch[:, :, k_idx].mean().item()) if flag else 0.0
            res[flag] = {"k_mean_excess_mM": k_mean - k_base, "r_driven_e_hz": r_driven, "r_pre_e_hz": r_pre, "finite_ok": fin0 and fin1}
        diff = res[True]["k_mean_excess_mM"] - res[False]["k_mean_excess_mM"]
        kill = bool((not (res[True]["finite_ok"] and res[False]["finite_ok"])) or (res[True]["r_driven_e_hz"] > 3.5 * res[False]["r_driven_e_hz"] + 5.0) or (res[True]["r_driven_e_hz"] > 50.0))
        ek[f"{rel}_{amp}"] = {"rel": rel, "amp": amp, "true": res[True], "false": res[False], "metric_value": diff, "kill_triggered": kill}
        print(f"rel={rel} amp={amp}: k_excess={diff:.4f} r_driven T/F={res[True]['r_driven_e_hz']:.2f}/{res[False]['r_driven_e_hz']:.2f} r_pre={res[True]['r_pre_e_hz']:.2f} kill={kill}", flush=True)
    out["checks"]["extracellular_k_sweep"] = ek

    print("=== Spine turnover prune budget sweep ===", flush=True)
    sp = {}
    for mp in (80, 400, 1000, 2000):
        r = r1._ablate_spine_turnover(21, max_prune_per_event=mp)
        sp[str(mp)] = r
        print(f"mp={mp}: corr_act={r['true_summary']['corr']:.4f} corr_sp={r['true_summary']['corr_spine_vs_survival']:.4f} n_pruned={r['true_summary']['n_pruned']} e_frac={r['true_summary']['e_frac_remaining']:.3f} post_E_rate={r['true_summary']['post_e_rate_hz']:.2f} kill={r['kill_triggered']}", flush=True)
    out["checks"]["spine_turnover_sweep"] = sp

    print("=== Structural birth single seed pre-check ===", flush=True)
    sb = r1._ablate_structural_birth(21)
    out["checks"]["structural_birth_current"] = sb
    print(f"birth metric={sb['metric_value']:.4f} rec_frac T/F={sb['true_summary']['recovery_fraction']:.3f}/{sb['false_summary']['recovery_fraction']:.3f} global_E_rate T={sb['true_summary']['global_e_rate_hz']:.2f} E_ratio T={sb['true_summary']['e_vs_pre_lesion_ratio']:.3f} kill={sb['kill_triggered']}", flush=True)

    out["wall_sec"] = time.perf_counter() - t0
    p = ROOT / "results" / "mc_experiments" / "r1_admissions" / "fixture_precheck.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[r1 precheck] wrote {p} in {out['wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
