#!/usr/bin/env python3
"""Sweep external Poisson background parameters for AI-like spontaneous activity.

Uses real script file + spawn-safe top-level workers (never run multiprocessing from <stdin>).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def eval_background_point(args: tuple[int, dict[str, float], dict[str, Any]]) -> dict[str, Any]:
    idx, p, common = args
    import torch
    torch.set_num_threads(1)

    from ncalive_brain.microcircuit.config import MicrocircuitConfig
    from ncalive_brain.microcircuit.engine import MicrocircuitEngine

    overrides = {
        "graph": {
            "num_cells": int(common["num_cells"]),
            "mean_in_degree": float(common["mean_in_degree"]),
        },
        "background": {
            "enabled": True,
            "ext_e_hz": float(p["ext_e_hz"]),
            "ext_i_hz": float(p["ext_i_hz"]),
            "q_bg_e": float(p["q_bg_e"]),
            "q_bg_i": float(p["q_bg_i"]),
        },
        "plasticity": {"plasticity_enabled": False},
    }
    if "tau_gaba_ms" in p:
        overrides["plant"] = {"tau_gaba_ms": float(p["tau_gaba_ms"])}
    cfg = MicrocircuitConfig.for_arm("A", seed=int(common["seed"]), overrides=overrides)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.plasticity_enabled = False
    exc_mask = torch.tensor(eng.topo.phenotype_cell["is_exc"] > 0.5)
    inh_mask = ~exc_mask

    eng.step(int(common.get("warmup_ms", 200)))
    T = int(common.get("measure_ms", 1500))
    rec = np.empty((T, eng.N), dtype=np.float32)
    v_sum = np.zeros(eng.N, dtype=np.float64)
    for t in range(T):
        eng.step_one()
        rec[t] = eng.state.spike_now[0].cpu().numpy()
        v_sum += eng.state.cell_ch[0, :, eng.reg.c_idx("v")].cpu().numpy()

    dur_s = T / 1000.0
    rate_e_per_neuron = rec[:, exc_mask].sum(axis=0) / dur_s
    rate_i_per_neuron = rec[:, inh_mask].sum(axis=0) / dur_s
    rate_e = float(rate_e_per_neuron.mean())
    rate_i = float(rate_i_per_neuron.mean())

    def isi_cv(mask_np: np.ndarray) -> float:
        cvs = []
        for j in np.where(mask_np)[0]:
            ts = np.where(rec[:, j] > 0.5)[0]
            if len(ts) >= 4:
                isis = np.diff(ts)
                m = float(isis.mean())
                if m > 0:
                    cvs.append(float(isis.std() / m))
        return float(np.mean(cvs)) if cvs else float("nan")

    cv_e_raw = isi_cv(exc_mask.numpy())
    cv_i_raw = isi_cv(inh_mask.numpy())
    bin20 = rec.sum(axis=1)[: (T // 20) * 20].reshape(-1, 20).mean(axis=1)
    sync_ratio = float(bin20.max() / max(float(bin20.mean()), 1e-6))
    corr_sample = _mean_pair_corr(rec[:, exc_mask][:1000, :80])
    v_mean_e = float((v_sum[exc_mask.numpy()] / T).mean())
    active_e = float((rate_e_per_neuron > 0.5).mean())

    target_e = float(common.get("target_e_rate_hz", 4.0))
    cv_valid = cv_e_raw if np.isfinite(cv_e_raw) else 0.0
    score = abs(rate_e - target_e) / target_e + 1.5 * abs(cv_valid - 1.0) + max(0.0, sync_ratio - 2.0)
    cv_e = float(cv_e_raw) if np.isfinite(cv_e_raw) else None
    cv_i = float(cv_i_raw) if np.isfinite(cv_i_raw) else None
    return {
        "idx": idx,
        **p,
        "e_rate_hz": rate_e,
        "i_rate_hz": rate_i,
        "isi_cv_e": cv_e,
        "isi_cv_i": cv_i,
        "sync_max20_over_mean": sync_ratio,
        "pair_corr_e_sample": corr_sample,
        "v_mean_e_mv": v_mean_e,
        "active_frac_e": active_e,
        "score": score,
    }


def _mean_pair_corr(x: np.ndarray) -> float:
    if x.shape[1] < 2:
        return 0.0
    stds = x.std(axis=0)
    x = x[:, stds > 1e-8]
    if x.shape[1] < 2:
        return 0.0
    c = np.corrcoef(x.T)
    off = c[np.triu_indices(c.shape[0], k=1)]
    off = off[np.isfinite(off)]
    return float(off.mean()) if off.size else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-cells", type=int, default=600)
    ap.add_argument("--mean-in-degree", type=float, default=40.0)
    ap.add_argument("--samples", type=int, default=48)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--target-e-rate-hz", type=float, default=4.0)
    ap.add_argument("--out", type=str, default="docs/data/mc_g1_plant_sweep.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    params: list[dict[str, float]] = []
    for _ in range(args.samples):
        qe = float(np.exp(rng.uniform(np.log(0.008), np.log(0.04))))
        qi = float(qe * np.exp(rng.uniform(np.log(0.5), np.log(1.6))))
        target_ga = float(rng.uniform(0.2, 0.55))
        target_gg = float(rng.uniform(0.1, 0.6))
        ext_e = target_ga / (qe * 2.0) * 1000.0
        ext_i = target_gg / (qi * 5.0) * 1000.0
        params.append({"ext_e_hz": ext_e, "ext_i_hz": ext_i, "q_bg_e": qe, "q_bg_i": qi})

    common = {
        "num_cells": args.num_cells,
        "mean_in_degree": args.mean_in_degree,
        "seed": args.seed,
        "target_e_rate_hz": args.target_e_rate_hz,
    }
    jobs = [(i, p, common) for i, p in enumerate(params)]
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool:
            results = pool.map(eval_background_point, jobs)
    else:
        results = [eval_background_point(j) for j in jobs]

    ranked = sorted(results, key=lambda r: r["score"])
    out = {
        "num_cells": args.num_cells,
        "mean_in_degree": args.mean_in_degree,
        "seed": args.seed,
        "measure_ms": 1500,
        "warmup_ms": 200,
        "plasticity_enabled_during_sweep": False,
        "candidates_ranked": ranked,
        "top_10": ranked[:10],
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}; top candidates:")
    for r in ranked[:10]:
        print(
            f"ext_e={r['ext_e_hz']:.0f} ext_i={r['ext_i_hz']:.0f} qe={r['q_bg_e']:.4f} qi={r['q_bg_i']:.4f} "
            f"-> E={r['e_rate_hz']:.2f}Hz I={r['i_rate_hz']:.2f}Hz CV_E={r['isi_cv_e']} CV_I={r['isi_cv_i']} "
            f"sync={r['sync_max20_over_mean']:.2f} corr={r['pair_corr_e_sample']:.4f} vE={r['v_mean_e_mv']:.1f} actE={r['active_frac_e']:.2f}"
        )


if __name__ == "__main__":
    main()
