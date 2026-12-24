#!/usr/bin/env python3
"""R2 circuit-statistics benchmark: V1 laminar vs generic substrate, spatial degree-preserving nulls vs ER nulls.

Rule 11: motif/reciprocity enrichment is tested against distance-binned degree-preserving nulls
(never Erdos-Renyi chance alone). We run BOTH distance-binned degree-preserving nulls and ER G(N,M)
nulls side by side to demonstrate how much spatial/distance-bin structure and degree heterogeneity
contribute to naive ER enrichment. Activity stats compared to Potjans & Diesmann 2014 reference
rates with explicit current-vs-conductance and subsampling caveats and `Claim scope` column.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
import sys
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.metrics import (
    distance_binned_degree_preserving_swaps,
    erdos_renyi_adjacency,
    population_band_power_fractions,
    spike_train_statistics,
    structural_network_stats,
    summarize_against_nulls,
)
from ncalive_brain.microcircuit.pool_context import boost_self, make_spawn_context
from ncalive_brain.microcircuit.potjans_data import (
    CONN_PROBS,
    PD14_REFERENCE_MEAN_RATES_HZ,
    POPULATIONS,
    POTJANS_PAPER_URL,
)
from ncalive_brain.microcircuit.provenance import build_base_manifest, claim_scope_label, validate_manifest

DEFAULT_R2_N = 1200
DEFAULT_R2_DEG = 40.0


def _np(a: Any) -> np.ndarray:
    if isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def make_r2_cfg(substrate: str, seed: int, bg: dict[str, Any], n_cells: int, deg: float) -> MicrocircuitConfig:
    ov = {
        "graph": {"substrate": substrate, "num_cells": int(n_cells), "mean_in_degree": float(deg)},
        "background": dict(bg),
        "plasticity": {"plasticity_enabled": False},
    }
    return MicrocircuitConfig.for_arm("A", seed=int(seed), overrides=ov)


def run_activity_for_cfg(cfg: MicrocircuitConfig, warmup_ms: int, run_ms: int, num_threads: int = 1) -> dict[str, Any]:
    torch.set_num_threads(max(1, int(num_threads)))
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.plasticity_enabled = False
    eng.rule.set_frozen(True)
    dt_ms = float(cfg.plant.dt_ms)
    n_warm = int(round(float(warmup_ms) / dt_ms))
    n_run = int(round(float(run_ms) / dt_ms))
    is_exc_np = _np(eng.topo.phenotype_cell["is_exc"]) > 0.5
    spk_parts = []
    with torch.no_grad():
        for _ in range(n_warm):
            eng.step_one()
        t0 = time.perf_counter()
        for _ in range(n_run):
            spk_parts.append(eng.step_one()[0].detach().cpu().numpy().astype(np.float32))
        sim_wall = time.perf_counter() - t0
    spk = np.stack(spk_parts, axis=0)
    st = spike_train_statistics(spk, dt_ms, exc_mask=is_exc_np)
    bands = population_band_power_fractions(spk, dt_ms)

    pheno = eng.topo.phenotype_cell
    pop8 = _np(pheno["pop8_idx"]).astype(np.int64)
    pop8_rates = []
    for p in range(8):
        m = pop8 == p
        pop8_rates.append(float(spk[:, m].sum() / max(1, int(m.sum())) / (n_run * dt_ms / 1000.0)))
    in_rates = {}
    for key in ("c_PV", "c_SST", "c_5HT3aR", "vip_expr"):
        if key in pheno:
            m = _np(pheno[key]) > 0.5
            in_rates[key] = {
                "n_cells": int(m.sum()),
                "mean_rate_hz": float(spk[:, m].sum() / max(1, int(m.sum())) / (n_run * dt_ms / 1000.0)) if m.any() else None,
            }

    s_idx = eng.reg.e_idx("s_ampa")
    with torch.no_grad():
        mat = eng.materialized_edge_ch()
    s_amp = mat[0, :, s_idx].detach().cpu().numpy()
    exc = is_exc_np
    sub_rates_e = float(spk[:, exc].sum() / max(1, int(exc.sum())) / (n_run * dt_ms / 1000.0))

    return {
        "seed": int(cfg.seed),
        "spike_stats": st,
        "band_power_fractions": bands,
        "pop8_rates_hz": pop8_rates,
        "in_class_rates": in_rates,
        "s_ampa_weight_stats": {
            "mean": float(s_amp.mean()), "std": float(s_amp.std()),
            "q05": float(np.quantile(s_amp, 0.05)), "median": float(np.median(s_amp)), "q95": float(np.quantile(s_amp, 0.95)),
        },
        "sim_wall_sec": sim_wall,
        "sim_ticks_per_sec": float(n_run / max(sim_wall, 1e-9)),
        "plasticity_enabled": bool(eng.plasticity_enabled),
        "mean_e_rate_hz": sub_rates_e,
    }


def activity_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    cfg = MicrocircuitConfig.from_dict(job["cfg_dict"])
    cfg.validate()
    out = run_activity_for_cfg(cfg, int(job["warmup_ms"]), int(job["run_ms"]), int(job.get("num_threads", 1)))
    out["substrate"] = cfg.graph.substrate
    return out


def null_worker(job: dict[str, Any]) -> dict[str, Any]:
    boost_self()
    t_start = time.perf_counter()
    src = np.asarray(job["src"], dtype=np.int64)
    dst = np.asarray(job["dst"], dtype=np.int64)
    pos = np.asarray(job["positions"], dtype=np.float64)
    n = int(pos.shape[0])
    kind = str(job["kind"])
    info: dict[str, Any] = {}
    degrees_ok = None
    bins_ok = None

    if kind == "spatial":
        ns, nd, info = distance_binned_degree_preserving_swaps(
            src, dst, pos,
            n_swap_attempts=int(job["n_swap_attempts"]),
            rng=np.random.default_rng(int(job["null_seed"])),
            bin_width_um=float(job.get("bin_width_um", 50.0)),
            enforce_each_edge_bin_preserved=True,
        )
        if job.get("verify_preservation", False):
            indeg0 = np.bincount(dst, minlength=n)
            indeg1 = np.bincount(nd, minlength=n)
            outdeg0 = np.bincount(src, minlength=n)
            outdeg1 = np.bincount(ns, minlength=n)
            degrees_ok = bool(np.array_equal(indeg0, indeg1) and np.array_equal(outdeg0, outdeg1))
            bw = float(job.get("bin_width_um", 50.0))
            len0 = np.linalg.norm(pos[src] - pos[dst], axis=1)
            len1 = np.linalg.norm(pos[ns] - pos[nd], axis=1)
            bins_ok = bool(np.array_equal(np.floor(len0 / bw), np.floor(len1 / bw))) and bool(np.array_equal(src, ns))
    elif kind == "er":
        adj = erdos_renyi_adjacency(n, int(len(src)), np.random.default_rng(int(job["null_seed"])))
        ns, nd = np.nonzero(adj)
        ns = ns.astype(np.int64)
        nd = nd.astype(np.int64)
        info = {"er_exact_edges": int(len(ns)), "target_edges": int(len(src))}
    else:
        raise ValueError(f"unknown null kind {kind}")

    st = structural_network_stats(ns, nd, pos)
    return {
        "kind": kind, "null_index": int(job["null_index"]), "substrate": job["substrate"], "graph_seed": int(job["graph_seed"]),
        "stats": st, "info": info,
        "degrees_preserved_exact": degrees_ok, "distance_bins_preserved_exact": bins_ok,
        "wall_sec": time.perf_counter() - t_start,
    }


def extract_topology_arrays(cfg: MicrocircuitConfig) -> dict[str, Any]:
    torch.set_num_threads(2)
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    src = _np(eng.topo.edge_src).astype(np.int64)
    dst = _np(eng.topo.edge_dst).astype(np.int64)
    pos = _np(eng.topo.positions).astype(np.float64)
    pop8 = _np(eng.topo.phenotype_cell["pop8_idx"]).astype(np.int64) if "pop8_idx" in eng.topo.phenotype_cell else None
    return {"src": src.tolist(), "dst": dst.tolist(), "positions": pos.tolist(), "E": int(len(src)), "N": int(pos.shape[0]), "pop8": pop8.tolist() if pop8 is not None else None}


def compute_realized_conn_probs(src: np.ndarray, dst: np.ndarray, pop8: np.ndarray, n: int) -> np.ndarray:
    src_pop = pop8[np.asarray(src, dtype=np.int64)]
    dst_pop = pop8[np.asarray(dst, dtype=np.int64)]
    bins = dst_pop * 8 + src_pop
    cnt = np.bincount(bins, minlength=64).reshape(8, 8).astype(np.float64)
    npop = np.bincount(pop8, minlength=8).astype(np.float64)
    denom = npop[:, None] * npop[None, :]  # target rows, source cols
    return np.divide(cnt, denom, out=np.zeros_like(cnt), where=denom > 0)


def run_precheck(work_dir: Path, workers: int, n_cells: int, deg: float) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    bg_grid = [
        {"enabled": True, "ext_e_hz": 6200.0, "ext_i_hz": 3600.0, "q_bg_e": 0.028, "q_bg_i": 0.018},
        {"enabled": True, "ext_e_hz": 4500.0, "ext_i_hz": 3600.0, "q_bg_e": 0.025, "q_bg_i": 0.018},
        {"enabled": True, "ext_e_hz": 8000.0, "ext_i_hz": 3600.0, "q_bg_e": 0.022, "q_bg_i": 0.020},
        {"enabled": True, "ext_e_hz": 10000.0, "ext_i_hz": 4000.0, "q_bg_e": 0.025, "q_bg_i": 0.022},
        {"enabled": True, "ext_e_hz": 12000.0, "ext_i_hz": 4000.0, "q_bg_e": 0.03, "q_bg_i": 0.025},
    ]
    jobs = []
    for gi, bg in enumerate(bg_grid):
        for s in (101, 102):
            cfg = make_r2_cfg("v1_laminar", s, bg, n_cells, deg)
            jobs.append({"cfg_dict": cfg.to_dict(), "warmup_ms": 1500, "run_ms": 3000, "num_threads": 1, "gi": gi, "bg": bg})
    ctx = make_spawn_context()
    with ctx.Pool(max(1, workers)) as pool:
        outs = pool.map(activity_worker, jobs)

    cand_summaries = []
    for gi, bg in enumerate(bg_grid):
        rows = [o for i, o in enumerate(outs) if jobs[i]["gi"] == gi]
        e_rate = float(np.mean([r["spike_stats"]["exc"]["mean_rate_hz"] for r in rows]))
        cv_vals = [r["spike_stats"]["exc"]["isi_cv_mean"] for r in rows if r["spike_stats"]["exc"]["isi_cv_mean"] is not None]
        cv = float(np.mean(cv_vals)) if cv_vals else None
        active_frac = float(np.mean([r["spike_stats"]["exc"]["active_frac_gt_0p5hz"] for r in rows]))
        sync = float(np.mean([r["spike_stats"]["sync_max20_over_mean"] for r in rows]))
        # Score: closeness to target E rate 4.0 Hz and CV 0.85 plus stability bounds
        score = abs(e_rate - 4.0) / 4.0 + (abs(cv - 0.85) if cv is not None else 2.0) + max(0.0, sync - 2.0) * 2.0 + max(0.0, 0.7 - active_frac) * 4.0
        cand_summaries.append(
            {
                "gi": gi, "bg": bg, "mean_E_rate_hz": e_rate, "mean_E_isi_cv": cv,
                "active_frac_gt_0p5hz": active_frac, "sync_max20_over_mean": sync,
                "precheck_score_lower_better": score,
            }
        )
    best = min(cand_summaries, key=lambda c: c["precheck_score_lower_better"])

    # Spatial null timing & acceptance precheck at 10xE attempts on seed 21 laminar
    cfg_top = make_r2_cfg("v1_laminar", 21, best["bg"], n_cells, deg)
    top = extract_topology_arrays(cfg_top)
    nt0 = time.perf_counter()
    res_one = null_worker(
        {
            "kind": "spatial", "src": top["src"], "dst": top["dst"], "positions": top["positions"],
            "n_swap_attempts": int(10 * top["E"]), "null_seed": 777, "null_index": 0, "substrate": "v1_laminar",
            "graph_seed": 21, "bin_width_um": 50.0, "verify_preservation": True,
        }
    )
    null_wall_one = time.perf_counter() - nt0

    out = {
        "chosen_background": best["bg"],
        "chosen_bg_selection_rule": "min precheck_score = |E_rate-4|/4 + |CV-0.85| + 2*max(0,sync-2) + 4*max(0,0.7-active_frac) over 5 pre-registered candidates on seeds 101,102 (disjoint from full activity seeds 301..304)",
        "bg_candidates_summary": cand_summaries,
        "spatial_null_precheck": {
            "n_swap_attempts": int(10 * top["E"]), "swap_attempts_per_edge": 10.0,
            "acceptance_rate": res_one["info"].get("acceptance_rate"),
            "accepted_swaps": res_one["info"].get("accepted_swaps"),
            "degrees_preserved_exact": res_one["degrees_preserved_exact"],
            "distance_bins_preserved_exact": res_one["distance_bins_preserved_exact"],
            "one_null_wall_sec": null_wall_one,
        },
        "n_cells": int(n_cells), "mean_in_degree": float(deg), "E_edges": int(top["E"]),
        "wall_sec": time.perf_counter() - t0,
        "code_version": code_version(),
    }
    (work_dir / "precheck.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[r2 precheck] chosen bg={best['bg']} E_rate={best['mean_E_rate_hz']:.2f}Hz CV={best['mean_E_isi_cv']} null wall={null_wall_one:.2f}s acc={res_one['info'].get('acceptance_rate')}", flush=True)
    return out


def _aggregate_null_summary(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ("reciprocity_frac_edges", "mutual_dyads", "mean_local_clustering_undirected", "transitive_triangles", "chain3_no_shortcut", "cycles_3")
    out = {}
    for k in keys:
        z_vals = [s["comparison"][k]["z_score"] for s in per_seed if s["comparison"][k]["z_score"] is not None and math.isfinite(s["comparison"][k]["z_score"])]
        ratios = [s["comparison"][k]["enrichment_ratio"] for s in per_seed if s["comparison"][k]["enrichment_ratio"] is not None and math.isfinite(s["comparison"][k]["enrichment_ratio"])]
        p_vals = [s["comparison"][k]["empirical_p_high"] for s in per_seed if s["comparison"][k]["empirical_p_high"] is not None]
        obs_vals = [s["observed"][k] for s in per_seed]
        null_means = [s["comparison"][k]["null_mean"] for s in per_seed if s["comparison"][k]["null_mean"] is not None]
        out[k] = {
            "observed_mean_over_seeds": float(np.mean(obs_vals)),
            "null_mean_over_seeds": float(np.mean(null_means)) if null_means else None,
            "z_score_mean_over_seeds": float(np.mean(z_vals)) if z_vals else None,
            "enrichment_ratio_mean_over_seeds": float(np.mean(ratios)) if ratios else None,
            "fraction_seeds_p_high_lt_0p05": float(np.mean([1.0 if p < 0.05 else 0.0 for p in p_vals])) if p_vals else None,
        }
    return out


def render_r2_markdown(s: dict[str, Any]) -> str:
    cs_un = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    lines = [
        "## Microcircuit R2 — Circuit statistics vs spatial degree-preserving and ER nulls; Potjans reference comparison",
        "",
        f"- Plant: `N={s['n_cells']}`, `mean_in_degree={s['mean_in_degree']}`, fixed positions, `plasticity_enabled=False` during activity benchmark. Nulls per graph per type: `{s['n_null']}`.",
        f"- Precheck-locked background (selected on seeds 101–102, disjoint from activity seeds): `{s['chosen_background']}`. Spatial null swap attempts per edge `{s['swap_attempts_per_edge']}` (`bin_width_um={s['bin_width_um']}`, per-slot distance bin & exact in/out degrees enforced).",
        f"- All comparisons below are model/model-prior benchmarks (`comparison_type='unmatched_prediction'`, `biological_claim_ceiling='algorithmic_level_only'`). **Claim scope:** {cs_un}.",
        "",
        "### Structural metrics vs distance-binned degree-preserving nulls and ER G(N,M) nulls (mean across graph seeds)",
        "",
        "| Substrate | Metric | Observed mean | Spatial degree-preserving null mean | Spatial z | Spatial enrichment | ER null mean | ER z | ER enrichment | Claim scope |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sub, blk in s["by_substrate"].items():
        sp = blk["spatial_null_summary_over_seeds"]
        er = blk["er_null_summary_over_seeds"]
        for k in ("reciprocity_frac_edges", "mutual_dyads", "mean_local_clustering_undirected", "transitive_triangles", "chain3_no_shortcut", "cycles_3"):
            a = sp[k]; b = er[k]
            ez = f"{b['z_score_mean_over_seeds']:.2f}" if b["z_score_mean_over_seeds"] is not None else "n/a"
            sz = f"{a['z_score_mean_over_seeds']:.2f}" if a["z_score_mean_over_seeds"] is not None else "n/a"
            erat = f"{a['enrichment_ratio_mean_over_seeds']:.3f}" if a["enrichment_ratio_mean_over_seeds"] is not None else "n/a"
            brr = f"{b['enrichment_ratio_mean_over_seeds']:.3f}" if b["enrichment_ratio_mean_over_seeds"] is not None else "n/a"
            nm_sp = f"{a['null_mean_over_seeds']:.2f}" if a["null_mean_over_seeds"] is not None else "n/a"
            nm_er = f"{b['null_mean_over_seeds']:.2f}" if b["null_mean_over_seeds"] is not None else "n/a"
            lines.append(f"| {sub} | {k} | {a['observed_mean_over_seeds']:.4f} | {nm_sp} | {sz} | {erat} | {nm_er} | {ez} | {brr} | {cs_un} |")
    lines += [
        "",
        f"- Spatial null preservation verified on sampled nulls: `degrees_preserved_exact_all = {s.get('degrees_preserved_exact_all')}`, `distance_bins_preserved_exact_all = {s.get('distance_bins_preserved_exact_all')}`; mean swap acceptance `{s.get('mean_swap_acceptance_rate')}`.",
        "",
        "### Potjans & Diesmann (2014) 8-population reference mean rate comparison (V1 laminar substrate)",
        "",
        f"- Potjans source: {s['potjans_source_url']} (`full_mean_rates` from PD14 `parameter_definitions.py`). PD14 is a **current-based** full-density reference simulation (`iaf_psc_exp`, `~77,169` neurons, ~`K_CC` 1500–2900 in-degrees) while our scaffold is **conductance-based** and subsampled (`N={s['n_cells']}`, `mean_in_degree={s['mean_in_degree']}`) with fixed weights. These are model-prior reference values, NOT direct in-vivo ground truth. **Claim scope:** {claim_scope_label('unmatched_prediction', 'algorithmic_level_only')}.",
        "",
        "| Population | Model mean rate (Hz) ± SD across seeds | PD14 reference simulated rate (Hz) | Ratio (model/PD14) | Claim scope |",
        "|---|---:|---:|---:|---|",
    ]
    pc = s["potjans_rate_comparison"]
    for i, name in enumerate(POPULATIONS):
        m = pc["model_mean_rates_hz"][i]
        sd = pc["model_std_rates_hz"][i]
        r = pc["potjans_rates_hz"][i]
        lines.append(f"| {name} | {m:.3f} ± {sd:.3f} | {r:.3f} | {m / max(r, 1e-9):.3f} | {cs_un} |")
    lines += [
        f"- Cross-population correlation across 8 populations: Pearson `r = {pc['pearson_r_across_8_pops']}`; overall E mean rate `{pc['model_overall_E_rate_hz']:.3f} Hz`, E ISI CV `{pc['model_E_isi_cv']}`, sync `max20/mean = {pc['model_sync_max20_over_mean']}`.",
        "",
        "| Substrate | E mean rate (Hz) | I mean rate (Hz) | E ISI CV | active E frac >0.5Hz | sync max20/mean | pairwise corr 10ms | Claim scope |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for sub, blk in s["by_substrate"].items():
        ac = blk["activity_summary"]
        st = ac["spike_stats_mean"]
        lines.append(
            f"| {sub} | {st['exc_mean_rate_hz']:.3f} | {st['inh_mean_rate_hz']:.3f} | {st['exc_isi_cv_mean']} | "
            f"{st['exc_active_frac']:.3f} | {st['sync_max20_over_mean']:.3f} | {st['pairwise_corr_10ms_mean']:.4f} | {cs_un} |"
        )
    return "\n".join(lines)


def write_md_block(path: Path, block: str, begin: str, end: str) -> None:
    txt = path.read_text(encoding="utf-8") if path.exists() else ""
    if begin in txt and end in txt:
        new = txt.split(begin)[0] + begin + "\n" + block + "\n" + end + txt.split(end)[1]
    else:
        new = txt.rstrip() + "\n\n" + begin + "\n" + block + "\n" + end + "\n"
    path.write_text(new, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("precheck", "full", "render", "all"), default="all")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-cells", type=int, default=DEFAULT_R2_N)
    ap.add_argument("--mean-in-degree", type=float, default=DEFAULT_R2_DEG)
    ap.add_argument("--n-null", type=int, default=20)
    ap.add_argument("--n-graph-seeds", type=int, default=5)
    ap.add_argument("--work-dir", type=str, default="results/mc_experiments/r2")
    ap.add_argument("--write-docs", action="store_true")
    args = ap.parse_args()

    work_dir = ROOT / args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, int(args.workers))

    if args.part == "render":
        s_path = work_dir / "r2_summary.json"
        if not s_path.exists():
            s_path = ROOT / "docs" / "data" / "mc_r2_summary.json"
        s = json.loads(s_path.read_text(encoding="utf-8"))
        (ROOT / "docs" / "data" / "mc_r2_summary.json").write_text(json.dumps(s, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_md_block(ROOT / "docs" / "EXPERIMENTS.md", render_r2_markdown(s), "<!-- MC_R2_BEGIN -->", "<!-- MC_R2_END -->")
        print("[r2 render] re-rendered EXPERIMENTS.md MC_R2 block with Claim scope table columns from saved summary", flush=True)
        return

    if args.part in ("precheck", "all"):
        pre = run_precheck(work_dir, workers, int(args.n_cells), float(args.mean_in_degree))
        if args.part == "precheck":
            return
    else:
        pp = work_dir / "precheck.json"
        if not pp.exists():
            pre = run_precheck(work_dir, workers, int(args.n_cells), float(args.mean_in_degree))
        else:
            pre = json.loads(pp.read_text(encoding="utf-8"))

    bg = pre["chosen_background"]
    n_cells = int(pre["n_cells"])
    deg = float(pre["mean_in_degree"])
    n_null = int(args.n_null)
    if n_null < 20:
        raise SystemExit("Official R2 run requires >= 20 spatial nulls (and runs >=20 ER nulls); use direct function tests for smaller unit checks")
    if int(args.n_graph_seeds) < 5:
        raise SystemExit("Official R2 requires >=5 graph seeds")
    graph_seeds = [21 + i for i in range(int(args.n_graph_seeds))]
    activity_seeds = [301, 302, 303, 304, 305]

    ctx = make_spawn_context()
    t_all0 = time.perf_counter()

    by_substrate: dict[str, Any] = {}
    null_jobs_all: list[dict[str, Any]] = []
    topo_meta: dict[str, Any] = {}
    obs_cache: dict[tuple[str, int], dict[str, Any]] = {}

    for sub in ("v1_laminar", "generic"):
        by_substrate[sub] = {"per_seed_nulls": {"spatial": [], "er": []}}
        c_probs = []
        for gi, gseed in enumerate(graph_seeds):
            cfg_t = make_r2_cfg(sub, gseed, bg, n_cells, deg)
            tp = extract_topology_arrays(cfg_t)
            topo_meta[sub] = {"E": tp["E"], "N": tp["N"], "E_over_N_mean_in_degree": tp["E"] / max(1, tp["N"])}
            obs_cache[(sub, gseed)] = structural_network_stats(np.asarray(tp["src"]), np.asarray(tp["dst"]), np.asarray(tp["positions"]))
            if sub == "v1_laminar":
                cp = compute_realized_conn_probs(np.asarray(tp["src"]), np.asarray(tp["dst"]), np.asarray(tp["pop8"]), n_cells)
                c_probs.append(cp)
            for ni in range(n_null):
                null_jobs_all.append(
                    {
                        "kind": "spatial", "src": tp["src"], "dst": tp["dst"], "positions": tp["positions"],
                        "n_swap_attempts": int(pre["spatial_null_precheck"]["swap_attempts_per_edge"] * tp["E"]),
                        "null_seed": 100000 * (gi + 1) + ni + (0 if sub == "v1_laminar" else 50000),
                        "null_index": ni, "substrate": sub, "graph_seed": gseed, "bin_width_um": 50.0,
                        "verify_preservation": (ni < 3),
                    }
                )
            for ni in range(n_null):
                null_jobs_all.append(
                    {
                        "kind": "er", "src": tp["src"], "dst": tp["dst"], "positions": tp["positions"],
                        "null_seed": 200000 * (gi + 1) + ni + (0 if sub == "v1_laminar" else 50000),
                        "null_index": ni, "substrate": sub, "graph_seed": gseed,
                    }
                )
        if sub == "v1_laminar":
            by_substrate[sub]["realized_conn_probs_mean_target_source"] = np.mean(np.stack(c_probs, axis=0), axis=0).tolist()
            by_substrate[sub]["potjans_conn_probs_target_source"] = CONN_PROBS.tolist()

    # Activity runs on disjoint fresh seeds
    act_jobs = []
    for sub in ("v1_laminar", "generic"):
        for s in activity_seeds:
            cfg_a = make_r2_cfg(sub, s, bg, n_cells, deg)
            act_jobs.append({"cfg_dict": cfg_a.to_dict(), "warmup_ms": 1500, "run_ms": 8000, "num_threads": 1})

    with ctx.Pool(workers) as pool:
        act_outs = pool.map(activity_worker, act_jobs)
        null_outs = list(pool.imap(null_worker, null_jobs_all, chunksize=1))
        print(f"[r2 full] finished {len(act_outs)} activity runs and {len(null_outs)} null networks in {time.perf_counter() - t_all0:.1f}s", flush=True)

    for sub in ("v1_laminar", "generic"):
        sub_acts = [o for o in act_outs if o["substrate"] == sub]
        e_rates = [r["spike_stats"]["exc"]["mean_rate_hz"] for r in sub_acts]
        i_rates = [r["spike_stats"]["inh"]["mean_rate_hz"] for r in sub_acts]
        cvs = [r["spike_stats"]["exc"]["isi_cv_mean"] for r in sub_acts if r["spike_stats"]["exc"]["isi_cv_mean"] is not None]
        af = [r["spike_stats"]["exc"]["active_frac_gt_0p5hz"] for r in sub_acts]
        syncs = [r["spike_stats"]["sync_max20_over_mean"] for r in sub_acts]
        cors = [r["spike_stats"]["pairwise_corr_10ms_mean"] for r in sub_acts]
        by_substrate[sub]["activity_summary"] = {
            "n_seeds": len(sub_acts),
            "activity_seeds": [int(r["seed"]) for r in sub_acts],
            "spike_stats_mean": {
                "exc_mean_rate_hz": float(np.mean(e_rates)),
                "inh_mean_rate_hz": float(np.mean(i_rates)),
                "exc_isi_cv_mean": (float(np.mean(cvs)) if cvs else None),
                "exc_active_frac": float(np.mean(af)),
                "sync_max20_over_mean": float(np.mean(syncs)),
                "pairwise_corr_10ms_mean": float(np.mean(cors)),
            },
            "exc_isi_cv_std": (float(np.std(cvs)) if cvs else None),
            "band_power_fractions_mean": {
                k: float(np.mean([r["band_power_fractions"].get(k, 0.0) for r in sub_acts]))
                for k in sub_acts[0]["band_power_fractions"].keys()
            },
            "per_seed": sub_acts,
        }

        for kind in ("spatial", "er"):
            per_seed_list = []
            for gseed in graph_seeds:
                recs = [
                    r for r in null_outs
                    if r["substrate"] == sub and r["graph_seed"] == gseed and r["kind"] == kind
                ]
                obs = obs_cache[(sub, gseed)]
                null_stats_list = [r["stats"] for r in recs]
                comp = summarize_against_nulls(obs, null_stats_list)
                per_seed_list.append(
                    {
                        "graph_seed": gseed, "observed": obs, "comparison": comp,
                        "n_null": len(recs),
                        "nulls_preserved_check_n": sum(1 for r in recs if r["degrees_preserved_exact"] is not None),
                    }
                )
            by_substrate[sub]["per_seed_nulls"][kind] = per_seed_list
            by_substrate[sub][f"{kind}_null_summary_over_seeds"] = _aggregate_null_summary(per_seed_list)

    # Degree & distance bin preservation checks across verified nulls
    sp_checks = [r for r in null_outs if r["kind"] == "spatial" and r["degrees_preserved_exact"] is not None]
    acc_rates = [float(r["info"].get("acceptance_rate", 0.0)) for r in null_outs if r["kind"] == "spatial"]

    # Potjans comparison on laminar
    lam_acts = by_substrate["v1_laminar"]["activity_summary"]["per_seed"]
    pop_rates = np.asarray([r["pop8_rates_hz"] for r in lam_acts], dtype=np.float64)
    model_pop_mean = pop_rates.mean(axis=0)
    model_pop_std = pop_rates.std(axis=0, ddof=1) if pop_rates.shape[0] > 1 else np.zeros(8)
    pot_rates = PD14_REFERENCE_MEAN_RATES_HZ
    pearson_r = float(np.corrcoef(model_pop_mean, pot_rates)[0, 1]) if np.std(model_pop_mean) > 0 else None
    potjans_comparison = {
        "model_mean_rates_hz": model_pop_mean.tolist(),
        "model_std_rates_hz": model_pop_std.tolist(),
        "potjans_rates_hz": pot_rates.tolist(),
        "pearson_r_across_8_pops": pearson_r,
        "model_overall_E_rate_hz": by_substrate["v1_laminar"]["activity_summary"]["spike_stats_mean"]["exc_mean_rate_hz"],
        "model_E_isi_cv": by_substrate["v1_laminar"]["activity_summary"]["spike_stats_mean"]["exc_isi_cv_mean"],
        "model_sync_max20_over_mean": by_substrate["v1_laminar"]["activity_summary"]["spike_stats_mean"]["sync_max20_over_mean"],
        "caveats": [
            "PD14 reference uses current-based iaf_psc_exp synapses, full density (~77,169 neurons, K_CC ~1500-2900), and NEST background; ours is conductance-based subsampled N=1200, deg=40 with fixed weights.",
            "PD14 full_mean_rates are simulated model reference values from parameter_definitions.py, not direct experimental in-vivo measurements.",
            "Subsampled fan-in and conductance rescaling differ from PD14 full column; comparison is qualitative/model-prior benchmark (`comparison_type='unmatched_prediction'`).",
        ],
        "source_url": POTJANS_PAPER_URL,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
    }

    # Build and validate manifest on representative arm A engine
    cfg_m = make_r2_cfg("v1_laminar", 21, bg, n_cells, deg)
    eng_m = MicrocircuitEngine(cfg_m, B=1, device="cpu")
    manifest = build_base_manifest(
        eng_m, eng_m.rule, seed=21, code_version=code_version(), comparison_type="unmatched_prediction",
        extra={
            "arm": "A", "mechanism_origin": "mechanistic_teacher", "training_signal": "none_mechanistic_plasticity_disabled",
            "experiment": "mc_r2_circuit_statistics", "n_null_spatial": n_null, "n_null_er": n_null,
            "plasticity_enabled_during_eval": False,
        },
    )
    manifest = validate_manifest(manifest)

    summary = {
        "experiment": "mc_r2_circuit_statistics",
        "record_type": "measured_R2_summary",
        "n_cells": n_cells, "mean_in_degree": deg, "n_null": n_null, "n_er_null": n_null,
        "n_graph_seeds": len(graph_seeds), "graph_seeds": graph_seeds,
        "swap_attempts_per_edge": float(pre["spatial_null_precheck"]["swap_attempts_per_edge"]),
        "bin_width_um": 50.0,
        "chosen_background": bg,
        "precheck": pre,
        "by_substrate": by_substrate,
        "topology_meta": topo_meta,
        "potjans_rate_comparison": potjans_comparison,
        "potjans_source_url": POTJANS_PAPER_URL,
        "degrees_preserved_exact_all": all(bool(r["degrees_preserved_exact"]) for r in sp_checks),
        "distance_bins_preserved_exact_all": all(bool(r["distance_bins_preserved_exact"]) for r in sp_checks),
        "mean_swap_acceptance_rate": float(np.mean(acc_rates)) if acc_rates else None,
        "min_swap_acceptance_rate": float(min(acc_rates)) if acc_rates else None,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "manifest": manifest,
        "code_version": code_version(),
        "wall_time_total_sec": time.perf_counter() - t_all0,
    }

    summary["nonfinite_floats_serialized_as_null"] = True
    summary = _json_safe(summary)
    (work_dir / "r2_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.write_docs:
        out_p = ROOT / "docs" / "data" / "mc_r2_summary.json"
        out_p.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        write_md_block(ROOT / "docs" / "EXPERIMENTS.md", render_r2_markdown(summary), "<!-- MC_R2_BEGIN -->", "<!-- MC_R2_END -->")
        print(f"[r2] wrote {out_p} and EXPERIMENTS.md MC_R2 block", flush=True)
    print(
        f"[r2] preservation degrees={summary['degrees_preserved_exact_all']} bins={summary['distance_bins_preserved_exact_all']} "
        f"accept={summary['mean_swap_acceptance_rate']} potjans pearson r={pearson_r}",
        flush=True,
    )


if __name__ == "__main__":
    main()
