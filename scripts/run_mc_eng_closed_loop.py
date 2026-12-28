#!/usr/bin/env python3
"""EG-2 long closed-loop (20,000 ticks) validation on ENG-SUP checkpoints (dev seeds only).

Engineering mode: is_scientific_result=False, zero experimental-search budget. Reads immutable
docs/data/mc_eng_gate_events_eval.json (never rewrites it) and writes docs/data/mc_eng_closed_loop_eval.json.
Thresholds and per-seed/model/group pass rules imported unchanged from scripts/run_mc_eng_gate.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit import eng
from ncalive_brain.microcircuit.eng_gate import ENG_GATE_EVENTS_JSON_REL
from ncalive_brain.microcircuit.pool_context import make_spawn_context
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label
from run_mc_eng_gate import (
    EG2_THRESHOLDS,
    SUP_PASS_FRACTION_NEEDED,
    _long_per_seed_stable,
    eg2_model_pass,
)

ENG_CLOSED_LOOP_JSON_REL = "docs/data/mc_eng_closed_loop_eval.json"


def aggregate_eg2_for_model(label: str, ho_seeds: list[int], by_key: dict[tuple[Any, ...], dict[str, Any]]) -> dict[str, Any]:
    recs_e = [by_key[(label, "ENG-SUP", int(s))] for s in ho_seeds]
    recs_a = [by_key[(label, "A", int(s))] for s in ho_seeds]
    recs_nl = [by_key[(label, "no_learning", int(s))] for s in ho_seeds]

    stable_count = sum(1 for r in recs_e if _long_per_seed_stable(r))
    corrs = []
    gains, a_gains = [], []
    for e, a, nl in zip(recs_e, recs_a, recs_nl):
        if float(np.std(e["s_ampa_bins"])) > 1e-12 and float(np.std(a["s_ampa_bins"])) > 1e-12:
            c = float(np.corrcoef(e["s_ampa_bins"], a["s_ampa_bins"])[0, 1])
        else:
            c = 1.0 if e["s_ampa_bins"] == a["s_ampa_bins"] else 0.0
        corrs.append(c)
        gains.append(float(e["probe_777_q_ro_diff_hz"]) - float(nl["probe_777_q_ro_diff_hz"]))
        a_gains.append(float(a["probe_777_q_ro_diff_hz"]) - float(nl["probe_777_q_ro_diff_hz"]))

    mean_e_s_end = float(np.mean([r["s_ampa_end_mean"] for r in recs_e]))
    mean_a_s_end = float(np.mean([r["s_ampa_end_mean"] for r in recs_a]))
    agg = {
        "n_seeds": len(ho_seeds), "n_stable_seeds": stable_count,
        "s_bins_corr_with_A_mean": float(np.mean(corrs)), "s_bins_corr_per_seed": corrs,
        "mean_e_s_end": mean_e_s_end, "mean_a_s_end": mean_a_s_end,
        "abs_end_s_diff_vs_A": abs(mean_e_s_end - mean_a_s_end),
        "mean_gain_over_nl_hz": float(np.mean(gains)), "gain_per_seed_hz": gains,
        "n_positive_gain_seeds": sum(1 for g in gains if g > 0.0),
        "A_mean_gain_over_nl_hz": float(np.mean(a_gains)), "A_gain_per_seed_hz": a_gains,
        "mean_e_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_e])),
        "mean_a_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_a])),
        "mean_nl_probe_q_ro_diff_hz": float(np.mean([r["probe_777_q_ro_diff_hz"] for r in recs_nl])),
        "per_seed_records_e": recs_e,
        "per_seed_records_a": recs_a,
        "per_seed_records_nl_summary": [
            {k: r[k] for k in ("seed", "s_ampa_end_mean", "mean_e_rate_hz", "probe_777_q_ro_diff_hz", "f_theta_unchanged", "life_nonfinite_ok")}
            for r in recs_nl
        ],
    }
    passed, checks = eg2_model_pass(agg, stable_count)
    agg["eg2_checks"] = checks
    agg["eg2_pass"] = bool(passed)
    return agg


def part_closed_loop(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    doc = json.loads((ROOT / ENG_GATE_EVENTS_JSON_REL).read_text(encoding="utf-8"))
    ho_seeds = list(eng.eng_seeds()["dev_ho"])

    jobs = []
    for m in doc["models"]:
        label = m["label"]
        ck = load_checkpoint_file(m["ckpt_path"], map_location="cpu")
        for s in ho_seeds:
            for kind in ("ENG-SUP", "A", "no_learning"):
                payload = {
                    "kind": kind, "seed": int(s),
                    "cfg_e_dict": m["cfg_e_dict"], "cfg_a_dict": m["cfg_a_dict"],
                    "n_ticks": int(args.n_ticks), "num_threads": 1,
                }
                if kind != "A":
                    payload["rule_sd"] = ck["best_sd"]
                    payload["training_signal"] = ck["training_signal"] if kind == "ENG-SUP" else "plasticity_disabled_life"
                jobs.append({"tag": (label, kind, int(s)), "payload": payload})

    ctx = make_spawn_context()
    with ctx.Pool(max(1, min(int(args.workers), len(jobs)))) as pool:
        tagged = pool.map(eng.long_closed_loop_tagged, jobs, chunksize=1)

    by_key = {(item["tag"][0], item["tag"][1], int(item["tag"][2])): item["rec"] for item in tagged}

    eg2_models = {}
    n_eg2_pass = 0
    for m in doc["models"]:
        label = m["label"]
        agg = aggregate_eg2_for_model(label, ho_seeds, by_key)
        eg2_models[label] = agg
        if agg["eg2_pass"]:
            n_eg2_pass += 1
        print(
            f"[EG2 {label}] pass={agg['eg2_pass']} stable={agg['n_stable_seeds']}/4 corr={agg['s_bins_corr_with_A_mean']:.3f} "
            f"|s_end E-A|={agg['abs_end_s_diff_vs_A']:.3f} (E {agg['mean_e_s_end']:.3f}, A {agg['mean_a_s_end']:.3f}) "
            f"gain E={agg['mean_gain_over_nl_hz']:+.2f}Hz vs A={agg['A_mean_gain_over_nl_hz']:+.2f}Hz (pos seeds {agg['n_positive_gain_seeds']}/4) "
            f"failed={[k for k, v in agg['eg2_checks'].items() if not v]}",
            flush=True,
        )

    n_models = len(doc["models"])
    eg2_group_pass = bool(n_eg2_pass / float(n_models) >= SUP_PASS_FRACTION_NEEDED - 1e-12)
    eligible = [lab for lab in eg2_models if eg2_models[lab]["eg2_pass"]]
    # Selected ENG-SUP for downstream reference: among EG-2 passing models prefer highest s_bins corr then lowest EG-1 val loss
    eg1_val = {m["label"]: m["training_summary"]["best_val_loss"] for m in doc["models"]}
    pool_labels = eligible if eligible else list(eg2_models.keys())
    selected = min(pool_labels, key=lambda lab: (-eg2_models[lab]["s_bins_corr_with_A_mean"], eg1_val[lab]))

    out_doc = {
        "record_type": "engineering_validation_EG2_closed_loop",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(),
        "source_eg1_json": ENG_GATE_EVENTS_JSON_REL,
        "source_eg1_labels": [m["label"] for m in doc["models"]],
        "n_ticks": int(args.n_ticks), "sim_ms_per_life": float(args.n_ticks),
        "ho_seeds": ho_seeds, "eg2_thresholds": EG2_THRESHOLDS,
        "eg2_models": eg2_models, "eg2_n_models_pass": n_eg2_pass,
        "eg2_pass_fraction_needed": SUP_PASS_FRACTION_NEEDED, "EG2_group_pass": eg2_group_pass,
        "selected_eg2_label": selected,
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(out_doc) is None
    eng.log_eng_iteration({
        "kind": "EG2_long_closed_loop_eval", "n_ticks": int(args.n_ticks),
        "eg2_n_models_pass": n_eg2_pass, "EG2_group_pass": eg2_group_pass, "selected_eg2_label": selected,
        "per_model_summary": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_seed_records_e", "per_seed_records_a")} for k, v in eg2_models.items()},
    })
    (ROOT / ENG_CLOSED_LOOP_JSON_REL).write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    eng.assert_scientific_budgets_untouched()
    print(f"[EG2] group pass={eg2_group_pass} ({n_eg2_pass}/{n_models}); wrote {ENG_CLOSED_LOOP_JSON_REL}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n-ticks", type=int, default=20000)
    args = ap.parse_args()
    part_closed_loop(args)


if __name__ == "__main__":
    main()
