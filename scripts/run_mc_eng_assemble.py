#!/usr/bin/env python3
"""Assemble mechanical engineering acceptance summary and learned-checkpoint archive JSONs.

Reads committed gate JSONs (EG-1/EG-2 supervised, EG-3/EG-4 official functional dev, EG-5 official, final
causal audit) and computes engineering_dod_all_pass mechanically via compute_mechanical_dod (never set by
hand). Archives ENG-FUNC and ENG-SUP model weights as float32 lists + SHA-256 hashes in
docs/data/mc_eng_learned_checkpoints.json (refuses to overwrite existing outputs). Zero budget consumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.checkpoint import code_version, load_checkpoint_file
from ncalive_brain.microcircuit import eng, eng_archive
from ncalive_brain.microcircuit.provenance import _contains_forbidden, claim_scope_label


def _load_rel(rel: str) -> dict[str, Any]:
    p = Path(rel)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eg1-sup", type=str, default="docs/data/mc_eng_sup_v7_eval.json")
    ap.add_argument("--eg2-cl", type=str, default="docs/data/mc_eng_closed_loop_v7_eval.json")
    ap.add_argument("--eg34-func", type=str, default="docs/data/mc_eng_func_eval.json")
    ap.add_argument("--eg5", type=str, default="docs/data/mc_eng_eg5_official.json")
    ap.add_argument("--audit", type=str, default="docs/data/mc_eng_final_audit.json")
    ap.add_argument("--out-summary", type=str, default="docs/data/mc_eng_validation_summary.json")
    ap.add_argument("--out-ckpts", type=str, default="docs/data/mc_eng_learned_checkpoints.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    eng.assert_scientific_budgets_untouched()
    out_sum = Path(args.out_summary)
    out_ck = Path(args.out_ckpts)
    if not out_sum.is_absolute():
        out_sum = ROOT / out_sum
    if not out_ck.is_absolute():
        out_ck = ROOT / out_ck
    for p in (out_sum, out_ck):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite existing output: {p}")

    eg1 = _load_rel(args.eg1_sup)
    eg2 = _load_rel(args.eg2_cl)
    eg34 = _load_rel(args.eg34_func)
    eg5 = _load_rel(args.eg5)
    aud = _load_rel(args.audit)
    for d in (eg1, eg2, eg34, eg5, aud):
        assert d.get("is_scientific_result") is False

    audit_flag = bool(aud.get("audit_end_to_end_causal_path_pass")) and bool(aud.get("engineering_audit_pass"))
    raw_gates = {
        "EG1": bool(eg1["EG1_group_pass"]),
        "EG2": bool(eg2["EG2_group_pass"]),
        "EG3": bool(eg34["EG3_pass"]),
        "EG4": bool(eg34["EG4_pass"]),
        "EG5": bool(eg5["EG5_pass"]),
        "audit": audit_flag,
    }
    dod_all, conclusion, gates = eng_archive.compute_mechanical_dod(raw_gates)

    ckpt_entries: list[dict[str, Any]] = []

    # ENG-FUNC entries (all official functional checkpoints)
    for ts in eg34["train_summaries"]:
        p = Path(ts["ckpt_path"])
        ck = load_checkpoint_file(p, map_location="cpu")
        arch = eng_archive.build_model_archive(ck["f_theta_sd_for_life"])
        ckpt_entries.append({
            "role": "ENG-FUNC", "dev_seed": int(ts["seed"]), "label": ts["label"],
            "is_scientific_result": False, "mechanism_origin": "meta_learned_functional_objective",
            "training_signal": str(ck["training_signal"]), "bptt_horizon_ms": float(ck["bptt_horizon_ms"]),
            "episode_ms": float(ck.get("episode_ms", 0.0)),
            "config_dict": ck["cfg_dict"], "meta_params": ck["meta_params"],
            "converged_stop": bool(ck["converged_stop"]), "n_updates_executed": int(ck["n_updates_executed"]),
            "ckpt_path": str(p), "ckpt_file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "source_kind": "final_sd_weights_at_stop_used_in_life",
            **arch,
        })

    # ENG-SUP entries from accepted supervised v7 models
    for m in eg1["models"]:
        p = Path(m["ckpt_path"])
        ck = load_checkpoint_file(p, map_location="cpu")
        arch = eng_archive.build_model_archive(ck["best_sd"])
        eg2_m = eg2.get("eg2_models", {}).get(m["label"], {})
        ckpt_entries.append({
            "role": "ENG-SUP", "dev_seed": int(m["train_run_seed"]), "label": m["label"],
            "is_scientific_result": False, "mechanism_origin": "distilled_from_teacher",
            "training_signal": str(ck["training_signal"]), "bptt_horizon_ms": 0.0,
            "config_dict": ck["cfg_e_dict"], "meta_params": {"hp": ck.get("hp", m.get("training_summary", {}).get("hp", {}))},
            "converged_stop": bool(m["training_summary"].get("converged_stop", False)),
            "n_updates_executed": int(m["training_summary"]["n_updates_executed"]),
            "ckpt_path": str(p), "ckpt_file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "eg1_pass_individual": bool(m["eg1_pass"]), "eg2_pass_individual": bool(eg2_m.get("eg2_pass", False)),
            "source_kind": "supervised_best_val_sd",
            **arch,
        })

    ckpt_doc = {
        "record_type": "engineering_learned_checkpoints_float32_archive",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(),
        "n_checkpoints": len(ckpt_entries),
        "checkpoint_entries": ckpt_entries,
        "reconstruction_rule": "torch.tensor(values, dtype=torch.float32).reshape(shape) after verifying sha256_bytes of C-order float32 bytes and whole_model_sha256",
    }
    assert _contains_forbidden(ckpt_doc) is None

    summary_doc = {
        "record_type": "engineering_validation_acceptance_summary",
        "is_scientific_result": False, "engineering_mode": True, "consumes_experimental_search_budget": False,
        "code_version": code_version(),
        "engineering_dod_all_pass": bool(dod_all),
        "engineering_gates": gates,
        "audit_end_to_end_causal_path_pass": bool(audit_flag),
        "scientific_conclusion": conclusion,
        "prior_ladder_negatives_interpretation": (
            "engineering_not_validated_until_dod_passes_and_fresh_scientific_eval_completed; prior 120-update numbers preserved verbatim and are not non-emergence claims"
        ),
        "fresh_reserved_seeds_untouched_and_used": {
            "seeds": [7000, 7001, 7002, 7003, 7004, 7005, 7006, 7007],
            "used_in_this_summary": False,
            "rule": "Run fresh preregistered immediate-reward scientific evaluation on 7000-7007 ONLY if engineering_dod_all_pass is True",
        },
        "inputs": {
            "eg1_sup_json": str(args.eg1_sup), "eg2_cl_json": str(args.eg2_cl),
            "eg34_func_json": str(args.eg34_func), "eg5_json": str(args.eg5), "final_audit_json": str(args.audit),
        },
        "sub_gate_details": {
            "EG1": {"EG1_group_pass": bool(eg1["EG1_group_pass"]), "n_models_pass": int(eg1.get("sup_n_models_eg1_pass", 0))},
            "EG2": {
                "EG2_group_pass": bool(eg2["EG2_group_pass"]), "n_models_pass": int(eg2.get("eg2_n_models_pass", 0)),
                "n_models_passing_both_eg1_and_eg2": int(eg2.get("n_models_passing_both_eg1_and_eg2", 0)),
                "both_groups_pass": bool(eg2.get("both_groups_pass", False)),
                "selected_eng_sup_label": eg2.get("selected_eng_sup_label"),
            },
            "EG3": {"EG3_pass": bool(eg34["EG3_pass"]), "eg3_checks": eg34["eg3_checks"], "n_meta_converged_stop": int(eg34["n_meta_converged_stop"])},
            "EG4": {"EG4_pass": bool(eg34["EG4_pass"]), "eg4_checks": eg34["eg4_checks"], "eg4_metrics": eg34["eg4_metrics"]},
            "EG5": {"EG5_pass": bool(eg5["EG5_pass"]), "eg5_checks": eg5["eg5_checks"], "eg5_metrics": eg5["eg5_metrics"]},
            "audit": {"audit_pass": audit_flag, "sub_pass": {k: bool(v["pass"]) for k, v in aud["sub_gates"].items()}},
        },
        "learned_checkpoints_archive_json": str(args.out_ckpts),
        "n_archived_checkpoints": len(ckpt_entries),
        "comparison_type": "unmatched_prediction", "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "wall_sec": time.perf_counter() - t0,
    }
    assert _contains_forbidden(summary_doc) is None

    out_ck.write_text(json.dumps(ckpt_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    out_sum.write_text(json.dumps(summary_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    eng.log_eng_iteration({
        "kind": "engineering_validation_summary_assembled",
        "engineering_dod_all_pass": bool(dod_all), "gates": gates,
        "scientific_conclusion": conclusion, "out_summary": str(out_sum.relative_to(ROOT)),
    })
    eng.assert_scientific_budgets_untouched()
    print(f"[assemble] engineering_dod_all_pass={dod_all} gates={gates} conclusion={conclusion}; wrote {out_sum} and {out_ck}", flush=True)


if __name__ == "__main__":
    main()
