#!/usr/bin/env python3
"""Aggregate R1 mechanism admission results into committed summary JSON and EXPERIMENTS.md MC_R1 block.

Preserves ledger statuses exactly as computed by pre-registered rule (record_result); adds only
additive metadata (metric validity caveats where measured per-seed structure warrants warning).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.checkpoint import code_version
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.provenance import (
    MechanismAdmissionLedger,
    build_base_manifest,
    claim_scope_label,
    validate_manifest,
)

ORDER = ["adaptation", "stp", "gabab", "neuromod_fields", "extracellular_k", "synaptic_tag", "spine_turnover", "structural_birth"]

BIRTH_CAVEAT = (
    "METRIC VALIDITY WARNING: pre-registered mean criterion passed (mean 0.1000 >= 0.05, kill=False), but "
    "structural_birth=True recovery_fraction was 0.0 on 5/5 seeds (True per-seed [0.0,0,0,0,0]) and False per-seed [-0.5,0.0,0.0,0.0,0.0] "
    "because the fixture lesion caused no consistent acute O-rate deficit (r_pre - r_post_lesion negative on 4/5 seeds -> ratio denominator clamped to 0). "
    "Positive mean difference came solely from False seed 21 = -0.5 noise (0.0 - (-0.5)). This is NOT evidence that birth restores function. "
    "Status and reference_profile remain mechanically faithful to pre-registered rule 11 (admitted -> enabled in reference_profile), but this admission "
    "must never be cited as functional-recovery evidence; use R5 pathway-lesion experiments with verified deficit readouts instead."
)

STP_NOTE = (
    "STP PP50 pair-release probe from rest is deterministic given TM parameters (release sum on fixed 20 synapses at t=0 and t=50), "
    "so per-seed values are identical by construction (std=0.0); seed-independence here reflects deterministic kinetic law, not 5 independent network realizations. "
    "Free-running stability E-rate check IS computed on independent seeded networks per seed."
)


def main() -> None:
    ledger_path = ROOT / "docs" / "data" / "mechanism_admissions.json"
    summary_path = ROOT / "docs" / "data" / "mc_r1_admissions_summary.json"
    ledger = MechanismAdmissionLedger.load(ledger_path)
    existing = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {"mechanisms": {}}
    mech_map = existing.setdefault("mechanisms", {})

    enriched_rows = []
    for name in ORDER:
        e = ledger.entries[name]
        ms = e.get("last_measured_summary") or {}
        vals = [float(v) for v in ms.get("per_seed_metric_values", [])]
        thr = float(e["expected_gain"]["threshold_vs_without"])
        std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        med_v = float(np.median(vals)) if vals else None
        n_ge = sum(1 for v in vals if v >= thr)
        caveat = BIRTH_CAVEAT if name == "structural_birth" else (STP_NOTE if name == "stp" else None)
        if name == "structural_birth":
            e["metric_validity_caveat"] = BIRTH_CAVEAT
        elif name == "stp":
            e["metric_note_deterministic_pair_probe"] = STP_NOTE

        compact = mech_map.get(name, {})
        compact.update(
            {
                "status": e["status"],
                "mechanism_origin": "mechanistic_teacher_reference_optional_mechanism",
                "threshold": thr,
                "metric": e["expected_gain"]["metric"],
                "mean_metric_value": float(ms.get("mean_metric_value", np.mean(vals) if vals else 0.0)),
                "std_metric_value": std_v,
                "median_metric_value": med_v,
                "n_seeds_meeting_or_exceeding_threshold": n_ge,
                "per_seed_metric_values": vals,
                "kill_triggered": bool(e.get("status") == "rejected" and (ms.get("kill_any_seed_triggered", False))) or bool(ms.get("kill_any_seed_triggered", False)),
                "kill_any_seed_triggered": bool(ms.get("kill_any_seed_triggered", False)),
                "per_seed_kill_flags": ms.get("per_seed_kill_flags", []),
                "kill_criterion": e["kill_criterion"],
                "expected_gain": e["expected_gain"],
                "pre_run_amended": bool(e.get("pre_run_amendment")),
                "pre_run_amendment": e.get("pre_run_amendment"),
                "metric_validity_note": caveat,
                "evidence_file": "docs/data/mc_r1_admissions_summary.json",
                "evidence_ref_in_ledger": e.get("evidence"),
                "code_version": code_version(),
            }
        )
        mech_map[name] = compact
        enriched_rows.append((name, e, compact))

    ledger.save(ledger_path)

    cfg_ref = MicrocircuitConfig.reference_profile(seed=42)
    ref_flags = {k: bool(v) for k, v in vars(cfg_ref.mechanisms).items()}
    admitted = [n for n in ORDER if ledger.is_admitted(n)]
    rejected = [n for n in ORDER if not ledger.is_admitted(n)]
    for k, v in ref_flags.items():
        assert bool(v) == bool(ledger.is_admitted(k)), f"reference_profile mismatch on {k}"

    eng_m = MicrocircuitEngine(MicrocircuitConfig.for_arm("A", seed=42), B=1, device="cpu")
    manifest = build_base_manifest(
        eng_m, eng_m.rule, seed=42, code_version=code_version(), comparison_type="unmatched_prediction",
        extra={
            "arm": "R1_mechanism_admission_battery", "mechanism_origin": "mechanistic_teacher",
            "training_signal": "none_mechanistic_kinetic_ablation (plasticity OFF except spine mech_lr=0 with plasticity flag ON)",
            "experiment": "mc_r1_mechanism_admissions", "n_seeds_per_mechanism": 5,
            "admitted_mechanisms": admitted, "rejected_mechanisms": rejected,
        },
    )
    manifest = validate_manifest(manifest)

    out_doc = {
        "record_type": "measured_R1_mechanism_admissions_summary",
        "n_mechanisms_tested": len(ORDER),
        "seeds": [21, 22, 23, 24, 25],
        "admitted_mechanisms": admitted,
        "rejected_mechanisms": rejected,
        "reference_profile_mechanism_flags": ref_flags,
        "base_microcircuit_config_mechanisms_all_false": all(v is False for v in vars(MicrocircuitConfig.for_arm("A").mechanisms).values()),
        "pre_run_amendment_policy": "Fixture/metric definitions amended BEFORE official runs only (never thresholds_vs_without or kill_criterion); all amendments committed in D44 and per-contract pre_run_amendment before ablations ran.",
        "mechanisms": mech_map,
        "manifest": manifest,
        "comparison_type": "unmatched_prediction",
        "biological_claim_ceiling": "algorithmic_level_only",
        "claim_scope": claim_scope_label("unmatched_prediction", "algorithmic_level_only"),
        "code_version": code_version(),
    }
    summary_path.write_text(json.dumps(out_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    cs = out_doc["claim_scope"]
    cs_cell = cs.replace("|", "/")
    lines = [
        "## Microcircuit R1 — Stepwise mechanism expansion under pre-registered admission contracts",
        "",
        f"- Tested `{len(ORDER)}` optional Reference mechanisms on `5` paired seeds `21–25` under contracts in `docs/data/mechanism_admissions.json` (thresholds `expected_gain.threshold_vs_without` and `kill_criterion` unchanged; `6` contracts received pre-run fixture/metric-definition amendments committed and documented in `D44` BEFORE any official ablation ran, with `pre_run_amendment` blocks stored inside each contract).",
        f"- Outcomes: **admitted** `{admitted}`; **rejected** `{rejected}`. Base `MicrocircuitConfig.for_arm` mechanism flags remain **all `False`** (verified `{out_doc['base_microcircuit_config_mechanisms_all_false']}`); `MicrocircuitConfig.reference_profile(...)` enables ONLY ledger-`admitted` flags (verified `{ref_flags}`).",
        f"- **Complexity-budget honesty:** admission is a mechanical contract outcome (`mean paired metric >= threshold` and no seed kill). Passing a mean threshold is not automatically strong mechanistic evidence — see median, seeds exceeding threshold, and explicit metric-validity notes below (`structural_birth` passed the mean rule on a near-degenerate ratio metric and carries a formal warning; `stp` pair-release ratio is deterministic across seeds). Claim scope (`comparison_type='unmatched_prediction'`, `biological_claim_ceiling='algorithmic_level_only'`): {cs}.",
        "",
        "| Mechanism | Status | Mean ± sd | Median | Threshold | Per-seed values (5 seeds) | n seeds ≥ thr | Kill any seed | Pre-run amended | Caveat / validity note | Claim scope |",
        "|---|---|---:|---:|---:|---|---:|---|---|---|---|",
    ]
    for name, e, c in enriched_rows:
        vals_s = ", ".join(f"{v:.4f}" for v in c["per_seed_metric_values"])
        med_s = f"{c['median_metric_value']:.4f}" if c["median_metric_value"] is not None else "n/a"
        note_short = ""
        if name == "structural_birth":
            note_short = "**METRIC VALIDITY WARNING (see below): True recovery frac = 0 on 5/5 seeds; diff driven by False = -0.5 noise**"
        elif name == "stp":
            note_short = "deterministic pair probe from rest -> zero across-seed variance by construction (see note)"
        elif name == "synaptic_tag":
            n_ge = c["n_seeds_meeting_or_exceeding_threshold"]
            note_short = f"only {n_ge}/5 seeds individually exceed {c['threshold']} Hz threshold; median ({c['median_metric_value']:.3f}) below mean ({c['mean_metric_value']:.3f}) -> wide seed variance (original lr=0.03 fixture ran away at 330 Hz, pre-run lowered to lr=0.003 in D44)"
        lines.append(
            f"| {name} | **{c['status']}** | {c['mean_metric_value']:.4f} ± {c['std_metric_value']:.4f} | {med_s} | {c['threshold']:.3f} | [{vals_s}] | {c['n_seeds_meeting_or_exceeding_threshold']}/5 | {c['kill_any_seed_triggered']} | {c['pre_run_amended']} | {note_short or '—'} | {cs_cell} |"
        )

    lines += ["", "### Per-mechanism detail and pre-run amendment summaries", ""]
    for name, e, c in enriched_rows:
        ms = e.get("last_measured_summary") or {}
        lines.append(f"- **`{name}` ({c['status']}):** metric `{c['metric']}`; threshold `{c['threshold']}`; kill `{c['kill_criterion']}`; kill flags per seed `{c['per_seed_kill_flags']}`.")
        t_det = ms.get("per_seed_details", [])
        if t_det:
            rates_t = []
            rates_f = []
            for r in t_det:
                ts, fs = r.get("true_summary", {}), r.get("false_summary", {})
                for k in ("r_late", "r_early", "e_rate_hz", "free_E_rate_hz", "mean_e_rate_hz", "global_e_rate_hz", "post_e_rate_hz", "pl_e_rate_hz"):
                    if isinstance(ts.get(k), (int, float)):
                        rates_t.append(f"{k}={ts[k]:.2f}")
                        break
                for k in ("r_late", "r_early", "e_rate_hz", "free_E_rate_hz", "mean_e_rate_hz", "global_e_rate_hz", "post_e_rate_hz", "pl_e_rate_hz"):
                    if isinstance(fs.get(k), (int, float)):
                        rates_f.append(f"{k}={fs[k]:.2f}")
                        break
            if rates_t:
                lines.append(f"  - Representative measured rates per seed (True): `{rates_t}`; (False): `{rates_f}` (exact fields in `per_seed_details` of JSON).")
        if e.get("pre_run_amendment"):
            pa = e["pre_run_amendment"]
            new_desc = pa.get("new_metric_explicit") or pa.get("new_metric") or pa.get("new_fixture") or "short_term_filtering_deviation_abs_pp_minus_1 (|PP50 - 1| relative to static False PP=1)"
            lines.append(f"  - Pre-run amendment (before official runs, thresholds & kill unchanged): old `{str(pa.get('old_metric') or pa.get('old_fixture'))[:140]}` -> new `{str(new_desc)[:180]}`; rationale: {pa.get('reason', '')}")
        if c.get("metric_validity_note"):
            lines.append(f"  - **Note:** {c['metric_validity_note']}")

    lines += [
        "",
        "### Complexity-budget interpretation and caveats",
        "",
        "- These ablations test engineered biophysical mechanisms under local mechanistic equations (`mechanism_origin='mechanistic_teacher'`); per `AGENTS.md` rule 1, none of them is claimed emergent. Label for A-family mechanisms: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*.",
        "- `structural_birth` formal admission is kept faithful to pre-registered rule 11 (`reference_profile` default-deny rule requires mechanical consistency), but its `metric_validity_caveat` is stored directly in `docs/data/mechanism_admissions.json` and the summary JSON. It explicitly warns that functional recovery was NOT demonstrated by that ablation. Independent R5 laminar `L4E -> L23E` lesion recovery experiments evaluate functional compensation vs exact reformation with separate anatomy and frozen-clone functional readouts and pre-registered paired criteria.",
        "- Reference runtime cost note: enabling admitted mechanisms together (`reference_profile`) adds channels/ODE terms/structural passes on interval ticks; post-R1 runtime throughput is measured separately in `docs/PERFORMANCE.md` (frozen-rule runtime benchmarks).",
    ]
    md = "\n".join(lines)
    exp_path = ROOT / "docs" / "EXPERIMENTS.md"
    txt = exp_path.read_text(encoding="utf-8") if exp_path.exists() else ""
    begin, end = "<!-- MC_R1_BEGIN -->", "<!-- MC_R1_END -->"
    if begin in txt and end in txt:
        new_txt = txt.split(begin)[0] + begin + "\n" + md + "\n" + end + txt.split(end)[1]
    else:
        new_txt = txt.rstrip() + "\n\n" + begin + "\n" + md + "\n" + end + "\n"
    exp_path.write_text(new_txt, encoding="utf-8")
    print(f"[r1 summarize] wrote {summary_path}, updated ledger caveats and EXPERIMENTS.md MC_R1 block; admitted={admitted} rejected={rejected}", flush=True)


if __name__ == "__main__":
    main()
