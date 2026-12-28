"""Pure aggregation, bottleneck attribution, first-failure logic, and markdown for ladder."""

from __future__ import annotations

from typing import Any

import numpy as np

from ncalive_brain.microcircuit.ladder import LOW_CONV_LABEL, CANONICAL_ABC_LABEL, EMERGENCE_CEILING_SENTENCE
from ncalive_brain.microcircuit.provenance import (
    _contains_forbidden,
    claim_scope_label,
    validate_manifest,
)

RUNG_ORDER = ("P0", "P1", "P2", "P3")
RUNG_TRANSITION_DESC = {
    "P0": "immediate reward gating on one synapse beyond global suppression (P0)",
    "P1": "delayed reward temporal credit bridging across the cue-to-outcome delay via local latent state on one synapse (P1)",
    "P2": "synaptic selectivity on cue-relevant pathways while leaving tonically active uncorrelated synapses comparatively unaffected (P2)",
    "P3": "local plasticity supporting pre-outcome temporal readout in a minimal recurrent circuit (P3)",
}


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    assert "Claim scope" in headers, f"table missing Claim scope header: {headers}"
    out = ["| " + " | ".join(str(h).replace("|", "/") for h in headers) + " |"]
    out.append("|" + "|".join("---" for _ in headers) + "|")
    for r in rows:
        assert len(r) == len(headers), f"row length {len(r)} != header length {len(headers)}: {r}"
        cells = [str(c).replace("|", "/") for c in r]
        out.append("| " + " | ".join(cells) + " |")
    counts = {line.count("|") for line in out}
    assert len(counts) == 1, f"pipe count mismatch in generated table: {counts}"
    return out


def strip_manifests(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = []
    mans = []
    for r in records:
        rc = dict(r)
        m = rc.pop("manifest", None)
        if isinstance(m, dict):
            mans.append(validate_manifest(m))
        out.append(rc)
    return out, mans


def attach_records(summary: dict[str, Any], records: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    s = dict(summary)
    stripped, mans = strip_manifests(records)
    s["life_records"] = stripped
    return s, mans


def compute_l0_summary(
    l0_recs: list[dict[str, Any]], ridge_sanity_ok: bool, ff_l0_recs: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    accs = [float(r["primary_target_acc"]) for r in l0_recs]
    ci_lows = [float(r["primary_ci95_low"]) for r in l0_recs]
    q_accs = [float(r["all_views_target_acc"]["ro_bins_q"]) for r in l0_recs]
    pre_all_accs = [float(r["all_views_target_acc"]["preout_bins_all"]) for r in l0_recs]
    mean_acc = float(np.mean(accs)) if accs else 0.0
    l0_pass = bool(ridge_sanity_ok and len(l0_recs) > 0 and mean_acc >= 0.55 and all(c > 0.5 for c in ci_lows))
    out: dict[str, Any] = {
        "l0_pass": l0_pass,
        "n_seeds": len(l0_recs),
        "primary_l0_view": l0_recs[0]["primary_l0_view"] if l0_recs else "ro_bins_all",
        "mean_target_acc_ro_bins_all": mean_acc,
        "min_ci95_low_ro_bins_all": min(ci_lows) if ci_lows else 0.0,
        "mean_ci95_low_ro_bins_all": float(np.mean(ci_lows)) if ci_lows else 0.0,
        "mean_target_acc_ro_bins_q": float(np.mean(q_accs)) if q_accs else 0.0,
        "mean_target_acc_preout_bins_all": float(np.mean(pre_all_accs)) if pre_all_accs else 0.0,
        "untrained_q_ro_diff_hz_mean": float(np.mean([r["q_ro_diff_untrained_hz"] for r in l0_recs])) if l0_recs else 0.0,
        "ridge_sanity_ok": bool(ridge_sanity_ok),
        "criterion": "ridge sanity pass (noiseless_r2>0.99, binary_sanity_acc>=0.95), mean ro_bins_all target acc >= 0.55, and EVERY seed ci95_low > 0.5",
    }
    if ff_l0_recs is not None and len(ff_l0_recs) == len(l0_recs) and len(l0_recs) > 0:
        ff_accs = [float(r["primary_target_acc"]) for r in ff_l0_recs]
        out["feedforward_cut_context"] = {
            "topo_kind": "P3_ff",
            "mean_target_acc_ro_bins_all_ff": float(np.mean(ff_accs)),
            "mean_target_acc_ro_bins_q_ff": float(np.mean([r["all_views_target_acc"]["ro_bins_q"] for r in ff_l0_recs])),
            "full_minus_ff_ro_bins_all_acc": mean_acc - float(np.mean(ff_accs)),
            "note": "P3_ff is a strictly feedforward-cut L0 topology (tonic externally driven G->H inhibition); contextual L0 contrast, does not replace full-P3 L0/L1 gate",
        }
    return out


def compute_l1_official_pass(l1_summary: dict[str, Any], a_recs: list[dict[str, Any]], rung: str) -> tuple[bool, dict[str, bool]]:
    p777 = l1_summary["paired_vs_no_learning"]["777"]["contingent"]
    pind = l1_summary["paired_vs_no_learning"]["ind"]["contingent"]
    er_mean = float(l1_summary["per_life_arm_probes"]["contingent"]["probe_mean_e_rate_hz"]["mean"])
    finite_ok = all(bool(r["life_arms"]["contingent"]["life_nonfinite_ok"]) for r in a_recs)
    checks = {
        "perm_p_777_lt_0p05": bool(p777["permutation_p_one_sided"] < 0.05),
        "mean_gain_777_gt_0": bool(p777["diff_summary"]["mean"] > 0),
        "mean_gain_ind_gt_0": bool(pind["diff_summary"]["mean"] > 0),
        "mean_probe_e_rate_lt_45hz": bool(er_mean < 45.0),
        "all_nonfinite_ok": bool(finite_ok),
    }
    if rung == "P2":
        sc = l1_summary["per_life_arm_probes"]["contingent"]
        checks["A_target_cue_ds_gt_0"] = bool(sc["target_cue_ds_ampa"]["mean"] > 0.0)
        checks["A_target_minus_other_ds_gt_0"] = bool(sc["target_minus_other_cue_ds"]["mean"] > 0.0)
    return all(checks.values()), checks


def compute_bottleneck_class(
    ladder_pass: bool,
    e_strict_summary: dict[str, Any] | None,
    repa_block: dict[str, Any] | None,
) -> str:
    if not ladder_pass:
        return "plant_or_A_ladder_gate_failure_uninterpretable_for_E"
    if e_strict_summary is not None and e_strict_summary.get("emergent_reward_gated_credit_assignment_supported"):
        return "E_positive_functional_local_learning_demonstrated_on_rung"
    if e_strict_summary is None or repa_block is None:
        return "E_not_yet_measured_or_REP_A_pending"
    if repa_block.get("rep_a_closed_loop_functional_learning_supported"):
        return "meta_optimization_or_objective_or_horizon_bottleneck_REP_A_represents_closed_loop_learning"
    if repa_block.get("rep_a_offline_closed_loop_fit_good"):
        return "REP_A_tracks_A_weights_but_life_functional_gate_failed_check_readout_and_partial_gain"
    if float(repa_block.get("final_10ep_mean_loss_sa_nmse_across_seeds", 999.0)) <= 0.25:
        return "closed_loop_rollout_distribution_shift_in_REP_A_rule_class_can_fit_teacher_transitions_but_drifts_in_its_own_rollout"
    return "representability_not_demonstrated_within_preregistered_distillation_budget_or_interface_constraint"


def compute_first_point_of_failure(rungs_block: dict[str, Any]) -> dict[str, Any]:
    n_eval = 0
    for r in RUNG_ORDER:
        rb = rungs_block.get(r)
        if rb is None or rb.get("status") not in ("completed", "skipped_ladder_gate_failure"):
            break
        n_eval += 1
        if not rb.get("ladder_pass", False):
            return {
                "first_failure_found": True,
                "rung": r,
                "kind": "L0_L1_ladder_gate_failure_uninterpretable",
                "bottleneck_class": rb.get("bottleneck_class"),
                "all_four_rungs_E_positive": False,
                "n_contiguous_rungs_evaluated": n_eval,
                "interpretation": f"{r}: L0 or L1 ladder gate failed on official gate seeds; E skipped per rule 8 so E failure is not interpretable here (plant/A interface issue, not rule-level E evidence).",
            }
        es = rb.get("e_strict") or {}
        if not es.get("emergent_reward_gated_credit_assignment_supported"):
            return {
                "first_failure_found": True,
                "rung": r,
                "kind": "E_strict_functional_existence_failure",
                "bottleneck_class": rb.get("bottleneck_class"),
                "all_four_rungs_E_positive": False,
                "n_contiguous_rungs_evaluated": n_eval,
                "interpretation": f"First point where E-strict functional-only existence fails: {RUNG_TRANSITION_DESC[r]}. Group existence flag False; see bottleneck_class and REP-A diagnostic.",
            }
    all4_pos = n_eval == 4
    return {
        "first_failure_found": False,
        "rung": None,
        "kind": None,
        "bottleneck_class": None,
        "all_four_rungs_E_positive": all4_pos,
        "n_contiguous_rungs_evaluated": n_eval,
        "interpretation": (
            f"All {n_eval} contiguous evaluated rungs have ladder_pass=True and E-strict group reward-gated existence supported. Full microcircuit E return is NOT automatic (separate future pre-registration required)."
            if all4_pos
            else f"No E failure in the {n_eval} contiguous evaluated rungs so far; remaining rungs pending."
        ),
    }


def _fmt_c(d: dict[str, Any] | None) -> str:
    if not d:
        return "n/a"
    return f"{d['diff_summary']['mean']:+.3f} (p={d['permutation_p_one_sided']:.4f})"


def render_ladder_markdown(doc: dict[str, Any]) -> str:
    cs_scope = claim_scope_label("unmatched_prediction", "algorithmic_level_only").replace("|", "/")
    budgets = doc.get("budget_accounting", {})
    lines = [
        "## Microcircuit minimal plasticity ladder (P0–P3) and `REP-A` representability diagnostic",
        "",
        "- Scope & freeze: baseline `4bf8575` frozen under tag `baseline/pre-ladder-freeze` (`docs/data/mc_ladder_baseline_freeze.json`). D1–D4 negative results unchanged; microcircuit E-strict budget remains `diagnostic_search=12/20`, frozen primary SHA `235c0104…b65c31`; no biological features added or enabled; plant physics, `MechanisticRule`/`LearnedRule`, lazy decay, touch sets, and `functional_objective_loss` byte-frozen (`tests/test_mc_ladder_freeze.py`). No full-benchmark tuning and **no full-microcircuit E-strict return** in this work.",
        f"- Ladder budget ledger (`docs/data/mc_ladder_budget.json`): `ladder_preregistered_primary` = {budgets.get('ladder_preregistered_primary', 'n/a')}/{budgets.get('caps', {}).get('ladder_preregistered_primary', 32)}; `ladder_representability` (`REP-A`) = {budgets.get('ladder_representability', 'n/a')}/{budgets.get('caps', {}).get('ladder_representability', 24)}; `ladder_diagnostic_search` = {budgets.get('ladder_diagnostic_search', 0)}/{budgets.get('caps', {}).get('ladder_diagnostic_search', 20)} (planned spend 0 unless pre-amended).",
        f"- Canonical A/B/C label: *{CANONICAL_ABC_LABEL}*. Arm labels: `A` = mechanistic teacher (`mechanistic_teacher`); `E-strict` = meta-learned functional objective (`meta_learned_functional_objective`, strict 5 groups only, frozen `f_theta` in life); **`REP-A` = supervised distillation diagnostic from A's `s_*` trajectories (`distilled_from_teacher`, NEVER emergence evidence)**.",
        "- Life protocol (identical for A, E-strict, REP-A): `40` continuous life trials from one bitwise-identical life-start snapshot per seed, `f_theta` bitwise unchanged verified on every life arm; 4 life arms `contingent`, `no_learning` (`plasticity_enabled=False`), `shuffled_M_env` (broken cue–reward contingency, matched `±1` amplitudes/window), `zero_modulator` (`set_modulator_gain(0)` during acquisition). Probes on branch clones with plasticity OFF, `f_theta` frozen, `modulator_gain` reset to `1`, on common `777` and per-organism held-out `ind`; external ridge `alpha=10` fit on stream `778` only.",
        "- Primary functional metric `q_ro_diff_hz`: `Q` mean firing rate (Hz) in pre-outcome readout window `[ro_start, ro_end)` (`ro_end <= out_start`, strictly before `M_env` onset) on `y_target=1` (`cue==c_plus`) minus `y_target=0` trials. Online life acquisition first/last quarter diffs also reported in JSON, never substituted for frozen-clone probes.",
        f"- Claim ceiling everywhere: `comparison_type='unmatched_prediction'`, `biological_claim_ceiling='algorithmic_level_only'` (`controlled_perturbation_matched_count=0`). **Claim scope (all rows):** {cs_scope}. Even a positive `E-strict` rung would license at most: *\"{EMERGENCE_CEILING_SENTENCE}\"* and only *\"the network discovered how to use generic multiscale latent state for credit assignment\"* (multiscale `tau` prior stated), never claims about evolution, molecules, or biological necessity.",
        "",
        "### Official L0 / L1 gates (fresh seeds `61–66`, never used for calibration; rule 8)",
        "",
    ]
    gate_rows = []
    gates = doc.get("official_gates", {})
    rungs_all = doc.get("rungs", {})
    for r in RUNG_ORDER:
        g = gates.get(r)
        rb_info = rungs_all.get(r, {})
        if g is None:
            skipped = rb_info.get("status") == "skipped_ladder_gate_failure"
            gate_rows.append([r, rb_info.get("N", "n/a"), rb_info.get("E_synapses", "n/a"), "not passed (gate skipped)" if skipped else "pending", "n/a", "False" if skipped else "n/a", "n/a", "n/a", "n/a", "False" if skipped else "n/a", "False" if skipped else "pending", "n/a", cs_scope])
            continue
        l0 = g["l0"]
        l1s = g.get("l1_summary") or {}
        p777 = l1s.get("paired_vs_no_learning", {}).get("777", {}).get("contingent")
        pind = l1s.get("paired_vs_no_learning", {}).get("ind", {}).get("contingent")
        er = l1s.get("per_life_arm_probes", {}).get("contingent", {}).get("probe_mean_e_rate_hz", {}).get("mean")
        ff = (l0.get("feedforward_cut_context") or {}).get("mean_target_acc_ro_bins_all_ff")
        ff_txt = f"{ff:.3f}" if ff is not None else "n/a"
        gate_rows.append([
            r, g.get("N", "n/a"), g.get("E_synapses", "n/a"),
            f"{l0['mean_target_acc_ro_bins_all']:.3f} ({l0['min_ci95_low_ro_bins_all']:.3f})",
            f"{l0['mean_target_acc_ro_bins_q']:.3f}", str(l0["l0_pass"]),
            _fmt_c(p777), (f"{pind['diff_summary']['mean']:+.3f}" if pind else "n/a"),
            (f"{er:.2f}" if er is not None else "n/a"), str(g.get("l1_pass")), f"**{g.get('ladder_pass')}**", ff_txt, cs_scope,
        ])
    lines += _table(
        ["Rung", "N cells", "Plastic synaptic edges E", "L0 mean ro_bins_all acc (min CI95 low)", "L0 ro_bins_q mean acc", "L0 pass", "L1 A cont−nl 777 Hz (perm p)", "L1 A ind Hz", "L1 A probe E rate Hz", "L1 pass", "ladder_pass (E trained iff True)", "P3_ff L0 FF acc context", "Claim scope"],
        gate_rows,
    )

    lines += ["", "### Per-rung life summary (`E-strict` primary vs mechanistic `A` reference and `REP-A` diagnostic; frozen-clone probes with plasticity OFF)", ""]
    life_rows = []
    for r in RUNG_ORDER:
        rb = rungs_all.get(r)
        if rb is None:
            continue
        if rb.get("status") == "skipped_ladder_gate_failure":
            life_rows.append([r, "skipped (L0/L1 gate failed)", "n/a", 0, "0/0 (skip)"] + ["n/a"] * 11 + [cs_scope])
            continue
        for key in ("a_ref", "e_strict", "rep_a"):
            blk = rb.get(key)
            if blk is None:
                continue
            arm = blk["arm"]
            pa = blk["per_life_arm_probes"]["contingent"]
            pnl = blk["per_life_arm_probes"]["no_learning"]
            nl7 = blk["paired_vs_no_learning"]["777"]["contingent"]
            nli = blk["paired_vs_no_learning"]["ind"]["contingent"]
            cs = blk["contingent_contrasts"]["777"]["contingent_minus_shuffled_M_env"]
            cz = blk["contingent_contrasts"]["777"]["contingent_minus_zero_modulator"]
            label = blk.get("low_convergence_label") or "—"
            grp_flag = blk.get("emergent_reward_gated_credit_assignment_supported")
            grp_txt = f"{grp_flag} (REP-A life control flag — NOT emergence)" if arm == "REP-A" else f"{grp_flag}"
            life_rows.append([
                r, arm, blk.get("mechanism_origin", ""), blk["n_seeds"], f"{blk['n_seeds_converged']}/{blk['n_seeds']}", label,
                f"{blk['bptt_horizon_ms']:.1f}", f"{pa['q_ro_diff_777_hz']['mean']:.3f} ± {pa['q_ro_diff_777_hz']['std']:.3f}",
                _fmt_c(nl7), f"{nli['diff_summary']['mean']:+.3f}", _fmt_c(cs), _fmt_c(cz),
                str(blk["above_chance_vs_no_learning_preregistered"]), grp_txt,
                f"{pa['s_ampa_end_mean']['mean']:.3f} / {pnl['s_ampa_end_mean']['mean']:.3f}",
                f"{pa['probe_mean_e_rate_hz']['mean']:.2f}", cs_scope,
            ])
    lines += _table(
        ["Rung", "Arm", "mechanism_origin", "n seeds", "k/n converged", "Low-convergence verbatim label", "BPTT horizon ms", "Probe q_ro diff 777 Hz (mean ± sd)", "cont−nl 777 Δ (perm p)", "cont−nl ind Δ", "cont−shuf 777 Δ (p)", "cont−zero_mod 777 Δ (p)", "Above chance vs nl", "Reward-gated group flag supported", "s_ampa end mean (cont / nl)", "Probe mean E rate Hz", "Claim scope"],
        life_rows,
    )

    p2 = rungs_all.get("P2")
    if p2 and p2.get("status") == "completed":
        lines += ["", "### P2 synaptic selectivity (`Δs_ampa` on life acquisition per organism's own `c_plus`; mean across seeds)", ""]
        sel_rows = []
        for key in ("a_ref", "e_strict", "rep_a"):
            blk = p2.get(key)
            if blk is None:
                continue
            for m in ("contingent", "shuffled_M_env", "zero_modulator"):
                pr = blk["per_life_arm_probes"][m]
                sel_rows.append([
                    blk["arm"], m, f"{pr['target_cue_ds_ampa']['mean']:+.4f}", f"{pr['other_cue_ds_ampa']['mean']:+.4f}",
                    f"{pr['uncorr_ds_ampa_signed_mean']['mean']:+.4f}", f"{pr['uncorr_ds_ampa_abs_mean']['mean']:.4f}",
                    f"{pr['target_minus_other_cue_ds']['mean']:+.4f}", f"{pr['abs_target_minus_abs_uncorr_ds']['mean']:+.4f}", cs_scope,
                ])
        lines += _table(
            ["Arm", "Life mode", "target cue Δs_ampa", "other cue Δs_ampa", "uncorrelated signed Δs_ampa", "uncorrelated abs Δs_ampa mean", "target − other cue Δs", "abs target − abs uncorr Δs", "Claim scope"],
            sel_rows,
        )

    repa_any = any(rungs_all.get(r, {}).get("rep_a") is not None for r in RUNG_ORDER)
    if repa_any:
        lines += ["", "### `REP-A` representability & bottleneck attribution (`REP-A` uses strict `E-strict` inputs and identical `f_theta` architecture; trained with supervised A `s_*` trajectory targets — never emergence)", ""]
        rep_rows = []
        for r in RUNG_ORDER:
            rb = rungs_all.get(r)
            if not rb or rb.get("rep_a") is None:
                continue
            rep_blk = rb["rep_a"]
            bc = rb.get("bottleneck_class", "n/a")
            rep_rows.append([
                r, f"{rep_blk.get('val_s_ampa_nrmse_mean', 0.0):.4f}", f"{rep_blk.get('val_s_ampa_corr_mean', 0.0):.4f}",
                f"{rep_blk.get('delta_s_sign_agreement_mean', 0.0):.3f}", str(rep_blk.get("rep_a_offline_closed_loop_fit_good")),
                _fmt_c(rep_blk.get("repa_paired_vs_nl_777")), _fmt_c(rep_blk.get("a_paired_vs_nl_777_same_seeds")),
                _fmt_c(rep_blk.get("e_paired_vs_nl_777_same_seeds")), bc, cs_scope,
            ])
        lines += _table(
            ["Rung", "REP-A val s_ampa nRMSE mean", "val s_ampa corr mean", "Δs sign agreement", "Offline closed-loop fit good", "REP-A cont−nl 777 Hz (p)", "Paired A cont−nl 777 (p)", "Paired E cont−nl 777 (p)", "bottleneck_class", "Claim scope"],
            rep_rows,
        )

    td = doc.get("update_timing_diagnostic")
    if td and td.get("per_rung_summary"):
        lines += ["", "### `M_env`-tick `Δs_ampa` timing attribution on frozen rules (zero training updates, zero budget entries; 40 contingent life trials on seeds `41–46`; plasticity ON, `f_theta` frozen)", ""]
        trows = []
        prs = td["per_rung_summary"]
        for r in ("P0", "P1", "P2"):
            if r not in prs:
                continue
            for kind in ("A", "E-strict", "REP-A"):
                if kind not in prs[r]:
                    continue
                b = prs[r][kind]
                trows.append([
                    r, kind, b.get("mechanism_origin", ""),
                    f"{b['m_env_active_tick_fraction_mean']:.3f}",
                    f"{b['total_signed_ds_per_edge_mean']:+.4f}",
                    f"{b['signed_ds_per_edge_on_menv_nonzero_ticks']:+.4f}",
                    f"{b['signed_ds_per_edge_on_menv_zero_ticks']:+.4f}",
                    f"{b['gross_abs_ds_fraction_on_menv_zero_ticks_mean']:.3f}",
                    f"{b['rows_touched_fraction_on_menv_zero_ticks_mean']:.3f}",
                    f"{b['s_end_mean']:.4f}", cs_scope,
                ])
        lines += _table(
            ["Rung", "Rule", "mechanism_origin", "Fraction of ticks with M_env≠0", "Total mean Δs_ampa per edge", "Signed Δs on M_env≠0 ticks", "Signed Δs on M_env==0 ticks", "Gross abs(Δs) fraction on M_env==0 ticks", "Row touches on M_env==0 fraction", "End s_ampa mean", "Claim scope"],
            trows,
        )
        lines.append("")
        lines.append("- How to read timing table: `s_ampa` has zero decay rate between touches, so `ds = s_after(tick) − s_before(tick)` is the exact impulse committed at that tick. Signed `Δs` on `M_env==0` plus `M_env≠0` equals total `Δs` (conservation check `<1e-3` on every run). Mechanistic `A` has exact `0` `Δs_ampa` on `M_env==0` ticks (verified positive control). `REP-A` here is distilled (`distilled_from_teacher`), never emergent.")

    fp = doc.get("first_point_of_failure") or {}
    lines += [
        "",
        f"- **Current `first_point_of_failure`:** `{fp.get('rung')}` (kind `{fp.get('kind')}`, `first_failure_found={fp.get('first_failure_found')}`): {fp.get('interpretation', 'pending')}",
        f"- Verbatim low-convergence label (applied wherever `k/n < 0.5`): `\"{LOW_CONV_LABEL}\"`.",
        "- `REP-A` labels: `arm='REP-A'`, `mechanism_origin='distilled_from_teacher'`; any inherited summary key named `emergent_reward_gated_credit_assignment_supported` on `REP-A` rows is mechanically the shared group life-control flag and **never** denotes emergent origin on `REP-A`.",
        f"- Canonical A/B/C label: *{CANONICAL_ABC_LABEL}*. Claim ceiling: `{cs_scope}` (`comparison_type='unmatched_prediction'`, `controlled_perturbation_matched_count=0`).",
    ]
    md = "\n".join(lines)
    bad = _contains_forbidden({"md": md})
    assert bad is None, f"forbidden phrase leaked into ladder markdown: {bad}"
    return md
