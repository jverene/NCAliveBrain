from __future__ import annotations

from ncalive_brain.microcircuit.ladder_run import LIFE_DEFAULTS as LIFE_DEFAULTS_TEST

import re
from pathlib import Path

from ncalive_brain.microcircuit.config import STRICT_E_GROUPS
from ncalive_brain.microcircuit.diagnostic_budget import diff_flat, full_flat_paths
from ncalive_brain.microcircuit.ladder import LOW_CONV_LABEL
from ncalive_brain.microcircuit.ladder_run import make_ladder_engine
from ncalive_brain.microcircuit.ladder_spec import (
    E_DIET_EXTRA_FIXED,
    FIXED_META_LADDER,
    L0_GRID,
    MECH_LR_GRID,
    REPA_DISTILL_DEFAULTS,
    RUNGS,
    TGT_HIGH_HZ_BY_RUNG,
    build_selected_configs,
    ladder_spec_sha256,
)
from ncalive_brain.microcircuit.ladder_summary import (
    compute_bottleneck_class,
    compute_first_point_of_failure,
    render_ladder_markdown,
)
from ncalive_brain.microcircuit.provenance import FORBIDDEN_PHRASES, claim_scope_label

ROOT = Path(__file__).resolve().parent.parent


def test_spec_hash_locked_in_preregistration_and_meta_diet_consistent():
    sha = ladder_spec_sha256()
    txt = (ROOT / "docs/LADDER_PREREGISTRATION.md").read_text(encoding="utf-8")
    m = re.search(r"<!-- LADDER_SPEC_SHA256: ([0-9a-f]{64}) -->", txt)
    assert m is not None and m.group(1) == sha

    assert set(L0_GRID) == set(RUNGS) and set(MECH_LR_GRID) == set(RUNGS)
    assert FIXED_META_LADDER["K_latent"] == E_DIET_EXTRA_FIXED["K_latent"] == 8
    assert FIXED_META_LADDER["edge_hidden"] == E_DIET_EXTRA_FIXED["edge_hidden"] == 32
    assert FIXED_META_LADDER["edge_layers"] == E_DIET_EXTRA_FIXED["edge_layers"] == 2
    assert FIXED_META_LADDER["learn_log_tau"] is True and E_DIET_EXTRA_FIXED["learn_log_tau"] is True
    assert REPA_DISTILL_DEFAULTS["n_distill_updates"] == FIXED_META_LADDER["n_meta_updates"] == 120
    assert REPA_DISTILL_DEFAULTS["lr"] == FIXED_META_LADDER["lr"]

    for r in RUNGS:
        assert len(L0_GRID[r]) >= 1 and len(MECH_LR_GRID[r]) >= 2
        for bundle in L0_GRID[r]:
            for mlr in (MECH_LR_GRID[r][0],):
                a0, e0, meta0 = build_selected_configs(r, bundle, mlr, 0)
                a41, e41, _ = build_selected_configs(r, bundle, mlr, 41)
                assert diff_flat(full_flat_paths(meta0, e0), full_flat_paths(meta0, e41)) == {}
                assert list(e0["input_diet"]["allowed_groups"]) == list(STRICT_E_GROUPS)
                assert e0["input_diet"]["mode"] == "E-strict"
                assert e0["channels"]["mech_edge_traces"] is False
                assert e0["plasticity"]["learn_ds_gain"] == 0.05 and e0["plasticity"]["learn_lat_gain"] == 0.2
                assert e0["mechanisms"] == {k: False for k in e0["mechanisms"]}
                eng = make_ladder_engine(e0, r, B=1)
                assert eng.task.reversible is False
                assert eng.task.ro_end_ticks <= eng.task.out_start_ticks
                period_ms = float(e0["task"]["period_ms"])
                bptt_ms = float(meta0["K_trials_in_win"]) * period_ms
                assert period_ms + float(bundle["task_params"]["ro_end_ms"]) < bptt_ms
                if r in ("P2", "P3"):
                    assert bundle["task_params"]["fixed_c_plus"] is None
                else:
                    assert bundle["task_params"]["fixed_c_plus"] == 0
                if r == "P2":
                    assert float(bundle["task_params"]["u_tonic_amp"]) >= 0.15
            if r == "P3":
                b0 = L0_GRID[r][0]
                cue_end_ms = float(b0["task_base"]["sensory_delay_ms"]) + float(b0["task_base"]["cue_duration_ms"])
                assert float(b0["task_params"]["ro_start_ms"]) >= cue_end_ms


def _fake_arm_summary(arm: str, mech_origin: str, conv: int, n: int, supported: bool, above: bool = False):
    low = LOW_CONV_LABEL if (conv / max(1, n) < 0.5) else None
    return {
        "arm": arm, "mechanism_origin": mech_origin, "n_seeds": n, "n_seeds_converged": conv,
        "bptt_horizon_ms": 320.0, "low_convergence_label": low,
        "above_chance_vs_no_learning_preregistered": above,
        "emergent_reward_gated_credit_assignment_supported": supported,
        "per_life_arm_probes": {
            m: {
                "q_ro_diff_777_hz": {"mean": 1.0, "std": 0.5}, "probe_mean_e_rate_hz": {"mean": 12.0},
                "s_ampa_end_mean": {"mean": 1.1},
                "target_cue_ds_ampa": {"mean": 0.1}, "other_cue_ds_ampa": {"mean": -0.05},
                "uncorr_ds_ampa_signed_mean": {"mean": -0.01}, "uncorr_ds_ampa_abs_mean": {"mean": 0.02},
                "target_minus_other_cue_ds": {"mean": 0.15}, "abs_target_minus_abs_uncorr_ds": {"mean": 0.08},
            }
            for m in ("contingent", "no_learning", "shuffled_M_env", "zero_modulator")
        },
        "paired_vs_no_learning": {
            tag: {"contingent": {"diff_summary": {"mean": 1.0}, "permutation_p_one_sided": 0.2}} for tag in ("777", "ind")
        },
        "contingent_contrasts": {
            "777": {
                "contingent_minus_shuffled_M_env": {"diff_summary": {"mean": 0.5}, "permutation_p_one_sided": 0.3},
                "contingent_minus_zero_modulator": {"diff_summary": {"mean": 0.5}, "permutation_p_one_sided": 0.3},
            }
        },
    }


def test_bottleneck_tree_and_first_failure_logic():
    es_pos = _fake_arm_summary("E-strict", "meta_learned_functional_objective", 6, 8, True, True)
    es_neg = _fake_arm_summary("E-strict", "meta_learned_functional_objective", 0, 8, False, False)

    assert compute_bottleneck_class(False, None, None) == "plant_or_A_ladder_gate_failure_uninterpretable_for_E"
    assert compute_bottleneck_class(True, es_pos, None) == "E_positive_functional_local_learning_demonstrated_on_rung"
    assert compute_bottleneck_class(True, es_neg, None) == "E_not_yet_measured_or_REP_A_pending"

    rep_ok = {"rep_a_closed_loop_functional_learning_supported": True, "rep_a_offline_closed_loop_fit_good": True, "final_10ep_mean_loss_sa_nmse_across_seeds": 0.01}
    assert compute_bottleneck_class(True, es_neg, rep_ok) == "meta_optimization_or_objective_or_horizon_bottleneck_REP_A_represents_closed_loop_learning"
    rep_fit_only = {"rep_a_closed_loop_functional_learning_supported": False, "rep_a_offline_closed_loop_fit_good": True, "final_10ep_mean_loss_sa_nmse_across_seeds": 0.1}
    assert compute_bottleneck_class(True, es_neg, rep_fit_only) == "REP_A_tracks_A_weights_but_life_functional_gate_failed_check_readout_and_partial_gain"
    rep_shift = {"rep_a_closed_loop_functional_learning_supported": False, "rep_a_offline_closed_loop_fit_good": False, "final_10ep_mean_loss_sa_nmse_across_seeds": 0.20}
    assert compute_bottleneck_class(True, es_neg, rep_shift).startswith("closed_loop_rollout_distribution_shift")
    rep_poor = dict(rep_shift, final_10ep_mean_loss_sa_nmse_across_seeds=0.8)
    assert compute_bottleneck_class(True, es_neg, rep_poor).startswith("representability_not_demonstrated")

    # First-failure contiguous logic
    assert compute_first_point_of_failure({})["first_failure_found"] is False
    r1 = {"P0": {"status": "completed", "ladder_pass": True, "e_strict": es_pos, "bottleneck_class": "E_positive"}}
    assert compute_first_point_of_failure(r1)["first_failure_found"] is False
    r2 = dict(r1, P1={"status": "completed", "ladder_pass": True, "e_strict": es_neg, "bottleneck_class": "X"})
    fp2 = compute_first_point_of_failure(r2)
    assert fp2["first_failure_found"] and fp2["rung"] == "P1" and fp2["kind"] == "E_strict_functional_existence_failure"
    rg = {"P0": {"status": "skipped_ladder_gate_failure", "ladder_pass": False, "bottleneck_class": "plant_or_A_ladder_gate_failure_uninterpretable_for_E"}, "P1": {"status": "completed", "ladder_pass": True, "e_strict": es_neg}}
    assert compute_first_point_of_failure(rg)["rung"] == "P0"
    r_noncontig = {"P1": {"status": "completed", "ladder_pass": True, "e_strict": es_neg}}
    assert compute_first_point_of_failure(r_noncontig)["first_failure_found"] is False
    r_all = {r: {"status": "completed", "ladder_pass": True, "e_strict": es_pos, "bottleneck_class": "E_positive"} for r in RUNGS}
    assert compute_first_point_of_failure(r_all)["all_four_rungs_E_positive"] is True


def test_render_ladder_markdown_tables_and_labels_clean():
    cs = claim_scope_label("unmatched_prediction", "algorithmic_level_only")
    es_neg = _fake_arm_summary("E-strict", "meta_learned_functional_objective", 0, 8, False)
    a_sum = _fake_arm_summary("A", "mechanistic_teacher", 6, 8, True, True)
    rep_sum = dict(
        _fake_arm_summary("REP-A", "distilled_from_teacher", 1, 6, False),
        val_s_ampa_nrmse_mean=0.7, val_s_ampa_corr_mean=0.2, delta_s_sign_agreement_mean=0.5,
        rep_a_offline_closed_loop_fit_good=False,
        repa_paired_vs_nl_777={"diff_summary": {"mean": 0.1}, "permutation_p_one_sided": 0.5},
        a_paired_vs_nl_777_same_seeds={"diff_summary": {"mean": 4.0}, "permutation_p_one_sided": 0.02},
        e_paired_vs_nl_777_same_seeds={"diff_summary": {"mean": 0.1}, "permutation_p_one_sided": 0.5},
    )
    l0 = {"mean_target_acc_ro_bins_all": 0.9, "min_ci95_low_ro_bins_all": 0.8, "mean_target_acc_ro_bins_q": 0.7, "l0_pass": True,
          "feedforward_cut_context": {"mean_target_acc_ro_bins_all_ff": 0.6}}
    l1s = _fake_arm_summary("A", "mechanistic_teacher", 6, 6, True, True)
    doc = {
        "budget_accounting": {"ladder_preregistered_primary": 8, "ladder_representability": 6, "ladder_diagnostic_search": 0, "caps": {"ladder_preregistered_primary": 32, "ladder_representability": 24, "ladder_diagnostic_search": 20}},
        "official_gates": {
            "P0": {"N": 2, "E_synapses": 1, "l0": l0, "l1_summary": l1s, "l1_pass": True, "ladder_pass": True},
            "P2": {"N": 5, "E_synapses": 4, "l0": dict(l0, feedforward_cut_context=None), "l1_summary": l1s, "l1_pass": True, "ladder_pass": True},
        },
        "rungs": {
            "P0": {"status": "completed", "ladder_pass": True, "a_ref": a_sum, "e_strict": es_neg, "rep_a": rep_sum, "bottleneck_class": "test_bottleneck"},
            "P2": {"status": "completed", "ladder_pass": True, "a_ref": a_sum, "e_strict": es_neg, "bottleneck_class": "test_p2"},
            "P3": {"status": "skipped_ladder_gate_failure", "ladder_pass": False},
        },
        "first_point_of_failure": compute_first_point_of_failure({
            "P0": {"status": "completed", "ladder_pass": True, "e_strict": es_neg, "bottleneck_class": "test_bottleneck"},
            "P2": {"status": "completed", "ladder_pass": True, "e_strict": es_neg},
            "P3": {"status": "skipped_ladder_gate_failure", "ladder_pass": False},
        }),
    }
    doc["update_timing_diagnostic"] = {
        "per_rung_summary": {
            "P0": {
                "A": {"mechanism_origin": "mechanistic_teacher", "m_env_active_tick_fraction_mean": 0.17, "total_signed_ds_per_edge_mean": 0.2, "signed_ds_per_edge_on_menv_nonzero_ticks": 0.2, "signed_ds_per_edge_on_menv_zero_ticks": 0.0, "gross_abs_ds_fraction_on_menv_zero_ticks_mean": 0.0, "rows_touched_fraction_on_menv_zero_ticks_mean": 0.9, "s_end_mean": 1.2},
                "REP-A": {"mechanism_origin": "distilled_from_teacher", "m_env_active_tick_fraction_mean": 0.17, "total_signed_ds_per_edge_mean": 0.2, "signed_ds_per_edge_on_menv_nonzero_ticks": 0.02, "signed_ds_per_edge_on_menv_zero_ticks": 0.18, "gross_abs_ds_fraction_on_menv_zero_ticks_mean": 0.8, "rows_touched_fraction_on_menv_zero_ticks_mean": 0.9, "s_end_mean": 1.2},
            }
        }
    }
    md = render_ladder_markdown(doc)
    assert LOW_CONV_LABEL in md and "distilled_from_teacher" in md and "test_bottleneck" in md
    low = md.lower()
    for ph in FORBIDDEN_PHRASES:
        assert ph not in low
    lines = md.splitlines()
    i = 0
    n_tables = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            i += 1
            continue
        tbl = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            tbl.append(lines[i].strip())
            i += 1
        n_tables += 1
        assert len(tbl) >= 2
        assert len({t.count("|") for t in tbl}) == 1
        assert "Claim scope" in tbl[0]
    assert n_tables >= 4


def test_driver_script_has_no_undefined_global_refs_and_helper_functions_exist():
    import importlib.util
    import symtable

    script_path = ROOT / "scripts/run_mc_ladder.py"
    spec = importlib.util.spec_from_file_location("run_mc_ladder_for_symcheck", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    st = symtable.symtable(script_path.read_text(encoding="utf-8"), str(script_path), "exec")
    import builtins
    builtin_names = set(dir(builtins))
    module_globals = set(vars(mod).keys())

    def walk(tbl, fpath):
        for child in tbl.get_children():
            walk(child, fpath + "." + child.get_name())
        for sym in tbl.get_symbols():
            if sym.is_referenced() and sym.is_global():
                name = sym.get_name()
                assert name in module_globals or name in builtin_names, f"undefined global name {name!r} in {fpath}"

    walk(st, "run_mc_ladder")


def test_amendment_A1_helper_locks_p0_p1_p2_and_enforces_mechanical_p3_mlr():
    import importlib.util
    import copy as _copy
    script_path = ROOT / "scripts/run_mc_ladder.py"
    spec = importlib.util.spec_from_file_location("rl_am_test", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def fake_l1(g777, gind, er, mlr, gi):
        return {
            "grid_index": gi, "mech_lr": mlr,
            "summary": {
                "paired_vs_no_learning": {
                    "777": {"contingent": {"diff_summary": {"mean": g777}}},
                    "ind": {"contingent": {"diff_summary": {"mean": gind}}},
                },
                "per_life_arm_probes": {"contingent": {"probe_mean_e_rate_hz": {"mean": er}}},
            },
        }

    base = {
        "per_rung": {
            "P0": {"selected": {"mech_lr": 0.004, "tag": "p0"}},
            "P1": {"selected": {"mech_lr": 0.007, "tag": "p1"}},
            "P2": {"selected": {"mech_lr": 0.001, "tag": "p2"}},
            "P3": {
                "l0_selected_index": 0, "selected": None,
                "l1_candidates": [
                    fake_l1(27.04, 22.73, 34.48, 0.0005, 0),
                    fake_l1(72.38, 71.38, 27.66, 0.001, 1),
                    fake_l1(68.03, 65.15, 88.32, 0.002, 2),
                ],
            },
        }
    }
    assert mod._expected_p3_amended_mech_lr(base) == 0.0005
    p3_sel = {"mech_lr": 0.0005, "l0_grid_index": 0, "tag": "p3_amended"}
    amend = {
        "amendment_id": "A1_P3_calib_to_gate_advancement",
        "locked_base_selections": {r: base["per_rung"][r]["selected"] for r in ("P0", "P1", "P2")},
        "selected_overrides": {"P3": p3_sel},
    }
    out = mod._selected_configs_from_calib_and_amend(base, amend)
    assert out["P0"]["mech_lr"] == 0.004 and out["P1"]["mech_lr"] == 0.007 and out["P2"]["mech_lr"] == 0.001
    assert out["P3"]["mech_lr"] == 0.0005

    bad_amend = _copy.deepcopy(amend)
    bad_amend["selected_overrides"]["P3"]["mech_lr"] = 0.001
    import pytest
    with pytest.raises(RuntimeError, match="mechanical expected"):
        mod._selected_configs_from_calib_and_amend(base, bad_amend)
    bad_amend2 = _copy.deepcopy(amend)
    bad_amend2["locked_base_selections"]["P0"] = {"mech_lr": 0.007}
    with pytest.raises(RuntimeError, match="locked P0/P1/P2"):
        mod._selected_configs_from_calib_and_amend(base, bad_amend2)


def test_rung_e_builds_life_jobs_only_after_training_pool_call():
    import importlib.util, inspect
    script_path = ROOT / "scripts/run_mc_ladder.py"
    spec = importlib.util.spec_from_file_location("rl_order_test", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = inspect.getsource(mod.part_rung_e)
    train_pos = src.index("pool.imap_unordered(meta_train_ladder_worker")
    life_jobs_pos = src.index("life_jobs = [")
    eval_pos = src.index("pool.imap_unordered(eval_ladder_any_life_job, life_jobs")
    assert train_pos < life_jobs_pos < eval_pos


def test_every_worker_required_job_key_is_present_in_shared_job_builders():
    import ast, inspect
    from ncalive_brain.microcircuit import ladder_run as lr
    from ncalive_brain.microcircuit.ladder_run import build_a_life_job, build_e_life_job_for_ckpt, build_e_train_jobs, build_repa_train_jobs

    def required_job_keys(fn):
        tree = ast.parse(inspect.getsource(fn))
        req = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "job":
                sl = node.slice
                if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                    req.add(sl.value)
        return req

    a_cd, e_cd, meta = build_selected_configs("P0", L0_GRID["P0"][0], 0.004, 41)
    e_train = build_e_train_jobs("P0", [41], meta, e_cd, "/tmp/x")[0]
    repa_train = build_repa_train_jobs("P0", [41], meta, e_cd, REPA_DISTILL_DEFAULTS, {41: a_cd}, "/tmp/x")[0]
    e_life_outer = build_e_life_job_for_ckpt("/tmp/x.pt", "E-strict", LIFE_DEFAULTS_TEST)
    a_life_outer = build_a_life_job("P0", a_cd, 41, LIFE_DEFAULTS_TEST)

    # meta_train_ladder_worker and distill_rep_a_worker take flat job dicts
    assert required_job_keys(lr.meta_train_ladder_worker) <= set(e_train.keys()), required_job_keys(lr.meta_train_ladder_worker) - set(e_train.keys())
    assert required_job_keys(lr.distill_rep_a_worker) <= set(repa_train.keys()), required_job_keys(lr.distill_rep_a_worker) - set(repa_train.keys())

    # life jobs go through eval_ladder_any_life_job -> payload passed to inner workers
    assert required_job_keys(lr.eval_ladder_A_worker) <= set(a_life_outer["payload"].keys()), required_job_keys(lr.eval_ladder_A_worker) - set(a_life_outer["payload"].keys())
    assert required_job_keys(lr.eval_ladder_trained_seed_worker) <= set(e_life_outer["payload"].keys()), required_job_keys(lr.eval_ladder_trained_seed_worker) - set(e_life_outer["payload"].keys())

    # level0 worker required keys checked against level0 job dict shape used in calib/gate
    l0_job = {"rung": "P0", "topo_kind": "P0", "cfg_dict": e_cd, "seed": 41, "num_threads": 1}
    assert required_job_keys(lr.level0_ladder_worker) <= set(l0_job.keys()), required_job_keys(lr.level0_ladder_worker) - set(l0_job.keys())
