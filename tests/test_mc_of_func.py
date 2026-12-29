"""Unit tests for OF functional trainer, life runner, stream guards, and pure gates."""

from __future__ import annotations

import builtins
import runpy
import symtable
from pathlib import Path

import pytest
import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit import of_cl, of_func, of_gates, of_life
from ncalive_brain.microcircuit.config import STRICT_E_GROUPS, MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest


def test_symtable_and_config_and_signal_and_hp() -> None:
    script_ns = runpy.run_path("scripts/run_mc_of_functional.py", run_name="_test_of_func_script_sym_")
    st_map: dict[str, dict] = {
        "ncalive_brain/microcircuit/of_life.py": vars(of_life),
        "ncalive_brain/microcircuit/of_func.py": vars(of_func),
        "ncalive_brain/microcircuit/of_gates.py": vars(of_gates),
        "ncalive_brain/microcircuit/of_cl.py": vars(of_cl),
        "scripts/run_mc_of_functional.py": script_ns,
    }
    bg = (
        set(vars(of_life).keys()) | set(vars(of_func).keys()) | set(vars(of_gates).keys())
        | set(vars(of_cl).keys()) | set(script_ns.keys()) | set(vars(builtins))
    )
    for rel, md in st_map.items():
        p = Path(rel)
        st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")

        def walk(tbl):
            for sym in tbl.get_symbols():
                if sym.is_referenced() and sym.is_global():
                    assert sym.get_name() in bg, f"undefined global {sym.get_name()} in {rel}"
            for ch in tbl.get_children():
                walk(ch)

        walk(st)

    ts = of_func.OF_FUNC_TRAIN_SIGNAL.lower()
    assert "teacher" not in ts and "distill" not in ts
    assert _contains_forbidden(of_func.OF_FUNC_TRAIN_SIGNAL) is None

    hp = of_func.official_of_meta_hp()
    assert hp["min_updates"] == 300 and hp["max_updates"] == 2500 and hp["eval_every"] == 25
    assert hp["tgt_high_hz"] == 80.0 and hp["tgt_low_hz"] == 0.0 and hp["val_seed_base"] == 3400
    cfg_d = of_func.build_of_e_cfg_for_meta(3200, hp)
    validate_strict_e_cfg_dict(cfg_d)
    e = of_life.make_of_engine(cfg_d, B=1)
    assert isinstance(e.task, type(of_life.make_of_engine(cfg_d, B=1).task))
    assert "elig" not in e.rule.out_names and "pre_trace" not in e.rule.out_names
    assert set(cfg_d["input_diet"]["allowed_groups"]) == set(STRICT_E_GROUPS)
    assert all(v is False for v in cfg_d["mechanisms"].values())


def test_objective_alignment_precondition_of_measured_pass() -> None:
    p = of_func.objective_alignment_precondition_of()
    assert p["pass"] is True, p
    assert p["ratio_A_over_nl"] < 0.75
    assert p["tgt_high_hz"] > p["untrained_c_plus_ro_hz"]
    assert p["tgt_low_hz"] == p["untrained_c_minus_ro_hz"]


def test_stream_disjointness_detector_and_reserved_seed_guards() -> None:
    seed = 3200
    life_ss = seed * 1009 + 50000
    assert of_life.verify_life_streams_disjoint_from_meta_and_val(seed, life_ss, 8, 100, [12345678]) is True
    # Force collision with an actual meta-training stream -> detector must return False
    meta_stream_0 = seed * 1009 + 0 * 100000 + 0 * 37 + 1000
    assert of_life.verify_life_streams_disjoint_from_meta_and_val(seed, meta_stream_0, 8, 10, []) is False
    assert of_life.verify_life_streams_disjoint_from_meta_and_val(seed, 777, 1, 1, []) is True
    meta_stream_b1 = seed * 1009 + 0 * 100000 + 1 * 37 + 1000
    life_ss_for_ind_collision = meta_stream_b1 - 90001
    assert of_life.verify_life_streams_disjoint_from_meta_and_val(seed, life_ss_for_ind_collision, 8, 10, []) is False

    hp = of_func.official_of_meta_hp(1)
    hp.update({"B": 2, "K_bptt": 1, "n_sub": 1, "val_trials": 2, "val_num_episodes": 1, "min_updates": 1, "max_updates": 1, "eval_every": 1})
    for bad_seed, is_sci, exc in (
        (3600, False, ValueError), (3600, True, (ValueError, RuntimeError)),
        (3700, False, ValueError), (3700, True, RuntimeError),
        (7000, False, ValueError), (7000, True, (ValueError, RuntimeError)),
    ):
        with pytest.raises(exc):
            of_func.train_of_func_worker({"seed": bad_seed, "label": "forbidden_seed_never_runs", "hp": hp, "is_scientific_run": is_sci})
    assert not Path("results/mc_engineering/of_func/forbidden_seed_never_runs.pt").exists()


def test_train_smoke_checkpoint_life_and_A_manifests() -> None:
    hp = of_func.official_of_meta_hp(num_threads=1)
    hp.update({
        "B": 4, "K_bptt": 2, "n_sub": 2, "val_trials": 4, "val_num_episodes": 1,
        "min_updates": 2, "max_updates": 3, "eval_every": 1,
        "ckpt_subdir": "of_unit_smoke",
    })
    # Continuous-lifetime smoke on non-OF-pilot dev seed 3100 (0 OF pilot budget; checks state never resets).
    hp_c = of_func.official_of_meta_hp(num_threads=1)
    hp_c.update({
        "B": 4, "K_bptt": 4, "n_sub": 1, "val_trials": 6, "val_first_scored_trial": 1, "val_num_episodes": 1,
        "min_updates": 2, "max_updates": 3, "eval_every": 1, "continuous_life_carry": True,
        "ckpt_subdir": "of_cont_unit_smoke",
    })
    label_c = "unit_smoke_of_cont_cleanup"
    ck_c_path = Path("results/mc_engineering/of_cont_unit_smoke") / f"{label_c}.pt"
    try:
        out_c = of_func.train_of_func_cont_worker({"seed": 3100, "label": label_c, "hp": hp_c})
        period = int(round(90.0 / 1.0))
        assert out_c["final_train_state_tick"] == out_c["n_updates_executed"] * 4 * period
        assert out_c["trainer_kind"] == "continuous_life_carry"
        ck_c = load_checkpoint_file(out_c["ckpt_path"], map_location="cpu")
        assert ck_c["final_train_state_tick"] == ck_c["n_updates_executed"] * int(ck_c["meta_params"]["K_bptt"]) * period
        assert "teacher" not in ck_c["training_signal"].lower() and "distill" not in ck_c["training_signal"].lower()
        lr_c = of_life.eval_of_trained_seed_worker({
            "ckpt_path": out_c["ckpt_path"],
            "life_params": {"n_life_trials": 4, "n_probe_fit_trials": 6, "n_probe_test_trials": 8},
            "num_threads": 1,
        })
        assert lr_c["f_theta_unchanged_all_life_arms"] is True and lr_c["life_streams_disjoint_from_meta_and_val_verified"] is True
        validate_manifest(lr_c["manifest"])
    finally:
        ck_c_path.unlink(missing_ok=True)

    # Guard parity on continuous worker for reserved/fresh/unregistered sci seeds
    for bad_seed, is_sci, exc in (
        (3600, False, ValueError), (3700, False, ValueError), (3700, True, RuntimeError), (7000, True, (ValueError, RuntimeError)),
    ):
        with pytest.raises(exc):
            of_func.train_of_func_cont_worker({"seed": bad_seed, "label": "forbidden_cont_seed", "hp": hp_c, "is_scientific_run": is_sci})
    assert not Path("results/mc_engineering/of_cont_unit_smoke/forbidden_cont_seed.pt").exists()

    label = "unit_smoke_of_cleanup"
    ck_path = Path("results/mc_engineering/of_unit_smoke") / f"{label}.pt"
    try:
        out = of_func.train_of_func_worker({"seed": 3200, "label": label, "hp": hp})
        assert ck_path.exists() and out["n_updates_executed"] <= 3 and len(out["val_curve"]) >= 2
        ck = load_checkpoint_file(out["ckpt_path"], map_location="cpu")
        assert "teacher" not in ck["training_signal"].lower() and "distill" not in ck["training_signal"].lower()
        assert ck["is_scientific_result"] is False and ck["stream_disjoint_verified"] is True
        for k in ck["final_sd"]["model"]:
            assert torch.equal(ck["final_sd"]["model"][k], ck["f_theta_sd_for_life"]["model"][k])

        lr = of_life.eval_of_trained_seed_worker({
            "ckpt_path": out["ckpt_path"],
            "life_params": {"n_life_trials": 4, "n_probe_fit_trials": 6, "n_probe_test_trials": 8},
            "num_threads": 1,
        })
        assert lr["f_theta_unchanged_all_life_arms"] is True and lr["life_init_bitwise_equal_all_arms"] is True
        assert lr["life_streams_disjoint_from_meta_and_val_verified"] is True
        assert lr["life_nonfinite_all_arms_ok"] is True
        for m, r in lr["life_arms"].items():
            assert r["probes_left_canonical_state_unchanged"] is True, m
        validate_manifest(lr["manifest"])
        assert _contains_forbidden(lr) is None

        # Pooled dispatcher strips manifest cleanly
        tagged = of_life.eval_of_life_dispatch({
            "kind": "OF", "tag": ("OF", 3200, 4),
            "payload": {"ckpt_path": out["ckpt_path"], "life_params": {"n_life_trials": 4, "n_probe_fit_trials": 6, "n_probe_test_trials": 8}, "num_threads": 1},
        })
        validate_manifest(tagged["manifest"])
        assert "manifest" not in tagged["rec"]

        ar = of_life.eval_of_A_worker({
            "seed": 3200,
            "life_params": {"n_life_trials": 4, "n_probe_fit_trials": 6, "n_probe_test_trials": 8},
            "num_threads": 1,
        })
        assert ar["arm"] == "A" and ar["f_theta_unchanged_all_life_arms"] is True
        validate_manifest(ar["manifest"])
        assert _contains_forbidden(ar) is None
    finally:
        ck_path.unlink(missing_ok=True)


def _syn_rec(seed: int, c7: float, sh7: float, zm7: float, nl7: float, ci: float, shi: float, zmi: float, nli: float) -> dict:
    def arm(q7: float, qi: float, sd: float, s_end: float) -> dict:
        return {
            "probe_777_q_ro": {"diff_hz": q7}, "probe_ind_q_ro": {"diff_hz": qi},
            "probe_777_q_anticip": {"diff_hz": q7 * 0.5},
            "life_q_ro_diff_first_quarter_hz": q7, "life_q_ro_diff_last_quarter_hz": q7,
            "probe_777_mean_e_rate_hz": 10.0, "s_ampa_end_mean": s_end, "s_ampa_delta_mean": sd, "s_ampa_init_mean": 1.0,
            "ridge_777": {"ro_bins_all": {"target": {"accuracy": 0.6}}, "ro_bins_q": {"target": {"accuracy": 0.6}}},
            "probes_left_canonical_tick_unchanged": True, "life_nonfinite_ok": True,
            "f_theta_unchanged_during_life": True,
        }
    return {
        "seed": seed, "arm": "ENG-OF", "f_theta_unchanged_all_life_arms": True,
        "life_init_bitwise_equal_all_arms": True, "bptt_horizon_ms": 270.0,
        "life_arms": {
            "contingent": arm(c7, ci, 0.5, 1.5),
            "no_learning": arm(nl7, nli, 0.0, 1.0),
            "shuffled_M_env": arm(sh7, shi, 0.02, 1.02),
            "zero_modulator": arm(zm7, zmi, 0.01, 1.01),
        },
    }


def test_pure_gates_eg3_eg4_cl_long_and_dod() -> None:
    recs = [
        _syn_rec(3200 + i, c7=150.0 + i, sh7=42.0, zm7=41.0, nl7=40.0, ci=120.0 + i, shi=38.0, zmi=37.0, nli=40.0)
        for i in range(8)
    ]
    s = of_life.summarize_of_life_records(recs, "P0")
    assert "emergent_reward_gated_credit_assignment_supported" not in s
    eg3_ok, _ = of_gates.compute_eg3_gate(s, recs, n_meta_converged_stop=8, precond_pass=True, expected_n_seeds=8)
    eg4_ok, _, _ = of_gates.compute_eg4_gate(s, recs)
    assert eg3_ok is True and eg4_ok is True

    cl_rows = [
        {
            "e_metrics": {"mean_e_rate_hz": 20.0, "e_rate_last_over_first": 1.1, "s_ampa_end_mean": 1.5, "nonfinite_ok": True, "f_theta_unchanged": True, "n_ticks": 20000},
            "a_metrics": {"mean_e_rate_hz": 18.0, "e_rate_last_over_first": 1.0, "s_ampa_end_mean": 1.4, "nonfinite_ok": True, "f_theta_unchanged": True, "n_ticks": 20000},
        }
        for _ in range(8)
    ]
    cl_ok, _, _ = of_gates.compute_cl_long_pass(cl_rows, expected_n_seeds=8)
    assert cl_ok is True

    bad_cl = [dict(r) for r in cl_rows]
    bad_cl[0] = dict(bad_cl[0])
    bad_cl[0]["e_metrics"] = dict(bad_cl[0]["e_metrics"], e_rate_last_over_first=3.1)
    cl_bad_ok, cl_bad_checks, _ = of_gates.compute_cl_long_pass(bad_cl, expected_n_seeds=8)
    assert cl_bad_ok is False and cl_bad_checks["e_stability_bounds_all_seeds"] is False

    gates_all = {k: True for k in of_gates.OF_DOD_REQUIRED_GATES}
    ok, conc, clean = of_gates.compute_of_dod(gates_all)
    assert ok is True and conc == "engineering_of_dod_passed_on_dev_seeds_not_a_scientific_emergence_result"
    gates_all["counterfactual"] = False
    ok2, conc2, _ = of_gates.compute_of_dod(gates_all)
    assert ok2 is False and conc2 == "engineering_not_ready_or_in_progress"
    with pytest.raises(ValueError):
        of_gates.compute_of_dod({"EG3": True})

    # Pre-declared 4-seed pilot triage gate: pass on strong synthetic contrasts, fail when shuf/zm perm p = 0.5
    p_recs = [
        _syn_rec(3200 + i, c7=140.0, sh7=42.0, zm7=41.0, nl7=40.0, ci=120.0, shi=38.0, zmi=37.0, nli=40.0)
        for i in range(4)
    ]
    ps = of_life.summarize_of_life_records(p_recs, "P0")
    eg4_ok, eg4_checks, _ = of_gates.compute_eg4_gate(ps, p_recs)
    # Full EG4 perm p<0.05 is False at n=4 (min p=0.0625); pilot triage must still pass via pre-declared floor.
    assert eg4_ok is False
    adv, ac = of_gates.compute_of_pilot_advance(ps, [{"converged_stop": True}] * 4, eg4_checks, True)
    assert adv is True, ac
    bad_p = [
        _syn_rec(3200 + i, c7=140.0 if i < 2 else 30.0, sh7=42.0, zm7=41.0, nl7=40.0, ci=120.0 if i < 2 else 30.0, shi=38.0, zmi=37.0, nli=40.0)
        for i in range(4)
    ]
    bps = of_life.summarize_of_life_records(bad_p, "P0")
    _, bec4, _ = of_gates.compute_eg4_gate(bps, bad_p)
    bad_adv, bad_ac = of_gates.compute_of_pilot_advance(bps, [{"converged_stop": True}] * 4, bec4, True)
    assert bad_adv is False and bad_ac["cont_shuf_777_perm_p_le_0p125"] is False

    hp_ok = {"lr": 0.001, "K_bptt": 12}
    got_hp = of_gates.load_passing_pilot_hp({"pilot_advance_pass": True, "is_scientific_result": False, "consumes_experimental_search_budget": False, "hp_common": hp_ok})
    assert got_hp == hp_ok
    with pytest.raises(ValueError):
        of_gates.load_passing_pilot_hp({"pilot_advance_pass": False, "is_scientific_result": False, "consumes_experimental_search_budget": False, "hp_common": hp_ok})


def test_long_rollout_measure_smoke_and_official_once_reservation(tmp_path: Path) -> None:
    cd = of_life.build_of_cfg_dict(3201, "E-strict")
    e = of_life.make_of_engine(cd, B=1, task_kwargs={"stream_seed": 998877})
    e.plasticity_enabled = True
    e.rule.set_frozen(True)
    m = of_cl.measure_long_rollout(e, 500, 998877)
    assert m["n_ticks"] == 500 and m["window_5s_ticks"] == 125
    assert m["nonfinite_ok"] is True and m["f_theta_unchanged"] is True and m["mean_e_rate_hz"] > 0.0

    from ncalive_brain.microcircuit import of_ledger
    from ncalive_brain.microcircuit.of_task import OF_DEV_ACCEPT_META_SEEDS
    lp = tmp_path / "of_acc_once.json"
    jobs = [{"seed": s, "hp": {"lr": 1e-3}} for s in OF_DEV_ACCEPT_META_SEEDS]
    idxs = of_ledger.reserve_official_dev_runs(jobs, "ut_official_once", path=lp)
    assert len(idxs) == 8
    with pytest.raises(RuntimeError):
        of_ledger.reserve_official_dev_runs(jobs, "ut_official_twice", path=lp)
    with pytest.raises(RuntimeError):
        of_ledger.record_official_dev_run({"seed": OF_DEV_ACCEPT_META_SEEDS[0], "completed": True}, path=lp)
    sums = [{"ok": True} for _ in idxs]
    of_ledger.complete_official_dev_runs(idxs, sums, path=lp)
    d = of_ledger.load_ledger(lp)
    assert all(d["runs"][i]["completed"] is True and d["runs"][i]["status"] == "completed" for i in idxs)
