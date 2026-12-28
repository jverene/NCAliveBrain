"""Unit tests for functional-only meta trainer (eng_func.py) and EG-3/EG-4 pure gate rules."""

from __future__ import annotations

import builtins
import runpy
import symtable
import sys
from pathlib import Path

import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit import eng_func
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.ladder import LadderTask, build_ladder_topology, probe_ladder_frozen_clone
from ncalive_brain.microcircuit.ladder_run import make_ladder_engine

if str(Path("scripts").resolve()) not in sys.path:
    sys.path.insert(0, str(Path("scripts").resolve()))


def test_symtable_and_config_and_signal() -> None:
    ns = runpy.run_path("scripts/run_mc_eng_functional.py", run_name="_test_func_sym_")
    for rel, md in (("ncalive_brain/microcircuit/eng_func.py", vars(eng_func)), ("scripts/run_mc_eng_functional.py", ns)):
        p = Path(rel)
        st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
        bg = set(md.keys()) | set(ns.keys()) | set(vars(eng_func).keys()) | set(vars(builtins))

        def walk(tbl):
            for sym in tbl.get_symbols():
                if sym.is_referenced() and sym.is_global():
                    assert sym.get_name() in bg, f"undefined global {sym.get_name()} in {rel}"
            for ch in tbl.get_children():
                walk(ch)

        walk(st)
    ts = eng_func.FUNC_TRAIN_SIGNAL.lower()
    assert "teacher" not in ts and "distill" not in ts
    cfg_d = eng_func.build_func_cfg_dict(3100)
    validate_strict_e_cfg_dict(cfg_d)
    assert cfg_d["params"]["edge_init_out_std"] == 0.02
    hp = eng_func.official_meta_hp()
    assert hp["min_updates"] == 300 and hp["max_updates"] == 2500 and hp["eval_every"] == 25
    assert hp["tgt_high_hz"] == 90.0 and hp["tgt_low_hz"] == 0.0


def test_target_hz_timing_and_contiguous_bins() -> None:
    from ncalive_brain.microcircuit.config import MicrocircuitConfig

    cfg = MicrocircuitConfig.from_dict(eng_func.build_func_cfg_dict(3100))
    topo = build_ladder_topology("P0")
    t = LadderTask(cfg.task, float(cfg.plant.dt_ms), "P0", topo.positions, torch.tensor(topo.phenotype_cell["is_exc"]))
    T = 16 * t.period_ticks
    th, bids = t.loss_target_rate_hz_and_bins(0, T, 2, 90.0, 0.0, first_scored_trial=1)
    assert int(bids.max()) == 14 and int(bids.min()) == -1
    assert sorted(int(x) for x in bids[bids >= 0].unique().tolist()) == list(range(15))
    for tick in range(T):
        rel = tick % t.period_ticks
        tr_idx = tick // t.period_ticks
        for b in range(2):
            if not (t.ro_start_ticks <= rel < t.ro_end_ticks) or tr_idx < 1:
                assert float(th[tick, b]) == 0.0 and int(bids[tick]) == -1
            else:
                assert rel < t.out_start_ticks, "readout target must lie strictly before outcome M_env onset"
                assert float(th[tick, b]) in (0.0, 90.0) and int(bids[tick]) >= 0


def test_objective_alignment_precondition_measured_pass() -> None:
    p = eng_func.objective_alignment_precondition()
    assert p["pass"] is True, p
    assert p["ratio_A_over_nl"] < 0.75
    assert p["tgt_high_hz"] > p["untrained_c_plus_ro_hz"]
    assert p["tgt_low_hz"] == p["untrained_c_minus_ro_hz"]


def test_train_eng_func_worker_smoke_and_checkpoint_loads() -> None:
    hp = eng_func.official_meta_hp(num_threads=1)
    hp.update({
        "B": 4, "K_bptt": 2, "n_sub": 2, "val_trials": 4, "val_num_episodes": 1,
        "min_updates": 2, "max_updates": 3, "eval_every": 1,
        "ckpt_subdir": "func_unit_smoke",
    })
    label = "unit_smoke_eng_func_cleanup"
    ck_path = Path("results/mc_engineering/func_unit_smoke") / f"{label}.pt"
    try:
        out = eng_func.train_eng_func_worker({"seed": 3100, "label": label, "hp": hp})
        assert ck_path.exists() and out["n_updates_executed"] <= 3 and len(out["val_curve"]) >= 2
        ck = load_checkpoint_file(out["ckpt_path"], map_location="cpu")
        assert "teacher" not in ck["training_signal"].lower() and "distill" not in ck["training_signal"].lower()
        eng_e = make_ladder_engine(ck["cfg_dict"], "P0", B=1)
        eng_e.load_state_dict(ck["life_init_engine_sd"])
        pr = probe_ladder_frozen_clone(eng_e, 4, stream_seed=777)
        assert "q_ro" in pr and isinstance(pr["q_ro"]["diff_hz"], float)
        from ncalive_brain.microcircuit.ladder_run import eval_ladder_trained_seed_worker
        lr = eval_ladder_trained_seed_worker({
            "ckpt_path": out["ckpt_path"],
            "life_params": {"n_life_trials": 4, "n_probe_fit_trials": 6, "n_probe_test_trials": 8},
            "num_threads": 1,
        })
        assert lr["f_theta_unchanged_all_life_arms"] is True and lr["life_init_bitwise_equal_all_arms"] is True
        assert "manifest" in lr
        from ncalive_brain.microcircuit.provenance import validate_manifest
        validate_manifest(lr["manifest"])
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
        "seed": seed, "arm": "ENG-FUNC", "f_theta_unchanged_all_life_arms": True,
        "life_init_bitwise_equal_all_arms": True, "bptt_horizon_ms": 270.0,
        "life_arms": {
            "contingent": arm(c7, ci, 0.5, 1.5),
            "no_learning": arm(nl7, nli, 0.0, 1.0),
            "shuffled_M_env": arm(sh7, shi, 0.02, 1.02),
            "zero_modulator": arm(zm7, zmi, 0.01, 1.01),
        },
    }


def test_eg3_eg4_pure_gates_on_real_summarize() -> None:
    recs = [
        _syn_rec(3100 + i, c7=150.0 + i, sh7=42.0, zm7=41.0, nl7=40.0, ci=120.0 + i, shi=38.0, zmi=37.0, nli=40.0)
        for i in range(8)
    ]
    s = eng_func.summarize_func_life_records(recs, "P0")
    assert "emergent_reward_gated_credit_assignment_supported" not in s
    eg3_ok, c3 = eng_func.compute_eg3_gate(s, recs, n_meta_converged_stop=8, precond_pass=True, expected_n_seeds=8)
    eg4_ok, c4, m4 = eng_func.compute_eg4_gate(s, recs)
    assert eg3_ok is True, c3
    assert eg4_ok is True, (c4, m4)

    # Shuffled gain nearly equal to contingent -> EG-4 must fail reward-independent gain exclusion
    bad_recs = [
        _syn_rec(3100 + i, c7=150.0 + i, sh7=150.0 + i, zm7=41.0, nl7=40.0, ci=120.0 + i, shi=120.0 + i, zmi=37.0, nli=40.0)
        for i in range(8)
    ]
    bs = eng_func.summarize_func_life_records(bad_recs, "P0")
    b_ok, bc4, _ = eng_func.compute_eg4_gate(bs, bad_recs)
    assert b_ok is False and bc4["cont_minus_shuf_777_mean_pos"] is False

    # Insufficient meta converged stops -> EG-3 fails even with good life numbers
    e_ok, ec3 = eng_func.compute_eg3_gate(s, recs, n_meta_converged_stop=4, precond_pass=True, expected_n_seeds=8)
    assert e_ok is False and ec3["meta_train_converged_stop_seeds_ge_6"] is False
