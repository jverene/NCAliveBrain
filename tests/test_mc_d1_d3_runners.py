from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ncalive_brain.microcircuit.channels import initial_latent_taus_ms
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import (
    _validate_flat_changes,
    diff_flat,
    flat_sha256,
    full_flat_paths,
    load_budget,
)
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.provenance import FORBIDDEN_PHRASES, _contains_forbidden
from ncalive_brain.microcircuit.tasks import create_task_for_engine

import run_mc_d1_primary as d1p
import run_mc_d2_tau_prior as d2t
import run_mc_d3_convergence as d3


def test_d1_s1_snapshot_hash_matches_budget_entry7_and_primary_seeds():
    b = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    ladder = __import__("json").loads((ROOT / "docs/data/mc_d1_ladder.json").read_text())
    for s in (21, 22, 25, 28, 101):
        cfg_d, meta = d1p.build_s1_snapshot(s, ladder, b)
        assert flat_sha256(full_flat_paths(meta, cfg_d)) == d1p.EXPECTED_S1_SNAPSHOT_SHA256
        e7 = next(r for r in b["runs"] if r["label"] == d1p.S1_LABEL)
        assert flat_sha256(full_flat_paths(meta, cfg_d)) == e7["snapshot_sha256"]


def test_d1_freeze_and_build_jobs_on_temp_budget(tmp_path: Path):
    real_b = ROOT / "docs/data/mc_e_diagnostic_budget.json"
    tmp_b = tmp_path / "budget.json"
    shutil.copyfile(real_b, tmp_b)
    out = d1p.part_freeze(tmp_b, tmp_path / "wd")
    assert out["frozen_primary_sha256"] == d1p.EXPECTED_S1_SNAPSHOT_SHA256
    out2 = d1p.part_freeze(tmp_b, tmp_path / "wd")  # idempotent
    assert out2["frozen_primary_sha256"] == out["frozen_primary_sha256"]

    b = load_budget(tmp_b)
    jobs = []
    ladder = __import__("json").loads((ROOT / "docs/data/mc_d1_ladder.json").read_text())
    meta_over, mod_scale = d1p.s1_meta_over_and_mod(b)
    for arm in ("E-strict", "E-assisted", "E-noLatent"):
        for s in (21, 22):
            m_ov = dict(meta_over)
            if arm == "E-noLatent":
                m_ov["K_latent"] = 0
            cfg_d, meta = __import__("run_mc_emergence").d1_overrides(
                arm, seed=s, task_extra=dict(ladder["chosen_A_task_extra"]), meta_extra=m_ov, diet_extra={"mod_env_scale": mod_scale},
            )
            cfg_d["params"]["rule_init_seed"] = s * 1000003 + 55001
            if arm == "E-strict":
                assert flat_sha256(full_flat_paths(meta, cfg_d)) == b["frozen_primary_sha256"]
            jobs.append((arm, cfg_d, meta))
    assert len(jobs) == 6
    _ = tmp_path


def test_tau_prior_job_builder_and_whitelist():
    b = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    for case in (1, 2):
        ctx = d2t.get_reference_context(ROOT / "docs/data/mc_e_diagnostic_budget.json", case_override=case)
        base_flat = full_flat_paths(ctx["base_meta"], ctx["base_cfg"])
        for cond in d2t.CONDITION_SPECS:
            j = d2t.build_condition_job(ctx, cond, seed=22, out_dir=Path("/tmp/unused_d2t_test"))
            assert j["meta_params"]["learn_log_tau"] is cond["learn_log_tau"]
            assert j["cfg_dict"]["input_diet"]["learn_log_tau"] is cond["learn_log_tau"]
            assert j["cfg_dict"]["input_diet"]["latent_tau_prior"] == cond["prior"]
            cfg_obj = MicrocircuitConfig.from_dict(j["cfg_dict"])
            taus = initial_latent_taus_ms(cfg_obj)
            if cond["prior"] == "uniform_tau":
                assert all(abs(float(t) - 50.0) < 1e-6 for t in taus)
            ch = diff_flat(base_flat, full_flat_paths(j["meta_params"], j["cfg_dict"]))
            assert set(ch.keys()).issubset(d2t.ALLOWED_TAU_AXIS_PATHS)
            _validate_flat_changes(ch, True)
            _ = base_flat
    _ = b


def test_d3_condition_builders_and_ladder_match():
    budget_p = ROOT / "docs/data/mc_e_diagnostic_budget.json"
    for case in (1, 2):
        ref = d3.get_reference(budget_p, case_override=case)
        for cs in d3.meta_trained_condition_specs(ref):
            cfg_d, meta, ch = d3.build_condition_cfg_meta(ref, cs, seed=21)
            assert set(ch.keys()).issubset(set(cs["allowed_axes"])), (cs["key"], ch)
            _validate_flat_changes(ch, True)
            if cs["key"] in ("delayed_xor", "substrate_laminar_slab", "graph_sparser_more_local", "baseline"):
                cfg_o = MicrocircuitConfig.from_dict(cfg_d)
                eng = MicrocircuitEngine(cfg_o, B=1, device="cpu")
                t = create_task_for_engine(cfg_o, eng.topo)
                assert t is not None and eng.E > 0
                if cs["key"] == "delayed_xor":
                    assert t.name == "delayed_xor"
                lv_good = {"ladder_pass": True, "task_base": copy_dict(cfg_d["task"])}
                assert d3.verify_task_ladder_match(lv_good, cfg_d) is True
                bad_task = copy_dict(cfg_d["task"])
                bad_task["reward_delay_ms"] = float(bad_task["reward_delay_ms"]) + 10.0
                lv_bad = {"ladder_pass": True, "task_base": bad_task}
                assert d3.verify_task_ladder_match(lv_bad, cfg_d) is False
                assert d3.verify_task_ladder_match({"ladder_pass": False, "task_base": cfg_d["task"]}, cfg_d) is False


def copy_dict(d):
    return __import__("copy").deepcopy(d)


def test_d3_markdown_and_claim_scope_verbatim_label():
    assert d3.LOW_CONV_VERBATIM == "low-convergence / anecdotal — weak evidence for constraint-driven generality"
    doc = {
        "pre_reg_path": "docs/D3_PREREGISTRATION.md", "verbatim_low_convergence_label": d3.LOW_CONV_VERBATIM,
        "last_updated_unix": 1.0, "code_version": "test",
        "sub_stages": {"d3b": {"status": "partial_incremental_report", "completed_meta_conditions": ["edge_hidden_narrow"]}},
        "conditions": {
            "edge_hidden_narrow": {
                "sub_stage": "d3b", "cond_key": "edge_hidden_narrow", "arm": "E-strict", "status": "completed",
                "input_diet": {"mode": "E-strict", "K_latent": 8, "allowed_groups": ["edge_strength"]},
                "n_seeds": 5, "n_converged": 1, "convergence_fraction": 0.2,
                "low_convergence_label": d3.LOW_CONV_VERBATIM,
                "above_chance_vs_no_learning_preregistered": False, "f_theta_unchanged_all": True,
                "bptt_horizon_ms": 600.0, "ladder_gate": None, "uninterpretable_due_to_ladder_failure": False,
                "summary_block": {"paired_vs_no_learning": {"777": {"contingent": {"diff_summary": {"mean": 0.5}, "permutation_p_one_sided": 0.3}}}},
            }
        },
    }
    md = d3.render_d3_markdown(doc)
    assert d3.LOW_CONV_VERBATIM in md and "Claim scope" in md
    for ph in FORBIDDEN_PHRASES:
        assert ph not in md.lower(), f"forbidden phrase leaked into markdown: {ph}"


def test_r1_reference_profile_default_deny_and_ledger_thresholds_unchanged():
    from ncalive_brain.microcircuit.provenance import MechanismAdmissionLedger
    led = MechanismAdmissionLedger.load(ROOT / "docs/data/mechanism_admissions.json")
    for name in ("adaptation", "stp", "gabab", "neuromod_fields", "extracellular_k", "synaptic_tag", "spine_turnover", "structural_birth"):
        e = led.entries[name]
        assert e["status"] in ("proposed", "admitted", "rejected")
        assert e["threshold_vs_without"] if "threshold_vs_without" in e else True
        assert "threshold_vs_without" in e["expected_gain"]
        assert isinstance(e["kill_criterion"], str) and len(e["kill_criterion"]) > 10
    cfg_base = MicrocircuitConfig.for_arm("A", seed=7)
    for flag_val in vars(cfg_base.mechanisms).values():
        assert flag_val is False, "base MicrocircuitConfig mechanisms must default False"
    cfg_ref = MicrocircuitConfig.reference_profile(seed=7)
    for name, flag_val in vars(cfg_ref.mechanisms).items():
        assert bool(flag_val) == bool(led.is_admitted(name)), f"reference_profile.{name} must equal ledger.is_admitted({name})"
    _ = _contains_forbidden, FORBIDDEN_PHRASES
