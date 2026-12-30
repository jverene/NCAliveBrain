"""Verify OF track close-out artifacts, checkpoint archive, seed guards, and hard budget stop."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit import eng, eng_archive, of_gates, of_ledger
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.of_task import (
    OF_DEV_ACCEPT_META_SEEDS,
    OF_FRESH_SCI_SEEDS,
    OF_OLD_RESERVED_UNTOUCHED_SEEDS,
    OF_PILOT_META_SEEDS,
    OF_RETIRED_SCI_CANDIDATE_SEEDS,
    make_of_engine,
)
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

SUM_REL = "docs/data/mc_of_track_summary.json"
ARC_REL = "docs/data/mc_of_learned_checkpoints.json"


def test_closeout_summary_consistency_gates_and_untouched_seeds() -> None:
    s = json.loads(Path(SUM_REL).read_text(encoding="utf-8"))
    assert s["is_scientific_result"] is False and s["consumes_experimental_search_budget"] is False
    assert s["engineering_dod_all_pass"] is False and s["of_engineering_dod_all_pass"] is False
    assert s["scientific_conclusion"] == "engineering_not_ready_or_in_progress"
    dod, conc, clean = of_gates.compute_of_dod(s["engineering_gates"])
    assert dod is False and conc == s["scientific_conclusion"] and clean == s["engineering_gates"]

    assert s["pilot_meta_cap"] == 20 and s["pilot_meta_reserved_count"] == 20 and s["pilot_meta_completed_count"] == 20
    assert s["pilot_advance_pass_any"] is False and s["official_dev_acceptance_reserved_or_run_count"] == 0
    assert len(s["pilots"]) == 5
    for p in s["pilots"]:
        raw = Path(p["json_path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == p["json_sha256"]
        assert p["pilot_advance_pass"] is False and p["precond_pass"] is True
        assert p["n_meta_converged_stop"] == 4 and p["f_theta_unchanged_all"] is True and p["life_init_bitwise_equal_all"] is True
        assert sorted(p["seeds"]) == sorted(OF_PILOT_META_SEEDS)

    shas = eng.assert_scientific_budgets_untouched()
    assert shas == s["scientific_budgets_untouched_sha256"]
    for flag in vars(MicrocircuitConfig().mechanisms).values():
        assert flag is False

    led = of_ledger.load_ledger()
    for r in led["runs"]:
        assert int(r["seed"]) in OF_PILOT_META_SEEDS
        assert r.get("kind") == "pilot_meta"
    assert not Path("docs/OUTCOME_FEEDBACK_SCI_PREREG.md").exists()
    assert list(Path("docs/data").glob("mc_of_sci_*")) == []


def test_ledger_cap_and_official_gate_hard_refusal_on_copies(tmp_path: Path) -> None:
    real_lp = Path("docs/data/mc_of_eng_ledger.json")
    sha_before = hashlib.sha256(real_lp.read_bytes()).hexdigest()
    tmp_copy = tmp_path / "ledger_copy.json"
    tmp_copy.write_bytes(real_lp.read_bytes())

    with pytest.raises(RuntimeError):
        of_ledger.reserve_pilot_runs([{"seed": OF_PILOT_META_SEEDS[0], "hp": {}}], "attempt_21st_pilot", path=tmp_copy)
    assert hashlib.sha256(real_lp.read_bytes()).hexdigest() == sha_before

    for i in range(1, 6):
        d = json.loads(Path(f"docs/data/mc_of_func_pilot_ofp_v{i}.json").read_text(encoding="utf-8"))
        with pytest.raises(ValueError):
            of_gates.load_passing_pilot_hp(d)


def test_checkpoint_archive_hashes_roundtrip_and_forward_bitwise() -> None:
    s = json.loads(Path(SUM_REL).read_text(encoding="utf-8"))
    raw_arc = Path(ARC_REL).read_bytes()
    assert hashlib.sha256(raw_arc).hexdigest() == s["checkpoint_archive_json_sha256"]
    arc = json.loads(raw_arc)
    assert arc["n_checkpoints"] == 20 and len(arc["checkpoints"]) == 20
    assert _contains_forbidden(arc) is None

    cfg_by_sha = {}
    for i in range(1, 6):
        d = json.loads(Path(f"docs/data/mc_of_func_pilot_ofp_v{i}.json").read_text(encoding="utf-8"))
        for ts in d["train_summaries"]:
            csha = hashlib.sha256(json.dumps(ts["cfg_dict"], sort_keys=True).encode()).hexdigest()
            cfg_by_sha[csha] = ts["cfg_dict"]

    for e in arc["checkpoints"]:
        assert e["arm_label"] == "ENG-OF" and e["mechanism_origin"] == "meta_learned_functional_objective"
        assert "teacher" not in e["training_signal"].lower() and "distill" not in e["training_signal"].lower()
        assert int(e["seed"]) in OF_PILOT_META_SEEDS
        rec_sd = eng_archive.reconstruct_rule_sd(e["model_archive"])
        assert "elig" not in rec_sd["out_names"] and "pre_trace" not in rec_sd["out_names"]
        cfg_d = cfg_by_sha[e["cfg_sha256"]]
        validate_strict_e_cfg_dict(cfg_d)

        local_pt = Path(e["ckpt_path_local"])
        assert local_pt.exists(), f"local pilot checkpoint expected for bitwise check: {local_pt}"
        ck = load_checkpoint_file(str(local_pt), map_location="cpu")
        orig_rsd = ck["f_theta_sd_for_life"]
        for k in orig_rsd["model"]:
            assert torch.equal(rec_sd["model"][k], orig_rsd["model"][k])

        e1 = make_of_engine(cfg_d, B=1)
        e2 = make_of_engine(cfg_d, B=1)
        e1.rule.load_state_dict(rec_sd)
        e2.rule.load_state_dict(eng_archive.reconstruct_rule_sd(e["model_archive"]))
        x_in = torch.linspace(-0.5, 0.5, steps=e1.rule.model.mlp[0].in_features * 4).reshape(4, -1)
        assert torch.equal(e1.rule.model(x_in), e2.rule.model(x_in))


def test_all_pilot_manifests_valid_and_provenance_clean() -> None:
    total_m = 0
    for i in range(1, 6):
        d = json.loads(Path(f"docs/data/mc_of_func_pilot_ofp_v{i}.json").read_text(encoding="utf-8"))
        assert d["is_scientific_result"] is False and d["consumes_experimental_search_budget"] is False
        assert _contains_forbidden(d["train_summaries"]) is None
        assert _contains_forbidden(d["manifests"]) is None
        for ts in d["train_summaries"]:
            validate_strict_e_cfg_dict(ts["cfg_dict"])
            assert ts["is_scientific_result"] is False
        for m in d["manifests"]:
            validate_manifest(m)
            assert int(m["seed"]) in OF_PILOT_META_SEEDS
        total_m += len(d["manifests"])
    s = json.loads(Path(SUM_REL).read_text(encoding="utf-8"))
    assert total_m == s["manifests_checked_across_pilots"]
