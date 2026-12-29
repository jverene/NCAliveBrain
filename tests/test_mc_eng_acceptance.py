"""Validate committed mechanical engineering acceptance summary consistency and gates."""

from __future__ import annotations

import json
from pathlib import Path

from ncalive_brain.microcircuit import eng, eng_archive
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.provenance import _contains_forbidden, validate_manifest

SUM_REL = "docs/data/mc_eng_validation_summary.json"


def test_summary_mechanical_consistency_and_sources() -> None:
    s = json.loads(Path(SUM_REL).read_text(encoding="utf-8"))
    assert s["is_scientific_result"] is False and s["consumes_experimental_search_budget"] is False
    dod, conc, clean_gates = eng_archive.compute_mechanical_dod(s["engineering_gates"])
    assert dod == s["engineering_dod_all_pass"] and conc == s["scientific_conclusion"]
    assert s["engineering_dod_all_pass"] is False and s["scientific_conclusion"] == "engineering_not_ready_or_in_progress"

    eg1 = json.loads(Path(s["inputs"]["eg1_sup_json"]).read_text(encoding="utf-8"))
    eg2 = json.loads(Path(s["inputs"]["eg2_cl_json"]).read_text(encoding="utf-8"))
    eg34 = json.loads(Path(s["inputs"]["eg34_func_json"]).read_text(encoding="utf-8"))
    eg5 = json.loads(Path(s["inputs"]["eg5_json"]).read_text(encoding="utf-8"))
    aud = json.loads(Path(s["inputs"]["final_audit_json"]).read_text(encoding="utf-8"))
    for d in (eg1, eg2, eg34, eg5, aud):
        assert d["is_scientific_result"] is False and d["consumes_experimental_search_budget"] is False

    assert clean_gates == {
        "EG1": bool(eg1["EG1_group_pass"]),
        "EG2": bool(eg2["EG2_group_pass"]),
        "EG3": bool(eg34["EG3_pass"]),
        "EG4": bool(eg34["EG4_pass"]),
        "EG5": bool(eg5["EG5_pass"]),
        "audit": bool(aud["audit_end_to_end_causal_path_pass"] and aud["engineering_audit_pass"]),
    }
    assert clean_gates["EG1"] is True and clean_gates["EG2"] is True and clean_gates["EG5"] is True and clean_gates["audit"] is True
    assert clean_gates["EG3"] is False and clean_gates["EG4"] is False

    # EG-2 both groups and >=2/3 models passing all checks on both gates
    assert eg2["both_groups_pass"] is True and eg2["n_models_passing_both_eg1_and_eg2"] >= 2

    # Official functional details preserved verbatim
    assert eg34["n_meta_converged_stop"] == 8
    fs = eg34["func_summary"]
    assert fs["above_chance_vs_no_learning_preregistered"] is True
    assert fs["n_seeds_converged_functional_5part"] == 0
    assert isinstance(fs["low_convergence_label"], str) and len(fs["low_convergence_label"]) > 0
    assert fs["f_theta_unchanged_all"] is True and fs["life_init_bitwise_equal_all"] is True
    assert _contains_forbidden(eg34) is None
    assert _contains_forbidden(s) is None
    assert _contains_forbidden(aud) is None

    mans = eg34["manifests"]
    assert len(mans) == 24
    for m in mans:
        validate_manifest(m)
        assert _contains_forbidden(m) is None
        assert int(m["seed"]) not in set(range(7000, 7008))

    # Reserved untouched seeds 7000-7007 never used anywhere in functional life/train summaries
    for ts in eg34["train_summaries"]:
        assert int(ts["seed"]) in set(range(3100, 3108))
        assert int(ts["seed"]) not in set(range(7000, 7008))
    for r in eg34["life_records_40"] + eg34["life_records_A_40"] + eg34["life_records_ext80"]:
        assert int(r["seed"]) not in set(range(7000, 7008))
    assert s["fresh_reserved_seeds_untouched_and_used"]["used_in_this_summary"] is False
    assert not Path("docs/POST_ENG_SCI_PREREG.md").exists()
    assert list(Path("docs/data").glob("mc_post_eng_sci*")) == []


def test_budgets_and_mechanisms_still_frozen() -> None:
    eng.assert_scientific_budgets_untouched()
    for flag in vars(MicrocircuitConfig().mechanisms).values():
        assert flag is False
    eg34 = json.loads(Path("docs/data/mc_eng_func_eval.json").read_text(encoding="utf-8"))
    for t in eg34["train_summaries"]:
        assert all(v is False for v in t["cfg_dict"]["mechanisms"].values())
