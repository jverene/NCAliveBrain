from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, load_budget
from ncalive_brain.microcircuit.config import MicrocircuitConfig

ROOT = Path(__file__).resolve().parent.parent


def _collect_seeds(obj, out: set[int]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("seeds", "seed", "meta_seed", "seed_list") and isinstance(v, list):
                for x in v:
                    if isinstance(x, int):
                        out.add(int(x))
            elif k in ("seed", "meta_seed") and isinstance(v, int):
                out.add(int(v))
            else:
                _collect_seeds(v, out)
    elif isinstance(obj, list):
        for x in obj:
            _collect_seeds(x, out)


def test_engineering_mode_consumes_zero_scientific_budget_and_freezes_prior_files():
    eng_fz = json.loads((ROOT / "docs/data/mc_eng_baseline_freeze.json").read_text(encoding="utf-8"))
    for rel, sha in eng_fz["frozen_prior_scientific_files_sha256"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, f"scientific file modified during engineering mode: {rel}"
    for rel, sha in eng_fz["frozen_runtime_hashes_from_baseline_freeze"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == sha, f"protected runtime file modified during engineering mode: {rel}"

    mb = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    assert diagnostic_search_count(mb) == 12 and len(mb["runs"]) == 76
    lb = json.loads((ROOT / "docs/data/mc_ladder_budget.json").read_text(encoding="utf-8"))
    assert sum(1 for r in lb["runs"] if r["purpose"] == "ladder_diagnostic_search") == 0
    assert len(lb["runs"]) == 42

    for flag in vars(MicrocircuitConfig().mechanisms).values():
        assert flag is False


def test_dev_and_reserved_seeds_are_disjoint_from_each_other_and_all_prior_seeds():
    eng_fz = json.loads((ROOT / "docs/data/mc_eng_baseline_freeze.json").read_text(encoding="utf-8"))
    prior_seeds: set[int] = set()
    for rel in (
        "docs/data/mc_ladder_summary.json",
        "docs/data/mc_ladder_calib.json",
        "docs/data/mc_ladder_official_gates.json",
        "docs/data/mc_d1_summary.json",
        "docs/data/mc_d1_ladder.json",
        "docs/data/mc_d3_convergence.json",
        "docs/data/mc_d2_tau_prior_ablation.json",
    ):
        _collect_seeds(json.loads((ROOT / rel).read_text(encoding="utf-8")), prior_seeds)

    dev_all = set(eng_fz["dev_seed_sets"]["dev_meta_seeds"]) | set(eng_fz["dev_seed_sets"]["dev_heldout_eval_seeds"]) | set(eng_fz["dev_seed_sets"]["dev_sup_seeds"])
    fresh = set(eng_fz["reserved_untouched_fresh_scientific_seeds"])
    assert len(dev_all) == 16
    assert len(fresh) == 8
    assert dev_all.isdisjoint(fresh)
    assert dev_all.isdisjoint(prior_seeds), f"dev seeds overlap prior seeds: {dev_all & prior_seeds}"
    assert fresh.isdisjoint(prior_seeds), f"fresh seeds overlap prior seeds: {fresh & prior_seeds}"
