from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from ncalive_brain.microcircuit.diagnostic_budget import (
    diagnostic_search_count,
    flat_sha256,
    load_budget,
)
from ncalive_brain.microcircuit.pool_context import WRAPPER_PATH, make_spawn_context
from ncalive_brain.microcircuit.provenance import (
    _contains_forbidden,
    claim_scope_label,
    validate_manifest,
)


def test_make_spawn_context_uses_executable_taskpolicy_wrapper():
    import multiprocessing.spawn as mps

    ctx = make_spawn_context()
    assert hasattr(ctx, "Pool")
    assert os.path.abspath(os.fsdecode(mps.get_executable())) == os.path.abspath(str(WRAPPER_PATH))
    assert WRAPPER_PATH.exists() and os.access(WRAPPER_PATH, os.X_OK)
    txt = WRAPPER_PATH.read_text(encoding="utf-8")
    assert "taskpolicy -a" in txt and "NC_TASKPOLICY_WRAPPER_HIT=1" in txt and ".venv/bin/python" in txt


def test_budget_cap_and_frozen_hash_self_consistency():
    doc = load_budget(ROOT / "docs/data/mc_e_diagnostic_budget.json")
    assert diagnostic_search_count(doc) <= int(doc["cap"]) <= 20
    strict_groups = {"edge_strength", "pre_event", "post_event", "edge_latent", "mod_env"}
    logged = [r for r in doc["runs"] if r.get("origin") == "logged_run"]
    assert len(logged) >= 6
    for r in logged:
        assert set(r["input_diet_groups"]) == strict_groups, f"non-strict input diet in E-strict budget entry {r['entry_id']}"
        assert isinstance(r.get("snapshot_sha256"), str) and len(r["snapshot_sha256"]) == 64
        assert isinstance(r.get("attempts"), list) and len(r["attempts"]) >= 1
    if doc.get("frozen_primary_sha256") is not None:
        assert len(doc["frozen_primary_sha256"]) == 64
        assert doc.get("frozen_primary_flat") is not None
        assert flat_sha256(doc["frozen_primary_flat"]) == doc["frozen_primary_sha256"]


def test_committed_manifests_validate_and_no_forbidden_substrings():
    for p_name in ("docs/data/mc_d1_wave1_screen.json", "docs/data/mc_d1_wave2_screen.json", "docs/data/mc_r4_cem_results.json"):
        p = ROOT / p_name
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        mans = []
        if isinstance(obj.get("manifest"), dict):
            mans.append(obj["manifest"])
        if isinstance(obj.get("manifests"), list):
            mans.extend(m for m in obj["manifests"] if isinstance(m, dict) and "arm" in m)
        if isinstance(obj.get("per_config"), list):
            for c in obj["per_config"]:
                if isinstance(c.get("manifest"), dict):
                    mans.append(c["manifest"])
        for m in mans:
            assert _contains_forbidden(m) is None
            validate_manifest(m)


def test_claim_scope_labels_include_required_caveats():
    assert "NOT a clean causal perturbation" in claim_scope_label("out_of_condition_natural")
    assert "not biological necessity" in claim_scope_label("in_silico_model_reliance_only")
    assert "falsifiable hypothesis only" in claim_scope_label("unmatched_prediction")
