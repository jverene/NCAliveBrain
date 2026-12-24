from __future__ import annotations

import json
import subprocess
from pathlib import Path

from ncalive_brain.microcircuit.diagnostic_budget import diagnostic_search_count, load_budget, register_e_strict_runs_batch
from ncalive_brain.microcircuit.provenance import _contains_forbidden
from ncalive_brain.microcircuit.r4_protocol import R4_PARAM_BOUNDS

ROOT = Path(__file__).resolve().parent.parent


def test_prereg_content_and_committed_head_blob():
    import shutil
    import sys
    import tempfile
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_mc_r4_calibration as r4

    pr = json.loads((ROOT / "docs" / "data" / "mc_r4_targets_prereg.json").read_text())
    assert pr["record_type"] == "pre_registration_mc_r4_calibration"
    assert pr["cem"]["n_starts"] == 5
    assert len(pr["cem"]["initial_theta"]) == 5
    for th in pr["cem"]["initial_theta"]:
        for k, v in th.items():
            lo, hi = R4_PARAM_BOUNDS[k]
            assert lo <= v <= hi
    assert {k: tuple(v) for k, v in pr["parameter_bounds"].items()} == {k: tuple(v) for k, v in R4_PARAM_BOUNDS.items()}

    r = pr["real_reference_primary"]
    assert r["missing_cal_conditions"] == []
    assert r["missing_heldout_conditions"] == {}
    assert set(r["heldout_by_tf"].keys()) == {"1.0", "4.0", "8.0", "15.0"}
    for i in range(len(r["fit_scales_vec"])):
        assert abs(r["fit_scales_vec"][i] - max(r["target_bootstrap_sd_vec"][i], r["scales_floors"][i])) < 1e-12
    assert len(pr["nwb_files"]) == 3
    for m in pr["nwb_files"]:
        assert len(m["sha256"]) == 64
        assert m["download_url"].startswith("https://api.brain-map.org/api/v2/well_known_file_download/")
        assert m["indicator"] == "GCaMP6f" and m["location"] == "VISp"
        assert m["n_rois"] >= 150
    assert _contains_forbidden(pr) is None

    # Head-blob verification enforced once prereg is tracked in git (true after commit)
    rel = "docs/data/mc_r4_targets_prereg.json"
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True, check=False).returncode == 0
    if tracked:
        info = r4.verify_prereg_committed(ROOT / rel, ROOT)
        assert info["matches_head_blob"] is True


def test_budget_wave2_amendment_preserves_original_and_validates(tmp_path: Path):
    import shutil
    sys_path_added = str(ROOT / "scripts")
    import sys
    if sys_path_added not in sys.path:
        sys.path.insert(0, sys_path_added)
    import run_mc_d1_wave_screen as ws

    bdoc = load_budget(ROOT / "docs" / "data" / "mc_e_diagnostic_budget.json")
    assert "wave2_amended_effective" in bdoc and len(bdoc["wave2_amended_effective"]) == 2
    assert "wave2_optional_if_zero_wave1_screen_positive" in bdoc["allocation_plan"]
    assert len(bdoc["allocation_plan"]["wave2_optional_if_zero_wave1_screen_positive"]) == 2
    assert diagnostic_search_count(bdoc) <= 20

    ladder = json.loads((ROOT / "docs" / "data" / "mc_d1_ladder.json").read_text())
    jobs_w2, specs_w2 = ws.build_wave_jobs(bdoc["wave2_amended_effective"], ladder, tmp_path / "w2")
    assert len(jobs_w2) == 2 and jobs_w2[0]["seed"] in (105, 106)

    tmp_b = tmp_path / "b.json"
    shutil.copyfile(ROOT / "docs" / "data" / "mc_e_diagnostic_budget.json", tmp_b)
    doc = load_budget(tmp_b)
    doc["runs"] = [r for r in doc["runs"] if r.get("origin") == "historical_or_conservative_reserve"]
    tmp_b.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
    _, specs_w1 = ws.build_wave_jobs(bdoc["allocation_plan"]["wave1_screen"], ladder, tmp_path / "w1")
    register_e_strict_runs_batch(tmp_b, specs_w1)
    register_e_strict_runs_batch(tmp_b, specs_w2)
    assert diagnostic_search_count(load_budget(tmp_b)) == 12


def test_measured_static_connectivity_and_cave_access_artifacts():
    cs = json.loads((ROOT / "docs" / "data" / "mc_microns_static_summary.json").read_text())
    assert cs["degree_table_full_v661"]["n_rows_total"] == 4112409
    ej = cs["baylor_coarse_v661_ei_join"]
    assert ej["n_excitatory_joined"] == 48899 and ej["n_inhibitory_joined"] == 5765
    assert ej["inhibitory_to_excitatory_mean_n_input_ratio"] > 1.0
    rng = cs["synapse_stratified_range_sample"]
    assert rng["n_valid_synapses_parsed"] == 141193
    assert all(int(r["start"]) == 0 for r in rng["per_range_parse"])
    assert cs["provenance"]["range_request_manifest"]["dropped_nonzero_offset_ranges_info"]["count"] == 15

    cave = json.loads((ROOT / "docs" / "data" / "mc_microns_cave_access_record.json").read_text())
    assert cave["official_caveclient_probe"]["exception_type"] == "AuthException"
    assert cave["official_caveclient_probe"]["private_token_files_read"] is False

    ac = json.loads((ROOT / "docs" / "data" / "mc_allen_connectivity_rma_summary.json").read_text())
    assert ac["n_rows_returned_total"] == 21133 and ac["n_non_injection_rows"] == 19148
    assert ac["n_distinct_section_data_sets_non_injection"] == 6383
    assert ac["biological_claim_ceiling"] == "algorithmic_level_only"

    dp = json.loads((ROOT / "docs" / "data" / "microns_published_reference_ding2025.json").read_text())
    assert dp["pmcid"] == "PMC11981947"
    assert abs(dp["fig2h_synapse_cleft_size_vs_signal_correlation"]["r"] - 0.032) < 1e-12
    for obj in (cs, cave, ac, dp):
        assert _contains_forbidden(obj) is None
