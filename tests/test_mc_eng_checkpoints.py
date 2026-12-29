"""Validate committed mc_eng_learned_checkpoints.json hashes, bitwise reconstruction, and signals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from ncalive_brain.checkpoint import load_checkpoint_file
from ncalive_brain.microcircuit import eng_archive, eng_func
from ncalive_brain.microcircuit.config import MicrocircuitConfig
from ncalive_brain.microcircuit.diagnostic_budget import validate_strict_e_cfg_dict
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.ladder import LadderTask, build_ladder_topology, probe_ladder_frozen_clone

ARCH_REL = "docs/data/mc_eng_learned_checkpoints.json"


def test_checkpoint_archive_hashes_and_bitwise_pt_match() -> None:
    doc = json.loads(Path(ARCH_REL).read_text(encoding="utf-8"))
    assert doc["is_scientific_result"] is False and doc["consumes_experimental_search_budget"] is False
    entries = doc["checkpoint_entries"]
    assert doc["n_checkpoints"] == len(entries) == 11

    func_entries = [e for e in entries if e["role"] == "ENG-FUNC"]
    sup_entries = [e for e in entries if e["role"] == "ENG-SUP"]
    assert len(func_entries) == 8 and len(sup_entries) == 3
    assert {e["dev_seed"] for e in func_entries} == set(range(3100, 3108))

    for e in entries:
        assert e["is_scientific_result"] is False
        rec_sd = eng_archive.reconstruct_rule_sd(e)  # verifies per-tensor and whole-model SHA-256
        p = Path(e["ckpt_path"])
        assert p.exists(), f"local .pt checkpoint missing: {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == e["ckpt_file_sha256"]
        ck = load_checkpoint_file(p, map_location="cpu")
        ref_sd = ck["f_theta_sd_for_life"] if e["role"] == "ENG-FUNC" else ck["best_sd"]
        for k, t_ref in ref_sd["model"].items():
            assert torch.equal(rec_sd["model"][k], t_ref), f"tensor {k} not bitwise equal to .pt in {e['label']}"

        # Model forward bitwise equality between archived weights and .pt weights on fixed input
        topo = build_ladder_topology("P0")
        cfg = MicrocircuitConfig.from_dict(e["config_dict"])
        e1 = MicrocircuitEngine(cfg, B=1, topology=topo)
        e2 = MicrocircuitEngine(cfg, B=1, topology=topo)
        e1.rule.load_state_dict(rec_sd)
        e2.rule.load_state_dict(ref_sd)
        e1.rule.set_frozen(True)
        e2.rule.set_frozen(True)
        x_in = torch.randn(32, e1.reg.n_edge_in, generator=torch.Generator().manual_seed(123))
        with torch.no_grad():
            assert torch.equal(e1.rule.model(x_in), e2.rule.model(x_in)), f"model forward mismatch in {e['label']}"

        if e["role"] == "ENG-FUNC":
            ts = e["training_signal"].lower()
            assert "teacher" not in ts and "distill" not in ts
            assert e["training_signal"] == eng_func.FUNC_TRAIN_SIGNAL
            validate_strict_e_cfg_dict(e["config_dict"])
            assert e["config_dict"]["params"]["edge_init_out_std"] == 0.02
            assert e["bptt_horizon_ms"] == 270.0 and e["episode_ms"] == 1080.0
            assert e["converged_stop"] is True
            mech = e["config_dict"]["mechanisms"]
            assert all(v is False for v in mech.values())
            assert not (set(range(7000, 7008)) & {e["dev_seed"]})
        else:
            assert e["mechanism_origin"] == "distilled_from_teacher"
            assert "supervised" in e["training_signal"].lower()

    # At least 2 supervised checkpoints pass both EG-1 and EG-2 individually (>=2/3 of 3)
    assert sum(1 for e in sup_entries if e["eg1_pass_individual"] and e["eg2_pass_individual"]) >= 2


def test_reconstructed_eng_func_checkpoint_matches_probe_of_pt() -> None:
    doc = json.loads(Path(ARCH_REL).read_text(encoding="utf-8"))
    e = next(x for x in doc["checkpoint_entries"] if x["role"] == "ENG-FUNC")
    rec_sd = eng_archive.reconstruct_rule_sd(e)
    ck = load_checkpoint_file(e["ckpt_path"], map_location="cpu")

    topo = build_ladder_topology("P0")
    cfg = MicrocircuitConfig.from_dict(e["config_dict"])
    outs = []
    for rule_sd in (rec_sd, ck["f_theta_sd_for_life"]):
        eng_e = MicrocircuitEngine(cfg, B=1, topology=topo)
        eng_e.set_task(LadderTask(cfg.task, float(cfg.plant.dt_ms), "P0", topo.positions, torch.tensor(topo.phenotype_cell["is_exc"])))
        eng_e.load_state_dict(ck["life_init_engine_sd"])
        eng_e.rule.load_state_dict(rule_sd)
        eng_e.rule.set_frozen(True)
        p = probe_ladder_frozen_clone(eng_e, 6, stream_seed=777)
        outs.append((p["q_ro"]["c_plus_mean_hz"], p["q_ro"]["c_minus_mean_hz"], p["q_ro"]["diff_hz"]))
    assert outs[0] == outs[1]
