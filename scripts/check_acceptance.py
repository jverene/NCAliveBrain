#!/usr/bin/env python3
"""Verify milestone acceptance criteria (PRD §15) and write a review report.

Checks:
- M0, M1, M2: runs the targeted CPU pytest suites and direct invariant checks
  (off-lattice sparse reproducible scaffold, propagation only over synapses, pause/
  checkpoint persistence, stimulation response, rewiring causes and bounds, plasticity
  toggles, plastic vs frozen controls, inspection).
- M3-M6: evaluates PRD §15 acceptance conditions against persisted experiment manifests
  produced by `scripts/run_experiments.py` in `results/experiments/`.

Writes `docs/data/acceptance_summary.json` and prints PASS/FAIL per criterion. Exits
non-zero if any criterion fails.

Usage:
  .venv/bin/python scripts/check_acceptance.py [--skip-browser]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncalive_brain.config import apply_overrides, load_config
from ncalive_brain.geometry import BrainVolume
from ncalive_brain.runtime import BrainRuntime

PY = sys.executable


def run_pytest(files: list[str]) -> tuple[bool, str]:
    t0 = time.time()
    p = subprocess.run(
        [PY, "-m", "pytest", *files, "-q"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
    )
    dt = time.time() - t0
    lines = (p.stdout + "\n" + p.stderr).strip().splitlines()
    tail = next((ln for ln in reversed(lines) if "passed" in ln or "failed" in ln), lines[-1] if lines else "")
    return p.returncode == 0, f"{tail} ({dt:.1f}s)"


def load_manifests(m: str) -> list[dict]:
    d = ROOT / "results" / "experiments" / m
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*_manifest.json")):
        try:
            x = json.loads(p.read_text())
            if x.get("complete"):
                out.append(x)
        except Exception:
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-browser", action="store_true")
    args = ap.parse_args()

    checks: list[dict] = []

    def add(milestone: str, criterion: str, passed: bool, evidence: str) -> None:
        checks.append({"milestone": milestone, "criterion": criterion, "passed": bool(passed), "evidence": evidence})
        print(f"[{'PASS' if passed else 'FAIL'}] {milestone}: {criterion} — {evidence}", flush=True)

    # ---------------- M0 ----------------
    ok, info = run_pytest(["tests/test_geometry.py", "tests/test_spatial_index.py", "tests/test_scaffold.py", "tests/test_config.py"])
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    rt_a = BrainRuntime(cfg)
    rt_b = BrainRuntime(cfg)
    pos = rt_a.state.cells.position[: rt_a.n_allocated]
    off_lattice = float((pos - pos.round()).abs().min().item()) > 1e-4
    frac_off = float(((pos - pos.round()).abs() > 1e-4).float().mean().item())
    inside = bool(BrainVolume(cfg.geometry.volume).contains_np(pos.numpy()).all())
    same = bool(
        torch.equal(rt_a.state.cells.position, rt_b.state.cells.position)
        and torch.equal(rt_a.state.synapses.source, rt_b.state.synapses.source)
        and torch.equal(rt_a.state.synapses.weight, rt_b.state.synapses.weight)
    )
    # Verify no dense node-by-node tensor: any 2D state tensor has one small channel dimension, not N x N
    dense_abuse = False
    n_alloc = rt_a.n_allocated
    for t in (rt_a.state.cells.hidden, rt_a.state.cells.input_bias, rt_a.state.cells.development_signal):
        if t.shape[0] == t.shape[1] and t.shape[1] >= n_alloc:
            dense_abuse = True
    # also verify max synapse count sparse (well below n^2)
    n2 = n_alloc * n_alloc
    sparse_ok = len(rt_a.state.synapses) < 0.05 * n2
    add("M0", "CPU smoke geometry/spatial/scaffold tests pass", ok, info)
    add("M0", "Cells off-lattice continuous positions inside outer volume", frac_off > 0.99 and inside, f"fraction non-integer={frac_off:.4f}, all inside={inside}")
    add("M0", "Same config and seed reproduce scaffold bitwise", same, f"positions/synapses equal across two seeds-built runtimes: {same}")
    add("M0", "No dense NxN node-pair structures (sparse graphs only)", (not dense_abuse) and sparse_ok, f"synapses={len(rt_a.state.synapses)} vs N^2={n2} ({100*len(rt_a.state.synapses)/n2:.1f}%)")

    # ---------------- M1 ----------------
    ok, info = run_pytest(["tests/test_activity.py", "tests/test_persistence.py", "tests/test_checkpoint.py"])
    add("M1", "Activity propagates only over synapses, delay exact, pause & persistence tests pass", ok, info)
    # Checkpoint/resume preserves lifetime + stimulation measurable (direct runtime check)
    rt = BrainRuntime({"geometry": {"num_cells": 250}, "task": {"name": "delayed_xor"}, "plasticity": {"enabled": False}, "structural": {"enabled": False}, "activity": {"noise_std": 0.0}})
    rt.step(30)
    a0 = float(rt.state.cells.activation[1:5].mean())
    rt.apply_command({"type": "stimulate", "cell_ids": [1, 2, 3, 4], "value": 4.0, "duration": 10})
    rt.step(5)
    a1 = float(rt.state.cells.activation[1:5].mean())
    ck_tmp = ROOT / "results" / "_accept_tmp.pt"
    ck_tmp.parent.mkdir(parents=True, exist_ok=True)
    rt.save_checkpoint(ck_tmp, emit_event=False)
    st_after_save = rt.lifetime_step
    rt.step(10)
    step_after10 = rt.lifetime_step
    rt.apply_command({"type": "resume_checkpoint", "path": str(ck_tmp)})
    resumed_step_ok = rt.lifetime_step == st_after_save
    rt.step(10)
    cont_ok = rt.lifetime_step == step_after10
    ck_tmp.unlink(missing_ok=True)
    add("M1", "Stimulation produces measurable response and checkpoint/resume preserves lifetime", (a1 > a0 + 0.3) and resumed_step_ok and cont_ok, f"target mean act {a0:.4f} -> {a1:.4f}; resumed step {rt.lifetime_step - 10} (saved {st_after_save}), continued to {rt.lifetime_step}")

    # ---------------- M2 ----------------
    ok, info = run_pytest(["tests/test_plasticity.py", "tests/test_structural.py", "tests/test_runtime.py"])
    add("M2", "Weight plasticity and structural rewiring tests pass (bounds, reasons, toggles)", ok, info)
    rt_p = BrainRuntime(load_config(ROOT / "configs" / "smoke.yaml"))
    rt_p.step(300)
    evs = rt_p.events.query(limit=10000)
    rew_evs = [e for e in evs if e["type"] in ("synapse_creation", "synapse_pruning")]
    all_step_cause = all(isinstance(e["step"], int) and bool(e["cause"]) and bool(e["type"]) for e in evs)
    rew_bounded = True
    try:
        rt_p.state.validate(rt_p.cfg)
    except AssertionError:
        rew_bounded = False
    c_created = rt_p.events.type_counts.get("synapse_creation", 0)
    c_pruned = rt_p.events.type_counts.get("synapse_pruning", 0)
    add("M2", "Creation and pruning visible and logged; every event has cause and lifetime step", len(rew_evs) > 0 and c_created > 0 and c_pruned > 0 and all_step_cause, f"creation events={c_created}, pruning events={c_pruned}, all events have step/type/cause={all_step_cause}")
    add("M2", "Rewiring remains bounded under resource budgets", rew_bounded and len(rt_p.state.synapses) <= rt_p.cfg.budgets.max_synapses, f"synapses={len(rt_p.state.synapses)} / max={rt_p.cfg.budgets.max_synapses}, validate()={rew_bounded}")

    # Plastic vs frozen control divergence and exact toggle disable
    base_cfg = load_config(ROOT / "configs" / "smoke.yaml").to_dict()
    cfg_pl = apply_overrides(load_config(ROOT / "configs" / "smoke.yaml"), {}).to_dict()
    cfg_pl["seed"] = 77
    cfg_frz = apply_overrides(BrainConfig.from_dict(cfg_pl), {"plasticity": {"enabled": False}, "structural": {"enabled": False}}).to_dict()
    a_rt = BrainRuntime(cfg_pl)
    b_rt = BrainRuntime(cfg_frz)
    w0 = a_rt.state.synapses.weight.clone()
    a_rt.step(150)
    b_rt.step(150)
    diverged = not torch.equal(a_rt.state.synapses.weight, b_rt.state.synapses.weight)
    # Toggle off in A now -> subsequent updates frozen
    a_rt.apply_command({"type": "set_plasticity", "enabled": False})
    a_rt.apply_command({"type": "set_structural_plasticity", "enabled": False})
    wa1 = a_rt.state.synapses.weight.clone()
    ea1 = a_rt.state.synapses.eligibility.clone()
    s1 = a_rt.state.synapses.source.clone()
    a_rt.step(60)
    disabled_ok = torch.equal(a_rt.state.synapses.weight, wa1) and torch.equal(a_rt.state.synapses.eligibility, ea1) and torch.equal(a_rt.state.synapses.source, s1)
    cd = a_rt.cell_details(0)
    pw = a_rt.pathways(0, mode="both", max_depth=2)
    insp_ok = "hidden" in cd and len(cd["hidden"]) == 16 and 0 in pw["nodes"]
    add("M2", "Plastic and frozen controls diverge; disabling plasticity disables documented updates; cell/pathway inspection works", diverged and disabled_ok and insp_ok, f"plastic vs frozen weights diverged={diverged}, frozen invariance after toggles off={disabled_ok}, inspector/pathways ok={insp_ok}")

    # ---------------- Browser E2E (M0/M1/M2 UI acceptance) ----------------
    if not args.skip_browser:
        t0 = time.time()
        p = subprocess.run([PY, "scripts/verify_viewer_e2e.py", "--screenshot", str(ROOT / "results" / "viewer_e2e_acceptance.png")], cwd=str(ROOT), capture_output=True, text=True, timeout=240)
        out = p.stdout + p.stderr
        passed_e2e = p.returncode == 0 and "15/15 checks passed" in out
        summary_line = next((ln for ln in out.splitlines() if "Viewer E2E summary:" in ln), f"exit={p.returncode}")
        add("M0-M2", "Interactive 3D viewer E2E (rendering, controls, selection/inspector, pathways, events, lesions) passes", passed_e2e, f"{summary_line} ({time.time()-t0:.1f}s)")

    # ---------------- M3 ----------------
    m3 = load_manifests("m3")
    if m3:
        lr = [r for r in m3 if r["condition"] == "learning"]
        nl = [r for r in m3 if r["condition"] == "no_learning"]
        er = [r for r in m3 if r["condition"] == "episodic_reset"]
        seeds_lr = sorted({r["seed"] for r in lr})
        m_lr = sum(r["common_probe_seed_777_acc"] for r in lr) / len(lr)
        m_nl = sum(r["common_probe_seed_777_acc"] for r in nl) / len(nl) if nl else 0.0
        lr_map = {r["seed"]: r["common_probe_seed_777_acc"] for r in lr}
        nl_map = {r["seed"]: r["common_probe_seed_777_acc"] for r in nl}
        common_s = sorted(set(lr_map) & set(nl_map))
        diffs = [lr_map[s] - nl_map[s] for s in common_s]
        wins = sum(1 for d in diffs if d > 0)
        no_resets = all(r["episodic_reset_events"] == 0 and r["lifetime_step"] == r["steps_requested"] and r["task_episode_index"] >= 2 for r in lr)
        add("M3", "Performance improves above chance through runtime experience (frozen clone held-out probe)", m_lr > 0.5 + 0.15 and sum(diffs) / max(1, len(diffs)) > 0.1 and wins >= math.ceil(0.7 * max(1, len(common_s))), f"learning frozen probe mean={m_lr:.4f} (chance 0.5), no-learning mean={m_nl:.4f}, paired mean diff={sum(diffs)/max(1,len(diffs)):+.4f}, wins {wins}/{len(common_s)}")
        add("M3", "Canonical brain is not reset between environmental episodes", no_resets and bool(lr), f"all learning runs had 0 episodic resets, lifetime_step == steps run, episodes completed >= 2: {no_resets} (runs={len(lr)})")
        add("M3", "No-learning and episodic-reset controls can be run and are logged", len(nl) >= 3 and len(er) >= 3, f"no_learning runs={len(nl)}, episodic_reset runs={len(er)}")
        add("M3", "Results logged across multiple seeds with persisted manifests", len(seeds_lr) >= 3 and len(lr) == len(seeds_lr), f"seeds={seeds_lr}, manifest files in results/experiments/m3")
    else:
        add("M3", "Experiment manifests present", False, "No m3 manifests found — run scripts/run_experiments.py --milestone m3 first")

    # ---------------- M4 ----------------
    m4 = load_manifests("m4")
    if m4:
        rem_ok = all(r["plastic_arm"]["lost_synapses"] > 0 and r["plastic_arm"]["lost_synapses"] == r["frozen_control_arm"]["lost_synapses"] for r in m4)
        frozen_const = all(max(r["frozen_control_arm"]["synapse_counts_at_probes"]) == min(r["frozen_control_arm"]["synapse_counts_at_probes"]) for r in m4)
        steps_mono = all(r["plastic_arm"]["lifetime_step_end"] == r["pre_lifetime_step"] + r["post_steps"] for r in m4)
        # Cells never restored: alive count after lesion unchanged in mature mode
        alive_not_restored = all(r["cell_ablation_check"]["alive_after_1000_steps"] == r["cell_ablation_check"]["alive_immediately_after"] for r in m4)
        anat_func_sep = all(("anatomical_cell_regrowth" in (r["plastic_arm"]["tracker_case"].get("anatomical") or {})) and ("immediate_functional_deficit" in r["plastic_arm"]["tracker_case"]) for r in m4)
        add("M4", "Lesion produces expected structural removal (and frozen control cannot regrow)", rem_ok and frozen_const, f"lost synapses > 0 identical across arms={rem_ok}; frozen arm edge count constant after lesion={frozen_const} (losses e.g. {[r['plastic_arm']['lost_synapses'] for r in m4]})")
        pos_static = all(r["cell_ablation_check"]["positions_all_slots_unchanged"] for r in m4)
        add("M4", "System never restores pre-lesion checkpoint automatically (same lifetime continues, dead stay dead)", steps_mono and alive_not_restored and pos_static, f"lifetime step monotonic={steps_mono}, alive cells after ablation never restored={alive_not_restored}, all cell positions unchanged={pos_static}")
        add("M4", "Anatomical regrowth and functional recovery reported separately with plasticity-disabled controls", anat_func_sep and len(m4) >= 2, f"paired seeds={len(m4)}, separate anatomical/synaptic regrowth & Jaccard vs functional deficit/recovery fields present={anat_func_sep}")
    else:
        add("M4", "Experiment manifests present", False, "No m4 manifests found")

    # ---------------- M5 ----------------
    m5 = load_manifests("m5")
    if m5:
        in_bounds = all(r["containment_passed"] == r["containment_checks"] and r["containment_checks"] > 0 for r in m5)
        viable_bounded = all(r["matured"] and r["max_alive_seen"] <= r["target_cells"] and r["max_alloc_seen"] <= r["max_cells_budget"] and r["alive_at_mature"] > 0 for r in m5)
        cont_ok = all(r["positions_frozen_after_maturation"] and r["n_allocated_unchanged_after_maturation"] and r["synapses_at_mature"] > 0 and r["boundary_continuity"].get("weight_correlation_on_shared_edges", 0) > 0.8 and r["lifetime_step_after_mature_learning"] == r["matured_lifetime_step"] + r["total_mature_learning_steps"] for r in m5)
        add("M5", "Growth remains inside configured outer boundary on every check", in_bounds, f"{sum(r['containment_passed'] for r in m5)}/{sum(r['containment_checks'] for r in m5)} position checks inside volume")
        add("M5", "Development reaches viable population without unbounded expansion", viable_bounded and len(m5) >= 2, f"matured populations={[r['alive_at_mature'] for r in m5]} (targets {[r['target_cells'] for r in m5]}), max_cells budget respected")
        add("M5", "Mature runtime continues from developed state without reinitialization", cont_ok and len(m5) >= 2, f"positions/count frozen, weight corr across boundary={ [r['boundary_continuity'].get('weight_correlation_on_shared_edges') for r in m5] }, lifetime clocks continued to {[r['lifetime_step_after_mature_learning'] for r in m5]}")
    else:
        add("M5", "Experiment manifests present", False, "No m5 manifests found")

    # ---------------- M6 ----------------
    m6 = load_manifests("m6")
    if m6:
        mod_ok = all(r["regional_rule_modulation_mean_pairwise_l2"] > 1e-3 for r in m6)
        proj_ok = all(r["forbidden_among_surviving_rewired_created"] == 0 and r["forbidden_0_7_final_count"] == 0 and r["forbidden_1_6_final_count"] == 0 for r in m6)
        an_ok = all(len(r["regional_activity"]) == len(r["config"]["geometry"]["region_names"]) and len(r["pair_counts_final"]) == len(r["config"]["geometry"]["region_names"]) ** 2 and r["surviving_rewired_created_edges"] > 0 for r in m6)
        add("M6", "Shared update rule with regional modulation", mod_ok and len(m6) >= 1, f"mean pairwise L2 distance of rule targets across regions={[r['regional_rule_modulation_mean_pairwise_l2'] for r in m6]}")
        add("M6", "Region-to-region projection controls enforced", proj_ok and len(m6) >= 1, f"forbidden cross-region pairs have 0 initial and 0 surviving created synapses={proj_ok} (corr proj weight vs created count={[r['corr_projection_weight_vs_created_count'] for r in m6]})")
        add("M6", "Regional activity and connectivity analysis produced", an_ok and len(m6) >= 1, f"regional activity vectors and R x R region-pair matrices present; rewiring occurred={an_ok}")
    else:
        add("M6", "Experiment manifests present", False, "No m6 manifests found")

    passed_n = sum(1 for c in checks if c["passed"])
    failed_n = len(checks) - passed_n
    out_json = {
        "total_checks": len(checks),
        "passed": passed_n,
        "failed": failed_n,
        "all_passed": failed_n == 0,
        "checks": checks,
    }
    out_path = ROOT / "docs" / "data" / "acceptance_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print(f"\nACCEPTANCE SUMMARY: {passed_n}/{len(checks)} checks passed -> {out_path}", flush=True)
    return 0 if failed_n == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
