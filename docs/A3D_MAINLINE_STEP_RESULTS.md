# A3D Mainline Program — Measured Step Results

All numbers in this document are read directly from committed measured JSONs under `docs/data/mc_a3d_*.json`. Canonical A/B/C label: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*. Arm A is mechanistic (`mechanistic_teacher`, `training_signal = none_mechanistic_local_equations`, zero `f_theta` parameters, `bptt_horizon_ms = 0`), never emergent plasticity; E experiments and E meta-training runs are `0` across this mainline track.

## Step 1 — A reference regression certification and 3D local-rule bridge

- Mechanical Step 1 advance gate: **`True`** (`gate_checks` all `True`).
- Source summary JSON: `docs/data/mc_a3d_step1_a_reference.json` (prerun deterministic lock `docs/data/mc_a3d_step1_prerun.json`, `prerun_spec_sha256 = 4e29a050dbb0bac2094587345ec654fdc436bd568abd435f408a29ba6994bfd2`).
- Pool run provenance: `9684e284f41bb141946294f74b18f0296e651b23` clean commit, `git_head_start == git_head_end` (`9684e28`), measured Pool wall `679.21 s` on `Pool(4)` `make_spawn_context()` workers. All 37 worker jobs completed with `0` worker exceptions.
- Two post-Pool aggregation-only key/exclusion mismatches occurred after simulations finished (`bridge_3d` outer seed lookup and R5 manifest `code_version`/`created_wall_time` metadata in per-seed diff exclusion set). Both failed aggregation summaries are preserved verbatim (`mc_a3d_step1_a_reference_attempt1_aggregation_key_bug.json`, `mc_a3d_step1_a_reference_attempt2_manifest_meta_exclusion_bug.json`); final summary was assembled from persisted raw worker JSONL with **zero re-simulation** via `--part assemble` (documented in `pool_run_provenance` and `aggregation_code_version`).
- Scope of reproduction: committed reference seeds `61–66` (ladder P0/P1 gates) and `1–6` (R5 continual A) were re-run **only** to reproduce already-published A measurements with `0` mismatches. Zero E runs were executed; fresh A3D calib (`1000101–1000103`), official gate (`1000201–1000206`), and life (`1000301–1000306`) seeds were never used in Step 1 reference cases.
- Shared aggregator field note: `l1_summary_recomputed.emergent_reward_gated_credit_assignment_supported` is the inherited group life-control boolean on mechanistic A, **never** an emergence claim (D54).

### P0 immediate reward (`delay = 0`, 1 synapse `N=2`) — official gate seeds `61–66` (`n = 6`) exact reproduction

- L0 mean `ro_bins_all` target acc `1.0000` (committed `1.0000`), min CI95 low `0.999992`, `l0_records` mismatches `0`.
- A per-seed `life_arms` mismatches across all 4 modes and all fields (incl. `s_ampa` vectors, probes, ridge): **`0`**; recomputed group `l1_summary` mismatches: **`0`**.
- `no_learning` and `zero_modulator` `s_ampa` bitwise unchanged on all seeds (`True` / `True`); continuous life tick exact no-reset (`True`); mid-life checkpoint/resume bitwise all seeds (`True`); deterministic life-init regeneration hash match all seeds (`True`).
- A `cont - no_learning` `q_ro` gain on `777` = **`53.3333 Hz`** (one-sided perm `p = 0.015625`), `ind` = `53.3333 Hz`, `n_5part = 6/6`, `low_convergence_label = None`.

| Life arm | Probe `q_ro` diff 777 Hz (mean ± sd) | Probe `q_ro` diff ind Hz | `s_ampa` end mean | Probe mean E rate Hz | Ridge target acc `ro_bins_all` 777 | Claim scope |
|---|---|---|---:|---:|---:|---|
| contingent | 93.3333 ± 20.6559 | 93.3333 | 1.465046 | 24.861 | 1.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| no_learning | 40.0000 ± 0.0000 | 40.0000 | 1.000000 | 21.111 | 1.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| shuffled_M_env | 28.7719 ± 17.8472 | 29.5238 | 0.927012 | 20.463 | 1.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| zero_modulator | 40.0000 ± 0.0000 | 40.0000 | 1.000000 | 21.111 | 1.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### P1 delayed reward (`reward_delay_ms = 45`, 1 synapse `N=2`) — official gate seeds `61–66` (`n = 6`) exact reproduction

- L0 mean `ro_bins_all` target acc `1.0000` (committed `1.0000`), min CI95 low `0.999992`, `l0_records` mismatches `0`.
- A per-seed `life_arms` mismatches across all 4 modes and all fields (incl. `s_ampa` vectors, probes, ridge): **`0`**; recomputed group `l1_summary` mismatches: **`0`**.
- `no_learning` and `zero_modulator` `s_ampa` bitwise unchanged on all seeds (`True` / `True`); continuous life tick exact no-reset (`True`); mid-life checkpoint/resume bitwise all seeds (`True`); deterministic life-init regeneration hash match all seeds (`True`).
- A `cont - no_learning` `q_ro` gain on `777` = **`53.3333 Hz`** (one-sided perm `p = 0.015625`), `ind` = `53.3333 Hz`, `n_5part = 6/6`, `low_convergence_label = None`.

| Life arm | Probe `q_ro` diff 777 Hz (mean ± sd) | Probe `q_ro` diff ind Hz | `s_ampa` end mean | Probe mean E rate Hz | Ridge target acc `ro_bins_all` 777 | Claim scope |
|---|---|---|---:|---:|---:|---|
| contingent | 93.3333 ± 20.6559 | 93.3333 | 1.516552 | 14.115 | 1.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| no_learning | 40.0000 ± 0.0000 | 40.0000 | 1.000000 | 11.875 | 1.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| shuffled_M_env | 20.0000 ± 21.9089 | 20.0000 | 0.919504 | 11.133 | 1.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| zero_modulator | 40.0000 ± 0.0000 | 40.0000 | 1.000000 | 11.875 | 1.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### R5 non-reset block-reversal continual learning (`A`, seeds `1–6`, `n = 6`) exact reproduction

| Metric | Recomputed A value | Committed reference match | Claim scope |
|---|---|---|---|
| Late congruent ON mean (Hz) | 1.070602 | exact (`0` aggregate mismatches) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Late congruent OFF mean (Hz) | -0.081983 | exact | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Paired late ON−OFF diff mean ± sd (Hz) | 1.152585 ± 0.533257 | exact | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Paired one-sided perm `p` | 0.015625 | exact | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Pre-registered continual support flag | `True` | exact | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Per-seed non-wall physical field mismatches (`n=6`) | `0` | 0 required and met | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Per-seed manifest scientific field mismatches (excl. code_version/time) | `0` | 0 required and met | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Mid-trial/mid-block checkpoint (`tick = 6123`) resume bitwise all 6 seeds | `True` | measured bitwise on CPU | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `plastic_off` (`no_learning`) `s_ampa` bitwise untouched all 6 seeds | `True` | exact | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### 3D multi-region small bridge (`N = 120`, `6` coarse regions, arm A via `LocalRuleInterface`)

- Rule class `MechanisticRule`, `rule_parameter_count = 0`, `K_latent = 0` (`latent_channel_count = 0`), all `mechanisms` flags `False`, `bptt_horizon_ms = 0`. `E = 1935` synapses (`~48%` of a dense `120 x 120` graph — sparse), non-integer position fraction `1.0`, delays `1..3` ticks (`ring_L = 32`, length-delay Pearson `r = 0.6930`), forbidden cross-region edges `0`, `dense_all_edge_passes = 0`.
- Subprocess clean import check (`ok = True`): after building and stepping the bridge organism, `meta`, `ladder`, `ladder_run`, `eng_func`, `of_func`, `of_task`, `diagnostic_budget`, `ladder_budget`, `fastapi`, and `ncalive_brain.server` were all **absent** from `sys.modules`.
- `M_env` non-plastic bitwise invariance: `True`.

| Bridge life arm | `s_ampa` delta mean | `s_ampa` n changed | `s_ampa` changed bitwise | Mean E rate Hz | Claim scope |
|---|---:|---:|---|---:|---|
| contingent | +0.157174 | 1557 | `True` | 12.507 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| no_learning | +0.000000 | 0 | `False` | 11.911 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| shuffled_M_env | -0.076905 | 1557 | `True` | 11.831 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| zero_modulator | +0.000000 | 0 | `False` | 11.911 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### Step 1 integrity and freeze verification

- 19 SHA-pinned code files, `AGENTS.md`, all pinned prior result/budget JSONs and OF ledger byte-identical; both append-only log prefixes and `UNIFIED_MICROCIRCUIT.md` prefix intact (`verify_repo_freezes.all_pins_ok = True`).
- Scientific budgets unchanged (`mc_e_diagnostic_budget.json` `12/20` search, `76` runs; `mc_ladder_budget.json` `42` runs, `0/20` search) and OF ledger unchanged (`20/20` completed pilot, `0` official).
- Manifests validated `31` (`0` errors), whole summary `_contains_forbidden` clean (`True`), `e_experiments_run = 0`, `e_meta_training_runs_executed = 0`, `budget_ledger_entries_added = 0`, `comparison_type = unmatched_prediction`, `biological_claim_ceiling = algorithmic_level_only`.

### Full combined pytest verification on clean Step 1 commit

Run on clean committed `4747dbcce8fae5ef74e9b69124ca98156a0ad62e` (`taskpolicy -a caffeinate -dimsu .venv/bin/python -u -m pytest -q -p no:warnings`, single sequential run, no concurrent pools): **exit code `0`, `319` tests passed** (`309` prior suite tests + `10` new Step 1 tests, `100%` progress dots, zero failures/errors; full wall `4m 31s`). Original A tests and all legacy tests pass unchanged.
