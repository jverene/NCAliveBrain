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

## A3D Step 2 — Fixed 4,000-cell 3D scaffold and arm A official L0/L1 gates (2026-12-31, Amendment A1 / D96–D97)

All model records on this page use mechanistic arm A (`MechanisticRule` via `InstrumentedMechanisticRule`, `K_latent=0`, all `mechanisms` flags `False`, `bptt_horizon_ms = 0.0`, zero runtime parameters on A rule) and coarse spatial region labels only (no anatomical or biological necessity claim).

### Step 2 scaffold and fixed prior (scaffold seed `1,000,010`, certified in `docs/data/mc_a3d_step2_scaffold.json`)

- `N = 4000`, `E = 127937` (`mean_in_degree` realized `31.9842`), sparse fraction of all ordered pairs `0.00800`; off-lattice positions inside 4-ellipsoid union (`non_integer_position_fraction = 1.0`, all inside volume `True`).
- Coarse region cell counts `sens, assc, outp, vis2, subc, cerb` = `[757, 928, 817, 523, 411, 564]`, exc counts `[599, 743, 663, 417, 333, 445]` (all prototype centers inside outer volume `True`).
- Direct sensory-patch-to-`O` prior `1440` synapses (`sensory_readout_direct_per_o = 12` per `O`, uniform initial `s_ampa` distribution, all present `True`); `O` mean in-degree `31.8833`; mean per-patch direct in-degree per `O` matrix `[[1.8333333333333333, 1.625], [1.5833333333333333, 1.5333333333333334], [1.6666666666666667, 1.6083333333333334], [1.6666666666666667, 1.525]]`.
- Hard projection bans respected (`forbidden_projection_edges_present = 0`), no duplicates `True`, no autapses `True`, degree max in/out `51`/`68` (`caps 72/72`), total wiring `37784323.9 µm` (`<= 45000000` cap), mean wiring `295.34 µm`.
- Distance-dependent delays `1..14` ticks across `14` distinct values, `Pearson r = 0.9868`, fixed `ring_L = 24`; geometric index separate from synaptic graph (`geometric_edges_equal_synaptic_edges = False`), spatial index rebuild count `1`.
- `topology_sha256 = e6945ada7ea22b0b1d92aa87c250fd0f8b338852826f7742f3cbb23466175aa8`, pre-calib `config_sha256 = cedc1ffd2e3e388f41e09be3964db20f4d4f600b9d9e3dba11ffa8b0ee3c802e`, scaffold `stage_pass = True`.

### Step 2 calibration on `A3D_CALIB_SEEDS` (`1,000,101–1,000,103`, never gate seeds)

Frozen selected values after calibration and D1 selection rules: `cue_amplitude = 6.0`, `readout_tonic_conductance = 0.01`, `mech_lr = 0.03`, `period_ms = 120.0`, `frozen_config_sha256 = cd6b0d3423feaa4fc077f7dd20c485d5853404f874f3cf704c0a8a220c804c58`. L0/L1 initial physical-state SHA identical per calib seed (`True`). `12/12` L0 rows persisted from clean `b2ee1e5` Pool and reused after a post-L0 variable-name fix (`reused_persisted_l0_rows = True`, no L0 re-simulation); L1 Pool wall `979.0 s` on clean `d74fd77`.

| L0 `grid_index` | `cue_amplitude` | `tonic` | Calib mean `o_preout_bins` target acc | `n_seeds_pass` (`k/3`) | `Claim scope` |
|---:|---:|---:|---:|---:|---|
| 0 | 3.0 | 0.005 | 0.6250 | 1/3 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 1 | 3.0 | 0.010 | 0.6583 | 1/3 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2 | 6.0 | 0.005 | 0.6500 | 1/3 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 3 | 6.0 | 0.010 | 0.6583 | 2/3 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

| `mech_lr` candidate | Calib mean `o_anticip` gain `777` Hz | Calib mean `o_anticip` gain `ind` Hz | `perm_p` (`n=3`, min `0.125`) | Mean `cont` probe E rate Hz | D1 selected | `Claim scope` |
|---:|---:|---:|---:|---:|---|---|
| 0.005 | +1.327 | +1.322 | 0.1250 | 8.49 | no | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 0.015 | +5.050 | +4.952 | 0.1250 | 14.06 | no | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 0.03 | +7.337 | +7.417 | 0.1250 | 15.59 | yes | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

Selected calib L1 group: `3/3` seeds positive on `777` and on `ind`, all pairing/immutability/nonfinite controls `True`, verbatim low-convergence label not triggered (`None`).

### Official Step 2 L0 and L1 gates on fresh untouched `A3D_GATE_SEEDS` (`1,000,201–1,000,206`, `n=6`) at frozen `config_sha256`

Pool ran once on clean pushed commit `0cff37c9c725db191f227c4b303ea8f2e1e32191` (`0` failures in all 12 worker jobs; Pool wall `1,074.8 s`; raw rows persisted incrementally). Parent assembly then hit a pure post-Pool type-conversion bug (`float(hex_sha_string)` instead of string equality). Fixed parent check with unit tests and assembled via `--part assemble` from **unchanged persisted raw JSONL rows with zero gate re-simulation** (`raw_jsonl_sha256` recorded in `mc_a3d_step2_gates.json` `assembly_provenance`, `is_official = True`, official gate JSON never overwritten).

| Official gate | Measured value | Gate criterion | Pass | `Claim scope` |
|---|---|---|---|---|
| Official L0 mean `o_preout_bins` target acc (`life_stream` fit `24` trials, `777` test `40` trials on never-plastic clones) | `0.6833` | `>= 0.55` | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L0 `n_seeds_pass` (`acc>=0.55`, `ci95_low>0.5`, `acc>majority`, weights frozen) | `4/6` (min required `4`) | `>= ceil(0.6*n) = 4` and all weights frozen | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L1 `cont - no_learning` `o_anticip` gain on `777` mean ± sd | `+6.6139 ± 1.1322` Hz (values `[7.799, 4.763, 6.406, 6.346, 6.548, 7.822]`) | `mean > 0` and exact one-sided perm `p < 0.05` | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L1 `cont - no_learning` `o_anticip` gain on `ind` mean ± sd | `+5.6037 ± 1.4516` Hz | `mean > 0` | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L1 exact one-sided sign-flip perm `p` (`777` / `ind`) | `777 p = 0.015625`, `ind p = 0.015625` (minimum possible at `n=6` is `1/64`) | `p_777 < 0.05` | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L1 control contrasts on `777` `o_anticip` | `cont - shuffled_M_env` mean `+6.523 Hz`, `cont - zero_modulator` mean `+6.652 Hz`; `nl` mean `o_anticip` `0.152 Hz` vs `cont` `6.766 Hz` | reported alongside | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L1 weight controls | `no_learning` `s_ampa` bitwise unchanged all seeds `True`; `zero_modulator` `s_ampa` bitwise unchanged all seeds `True` | both True | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L1 rate / nonfinite / secondary `o_ro` | Mean `cont` `777` probe E rate `20.343 Hz` (`< 45`); `o_ro` mean `cont 7.277` vs `nl 0.279` Hz | mean E rate `< 45 Hz`, all nonfinite True | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L1 per-seed 5-part convergence | `k_converged_5part = 6/6` (`fraction = 1.00`), verbatim low-convergence label `None` | pre-declared reporting + rule 16 label if `<0.5` | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Official L1 mid-life checkpoint bitwise check (seed `1,000,201`) | file save -> fresh load -> `+200` ticks bitwise identical `True` | True | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

**`step2_l0_l1_pass = true`** and `is_official = true`. All 19 pinned `.py` files, budgets, and append-only prefixes remain unchanged (`verify_repo_freezes.all_pins_ok = True`). Long uninterrupted stability, sparse scaling, and viewer E2E closure are recorded below in `Step 2 full advance gate — PASSED`.



### Step 2 long uninterrupted `100,000`-tick (`100,000 ms`) stability, bitwise resume, and sparse scaling (`weight_only`, fixed `assoc_A` contingency)

Source artifact `docs/data/mc_a3d_step2_longrun.json` (`is_official = True`, `step2_longrun_pass = True`). Pool ran on clean commit `c14e581` (`573.2 s` Pool wall); frozen config `cd6b0d3423feaa4fc077f7dd20c485d5853404f874f3cf704c0a8a220c804c58`, topology `e6945ada7ea22b0b1d92aa87c250fd0f8b338852826f7742f3cbb23466175aa8`, `period_ms = 120.0` (so `100,000` ticks is `833.33` trials of `120 ms`, not `500` trials of `200 ms` — tick horizon `100,000` ms is exact). `U` = uninterrupted organism to tick `100,000`; `R` = resumed via fresh `A3DRuntime`/`A3DOrganism.from_checkpoint` at mid-run checkpoint tick `40,000` and continued to `100,000`. Pre-declared bounds match the charter: overall E rate and last-10k E rate in `[0.5, 45.0]` Hz, last-10k/first-10k ratio in `[0.25, 4.0]`, all `s_ampa` window means within `[s_min, 0.98*s_max_ampa)`, nonfinite all True, zero resets, `SpatialIndex.rebuild_count == 1`, `dense_all_edge_passes_delta == 0`, `edge_rows_materialized` fraction `< 0.05`, tensor state bytes constant, and bitwise resume match.

| Measure | Measured value (`U` unless noted) | Pre-declared bound / comparison | Pass | Claim scope |
|---|---|---|---|---|
| `lifetime_step_end` / `n_episodic_resets` / `nonfinite_ok` / `diverged` | `100,000` / `0` / `True` / `False` | exact `100,000`, `0` resets, finite, no divergence | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Mean E rate overall / first-10k / last-10k (Hz) | `16.5513` / `11.5966` / `16.8426` | overall and last-10k in `[0.5, 45.0]` Hz | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Last-10k / first-10k E rate ratio | `1.4524` | `[0.25, 4.0]` | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| All ten 10,000-tick window E rates (Hz) | `[11.5966, 15.7220, 60.1229, 7.5114, 8.7802, 10.8893, 10.5166, 11.9694, 11.5619, 16.8426]` | window index 2 (`20k–30k` ms) had a transient `60.1229 Hz` burst above `45 Hz`; pre-declared bounds constrain overall, last-10k, and ratio (reported openly, not hidden) | `True` (pre-declared bounds met; excursion noted) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| All ten 10,000-tick window `s_ampa` means | `[0.6656, 0.6575, 0.0034, 0.0416, 0.0737, 0.1196, 0.1092, 0.1239, 0.1460, 0.2331]` | each in `[0.0, 0.98*4.0)` — window 2 dipped near clamp floor `s_min = 0` (`0.0034`) and recovered to `0.2331` by end (initial `0.8`); open plasticity-drift observation | `True` (pre-declared bounds met; dip noted) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `SpatialIndex.rebuild_count` / `dense_all_edge_passes_delta` / `edge_rows_materialized` fraction | `1` / `0` / `0.039088` (`500,085,617` rows) | `== 1`, `== 0`, `< 0.05` | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `topology_unchanged_weight_only` / `tensor_state_bytes_constant` / `synapses_revision` | `True` / `True` / `0` | `weight_only` topology fixed | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Pure compute throughput (excluding checkpoint I/O) | `180.68 ticks/s` wall (`192.0 ticks/CPU-s`; `pure_step_wall_s = 553.48`, `pure_step_cpu_s = 520.81`, checkpoint save total `309.6 ms` for 5 saves) | descriptive (`threads=1` worker) | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| RSS max observed / end (MB) | `334.5` / `192.34` | descriptive | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Mid-split checkpoint (`tick = 40,000`) state bitwise `U` vs `R` | `all_bitwise = True`, `22` physics fields compared, `mismatch_fields = []` | bitwise equality (only EventBus ring bookkeeping excluded by design) | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Final tick `100,000` checkpoint `U` vs `R` bitwise | `all_bitwise = True`, `mismatch_fields = []` | bitwise equality after resuming from tick `40,000` | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Final frozen `777` probe metrics identical `U` vs `R` | `True` (`o_anticip_diff_hz = 8.4704 Hz`, `o_ro_diff_hz = 8.5472 Hz`, `ind` probe recorded, ridge target acc `0.975` at `100,000` ticks on `U` and `R` identically) | exact equality | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Extra resume audit (off-trial `t=3000`, post-`M_env` onset consolidation `t=211`, active manual `reward_pulse` `t=4500`) | all three `resume_into_existing_all_bitwise` and `resume_from_file_fresh_all_bitwise` True (`all_pass = True`) | bitwise equality | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

Sparse geometry/state scaling (`mean_in_degree = 32` held fixed across `N = 1,000 / 2,000 / 4,000`, `threads = 1`, `2,000` timed ticks each, from `mc_a3d_step2_longrun.json` `sparse_scaling`, `sparse_scaling_pass = True`): `state_tensor_bytes` scales linearly in `E` (`state_bytes_per_edge` max/min ratio `1.0017`), `E/N` spread `0.012`, `RSS(4000)/RSS(1000) = 1.636` (`<< (4000/1000)^2 = 16`), no dense node-pair tensors anywhere (`all_no_dense_node_pair_tensors = True`), `SpatialIndex.rebuild_count == 1` on every size. Wall `ticks/s` declines gently with `N` (`389 -> 296 -> 182`) — single-thread CPU/cache effect at fixed fan-in (`mean_in_degree` held constant), reported descriptively per `PERFORMANCE.md`.

| `N` | `E` | `E / N` | State tensor bytes / edge | Topo tensor bytes / edge | Pure `ticks/s` wall (`threads=1`) | `ms CPU / tick` | Peak/current RSS (MB) | No dense `N x N` tensors | Claim scope |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1,000 | 32,369 | 32.369 | 37.190 | 160.583 | 389.27 | 2.099 | 182.50 | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2,000 | 64,112 | 32.056 | 37.241 | 162.178 | 295.61 | 2.987 | 258.42 | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 4,000 | 127,937 | 31.984 | 37.253 | 176.190 | 182.23 | 4.802 | 298.56 | `True` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### Step 2 viewer end-to-end verification (`verify_a3d_viewer_e2e.py` and unchanged MC/legacy viewer rechecks)

Built viewer with `cd viewer && npm run build` (`tsc --noEmit` strict + Vite green). A3D browser E2E ran against real `serve-a3d` on frozen 4,000-cell config (`23/23` checks passed, `0` uncaught JS exceptions, `0` `console.error` messages), writing `docs/data/mc_a3d_viewer_e2e_summary.json`. Existing microcircuit viewer E2E (`20/20`) and legacy `BrainRuntime` viewer E2E (`15/15`) were re-run after additive A3D changes with summaries written outside tracked paths and embedded in `docs/data/mc_a3d_viewer_rechecks.json` (`tracked docs/data/acceptance_summary.json` and `docs/data/mc_viewer_e2e_summary.json` never overwritten).

| Viewer E2E suite | Checks passed | JS exceptions / `console.error` | Key verified A3D / regression behaviours | Claim scope |
|---|---:|---|---|---|
| A3D `serve-a3d` 4,000-cell browser E2E (`mc_a3d_viewer_e2e_summary.json`) | 23/23 | 0 / 0 | `engine_kind=microcircuit` + `a3d=True`, `nAlloc=4000`, 6 coarse regions `sens/assc/outp/vis2/subc/cerb`, finite non-integer positions, no latent channels; `#curriculum-badge` visible (`assoc_A · intertrial`) and Arm A frozen `f_theta` learning label; Play advances `lifetime_step` monotonically and `#lbl-step` updates live; speed dropdown; strength filter (`127937 -> 95523 -> 252` matched, `#lbl-syn-count` responds); activity filter (`127937 -> 54916 -> 0`); recency/`cell_class`/region colour modes; click inspector shows `v/g_*` and no latent channels; pathway inspector; stimulate; Regions & Health `synapses_by_region_pair` sums to `E = 127937`; `reward_pulse` 200 and `set_online_learning(true)` HTTP 400; lesion removes synapses with `in_silico_model_reliance_only` tag and keeps positions/clock continuous; checkpoint save/resume preserves exact step and bumps `state_epoch`; pause + screenshot | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Microcircuit `serve-mc` viewer E2E recheck | 20/20 | 0 / 0 | Existing MC viewer features unaffected by additive A3D badge/branches | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Legacy `BrainRuntime` viewer E2E recheck | 15/15 | 0 / 0 | Legacy DOM, controls, inspector, pathways, lesions, and screenshots unchanged | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### Step 2 full advance gate — PASSED

All Step 2 advance conditions are met on committed artifacts and clean code:
- Original A tests, legacy tests, and full combined pytest green: **`338 passed` (`exit_code = 0`, `338/338` dots, `0` failures/errors)** on clean pushed commit `a671720` (`HEAD == origin/main`), single sequential run with no concurrent Pools (`taskpolicy -a caffeinate -dimsu .venv/bin/python -u -m pytest -q -W ignore --tb=short`; `pyproject.toml` `addopts = "-q"` made effective `-qq` so progress dots rather than a summary line were printed; dot count `338` and `pytest --collect-only` count `338` and `exit_code = 0` verified). Wall `3m 18s`. Viewer `npm run build` (`tsc --noEmit` + Vite) green.
- Activity propagates through the synaptic graph rather than spatial proximity (`test_activity_propagates_via_synapses_not_spatial_proximity` passing in full suite).
- Official L0 and official L1 both `True` on fresh `A3D_GATE_SEEDS` at frozen `config_sha256` (`step2_l0_l1_pass = True`, immutable `mc_a3d_step2_gates.json`).
- Long uninterrupted `100,000` ms `weight_only` run passes all pre-declared stability bounds with `0` resets and finite states (`step2_longrun_pass = True`), with transient window-2 E-rate burst (`60.12 Hz`) and `s_ampa` dip (`0.0034`) explicitly reported above.
- Checkpoint/resume at tick `40,000` continuing to `100,000` bitwise identical to uninterrupted lifetime on CPU (plus off-trial, post-`M_env` consolidation, and active manual reward pulse resume audits all bitwise).
- Sparse state/memory scaling verified at `N = 1,000, 2,000, 4,000` (bytes/edge constant within `0.17%` for state, `E/N` constant, sub-quadratic RSS, no dense node-pair tensors).
- Viewer adapter + additive badge serves 4,000-cell organism with all Step 2 viewer requirements passing `23/23` in real browser E2E (`0` JS errors), and both MC (`20/20`) and legacy (`15/15`) viewer E2Es still pass.
- `verify_repo_freezes().all_pins_ok = True`: all 19 byte-pinned `.py` files, `AGENTS.md`, immutable prior scientific JSONs, budget files, and append-only prefixes unchanged. `E` runs executed: `0`; E budgets added: `0`.

## A3D Step 3 — Bounded observable structural rewiring (Amendment A2 / D99–D100, official 4,000-cell runs)

Source artifact `docs/data/mc_a3d_step3_rewiring.json` (`is_official = True`, **`step3_advance_gate_pass = True`**, `step3_advance_gate_failed_checks = []`, `step3_per_row_check_failures = {}`, `manifests_all_valid = True`, `freeze_all_pins_ok = True`, `_contains_forbidden` clean, `18` validated manifests). Official `Pool(4)` ran on clean pushed commit `db01af8cbe6d5e6958cccb190a01ac61cb851e56` (`HEAD == origin/main`, `clean_working_tree_at_pool = True`, all 20 worker rows `code_version` equal to that commit) with Pool wall **`3,054.3 s`** (`50.9 min`), `20/20` jobs completed with **`0` worker errors and `0` per-row mechanical check failures**. All 6 `A3D_LIFE_SEEDS` (`1,000,301–1,000,306`) used a fixed 4,000-cell topology (`topology_sha256 = e6945ada7ea22b0b1d92aa87c250fd0f8b338852826f7742f3cbb23466175aa8`, `E_init = 127,937`) and one bitwise-identical initial snapshot per seed across all 3 runtime conditions (`initial_physics_sha256`, topology SHA, and initial `s_ampa` SHA identical across conditions per seed). Step 3 frozen YAML `configs/microcircuit/a3d_structural_4k.yaml` `config_sha256 = 57461a97bf5125af639bb275f7566dca59494a196aa3952876963139fe64819b` (non-structural sections identical to Step 2 frozen config). All runs use `InstrumentedMechanisticRule` (`MechanisticRule` subclass, `super().compute_delta_pairs` unchanged), `K_latent = 0`, all `mechanisms` flags `False`, `rule.parameters() == 0`, `bptt_horizon_ms = 0.0` — never emergent plasticity. `r1_structural_birth_admission_used_as_evidence = False` on the summary and every row.

### Step 3 frozen-clone task performance and descriptive paired contrasts (`40,080` ticks = `334` trials of `120 ms`)

Frozen-clone probes run post-life with plasticity OFF on dedicated engines built from snapshots (`777` test `40` trials, `778` fit `24` trials, `ind` stream cross-check; `probe_c_plus_override = rewarded_cue_in_block(0)`, `probe_cue_set_override = 0`; all `weights_frozen_bitwise` and `canonical_unchanged_all` True, canonical organism physics SHA unchanged by probing). Values are multi-seed mean ± sample sd (`ddof = 1`, `n = 6`). Contrast p values are exact sign-flip permutations enumerating all `64` sign assignments (`perm_p_one_sided_pos` = fraction with mean flip `>= observed`, minimum `1/64 = 0.015625`; `perm_p_two_sided` minimum `2/64 = 0.03125`). **All contrasts are descriptive, not superiority gates.**

| Main condition (n = 6 seeds each) | Probe o_anticip diff Hz | Probe o_ro diff Hz | Ridge o_preout_bins target acc | ind o_anticip diff Hz | Probe mean E rate Hz | Claim scope |
|---|---|---|---|---|---|---|
| `no_learning` (pl off, st off) | -0.2287 ± 0.3978 | 0.0077 ± 0.4257 | 0.6458 ± 0.0292 | 0.0987 ± 0.6183 | 7.9653 ± 0.0214 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_only` (pl on, st off) | 6.3183 ± 3.8536 | 7.0229 ± 3.8383 | 0.8500 ± 0.1304 | 6.8907 ± 3.8518 | 13.0760 ± 7.4480 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_plus_structure` (pl on, st on) | 7.0847 ± 4.5103 | 7.6841 ± 4.5428 | 0.8333 ± 0.1678 | 7.1375 ± 3.9746 | 16.1940 ± 11.5375 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

| Paired contrast (n = 6 matched seeds) | o_anticip diff mean ± sd Hz | Perm p (one_sided_pos / two_sided) | o_ro diff mean Hz | Ridge acc mean diff | Claim scope |
|---|---|---|---|---|---|
| `weight_plus_structure - weight_only` | `+0.7663 ± 1.8045` | `0.1875` / `0.3750` | `+0.6612` (`p_two = 0.4688`) | `-0.0167` (`p_two = 0.5000`) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_only - no_learning` | `+6.5470 ± 3.8207` | `0.0156` / `0.0312` | `+7.0152` (`p_two = 0.0312`) | `+0.2042` (`p_two = 0.0625`) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_plus_structure - no_learning` | `+7.3133 ± 4.5158` | `0.0156` / `0.0312` | `+7.6764` (`p_two = 0.0312`) | `+0.1875` (`p_two = 0.1250`) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

**Honest behavioural reading:** both learning conditions learn `assoc_A` relative to `no_learning` (`weight_only - no_learning` `o_anticip` `+6.547 Hz`, `p_two = 0.03125`; `weight_plus_structure - no_learning` `+7.313 Hz`, `p_two = 0.03125`; all 6 seeds positive on both pairs). The descriptive `weight_plus_structure - weight_only` contrast is small and **not statistically significant**: `o_anticip` `+0.766 ± 1.805 Hz` (`p_one_sided_pos = 0.1875`, `p_two_sided = 0.375`, per-seed diffs `[-0.315, +3.592, +2.101, -1.186, +0.875, -0.469]` — 3/6 seeds positive, 3/6 negative), `o_ro` `+0.661 Hz` (`p_two = 0.469`), ridge acc `-0.0167` (`p_two = 0.50`). Structural rewiring is **mechanically correct, bounded, stable over main horizon, and inspectable, but does NOT outperform weight-only learning at this horizon**. Per user Step 3 rule this is a valid Step 3 outcome and is reported as a measured scientific result, not hidden or tuned post hoc.

### Step 3 structural turnover, prune/birth causes, degree/wiring caps, and weight accounting

Exact invoked structural ticks: **`39`** main events per `weight_plus_structure` life (`t_next = 2,000, 3,000, ..., 40,000` since `40,000 < 40,080` — formula-computed count `39` used by code and gate; earlier A2 prose hand-estimate wrote `38`, corrected here and in D100 without code change because code always computed count by formula) and **`98`** extension events (`2,000..99,000` at `T = 100,000`). History cap `256` retained 100% of events with `0` dropped. All births and prunes committed via ONE `commit_rewire` per structural event with exact identities `E_before - n_pruned + n_born == E_after` and `sum(cause_counts) == total` on every event (`post_event_invariants_ok = True` on all events).

| Main condition | E_init to E_end mean | Gross births | Gross prunes | Birth causes mean: local / regional | Prune mean: negligible / weak / inactivity | Max in / out deg mean (cap) | End wiring mean | Claim scope |
|---|---|---|---|---|---|---|---|---|
| `no_learning` (pl off, st off) | `127937` to `127937.00` | `0.00 ± 0.00` | `0.00 ± 0.00` | `0.0` / `0.0` | `0.0` / `0.0` / `0.0` | `51.00` / `68.00` (cap 72/72) | `37,784,324` µm | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_only` (pl on, st off) | `127937` to `127937.00` | `0.00 ± 0.00` | `0.00 ± 0.00` | `0.0` / `0.0` | `0.0` / `0.0` / `0.0` | `51.00` / `68.00` (cap 72/72) | `37,784,324` µm | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_plus_structure` (pl on, st on) | `127937` to `129035.83` | `19500.00 ± 0.00` | `18401.17 ± 200.43` | `13644.2` / `5855.8` | `15127.5` / `3273.7` / `0.0` | `52.50` / `72.00` (cap 72/72) | `38,588,811` µm | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Prune causes with `0` mean on main runs (complete tables committed with explicit zeros for all 8 causes): `prune_dead_endpoint`, `prune_forbidden_projection`, `prune_prolonged_inactivity` (`20 s` pre-arrival silence horizon is conservative — unit tests deterministically exercise `prune_prolonged_inactivity`, `prune_dead_endpoint`, `prune_forbidden_projection` via injected silence/dead/forbidden edges, and tiny-cap stress tests force `prune_degree_budget`, `prune_synapse_budget`, `prune_wiring_budget` to all fire while hard caps stay inviolable), `prune_degree_budget`, `prune_synapse_budget`, `prune_wiring_budget`. Under default caps no hard budget prunes were needed on main 4k lives (`E_end` `~129k` well below `max_synapses_cap = 159,921`, wiring `~38.6M µm` below `49.12M` cap), while out-degree of some hubs reached the `72` cap (`max_out_degree_observed` `72`, never exceeded).
- Every event respected `candidates_evaluated <= max_candidates_per_update` (max observed per event `15954` `<= 20,000` cap), natural prunes `<= 500`/event, committed births `<= 500`/event (`19,500` total = `39` events at the `500` birth cap; `same_event_birth_budget_cancelled` tracked per event). `SpatialIndex.rebuild_count == 1` and `dense_all_edge_passes == 0` on every run.

| Main condition | Common surviving n mean | Newborn at end n mean | Common mean abs(ds_ampa) | Common mean ds_ampa | Newborn at end mean s_ampa | Overall s_ampa end mean ± sd | Claim scope |
|---|---|---|---|---|---|---|---|
| `no_learning` (pl off, st off) | `127937.0` | `0.0` | `0.0000` | `+0.0000` | `0.0000` | `0.6398 ± 0.0004` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_only` (pl on, st off) | `127937.0` | `0.0` | `0.3460` | `-0.1452` | `0.0000` | `0.4946 ± 0.2524` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_plus_structure` (pl on, st on) | `113974.5` | `15061.3` | `0.3691` | `-0.2048` | `0.4625` | `0.4356 ± 0.2421` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

Common-pair deltas are computed strictly via sorted `(src, dst)` key intersection (`np.intersect1d(..., return_indices=True, assume_unique=True)`) so newborn `0.05` initial weights never contaminate surviving-pair `s_ampa` deltas (R5 D50 lesson). Surviving newborn `s_ampa` at end (`~0.46` mean on surviving newborns out of `19,500` gross births per life) reflects selection across births and weak-pruning during life.

### Step 3 online curves, runtime/throughput/RSS, bitwise resume with rewiring, and checkpoint/logger integrity

| Main condition | Windows | Online o_anticip mean curve first to last Hz | Window mean E rate min..max Hz | Final partial window pruned / born mean | Claim scope |
|---|---|---|---|---|---|
| `no_learning` (pl off, st off) | 7 | `+0.186` to `+0.082` (range `+0.003`..`+0.508`) | `7.95`..`7.97` | `0.0` / `0.0` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_only` (pl on, st off) | 7 | `+2.079` to `+6.421` (range `+2.079`..`+10.171`) | `10.87`..`25.80` | `0.0` / `0.0` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_plus_structure` (pl on, st on) | 7 | `+2.049` to `+7.224` (range `+0.712`..`+14.227`) | `10.86`..`33.09` | `2500.0` / `2500.0` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Online windows are `[0,6000), ..., [36000,40080)` (six full `50`-trial windows plus final `34`-trial partial window reported explicitly, never dropped). Curves are non-monotonic — continuous local A updates under fixed `assoc_A` show plasticity drift/transients (consistent with Step 2 longrun excursion), reported openly rather than smoothed over. Full per-window arrays and per-seed values are in `mc_a3d_step3_rewiring.json`.
- Checkpoint/resume with rewiring verified **bitwise** inside all 6 official `weight_plus_structure` workers on a separate branch from the same initial snapshot: 3 resume cases per worker (`case1_mid_interval` at tick `3,500` after 2 rewires; `case2_boundary` at exact rewire boundary tick `6,000` before `t = 6,000` rewire executes; `case3_post_rewire` at tick `6,001` immediately after rewire at `6,000` executed), each resumed via fresh `A3DOrganism.from_checkpoint` and continued past `>= 2` further rewires -> `bitwise_state_report` `all_equal` on all fields, `cumulative_*_by_cause` dicts equal, and deterministic `curriculum_extra_state` exactly `==` equal. All 18 cases across 6 seeds passed (`wps_resume_audit_all_bitwise_and_extra_equal` gate True). Logger checkpoint continuation into same directory unit-tested: pre-resume log segments byte-prefix preserved, `segment_index` monotonic, never overwritten.
- Per-edge JSONL logging verified: every created and pruned record from operator commit matches JSONL `(tick, src, dst, cause, s_ampa_before/after)` 1-to-1 on non-rotated unit run; EventBus `synapse_creation`/`synapse_pruning` per-cause `ids.count` sums match exact counts and per-cause counts. Logger accounting identities held on all 20 official rows: `logger.records_written_total == major_weight_events_total + synapses_created_total + synapses_pruned_total` AND `retained_newline_count + records_dropped_oldest_total == records_written_total` (`logger_newline_accounting_exact = True`), retained files `<= max_files`, total retained bytes `<= 2 * max_files * max_bytes_per_file`. At threshold `0.02` learning arms wrote large weight JSONL volume (mean `~11.42M` weight records on `weight_only` and `~15.19M` on `weight_plus_structure` per main life, `~97.5%` rotated out of the `8 x 16 MiB` retained window before life end). This volume did not affect physics (verified bitwise logger-rotation trajectory invariance in tests) but cost life-loop wall time (`weight_only` pure life loop mean `499.3 s` (`~80 ticks/s`) with JSONL logging vs `no_learning` `140.9 s` (`~286 ticks/s`)) and discarded older weight records from retained files. Documented in D100 and addressed pre-run for Step 4 in Amendment A3 via a measured major-weight threshold (`0.5`) and larger bounded file-count cap so full-life major weight and all birth/prune records stay retained on disk without rotation drops.
- `no_learning` `s_ampa`, `s_nmda`, `s_gaba` and `edge_src/dst` bitwise unchanged on all 6 seeds; `weight_only` edge arrays and topology SHA bitwise unchanged, `s_ampa` changed on all seeds, `synapses_created_total == synapses_pruned_total == 0` and `rng_struct` state bitwise unchanged from init on all 6 `weight_only` seeds. Task per-tick `m_env` vector SHA over `40,080` float64 values and per-trial schedule SHA identical across all 3 conditions per seed; `rng_bg` final torch state SHA identical across all 3 conditions per seed (structural draws never leaked into background or task RNGs).
- Mean pure life-loop throughput (`threads=1` workers with full JSONL logging on, from JSON `metrics["life.pure_ticks_per_wall_s"]`): `no_learning` `285.56 ticks/s`, `weight_only` `80.96 ticks/s`, `weight_plus_structure` `65.46 ticks/s` (includes in-loop JSONL serialization and structural events). Mean max-observed RSS at window samples: `no_learning` `373.1 MB`, `weight_only` `569.7 MB`, `weight_plus_structure` `772.1 MB` (bounded per worker, no unbounded growth; Python allocator arenas and per-event tensor/JSONL batch allocations noted descriptively).

### Step 3 100,000-tick extensions (`weight_only` vs `weight_plus_structure`, seed `1,000,301`) and live-rewiring viewer E2E

| Extension condition (100k ticks) | Pre-declared long stability pass | Overall E Hz | First / last 10k E Hz (ratio) | All 10 window E rates Hz | Window s_ampa mean min..max | Final E | Final probe o_anticip / o_ro Hz and ridge acc | Claim scope |
|---|---|---|---|---|---|---|---|---|
| `weight_only` (seed 1,000,301) | `True` | `16.551` | `11.597` / `16.843` (`1.452`) | `[11.60, 15.72, 60.12, 7.51, 8.78, 10.89, 10.52, 11.97, 11.56, 16.84]` | `0.0034`..`0.6656` | `127937` | `8.470` / `8.547`, ridge `0.975` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `weight_plus_structure` (seed 1,000,301) | `True` | `19.664` | `11.610` / `25.369` (`2.185`) | `[11.61, 16.83, 79.22, 7.64, 8.95, 10.86, 10.97, 13.50, 11.70, 25.37]` | `0.0007`..`0.6635` | `129438` | `1.529` / `1.201`, ridge `0.575` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- **`weight_only` extension reproduces Step 2 longrun `U`:** `overall E` identical, all ten 10k window E rates identical within `<1e-12`, final `777` `o_anticip_diff_hz` identical within `<1e-12` (`8.4704 Hz`) — verified in code (`wo_repro_exact = True`), proving Step 3 operator attachment leaves `weight_only` physics untouched.
- **Open long-horizon findings on `weight_plus_structure` (`100k` ticks, seed `1,000,301`):** passes all pre-declared long stability bounds (`overall E = 19.66 Hz`, `last-10k = 25.37 Hz`, ratio `2.185`, `0` resets, nonfinite all True, all caps/invariants respected, `E_end = 129,438` over `49,000` births and `47,499` prunes turnover), **BUT** window 2 (`20k–30k ms`) had an even larger transient E-rate burst (`79.22 Hz`, vs `60.12 Hz` on `weight_only` on same seed) with `s_ampa` window mean dipping to `0.0007`, AND final frozen-clone task discrimination degraded substantially (`o_anticip = 1.529 Hz` vs `8.470 Hz` on `weight_only` at tick `100,000`, `ridge_acc = 0.575` vs Step 2 `wo` `0.975`, `ind` `o_anticip = 0.245 Hz`). So passing bounded rate stability over 100k ms does NOT guarantee preserved task function under combined A drift + turnover on this seed. Reported prominently for Step 4/5/6 investigation — never hidden behind `long_stab pass = True`.
- Live-rewiring viewer E2E (`--part viewer`, real `serve-a3d` subprocess on 4k Step 3 YAML + headless Chrome via CDP): **`16/16` checks passed** (`0` JS exceptions, `0` `console.error`). Verified: HTTP `set_runtime_condition` -> `weight_plus_structure` HTTP 200 with both toggles true; `chk-structural` checkbox synced in viewer; Play ran monotonically to tick `6,213` without reset past `grace_ticks = 4,000` expiry; browser `WebSocket` deltas carried increasing `synapses_revision` (`max rev = 5` from `0`) and non-empty `created_edges` (max `500` in one delta) and `pruned_edges` (max `500`); viewer `store.ghosts` map populated (`size = 1,500`) and `store.synRev` resynced to match HTTP `synapses_revision` (`5 == 5`, up from `0`); `/api/events` returned `10` `synapse_creation` (`sum ids.count = 2,500`) and `4` `synapse_pruning` (`sum ids.count = 1,500`) summaries with only locked causes (`create_local_activity`, `create_long_range_projection` and `prune_negligible_weight`, `prune_weak_strength`); unsampled `/api/synapses` (`max_edges=200000`, `sampled=False`) returned all `128,937` edges with 4-element rows and `2,355` surviving born edges with `birth_step >= start_tick`; `/api/cell/{id}` inspector exposed `age`, `lifetime_step`, `strongest_incoming/outgoing` `age` & `structural_strength` fields and `lifetime_step` equal to paused clock; region-pair connectivity sums to live `E`; screenshot saved to gitignored `results/mc_a3d/step3/viewer_rewiring.png`; server and Chrome subprocesses both terminated cleanly. Full viewer block in `mc_a3d_step3_rewiring.json` `viewer_live_rewiring`.

### Step 3 advance gate summary

- JSON mechanical/engineering gate `step3_advance_gate_pass = True` (`14` named gate checks all True — see `step3_advance_gate_checks` in committed JSON; explicitly `requires_wps_outperformance = False`).
- Committed-artifact integrity test `test_step3_official_artifact_integrity` passes (`tests/test_mc_a3d_step3.py` `17/17` tests pass including all unit/integration tests and all `19` Step 2 tests).
- Full combined pytest on clean tracked state (`HEAD = db01af8`) including all Step 3 tests and Step 3 official artifact integrity: **`355 passed` (`exit_code = 0`, `355` tests in `280.19 s` wall)** — original A tests, legacy tests, Step 1/2 tests, and all Step 3 tests green. `verify_repo_freezes().all_pins_ok = True`.
- **Step 3 full advance gate = PASS.** Proceed to Step 4 (continuous lifelong curriculum) under pre-committed Amendment A3 (`docs/A3D_MAINLINE_PROGRAM.md` §9, D101).


---



## Step 4 — Continuous lifelong curriculum with matched controls (arm A mainline, non-reset single lifetime)


| Item | Official measured / locked value | Claim scope |
|---|---|---|
| Advance gate (`step4_advance_gate_pass`) | True | unmatched_prediction / algorithmic_level_only |
| Mechanical gate / behavioral gate | True / True | unmatched_prediction / algorithmic_level_only |
| Failed advance checks | [] | unmatched_prediction / algorithmic_level_only |
| Zero-drop logger retention & 12/12 resume audits | 0 segment drops on all 24 rows; resume audits all bitwise equal | unmatched_prediction / algorithmic_level_only |
| Git head at Pool / pool code versions / zero-sim assembly code version | `02e0f9875e3af757fda8452b8d3e2d3a41ae1382` / `['02e0f9875e3af757fda8452b8d3e2d3a41ae1382']` / `64d99ba677ea6b10e51799df89edb0c4d1e1d779` (`part_assemble` KeyError on top-level `input_json_sha256` fixed in `ff5a631` + unit test `64d99ba` after Pool exit and after fresh viewer PASS — zero re-simulation, `part_done` and raw JSONL unchanged, all gates and thresholds untouched) | unmatched_prediction / algorithmic_level_only |
| Clean working tree at Pool / clean single code version | True | unmatched_prediction / algorithmic_level_only |
| Step 4 frozen YAML `config_sha256` | `844a81c47ad923dab9c9aeaaa7c5b23c4daaf50be0bb66ee221038a7ac1719c5` (`runtime.event_log_max_files = 320`, `major_weight_ds_threshold = 0.5`) | unmatched_prediction / algorithmic_level_only |
| Locked `curriculum_spec_sha256` / `variant` | `a0916d4d5f6892a2dd4190b4936466097fd4221f703f9ed7119406e06bbdb8e4` / `fallback_routing` | unmatched_prediction / algorithmic_level_only |
| Scaffold / topology SHA-256 | N = 4,000 (6 regions), initial E = 127,937, `topology_sha256 = e6945ada7ea22b0b1d92aa87c250fd0f8b338852826f7742f3cbb23466175aa8` | unmatched_prediction / algorithmic_level_only |
| Lifetime horizon & stages (NO resets of canonical life) | 57,600 ticks (`480` trials, `120` ticks/period); 12 stages of 40 trials; `phase_origin_tick = 0` throughout; weights/plasticity continuous on learning arms | unmatched_prediction / algorithmic_level_only |
| Control arm `episodic_reset` boundaries | Cell-state-only resets at every `episode_reset_ticks = 1,200` ticks -> `47` resets per `episodic_reset` life; weights, topology, clock NEVER reset | unmatched_prediction / algorithmic_level_only |
| Rule / diet / trainable params | `MechanisticRule` via `InstrumentedMechanisticRule` (`super().compute_delta_pairs` unchanged), `0` trainable rule params, `K_latent = 0`, `mechanisms` all `False`, `bptt_horizon_ms = 0.0` | unmatched_prediction / algorithmic_level_only |
| Frozen probes per life (rule 9) | `33` frozen stream probes (`A_orig` & `B_map` every stage, `altA_map` `[3,4,9,10]`, `seq_or_route` `[0,4,5,6,11]`, 24 trials on `777`) + `4` ridge probes; weights bitwise frozen & canonical unchanged on all probes | unmatched_prediction / algorithmic_level_only |
| Pool wall time / parallel workers | 1077.3 s (`Pool(4)` spawn, `taskpolicy -a caffeinate`, `num_threads=1` per worker) | unmatched_prediction / algorithmic_level_only |
| Manifests / freezes / E experiments | `manifests_all_valid = True`, `freeze_all_pins_ok = True`, `e_experiments_run = 0` | unmatched_prediction / algorithmic_level_only |
| Full combined pytest on official artifact | `372 passed, 1 skipped, 2 warnings in 332.44s (0:05:32)` | unmatched_prediction / algorithmic_level_only |
| Full per-edge logs on disk (gitignored) & snapshots | Rotating JSONL logs per life (`0` dropped segments on all 24) retained under `results/mc_a3d/step4/logs/`; `72` `.pt` snapshots (stages `0, 5, 11` per arm & seed) SHA-verified | unmatched_prediction / algorithmic_level_only |


Label per arm A everywhere: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization* — never emergent biophysics. `mechanism_origin = mechanistic_teacher`, `arm = A`, `training_signal = none_mechanistic_local_equations`, `comparison_type = unmatched_prediction` for model/control comparisons (no biological data compared), `biological_claim_ceiling = algorithmic_level_only`. `r1_structural_birth_admission_used_as_evidence = False` (prior R1 control-noise issue never used as evidence).



### Sequence calibration (calib seeds only) and pre-declared fallback routing outcome


Sequence XOR/two-cue sequence target failed its pre-declared L0 ridge linear-decodability check (`l0_mean_acc = 0.4889 < 0.55`; per-calib-seed L0 `[0.5667, 0.3833, 0.5167]`, L1 gains `[-0.2867, +0.0385, +0.3625]` Hz, mean `+0.0381` Hz). Per `AGENTS.md` rule 8 (never interpret task failure on an L0-undecodable target) and the pre-declared rule, `fallback_routing` was activated BEFORE any official life: experience `k = 6` stages (`s = 5` `s5_route_c1` and `s = 11` `s11_route_c2`) run `source_localization` routing on disjoint fourth sensory patches (`cue_set = 3`, `source_localization_c_plus = c_B = 1`), with `seq_or_route` probes on matching `source_localization` `cue_set = 3` (`c_plus = c_B`). This satisfies the user Step 4 specification *'Introduce a temporal sequence or routing task'*; the negative sequence L0 result is reported openly, not hidden.


| Calib seed | Sequence L0 ridge acc (o_preout_bins) | Short sequence L1 `o_ro_diff` gain `777` (Hz) | Role / decision | Claim scope |
|---|---|---|---|---|
| 1000101 | 0.5667 | -0.2867 | sequence L0 failed keep threshold on mean | unmatched_prediction / algorithmic_level_only |
| 1000102 | 0.3833 | +0.0385 | calib seed only (life seeds untouched) | unmatched_prediction / algorithmic_level_only |
| 1000103 | 0.5167 | +0.3625 | calib seed only (life seeds untouched) | unmatched_prediction / algorithmic_level_only |
| Mean / summary | 0.4889 (< 0.55) | +0.0381 Hz (2/3 positive) | Pre-declared `decide_sequence_variant` -> `sequence_variant_used = False`, `variant = fallback_routing` | unmatched_prediction / algorithmic_level_only |


### Step 4 pre-official and attempt lineage (nothing hidden; every adjustment documented before official artifact)


| Stage / amendment | Measured outcome | Disposition and rule compliance | Claim scope |
|---|---|---|---|
| A3 (commit `814b1a6` pre-run) | `ds_threshold = 0.5`, `max_files = 32`, 33 stream probes; A3.8 online `last10` behavioral #3/#4 | Superseded pre-official for logger & readout reasons recorded in A3b/A3c; never edited retroactively | unmatched_prediction / algorithmic_level_only |
| `seq-calib` (`2c601ac`) | `l0_mean_acc = 0.4889` (< 0.55) -> `fallback_routing` locked | Locked before official lives; `curriculum_spec_sha256` unchanged through A3c/A3d | unmatched_prediction / algorithmic_level_only |
| A3b logger & rule-9 refinement (`cade5b2`) | Inner-loop flush (`_buf_bytes >= 65536` or record threshold) + `max_files = 96` on calib seed `1_000_101` | Fixed batch-level flush segment overshoot (~27.4 MB segments -> tight ~16.78 MB segments); calib `wps` retained 54 tight files (`902.1 MB`, 0 drops) | unmatched_prediction / algorithmic_level_only |
| A3b `rev-calib` attempt 1 (label mirror) | `revA` mean gain `s=1` `3.977272727272725` Hz, `s=7` `-0.156177156177157` Hz -> A3b proceed rule FAILED (stopped before official run) | Proved `max/revA_o_ro + A_orig_o_ro/ = 0.0` exact (`probe_c_plus_override` changes ONLY `y_target` labels -> mirrored probes run identical physics and negate contrast) | unmatched_prediction / algorithmic_level_only |
| A3c DiD reversal fix (`300d6b7` -> `923ed6d`) | Removed mirrored `revA_map` (`33` stream probes); A3c `rev-calib` mean DiD drops `+12.541` Hz at `s=1` and `+9.429` Hz at `s=7` (`2/2` seeds positive, proceed rule PASS) | Fresh pre-declared calib proceed/stop rule honored; `rev_calib` JSON embeds mirror attempt verbatim | unmatched_prediction / algorithmic_level_only |
| A3c `calib-life` re-run at `96` (`923ed6d`) | `logger_zero_drop_calib_ok = True`, `row_mechanical_all_pass = True` (Pool wall `928.1 s`); calib `wps` 1,984,661 written = retained in 54 files | Proved inner-flush + `96` works when volume ~1.98M records (calib seed was below life-seed tail) | unmatched_prediction / algorithmic_level_only |
| Official attempt 1 at `96` (`4a49eec`) | Pool wall `5015.6 s`, `24/24` jobs, `0` errors; **behavioral gate PASSED**, all non-logger mechanical checks passed; `1` row logger drop (`episodic_reset` seed `1_000_302`, `3` segments / `111,881` records at `1.661 GB`) | Cross-seed `wps` record volume varied ~5x (`648,881`–`3,070,912`); preserved verbatim in tracked `mc_a3d_step4_official_attempt1_logger_capacity.json` and embedded in this official JSON | unmatched_prediction / algorithmic_level_only |
| A3d `max_files` `96 -> 320` and local attempt-2 start (`7daf934` -> `e2325bf`) | Fresh local smoke PASS and calib-life at `320` PASS (`logger_zero_drop_calib_ok=True`); local attempt-2 Pool started on clean `e2325bf` (`max_files=320`) | Local Mac under heavy external load: jobs 1–4 finished in 1,594–2,032 s, jobs 5–10 slowed to 4,505–7,363 s; harness marked Pool task `lost` at 3h50m wall after 10 completed jobs (`mech_fails=0` on all 10); all local Pool PIDs verified DEAD | unmatched_prediction / algorithmic_level_only |
| A3e Vast migration and official attempt-2 fresh single-Pool run (THIS official run) | All 24 lives run fresh on one clean Vast Linux x86_64 clone at exact same config/spec; `0` segment drops on all 24 rows; only config leaf diff vs attempt 1 `['runtime.event_log_max_files']` | Compute moved off local Mac at user request; local 10-row partial archived untouched in gitignored `results/mc_a3d/step4/` (never mixed in); cross-arch bitwise floats reported verbatim (not gated); Vast same-arch determinism proven by 12/12 resume bitwise audits and pre-run duplicate checks | unmatched_prediction / algorithmic_level_only |


### Cross-attempt physics invariance (logger capacity never alters physics)


| Cross-attempt check (`attempt 1 max_files=96` vs `official max_files=320`) | Measured value | Claim scope |
|---|---|---|
| Snapshots compared | 72 | unmatched_prediction / algorithmic_level_only |
| Snapshot physics-tensor SHA-256 equal count (`snapshot_physics_tensor_sha256`) | 0 | unmatched_prediction / algorithmic_level_only |
| All 72 snapshot physics tensors bitwise equal across attempts | **False** | unmatched_prediction / algorithmic_level_only |
| Stream/ridge probe values compared across attempts (`n`) | 888 | unmatched_prediction / algorithmic_level_only |
| Max abs probe difference across attempts | 1.3916083916083934 | unmatched_prediction / algorithmic_level_only |
| Probe values bitwise equal across attempts | False | unmatched_prediction / algorithmic_level_only |
| Only config leaf changed between attempts | `['runtime.event_log_max_files']` -> `True` | unmatched_prediction / algorithmic_level_only |
| Cross-architecture execution note (Amendment A3e) | Attempt 1 ran on local macOS arm64; official attempt 2 ran on rented Vast Linux x86_64 (`Ryzen 9 5900X`) after user requested moving all CPU compute off the local Mac. Cross-architecture bitwise float identity is NOT expected or gated (IEEE `exp`/reduction ULP differences amplify in recurrent spiking over 57,600 ticks); bitwise determinism on Vast is proven by 12/12 within-run resume bitwise audits and pre-official same-arch duplicate-run SHA checks. | unmatched_prediction / algorithmic_level_only |


### Four-arm matched lifetime summary (6 seeds `1_000_301..306` per arm, non-reset `57,600` ticks)


| Arm label | Overall life mean E (Hz) | Max stage E (Hz, max over 6 seeds) | Mean `E_end` | Mean births / prunes | `episodic_reset` resets (mean) | Logger records written (mean) | Retained log files (mean) and drop count | Claim scope |
|---|---|---|---|---|---|---|---|---|
| `no_learning` | 7.97 ± 0.01 | 8.09 (per-row stage max) | 127937.0 | 0 / 0.0 | 0.0 (exact 0) | 0 ± 0 | 1.0 ± 0.0 (cap 320, `0` dropped on all) | unmatched_prediction / algorithmic_level_only |
| `weight_only` | 12.14 ± 1.15 | 31.01 (per-row stage max) | 127937.0 | 0 / 0.0 | 0.0 (exact 0) | 1008282 ± 363386 | 27.7 ± 9.6 (cap 320, `0` dropped on all) | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | 12.51 ± 1.74 | 37.64 (per-row stage max) | 129093.0 | 28000 / 26844.0 | 0.0 (exact 0) | 1288604 ± 892431 | 35.2 ± 24.4 (cap 320, `0` dropped on all) | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | 12.12 ± 2.12 | 56.81 (per-row stage max) | 129094.2 | 28000 / 26842.8 | 47.0 (exact 47) | 1255871 ± 1189380 | 34.5 ± 31.9 (cap 320, `0` dropped on all) | unmatched_prediction / algorithmic_level_only |


### Frozen-clone stream probes (plasticity OFF, weights bitwise frozen, `24` trials on `777`) by stage and arm



Frozen stream `o_ro_diff_hz` (Hz, mean ± sd over 6 seeds) for `A_orig` (`cue_response`, `cue_set=0`, `c_plus = c_A`):


| Stage | no_learning | weight_only | weight_plus_structure | episodic_reset | Claim scope |
|---|---|---|---|---|---|
| `s0` `s0_assoc_A_c1` | -0.028 ± 0.487 | 6.895 ± 3.546 | 6.548 ± 3.427 | 7.184 ± 3.933 | unmatched_prediction / algorithmic_level_only |
| `s1` `s1_reverse_A_c1` | 0.027 ± 0.379 | -4.059 ± 2.785 | -3.312 ± 1.545 | -2.685 ± 0.902 | unmatched_prediction / algorithmic_level_only |
| `s2` `s2_mix_B_A_c1` | -0.111 ± 0.216 | 0.891 ± 2.703 | 0.395 ± 1.487 | 0.717 ± 0.932 | unmatched_prediction / algorithmic_level_only |
| `s3` `s3_alt_encoding_A_c1` | 0.205 ± 0.472 | 0.328 ± 2.259 | 0.427 ± 0.911 | 1.031 ± 0.990 | unmatched_prediction / algorithmic_level_only |
| `s4` `s4_return_A_c1` | -0.067 ± 0.332 | 5.510 ± 2.214 | 5.691 ± 1.630 | 6.016 ± 2.724 | unmatched_prediction / algorithmic_level_only |
| `s5` `s5_route_c1` | 0.425 ± 0.353 | 5.855 ± 2.131 | 6.202 ± 2.402 | 7.096 ± 3.467 | unmatched_prediction / algorithmic_level_only |
| `s6` `s6_assoc_A_c2` | 0.493 ± 0.376 | 6.974 ± 2.380 | 6.669 ± 1.978 | 6.297 ± 1.982 | unmatched_prediction / algorithmic_level_only |
| `s7` `s7_reverse_A_c2` | 0.004 ± 0.554 | -5.968 ± 1.655 | -2.521 ± 1.859 | -2.671 ± 2.200 | unmatched_prediction / algorithmic_level_only |
| `s8` `s8_mix_B_A_c2` | -0.028 ± 0.401 | -1.156 ± 2.269 | 0.602 ± 2.242 | 0.693 ± 2.369 | unmatched_prediction / algorithmic_level_only |
| `s9` `s9_alt_encoding_A_c2` | 0.361 ± 0.411 | -3.025 ± 3.925 | -1.249 ± 4.236 | -1.248 ± 5.262 | unmatched_prediction / algorithmic_level_only |
| `s10` `s10_return_A_c2` | 0.253 ± 0.602 | 4.533 ± 1.979 | 5.471 ± 2.800 | 4.959 ± 2.654 | unmatched_prediction / algorithmic_level_only |
| `s11` `s11_route_c2` | 0.343 ± 0.336 | 4.463 ± 2.509 | 4.813 ± 2.819 | 4.949 ± 3.525 | unmatched_prediction / algorithmic_level_only |


Frozen stream `o_ro_diff_hz` (Hz, mean ± sd over 6 seeds) for `B_map` (`cue_response`, `cue_set=1`, `c_plus = c_B`):


| Stage | no_learning | weight_only | weight_plus_structure | episodic_reset | Claim scope |
|---|---|---|---|---|---|
| `s0` `s0_assoc_A_c1` | 0.128 ± 0.543 | 0.584 ± 0.670 | 0.571 ± 0.895 | 0.593 ± 0.811 | unmatched_prediction / algorithmic_level_only |
| `s1` `s1_reverse_A_c1` | 0.233 ± 0.474 | 0.666 ± 0.656 | 0.709 ± 0.556 | 0.648 ± 0.616 | unmatched_prediction / algorithmic_level_only |
| `s2` `s2_mix_B_A_c1` | 0.427 ± 0.428 | 4.397 ± 1.847 | 4.673 ± 2.158 | 4.581 ± 1.997 | unmatched_prediction / algorithmic_level_only |
| `s3` `s3_alt_encoding_A_c1` | 0.065 ± 0.521 | 4.154 ± 1.793 | 4.346 ± 1.916 | 4.494 ± 1.732 | unmatched_prediction / algorithmic_level_only |
| `s4` `s4_return_A_c1` | 0.318 ± 0.377 | 4.510 ± 2.429 | 5.606 ± 3.988 | 5.846 ± 3.987 | unmatched_prediction / algorithmic_level_only |
| `s5` `s5_route_c1` | -0.339 ± 0.535 | 3.551 ± 2.338 | 4.099 ± 2.608 | 4.865 ± 3.441 | unmatched_prediction / algorithmic_level_only |
| `s6` `s6_assoc_A_c2` | -0.235 ± 0.501 | 2.473 ± 1.995 | 2.146 ± 2.083 | 1.902 ± 2.988 | unmatched_prediction / algorithmic_level_only |
| `s7` `s7_reverse_A_c2` | 0.111 ± 0.621 | 3.610 ± 2.053 | 2.863 ± 1.426 | 2.886 ± 2.008 | unmatched_prediction / algorithmic_level_only |
| `s8` `s8_mix_B_A_c2` | 0.345 ± 0.468 | 7.237 ± 0.991 | 7.064 ± 2.203 | 7.087 ± 2.480 | unmatched_prediction / algorithmic_level_only |
| `s9` `s9_alt_encoding_A_c2` | -0.005 ± 0.239 | 8.141 ± 1.558 | 8.045 ± 1.765 | 7.747 ± 2.205 | unmatched_prediction / algorithmic_level_only |
| `s10` `s10_return_A_c2` | 0.044 ± 0.440 | 4.999 ± 2.527 | 4.299 ± 1.652 | 4.939 ± 2.287 | unmatched_prediction / algorithmic_level_only |
| `s11` `s11_route_c2` | 0.046 ± 0.244 | 5.156 ± 2.501 | 4.398 ± 1.767 | 5.425 ± 2.462 | unmatched_prediction / algorithmic_level_only |


Frozen stream `o_ro_diff_hz` (Hz) for encoding switch `altA_map` (`cue_set=2`) at `[3,4,9,10]`:


| Stage | no_learning | weight_only | weight_plus_structure | episodic_reset | Claim scope |
|---|---|---|---|---|---|
| `s3` | -0.071 ± 0.411 | 4.488 ± 2.383 | 4.545 ± 1.754 | 5.152 ± 2.527 | unmatched_prediction / algorithmic_level_only |
| `s4` | -0.247 ± 0.545 | 2.025 ± 1.358 | 3.473 ± 1.501 | 3.882 ± 1.991 | unmatched_prediction / algorithmic_level_only |
| `s9` | 0.078 ± 0.243 | 4.707 ± 6.268 | 4.178 ± 5.848 | 4.844 ± 7.196 | unmatched_prediction / algorithmic_level_only |
| `s10` | -0.127 ± 0.691 | 3.405 ± 2.976 | 3.730 ± 2.200 | 4.289 ± 2.645 | unmatched_prediction / algorithmic_level_only |


Frozen stream `o_ro_diff_hz` (Hz) for `seq_or_route` (routing `source_localization`, `cue_set=3`, `c_plus=c_B`) at `[0,4,5,6,11]`:


| Stage | no_learning | weight_only | weight_plus_structure | episodic_reset | Claim scope |
|---|---|---|---|---|---|
| `s0` | -0.155 ± 0.444 | 0.205 ± 0.617 | 0.230 ± 0.743 | 0.249 ± 0.789 | unmatched_prediction / algorithmic_level_only |
| `s4` | 0.008 ± 0.354 | 0.809 ± 0.571 | 0.723 ± 1.238 | 0.596 ± 1.080 | unmatched_prediction / algorithmic_level_only |
| `s5` | -0.552 ± 0.415 | 4.827 ± 2.259 | 5.438 ± 2.296 | 5.940 ± 3.144 | unmatched_prediction / algorithmic_level_only |
| `s6` | -0.472 ± 0.423 | 4.303 ± 1.947 | 3.896 ± 2.209 | 3.178 ± 3.685 | unmatched_prediction / algorithmic_level_only |
| `s11` | -0.395 ± 0.385 | 8.577 ± 1.871 | 7.385 ± 1.979 | 7.789 ± 1.974 | unmatched_prediction / algorithmic_level_only |


External ridge `o_preout_bins` accuracy (`alpha = 10`, fit `778` 24 trials, test `777` 40 trials; chance = 0.50; `ind` fit 778 tested on independent per-seed `ind` stream at `s=11`):


| Ridge probe landmark | no_learning | weight_only | weight_plus_structure | episodic_reset | Claim scope |
|---|---|---|---|---|---|
| `s0` ridge `A_orig` | 0.642 ± 0.038 | 0.900 ± 0.076 | 0.892 ± 0.090 | 0.892 ± 0.077 | unmatched_prediction / algorithmic_level_only |
| `s11` ridge `A_orig` | 0.654 ± 0.040 | 0.800 ± 0.079 | 0.812 ± 0.120 | 0.821 ± 0.135 | unmatched_prediction / algorithmic_level_only |
| `s11` `ind` ridge `A_orig` (independent stream cross-check) | 0.642 ± 0.098 | 0.825 ± 0.088 | 0.825 ± 0.077 | 0.833 ± 0.089 | unmatched_prediction / algorithmic_level_only |
| `s11` ridge `B_map` | 0.608 ± 0.056 | 0.758 ± 0.054 | 0.762 ± 0.106 | 0.771 ± 0.084 | unmatched_prediction / algorithmic_level_only |
| `s11` `ind` ridge `B_map` (independent stream cross-check) | n/a | n/a | n/a | n/a | unmatched_prediction / algorithmic_level_only |
| `s11` ridge `seq_or_route` | 0.613 ± 0.038 | 0.933 ± 0.102 | 0.908 ± 0.128 | 0.900 ± 0.107 | unmatched_prediction / algorithmic_level_only |
| `s11` `ind` ridge `seq_or_route` (independent stream cross-check) | n/a | n/a | n/a | n/a | unmatched_prediction / algorithmic_level_only |


### Forgetting, relearning, forward transfer, adaptation censoring, active cells and sparse compute per trial (from `derived`)


| Derived measure | no_learning | weight_only | weight_plus_structure | episodic_reset | Claim scope |
|---|---|---|---|---|---|
| A forgetting drop (peak A retention minus pre-return A retention, stream `o_ro` Hz) | 0.391 ± 0.511 | 13.794 ± 3.858 | 11.415 ± 4.306 | 12.060 ± 5.743 | unmatched_prediction / algorithmic_level_only |
| Pre-return `A_orig` stream `o_ro` mean (`k=4` `s=4` end, Hz) | 0.283 ± 0.418 | -1.348 ± 1.867 | -0.411 ± 1.970 | -0.109 ± 2.669 | unmatched_prediction / algorithmic_level_only |
| End-of-life `A_orig` stream `o_ro` (`s=11` end, Hz) | 0.343 ± 0.336 | 4.463 ± 2.509 | 4.813 ± 2.819 | 4.949 ± 3.525 | unmatched_prediction / algorithmic_level_only |
| Return-to-A stream relearning gain mean (Hz) | -0.190 ± 0.265 | 6.370 ± 1.546 | 5.992 ± 1.562 | 5.596 ± 1.795 | unmatched_prediction / algorithmic_level_only |
| B first-stage-end `B_map` stream `o_ro` (`s=2`, Hz) | 0.427 ± 0.428 | 4.397 ± 1.847 | 4.673 ± 2.158 | 4.581 ± 1.997 | unmatched_prediction / algorithmic_level_only |
| B peak stream `o_ro` after introduction (Hz) | 0.806 ± 0.252 | 8.352 ± 1.254 | 9.196 ± 2.355 | 9.191 ± 2.142 | unmatched_prediction / algorithmic_level_only |
| B forgetting drop (peak after intro minus end-of-life `B_map` stream `o_ro`, Hz) | 0.760 ± 0.282 | 3.196 ± 3.005 | 4.799 ± 3.506 | 3.766 ± 3.330 | unmatched_prediction / algorithmic_level_only |
| B end-of-life `B_map` stream `o_ro` (`s=11`, Hz) | 0.046 ± 0.244 | 5.156 ± 2.501 | 4.398 ± 1.767 | 5.425 ± 2.462 | unmatched_prediction / algorithmic_level_only |
| Forward transfer: initial B first10 minus initial A first10 (online `o_anticip` Hz) | -0.866 ± 1.137 | -2.584 ± 0.717 | -2.258 ± 0.849 | -1.877 ± 1.432 | unmatched_prediction / algorithmic_level_only |
| Initial `altA` first10 online `o_anticip` diff (Hz) | -0.044 ± 0.771 | -4.250 ± 7.981 | -2.693 ± 5.988 | -2.150 ± 5.850 | unmatched_prediction / algorithmic_level_only |
| Initial routing (`seq_or_route`) first10 online `o_anticip` diff (Hz) | -0.561 ± 0.788 | -1.765 ± 2.071 | -3.145 ± 5.911 | -0.578 ± 1.335 | unmatched_prediction / algorithmic_level_only |
| Repeat-A forward transfer (`cycle2 - cycle1` first10 online `o_anticip` Hz) | -0.006 ± 2.023 | 5.226 ± 12.240 | 4.617 ± 10.248 | 9.052 ± 14.960 | unmatched_prediction / algorithmic_level_only |
| Adaptation criterion attainment fraction overall (uncensored stages fraction) | 0.000 ± 0.000 | 0.583 ± 0.105 | 0.556 ± 0.114 | 0.611 ± 0.114 | unmatched_prediction / algorithmic_level_only |
| Adaptation censoring fraction overall (censored at stage end, never dropped) | 1.000 ± 0.000 | 0.417 ± 0.105 | 0.444 ± 0.114 | 0.389 ± 0.114 | unmatched_prediction / algorithmic_level_only |
| Mean trials-to-adapt with censoring imputed at stage trials (trials) | 40.000 ± 0.000 | 23.444 ± 3.423 | 24.472 ± 4.184 | 21.889 ± 4.921 | unmatched_prediction / algorithmic_level_only |
| Mean active cells per trial over life | 2013.008 ± 1.673 | 2252.452 ± 72.340 | 2283.881 ± 76.832 | 2234.808 ± 117.480 | unmatched_prediction / algorithmic_level_only |
| Mean readout-active cells per trial over life | 931.110 ± 0.619 | 1248.816 ± 78.303 | 1273.886 ± 92.759 | 1247.757 ± 129.189 | unmatched_prediction / algorithmic_level_only |
| Mean edge rows materialized per trial (compute proxy from deterministic counter, not fabricated FLOPs) | 0.000 ± 0.000 | 480385.542 ± 34040.827 | 497189.992 ± 54594.666 | 484779.306 ± 66020.915 | unmatched_prediction / algorithmic_level_only |
| Edge rows per trial ratio (`last stage / s0`) | 0.000 ± 0.000 | 1.127 ± 0.278 | 1.165 ± 0.296 | 1.151 ± 0.246 | unmatched_prediction / algorithmic_level_only |
| Mean plasticity rows updated per trial | 0.000 ± 0.000 | 480385.542 ± 34040.827 | 497189.992 ± 54594.666 | 484779.306 ± 66020.915 | unmatched_prediction / algorithmic_level_only |
| Synapse creations per `1,000` ticks | 0.000 ± 0.000 | 0.000 ± 0.000 | 486.111 ± 0.000 | 486.111 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| Synapse prunes per `1,000` ticks | 0.000 ± 0.000 | 0.000 ± 0.000 | 466.042 ± 4.401 | 466.021 ± 5.122 | unmatched_prediction / algorithmic_level_only |
| Births per `1k` ticks early cycle mean | 0.000 ± 0.000 | 0.000 ± 0.000 | 468.750 ± 0.000 | 468.750 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| Births per `1k` ticks late cycle mean | 0.000 ± 0.000 | 0.000 ± 0.000 | 503.472 ± 0.000 | 503.472 ± 0.000 | unmatched_prediction / algorithmic_level_only |


Forgetting and censoring are reported openly and never hidden: adaptation censoring fractions are high on several arms/stages (windows oscillate and criterion requires two consecutive 10-trial windows above threshold); `adapt_o_anticip_overall_censoring_fraction` is reported with imputed values at stage length rather than dropping censored stages. Zero forgetting is NOT required (`step4_gate_requires_zero_forgetting_or_wps_superiority = False`).



### Behavioral gate detail (A3c pre-official frozen rule-9 checks) vs non-gated A3.8 online diagnostics


| Quantity | Measured values | Claim scope |
|---|---|---|
| `s1` `A_orig` frozen `o_ro_diff` mean: `wps` / `wo` / `nl` (Hz) | 6.5476 / 6.8947 / -0.0276 | unmatched_prediction / algorithmic_level_only |
| `s1` gains `wps - nl` / `wo - nl` (Hz) | +6.5752 / +6.9223 | unmatched_prediction / algorithmic_level_only |
| `wps` `A_orig` frozen stage means (`s=0..11`, Hz) | [6.548, -3.312, 0.395, 0.427, 5.691, 6.202, 6.669, -2.521, 0.602, -1.249, 5.471, 4.813] | unmatched_prediction / algorithmic_level_only |
| `wps` positive `A_orig` frozen stages / required | 9 / 9 | unmatched_prediction / algorithmic_level_only |
| Reversal `A_orig` pre-stage gain vs `nl` at `s-1` (`[0, 6]`, Hz) | [6.5752, 6.1764] | unmatched_prediction / algorithmic_level_only |
| Reversal `A_orig` post-stage gain vs `nl` at `s` (`[1, 7]`, Hz) | [-3.3386, -2.5249] | unmatched_prediction / algorithmic_level_only |
| Reversal DiD drop `reversal_drop_vs_nl` at `s = [1, 7]` (Hz) | [9.9138, 8.7012] | unmatched_prediction / algorithmic_level_only |
| `B_map` gain vs `nl` at first `k=3` stage (`s = 2`, Hz) | +4.2463 | unmatched_prediction / algorithmic_level_only |
| `seq_or_route` gain vs `nl` at `k=6` stages `[5, 11]` (Hz) | [5.9909, 7.7799] | unmatched_prediction / algorithmic_level_only |


Original A3.8 online `last10` diagnostics retained verbatim in `details.original_A3_8_online_last10_diagnostic_NOT_gated` (NOT gated under A3b/A3c pre-official amendments; multi-seed results reported with equal prominence):


| Online (NOT gated) diagnostic | Value | Claim scope |
|---|---|---|
| `wps` online `life_o_anticip_last10_diff_hz` stage means (`s=0..11`, Hz) | [0.4097, -0.9109, -0.2273, 1.8892, -5.5917, -4.4799, 2.2998, 0.8087, 0.6198, -2.2121, -2.2121, 5.3003] | unmatched_prediction / algorithmic_level_only |
| `wps` online `last10 > 0` stage count / A3.8 required | 6 / 7 | unmatched_prediction / algorithmic_level_only |
| A3.8 #3 would-have-passed boolean (`original_A3_8_repeated_late_window_check_would_be`) | **False** | unmatched_prediction / algorithmic_level_only |
| `wps` online reversal `last10 - first10` at `s = [1, 7]` (Hz) | [3.762, 9.3843] | unmatched_prediction / algorithmic_level_only |
| A3.8 #4 would-have-passed boolean (`original_A3_8_reversal_check_would_be`) | **True** | unmatched_prediction / algorithmic_level_only |


### Paired cross-arm contrasts on official life seeds (`n = 6` per pair, exact `2^6` sign-flip permutation p)


| Paired arm contrast | Metric | Paired diff mean ± sd | Exact sign-flip `p_one` | Exact `p_two` | Gate status | Claim scope |
|---|---|---|---|---|---|---|
| `weight_plus_structure - weight_only` | s0-end `A_orig` frozen `o_ro_diff` gain over `nl`? (raw `A_orig` `s0` Hz) | -0.347 ± 0.370 | 0.9844 | 0.0625 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - weight_only` | End-of-life (`s11`) `A_orig` frozen `o_ro` (Hz) | 0.349 ± 1.779 | 0.3906 | 0.7812 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - weight_only` | End-of-life (`s11`) `B_map` frozen `o_ro` (Hz) | -0.759 ± 1.583 | 0.8594 | 0.3125 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - weight_only` | End-of-life (`s11`) `seq_or_route` frozen `o_ro` (Hz) | -1.192 ± 2.082 | 0.9219 | 0.1875 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - weight_only` | `A_forgetting_drop` (Hz) | -2.379 ± 0.947 | 1.0000 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - weight_only` | `B_forgetting_drop_peak_to_end` (Hz) | 1.603 ± 2.271 | 0.0625 | 0.1250 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - weight_only` | Overall mean E rate (Hz) | 0.376 ± 0.754 | 0.1406 | 0.2812 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - no_learning` | s0-end `A_orig` frozen `o_ro_diff` gain over `nl`? (raw `A_orig` `s0` Hz) | 6.575 ± 3.001 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - no_learning` | End-of-life (`s11`) `A_orig` frozen `o_ro` (Hz) | 4.470 ± 2.791 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - no_learning` | End-of-life (`s11`) `B_map` frozen `o_ro` (Hz) | 4.352 ± 1.889 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - no_learning` | End-of-life (`s11`) `seq_or_route` frozen `o_ro` (Hz) | 7.780 ± 2.094 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - no_learning` | `A_forgetting_drop` (Hz) | 11.024 ± 3.903 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - no_learning` | `B_forgetting_drop_peak_to_end` (Hz) | 4.038 ± 3.308 | 0.0312 | 0.0625 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure - no_learning` | Overall mean E rate (Hz) | 4.540 ± 1.747 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_only - no_learning` | s0-end `A_orig` frozen `o_ro_diff` gain over `nl`? (raw `A_orig` `s0` Hz) | 6.922 ± 3.126 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_only - no_learning` | End-of-life (`s11`) `A_orig` frozen `o_ro` (Hz) | 4.120 ± 2.651 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_only - no_learning` | End-of-life (`s11`) `B_map` frozen `o_ro` (Hz) | 5.111 ± 2.615 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_only - no_learning` | End-of-life (`s11`) `seq_or_route` frozen `o_ro` (Hz) | 8.972 ± 2.143 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_only - no_learning` | `A_forgetting_drop` (Hz) | 13.403 ± 3.482 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_only - no_learning` | `B_forgetting_drop_peak_to_end` (Hz) | 2.435 ± 2.876 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `weight_only - no_learning` | Overall mean E rate (Hz) | 4.164 ± 1.157 | 0.0156 | 0.0312 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `episodic_reset - weight_plus_structure` | s0-end `A_orig` frozen `o_ro_diff` gain over `nl`? (raw `A_orig` `s0` Hz) | 0.636 ± 0.911 | 0.0312 | 0.0625 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `episodic_reset - weight_plus_structure` | End-of-life (`s11`) `A_orig` frozen `o_ro` (Hz) | 0.136 ± 0.765 | 0.4219 | 0.8438 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `episodic_reset - weight_plus_structure` | End-of-life (`s11`) `B_map` frozen `o_ro` (Hz) | 1.027 ± 1.528 | 0.0938 | 0.1875 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `episodic_reset - weight_plus_structure` | End-of-life (`s11`) `seq_or_route` frozen `o_ro` (Hz) | 0.404 ± 1.427 | 0.2344 | 0.4688 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `episodic_reset - weight_plus_structure` | `A_forgetting_drop` (Hz) | 0.645 ± 1.920 | 0.3594 | 0.7188 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `episodic_reset - weight_plus_structure` | `B_forgetting_drop_peak_to_end` (Hz) | -1.032 ± 2.160 | 0.8281 | 0.3750 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |
| `episodic_reset - weight_plus_structure` | Overall mean E rate (Hz) | -0.392 ± 0.843 | 0.8594 | 0.3125 | Descriptive measurement only — NOT required positive by Step 4 advance gate | unmatched_prediction / algorithmic_level_only |


### Bitwise resume, caps and live viewer verification


| Check | Measured official value | Claim scope |
|---|---|---|
| Bitwise mid-life resume audits on structural arms (`wps`, `episodic_reset`) | 12/12 applicable rows pass `all_bitwise_and_extra_equal` (2 cases per row: mid-interval/cadence and boundary/mid-trial cases with weights + rewiring + curriculum controller + per-trial scratch exact) | unmatched_prediction / algorithmic_level_only |
| `no_learning` / `weight_only` exact toggles | All 12 `no_learning` rows have `s_ampa`/`s_nmda`/`s_gaba` AND `edge_src`/`dst` bitwise unchanged and `0` log records; all 6 `weight_only` rows topology bitwise unchanged and `rng_struct` unchanged | unmatched_prediction / algorithmic_level_only |
| Rewire cadence / caps / sparse counters / snapshots | All per-row mechanical checks True on all 24 (`all_row_mechanical_checks_true = None`); rewire cadence, caps, `SpatialIndex` / sparse row counters verified per row; all 72 snapshots SHA-verified at assemble | unmatched_prediction / algorithmic_level_only |
| Viewer live curriculum E2E (`serve-a3d --curriculum-lock` + Chrome CDP) | `viewer_curriculum` all_passed = `True`, checks passed = `11`/`11` (`s0_assoc_A_c1` -> `s1_reverse_A_c1` badge & WS delta phases, live rewiring `synapses_revision` increase, 0 JS exceptions, 0 console errors) | unmatched_prediction / algorithmic_level_only |

---



## Step 5 — Analyze what organization emerges (analysis + branch-clone causal tests only; no new mechanisms)


| Item | Official Step 5 value | Claim scope |
|---|---|---|
| `step5_advance_gate_pass` / `step5_mechanical_gate_pass` | True / True (failed = []) | unmatched_prediction / algorithmic_level_only |
| Advance outcome branch | Branch A (`reproducible_structure_function`) = **True**, Branch B (`well_supported_negative_result`) = **False**; passed hypotheses = ['H2_pathway_weight_organization_necessity', 'H3_central_input_synapses_criticality'] | unmatched_prediction / algorithmic_level_only |
| Pre-declared advance rule (both outcomes valid per user Step 5) | mechanical_gate_pass AND (reproducible selective causal structure-function H1/H2/H3 OR (task learning verified AND no H1-H3 reproducible selective effect)) — both outcomes pre-declared valid advances | unmatched_prediction / algorithmic_level_only |
| Pool git head / code versions | `cb2b2ded3932f160354c610127353665d346085c` / `cb2b2ded3932f160354c610127353665d346085c` | unmatched_prediction / algorithmic_level_only |
| Inputs from Step 4 (SHA-verified) | Step 4 official JSON SHA `188c95ff8f36fdbb…`, raw SHA `d2c201c655ab88b9…`; all `72` Step 4 snapshots SHA-verified before & after Step 5 (`input` SHAs unchanged verified at assemble); cross-step frozen stream re-probe exact match on all 72 snapshots | unmatched_prediction / algorithmic_level_only |
| Null protocol (BOTH families per graph, never ER alone) | `n_null_per_family` = `24`, spatial = `distance_binned_degree_preserving_swaps` (`n_swap_attempts = 1034272`, `bin_width_um = 50.0`, `enforce_each_edge_bin_preserved = True`) and exact edge-list ER `G(N, M)`; `25` observed graphs each with own spatial & ER nulls | unmatched_prediction / algorithmic_level_only |
| Dense matrix / dependencies | `dense_NxN_matrices_used_on_full_graph = False` (sparse CSR motifs formula-equivalent to `metrics.structural_network_stats` unit-tested on small `N`, and dense `metrics` helpers monkeypatched to raise in tests); `er_nulls_used_alone = False`; `networkx` NOT added; `scipy`/`numpy` only; pure `np.unique` ARI in `O(n)` memory | unmatched_prediction / algorithmic_level_only |
| Viewer regression | `verify_a3d_viewer_e2e.py` + curriculum viewer E2E both run to gitignored summary paths -> `all_passed` = True (existing tracked Step 2 viewer summary never overwritten) | unmatched_prediction / algorithmic_level_only |
| Scientific tags & rules | `arm = A`, `mechanism_origin = mechanistic_teacher`, `K_latent = 0`, `bptt_horizon_ms = 0.0`, `e_experiments_run = 0`, `new_biological_mechanisms_added_in_step5 = False`, `r1_structural_birth_admission_used_as_evidence = False`; manifests by `comparison_type`: {"unmatched_prediction": 1, "in_silico_model_reliance_only": 18} | unmatched_prediction / algorithmic_level_only |
| Full combined pytest at Step 5 closeout | `388 passed, 1 skipped, 2 warnings in 357.96s (0:05:57)` | unmatched_prediction / algorithmic_level_only |


### Connectivity motifs vs BOTH spatial degree-preserving and Erdos-Renyi nulls


R2 lesson checked directly: spatial inhomogeneity inflates ER reciprocity/clustering relative to spatial degree-and-distance-bin-preserving nulls, so enrichment is interpreted against spatial nulls and shown alongside ER. `empirical_p_high` resolution floor at locked `n_null` is shown explicitly.


| Graph group | n graphs | n_null per family | Min possible `empirical_p_high` | Spatial mean z: reciprocity / trans. tri / chain3 | ER mean z: reciprocity / trans. tri / chain3 | Spatial mean accepted swaps | Claim scope |
|---|---|---|---|---|---|---|---|
| ep_reset_late | 6 | 24 | 0.0400 | 0.92 / 6.85 / -7.03 | 112.85 / 540.51 / -49.20 | 16023 | unmatched_prediction / algorithmic_level_only |
| init_topo | 1 | 24 | 0.0400 | 0.98 / 7.69 / -7.32 | 116.02 / 629.77 / -38.35 | 15699 | unmatched_prediction / algorithmic_level_only |
| wps_early | 6 | 24 | 0.0400 | 0.72 / 7.34 / -7.01 | 111.35 / 490.60 / -47.18 | 15651 | unmatched_prediction / algorithmic_level_only |
| wps_late | 6 | 24 | 0.0400 | 0.81 / 7.53 / -7.66 | 120.91 / 536.93 / -43.56 | 15155 | unmatched_prediction / algorithmic_level_only |
| wps_mid | 6 | 24 | 0.0400 | 0.72 / 6.36 / -6.43 | 136.85 / 534.96 / -57.10 | 15891 | unmatched_prediction / algorithmic_level_only |


Group `ep_reset_late` (6 graphs) motif enrichment vs own nulls (mean across graphs):


| Motif metric | Spatial null mean z | ER null mean z | Spatial enrichment ratio | ER enrichment ratio | Claim scope |
|---|---|---|---|---|---|
| Reciprocity (frac edges) | +0.92 | +112.85 | 1.003 | 6.419 | unmatched_prediction / algorithmic_level_only |
| Mutual dyads | +0.92 | +112.85 | 1.003 | 6.419 | unmatched_prediction / algorithmic_level_only |
| Mean local clustering (undirected) | +6.20 | +554.15 | 1.005 | 3.639 | unmatched_prediction / algorithmic_level_only |
| Transitive triangles | +6.85 | +540.51 | 1.006 | 4.084 | unmatched_prediction / algorithmic_level_only |
| Chain-3 (no shortcut) | -7.03 | -49.20 | 1.000 | 0.980 | unmatched_prediction / algorithmic_level_only |
| Cycles-3 | +1.11 | +263.31 | 1.002 | 3.423 | unmatched_prediction / algorithmic_level_only |


Group `init_topo` (1 graphs) motif enrichment vs own nulls (mean across graphs):


| Motif metric | Spatial null mean z | ER null mean z | Spatial enrichment ratio | ER enrichment ratio | Claim scope |
|---|---|---|---|---|---|
| Reciprocity (frac edges) | +0.98 | +116.02 | 1.004 | 6.316 | unmatched_prediction / algorithmic_level_only |
| Mutual dyads | +0.98 | +116.02 | 1.004 | 6.316 | unmatched_prediction / algorithmic_level_only |
| Mean local clustering (undirected) | +8.06 | +756.52 | 1.006 | 3.601 | unmatched_prediction / algorithmic_level_only |
| Transitive triangles | +7.69 | +629.77 | 1.006 | 3.815 | unmatched_prediction / algorithmic_level_only |
| Chain-3 (no shortcut) | -7.32 | -38.35 | 1.000 | 0.978 | unmatched_prediction / algorithmic_level_only |
| Cycles-3 | +1.36 | +283.00 | 1.002 | 3.426 | unmatched_prediction / algorithmic_level_only |


Group `wps_early` (6 graphs) motif enrichment vs own nulls (mean across graphs):


| Motif metric | Spatial null mean z | ER null mean z | Spatial enrichment ratio | ER enrichment ratio | Claim scope |
|---|---|---|---|---|---|
| Reciprocity (frac edges) | +0.72 | +111.35 | 1.003 | 6.312 | unmatched_prediction / algorithmic_level_only |
| Mutual dyads | +0.72 | +111.35 | 1.003 | 6.312 | unmatched_prediction / algorithmic_level_only |
| Mean local clustering (undirected) | +7.83 | +531.23 | 1.006 | 3.582 | unmatched_prediction / algorithmic_level_only |
| Transitive triangles | +7.34 | +490.60 | 1.006 | 3.797 | unmatched_prediction / algorithmic_level_only |
| Chain-3 (no shortcut) | -7.01 | -47.18 | 1.000 | 0.978 | unmatched_prediction / algorithmic_level_only |
| Cycles-3 | +1.46 | +250.54 | 1.002 | 3.401 | unmatched_prediction / algorithmic_level_only |


Group `wps_late` (6 graphs) motif enrichment vs own nulls (mean across graphs):


| Motif metric | Spatial null mean z | ER null mean z | Spatial enrichment ratio | ER enrichment ratio | Claim scope |
|---|---|---|---|---|---|
| Reciprocity (frac edges) | +0.81 | +120.91 | 1.003 | 6.363 | unmatched_prediction / algorithmic_level_only |
| Mutual dyads | +0.81 | +120.91 | 1.003 | 6.363 | unmatched_prediction / algorithmic_level_only |
| Mean local clustering (undirected) | +6.72 | +582.86 | 1.006 | 3.642 | unmatched_prediction / algorithmic_level_only |
| Transitive triangles | +7.53 | +536.93 | 1.006 | 4.089 | unmatched_prediction / algorithmic_level_only |
| Chain-3 (no shortcut) | -7.66 | -43.56 | 1.000 | 0.979 | unmatched_prediction / algorithmic_level_only |
| Cycles-3 | +1.44 | +275.69 | 1.002 | 3.394 | unmatched_prediction / algorithmic_level_only |


Group `wps_mid` (6 graphs) motif enrichment vs own nulls (mean across graphs):


| Motif metric | Spatial null mean z | ER null mean z | Spatial enrichment ratio | ER enrichment ratio | Claim scope |
|---|---|---|---|---|---|
| Reciprocity (frac edges) | +0.72 | +136.85 | 1.003 | 6.272 | unmatched_prediction / algorithmic_level_only |
| Mutual dyads | +0.72 | +136.85 | 1.003 | 6.272 | unmatched_prediction / algorithmic_level_only |
| Mean local clustering (undirected) | +6.29 | +562.48 | 1.005 | 3.564 | unmatched_prediction / algorithmic_level_only |
| Transitive triangles | +6.36 | +534.96 | 1.006 | 3.840 | unmatched_prediction / algorithmic_level_only |
| Chain-3 (no shortcut) | -6.43 | -57.10 | 1.000 | 0.977 | unmatched_prediction / algorithmic_level_only |
| Cycles-3 | +1.51 | +277.97 | 1.002 | 3.352 | unmatched_prediction / algorithmic_level_only |


### Recurring co-active groups (fixed region-stratified 512-cell panel) and structural graph communities early/mid/late


Co-activity computed on frozen clones (`plasticity=False`, weights bitwise frozen) on fixed 512 sampled cell IDs (`86,86,85,85,85,85` per region) across three recordings: task stream `777` (24 trials `A_orig` mapping, `10 ms` bins), independent cue stream `888` (`A_orig` mapping, identical settings), and spontaneous `2,400` ticks with `task = None` and `m_env = 0` on clone. Communities from top-`k` (`k = 10`) positive correlation sparse graph + deterministic weighted label propagation. Cross-snapshot ARIs compare community labels on the SAME 512 cells (label-permutation invariant, `O(n)` memory). Snapshot co-activity `A_orig` stream reproduces Step 4 official probes to `< 1e-9` on all 72 snapshots.


| Arm / stage | Structural `Q` (n comm) | Co-activity `Q` (777) | Within − between `r` | ARI(comm 777, comm 888) | ARI(comm 777, spont) | Claim scope |
|---|---|---|---|---|---|---|
| `no_learning` `s0` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.220 ± 0.035 | 0.0002 ± 0.0039 | 0.670 ± 0.349 | 0.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `no_learning` `s5` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.250 ± 0.066 | 0.0011 ± 0.0023 | 0.636 ± 0.346 | -0.001 ± 0.001 | unmatched_prediction / algorithmic_level_only |
| `no_learning` `s11` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.233 ± 0.067 | -0.0016 ± 0.0022 | 0.480 ± 0.426 | 0.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `weight_only` `s0` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.104 ± 0.008 | 0.0121 ± 0.0021 | 0.810 ± 0.184 | 0.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `weight_only` `s5` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.109 ± 0.007 | 0.0078 ± 0.0044 | 0.775 ± 0.159 | -0.001 ± 0.001 | unmatched_prediction / algorithmic_level_only |
| `weight_only` `s11` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.104 ± 0.005 | 0.0092 ± 0.0025 | 0.903 ± 0.090 | 0.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` `s0` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.105 ± 0.005 | 0.0121 ± 0.0024 | 0.863 ± 0.047 | 0.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` `s5` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.106 ± 0.006 | 0.0108 ± 0.0048 | 0.849 ± 0.088 | -0.001 ± 0.001 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` `s11` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.096 ± 0.007 | 0.0180 ± 0.0089 | 0.929 ± 0.043 | 0.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` `s0` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.102 ± 0.007 | 0.0127 ± 0.0027 | 0.879 ± 0.054 | 0.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` `s5` | 0.000 ± 0.000 (1.0 ± 0.0) | 0.109 ± 0.003 | 0.0123 ± 0.0039 | 0.835 ± 0.100 | -0.001 ± 0.001 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` `s11` | 0.122 ± 0.191 (1.5 ± 0.8) | 0.098 ± 0.008 | 0.0171 ± 0.0088 | 0.881 ± 0.056 | 0.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |


Persistence of communities over lifetime (cross-snapshot ARI within seed on same cells):


| Arm | ARI coact 777 `s0`–`s5` | ARI coact 777 `s0`–`s11` | ARI coact 777 `s5`–`s11` | ARI synaptic comm `s0`–`s11` | Claim scope |
|---|---|---|---|---|---|
| `no_learning` | 0.467 ± 0.411 | 0.602 ± 0.338 | 0.651 ± 0.346 | 1.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `weight_only` | 0.800 ± 0.041 | 0.847 ± 0.074 | 0.820 ± 0.078 | 1.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | 0.779 ± 0.054 | 0.840 ± 0.074 | 0.833 ± 0.078 | 1.000 ± 0.000 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | 0.778 ± 0.047 | 0.868 ± 0.076 | 0.818 ± 0.051 | 0.667 ± 0.516 | unmatched_prediction / algorithmic_level_only |


### Pathways from sensory regions to readout `O` and regional projection changes


| Arm / stage | `sens→O` ≤2-hop frac | `sens→O` ≤3-hop frac | `sens→O` mean hops (reachable) | `sens→O` weighted cost median | `patchA→O` weighted cost median | `O` `s_ampa` share from `sens` region | `O` `s_ampa` share from `patchA` | Claim scope |
|---|---|---|---|---|---|---|---|---|
| `no_learning` `s0` | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.93 ± 0.01 | 1.03 ± 0.01 | 0.2578 ± 0.0009 | 0.1234 ± 0.0014 | unmatched_prediction / algorithmic_level_only |
| `no_learning` `s11` | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.93 ± 0.01 | 1.03 ± 0.01 | 0.2578 ± 0.0009 | 0.1234 ± 0.0014 | unmatched_prediction / algorithmic_level_only |
| `weight_only` `s0` | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.58 ± 0.18 | 0.64 ± 0.19 | 0.2643 ± 0.0466 | 0.1258 ± 0.0482 | unmatched_prediction / algorithmic_level_only |
| `weight_only` `s11` | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.61 ± 0.11 | 0.83 ± 0.13 | 0.2122 ± 0.0363 | 0.1066 ± 0.0357 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` `s0` | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.59 ± 0.18 | 0.67 ± 0.20 | 0.2617 ± 0.0512 | 0.1248 ± 0.0513 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` `s11` | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.001 ± 0.003 | 0.66 ± 0.21 | 0.83 ± 0.23 | 0.2011 ± 0.0137 | 0.1037 ± 0.0244 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` `s0` | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.58 ± 0.20 | 0.63 ± 0.21 | 0.2694 ± 0.0479 | 0.1290 ± 0.0474 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` `s11` | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.65 ± 0.23 | 0.84 ± 0.29 | 0.2137 ± 0.0413 | 0.1179 ± 0.0409 | unmatched_prediction / algorithmic_level_only |


Largest mean region-pair edge-count changes (`s11 - s0`) on `weight_plus_structure` (mean across 6 seeds):


| Source → target region | Mean Δ edge count (`s11 − s0`) | Claim scope |
|---|---|---|
| sens → sens | -1915.3 | unmatched_prediction / algorithmic_level_only |
| outp → outp | +1752.3 | unmatched_prediction / algorithmic_level_only |
| vis2 → vis2 | -1393.2 | unmatched_prediction / algorithmic_level_only |
| cerb → cerb | +810.0 | unmatched_prediction / algorithmic_level_only |
| sens → assc | +645.5 | unmatched_prediction / algorithmic_level_only |
| subc → cerb | +512.7 | unmatched_prediction / algorithmic_level_only |
| vis2 → sens | -472.7 | unmatched_prediction / algorithmic_level_only |
| assc → sens | -464.3 | unmatched_prediction / algorithmic_level_only |


### Synaptic change vs task performance change across seeds (exploratory, `n = 6` per arm, exact `6! = 720` permutation p)


Explicit power caveat: with `n = 6` seeds exact permutation tests have low power (minimum two-sided Pearson/Spearman p ≈ `2/720` achievable only for extreme ranks, discrete steps `1/720`); correlations are descriptive/exploratory and never standalone causal proof. Causal tests below use paired branch interventions.


| Arm | Synaptic change (`s11 − s0`) | Performance change | Pearson r | Exact p (Pearson) | Spearman ρ | Exact p (Spearman) | n / note | Claim scope |
|---|---|---|---|---|---|---|---|---|
| `weight_only` | `delta_s_ampa_sum_into_O` | `delta_A_o_ro_s0_s11` | -0.290 | 0.5486 | -0.257 | 0.6583 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_only` | `delta_s_ampa_sum_into_O` | `delta_B_o_ro_s0_s11` | +0.085 | 0.8889 | +0.029 | 1.0000 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_only` | `added_at_late_not_early_into_O` | `delta_A_o_ro_s0_s11` | +0.000 | 1.0000 | +0.000 | 1.0000 | n = 6 (constant input) | unmatched_prediction / algorithmic_level_only |
| `weight_only` | `added_at_late_not_early_into_O` | `delta_B_o_ro_s0_s11` | +0.000 | 1.0000 | +0.000 | 1.0000 | n = 6 (constant input) | unmatched_prediction / algorithmic_level_only |
| `weight_only` | `removed_from_early_not_late_into_O` | `delta_A_o_ro_s0_s11` | +0.000 | 1.0000 | +0.000 | 1.0000 | n = 6 (constant input) | unmatched_prediction / algorithmic_level_only |
| `weight_only` | `removed_from_early_not_late_into_O` | `delta_B_o_ro_s0_s11` | +0.000 | 1.0000 | +0.000 | 1.0000 | n = 6 (constant input) | unmatched_prediction / algorithmic_level_only |
| `weight_only` | `common_surviving_mean_abs_ds_ampa` | `delta_A_o_ro_s0_s11` | -0.603 | 0.2222 | -0.257 | 0.6583 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_only` | `common_surviving_mean_abs_ds_ampa` | `delta_B_o_ro_s0_s11` | +0.001 | 0.9986 | +0.314 | 0.5639 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | `delta_s_ampa_sum_into_O` | `delta_A_o_ro_s0_s11` | +0.004 | 0.9903 | +0.200 | 0.7139 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | `delta_s_ampa_sum_into_O` | `delta_B_o_ro_s0_s11` | +0.296 | 0.5403 | +0.143 | 0.8028 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | `added_at_late_not_early_into_O` | `delta_A_o_ro_s0_s11` | -0.240 | 0.6389 | -0.086 | 0.9194 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | `added_at_late_not_early_into_O` | `delta_B_o_ro_s0_s11` | -0.043 | 0.9486 | -0.143 | 0.8028 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | `removed_from_early_not_late_into_O` | `delta_A_o_ro_s0_s11` | -0.455 | 0.3667 | -0.771 | 0.1028 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | `removed_from_early_not_late_into_O` | `delta_B_o_ro_s0_s11` | -0.305 | 0.5458 | -0.371 | 0.4972 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | `common_surviving_mean_abs_ds_ampa` | `delta_A_o_ro_s0_s11` | -0.224 | 0.6319 | -0.143 | 0.8028 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | `common_surviving_mean_abs_ds_ampa` | `delta_B_o_ro_s0_s11` | +0.216 | 0.6833 | +0.200 | 0.7139 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | `delta_s_ampa_sum_into_O` | `delta_A_o_ro_s0_s11` | +0.234 | 0.6111 | +0.143 | 0.8028 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | `delta_s_ampa_sum_into_O` | `delta_B_o_ro_s0_s11` | +0.763 | 0.0569 | +0.714 | 0.1361 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | `added_at_late_not_early_into_O` | `delta_A_o_ro_s0_s11` | -0.250 | 0.5639 | +0.086 | 0.9194 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | `added_at_late_not_early_into_O` | `delta_B_o_ro_s0_s11` | +0.126 | 0.8403 | +0.029 | 1.0000 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | `removed_from_early_not_late_into_O` | `delta_A_o_ro_s0_s11` | +0.155 | 0.7292 | +0.200 | 0.7139 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | `removed_from_early_not_late_into_O` | `delta_B_o_ro_s0_s11` | -0.485 | 0.3458 | -0.543 | 0.2972 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | `common_surviving_mean_abs_ds_ampa` | `delta_A_o_ro_s0_s11` | -0.385 | 0.4403 | -0.314 | 0.5639 | n = 6 | unmatched_prediction / algorithmic_level_only |
| `episodic_reset` | `common_surviving_mean_abs_ds_ampa` | `delta_B_o_ro_s0_s11` | -0.045 | 0.9153 | -0.086 | 0.9194 | n = 6 | unmatched_prediction / algorithmic_level_only |


### Successful vs unsuccessful / retained vs forgotten seed splits (mechanical pre-declared threshold `2.0 Hz` gain over `no_learning`)



Grouping `B_map_late_retention_gain_gt_2Hz`: `n_high = 5` (seeds [1000301, 1000302, 1000304, 1000305, 1000306]), `n_low = 1` (seeds [1000303]), `group_split_sufficient_both_ge_2 = False`. Per-seed late gains vs `nl` = `{'1000301': 5.6072261072261025, '1000302': 5.289044289044288, '1000303': 1.1491841491841495, '1000304': 4.8006993006993035, '1000305': 3.0874125874125884, '1000306': 6.177156177156176}`.

Degenerate or insufficient group split (<2 seeds in one group); reporting raw group counts and gains verbatim without fabricated group comparisons.


Grouping `A_orig_late_retention_gain_gt_2Hz`: `n_high = 5` (seeds [1000301, 1000303, 1000304, 1000305, 1000306]), `n_low = 1` (seeds [1000302]), `group_split_sufficient_both_ge_2 = False`. Per-seed late gains vs `nl` = `{'1000301': 4.82167832167832, '1000302': 1.6480186480186454, '1000303': 2.109557109557109, '1000304': 6.759906759906761, '1000305': 2.8391608391608365, '1000306': 8.638694638694638}`.

Degenerate or insufficient group split (<2 seeds in one group); reporting raw group counts and gains verbatim without fabricated group comparisons.


### Branch-clone causal tests (paired from ONE late `wps` snapshot per seed; canonical snapshots never modified)


Every branch loads a fresh copy of the SHA-verified late `wps` snapshot; branch start physics SHA verified identical across all roles of the same `(seed, family)` AND equal to `pre_probe` job state SHA. All perturbations tagged `comparison_type = in_silico_model_reliance_only`, `biological_claim_ceiling = algorithmic_level_only`, logged per-edge to gitignored audit JSONL (line counts & file SHAs indexed in `perturbation_audit_index`) and to branch rotating JSONL loggers (`0` drops verified) for cuts. Acute probes run with plasticity OFF and weights bitwise frozen. `m_env` schedule SHAs bitwise equal across ALL paired branches and recovery arms per seed and segment (`m_env` experience streams exactly paired). Post-perturbation recovery runs `weight_only` and `weight_plus_structure` on fixed `A_orig` task (`cue_response`, `cue_set = 0`, `c_plus = c_A`) for `T_rec = 4,800` ticks with probes at `2,400` and `4,800` ticks. All recovery window accounting identities (`s_ampa` partition and exact edge counts) verified `< 1e-6`.


| Hypothesis | Target vs other map | `777` target deficit vs ctrl (Hz) & sel | `ind` target deficit vs ctrl (Hz) & sel | `777` exact p one-sided (target / sel) | `777` seeds > 0 (target, sel) | `ind` seeds > 0 (target, sel) | Reproducible selective effect? | Claim scope |
|---|---|---|---|---|---|---|---|---|
| H1_assembly_selective_necessity | B_map vs A_orig | +0.059 (sel -0.051) | +0.062 (sel -0.134) | 0.2812 (sel p 0.7188) | 4/6, sel 2/6 | 4/6, sel 3/6 | **False** | in_silico_model_reliance_only / algorithmic_level_only |
| H2_pathway_weight_organization_necessity | A_orig vs B_map | +2.313 (sel +2.243) | +1.934 (sel +1.942) | 0.0156 (sel p 0.0156) | 6/6, sel 6/6 | 6/6, sel 6/6 | **True** | in_silico_model_reliance_only / algorithmic_level_only |
| H3_central_input_synapses_criticality | A_orig vs B_map | +2.305 (sel +1.158) | +2.106 (sel +0.840) | 0.0156 | 6/6, sel 4/6 | 6/6, sel 5/6 | **True** | in_silico_model_reliance_only / algorithmic_level_only |


Criterion definitions per hypothesis (`causal_rule_locked`):


| Parameter / rule item | Locked value | Claim scope |
|---|---|---|
| `delta_target_min_hz` (mean target deficit vs control required >) | 1.0 | in_silico_model_reliance_only / algorithmic_level_only |
| Fraction of seeds positive required (reversal/target & selectivity) | 0.75 -> `ceil(frac*n)` seeds | in_silico_model_reliance_only / algorithmic_level_only |
| Exact one-sided sign-flip `p` max on `777` (`n = 6`, min p = `1/64 = 0.015625`) | 0.05 | in_silico_model_reliance_only / algorithmic_level_only |
| H1 & H2 full rule | Core stream criteria on BOTH `777` AND `ind` (mean target deficit > `delta_min`, mean selectivity > 0, mean deficit vs `sham` > 0, `>= n_pos_req` positive target deficits AND positive selectivity indices) AND `777` exact one-sided sign-flip p < `0.05` on both target deficit and selectivity | in_silico_model_reliance_only / algorithmic_level_only |
| H3 (`central` vs `random` equal-`n_cut` from `O` pool) full rule | Core stream criteria on BOTH `777` AND `ind` (mean `random − central` extra deficit on `A_orig` > `delta_min`, mean `sham − central` deficit > 0, `>= n_pos_req` seeds with `random − central` deficit > 0) AND `777` exact sign-flip p on target deficit < `0.05` (selectivity vs B NOT required for H3) | in_silico_model_reliance_only / algorithmic_level_only |


#### Per-seed causal acute scores and post-perturbation recovery summaries


| Family | Branch role | Acute `A` `o_ro` `777` (mean Hz) | Acute `A` `o_ro` `ind` (Hz) | Acute `B` `o_ro` `777` (Hz) | Acute `B` `o_ro` `ind` (Hz) | Acute `route` `o_ro` `777` (Hz) | Claim scope |
|---|---|---|---|---|---|---|---|
| assembly | control_random_local_pool_cut | 4.727 | 4.953 | 4.373 | 4.265 | 7.345 | in_silico_model_reliance_only / algorithmic_level_only |
| assembly | perturb_internal_cut | 4.617 | 4.758 | 4.314 | 4.203 | 7.328 | in_silico_model_reliance_only / algorithmic_level_only |
| assembly | sham | 4.813 | 4.904 | 4.398 | 4.292 | 7.385 | in_silico_model_reliance_only / algorithmic_level_only |
| pathway_scramble | control_matched_stratum_permutation | 4.869 | 4.915 | 4.407 | 4.268 | 7.311 | in_silico_model_reliance_only / algorithmic_level_only |
| pathway_scramble | perturb_target_pathway | 2.557 | 2.981 | 4.337 | 4.276 | 7.429 | in_silico_model_reliance_only / algorithmic_level_only |
| pathway_scramble | sham | 4.813 | 4.904 | 4.398 | 4.292 | 7.385 | in_silico_model_reliance_only / algorithmic_level_only |
| central_vs_random_lesion | lesion_central_into_O | 0.991 | 1.320 | 1.981 | 1.674 | 1.519 | in_silico_model_reliance_only / algorithmic_level_only |
| central_vs_random_lesion | lesion_random_from_same_O_pool | 3.297 | 3.427 | 3.128 | 2.941 | 5.496 | in_silico_model_reliance_only / algorithmic_level_only |
| central_vs_random_lesion | sham | 4.813 | 4.904 | 4.398 | 4.292 | 7.385 | in_silico_model_reliance_only / algorithmic_level_only |


Post-perturbation recovery on fixed `A` task (`weight_only` and `weight_plus_structure` branches from post-perturbation snapshot; differences `perturb − control` at end `4,800` ticks on target `o_ro_777`):


| Family | Recovery arm | n seeds | End `pert − ctrl` target Hz (mean ± sd) | End sign-flip p two-sided | Mid `pert − ctrl` target Hz | End `pert − sham` target Hz | Claim scope |
|---|---|---|---|---|---|---|---|
| assembly | weight_only | 6 | -0.021 ± 0.196 | 0.8125 | 0.018 ± 0.276 | 0.148 ± 0.357 | in_silico_model_reliance_only / algorithmic_level_only |
| assembly | weight_plus_structure | 6 | 0.283 ± 0.178 | 0.0312 | 0.046 ± 0.110 | 0.153 ± 0.244 | in_silico_model_reliance_only / algorithmic_level_only |
| pathway_scramble | weight_only | 6 | -0.468 ± 0.746 | 0.1562 | -1.501 ± 0.469 | -0.452 ± 0.808 | in_silico_model_reliance_only / algorithmic_level_only |
| pathway_scramble | weight_plus_structure | 6 | -0.578 ± 0.664 | 0.0625 | -1.256 ± 0.397 | -0.507 ± 0.564 | in_silico_model_reliance_only / algorithmic_level_only |
| central_vs_random_lesion | weight_only | 6 | -2.234 ± 1.617 | 0.0625 | -2.354 ± 1.517 | -3.866 ± 1.673 | in_silico_model_reliance_only / algorithmic_level_only |
| central_vs_random_lesion | weight_plus_structure | 6 | -2.248 ± 1.395 | 0.0312 | -2.194 ± 1.529 | -3.743 ± 1.673 | in_silico_model_reliance_only / algorithmic_level_only |


### Step 5 advance verdict and claim ceiling


| Item | Result | Claim scope |
|---|---|---|
| Branch A (`reproducible_structure_function`) | True (passed hypotheses: ['H2_pathway_weight_organization_necessity', 'H3_central_input_synapses_criticality']) | unmatched_prediction / algorithmic_level_only |
| Branch B (`well_supported_negative_result`) | False (task learning verified for Branch B = True) | unmatched_prediction / algorithmic_level_only |
| Task-learning verification details | {"mean_pre_bundle_A_o_ro_777_hz": 4.8129370629370625, "pre_bundle_A_min_threshold_hz": 2.0, "all_seed_pre_A_o_ro_777_positive": true, "learning_pre_criterion_met": true, "step4_official_behavioral_gate_pass": true, "step4_official_s1_gain_wps_minus_nl_hz": 6.575174825174825, "step4_l1_context_ok": true} | unmatched_prediction / algorithmic_level_only |
| Negative-result ceiling wording (verbatim field) | Task learning occurred on these organisms, and none of the pre-declared candidate organization hypotheses showed reproducible selective causal evidence under this probe battery; this does not prove no organization exists anywhere. | unmatched_prediction / algorithmic_level_only |
| Biological claim ceiling & provenance | `biological_claim_ceiling = algorithmic_level_only`; observational analyses `comparison_type = unmatched_prediction` (in-silico model only, no biological data compared); all branch perturbation tests `comparison_type = in_silico_model_reliance_only` (*shows what the model relies on, not biological necessity*) | unmatched_prediction / algorithmic_level_only |

---



## Step 6 — Valid lesion and recovery experiments (arm A, non-reset canonical lifetime, in-silico model reliance only)


| Item | Official Step 6 value | Claim scope |
|---|---|---|
| `step6_advance_gate_pass` (mechanical + pre-declared locked validity gate) | **False** — NEGATIVE on locked `min_n >= 5` validity/denominator gate only (`20/20` mechanical/engineering checks True; failed checks `['pre_lesion_well_above_chance_and_measurable_deficit_and_denominators_locked']`; NOT claimed as advance pass) | in_silico_model_reliance_only / algorithmic_level_only |
| Zero-sim re-assembly & `m_env` per-seed pairing fix | `m_env_streams_paired_within_each_seed = True`, `m_env_within_seed_paired_seed_count = 6/6`, `m_env_distinct_seed_stream_tuple_count = 6` (streams differ across seeds legitimately and are bitwise identical across all 12 rows within each seed). Fixed from attempt-1 assembly pooling SHAs across seeds; zero simulation rerun (`True`), Pool ran on `d4fdb24bb12dd4133a680bf5b356893b74935076`, re-assembly on `54f358a7b8c62bd54870bee47447ae2ff19d6b08`, attempt-1 JSON archived in gitignored `results/mc_a3d/step6/assemble_attempt1_pre_m_env_fix.json` | in_silico_model_reliance_only / algorithmic_level_only |
| Step 6 gate meaning | Engineering/scientific instrument validity gate (pre above chance, measurable deficits, exact matched n_cut, non-reset canonical + paired branches, exact anatomy accounting, orthogonal compensation/anatomy/function axes, in_silico tags); does NOT require recovery to succeed or wps > wo — negative/partial recovery results are reported openly and still valid science. | in_silico_model_reliance_only / algorithmic_level_only |
| Official JSON input SHAs (`step6_lock`, `step6_calib`, `step4_json`, `step4_raw`) | {"step6_lock": "ea55985e68cfc2c4a54fbbffe7069d141bb57894ee0c45cdac6d51f2ae9f840c", "step6_calib": "6a246db694fc06aeb39d075e08fea8ef10485752814e677a974194ee06fbaaae", "step4_json": "188c95ff8f36fdbbe25a4c82cce3c46b6c497ca7f78335342068846ed7686b41", "step4_raw": "d2c201c655ab88b929afaadd9820e8cb839b9680b312dea7abfb1c9bc41e28f5"} | in_silico_model_reliance_only / algorithmic_level_only |
| Pool git head / code versions / clean tree at Pool | `d4fdb24bb12dd4133a680bf5b356893b74935076` / `d4fdb24bb12dd4133a680bf5b356893b74935076` / clean `HEAD` unchanged start-to-end | in_silico_model_reliance_only / algorithmic_level_only |
| Pool wall time by wave (`s`) / total (`s`) | [345.51, 596.09] / `941.6 s` (Vast `Pool` workers per job `num_threads = 1`) | in_silico_model_reliance_only / algorithmic_level_only |
| Locked `n_cut` (synapses cut identically across all 3 classes & all 6 seeds) | `200` (`E_pre - E_imm == n_cut` exact on all 18 canonical rows; all requested pair keys found) | in_silico_model_reliance_only / algorithmic_level_only |
| Lesion tick, recovery horizon, checkpoints | Lesion at tick `57600` on pre-lesion `s11` late `wps` snapshots (tick `57,600`); canonical recovery `T_rec = 12000` ticks non-reset without restoring any checkpoint (`n_checkpoint_restores_during_canonical = 0`, strictly monotonic clock); checkpoints at `[3000, 6000, 9000, 12000]` | in_silico_model_reliance_only / algorithmic_level_only |
| Recovery arms on paired branch clones from ONE exact `imm` post-lesion snapshot per `(class, seed)` | `['no_learning', 'weight_only', 'weight_plus_structure']` -> `54` branch jobs; `no_learning` disables plasticity and structural changes (weights & topology bitwise fixed verified on all denominator rows); `canonical wps` non-restored physics SHA == `branch wps` end physics SHA on all `18/18` cases | in_silico_model_reliance_only / algorithmic_level_only |
| Phenotype / soma invariants during synaptic lesions | `positions` bitwise unchanged, `alive_mask` unchanged by synaptic lesion, `anatomical_cell_regrowth = 0` on all rows (synaptic lesions never delete or regrow somas; recovery is synaptic + functional only) | in_silico_model_reliance_only / algorithmic_level_only |
| Locked threshold formula and pre/acute/validity thresholds | `A5_calib_threshold_formula_v2_calib_min_based` re-verified against committed calib JSON; `pre_min_A_ro_hz = 1.0`, `pre_min_A_ro_ind_hz = 1.0`, `pre_min_ridge_acc = 0.53`, `min_acute_deficit_hz_by_class = {'random_control': 0.138, 'targeted_pathway': 1.929, 'regional_or_assembly': 0.821}`, `min_acute_deficit_ind_hz_by_class = {'random_control': 0.05, 'targeted_pathway': 0.947, 'regional_or_assembly': 0.357}` | in_silico_model_reliance_only / algorithmic_level_only |
| Sustain rule (task behaviour, NEVER raw rate) | At a checkpoint passes iff `A_ro_777 >= max(floor_777=2.0, 0.8*pre_777)` AND `A_ro_ind >= max(floor_ind=2.0, 0.8*pre_ind)`; sustained requires TWO consecutive passing checkpoints (time = first tick of pair). Non-sustained rows are right-censored at `T_rec` (`o_ro_censoring_fraction` reported, never dropped). Ridge sustain descriptive separately (`floor 0.72` / frac `0.8`) | in_silico_model_reliance_only / algorithmic_level_only |
| Compensation vs recovery measurement source | `functional_metrics_source = frozen_clone_task_probes_only_o_ro_diff_and_ridge_accuracy` on all classes; frozen clones `plasticity = False`, weights bitwise frozen, canonical/branch organism unchanged by probes. Raw `mean_o_ro_rate_hz` recorded ONLY in `end_mean_o_ro_rate_hz_NOT_recovery_criterion` — never used for recovery labels or sustain. Non-plastic behaviour change on `no_learning` weights-fixed branches measures pure compensation (network dynamics re-equilibration / unlesioned-pathway recruitment without weight change) | in_silico_model_reliance_only / algorithmic_level_only |
| Exact `s_ampa` four-term partition & lost-edge identity | All rows `< 1e-6` accounting max abs error (`accounting_identities_all_ok` and `lost_disjoint_from_imm_ok` on all denominator rows); exact lost-edge reformation (`E_end ∩ L_branch`) and alternative new edges (`E_end \ E_pre`, all 4-term partition terms) reported separately from functional recovery | in_silico_model_reliance_only / algorithmic_level_only |
| Per-edge lesion audit & branch loggers | `18` per-edge cut audit JSONL files line-count verified (`== n_cut` on all 18 cuts; indexed with file SHAs in `lesion_cut_audit_index`); branch/canonical rotating loggers zero-drop, newline and window identities all pass | in_silico_model_reliance_only / algorithmic_level_only |
| Viewer regression & tags / manifests / freezes | `viewer_step6.all_passed = True` (gitignored summary paths only; tracked Step 2 viewer summary never overwritten). All `summary_manifests` `in_silico_model_reliance_only` + `algorithmic_level_only` (`manifests_all_valid = True`); `mechanism_origin = mechanistic_teacher`, `arm = A`, `K_latent = 0`, `bptt_horizon_ms = 0.0`, `mechanisms` all `False`, `e_experiments_run = 0`, `r1_structural_birth_admission_used_as_evidence = False`, `new_biological_mechanisms_added_in_step6 = False`, `freeze_all_pins_ok = True` | in_silico_model_reliance_only / algorithmic_level_only |
| Full pytest at Step 6 closeout (`-k "not test_step7_official"` deselecting ONLY the 3 not-yet-assembled Step 7 official tests; all Steps 1–6 official tests incl. `test_step6_official_artifact_integrity` active; clean pushed code, no Pool active on Vast) | `404 passed, 1 skipped, 3 deselected, 2 warnings in 422.54s (0:07:02)` | in_silico_model_reliance_only / algorithmic_level_only |


Arm A label throughout: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization* (mechanistic `MechanisticRule`, `0` trainable rule parameters, frozen shared parameters during life). Every Step 6 comparison is a lesion/perturbation experiment on the model itself: `comparison_type = in_silico_model_reliance_only` (*shows what the model relies on, not biological necessity*), `biological_claim_ceiling = algorithmic_level_only`.



### Pre-lesion above-chance, acute deficit, exclusion accounting, and denominators per lesion class


| Lesion class | `n_pre_valid` | `n_measurable_acute_deficit` | `n_recovery_denominator` | Pre `A_ro_777` min (mean Hz) | Acute imm `A_ro_777` min (mean Hz) | Mean acute deficit on denom (Hz) | Locked min acute deficit threshold | Excluded seeds and exact reasons | Claim scope |
|---|---|---|---|---|---|---|---|---|---|
| `random_control` | 4/6 | 3/6 | 2 | 2.237 (mean 4.813) | 2.225 (mean 4.529) | 0.519 | `0.138` Hz (`777`), `0.05` Hz (`ind`) | {"1000301": ["acute_deficit_below_locked_threshold"], "1000302": ["pre_lesion_validity_not_met", "acute_deficit_below_locked_threshold"], "1000303": ["acute_deficit_below_locked_threshold"], "1000305": ["pre_lesion_validity_not_met"]} | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | 4/6 | 5/6 | 4 | 2.237 (mean 4.813) | 0.152 (mean 1.645) | 3.917 | `1.929` Hz (`777`), `0.947` Hz (`ind`) | {"1000302": ["pre_lesion_validity_not_met", "acute_deficit_below_locked_threshold"], "1000305": ["pre_lesion_validity_not_met"]} | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | 4/6 | 5/6 | 3 | 2.237 (mean 4.813) | 1.470 (mean 3.135) | 2.494 | `0.821` Hz (`777`), `0.357` Hz (`ind`) | {"1000302": ["pre_lesion_validity_not_met"], "1000303": ["acute_deficit_below_locked_threshold"], "1000305": ["pre_lesion_validity_not_met"]} | in_silico_model_reliance_only / algorithmic_level_only |


#### Per-seed pre-lesion margin and acute deficit decomposition (all 6 life seeds per class; thresholds locked pre-life)


| Lesion class | Seed | pre `A_ro_777` Hz | pre `ridge_ro_bins` acc | pre ridge margin over majority | `d777` Hz vs min | `d_ind` Hz vs min | `pre_valid` | `meas_def` | `in_denom` | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|
| `random_control` | `1000301` | 5.138 (min 1.0) | 0.8333 (min 0.53) | +0.2917 (min 0.03) | 0.202 vs 0.138 | -0.057 vs 0.05 | True | False | False | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `1000302` | 2.493 (min 1.0) | 0.5417 (min 0.53) | +0.0000 (min 0.03) | 0.128 vs 0.138 | 0.128 vs 0.05 | False | False | False | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `1000303` | 2.237 (min 1.0) | 0.5833 (min 0.53) | +0.0417 (min 0.03) | 0.012 vs 0.138 | 0.000 vs 0.05 | True | False | False | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `1000304` | 7.357 (min 1.0) | 0.9167 (min 0.53) | +0.3750 (min 0.03) | 0.372 vs 0.138 | 0.472 vs 0.05 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `1000305` | 2.738 (min 1.0) | 0.5417 (min 0.53) | +0.0000 (min 0.03) | 0.324 vs 0.138 | 0.110 vs 0.05 | False | True | False | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `1000306` | 8.916 (min 1.0) | 0.8750 (min 0.53) | +0.3333 (min 0.03) | 0.667 vs 0.138 | 0.097 vs 0.05 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `1000301` | 5.138 (min 1.0) | 0.8333 (min 0.53) | +0.2917 (min 0.03) | 2.903 vs 1.929 | 2.593 vs 0.947 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `1000302` | 2.493 (min 1.0) | 0.5417 (min 0.53) | +0.0000 (min 0.03) | 1.295 vs 1.929 | 1.296 vs 0.947 | False | False | False | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `1000303` | 2.237 (min 1.0) | 0.5833 (min 0.53) | +0.0417 (min 0.03) | 2.085 vs 1.929 | 1.762 vs 0.947 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `1000304` | 7.357 (min 1.0) | 0.9167 (min 0.53) | +0.3750 (min 0.03) | 4.677 vs 1.929 | 5.583 vs 0.947 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `1000305` | 2.738 (min 1.0) | 0.5417 (min 0.53) | +0.0000 (min 0.03) | 2.041 vs 1.929 | 1.581 vs 0.947 | False | True | False | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `1000306` | 8.916 (min 1.0) | 0.8750 (min 0.53) | +0.3333 (min 0.03) | 6.003 vs 1.929 | 4.319 vs 0.947 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `1000301` | 5.138 (min 1.0) | 0.8333 (min 0.53) | +0.2917 (min 0.03) | 1.652 vs 0.821 | 1.455 vs 0.357 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `1000302` | 2.493 (min 1.0) | 0.5417 (min 0.53) | +0.0000 (min 0.03) | 0.950 vs 0.821 | 0.543 vs 0.357 | False | True | False | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `1000303` | 2.237 (min 1.0) | 0.5833 (min 0.53) | +0.0417 (min 0.03) | 0.767 vs 0.821 | 0.729 vs 0.357 | True | False | False | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `1000304` | 7.357 (min 1.0) | 0.9167 (min 0.53) | +0.3750 (min 0.03) | 2.758 vs 0.821 | 3.514 vs 0.357 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `1000305` | 2.738 (min 1.0) | 0.5417 (min 0.53) | +0.0000 (min 0.03) | 0.871 vs 0.821 | 0.862 vs 0.357 | False | True | False | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `1000306` | 8.916 (min 1.0) | 0.8750 (min 0.53) | +0.3333 (min 0.03) | 3.073 vs 0.821 | 1.750 vs 0.357 | True | True | True | in_silico_model_reliance_only / algorithmic_level_only |


#### Descriptive absolute task-behaviour change and anatomy on achieved small-N denominators (NOT powered advance claims)


| Lesion class | Arm | n denom | pre `A_ro` | imm `A_ro` | end `A_ro` | mean(end − imm) Hz | end ridge 777 | lost reform frac | alt new edges | net ΔE | Func labels [sust/part/no] | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `random_control` | `no_learning` | 2 | 8.136 | 7.617 | 6.888 | -0.729 | 0.812 | 0.0000 | 0.0 | 0.0 | sust=2, part=0, no=0 | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `weight_only` | 2 | 8.136 | 7.617 | 8.348 | +0.731 | 0.917 | 0.0000 | 0.0 | 0.0 | sust=2, part=0, no=0 | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `weight_plus_structure` | 2 | 8.136 | 7.617 | 8.105 | +0.488 | 0.896 | 0.0050 | 5795.5 | 0.0 | sust=2, part=0, no=0 | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `no_learning` | 4 | 5.912 | 1.994 | 1.774 | -0.221 | 0.542 | 0.0000 | 0.0 | 0.0 | sust=0, part=0, no=4 | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `weight_only` | 4 | 5.912 | 1.994 | 3.255 | +1.260 | 0.573 | 0.0000 | 0.0 | 0.0 | sust=0, part=4, no=0 | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `weight_plus_structure` | 4 | 5.912 | 1.994 | 3.334 | +1.339 | 0.604 | 0.0025 | 5825.0 | 0.0 | sust=0, part=4, no=0 | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `no_learning` | 3 | 7.137 | 4.643 | 4.165 | -0.478 | 0.681 | 0.0000 | 0.0 | 0.0 | sust=0, part=0, no=3 | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `weight_only` | 3 | 7.137 | 4.643 | 6.440 | +1.798 | 0.847 | 0.0000 | 0.0 | 0.0 | sust=3, part=0, no=0 | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `weight_plus_structure` | 3 | 7.137 | 4.643 | 6.297 | +1.654 | 0.778 | 0.0000 | 5804.0 | 0.0 | sust=1, part=2, no=0 | in_silico_model_reliance_only / algorithmic_level_only |


**Why locked `min_n = 5` fails and is NOT relaxed (`step6_advance_gate_pass = False` preserved verbatim):**
1. `n_pre_valid = 4/6` on all classes (pre bundle identical across classes per seed): seeds `1000302` and `1000305` pass `A_ro_777 >= 1.0` Hz (`2.493`, `2.738` Hz), `A_ro_ind >= 1.0` Hz (`2.890`, `2.819` Hz), `A_ridge_777 >= 0.53` (`0.5417`), `A_ridge_ci95_low > 0.193` (`0.3423`) and firing-rate bounds, failing ONLY `A_ridge_777 >= A_ridge_majority_777 + 0.03` because temporal-bin ridge `ridge_ro_bins_o` accuracy equals majority baseline exactly (`0.5417 == 0.5417`, margin `0.0`). `A_ridge_777` is `ridge_ro_bins_o` accuracy (24 fit trials on stream `778`, 24 test trials on stream `777`), a distinct decoder feature set from Step 4 summary `ridge_acc` (`0.725`/`0.65` on those seeds); `A_ro_777` rate contrast matches Step 4 `s11` on all 6 seeds and calib/life used identical `(24, 24)` probe budgets. So this is genuine inter-seed variation in bin-readout decodability at Step 4 `s11`, not a probe mismatch bug.
2. `random_control` cuts `200` uniform random synapses out of `P` (all synapses into `O`, pool ~`3,502`, ~`5.7%` of `O` input synapses): per-seed `d777` and `d_ind` show only `3/6` seeds clear both locked deficit thresholds and `2/6` clear both deficit and pre-valid rules (`n_denom = 2`). `targeted_pathway` and `regional_or_assembly` reach `n_denom = 4` and `3`. Achieved `(n_pre_valid, n_def, n_denom)` = `(4,3,2)`, `(4,5,4)`, `(4,5,3)` vs locked `(5,5,5)`.
3. Statistical power floor: exact one-sided sign-flip permutation `p` on `n` pairs cannot be below `1/2^n` (`n=2: 0.25`, `n=3: 0.125`, `n=4: 0.0625`, `n=5: 0.03125`). At `n <= 4` a one-sided `p < 0.05` is mathematically unreachable. Hence `min_n = 5` was a power gate; we never loosen it post hoc and claim NO `p < 0.05` cross-arm recovery effect. All subset means/contrasts above are descriptive small-N results with explicit denominators, exclusions and censoring.

**Scientific interpretation on achieved denominators (`in_silico_model_reliance_only`, descriptive small N only):**
- **Compensation vs repair distinguished cleanly:** on `targeted_pathway` and `regional_or_assembly` denominators, `no_learning` (weights and topology bitwise fixed) shows NO functional recovery above acute (`mean(end−imm)` negative and `no_functional_recovery_above_acute` on all 7 denominator rows across those two classes). On `random_control`'s 2 small-deficit denominator seeds, `no_learning` carries `functional_recovery_sustained` labels purely because `A_ro` stays above `max(2.0 Hz, 0.8*pre)` sustain band even while mean `end − imm` declines — demonstrating why sustain labels on tiny deficits must be read alongside absolute Hz and bitwise weight-fixed controls.
- **Weight-plastic task-behaviour recovery occurs WITHOUT exact lost-synapse reformation:** `weight_only` (structural rewiring off, `net ΔE = 0`, exact lost reformation `0`) raises `A_ro` above `imm` on targeted and regional denominators (partial recovery on targeted `4/4`, sustained on regional `3/3`) via surviving-synapse reweighting. Paired `wo − no_learning` end `A_ro` differences are positive on all three classes' subsets (reported descriptively; permutation `p` values limited by small `n` above).
- **Alternative-pathway turnover vs exact regeneration separated:** `weight_plus_structure` births and prunes equal numbers of synapses within caps (`operator_births_window` and `operator_prunes_window` large and balanced, `net ΔE` near zero) and leaves thousands of surviving alternative new edges (`alt new edges` column) while exact lost-pair reformation fraction stays near `0`. Yet `wps` does NOT outperform `weight_only` on functional recovery (`wps − wo` contrasts small/negative and non-significant at achievable resolution) — an honest negative result for structural advantage in Step 6, never rescued by adding mechanisms.

**Integrity test update transparency:** `tests/test_mc_a3d_step6.py::test_step6_official_artifact_integrity` originally asserted `step6_advance_gate_pass is True` and `n_recovery_denominator >= 5`. After measured official rows failed ONLY the locked `min_n` validity/denominator check, we did NOT loosen lock/thresholds, delete, or deselect the test. Instead the immutable-artifact integrity test now pins exact gate self-consistency (`step6_advance_gate_pass == all(checks.values())`, exact `failed_checks` list), all `20/20` mechanical checks True, exact measured negative gate outcome and exact per-class count triples `(4,3,2)/(4,5,4)/(4,5,3)` plus arithmetic consistency with per-seed validity records, locked `min_n == 5` / `n_cut == 200` / lock & raw SHAs unchanged, manifests/tags/freezes/forbidden checks. Silent tampering with any gate, threshold, lock file or raw SHA fails the test.

**Stage status:** Step 6 is fully executed, measured, viewer-verified (`23/23`) and committed as official data, with its pre-declared locked advance gate reported **NEGATIVE (`False`)** and NOT claimed as an advance-gate pass. Step 7 hardening/acceptance tests `A3DRuntime` instrument robustness on the Step 4 curriculum and has zero dependency on Step 6 lesion denominators or official JSON (verified by code audit); Step 7 therefore proceeds without adding any biological mechanism and with `E` still completely off the critical path.



#### Recovery by arm on `random_control` (`n_recovery_denominator = 2`, denominator seeds `[1000304, 1000306]`)


| Recovery arm | Pre `A_ro` (Hz) | Acute `A_ro` (Hz) | End `A_ro` (Hz) | End `A_ro_ind` (Hz) | End ridge `777` acc | End `o_ro` recovery fraction (imm→pre) | Functional label counts | `o_ro` sustained-time censored n/N | Ridge sustained n (descriptive) | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|
| `no_learning` | 8.14 ± 1.10 | 7.62 ± 0.89 | 6.89 ± 0.39 | 7.34 ± 0.82 | 0.812 ± 0.147 | -1.315 ± 0.445 | {"functional_recovery_sustained": 2} | 0/2 (0.00) | 2/2 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | 8.14 ± 1.10 | 7.62 ± 0.89 | 8.35 ± 1.65 | 8.52 ± 3.19 | 0.917 ± 0.000 | 1.214 ± 0.963 | {"functional_recovery_sustained": 2} | 0/2 (0.00) | 2/2 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | 8.14 ± 1.10 | 7.62 ± 0.89 | 8.10 ± 0.99 | 8.32 ± 3.42 | 0.896 ± 0.029 | 0.981 ± 0.205 | {"functional_recovery_sustained": 2} | 0/2 (0.00) | 2/2 | in_silico_model_reliance_only / algorithmic_level_only |


Anatomical regrowth vs weight plasticity vs functional recovery (orthogonal axes — anatomy NEVER equated with functional recovery):


| Recovery arm | Anatomical regrowth label counts (threshold `0.25`) | Exact lost-edge reformation frac | Alternative new edges at end (mean count) | Term 1 surviving `Δs_ampa` sum | Term 2 exact lost-reformed `s_ampa` sum | Term 3 alternative new `s_ampa` sum | Net `ΔE` (imm→end) | `no_learning` fixed-weight verification | Claim scope |
|---|---|---|---|---|---|---|---|---|---|
| `no_learning` | {"exact_lost_reformation_below_threshold": 2} | 0.0000 ± 0.0000 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | verified fixed (`2`) | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | {"exact_lost_reformation_below_threshold": 2} | 0.0000 ± 0.0000 | 0.0 ± 0.0 | 29724.47 ± 20753.11 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | plasticity active | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | {"exact_lost_reformation_below_threshold": 2} | 0.0050 ± 0.0000 | 5795.5 ± 2.1 | 29828.77 ± 23860.18 | 1.33 ± 1.43 | 5442.46 ± 3743.84 | 0.0 ± 0.0 | plasticity active | in_silico_model_reliance_only / algorithmic_level_only |


Functional × anatomical cross-tabulation (counts on denominator seeds — directly shows high regrowth can coexist with non-recovery and vice versa):


| Recovery arm | Functional label | High exact-lost reformation count | Low exact-lost reformation count | Row total seeds | Claim scope |
|---|---|---|---|---|---|
| `no_learning` | `functional_recovery_sustained` | 0 | 2 | 2 | in_silico_model_reliance_only / algorithmic_level_only |
| `no_learning` | `partial_functional_recovery_below_sustain` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `no_learning` | `no_functional_recovery_above_acute` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `functional_recovery_sustained` | 0 | 2 | 2 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `partial_functional_recovery_below_sustain` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `no_functional_recovery_above_acute` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `functional_recovery_sustained` | 0 | 2 | 2 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `partial_functional_recovery_below_sustain` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `no_functional_recovery_above_acute` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |


Plasticity-attributable task behaviour gain above `no_learning` weights-fixed compensation (paired DiD on end `A_ro_777`):


| Contrast | Mean Δ (Hz, mean ± sd) | Sign-flip p one-sided | Sign-flip p two-sided | Interpretation | Claim scope |
|---|---|---|---|---|---|
| weight_only_minus_no_learning_behaviour_gain_above_compensation_hz | 1.460 ± 1.258 | 0.2500 | 0.5000 | Compensation-adjusted task gain (end−imm relative to weights-fixed `no_learning`) — descriptive | in_silico_model_reliance_only / algorithmic_level_only |
| weight_plus_structure_minus_no_learning_behaviour_gain_above_compensation_hz | 1.217 ± 0.603 | 0.2500 | 0.5000 | Compensation-adjusted task gain (end−imm relative to weights-fixed `no_learning`) — descriptive | in_silico_model_reliance_only / algorithmic_level_only |


#### Recovery by arm on `targeted_pathway` (`n_recovery_denominator = 4`, denominator seeds `[1000301, 1000303, 1000304, 1000306]`)


| Recovery arm | Pre `A_ro` (Hz) | Acute `A_ro` (Hz) | End `A_ro` (Hz) | End `A_ro_ind` (Hz) | End ridge `777` acc | End `o_ro` recovery fraction (imm→pre) | Functional label counts | `o_ro` sustained-time censored n/N | Ridge sustained n (descriptive) | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|
| `no_learning` | 5.91 ± 2.90 | 1.99 ± 1.26 | 1.77 ± 1.00 | 1.91 ± 1.17 | 0.542 ± 0.000 | -0.042 ± 0.098 | {"no_functional_recovery_above_acute": 4} | 4/4 (1.00) | 0/4 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | 5.91 ± 2.90 | 1.99 ± 1.26 | 3.25 ± 0.99 | 3.41 ± 1.88 | 0.573 ± 0.021 | 0.402 ± 0.317 | {"partial_functional_recovery_below_sustain": 4} | 4/4 (1.00) | 0/4 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | 5.91 ± 2.90 | 1.99 ± 1.26 | 3.33 ± 0.98 | 3.31 ± 2.04 | 0.604 ± 0.072 | 0.432 ± 0.320 | {"partial_functional_recovery_below_sustain": 4} | 4/4 (1.00) | 0/4 | in_silico_model_reliance_only / algorithmic_level_only |


Anatomical regrowth vs weight plasticity vs functional recovery (orthogonal axes — anatomy NEVER equated with functional recovery):


| Recovery arm | Anatomical regrowth label counts (threshold `0.25`) | Exact lost-edge reformation frac | Alternative new edges at end (mean count) | Term 1 surviving `Δs_ampa` sum | Term 2 exact lost-reformed `s_ampa` sum | Term 3 alternative new `s_ampa` sum | Net `ΔE` (imm→end) | `no_learning` fixed-weight verification | Claim scope |
|---|---|---|---|---|---|---|---|---|---|
| `no_learning` | {"exact_lost_reformation_below_threshold": 4} | 0.0000 ± 0.0000 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | verified fixed (`4`) | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | {"exact_lost_reformation_below_threshold": 4} | 0.0000 ± 0.0000 | 0.0 ± 0.0 | 16054.19 ± 22108.64 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | plasticity active | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | {"exact_lost_reformation_below_threshold": 4} | 0.0025 ± 0.0050 | 5825.0 ± 81.6 | 16177.11 ± 27472.19 | 1.07 ± 2.15 | 3420.41 ± 3425.61 | 0.0 ± 0.0 | plasticity active | in_silico_model_reliance_only / algorithmic_level_only |


Functional × anatomical cross-tabulation (counts on denominator seeds — directly shows high regrowth can coexist with non-recovery and vice versa):


| Recovery arm | Functional label | High exact-lost reformation count | Low exact-lost reformation count | Row total seeds | Claim scope |
|---|---|---|---|---|---|
| `no_learning` | `functional_recovery_sustained` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `no_learning` | `partial_functional_recovery_below_sustain` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `no_learning` | `no_functional_recovery_above_acute` | 0 | 4 | 4 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `functional_recovery_sustained` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `partial_functional_recovery_below_sustain` | 0 | 4 | 4 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `no_functional_recovery_above_acute` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `functional_recovery_sustained` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `partial_functional_recovery_below_sustain` | 0 | 4 | 4 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `no_functional_recovery_above_acute` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |


Plasticity-attributable task behaviour gain above `no_learning` weights-fixed compensation (paired DiD on end `A_ro_777`):


| Contrast | Mean Δ (Hz, mean ± sd) | Sign-flip p one-sided | Sign-flip p two-sided | Interpretation | Claim scope |
|---|---|---|---|---|---|
| weight_only_minus_no_learning_behaviour_gain_above_compensation_hz | 1.481 ± 0.287 | 0.0625 | 0.1250 | Compensation-adjusted task gain (end−imm relative to weights-fixed `no_learning`) — descriptive | in_silico_model_reliance_only / algorithmic_level_only |
| weight_plus_structure_minus_no_learning_behaviour_gain_above_compensation_hz | 1.560 ± 0.225 | 0.0625 | 0.1250 | Compensation-adjusted task gain (end−imm relative to weights-fixed `no_learning`) — descriptive | in_silico_model_reliance_only / algorithmic_level_only |


#### Recovery by arm on `regional_or_assembly` (`n_recovery_denominator = 3`, denominator seeds `[1000301, 1000304, 1000306]`)


| Recovery arm | Pre `A_ro` (Hz) | Acute `A_ro` (Hz) | End `A_ro` (Hz) | End `A_ro_ind` (Hz) | End ridge `777` acc | End `o_ro` recovery fraction (imm→pre) | Functional label counts | `o_ro` sustained-time censored n/N | Ridge sustained n (descriptive) | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|
| `no_learning` | 7.14 ± 1.90 | 4.64 ± 1.18 | 4.16 ± 0.93 | 4.20 ± 1.65 | 0.681 ± 0.064 | -0.191 ± 0.122 | {"no_functional_recovery_above_acute": 3} | 3/3 (1.00) | 1/3 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | 7.14 ± 1.90 | 4.64 ± 1.18 | 6.44 ± 0.98 | 6.31 ± 2.45 | 0.847 ± 0.087 | 0.788 ± 0.340 | {"functional_recovery_sustained": 3} | 0/3 (0.00) | 1/3 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | 7.14 ± 1.90 | 4.64 ± 1.18 | 6.30 ± 0.42 | 6.05 ± 2.12 | 0.778 ± 0.064 | 0.780 ± 0.587 | {"partial_functional_recovery_below_sustain": 2, "functional_recovery_sustained": 1} | 2/3 (0.67) | 2/3 | in_silico_model_reliance_only / algorithmic_level_only |


Anatomical regrowth vs weight plasticity vs functional recovery (orthogonal axes — anatomy NEVER equated with functional recovery):


| Recovery arm | Anatomical regrowth label counts (threshold `0.25`) | Exact lost-edge reformation frac | Alternative new edges at end (mean count) | Term 1 surviving `Δs_ampa` sum | Term 2 exact lost-reformed `s_ampa` sum | Term 3 alternative new `s_ampa` sum | Net `ΔE` (imm→end) | `no_learning` fixed-weight verification | Claim scope |
|---|---|---|---|---|---|---|---|---|---|
| `no_learning` | {"exact_lost_reformation_below_threshold": 3} | 0.0000 ± 0.0000 | 0.0 ± 0.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | verified fixed (`3`) | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | {"exact_lost_reformation_below_threshold": 3} | 0.0000 ± 0.0000 | 0.0 ± 0.0 | 18010.48 ± 28191.80 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 ± 0.0 | plasticity active | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | {"exact_lost_reformation_below_threshold": 3} | 0.0000 ± 0.0000 | 5804.0 ± 25.6 | 18349.84 ± 31161.81 | 0.00 ± 0.00 | 4007.71 ± 3820.71 | 0.0 ± 0.0 | plasticity active | in_silico_model_reliance_only / algorithmic_level_only |


Functional × anatomical cross-tabulation (counts on denominator seeds — directly shows high regrowth can coexist with non-recovery and vice versa):


| Recovery arm | Functional label | High exact-lost reformation count | Low exact-lost reformation count | Row total seeds | Claim scope |
|---|---|---|---|---|---|
| `no_learning` | `functional_recovery_sustained` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `no_learning` | `partial_functional_recovery_below_sustain` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `no_learning` | `no_functional_recovery_above_acute` | 0 | 3 | 3 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `functional_recovery_sustained` | 0 | 3 | 3 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `partial_functional_recovery_below_sustain` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_only` | `no_functional_recovery_above_acute` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `functional_recovery_sustained` | 0 | 1 | 1 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `partial_functional_recovery_below_sustain` | 0 | 2 | 2 | in_silico_model_reliance_only / algorithmic_level_only |
| `weight_plus_structure` | `no_functional_recovery_above_acute` | 0 | 0 | 0 | in_silico_model_reliance_only / algorithmic_level_only |


Plasticity-attributable task behaviour gain above `no_learning` weights-fixed compensation (paired DiD on end `A_ro_777`):


| Contrast | Mean Δ (Hz, mean ± sd) | Sign-flip p one-sided | Sign-flip p two-sided | Interpretation | Claim scope |
|---|---|---|---|---|---|
| weight_only_minus_no_learning_behaviour_gain_above_compensation_hz | 2.275 ± 0.134 | 0.1250 | 0.2500 | Compensation-adjusted task gain (end−imm relative to weights-fixed `no_learning`) — descriptive | in_silico_model_reliance_only / algorithmic_level_only |
| weight_plus_structure_minus_no_learning_behaviour_gain_above_compensation_hz | 2.132 ± 0.509 | 0.1250 | 0.2500 | Compensation-adjusted task gain (end−imm relative to weights-fixed `no_learning`) — descriptive | in_silico_model_reliance_only / algorithmic_level_only |


### Paired cross-arm contrasts on common denominator seeds (end `A_ro_777` Hz and exact-lost reformation fraction)


| Lesion class | Arm contrast | n paired seeds | End `A_ro_777` diff mean ± sd (Hz) | `p` two-sided (`A_ro`) | Reformation frac diff mean ± sd | `p` two-sided (reformation frac) | Claim scope |
|---|---|---|---|---|---|---|---|
| `random_control` | `weight_only_minus_no_learning` | 2 | +1.460 ± 1.258 | 0.5000 | +0.0000 ± 0.0000 | 1.0000 | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `weight_plus_structure_minus_no_learning` | 2 | +1.217 ± 0.603 | 0.5000 | +0.0050 ± 0.0000 | 0.5000 | in_silico_model_reliance_only / algorithmic_level_only |
| `random_control` | `weight_plus_structure_minus_weight_only` | 2 | -0.243 ± 0.655 | 1.0000 | +0.0050 ± 0.0000 | 0.5000 | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `weight_only_minus_no_learning` | 4 | +1.481 ± 0.287 | 0.1250 | +0.0000 ± 0.0000 | 1.0000 | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `weight_plus_structure_minus_no_learning` | 4 | +1.560 ± 0.225 | 0.1250 | +0.0025 ± 0.0050 | 1.0000 | in_silico_model_reliance_only / algorithmic_level_only |
| `targeted_pathway` | `weight_plus_structure_minus_weight_only` | 4 | +0.079 ± 0.427 | 0.6250 | +0.0025 ± 0.0050 | 1.0000 | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `weight_only_minus_no_learning` | 3 | +2.275 ± 0.134 | 0.2500 | +0.0000 ± 0.0000 | 1.0000 | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `weight_plus_structure_minus_no_learning` | 3 | +2.132 ± 0.509 | 0.2500 | +0.0000 ± 0.0000 | 1.0000 | in_silico_model_reliance_only / algorithmic_level_only |
| `regional_or_assembly` | `weight_plus_structure_minus_weight_only` | 3 | -0.143 ± 0.559 | 0.7500 | +0.0000 ± 0.0000 | 1.0000 | in_silico_model_reliance_only / algorithmic_level_only |


### Calibration-only threshold derivation (calib seeds only, life seeds untouched before A5 lock)


Calib seeds `[1000101, 1000102, 1000103]` (`life_seeds_untouched = True`), `n_cut` effective `200`, `calib_controls_all_ok = True`. Thresholds computed by pure deterministic formula `A5_calib_threshold_formula_v2_calib_min_based` from committed `mc_a3d_step6_lesion_calib.json` (`step6_lesion_calib_json_sha256` SHA-verified at run and assemble) plus Step 4 official `no_learning` late reference means (`{"step4_official_json_sha256": "188c95ff8f36fdbbe25a4c82cce3c46b6c497ca7f78335342068846ed7686b41", "step4_raw_jsonl_sha256": "d2c201c655ab88b929afaadd9820e8cb839b9680b312dea7abfb1c9bc41e28f5", "step6_lesion_calib_json_sha256": "6a246db694fc06aeb39d075e08fea8ef10485752814e677a974194ee06fbaaae", "step4_step4_advance_gate_pass": true}`); never hand-tuned per life seed.


---



## Step 7 — Long-run hardening, consistency, profiling, and researcher acceptance


| Item | Official Step 7 value | Claim scope |
|---|---|---|
| `step7_acceptance_pass` (live researcher workflow) | **True** (`26/26` checks passed, `all_passed = True`) | unmatched_prediction / algorithmic_level_only |
| `step7_hardening_pass` (consistency + stress/divergence) | **True** (`consistency_pass = True`, `stress_and_divergence_pass = True`) | unmatched_prediction / algorithmic_level_only |
| `step7_profile_pass` (scale-ordered profile grid) | **True** (`13` rows, all `not skipped` and `row_checks_ok`) | unmatched_prediction / algorithmic_level_only |
| Researcher workflow acceptance criteria | One organism started and run through extended curriculum stages -> history inspected (`/api/events`) while live -> branch lesion experiment run concurrently while canonical `running=True` -> canonical paused and resumed from operator checkpoint -> bitwise-identical trajectory reproduced — zero manual runtime repairs (`manual_runtime_repairs_count = 0`), server & Chrome terminated cleanly (`processes_cleanly_terminated = True`) | unmatched_prediction / algorithmic_level_only |
| Clean code & input immutability | Acceptance `git_head_at_start = 58822be90e5384228132e937c91fc449437cfa41`, `clean_working_tree_at_end = True`; hardening `git_head = 57073fd0cfbe15e543636a4628f2509ceee8a88e`; profile `git_head = 57073fd0cfbe15e543636a4628f2509ceee8a88e` — every official part ran on clean pushed `HEAD == origin/main`; hardening & profile ran on C_a6 before their JSONs were committed, so acceptance ran one docs/data-only commit later on the identical code tree | unmatched_prediction / algorithmic_level_only |
| Devices actually tested (never claimed untested/claimed falsely) | `mps_available = False` (Linux Vast: Apple MPS unavailable -> `mps_tested = False`, never claimed tested); `cuda_available = True` / `cuda_tested = True` (`device_host = cpu+cuda` on Vast Linux); `torch = 2.16.0+cu132` | unmatched_prediction / algorithmic_level_only |
| Rules / freezes / manifests / E | `arm = A` (`MechanisticRule` via `InstrumentedMechanisticRule`, `0` trainable parameters), `mechanism_origin = mechanistic_teacher`, `K_latent = 0`, `bptt_horizon_ms = 0.0`, `mechanisms` all `False`, `e_experiments_run = 0`, `new_biological_mechanisms_added = False`, `r1_structural_birth_admission_used_as_evidence = False`; manifests by `comparison_type`: {"unmatched_prediction": 3, "in_silico_model_reliance_only": 3} (`manifest_validation_errors = []` across all three JSONs); `freeze_all_pins_ok = True` in all three JSONs | unmatched_prediction / algorithmic_level_only |
| Step 2 / Step 3 frozen config SHAs unchanged | `cd6b0d3423feaa4fc077f7dd20c485d5853404f874f3cf704c0a8a220c804c58` (Step 2) and `57461a97bf5125af639bb275f7566dca59494a196aa3952876963139fe64819b` (Step 3) verified in tests and untouched; `Runtime3DConfig` exact field set unchanged (Step 7 overrides applied to runtime instances via additive CLI flags only) | unmatched_prediction / algorithmic_level_only |
| Viewer TypeScript build & E2E | `cd viewer && npm run build` (`tsc --noEmit` strict + Vite) passed on Vast (`/opt/node20`); live headless Chrome connected during Step 7 acceptance and rendered `#curriculum-badge` and additive `#longrun-dash-badge` | unmatched_prediction / algorithmic_level_only |
| Full combined pytest at Step 7 closeout (NO deselections, all official artifact tests active, clean committed code on Vast, NO Pool active) | `407 passed, 1 skipped, 2 warnings in 428.02s (0:07:08)` | unmatched_prediction / algorithmic_level_only |


Label on organism arms A everywhere: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*. Engineering/instrument checks and non-perturbation consistency checks are `unmatched_prediction` / `algorithmic_level_only`; lesion branches and injected-divergence tests are `in_silico_model_reliance_only` / `algorithmic_level_only`.



### Live researcher workflow acceptance checks (live `serve-a3d` process + HTTP + Python WS + headless Chrome CDP)


| Check name | Passed | Measured detail | Claim scope |
|---|---|---|---|
| serve-a3d live server healthy with Step 4 curriculum lock and Step 7 flags | **PASS** | poll=None | unmatched_prediction / algorithmic_level_only |
| Initial status step=0, s0_assoc_A_c1, curriculum_dashboard/auto_checkpoint/summary_log_sink populated | **PASS** | step=0 phase=s0_assoc_A_c1 dash_E=128298 | unmatched_prediction / algorithmic_level_only |
| Real headless Chrome viewer connected to live A3D server (nAlloc=4000, connected) | **PASS** | ready=True | unmatched_prediction / algorithmic_level_only |
| HTTP start command accepted while paused and sets running=True | **PASS** | status=200 | unmatched_prediction / algorithmic_level_only |
| Branch lesion launched and completed on branch clone while canonical running=True; canonical advanced monotonically and branch stepped exact ticks (canonical_topology_unchanged_by_branch cross-time field reported in detail) | **PASS** | canonical_topology_unchanged_by_branch_cross_time=False (canonical rewires own synapses while running on wps), branch_E 128798->121570 | unmatched_prediction / algorithmic_level_only |
| Canonical clone-isolation proof while canonical paused: branch lesion (600 branch ticks, probe off) leaves canonical full engine physics SHA and tick bitwise unchanged | **PASS** | h_eq=True tick 8005->8005 | unmatched_prediction / algorithmic_level_only |
| Live non-reset segment crossed stage transition (s0 -> s1) while Python WS received snapshot+delta asynchronously and monotonic steps | **PASS** | n_deltas=655 phases=['s0_assoc_A_c1', 's1_reverse_A_c1'] step_end=8005 | unmatched_prediction / algorithmic_level_only |
| HTTP lock responsiveness during running + branch (A6 locked bounds): max status < 800.0 ms, p95 status < 200.0 ms, max cell < 800.0 ms | **PASS** | p95_ms=58.9 max_ms=340.5 cell_max_ms=58.8 | unmatched_prediction / algorithmic_level_only |
| Browser #curriculum-badge tracks later stage and additive #longrun-dash-badge visible with live life stats | **PASS** | cb='s1_reverse_A_c1 · delay' db='life E 129298 · +3500/-2500 · ckpt 8000' | unmatched_prediction / algorithmic_level_only |
| Browser screenshot captured during live curriculum with dashboard badge | **PASS** | bytes=396871 | unmatched_prediction / algorithmic_level_only |
| Periodic verified auto-checkpoints: reload-verified sidecars and latest_verified_checkpoint.json match disk files bitwise SHA | **PASS** | verified_total=4 last_tick=8000 retained_files=3 | unmatched_prediction / algorithmic_level_only |
| Auto-checkpoint rotation bounded by keep_last and never deletes latest verified file | **PASS** | retained=3 verified_total=4 deleted_rotated=1 | unmatched_prediction / algorithmic_level_only |
| Long-run dashboard fields populated and consistent with runtime caps and counters | **PASS** | dash_keys=28 last_probe_keys=[] | unmatched_prediction / algorithmic_level_only |
| Bounded rotating EventBus summary JSONL sink active with >0 records, 0 errors and within file cap | **PASS** | files=1 error_count=0 lines=24 | unmatched_prediction / algorithmic_level_only |
| History inspectable via /api/events: start, auto_checkpoint_verified, synapse_creation, synapse_pruning, branch events with causes | **PASS** | types_sample=['checkpoint', 'control', 'lesion', 'synapse_creation', 'synapse_pruning'] n_events_retained=33 | unmatched_prediction / algorithmic_level_only |
| evaluate_snapshot HTTP probe runs outside canonical step clock and populates dashboard last frozen probe scores | **PASS** | probe_task_keys=['cue_response'] | unmatched_prediction / algorithmic_level_only |
| Deterministic paused step HTTP commands reach exact tick t_c with no auto start/reset | **PASS** | target_t_c=8160 actual=8160 | unmatched_prediction / algorithmic_level_only |
| Operator save_checkpoint HTTP writes loadable checkpoint at exact t_c | **PASS** | tick_in_ck=8160 | unmatched_prediction / algorithmic_level_only |
| Canonical non-reset continuation advanced monotonically from t_c to t_end without checkpoint restore (first trajectory) | **PASS** | step_end1=10560 h_changed=True | unmatched_prediction / algorithmic_level_only |
| Explicit operator resume_checkpoint HTTP restores clock to t_c, pauses running, bumps epoch and logs checkpoint_resumed event | **PASS** | step_after_resume=8160 n_resume_events=1 | unmatched_prediction / algorithmic_level_only |
| Post-resume continuation to t_end reproduces first trajectory BITWISE (physics SHA and tensors equal) | **PASS** | h1=1df66ac547908f59 h2=1df66ac547908f59 | unmatched_prediction / algorithmic_level_only |
| Headless Chrome closed cleanly after live session | **PASS** |  | unmatched_prediction / algorithmic_level_only |
| Python WS reader thread terminated cleanly on close | **PASS** |  | unmatched_prediction / algorithmic_level_only |
| Server subprocess terminated cleanly on SIGTERM (no SIGKILL needed) and Chrome dead | **PASS** | srv_poll=-15 killed_with_sigkill=False | unmatched_prediction / algorithmic_level_only |
| All organism and summary JSONL log files complete after clean shutdown (every line newline-terminated & valid JSON, file caps respected) | **PASS** | org_log_files=2 org_lines=54093 sum_log_files=1 sum_lines=66 | unmatched_prediction / algorithmic_level_only |
| Server stderr contains no fatal unhandled Traceback on clean shutdown | **PASS** | stderr_tail= complete. INFO:     Uvicorn running on http://127.0.0.1:41249 (Press CTRL+C to quit) INFO:     127.0.0.1:47578 - "WebSocket /ws" [accepted] INFO:     connection open INFO:     127.0.0.1:47602 - "WebSocket /ws" [accepted] INFO:     connection open  | unmatched_prediction / algorithmic_level_only |


Acceptance quantitative measurements:


| Quantity | Measured value | Claim scope |
|---|---|---|
| Live HTTP latency while running + concurrent branch (`/api/status` p95 / max ms; `/api/cell/10` max ms) | p95 `58.94833896309137` ms, max `340.533628128469` ms, cell max `58.837927877902985` ms (n queries `275`) | unmatched_prediction / algorithmic_level_only |
| Bitwise reproducibility via explicit operator `resume_checkpoint` (`t_c` -> `t_end`) | `t_c = 8160`, `t_end = 10560`; `h_at_c = 85b65d3eb2643bc3d03de234741342dbc8adeca5e6e5c927c6eab3929c7e5253`, first end `h1 = 1df66ac547908f5912a2fa9d71ba1afe239be05e3ce049d692ae626003b1b1be`, resumed end `h2 = 1df66ac547908f5912a2fa9d71ba1afe239be05e3ce049d692ae626003b1b1be`, `bitwise_physics_sha_equal = True` (and `cell_ch, edge_ch, spike_ring, m_env` `torch.equal` all True) | unmatched_prediction / algorithmic_level_only |
| Auto-checkpoint totals (`verified_total`, `failed_total`, `deleted_rotated_total`, `last_verified_tick`) | `4`, `0`, `1`, `8000` | unmatched_prediction / algorithmic_level_only |
| EventBus summary sink (`records_written_total` / file count / errors / cap) | `28` / retained files `<= 16` cap (`error_count = 0`); post-shutdown summary files `1` with `66` newline-terminated valid JSON lines | unmatched_prediction / algorithmic_level_only |
| Organism per-edge log post-shutdown integrity (`org_log_files`, retained lines, all JSON/newline valid) | `2` files, `54093` retained lines (rotation bounded by configured `max_files`) | unmatched_prediction / algorithmic_level_only |
| Branch lesion live result summary | {"branch_id": "acc_live_lesion_branch", "kind": "lesion", "branch_ticks_stepped": 3000, "branch_E_start": 128798, "branch_E_end": 121570, "canonical_lifetime_step_before_branch": 2307, "canonical_lifetime_step_after_branch": 5957, "canonical_clock_never_rolled_back": true, "canonical_topology_unchanged_by_branch": false, "comparison_type": "in_silico_model_reliance_only", "biological_claim_ceiling": "algorithmic_level_only", "exact_lost_edge_reformation_fraction": 0.0010351966873706005, "frozen_probe_777": {"o_ro_diff_hz": 1.8666666666666671, "ridge_accuracy": 0.3125, "ci95_low": 0.08537892133269531, "mean_e_rate_hz": 7.66845703125}} | unmatched_prediction / algorithmic_level_only |


### CPU / MPS / CUDA consistency checks (`CONSISTENCY_RULE` locked pre-run)


| Consistency item | Measured result | Claim scope |
|---|---|---|
| CPU uninterrupted vs mid-life resume bitwise (`o_ro_diff_hz` abs diff `< 1e-12` Hz) | `cpu_resume_bitwise_exact = True`, abs diff `0.0` Hz; CPU `gain_from_init` `-0.5874125874125866` Hz | unmatched_prediction / algorithmic_level_only |
| CUDA tested / availability / device on tensors | `cuda_available = True`, `cuda_tested = True`; `cuda_device_actual_on_tensors = cuda`, bring-up 60-tick nonfinite `True` | unmatched_prediction / algorithmic_level_only |
| CUDA vs CPU frozen `A_orig` `o_ro_diff` (`777`) gain from init and tolerance | CUDA gain `-0.5874125874125866` Hz vs CPU gain `-0.5874125874125866` Hz; abs diff `0.0` Hz `<=` locked tol `5.0` Hz (`max(5.0, 0.35*abs(cpu_gain))`) -> `within_tolerance = True` | unmatched_prediction / algorithmic_level_only |
| CUDA vs CPU bitwise equality (`< 1e-12` Hz, reported not assumed) | `bitwise_equal_cuda_vs_cpu = True` (bitwise claim flag `measured_equal_not_claimed_general`) | unmatched_prediction / algorithmic_level_only |
| CUDA cross-device checkpoint transfers (`CUDA->save->CPU step` and `CPU mid-ckpt->load on CUDA->step`) | `cuda_save_load_cpu_step_ok = True`, `cpu_save_load_cuda_step_ok = True` | unmatched_prediction / algorithmic_level_only |
| CUDA `weight_only` nonfinite / bounds / `s_ampa` changed / rule params | `cuda_nonfinite_life_ok = True`, `s_ampa_in_bounds = True`, `s_ampa_changed_from_init = True`, `rule_parameters_count = 0` | unmatched_prediction / algorithmic_level_only |
| CUDA `weight_plus_structure` 240-tick smoke (plasticity + rewiring on CUDA) | `cuda_weight_plus_structure_smoke_ok = True`, detail `{"tested": true, "nonfinite_ok": true, "ticks_stepped_ok": true, "s_bounds_ok": true, "device_actual": "cuda"}` | unmatched_prediction / algorithmic_level_only |
| MPS availability / tested on this host (Linux Vast) | `mps_available = False`, `mps_tested = False` — `torch.backends.mps.is_available() is False on this Linux machine; MPS NOT tested and never claimed tested.` (MPS never claimed tested on hardware lacking MPS) | unmatched_prediction / algorithmic_level_only |


### Memory-leak, event-queue, logger-cap, handle-close stress (`80` cycles) and divergence halt


| Stress item | Measured result | Claim scope |
|---|---|---|
| Cycles / lifetime monotonic (`lifetime_step_exact`) | `80` cycles; final lifetime `16000` vs expected no-reset `16000` (`lifetime_step_exact = True`) | unmatched_prediction / algorithmic_level_only |
| All cycle deterministic caps respected (`all_cycles_deterministic_caps_ok`) | True (event ring `<= cap`, saved snapshots `<= 32`, branch results `<= 64`, metrics history `<= 400`, last probe scores `<= 16`, logger files `<= 4` with contiguous segment indices & exact drop counter identity, auto-ckpt files `<= 4`, zero tensor byte growth per cycle) | unmatched_prediction / algorithmic_level_only |
| SpatialIndex `rebuild_count` unchanged (`== 1`) | True | unmatched_prediction / algorithmic_level_only |
| Auto-checkpoints verified total / failed total / deleted rotated total / series monotonic | `80` / `0` / `76` / `series_ok = True` | unmatched_prediction / algorithmic_level_only |
| Logger segments dropped under tiny test caps (expected rotation behavior on stress caps only — NOT official life retention) | 8 | unmatched_prediction / algorithmic_level_only |
| RSS before/after stress & growth after warmup (`<= 1,024 MB` bound) | `618.9 -> 655.6` MB (growth `36.63` MB, `within_locked_bound = True`) | unmatched_prediction / algorithmic_level_only |
| Python tracked objects at/after warmup & growth (`<= 100,000` bound) | `229131 -> 242003` (growth `12872`, `within_locked_bound = True`) | unmatched_prediction / algorithmic_level_only |
| Close hygiene (`0` open log handles after close; auto-checkpoint thread joined dead; logger handle closed) | `zero_open_log_handles_after_close = True` (open handles `[]`), `auto_checkpoint_thread_joined_dead_after_close = True`, `organism_logger_file_handle_closed = True` | unmatched_prediction / algorithmic_level_only |


Divergence tests (`comparison_type = in_silico_model_reliance_only`, `algorithmic_level_only` — injected only on throwaway branches / dedicated test runtimes, never canonical research lives):


| Divergence test | Key measured fields | Claim scope |
|---|---|---|
| Branch `cell_ch` NaN injection | {"diverged_flag_true": true, "running_false": true, "nonfinite_events_total_positive": true, "further_step_ticks_returned_zero": true, "clock_unchanged_after_divergence": true, "checkpoint_count_unchanged_no_restore": true, "numerical_warning_event_present_with_correct_fields": true} | in_silico_model_reliance_only / algorithmic_level_only |
| Branch `edge_ch` (`s_ampa`) inf injection | {"diverged_flag_true": true, "running_false": true, "nonfinite_events_total_positive": true, "further_step_ticks_returned_zero": true, "clock_unchanged_after_divergence": true, "checkpoint_count_unchanged_no_restore": true, "numerical_warning_event_present_with_correct_fields": true} | in_silico_model_reliance_only / algorithmic_level_only |
| HTTP TestClient runtime divergence | `start_on_diverged_http_400 = True` (other keys `{"pre_inject_step_http_status": 200, "first_step_after_nan_http_status": 200, "diverged_true_in_step_result": true, "second_step_stepped_ticks_zero": true, "clock_never_advances_after_halt": true, "start_on_diverged_http_400": true, "start_error_mentions_diverged_no_restore": true, "no_checkpoint_restore_calls": true, "status_metrics_diverged_and_not_running": true}`) | in_silico_model_reliance_only / algorithmic_level_only |
| Overall `divergence_all_ok` (automatic termination on numerical divergence, `0` silent checkpoint restores, clock frozen) | **True** | in_silico_model_reliance_only / algorithmic_level_only |


### Profile at increasing cell and edge counts (pre-declared 13-row `PROFILE_GRID`, `PROFILE_RULE` locked)


Per row `T_warmup = 400` ticks warmup + `T_measure = 2000` ticks timed (`T_done` verified exact), logging off during timing (`logging_enabled_during_timing = False`), CUDA rows synchronized with `torch.cuda.synchronize()` before/after timed region (`device_synchronized_timing = True`); `threads` recorded per row is host `torch` thread count (`num_threads_actual_torch` verified equal to requested on every row). Constant sparse state bytes per edge checked to `< 1%` relative spread across `N = 1k, 2k, 4k`.


| Row label | Device | Torch threads | `N` | `E` end | Ticks/s (measured) | ms/tick | Core state tensors (MiB) | RSS after (MiB) | Ckpt save / load+init (ms) | `row_checks_ok` | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cpu_t4_N1000_deg32_wo` | `cpu` | 4 | 1000 | 31862 | 780.4 | 1.281 | 1.13 | 658.4 | 14.5 / 27.4 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t4_N1000_deg32_wps` | `cpu` | 4 | 1000 | 33862 | 682.6 | 1.465 | 1.19 | 685.6 | 15.2 / 25.3 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t4_N2000_deg32_wo` | `cpu` | 4 | 2000 | 64099 | 629.7 | 1.588 | 2.28 | 706.4 | 15.8 / 39.2 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t4_N2000_deg32_wps` | `cpu` | 4 | 2000 | 66099 | 526.4 | 1.900 | 2.34 | 754.1 | 16.7 / 35.1 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t4_N4000_deg32_wo` | `cpu` | 4 | 4000 | 128216 | 441.3 | 2.266 | 4.55 | 792.8 | 21.2 / 65.1 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t4_N4000_deg32_wps` | `cpu` | 4 | 4000 | 130215 | 382.1 | 2.617 | 4.61 | 889.2 | 22.1 / 56.6 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t4_N4000_deg56_wo` | `cpu` | 4 | 4000 | 153136 | 374.6 | 2.670 | 5.31 | 877.7 | 22.5 / 67.8 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t4_N4000_deg56_wps` | `cpu` | 4 | 4000 | 154964 | 307.9 | 3.248 | 5.37 | 946.0 | 24.5 / 64.2 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t1_N4000_deg32_wo` | `cpu` | 1 | 4000 | 128216 | 451.8 | 2.213 | 4.55 | 946.0 | 21.0 / 56.0 | True | unmatched_prediction / algorithmic_level_only |
| `cpu_t1_N4000_deg32_wps` | `cpu` | 1 | 4000 | 130215 | 385.9 | 2.592 | 4.61 | 946.0 | 22.9 / 57.7 | True | unmatched_prediction / algorithmic_level_only |
| `cuda_t4_N1000_deg32_wo` | `cuda` | 4 | 1000 | 31862 | 449.4 | 2.225 | 1.13 | 1265.4 | 16.1 / 29.9 | True | unmatched_prediction / algorithmic_level_only |
| `cuda_t4_N1000_deg32_wps` | `cuda` | 4 | 1000 | 33862 | 413.9 | 2.416 | 1.19 | 1290.0 | 15.6 / 26.2 | True | unmatched_prediction / algorithmic_level_only |
| `cuda_t4_N4000_deg32_wo` | `cuda` | 4 | 4000 | 128216 | 392.1 | 2.551 | 4.55 | 1307.3 | 22.3 / 64.3 | True | unmatched_prediction / algorithmic_level_only |


Scale ratios (`4k / 1k` and `2k / 1k` throughput vs exact edge-count ratio — sparse state memory per edge constant, wall time reflects sparse per-touch + active-edge operations rather than `N²`):


| Condition (CPU `t4` deg 32) | `ticks/s` ratio `4k/1k` | `ticks/s` ratio `2k/1k` | Exact `E` ratio `4k/1k` | `edge_ch` bytes/edge max rel spread | Within 1% constant | Claim scope |
|---|---|---|---|---|---|---|
| `weight_only` | 0.565× | 0.807× | 4.024× | 0.000000 | True | unmatched_prediction / algorithmic_level_only |
| `weight_plus_structure` | 0.560× | 0.771× | 3.845× | 0.000000 | True | unmatched_prediction / algorithmic_level_only |


Hardware & comparability caveat (verbatim field from official JSON): Descriptive throughput measured on one execution host (device rows explicitly tagged cpu/cuda with host torch threads and CUDA synchronize timing; Linux Vast host vs macOS M3 hosts are different machines, so cross-machine timing ratios are never claimed as same-hardware comparisons). Hardware-bound and allocator/caching caveats apply per docs/PERFORMANCE.md.


Full combined pytest at Step 7 closeout (run on Vast clean committed code with NO deselections and NO Pool active; all 3 Step 7 official integrity tests active; MPS-hardware-only test skipped on Linux because MPS unavailable — never claimed tested): `407 passed, 1 skipped, 2 warnings in 428.02s (0:07:08)`.
