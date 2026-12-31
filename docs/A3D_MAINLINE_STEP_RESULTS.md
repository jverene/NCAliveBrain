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
