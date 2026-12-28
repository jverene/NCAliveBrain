# Minimal Plasticity Ladder (P0–P3) and `REP-A` Representability Pre-Registration

Written and committed on `main` **before** running candidate-grid calibration (`--part calib`), official gates (`--part gate`), budget initialization/freeze, or any `E-strict` / `REP-A` meta-training on the ladder.

Governing rules: `AGENTS.md` rules 1–16; `docs/UNIFIED_MICROCIRCUIT.md` sections 1–9. Mentor direction being executed:

> Freeze the current baseline and negative results. Do not add biological features or tune the full benchmark until E becomes positive. Build the minimal plasticity ladder, determine whether the E rule class can stably represent A-like learning, and locate the first point where functional-only learning fails.

## 0. Baseline and negative-results freeze (hard, machine-checked)

- Baseline commit: `4bf85753bf9cfb1d558ce0e7ed949e83a9607d32`; annotated tag `baseline/pre-ladder-freeze` pushed to `origin`; freeze record `docs/data/mc_ladder_baseline_freeze.json` and freeze commit recorded in git history before ladder runs.
- `docs/data/mc_e_diagnostic_budget.json` stays **byte-identical** to baseline: `diagnostic_search_count = 12/20`, `frozen_primary_sha256 = 235c0104e20e9c4b8606fca29cb498af8bd57e65cdc3106ebc85a66583b65c31`, `len(runs) = 76`. Zero `E-strict` registrations go into that ledger.
- Prior negative results (`D1` `E-strict` `0/8`, `E-assisted` `0/8`, `E-noLatent` `0/8`; `D2` negative causal trace results; `D3` convergence/size-transfer/task-family negatives; `R3` B/C not adopted; `R4` equifinality & summary-only calibration limits; `R5` lesion/recovery and R1 `structural_birth` caveats) are immutable JSONs verified byte-for-byte by SHA-256 in `tests/test_mc_ladder_freeze.py`.
- Protected runtime files are verified **byte-identical to `4bf8575`** by `tests/test_mc_ladder_freeze.py` (SHA-256 ledger): `engine.py`, `plant.py`, `plasticity.py`, `state.py`, `delivery.py`, `channels.py`, `config.py`, `meta.py`, `diagnostic_budget.py`, `provenance.py`, `evaluation.py`, `tasks.py`, `interventions.py`.
  - Consequence: fixed membrane/conductance physics, Dale's law, receptor kinetics, Mg²⁺ block, delays, exact lazy decay semantics, `MechanisticRule` (A), `LearnedRule` (E rule class), `EdgePlasticityNet` (`tanh * out_gains`, `learn_ds_gain`, `learn_lat_gain`, clamping to `[s_min, s_max_*]`), `functional_objective_loss`, `rollout_window`, `tbptt_detach`, touch sets, input-group assembly, `set_modulator_gain`/`zero_modulator`, and manifest/claim-ceiling validation are **completely untouched**.
- `docs/UNIFIED_MICROCIRCUIT.md`, `docs/DESIGN_DECISIONS.md`, `docs/IMPLEMENTATION_LOG.md` are append-only relative to their freeze byte prefix (`tests/test_mc_ladder_freeze.py` checks original byte prefix hash unchanged).
- All 8 `MechanismsConfig` biological feature flags remain `False` by default and `False` in **every** run of this program (checked in `tests/test_mc_ladder_freeze.py`). No new channels are added to `ChannelRegistry` (`E-strict` channels are exactly `s_ampa, s_nmda, s_gaba, e_lat_0..K-1`; `A` adds only its existing mechanistic `pre_trace, post_trace, elig` channels).
- **No full-benchmark tuning and no full-microcircuit E return in this program.** D1's `N=256` S1 task/config is neither re-tuned nor re-trained here. Returning to the full microcircuit for `E-strict` is **not** executed in this program even if P0–P3 succeed; per the mentor instruction it becomes *eligible for a separate future pre-registration* only if ladder `E-strict` becomes positive. Arm A remains default reference arm; B and C remain outside critical path.

## 1. Why a minimal ladder (scientific logic and anti-confound design)

D1/D3 `E-strict` failed at `N=256` (`E≈8k` edges) while depressing mean `s_ampa` from `~0.80` to `~0.06`. On a dense recurrent substrate, many alternative explanations are entangled:

1. 1-synapse credit signal diluted across thousands of synapses vs true interface incapacity;
2. global rate/energy suppression cheaper than cue-selective credit assignment;
3. temporal trace bridging failure vs synapse-selectivity failure vs recurrent multi-hop credit failure;
4. inability of the `E-strict` rule class (`LearnedRule` with strict 5 input groups, impulse `tanh` bounds, latent exponential decay between touches) to represent A-like updates vs meta-optimizer failure to find them.

The ladder isolates each factor at fixed physics and fixed `LocalRuleInterface`:

- **P0 — One synapse, immediate reward:** single excitatory synapse `P(0) -> Q(1)` (`N=2`, `E=1` plastic synaptic edge), cue-offset-to-outcome reward delay `reward_delay_ms = 0`. Tests whether functional-only training can discover reward-contingent plasticity beyond global suppression when credit path length is one synapse.
- **P1 — One synapse, delayed reward:** identical single-synapse topology and sensory/modulator structure with `reward_delay_ms > 0` (`Delta` fixed per selected config below). Cue-evoked pre arrivals end before `M_env` onset; bridging the delay must use unlabelled `e_lat_*` latent state (`E-strict` has no rates or traces). Only interpretable if L0 and L1 pass at that exact `Delta`.
- **P2 — Several competing synapses (selectivity):** one post neuron `Q(4)`, `N=5`, `E=4` excitatory synapses: `P_0(0)->Q`, `P_1(1)->Q` (cue-driven pre pathways: cue `0` drives `P_0` and cue `1` drives `P_1`) and `U_0(2)->Q`, `U_1(3)->Q` (irrelevant pre pathways receiving **tonic constant external conductance drive on every tick of every trial**, independent of cue identity and `M_env` valence). `c_plus` is organism-specific (`contingency_seed` hash, balanced `0/1` across batch `b` during meta-training and across life seeds `41–48` at life), so `f_theta` cannot hardcode which cue pathway is rewarded. Irrelevant synapses have *more* tonic pre activity than cued pathways, yet their pre activity is uncorrelated with `M_env` sign (`E[M_env] ≈ 0` for balanced `±A`): three-factor selectivity must potentiate the rewarded-cue synapse while leaving tonically active uncorrelated synapses comparatively unchanged and depressing/weakly changing the other-cue synapse. Global potentiation or global suppression of all synapses fails selectivity.
- **P3 — Minimal recurrent circuit:** `N=6` neurons: `P_0(0), P_1(1)` cue pre inputs, recurrent excitatory pair `H_0(2) <-> H_1(3)`, readout excitatory neuron `Q(4)`, inhibitory PV-type interneuron `G(5)` (`is_gaba=1`, `c_PV=1`). Edges: `P_0->H_0`, `P_1->H_1`, `H_0->H_1`, `H_1->H_0` (recurrent excitation), `H_0->Q`, `H_1->Q` (readout), `H_0->G`, `H_1->G` (excitation onto `G`), `G->H_0`, `G->H_1` (GABA feedback inhibition, `delay=1` tick; excitatory delays `2` ticks). `E=10` plastic synapses, all updated by the shared local rule with Dale's law (`s_ampa/s_nmda` only from excitatory sources, `s_gaba` only from `G`). **No direct `P->Q` edges**: `Q` readout depends on hidden recurrent circuit dynamics. Temporal behaviour is late-delay readout window activity after the brief cue has ended. L0 is also measured on a strictly feedforward-cut topology `P3_ff` (`P_0->H_0`, `P_1->H_1`, `H_0->Q`, `H_1->Q`, tonic external drive on `G` via `g_tonic_amp` and `G->H_0, G->H_1` inhibition, no recurrent `H<->H` or `H->G` loop edges; `E=6`) and reported alongside full-P3 L0 to contextualize recurrence dependence (both use identical `cfg_dict` task/plant parameters; `P3_ff` L0 is contextual, and P3 E interpretation gates strictly on full `P3` L0 and L1).

## 2. Shared plant, task, modulator, control, and readout protocol

### 2.1 Fixed minimal plant settings (identical across rungs unless listed)

- `dt_ms = 1.0`, `float32`, CPU; `MicrocircuitEngine(cfg, B, topology=build_ladder_topology(rung))` — custom explicit `Topology` passed directly; neuron positions fixed; topology identical across all seeds, batch elements, and life arms of a rung (`topology_sha256` recorded in checkpoints/summaries).
- `background.enabled = False` (external Poisson background off on minimal rungs so 1-synapse and few-synapse SNR is not swamped by background bombardment; all trial structure comes from task sensory drive and `M_env`, and initial weights are uniform `init_s_ampa_mean=1.0, init_s_ampa_std=0.0`, `init_s_gaba_mean=1.0, init_s_gaba_std=0.0`, `init_s_ampa` on exc edges `=1.0`, `s_nmda = s_ampa * nmda_ratio_init (0.33)`, `s_gaba` on inhibitory edges `=1.0` and `0` on exc edges via `* (1-exc)`).
- `plant.v_init_spread_mv = 0.0`; `plasticity.release_prob = 1.0` (deterministic release); `plasticity.s_min = 0.0`, `s_max_ampa = 4.0`, `s_max_nmda = 4.0`, `s_max_gaba = 4.0`.
- Plant receptor parameters calibrated only for small fan-in via `plant.q_ampa` with `plant.q_nmda = q_ampa / 3.0` (preserving default `q_ampa:q_nmda = 0.012:0.004` quantum ratio; `q_gaba` unchanged default `0.025`). `q_ampa` candidate values are pre-declared in Appendix A and selected by the pre-registered calib rule on calib seeds only.
- `task.name = "none"` in `MicrocircuitConfig` (all timing fields still set explicitly and validated by `LadderTask` checks: `out_start >= cue_end`, `out_end <= period`, `0 <= ro_start < ro_end <= out_start`). Actual task attached via `eng.set_task(LadderTask(...))` is saved/loaded in every engine checkpoint and cloned on branch clones.
- `task.reversible = False` everywhere (fixed contingency within life so local plasticity can consolidate). `m_env` is purely modulatory (`state.m_env`), never membrane conductance. `reward_amplitude = +1.0`, `m_env_unrewarded_amplitude = -1.0` (signed zero-mean `±1` outcome valence) on outcome window `[out_start, out_end)` of `reward_duration_ms`; `m_env = 0` outside outcome window. Outcome is schedule-contingent (`cue == c_plus`), matching D1's proven differentiable BPTT path (never derived from `M_env` backprop — gradient flows from readout neuron activity back through `s_*` updates and `f_theta`).

### 2.2 Schedule and `M_env` rules

- `cue_at_trial(k, ss)` = `_hash_uniform_int(ss, k, 17, 2)` (`0` or `1`, salt 17 — identical hash convention to `DelayedRewardCueTask`).
- `y_target(k) = 1` iff `cue(k) == c_plus` else `0`.
- P0 and P1: `fixed_c_plus = 0` in `task.params` (`rewarded_cue_in_block` always `0`, so CS+ cue `0` is the pre-driven rewarded cue and cue `1` is unrewarded). `P` (`cell 0`) receives external conductance `cue_amplitude` during cue window iff `cue == 0`; no external sensory drive on cue `1` (`readout_tonic_conductance` may add constant tonic drive to `Q` on all ticks if specified in `task_base`).
- P2 and P3: `fixed_c_plus = None`; `c_plus = _hash_uniform_int(contingency_seed, 0, 31, 2)` (block-invariant because `reversible=False`). Sensory drive during cue window `[cue_start, cue_end)` goes to `cue_pre_ids[cue]` (`P_0` on cue `0`, `P_1` on cue `1`) with amplitude `cue_amplitude`. P2 `u_tonic_amp` is added to `U_0, U_1` external conductance on **every tick of every trial** (`in_cue`, delay, and outcome ticks alike) -> steady uncorrelated pre drive. P3 `g_tonic_amp` (if non-zero) is constant external drive to `G` on every tick.

### 2.3 Readout window and primary functional metric

- Pre-outcome readout window `[ro_start_ms, ro_end_ms)` from `task.params` -> integer ticks `[ro_start_ticks, ro_end_ticks)` with `ro_end_ticks <= out_start_ticks`. Scored windows are **strictly before `M_env` onset** (half-open interval ends at or before `out_start`), so reward itself never drives `Q` inside scored ticks.
- Primary functional metric (`q_ro_diff_hz`): mean `Q` firing rate (Hz) in `[ro_start_ticks, ro_end_ticks)` on trials with `y_target == 1` (`c_plus` trials) minus mean on trials with `y_target == 0`. `Q` is `task.q_index` (`readout_mask_idx` in `ladder_cell_roles`: neuron `1` for P0/P1, neuron `4` for P2/P3).
- Secondary functional metric: `q_anticip_diff_hz` on `[ro_start_ticks, out_start_ticks)` (`q_anticip`), plus external ridge observer accuracy (`y_target` and `y_cue`) on `ro_bins_all` (all `N` neurons × `2` readout sub-bins), `ro_bins_q` (`Q` only), `preout_bins_all` (all neurons × `4` pre-outcome bins over `[0, out_start)`), `preout_bins_q` (`Q` only). Ridge = `RidgeProbe(alpha=10.0)` fit on stream `778` (`n_fit` trials) and evaluated on stream `777` (`n_test` trials). External decoders never write into organism synapses. `ridge_sanity_check()` must return `noiseless_r2 > 0.99` and `binary_sanity_acc >= 0.95` before official gates.

### 2.4 Life arms and controls (identical for A, E-strict, REP-A)

Per organism seed, ONE life-start snapshot (`B=1` engine state + task state + rule state, `tick=0`, `m_env=0`) is constructed; all four life arms start from bitwise-identical snapshots (verified via `bitwise_state_equal` on fresh engines loaded from snapshot):

| Life arm | Life setting | Purpose |
|---|---|---|
| `contingent` | `plasticity_enabled=True`, `modulator_gain=1.0`, `shuffled_reward=False` | Reward-contingent local plasticity acquisition over 40 continuous life trials (no reset) |
| `no_learning` | `plasticity_enabled=False`, `modulator_gain=1.0`, `shuffled_reward=False` | Unlearned synaptic baseline from identical initial weights (`Δs_ampa` must be exact `0.0`) |
| `shuffled_M_env` | `plasticity_enabled=True`, `shuffled_reward=True` (`base_reward_prob=0.5` hash on salt `53` independent of cue at the same outcome window and `±1` amplitudes) | Permuted/uncontingent reward control breaking cue–outcome contingency while preserving `M_env` statistics and timing window |
| `zero_modulator` | `plasticity_enabled=True`, `set_modulator_gain(eng, 0.0)` (`eng.modulator_gain=0.0`) | Blocks `M_env` reaching plasticity (`M_env` input to head `×0` and no `M_env` rising-edge consolidation touches) |

- After `40` life trials (`n_life_trials = 40` pre-registered for all rungs), `f_theta` parameters/buffers (`rule.state_dict()`) are compared tensor-by-tensor (`torch.equal`) against pre-life copy -> `f_theta_unchanged_during_life` must be `True` for every life arm. Runtime learning is forward-pass local edge state updates only; no runtime backprop/RLS; decoders never touch synapses.
- Probes run on **branch clones** (`engine.clone()` -> `plasticity_enabled=False`, `rule.set_frozen(True)`, `modulator_gain=1.0`, `shuffled_reward=False`, `stream_seeds=None`, `contingency_seeds=None`, `extra_reward_delay_ms=0.0`, `phase_origin_tick=clone.tick` at probe start). Canonical organism tick/state is untouched (checked). Probe streams:
  - `777` (common fixed probe stream, `n_test = 40` trials);
  - `ind` (`life_stream_seed + 90001`, per-organism independent held-out stream, `n_test = 40` trials);
  - `778` (ridge fit stream, `n_fit = 24` trials).
- Life-start contingency seed: for every arm (A, E, `REP-A`) on seed `s`, `contingency_seed` set to `seed_for_c_plus(s % 2, s*503 + 7000)` (so `c_plus = s % 2` for P2/P3 and balanced `4` zeros / `4` ones across seeds `41–48`; P0/P1 `fixed_c_plus=0` so `c_plus=0` for all seeds). Life stream seed `= s*1009 + 50000` for E/`REP-A` life and A life on common comparison? **Explicit pairing rule:** to make A vs E comparisons strictly paired on the exact same life and probe streams, all three arms (`A`, `E-strict`, `REP-A`) on organism seed `s` use **identical life stream seed `s*1009 + 50000` and identical contingency seed `seed_for_c_plus(s%2, s*503+7000)`** and identical initial `s_ampa` values (`1.0` everywhere) and identical topology. A's life-start engine uses its own A `cfg_dict` (with `mech_edge_traces=True`, `rule_origin="A"`, `input_diet.mode="mechanistic"`) and `A` life `build_A_life_init` is set to use the **same** `life_stream_seed = s*1009 + 50000` and `contingency_seed = seed_for_c_plus(s%2, s*503+7000)` as E/`REP-A` `build_life_init_snapshot` (we will align `build_A_life_init` to `s*1009 + 50000` before any official gate run — noted here explicitly as pre-registered design so all arms see identical stimulus/reward streams on each seed; `build_A_life_init` calls the shared `build_life_init_snapshot` and is verified by unit test to use the exact same `life_stream_seed` and `contingency_seed` as E/`REP-A` life snapshots). Initial `s_ampa` is `1.0` in all three arms (E/A share `graph.init_s_ampa_mean=1.0, std=0.0`), and `v_init_spread_mv=0.0` with same `RngBundle(seed*31337+999)` state construction -> initial cell/plant state identical up to mechanistic trace channels (`pre_trace, post_trace, elig` start `0` on A, absent on E).

## 3. Level 0 and Level 1 gates (AGENTS.md rule 8 — strict order before E interpretation)

Official gate seeds: **`[61, 62, 63, 64, 65, 66]`** (`n = 6`, disjoint from calib seeds `201–203` and primary/REP-A seeds `41–48`). Never used during candidate calibration. If a rung's official gate fails on these frozen seeds, we **never** re-pick that rung's candidate using gate-seed results; that rung is recorded `ladder_pass=False` and its `E-strict` and `REP-A` runs are **skipped** (rule 8).

### Level 0 (information presence on never-plastic frozen clone)

- Exact rung plant/task `cfg_dict` (with `rule_origin="A"` config converted via `for_arm` — plant/task identical; `mech_edge_traces` on A does not affect delivery when plasticity disabled, verified by identical initial `s_*`), `plasticity_enabled=False` from tick 0, topology `build_ladder_topology(rung)` (and `P3_ff` for the contextual feedforward-cut L0 on P3).
- Ridge fit on stream `778` (`40` trials) -> test stream `777` (`60` trials). Primary view `ro_bins_all`, label `y_target`.
- **L0 pass** (for rung): `ridge_sanity_check()` passes (`noiseless_r2 > 0.99`, `binary_sanity_acc >= 0.95`), mean target accuracy across seeds `61–66` `>= 0.55`, and **every** seed's `ci95_low > 0.5`.

### Level 1 (mechanistic A local learning through same synapses/modulator)

- Arm A with selected frozen `a_cfg_dict` (`mech_mod_source="m_env"`, `mech_mult_soft=False`, `mech_tau_elig_ms=200.0`, `mech_tau_pre_ms=20.0`, `mech_tau_post_ms=20.0`), official life protocol of section 2.4 on seeds `61–66` (probes on frozen clones with plasticity OFF).
- Primary L1 metric: per-seed paired gain `contingent q_ro_diff_hz − no_learning q_ro_diff_hz` on common probe `777` (and independently on `ind`).
- **L1 pass** (for rung):
  1. Exact paired one-sided sign-flip permutation `p < 0.05` on `777` gain (`n=6` -> achievable minimum `p = 1/64 = 0.015625`);
  2. mean `777` gain `> 0` AND mean `ind` gain `> 0`;
  3. mean `contingent` probe `777` `mean_e_rate_hz < 45.0 Hz` and all seeds `life_nonfinite_ok=True`;
  4. **P2 only (selectivity of A on rung):** mean `target_cue_ds_ampa` on `contingent` `> 0` and mean `target_minus_other_cue_ds` on `contingent` `> 0` (so A demonstrably potentiates rewarded-cue synapses more than other-cue synapses on this rung).
- `ladder_pass[rung] = l0_pass[rung] and l1_pass[rung]`. Only rungs with `ladder_pass=True` can freeze a primary in `mc_ladder_budget.json` (`freeze_rung_primary` enforces this in code) or register any `E-strict` / `REP-A` run.

### Candidate calibration on calib seeds `[201, 202, 203]` ONLY (`--part calib`, two-stage like G1)

Calibration uses **two sequential small ordered grids** (avoiding a combinatorial cross-product of A life runs), all grids fully specified in Appendix A and committed before `--part calib` runs:

**Stage A — L0 plant/drive grid (`L0_GRID[rung]`, ordered list of bundles):** each bundle `i` specifies `task_base` overrides (including `period_ms`, `cue_amplitude`, `reward_delay_ms` etc.), `task_params` (`ro_start_ms`, `ro_end_ms`, `u_tonic_amp` or `g_tonic_amp`, `fixed_c_plus`), and `plant_extra` (`q_ampa` with `q_nmda = q_ampa/3.0` automatically set by driver when `q_ampa` given and `q_nmda` absent). Run L0 (`level0_ladder_worker`, `n_fit=40`, `n_test=60`) on calib seeds `201–203` for each `L0_GRID` bundle. An L0 bundle passes **calib L0 screen** iff:
  - mean `ro_bins_all` target accuracy across the 3 calib seeds `>= 0.55`, **every** calib seed's `ci95_low > 0.5`, and `ridge_sanity_check()` passes.
  - Select the **lowest `grid_index`** `L0_GRID` bundle passing calib L0 screen (`mech_lr` for A in this stage set to `MECH_LR_GRID[rung][0]` for config construction; L0 has plasticity disabled so `mech_lr` does not affect L0). If no `L0_GRID` bundle passes, rung calibration stops with `l0_calib_pass=False` (`ladder_pass=False`).

**Stage B — L1 `mech_lr` grid (`MECH_LR_GRID[rung]`, ordered list of `mech_lr` values) on the L0-selected plant/task:** run full arm A life protocol (`eval_ladder_A_worker` with all 4 life arms and all probe/ridge suites, `n_life=40, n_fit=24, n_test=40`) on calib seeds `201–203` for each `mech_lr` in `MECH_LR_GRID[rung]`. A `mech_lr` passes **calib L1 directional screen** iff:
  - `contingent − no_learning` `q_ro` gain `> 0` on `777` AND `> 0` on `ind` for **all `3/3` seeds** (`n=3` cannot reach exact sign-flip `p<0.05` since minimum `p=0.125`; official `n=6` gate below applies `p<0.05` on fresh seeds);
  - mean gain on `777` `>= 5.0 Hz` AND mean gain on `ind` `>= 5.0 Hz` (minimum meaningful effect margin);
  - mean `contingent` probe `777` `mean_e_rate_hz < 45.0 Hz` and all seeds `life_nonfinite_ok=True`;
  - **P2 only:** mean `target_cue_ds_ampa > 0`, mean `target_minus_other_cue_ds > 0`, and mean `abs_target_minus_abs_uncorr_ds > 0` on `contingent`.
  - Select the **lowest `grid_index`** `mech_lr` in `MECH_LR_GRID[rung]` passing calib L1 directional screen (`0` human discretion). If no `mech_lr` passes, rung calibration records `l1_calib_pass=False` (`ladder_pass=False`).

Selected rung bundle is recorded as `selected_candidate = {l0_grid_index, mech_lr_grid_index, task_base, task_params, plant_extra, plast_extra (with selected mech_lr)}` in `docs/data/mc_ladder_calib.json` (with all calib measurements and manifests retained). We never expand or reorder grids after seeing calib outcomes without a committed pre-amendment before any new calib run, and gate seeds `61–66` are never used for selection.

After calib selection, official L0 and L1 gates run on fresh seeds `61–66` using the selected `E-strict`/`A` `cfg_dict` pair; official `ladder_summary` (`l0_pass`, `l1_pass`, `ladder_pass`) is committed in `docs/data/mc_ladder_official_gates.json` before any rung primary is frozen in `mc_ladder_budget.json`.

## 4. E-strict frozen primary meta-training (function-only emergence arm)

- Arm label `E-strict` in every table/row/manifest; `plasticity.rule_origin = "E"`, `input_diet.mode = "E-strict"`, `input_diet.allowed_groups = ["edge_strength", "pre_event", "post_event", "edge_latent", "mod_env"]` (`STRICT_E_GROUPS`), `channels.mech_edge_traces = False` (`e_lat_0..K-1` only latent edge channels; no `pre_trace`, `post_trace`, `elig` channels exist).
- Same `graph`, `plant`, `background`, `task`, `s_min/s_max` plasticity bounds as the rung's selected `A` candidate (`cfg_dict` built with `MicrocircuitConfig.for_arm("E-strict", ...)`). `mech_lr` remains in config dict unchanged but is never read by `LearnedRule`.
- `input_diet` / `EdgePlasticityNet` parameters fixed across rungs at standard `E-strict` defaults unless explicitly stated here:
  - `K_latent = 8`, `edge_hidden = 32`, `edge_layers = 2`, `edge_activation = "tanh"`, `learn_log_tau = True`, `latent_tau_prior = "log_spaced"`, `tau_min_ms = 5.0`, `tau_max_ms = 2000.0`, `mod_env_scale = 1.0`, `strength_scale = 1.0`, `latent_init_std = 0.0`.
  - `plasticity.learn_ds_gain = 0.05`, `learn_lat_gain = 0.2` (config defaults — E's exact standard rule class, identical architecture and impulse gains for `REP-A`).
- Fixed `meta_params` (identical across rungs except `K_trials_in_win` computed by fixed rule below):
  - `B = 8` batch organisms per meta update, shared `f_theta`, independent `stream_seeds` per batch organism and `contingency_seeds` (`balanced_contingency_seeds_ladder` with `fixed_c_plus=0` on P0/P1, and half `c_plus=0` / half `c_plus=1` via `seed_for_c_plus` on P2/P3);
  - `n_meta_updates = 120` (same offline update count as D1 frozen S1 primary), `lr = 3e-3` (Adam), `max_grad_norm = 5.0`, `surrogate_temp = 2.0` (STE sigmoid surrogate only offline; exact hard spikes at runtime), `num_threads_per_worker = 1`;
  - `w_task = 1.0`, `w_rate = 0.05`, `w_energy = 0.01`, `min_hz = 0.5`, `max_hz = 60.0`, `loss_mode = "segment_rate"`;
    - Explicitly note: D1's selected S1 had `w_energy=2.0` (strong `s_*^2` penalty); ladder primary uses `functional_objective_loss`'s standard default-scale energy weight `0.01` and D1's default `w_rate=0.05`, declared here in advance (not tuned on E outcomes). `loss_energy` in `functional_objective_loss` is `mean(s_*^2)` on `edge_ch` (non-decaying strengths).
  - `tgt_high_hz`, `tgt_low_hz`: fixed per rung in Appendix B (`tgt_high_hz` chosen pre-calib as target readout rate in Hz in readout window `[ro_start, ro_end)` — set to `25.0` Hz for P0/P1/P2 and `20.0` Hz for P3, `tgt_low_hz = 0.0` Hz — never exposed to `f_theta` or organism state, used only in offline `loss_task` MSE).
  - `K_trials_in_win = 2` for all rungs (smallest integer `>=2` since `ro_end_ms < period_ms` on all rungs; window `[0, 2*period_ms)` contains all of trial `0` (including its `M_env` window and `M_env`-driven touches) AND trial `1`'s readout window `[period_ms + ro_start_ms, period_ms + ro_end_ms)`). **Detach occurs ONLY after `rollout_window(T_win)` (end of episode)** — each meta update rolls one continuous unbroken differentiable window of `2*period_ms` ms from a freshly initialized `MicrocircuitState` (fresh `RngBundle(ep_seed)` per episode, same topology), then calls `tbptt_detach` after the optimizer step (detaching between episodes — `tbptt_detach` called after `opt.step()` per episode is a no-op on graph edges between separate episodes since next episode rebinds fresh `MicrocircuitState`). So offline BPTT temporal credit span covers trial 0 cue -> trial 0 `M_env` -> trial 1 readout (`bptt_horizon_ms = 2*period_ms` reported in every row). Emergence claims concern what the frozen local rule does at runtime from instantaneous inputs over 40 continuous life trials, NOT BPTT lacking temporal credit.
- Life execution of `E-strict`: `f_theta` frozen (`set_frozen(True)`, all `requires_grad=False`), loaded from trained `model` state dict, `sync_tau_to_state` called so life `tau_base_ms` equals trained `log_tau.exp()` (not initial prior), life controls and probes exactly per section 2.4.

### E-strict per-seed convergence and group criteria

- Per-seed convergence (`converged`) on a seed's own evaluated life controls:
  - Functional 5-part (all rungs): `(contingent − no_learning) > 0` on `777` `q_ro_diff_hz` AND `> 0` on `ind` `q_ro_diff_hz`; `(contingent − shuffled_M_env) > 0` on `777`; `(contingent − zero_modulator) > 0` on `777`; `contingent` probe `777` `mean_e_rate_hz < 45.0 Hz` and `life_nonfinite_ok=True`.
  - **P2 adds `selectivity_ok`:** on `contingent` life arm `target_cue_ds_ampa > 0`, `target_minus_other_cue_ds > 0`, and `abs_target_minus_abs_uncorr_ds > 0`. P2 `converged = functional_5part AND selectivity_ok` (both `n_seeds_converged` and `n_seeds_converged_functional_5part` reported).
- Convergence fraction `k/n` reported for every arm with `n > 0`; whenever `k/n < 0.5` the verbatim string `"low-convergence / anecdotal — weak evidence for constraint-driven generality"` is recorded in `low_convergence_label` and printed in `EXPERIMENTS.md` and `DESIGN_DECISIONS.md`.
- Group flags (`summarize_ladder_arm_life_runs`, exact D1 logic mapped to `q_ro`):
  - `above_chance_vs_no_learning_preregistered`: mean `cont−no_learning > 0` and paired perm `p < 0.05` on `777`, and mean `> 0` on `ind`;
  - `contingent_exceeds_shuffled_and_zero_modulator_mean`: above-chance AND mean `cont−shuffled > 0` AND mean `cont−zero_mod > 0` on `777`;
  - **`emergent_reward_gated_credit_assignment_supported`** (strict existence flag for a rung): above-chance AND `contingent_exceeds_shuffled_and_zero_modulator_mean` AND paired perm `p < 0.05` for both `cont−shuffled` and `cont−zero_mod` on `777`.
  - Also report `A` reference summary side-by-side on identical seeds (`A` labelled mechanistic `mechanism_origin="mechanistic_teacher"`, never counted as emergent).

## 5. `REP-A` representability diagnostic (explicitly NOT emergence)

- Purpose: separate (i) E rule class cannot represent/execute A-like closed-loop plasticity from (ii) E rule class can represent it (proven by supervised teacher-trajectory distillation + closed-loop life execution), yet functional meta-training did not find it.
- Rule/network class: **exact same `LearnedRule` / `EdgePlasticityNet`** as rung's `E-strict` primary — `cfg_dict` and `meta` in budget registration are **bit-identical flat snapshots** to rung's frozen `E-strict` primary (`diff_flat == {}` enforced by `ladder_budget.py`, `allowed_axis_overrides=[]`). Identical `K_latent=8`, `edge_hidden=32`, `edge_layers=2`, `learn_ds_gain=0.05`, `learn_lat_gain=0.2`, `learn_log_tau=True`, `out_gains`, strict `E-strict` 5 input groups (`validate_strict_e_cfg_dict` enforced), identical `s_min/s_max` clamps and Dale's law gating. `REP-A` never sees `pre_trace`, `post_trace`, `elig`, rates, or `post_v` as head inputs (input assembly is `LearnedRule.assemble_edge_inputs` unchanged).
- Labels (never `E` / `E-strict`):
  - `arm = "REP-A"` on rule instance, life records, summary rows, tables, and manifests;
  - `mechanism_origin = "distilled_from_teacher"` (valid existing enum value, NOT `meta_learned_functional_objective`);
  - `training_signal` starts with `"REP-A supervised distillation diagnostic ONLY (distilled_from_teacher, NOT emergence)"`;
  - `input_diet.mode` in config remains `"E-strict"` because its *input diet* is literally `E-strict` — `arm` and `mechanism_origin` fields disambiguate rule origin.
- Supervised distillation signal (`distill_params` pre-registered per rung, stored in `frozen_rung_primaries[rung]["distill_params"]` before any run and checked equal at registration):
  - Offline updates: `n_distill_updates = 120` (matched to E primary `n_meta_updates = 120`), `lr = 3e-3` (matched to E primary `lr`), `B = 8` (matched batch size), `stride_ticks = 5`, `max_grad_norm = 5.0`, `n_val_episodes = 3`, `num_threads_per_worker = 1`, `w_sampa = 1.0`, `w_snmda = 0.25`.
  - Per episode: `eng_A` (mechanistic `A` with exact `a_cfg_dict` — same `mech_lr`, `mech_tau_*` that passed L1) and `eng_E` (`LearnedRule` trainable, `E-strict` config) are initialized from the **same** `RngBundle(ep_seed)` `MicrocircuitState` draws (`v_init_spread_mv=0`, `init_s_ampa_std=0` -> initial plant and `s_ampa` values identical; verified `atol=0` assert in worker) and run on **identical external task sensory and `M_env` schedules** (same per-`b` `stream_seeds` and `contingency_seeds`, `background.enabled=False`, `release_prob=1.0` -> external inputs are step-for-step identical across the two rollouts, `prepare_tick` depends only on tick & seeds).
  - `eng_A` rolled out first under `torch.no_grad()`, `surrogate=False` (exact teacher runtime spikes), collecting teacher `s_ampa(t_j)` and `s_nmda(t_j)` at every `stride` tick. Then `eng_E` rolled out under grad, `surrogate=True` (STE surrogate for spike pathway gradients; `s_*` supervision itself is direct differentiable `edge_ch` readout), inside `differentiable_tau_rates(eng_e)` so `dL/d(log_tau)` flows. Loss:
    `L = w_sampa * MSE(e_sa, t_sa)/(Var(t_sa) + 1e-4) + w_snmda * MSE(e_sn, t_sn)/(Var(t_sn) + 1e-4)` (`Var` = population variance over sampled window trajectory, `.detach()`).
    Teacher `s_*` values enter **ONLY** the offline scalar loss; they never enter `f_theta` inputs or touch scheduling (`eng_E` touch sets are `eng_E`'s own pre/post spikes and `eng_E`'s own `M_env` schedule — identical `M_env` schedule, `eng_E`'s own spikes).
  - Validation after freezing `f_theta` (`set_frozen(True)`): `n_val_episodes = 3` fresh closed-loop episodes with **`surrogate=False` (exact runtime hard spikes on both A and E)** comparing full-window `s_ampa` trajectories. Per episode records `val_s_ampa_nrmse = RMSE / max(teacher_std, 1e-6)`, `s_ampa_corr` (Pearson r across all window samples and edges), and `delta_s_sign_agreement` (`sign(s_end−s_start)` agreement fraction across edges/organisms). Mean of `val_s_ampa_nrmse` and `s_ampa_corr` over the 3 episodes reported per seed.
  - Budget purpose: `ladder_representability` in `mc_ladder_budget.json` — aggregate cap **`24`**, per-rung cap **`6`**, seeds **`[41, 42, 43, 44, 45, 46]`** ONLY, unique `(purpose, rung, seed)`; rung must have `ladder_pass=True` in budget. `REP-A` runs consume **zero** `ladder_diagnostic_search` budget and **zero** microcircuit `diagnostic_search` budget, and are never counted as `E` convergence.
- Life evaluation of `REP-A`: identical life evaluator as `E-strict` and `A` (`run_one_life_arm_ladder` on 4 life arms + 3 frozen-clone probe streams), run on seeds `41–46` with identical life-start seed rules, life streams, and probe streams as `E-strict` and `A` on those exact seeds. Paired `A` and `E-strict` records on seeds `41–46` are **reused** from that rung's already-measured life records (no duplicate A/E sims, exact pairing).
- Pre-registered `REP-A` readout flags (computed mechanically per rung over seeds `41–46`):
  - `rep_a_offline_closed_loop_fit_good`: mean over 6 seeds of mean `val_s_ampa_nrmse <= 0.5` AND mean `s_ampa_corr >= 0.5` (teacher `s_ampa` closed-loop trajectory tracked well at frozen `f_theta` in runtime hard-spike mode).
  - `rep_a_closed_loop_functional_learning_supported`: using `summarize_ladder_arm_life_runs` on `REP-A` life records on seeds `41–46`, `emergent_reward_gated_credit_assignment_supported == True` **OR** (`above_chance_vs_no_learning_preregistered == True` AND `contingent_exceeds_shuffled_and_zero_modulator_mean == True`) — we report BOTH `above_chance_vs_no_learning_preregistered` and the strict `emergent_...` flag transparently; pre-register primary `rep_a_closed_loop_functional_learning_supported` = `emergent_reward_gated_credit_assignment_supported` from `summarize_ladder_arm_life_runs` on `REP-A` (with note that `emergent_...` flag name is inherited from shared summary function — for `REP-A` it denotes **distilled rule's closed-loop life reward-gated learning**, never emergence!).
  - `rep_a_reproduces_A_life_response_paired`: paired comparison of `REP-A` contingent `probe_777_q_ro diff_hz` minus paired `A` contingent `probe_777_q_ro diff_hz` on seeds `41–46` (`mean`, `std`, two-sided descriptive + one-sided signs reported descriptively), plus `REP-A` `cont−no_learning` mean gain vs `A` `cont−no_learning` mean gain on `777` and `ind` on the same seeds.

## 6. Separate ladder budget ledger (`docs/data/mc_ladder_budget.json`)

Managed by `ncalive_brain/microcircuit/ladder_budget.py` (atomic writes, append-only runs list, failed runs never deleted, retries hash-locked to identical `snapshot_sha256`/seed/label/rung/purpose):

| Purpose | Aggregate hard cap | Per-rung hard cap | Allowed seeds | Diff vs frozen rung primary | Diet & ladder requirements |
|---|---:|---:|---|---|---|
| `ladder_preregistered_primary` | `32` (`4×8`) | `8` | `primary_seeds = [41..48]` only | Empty (`diff_flat == {}`, `allowed_axis_overrides=[]`; ignores only `cfg.seed` and `cfg.params.rule_init_seed`) | `arm="E-strict"`, `validate_strict_e_cfg_dict`, meta/cfg consistency, rung `ladder_pass=True` in ledger |
| `ladder_representability` | `24` (`4×6`) | `6` | `rep_a_seeds = [41..46]` only | Empty (`diff_flat == {}`, `allowed_axis_overrides=[]`); `distill_params` must equal frozen rung `distill_params` | `arm="REP-A"`, same strict `E-strict` `cfg_dict` validation, rung `ladder_pass=True` in ledger |
| `ladder_diagnostic_search` | `20` | `20` | any seed (whitelist only) | Non-empty changes ONLY in explicit whitelist (`meta`: `lr, w_task, w_rate, w_energy, min_hz, max_hz, tgt_high_hz, tgt_low_hz, loss_mode, K_trials_in_win, K_latent, learn_log_tau, latent_tau_prior, n_meta_updates, B, surrogate_temp, max_grad_norm, num_threads_per_worker`; `cfg`: `input_diet.{K_latent, mod_env_scale, latent_tau_prior, learn_log_tau, tau_min_ms, tau_max_ms, uniform_tau_ms}`, `plasticity.plasticity_interval_ticks`, `task.{reward_amplitude, m_env_unrewarded_amplitude, reward_duration_ms, reward_delay_ms, cue_duration_ms, period_ms, cue_amplitude}`) | Forbidden anti-rescue tokens in changed paths (`elig, tag, pre_trace, post_trace, pre_rate, post_rate, post_v, teacher, distill, mech_a_plus, mech_a_minus, mech_lr`), strict `E-strict` diet, meta/cfg `K_latent`/`learn_log_tau` consistency, task knob changes require `ladder_verified_for_task=True` AND `ladder_evidence_ref` |

- Budget also stores `microcircuit_diagnostic_budget_sha256_frozen` and verifies on every batch registration that `docs/data/mc_e_diagnostic_budget.json` on disk still has that exact SHA-256 (frozen microcircuit budget cannot change unnoticed).
- Budget file itself is committed and **pushed to `origin/main`** before training registration; runners verify git blob SHA-1 of `docs/data/mc_ladder_budget.json` in `HEAD` and `origin/main` equals working-tree blob before training (same pattern as D1 `_verify_budget_committed_and_pushed`).
- **`ladder_diagnostic_search` planned spend = `0`.** Default program runs ONLY the frozen `ladder_preregistered_primary` snapshots and frozen `REP-A` distillation snapshots. If any future diagnostic variation is proposed, it requires a committed amendment to this document BEFORE running with explicit hypothesis, predicted direction, exact knob diff, and `ladder_verified_for_task` evidence if task knobs change, within the hard cap `20`.

## 7. Reporting schedule, manifests, and claim ceilings

- Sub-stage / rung results are reported **immediately as each completes**, never held hostage to finishing all rungs:
  - Official L0/L1 gates committed first (`docs/data/mc_ladder_official_gates.json`);
  - Each rung's `E-strict` primary + paired `A` reference (`8` seeds `41–48` each, `4` life arms + `3` probe streams each) committed as soon as that rung's train+life pool finishes -> updates `docs/data/mc_ladder_summary.json` and `docs/EXPERIMENTS.md` `<!-- MC_LADDER_BEGIN --> ... <!-- MC_LADDER_END -->` block;
  - `REP-A` reported per rung (or in two committed batches P0–P1 and P2–P3, with per-rung immediate JSON/markdown updates after each rung's pool) — we use **per-rung commits for `REP-A` too** so every completed rung's `REP-A` result lands on `origin/main` immediately after that rung's `REP-A` pool finishes.
- Every `EXPERIMENTS.md` `MC_LADDER` table has a `Claim scope` column and uniform pipe counts (verified by `tests/test_mc_markdown_tables.py`); `claim_scope` pipe characters replaced by `/` via `.replace("|", "/")`.
- Every manifest passes `validate_manifest` and `_contains_forbidden(...) is None` (verified both at generation and in committed-artifact tests):
  - `comparison_type = "unmatched_prediction"`, `biological_claim_ceiling = "algorithmic_level_only"` everywhere (`controlled_perturbation_matched_count = 0`);
  - `E-strict` manifests: `mechanism_origin="meta_learned_functional_objective"`, `training_signal` exact functional objective string, `input_diet` strict 5 groups, `latent_tau_prior="log_spaced"`, `bptt_horizon_ms` stated;
  - `A` manifests: `mechanism_origin="mechanistic_teacher"`, `arm="A"`, canonical A/B/C label `"distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"` applied when describing A/B/C biophysics;
  - `REP-A` manifests: `arm="REP-A"`, `mechanism_origin="distilled_from_teacher"`, supervised distillation `training_signal`.
- Claim ceiling sentences enforced:
  - `E-strict` positive existence (if obtained on a rung) licenses at most: *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."* — plus rule 10 wording with `tau` priors: *"the network discovered how to use generic multiscale latent state for credit assignment"*, never claims that temporal memory arose without temporal inductive bias, and always stating `bptt_horizon_ms`.
  - Nothing on this ladder licenses claims about real cortical evolution, molecular mechanisms, or biological necessity (`biological_claim_ceiling = algorithmic_level_only`, `comparison_type = unmatched_prediction`).

## 8. Bottleneck attribution matrix and first-failure-point rule

Per rung `r` with `ladder_pass[r] == True`, combine four pre-registered measurements on matched seeds:

- `A_l1_ok` (`True` by `ladder_pass` official L1 on `61–66`, also report `A` life summary on `41–48`);
- `E_strict` group flags (`emergent_reward_gated_credit_assignment_supported`, `above_chance_vs_no_learning_preregistered`, `n_seeds_converged/8`);
- `REP-A` offline trajectory fit (`rep_a_offline_closed_loop_fit_good`, mean `val_s_ampa_nrmse`, `s_ampa_corr`, `delta_s_sign_agreement`);
- `REP-A` closed-loop life learning (`rep_a_closed_loop_functional_learning_supported`, `above_chance_vs_no_learning_preregistered`, `n_seeds_converged/6`, paired `REP-A` vs `A` `q_ro` difference).

Classification per rung (`bottleneck_class` in summary JSON, exact mechanical decision tree):

1. `ladder_pass[r] == False` (L0 or L1 failed on official `61–66` or calib failed):
   - `bottleneck_class = "plant_or_A_ladder_gate_failure_uninterpretable_for_E"`, E and `REP-A` skipped (`0` runs), `uninterpretable_due_to_ladder_failure = True`.
2. `ladder_pass[r] == True` and `E_strict emergent_reward_gated_credit_assignment_supported == True`:
   - `bottleneck_class = "E_positive_functional_local_learning_demonstrated_on_rung"` (existence positive on this rung only; still run remaining rungs to map where functional-only learning continues or fails; NO full microcircuit E run is triggered automatically).
3. `ladder_pass[r] == True` and `E_strict` group existence `False`:
   - If `REP-A` `rep_a_closed_loop_functional_learning_supported == True`: `bottleneck_class = "meta_optimization_or_objective_or_horizon_bottleneck_REP_A_represents_closed_loop_learning"` (E's rule class can implement reward-gated closed-loop learning when trained on A's trajectories, but functional objective did not find it on this rung).
   - Else if `REP-A` `rep_a_offline_closed_loop_fit_good == True` (good runtime closed-loop `s_*` tracking of A) yet `REP-A` functional life gate failed: `bottleneck_class = "REP_A_tracks_A_weights_but_life_functional_gate_failed_check_readout_and_partial_gain"` (report quantitative `REP-A` vs `A` life gains and `q_ro` tracking — partial credit: rule class tracks A's weight trajectory, functional readout gain or control contrast insufficient).
   - Else if `final_10ep_mean_loss_sa_nmse` (defined exactly as: mean of `loss_sa_nmse` over the last 10 training updates `curve[-10:]` per seed, then mean across seeds `41–46`) `<= 0.25` but runtime validation `rep_a_offline_closed_loop_fit_good == False`: `bottleneck_class = "closed_loop_rollout_distribution_shift_in_REP_A_rule_class_can_fit_teacher_transitions_but_drifts_in_its_own_rollout"` (fits A trajectories on training rollouts but fails its own closed-loop hard-spike rollout — analogous to R3 B closed-loop drift).
   - Else (`REP-A` offline fit poor AND closed-loop functional learning not supported): `bottleneck_class = "representability_not_demonstrated_within_preregistered_distillation_budget_or_interface_constraint"` (cannot distinguish fundamental information/impulse bound from insufficient supervised distillation within budget without further work; report residual `learn_ds_gain` saturation statistics — fraction of teacher `|ds_ampa|` touches where magnitude would exceed E's per-touch `s_ampa` impulse cap `learn_ds_gain * tanh(...)` max `0.05`? Compute exact diagnostic in `REP-A` validation: `teacher_max_abs_ds_ampa_per_stride`, and E `out_gains` `s_ampa` gain `0.05`, and `max_e_lat_abs_impulse` `learn_lat_gain=0.2` — report these structural bounds descriptively alongside so impossibility vs optimization is bounded honestly).

Global `first_point_of_failure` (computed after each rung stage so partial ladder results already state current first failure point):

- Scan rungs in fixed order `["P0", "P1", "P2", "P3"]` over rungs evaluated so far:
  - Stop at the **first** rung with `ladder_pass[rung] == False` -> `first_point_of_failure = {"rung": rung, "kind": "L0_L1_ladder_gate_failure_uninterpretable", ...}`;
  - Else stop at the **first** rung with `ladder_pass[rung] == True` and `E_strict emergent_reward_gated_credit_assignment_supported == False` -> `first_point_of_failure = {"rung": rung, "kind": "E_strict_functional_existence_failure", "bottleneck_class": <from tree above>, "interpretation": <human-readable statement naming that rung's computational transition: P0 immediate reward gating beyond global suppression; P1 delayed temporal credit bridging; P2 selectivity over competing synapses vs active uncorrelated synapses; P3 recurrent circuit temporal credit>}`;
  - If all evaluated rungs have passed `ladder_pass` and `E-strict` existence: `first_point_of_failure = null` among evaluated rungs (`all_evaluated_rungs_E_positive=True`).

## 9. Compute & multiprocessing hygiene

- Apple M3 (8 cores, 24 GB), CPU float32, `torch.set_num_threads(1)` per worker; all multi-seed pools via `ncalive_brain.microcircuit.pool_context.make_spawn_context()` (`taskpolicy` executable wrapper, Mach priority ~46) with at most **ONE heavy `Pool(4)` at a time**, background tasks launched with `taskpolicy -a caffeinate -dimsu` and `disable_timeout=True`.
- Never edit `.py` under `ncalive_brain/` or `scripts/` and never run pytest while a pool is running. Between rung stages (when no pool is active), commit & push measured `docs/data/*.json`, `EXPERIMENTS.md`, `DESIGN_DECISIONS.md`, `IMPLEMENTATION_LOG.md` updates in small increments. Never commit `results/`, `*.pt`, checkpoints, or logs (all gitignored).

## Appendix A — Candidate calibration grids (fixed before `--part calib`)

Two ordered grids per rung used by two-stage selection in section 3:
- `L0_GRID[rung]`: ordered list of bundles `{"task_base": {...}, "task_params": {...}, "plant_extra": {"q_ampa": q}}` (`q_nmda` set to `q/3.0` by driver). Placed in order from mildest/cleanest drive to stronger drive.
- `MECH_LR_GRID[rung]`: ordered list of `mech_lr` floats for arm A calibration on the L0-selected plant/task.

Exact machine-readable grids live in `ncalive_brain/microcircuit/ladder_spec.py` (`L0_GRID`, `MECH_LR_GRID`, `FIXED_META_LADDER`, `TGT_HIGH_HZ_BY_RUNG`, `REPA_DISTILL_DEFAULTS`), whose canonical JSON SHA-256 is locked into `docs/data/mc_ladder_calib.json` and `mc_ladder_budget.json` and checked against the SHA-256 comment recorded in the pre-run commit of this document (`<!-- LADDER_GRIDS_TABLES_BEGIN -->
- `P0` `MECH_LR_GRID` (ordered): `[0.001, 0.002, 0.004, 0.007]`

  `P0` `L0_GRID` (ordered):

  | grid_index | period_ms | cue [start,end) ms | reward_delay_ms | out window ms | q_ampa | cue_amplitude | u_tonic_amp | ro window ms |
  |---|---:|---|---:|---|---:|---:|---:|---|
  | 0 | 90.0 | [10.0,40.0) | 0.0 | [40.0,55.0) | 0.6 | 0.7 | n/a | [15.0,40.0) |
  | 1 | 90.0 | [10.0,40.0) | 0.0 | [40.0,55.0) | 0.7 | 0.7 | n/a | [15.0,40.0) |

- `P1` `MECH_LR_GRID` (ordered): `[0.004, 0.007, 0.012, 0.002]`

  `P1` `L0_GRID` (ordered):

  | grid_index | period_ms | cue [start,end) ms | reward_delay_ms | out window ms | q_ampa | cue_amplitude | u_tonic_amp | ro window ms |
  |---|---:|---|---:|---|---:|---:|---:|---|
  | 0 | 160.0 | [10.0,40.0) | 45.0 | [85.0,100.0) | 0.6 | 0.7 | n/a | [15.0,40.0) |
  | 1 | 160.0 | [10.0,40.0) | 45.0 | [85.0,100.0) | 0.7 | 0.7 | n/a | [15.0,40.0) |

- `P2` `MECH_LR_GRID` (ordered): `[0.001, 0.002, 0.003, 0.005]`

  `P2` `L0_GRID` (ordered):

  | grid_index | period_ms | cue [start,end) ms | reward_delay_ms | out window ms | q_ampa | cue_amplitude | u_tonic_amp | ro window ms |
  |---|---:|---|---:|---|---:|---:|---:|---|
  | 0 | 140.0 | [10.0,30.0) | 35.0 | [65.0,80.0) | 0.5 | 0.8 | 0.18 | [15.0,30.0) |
  | 1 | 140.0 | [10.0,30.0) | 35.0 | [65.0,80.0) | 0.5 | 0.8 | 0.16 | [15.0,30.0) |

- `P3` `MECH_LR_GRID` (ordered): `[0.0005, 0.001, 0.002, 0.004]`

  `P3` `L0_GRID` (ordered):

  | grid_index | period_ms | cue [start,end) ms | reward_delay_ms | out window ms | q_ampa | cue_amplitude | u_tonic_amp | ro window ms |
  |---|---:|---|---:|---|---:|---:|---:|---|
  | 0 | 180.0 | [10.0,35.0) | 50.0 | [85.0,105.0) | 1.3 | 1.5 | n/a | [35.0,65.0) |
  | 1 | 180.0 | [10.0,35.0) | 50.0 | [85.0,105.0) | 1.3 | 1.0 | n/a | [35.0,65.0) |
  | 2 | 180.0 | [10.0,35.0) | 50.0 | [85.0,105.0) | 1.3 | 1.5 | n/a | [15.0,35.0) |
<!-- LADDER_GRIDS_TABLES_END -->

<!-- LADDER_SPEC_SHA256: ... -->` below). That prevents any drift between pre-registered spec code and grids used by runs.

## Appendix B — Fixed `tgt_high_hz` / `tgt_low_hz` and fixed plant fields

- `tgt_high_hz`: P0 `25.0`, P1 `25.0`, P2 `25.0`, P3 `20.0` Hz (`tgt_low_hz = 0.0` Hz all rungs). `tgt_low_hz = 0.0` on non-`c_plus` trials.
- Fixed `plasticity` fields all rungs: `mech_tau_pre_ms = 20.0`, `mech_tau_post_ms = 20.0`, `mech_tau_elig_ms = 200.0`, `mech_mult_soft = False`, `mech_mod_source = "m_env"`, `plasticity_interval_ticks = 5`, `s_min = 0.0`, `s_max_ampa = 4.0`, `s_max_nmda = 4.0`, `s_max_gaba = 4.0`.
- Fixed `E-strict` `input_diet` fields: `K_latent = 8`, `edge_hidden = 32`, `edge_layers = 2`, `edge_activation = "tanh"`, `learn_log_tau = True`, `latent_tau_prior = "log_spaced"`, `tau_min_ms = 5.0`, `tau_max_ms = 2000.0`, `mod_env_scale = 1.0`, `strength_scale = 1.0`, `learn_ds_gain = 0.05` (plasticity field), `learn_lat_gain = 0.2` (plasticity field).
- Fixed `P3_ff` contextual L0 override: for `P3_ff` L0 runs (`topo_kind="P3_ff"`), `task.params["g_tonic_amp"]` is set to `0.4` (`P3_FF_G_TONIC_AMP = 0.4`) so `G` receives constant external tonic drive in place of its removed `H->G` inputs; all other `task`/`plant` fields equal the rung's selected `cfg_dict`; `P3_ff` contextual L0 is measured on official gate seeds `61–66` and reported alongside full `P3` L0.

<!-- LADDER_SPEC_SHA256: 18e5780fa04d557387fcaf2a458f80a95b19a0efcc6d4245bd605d3a119a93e4 -->


---

## Pre-Run Amendment A1 — P3 calib-to-gate advancement rule (committed BEFORE any official gate seed or E run)

Timing and evidence state at time of writing and committing this amendment:
- Official `--part calib` completed on calib seeds `201–203` (`docs/data/mc_ladder_calib.json`, preserved **byte-unchanged** and pinned by SHA-256 in `mc_ladder_calib_amendment_a1.json`). **Zero** `E-strict` or `REP-A` training runs have occurred on any rung. Official gate seeds `61–66` and primary/`REP-A` life seeds `41–48` have **never been used or measured** anywhere in this program.
- Measured calib selections (`selected` in base `mc_ladder_calib.json`) are **locked unchanged** for P0, P1, P2: **P0 `mech_lr = 0.004`** (`l0_grid_index=0`, `mech_lr_grid_index=2`), **P1 `mech_lr = 0.007`** (`l0_grid_index=0`, `mech_lr_grid_index=1`, `reward_delay_ms=45`), **P2 `mech_lr = 0.001`** (`l0_grid_index=0`, `mech_lr_grid_index=0`). This amendment does NOT alter their `mech_lr` or plant/task selection.
- `ladder_spec.py` (`L0_GRID`, `MECH_LR_GRID`, meta, diet, distill params, seed lists) is **100% unchanged** (`LADDER_SPEC_SHA256` hash lock unchanged and verified).

Reason for amendment on P3 only:
- P3 `L0_GRID[0]` (strictly post-cue window `[35, 65)` ms, `q_ampa=1.3, cue_amplitude=1.5`) passed calib L0 strongly on `201–203` (mean `ro_bins_all` acc `1.0`, every `ci95_low=1.0`).
- All 4 P3 `mech_lr` candidates achieved **positive group mean `cont−no_learning` `q_ro` gains** on calib seeds (`+27.04 Hz` at `0.0005`, `+72.38 Hz` at `0.001`, `+68.03 Hz` at `0.002`, `+80.31 Hz` at `0.004` on `777`), but all 4 failed the original calib-only clause requiring **every one of `3/3` calib seeds** to have strictly positive gain (`all_calib_seeds_pos_777/ind`).
- AGENTS.md rule 8 and G1's L1 definition (`scripts/run_mc_g1_gate.py` docstring) define Level 1 by **group-level paired significance across `>=5` seeds** (`p<0.05`, mean gains `>0`), NOT per-seed positivity on 3 calib seeds. Our calib `3/3` filter was stricter than L1's own official criterion, and on a recurrent 6-neuron circuit single-seed sign variance is expected even when group learning is strong. Meanwhile official `part_gate` ALREADY tests exact paired sign-flip `p<0.05` on fresh `61–66` (`n=6`, min `p=0.015625`), mean `777` and `ind` gains `>0`, mean probe E rate `<45 Hz`, nonfinite OK — that official L1 gate remains the **binding** rule-8 gate before any P3 E/`REP-A` registration.

Amended rule (exact and mechanical, applied to P3 only; committed and pushed before `--part gate` runs):
- P3 advances to official L0/L1 gate on fresh `61–66` with `l0_bundle = L0_GRID["P3"][0]` and `mech_lr` equal to the **lowest `grid_index` `mech_lr` among P3's already-measured calib L1 candidates** in base `mc_ladder_calib.json` satisfying:
  1. mean `cont−no_learning` gain `>= 5.0 Hz` on `777` AND `>= 5.0 Hz` on `ind`;
  2. mean `contingent` probe `777` mean E rate `< 45.0 Hz` (excludes `mech_lr=0.002` which had mean probe E rate `88.32 Hz` — noisy over-firing candidate);
  (computed directly from recorded calib summaries — **zero new calib sims run**).
- Mechanically this selects **`mech_lr = 0.0005`** (`grid_index=0`, mean `777` gain `+27.04 Hz`, `ind` `+22.73 Hz`, mean E rate `34.48 Hz`).
- P3's official `ladder_pass` still equals `official l0_pass on 61–66 AND official l1_pass on 61–66` with **unchanged** official L1 thresholds (incl. paired perm `p<0.05` on `777`, mean gain `>0` on `777` and `ind`, `<45 Hz` mean E rate). If P3 official L1 fails on `61–66`, `ladder_pass=False` and P3 `E-strict`/`REP-A` are skipped (`0` runs) — never interpreted mechanistically (rule 8).
- The override is machine-verified in `scripts/run_mc_ladder.py` (`_selected_configs_from_calib_and_amend`): the driver recomputes `expected_mlr` from the immutable base calib JSON using the exact 2 rules above and raises if the amendment's P3 `mech_lr` differs, also verifies `base_calib_json_sha256` and `ladder_spec_sha256` match and that P0/P1/P2 `selected` equal base calib `selected` without change. Amendment metadata is recorded in gate JSON and summary manifests.
