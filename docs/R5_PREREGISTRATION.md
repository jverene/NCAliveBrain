# R5 pre-registration — frozen-rule continual learning, lesion recovery, and model reliance (written before any R5 run)

Committed on `main` before executing `scripts/run_mc_r5_continual_lesions.py`. Governing rules: `AGENTS.md` rules 2, 8, 9, 11, 12, 14; `docs/UNIFIED_MICROCIRCUIT.md` lanes R5 and developmental theory.

## 1. Continual learning under block-reversal contingency (no episodic resets)

- **Plant and task:** exact D1 plant and task (`docs/data/mc_d1_ladder.json` `chosen_A_task_extra`), with `task.reversible=True`, `task.block_trials=10`, `n_blocks=6` (`c_plus` flips every 10 trials via `base_c_plus ^ (block_idx & 1)` -> sequence `c_ref, 1-c_ref, c_ref, ...`), `n_life_trials = 60` per life condition per seed. Environmental stream fixed across all seeds/arms (`life_stream_seed=77001`, `contingency_seed=88001`). `m_env_unrewarded_amplitude = -1.0`, `reward_amplitude` and all other task fields from laddered D1 `task_base`/`chosen_A_task_extra`.
- **Arms (separately named, never conflated):**
  - `A`: mechanistic local plasticity (`mechanism_origin="mechanistic_teacher"`, fixed equations, `mech_lr = ladder["chosen_A_mech_lr"]`, `mech_mult_soft=False`, `mech_tau_elig_ms=200 ms`, `mech_mod_source="m_env"`), synaptic weights plastic during life.
  - `C` (if R3 `C` checkpoints `C_rule_seed{s}.pt` exist for the selected seeds): frozen learned hybrid residual rule (`f_theta` frozen, `mechanism_origin="hybrid_residual"`, labelled *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization* — never emergent plasticity). Uses `life_init_sd_c` from the R3 checkpoint on `seeds 1,2,3,4,5,6` (matching R3 C training seeds).
  - `E-assisted` (optional named comparison arm, if trained in D1 comparison batch on seeds matching `--cont-seeds`): frozen learned `f_theta` (`mechanism_origin="meta_learned_functional_objective"`, `input_diet` from its own config — reported explicitly, never called `E-strict`). Default execution runs `A,C` (plus `E-assisted` on matching seeds if checkpoints are supplied and listed explicitly in `missing_checkpoints_not_run` otherwise).
- **Life protocol:**
  - One continuous canonical lifetime per condition (`plastic_on` and `plastic_off` branch from bitwise-identical `life_init` engine snapshots). `lifetime_step` strictly increases; `n_episodic_resets = 0`; `f_theta` `state_dict` verified bitwise unchanged before/after life (`rule_sd_unchanged`).
  - `plastic_off` control has `plasticity_enabled=False` throughout life (`s_ampa` verified bitwise unchanged end vs start). `plastic_on` has `plasticity_enabled=True` and `rule.set_frozen(True)` (no runtime backprop, no RLS, no online `f_theta` update).
  - **Measurement on frozen observational clones only:** `probe_frozen_clone` clones the engine internally, sets `plasticity_enabled=False` and `f_theta` frozen, records held-out probe stream `777` (and separate ridge-fit stream `778` for external linear ridge observer fit — never written into brain). Canonical `lifetime_step` verified unchanged after every probe.
  - Per block `b`: early probe after `early_trials=2` trials (`n_probe_early=12` trials on stream `777`); late probe at block end (`n_probe_late=16` trials on stream `777`, `n_probe_fit=12` trials on stream `778`).
  - **Readout metric:** `congruent_hz(b) = sign(c_plus(b) == c_ref) * (O_anticip_rate(c_ref) - O_anticip_rate(other cue))`, where `c_ref = rewarded_cue_in_block(0, contingency_seed)`. `congruent_hz > 0` means the O anticipation population prefers the currently rewarded cue in that block. Also report target-congruent `pr["o_anticip"]["diff_hz"]` (`o_target_congruent_diff_hz`), `mean_e_rate_hz`, and external ridge target/cue accuracy.
- **Pre-registered group support criterion (`frozen_rule_continual_learning_supported_preregistered`):**
  - `n_seeds >= 5` (planned `6` seeds `1–6` where checkpoints exist);
  - paired `late_congruent_on - late_congruent_off` (averaged over the 6 blocks) mean `> 0` AND one-sided paired sign-flip permutation p `< 0.05`;
  - all seeds: `plastic_off` `s_ampa` bitwise unchanged, `f_theta` bitwise unchanged, lifetime monotonic with `0` resets, probe canonical steps untouched.
  - Also report `early` vs `late` within-block relearning gap (`late - early` congruent Hz on `plastic_on` vs `plastic_off`), per-block `congruent_hz` sequences, per-seed `k/n` late directional gains (`late_congruent_on - late_congruent_off > 0`), and `sign_test_p_one_sided`. When the pre-registered group criterion is not met, report the measured per-seed numbers honestly (conservative low-convergence label included with explicit explanation that group criterion was not met).

## 2. L4E -> L23E pathway synapse lesion and recovery on V1 laminar scaffold

- **Plant:** `v1_laminar` scaffold, `N=1000` fixed soma positions, `mean_in_degree=40.0`, task = laddered D1 `delayed_reward_cue` task parameters (`reversible=False`, `m_env_unrewarded_amplitude=-1.0`), background from locked R2 precheck `chosen_background` if present (else recorded G0 fallback, source string recorded in JSON), arm `A` `mech_lr = ladder["chosen_A_mech_lr"]`, `mech_mult_soft=False`, `mech_tau_elig_ms=200 ms`.
- **Seeds:** `6` seeds `61,62,63,64,65,66` (`>=5` required).
- **Pre-lesion acquisition:** `pre_acq_trials=24` trials (`24 * period_ticks` ms ticks) on ONE continuous canonical lifetime with `plasticity_enabled=True`, `f_theta` frozen, never reset. Pre-lesion probe on frozen clone (stream `777` test `n_test=16`, stream `778` fit `n_fit=12`).
- **Pathway lesion:** `lesion_edges` with `source_cell_ids = L4E` (`c_L4>0.5 & is_exc`), `target_dst_cells = L23E` (`c_L23>0.5 & is_exc`), `fraction=0.5`, `only_exc=True`, dedicated numpy RNG seed `seed*31+7` (organism background/task RNG streams untouched so branches stay paired). `source_cell_ids=None` default behaviour of `lesion_edges` is unit-tested bitwise unchanged. Soma positions never change (`lost_cells=0` anatomically). Exact lost `(src, dst)` multiset computed from pre-lesion vs immediate-post-lesion edge multisets.
- **Immediate post-lesion probe** on frozen clone (`imm_snapshot`): acute deficit `pre - imm` measured for O anticipation mean rate (`Hz`), target-congruent diff (`Hz`), and ridge target accuracy.
- **Five recovery arms branched from ONE bitwise-identical `post_lesion_sd` snapshot** (all with `f_theta` frozen, `mechanisms.spine_turnover=False`, `struct_interval_ticks=1000` ticks, `recovery_trials=30` trials = `30 * period_ticks` ms ticks continuous life, probes on frozen clones with identical streams `777`/`778`):
  1. `no_learning_fixed_edges`: `plasticity_enabled=False`, `structural_birth=False` (controls for spontaneous recovery / baseline drift).
  2. `synaptic_plasticity_only`: `plasticity_enabled=True`, `structural_birth=False` (local synaptic reweighting alone).
  3. `plasticity_plus_birth_low_budget`: `plasticity_enabled=True`, `structural_birth=True`, `structural_max_birth_per_event = round(0.25 * std_birth)` (`std_birth=100` -> `25`).
  4. `plasticity_plus_birth_standard_budget`: `plasticity_enabled=True`, `structural_birth=True`, `structural_max_birth_per_event = 100`.
  5. `plasticity_plus_birth_high_budget`: `plasticity_enabled=True`, `structural_birth=True`, `structural_max_birth_per_event = round(2.0 * std_birth)` (`200`).
  - For each arm also verify `f_theta` `state_dict` bitwise unchanged before vs after recovery (measured, replacing any placeholder) and `s_ampa` mean absolute change (`no_learning` expected `0.0`).

### Exact anatomy vs functional accounting (reported side by side, never conflated)

- `unique_lost_pairs_count` (`|L|` from exact pre vs immediate-post lost multiset unique pairs), `exact_lost_pairs_reformed_count` (`|L ∩ E_end_pairs|`), `unique_exact_reformation_fraction` (`|L ∩ E_end| / |L|`).
- `gross_added_pairs_present_at_end_not_at_imm` (`|E_end \ E_imm|`), `removed_during_recovery_pairs_from_imm` (`|E_imm \ E_end|`), `net_edge_change` (`E_end - E_imm`). Exact identity checked per seed per arm: `gross_added_present - removed_during == net_edge_change`.
- **Functional metrics (model-only, `comparison_type="in_silico_model_reliance_only"`):**
  - `functional_recovery_delta_rate_hz = post_O_rate - imm_O_rate` (post-minus-immediate);
  - `post_minus_no_learning_post_rate_hz` paired against `no_learning_fixed_edges` post O rate on the same seed (paired one-sided perm p and mean ± sd); pre-registered `plasticity_over_frozen_gain_supported` for non-`no_learning` arms iff `>=5` seeds, mean `post - no_learning > 0`, perm p `< 0.05`, and all seeds stable (`mean_e_rate_hz < 45 Hz` on post probe);
  - `functional_recovery_delta_target_diff_hz` and signed `fraction_of_rate_deficit` (descriptive only, since `acute_deficit` can be near zero or negative — `acute_deficit` itself reported on every seed so denominator behaviour is transparent);
  - external ridge target accuracy pre / imm / post on frozen clones.
- **Developmental theory birth-budget scaling block:** across the 3 birth caps (`25, 100, 200` at fixed interval `1000` ticks), report `max_birth_per_event` budgets, mean `unique_exact_reformation_fraction`, mean `post - no_learning` functional gain (`Hz`), mean `gross_added_pairs_present_at_end`, and Pearson `r` of budget vs each (`n=3` budget levels — explicitly descriptive with `n=3` small-sample caveat, never overclaimed as a statistical law). Tests whether **resource budget buys gross synaptogenesis / functional compensation without exact blueprint restoration**.

## 3. Secondary VIP incoming-excitatory lesion — model reliance only

- VIP cells are `vip_expr > 0.5`, the co-expression subset of 5HT3aR (`5HT3aR` taxonomy non-overlapping PV/SST/5HT3aR with VIP subset — never disjoint bucket).
- From identical `pre_lesion_sd`, apply `lesion_edges(target_dst_cells=vip_ids, fraction=0.5, only_exc=True, seed=seed*37+11)` on a dedicated branch engine (`plasticity_enabled=False` during lesion construction).
- Acute immediate probe (0 recovery ticks) compared with pre-lesion O anticipation rate/target diff.
- Paired matched-duration branches from identical lesioned post-acute state vs unperturbed `pre_lesion_sd` (no lesion), run `recovery_ticks` steps in lockstep with identical task stream seeds, for `plastic_on` (`plasticity_enabled=True`) and `plastic_off` (`False`) recovery conditions; `f_theta` frozen throughout. Report `lesioned - unperturbed` O anticipation rate and target-congruent diff with signed mean ± sd and one-sided permutation p (explicitly labelled one-sided `p` for `>0` direction alongside signed mean — for a negative mean (deficit) interpret signed mean and per-seed values; report two-sided permutation p as well for unambiguous two-sided inference). `lifetime_steps_equal_after_matched_duration` verified True.
- Every VIP and lesion manifest/result carries `comparison_type="in_silico_model_reliance_only"` and `biological_claim_ceiling="algorithmic_level_only"`. Explicit ceiling statement: in-silico VIP or L4->L2/3 lesions show **what the model relies on**, NOT that biological VIP/L4 pathways are necessary in vivo. `controlled_perturbation_matched` is never claimed (`count = 0`).

## 4. API / viewer integration scope tied to R5 lane

- `MicrocircuitRuntime` (`ncalive_brain/microcircuit/runtime_adapter.py`) exposes persistent microcircuit life on the existing FastAPI/WS server and 3D viewer without modifying legacy `BrainRuntime` behaviour (`engine_kind="microcircuit"`).
- `f_theta` is never trained online (`set_online_learning` with `enabled=True` returns `ok=False` -> HTTP 400). Local synaptic plasticity is toggled via `set_plasticity`.
- External `evaluate_snapshot` runs on a frozen clone with `plasticity_enabled=False` and `f_theta` frozen, leaving canonical `lifetime_step` unchanged (asserted before/after).
- Viewer snapshots/deltas/cell details never serialize latent/unlabelled channels (`e_lat_*`, `cell_h_*`) or `elig`. Soma positions sent to viewer are centered/scaled for display (`position_um` preserved in `cell_details`). In-silico lesion cards in viewer explicitly carry `comparison_type="in_silico_model_reliance_only"` and state that accuracy fields use a normalized activation proxy for microcircuit lesions (exact task learning evaluation is on frozen clones via `evaluate_snapshot`).
