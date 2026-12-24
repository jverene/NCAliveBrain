# D2 item 6 pre-registration — initial `tau` prior ablation (written before any `tau` prior ablation run)

Committed on `main` before running any `latent_tau_prior` ablation meta-training. Governing rules: `AGENTS.md` rules 3, 4, 10, 12; `docs/UNIFIED_MICROCIRCUIT.md` section "Latent time constants `tau_k` and prior ablation" and D2 item 6.

## 1. Scientific question and exact claim wording

- **Question:** how much of any observed local credit assignment depends on (a) the **initial distribution of latent time constants** (`log_spaced` vs `uniform_tau` vs `random_loguniform`) and (b) **learning `log_tau_k` offline** (`learn_log_tau=True` vs fixed non-learnable `learn_log_tau=False`)?
- **Prior modes (all in `initial_latent_taus_ms`):**
  - `"log_spaced"`: `geomspace(tau_min_ms=5.0, tau_max_ms=2000.0, K_latent)` (multiscale log-spaced prior of primary);
  - `"uniform_tau"`: all `K_latent` channels start at `uniform_tau_ms = 50.0 ms` (no initial multi-timescale diversity);
  - `"random_loguniform"`: `K_latent` initial `tau_k` drawn uniformly in `ln(tau)` on `[5, 2000] ms` from deterministic seed sequence `[cfg.seed, 99173]` (per-seed random draw from the log-uniform prior, controlling for the specific deterministic `geomspace` grid).
- **Exact claim wording when latent traces carry credit (mandatory whenever reported):**
  > *"the network discovered how to use generic multiscale latent state for credit assignment"*
  Never *"temporal memory emerged without temporal inductive bias"* (even for `uniform_tau` with `learn_log_tau=True`, because `tau_k` remain learnable exponential filters trained by multi-trial BPTT — temporal filter inductive bias and BPTT credit across trials exist).
- Always report `bptt_horizon_ms = K_trials_in_win * period_ms` alongside every meta-trained result, `f_theta` bitwise frozen verification during life, `K_latent`, and `input_diet.allowed_groups`.

## 2. Reference arm selection (pre-declared contingency — never an anti-rescue)

- **Case 1 — `E-strict` D1 primary ran and produced a frozen primary config:**
  - Reference arm = **`E-strict`** at its **frozen primary config** (`docs/data/mc_e_diagnostic_budget.json` `frozen_primary_flat` / `frozen_primary_sha256`), exact laddered D1 plant and task (`ladder["chosen_A_task_extra"]`, `ladder` L0/L1 pass), `n_meta_updates=120`, `B` from frozen primary, `loss_mode` from frozen primary.
  - Budget registration via `register_e_strict_runs_batch` with `purpose="preregistered_tau_prior_ablation"`, `pre_registration_ref="docs/D2_TAU_PRIOR_PREREGISTRATION.md"`, and `allowed_axis_overrides` containing **only** the exact flat dot-paths that differ from `frozen_primary_flat` (subset of `["cfg.input_diet.latent_tau_prior", "cfg.input_diet.uniform_tau_ms", "cfg.input_diet.learn_log_tau", "meta.learn_log_tau"]` — none of these are forbidden rescue tokens and all are whitelisted by `diagnostic_budget.py`). `diagnostic_search` budget count is unchanged (`purpose != "diagnostic_search"`).
- **Case 2 — `E-strict` is a bounded negative at the D37/D41 screen (primary intentionally not run, `frozen_primary_sha256` is `None`):**
  - Do **not** run `E-strict` `tau` prior ablations of a rule that failed to show existence, and do **not** register anything under `E-strict` budget.
  - Instead run the **identical 5-condition `tau` prior ablation design on the named `E-assisted` comparison arm** (`arm="E-assisted"` in every filename, manifest, table row and claim; never labelled `E-strict`). `E-assisted` runs are not `E-strict` runs and do not touch the `E-strict` budget ledger. Its `log_spaced, learn_log_tau=True` baseline reuses the `E-assisted` D1 comparison checkpoints on the same seeds. Claim wording additionally states the arm is `E-assisted` (assisted input diet) and never claims strict-diet temporal-memory emergence.

## 3. Conditions, seeds, and pairing

- **Seeds:** `4` seeds `21, 22, 23, 24` (subset of primary seeds, identical across all 5 conditions so every comparison is seed-paired).
- **Five conditions** (same `cfg` plant, task, `K_latent`, `edge_hidden`, `edge_layers`, `lr`, `w_*` objective weights, `n_meta_updates`, `B`, `K_trials_in_win` as the reference arm's baseline; ONLY the `tau` prior / learnability fields change):
  1. `log_spaced_learn` (`latent_tau_prior="log_spaced"`, `learn_log_tau=True`) — **reuses** reference arm baseline checkpoints on seeds `21–24` (0 new meta-training runs).
  2. `uniform_tau_learn` (`latent_tau_prior="uniform_tau"`, `uniform_tau_ms=50.0`, `learn_log_tau=True`) — 4 new meta-training runs.
  3. `random_loguniform_learn` (`latent_tau_prior="random_loguniform"`, `learn_log_tau=True`) — 4 new meta-training runs.
  4. `log_spaced_fixed` (`latent_tau_prior="log_spaced"`, `learn_log_tau=False`) — 4 new meta-training runs (isolates value of offline `tau` learning on multiscale prior).
  5. `uniform_tau_fixed` (`latent_tau_prior="uniform_tau"`, `uniform_tau_ms=50.0`, `learn_log_tau=False`) — 4 new meta-training runs (strongest fixed single-timescale prior ablation).
  - Total new meta-training runs: `16` (in Case 1 budget-tracked as `preregistered_tau_prior_ablation`; in Case 2 named `E-assisted` runs outside `E-strict` budget).
  - Note on `d1_overrides`: pass `diet_extra={"latent_tau_prior": ..., "learn_log_tau": ...}` and `meta_extra={"learn_log_tau": ..., "num_threads_per_worker": 1}` so `meta` and `cfg_dict` are consistent (`d1_overrides` writes `cfg.input_diet.learn_log_tau` from `meta["learn_log_tau"]` and overrides `input_diet` extras afterward — verify `cfg.input_diet.learn_log_tau == meta["learn_log_tau"]` and `cfg.input_diet.latent_tau_prior == requested prior` before registering/running). Also `tau_init` initial `log_tau` in `EdgePlasticityNet` is set from `initial_latent_taus_ms(cfg)` at construction, so changing `cfg.input_diet.latent_tau_prior` genuinely changes initial `tau_base_ms` even though `meta` does not list `latent_tau_prior`.

## 4. Life evaluation and analysis metrics (all on frozen clones, `f_theta` bitwise frozen)

- Exact D1 life protocol (`eval_trained_seed_worker`, `D1_LIFE_DEFAULTS` `n_life_trials`, `n_probe_fit_trials`, `n_probe_test_trials`): life arms `contingent`, `no_learning` (`plasticity_enabled=False`), `shuffled_M_env`, `zero_modulator` (`modulator_gain=0`), probes `777` and `ind` held-out stream, external ridge fit on disjoint fit trials/streams.
- Per condition report:
  - `O anticipation diff (777)` and `ind` (mean ± sd Hz);
  - paired `contingent - no_learning` and `contingent - shuffled_M_env`, `contingent - zero_modulator` contrasts with one-sided permutation p (`summarize_arm_life_runs`);
  - `above_chance_vs_no_learning_preregistered` and `emergent_reward_gated_credit_assignment_supported` (D1 preregistered group criteria, labelled per arm's true input diet);
  - per-seed convergence `k/n` using D1 `per_seed_convergence_criterion` with verbatim low-convergence label `"low-convergence / anecdotal — weak evidence for constraint-driven generality"` wherever `convergence_fraction < 0.5`;
  - `contingent` probe `mean_e_rate_hz` (stability `<45 Hz` check), `s_ampa_end_mean`;
  - `learn_log_tau=False` conditions: verify `log_tau` parameter did not change during offline training (`initial_tau_ms == final_tau_ms` recorded from checkpoint/rule state).
- **Paired condition contrasts vs `log_spaced_learn` baseline** on the same 4 seeds:
  - mean paired difference in `contingent - no_learning` gain (Hz) with one-sided/two-sided sign-flip permutation p (4 seeds -> minimum non-zero two-sided perm p = `2/16 = 0.125`; report exact p and effect sizes, never claim p `< 0.05` significance at n=4 when discrete permutation floor exceeds `0.05`!). State explicitly: `n=4` seeds give minimum one-sided paired sign-flip p `= 1/16 = 0.0625`, so `tau` prior ablation is interpreted primarily by effect sizes and directional consistency (`k/4` seeds), not binary p `< 0.05` thresholds.
- Save results to `docs/data/mc_d2_tau_prior_ablation.json` and write `MC_D2` / `EXPERIMENTS.md` `tau` prior section including BPTT horizon, `K_latent`, diet label, and exact claim wording.
