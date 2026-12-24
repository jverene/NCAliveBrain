# D4 protocol pre-registration — biological relevance hypotheses, falsifiers, and claim ceilings

Committed on `main` before running any D4 comparison against held-out real biological measurements. Governing rules: `AGENTS.md` rules 12, 15; `docs/UNIFIED_MICROCIRCUIT.md` section 9 ("What emergence licenses us to say about real brains").

## 1. Purpose and non-negotiable ceiling

- D4 turns model-side mechanisms and calibrated model responses into **risky, falsifiable hypotheses** about biological nervous systems. Emergence in an artificial network is at most an **existence proof / candidate mechanism generator** (`algorithmic_level_only`), never proof that real brains use the same mechanism, molecule, or optimization objective.
- Permitted and forbidden inference chain (verbatim ceiling):
  - Valid chain: `emergence in model -> candidate algorithmic mechanism -> distinctive risky prediction -> biological test`.
  - Even a perfect D1/D2/D3 result licenses at most: *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."* It does not establish what evolution did, whether evolution optimized an equivalent objective, or which molecule implements a trace.
  - When latent credit is via generic learnable multiscale `tau_k` filters, use *"the network discovered how to use generic multiscale latent state for credit assignment"* — never claim absence of temporal inductive bias.
  - A/B/C mechanisms are labelled verbatim: *"distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"* — never emergent plasticity machinery.

## 2. Required structure of every D4 prediction entry (`docs/data/mc_d4_predictions.json`)

Each entry `p_i` (`id`, `title`, `source_model_lane`, `source_mechanism_origin`, `arm`, `mechanism_origin`, `training_signal`, `input_diet` (`allowed_groups`, `K_latent`), `latent_tau_prior`, `bptt_horizon_ms`, `comparison_type`, `biological_claim_ceiling="algorithmic_level_only"`, `claim_scope` via `claim_scope_label`, plus:
1. `model_finding_reference` — pointer to exact measured JSON path(s) in `docs/data/` and measured numbers motivating this prediction (never invented; if the motivating lane was negative or low-convergence, state that explicitly and label the prediction exploratory rather than supported).
2. `algorithmic_hypothesis` — what computational-level mechanism would produce the model observation (phrased at algorithmic level, never molecular necessity).
3. `distinctive_prediction` — quantitative directional and where possible magnitude/timescale prediction that **differs from a specific alternative** (state `alternative_explanation` explicitly so prediction discriminates hypotheses rather than fitting anything).
4. `falsifier` — concrete observation on specified real data/perturbation that would falsify this prediction (pre-specified sign, metric, threshold, and sample unit before computing the real-data test statistic).
5. `biological_test_sketch` — concrete experimental design (preparation, pathway/readout, timing/perturbation parameters, controls) that would test the prediction in real biology, explicitly separated from what we have data for in this repo.
6. `real_data_test` (where testable on already-downloaded public data without new fitting to the test outcome):
   - `status` in `{"tested_heldout_real_data", "tested_natural_condition", "model_only_untested_on_matched_biology"}`;
   - `dataset_source` (exact Allen NWB well-known-file ID, session/specimen IDs, or MICrONS static file version — measured only);
   - `comparison_type` exact tag:
     - `out_of_condition_natural` for locomotion/state comparisons in 2P (always noting locomotion correlates with arousal/pupil/neuromodulators and is NOT clean causal evidence);
     - `unmatched_prediction` for model predictions without matched real perturbation measurement (including model-only lesion/circuit predictions tested against natural conditions not matched to the model lesion pathway);
     - `in_silico_model_reliance_only` for model-side lesion/channel-scramble readouts themselves;
     - `controlled_perturbation_matched` is NEVER assigned in this repo (`controlled_perturbation_matched_count = 0`, asserted in tests) because we have no matched real biological pathway intervention dataset.
   - `pre_specified_threshold` and `measured_real_value` / `measured_model_value` with numbers and seed/draw spread (`n`, mean, sd), `passed_falsifier_test` boolean computed mechanically from `falsifier` rule (report failures honestly — a falsified D4 prediction is a valuable scientific outcome, not hidden).
   - `claim_scope` column in every rendered table (`EXPERIMENTS.md` `MC_D4` block derived from `comparison_type` + `biological_claim_ceiling`).

## 3. Guard against test-set leakage in real-data D4 tests

- Any real-data statistic used as a **D4 test target** must come from data NOT used to choose the prediction's sign, threshold, or model parameters:
  - For model predictions derived from R4 calibration, prefer held-out sessions (`real_heldout_sessions` — specimens 2 and 3, never refitted on) or held-out temporal frequencies (`heldout_tfs_hz = [1, 4, 8, 15]` Hz — never used in CEM fit which used `2.0 Hz` only), or model parameters drawn from preregistered model settings (e.g. mechanistic `A` reference settings or frozen primary — not re-tuned on the test outcome).
  - For internal-model trace predictions tested only in silico on a held-out model seed set disjoint from discovery seeds, state clearly that it is a model-level generalization check (still `unmatched_prediction` biologically, not a biological test).
- Every `D4` JSON block and manifest passes `validate_manifest` and `_contains_forbidden` is None. Every manifest carries required fields (`training_signal`, `mechanism_origin`, `arm`, `input_diet`, `latent_tau_prior`, `comparison_type`, `convergence_evidence`, `causal_ablation_evidence`, `biological_claim_ceiling="algorithmic_level_only"`).
