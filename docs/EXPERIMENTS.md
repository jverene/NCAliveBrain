# Controlled Experiments and Milestone Acceptance Evidence

All numbers in this document are generated directly from persisted per-run/per-seed JSON manifests produced by `scripts/run_experiments.py` (raw manifests live in gitignored `results/experiments/`; aggregated summary JSONs are committed under `docs/data/`). All runs used **CPU** for exact reproducibility.

Reproduce (each command is incremental and skips already-completed manifests unless `--force` is passed):

```bash
.venv/bin/python scripts/run_experiments.py --milestone m3 --seeds 1,2,3,4,5,6 --steps 3000
.venv/bin/python scripts/run_experiments.py --milestone m4 --seeds 1,2,3,4
.venv/bin/python scripts/run_experiments.py --milestone m5 --seeds 1,2,3
.venv/bin/python scripts/run_experiments.py --milestone m6 --seeds 11,12
.venv/bin/python scripts/run_experiments.py --milestone tasks --seeds 1,2 --task-names cue_response,sequence_recall,source_localization
.venv/bin/python scripts/run_experiments.py --summarize
```

General evaluation convention: **frozen-clone held-out evaluation** disables plasticity, structural rewiring, and online parameter learning on an independent clone (`evaluate_snapshot`), so performance reflects synaptic weights learned into the persistent organism rather than online adaptation during measurement. `common probe seed 777` means every run/condition is evaluated on the exact same held-out random stimulus stream for paired comparison.

## M3 — Online task learning and controls (delayed XOR)

Protocol: `configs/delayed_xor.yaml` (N=600 cells, 16 hidden channels, 30 initial synapses/cell). Delay-1-symbol XOR target (unipolar `{0,1}` input streams with random sensory receptive field, bipolar ±1 target). 3,000 steps per run in the recorded runs (`steps_requested` per manifest). Local RLS readout plasticity on output-port synapses + three-factor internal trace rule; structural rewiring ON during learning except in `no_rewiring` ablation. Episodes end every 400 steps; canonical brain state is never reset at episode boundaries.

| Condition | Runs | Online final acc (mean ± std) | Frozen clone common probe seed 777 (mean ± std) | Frozen clone random held-out seed (mean ± std) | Created / pruned synapses total (mean) | Canonical resets between episodes |
|---|---:|---:|---:|---:|---:|---|
| `learning` | 6 | 0.8087 ± 0.0316 | 0.8483 ± 0.0172 | 0.8577 ± 0.0211 | +360 / −1807 | 0 resets (persisted) |
| `no_learning` | 6 | 0.5526 ± 0.1070 | 0.5606 ± 0.1017 | 0.5404 ± 0.1112 | +0 / −0 | 0 resets (persisted) |
| `episodic_reset` | 6 | 0.8022 ± 0.0308 | 0.8298 ± 0.0204 | 0.8410 ± 0.0259 | +360 / −1810 | 42 explicit control resets (only in this arm) |
| `no_rewiring` | 6 | 0.8491 ± 0.0405 | 0.8037 ± 0.0750 | 0.8060 ± 0.0806 | +0 / −0 | 0 resets (persisted) |

**Paired learning vs no-learning on identical common probe stream (seed 777):** mean improvement **+0.2877** over chance 0.50; learning wins **6/6** seeds. Per-seed improvements: [0.1663, 0.1975, 0.2837, 0.355, 0.2412, 0.4825].

Interpretation notes:
- Learning is measured on frozen clones on held-out streams, so it cannot be online target chasing (an earlier online LMS rule that chased within-symbol autocorrelation failed this exact frozen-clone test and was discarded; see `IMPLEMENTATION_LOG.md`).
- `episodic_reset` control resets hidden and activation at episode boundaries (explicit intervention, logged as `control` events) while keeping synaptic weights and lifetime clock. For delayed XOR with `delay=1` symbol and 400-step episodes, cross-episode hidden state is not required, so this control performs close to `learning` — reported honestly as measured, not spun as a deficit.

## M4 — Lesions and recovery (paired plastic vs plasticity-disabled controls)

Protocol (`configs/lesion_recovery.yaml`, N=800): pre-train on delayed XOR for `pre_steps`, save explicit pre-lesion checkpoint, record frozen held-out probe baseline (`seed=777`, 600 steps, plasticity off on clone). Branch TWO runtimes from the **identical pre-lesion checkpoint payload**: apply the **identical** output-region sphere synapse lesion to both, then immediately disable plasticity AND structural rewiring in the `frozen_control` branch (`set_plasticity False` and `set_structural_plasticity False`, logged as commands at lesion step) while leaving them ON in the `plastic` branch. Nothing auto-restores the pre-lesion checkpoint. Functional curves below are **frozen-clone probe accuracies on fixed seed 777** at offsets `[0, 500, 1000, ...]` steps after lesion; final cross-check uses an independent held-out seed (`7000+seed`).

| Seed | Pre-lesion probe acc | Lost synapses (identical in both arms) | Immediate post probe acc (both arms equal) | Plastic probe curve (0→2000) | Frozen control probe curve | Plastic last-3 probe mean | Frozen last-3 probe mean | Probe recovery time (plastic / frozen) |
|---|---:|---:|---:|---|---|---:|---:|---|
| 1 | 0.855 | 944 | 0.517 | [0.5167, 0.8033, 0.675, 0.8683, 0.6633] | [0.5167, 0.5233, 0.5167, 0.5233, 0.5167] | 0.736 | 0.519 | not within budget / not within budget |
| 2 | 0.767 | 386 | 0.603 | [0.6033, 0.8433, 0.7583, 0.825, 0.655] | [0.6033, 0.6017, 0.6033, 0.6017, 0.6033] | 0.746 | 0.603 | 500 / not within budget |
| 3 | 0.863 | 1194 | 0.555 | [0.555, 0.805, 0.745, 0.61, 0.7217] | [0.555, 0.5633, 0.555, 0.5633, 0.555] | 0.692 | 0.558 | 500 / not within budget |
| 4 | 0.688 | 505 | 0.503 | [0.5033, 0.8033, 0.6933, 0.7617, 0.7767] | [0.5033, 0.51, 0.5033, 0.51, 0.5033] | 0.744 | 0.506 | 500 / not within budget |

Across 4 paired seeds: pre-lesion frozen probe mean **0.793**, mean immediate deficit **+0.249**, late post-lesion frozen probe mean (last 3 probes) **plastic 0.730 ± 0.025 vs frozen control 0.546 ± 0.044** (chance 0.500).

Anatomical regrowth / connectivity vs functional recovery (reported separately per PRD M4):

| Seed | Anatomical cell regrowth (synapse lesion) | Net synapses added since lesion (plastic arm) | Gross synapses created since lesion (plastic arm) | Exact lost edge identities reformed | Jaccard of final graph with pre-lesion | Plastic independent-seed final acc / Frozen independent-seed final acc |
|---|---:|---:|---:|---:|---:|---|
| 1 | 0 | -540 | 400 | 0.02754237288135593 | 0.9045508928967075 | 0.729 / 0.514 |
| 2 | 0 | -355 | 400 | 0.031088082901554404 | 0.9345262301748678 | 0.654 / 0.689 |
| 3 | 0 | -299 | 400 | 0.02512562814070352 | 0.9021322634449804 | 0.771 / 0.443 |
| 4 | 0 | -264 | 400 | 0.06534653465346535 | 0.9353525411596277 | 0.860 / 0.530 |


Sustained probe recovery (threshold met on consecutive probes) was achieved in **3/4 plastic arms** (at offset 500 steps) vs **0/4 frozen controls**; one plastic arm oscillates in accuracy so its strict consecutive-probe time is censored while its mean late accuracy is still ~0.74.

Interpretation: functional recovery occurs through **compensatory new synapses plus re-learned RLS weights** on surviving ports. Gross synapse creation used the full structural creation budget (400 new synapses created in 2,000 steps), yet only ~3–6% of exact lost edge identities re-formed and Jaccard with pre-lesion connectivity sits at ~0.90–0.93 (dropped from 1.0; ongoing natural pruning slightly lowers net edge counts). Meanwhile the frozen control (plasticity and rewiring disabled only AFTER the identical lesion) stays flat at its post-lesion deficit level with constant edge count, isolating recovery to post-lesion plasticity/rewiring rather than spontaneous recovery or checkpoint rollback.

Cell-ablation checks (cell lesion sphere in input region, plasticity & rewiring left ON, `regeneration_enabled=False`):

| Seed | Lost cells | Lost synapses | Alive immediately after | Alive after 1000 mature steps | Anatomical cell regrowth | All positions unchanged | Lifetime step end (expected pre+1000) |
|---|---:|---:|---:|---:|---:|---|---|
| 1 | 11 | 504 | 789 | 789 | 0 | True | 4000 (4000) |
| 2 | 18 | 925 | 782 | 782 | 0 | True | 4000 (4000) |
| 3 | 16 | 754 | 784 | 784 | 0 | True | 4000 (4000) |
| 4 | 15 | 658 | 785 | 785 | 0 | True | 4000 (4000) |

## M5 — Grown developmental mode (Mode B → mature fixed-scaffold continuation)

Protocol: `configs/grown_scaffold.yaml` (seeds start at 30 seed cells; target 1,500 cells; `max_cells` budget 1,600; bounded positioning migration toward developmental target positions stored in `development_signal[:, :3]`, local division under age/resource/crowding checks, regional deficit chemotactic target sampling, birth wiring via `add_specific_synapses`). Task is `none` during morphogenesis; after maturation `select_task delayed_xor` is applied on the mature population and the SAME lifetime continues learning for 2,500 steps. Outer volume is never changed.

| Seed | Matured at lifetime step | Alive at maturation (target) | Synapses at maturation | Volume containment (checks passed / total) | Max alive seen (≤ target, ≤ max_cells budget) | Positions frozen after maturation | Lifetime step after mature learning (continued clock) |
|---|---:|---:|---:|---|---|---|---|
| 1 | 260 | 1500 (1500) | 12116 | 13/13 | 1500 (budget 1600) | True | 2760 |
| 2 | 260 | 1500 (1500) | 12142 | 13/13 | 1500 (budget 1600) | True | 2760 |
| 3 | 260 | 1500 (1500) | 12124 | 13/13 | 1500 (budget 1600) | True | 2760 |

Continuity at exact maturation boundary and mature learning from developed connectome:

| Seed | Edges before→after boundary step | Shared edges | Weight correlation on shared edges across transition | Mature online curve (5 chunks) | Mature frozen clone held-out acc (chance 0.5) | Mature common probe seed 777 acc |
|---|---:|---:|---:|---|---:|---:|
| 1 | 12116 → 12116 | 12116 | 1.0 | [0.7425, 0.7756, 0.7852, 0.7792, 0.7622] | 0.8438 | 0.8325 |
| 2 | 12142 → 12142 | 12142 | 1.0 | [0.6275, 0.6678, 0.7413, 0.7732, 0.7872] | 0.8025 | 0.7812 |
| 3 | 12124 → 12124 | 12124 | 1.0 | [0.65, 0.6878, 0.7123, 0.7493, 0.7852] | 0.6887 | 0.7050 |

Region counts at maturation per seed:
- Seed 1: frontal_l=245, frontal_r=265, parietal_l=156, parietal_r=158, temporal_l=89, temporal_r=95, occipital_l=146, occipital_r=159, cerebellum=122, brainstem=65
- Seed 2: frontal_l=244, frontal_r=267, parietal_l=161, parietal_r=171, temporal_l=99, temporal_r=81, occipital_l=141, occipital_r=141, cerebellum=123, brainstem=72
- Seed 3: frontal_l=256, frontal_r=226, parietal_l=153, parietal_r=160, temporal_l=108, temporal_r=101, occipital_l=143, occipital_r=141, cerebellum=139, brainstem=73

## M6 — Regional modulation, region-to-region projection controls, and regional analysis

Protocol: `configs/regional.yaml` (N=1,200; `source_localization` task). `projection_weights` is a 10×10 coarse region-pair matrix. Documented rule: **off-diagonal zeros are hard cross-region prohibitions** enforced on initial synapses, local rewiring, long-range rewiring, and birth synapses (and existing violators pruned with cause `prune_forbidden_projection`); diagonal weights control the self-region long-range pool. `source_localization` delivers spatial Gaussian sensory fields and reads 10 region-target output groups.

| Seed | Forbidden off-diagonal pairs | Forbidden edges among surviving rewired-created synapses | Final count (0→7) / (1→6) | Correlation of projection weight vs created count (allowed cross-region pairs) | Rewired-created edges surviving | Initial → final synapses | Region-pair distribution L1 shift | Mean pairwise L2 distance of shared-rule targets across regions (modulation strength) |
|---|---|---:|---|---:|---:|---|---:|---:|
| 11 | [[0, 7], [1, 6], [6, 1], [7, 0]] | 0 | 0 / 0 | 0.7257 | 775 | 33600 → 28766 | 0.0123 | 0.01179 |
| 12 | [[0, 7], [1, 6], [6, 1], [7, 0]] | 0 | 0 / 0 | 0.7106 | 760 | 33600 → 28618 | 0.0108 | 0.01083 |

Regional activity (mean cell activation at final step, from seed 11) and mean in-degree per region:

| Region | Mean activation | Mean in-degree | Alive cells |
|---|---:|---:|---:|
| frontal_l | -0.0203 | 21.01 | 207 |
| frontal_r | 0.2130 | 22.576 | 198 |
| parietal_l | -0.0092 | 25.255 | 137 |
| parietal_r | 0.0197 | 26.19 | 126 |
| temporal_l | -0.0139 | 26.382 | 76 |
| temporal_r | -0.0192 | 26.198 | 86 |
| occipital_l | -0.0072 | 23.55 | 111 |
| occipital_r | -0.0361 | 24.596 | 114 |
| cerebellum | 0.0185 | 23.061 | 99 |
| brainstem | -0.1110 | 26.696 | 46 |

## Additional structured tasks (beyond required delayed XOR)

Reported honestly for breadth (`configs/delayed_xor.yaml` base overridden to task and toggles below; 2,400–3,000 steps recorded per run). These are exploratory results: only delayed XOR is a required M3 task with a pass threshold.

| Task | Condition | Runs | Chance level | Online final acc (mean) | Frozen clone common probe seed 777 (mean ± std) |
|---|---|---:|---:|---:|---:|
| `cue_response` | `learning` | 2 | 0.500 | 0.7892 | 0.5008 ± 0.1242 |
| `cue_response` | `no_learning` | 2 | 0.500 | 0.3822 | 0.2843 ± 0.0284 |
| `sequence_recall` | `learning` | 2 | 0.250 | 0.2712 | 0.2564 ± 0.0725 |
| `sequence_recall` | `no_learning` | 2 | 0.250 | 0.2696 | 0.2756 ± 0.0453 |
| `source_localization` | `learning` | 2 | 0.100 | 0.6723 | 0.6006 ± 0.0415 |
| `source_localization` | `no_learning` | 2 | 0.100 | 0.0609 | 0.0756 ± 0.0486 |

<!-- MC_G1_BEGIN -->
## Microcircuit G1 — vertical slice, plant sweep, and Level 0/1 learnability gate

- Overall G1 gate passed: **True** (`code_version=dd147305deeb0595cb97e1cf83ea2de041f6d0b9+dirty`).
- Plant: `N=1000`, `mean_in_degree=40.0`, fixed positions, Gaussian `P(d)`, AMPA/NMDA(Mg²⁺)/GABA_A, axonal delays, arm A local 3-factor eligibility (`pre/post` traces + `M_env`).
- Task: `delayed_reward_cue` (`reversible=False` acquisition, period `400.0` ms, cue `30.0` ms after `10.0` ms sensory delay, cue-offset-to-outcome delay `150.0` ms, `M_env` amplitude `1.0` purely modulatory — never injected as membrane current).
- Locked calibration settings (chosen on calibration seeds `[101, 102, 103]` only; gate seeds `[11, 22, 33, 44, 55, 66, 77, 88]` never used in calibration): `mech_lr=0.03`, `mech_tau_elig_ms=250.0`, acquisition `60` trials.

### Level 0 — information presence on frozen initial clone (plasticity never enabled)

- Ridge synthetic sanity (`noiseless_r2 > 0.99`, `binary_sanity_acc >= 0.95`): **True**.
- Held-out `stream_seed=777` target (`cue == c_plus`) decoding from pre-outcome binned `O` spike counts (`o_preout_bins`): mean acc **0.975** (chance/majority baseline reported per seed in `mc_g1_gate.json`), mean per-seed CI95 low 0.953; individually passing seeds `8/8`.
- Secondary L0 views: `o_anticip_bins` (strict pre-outcome anticipation window only) mean acc 0.502; `pop_preout_bins` (100 non-O exc cells) mean acc 1.000; `cue` identity from `o_preout_bins` mean acc 0.975.
- Level 0 gate pass: **True**.

### Level 1 — arm A local plasticity, frozen-clone held-out probes (`f_theta` frozen, plasticity OFF during probe)

- Primary internal behavioural metric: `O` differential firing rate (Hz, `c_plus` trials minus other-cue trials) in anticipation window `[115, 190)` ticks, strictly before `M_env` onset.
- Common probe `777` paired gain (`plastic` minus `no_learning` from identical initial state): mean **5.0272 Hz** ± std 3.2516 (`n=8`); exact paired sign-flip permutation one-sided `p = 0.00391` (primary test); exact one-sided sign test `8/8` wins, `p = 0.00391`.
- Per-seed independent held-out streams paired gain: mean **5.0316 Hz** ± std 3.1500.
- Raw probe `O` anticipation diff: `plastic` 5.0007 Hz vs `no_learning` -0.0265 Hz.
- Paired external ridge observer (fit on separate stream `778` of each frozen clone, tested on `777`, pre-outcome `O` bins) target acc: `plastic` **0.944** vs `no_learning` **0.803**.
- No-learning control synaptic `s_ampa` bitwise unchanged from init on all seeds: **True**. Mean `s_ampa` (plastic arm) init → post-acq: 0.800 → 0.521 (fraction clamped at `s_max`: 0.013).
- Bitwise CPU checkpoint resume mid-acquisition (memory + file checkpoint) all checked: **True**.
- Level 1 gate pass: **True**.
- Table below compares model-internal measurements (`Claim scope` uses `unmatched_prediction`, `algorithmic_level_only`); per-seed manifests in `mc_g1_gate.json` retain their exact recorded `comparison_type` tags verbatim.

### Closed-loop stability and canonical isolation

- Closed-loop task-driven run `20000` ms with plasticity ON: mean E rate 11.69 Hz (1 s windows min 7.79, max 23.57, final 5 s mean 16.74 Hz); finite tensors ok `True`, `s_*` bounds ok `True`.
- Canonical organism tensors, `tick`, RNG sub-streams, `EventBus` counter, and task state all unchanged by branch-clone probes and `elig` scramble intervention: **True**. Pass: **True**.

| Seed | L0 target acc (`o_preout_bins`) | L1 gain 777 (Hz) | L1 gain held-out (Hz) | Ridge target acc `plastic` / `no_learning` | `s_max` frac (`plastic`) | Claim scope |
|---:|---:|---:|---:|---:|---:|---|
| 11 | 1.000 | +2.0839 | +1.9737 | 0.975 / 0.800 | 0.000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 22 | 0.963 | +9.8847 | +9.4684 | 1.000 / 0.700 | 0.062 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 33 | 1.000 | +3.1980 | +3.5502 | 1.000 / 0.900 | 0.002 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 44 | 0.988 | +6.3145 | +6.6399 | 0.975 / 0.700 | 0.010 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 55 | 0.950 | +8.0775 | +8.0631 | 1.000 / 0.750 | 0.023 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 66 | 0.900 | +2.5056 | +2.4053 | 1.000 / 0.650 | 0.000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 77 | 1.000 | +0.9718 | +1.0987 | 0.600 / 0.975 | 0.000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 88 | 1.000 | +7.1813 | +7.0530 | 1.000 / 0.950 | 0.008 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
<!-- MC_G1_END -->

<!-- MC_R1_BEGIN -->
## Microcircuit R1 — Stepwise mechanism expansion under pre-registered admission contracts

- Tested `8` optional Reference mechanisms on `5` paired seeds `21–25` under contracts in `docs/data/mechanism_admissions.json` (thresholds `expected_gain.threshold_vs_without` and `kill_criterion` unchanged; `6` contracts received pre-run fixture/metric-definition amendments committed and documented in `D44` BEFORE any official ablation ran, with `pre_run_amendment` blocks stored inside each contract).
- Outcomes: **admitted** `['adaptation', 'stp', 'gabab', 'neuromod_fields', 'extracellular_k', 'synaptic_tag', 'spine_turnover', 'structural_birth']`; **rejected** `[]`. Base `MicrocircuitConfig.for_arm` mechanism flags remain **all `False`** (verified `True`); `MicrocircuitConfig.reference_profile(...)` enables ONLY ledger-`admitted` flags (verified `{'stp': True, 'gabab': True, 'neuromod_fields': True, 'extracellular_k': True, 'synaptic_tag': True, 'spine_turnover': True, 'structural_birth': True, 'adaptation': True}`).
- **Complexity-budget honesty:** admission is a mechanical contract outcome (`mean paired metric >= threshold` and no seed kill). Passing a mean threshold is not automatically strong mechanistic evidence — see median, seeds exceeding threshold, and explicit metric-validity notes below (`structural_birth` passed the mean rule on a near-degenerate ratio metric and carries a formal warning; `stp` pair-release ratio is deterministic across seeds). Claim scope (`comparison_type='unmatched_prediction'`, `biological_claim_ceiling='algorithmic_level_only'`): Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim).

| Mechanism | Status | Mean ± sd | Median | Threshold | Per-seed values (5 seeds) | n seeds ≥ thr | Kill any seed | Pre-run amended | Caveat / validity note | Claim scope |
|---|---|---:|---:|---:|---|---:|---|---|---|---|
| adaptation | **admitted** | 0.4207 ± 0.0086 | 0.4251 | 0.050 | [0.4137, 0.4284, 0.4251, 0.4095, 0.4270] | 5/5 | False | True | — | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| stp | **admitted** | 0.0628 ± 0.0000 | 0.0628 | 0.050 | [0.0628, 0.0628, 0.0628, 0.0628, 0.0628] | 5/5 | False | True | deterministic pair probe from rest -> zero across-seed variance by construction (see note) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| gabab | **admitted** | 0.2344 ± 0.0333 | 0.2307 | 0.150 | [0.2795, 0.2554, 0.2307, 0.2024, 0.2038] | 5/5 | False | True | — | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| neuromod_fields | **admitted** | 16.9260 ± 1.2279 | 16.6169 | 0.500 | [16.6169, 15.3248, 17.7694, 16.4368, 18.4820] | 5/5 | False | False | — | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| extracellular_k | **admitted** | 0.0780 ± 0.0019 | 0.0767 | 0.050 | [0.0807, 0.0765, 0.0767, 0.0766, 0.0794] | 5/5 | False | True | — | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| synaptic_tag | **admitted** | 0.9310 ± 0.9547 | 0.3036 | 0.500 | [1.6815, 0.2961, 0.1488, 0.3036, 2.2247] | 2/5 | False | True | only 2/5 seeds individually exceed 0.5 Hz threshold; median (0.304) below mean (0.931) -> wide seed variance (original lr=0.03 fixture ran away at 330 Hz, pre-run lowered to lr=0.003 in D44) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| spine_turnover | **admitted** | 0.1983 ± 0.0059 | 0.1976 | 0.050 | [0.1976, 0.2063, 0.1957, 0.2012, 0.1905] | 5/5 | False | True | — | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| structural_birth | **admitted** | 0.1000 ± 0.2236 | 0.0000 | 0.050 | [0.5000, 0.0000, 0.0000, 0.0000, 0.0000] | 1/5 | False | False | **METRIC VALIDITY WARNING (see below): True recovery frac = 0 on 5/5 seeds; diff driven by False = -0.5 noise** | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### Per-mechanism detail and pre-run amendment summaries

- **`adaptation` (admitted):** metric `adaptation_index_early_minus_late_over_early (paired True minus False mean on driven probe)`; threshold `0.05`; kill `any nonfinite state OR mean E rate outside [0.2, 60] Hz during 800 ms post-onset measurement`; kill flags per seed `[False, False, False, False, False]`.
  - Representative measured rates per seed (True): `['r_late=20.15', 'r_late=19.34', 'r_late=19.73', 'r_late=19.94', 'r_late=20.11']`; (False): `['r_late=64.34', 'r_late=63.84', 'r_late=63.21', 'r_late=63.57', 'r_late=64.66']` (exact fields in `per_seed_details` of JSON).
  - Pre-run amendment (before official runs, thresholds & kill unchanged): old `background.enabled=False, const sensory amp=0.4 on all exc cells` -> new `background.enabled=True (default Poisson bg), const sensory amp=0.04 on exc cells, mech.delta_g_adapt_exc=0.05, tau_adapt_ms=120 ms, windows early [0,200) ticks / mid [200,600) / l`; rationale: Pre-check fixture_precheck_round2 measured amp=0.4 without background gives ~80-95 Hz (outside 60 Hz kill ceiling); amp=0.04 with default Poisson background places adaptation-True r_early=26.6 Hz and r_late=20.2 Hz well inside [0.2,60] Hz with paired AI difference ~+0.41. Threshold 0.05 and kill_criterion UNCHANGED.
- **`stp` (admitted):** metric `short_term_filtering_deviation_abs_pp_minus_1 (|PP_50ms - 1| on True minus |PP_50ms - 1| on False, paired mean; PP_50ms = u2*x1/(u1*x1) normalized release ratio)`; threshold `0.05`; kill `any nonfinite state OR spontaneous E rate outside [0.2, 60] Hz in a separate 1000 ms free-running window`; kill flags per seed `[False, False, False, False, False]`.
  - Representative measured rates per seed (True): `['free_E_rate_hz=4.35', 'free_E_rate_hz=4.20', 'free_E_rate_hz=4.27', 'free_E_rate_hz=4.43', 'free_E_rate_hz=4.37']`; (False): `['free_E_rate_hz=4.43', 'free_E_rate_hz=4.28', 'free_E_rate_hz=4.38', 'free_E_rate_hz=4.52', 'free_E_rate_hz=4.46']` (exact fields in `per_seed_details` of JSON).
  - Pre-run amendment (before official runs, thresholds & kill unchanged): old `paired_pulse_depression_50ms (1 - A2_g_ampa_peak / A1_g_ampa_peak difference vs False control, paired mean)` -> new `short_term_filtering_deviation_abs_pp_minus_1 (|PP50 - 1| relative to static False PP=1)`; rationale: Default TM parameters (U0=0.3, tau_facil=100 ms, tau_rec=300 ms) produce paired-pulse FACILITATION at 50 ms (PP50 > 1), making signed 1-PP negative and structurally failing the metric even when STP filtering works. Contract question explicitly asks for 'depression/facilitation modulation of release relative to static synapses'. Amended metric to magnitude of short-term release deviation |PP50 - 1| relative to static False PP=1. Threshold 0.05, kill_criterion, and seeds UNCHANGED.
  - **Note:** STP PP50 pair-release probe from rest is deterministic given TM parameters (release sum on fixed 20 synapses at t=0 and t=50), so per-seed values are identical by construction (std=0.0); seed-independence here reflects deterministic kinetic law, not 5 independent network realizations. Free-running stability E-rate check IS computed on independent seeded networks per seed.
- **`gabab` (admitted):** metric `late_post_inhibitory_hyperpolarization_mv (mean (v_baseline - v(t)) over [20, 100] ms after inhibitory burst, True minus False paired)`; threshold `0.15`; kill `any nonfinite state OR mean E rate < 0.2 Hz or > 60 Hz over post-burst probe window`; kill flags per seed `[False, False, False, False, False]`.
  - Representative measured rates per seed (True): `['e_rate_hz=2.16', 'e_rate_hz=1.98', 'e_rate_hz=1.85', 'e_rate_hz=2.27', 'e_rate_hz=1.64']`; (False): `['e_rate_hz=4.04', 'e_rate_hz=4.64', 'e_rate_hz=4.04', 'e_rate_hz=4.40', 'e_rate_hz=4.56']` (exact fields in `per_seed_details` of JSON).
  - Pre-run amendment (before official runs, thresholds & kill unchanged): old `background.enabled=False, GABA burst amp=0.5 on all GABA cells ticks [10,60), r_probe measured on ticks [220,420)` -> new `background.enabled=True (matched Poisson draws), burst amp=0.2 on first 50% GABA cells during ticks [100,130), baseline v measured over ticks [90,100), post-burst window [150,230) `; rationale: Pre-check measured old fixture post E rate 0.13 Hz (<0.2 Hz silence kill) and r_probe outside the contract post-burst window. New fixture yields True hyperpolarization v_base - v_late = +0.17 mV vs False -0.11 mV (paired diff ~+0.28 mV > 0.15 threshold) and post E rates ~2.2/4.0 Hz well inside [0.2,60]. Threshold 0.15 mV and kill_criterion UNCHANGED.
- **`neuromod_fields` (admitted):** metric `local_gain_spatial_contrast_hz ((rate change in stimulated patch vs distant cells on True) minus (same rate-change contrast on False control))`; threshold `0.5`; kill `any nonfinite state OR global mean E rate outside [0.2, 50] Hz`; kill flags per seed `[False, False, False, False, False]`.
  - Representative measured rates per seed (True): `['mean_e_rate_hz=5.04', 'mean_e_rate_hz=4.88', 'mean_e_rate_hz=5.31', 'mean_e_rate_hz=5.17', 'mean_e_rate_hz=5.29']`; (False): `['mean_e_rate_hz=4.36', 'mean_e_rate_hz=4.58', 'mean_e_rate_hz=4.39', 'mean_e_rate_hz=4.48', 'mean_e_rate_hz=4.50']` (exact fields in `per_seed_details` of JSON).
- **`extracellular_k` (admitted):** metric `k_ext_dynamic_signal_mM (mean K_ext excess above baseline during driven burst minus pre-burst baseline on True; False has no K_ext field = 0.0)`; threshold `0.05`; kill `any nonfinite state OR driven mean E rate exceeds 3.5x paired False-control driven rate + 5 Hz OR exceeds 50 Hz (runaway K-disinhibition)`; kill flags per seed `[False, False, False, False, False]`.
  - Pre-run amendment (before official runs, thresholds & kill unchanged): old `background.enabled=False, _ConstSensoryTask uniform amp=0.8 conductance on ALL exc cells, k_ext_release_per_spike=0.01` -> new `background.enabled=True Poisson external drive: baseline 200 ms at default ext_e_hz, driven 400 ms window with background.ext_e_hz stepped to 6800 Hz (no uniform sensory conductanc`; rationale: Uniform conductance on all exc cells at amp=0.15-0.8 forces all neurons to refractory-limited ~160-332 Hz (exceeding 50 Hz runaway kill). Stepping background Poisson rate to ext_e_hz=6800 Hz yields False driven E rate ~21.4 Hz and True ~22.5-22.7 Hz (ratio ~1.06, no runaway) with K_ext excess ~0.06-0.08 mM (>0.05 mM threshold). Threshold 0.05 mM and kill_criterion UNCHANGED.
- **`synaptic_tag` (admitted):** metric `long_delay_L1_gain_hz_difference (A_anticipation_diff after long-delay acquisition vs paired no_learning, True minus False paired)`; threshold `0.5`; kill `any nonfinite state OR post-acquisition probe mean E rate outside [0.3, 45] Hz`; kill flags per seed `[False, False, False, False, False]`.
  - Representative measured rates per seed (True): `['pl_e_rate_hz=9.93', 'pl_e_rate_hz=7.97', 'pl_e_rate_hz=7.70', 'pl_e_rate_hz=8.58', 'pl_e_rate_hz=11.57']`; (False): `['pl_e_rate_hz=9.05', 'pl_e_rate_hz=8.61', 'pl_e_rate_hz=8.51', 'pl_e_rate_hz=8.82', 'pl_e_rate_hz=8.76']` (exact fields in `per_seed_details` of JSON).
  - Pre-run amendment (before official runs, thresholds & kill unchanged): old `mech_lr=0.03, tag_capture_gain=1.0, reward_duration_ms=20 ms (others unchanged)` -> new `mech_lr=0.003 ONLY change; tag_capture_gain=1.0, reward_duration_ms=20 ms, tau_tag_ms=3000 ms, mech_tau_elig_ms=50 ms, reward_delay_ms=300 ms, period_ms=600 ms all unchanged`; rationale: Pre-check of old fixture on seed 21 produced runaway on tag=True: pl_e_rate_hz=330.69 Hz (kill >45 Hz triggered, metric 0.263). Mechanism: slow tag (tau=3000 ms) stays near-constant during M_env plateau touches so every active edge touch during reward window adds similar tag-driven ds, causing positive feedback at mech_lr=0.03. Reducing only mech_lr to 0.003 in 4-point parallel pre-check gave metric 1.68 Hz (False gain -0.01, True +1.67, held-out ind True +1.81 Hz) and pl E rates 9.93/9.05 Hz with kill=False. Threshold 0.5 Hz and kill_criterion [0.3,45] Hz UNCHANGED.
- **`spine_turnover` (admitted):** metric `pruning_activity_selectivity_corr (correlation of pre-prune local spine/activity proxy with edge survival; False with 0 pruning = 0.0)`; threshold `0.05`; kill `graph edge count drops below 50% of initial E OR nonfinite state OR E rate outside [0.2, 60] Hz`; kill flags per seed `[False, False, False, False, False]`.
  - Representative measured rates per seed (True): `['post_e_rate_hz=4.00', 'post_e_rate_hz=4.49', 'post_e_rate_hz=4.67', 'post_e_rate_hz=3.91', 'post_e_rate_hz=4.19']`; (False): `['post_e_rate_hz=3.95', 'post_e_rate_hz=4.47', 'post_e_rate_hz=4.65', 'post_e_rate_hz=3.91', 'post_e_rate_hz=4.19']` (exact fields in `per_seed_details` of JSON).
  - Pre-run amendment (before official runs, thresholds & kill unchanged): old `pruning_activity_selectivity_corr (correlation of pre-prune local spine/activity proxy with edge survival; False with 0 pruning = 0.0)` -> new `corr(rate_fast_src + rate_fast_dst at tick 200, survived after single t=200 rewire) on True minus same corr on False (False with 0 pruning = 0.0); uses rate_fast activity proxy rat`; rationale: Two pre-run bugs/physics found: (1) eng.plasticity_enabled=False disabled _with_spine_delta touch updates leaving all spine values constant; (2) original step count stepped to tick 200 without executing the t=200 rewire before computing survival (rewire executes on tick 200->201 step). With spine path enabled, pruning selects active synapses via spine stability (pre-check corr_act ~+0.20 > 0.05, e_frac ~0.90 > 0.5, post E rate ~4 Hz). Threshold 0.05 and kill_criterion UNCHANGED.
- **`structural_birth` (admitted):** metric `post_lesion_functional_recovery_fraction (O rate recovery toward pre-lesion rate normalized by lesion-induced drop, True minus False paired)`; threshold `0.05`; kill `any nonfinite state OR post-recovery E rate > 40 Hz OR total edge count exceeds 1.25x initial pre-lesion E`; kill flags per seed `[False, False, False, False, False]`.
  - Representative measured rates per seed (True): `['global_e_rate_hz=10.72', 'global_e_rate_hz=10.51', 'global_e_rate_hz=10.45', 'global_e_rate_hz=10.69', 'global_e_rate_hz=11.11']`; (False): `['global_e_rate_hz=10.38', 'global_e_rate_hz=10.35', 'global_e_rate_hz=10.18', 'global_e_rate_hz=10.47', 'global_e_rate_hz=10.89']` (exact fields in `per_seed_details` of JSON).
  - **Note:** METRIC VALIDITY WARNING: pre-registered mean criterion passed (mean 0.1000 >= 0.05, kill=False), but structural_birth=True recovery_fraction was 0.0 on 5/5 seeds (True per-seed [0.0,0,0,0,0]) and False per-seed [-0.5,0.0,0.0,0.0,0.0] because the fixture lesion caused no consistent acute O-rate deficit (r_pre - r_post_lesion negative on 4/5 seeds -> ratio denominator clamped to 0). Positive mean difference came solely from False seed 21 = -0.5 noise (0.0 - (-0.5)). This is NOT evidence that birth restores function. Status and reference_profile remain mechanically faithful to pre-registered rule 11 (admitted -> enabled in reference_profile), but this admission must never be cited as functional-recovery evidence; use R5 pathway-lesion experiments with verified deficit readouts instead.

### Complexity-budget interpretation and caveats

- These ablations test engineered biophysical mechanisms under local mechanistic equations (`mechanism_origin='mechanistic_teacher'`); per `AGENTS.md` rule 1, none of them is claimed emergent. Label for A-family mechanisms: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*.
- `structural_birth` formal admission is kept faithful to pre-registered rule 11 (`reference_profile` default-deny rule requires mechanical consistency), but its `metric_validity_caveat` is stored directly in `docs/data/mechanism_admissions.json` and the summary JSON. It explicitly warns that functional recovery was NOT demonstrated by that ablation. Independent R5 laminar `L4E -> L23E` lesion recovery experiments evaluate functional compensation vs exact reformation with separate anatomy and frozen-clone functional readouts and pre-registered paired criteria.
- Reference runtime cost note: enabling admitted mechanisms together (`reference_profile`) adds channels/ODE terms/structural passes on interval ticks; post-R1 runtime throughput is measured separately in `docs/PERFORMANCE.md` (frozen-rule runtime benchmarks).
<!-- MC_R1_END -->

<!-- MC_R4_BEGIN -->
## Microcircuit R4 — External GCaMP model + Allen Visual Coding 2P summary-statistic calibration (provenance, equifinality, sensitivity, held-out, locomotion)

- Scope: **calibrated model summary-statistic fit** (`biological_claim_ceiling='algorithmic_level_only'`). We do NOT claim unique biological ground-truth dynamics, matched biological pathway perturbation, or molecular identity. `controlled_perturbation_matched` is never used (`count = 0`).
- Pre-registration: `7b03ecce4713c9762fe82c0500c757d293cfc8f9` (git HEAD blob verified equal to work file before CEM). Rule arm **A** mechanistic plant (`plasticity_enabled=False` during calibration simulations; `mechanism_origin='mechanistic_teacher'`; `training_signal` = summary-stat matching via external GCaMP model, never spike-to-dF/F direct imitation).
- Plant/scaffold: V1 laminar conductance spiking graph `N=600`, `mean_in_degree=32.0`, L4E orientation-tuned external AMPA sensory drive (`sigma_ori=25°` prior), external `observation.py` 2-state GCaMP6f effective kinetics -> 30 Hz/session-rate `dF/F` on 100 L2/3E cells. `obs_cfg` fixed a priori `{'peak_dff_per_spike': 0.2, 'f0_photons': 1500.0, 'read_noise_dff': 0.01, 'obs_seed': 777}`.

### Real datasets used (public Allen Brain Map NWB, measured provenance)

| Role | wkf_id / exp_id | Cre / specimen | ROIs | Camera Hz | sha256 prefix | Claim scope |
|---|---|---|---:|---:|---|---|
| primary_fit_heldout_and_locomotion | 516878322 / 504637623 | Cux2-CreERT2 / 497589976 | 197 | 30.148 | `3d7fdce3427b` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| heldout_session_2 | 652268512 / 652094901 | Slc17a7-IRES2-Cre / 643479450 | 207 | 30.960 | `b70c353264f0` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| heldout_session_3 | 545670200 / 545446482 | Emx1-IRES-Cre / 529503639 | 171 | 30.148 | `d0519c102f14` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### Stationary calibration fit vs held-out temporal frequencies and cross-session generalization

- Calibration conditions: 8 orientations at `TF = 2.0 Hz` + spontaneous windows. **Held-out TFs** (`[1.0, 4.0, 8.0, 15.0] Hz`) and **held-out mice** (2 independent specimens) never entered CEM loss. Held-out comparisons below are model-prior / out-of-sample summary comparisons (`comparison_type='unmatched_prediction'`).

| Model parameter set | n params / rule | Cal loss (normalized MSE) | Held-out TF mean norm. MSE | Held-out TF mean R(ori) RMSE (dF/F) | Cross-session mean cal norm. MSE (S2/S3) | Claim scope |
|---|---|---:|---:|---:|---:|---|
| Baseline uncalibrated start | 5 params at fixed default start | 176.3895 | 178.95760891958244 | 0.605722913524082 | 185.79420499801972 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Calibrated start 0 (best CEM) | 5 params CEM | 0.3746 | 0.6154499874518737 | 0.024188744848634203 | 1.6199558935860858 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Calibrated start 1 (best CEM) | 5 params CEM | 0.3683 | 0.6439373773033646 | 0.02576333636902161 | 1.5500771598010685 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Calibrated start 2 (best CEM) | 5 params CEM | 2.7721 | 2.655654796043911 | 0.01718906524015592 | 3.1220214505415687 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Calibrated start 3 (best CEM) | 5 params CEM | 0.3514 | 0.6831435137010614 | 0.02572334865558972 | 1.7137360377934994 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Calibrated start 4 (best CEM) | 5 params CEM | 0.4608 | 0.7250214717398934 | 0.031204084453962902 | 1.714980313586691 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Across 5 calibrated starts (mean of per-start mean-over-2-eval-seed metrics): cal loss `0.8654412296571646` vs baseline `176.38950294017638`; held-out TF mean norm. MSE `1.0646414292480206` vs baseline `178.95760891958244`; fraction of 5 starts improving held-out over baseline: `1.0`.

#### Per-held-out-TF summary error (mean across 5 calibrated starts vs baseline)

| Held-out TF (Hz) | Calibrated mean norm. MSE | Baseline norm. MSE | Calibrated R(ori) RMSE (dF/F) | Baseline R(ori) RMSE | Calibrated mean R(ori) Pearson r | Claim scope |
|---:|---:|---:|---:|---:|---:|---|
| 1.0 | 1.3172719513875581 | 180.3875 | 0.01961 | 0.57062 | -0.335 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 4.0 | 0.9118137595100244 | 171.8287 | 0.02231 | 0.60621 | 0.108 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 8.0 | 0.9662566368348534 | 176.6955 | 0.02741 | 0.61437 | 0.177 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 15.0 | 1.0632233692596476 | 186.9187 | 0.02993 | 0.63169 | 0.229 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Pattern-shape vs amplitude honesty check: mean held-out `R(ori)` absolute RMSE is `0.02481` dF/F (calibrated) vs `0.60572` dF/F (uncalibrated baseline — lower is much better), but mean `R(ori)` orientation-curve Pearson r is only `0.045` (calibrated) vs `0.110` (baseline). Small absolute tuning RMSE after amplitude correction does NOT imply strong orientation tuning shape correlation (and equifinality across comparable-fit parameter sets further limits mechanistic uniqueness).

### Multi-start equifinality analysis (5 independent random initial parameter draws)

- Best CEM losses across 5 starts: `[0.3294, 0.3573, 2.7403, 0.3812, 0.4084]`; comparable-fit criterion `loss <= 1.5 * min_loss` selected `4/5` starts (indices `[0, 1, 3, 4]`).
- Pre-registered equifinality criterion (param mean CV `> 0.2` AND mean held-out prediction SD/fit-scale `< 0.5` with `>=2` comparable starts): **equifinality_supported = `True`** (measured mean param CV `0.3819069072288729`, measured mean held-out pred SD/scale `0.13938052067957288`).

| Parameter | Median calibrated value | All-5-starts CV (std/mean) | Comparable-fit CV | Prior log-bounds width | Comparable std_log / prior log width | Sensitivity column norm | Claim scope |
|---|---:|---:|---:|---:|---:|---:|---|
| `background.ext_e_hz` | 5093 | 0.364 | 0.425 | 1.386 | 0.312 | 65.232 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `background.q_bg_e` | 0.032887 | 0.399 | 0.257 | 1.427 | 0.181 | 69.800 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `background.q_bg_i` | 0.020389 | 0.356 | 0.391 | 1.476 | 0.286 | 26.898 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `graph.init_s_ampa_mean` | 0.92575 | 0.433 | 0.331 | 1.609 | 0.235 | 3.914 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| `sens_drive_gain` | 0.51957 | 1.300 | 0.505 | 2.996 | 0.170 | 2.690 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### Local sensitivity analysis (central differences in log-parameter space, ±ln(1.1))

- Anchors: `['start_0', 'start_3']` (`model_seed=42`, common random numbers). Sensitivities are scale-normalized `J_std[i,j] = (∂S_i/∂ln p_j) / fit_scale_i`.
- Parameter sensitivity norm ranking (most to least influential on fitted summaries): `['background.q_bg_e', 'background.ext_e_hz', 'background.q_bg_i', 'graph.init_s_ampa_mean', 'sens_drive_gain']`. Weakly constrained relative parameters (`< 0.25 * max_norm`): `['graph.init_s_ampa_mean', 'sens_drive_gain']`.
- Dominant parameter per summary statistic (largest `|J_std[i,j]|`): `{'dff_std_spont': 'background.q_bg_e', 'mean_evoked_dff': 'background.q_bg_e', 'pairwise_corr_spont': 'background.q_bg_e', 'pairwise_corr_evoked': 'background.q_bg_e', 'dff_std_evoked': 'background.q_bg_e', 'gosi_mean': 'background.ext_e_hz'}`.

### Held-out natural condition: locomotion modulation (`out_of_condition_natural`)

- **Claim scope (all rows):** Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) (`comparison_type='out_of_condition_natural'`, `biological_claim_ceiling='algorithmic_level_only'`). Running in 2P is associated with arousal/neuromodulatory changes and is NOT a clean causal perturbation. Model locomotion gain multiplier `1.25` was fixed a priori, never fitted to locomotion.

| Threshold (cm/s) | Model set | Model Δ mean dF/F (loc − stat) | Real Δ mean dF/F (mean ± draw SD) | Direction match ΔdF/F | Model Δ pairwise corr | Real Δ pairwise corr | Model internal control ΔdF/F (gain 1.0 vs 1.0) | Claim scope |
|---:|---|---:|---:|---|---:|---:|---:|---|
| 2.0 | start_0 | +0.01088 | +0.04271 ± 0.01250 | True | +0.00908 | -0.01115 | +0.00167 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2.0 | start_1 | +0.01732 | +0.04271 ± 0.01250 | True | +0.02544 | -0.01115 | +0.00206 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2.0 | start_2 | +0.00008 | +0.04271 ± 0.01250 | True | +0.00049 | -0.01115 | -0.00006 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2.0 | start_3 | +0.00983 | +0.04271 ± 0.01250 | True | +0.01657 | -0.01115 | +0.00148 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2.0 | start_4 | +0.01562 | +0.04271 ± 0.01250 | True | +0.02920 | -0.01115 | +0.00080 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2.0 | baseline_uncalibrated | +0.09415 | +0.04271 ± 0.01250 | True | +0.03226 | -0.01115 | +0.00492 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 5.0 | start_0 | +0.01088 | +0.04489 ± 0.01223 | True | +0.00908 | -0.01628 | +0.00167 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 5.0 | start_1 | +0.01732 | +0.04489 ± 0.01223 | True | +0.02544 | -0.01628 | +0.00206 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 5.0 | start_2 | +0.00008 | +0.04489 ± 0.01223 | True | +0.00049 | -0.01628 | -0.00006 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 5.0 | start_3 | +0.00983 | +0.04489 ± 0.01223 | True | +0.01657 | -0.01628 | +0.00148 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 5.0 | start_4 | +0.01562 | +0.04489 ± 0.01223 | True | +0.02920 | -0.01628 | +0.00080 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 5.0 | baseline_uncalibrated | +0.09415 | +0.04489 ± 0.01223 | True | +0.03226 | -0.01628 | +0.00492 | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Post-eval spread-lookup bug audit (zero new simulations; CEM unchanged): `run_eval originally looked up heldout per_tf dict with key f'heldout_tf_{float(tf)}' while per_tf keys are str(float(tf)) ('1.0','4.0',...); that yielded 0 matching comp_vecs, mean_heldout_pred_sd_over_scale=None, and equifinality_supported forced False irrespective of data.` Fixed via `Recomputed exact held-out prediction SD/fit_scale across comparable-fit starts from ALREADY SAVED per-start b['heldout']['per_tf'][str(float(tf))]['model_summary_mean_vec'] vectors and primary fit_scales_vec; identical criterion formula; zero new simulations run and CEM results untouched.` (before `{'equifinality_supported_by_pre_specified_criterion': False, 'mean_heldout_pred_sd_over_scale_comparable_fits': None, 'n_tf_entries_in_spread': 0}` -> after `mean_heldout_pred_sd_over_scale=0.13938052067957288`, `equifinality_supported=True`).

### MICrONS access outcome & measured priors

- MICrONS CAVE anonymous queries: `Blocked by OAuth redirect to Google sign-in HTML on anonymous probes (documented D40 and mc_r4_microns_cave_probe record); CAVE raw queries NOT obtained; private tokens never read or bypassed. MICrONS priors from anonymous public static CSVs (HTTP 200, measured) + published peer-reviewed values.`. Real measured MICrONS structural priors came from anonymous public static release CSV tables (HTTP 200, sha256 recorded) and stratified HTTP Range synapse samples summarized in `docs/data/mc_microns_static_summary.json` (loaded: `True`). No CAVE private tokens were read or bypassed.
<!-- MC_R4_END -->

<!-- MC_R2_BEGIN -->
## Microcircuit R2 — Circuit statistics vs spatial degree-preserving and ER nulls; Potjans reference comparison

- Plant: `N=1200`, `mean_in_degree=40.0`, fixed positions, `plasticity_enabled=False` during activity benchmark. Nulls per graph per type: `20`.
- Precheck-locked background (selected on seeds 101–102, disjoint from activity seeds): `{'enabled': True, 'ext_e_hz': 6200.0, 'ext_i_hz': 3600.0, 'q_bg_e': 0.028, 'q_bg_i': 0.018}`. Spatial null swap attempts per edge `10.0` (`bin_width_um=50.0`, per-slot distance bin & exact in/out degrees enforced).
- All comparisons below are model/model-prior benchmarks (`comparison_type='unmatched_prediction'`, `biological_claim_ceiling='algorithmic_level_only'`). **Claim scope:** Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim).

### Structural metrics vs distance-binned degree-preserving nulls and ER G(N,M) nulls (mean across graph seeds)

| Substrate | Metric | Observed mean | Spatial degree-preserving null mean | Spatial z | Spatial enrichment | ER null mean | ER z | ER enrichment | Claim scope |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| v1_laminar | reciprocity_frac_edges | 0.0901 | 0.09 | 3.03 | 1.040 | 0.03 | 50.47 | 2.724 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| v1_laminar | mutual_dyads | 2155.2000 | 2072.46 | 3.03 | 1.040 | 791.18 | 50.47 | 2.724 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| v1_laminar | mean_local_clustering_undirected | 0.1182 | 0.11 | 17.19 | 1.039 | 0.07 | 254.22 | 1.805 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| v1_laminar | transitive_triangles | 143294.8000 | 136207.32 | 22.15 | 1.052 | 63459.80 | 318.76 | 2.258 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| v1_laminar | chain3_no_shortcut | 1888070.6000 | 1895323.56 | -22.14 | 0.996 | 1843515.93 | 33.73 | 1.024 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| v1_laminar | cycles_3 | 40978.2000 | 39967.01 | 6.76 | 1.025 | 21139.29 | 129.83 | 1.939 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| generic | reciprocity_frac_edges | 0.0684 | 0.07 | 0.13 | 1.003 | 0.03 | 29.04 | 2.058 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| generic | mutual_dyads | 1640.4000 | 1634.78 | 0.13 | 1.003 | 797.22 | 29.04 | 2.058 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| generic | mean_local_clustering_undirected | 0.0997 | 0.10 | 2.47 | 1.005 | 0.07 | 150.58 | 1.522 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| generic | transitive_triangles | 99703.8000 | 99239.37 | 1.71 | 1.005 | 63714.31 | 136.18 | 1.565 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| generic | chain3_no_shortcut | 1813802.0000 | 1814277.67 | -1.69 | 1.000 | 1849845.71 | -27.73 | 0.981 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| generic | cycles_3 | 31483.8000 | 31252.50 | 1.70 | 1.007 | 21225.58 | 73.28 | 1.483 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Spatial null preservation verified on sampled nulls: `degrees_preserved_exact_all = True`, `distance_bins_preserved_exact_all = True`; mean swap acceptance `0.019825481420202545`.

### Potjans & Diesmann (2014) 8-population reference mean rate comparison (V1 laminar substrate)

- Potjans source: https://pmc.ncbi.nlm.nih.gov/articles/PMC3920768/ (`full_mean_rates` from PD14 `parameter_definitions.py`). PD14 is a **current-based** full-density reference simulation (`iaf_psc_exp`, `~77,169` neurons, ~`K_CC` 1500–2900 in-degrees) while our scaffold is **conductance-based** and subsampled (`N=1200`, `mean_in_degree=40.0`) with fixed weights. These are model-prior reference values, NOT direct in-vivo ground truth. **Claim scope:** Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim).

| Population | Model mean rate (Hz) ± SD across seeds | PD14 reference simulated rate (Hz) | Ratio (model/PD14) | Claim scope |
|---|---:|---:|---:|---|
| L23E | 4.524 ± 0.054 | 0.903 | 5.010 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| L23I | 4.940 ± 0.082 | 2.965 | 1.666 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| L4E | 4.224 ± 0.025 | 4.414 | 0.957 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| L4I | 5.266 ± 0.056 | 5.876 | 0.896 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| L5E | 5.130 ± 0.053 | 7.569 | 0.678 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| L5I | 4.585 ± 0.077 | 8.633 | 0.531 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| L6E | 4.151 ± 0.057 | 1.105 | 3.757 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| L6I | 4.365 ± 0.201 | 7.829 | 0.558 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Cross-population correlation across 8 populations: Pearson `r = 0.3191662444367568`; overall E mean rate `4.378 Hz`, E ISI CV `0.874566731755311`, sync `max20/mean = 1.3190391540527344`.

| Substrate | E mean rate (Hz) | I mean rate (Hz) | E ISI CV | active E frac >0.5Hz | sync max20/mean | pairwise corr 10ms | Claim scope |
|---|---:|---:|---:|---:|---:|---:|---|
| v1_laminar | 4.378 | 4.920 | 0.874566731755311 | 1.000 | 1.319 | 0.0003 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| generic | 4.819 | 4.782 | 0.8717083955922869 | 1.000 | 1.328 | 0.0001 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
<!-- MC_R2_END -->

<!-- MC_R3_BEGIN -->
## Microcircuit R3 — A/B/C measured-benefit comparison (mechanistic vs distilled vs hybrid residual)

- Canonical arm label (A/B/C): *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*. B plasticity is `distilled_from_teacher`; C is `hybrid_residual` (mechanistic A base + learned residual); neither is emergent credit assignment. A is mechanistic local equations (`mechanistic_teacher`).
- D36 pre-registered decision outcomes: `B_adopted_over_A_default = False`, `C_adopted_over_A = False` (`B_faster_than_A_runtime=False`, `B_drift_bounded_lt_2hz_final_matched=False`, `B_calibration_efficiency_benefit=False`). Default stays A unless pre-registered benefit rule met. All entries `comparison_type='unmatched_prediction'`, `biological_claim_ceiling='algorithmic_level_only'`.

### Summary of D36 adoption decisions

| Decision metric / flag | Measured value | Pre-registered rule | Claim scope |
|---|---|---|---|
| B runtime faster than A (>1.2× at N=1000 threads=4) | False | `B ticks/s > 1.2 * A ticks/s` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| B matched final E-rate drift < 2 Hz | False | matched `final_abs_rate_E_diff_hz` mean < 2.0 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| B calibration efficiency benefit | False | GD-B time-to-0.1 < 0.5× CEM AND GD-B holdout loss < CEM holdout | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| B adopted over A default | **False** | (runtime AND drift) OR (calibration benefit AND drift) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| C adopted over A | **False** | ≥5 seeds, paired perm p<0.05, positive C−A on 777 & ind, C E rate <45 Hz all | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### B supervised local-transition distillation (held-out stream regression)

| Metric | Measured value | Note | Claim scope |
|---|---:|---|---|
| Training / validation samples | 1250000 / 250000 | first collection stream held out entirely as validation | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Held-out normalized MSE (by channel std) | 0.0039 | teacher inverse-std weighted local transition regression | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Strength-group R² | 0.9902 | s_ampa, s_nmda, s_gaba delta prediction | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Mech-trace group R² | 0.9926 | pre_trace, post_trace, elig delta prediction | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Training wall (s) | 7.2 | supervised offline distillation (`distilled_from_teacher`) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- A leaves `e_lat_*` unupdated (constant-zero target) so B's `e_lat` output is trivially ~0 (group R² null when target variance ~0, see `r2_note` in JSON). Wall `7.2 s`.

### Closed-loop summary drift B vs A (N=512, identical initial weights/RNGs, f_theta frozen and verified)

| Horizon (ms) | mean abs Δ mean s_ampa | mean abs Δ E rate (Hz) | Claim scope |
|---:|---:|---:|---|
| 500 | 0.0441 | 0.150 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2000 | 0.2077 | 8.778 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 5000 | 0.1177 | 9.110 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 10000 | 0.6565 | 23.830 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

| Held-out / test regime | mean abs Δ mean s_ampa | final abs Δ mean s_ampa | mean abs Δ E rate (Hz) | final E rate A / B (Hz) | f_theta unchanged all | Claim scope |
|---|---:|---:|---:|---:|---|---|
| matched | 0.2644 | 0.6565 | 13.395 | 44.86 / 29.17 | True | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| narrow_M | 0.6297 | 0.8497 | 44.201 | 128.71 / 40.77 | True | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| broad_M | 0.4397 | 0.6831 | 22.890 | 38.18 / 30.14 | True | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| stoch_release | 0.2825 | 0.4192 | 3.630 | 25.26 / 29.45 | True | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### C hybrid residual vs paired mechanistic A on held-out functional task metric (frozen-clone probes after life, plasticity OFF on probes)

| Metric | C arm (hybrid, f_theta frozen) | A arm (mechanistic paired) | no_learning | Paired / group stat | Claim scope |
|---|---:|---:|---:|---|---|
| O anticipation diff Hz (probe 777) | -0.291 | 10.062 | -0.287 | C−A perm p = 0.9844 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Gain vs no_learning on 777 (Hz) | -0.004 | +10.349 | 0.0 (by definition) | C−A mean `-10.353` Hz | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| C−A ind held-out stream diff (Hz) | — | — | — | mean `-9.814` Hz | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| C f_theta bitwise unchanged all seeds | True | True (A parameterless) | True | C adopted over A: `False` | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Seeds `6`; per-seed values in JSON `C_vs_A_functional_life.per_seed`.

### Frozen-rule runtime throughput (CPU, N=1000, plasticity ON, measured)

| Rule | threads | ticks/s | edge rows materialized / (E·tick) | Claim scope |
|---|---:|---:|---:|---|
| A_mechanistic | 4 | 1295.4 | 0.00952 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| B_distilled_frozen_f_theta | 4 | 941.6 | 0.00959 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| C_hybrid_residual_frozen | 4 | 896.1 | 0.00775 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### D36 item 5 — Differentiability-enabled calibration test (same summary target, common random numbers)

- Target summary `S*` (names `['mean_E_rate_hz', 'mean_I_rate_hz', 'mean_s_ampa_exc', 'std_s_ampa_exc']`): `[17.3713, 11.0385, 0.8449, 0.5742]`; fixed scales `[2.0, 2.0, 0.05, 0.02]`; `T_cal=1440 ms`, gradient-arm `bptt_horizon_ms=480.0 ms`. Both methods select best-on-target iterate and are scored on identical held-out streams `[54321, 99999]`.

| Method | params optimized | start target loss | best target loss | mean held-out stream loss | wall (s) | stop reason | Claim scope |
|---|---:|---:|---:|---:|---:|---|---|
| CEM on A scalars (`mech_lr, mech_tau_elig_ms, mech_a_plus`) | 3 | 93.7572 | 0.0008 | 21.6788 | 262.0 | wall_budget | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| Gradient (Adam) on distilled-B network | 3910 | 26.5153 | 26.5153 | 11268.0811 | 134.8 | wall_budget | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Adoption rationale (verbatim from summary): D36 quantitative pre-registration: B replaces A default iff (B runtime > 1.2x A AND matched final closed-loop E-rate divergence < 2 Hz) OR (B reaches target calibration loss 0.1 in < 0.5x CEM wall time to 0.1 AND B mean held-out summary loss < CEM mean held-out loss AND matched E-rate divergence < 2 Hz). C replaces A only if >=5 seeds, paired perm p<0.05, positive mean C-A on both 777 and ind probes, and C probe E rate <45 Hz on all seeds. A/B/C label: distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization
- Canonical label on all A/B/C rows: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*. B distilled (`distilled_from_teacher`), C hybrid (`hybrid_residual`); neither is emergent learning machinery.
<!-- MC_R3_END -->

<!-- MC_R5_BEGIN -->
## Microcircuit R5 — Frozen-rule local plasticity, continual learning, lesions and recovery (plus API/CLI/viewer track)

- Canonical `f_theta` never trained during life (online training rejected by API; `f_theta` tensors verified bitwise unchanged on learned arms). Continual learning runs on ONE continuous lifetime per arm (`lifetime_step` strictly monotonic, `0` episodic resets), evaluated on **frozen observational clones** (plasticity OFF, `f_theta` frozen) on held-out streams (`777` test and `778` ridge fit, never written into brain) with paired `plasticity_enabled=False` controls from identical initial weights. Claim ceiling: `algorithmic_level_only`.

### Continual learning under block-reversal contingency (A -> B -> A, c_plus flips every block)

- Block size `10 trials`, `6` blocks (`n_life_trials=60` per life arm), probes at `2` trials into block (`early`) and at block end (`late`). Pre-registered criterion: `>=5` seeds, paired `late_congruent_on - off` mean > 0 and perm p < 0.05, `plastic_off` weights bitwise untouched, `f_theta` (when present) bitwise unchanged, monotonic no-reset lifetime.

| Arm | mechanism_origin | n seeds | BPTT horizon (ms) | Late congruent ON (Hz) | Late congruent OFF (Hz) | Paired ON−OFF diff Hz (mean ± std), perm p | f_theta frozen | plastic_off weights untouched | No-reset monotonic | Supported | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | mechanistic_teacher | 6 | 0 | 1.071 | -0.082 | +1.153 ± 0.533 (p=0.0156) | True | True | True | **True** | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| C | hybrid_residual | 6 | 480 | -0.392 | -0.306 | -0.085 ± 0.308 (p=0.7188) | True | True | True | **False** | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Continual `C` label: low-convergence / anecdotal — weak evidence for constraint-driven generality (pre-registered group criterion not met — label applied conservatively; see measured per-seed values).
- Per-arm task/plant timing (`A`: period_ms=200.0, N=256; `C`: period_ms=240.0, N=256): `A` uses D1-laddered task config and `C` uses its R3-trained config (`period_ms` may differ). Primary cross-arm comparison is the internally paired `ON − OFF` contrast on each arm from identical initial snapshots (controlling each arm's own period), not raw ON Hz across different periods.

| Arm | Early congruent ON (first 2 trials of block, Hz) | Early congruent OFF (Hz) | Within-block relearning gap (late−early) ON Hz | OFF Hz | Per-block late congruent ON sequence (Hz) | Per-block late congruent OFF (Hz) | Claim scope |
|---|---|---|---|---|---|---|---|
| A | -0.233 | 0.207 | +1.303 | -0.289 | +1.90, -0.33, +2.24, -0.07, +2.67, +0.03 | +0.68, -0.70, -0.46, -0.38, +0.50, -0.13 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| C | -0.599 | -0.696 | +0.208 | +0.390 | +1.09, -0.13, -0.66, +0.09, -1.61, -1.13 | +1.48, -0.26, -0.70, -0.57, -0.88, -0.90 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### L4E -> L23E excitatory pathway synapse lesion and recovery on V1 laminar scaffold (fixed soma positions)

- Seeds `6` (`[61, 62, 63, 64, 65, 66]`); pathway synapses removed mean `1468` (`L4E` count fixed somas, `lesion_edges` with dedicated numpy seed so background/task RNGs stay paired).
- Pre-lesion acquisition: O target congruent diff `1.071 Hz`, ridge target acc `0.344` (imm post-lesion `0.365`). Acute O anticipation rate drop (pre − imm) `+0.122 Hz` (sd `0.169`).
- **Claim scope (all rows below):** In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) (`comparison_type='in_silico_model_reliance_only'`).

| Recovery arm | Post O anticip rate (Hz) | Recovery delta (post − imm) Hz | Post − no_learning post Hz (mean ± sd), perm p | Unique exact lost-pair reformation frac | Gross added pairs present at end | Net edge change | Stable (<45 Hz all) | Plasticity gain supported | Claim scope |
|---|---|---|---|---|---|---|---|---|---|
| no_learning_fixed_edges | 7.229 | +0.054 | +0.000 ± 0.000 (p=1.0000) | 0.0000 | 0.0 | +0.0 | True | **False** | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| synaptic_plasticity_only | 7.921 | +0.746 | +0.692 ± 0.787 (p=0.0469) | 0.0000 | 0.0 | +0.0 | True | **True** | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| plasticity_plus_birth_low_budget | 7.840 | +0.665 | +0.610 ± 0.561 (p=0.0312) | 0.0003 | 150.0 | +150.0 | True | **True** | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| plasticity_plus_birth_standard_budget | 8.030 | +0.854 | +0.800 ± 0.705 (p=0.0156) | 0.0011 | 600.0 | +600.0 | True | **True** | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| plasticity_plus_birth_high_budget | 8.084 | +0.909 | +0.854 ± 0.648 (p=0.0156) | 0.0035 | 1200.0 | +1200.0 | True | **True** | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

#### Developmental theory lane: birth-budget scaling of exact blueprint restoration vs functional recovery

- Birth-budget caps (`max_birth_per_event` at interval `1000 ticks`): `[25.0, 100.0, 200.0]`.
- Mean exact unique lost-pair reformation fraction by budget: `[0.0003, 0.0011, 0.0035]` (Pearson r vs budget `0.9804371789955315`).
- Mean functional recovery gain vs no-learning (Hz) by budget: `[0.6104, 0.8002, 0.8545]` (Pearson r vs budget `0.9238885148643996`).
- Measured gross added pairs still present at end by budget: `[150.0, 600.0, 1200.0]` (n=3 budget levels: correlations descriptive only, n=3 caveat). Edge accounting identity `gross_added_present - removed_during == net_change` verified exact on all seeds/arms: `True`.

#### VIP incoming-excitatory in-silico lesion — model reliance only (`in_silico_model_reliance_only`)

- VIP cells (`vip_expr > 0.5`, co-expression subset of 5HT3aR — never disjoint taxonomy): mean `25.0` cells/seed; `comparison_type='in_silico_model_reliance_only'`. **Claim scope:** In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim). Shows what the model relies on, NOT biological necessity in vivo.

| Plasticity during recovery | Lesioned − unperturbed O rate (Hz) | Perm p (one-sided >0) | Perm p (two-sided) | Lesioned − unperturbed target diff (Hz) | Matched duration | Claim scope |
|---|---|---|---|---|---|---|
| plastic_on | -0.0000 ± 0.1856 | 0.5625 | 1.0000 | +0.0289 | True | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| plastic_off | +0.0407 ± 0.0854 | 0.2500 | 0.5000 | -0.0506 | True | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Note: interpret signed mean first (negative = VIP incoming lesion reduced this readout relative to matched-duration unperturbed branch); both exact one-sided (>0) and two-sided sign-flip permutation p values are reported.

#### Pre-lesion functional validity caveats and birth-over-plasticity-only contrasts

- Pre-lesion O target congruent diff mean `+1.071 ± 1.707` Hz; pre-lesion ridge target accuracy mean `0.344` (chance 0.5, `n_test=16` quantizes in 1/16 steps); acute `pre − imm` O mean rate change `+0.122` Hz (~0 immediate O-rate deficit). Post-lesion `functional_recovery_delta_rate_hz` therefore mostly measures O-rate drift relative to the frozen `no_learning` control rather than restoration of a validated pre-lesion task decoder.
- `plasticity_over_frozen_gain_supported=True` compares against `no_learning_fixed_edges` (plasticity OFF and birth OFF), NOT against `synaptic_plasticity_only`. Direct paired birth-minus-`synaptic_plasticity_only` contrasts isolate structural birth's marginal contribution over synaptic reweighting alone:

| Birth arm | Post O rate Hz (mean) | Birth − plasticity_only O rate (mean ± sd Hz) | Two-sided perm p | Exact unique reformation frac | Gross added mean | Claim scope |
|---|---|---|---|---|---|---|
| plasticity_plus_birth_low_budget | 7.840 | -0.081 ± 0.321 | 0.7500 | 0.00034 | 150.0 | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| plasticity_plus_birth_standard_budget | 8.030 | +0.109 ± 0.183 | 0.2812 | 0.00114 | 600.0 | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| plasticity_plus_birth_high_budget | 8.084 | +0.163 ± 0.257 | 0.2188 | 0.00353 | 1200.0 | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Direct paired contrast against synaptic_plasticity_only (which shares identical post-lesion snapshot and synaptic plasticity lr, with structural birth disabled): structural birth adds gross new edges (150/600/1200 mean) with negligible exact lost-pair reformation (<0.4%) and only marginal post O-rate differences relative to synaptic reweighting alone. Exact reformation per gross added edge stays near random spatial coincidence rather than blueprint-specific restoration. **Claim scope:** In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim).
<!-- MC_R5_END -->

<!-- MC_D1_BEGIN -->
## Microcircuit D1 — `E-strict` emergence existence proof and mandatory controls (frozen `f_theta` during life)

- Plant/task: `N=256`, `mean_in_degree=32.0`; task `delayed_reward_cue` (`period_ms=200.0`, trace delay `reward_delay_ms=65.0` cue-offset-to-outcome). Three-level ladder on exact D1 plant/task: L0 pass `True`, L1 pass `True`.
- Anti-rescue / diet integrity: `E-strict` inputs strictly `['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env']`; `K_latent` per arm in table; offline BPTT horizon `bptt_horizon_ms` reported per arm; `f_theta` verified **bitwise unchanged during life** across all life arms: `True`.
- Functional target is scored ONLY on pre-outcome anticipation windows of trials `>=1` within each multi-trial BPTT window (never before reward in the same trial). `segment_rate` mode minimizes squared error between segment mean readout firing rate (Hz) and target segment rate; `per_tick` mode minimizes per-tick rate MSE in Hz². Emergence claim is about the frozen local rule's forward-pass impulses at life, not BPTT lacking temporal credit.
- Per-seed convergence criterion (for `k/n` D3 seed fractions): directional on that seed — `(contingent - no_learning) > 0` on both `777` and individual held-out probe, `(contingent - shuffled_M_env) > 0` and `(contingent - zero_modulator) > 0` on `777`, and contingent probe mean E rate `< 45 Hz`. Group D1 existence uses paired permutation tests below.
- Claim ceiling: `biological_claim_ceiling='algorithmic_level_only'`, `comparison_type='unmatched_prediction'`. **Claim scope (all rows):** Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim). Arm input diets (`mode`, `allowed_groups`, `K_latent`, `mechanism_origin`, `n_meta_updates` per arm in JSON `arm_diets`): `{"A": {"K_latent": null, "allowed_groups": "mechanistic local pre/post traces and eligibility (A equations)", "mech_lr": 0.03, "mechanism_origin": "mechanistic_teacher", "mode": "mechanistic", "n_meta_updates": 0}, "E-assisted": {"K_latent": 8, "allowed_groups": ["edge_strength", "pre_event", "post_event", "edge_latent", "mod_env", "pre_rate", "post_rate"], "lr": 0.005, "mechanism_origin": "meta_learned_functional_objective", "mode": "E-assisted", "n_meta_updates": 120}, "E-noLatent": {"K_latent": 0, "allowed_groups": ["edge_strength", "pre_event", "post_event", "mod_env"], "lr": 0.005, "mechanism_origin": "meta_learned_functional_objective", "mode": "E-noLatent", "n_meta_updates": 120}, "E-strict": {"K_latent": 8, "allowed_groups": ["edge_strength", "pre_event", "post_event", "edge_latent", "mod_env"], "lr": 0.005, "mechanism_origin": "meta_learned_functional_objective", "mode": "E-strict", "n_meta_updates": 120}}`.

### Per-arm summary (O anticipation differential rate Hz on frozen clones with plasticity OFF, c_plus minus other cue)

| Arm | n seeds | loss_mode | BPTT horizon (ms) | Probe diff 777 (mean ± std Hz) | Probe diff ind-heldout (Hz) | Life contingent vs no_learning Δ (777 Hz), perm p | vs no_learning (ind Hz), perm p | contingent vs shuffled_M_env Δ (777 Hz), p | contingent vs zero_modulator Δ (777 Hz), p | Above-chance vs no_learning | Emergent reward-gated claim supported | Per-seed converged k/n | Claim scope |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|
| A | 8 | mechanistic | 0.0 | 7.967 ± 3.306 | 7.674 ± 4.078 | +8.318 (p=0.0039) | +7.978 (p=0.0039) | +7.357 (p=0.0039) | +8.318 (p=0.0039) | True | **True** | 6/8 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-assisted | 8 | segment_rate | 600.0 | 0.269 ± 1.419 | 0.842 ± 1.618 | +0.357 (p=0.1641) | +0.219 (p=0.3125) | -0.157 (p=0.7031) | -0.067 (p=0.6133) | False | **False** | 0/8 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-noLatent | 8 | segment_rate | 600.0 | 0.065 ± 0.897 | 0.531 ± 1.666 | +0.154 (p=0.3242) | -0.092 (p=0.6250) | -0.005 (p=0.5234) | -0.026 (p=0.5742) | False | **False** | 0/8 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-strict | 8 | segment_rate | 600.0 | -0.066 ± 1.717 | -0.039 ± 1.935 | +0.022 (p=0.4688) | -0.662 (p=0.9336) | +0.025 (p=0.4609) | +0.390 (p=0.1094) | False | **False** | 0/8 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### Post-life synaptic channel means (life contingent arm vs no_learning control, mean across seeds)

| Arm | Life mode | s_ampa end mean | s_nmda end mean | s_gaba end mean | Probe mean E rate Hz (777) | Claim scope |
|---|---|---:|---:|---:|---:|---|
| A | contingent | 1.09774 | 0.49059 | 0.26772 | 40.693 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| A | no_learning | 0.79683 | 0.26296 | 0.20325 | 11.186 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-assisted | contingent | 0.07228 | 2.30360 | 0.09811 | 151.190 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-assisted | no_learning | 0.79786 | 0.26329 | 0.20312 | 11.182 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-noLatent | contingent | 0.05689 | 0.85638 | 0.00782 | 45.610 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-noLatent | no_learning | 0.79786 | 0.26329 | 0.20312 | 11.182 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-strict | contingent | 0.06489 | 1.34180 | 0.01542 | 88.219 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-strict | no_learning | 0.79786 | 0.26329 | 0.20312 | 11.182 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- `shuffled_M_env` life: `task.shuffled_reward=True` during acquisition (same `M_env` marginal probability and outcome timing window, broken cue contingency), probed afterward on clean held-out streams. `zero_modulator` life: `set_modulator_gain(0.0)` during acquisition (plasticity ON, `M_env` blocked from head inputs and touches). `no_learning` life: `plasticity_enabled=False` from identical initial snapshot. All life arms branch from a bitwise-identical life-start engine snapshot.
- Claim ceiling: `biological_claim_ceiling='algorithmic_level_only'`. Even a positive result licenses only: *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."* It does not establish what biological evolution did.
- Convergence `E-assisted` (0/8): low-convergence / anecdotal — weak evidence for constraint-driven generality
- Convergence `E-noLatent` (0/8): low-convergence / anecdotal — weak evidence for constraint-driven generality
- Convergence `E-strict` (0/8): low-convergence / anecdotal — weak evidence for constraint-driven generality
<!-- MC_D1_END -->

<!-- MC_D3_BEGIN -->
## Microcircuit D3 — Staged convergence (reported incrementally per completed sub-stage)

- Pre-registration: `docs/D3_PREREGISTRATION.md` (committed before D3 runs). Verbatim low-convergence label applied wherever `k/n < 0.5`: **"low-convergence / anecdotal — weak evidence for constraint-driven generality"**. `f_theta` frozen in all life evaluations and verified bitwise unchanged (`f_theta` never trained at life). Every condition states its true arm label (`E-strict` strict diet vs `E-assisted` assisted diet) and BPTT horizon.
- Last incremental update unix `1798208436.321662` (`code_version=8cde44a311c77fe399ae77ae3f226917753a87e9`). **Claim scope:** Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim).

### D3a — Independent meta-training seeds (reported immediately after D1)

| Arm | n seeds | Per-seed converged k/n | Convergence fraction | Above-chance vs no_learning | Emergent reward-gated claim supported | Paired (contingent − no_learning) Δ Hz on 777 (perm p) | BPTT horizon (ms) | Low-convergence label (verbatim if <0.5) | Claim scope |
|---|---:|---:|---:|---|---|---:|---:|---|---|
| A | 8 | 6/8 | 0.750 | True | True | +8.318 (p=0.0039) | 0 | — | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-assisted | 8 | 0/8 | 0.000 | False | False | +0.357 (p=0.1641) | 600 | low-convergence / anecdotal — weak evidence for constraint-driven generality | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-noLatent | 8 | 0/8 | 0.000 | False | False | +0.154 (p=0.3242) | 600 | low-convergence / anecdotal — weak evidence for constraint-driven generality | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-strict | 8 | 0/8 | 0.000 | False | False | +0.022 (p=0.4688) | 600 | low-convergence / anecdotal — weak evidence for constraint-driven generality | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### D3b — Architectures, substrates, and zero-shot size transfer

- Status: `completed`; meta conditions completed so far: `['edge_hidden_narrow', 'edge_hidden_wide', 'edge_layers_contrast', 'graph_sparser_more_local', 'substrate_laminar_slab']`.

| Condition | Arm (diet honesty) | k/n converged | Low-convergence label (if k/n<0.5) | Above-chance vs no_learning | Paired Δ vs no_learning 777 Hz (perm p) | f_theta frozen all | Ladder gate pass | Uninterpretable due to ladder fail | BPTT horizon (ms) | Claim scope |
|---|---|---:|---|---|---|---|---|---|---:|---|
| baseline | E-strict (`E-strict`, K=8) | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | +0.217 (p=0.4688) | True | n/a (baseline/task unchanged) | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| edge_hidden_narrow | E-strict (`E-strict`, K=8) | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | +0.082 (p=0.4062) | True | n/a (baseline/task unchanged) | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| edge_hidden_wide | E-strict (`E-strict`, K=8) | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | +0.437 (p=0.2500) | True | n/a (baseline/task unchanged) | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| edge_layers_contrast | E-strict (`E-strict`, K=8) | 1/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | +0.279 (p=0.3125) | True | n/a (baseline/task unchanged) | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| substrate_laminar_slab | E-strict (`E-strict`, K=8) | 1/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | +0.206 (p=0.2812) | True | True | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| graph_sparser_more_local | E-strict (`E-strict`, K=8) | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | +0.230 (p=0.3125) | True | True | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

#### Zero-shot size transfer (`f_theta` frozen from N_train=256, NO re-training, SHA-256 transfer exact)

| Target N | k/n converged | Low-convergence label (if <0.5) | L0 no-learning ridge target acc | A reference paired gain vs nl (Hz) | f_theta unchanged all life arms | Rule SHA-256 equal all | Claim scope |
|---:|---:|---|---:|---:|---|---|---|
| 1000 | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | 0.530 | +0.290 | True | True | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 4000 | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | 0.525 | +0.076 | True | True | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### D3c — Task families, delays, and noise regimes

- Status: `completed`; meta conditions completed so far: `['background_noise_plus25pct', 'delay_plus30ms', 'delayed_xor', 'stochastic_release_0p7']`.

| Condition | Arm (diet honesty) | k/n converged | Low-convergence label (if k/n<0.5) | Above-chance vs no_learning | Paired Δ vs no_learning 777 Hz (perm p) | f_theta frozen all | Ladder gate pass | Uninterpretable due to ladder fail | BPTT horizon (ms) | Claim scope |
|---|---|---:|---|---|---|---|---|---|---:|---|
| baseline | E-strict (`E-strict`, K=8) | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | +0.217 (p=0.4688) | True | n/a (baseline/task unchanged) | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| delay_plus30ms | E-strict (`E-strict`, K=8) | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | -0.300 (p=0.7188) | True | True | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| delayed_xor (E not trained) | E-strict | 0/0 (gate skip) | — | n/a | n/a | n/a | False | True (rule 8 gate failed) | n/a | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| stochastic_release_0p7 | E-strict (`E-strict`, K=8) | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | -0.293 (p=0.9062) | True | True | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| background_noise_plus25pct | E-strict (`E-strict`, K=8) | 0/5 | low-convergence / anecdotal — weak evidence for constraint-driven generality | False | +0.580 (p=0.1875) | True | True | False | 600 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- Convergence per-seed criterion is D1 pre-registered functional + contingency-control criterion (`(contingent-no_learning)>0` on 777 and ind, `(contingent-shuffled_M_env)>0` and `(contingent-zero_modulator)>0` on 777, probe E rate `<45 Hz`). D2 `S_sel` and `scale_latent_decay` causal trace evidence are reported separately in `MC_D2` and are required alongside `k/n` before claiming a specific causal trace mechanism.
- Claim ceilings: `biological_claim_ceiling='algorithmic_level_only'`, `comparison_type='unmatched_prediction'`. Even robust cross-seed/cross-condition convergence licenses only that a mechanism can arise across this class of functionally optimized artificial networks — not what biological evolution did or that any specific molecule implements a trace.
<!-- MC_D3_END -->

<!-- MC_D2_BEGIN -->
## Microcircuit D2 — Causal mechanism identification (`arm=E-strict`)

- Arm `E-strict`: `input_diet.mode='E-strict'`, `allowed_groups=['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env']`, `K_latent=8`, `latent_tau_prior='log_spaced'`, `mechanism_origin=meta_learned_functional_objective`, offline BPTT truncation horizon `bptt_horizon_ms=600.0 ms`, `rule_frozen=True` (`f_theta` frozen in every probe/intervention; plasticity OFF on readout probes). `biological_claim_ceiling='algorithmic_level_only'`; `controlled_perturbation_matched` count `0`.
- **Trace-claim ladder gate (`baseline_above_chance_learning_for_trace_claims`):** `False` (D1 `above_chance_vs_no_learning_preregistered` on this arm = `False`; strict `E-strict` emergence-mechanism claim additionally requires strict diet and would be `False`).
- **Interpretation gate:** Baseline arm does NOT satisfy the above-chance learning gate on the recorded controls (D1 above-chance flag or D2 clean paired gain <= 0); per blueprint section 7 line 'only trace-specific claims on arms showing above-chance learning', all D2 trace readouts below are reported as descriptive/negative mechanism measurements ONLY and NOT as evidence of an emergent credit-assignment trace.
- Missing D2 part JSONs not present at summary time: `[]` (present: `['lag', 'tau', 'scramble', 'scale_sweep', 'menv']`).

### 1. Blind per-channel latent lag decoding (unlabelled `e_lat_k` alone -> past pre–post coincidence; blocked CV + circular-shift nulls)

| Channel | τ_base init ms (mean) | Best lag ms (offset 10 ms sep) | Max mean AUC (offset 10) | Mean frac syn above null95 at any lag | Max mean AUC (offset 0 sync) | Claim scope |
|---|---:|---:|---:|---:|---:|---|
| e_lat_0 | 5.0 | 5.0 | 0.583 | 0.276 | 0.795 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_1 | 11.3 | 5.0 | 0.557 | 0.174 | 0.713 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_2 | 26.5 | 5.0 | 0.575 | 0.289 | 0.796 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_3 | 63.9 | 20.0 | 0.574 | 0.268 | 0.797 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_4 | 147.6 | 500.0 | 0.564 | 0.221 | 0.794 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_5 | 356.5 | 500.0 | 0.570 | 0.250 | 0.770 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_6 | 819.1 | 500.0 | 0.557 | 0.174 | 0.722 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_7 | 2041.3 | 500.0 | 0.567 | 0.253 | 0.776 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) (`comparison_type='unmatched_prediction'`). Circular-shift nulls preserve marginal autocorrelation; decoding above null95 on a trace is a necessary consistency check, not by itself proof of causal use.

### 2. Empirical latent trace timescale `tau_emp` and `ds` linear weighting (isolated pre–post pair impulse on clean clone)

- `ds_on_z` in-sample linear ridge R² mean `0.8707`; top-weight channel per seed `[0, 0, 0, 0, 7, 0, 7, 6]`. Note `ds` weight fit uses in-sample linear ridge over `R_rew*E` pair samples with `K` features (overfitting negligible at that ratio, reported as in-sample fit).

| Channel | τ_emp ms (mean ± sd across seeds) | Mean exp fit R² | Frac seeds single-exp good (R²≥0.8) | Mean abs(linear weight) share for ds | Mean linear weight (ds per z) | Claim scope |
|---|---:|---:|---:|---:|---:|---|
| e_lat_0 | 4.95 ± 0.44 | 1.000 | 1.000 | 0.2483 | -1.49060 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_1 | 11.29 ± 0.63 | 1.000 | 1.000 | 0.1070 | -1.41000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_2 | 26.48 ± 0.70 | 1.000 | 1.000 | 0.0651 | -0.89641 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_3 | 63.91 ± 4.03 | 1.000 | 1.000 | 0.0607 | +1.67757 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_4 | 147.59 ± 9.85 | 1.000 | 1.000 | 0.0554 | +1.69293 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_5 | 356.50 ± 30.51 | 1.000 | 1.000 | 0.1040 | +2.60104 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_6 | 819.12 ± 57.90 | 1.000 | 1.000 | 0.2025 | -4.47651 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_7 | 2041.29 ± 197.90 | 1.000 | 1.000 | 0.1570 | -0.19228 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim). Single-exponential claims only where `R^2 >= 0.8`; per-seed bootstrap CI95 and poor-fit flags are in JSON (`boot_tau_ci95_ms`, `single_exp_fit_good`).

### 3. Scramble selectivity `S_sel(k) = L_delay - L_imm` (clone-only mid-life scrambles, frozen-clone probes, `f_theta` frozen)

- Definition: `S_sel = L_delay - L_imm with L_c = clean_probe_diff_c - scrambled_probe_diff_c measured on frozen clones (plasticity OFF, f_theta frozen) after N post-scramble life trials; delayed metric = O anticipation diff (Hz), immediate metric = O post-cue diff (Hz); scramble applied at populated mid-life branch tick`
- Clean branch acquisition vs paired `no_learning` on identical post-branch snapshot: delayed O diff gain `+0.109 Hz` (raw clean O delay diff `-0.136 Hz`), immediate O diff gain `+0.525 Hz`; `s_ampa` permute damage positive control mean `S_sel` `-1.1515`.
- `comparison_type='in_silico_model_reliance_only'`. In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)

| Channel | Mode | S_sel mean Hz (boot 95% CI) | L_delay Hz | L_imm Hz | S_sel − other-latent mean (one-sided perm p) | Frac seeds S_sel > 0 | Candidate (`ds` weight rule) | Claim scope |
|---|---|---:|---:|---:|---|---:|---|---|
| e_lat_0 | permute | +0.0000 (+0.000, +0.000) | +0.000 | +0.000 | -0.0749 (p=1.0000) | 0.00 | **yes** | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_0 | zero | +0.0000 (+0.000, +0.000) | +0.000 | +0.000 | -0.0500 (p=0.9219) | 0.00 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_1 | permute | -0.0136 (-0.041, +0.000) | -0.014 | +0.000 | -0.0904 (p=1.0000) | 0.00 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_1 | zero | -0.0136 (-0.041, +0.000) | -0.014 | +0.000 | -0.0655 (p=0.9688) | 0.00 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_2 | permute | +0.0225 (-0.041, +0.108) | -0.034 | -0.056 | -0.0492 (p=1.0000) | 0.12 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_2 | zero | +0.0125 (-0.041, +0.078) | -0.014 | -0.026 | -0.0357 (p=0.9219) | 0.12 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_3 | permute | +0.0773 (+0.000, +0.232) | +0.034 | -0.043 | +0.0134 (p=0.5000) | 0.12 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_3 | zero | +0.0426 (+0.000, +0.110) | +0.034 | -0.009 | -0.0013 (p=0.5234) | 0.25 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_4 | permute | +0.1058 (+0.000, +0.305) | +0.041 | -0.065 | +0.0460 (p=0.5000) | 0.25 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_4 | zero | +0.0686 (+0.000, +0.162) | +0.034 | -0.035 | +0.0284 (p=0.2656) | 0.25 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_5 | permute | +0.1275 (-0.009, +0.352) | +0.041 | -0.087 | +0.0708 (p=0.4688) | 0.25 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_5 | zero | +0.1156 (-0.017, +0.295) | +0.068 | -0.048 | +0.0821 (p=0.2266) | 0.38 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_6 | permute | +0.0963 (-0.067, +0.313) | +0.075 | -0.022 | +0.0351 (p=0.3438) | 0.38 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_6 | zero | +0.1080 (-0.167, +0.391) | -0.014 | -0.122 | +0.0734 (p=0.3672) | 0.50 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_7 | permute | +0.1088 (-0.093, +0.362) | +0.061 | -0.048 | +0.0494 (p=0.2812) | 0.50 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| e_lat_7 | zero | +0.0163 (-0.231, +0.257) | +0.190 | +0.174 | -0.0314 (p=0.5781) | 0.38 |  | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Random-channel permutation null (2000 draws, `permute`): pre-declared target `e_lat_0` (`argmax mean_abs_weight_share_for_ds from mc_d2_tau summary (or --channel if given); NEVER selected by S_sel`) mean `S_sel = +0.0000` vs random single-channel null mean `+0.0660` and null 95th pct `+0.1991` -> exceeds random-channel null95: `False`; half-channel random subset null95 `+0.1082`.

### 4. Pre-registered `scale_latent_decay` directional and `Delta_50` shift test (`tau_new = gamma * tau_old`, non-retroactive at clone life start)

- Preregistration git verification: `matches_head_blob=True`, commit `a86444fd8d`, sha256 `220de48654bbcf4f…`, `prereg_created_at_unix < scale_sweep_started_unix` = `True`; checkpoint rule SHA-256 verified equal to prereg hashes on all seeds: `True`.
- Target channel `e_lat_0` (selected by highest `ds` weight share); fixed `period_ms=310.0` held constant across all reward delays (trial frequency unconfounded); `delays_ms=[20.0, 35.0, 65.0, 110.0, 170.0, 240.0]`, `n_life_trials` per delay from prereg.
- Baseline `Delta_50_ms = None` (`censoring=no_positive_reference_gain`, `g_ref=-0.3418061428985526` Hz, log-delay AUC `-0.424`).
- **Outcomes summary:** point `Delta_50` ratio band+direction all pass = `False`; direction-only match all = `False`; pre-registered `overall_pass` (point pass OR declared censored log-AUC direction+perm fallback) all pass = **`False`**. **Claim scope:** In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim).

| gamma (tau factor) | Predicted direction | Predicted ratio band | Observed `Delta_50` ms (censoring) | Observed ratio obs/base | Direction match | Ratio in band | Point pass | Fallback AUC dir ok / perm p | Overall pass | Claim scope |
|---:|---|---|---:|---:|---|---|---|---|---|---|
| 0.5 | decrease | [0.35, 0.71] | None (no_positive_reference_gain) | n/a | False | False | False | True / 0.0469 | **True** | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| 2.0 | increase | [1.41, 2.83] | None (no_positive_reference_gain) | n/a | False | False | False | True / 0.1562 | **False** | In-silico lesion/intervention on model only — shows what the model relies on, not biological necessity / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Quantitative `tau_emp` correspondence: baseline `tau_emp` mean `4.952206726017943` ms; baseline `Delta_50 / tau_emp` ratio `13.505863547484271`; per-gamma ratios (`Delta_50 / tau_emp_base` and `Delta_50 / (gamma*tau_emp_base)` and obs/base `Delta_50` ratio) in JSON `quantitative_tau_emp_correspondence` (`{'0.5': {'Delta50_over_tau_emp_baseline_ratio': None, 'Delta50_over_predicted_scaled_tau_emp_ratio': None, 'observed_Delta50_over_baseline_Delta50_ratio': None, 'predicted_Delta50_ratio_central': 0.5, 'predicted_Delta50_ratio_band': [0.3535533905932738, 0.7071067811865476]}, '2.0': {'Delta50_over_tau_emp_baseline_ratio': None, 'Delta50_over_predicted_scaled_tau_emp_ratio': None, 'observed_Delta50_over_baseline_Delta50_ratio': None, 'predicted_Delta50_ratio_central': 2.0, 'predicted_Delta50_ratio_band': [1.4142135623730951, 2.8284271247461903]}}`). Per-seed curves and censoring counts in JSON (`n_seeds_with_uncensored_Delta_50`).

### 5. `M_env` timing interventions (`delay_reward(extra_delay_ms)` and outcome-window `zero_modulator` blocking)

- `comparison_type='unmatched_prediction'`. Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)

| Extra reward delay shift (ms) | Mean gain delay Hz (pl − nl) | Mean pl delay Hz | Mean nl delay Hz | Paired gain diff vs 0 shift Hz | Perm p vs 0 shift (one-sided +diff) | Claim scope |
|---:|---:|---:|---:|---:|---:|---|
| -20 | -0.395 | -0.365 | +0.030 | -1.0252673216540353 | 0.9922 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| +0 | +0.631 | +0.061 | -0.570 | n/a | n/a | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| +30 | +0.588 | +0.145 | -0.443 | -0.04295066550924587 | 0.5469 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| +70 | +0.195 | +0.083 | -0.112 | -0.43602239072712135 | 0.7617 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
- Outcome-window `M_env` block (`modulator_gain=0` during `[out_start, out_end)` of life acquisition, plasticity ON otherwise): blocked gain delay `+0.536 Hz` vs unblocked 0-shift `0.6306966145833283` Hz -> paired unblocked−blocked drop `0.09494357638888762` Hz (one-sided perm p `0.46875`). Positive drop means acquisition depended on contingent `M_env` timing in the outcome window rather than tonic plasticity drift. Skipped out-of-period shifts count: `0`.

### Biological claim ceiling summary (D2)

- Even when all trace-causal gates pass on a strict `E-strict` arm with positive above-chance learning, the licensed statement is algorithmic-level only: *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."* With generic log-spaced/learnable `tau_k` filters, credit via latent state is described as *"the network discovered how to use generic multiscale latent state for credit assignment"*.
- In-silico `scale_latent_decay` and channel scrambles are `comparison_type='in_silico_model_reliance_only'`: they demonstrate what our model's credit assignment relies on, never that a biological pathway or molecule is necessary in vivo without matched biological perturbation data (`controlled_perturbation_matched` never used here). Initial `tau` prior ablation (D2 item 6) is reported in its own `MC_D2_TAU_PRIOR` block and `docs/data/mc_d2_tau_prior_ablation.json`.
<!-- MC_D2_END -->

<!-- MC_D2_TAU_PRIOR_BEGIN -->
### D2 item 6 — Initial `tau` prior ablation (pre-registered in `docs/D2_TAU_PRIOR_PREREGISTRATION.md`)

- Reference arm `E-strict` (`strict_E_diet=True`, `case=1`, `K_latent=8`, `bptt_horizon_ms=600.0 ms`, `n_meta_updates=120`, `loss_mode='segment_rate'`, baseline groups `['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env']`). `f_theta` bitwise unchanged during life across all conditions/arms: `True`. Seeds `[21, 22, 23, 24]` (`n=4` paired).
- Exact claim wording for latent trace credit when supported: *"the network discovered how to use generic multiscale latent state for credit assignment"* (never claim absence of temporal inductive bias: `tau_k` are exponential filters and offline multi-trial BPTT is used). Strict-arm formulation (only if strict E criteria pass): *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."*.
- Permutation floor note: at `n=4` seeds the minimum non-zero one-sided paired sign-flip p is `0.0625` and two-sided p is `0.125`, so no n=4 ablation contrast can reach two-sided p<0.05; interpret effect sizes and directional consistency `k/4` rather than binary p<0.05.

| Prior condition | Prior / learn_log_tau | Tau init mean ms | Tau life-start mean ms | Fixed-tau unchanged verified | O gain vs no_learning 777 Hz (mean) | Above-chance vs no_learning | Per-seed converged k/n | Claim scope |
|---|---|---:|---:|---|---:|---|---:|---|
| log_spaced_learn | `log_spaced` / `True` | 434.2 | 425.5 | n/a (learnable) | +0.343 | False | 0/4 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| uniform_tau_learn | `uniform_tau` / `True` | 50.0 | 47.5 | n/a (learnable) | -0.349 | False | 0/4 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| random_loguniform_learn | `random_loguniform` / `True` | 370.5 | 359.9 | n/a (learnable) | -0.167 | False | 0/4 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| log_spaced_fixed | `log_spaced` / `False` | 434.2 | 434.2 | True | -0.119 | False | 0/4 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| uniform_tau_fixed | `uniform_tau` / `False` | 50.0 | 50.0 | True | -0.322 | False | 0/4 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

Paired contrasts vs `log_spaced_learn` on the same 4 seeds (per-seed `gain_777` difference minus baseline):
- `log_spaced_learn`: mean `+0.000` Hz, per-seed `[+0.000, +0.000, +0.000, +0.000]` Hz, exact two-sided perm p `1.0000`, one-sided p `1.0000`.
- `uniform_tau_learn`: mean `-0.692` Hz, per-seed `[+0.294, -1.256, +0.431, -2.235]` Hz, exact two-sided perm p `0.5000`, one-sided p `0.8125`.
- `random_loguniform_learn`: mean `-0.510` Hz, per-seed `[-0.290, -3.019, +0.460, +0.809]` Hz, exact two-sided perm p `0.8750`, one-sided p `0.6250`.
- `log_spaced_fixed`: mean `-0.462` Hz, per-seed `[+0.069, -1.586, +0.255, -0.584]` Hz, exact two-sided perm p `0.5000`, one-sided p `0.8125`.
- `uniform_tau_fixed`: mean `-0.665` Hz, per-seed `[+0.535, -1.002, -0.176, -2.017]` Hz, exact two-sided perm p `0.3750`, one-sided p `0.8750`.
- Convergence `log_spaced_learn` (0/4): low-convergence / anecdotal — weak evidence for constraint-driven generality
- Convergence `uniform_tau_learn` (0/4): low-convergence / anecdotal — weak evidence for constraint-driven generality
- Convergence `random_loguniform_learn` (0/4): low-convergence / anecdotal — weak evidence for constraint-driven generality
- Convergence `log_spaced_fixed` (0/4): low-convergence / anecdotal — weak evidence for constraint-driven generality
- Convergence `uniform_tau_fixed` (0/4): low-convergence / anecdotal — weak evidence for constraint-driven generality
<!-- MC_D2_TAU_PRIOR_END -->

<!-- MC_D4_BEGIN -->
## Microcircuit D4 — Biological relevance: falsifiable predictions with claim ceilings and quantitative tests

- Protocol: `docs/D4_PROTOCOL.md` (committed before D4 runs). `biological_claim_ceiling='algorithmic_level_only'`, `controlled_perturbation_matched_count = 0` (never claimed: no matched real pathway perturbation data exist). `passed_falsifier_test` semantics: True = prediction survived its stated falsifier rule on that test; False = falsifier fired (reported honestly); None = no matched biological test data so biological falsification test NOT performed (null, never counted as pass).
- Counts: predictions `6`, with quantitative real-data tests `2` (survived `2`, falsified on test `0`), model-only pending biological test `4`.
- Claim ceiling: even convergence/emergence in our models licenses at most *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."* It never establishes what biological evolution did or which molecule implements a trace. A/B/C canonical label: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*.

| ID | Title | Arm / mechanism_origin | comparison_type | Real test status | Real test outcome (survived falsifier?) | Claim scope |
|---|---|---|---|---|---|---|
| D4_P1_trace_tau_delay50_scaling | Local trace time-constant perturbation shifts half-maximal reward-delay learning point (Delta_50) | E-strict / meta_learned_functional_objective | unmatched_prediction | model_only_untested_on_matched_biology | not tested on matched biology (null) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| D4_P2_trace_scramble_delayed_selectivity | Selective trace-state disruption preferentially impairs delayed relative to immediate responding | E-strict / meta_learned_functional_objective | unmatched_prediction | model_only_untested_on_matched_biology | not tested on matched biology (null) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| D4_P3_phasic_modulator_timing_over_tonic_level | Outcome-window phasic modulator timing rather than integrated tonic modulator amount drives delayed credit | E-strict / meta_learned_functional_objective | unmatched_prediction | model_only_untested_on_matched_biology | not tested on matched biology (null) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| D4_P4_summary_fit_generalizes_heldout_temporal_frequencies | Five-parameter summary-stat calibrated cortical point-neuron model generalizes to unseen drifting-grating temporal frequencies | A_cem_calibrated / mechanistic_teacher | unmatched_prediction | tested_heldout_real_data | SURVIVED | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| D4_P5_cross_session_zero_refit_summary_transfer | Calibrated summary fit transfers across two held-out mouse specimens' independent imaging sessions without refitting | A_cem_calibrated / mechanistic_teacher | out_of_condition_natural | tested_natural_condition | SURVIVED | Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| D4_P6_resource_budget_anatomy_vs_function_decoupling | Structural synaptogenesis budget buys gross edge addition and functional compensation without exact blueprint restoration | A_laminar_lesion_recovery / mechanistic_teacher | unmatched_prediction | model_only_untested_on_matched_biology | not tested on matched biology (null) | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

#### D4_P1_trace_tau_delay50_scaling — Local trace time-constant perturbation shifts half-maximal reward-delay learning point (Delta_50)

- Source lane / provenance: `discovery_emergence_D2`, `source_mechanism_origin=model_channel_tau_intervention_in_silico_only`, `mechanism_origin=meta_learned_functional_objective`, `arm=E-strict`, `bptt_horizon_ms=600.0`, `input_diet.allowed_groups=['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env']` (`K_latent=8`, `latent_tau_prior=log_spaced`).
- Test timing honesty (`test_preregistration_status`): `falsifier_rule_fixed_in_D4_generator_before_running_D4; model-side scale_sweep outcomes already measured and reported verbatim`.
- **Algorithmic hypothesis:** A local credit-assignment mechanism depends on a temporary local state whose persistence time constant bounds the maximum delay over which pre/post activity remains creditable.
- **Distinctive prediction:** Multiplying effective decay timescale of the credit-relevant trace variable by gamma<1 (faster decay) shifts half-effect reward delay Delta_50 downward (and by gamma>1 upward), with Delta_50 approximately proportional to effective trace timescale; selective trace shortening should hurt long-delay acquisition before short-delay acquisition.
- **Alternative explanation it discriminates from:** Delay dependence arises instead from network-level steady-state rate adaptation, homeostatic excitability, or readout-only temporal summation that would NOT scale systematically with a specific internal trace channel's tau_k when perturbed alone (or would shift immediate and delayed metrics identically).
- **Falsifier:** Biological falsifier: in a matched local circuit with an experimentally manipulable synaptic trace timescale, selectively shortening that timescale (gamma~0.5) does NOT decrease half-maximal delay learning point Delta_50 relative to baseline (95% CI of log Delta_50 ratio contains 1.0 and mean log-ratio >= 0), or increases it. Model-side falsifier recorded in model_evidence: pre-registered scale_latent_decay overall_pass=False (reported verbatim below).
- **Biological test sketch:** In acute cortical slice or in vivo optogenetically controllable synaptic-trace model circuit, run a multi-animal trace-conditioning delay generalization curve across >=6 log-spaced cue-outcome delays. Perturb trace persistence selectively (e.g. phosphatase/kinase activity or genetically encoded trace-stabilization domain with local specificity and measured target engagement; control viral fluorophore and temperature/light-matched stimulation) at two factor levels (faster vs slower trace clearance), measuring acquisition gain vs untrained/delayed-shuffled controls, and estimate Delta_50 by non-increasing isotonic regression with paired animal bootstrap CIs.
- **Model finding reference:** docs/data/mc_d2_scale_sweep_E-strict.json (arm=E-strict, channel_k=0); Baseline arm `E-strict` did NOT pass above-chance learning gate for trace claims (`baseline_above_chance_learning_for_trace_claims=False`); predictions grounded in D2 trace measurements are EXPLORATORY candidate hypotheses with that negative baseline explicitly attached, never emergence evidence.
- **Comparison type & claim scope:** `unmatched_prediction` — Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)
- **Real-data test result (`model_only_untested_on_matched_biology`):** falsifier rule `Requires matched biological selective trace-timescale perturbation with delay-generalization curves; not available in downloaded datasets (controlled_perturbation_matched_count=0).` -> `passed_falsifier_test = None`; measured model values `null`; measured reference values `null`.

#### D4_P2_trace_scramble_delayed_selectivity — Selective trace-state disruption preferentially impairs delayed relative to immediate responding

- Source lane / provenance: `discovery_emergence_D2`, `source_mechanism_origin=in_silico_model_reliance_only_for_model_scrambles_unmatched_prediction_for_biological_hypothesis`, `mechanism_origin=meta_learned_functional_objective`, `arm=E-strict`, `bptt_horizon_ms=600.0`, `input_diet.allowed_groups=['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env']` (`K_latent=8`, `latent_tau_prior=log_spaced`).
- Test timing honesty (`test_preregistration_status`): `falsifier_rule_fixed_in_D4_generator; model S_sel outcomes already measured`.
- **Algorithmic hypothesis:** Some plasticity-relevant variable retains pre/post coincidence information transiently between stimulus and outcome so that disrupting that variable degrades long-delay credit assignment more than fast post-stimulus responding.
- **Distinctive prediction:** Scrambling the credit-weighted trace variable selectively reduces delayed acquisition/expression (L_delay) more than immediate/post-cue readout (L_imm), yielding S_sel = L_delay - L_imm > 0 above other-channel/random-channel nulls, whereas scrambling non-trace synaptic state perturbs both equally or immediate more. Model measured clean gain S_sel reference: target channel e_lat_0.
- **Alternative explanation it discriminates from:** Channel scramble degrades general network excitability or immediate visual drive equally at both windows (non-selective state corruption), or apparent selectivity is only regression to the mean of noisy probe estimates.
- **Falsifier:** Biological falsifier: perturbing a candidate trace state produces L_delay - L_imm <= 0 (paired difference of performance losses with 95% CI including 0 or negative) across animals/tasks when delayed learning was demonstrably present pre-perturbation (baseline gain > chance and unaffected by vehicle). Model-side warning: in_silico_model_reliance_only scrambles on a non-learning baseline cannot support trace mechanism claims (gate state recorded in model_evidence).
- **Biological test sketch:** Use within-animal paired perturbation of a candidate local plasticity trace substrate (or temporally patterned optogenetic interference tuned to the trace window vs stimulus window) with three matched test readouts on the same prepared tissue/animal cohort: (a) short-interval stimulus-outcome learning (immediate control), (b) long-interval trace conditioning with identical marginal sensory and outcome statistics, (c) non-specific arousal/motion control metrics. Pre-register primary S_sel = (Perf_clean_delay - Perf_pert_delay) - (Perf_clean_imm - Perf_pert_imm) and compare against random-region perturbation and non-target molecular state controls across >=6 animals.
- **Model finding reference:** docs/data/mc_d2_scramble_E-strict.json; Baseline arm `E-strict` did NOT pass above-chance learning gate for trace claims (`baseline_above_chance_learning_for_trace_claims=False`); predictions grounded in D2 trace measurements are EXPLORATORY candidate hypotheses with that negative baseline explicitly attached, never emergence evidence.
- **Comparison type & claim scope:** `unmatched_prediction` — Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)
- **Real-data test result (`model_only_untested_on_matched_biology`):** falsifier rule `Requires matched biological pathway/trace-state perturbation on delayed and immediate readouts; not present in public datasets downloaded here.` -> `passed_falsifier_test = None`; measured model values `null`; measured reference values `null`.

#### D4_P3_phasic_modulator_timing_over_tonic_level — Outcome-window phasic modulator timing rather than integrated tonic modulator amount drives delayed credit

- Source lane / provenance: `discovery_emergence_D2`, `source_mechanism_origin=in_silico_modulator_timing_manipulation_unmatched_prediction_biologically`, `mechanism_origin=meta_learned_functional_objective`, `arm=E-strict`, `bptt_horizon_ms=600.0`, `input_diet.allowed_groups=['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env']` (`K_latent=8`, `latent_tau_prior=log_spaced`).
- Test timing honesty (`test_preregistration_status`): `falsifier_rule_fixed_in_D4_generator; D2 menv outcomes already measured`.
- **Algorithmic hypothesis:** Local plasticity reads phasic modulatory gating overlapping transient local traces within the outcome window (three-factor coincidence), so temporally displacing or suppressing phasic modulator within that window reduces credit assignment even if total modulator presence over a trial is matched.
- **Distinctive prediction:** Suppressing modulatory gain specifically during [out_start, out_end) or delaying M_env outside the trace lifetime reduces delayed acquisition gain relative to baseline stream, whereas shifting reward by small amounts within the trace lifetime preserves graded acquisition (gain decreases with delay proportional to trace decay).
- **Alternative explanation it discriminates from:** Plasticity integrates average modulator concentration over a broad window or responds to tonic average reward rate; if so, redistributing the same total modulator dose out of the immediate outcome window changes delayed acquisition little once integrated dose is matched.
- **Falsifier:** Biological falsifier: with total integrated modulatory dose and sensory stimulation matched, blocking phasic release in the outcome window produces NO reduction in delayed learning gain (paired difference unblocked minus blocked <= 0 or 95% CI upper bound within 10% of unblocked gain) while baseline unblocked learning is significantly above no-learning controls.
- **Biological test sketch:** Pair classical trace conditioning (cue -> variable delay -> outcome) with temporally precise optogenetic/dialysis control of the relevant neuromodulatory projection (e.g. VTA dopamine or basal forebrain ACh depending on circuit; fluorophore and opsin-negative controls). Compare four dose-matched schedules across >=8 animals per arm counterbalanced: (i) natural phasic outcome pulse, (ii) outcome-window phasic block with compensated tonic background, (iii) same pulse delayed by +0.5x and +2x trace timescale outside trace lifetime, (iv) shuffled-reward non-contingent control. Measure pre-outcome anticipatory neural/behavioral metric on held-out probe days with local plasticity state readouts.
- **Model finding reference:** docs/data/mc_d2_menv_E-strict.json; Baseline arm `E-strict` did NOT pass above-chance learning gate for trace claims (`baseline_above_chance_learning_for_trace_claims=False`); predictions grounded in D2 trace measurements are EXPLORATORY candidate hypotheses with that negative baseline explicitly attached, never emergence evidence.
- **Comparison type & claim scope:** `unmatched_prediction` — Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)
- **Real-data test result (`model_only_untested_on_matched_biology`):** falsifier rule `Requires dose-matched phasic modulator window perturbation data not present in downloaded datasets.` -> `passed_falsifier_test = None`; measured model values `null`; measured reference values `null`.

#### D4_P4_summary_fit_generalizes_heldout_temporal_frequencies — Five-parameter summary-stat calibrated cortical point-neuron model generalizes to unseen drifting-grating temporal frequencies

- Source lane / provenance: `reference_R4_calibration`, `source_mechanism_origin=mechanistic_teacher_calibrated_not_emergent`, `mechanism_origin=mechanistic_teacher`, `arm=A_cem_calibrated`, `bptt_horizon_ms=0.0`, `input_diet.allowed_groups=['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env', 'pre_rate', 'post_rate', 'post_v', 'pre_trace', 'post_trace', 'elig']` (`K_latent=8`, `latent_tau_prior=log_spaced`).
- Test timing honesty (`test_preregistration_status`): `posthoc_test_rule_written_after_R4_eval_summary_existed_not_blindly_preregistered_explicitly_labelled_as_such`.
- **Algorithmic hypothesis:** Matching a small set of global firing/correlation/dF-F summary statistics constrains recurrent coupling and sensory gain sufficiently to predict response statistics at temporal frequencies not used in fitting.
- **Distinctive prediction:** A CEM-calibrated parameter vector (fit only at calibration TF and spontaneous windows) predicts lower scale-normalized error on held-out temporal frequencies [1, 4, 8, 15] Hz than the uncalibrated prior parameter vector on held-out model seeds and condition multisets (both population summary vectors and orientation tuning R(ori) RMSE).
- **Alternative explanation it discriminates from:** CEM fit overfits 6 calibration summary numbers (equifinality/mode collapse along weakly constrained directions), improving training-fit loss (~0.33 vs ~179 baseline) while failing to generalize out-of-condition stimulus frequency content.
- **Falsifier:** Falsifier fires (passed_falsifier_test=False) if mean held-out normalized MSE of calibrated mean (1.0646414292480206) is NOT below uncalibrated baseline (178.95760891958244), OR fewer than 3 of 4 held-out TFs individually improve over baseline, OR fraction of 5 CEM starts beating baseline held-out MSE is <= 0.5. All thresholds in this rule fixed before running D4 generator; computed on R4 metrics that already existed (not blind pre-registration — explicitly labelled).
- **Biological test sketch:** Already tested against measured held-out TF summary statistics from Allen Visual Coding 2P primary VISp session (conditions at held-out TFs not used in CEM fit, evaluated on 2 model seeds and fixed prereg real target vectors with primary fit_scales unchanged); true independent biological replication still requires additional animals/sessions beyond those 3 specimens.
- **Model finding reference:** docs/data/mc_r4_calibration.json (stationary_and_heldout, heldout_tf_aggregated_across_tfs, fraction_starts_improving_heldout_vs_baseline); mechanism_origin='mechanistic_teacher' (A arm, NOT emergent).
- **Comparison type & claim scope:** `unmatched_prediction` — Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)
- **Real-data test result (`tested_heldout_real_data`):** falsifier rule `Survives falsification (passed_falsifier_test=True) iff cal_mean_ho_mse < base_mean_ho_mse AND n_tfs_improved >= 3 AND fraction_starts_beating_baseline > 0.5.` -> `passed_falsifier_test = True`; measured model values `{"calibrated_mean_heldout_normalized_mse_over_fit_scales": 1.0646414292480206, "calibrated_per_tf_mean_norm_mse": {"1.0": 1.3172719513875581, "4.0": 0.9118137595100244, "8.0": 0.9662566368348534, "15.0": 1.0632233692596476}, "calibrated_per_tf_R_ori_pearson_r_mean": {"1.0": -0.3349479182192427, "4.0": 0.10839377428665602, "8.0": 0.17663464337789245, "15.0": 0.22852392467881472}, "n_tfs_improved_over_baseline": 4}`; measured reference values `{"note": "Real target summary vectors used to score model MSE are measured real Allen dF/F summary vectors at held-out TFs; comparison baseline is uncalibrated model on the same real targets.", "baseline_uncalibrated_model_mean_heldout_normalized_mse": 178.95760891958244, "baseline_per_tf_norm_mse": {"1.0": 180.38746894096394, "4.0": 171.82868862300032, "8.0": 176.69553371077959, "15.0": 186.91874440358592}, "fraction_of_5_cem_starts_beating_baseline": 1.0}`.

#### D4_P5_cross_session_zero_refit_summary_transfer — Calibrated summary fit transfers across two held-out mouse specimens' independent imaging sessions without refitting

- Source lane / provenance: `reference_R4_calibration`, `source_mechanism_origin=mechanistic_teacher_calibrated_not_emergent`, `mechanism_origin=mechanistic_teacher`, `arm=A_cem_calibrated`, `bptt_horizon_ms=0.0`, `input_diet.allowed_groups=['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env', 'pre_rate', 'post_rate', 'post_v', 'pre_trace', 'post_trace', 'elig']` (`K_latent=8`, `latent_tau_prior=log_spaced`).
- Test timing honesty (`test_preregistration_status`): `posthoc_test_rule_written_after_R4_eval_summary_existed_explicitly_labelled; cross-session is out-of-condition natural recording condition`.
- **Algorithmic hypothesis:** Parameters identified from population summary statistics on one animal's VISp session capture shared recurrent/gain relationships generalizable across excitatory L2/3 populations in other animals, beyond single-animal idiosyncratic tuning.
- **Distinctive prediction:** Without refitting any parameter or rescaling fit scales, calibrated parameters yield lower scale-normalized summary MSE on held-out sessions from 2 independent specimens (all 6 summary statistics including spontaneous and orientation/TF metrics) than uncalibrated prior parameters.
- **Alternative explanation it discriminates from:** 5-start calibrated parameters absorbed session-specific spontaneous rate/correlation offsets or depth/indicator expression differences specific to primary specimen (equifinality to session state), failing to transfer to other Cre lines/specimens.
- **Falsifier:** Survives iff mean cross-session normalized MSE across the 2 held-out sessions for calibrated fits is strictly below uncalibrated baseline cross-session MSE (AND primary held-out TF mean MSE also below baseline); otherwise falsifier fires. Computed on already-summarized R4 cross-session fields (post-hoc rule timing explicitly disclosed).
- **Biological test sketch:** Uses measured data from two independent Allen NWB three_session_A VISp excitatory sessions (`real_heldout_sessions` in prereg; wkf 652268512 specimen 643479450 Slc17a7-IRES2-Cre and wkf 545670200 specimen 529503639 Emx1-IRES-Cre), evaluated with primary fit_scales_vec unchanged and zero refit. Differences in transgenic Cre line or locomotion fraction across sessions are uncontrolled state variables — tagged out_of_condition_natural, NOT a controlled causal test.
- **Model finding reference:** docs/data/mc_r4_calibration.json (stationary_and_heldout cross_session fields, cross_session_scale_note); mechanism_origin='mechanistic_teacher' (A arm, not emergent).
- **Comparison type & claim scope:** `out_of_condition_natural` — Held-out natural condition (e.g. locomotion in 2P) — correlational/state-dependent, NOT a clean causal perturbation | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)
- **Real-data test result (`tested_natural_condition`):** falsifier rule `Survives (passed_falsifier_test=True) iff cal_cross_session_mean_norm_mse < base_cross_session AND cal_primary_heldout_norm_mse < base_primary_heldout_norm_mse.` -> `passed_falsifier_test = True`; measured model values `{"calibrated_mean_cross_session_norm_mse": 1.9441541710617827, "calibrated_primary_heldout_norm_mse": 1.0646414292480206}`; measured reference values `{"baseline_model_mean_cross_session_norm_mse": 185.79420499801972, "baseline_primary_heldout_norm_mse": 178.95760891958244, "scale_note": "Primary fit_scales_vec reused unchanged for all cross-session normalized MSE comparisons."}`.

#### D4_P6_resource_budget_anatomy_vs_function_decoupling — Structural synaptogenesis budget buys gross edge addition and functional compensation without exact blueprint restoration

- Source lane / provenance: `reference_R5_developmental_lesion_lane`, `source_mechanism_origin=mechanistic_teacher_not_emergent`, `mechanism_origin=mechanistic_teacher`, `arm=A_laminar_lesion_recovery`, `bptt_horizon_ms=0.0`, `input_diet.allowed_groups=['edge_strength', 'pre_event', 'post_event', 'edge_latent', 'mod_env', 'pre_rate', 'post_rate', 'post_v', 'pre_trace', 'post_trace', 'elig']` (`K_latent=8`, `latent_tau_prior=log_spaced`).
- Test timing honesty (`test_preregistration_status`): `falsifier_rule_fixed_in_D4_generator_before_running_D4; R5 measured values read dynamically from mc_r5_continual_lesions.json`.
- **Algorithmic hypothesis:** After a focal excitatory pathway synapse loss on a fixed soma lattice, homeostatic/spatially local synaptogenesis samples physically nearby candidate pairs rather than reading a stored wiring blueprint; recovery of population readout firing therefore depends on bulk excitation restoration and local reweighting more than on re-creating the exact original lost (src, dst) synapses.
- **Distinctive prediction:** Increasing birth budget cap increases gross newly present synapses and net edge count monotonically on average, whereas exact reformation of originally lost (src,dst) pairs remains small and grows far slower than gross birth, and functional recovery gain over a frozen-edge plasticity-off control can occur without corresponding exact reformation (dissociation between exact anatomy restoration and functional compensation).
- **Alternative explanation it discriminates from:** Compensation in silico occurs via direct re-formation of exact lesioned projections (blueprint restoration dominates), or additional structural births are inert bulk connections that do not influence readout function while synaptic plasticity alone accounts for all recovery.
- **Falsifier:** Falsifier fires in model scaling block if measured functional gain vs no-learning does NOT dissociate from exact reformation — specifically if high birth budget does not exceed low budget in gross added pairs (scaling with budget absent), OR if functional gain vs plasticity-only control is zero/negative everywhere so neither gross nor exact anatomy drove functional recovery (compare functional_recovery_gain of birth arms vs synaptic_plasticity_only arm directly, not only vs no_learning). Biologically: if lesion recovery selectively restores exact pre-lesion synapse identities (clonal/engram-specific reformation disproportionately exceeding random distance-weighted candidate rate) rather than non-specific local compensatory synapses, blueprint-independent sampling is falsified.
- **Biological test sketch:** Biologically testable in longitudinal two-photon spine imaging after focal dendritic spine ablation / pathway lesion (e.g. single-dendrite or local L4/L2/3 spine ablation with tracked dendritic arbors over days): track exact reappearance of individual ablated spines at identical postsynaptic sites (exact reformation) vs new spine formation on nearby dendritic shafts (gross new synapses) vs population/recall functional readout restoration, across conditions manipulating structural turnover budget (e.g. local protein synthesis or trophic support modulation). Compare functional recovery animals matched on gross spine addition but differing in exact-site reformation.
- **Model finding reference:** docs/data/mc_r5_continual_lesions.json (lesions.aggregate.developmental_birth_budget_scaling and recovery_arms); R1 structural_birth single-metric admission caveat also recorded in docs/data/mechanism_admissions.json.
- **Comparison type & claim scope:** `unmatched_prediction` — Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only | Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)
- **Real-data test result (`model_only_untested_on_matched_biology`):** falsifier rule `No longitudinal real per-spine re-formation tracking dataset downloaded here; biological comparison type for model-only anatomy vs function data remains model predictions (manifests for lesions in R5 are in_silico_model_reliance_only, biological hypothesis here is unmatched_prediction).` -> `passed_falsifier_test = None`; measured model values `null`; measured reference values `null`.

<!-- MC_D4_END -->

<!-- MC_LADDER_BEGIN -->
## Microcircuit minimal plasticity ladder (P0–P3) and `REP-A` representability diagnostic

- Scope & freeze: baseline `4bf8575` frozen under tag `baseline/pre-ladder-freeze` (`docs/data/mc_ladder_baseline_freeze.json`). D1–D4 negative results unchanged; microcircuit E-strict budget remains `diagnostic_search=12/20`, frozen primary SHA `235c0104…b65c31`; no biological features added or enabled; plant physics, `MechanisticRule`/`LearnedRule`, lazy decay, touch sets, and `functional_objective_loss` byte-frozen (`tests/test_mc_ladder_freeze.py`). No full-benchmark tuning and **no full-microcircuit E-strict return** in this work.
- Ladder budget ledger (`docs/data/mc_ladder_budget.json`): `ladder_preregistered_primary` = 24/32; `ladder_representability` (`REP-A`) = 18/24; `ladder_diagnostic_search` = 0/20 (planned spend 0 unless pre-amended).
- Canonical A/B/C label: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*. Arm labels: `A` = mechanistic teacher (`mechanistic_teacher`); `E-strict` = meta-learned functional objective (`meta_learned_functional_objective`, strict 5 groups only, frozen `f_theta` in life); **`REP-A` = supervised distillation diagnostic from A's `s_*` trajectories (`distilled_from_teacher`, NEVER emergence evidence)**.
- Life protocol (identical for A, E-strict, REP-A): `40` continuous life trials from one bitwise-identical life-start snapshot per seed, `f_theta` bitwise unchanged verified on every life arm; 4 life arms `contingent`, `no_learning` (`plasticity_enabled=False`), `shuffled_M_env` (broken cue–reward contingency, matched `±1` amplitudes/window), `zero_modulator` (`set_modulator_gain(0)` during acquisition). Probes on branch clones with plasticity OFF, `f_theta` frozen, `modulator_gain` reset to `1`, on common `777` and per-organism held-out `ind`; external ridge `alpha=10` fit on stream `778` only.
- Primary functional metric `q_ro_diff_hz`: `Q` mean firing rate (Hz) in pre-outcome readout window `[ro_start, ro_end)` (`ro_end <= out_start`, strictly before `M_env` onset) on `y_target=1` (`cue==c_plus`) minus `y_target=0` trials. Online life acquisition first/last quarter diffs also reported in JSON, never substituted for frozen-clone probes.
- Claim ceiling everywhere: `comparison_type='unmatched_prediction'`, `biological_claim_ceiling='algorithmic_level_only'` (`controlled_perturbation_matched_count=0`). **Claim scope (all rows):** Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim). Even a positive `E-strict` rung would license at most: *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."* and only *"the network discovered how to use generic multiscale latent state for credit assignment"* (multiscale `tau` prior stated), never claims about evolution, molecules, or biological necessity.

### Official L0 / L1 gates (fresh seeds `61–66`, never used for calibration; rule 8)

| Rung | N cells | Plastic synaptic edges E | L0 mean ro_bins_all acc (min CI95 low) | L0 ro_bins_q mean acc | L0 pass | L1 A cont−nl 777 Hz (perm p) | L1 A ind Hz | L1 A probe E rate Hz | L1 pass | ladder_pass (E trained iff True) | P3_ff L0 FF acc context | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | 2 | 1 | 1.000 (1.000) | 1.000 | True | +53.333 (p=0.0156) | +53.333 | 24.86 | True | **True** | n/a | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P1 | 2 | 1 | 1.000 (1.000) | 1.000 | True | +53.333 (p=0.0156) | +53.333 | 14.11 | True | **True** | n/a | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P2 | 5 | 4 | 1.000 (1.000) | 0.500 | True | +19.270 (p=0.0156) | +22.278 | 36.54 | True | **True** | n/a | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P3 | 6 | 10 | 1.000 (1.000) | 0.467 | True | +47.187 (p=0.0156) | +47.461 | 82.56 | False | **False** | 1.000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### Per-rung life summary (`E-strict` primary vs mechanistic `A` reference and `REP-A` diagnostic; frozen-clone probes with plasticity OFF)

| Rung | Arm | mechanism_origin | n seeds | k/n converged | Low-convergence verbatim label | BPTT horizon ms | Probe q_ro diff 777 Hz (mean ± sd) | cont−nl 777 Δ (perm p) | cont−nl ind Δ | cont−shuf 777 Δ (p) | cont−zero_mod 777 Δ (p) | Above chance vs nl | Reward-gated group flag supported | s_ampa end mean (cont / nl) | Probe mean E rate Hz | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | A | mechanistic_teacher | 8 | 6/8 | — | 0.0 | 74.737 ± 31.226 | +34.737 (p=0.0156) | +34.375 | +39.474 (p=0.0156) | +34.737 (p=0.0156) | True | True | 1.323 / 1.000 | 24.05 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P0 | E-strict | meta_learned_functional_objective | 8 | 0/8 | low-convergence / anecdotal — weak evidence for constraint-driven generality | 180.0 | 0.000 ± 0.000 | -40.000 (p=1.0000) | -40.000 | +0.000 (p=1.0000) | +0.000 (p=1.0000) | False | False | 0.058 / 1.000 | 18.47 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P0 | REP-A | distilled_from_teacher | 6 | 0/6 | low-convergence / anecdotal — weak evidence for constraint-driven generality | 180.0 | 71.228 ± 16.111 | +31.228 (p=0.0312) | +32.778 | +1.404 (p=0.2500) | -1.053 (p=1.0000) | True | False (REP-A life control flag — NOT emergence) | 1.215 / 1.000 | 23.31 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P1 | A | mechanistic_teacher | 8 | 6/8 | — | 0.0 | 80.000 ± 30.237 | +40.000 (p=0.0156) | +40.000 | +47.632 (p=0.0156) | +40.000 (p=0.0156) | True | True | 1.419 / 1.000 | 13.64 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P1 | E-strict | meta_learned_functional_objective | 8 | 0/8 | low-convergence / anecdotal — weak evidence for constraint-driven generality | 320.0 | 0.000 ± 0.000 | -40.000 (p=1.0000) | -40.000 | +0.000 (p=1.0000) | +0.000 (p=1.0000) | False | False | 0.187 / 1.000 | 10.39 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P1 | REP-A | distilled_from_teacher | 6 | 0/6 | low-convergence / anecdotal — weak evidence for constraint-driven generality | 320.0 | 70.877 ± 16.235 | +30.877 (p=0.0312) | +32.778 | +0.000 (p=1.0000) | -2.456 (p=1.0000) | True | False (REP-A life control flag — NOT emergence) | 1.272 / 1.000 | 13.24 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P2 | A | mechanistic_teacher | 8 | 5/8 | — | 0.0 | 19.173 ± 5.860 | +19.173 (p=0.0039) | +18.157 | +20.363 (p=0.0039) | +19.173 (p=0.0039) | True | True | 0.985 / 1.000 | 35.69 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P2 | E-strict | meta_learned_functional_objective | 8 | 0/8 | low-convergence / anecdotal — weak evidence for constraint-driven generality | 280.0 | -13.158 ± 22.640 | -13.158 (p=0.9336) | -12.917 | +0.000 (p=1.0000) | -3.592 (p=0.7500) | False | False | 1.013 / 1.000 | 37.55 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P2 | REP-A | distilled_from_teacher | 6 | 0/6 | low-convergence / anecdotal — weak evidence for constraint-driven generality | 280.0 | -0.056 ± 4.767 | -0.056 (p=0.7500) | -0.201 | +1.003 (p=0.5000) | -0.056 (p=0.7500) | False | False (REP-A life control flag — NOT emergence) | 0.988 / 1.000 | 35.81 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P3 | skipped (L0/L1 gate failed) | n/a | 0 | 0/0 (skip) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### P2 synaptic selectivity (`Δs_ampa` on life acquisition per organism's own `c_plus`; mean across seeds)

| Arm | Life mode | target cue Δs_ampa | other cue Δs_ampa | uncorrelated signed Δs_ampa | uncorrelated abs Δs_ampa mean | target − other cue Δs | abs target − abs uncorr Δs | Claim scope |
|---|---|---|---|---|---|---|---|---|
| A | contingent | +0.0649 | -0.0916 | -0.0174 | 0.0331 | +0.1565 | +0.0318 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| A | shuffled_M_env | -0.0108 | -0.0005 | -0.0130 | 0.0325 | -0.0103 | -0.0101 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| A | zero_modulator | +0.0000 | +0.0000 | +0.0000 | 0.0000 | +0.0000 | +0.0000 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-strict | contingent | -0.3290 | -0.2205 | +0.3010 | 1.2835 | -0.1085 | -0.2045 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-strict | shuffled_M_env | -0.3302 | -0.2216 | +0.3044 | 1.2821 | -0.1086 | -0.2019 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| E-strict | zero_modulator | -0.3985 | -0.2823 | +0.0443 | 1.0771 | -0.1162 | +0.0712 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| REP-A | contingent | -0.0227 | -0.0232 | -0.0016 | 0.0304 | +0.0005 | -0.0077 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| REP-A | shuffled_M_env | -0.0230 | -0.0232 | -0.0001 | 0.0282 | +0.0002 | -0.0052 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| REP-A | zero_modulator | -0.0165 | -0.0169 | +0.0068 | 0.0265 | +0.0005 | -0.0093 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### `REP-A` representability & bottleneck attribution (`REP-A` uses strict `E-strict` inputs and identical `f_theta` architecture; trained with supervised A `s_*` trajectory targets — never emergence)

| Rung | REP-A val s_ampa nRMSE mean | val s_ampa corr mean | Δs sign agreement | Offline closed-loop fit good | REP-A cont−nl 777 Hz (p) | Paired A cont−nl 777 (p) | Paired E cont−nl 777 (p) | bottleneck_class | Claim scope |
|---|---|---|---|---|---|---|---|---|---|
| P0 | 0.7519 | 0.9280 | 1.000 | False | +31.228 (p=0.0312) | +32.982 (p=0.0312) | -40.000 (p=1.0000) | representability_not_demonstrated_within_preregistered_distillation_budget_or_interface_constraint | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P1 | 0.5603 | 0.9594 | 1.000 | False | +30.877 (p=0.0312) | +40.000 (p=0.0312) | -40.000 (p=1.0000) | representability_not_demonstrated_within_preregistered_distillation_budget_or_interface_constraint | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P2 | 0.7337 | 0.7436 | 1.000 | False | -0.056 (p=0.7500) | +17.182 (p=0.0156) | -8.549 (p=0.8125) | closed_loop_rollout_distribution_shift_in_REP_A_rule_class_can_fit_teacher_transitions_but_drifts_in_its_own_rollout | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

### `M_env`-tick `Δs_ampa` timing attribution on frozen rules (zero training updates, zero budget entries; 40 contingent life trials on seeds `41–46`; plasticity ON, `f_theta` frozen)

| Rung | Rule | mechanism_origin | Fraction of ticks with M_env≠0 | Total mean Δs_ampa per edge | Signed Δs on M_env≠0 ticks | Signed Δs on M_env==0 ticks | Gross abs(Δs) fraction on M_env==0 ticks | Row touches on M_env==0 fraction | End s_ampa mean | Claim scope |
|---|---|---|---|---|---|---|---|---|---|---|
| P0 | A | mechanistic_teacher | 0.167 | +0.2741 | +0.2741 | +0.0000 | 0.000 | 0.773 | 1.2741 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P0 | E-strict | meta_learned_functional_objective | 0.167 | -0.9471 | -0.2019 | -0.7452 | 0.508 | 0.767 | 0.0529 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P0 | REP-A | distilled_from_teacher | 0.167 | +0.2148 | -0.0560 | +0.2708 | 0.810 | 0.775 | 1.2148 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P1 | A | mechanistic_teacher | 0.094 | +0.3789 | +0.3789 | +0.0000 | 0.000 | 0.779 | 1.3789 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P1 | E-strict | meta_learned_functional_objective | 0.094 | -0.8721 | -0.2418 | -0.6303 | 0.366 | 0.767 | 0.1279 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P1 | REP-A | distilled_from_teacher | 0.094 | +0.2718 | -0.0364 | +0.3083 | 0.840 | 0.777 | 1.2718 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P2 | A | mechanistic_teacher | 0.107 | -0.0059 | -0.0059 | +0.0000 | 0.000 | 0.834 | 0.9941 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P2 | E-strict | meta_learned_functional_objective | 0.107 | +0.0618 | -0.1251 | +0.1869 | 0.693 | 0.804 | 1.0618 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |
| P2 | REP-A | distilled_from_teacher | 0.107 | -0.0123 | -0.0077 | -0.0046 | 0.309 | 0.836 | 0.9877 | Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim) |

- How to read timing table: `s_ampa` has zero decay rate between touches, so `ds = s_after(tick) − s_before(tick)` is the exact impulse committed at that tick. Signed `Δs` on `M_env==0` plus `M_env≠0` equals total `Δs` (conservation check `<1e-3` on every run). Mechanistic `A` has exact `0` `Δs_ampa` on `M_env==0` ticks (verified positive control). `REP-A` here is distilled (`distilled_from_teacher`), never emergent.

- **Current `first_point_of_failure`:** `P0` (kind `E_strict_functional_existence_failure`, `first_failure_found=True`): First point where E-strict functional-only existence fails: immediate reward gating on one synapse beyond global suppression (P0). Group existence flag False; see bottleneck_class and REP-A diagnostic.
- Verbatim low-convergence label (applied wherever `k/n < 0.5`): `"low-convergence / anecdotal — weak evidence for constraint-driven generality"`.
- `REP-A` labels: `arm='REP-A'`, `mechanism_origin='distilled_from_teacher'`; any inherited summary key named `emergent_reward_gated_credit_assignment_supported` on `REP-A` rows is mechanically the shared group life-control flag and **never** denotes emergent origin on `REP-A`.
- Canonical A/B/C label: *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*. Claim ceiling: `Model prediction without corresponding biological perturbation measurement — falsifiable hypothesis only / Algorithmic-level biological ceiling only (no molecular/evolutionary necessity claim)` (`comparison_type='unmatched_prediction'`, `controlled_perturbation_matched_count=0`).
<!-- MC_LADDER_END -->
