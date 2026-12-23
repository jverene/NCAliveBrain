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
