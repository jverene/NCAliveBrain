# NCAlive Brain

**Persistent off-lattice 3D graph neural cellular automaton research platform.**

> **North star (microcircuit track):** NCAlive Brain is a controlled platform for discovering when functionally optimized local rules give rise to persistent neural computation, and for determining whether those mechanisms make valid predictions about biological nervous systems.

### Engine tracks in this repository

- **Legacy graph-NCA track (`ncalive_brain/runtime.py`, milestones M0–M6):** persistent off-lattice 3D NCA in a brain-shaped scaffold, local RLS readout learning, structural rewiring, developmental soma growth, lesions, 3D viewer, and 24/24 automated milestone acceptance. Remains **untouched as control/fallback** (documented below).
- **Unified microcircuit track (`ncalive_brain/microcircuit/`):** conductance-based spiking graph NCA with mechanistic inductive biases (AMPA/NMDA/GABA_A driving-force physics, Mg²⁺ block, causal axonal delays, Dale's law), exact event-driven lazy latent edge dynamics, and one `LocalRuleInterface` behind which four rule origins are compared: **A** mechanistic local plasticity, **B** distilled from A, **C** hybrid mechanistic + learned residual, and **E** plasticity meta-learned solely from functional objectives (`E-strict` instantaneous pre/post events + `s_*` + unlabelled `e_lat_*` + `M_env`, vs `E-assisted` with filtered rates). Offline-trained `f_θ` is **frozen during life** (a meta-learned plastic organism with fixed genetically encoded cellular machinery). Discovery (emergence) and Reference (biological calibration) lanes share the instrument but do not block each other scientifically. Full contract and claim ceilings: [`docs/UNIFIED_MICROCIRCUIT.md`](docs/UNIFIED_MICROCIRCUIT.md), decisions D1–D72 in [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md), rules in [`AGENTS.md`](AGENTS.md).

Repository: [`github.com/jverene/NCAliveBrain`](https://github.com/jverene/NCAliveBrain) · Specification: [`PRD.md`](PRD.md) · Milestones implemented: **M0–M6**.

NCAlive Brain simulates an irregular 3D population of NCA cells inside a bounded brain-shaped scaffold. It maintains **two distinct sparse graphs** (geometric sensing vs. directed weighted synapses), runs **fast neural activity**, **medium synaptic plasticity**, and **slow structural rewiring** (plus optional developmental growth) in **one continuous lifetime** that is never reset between environmental episodes. It includes an interactive browser 3D viewer, complete lifetime checkpoint/resume, stimulation, structured tasks, local synaptic learning, lesions with separate anatomical/functional recovery tracking, grown developmental morphogenesis, and region-to-region projection controls.

> **Scope and scientific framing (PRD §0):** This is an exploratory research platform, not a model of human cognition, electrophysiology, or whole-brain anatomy, and visual resemblance to a brain is not evidence of cognition or human-level learning. The brain-shaped ellipsoid union is only an outer spatial scaffold.

## Verified status and measured highlights (CPU, all correctness tests)

All legacy milestones **M0–M6** pass the automated verifier (`scripts/check_acceptance.py`: **24/24 checks PASS**, including **15/15** real headless-Chrome legacy viewer E2E checks with zero JS exceptions/errors). The microcircuit viewer browser E2E (`scripts/verify_mc_viewer_e2e.py`, V1 laminar scaffold) passes **20/20 checks** (including online `f_theta` training rejected HTTP 400, latent channel non-exposure in inspector payloads, `in_silico_model_reliance_only` lesion tagging, checkpoint/lifetime preservation). Full combined pytest suite (legacy + microcircuit unit/integration and committed-artifact experiment tests): **239 passed on CPU** (the original legacy-only suite before microcircuit expansion was 56 tests). Live microcircuit viewer FPS and sim steps/s were measured separately (`docs/data/mc_viewer_perf.json` — software-WebGL SwiftShader browser FPS vs server lifetime tick rate).

| Milestone | Measured evidence summary (full tables in docs) |
|---|---|
| M0 scaffold & viewer | Off-lattice Poisson-disk point cloud inside bounded brain-shaped ellipsoid union, 10 regions, reproducible bitwise per seed, sparse `cKDTree` geometric graph (0 lazy rebuilds during fixed-position steps). |
| M1 persistent runtime | Signals propagate only over synapses (geometric-only neighbours stay quiescent when geom coupling 0); pause/resume exact; checkpoint/resume bitwise-identical lifetime continuation on CPU. |
| M2 observable rewiring | Creation/pruning/large weight changes logged with step & exact cause; degree, synapse, and wiring budgets never exceeded; toggles freeze their exact quantities; plastic vs frozen controls diverge. |
| M3 learning (6 seeds, rewiring ON) | Delayed XOR frozen-clone held-out common-probe accuracy **0.848 ± 0.017** (`no_learning` **0.561 ± 0.102**, paired mean gain **+0.288**, **6/6** paired wins); random per-seed held-out probes **0.858 ± 0.021**. Zero brain resets across task episodes. |
| M4 lesions & recovery (4 paired seeds) | Output-region synapse cuts (386–1,194 synapses lost) drop frozen probe accuracy from **0.793** to ~0.545. Plastic arms recover to **0.730 ± 0.025** vs frozen controls **0.546 ± 0.044**; sustained recovery in **3/4** plastic vs **0/4** frozen by step 500. Recovery uses new compensatory synapses (exact lost-edge reformation ~3–6%, Jaccard ~0.90–0.93). Anatomical cell regrowth in mature mode = **0** (cells never revived, clock never rolled back). |
| M5 grown mode (3 seeds) | 30 seed cells grow to 1,500 (all inside outer volume 39/39 checks, all 10 regions populated), mature at lifetime step **260**, positions/count frozen after, weight correlation across maturation **1.0**, then continue same lifetime to learn delayed XOR (frozen clone eval up to **0.844**). |
| M6 regional controls (2 seeds) | Shared rule shows regional modulation; forbidden cross-region `projection_weights` pairs have **0** synapses (initial and rewired); projection weight vs created count correlation **0.73 / 0.71**. |

Measured scale profiles before scale-up (1,000 and 10,000 cells on Apple M3): CPU full persistent runtime **362 steps/s at 1k**, **51 steps/s at 10k** (~300k synapses); complete lifetime checkpoints save/load in ~0.06–0.17s / ~0.04–0.30s. See `docs/PERFORMANCE.md` (including MPS and software-WebGL FPS caveats) and `docs/EXPERIMENTS.md` / `docs/MILESTONE_REVIEW.md`. The 100,000-cell stretch and M7+ topics were intentionally not built per PRD deferral and scale gating.

---

### Microcircuit track measured scientific status (discovery + reference lanes)

Full measured tables and caveats are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) (`MC_D1`–`MC_D4`, `MC_R1`–`MC_R5`, `MC_LADDER`), [`docs/UNIFIED_MICROCIRCUIT.md`](docs/UNIFIED_MICROCIRCUIT.md) §17–§18, and `docs/DESIGN_DECISIONS.md` D28–D72. Summary of what is actually established at `biological_claim_ceiling='algorithmic_level_only'` (`comparison_type='unmatched_prediction'`, `controlled_perturbation_matched_count=0`):

- **Mechanistic local plasticity (`A`) works persistently with `f_theta` frozen.** D1 `A` learns `+8.32 Hz` (`cont−no_learning` on common probe `777`, `p=0.0039`) on `N=256` with `6/8` full convergence; R5 block-reversal continual relearning `+1.15 Hz` (`p=0.015625`) over an uninterrupted non-reset life with local forward-pass state updates only and frozen-clone readout probes.
- **Full-benchmark `E-strict` emergence was a bounded negative at the frozen budget** (`D1` frozen `S1` primary `120` updates, `bptt_horizon_ms=600 ms`): `E-strict` `0/8` converged (`cont−nl` `+0.02 Hz` vs `no_learning`), `E-assisted` and `E-noLatent` also `0/8`; E rules depressed mean `s_ampa` from `~0.80` to `~0.06`. D2/D3 trace claims were gated off on that negative baseline (`D3` `0/8`, architecture/substrate `≤1/5`, size transfer `0/5`, laddered `delay_plus30ms` and `release_prob=0.7` `0/5` vs `5/5` A references, XOR rule-8 skipped on L0 failure). R3 kept **A** default over B (`closed-loop drift` failure despite `0.0039` supervised fit) and C (`neutralized` A's learning). Microcircuit E budget stayed frozen at `diagnostic_search = 12/20`.
- **Minimal plasticity ladder (P0–P3) localizes the first E failure to immediate reward on one synapse.** Built after freezing baseline `4bf8575` (tag `baseline/pre-ladder-freeze`; plant physics, `MechanisticRule`/`LearnedRule`, lazy decay, config, and D1 budget byte-pinned by tests) with pre-registered protocol and spec hash lock in [`docs/LADDER_PREREGISTRATION.md`](docs/LADDER_PREREGISTRATION.md). Official fresh-seed gates (`61–66`) passed L0 and L1 for **P0** (1 synapse, immediate reward), **P1** (1 synapse, `45 ms` delayed reward), and **P2** (2 cue + 2 tonically active uncorrelated synapses on one post neuron, balanced per-organism `c_plus`); **P3** (6-cell recurrent circuit with feedback inhibition) was **skipped per rule 8** (`0` E runs) because A's L1 learned (`+47.2 Hz`, `p=0.0156`) but failed `<45 Hz` rate stability (`82.6 Hz` mean E rate on 3 runaway seeds) — never interpreted for E. On the three clean rungs, frozen `E-strict` primary (`seeds 41–48`, `120` updates, strict 5 input groups, `f_theta` bitwise unchanged in life) failed **`0/8` on all three** (verbatim low-convergence label recorded everywhere `k/n < 0.5`): P0 and P1 show **modulator-independent AMPA depression** (`s_ampa` falls to `0.058` / `0.187` even in `zero_modulator`, `Q` response `0 Hz` while paired `A` potentiates to `1.32` / `1.42` and learns `+34.7` / `+40.0 Hz`); P2 shows **non-contingent weight churn** (`cont` ≈ `shuffled`, active uncorrelated synapses change `|Δs|` `1.28` anti-selectively while `A` potentiates target `+0.065`, depresses other `-0.092`, leaves uncorrelated `|Δs|` `0.033`, and gains `+19.17 Hz` at `p=0.0039`). `first_point_of_failure` is **P0** — before temporal delay bridging or selectivity.
- **`REP-A` representability diagnostic separates potentiation capacity from `M_env` gating (never labelled E).** Training E's **identical `LearnedRule` architecture and strict `E-strict` inputs** by supervised regression to A's `s_*` trajectories (`arm="REP-A"`, `mechanism_origin="distilled_from_teacher"`, `120` updates) shows the rule class **CAN express positive potentiation and above-`no_learning` functional gain** in closed-loop life on P0/P1 (`s_ampa` grows to `1.21`/`1.27`, `cont−nl` `q_ro` gains `+31.2 Hz` and `+30.9 Hz` at `p=0.03125`, stable rates `23.3`/`13.2 Hz`, recovering `A`-like readout). **However, `M_env` gating itself is not reproduced**: `REP-A` potentiates just as strongly under `shuffled` and `zero_modulator` on P0/P1 and fails gain/selectivity on P2. Zero-training tick attribution on frozen rules confirms why: mechanistic `A` applies exact `0` `Δs_ampa` on `M_env==0` ticks, whereas both `E-strict` depression (`-0.75` of `-0.95` on P0 on `m==0` ticks) and `REP-A` potentiation (`+0.27` of `+0.21` net on `m==0` ticks, `-0.06` on `m≠0` ticks, `81%` of gross `|ds|` on `m==0` ticks) place their dominant impulses on **non-modulator touches**. Full numbers in `docs/data/mc_ladder_summary.json`, `docs/data/mc_ladder_update_timing.json`, and D64–D72 (numbers preserved verbatim, but **interpretation superseded by D73 / §19**). **Engineering-validation reclassification (current status):** those 120-update `E-strict` negatives are preserved as config-specific measurements, **not** as evidence that reward-gated plasticity fails to emerge. Engineering pre-audit found our ladder functional targets (`tgt_high_hz=25 Hz`) were mis-scaled below untrained `Q` rate (`40 Hz` on P0/P1, `125 Hz` on P2), so functional loss rewarded suppression. Per mentor/user directive, science runs are paused and current scientific status is **`engineering_not_validated`**. Engineering mode (`docs/ENGINEERING_VALIDATION.md`, EG1–EG5 pre-declared acceptance gates + end-to-end causal gradient audit) trains on development seeds `3100–3107`/`3110–3113`/`3120–3123` until convergence with `0` experimental-search budget on both frozen scientific budget ledgers; after EG1–EG5 pass, implementation freezes and a fresh pre-registered immediate-reward scientific evaluation runs on untouched seeds `7000–7007` (`docs/POST_ENG_SCI_PREREG.md` once created).

## Quickstart

Requirements: Python ≥ 3.11 with `uv` (or standard `venv`/`pip`), Node.js ≥ 18 + npm (for the browser viewer; core simulation and tests need only Python).

### 1. Install Python environment

```bash
cd NCAliveBrain   # local folder containing this repo
uv venv --python 3.12 .venv
VIRTUAL_ENV=.venv uv pip install -e ".[dev]"
```

(Without `uv`: `python3 -m venv .venv && .venv/bin/pip install -e ".[dev]")`.

### 2. Build the 3D viewer

```bash
cd viewer
npm install
npm run build     # strict `tsc --noEmit` + Vite production bundle into viewer/dist/
cd ..
```

### 3. Run tests (all correctness tests on CPU)

```bash
.venv/bin/pytest tests/ -q
```

### 4. Launch the interactive runtime + 3D viewer

```bash
# Default starts smoke config (1,000 cells) paused on CPU
.venv/bin/python scripts/run.py serve --config configs/smoke.yaml --port 8000

# Open http://127.0.0.1:8000  (Swagger API docs at http://127.0.0.1:8000/docs)
# Useful options: --autostart --speed 200 --device mps --resume checkpoints/my_lifetime.pt --event-log runs/events.jsonl
# 10,000-cell development config:
.venv/bin/python scripts/run.py serve --config configs/fixed_scaffold.yaml --port 8000 --speed 50
```

During development you can also run the Python API (`serve`) and Vite dev server (`cd viewer && npm run dev`, http://127.0.0.1:5173 with `/api` and `/ws` proxied to `127.0.0.1:8000`).

### 5. Run headless, profile, and experiments from CLI

```bash
# Headless lifetime run with periodic metrics lines
.venv/bin/python scripts/run.py headless --config configs/delayed_xor.yaml --steps 3000 --print-interval 500 --save results/xor_run.pt

# Device report (CPU / CUDA / MPS)
.venv/bin/python scripts/run.py devices

# Evaluate a saved checkpoint on frozen clones with plasticity disabled over held-out seeds
.venv/bin/python scripts/evaluate_snapshot.py --checkpoint results/xor_run.pt --steps 800 --seeds 101,102,103,104

# Profile 1k and 10k cells on CPU and MPS (PRD §0.9 blocks >10k before 1k/10k profiling)
.venv/bin/python scripts/profile_runtime.py --devices cpu mps --steps 300 --viewer-fps

# Controlled multi-seed experiments and milestone acceptance checks
.venv/bin/python scripts/run_experiments.py --milestone m3 --seeds 1,2,3,4,5,6 --steps 3000
.venv/bin/python scripts/run_experiments.py --milestone m4 --seeds 1,2,3,4
.venv/bin/python scripts/run_experiments.py --milestone m5 --seeds 1,2,3
.venv/bin/python scripts/run_experiments.py --milestone m6 --seeds 11,12
.venv/bin/python scripts/run_experiments.py --summarize
.venv/bin/python scripts/check_acceptance.py

# Real-browser E2E verification (headless Chrome + CDP; verifies WebSocket, live stepping, picking, pathways, lesions)
.venv/bin/python scripts/verify_viewer_e2e.py
```

`ncalive-brain` console entry point (`serve`, `headless`, `profile`, `devices`) is also installed by `pip install -e .`.

### 6. Run the unified microcircuit engine track (`serve-mc` / `headless-mc`)

Microcircuit YAML configs live in `configs/microcircuit/` (separate subdirectory so the legacy `configs/*.yaml` loader only loads legacy `BrainConfig` files). The legacy `serve` and `headless` commands are unchanged.

```bash
# Microcircuit API + 3D viewer on a non-default port (default starts paused; --autostart to run immediately)
.venv/bin/python -m ncalive_brain.cli serve-mc --config configs/microcircuit/smoke.yaml --port 8011 --speed 120
#   Generic fixed-position substrate (default 600 cells, arm A mechanistic local plasticity).
#   Open http://127.0.0.1:8011  (Swagger docs at http://127.0.0.1:8011/docs)

# V1-like laminar scaffold (Potjans 8-population connectivity priors, PV/SST/5HT3aR taxonomy with VIP co-expression subset)
.venv/bin/python -m ncalive_brain.cli serve-mc --config configs/microcircuit/v1_laminar.yaml --port 8012 --autostart

# Headless microcircuit lifetime + checkpoint save/resume
.venv/bin/python -m ncalive_brain.cli headless-mc --config configs/microcircuit/smoke.yaml --steps 2000 --save results/mc_run.pt
.venv/bin/python -m ncalive_brain.cli headless-mc --resume results/mc_run.pt --steps 1000

# Microcircuit browser E2E (real headless Chrome via CDP, free ports, V1 laminar scaffold)
.venv/bin/python scripts/verify_mc_viewer_e2e.py
```

Key microcircuit runtime guarantees:
- **Frozen `f_theta` during life:** online rule-parameter training is rejected by the API (`set_online_learning` with `enabled=true` -> HTTP 400); only local synaptic state updates run during life. Evaluation (`evaluate_snapshot` / `POST /api/evaluate`) runs on frozen observational clones with plasticity OFF and never advances or resets canonical `lifetime_step`.
- **Viewer boundaries:** snapshots/deltas/inspector never serialize latent `e_lat_*`, `cell_h_*`, or `elig` channels. Viewer positions are centered/scaled for display while physical micrometre coordinates are preserved in `cell_details.position_um`; `region_id` is cortical layer on `v1_laminar` (`L2/3, L4, L5, L6`) and E/I on generic substrate; `cell_class` codes are documented in `cell_class_legend`. In-silico lesions are tagged `comparison_type="in_silico_model_reliance_only"`.

### Microcircuit result artifacts (`docs/data/`)

All measured microcircuit summaries are committed under `docs/data/` and embedded into `docs/EXPERIMENTS.md` between `MC_*` markers:
- G0/G1 invariants and gates: `mc_lazy_equivalence.json` (or G0 records in `docs/PERFORMANCE.md`), `mc_g1_gate.json`; budget ledger `mc_e_diagnostic_budget.json` (`E-strict` diagnostic-search hard cap `<=20`, per-run `attempts` preserved, frozen primary SHA-256).
- D1 existence & controls: `mc_d1_ladder.json`, `mc_d1_wave1_screen.json`, `mc_d1_wave2_screen.json`, `mc_d1_screen_weight_channel_audit.json`, `mc_d1_summary.json` (`E-strict` vs `E-assisted` vs `E-noLatent` vs `A` and life controls `no_learning`, `shuffled_M_env`, `zero_modulator`, frozen `f_theta` during life).
- D2 causal mechanism ID: `mc_d2_lag_*.json`, `mc_d2_tau_*.json`, `mc_d2_scramble_*.json`, `mc_d2_prereg_scale_latent_decay.json` (committed before `scale_sweep` and git-blob/hash verified at run time), `mc_d2_scale_sweep_*.json`, `mc_d2_menv_*.json`, `mc_d2_tau_prior_ablation.json`, `mc_d2_summary.json`.
- D3 convergence & D4 predictions: `mc_d3_convergence.json` (incrementally updated per sub-stage, verbatim low-convergence labels where `k/n < 0.5`), `mc_d3_ladder_gates.json`, `mc_d3_xor_ladder.json`, `mc_d4_predictions.json`.
- Reference lane: `mechanism_admissions.json` + `mc_r1_admissions_summary.json` (R1 admission contracts, pre-run fixture amendments with thresholds/kill criteria unchanged, ledger caveats), `mc_r2_summary.json` (spatial/degree-preserving nulls + Potjans priors), `mc_r3_summary.json` + `mc_r3_throughput.json` + `mc_r3_calibration.json` (A/B/C measured benefits and adoption flags), `mc_r4_targets_prereg.json` + `mc_r4_cem_results.json` + `mc_r4_calibration.json` + `parameter_provenance.json` (multi-start equifinality, sensitivity, held-out TFs/sessions, `out_of_condition_natural` locomotion), MICrONS/Allen records (`mc_microns_cave_access_record.json`, `mc_microns_static_summary.json`, `mc_allen_connectivity_rma_summary.json`), and `mc_r5_continual_lesions.json` (continual learning and lesion recovery). Verification & viewer perf artifacts: `acceptance_summary.json` (legacy 24/24), `mc_viewer_e2e_summary.json` (microcircuit viewer 20/20), `mc_viewer_perf.json` (`viewer_fps` measured separately from `sim_steps_per_second`).

**Claim ceilings (read before citing any number):** emergence results are algorithmic-level existence hypotheses (`comparison_type` tags on every comparison); A/B/C are *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization*; calibrated dynamics are summary-statistic fits subject to equifinality (never unique biological ground truth); locomotion in 2P is `out_of_condition_natural` (not a clean causal perturbation); in-silico lesions show model reliance only (`in_silico_model_reliance_only`); `controlled_perturbation_matched` is never claimed without matched real biological perturbation data (and is never claimed in this repo's results).

---

## What is in the viewer

- **3D view**: point-cloud cells colored by region, activity intensity (diverging blue–slate–amber), alpha participation, or alive/lesioned state; synapses colored by sign, recency (new vs. existing), or `|weight|`; pruned synapses shown as fading magenta ghosts; optional geometric-neighbour debug graph; aggregate region-to-region projection bundles and labels; orbit/zoom/pan camera, axis clipping plane, per-region visibility toggles (Shift+click isolates a region), degree/weight/activity/src-region/dst-region filters and deterministic edge sampling cap (default 8,000 drawn synapses).
- **Live controls**: play/pause, target simulation speed (`20`–`5000` steps/s or unthrottled), weight plasticity toggle, structural rewiring toggle, online TBPTT parameter toggle (plasticity toggles are experimental interventions on one continuous lifetime, never separate train/deploy modes).
- **Cell inspector**: click any cell to see id, region, position, alpha, activation, hidden channel bar chart (hidden channels never streamed per frame), recent activity trace, geometric neighbour count (distinct from synapses), incoming/outgoing synapse counts, strongest incoming/outgoing synapses (click to jump to neighbour), eligibility, resources, and recent creation/pruning events for that cell. `window.ncaliveBrain` console handle exposes `{store, scene, selectCell}` for power users.
- **Pathways**: highlight upstream / downstream / both neighbours of selected cell, or Shift+click a second cell to trace strongest-weighted, shortest-wiring-length, or fewest-hop simple paths between them; click a listed path to isolate its highlight.
- **Tasks & snapshots**: switch among `none`, `delayed_xor`, `cue_response`, `source_localization`, `sequence_recall` (without resetting brain); live accuracy-vs-chance curve; create named snapshots; run frozen-clone evaluations on current brain or saved snapshots; probe retention of historical cue mappings.
- **Lesions & recovery**: cell/synapse lesions (sphere with live wireframe preview, region, between-region tract, or random; ablate or silence; fraction), two-click confirmation to prevent accidental lesions, tracked recovery cards reporting immediate and current functional deficit, activity compensation, synaptic regrowth (net/gross) vs. exact edge reformation vs. Jaccard connectivity change, and **anatomical cell regrowth reported separately from functional recovery time**.
- **Event timeline**: live filterable stream (type chips + text search) of creation, pruning (with exact reason cause), large weight changes, stimulation, task transitions, lesions, cell birth/death, checkpoints, numerical warnings, commands (accepted and rejected), phase transitions; click an event row to inspect its affected cell.
- **Regions & Health tab**: regional activity bars, connectivity metrics (components, wiring length, degree stats, synchrony, creation/pruning rates), clickable region-pair synapse heatmap (click a cell to filter edges between those regions), budget gauges, checkpoint/index/timing health metrics. Simulation `steps/s` and viewer `FPS` are displayed and reported separately.

---

## Architecture

```
ncalive_brain/
  config.py          Validated nested dataclasses, YAML load/save, strict unknown-key & override rules, auto budgets
  devices.py         CPU / CUDA / MPS resolution and reporting
  rng.py             Dedicated RngBundle (Python, NumPy, CPU torch generators) with exact state_dict round-trip
  geometry.py        BrainVolume (union of ellipsoids or box), uniform + spatial-hash Poisson-disk sampling, region labels, morphogens
  spatial_index.py   cKDTree-backed SpatialIndex (lazy rebuild on geometry_version only, bounded-k radius queries, never N x N)
  state.py           Capacity-allocated CellState (stable lifetime IDs), compact COO SynapseState, OrganismState invariant validation
  scaffold.py        Initial cell tensors and sparse initial local + regional-projection synapses under all budgets
  activity.py        Sparse synaptic propagation + delay ring buffer + geometric mean messages + shared NCARule (leaky bounded recurrence)
  plasticity.py      Bookkeeping, eligibility traces, local per-output-neuron RLS readout covariance, three-factor internal rule, bounds
  structural.py      Disjoint-reason pruning, degree/synapse/wiring budget enforcement, local + long-range candidate creation with provenance
  development.py     Mode B growth: bounded target-position migration, local division, apoptosis, birth wiring, maturation transition
  tasks.py           Port layouts and 5 persistent environments (episodes without brain resets; task RNG isolated & checkpointed)
  learner.py         Optional online TBPTT on shared NCARule parameters (detached windows, grad clip, EMA anchor retention regularization)
  lesions.py         Cell ablation/silencing and synapse lesions + LesionTracker separating anatomical and functional recovery
  events.py          Bounded ring buffer + monotonic type/cause counters + optional JSONL persistence
  metrics.py         Activity, structure (sparse CSR components), learning windows, rates, health metrics
  checkpoint.py      Complete lifetime payload serialization (CPU deep-clone tree, atomic write) and restore
  runtime.py         Canonical 10-stage lifetime loop, strict command validation & dispatch, pathways, snapshots, evaluation clones
  server.py          FastAPI REST + WebSocket service and bounded-slice background simulation worker (isolated from core modules)
  cli.py             `ncalive-brain` CLI (serve / headless / profile / devices)

viewer/              Vite + TypeScript + Three.js browser 3D viewer (builds to viewer/dist/, served by FastAPI)
configs/             smoke.yaml, fixed_scaffold.yaml, delayed_xor.yaml, grown_scaffold.yaml, lesion_recovery.yaml, regional.yaml
scripts/             run.py, profile_runtime.py, evaluate_snapshot.py, run_experiments.py, check_acceptance.py, verify_viewer_e2e.py
tests/               CPU unit and integration tests (no viewer dependency in core numerical tests)
docs/                Design decisions, step order, API, performance, experiments, milestone review, implementation record, PRD data
```

---

## Key scientific & engineering properties (verified by tests)

1. **Off-lattice sparse graphs:** continuous positions sampled via Poisson-disk rejection with spatial hash; geometric sensing uses a `cKDTree` rebuilt only when `geometry_version` changes and bounded per-cell neighbour queries (never `N×N`); synapses are compact directed COO edge lists with unique `(source, target)`, no self-loops, and per-cell degree, total synapse count, and total wiring length budgets.
2. **Signals travel over synapses, not proximity:** a cell can sense geometric neighbours for its shared NCA update while receiving neural current only along incoming synaptic edges (tested with a geometric-only neighbour staying exactly silent). Synaptic potentials/weights are sparse sums via `index_add`.
3. **Three timescales, one persistent lifetime:** activity every fast step `s`; eligibility traces and synaptic weights every `plasticity_interval` steps when plasticity enabled; structural rewiring every `structural.interval` steps when structural rewiring enabled. Episodes end and restart with `brain_state_reset=False` events; lifetime step `state.lifetime_step` is monotonically increasing.
4. **Learning is verified on frozen clones, not online tracking:** local RLS readout on output-port synapses learns weights that stay effective on independent clones with plasticity disabled and fresh held-out random streams. Toggles for plasticity and structural rewiring freeze their documented quantities bit-identically (pure `age`/`last_active` bookkeeping continues).
5. **Complete lifetime checkpointing:** state, positions, regions, synaptic graph and edge state, spatial-index reconstruction info, shared model parameters, RLS covariance/bias state, online optimizer & anchor state, task state (ports, RNG, streams/mappings), RNG bundle states, active stimuli, delay buffer, event counters/recent events, metrics, lesion trackers, and activity traces. Atomic file write; resume preserves lifetime clock and continues bitwise-identically on CPU.
6. **Resource bounds and numerical health:** cell capacity, total synapses, in/out degrees, candidate pool per structural update, active cell update cap, wiring length cap, per-response budget metrics, weight bounds and optional L1 homeostasis, per-update delta clamps, non-finite detection with `numerical_warning` and halt (never automatic checkpoint restoration).

---

## Documentation map

- [`docs/STEP_ORDER.md`](docs/STEP_ORDER.md) — exact canonical 10-stage step order, cadence formulas, delay and alpha semantics, checkpoint/resume bitwise rules.
- [`docs/API.md`](docs/API.md) — REST endpoints, WebSocket snapshot/delta protocol and sync rules, command schemas/validation, event/metric field reference.
- [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md) — every design choice, PRD ambiguity resolution, and parameter/modelling decision (including deviations documented per instructions).
- [`docs/PERFORMANCE.md`](docs/PERFORMANCE.md) + `docs/data/profile_latest.json` — measured 1k/10k CPU and MPS steps/s, per-stage timings, memory, checkpoint durations, viewer FPS.
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) + `docs/data/experiments_*_summary.json` — multi-seed controlled results for M3–M6 and additional structured tasks, generated from persisted manifests.
- [`docs/MILESTONE_REVIEW.md`](docs/MILESTONE_REVIEW.md) — M0–M6 acceptance checks and answers to PRD §20 review questions at each milestone.
- [`docs/IMPLEMENTATION_LOG.md`](docs/IMPLEMENTATION_LOG.md) — chronological record of work and honest failure/correction log (including modelling traps caught and fixed on the way).
- [`PRD.md`](PRD.md) — the original specification, committed unchanged.
