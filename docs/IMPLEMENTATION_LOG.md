# Implementation Log (Record of Work)

Chronological record of what was built, what failed on the way, and how it was fixed.
Newest entries are appended as work progresses on `main`.

## 2026-12-23 — Repository and foundation

- Created standalone git repo at `/Users/hjiang/Developer/NCAlive/Brain` (`main` branch) nested inside the outer `NCAlive` checkout. Outer repo was left untouched (`Brain/` added to the outer repo's local `.git/info/exclude` so it stays untracked there; outer tracked/dirty files never touched).
- Created GitHub repo `jverene/NCAliveBrain` (public) via `gh`, tracking `origin/main`.
- Created isolated `.venv` with `uv` (Python 3.12, torch 2.16.0 with MPS available, scipy 1.18.1, fastapi, uvicorn, websockets, pytest). Did not modify the shared `/Users/hjiang/Developer/.venv`.
- Implemented `config.py` (validated dataclasses, strict unknown-key rejection, YAML round-trip, `a.b=value` CLI overrides), `devices.py` (CPU/CUDA/MPS resolution and reporting), `rng.py` (dedicated Python/NumPy/CPU-torch generators with exact `state_dict` round-trip).
  - Fixed during test: nested dataclass types with `from __future__ import annotations` require `typing.get_type_hints` (raw `field.type` is a string otherwise).
  - Fixed during test: overriding `geometry.num_cells` on an already-resolved config left a stale concrete `budgets.max_cells`; `apply_overrides` now resets auto budgets to 0 when related size fields change unless explicitly overridden.
- Implemented `geometry.py` (`BrainVolume` union of ellipsoids or box, uniform and Poisson-disk sampling, Voronoi-like normalized-ellipsoid region assignment across 10 coarse regions, morphogen features), `spatial_index.py` (`SpatialIndex` wrapping `scipy.spatial.cKDTree`, rebuilt only on `geometry_version` change, bounded-k radius queries so memory is O(N*k), never N x N), `state.py` (capacity-allocated `CellState` with stable lifetime IDs = slot indices, compact COO-style `SynapseState`, `OrganismState` with invariant validation), `scaffold.py` (initial cell state and sparse local + region-weighted long-range synapses respecting degree, synapse count, projection-mask and wiring-length budgets), `events.py` (ring buffer + monotonic type/cause counters + JSONL sink + per-cell lookup), `metrics.py` (activity, structure via sparse CSR `connected_components`, rolling task windows, rates), `checkpoint.py` (atomic temp+rename `torch.save`/`torch.load` store, format version, git code version, scaffold payload helpers).
  - Fixed during test: spatial hash bucket size was initially `r/2` while checking only 27 (`+-1`) neighbor buckets, missing pairs two buckets apart; fixed `cell_size = r` so 27 buckets exactly cover radius `r`. Verified minimum pairwise distance equals target (never relaxed) at 1,000 and 10,000 cells.
  - Initial Poisson sampling wall time measured on this machine: 0.18 s at 1,000 cells, 0.70 s at 10,000 cells.

## 2026-12-23 — Engines, canonical runtime, and the delayed-XOR credit assignment investigation

- Added `activity.py` (sparse synaptic propagation with optional delay ring buffer, factorized mean geometric messages, bounded leaky shared `NCARule`, alpha gating, nonfinite-safe out-of-place updates), `plasticity.py` (bookkeeping, eligibility traces, local RLS readout + three-factor internal rule, optional L1 homeostasis, bounds), `structural.py` (disjoint reason table pruning, exact budget enforcement, local + regional-projection candidate pools with provenance, `add_specific_synapses`), `lesions.py` (cell ablation/silencing, synapse lesions, separate anatomical vs functional recovery tracker), `tasks.py` (5 environments, spatial port groups, episodes, local feedback, checkpointable task RNG), `learner.py` (online TBPTT with EMA anchor retention regularization, grad clipping, window flush/detach), `development.py` (Mode B growth with target-position migration, division, apoptosis, birth wiring, maturation without reinitialization).
- Added canonical `runtime.py` implementing exact 10-stage PRD §8.5 order, strict command schema validation (rejects typos like `radiu` before touching state), pathways (BFS upstream/downstream/both and Dijkstra best-first between paths under strongest/length/hops metrics), region bundles, filtered/stride-sampled synapse queries, cell inspector with ring-buffer activity trace, nonfinite halt without checkpoint restore, snapshot registry and plasticity-disabled evaluation clones. Extended `checkpoint.py` with complete lifetime payload + CPU deep-clone tree (no aliasing) + full restore into existing or new runtime.
- Tests: 44 passing on CPU (`pytest tests/`), including:
  - exact 10-stage order per step and weight changes only on `s % plasticity_interval == 0` between feedback and plasticity stages;
  - bitwise-exact full checkpoint resume at step 58 (mid plasticity cadence, active stimulus, multiple task episodes and rewiring crossings) and partial TBPTT window flush before checkpoint;
  - pause/resume exact state invariance; default episodes never reset hidden/weights; explicit `episodic_reset_control` works and logs `control` event;
  - nonfinite injection emits `numerical_warning` and halts rather than restoring a checkpoint;
  - snapshot creation and evaluation leave canonical hidden, weights, step, and RNG bit-identical.

### Honest failure record on M3 task learning (important findings)

Three genuine traps were discovered empirically and fixed; recording all of them per research-platform values:

1. **Trap 1 — Online weight chasing vs. true generalization:** Early three-factor/NLMS readout rules gave online accuracy ~0.81–0.85, but frozen-clone evaluation dropped toward ~0.50. Cause: with a symbol target held for `period` steps and weights updated every 1–2 steps, weights chase the *current symbol's* target via recent-state autocorrelation. Online performance on a moving-weight window is not evidence of a stored skill.
2. **Trap 2 — Debug probe bugs masquerading as model failure:** Two probe mistakes temporarily misled diagnosis and were caught by cross-checks:
   - for `eta` sweep, `gain_ro` was multiplied into numerator and squared into denominator (`~1/gain_ro` step blowup) causing `d.clamp` saturation at ±2 so all `eta` values produced identical saturated results;
   - a hand-rolled ridge diagnostic failed on *synthetic obvious XOR* (0.49), revealing it could not be trusted as a representation test. A corrected ridge diagnostic with synthetic sanity check (`1.0`) was used from then on. Also fixed process noise: `code_version()` ran `git status` without `stdout=subprocess.PIPE` leaking porcelain lines into stdout; fixed.
3. **Trap 3 — Odd symmetry of `tanh` with bipolar inputs (the fundamental mathematical blocker):**
   - Measured single-neuron correlations and linear decoding: delayed `u1` bit was **100% decodable** from reservoir states at 1 and 2 symbols lag (`1.0` accuracy), target task formula matched bits (`0/3184` mismatches), yet ridge regression on target gave **0.50** on all-neuron and synaptic features.
   - Cause: `tanh` is an **odd** function. With bipolar inputs `u ∈ {-1,+1}` and near-zero biases, every neuron computes an odd function of `(u1, u2)`, whose Walsh expansion has **zero `u1*u2` coefficient**. XOR target is an **even** function of inputs, so linear readout on near-odd reservoir features is provably at chance — even though linear memory of `u1` is perfect.
   - Fix: unipolar `{0, 1}` input encoding + heterogeneous per-cell bias thresholds (`input_bias` scalar component ~ `N(0, 0.5)`) + distributed sensory receptive field `x_i^t` (random per-cell receptive weights per input stream, allowing neurons to mix both channels nonlinearly; PRD §8.3 explicitly defines per-cell sensory input `x_i^t`). After this fix, a ridge diagnostic on **synaptic inputs into output ports alone** decoded delayed XOR at **0.98–0.99 held-out accuracy**.

**Final M3 design and measured result on `BrainRuntime` (CPU, N=600, 4000 steps, 5 seeds 1..5, structural rewiring ON during learning):**
- Local RLS readout on output-port synapses (`rls_alpha=0.999`, `plasticity_interval=2`, local covariance `[J, max_in+1, max_in+1]` with `J` = number of output port neurons — never N x N; `P` row reset on incoming-edge-set change), three-factor trace rule on non-output synapses, unipolar field input.
- Measured results:
  - Online final accuracy: `[0.783, 0.782, 0.826, 0.840, 0.832]` -> **mean 0.813 ± 0.025**.
  - **Frozen clone held-out evaluation** (plasticity off, fresh random seed `5000+seed`): `[0.820, 0.732, 0.884, 0.901, 0.815]` -> **mean 0.830 ± 0.060**. Frozen > online confirms stored synaptic skill, not tracking artifact.
  - No-learning control (plasticity off, structural off): mean **0.538 ± 0.066** (chance-level vicinity).
  - Episodic-reset control: mean **0.815 ± 0.020** — statistically indistinguishable from learning ON for `delayed_xor`, which is expected because `delay=1` symbol memory does not span 400-step episodes. Reported honestly rather than cherry-picked; episodic-reset control runs cleanly and logs its resets.
  - Canonical state never reset between environmental episodes (verified by test).

## 2026-12-23 — FastAPI/WebSocket service and Three.js viewer

- Added `server.py` (FastAPI REST + WebSocket `/ws`, background `SimulationService` thread calling `simulation_tick_wall_clock`, threadpool offloading for all slow commands/checkpoints/snapshots/evaluations, single writer task per WS client, static viewer serving, CORS for local dev). Added `/api/geometry_edges` for geometric graph debugging overlay.
- Added full browser viewer in `viewer/` (TypeScript strict + Three.js + Vite). All controls from PRD §5.1–5.4 wired to public API/commands: region/activity/alpha/alive coloring, point size, synapse display & color modes (pos/neg, new vs existing, |w|), geometric debug layer, aggregate bundles, region labels, degree/weight/activity/region/src/dst filters and max-edge sampling, clipping plane (axis/direction/offset), region isolation (shift-click isolates one region), plasticity/structural/online-learning toggles, stimulation controls, task selection with params, live accuracy-vs-chance chart, snapshots and frozen-clone evaluation / retention probes, lesion controls with live sphere preview and two-click confirmation, lesion recovery cards separating anatomical from functional recovery, checkpoint save/resume, full cell inspector (hidden channel bars, activity trace, geometric neighbours, top in/out synapses, eligibility/resources, recent synapse events, clickable neighbours), pathway inspector (upstream/downstream/both buttons, Shift+Click target between-paths under strongest/length/hops metrics, per-path isolation on click), regions & health tab (regional activity bars, connectivity stats, clickable region-pair matrix heatmap filtering edges, budgets, health timings), filterable event timeline with type chips & text filter & click-to-select-cell.
- Found and fixed real issues through headless-Chrome CDP testing (`scripts/verify_viewer_e2e.py`):
  - `setPoints` called with `nAlloc=0` before first snapshot crashed frame 1 and halted RAF loop -> preallocate point buffers at 4096 and guard 0, plus self-healing `try/finally` RAF loop that still `console.error`s.
  - Wall-clock debt backlog caused ~1s `rt.lock` holds starving HTTP -> fractional-only accumulator and <=15ms / <=16-step slices; event loop never acquires `rt.lock` (`docs/DESIGN_DECISIONS.md` D15).
  - WS task cancellation on client disconnect (`asyncio.gather` CancelledError) -> `FIRST_COMPLETED` supervision + cancel sibling + `gather(return_exceptions=True)` + `ws.close()`.
  - Lesion connectivity cache cached missing keys as `None` before first tracker update -> seed `_cur_keys_cache` at lesion creation, only copy present keys; viewer uses null-safe `fmt()`.
  - RLS incoming edge sort cached by target tensor reference (skips per-tick `torch.sort` of 30k edges); `large_weight_change_threshold` default 0.15; `hidden_drive_gain` default 0 to preserve exact-zero quiescence tests; diverse per-channel `input_bias`.
- Final verification on this machine:
  - `pytest tests/ -q`: **48 passed** on CPU (includes server REST/WS/live-worker tests and core-no-FastAPI subprocess check).
  - `cd viewer && npm run build` (strict `tsc --noEmit` + `vite build`): passes.
  - `.venv/bin/python scripts/verify_viewer_e2e.py` against live uvicorn + headless Chrome SwiftShader: **15/15 checks passed**, zero uncaught JS exceptions, zero `console.error` messages; screenshots visually inspected.
