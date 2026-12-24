# Design Decisions and PRD Interpretations

Per the user's instruction: small design choices or places where a literal reading is ambiguous or unworkable are resolved as documented design decisions and implementation continues. Only a genuinely huge change would halt work. (None encountered so far.)

## D0. Scope and milestone stopping point

- PRD §18 item 12 says "Stop for review before adding neural activity and rewiring", while milestone list §15 defines M0..M6 and M7+ explicitly "require separate requirements derived from earlier results".
- **Decision:** The user explicitly instructed to continue building past initial review ("if all is good then continue building ... go ahead"). Treat that as the reviewer's go-ahead: implement M0 through M6 in dependency order, verify each milestone's acceptance criteria, and stop after M6. Do not build M7 (adaptive halting policy, public prompting, distributed compute, 3D Lenia) since the PRD defers those to separate derived requirements.

## D1. Coordinate frame and default brain-shaped scaffold

- Coordinates are continuous metres-like arbitrary units in a bounded volume: `x` = left/right, `y` = anterior/posterior (+y frontal), `z` = dorsal/ventral (+z up).
- Default outer volume is a union of four axis-aligned ellipsoids (two cerebral hemispheres with slight midline overlap for graph connectivity, cerebellum, brainstem). It is a coarse scaffold only (PRD §2.5); no anatomical or cognitive claim is made.
- Ten coarse regions (`frontal_l/r`, `parietal_l/r`, `temporal_l/r`, `occipital_l/r`, `cerebellum`, `brainstem`) are assigned by minimum normalized squared distance to region prototype ellipsoids. This partitions the whole outer volume deterministically without gaps.

## D2. Representation of cells and stable identifiers

- `CellState` tensors are allocated at capacity `max_cells` with `n_allocated` ever-born slots. A cell's slot index IS its lifetime `id` and is never reused (even after cell death/apoptosis), satisfying "Stable lifetime identifier".
- Fixed mode allocates all `num_cells` immediately and freezes `n_allocated` and positions. Grown mode starts with `seed_cells` allocated and allocates new slots on division up to `max_cells`.
- Two flags distinguish states: `alive` (participating cell exists) and `lesioned` (death caused by explicit lesion vs. apoptosis or never-born). `alpha` is participation in [0, 1] and is 0 for non-alive cells.

## D3. Two distinct sparse graphs and synapse invariants

- Geometric graph: undirected-in-construction (queried for both directions) radius neighbours among alive cells, bounded by `max_geometric_neighbors` nearest per cell. Used for local sensing, development crowding/morphogens, and optional geometric hidden-state messages. Never automatically synapses.
- Synaptic graph: compact directed COO arrays (`source`, `target`, `weight`, ...) storing ONLY live edges; structural edits produce new compacted tensors (out-of-place), which keeps the fast activity loop branch-free and autograd-safe.
- Synapse invariants (asserted in `OrganismState.validate`): no self-loops, at most one directed edge per ordered `(source, target)` pair, endpoints alive and allocated, per-cell in/out degree caps, total synapse cap, finite weights. All adjacency/degree computations use `bincount`, `index_add_`, or sparse CSR — never dense N x N matrices.

## D4. RNG ownership and device determinism

- All randomness flows through a dedicated `RngBundle` (Python `random.Random`, NumPy `Generator`, CPU `torch.Generator`). No process-global RNG state is read or written, so checkpoint save/load restores exact randomness and snapshot evaluation clones never perturb canonical randomness.
- Torch random draws are generated on CPU and moved to the target device, making sampled values identical across CPU/CUDA/MPS for the same seed.
- On CPU, edges are stored in canonical `(source, target)` sorted order and `index_add_` is deterministic. On CUDA/MPS, floating-point `index_add_` uses atomics whose rounding order can vary run-to-run; per PRD §0.8 all correctness tests run on CPU.

## D5. Out-of-place updates in the fast loop

- Fast-step updates assign new tensors (`x = ...`) instead of in-place `_` mutations on state tensors. This guarantees compatibility with truncated backpropagation through time (TBPTT) windows without autograd version-counter errors and keeps snapshot/delta views consistent.

## D6. Event timeline vs. complete structural observability

- At scale a single structural tick can create/prune thousands of synapses. Flooding the timeline with one event per edge makes filtering unusable and grows queues without bound.
- **Decision:** the timeline receives one summary event per (event type, cause) batch containing lifetime `step`, `cause` (exact pruning/creation reason), exact `count`, and a bounded sample of affected IDs/edges (up to 64 pairs). Complete created/pruned edge lists (up to a documented per-delta cap with an explicit `truncated` flag) stream in viewer deltas, and cumulative per-cause counters never drop information. Every event carries `seq`, `step`, `type`, `cause`, `ids`, `values`.

## D7. Plasticity toggles: exact scope of frozen vs. updated quantities

- `plasticity.enabled` (and runtime `set_plasticity` toggle) controls **weight changes** and **eligibility trace updates**. When False, `weight` and `eligibility` remain bit-identical. Pure bookkeeping (`synapse.age`, `synapse.last_active`, cell `age`) continues so inactivity bookkeeping stays meaningful.
- `structural.enabled` (and `set_structural_plasticity` toggle) controls **synapse creation, synapse pruning, and `structural_strength` updates**. When False, the exact edge list (sources, targets, order) and `structural_strength` remain unchanged, and weights can still change via plasticity (independent toggles).
- Explicit `apply_lesion` is an external experimental intervention and always takes effect immediately regardless of plasticity/structural toggles, pruning incident synapses with cause `prune_lesion` / `prune_lesion_cut`.

## D8. Credit assignment: local three-factor synaptic plasticity and optional online TBPTT

- Default online learning is **local three-factor synaptic plasticity**: per-synapse eligibility trace `e` updated every fast step as `e <- gamma_e * e + (1 - gamma_e) * trace_instant`, and weight updates every `plasticity_interval` steps: `w <- clamp(w + lr * e * M_target - decay * w, w_min, w_max)` followed by per-postsynaptic L1 norm cap (`max_in_weight_sum`).
- `M_target` is a per-neuron modulatory signal supplied by the environment: signed error `(target - output) * feedback_gain` at output port cells (local error-descent credit assignment at output synapses — sign matches gradient descent on MSE through tanh-bounded activations), plus optional fixed random feedback-alignment projection onto non-port internal neurons (`feedback_alignment_scale`) and optional global reward neuromodulation (`global_reward_gain`).
- `trace_form`: `"pre"` uses presynaptic activity `a_pre = activation * alpha` (classic delta/three-factor pairing with postsynaptic modulator `M`); `"pre_post"` uses `a_pre * a_post` (Hebbian covariance trace for global reward modulation).
- Optional **online TBPTT** (`learner.enabled`, default False) updates shared `NCARule` parameters with Adam on detached TBPTT windows of `tbptt_steps` fast steps, gradient clipping, and L2 retention regularization toward an EMA parameter anchor. Loss comes only from differentiable task `loss_tensor` on `loss_active` steps.
  - Windows are force-flushed (backward + optimizer step + detach) before any topology-changing operation (structural rewiring, development, lesion) and before checkpoint serialization, so checkpoints never contain partial autograd graphs and checkpoint save/resume continues identically.
  - Detaching always preserves tensor values exactly. Non-finite loss or gradient norm skips the optimizer step and emits a `numerical_warning` event; checkpoints are never auto-restored.

## D9. Lesions and recovery definitions

- `target="cells", kind="ablate"`: sets `alive=False, alpha=0, activation=0, hidden=0, lesioned=True` on selected cells and removes all incident synapses. Slot IDs and positions are preserved (never reused).
- `target="cells", kind="silence"`: keeps `alive=True` (anatomical cell remains) but sets `lesioned=True` and pins `alpha=0` permanently (`ActivityEngine` forces `alpha=0` for `lesioned` cells, so presynaptic transmission `alpha * activation` is zero). Synapses remain in place.
- `target="synapses"`: removes selected edges (`sphere` by edge midpoint, `region` touching region, `between` region pair, `random`).
- Recovery metrics (`LesionTracker`) report **anatomical** changes (cell regrowth — zero in mature default since no cell birth unless `regeneration_enabled`; synaptic regrowth / reconnection of original lost edges; net synapse change) **separately** from **functional** recovery (immediate deficit over `deficit_window_steps` post-lesion, current deficit, sustained recovery time where rolling accuracy reaches `max(chance_level, pre_accuracy * recovery_fraction)` for `sustain_steps` continuously).
- Checkpoints are never auto-restored on deficit or divergence; `halt_on_nonfinite` pauses the run and logs `numerical_warning` instead.

## D10. Developmental mode (Mode B) bounded positioning and regional quotas

- In grown mode `development_signal[:, 0:3]` stores each cell's developmental target position inside the outer volume (channels `3:` store morphogen features). `development_channels >= 3` is validated for grown mode.
- Two naive growth rules failed empirically during testing and were replaced (documented in `IMPLEMENTATION_LOG.md`):
  1. Division with parent current-region quota caps and no migration clumped into a central ball: core regions filled quota before wavefront reached temporal/occipital/cerebellum/brainstem, and parent-region gating then blocked all further division.
  2. Pure in-place division with local crowding caps jammed the core before global target was reached.
- Final rule (per PRD §10.2 "division, death, signalling, and bounded positioning"):
  - **Bounded positioning (migration) during development only:** each dev tick a cell moves at most `max_migration_step` toward its target position (bounded inside `BrainVolume` via containment check). Region labels follow position. Mature positions are frozen.
  - **Division:** permitted when alive, `age >= min_division_age_steps`, `resources >= division_resource_cost` (replenished each tick), local crowding within `crowding_radius` below `max_local_density`, and global alive count below `target_cells` (and `n_allocated` below `max_cells`).
  - **Daughter target:** sampled inside an under-filled region (`r_goal` drawn from regional deficit probabilities over expected regional shares inside the outer volume) with target spacing; daughter birth position is near parent inside volume. Daughters then migrate toward their target, colonizing all regions without external placement scripts.
  - **Birth wiring:** reciprocal parent-daughter synapses and local neighbour synapses are added via `add_specific_synapses` under all degree/synapse/wiring budgets and duplicate/self-loop checks, so the mature organism inherits a wired synaptic graph continuously with zero reinitialization.
  - **Maturation:** when `lifetime_step >= min_development_steps`, alive count >= `maturation_target_fraction * target_cells`, and every region has >= `min_region_count` alive cells, `phase` becomes `"mature"` and positions/cell count freeze. Lifetime step, weights, hidden states, and existing synapses continue unchanged.

## D11. Background process suspension on this machine

- Foreground runs consistently complete in seconds; detached/background processes on this macOS host experienced long wall-time suspensions (likely App Nap / power management). Long benchmarks and experiments are run as foreground commands with explicit timeouts, and wall times are measured with `time.perf_counter()` inside the process (not tool wall time) for accurate performance reporting.

## D12. Output readout and local RLS readout learning (M3)

- Two readout modes (`task.readout_mode`): `"synaptic_potential"` (default) and `"activation"`. In `"synaptic_potential"`, output channel `o` is the mean over its ALIVE output port cells of linear synaptic membrane current `I_syn_j = synaptic_gain * in_degree_scale * sum_{i->j} w_ij a_i` plus a per-port readout bias `rls_bias[j]` when RLS is initialized. Reading synaptic current at output ports is standard membrane-potential readout and is linear in synapse weights `w_ij` over actual synaptic edges (signals still travel ONLY over defined synapses; cells without synapses into output ports contribute zero).
- **RLS local readout plasticity** on synapses whose target is an output port cell:
  - Each output port neuron `j` learns to map its own incoming presynaptic features `scale * a_pre` (from its actual incoming synapses, padded to `max_in_degree`) plus a bias coordinate to its channel's target `target_o`. Since each neuron learns `target_o`, their group mean also predicts `target_o`.
  - Local covariance `P_j` has shape `(max_in_degree + 1)^2` per output neuron (stored batched as `[J, D, D]` where `J = num_output_channels * ports_per_channel`, e.g. `8*65*65` — small per-neuron local state, never a node-by-node `N x N` matrix). Update uses standard RLS gain `P x / (alpha + x^T P x)` with forgetting factor `rls_alpha` (default 0.999) and clamped per-step deltas (`max_weight_delta=0.5`), weight bounds (`[-4, 4]`).
  - On structural rewiring: incoming edge index lists per output neuron are recomputed vectorized via `searchsorted`; for any output neuron whose incoming edge set changed, its row `P_j` is reset to `rls_prior_p * I` so the recursive estimator adapts cleanly to the new synaptic input set.
  - RLS updates are gated by `loss_active` and `plasticity_enabled`. When disabled (`set_plasticity False` or `readout_rls_enabled False`), output synapse weights and RLS state remain frozen.
  - Non-output synapses use the three-factor trace rule (`lr * eligibility * modulator - decay * weight`) on disjoint edges, so the two rules never modify the same synapse. Default `feedback_alignment_scale = 0.0` keeps reservoir dynamics stationary while readout learns (set > 0 to enable internal feedback-alignment three-factor learning too).
  - Full RLS state (`rls_P`, `rls_bias`, `rls_edge_ids`, port layout) is serialized in checkpoints and restored exactly; reset on `select_task` (new task has new port semantics).

## D13. Why unipolar field sensory input for delayed XOR (symmetry breaking)

- With bipolar `{-1,+1}` sensory inputs and near-zero biases, zero-bias `tanh` recurrent networks produce odd functions of inputs, which are mathematically orthogonal to the even XOR product target under linear readout (verified empirically: 100% linear decoding of delayed `u1`, 50% decoding of XOR target even with ridge regression).
- Encoding input bits as unipolar `{0, 1}` breaks odd symmetry and per-cell heterogeneous `input_bias` thresholds provide diverse `tanh` operating points.
- For `delayed_xor`, sensory input is delivered as a **per-cell sensory receptive field** `x_i^t` in sensory channels 0 and 1 with fixed random per-cell receptive weights `R[i, ch]` (`field_mean=0.3`, `field_spread=0.7`, scaled by `sensory_amplitude=1.0`), masked by `alive`. This follows PRD §8.3 (`F_theta(h_i, m_i^S, m_i^N, x_i^t, r_i)` where `x_i^t` is cell-specific sensory input) and is distinct from synaptic connectivity (it is environment input, not synaptic signalling). `task.params.input_mode = "ports"` selects localized bipolar port-only delivery as an ablation option.

## D14. Viewer architecture and runtime/viewer responsiveness

- Browser 3D viewer lives in `viewer/` (Vite + TypeScript + Three.js, no other runtime libraries). Core Python modules never import `server.py`, FastAPI, or viewer code (verified by subprocess test).
- Streams (PRD §12.1):
  - Full `snapshot` messages on connect, on request, on `state_epoch` change (checkpoint resume) or `geometry_version` change (positions/alive membership changes): positions, region ids, alive, alpha, activation, metrics, recent metrics history, bounded events, initial edge sample, region centroids. Hidden channels are NEVER sent in snapshots or per-frame deltas — they are fetched per selected cell via `cell_details` (`/api/cell/{id}` or `request_cell_details` command).
  - Compact `delta` messages at up to ~15 Hz (and heartbeat >= 1 Hz when paused): lifetime step, running/speed/toggle flags, activation & alpha arrays rounded to 3-4 decimals, latest metrics, at most one new metrics-history point, new events since client's cursor, and exact new/pruned edge pairs since last delta (up to 20,000 per delta with explicit `truncated` booleans). Client tracks its own `last_seq`; if `events_truncated` is true it catches up via `GET /api/events?since_seq=...` so client-side cursor never skips unseen events.
  - Filtered edge lists are fetched by the client from `GET /api/synapses` with its view-local filters (`max_edges` stride-sampled deterministically, visible `region_ids`, `src_region`, `dst_region`, `min_abs_weight`, `min_activity`, `min_degree`). Debounced/throttled client refresh on `synapses_revision` changes and UI filter changes (with in-flight coalescing so stale responses never overwrite newer filters). `birth_step` returned per edge lets viewer color new synapses continuously between fetches; pruned pairs from deltas render as fading magenta ghost lines until `expiry` step.
- Rendering layers (`Scene3D`): custom `ShaderMaterial` `Points` (per-vertex color/size/alpha/highlight-ring, uniform clipping plane `discard`) rendered above faint additive-blended synapse `LineSegments`; separate `LineSegments` layers for synapses, pruned ghosts, geometric debug graph, aggregate region bundles, and pathway highlights; canvas-texture `Sprite` region labels; wireframe lesion sphere preview; screen-space nearest-visible-point picking (18px radius, <5px drag threshold to distinguish click from orbit).
- Viewer FPS measured locally in `requestAnimationFrame` and reported to server every 2s via `report_viewer_metrics` so server metrics include viewer FPS. Render loop body wrapped in `try/catch/finally` that always schedules the next frame and logs `console.error` on failure.

## D15. Bounded wall-clock lock slices (responsiveness bug fixed after E2E caught it)

- E2E browser testing initially showed multi-second HTTP stalls and static step labels while simulation ran near throttled speed. Root cause was NOT GPU or WebSocket throughput:
  1. `simulation_tick_wall_clock` allowed up to 256 steps per batch and retained whole-step backlog up to `speed_steps_per_sec` (~250 steps = ~1s) between calls. Near compute capacity the worker repeatedly held `rt.lock` for ~1s bursts and re-acquired it within 4ms, starving API threads.
  2. `/api/status` and part of WS `sender` acquired `rt.lock` directly on the asyncio event loop thread.
- Fix: carry ONLY fractional sub-step remainder (`< 1` step); clamp wall credit per slice to 50ms; hold `rt.lock` for at most 16 steps OR 15ms compute per slice; all runtime lock reads in HTTP endpoints go through `asyncio.to_thread`; event loop never acquires `rt.lock`.
- Verified by real headless-Chrome CDP E2E (`scripts/verify_viewer_e2e.py`): 15/15 checks pass with zero uncaught JS exceptions and zero console.error messages.

## D16. Hidden channels and symmetry/quiescence notes

- `input_bias` per cell combines a scalar per-cell offset plus per-channel random component (std ~0.35) and small regional bias so hidden channels have distinct targets and do not collapse to identical values.
- `activity.hidden_drive_gain` defaults to `0.0`: tests verify that a cell with zero synaptic input and zero sensory/geom coupling remains exactly quiescent. Non-zero `hidden_drive_gain` is available as a configured ablation, but non-zero values couple baseline bias-driven hidden state into activation. `hidden` channels still evolve via shared `NCARule` every step and drive geometric messages (`geom_hidden_gain`).

## D17. Cross-region projection mask exact rule

- `geometry.projection_weights` is a square coarse `R x R` region matrix (`R` = number of coarse regions, ~10 — never a node-by-node `N x N` matrix). For `r1 != r2`, `projection_weights[r1][r2] == 0.0` is a **hard prohibition** on directed synapses from region `r1` to region `r2`:
  - Enforced during initial scaffold synapse construction (`scaffold.py` `try_add` guard covers both local and long-range initial candidates).
  - Enforced during structural creation (both local and long-range candidate pools filter `forbid_cross_np`) and birth synapses (`add_specific_synapses`).
  - Enforced by structural pruning on any existing forbidden cross-region edge with reason `prune_forbidden_projection` (priority before grace-period criteria, so changing projection constraints mid-lifetime also restores feasibility).
- Diagonal entries `projection_weights[i][i]` control ONLY the **long-range self-region pool weight** (so setting diagonal to 0 disables unnecessary long-range self-projections while local spatial-pool same-region synapses remain allowed). Positive off-diagonal values act as relative sampling weights in the long-range pool; local pool candidates are sampled uniformly among non-forbidden local spatial neighbours.
- Why off-diagonal zero must also block local pool: cells with non-adjacent prototype indices can still be spatial neighbours across Voronoi boundaries, so restricting zeros only to the long-range pool allowed `0 -> 7` forbidden region pairs through spatial local candidates (caught by `test_regions.py`). Documented behaviour now matches the simple invariant: **zero cross-region entry => zero synapses for that directed region pair**.

## D18. Task ports, `NoneTask`, and task switching

- `NoneTask` (task `"none"`) has `channel_arity() == (0, 0)` and allocates **zero** input/output ports, so spontaneous activity mode does not reserve or alter any special cells. Reading outputs yields an empty `[0]` tensor; `NoneTask.compute_feedback` returns `loss_active=False`, zero modulator of shape `[max_cells]`, and `loss_tensor=None` (or detached zero value).
- `select_task` replaces the environment and allocates fresh ports on the current alive population (needed for grown mode where initial seed cells are few and localized: use `task: none` during growth and `select_task` after maturation — see `configs/grown_scaffold.yaml` and M5 experiments). It resets `PlasticityEngine` RLS layout (`reset_rls_state`) and cached `_last_outputs` because the new task's port semantics differ. It never touches cell states, positions, weights, synapses, RNG of organism, or `lifetime_step` (tested in `test_regions.py`).
- Fixed PyTorch 0-length broadcasting trap in `_stage_read_outputs`: `torch.where(cond, a_shape_1, zeros_like(old_outputs_shape_0))` broadcasts `[1]` against `[0]` to `[0]`. Now uses `torch.zeros_like(denom)` (current channel count shape) and clears cached output tensors on `select_task`.
- Every task's `FeedbackPackage.modulator` must have shape `[max_cells]`; fixed `SourceLocalizationTask` and `SequenceRecallTask` non-loss-active branches that previously returned channel-shaped zeros and added a runtime assertion (`fb.modulator.shape[0] == cells.max_cells`). All shipped tasks also return detached `targets` on `loss_active` steps (used by local RLS readout).

## D19. Script naming avoids stdlib shadowing

- PRD §16 suggests `scripts/profile.py` ("Suggested repository structure"). Running any script inside `scripts/` puts `scripts/` at `sys.path[0]`, so a file named `profile.py` shadows Python's standard library `profile` module when `torch.optim` -> `torch._dynamo` -> `cProfile` imports `profile`, crashing scripts.
- Named the profiling script **`scripts/profile_runtime.py`** instead (invoked directly or via `ncalive-brain profile` / `python scripts/run.py profile`). Documented deviation from PRD's *suggested* layout; all core package filenames match PRD §16.

## D20. Evaluation protocol for avoiding online tracking illusions and baseline variance

- **Frozen random readout variance:** in a fixed-weight reservoir, an untrained random weight vector `w` has a fixed inner product with the XOR feature direction. That produces organism-level variance across random initializations (`no_learning` frozen random weights measured over 10 seeds on fixed probe seed 777: **mean 0.526, std 0.100, min 0.374, max 0.664** — far wider spread per stream than binomial SE 0.017, because `w` is fixed across the stream). Consequently:
  - Single/few-seed `no_learning` values must never be compared against a single `learning` number as proof of learning.
  - We report **multi-seed mean ± std** AND **paired same-seed comparisons** (same initial weights with learning ON vs frozen OFF) on a **fixed common held-out probe stream** (`evaluate_snapshot(seed=777)`) plus per-seed random held-out streams.
- **Frozen-clone probes:** all learning and lesion-recovery functional curves in `run_experiments.py` are measured by cloning at probe time and running with plasticity/rewiring/learner disabled, so weights cannot adapt during the probe measurement itself. For M4 we also report the built-in online `LesionTracker` summary fields alongside frozen-probe metrics and label them distinctly.
- **Anatomical regrowth vs functional recovery:** `LesionTracker` separates:
  - anatomical cell regrowth (net alive cell gain over immediate post-lesion count; 0 in mature mode with `regeneration_enabled=False`),
  - net and gross synaptic regrowth (net synapse count change since immediately after lesion; gross structural synapses created since lesion),
  - exact lost edge identity reformation (`original_lost_edges_reformed / lost_synapses` — often ~0, showing functional compensation uses different edges),
  - Jaccard similarity of current edge set with pre-lesion edge set,
  - functional deficit and recovery times (online tracker sustained rolling accuracy; plus in experiments probe-based sustained recovery on frozen held-out probes with independent seed cross-check).

## D21. Unified microcircuit engine track: state/interface unification, not mechanism emergence

- New engine track `ncalive_brain/microcircuit/` (`MicrocircuitRuntime`, `engine_kind = "microcircuit"`) runs alongside untouched legacy `BrainRuntime` (M0–M6 control/fallback).
- It is a **conductance-based spiking graph NCA with mechanistic inductive biases**: state unification (named + latent channels in `cell_ch`, `edge_ch`) and local update interface unification (`LocalRuleInterface`) are adopted. Cell vs edge head weight sharing (one MLP trunk vs separate small networks) is an empirical choice, not dogma. Conservation, driving-force physics, Mg2+ block, receptor decays, Dale's law, and causal delays stay fixed plant physics outside `f_theta`.
- Mechanisms taught by a mechanistic teacher (distillation) or hand-coded are **not** emergent discoveries. Canonical label for A/B/C: *"distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization."*
- Full contract in `docs/UNIFIED_MICROCIRCUIT.md` and root `AGENTS.md`. North star sentence recorded verbatim in `README.md`, `docs/UNIFIED_MICROCIRCUIT.md`, and `AGENTS.md`. Each scientific contribution is documented on its own terms (no forced single-paper packaging).

## D22. Orthogonal rule origins A/B/C/E and frozen `f_theta` claim ceiling

- Four rule origins behind one `LocalRuleInterface`: **A** mechanistic local plasticity; **B** distilled from A transitions (`distilled_from_teacher`); **C** hybrid fixed-mechanistic base + learned local residual (`hybrid_residual`); **E** meta-learned local plasticity trained only on high-level functional objectives (`meta_learned_functional_objective`).
- B (or C) is adopted over A only on measured benefits (closed-loop drift, generalization to unseen drive/perturbations, differentiability-enabled calibration, or wall-time speed); never assumed superior for being more NCA-like.
- Offline Stages/meta-training end with **`f_theta` frozen during organism life**: a meta-learned plastic organism whose genetically encoded cellular machinery is fixed while synapses and physiological/latent state learn locally during life via forward passes. No runtime backprop/RLS/decoder writes into synapses. External decoders run only on frozen clones.
- This is a separate engine-track claim ceiling from legacy NCAlive's lifelong rule-change ideal; documented explicitly in README and manifests.

## D23. Strict E diets, latent time-constant priors, and anti-rescue rule

- `E-strict` edge inputs restricted to: instantaneous delayed `pre_spike` (arrival at synapse at tick `t`), instantaneous `post_spike` at tick `t`, current `s_*`, unlabelled latent channels `e_lat_0..e_lat_{K-1}`, and generic environmental modulator `M_env` (never named `DA`). No `pre_rate`, `post_rate`, `pre_trace`, `elig`, `tag`, or `post_v`. `E-strict` state contains **no** channel named `elig`.
- `E-assisted` adds explicitly listed filtered groups (`pre_rate`, `post_rate`, etc.) via `InputDiet`; tests credit assignment given filtered observations, not temporal memory from a memoryless interface.
- `latent_tau_prior` in `{"log_spaced", "uniform_tau", "random_loguniform"}` with `learn_log_tau` flag so time-constant prior ablations isolate filter-bank inductive bias. Claim wording: *"the network discovered how to use generic multiscale latent state for credit assignment"* — never *"temporal memory emerged without temporal inductive bias"*. Offline BPTT truncation horizon is always reported alongside results (emergence claim is about the frozen local rule's runtime behaviour from instantaneous inputs, not about BPTT lacking temporal credit).
- **Anti-rescue rule (enforced in AGENTS.md):** failing `E-strict` is never rescued by adding traces, rates, `elig`, teacher targets, or named modulator mechanisms; such variants are reported as new `E-assisted` arms. Bounded diagnostic budget (`<= 20` short logged runs varying objective scales, reward pulse parameters, `K_latent`, plasticity interval, BPTT horizon) after which negative results are reported honestly.

## D24. Exact event-driven lazy decay semantics and non-O(E) proof by counters

- Lazy edge channels have decomposition `z_k(t) = exp(-(t - t_last)*dt_ms/tau_k) * z_k(t_last) + sum of event-time impulses`. Freezing `tau_k` alone is insufficient; arbitrary continuous learned residuals on lazy channels are structurally disallowed. All learned changes are discrete impulses applied at touch events.
- Edge arrays sorted by `(delay_ticks, src)` into `group_offsets[L, N+1]` CSR so delay-bucket `d` arrivals from source `s` are contiguous slices directly in `edge_ch` (zero permutation indirection). Incoming `dst` CSR rebuilt only on `synapses_revision` bump.
- Touch set = union of (1) delayed pre-spike arrivals from ring buffer via slice-range gather, (2) incoming edges of cells spiking at `t`, (3) on `plasticity_interval_ticks` boundaries, incoming edges of cells with `|M_local| > eps` (or active `M_env` condition per diet) so brief reward pulses reach stored traces. Deduplicated via `torch.unique` on candidate indices (no dense `[E]` boolean work in hot path).
- Reference dense simulator executes identical `eids` touch sets and impulses, decaying all edges every tick. Equivalence tested `< 1e-12` (float64) / `< 1e-5` (float32). Bitwise-exact checkpoint resume claimed and tested for the **same lazy runtime** on CPU (`edge_ch` and `edge_last_t` saved unmaterialized).
- Complexity proven by deterministic counters (`edge_rows_materialized`, `edge_head_rows_evaluated`, `dense_all_edge_passes == 0` in normal `step()`) and an AST/source audit test banning per-tick full-`E` decay/arange in hot path, rather than flaky wall-clock thresholds.
- `scale_latent_decay(factor=gamma)` multiplies `tau_k` by `gamma` (`tau_new = gamma * tau_old`, so `gamma < 1` decays faster), materializing affected rows to tick `t` under **old** `tau` first (non-retroactive), then updating `tau_factor`. Offline BPTT uses differentiable dense in-window decay for `dL/d(log_tau_k)` and matches frozen lazy execution at fixed `tau` (`< 1e-5`).

## D25. Two orthogonal ablation mechanisms, frozen-clone interventions, and pre-registration

- Input-group masks (`InputDiet`) shield masked groups from edge/cell heads; noninterference unit-tested by perturbing masked source tensors and asserting identical outputs.
- State interventions (`scramble_channel` with `zero|permute|reset_to_init`, `scale_latent_decay`, `zero_modulator`, `delay_reward`) execute only on branch clones, emit `EventBus` events, and run paired against unperturbed clones (same branch state and subsequent stimulus seed) **and** control ablations of other latent channels. Lazy target channels are materialized to current tick before scrambling.
- `scale_latent_decay` tests pre-register predicted direction and approximate `Delta_50` shift (from measured `tau_emp`) in a SHA-256 hashed / committed JSON **before** running the intervention sweep.

## D26. Three-level failure ladder, frozen-clone evaluation protocol, and staged convergence

- Mandatory ladder before interpreting E failure: **L0** non-local ridge oracle decodes target on frozen clone held-out streams (decoder validated on synthetic signal first; no `sklearn` dependency — closed-form ridge in numpy/torch) -> **L1** mechanistic A learns locally through same synapses/modulator with frozen-clone held-out gain over paired `plasticity=False` across >=5 seeds -> **L2** `E-strict`.
- D1 mandatory controls on paired initial weights and frozen `f_theta`: `E-strict`, `E-assisted`, `E-noLatent` (`K_latent=0`), shuffled/time-permuted `M_env` (same marginal reward rate, broken contingency), `no_learning` (`plasticity_enabled=False`), and mechanistic `A`. Held-out stimulus/reward seeds + common probe seed `777`. Both internal behavioural readout and external frozen-clone ridge observer reported (never conflated).
- D2 causal battery: blind per-channel lag coincidence decoding vs autocorrelation-preserving circular-shift nulls, empirical impulse-response `tau_emp` with fit quality (`R^2`) reported, scramble selectivity `S_sel = L_delay - L_imm` vs control channels, pre-registered `scale_latent_decay` shift of `Delta_50`, `M_env` delay/block timing tests, and `latent_tau_prior` ablations. Trace-specific metrics only interpreted on arms with above-chance learning.
- D3 staged convergence reported per completed sub-stage (`D3a` seeds >=6–8 first; `D3b` architectures, substrates, zero-shot `N` transfer; `D3c` task families, noise/release stochasticity). Low convergence (e.g. 1/5) labelled verbatim `"low-convergence / anecdotal — weak evidence for constraint-driven generality"`.
- Biological claim ceilings: emergence gives algorithmic-level existence proofs and risky predictions, never molecular or evolutionary-necessity claims. Required phrasing: *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."* Every comparison tagged `comparison_type` (`controlled_perturbation_matched` only with real matched perturbation data; locomotion is `out_of_condition_natural`; model lesions are `in_silico_model_reliance_only`). Manifests carry all mandatory origin/diet/provenance/claim fields.

## D27. Complexity budget, mechanism admission contracts, provenance, equifinality

- Optional Reference mechanisms (STP, GABA_B, DA/ACh/NE fields, K_ext, synaptic tags, spine turnover, structural birth) default `False` and enter defaults only with an entry in `docs/data/mechanism_admissions.json` (`question`, `expected_gain`, `kill_criterion`, `paired_ablation`) and passing paired ablation. Failures marked `rejected` and left off.
- Parameter provenance ledger `docs/data/parameter_provenance.json` tags every parameter `fixed_physics | measured | literature | inferred | free_latent` with source and constraining statistics. Never call calibrated dynamics *"ground-truth cortical dynamics"*.
- Calibration requires >=4–5 independent starts to comparable fit quality (equifinality spread reported alongside fit variance), parameter sensitivity ranking, and held-out stimuli/perturbation evaluation.
- Interneuron classes: non-overlapping `c_PV`, `c_SST`, `c_5HT3aR` (~40/30/30% of IN) plus `vip_expr` co-expression subset of 5HT3aR — never a disjoint PV/SST/VIP bucket. Adult microcircuit plasticity = synapse/spine turnover on fixed soma positions (no adult cortical neurogenesis in microcircuit slices; developmental soma growth stays in legacy track).
- GCaMP forward observation model stays outside brain, mapping spikes/calcium to 30 Hz `dF/F` with indicator kinetics and noise.

## D28. Non-blocking lanes, shared-platform compute discipline, and off-critical-path exclusions

- Three lanes share the instrument but never block each other's scientific gates: **Discovery** (E track starting immediately after G1 on minimal fixed plant, before real-data calibration), **Reference** (mechanism expansion -> circuit stats -> A/B/C -> GCaMP + public real-data calibration -> continual learning/lesions -> API/viewer), and **Developmental theory** (off critical path: perturbation/selection -> developmental/plastic response relationships and scaling laws). Two non-blocking scientific lanes (Discovery and Reference) plus theory track match the mentor review amendment; full convergence matrix never blocks narrowly scoped completed results.
- Meta-training uses batched mini-organisms `[B, N, C]` with shared topology per batch and independent per-element weights/drives/RNG, bounded candidate-set plasticity during BPTT, surrogate spike gradients offline only, and truncated BPTT (~200–400 ms windows). CPU vs MPS is microbenchmarked on the real batched BPTT loop in G0 before choosing training device; `torch.compile` on MPS used only if benchmarked working. Multi-seed CPU jobs use `multiprocessing` workers with `torch.set_num_threads(1)`.
- Fixed-point `Edge` layout and vectorized range gathers keep runtime event-driven updates sparse; topology kept fixed per meta-training batch window.
- Non-goals: distributed volunteer compute, whole-brain native-density ~10^8 synapses on 24 GB RAM, multicompartment cable PDEs, Poiseuille hemodynamics (vascular columns unused), explicit gene-transcription/molecular ODEs (absorbed into phenotype/latent channels labelled appropriately), continuous adult cortical neurogenesis.
- Data access ethics: MICrONS/CAVE attempted only via anonymous/public endpoints (never reading private token files or env secrets); if auth blocks public access, log exact error and use published open-access summary statistics + Allen public data without fabricating raw MICrONS measurements. `data/` added to `.gitignore` before any NWB downloads; `h5py` added to dependencies for NWB reading without forcing `pynwb`/`sklearn`.

### D24 addendum (implementation detail found in G0c): shared per-row `edge_last_t` and bulk interventions

`edge_last_t` is one timestamp per edge row `[B, E]` shared by all `C_edge` channels. Consequently, any explicit whole-row intervention (`scale_latent_decay` or `scramble_channel` on a subset of channels) must first materialize **all channels of each affected row** from its old `edge_last_t` to current tick `t` under **old** `tau` and only then set `edge_last_t = t` and mutate target values / `tau_factor`. Materializing only channel `k` while advancing shared `edge_last_t` would silently drop the decay interval for other lazy channels in that row. Bulk intervention materializations are counted in `explicit_bulk_materializations` (separate from per-tick plasticity `edge_rows_materialized`), occur only on explicit user/clone intervention commands, and run O(affected rows) once — never in normal `step()`.

Dense-vs-lazy equivalence is tested with identical forced event streams and identical `touched_b` masks over thousands of ticks (so chaotic spiking amplification of 1e-16 roundoff never confounds algebraic equivalence), plus a short closed-loop coupled smoke check. Offline BPTT uses out-of-place tensor ops (`torch.cat` columns for `cell_ch`, `index_copy` / `index_copy_` guarded by grad mode) so plant and lazy code never trip autograd version-counter errors.

## D29. Touch-schedule side-channel shielding for modulator inputs

Masking `mod_env` out of edge-head input groups is insufficient if `M_env` still decides *which edges receive impulses at which ticks* via `touched_b` (the timing pattern of weight updates would leak reward information through the touch schedule). Therefore `compute_touch_set` enables `M_env`-driven touches **iff** `"mod_env"` is in `reg.allowed_groups` (`touch_m_env` set from that condition in `MicrocircuitEngine.step_one`). When `mod_env` is masked, touch sets depend only on local pre/post synaptic events and (for local modulator scope) local cell modulator channels — and closed-loop runs differing only in `M_env` produce bitwise-identical edge trajectories (unit-tested both ways).
