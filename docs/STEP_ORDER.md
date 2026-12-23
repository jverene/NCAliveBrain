# Canonical Step Order, Timescales, and Persistence Semantics

PRD §8.5 warns that off-by-one differences in step order can change experimental conclusions. This document specifies the exact order, indexing, and detach behavior implemented in `ncalive_brain/runtime.py` (`BrainRuntime._step_one`, stage names in `STAGE_NAMES`) and tested in `tests/test_runtime.py`, `tests/test_checkpoint.py`, and `tests/test_persistence.py`.

## 1. Lifetime clock indexing

- Initial organism state is at lifetime `step = 0` (`cells.age = 0`, `synapses.age = 0`, `birth_step = 0`).
- At the start of each fast step, `state.lifetime_step` increments by 1 to `s = previous_step + 1`. Every stage of that step, every event emitted during it, every modulo cadence, and all stimulus windows use that `s`.
- `state.lifetime_step` equals the number of completed lifetime steps once the step finishes (and is monotonically increasing over one organism lifetime).
- Pausing (`pause` command or `running=False`) does **not** advance `lifetime_step` and never alters any state tensor. `step(n)` (manual synchronous stepping used in scripts/tests) advances exactly `n` fast steps regardless of `running`.

## 2. Exact ten-stage order (executed every fast step)

`BrainRuntime.stage_observer(stage_name, runtime, s)` (optional callback, used by tests) is invoked immediately after each stage with the exact names below:

1. **`environment_write_sensory`**
   - If `_pending_episode_reset` is set (only when `task.episodic_reset_control=True` AND the previous step's feedback reported `episode_ended`), reset `cells.hidden` and `cells.activation` to zeros and emit `control` event with cause `episodic_reset_control` at step `s`. **Weights, synapses, positions, `alpha`, and `lifetime_step` are never reset by this control.**
   - Call `task.write_inputs(s, cells)` — task draws new input bits/cues at its own symbol boundaries (`task.episode_step % task.period == 0`, using the task's own isolated `task.rng`, never runtime `self.rng`). This produces `SensoryPackage(sensory [max_cells, S_sens], external_drive [max_cells], context)` with this step's target vector in `context["target"]`.
   - Expire external stimuli whose `end_step < s` (`active_stimuli` retains those with `end_step >= s`); sum all stimuli active at `s` (`start_step <= s <= end_step`) into `sensory` (for `kind="sensory"` at channel `channel`) and/or `external_drive` (for `kind="activation"`). Add onto environment's `sensory` and `external_drive`.

2. **`fast_activity_propagate`** (under `torch.enable_grad()` if `online_learning_enabled`, else `torch.no_grad()`)
   - Ensure geometric graph cache matches `state.geometry_version` (rebuild `SpatialIndex` and geometric COO edge list + mean relative-position features only when `geometry_version` changed).
   - Save `pre_act(t-1) = (activation * alpha).detach()` BEFORE updating state — this is the exact presynaptic activity driving this step's synaptic currents and synaptic-potential readout.
   - `ActivityEngine.fast_step` computes:
     - Linear synaptic message `syn_msg = synaptic_gain * in_degree_scale * sum_{j->i} w_{ji} * a_j(t - delay_{ji})` (`a = activation * alpha` participation-gated presynaptic activity; `delay=0` uses `pre_act`, delayed edges read from `delay_buffer` ring of length `max_delay + 1` at slot `(s - delay) % L`).
     - Geometric mean message (factorized linear `phi`): mean of neighbour `hidden` over geometric incoming edges projected by `geom_h_weight`, plus mean `[dx, dy, dz, dist]` projected by `geom_geom_weight` (cached for `geom_interval` steps when `geom_interval > 1`, recomputed fresh every step by default).
     - Shared `NCARule` on `[hidden, activation, geom_msg*geom_hidden_gain, syn_msg, tanh(syn_msg), sensory, region_embedding(region_id), cell_type_embedding(cell_type), development_signal, input_bias]` producing bounded hidden target `tanh(MLP + input_bias)`, alpha logit, and sensory drive (`sensory_to_act` linear layer, initialized identity on channels 0..7).
     - Activation update: leaky convex combination `act_new = (1 - leak)*act + leak*tanh(act_drive)` where `act_drive = syn_msg + sensory_gain*sensory_drive + geom_act_gain*geom_act + input_bias_gain*mean(input_bias) + hidden_drive_gain*hidden_drive + external_drive + noise` (`noise` drawn from `rng.randn` seeded via CPU torch generator when `noise_std > 0`).
     - Hidden update: `hid_new = clamp((1 - hidden_leak)*hid + hidden_leak*(h_target + noise_h), -1, 1)`.
     - Alpha update: moves toward `sigmoid(alpha_logit)` at `alpha_rate`; forced to **0** for non-alive (`~alive`) or `lesioned` cells (`silence` lesions pin `alpha=0` every step, so silenced cells transmit zero).
     - Optional `max_active_cell_updates` budget cap: top-k cells by activity/drive score update; others leak. Optional stochastic `update_prob` mask (drawn from `rng.torch`).
     - Non-alive cells forced `activation=0, hidden=0, alpha=0`. Delay ring buffer slot `s % L` written with detached `act_next * alpha_next` for next steps (ring history detached so autograd windows stay bounded).
   - Cell bookkeeping (always, regardless of plasticity toggle): `age += alive` and `last_active = s` where `|act*alpha| > active_edge_threshold` (out-of-place tensor assignment).
   - Synapse bookkeeping (always, regardless of plasticity toggle): `age += 1` and `last_active = s` where `|pre| > threshold` or `|pre*post| > threshold`.
   - Update `MetricsCollector` EMA activity buffer (`ema = 0.95*ema + 0.05*act`, used for mean-field synchrony metric).

3. **`read_output_ports`**
   - In `readout_mode == "synaptic_potential"` (default): read linear synaptic membrane current `I_syn_j = syn_msg_j` at output port cells plus `rls_bias[j]` when RLS is initialized for the current port layout. For each output channel `o`, average over its **ALIVE** output port cells (if all ports of a channel are ablated/dead, channel output is `0.0`). Because `I_syn` is linear in `w_ij` over incoming synapses and `syn_msg` was computed with `a(t-1)` and current `w(t)` BEFORE stage 5, outputs are a fixed linear function of weights at readout time.
   - In `readout_mode == "activation"`: average `cells.activation` over output ports (ablation mode).
   - Save detached copy `self._last_outputs_detached`.

4. **`environment_feedback`** (under `enable_grad` if online learning enabled else `no_grad`)
   - `task.compute_feedback(s, context, outputs, events)` computes:
     - `loss_value` (MSE between `outputs` and `context["target"]` for supervised tasks; `0` for `none`), `loss_tensor` (differentiable `F.mse_loss(outputs, target)` when `loss_active` else `None`), `correct` (`1` or `0` on `loss_active` steps, `0` otherwise).
     - Local per-cell `modulator [max_cells]` = signed error `feedback_gain * (target - output)` placed at output port cells (internal neurons additionally receive fixed random feedback-alignment projection scaled by `feedback_alignment_scale`, default `0.0`; optional global reward broadcast when `global_reward_gain != 0`). Zero on `not loss_active` steps for all shipped tasks. Runtime asserts `modulator.shape[0] == max_cells`.
     - `errors` (detached `target - output` per channel) and `targets` (detached `target` per channel) when `loss_active`, else `None`.
     - Advances task clock at the END of feedback (`steps_since_start += 1`, `episode_step += 1`); when `episode_step >= episode_length`, `episode_index += 1`, `episode_step = 0`, calls `task.on_episode_end()` (e.g. cue mapping changes in `cue_response`), and emits `task_transition` event with cause `episode_boundary` or `mapping_changed` and `values.brain_state_reset = False`. Note task `write_inputs` at the next step's stage 1 therefore sees the new `episode_step`.
   - Record task sample in `MetricsCollector` ONLY when `fb.loss_active` (warmup and cue-presentation/settle phases do not pollute learning metrics); append to `_new_task_samples` consumed by lesion tracker on metrics ticks.
   - If `fb.episode_ended` and `task.episodic_reset_control=True`, set `_pending_episode_reset=True` (executed at stage 1 of `s+1`).

5. **`weight_plasticity`** (always runs under `no_grad`; body executes only if `plasticity_enabled` AND `s % plasticity_interval == 0`)
   - First update eligibility trace on all edges: `e = gamma_e * e + (1 - gamma_e) * trace` (`gamma_e = eligibility_decay` per plasticity tick; `trace = pre` or `pre*post` per `trace_form`).
   - Output-port synapses vs non-output synapses are **disjoint**:
     - Non-output synapses: three-factor update `delta_int = lr * e * modulator[target] - decay * w` (weight decay `decay` applies only to non-output edges when RLS manages outputs), clamped to `±max_weight_delta`, plus weight update clamped to `[w_min, w_max]`.
     - Output-port synapses when `readout_rls_enabled` and `rls_context` present (i.e. `loss_active` and `targets` non-null): pure local RLS (`_rls_update`) — three-factor delta and weight decay are **zero** on these edges. RLS computes `pred_j = rls_bias[j] + sum_k w_{k,j} * (scale * pre_act[src_k])` (equals `I_syn_j + rls_bias[j]` at stage 3 exactly), local error `target_{channel(j)} - pred_j`, gain `P_j x / (alpha + x^T P_j x)`, clamped `dw` (`±max_weight_delta`), updates `rls_bias` and `P_j` (forgetting factor `rls_alpha`), and writes updated weights. Before computing `P` update, incoming edge lists per output neuron are synced from current topology (cached sort of `target` tensor) and `P_j` is reset to `rls_prior_p * I` for any output neuron whose incoming synapse set changed (structural rewiring or lesion). When `not loss_active` (warmup), output weights are unchanged (RLS skipped, three-factor & decay masked out on output edges).
     - Optional per-postsynaptic L1 homeostatic cap: if `max_in_weight_sum > 0`, scale weights into any target whose `sum |w|` exceeds the cap (computed sparsely via `index_add`, never dense `N x N`). Default `0.0` (off) so RLS converges cleanly.
   - Emit at most one `weight_change` summary event (cause `large_weight_change`) if `max |delta w| >= large_weight_change_threshold` (default 0.15), with exact `count` above threshold and up to 64 sample edges with old/new weights.

6. **`online_parameter_update`**
   - When `online_learning_enabled`: `OnlineLearner.step_window` records `fb.loss_tensor` (if present) and increments `steps_in_window`. On window boundary (`steps_in_window >= learner.tbptt_steps` or `force_flush`): compute `mean_window_loss + retention_lambda * sum ||p - anchor||^2`, `backward()`, compute pre-clip grad norm, skip optimizer step and emit `numerical_warning` (`non_finite_gradient` / `non_finite_loss`) if non-finite, else Adam `step()` with `clip_grad_norm_(grad_clip)` and EMA update of retention anchor (`anchor_decay`). Then **`cells.detach()` and `synapses.detach()`** (preserving exact tensor values) and reset window counters.
   - When disabled: stage still appears in canonical trace (no-op body) and detaches any stale window state if toggled off mid-window.

7. **`structural_rewiring`** (under `no_grad`; executes only if `structural_enabled` AND `s % structural.interval == 0` AND (`phase == "mature"` or `development.structural_during_development`))
   - Flush any partial online learner window first (`_flush_learner_boundary`) so topology edits never cross live autograd graph.
   - Structural engine (`structural.py`):
     a. Update `structural_strength` from co-activity and `|w|` (`ss + ss_grow*drive - ss_decay`, bounded `[0, ss_max]`). Not touched when `structural_enabled=False`.
     b. Disjoint pruning reason assignment in priority order: external masks, `prune_dead_endpoint`, `prune_forbidden_projection` (off-diagonal cross-region `projection_weights == 0` hard bans, applied without grace period), then past `maturity_grace_steps` only: `prune_weak_strength`, `prune_negligible_weight`, `prune_prolonged_inactivity`. If natural prune count exceeds `max_pruned_per_step` (>0), keep lowest-survival candidates and unmark the rest (reason table updated consistently so `sum(pruned_by_reason.values()) == pruned` exactly). Budget enforcement then prunes excess in/out degrees (`prune_degree_budget`), total synapses above `max_synapses` (`prune_synapse_budget`), and total wiring length above `max_total_wiring_length` (`prune_wiring_budget`) by lowest survival. Emit one summary event per reason (`type="synapse_pruning"`, `cause=<reason>`, `step=s`, exact `count`, up to 64 sample `edges`). Accumulate pruned pairs (up to 10,000 in report / 20,000 per viewer delta) for viewer ghost lines.
     c. Creation: if `len(synapses) < max_synapses` and `max_created_per_step > 0`, sample bounded candidate pools (`candidate_pool_size <= max_candidates_per_update`): local pool via `SpatialIndex` radius query within `local_radius`, long-range pool via `projection_weights` (zeros forbidden) over region member lists. Filter self-loops, dead endpoints, degree caps, existing keys (`searchsorted` on sorted existing keys), duplicates, and off-diagonal cross-region forbidden pairs. Score by `|a_pre*a_post| - wiring_length_penalty*dist + selection_temperature*Gumbel` and greedily accept in descending score up to `max_created_per_step` while incrementing `in_deg`/`out_deg` and total wiring length under all budgets. New edges get `birth_step = s`, `last_active = s`, `age = 0`, `weight ~ N(init_weight_mean, init_weight_std)`, `delay` uniform in `[0, max_delay]` if `max_delay > 0`. Concatenate and sort by `(source, target)` keys (canonical CPU deterministic order).
     d. Emit `synapse_creation` summary events by provenance (`create_local_activity` vs `create_long_range_projection`) with counts and sample edges. Update `metrics.cumulative_created`/`pruned`; bump `synapses_revision` and refresh `activity_engine.in_degree_scale` if topology changed.

8. **`development_update`** (under `no_grad`; executes on `s % development.interval == 0` when `phase == "developing"` or `regeneration_enabled`)
   - Flush partial learner window first. Run `DevelopmentEngine.step` (target-position bounded migration during development only, resource replenishment, crowding apoptosis, division up to `target_cells`/`max_cells` with daughter targets in under-filled regions, parent-daughter and local birth synapses via `add_specific_synapses`). Updates `geometry_version` whenever positions/membership change and rebuilds `SpatialIndex` for changed geometry. Bumps `synapses_revision` when edges change. If maturation criteria are met (`lifetime_step >= min_development_steps`, alive >= `maturation_target_fraction * target_cells`, every region >= `min_region_count`), sets `state.phase = "mature"` and emits `phase_transition` (`development_matured`) **without touching lifetime step, positions, weights, hidden states, or existing synapses**; mature positions and count stay frozen thereafter.

9. **`metrics_and_events`** (under `no_grad`)
   - Non-finite check on `activation` and `hidden` every `nonfinite_check_interval` steps (default 1) and step 1: if non-finite values found, increment `nonfinite_events_total`, set `diverged=True`, emit rate-limited `numerical_warning` (`non_finite_state`, with `values.checkpoint_restored = False`), and set `running=False` when `halt_on_nonfinite` (default True). **Never loads or restores a checkpoint.**
   - Activity trace ring buffer write on `s % trace_interval == 0` or `s == 1` (CPU float32 ring of length `trace_length` storing full population activation snapshots at trace cadence; per-cell trace reconstructed chronologically in `cell_details`).
   - On `s % metrics_interval == 0` or `s == 1`: `_refresh_metrics`, append compact point to `metrics.history` (`step`, `loss`, `acc`, `abs_act`, `synapses`, `created`, `pruned`, `alive`).
   - Inside `_refresh_metrics` on structure cadence (`s % structure_metrics_interval == 0` or forced): structure metrics (sparse CSR `connected_components`, degree distributions, wiring lengths, region-pair counts, regional projection strengths, rates) and connectivity Jaccard/regrowth cache per lesion case; lesion tracker scalar updates (`update_from_sample` with `_new_task_samples` delta) run on metrics ticks so window accumulation uses exact new samples and then `_new_task_samples` is cleared.

10. **`emit_deltas_and_checkpoints`**
    - Auto-checkpoint if `checkpoints.auto_interval > 0` and `s % auto_interval == 0` (saves via `save_checkpoint` with auto-rotation keeping `keep_last` files). Viewer deltas are pulled by server WS `sender` tasks outside the step lock (steps never wait on viewer sockets).

### Post-loop behavior of `rt.step(n)`

After running `n` steps synchronously, `rt.step(n)` calls `_refresh_metrics(force_structure=False)` once more so callers reading `rt.metrics.latest` see fresh values at step `s` even when `s` is not a multiple of `metrics_interval`. This second refresh preserves the last non-empty `step_timings_ms` from the actual measured window (never overwrites with an empty dict).

## 3. Pause / start / speed semantics

- `start` sets `running=True` (optional `speed`); `pause` sets `running=False`.
- `speed` is target **simulation steps per second** (`set_speed` or `start.speed`); `0` = unthrottled (as fast as compute allows, still bounded lock slices).
- `simulation_tick_wall_clock()` (called by server `SimulationService` thread):
  - If not `running`, resets timing reference and fractional accumulator and returns `0`.
  - Carries only **fractional sub-step remainder** (`acc - floor(acc)` < 1 step) between calls — never whole-step backlog — and clamps wall-time credit to 50ms per call.
  - Holds `rt.lock` for at most **16 steps or 15ms compute** per slice (unthrottled: up to 16 steps or 15ms, minimum 1 step if called when `running`), then releases lock so HTTP/WebSocket threads can always acquire `rt.lock` within milliseconds.
  - HTTP endpoints never acquire `rt.lock` on the asyncio event loop thread (all runtime calls run via `asyncio.to_thread`).

## 4. Checkpoint save / resume exactness (PRD §12.3)

- `save_checkpoint(path)` (and `create_snapshot`):
  - Flushes any partial online learner window first (documented boundary side effect when online gradient learning is active: original and resumed run BOTH start from the flushed state after checkpoint, so save→continue and save→resume→continue match **bit-for-bit** on CPU; for pure local plasticity — online learner off — save is 100% non-mutating). Always calls `state.detach()`.
  - Serializes complete CPU deep-cloned payload (`cpu_clone_tree`, zero aliasing with live tensors or optimizer state): `config`, `lifetime_step`, `phase`, `dev_ticks`, `geometry_version`, cell tensors (`state_dict` up to `n_allocated` + `max_cells`), all synapse tensors, geometric index reconstruction info (radius, max neighbors, rebuild metadata), shared `NCARule` `state_dict`, activity degree scales, plasticity toggles + **PlasticityEngine RLS state** (`rls_P`, `rls_bias`, `rls_edge_ids`, `rls_out_cells`, `rls_out_channel`), online learner optimizer state + anchor params, full task state (ports, task RNG, histories, mapping tables, source positions/sequence, episode counters), runtime `RngBundle` state (Python `random`, NumPy `Generator`, CPU `torch.Generator`), active external stimuli with start/end steps, delay ring buffer, EventBus counters + recent events, metrics state & history & EMA activity, lesion tracker cases (with pre/lost edge key tensors), activity trace ring buffer, speed/divergence/latency scalars.
  - Atomic write via temp file + `os.replace`.
- `resume_checkpoint` (into same runtime) or `BrainRuntime.from_checkpoint` (new runtime):
  - Restores every field onto `runtime.device` (`cpu`/`cuda`/`mps` as selected), reconstructs `SpatialIndex` from restored positions & alive mask at saved `geometry_version`, rebuilds geometric graph cache lazily, loads task with a **throwaway** RNG for port construction before restoring saved task ports/RNG and restoring `runtime.rng` last so runtime randomness is not consumed during construction.
  - `lifetime_step` is restored to the saved lifetime step (**never 0**). `state_epoch` is incremented (and `synapses_revision` bumped) so connected viewers immediately fetch a full sync snapshot. `running` set to `False` (resumed lifetime starts paused so operator controls continuation). Logs `checkpoint` event with cause `checkpoint_resumed` at restored lifetime step.
  - On CPU, continuing after resume is **bitwise-identical** to continuing the original organism from the save point (verified in `tests/test_checkpoint.py` at mid-cadence step 58 and with partial TBPTT window at step 23).

## 5. Evaluation clones and named snapshots (PRD §11.4)

- `clone_for_evaluation()` builds a complete payload via pure read (`build_runtime_payload` — does **NOT** flush canonical learner or touch canonical RNG) and constructs a fresh `BrainRuntime` on CPU (or requested device), then disables `plasticity_enabled`, `structural_enabled`, `online_learning_enabled` on the clone and gives it a fresh isolated `EventBus`.
- `evaluate_snapshot(snapshot_name=..., steps=..., task_name=..., seed=..., probe_mappings=...)`:
  - Runs clones only (fresh clone per mapping probe when probing historical mappings so cross-probe hidden state never contaminates results).
  - Disables all plasticity/rewiring/learner on clone, optionally overrides task on clone only, optionally reseeds clone RNGs to `RngBundle(seed)` / `RngBundle(seed + 101)` (`task.rng`), runs `min(cfg.task.warmup_steps, eval_steps // 5)` warmup steps on clone, clears clone task sample accumulators, restores clone's display `lifetime_step` to canonical origin step (bookkeeping only), runs `eval_steps` steps, and reads rolling task metrics from clone's window (note `MetricsCollector.window_steps` defaults 1000; evaluation steps ≤ window length use all post-warmup samples — `evaluation_steps` config default 600).
  - Canonical organism's step, hidden, weights, topology, and RNG states are verified bit-identical before and after (tested in `test_runtime.py`).
