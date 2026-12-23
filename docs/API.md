# NCAlive Brain Runtime API

Module: `ncalive_brain/server.py` (`create_app`). Start locally via:

```bash
# Build the browser viewer once (serves at http://127.0.0.1:8000/)
cd viewer && npm install && npm run build && cd ..

# Start API + simulation worker + static viewer
.venv/bin/python scripts/run.py serve --config configs/smoke.yaml --port 8000
# Optional: --config configs/fixed_scaffold.yaml (10,000 cells)
# Optional: --autostart --speed 200 --resume path/to/checkpoint.pt --event-log runs/events.jsonl
```

Interactive OpenAPI docs (Swagger UI) are served by FastAPI at `/docs` and machine-readable spec at `/openapi.json`.

Architecture guarantees:
- Simulation is owned by `BrainRuntime`, never by the viewer. Core modules do not import FastAPI or viewer code (tested in `tests/test_server_api.py`).
- HTTP and WS heavy work (`command` dispatch, snapshots, deltas, checkpoint I/O, evaluation) runs in worker threads via `asyncio.to_thread`; the event loop never acquires `rt.lock`. Simulation worker holds `rt.lock` in short bounded slices (<=16 steps or <=15ms per slice, fractional-only accumulator) so viewer calls stay responsive even when the simulation is slow.

---

## 1. HTTP endpoints

All request and response bodies are JSON. Successful command responses have HTTP `200`; rejected commands return HTTP `400` with body `{"ok": false, "error": "<message>", "command": ..., "step": <lifetime_step>, ...}` and a `command_rejected` event logged at the current lifetime step.

| Method | Path | Parameters / Body | Response summary |
|---|---|---|---|
| GET | `/api/health` | — | `{ok, step, phase}` |
| GET | `/api/status` | — | `{ok, step, phase, running, metrics, config, code_version, viewer_dist_exists, saved_snapshots}` |
| GET | `/api/devices` | — | Device report: platform, torch version, CPU/CUDA/MPS availability, deterministic scatter note |
| GET | `/api/snapshot` | query: `synapses` (bool, default `true`), `max_edges` (1..200000, default 20000), `since_seq` (int) | Full sync `snapshot` message (includes positions and `synapses` edge list if requested) |
| GET | `/api/synapses` | query: `max_edges`, `region_ids` (JSON list string like `"[0,2]"` or comma list `"0,2"`), `src_region`, `dst_region`, `min_abs_weight`, `min_activity`, `min_degree` | `{edges: [[src, dst, weight, birth_step], ...], matched_edges, total_synapses, sampled, synapses_revision, step}` — filtered server-side, stride-sampled if `matched > max_edges` |
| GET | `/api/bundles` | — | `{region_names, centroids, counts [R*R], abs_weight_sum [R*R], synapses_revision}` — aggregate region-to-region pathways |
| GET | `/api/geometry_edges` | query: `max_edges` (default 10000) | `{edges: [[src, dst], ...], total_geometric_edges, sampled, geometry_version}` — geometric proximity graph (debug) |
| GET | `/api/regions` | — | `{region_names, centroids}` |
| GET | `/api/cell/{cell_id}` | path `cell_id` in `[0, n_allocated)` (HTTP 400 if out of range) | Full `CellDetails` object (see §3) |
| POST | `/api/cell_details` | `{"cell_ids": [int, ...]}` (max 200 ids) | `{"cells": [CellDetails, ...]}` |
| POST | `/api/pathways` | pathway fields (`source_id`, `target_id?`, `mode?`, `max_depth?`, `max_nodes?`, `max_paths?`, `metric?`) | `PathwayResult` object (see §3); validated by the same `request_pathways` command schema |
| GET | `/api/events` | query: `since_seq` (default 0), `types` (comma list), `causes` (comma list), `limit` (1..10000, default 500), `cell_id` (optional filter) | `{events: [Event, ...], latest_event_seq}` (last `limit` matching events with `seq > since_seq`) |
| POST | `/api/command` | Any command object (see §4) | `{"ok": true, "command", "step", "event_seq", "result": {...}}` |
| POST | `/api/checkpoint` | `{path?: str, name?: str}` — defaults to `checkpoints/<name or step_<s>>.pt` | `{ok, path, lifetime_step, duration_ms}` |
| POST | `/api/resume` | `{path?: str}` or `{snapshot_name?: str}` (exactly one) | Command result of `resume_checkpoint` (`result` has `lifetime_step`, `phase`, `source`) |
| POST | `/api/snapshot` | `{name?: str, path?: str}` | Command result of `create_snapshot` (`result` has `snapshot_name`, `path`, `lifetime_step`) |
| POST | `/api/evaluate` | `{snapshot_name?: str, steps?: int, task?: str, seed?: int, probe_mappings?: bool}` | Evaluation result dict (accuracy, loss, chance_level, above_chance, plasticity_enabled=false, canonical step before/after; plus `probe_by_mapping`, `retention_old_mean_accuracy` when `probe_mappings=true` on cue task) |
| GET | `/` and non-API paths | — | Built viewer `index.html` / static assets if `viewer/dist` exists; otherwise JSON pointer message |

`/api/evaluate` and `/api/resume` and `/api/snapshot` also log their corresponding commands in the event timeline (`evaluate_snapshot` emits `eval` event with cause `snapshot_evaluation` and command `evaluate_snapshot`; `resume_checkpoint` emits `command` cause `resume_checkpoint` and `checkpoint` cause `checkpoint_resumed`).

---

## 2. WebSocket protocol (`/ws`)

Endpoint: `ws://127.0.0.1:8000/ws` (or proxied `ws://127.0.0.1:5173/ws` when running Vite dev server `npm run dev` with `vite.config.ts` proxy to port 8000).

### Client → server messages (JSON text)

Either of two forms works for commands:
1. Wrapped: `{"type": "command", "command": { ...command object... }, "request_id": "<optional string>"}`
2. Direct: command object itself (`{"type": "start", "speed": 200}`), optional `"request_id"` at top level (stripped before strict command schema validation). Note `"type": "command"` itself is not a runtime command type.

Other client message types:
- `{"type": "get_snapshot"}` — requests an immediate full sync snapshot on next sender tick.
- `{"type": "ping", "request_id": "..."}` — replies `{"type": "pong", "step": ..., "request_id": ...}`.

### Server → client messages

- **`snapshot`** (sent immediately on connect — `state["want_full"] = True` — and whenever `want_full` set by `get_snapshot` or `select_task`/`create_snapshot` success, or when `state_epoch` or `geometry_version` changes, or client lifetime clock jumped):
  - Identity & sync fields: `type="snapshot"`, `step`, `phase`, `running`, `speed`, `plasticity_enabled`, `structural_enabled`, `online_learning_enabled`, `geometry_version`, `state_epoch`, `synapses_revision`, `n_allocated`.
  - `region_names`, `region_centroids` (`[R][3]` mean positions of alive cells per region), `config_summary` (`seed`, `device`, `hidden_channels`, `plasticity_interval`, `structural_interval`, `task`), `saved_snapshots` (sorted list of names in in-memory registry).
  - Cell arrays (length `n_allocated`): `positions` (`[[x,y,z],...]` rounded 4 decimals), `region_id` (ints), `alive` (0/1 ints), `alpha` (3 decimals), `activation` (4 decimals). **Never includes `hidden` channel arrays.**
  - `metrics` (full metrics dict, see §5), `metrics_history` (last up to 200 history points `{step, loss, acc, abs_act, synapses, created, pruned, alive}`), `synapses` (`list_synapses(max_edges=...)` payload with inline edges on connect), `events` (list of `Event` objects), `events_truncated` (bool), `latest_event_seq` (int).
- **`delta`** (sent at up to ~15 Hz when lifetime step changed, new events arrived, or `synapses_revision` changed; also at least every ~1s heartbeat when paused):
  - `type="delta"`, `step`, `phase`, `running`, `speed`, toggle booleans, `geometry_version`, `state_epoch`, `synapses_revision`.
  - `activation` (rounded 4 decimals), `alpha` (rounded 3 decimals) for all `n_allocated` slots.
  - `metrics` (latest metrics dict), `metrics_point` (latest history point or null), `events` (events with `seq > client_since_seq`, max 300), `events_truncated`, `latest_event_seq`.
  - `created_edges` and `pruned_edges` (`[[src, dst], ...]` for pruned; created pairs `[[src,dst],...]` from structural report — up to 20,000 per delta) and `created_truncated` / `pruned_truncated` flags. Note: `delta_message` consumes pending structural delta lists on the server per call; per-client event cursors (`last_seq`) keep event delivery exact per client. Clients should treat `pruned_edges` in deltas as transient ghost-visualization hints and rely on `GET /api/synapses` for authoritative current edges. In server WS `sender` there is ONE server `delta_message` caller loop per client; if you connect many automated clients that rely on complete `created_edges`/`pruned_edges` arrays rather than event summaries, note that structural delta lists are cleared on each `delta_message` call. For multi-client complete edge-change auditing use the `synapse_creation`/`synapse_pruning` summary events plus periodic `/api/synapses` fetches (edge lists are also derivable by comparing successive `synapses` snapshots via `birth_step`).
- **`command_result`**: `{"type": "command_result", "ok": bool, "command": ..., "step": ..., "event_seq"?: ..., "result"?: ..., "error"?: ..., "request_id"?: ...}` (echoes `request_id` when provided).
- **`pong`**: `{"type": "pong", "step": ..., "request_id"?: ...}`.

### Client synchronization rules (used by `viewer/src/main.ts`)

1. On receiving `snapshot`: replace all local cell arrays, set `geometry_version` and `state_epoch`, merge `events` deduplicated by `seq`, update `last_seq` (catch up via `GET /api/events?since_seq=...` if `events_truncated` is true).
2. On receiving `delta`:
   - If `delta.state_epoch != last_state_epoch` (checkpoint was resumed) or `delta.step < last_step` or `geometry_version` changed unexpectedly: fetch full `GET /api/snapshot?synapses=true&max_edges=...` to resync cleanly.
   - Otherwise update `activation`/`alpha` arrays in place, merge events (dedup by `seq`, catch up via `/api/events` if `events_truncated`), push `metrics_point` if step advanced, add `pruned_edges` to temporary ghost map (`expiry = delta.step + ghost_steps`), and schedule `/api/synapses` fetch if `synapses_revision` changed.
3. Auto-reconnect on socket close with backoff (0.8s → 6s cap); reconnect triggers fresh `snapshot` because server per-client `state` resets `want_full=True`.
4. Viewer FPS measured locally via `requestAnimationFrame` and reported to server every 2s with `{"type": "command", "command": {"type": "report_viewer_metrics", "fps": ...}}` (updates `metrics.viewer_fps` without spamming timeline events).

---

## 3. Object schemas

### `Event`
```json
{
  "seq": 123,            // monotonic event sequence counter (persisted in checkpoint)
  "step": 4500,          // lifetime step when event occurred
  "type": "synapse_pruning",
  "cause": "prune_weak_strength",  // machine-readable specific reason (see list below)
  "ids": { "count": 120, "edges": [[12, 44], ...] },   // exact count + bounded samples
  "values": { "pruned": 120, "prune_min_strength": 0.15 }
}
```
Notable `type` values: `synapse_creation`, `synapse_pruning`, `weight_change`, `stimulation`, `task_transition`, `lesion`, `cell_birth`, `cell_death`, `checkpoint`, `numerical_warning`, `command` (causes = command names or `command_rejected`), `control` (`plasticity_toggled`, `structural_plasticity_toggled`, `online_learning_toggled`, `episodic_reset_control`), `phase_transition` (`development_matured`), `snapshot` (`snapshot_created`), `eval` (`snapshot_evaluation`), `development` (reserved category).

Notable pruning `cause` values: `prune_weak_strength`, `prune_negligible_weight`, `prune_prolonged_inactivity`, `prune_degree_budget`, `prune_synapse_budget`, `prune_wiring_budget`, `prune_forbidden_projection`, `prune_dead_endpoint`, `prune_lesion` (synapses incident to ablated cells), `prune_lesion_cut` (direct synapse lesion cut), `prune_cell_death` (synapses incident to apoptotic cells). Creation causes: `create_local_activity`, `create_long_range_projection`. Every pruning cause's exact counts are summed in `EventBus.cause_counts` and `metrics` structure rates.

### `CellDetails` (`GET /api/cell/{id}`)
Fields:
- `id`, `region` (name), `region_id`, `position` `[x,y,z]`, `alive`, `lesioned`, `alpha`, `activation`
- `hidden` (list of all `hidden_channels` floats — only requested for inspected cell(s)), `cell_type`, `age`, `last_active`, `birth_step`
- `resources`, `development_signal` (list of floats)
- `geom_neighbor_count`, `geometric_neighbors` (up to 32 ids), `geometric_neighbor_distances`
- `in_degree`, `out_degree`, `mean_abs_incoming_eligibility`
- `strongest_incoming`, `strongest_outgoing`: up to 10 objects `{source, target, weight, age, structural_strength, eligibility}` sorted by `|weight|` descending
- `recent_synapse_events` (last 12 `synapse_creation`/`synapse_pruning` events mentioning this cell — note batch summary events contain up to 64 sample edges, so `EventBus._event_mentions_cell` checks sampled `edges` lists and `cell`/`cells` lists, documented in D6), `recent_events` (last 10 of any type)
- `activity_trace`: `{"steps": [int, ...], "activation": [float, ...]}` in chronological order (up to `trace_length` samples recorded every `trace_interval` steps)
- `lifetime_step`

### `PathwayResult` (`POST /api/pathways` or `request_pathways` result `result.pathways`)
- `mode`:
  - `"upstream"` / `"downstream"`: BFS over incoming / outgoing synaptic edges up to `max_depth` and `max_nodes`. Returns `nodes` (sorted ids including `source_id`), `edges` (`[src, dst, weight]` between visited nodes along BFS frontier), `node_depths` (`{"<id>": hop}`), `truncated`.
  - `"both"`: union of upstream and downstream BFS, plus `upstream_nodes` and `downstream_nodes` lists for directional coloring.
  - `"between"`: best-first simple-path search from `source_id` to `target_id` up to `max_depth` (default 8) collecting up to `max_paths` paths. Edge cost by `metric`:
    - `"strongest"`: `1 / (|w| + 0.05)` (stronger synaptic weights have lower cost),
    - `"length"`: Euclidean 3D wiring length of edge,
    - `"hops"`: `1` per hop.
    Returns `paths: [{nodes, edges, cost, wire_length}]`, union `nodes` and `edges`, `metric`, `truncated`.

### `list_synapses` semantics
Filters applied cumulatively (AND):
- `region_ids` (if non-empty): BOTH source and target region in `region_ids`.
- `src_region`, `dst_region`: source / target region id equals given value.
- `min_abs_weight`: `|w| >= min_abs_weight`.
- `min_activity`: `|activation[src]| >= min_activity OR |activation[dst]| >= min_activity` (edge active at one endpoint).
- `min_degree`: `(in_degree[src] + out_degree[src] >= min_degree) AND (in_degree[dst] + out_degree[dst] >= min_degree)` (both endpoints meet total degree threshold).
If matching edges exceed `max_edges`, deterministically stride-samples `max_edges` evenly spaced indices in canonical edge order (stable visual subset without random flicker).

---

## 4. Command reference (validated strictly; §12.2 commands + extensions)

All commands must include `"type"`. Unknown keys in a command are **rejected** (`Unknown field(s)`) so typos such as `"radiu"` cannot silently trigger an unintended full-brain lesion. Types checked strictly (`bool` is not accepted where `int` expected). Every accepted and rejected command is logged with `lifetime_step`.

| Command `type` | Required fields | Optional fields & validation rules | Effect |
|---|---|---|---|
| `start` | `type` | `speed` (number >= 0, steps/s) | Sets `running=True` (and speed if given) |
| `pause` | `type` | — | Sets `running=False` (preserves state) |
| `set_speed` | `type`, `speed` | `speed` in `[0, 1e8]` (0 = unthrottled) | Sets target steps/s |
| `stimulate` | `type`, plus one selector: `cell_ids` (non-empty list of valid ids), `region` (name or id), or `center` (`[x,y,z]`) | `radius` (>0, required with `center`), `value` (default 1.5, `|value| <= 100`), `duration` (int 1..1,000,000, default 10), `kind` (`"activation"` or `"sensory"`, default activation), `channel` (int 0..64, default 0), `fraction` (0,1] — subset fraction (default 1.0 for `cell_ids`/sphere, 0.25 for region alone) | Queues stimulus over steps `[s+1, s+duration]`; fails cleanly if selector matches 0 alive cells; logs `stimulation` event (`external_stimulation`) with target count & steps |
| `select_task` | `type`, `name` (one of `none`, `delayed_xor`, `cue_response`, `source_localization`, `sequence_recall`) | `params` (dict merged into `task.params`) | Replaces environment task (and resets RLS state/ports for new task) **without resetting brain cells, positions, weights, synapses, or lifetime step**; logs `task_transition` (`task_selected`) |
| `set_plasticity` | `type`, `enabled` (bool) | — | Enables/disables weight plasticity (freezes weights & eligibility and RLS when false) |
| `set_structural_plasticity` | `type`, `enabled` (bool) | — | Enables/disables structural creation, pruning, and `structural_strength` updates |
| `apply_lesion` | `type` (defaults: `target="cells"`, `mode="sphere"`) | `target` (`"cells"` or `"synapses"`), `mode` (`sphere` needs `center` & `0 < radius <= 10`; `region` needs `region`; `between` (synapses only) needs `src_region` and optional `dst_region`; `random`), `kind` (`"ablate"` default or `"silence"` for cells), `fraction` (`(0,1]`, default 1.0) | Applies lesion immediately (intervention independent of plasticity toggles), removes incident synapses for ablations/cuts with `prune_lesion`/`prune_lesion_cut` summary events, records perturbation tracking case, emits `lesion` event. Never resets or restores checkpoint |
| `create_snapshot` | `type` | `name` (1..128 chars), `path` (non-empty string for `.pt` save) | Saves complete lifetime payload into in-memory registry `saved_snapshots[name]` (default name `snap_step_<s>`) and optionally to disk; emits `snapshot` event |
| `resume_checkpoint` | `type`, exactly one of `path` or `snapshot_name` | — | Loads complete lifetime checkpoint into canonical runtime, restoring lifetime clock (not 0), all state, RNG, RLS, optimizer, task; sets `running=False`; bumps `state_epoch` so viewers resync; emits `checkpoint` (`checkpoint_resumed`) |
| `request_cell_details` | `type`, `cell_id` | — | Returns `result.cell` = `CellDetails` |
| `request_pathways` | `type`, `source_id` | `target_id`, `mode` (`upstream`, `downstream`, `both` default when no `target_id`, `between` default when `target_id` given; `between` requires `target_id`), `max_depth` (1..32, default 4 or 8 for between), `max_nodes` (1..20000, default 300), `max_paths` (1..50, default 5), `metric` (`strongest`/`length`/`hops`) | Returns `result.pathways` = `PathwayResult` |

Extensions (also supported via `apply_command` and validated):
- `save_checkpoint` (`path?`) — saves `.pt` checkpoint file.
- `evaluate_snapshot` (`snapshot_name?`, `steps` int 1..200000, `task`, `seed`, `probe_mappings` bool) — runs frozen-clone diagnostic evaluation and returns result dict directly (over REST `POST /api/evaluate` returns inner result object; via `/api/command` returns `{result: ...}` wrapper).
- `set_online_learning` (`enabled` bool) — enables/disables online TBPTT shared-parameter updates; disabling flushes pending window cleanly and detaches.
- `report_viewer_metrics` (`fps` float 0..10000) — updates viewer FPS telemetry in metrics without emitting timeline events.

---

## 5. `metrics` keys (in `snapshot.metrics` and `delta.metrics`)

- Activity: `mean_activation`, `var_activation`, `mean_abs_activation`, `frac_active` (`|act| > 0.2` over alive), `alpha_mean`, `hidden_l2`, `nonfinite_values`, `regional_activity` (`[R]` mean activation per region), `regional_activity_abs`, `synchrony` (mean-field ratio `mean(EMA)^2 / (mean(EMA)^2 + var(EMA))` bounded `[0,1]`), `alive_cells`, `active_cells`.
- Structure: `synapse_count` (live current count every metrics tick), `synapses_by_region_pair` (`[R*R]` updated at `structure_metrics_interval`), `cells_by_region` (`[R]` on structure refresh), `in_degree_mean/std/max`, `out_degree_mean/std/max`, `connected_components` (weakly connected components over alive cells via sparse CSR `scipy.sparse.csgraph.connected_components`, computed at structure cadence), `connected_components_computed_at_step`, `total_wiring_length`, `mean_wiring_length`, `weight_mean/std/abs_mean/min/max`, `regional_projection_strength` (`[R*R]` sum of weights per region pair), `synapse_creation_rate_per_1k_steps`, `synapse_pruning_rate_per_1k_steps` (rolling over last structure metrics window), `synapses_created_total`, `synapses_pruned_total` (lifetime cumulative), `weight_delta_mean`, `weight_delta_abs_max` (last plasticity update stats).
- Learning: `task_loss_rolling`, `task_accuracy_rolling` (rolling over `window_steps=1000` fast steps of `loss_active` samples), `task_reward_rolling`, `task_samples`, `task_accuracy_lifetime`, `task_loss_lifetime`, `chance_level`, `compute_per_correct_response_steps` (`steps_since_start / correct_steps_total` or null before any correct), `task_details` (task-specific info such as `xor_output`, `cue`, `mapping_version`, `mapping`, `accuracy_by_mapping_version`, `true_region`, `pred_region`, `sequence_phase`).
- Perturbations: `lesions` (list of `LesionTracker.summary` dicts per lesion case):
  - `id`, `applied_step`, `steps_since_lesion`
  - `lesion_size` (`lost_cells`, `silenced_cells`, `lost_synapses`, `radius`, `region`, `center`)
  - Online tracker task metrics: `pre_task_accuracy`, `initial_post_task_accuracy` (mean over `loss_active` samples in first `deficit_window_steps=300` steps), `immediate_functional_deficit` (`pre - initial_post`), `current_task_accuracy`, `current_functional_deficit`, `task_loss_current`
  - Activity compensation: `pre_mean_abs_activation`, `current_mean_abs_activation`, `activity_compensation_delta`, `activity_recovery_ratio`
  - `anatomical` block (separate from functional!): `alive_cells_now`, `anatomical_cell_regrowth` (net new alive cells above immediate post-lesion count — 0 when regeneration disabled), `synapses_now`, `synapses_immediately_after_lesion`, `net_synapses_added_since_lesion`, `gross_synapses_created_since_lesion`, `exact_lost_edge_reformation_fraction`
  - Functional recovery (online tracker): `functional_recovery_step`, `functional_recovery_time_steps` (first step where rolling accuracy reached `recovery_threshold = max(chance, pre*recovery_fraction)` and stayed continuously for `sustain_steps=100` steps, else `null`), `currently_recovered`, `recovery_threshold`
  - Connectivity difference (when computed): `jaccard_with_pre_lesion`, `edges_shared_with_pre_lesion`, `pre_lesion_edges_no_longer_present`, `original_lost_edges_reformed`, `still_missing_lesion_edges`, `synaptic_regrowth_fraction_of_lost` (= `exact_lost_edge_reformation_fraction`).
- Runtime health & budgets: `lifetime_step`, `phase`, `dev_ticks`, `running`, `speed_steps_per_sec`, `plasticity_enabled`, `structural_enabled`, `online_learning_enabled`, `sim_steps_per_second` (EMA of pure step compute throughput excluding throttle sleep), `viewer_fps` (reported by viewer), `event_queue_size` (events emitted with `seq > EventBus._consumed_seq`), `memory_rss_mb`, `tensor_state_mb`, `spatial_index_rebuild_ms` (last forced/lazy rebuild), `spatial_index_rebuilds`, `checkpoint_duration_ms` (last checkpoint), `checkpoint_count`, `numerical_warnings` (cumulative warning events), `nonfinite_events_total`, `synapses_revision`, `geometry_version`, `online_updates_total`, `online_grad_norm`, `online_window_loss`, `max_cells_budget`, `max_synapses_budget`, `max_in_degree_budget`, `max_out_degree_budget`, `step_timings_ms` (mean ms per stage over last measured metrics window), `reward_ema`, `latest_event_seq`.

For rigorous experiment-level functional recovery (free of online plasticity adaptation during measurement), use `/api/evaluate` or `scripts/run_experiments.py` M4 frozen-clone probe curves (documented in `docs/EXPERIMENTS.md`).
