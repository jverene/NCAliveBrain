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
