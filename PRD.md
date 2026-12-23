# NCAlive Brain

## Product Requirements Document: Persistent 3D Graph Neural Cellular Automaton

**Status:** Implementation PRD, v0.1
**Working name:** NCAlive Brain
**Model class:** Off-lattice 3D graph neural cellular automaton with persistent activity and structural synaptic plasticity
**Initial purpose:** Build an interactive research platform for observing development, activity, learning, and rewiring in a persistent 3D artificial brain
**Relationship to other work:** Shares ideas and optionally code with NCAlive, but is a separate implementation track

---

## 0. Instructions for implementation agents

1. Build an exploratory research platform, not a claim of human cognition or a faithful whole-brain simulation.
2. Start with the fixed-scaffold mode and a small number of cells. Do not block implementation on the developmental-response theory, organ research, or distributed computing.
3. Use an irregular 3D point cloud and sparse graphs. Do not implement the brain as a dense 3D voxel tensor or an all-to-all neural network.
4. Maintain separate geometric and synaptic graphs. Geometric proximity is not equivalent to synaptic connectivity.
5. The canonical organism is persistent. Do not reset its state between tasks or environmental episodes.
6. The runtime must make rewiring observable: edge creation, pruning, weight changes, lesions, stimulation, and recovery must be inspectable.
7. Use sparse data structures. Dense node-by-node matrices are prohibited except in tiny diagnostic tests.
8. Support CPU, CUDA, and Apple MPS where practical. All correctness tests must run on CPU.
9. Implement milestones in order and report measured performance before increasing scale.
10. Do not describe visual resemblance to a brain as evidence of cognition, biological equivalence, or human-level learning.

---

## 1. Original vision

Build a three-dimensional NCA-based artificial brain.

During a developmental phase, the system may grow from a seed into a bounded brain-shaped volume. Alternatively, for the first implementation, initialize cells directly inside a fixed brain-shaped volume. Once development reaches the intended outer shape, freeze the outer bounds so the organism cannot expand indefinitely.

The cells are not restricted to a regular cubic grid. Each cell occupies a position in continuous 3D space, senses other cells within a local spatial radius, and can participate in creating and removing pathways. These pathways change while the system runs.

After the developmental phase, the brain remains persistent. It does not simply become a frozen inference model. Activity, learning, synaptic plasticity, and structural rewiring continue throughout its lifetime. The NCA runtime is the primary window through which researchers observe how cells and pathways reorganize.

The longer-term vision includes:

- continuous lifelong learning rather than a separate train/deploy lifecycle;
- fast neural activity and slower developmental or synaptic changes;
- regional specialization through internal and external signals;
- sparse activity rather than every cell necessarily participating at every moment;
- bounded cells, synapses, channels, and computation;
- increasingly efficient problem-solving through experience;
- adaptive computation that continues when more processing is useful;
- practice on problems and variants until reusable skill develops;
- eventually a globally accessible interface and distributed volunteer compute;
- eventual study of lesions, compensation, regeneration, and functional recovery.

The first build should preserve this vision while implementing only its smallest useful foundation.

---

## 2. Scientific corrections and modelling decisions

### 2.1 The substrate is an off-lattice graph NCA

Cells occupy continuous positions:

\[
p_i \in \mathbb R^3.
\]

There is no requirement that positions lie on integer coordinates. A spatial index identifies nearby cells efficiently.

### 2.2 Use two distinct graphs

#### Geometric graph

\[

G_t^S = (V_t,E_t^S)

\]

where an edge represents spatial proximity or another permitted local-sensing relation. It supports development, local signalling, resource exchange, and neighbourhood perception.

#### Synaptic graph

\[

G_t^N = (V_t,E_t^N)

\]

where each edge is a sparse, directed, weighted signalling pathway. Neural activity propagates over this graph, not automatically over every geometric neighbour.

A cell may sense nearby cells without being synaptically connected to all of them.

### 2.3 Local and long-range connectivity both matter

Real neurons communicate through structured axonal and dendritic pathways. Some synapses are local; others cross substantial distances or connect distinct regions. Physical proximity alone does not determine connectivity.

The initial model should therefore support:

- local candidate synapses;
- sparse long-range projections;
- region-to-region projection constraints;
- connection delays as a later option;
- explicit material or wiring costs.

Do not connect every cell to every other cell within a radius by default.

### 2.4 Adult rewiring is mostly not unrestricted cell migration

For the mature runtime, keep cell positions and cell count fixed by default. Rewiring primarily changes synapses and their weights. Cell birth, death, and migration belong primarily to developmental or specialized regeneration experiments.

### 2.5 Brain shape is a scaffold, not a computational explanation

A brain-shaped outer volume does not by itself produce brain-like computation. Regional organization, connectivity, dynamics, tasks, and learning must be studied independently.

### 2.6 Continuous activity is not continuous updating of every parameter

The runtime may remain active and plastic indefinitely while using different update cadences for activity, synaptic plasticity, structural changes, and consolidation. This avoids unnecessary computation and improves stability.

---

## 3. Product goals

### Primary goals

1. Simulate an irregular 3D population of persistent NCA cells inside a bounded brain-shaped domain.
2. Maintain sparse geometric and synaptic graphs.
3. Run fast neural activity and slower rewiring in one continuous lifetime.
4. Visualize activity and structural changes in an interactive 3D runtime.
5. Support controlled stimulation, tasks, and lesions.
6. Log enough information to explain when and why pathways change.
7. Provide a reproducible foundation for later learning, regionalization, and 3D development research.

### Initial non-goals

- Human-scale cell counts.
- Faithful reproduction of human neuroanatomy or electrophysiology.
- Natural-language intelligence in version one.
- Distributed training or inference.
- A proof of developmental convergence.
- A human-brain-shaped target as a claim of cognitive equivalence.
- Unbounded open-ended growth.
- An enormous number of channels without an experimental rationale.

---

## 4. Target users and core user stories

### Researcher

- Start a brain from a fixed scaffold or developmental seed.
- Choose cell count, channel count, region map, and connectivity limits.
- Run, pause, and change simulation speed.
- Observe neural activity and rewiring over time.
- Select a cell and inspect its state, neighbours, synapses, and recent history.
- Inject a stimulus and observe propagation.
- Apply a lesion and observe compensation or regeneration.
- Save and resume a complete lifetime checkpoint.

### Experiment operator

- Configure structured tasks and ongoing curricula.
- Compare plastic and non-plastic controls.
- Record rewiring events and task performance.
- Evaluate a cloned snapshot without altering the canonical lifetime.
- Reproduce a run from a configuration and random seed.

### Future public user

- Submit a problem to a stable public snapshot.
- Receive an answer produced with a declared computation budget.
- Optionally contribute validated compute in a later distributed version.

Public prompting is not part of the initial runtime.

---

## 5. Initial user experience

### 5.1 Main runtime view

Provide a 3D viewer with:

- cells rendered as points or compact glyphs;
- region colouring;
- activity intensity colouring;
- alive/inactive state;
- optional geometric-neighbour display for debugging;
- optional synapse display;
- separate colouring for positive, negative, new, and pruned connections where applicable;
- camera rotation, zoom, clipping plane, and region isolation;
- play/pause and simulation-speed controls;
- current lifetime step and performance metrics.

Rendering every edge becomes unreadable at scale. Support degree thresholds, activity thresholds, region filters, sampling, and aggregate pathway rendering.

### 5.2 Cell inspector

Selecting a cell should show:

- identifier and region;
- position;
- selected state channels;
- current activity;
- local geometric-neighbour count;
- incoming and outgoing synapse counts;
- strongest current synapses;
- recent synapse creation and pruning events;
- recent activity trace;
- optional resource or eligibility state.

### 5.3 Event timeline

Display a filterable stream of:

- synapse creation;
- synapse pruning;
- large weight changes;
- stimulation;
- task transitions;
- lesions;
- cell birth/death in developmental mode;
- checkpoint creation;
- numerical warnings.

Each event must include lifetime step, affected identifiers, and relevant values.

### 5.4 Experimental controls

Provide explicit controls for:

- structured task selection;
- sensory stimulation;
- lesion location and size;
- enabling or disabling plasticity in a control run;
- enabling or disabling structural rewiring;
- snapshot creation;
- diagnostic evaluation on a cloned snapshot.

Plasticity controls are experimental interventions, not separate product training and inference modes.

---

## 6. System architecture

Use these conceptual components:

1. **Simulation engine:** owns canonical organism state and advances the lifetime.
2. **Spatial index:** constructs and updates local geometric neighbourhoods.
3. **Activity engine:** propagates signals over the sparse synaptic graph.
4. **Plasticity engine:** updates weights and eligibility state.
5. **Structural engine:** creates and prunes synapses under resource constraints.
6. **Development engine:** optional cell birth, death, and positioning before maturity.
7. **Task/environment engine:** supplies sensory input, reads outputs, and returns feedback.
8. **Online learner:** updates trainable shared rules without resetting the organism.
9. **Checkpoint store:** saves complete lifetime state.
10. **Metrics/event service:** produces quantitative measurements and rewindable logs.
11. **Runtime API:** exposes snapshots, deltas, and experimental commands.
12. **3D viewer:** renders state and streams events without owning the canonical simulation.

A local web application is suitable: a Python/PyTorch simulation service with a browser-based 3D viewer. A simpler local viewer is acceptable for the first milestone if it preserves the same separation between simulation and rendering.

The viewer must remain responsive when the simulation is slow. Do not require one rendered frame per simulation step.

---

## 7. Cell and synapse state

### 7.1 Cell state

Each cell may contain:

| Field                | Purpose                                            |
| -------------------- | -------------------------------------------------- |
| `id`                 | Stable lifetime identifier                         |
| `position`           | Continuous 3D position                             |
| `region_id`          | Coarse anatomical or functional region label       |
| `cell_type`          | Optional shared-rule modulation                    |
| `alpha`              | Participation/life signal                          |
| `hidden`             | Configurable hidden channels                       |
| `activation`         | Fast neural activity                               |
| `input_bias`         | Cell-specific or regional bias                     |
| `resources`          | Optional local metabolic/developmental resource    |
| `development_signal` | Optional internal or external developmental signal |
| `age`                | Steps since birth                                  |
| `last_active`        | Activity/recency bookkeeping                       |

Not every field must be active in version one. Use 16 hidden channels initially unless a test requires otherwise.

### 7.2 Synapse state

Each directed synapse may contain:

| Field                 | Purpose                            |
| --------------------- | ---------------------------------- |
| `source`              | Presynaptic cell identifier        |
| `target`              | Postsynaptic cell identifier       |
| `weight`              | Signalling strength                |
| `delay`               | Optional signalling delay          |
| `age`                 | Steps since creation               |
| `eligibility`         | Local plasticity trace             |
| `last_active`         | Recent activity                    |
| `structural_strength` | Optional survival/pruning variable |

Use sparse edge lists or block-sparse structures. Avoid dense adjacency matrices.

### 7.3 Global organism state

Track:

- monotonically increasing lifetime step;
- developmental phase;
- current task/environment state;
- shared NCA parameters;
- plasticity-rule parameters if learned;
- optimizer and consolidation state;
- active resource budgets;
- random-number generator state;
- event counters;
- checkpoint metadata.

---

## 8. Computational dynamics

### 8.1 Geometric message passing

For local sensing and development, construct permutation-invariant messages from nearby cells:

\[

m*i^S = \operatorname{Aggregate}*{j\in\mathcal N_i^S}

\phi*\theta(h_i,h_j,p_j-p_i,r*{ij}).

\]

Aggregation may begin with mean and maximum operations. Attention or learned anisotropic filters are later options.

The spatial neighbourhood should use a spatial hash, cell list, or another scalable neighbour-search method. Rebuild or update it only when positions or membership change.

### 8.2 Synaptic message passing

Fast neural signals travel over synaptic edges:

\[

m*i^N = \sum*{j\in\mathcal N_i^{N,in}}

\psi(w*{ji},a_j,d*{ji}),

\]

where \(a*j\) is presynaptic activity, \(w*{ji}\) is synaptic strength, and \(d\_{ji}\) optionally represents delay.

### 8.3 Shared cell update

A shared rule updates each cell from its previous state, geometric message, synaptic message, sensory input, and regional identity:

\[

h*i^{t+1}=F*\theta(h_i^t,m_i^S,m_i^N,x_i^t,r_i).

\]

The exact nonlinearity and recurrence are implementation choices. Keep the first version stable, inspectable, and configurable.

### 8.4 Three runtime timescales

#### Fast: neural activity

Runs every simulation step or at the finest time resolution.

#### Medium: synaptic plasticity

Updates weights and eligibility traces every configured number of activity steps.

#### Slow: structural rewiring and development

Creates/prunes synapses or changes developmental state at a lower cadence.

These are one continuous runtime, not separate training and inference programs.

### 8.5 Canonical step order

A suitable default order is:

1. Environment writes sensory input.
2. Fast activity propagates over current synapses.
3. Output ports are read.
4. Environment returns task feedback or reward.
5. Weight plasticity updates occur if scheduled.
6. Shared NCA parameters receive online updates if scheduled.
7. Structural creation/pruning occurs if scheduled.
8. Development updates occur if still in developmental mode.
9. Metrics and events are recorded.
10. Viewer deltas and checkpoints are emitted if scheduled.

Document and test the order. Off-by-one differences can change experimental conclusions.

---

## 9. Plasticity and rewiring

### 9.1 Weight plasticity

Start with a simple local rule, such as activity-dependent strengthening plus decay, and expose its coefficients in configuration.

Conceptually:

\[

\Delta w\_{ij}

=

\eta\,\operatorname{Plasticity}(a*i,a_j,w*{ij},e\_{ij})

-\lambda w\_{ij},

\]

where \(e\_{ij}\) is an optional eligibility trace.

A later version may learn the plasticity rule itself. Every plasticity rule must specify weight bounds, normalization, and numerical safeguards.

### 9.2 Synapse creation

Creation should depend on some combination of:

- geometric distance;
- source and target region;
- activity or correlated activity;
- available resources;
- current degree limits;
- stochastic sampling;
- developmental signals.

Support two candidate classes:

- local synapses within a configured spatial radius;
- sparse long-range projections between permitted regions or selected target cells.

Do not evaluate every possible node pair. Sample candidates from the spatial index or sparse regional projection lists.

### 9.3 Synapse pruning

Prune according to configurable criteria such as:

- weak structural strength;
- prolonged inactivity;
- negligible weight;
- resource pressure;
- explicit lesion;
- learned pruning decision.

Record why each pruning event occurred.

### 9.4 Pathways

A pathway is a sequence of directed synaptic edges. It is not the set of all geometric neighbours along a straight line.

The viewer should be able to highlight:

- upstream and downstream neighbours of a selected cell;
- shortest or strongest paths between selected cells;
- region-level projection bundles;
- pathways most affected by a lesion or rewiring interval.

### 9.5 Resource bounds

Expose independent caps for:

- cell count;
- total synapses;
- incoming and outgoing degree per cell;
- candidate synapses evaluated per structural update;
- active-cell updates;
- total wiring length;
- neural activity steps per task response.

Bounds prevent unlimited growth and make efficiency measurable.

---

## 10. Developmental and mature phases

### 10.1 Mode A: fixed scaffold — default first build

1. Supply a brain-shaped mesh, volume mask, or simplified multi-region volume.
2. Sample an irregular point cloud inside it, using random or blue-noise/Poisson-disk-style placement.
3. Assign region labels from position or supplied region metadata.
4. Initialize cell state and sparse synapses.
5. Freeze positions and cell count.
6. Begin persistent activity, learning, and rewiring.

This mode gets to the central runtime experiment fastest.

### 10.2 Mode B: grown scaffold — later milestone

1. Begin with one or a small number of seed cells.
2. Use local NCA rules for division, death, signalling, and bounded positioning.
3. Restrict growth to the allowed outer volume.
4. Use coarse regional occupancy or developmental signals, not a detailed connectome target.
5. Stop development when configured density and region criteria are reached.
6. Freeze outer bounds and default cell positions.
7. Continue the same lifetime with synaptic learning and rewiring.

This is the baby-brain/adult-brain concept. The phases differ in permitted structural operations, not in whether the organism exists or learns.

### 10.3 Shape representations

Support progressively:

- simple ellipsoids and unions of ellipsoids;
- labelled multi-region volumes;
- arbitrary closed meshes;
- sampled anatomical masks if later justified.

Do not require anatomical MRI data for version one.

### 10.4 Optional 3D Lenia dynamics

3D Lenia-inspired kernels may later provide developmental dynamics or baselines. They are not required for the fixed-scaffold runtime and do not replace task learning or synaptic plasticity.

---

## 11. Tasks and lifelong learning

### 11.1 Initial tasks

Use structured tasks before natural-language prompting:

1. **Delayed XOR:** tests temporal integration and memory.
2. **Continual cue-response associations:** exposes adaptation and forgetting.
3. **Spatial source localization:** uses the 3D substrate naturally.
4. **Short sequence recall:** tests persistent temporal state.
5. **Simple control or routing task:** optional later extension.

Environment episodes may end, but the canonical brain state must not reset between them.

### 11.2 Online learning

The system may use:

- local synaptic plasticity;
- online gradient updates to shared NCA parameters;
- truncated backpropagation through recent windows;
- consolidation or retention mechanisms.

Do not backpropagate through the entire lifetime. Detaching a computational graph at a truncation boundary must preserve state values.

### 11.3 Stability and retention

Provide configurable mechanisms for:

- gradient clipping;
- conservative learning rates;
- retention regularization;
- replay only through explicitly defined auxiliary rollouts;
- stable diagnostic snapshots;
- detection of non-finite values;
- catastrophic-divergence logging.

Do not silently restore an earlier checkpoint whenever performance decreases.

### 11.4 Diagnostic evaluation

Evaluation may run on a cloned snapshot with plasticity disabled. The clone is not the canonical organism and must not send its experiences back into the canonical lifetime unless explicitly designed as a learning mechanism.

### 11.5 Later adaptive computation

A later halting policy may decide whether additional activity steps are worth their cost. It should learn from expected improvement and resource use rather than require perfect difficulty labels.

This is distinct from alpha/alive gating:

- alpha controls cell participation;
- cognitive halting controls how long the whole organism processes a problem.

An external judge may bootstrap compute supervision later, but its contribution must be reported separately.

### 11.6 Later amortized cognition

The long-term efficiency target is decreasing computation per correct answer on held-out variants at comparable accuracy, without forgetting old skills. Memorizing exact prompts is not sufficient evidence of mastery.

---

## 12. Runtime API and checkpointing

### 12.1 Simulation-to-viewer data

Use two stream types:

- periodic state snapshots for synchronization;
- compact deltas for activity, metrics, and events.

Do not send all hidden channels for every cell on every rendered frame.

### 12.2 Commands

The runtime should support commands equivalent to:

```text
start
pause
set_speed
stimulate
select_task
set_plasticity
set_structural_plasticity
apply_lesion
create_snapshot
resume_checkpoint
request_cell_details
request_pathways
```

Commands must be validated and logged with lifetime step.

### 12.3 Complete checkpoints

A checkpoint must include:

- cell state and positions;
- region labels;
- synaptic graph and edge state;
- geometric-index reconstruction information;
- shared model parameters;
- plasticity and optimizer state;
- environment/task state;
- lifetime step and developmental phase;
- random-number generator state where supported;
- configuration and code version;
- metrics references and event counters.

Resuming must not create a new organism or reset the lifetime clock.

---

## 13. Initial scale and performance requirements

### Smoke configuration

- 1,000 cells;
- 16 hidden channels;
- sparse local geometric graph;
- sparse synaptic graph;
- short CPU test run.

### Default development configuration

- 10,000 cells;
- 16 hidden channels;
- bounded average geometric-neighbour count;
- bounded synaptic degree;
- interactive viewer using sampled rendering.

### Stretch configuration

- 100,000 cells only after profiling;
- optional channel increases based on an experiment;
- sparse activity if implemented and measured correctly.

These are engineering starting points, not claimed performance guarantees.

### Implementation requirements

- No dense \(N\times N\) adjacency allocation.
- No all-pairs distance calculation in the main loop.
- No complete state serialization every simulation step.
- No viewer dependency in core numerical tests.
- Profile simulation and rendering separately.
- Report steps per second, rendered frames per second, memory, active cells, and edge count.

More channels linearly increase state storage and can increase update cost. Scale channels only through explicit ablations.

---

## 14. Metrics and observability

### Activity

- mean and variance of activation;
- fraction of active cells;
- regional activity;
- synchrony and simple temporal correlations;
- state magnitude and non-finite values;
- sensory-to-output response latency.

### Structure

- cell count by region;
- synapse count by region pair;
- in-degree and out-degree distributions;
- connected components;
- total and average wiring length;
- synapse creation and pruning rates;
- weight-change distribution;
- regional projection strengths.

### Learning

- online task loss or reward;
- held-out snapshot performance;
- forgetting and relearning;
- forward transfer where applicable;
- compute per correct response;
- retention after rewiring.

### Perturbations

- lesion size and location;
- lost cells and synapses;
- immediate functional deficit;
- activity compensation;
- synaptic regrowth;
- functional recovery time;
- difference between pre-lesion and recovered connectivity.

### Runtime health

- simulation steps per second;
- viewer frames per second;
- event-queue size;
- memory use;
- spatial-index rebuild cost;
- checkpoint duration;
- numerical warnings.

---

## 15. Milestones and acceptance criteria

### M0: fixed 3D scaffold and viewer

Deliver:

- bounded brain-shaped or simplified multi-region volume;
- irregular 3D cell positions;
- region labels;
- sparse geometric neighbourhoods;
- basic 3D rendering and cell inspection;
- reproducible initialization.

Accept when:

- cells are not constrained to integer grid coordinates;
- no dense all-pairs structures are used;
- the same configuration and seed reproduce the scaffold;
- a CPU smoke test passes.

### M1: persistent neural runtime

Deliver:

- sparse synaptic graph;
- fast activity updates;
- stimulation and output ports;
- play/pause/speed controls;
- lifetime metrics;
- complete checkpoint/resume.

Accept when:

- activity propagates only through defined signalling pathways;
- pause and resume preserve state;
- checkpoint/resume preserves the lifetime;
- stimulation produces measurable, inspectable responses.

### M2: observable rewiring

Deliver:

- weight plasticity;
- synapse creation and pruning;
- resource and degree bounds;
- event timeline;
- cell/pathway inspection;
- plastic and frozen controls.

Accept when:

- creation and pruning are visible and logged;
- every event has a cause/category and lifetime step;
- rewiring remains bounded;
- disabling plasticity actually disables the documented updates.

### M3: online task learning

Deliver:

- at least one structured memory task;
- ongoing task feedback;
- online parameter and/or synaptic learning;
- snapshot evaluation;
- retention measurements.

Accept when:

- performance improves above chance through runtime experience;
- the canonical brain is not reset between environmental episodes;
- no-learning and episodic-reset controls can be run;
- results are logged across multiple seeds.

### M4: lesions and recovery

Deliver:

- cell and synapse lesions;
- post-lesion continuation of the same lifetime;
- compensation and recovery metrics;
- plasticity-disabled controls.

Accept when:

- a lesion produces the expected structural removal;
- the system does not restore the pre-lesion checkpoint automatically;
- anatomical regrowth and functional recovery are reported separately.

### M5: grown developmental mode

Deliver:

- seed-based cell development;
- bounded outer volume;
- regional developmental signals;
- transition to mature fixed-scaffold operation.

Accept when:

- growth remains inside the configured boundary;
- development can reach a viable population without unbounded expansion;
- the mature runtime continues from the developed state without reinitialization.

### M6: regional specialization

Deliver:

- shared update rule with regional modulation;
- region-to-region projection controls;
- regional activity and connectivity analysis.

Do not require completely separate networks for every region.

### M7 and later

Adaptive computation, amortized cognition, 3D Lenia dynamics, public prompting, and distributed compute require separate requirements derived from earlier results.

---

## 16. Suggested repository structure

```text
ncalive-brain/
  pyproject.toml
  README.md
  configs/
    smoke.yaml
    fixed_scaffold.yaml
    grown_scaffold.yaml
    delayed_xor.yaml
  ncalive_brain/
    __init__.py
    config.py
    state.py
    geometry.py
    spatial_index.py
    activity.py
    plasticity.py
    structural.py
    development.py
    tasks.py
    learner.py
    lesions.py
    metrics.py
    events.py
    checkpoint.py
    runtime.py
    devices.py
  viewer/
    # Browser or local 3D viewer implementation
  scripts/
    run.py
    evaluate_snapshot.py
    profile.py
  tests/
    test_geometry.py
    test_spatial_index.py
    test_activity.py
    test_plasticity.py
    test_structural.py
    test_persistence.py
    test_checkpoint.py
    test_runtime.py
```

Core simulation modules must not import viewer code. Viewer state must never be required to reconstruct the canonical organism.

---

## 17. Agent work breakdown

### Agent A: geometry and state foundation

Own:

- configuration;
- cell/synapse state containers;
- fixed scaffold generation;
- irregular point sampling;
- spatial indexing;
- device handling;
- geometry and checkpoint tests.

### Agent B: simulation runtime

Own:

- sparse synaptic activity;
- shared cell update;
- canonical lifetime loop;
- stimulation and output ports;
- event logging;
- persistence and runtime tests.

### Agent C: plasticity and structural rewiring

Own:

- weight updates;
- candidate creation;
- pruning;
- resource bounds;
- rewiring events;
- plasticity-control tests.

### Agent D: viewer

Own:

- 3D rendering;
- activity and region display;
- synapse filtering;
- cell/pathway inspector;
- event timeline;
- runtime controls.

Use a documented API rather than reaching into simulation internals.

### Agent E: tasks and online learning

Own:

- structured tasks;
- online updates;
- snapshot evaluation;
- retention measurements;
- experiment manifests.

### Agent F: validation and profiling

Own:

- multi-seed experiments;
- checkpoint/resume validation;
- lesion protocols;
- performance profiling;
- numerical stability review;
- comparison against controls.

Agents should work in dependency order where interfaces are unstable. Do not allow independent agents to replace the canonical runtime loop without coordination.

---

## 18. First implementation order

The first coding agent should implement only M0 and the minimum API needed for later milestones:

1. Create the project and configuration system.
2. Implement CPU/CUDA/MPS device reporting.
3. Generate a simplified fixed brain-shaped volume.
4. Sample an irregular point cloud inside it.
5. Assign coarse region labels.
6. Build sparse geometric neighbourhoods.
7. Render cells and regions in the 3D viewer.
8. Support cell selection and basic state inspection.
9. Add reproducibility and geometry tests.
10. Save and restore the scaffold correctly.
11. Profile the 1,000-cell and 10,000-cell configurations.
12. Stop for review before adding neural activity and rewiring.

Do not begin with grown morphology, distributed compute, a prompt interface, or a human-scale node count.

---

## 19. Long-term global vision

The distant system may become a shared persistent artificial organism:

- its activity and learning continue over long periods;
- structured experience becomes reusable skill;
- regions specialize through shared rules and local signals;
- a compute gate allocates additional processing when useful;
- practice reduces the cost of solving novel variants;
- a stable public interface answers prompts from a recent snapshot;
- asynchronous workers contribute rollouts or proposed updates;
- validated updates become new canonical versions;
- heterogeneous CUDA, Apple-silicon, and CPU workers participate where practical.

A plausible distributed design uses one canonical versioned state, frozen work snapshots, validated returned updates, and stable public-read snapshots. Arbitrary user prompts or worker updates must not directly and immediately rewrite the canonical brain.

This vision is retained as direction, not as a requirement for the first implementation.

---

## 20. Failure modes and review questions

### Failure modes

- Treating every geometric neighbour as a synapse.
- Building an all-to-all radius graph that becomes computationally dense.
- Using a brain-shaped shell without meaningful internal dynamics.
- Resetting cells between tasks and calling the system persistent.
- Claiming rewiring while only hidden channels change.
- Logging final connectivity without recording the events that produced it.
- Confusing increased activity with learning.
- Confusing recovery of appearance with recovery of function.
- Adding channels or cells before diagnosing small-system behaviour.
- Allowing rendering requirements to dictate simulation correctness.
- Making biological claims that exceed the model's assumptions.

### Review questions at every milestone

1. Is the canonical organism still persistent?
2. Which graph carries which signals?
3. What exactly changed during rewiring?
4. Can the run be reproduced and resumed?
5. What is the simplest explanation for the observed behaviour?
6. Is the result stable across seeds?
7. Which resource bounds were active?
8. What evidence would falsify the current interpretation?

---

## 21. Definition of the first useful product

The first useful NCAlive Brain is not the largest or most anatomically detailed version.

It is:

> A persistent, off-lattice 3D NCA running inside a bounded brain-shaped scaffold, with sparse local sensing, directed synaptic pathways, continuous activity, observable plasticity and rewiring, structured stimulation, complete lifetime checkpointing, and an interactive runtime for inspecting how those pathways change.

Once that works, grown development, regional specialization, lesions, online task learning, adaptive computation, and eventually distributed participation can be added without redesigning the underlying organism.
