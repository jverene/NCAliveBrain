# Unified Conductance-Based Spiking Graph NCA (Microcircuit Track)

Status: **active engine track** alongside the untouched legacy `BrainRuntime` (M0–M6) control track.
Repository: `jverene/NCAliveBrain`, branch `main`. Package: `ncalive_brain/microcircuit/`.

> **North star:** NCAlive Brain is a controlled platform for discovering when functionally optimized local rules give rise to persistent neural computation, and for determining whether those mechanisms make valid predictions about biological nervous systems.

Each coherent contribution (emergent plasticity, mechanistic calibration, A/B/C unification comparisons, developmental/response-field scaling laws, circuit statistics, platform instrumentation, etc.) is documented on its own terms with its own evidence and claim ceiling. We do **not** force independent findings into a single paper narrative; if there are 20 contributions, they can become 20 papers.

---

## 1. What this architecture is — and what "unification" does and does not mean

This is a **conductance-based spiking graph neural cellular automaton with mechanistic inductive biases, local plasticity, and real-data calibration hooks**. It is not "just a simple NCA", and putting a mechanism into a channel does not make that mechanism emerge.

Three kinds of unification must be kept separate:

1. **State unification — yes.** Cell and synapse dynamics live in explicit named and latent state tensors (`cell_ch [B, N, C_cell]`, `edge_ch [B, E, C_edge]`), with a channel registry recording each channel's name, units/meaning, decay timescale, laziness, and input-group membership.
2. **Local update interface unification — mostly.** A single `LocalRuleInterface` (`UnifiedLocalRule`) computes cell updates, edge impulses, and (in Reference expansion only, behind flags) birth/prune scores from **strictly local** inputs. Whether cell and edge heads share one MLP trunk internally or use separate small node and edge networks is an **empirical** choice, not a principle. The invariant is: *every dynamic change is local, explicit, and inspected through one consistent state/update framework.*
3. **Scientific emergence — no, not by construction.** Moving STP, calcium-dependent plasticity, homeostasis, neuromodulation, or structural turnover from a Python function into a channel updated by a network does **not** make that mechanism emergent. It changes its representation and training method.

**Canonical description of arms A/B/C:** *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization.* Collective phenomena (assemblies, oscillations, motifs, regional specialization, task strategies, lesion compensation, unexpected uses of free hidden channels) can genuinely emerge even when microscopic biophysics are engineered or distilled.

### Fixed `f_theta` during life (engine-track claim ceiling)

After offline meta-training/calibration, `f_theta` parameters are **frozen during organism life**. Synapses (`s_*`), physiological channels, and unlabelled latent channels continue changing locally during life via forward passes only.

Therefore this track is: **a meta-learned plastic organism whose genetically encoded cellular machinery is fixed, while its synapses and physiological state continue learning locally during life.** It is *not* the strongest original NCAlive ideal in which the learning rules themselves keep changing throughout life.

Consequences enforced in code and tests:
- No runtime backpropagation, no runtime RLS, and no external decoder writes into organism synapses.
- External decoders (ridge probes, linear classifiers) are **observers** fit only on recorded activity of frozen observational clones with frozen `f_theta` and (for pure readout probes) frozen plasticity.
- The legacy `BrainRuntime` (with its own rules, RLS local readout, developmental growth, and M0–M6 milestones) remains untouched as control/fallback.

---

## 2. Orthogonal rule origins: A / B / C / E behind one interface

All arms share the **fixed physical plant**:
- conductance-based membrane integration with exact exponential step over `dt_ms` and physical driving forces (shunting inhibition, reversal potentials);
- AMPA, NMDA (with voltage-dependent Mg²⁺ block), and GABA_A receptor conductances with distinct decay time constants (GABA_B only as an admitted Reference option);
- all-or-none spikes, voltage reset, absolute refractory period;
- **Dale's law by construction**: synaptic strength channels `s_ampa, s_nmda` are gated by presynaptic `is_exc` and `s_gaba` (and `s_gabab` when admitted) by presynaptic inhibitory transmitter identity (`is_gaba` / phenotype channels), with non-negative conductance quanta `s_* >= 0`;
- **causal axonal + synaptic delays**: per-edge integer `delay_ticks = round((length_um / cv_um_per_ms + synaptic_delay_ms) / dt_ms)` stored in a spike ring buffer of length `L = max_delay_ticks + 1`. A spike emitted by source `s` at tick `t` can only deliver conductance to target `i` at tick `t + d_{si}` (`d >= 1` by configuration validation for synaptic edges, or `d >= 0` only for explicit zero-delay test fixtures).

| Arm | `arm` label | `mechanism_origin` | What writes edge state during life | Training signal offline |
|---|---|---|---|---|
| **A** | `A` | `mechanistic_teacher` (or `hardcoded_physics` for plant) | Explicit mechanistic local plasticity equations (e.g. local pre/post traces + local modulator, homeostatic scaling when admitted) | None required (parameters set from literature / calibrated offline) |
| **B** | `B` | `distilled_from_teacher` | Learned local `f_theta` trained to match A's transitions | Regression to A's local state increments (1-step + short closed-loop rollout loss) |
| **C** | `C` | `hybrid_residual` | Fixed mechanistic baseline increment + learned local residual `f_theta` | Functional objective and/or teacher residual + stability regularizers |
| **E** | `E-strict`, `E-assisted`, `E-noLatent` | `meta_learned_functional_objective` | Learned local `f_theta` edge impulses from diet-permitted local inputs only | **High-level functional objective only** (task performance / delayed reward return + bounded rate/stability + energy/resource penalties). Never teacher `Delta s` targets, never eligibility/dopamine equations. |

Arm **B** is not assumed superior to **A** for being more NCA-like. B or C replaces A as default only if it demonstrates a **measured benefit** over A on pre-specified metrics: lower closed-loop rollout drift, better generalization to held-out input spectra/perturbations, faster calibration via differentiability, or faster wall-clock simulation. Otherwise A remains default and the comparison is reported honestly.

### Mechanisms supplied by a teacher are NOT emergent discoveries

If A's teacher already contains an eligibility trace and dopamine gating and B is trained on A's transitions, reward-gated plasticity in B is **distilled approximation**, not emergence of credit assignment. B can still yield emergent *collective* organization and more compact approximations, and we label it `distilled_from_teacher` in every manifest.

---

## 3. Strict E input diets (`input_diet`) and latent time constants

Edge head inputs are assembled **only** from named input groups controlled by `input_diet` masks. Masked groups are **never read** by the head (not merely zeroed after concatenation — the head's input slice for a disabled group is fixed to a constant zero buffer that cannot carry information, and unit tests verify noninterference by randomizing masked source tensors and asserting identical head outputs).

### `E-strict` (exact allowed inputs)

1. **Instantaneous current pre-synaptic arrival event** at this synapse at tick `t`: `pre_spike = 1` iff a spike emitted by `src` at tick `t - d_{src,dst}` arrives at tick `t` (after axonal delay), else `0`.
   - **No `pre_rate`. No `pre_trace` / exponentially filtered pre activity.**
2. **Instantaneous current postsynaptic event** at the soma at tick `t`: `post_spike` (0/1 at tick `t`). No `post_v`, no `post_rate` unless explicitly in an assisted config.
3. **Current synaptic strength(s)** `s_ampa, s_nmda, s_gaba` (only the transmitter-appropriate strength(s) for that edge carry non-zero biological effect, though all `s_*` values for the edge are local edge state).
4. **Unlabelled latent edge channels** `e_lat_0 ... e_lat_{K-1}` (`K = K_latent`, configurable including `K = 0` for `E-noLatent`). These are **not** named `elig`, `tag`, `ca_pre`, etc. There is **no** channel named `elig` or `tag` in `E-strict` edge state or inputs.
5. **Generic environmental modulatory signal** `M_env`: named `M_env` (not `DA`), a scalar (or configured small vector of generic environmental modulatory scalars `M_env_0..`) broadcast identically to synapses (or delivered only through the local post-synaptic cell's `M_local` field — see task spec; in strict delayed-reward tasks `M_env` is a global/scalar environmental outcome signal or local broadcast modulator with no precomputed trace).

Everything else (`pre_rate`, `post_rate`, `pre_trace`, `post_trace`, `elig`, `tag`, `post_v`, STP `u/x`, `ca`, neuromodulator concentrations `DA/ACh/NE`) is **excluded** from `E-strict` edge-head inputs.

### `E-assisted`

`E-strict` plus explicitly listed filtered observations (`pre_rate`, `post_rate`, and/or `post_v`), named in config `input_diet.allowed_groups` and recorded in the manifest. Tests credit assignment **given filtered observations**, not temporal-memory emergence from a memoryless interface.

### Latent time constants `tau_k` and prior ablation

Each latent edge channel `e_lat_k` has a per-channel decay time constant `tau_k` (parameter `log_tau_k`), **learned offline** during meta-training and **frozen at runtime**.

Prior modes (`latent_tau_prior`), all ablatable:
- `"log_spaced"` (default): initial `tau_k` log-spaced from ~5 ms to ~2,000 ms.
- `"uniform_tau"`: all `tau_k` start at the same value (e.g. 50 ms), removing pre-built multi-timescale diversity from initialization (learnable `log_tau_k` may still differentiate during training; a fixed-`tau` variant `learn_log_tau=False` is also supported to isolate the prior).
- `"random_loguniform"`: initial `tau_k` drawn i.i.d. log-uniform in `[5, 2000]` ms per seed.

**Exact claim wording when latent traces carry credit:** *"the network discovered how to use generic multiscale latent state for credit assignment"* — **never** *"temporal memory emerged without any temporal inductive bias"*. The `uniform_tau` and fixed-`tau` ablations quantify how much the initial time-constant distribution prior mattered.

---

## 4. Exact event-driven lazy decay semantics (hard structural condition)

Freezing `tau_k` at runtime is **not sufficient** for lazy decay if `f_theta` applies arbitrary continuous state-dependent residuals every millisecond. Lazy decay is exact **if and only if** lazy channels obey:

> Between touches, lazy channel `k` evolves purely by fixed exponential decay; learned changes happen only as **discrete event-time impulses** at touches.

### State and layout

- `edge_ch` shape `[B, E, C_edge]` stored **unmaterialized** at each row's `edge_last_t[e]`.
- `edge_last_t` int64 `[B, E]`, initialized to `0` at construction and saved verbatim in checkpoints.
- Each lazy channel `k` has fixed decay rate at runtime `decay_rate[k] = 1 / tau_k` (`0` for non-decaying channels such as `s_*`, which are still materialized lazily on touch with multiplier `1.0`).
- Between touches: `z_k(t) = exp(-(t - t_last) * dt_ms / tau_k) * z_k(t_last)` for lazy channels, and `z_k(t) = z_k(t_last)` for non-lazy channels. Unified via `decay_rate[k]` (`0` for non-lazy).
- **No continuous per-ms learned residual is permitted on lazy edge channels.** Learned updates are impulses `Delta z` added at touch ticks only.

### Topology layout for O(active) gathers

Edges are stored sorted by `(delay_ticks, src)` in CSR layout:
- `group_offsets` shape `[L, N+1]`: `group_offsets[d, s] : group_offsets[d, s+1]` are the contiguous edge indices with delay bucket `d` and source neuron `s`. This slice is **contiguous directly in `edge_ch`** — no permutation indirection needed to read or write arrived edges.
- `dst` (`[E]` int64, edge target neuron for each edge in the sorted order), and incoming CSR `dst_offsets` (`[N+1]`) + `dst_order` (`[E]` edge indices sorted by target `dst`), rebuilt only on topology revision (`synapses_revision` bump).

### Touch mask at tick `t` (three sources, unioned without dense `[E]` temporaries where avoidable)

1. **Delayed pre-spike arrivals:** for each delay bucket `d` in `0..L-1`, sources `s` with `spike[s, t-d] == 1` (from ring buffer at `(head - d) % L`) contribute their contiguous slices `[group_offsets[d,s], group_offsets[d,s+1])`. Gathered via vectorized range expansion (`repeat_interleave` on slice lengths + offsets) — cost proportional to **arriving spike edge-events**, never `E`.
2. **Postsynaptic spikes at tick `t`:** incoming edges (`dst_order` slices for cells with `spike[t] == 1`) — natural STDP-like pairing compares delayed pre arrival at the synapse vs somatic spike `t_i` (biological STDP uses post spike arrival at the synapse, which differs from `t - d` only by local dendritic delay; we use somatic `t_i` and document this choice).
3. **Phasic `M_env` onset consolidation + local modulator interval touches:** (a) when `touch_m_env` is enabled (`mod_env` in `allowed_groups`, D29), on every tick where `|M_env * modulator_gain|` crosses `modulator_touch_eps` from inactive to active relative to previous tick (`m_env_prev`), **all edges of that organism are touched once at pulse onset** so stored lazy traces (`elig` or `e_lat_*`) are converted into `s_*`/`e_lat` impulses by the local rule; during the `M_env` plateau only pre/post-active edges are touched, and they still receive current `M_env` in their head inputs. Rising-edge detection depends only on environment `M_env` booleans (exact in lazy and dense — zero float trace thresholds, zero boundary flips, head inputs remain strictly local per edge). (b) When `t % plasticity_interval_ticks == 0` and local modulator source is enabled, incoming edges of neurons with `|M_local_i| > modulator_touch_eps` are touched. This reaches traces written ~150 ms earlier at cue time (which recency-window touches cannot reach), without per-ms O(E) decay passes and with only **one** full-E edge-head pass per phasic reward pulse (~0.25% of ticks for a 20 ms pulse every 400 ms). `modulator_onset_consolidations` counts organism-level onset touches.

`touch_mask` is returned as a sorted unique 1-D tensor of touched edge indices `eids` (deduplicated via `torch.unique` on concatenated candidate indices — never materializing an `[E]` boolean mask unless in the explicit dense reference simulator). Work is `O(|eids|)` plus `O(L)` scalar loop over delay buckets (with `L` small, e.g. `<= 30` ticks).

### Touch operation (both lazy and dense reference execute the SAME logic)

At a touch tick:
1. For `eids`: `elapsed_ms = (t - edge_last_t[eids]) * dt_ms`, `vals = stored[eids] * exp(-elapsed_ms[:, None] * decay_rate[None, :])`.
2. Compute local impulse `delta = rule.edge_impulse(local_inputs(eids, vals, t))` (MLP forward on `|eids|` rows only).
3. Write `stored[eids] = vals + delta` (for non-lazy strength channels clamped to `[0, s_max]` and scaled by transmitter gating at delivery time), set `edge_last_t[eids] = t`.

Edges outside `eids` are **never read or written**.

### Dense-vs-lazy equivalence contract

Reference dense simulator:
- decays `stored` on **all** `E` rows by `exp(-dt_ms * decay_rate)` every tick (`edge_last_t` stays `t` everywhere),
- computes the **exact same `eids` touch set** and applies impulses computed from the **exact same post-decay `vals` and identical local event/modulator inputs** on `eids`,
- never applies impulses or residuals to untouched edges.

Tests assert:
- `float64`: max abs difference `< 1e-12` between lazy unmaterialized state materialized to `t` and dense state after `T` ticks with stochastic spike trains and sparse modulator pulses;
- `float32`: `< 1e-5` (accumulated rounding only) with identical touch counts.
- We do **not** claim lazy and dense are bitwise equal to each other. We **do** claim and test **bitwise-exact checkpoint save/resume of the lazy runtime on CPU** (`edge_ch` and `edge_last_t` saved unmaterialized, ring buffer, RNG states, tick counter all restored exactly).

### Non-O(E) complexity verification (deterministic counters, not wall-clock flakiness)

Instrumented per-tick counters (resettable, checkpointed):
- `edge_rows_materialized` (sum of `len(eids)` at touch ticks + any explicit user-command materializations counted separately),
- `edge_head_rows_evaluated` (rows passed through `f_theta` edge head),
- `dense_all_edge_passes` (must be `0` during normal `step()`; only explicit dense-reference test harness or explicit whole-population `scale_latent_decay` commands increment a separate `explicit_bulk_materializations` counter).

Tests assert over multi-second sparse spiking runs: `edge_rows_materialized < 0.05 * E * T` (and scaling sublinearly with `E` at fixed firing rate — doubling `E` at fixed per-neuron rate increases touches by `~2x`, while `E*T` also doubles, so the *ratio* stays constant and tiny; per-tick edge-MLP evaluations never touch silent, non-receiving, non-modulated edges). Static code audit test asserts no `torch.arange(E)` / full-`E` decay inside the per-tick hot path.

### Offline BPTT training with learnable `tau_k`

During meta-training windows, differentiable dense in-window decay on the active slice (or full window tensor `[B, T_win, E_sub, K]` over a bounded candidate set) is used so gradients `dL/d(log_tau_k)` flow cleanly. At fixed `tau_k`, frozen-rule lazy runtime execution is unit-tested to match the dense formula (`< 1e-5` in float32) for identical inputs and touch schedule.

### Non-retroactivity of `scale_latent_decay`

`scale_latent_decay(channel=k, factor=gamma)` is a **logged, clone-only intervention**:
1. Materialize affected rows (all rows for channel `k`, or rows matching `cell_ids`/`edge_ids` scope) using the **old** `tau` up to current tick `t`, setting their `edge_last_t = t`.
2. Multiply `tau_factor[k]` by `factor` (`gamma`).

**Fixed convention (stated in every command result and report):** `scale_latent_decay(factor=gamma)` literally multiplies the effective time constant: `tau_eff_k = tau_base_k * tau_factor[k]` (`tau_new = gamma * tau_old`). Therefore `gamma < 1` makes the trace decay **faster** (shorter `tau`) and `gamma > 1` makes it decay **slower** (longer `tau`). Materialization uses `decay_rate_eff[k] = base_decay_rate[k] / tau_factor[k]`. After step 1 materializes all intervals up to `t` with the old rate, only intervals strictly after `t` experience `tau_factor[k]`. Unit test: values materialized at `t` are identical with and without the intervention; post-`t` decay follows `gamma * tau_old`.

---

## 5. Two distinct ablation mechanisms built from G0

1. **Input-group masks (`input_diet` / `InputDiet`):** controls which input groups reach the edge head (and cell head where applicable). Tested by noninterference (mutating masked inputs leaves output unchanged).
2. **Clone state interventions (logged commands on branch clones; canonical organism never reset):**
   - `scramble_channel(target=..., mode="zero" | "permute" | "reset_to_init", scope=...)` — materializes target channel to `t` first (for lazy channels, scrambling unmaterialized stale values without materializing would corrupt semantics; we materialize then scramble and reset `edge_last_t = t` for affected rows), then applies mode. `permute` permutes values across edges (breaking synapse-specific trace identity while preserving marginal distribution); `zero` sets to `0`; `reset_to_init` restores initial value distribution draw from a dedicated intervention RNG seeded explicitly (not organism RNG, or organism RNG on the throwaway clone — clone-only so canonical RNG untouched).
   - `scale_latent_decay(channel=k | name, factor=gamma)` — non-retroactive `tau` scaling above.
   - `zero_modulator` / `set_modulator_gain(scale)` — blocks/scales `M_env` / `M_local` reaching plasticity on the clone.
   - `delay_reward(extra_delay_ms)` — shifts future environmental `M_env` delivery by extra delay on the clone.

Every intervention emits an event on the clone's `EventBus`, records pre/post intervention state hashes, and experiments always compare against:
- paired **unperturbed clone** (identical state at branch tick, identical subsequent stimulus seed), and
- **control ablations of other latent channels** (e.g. scrambling `e_lat_j` for `j` not implicated, or `K` rotated channels) so selectivity is measured against non-specific perturbation damage.

---

## 6. Three-level failure diagnostic ladder and the anti-rescue rule

Before interpreting **any** negative `E-strict` result, run the ladder on the **exact same plant, task, sensory drive, and local interface**:

- **Level 0 — Information presence (oracle readout):** fit a non-local ridge decoder on recorded activity (e.g. population spike traces / firing-rate features over a window) of a frozen clone to decode the target/cue/outcome at the task readout delay on held-out streams, well above chance. Validate the ridge implementation on a synthetic signal with known linear decodability first (sanity check must recover near-perfect accuracy before trusting real probes).
  - If Level 0 fails: the target information is not linearly present in the recorded representation (or decoder is broken). Fix sensory drive, stimulus encoding, readout window, or plant time constants. **Do not blame plasticity.**
- **Level 1 — Local mechanistic learnability (arm A):** arm A's engineered local plasticity learns the task online through the **same local synapses and modulatory signal**, verified on frozen clones with frozen plasticity and frozen `f_theta` on held-out stimulus/reward streams, significantly above paired `plasticity_enabled=False` no-learning controls across `>= 5` seeds.
  - If Level 1 fails while Level 0 passes: local plasticity signal/interface/reward gating is insufficient or mis-scaled for this task. Fix A and task/modulator coupling first.
- **Level 2 — `E-strict`:** only when Levels 0 and 1 pass do `E-strict` successes or failures carry scientific meaning about emergent local plasticity.

### Anti-rescue rule (non-negotiable)

**Never "fix" a failing `E-strict` by adding `pre_trace`, `elig`, `pre_rate`/`post_rate`, teacher transition targets, calcium-STDP equations, or named dopamine/tag gating channels.** Doing so creates a **newly named `E-assisted` (or mechanistic) arm** and immediately forfeits any `E-strict` claim.

Permitted bounded diagnostics when `E-strict` fails (each logged in `docs/IMPLEMENTATION_LOG.md` and manifest):
- objective weight scales (task return vs rate bound vs energy penalty);
- reward pulse amplitude, width, baseline, and `M_env` scaling into the edge head;
- reward delay `Delta` and cue duration relative to `tau` prior range and trial period;
- latent channel count `K_latent`, plasticity interval `plasticity_interval_ticks`, meta-learning rate, BPTT window length / truncation horizon;
- initial synaptic weight scale / sensory drive gain (within Level 0/1-verified regime).

If `E-strict` still fails after a **bounded, pre-registered budget** (default `<= 20` short diagnostic meta-training runs), record it as a **bounded negative result** with exact configurations tried, continue controls and the Reference lane, and report prominently. Never silently burn unbounded compute or hide negative arms.

---

## 7. Mandatory D1 controls and D2 causal mechanism identification

### D1 controls (all evaluated with `f_theta` frozen, on frozen clones, frozen plasticity during readout probe unless measuring online acquisition, held-out stimulus/reward seeds plus common probe seed `777`, paired initial weights and seeds)

| Control | Purpose |
|---|---|
| `E-strict` | Primary emergence arm |
| `E-assisted` (with `pre_rate`, `post_rate`) | Tests credit assignment given filtered observations; distinguishes temporal memory from credit gating |
| `E-noLatent` (`K_latent = 0`) | Memoryless edge interface (instant pre/post + `s_*` + `M_env` only); tests whether hidden trace state is necessary |
| `shuffled_M_env` (time-permuted / trial-shuffled reward, same marginal rate & amplitude) | Breaks reward contingency while preserving reward statistics and any Hebbian/homoeostatic bias of `M_env` presence |
| `no_learning` (`plasticity_enabled = False`) | Measures unlearned reservoir/readout baseline on identical initial weights |
| Mechanistic `A` | Positive reference for what engineered local plasticity achieves |

Common **fixed external readout** for comparing task performance fairly: an external linear/ridge observer fit on frozen-clone recorded activity (never writing into the brain), **plus** task-relevant internal behavioural/readout metric where defined (e.g. local output population rate difference or modulated response window). Both are reported so we never confuse an external observer's decoding skill with internal behavioural expression; we report internal expression (e.g. target response-window firing-rate modulation / reward-predictive output signal) as primary behavioural readout and frozen-clone ridge probe as Level 0 / mechanistic diagnostic.

### D2 measurements (only trace-specific claims on arms showing above-chance learning)

1. **Blind latent lag decoding:** from each unlabelled `e_lat_k` alone (and jointly with controls for current `s_*` and current pre/post), decode past pre–post coincidence indicators `pre(t - lag) & post(t - lag + offset)` or `pre(t-lag)*post(t-lag)` at lags `[1, 5, 20, 50, 100, 200, 500]` ms (scaled to `dt_ms`), against **circularly time-shifted permutation nulls** of the target (preserving marginal autocorrelation) and against `E-assisted`/A reference channels. Report decoding `R^2` / AUC above null 95th percentile per channel and per seed.
2. **Empirical trace timescale `tau_emp`:** impulse response of `e_lat_k` (or the linear combination of `e_lat` weighted by how strongly they predict reward-modulated weight change) to a single isolated pre–post coincidence pair (pre spike then post spike separated by task-relevant STDP offset, with all other drive silenced on a clean probe clone). Fit exponential decay `exp(-t / tau_emp)` (with bootstrap CI over trials/seeds). Also test multi-exponential mixture when single-exponential fit is poor (report fit `R^2`; never force a bad single-exponential fit into a precise number without goodness-of-fit).
3. **Scramble selectivity:**
   - `S_sel(k) = [Perf_immediate_loss_scrambled(k) - Perf_delayed_loss_scrambled(k)]` with sign convention made explicit: define `L_delay(k) = Perf_clean_delayed - Perf_scrambled_delayed` (performance loss on delayed task) and `L_imm(k) = Perf_clean_imm - Perf_scrambled_imm` (loss on immediate/zero-delay task or pre-reward baseline). Then `S_sel(k) = L_delay(k) - L_imm(k)`. Positive `S_sel` means scrambling channel `k` selectively hurts delayed credit assignment more than immediate responding.
   - Compare `S_sel` on candidate trace channels `e_lat_k` against **control latent channels** and **permutation-selected random channels** with paired CIs across seeds.
4. **`scale_latent_decay` directional test (pre-registered before running):**
   - Before executing the intervention sweep, write a **pre-registration JSON** (committed or SHA-256 hashed and logged with timestamp before the intervention runs) stating: for channel `k` with estimated `tau_emp`, predicted direction and approximate half-effect delay shift of `Delta_50` (half-maximal learning-performance reward delay) when multiplying `tau_k` by `gamma` (e.g. `gamma = 0.5` and `gamma = 2.0`).
   - Measure `performance(Delta_reward_delay)` curves across a log-spaced delay grid, estimate `Delta_50` (delay at which delayed-reward learning gain drops to half its peak/low-delay gain, via monotone/logistic fit with analytic unit tests on synthetic curves), and compare observed shift to prediction.
5. **`M_env` timing interventions:** `delay_reward(extra_delay_ms)` and post-coincidence `zero_modulator` windows to verify that credit depends on **contingent timing** of `M_env` relative to the trace, not tonic `M_env` level.
6. **Initial `tau` prior ablation:** repeat D1/D2 key metrics under `latent_tau_prior = "log_spaced"`, `"uniform_tau"`, `"random_loguniform"` (and fixed-`tau` non-learnable ablation where compute permits).

Report quantitative correspondence between `tau_emp` (and decoded lag profile) and `Delta_50` / `Delta_50` shifts — e.g. ratio `Delta_50 / tau_emp` across `gamma` conditions with confidence intervals.

---

## 8. Staged convergence (D3) — report each sub-stage as it completes

Never hold results hostage to a full Cartesian matrix. Stage and publish/report each completed stage with `k / n` convergence fractions (a seed/run counts as converged only if pre-registered functional and causal criteria are met, e.g. held-out delayed learning gain above paired shuffled-reward/no-learning threshold AND selectivity `S_sel` above control-channel null):

- **D3a — Independent seeds first:** `>= 6–8` independent meta-training seeds of `E-strict` on the reference minimal plant and task. Report convergence fraction immediately (even if `0/8` or `2/8`).
- **D3b — Architectures and substrates:** narrow vs wide edge head, 1 vs 2 hidden layers; non-laminar random Erdős–Rényi-like local graph vs laminar slab substrate; varied density/degree; **zero-shot size transfer** (`f_theta` trained at `N_train = 256–512` frozen and run at `N = 1,000–4,000` — local rule is size-equivariant by construction, so size transfer tests whether learned plasticity depends on global population statistics).
- **D3c — Task families and noise regimes:** varied reward delays `Delta`, temporal cue-memory variants, delayed XOR (only if Levels 0 and 1 pass on delayed XOR first); stochastic synaptic release ON vs OFF, background Poisson noise variation.

If convergence is low (e.g. `1/5` seeds in a condition), label it verbatim: **"low-convergence / anecdotal — weak evidence for constraint-driven generality"**.

---

## 9. What emergence licenses us to say about real brains (claim ceilings)

Emergence in a model is an **existence proof / candidate mechanism generator**, never proof that real brains use the same mechanism. The valid chain is:

`emergence in model -> candidate algorithmic mechanism -> distinctive risky prediction -> biological test`

Even a perfect convergence + causal ablation result licenses only:

> *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks."*

It does **not** establish what biological evolution did, whether evolution faced an equivalent optimization process, or which molecule implements a trace.

### Level-of-claim table

| Model finding | Reasonable biological hypothesis (algorithmic level) | Unjustified leap (forbidden in our claims) |
|---|---|---|
| Eligibility-like trace emerges in `e_lat_k` under delayed reward | Some local temporary credit-storage mechanism may support delayed learning; predicts specific trace-decay vs reward-delay trade-off | A particular molecule (e.g. CaMKII, PKA, specific mRNA) *is* the trace, or dopamine must implement `M_env` identically |
| Convergence across seeds/architectures/substrates | Given sufficiently similar local constraints, this mechanism is a robust computational solution, not one network's lucky trick | Biological evolution was optimizing the same objective or could not have used other solutions |
| Scramble/`tau` interventions selectively impair delayed learning with predicted `Delta_50` shift | Biological trace candidates should show analogous selective vulnerability to trace perturbation and delay-scaling laws | In-silico lesion of our `e_lat` proves a specific biological pathway is necessary in vivo |
| New-anatomy lesion recovery in Reference lane | Recovery may be function-directed rather than exact blueprint restoration | The same developmental genes control biological regrowth |
| Locomotion-state gain modulation matching Allen running condition | Model captures state-dependent gain relationships out of condition | Locomotion in 2P recordings is a clean causal manipulation (running correlates with arousal, pupil, neuromodulators, etc.) |

### `comparison_type` tag on every biological comparison

Every comparison record and table carries `comparison_type` (and report generators print a **`Claim scope`** column derived from `comparison_type` + `biological_claim_ceiling`):

- `"controlled_perturbation_matched"` — **only** when matched real biological pathway intervention/perturbation data exist for the same pathway and readout;
- `"out_of_condition_natural"` — e.g. locomotion bouts in Allen Visual Coding 2P recordings; valuable held-out natural condition test, **not** clean causal evidence;
- `"in_silico_model_reliance_only"` — lesions/scrambles inside our model showing what the model relies on (e.g. in-silico VIP-pathway lesion); says nothing by itself about biological necessity without matched biological intervention;
- `"unmatched_prediction"` — model prediction without corresponding biological ground-truth measurement yet.

Default `biological_claim_ceiling` is `"algorithmic_level_only"` unless explicit matched biological perturbation evidence is registered in the manifest with data provenance.

### Mandatory result manifest fields

Every experiment manifest JSON saved under `results/mc_experiments/` (and aggregated summaries in `docs/data/`) includes:
- `training_signal` (exact formula/description string, e.g. `"functional_return_minus_rate_and_energy_penalty"` or `"teacher_1step_plus_rollout_regression"` or `"none_mechanistic"`)
- `mechanism_origin` (`hardcoded_physics` / `mechanistic_teacher` / `distilled_from_teacher` / `hybrid_residual` / `meta_learned_functional_objective` / `fitted_to_data`)
- `arm`, `input_diet` (with `allowed_groups` list and `K_latent`), `latent_tau_prior`
- `comparison_type`, `convergence_evidence`, `causal_ablation_evidence`, `biological_claim_ceiling`
- `code_version`, `seed`, `config` (full resolved config dict), `device`, `wall_time_sec`.

---

## 10. Complexity budget and mechanism admission contracts

**Complexity budget:** *"Every added mechanism must pay for itself through a new capability, a necessary calibration target, or a clear experimental comparison."* A 2,000-cell system with one causally understood discovery beats a 100,000-cell system full of plausible, unidentifiable mechanisms.

Rules:
1. Every optional biological mechanism beyond core fixed plant + one local plasticity rule sits behind a feature flag in `MicrocircuitConfig.mechanisms` that is **default `False`** outside its own admission run:
   - `stp` (Tsodyks–Markram `u, x` facilitation/depression),
   - `gabab` (slow GABA_B conductance),
   - `neuromod_fields` (`DA`, `ACh`, `NE` spatial local fields with diffusion/decay; kept separate from generic `M_env` used by E),
   - `extracellular_k` (`K_ext` field with physical spatial buffering),
   - `synaptic_tag` (`tag` + consolidation/capture — Reference only, never in `E-strict`),
   - `spine_turnover` (`spine` stability + structural pruning/birth of synapses on **fixed soma positions** — adult plasticity is synapse/spine turnover, not cortical neurogenesis),
   - `structural_birth` (Gaussian `P(d_lateral, d_depth)` birth with `cKDTree.query_ball_point` radius candidates — **never k-NN truncation**, delays recomputed from length).
2. Before a mechanism is enabled in any default profile, an entry is written to `docs/data/mechanism_admissions.json`:
   ```json
   {
     "mechanism": "stp",
     "question": "Does short-term facilitation/depression improve temporal filtering / matched task performance or required circuit statistics?",
     "expected_gain": {"metric": "...", "threshold_vs_without": "...", "direction": "increase|decrease"},
     "kill_criterion": "...",
     "paired_ablation": "same seed, same initial graph, flag True vs False",
     "status": "proposed | admitted | rejected",
     "evidence": "path/to/summary.json or measured values"
   }
   ```
3. Admission test compares flag `True` vs `False` paired across seeds on the pre-registered `expected_gain` metric and `kill_criterion`. If it fails `expected_gain` or hits `kill_criterion`, set `status = "rejected"`, leave default `False`, record outcome in `docs/IMPLEMENTATION_LOG.md`, and move on. Never leave a mechanism enabled by default because it sounds biological.

**R1 implementation status (D35, updated by D44/D46):** all 8 mechanism flags are **wired and unit-tested** (plus `graph.substrate="v1_laminar"` V1 laminar scaffold with verified Potjans priors and Rudy/VIP taxonomy), all defaulting to **`False`** in base `MicrocircuitConfig` (default plant verified bitwise unchanged in G0 lazy/dense checks). `MicrocircuitConfig.reference_profile(...)` enables only flags with `status == "admitted"` in `docs/data/mechanism_admissions.json` (mechanical default-deny on ledger status). Formal 5-seed admission outcomes (`seeds 21–25`) are stored in `docs/data/mechanism_admissions.json` and `docs/data/mc_r1_admissions_summary.json` and tabulated in `EXPERIMENTS.md` (`MC_R1` block) and D46. Fixture/metric-definition pre-checks ran before official ablations and produced `pre_run_amendment` fields committed in each contract and D44 BEFORE official runs; `expected_gain.threshold_vs_without` and `kill_criterion` were never changed. Where a contract passes the mechanical mean rule on a degenerate/noisy metric (`structural_birth` recovery ratio where True recovery fraction was `0.0` on 5/5 seeds), status stays faithful to pre-registered rule 11 while an explicit `metric_validity_caveat` is stored on the ledger entry and in summary tables — never cite such a pass as evidence of the claimed biological capability without the caveat. Affine equilibrium relaxation (`c + (z - c)*exp(...)`) generalizes lazy decay for mechanistic relaxing states (`stp_x`, `spine`) with exact lazy/dense equivalence tested `<1e-12`; learned lazy channels still decay purely to 0 by `exp`.

---

## 11. Parameter provenance, equifinality, and sensitivity (Reference calibration)

Real connectivity + calcium/2P measurements do **not** uniquely identify all physiological channels (**equifinality**: different parameter combinations produce similar rates, correlations, motifs, and `DeltaF/F` traces).

1. **Provenance ledger `docs/data/parameter_provenance.json`:** every calibrated or structural parameter (or parameter group) tagged:
   - `origin` in `{"fixed_physics", "measured", "literature", "inferred", "free_latent"}`,
   - `source` (dataset name/version + exact query/table, literature URL + table/figure, or optimizer run id),
   - `constraints_summary` (which dataset/statistic constrains it, or "unconstrained by current data"),
   - `value` and (for inferred) `spread_across_starts` / sensitivity.
   Measured quantities are always distinguished from inferred ones. We **never** call the calibrated result *"ground-truth cortical dynamics"* — the phrase *"calibrated model summary-statistic fit"* is used instead.
2. **Multi-start equifinality:** run `>= 4–5` independent calibration starts (different random seeds / initial parameter draws within priors) to comparable summary-statistic fit quality (within a pre-specified fit tolerance or top quartile of runs). Report spread in inferred physiological parameters and unmeasured internal properties alongside variance in fit loss. Low parameter spread + high fit agreement is evidence of identifiability under those statistics; high parameter spread with low fit spread is direct evidence of equifinality and must be stated.
3. **Sensitivity analysis:** local sensitivity (finite-difference Jacobian of summary statistics w.r.t. parameter perturbations, or one-at-a-time sweeps) around calibrated points -> parameter sensitivity ranking per summary statistic (which statistics constrain which parameters and which parameters are unconstrained).
4. **Held-out evaluation:** fit on calibration stimuli/statistics only, then evaluate on:
   - **held-out stimuli** (orientations, contrasts, temporal/spatial frequencies not used in fitting);
   - **perturbations / natural conditions** tagged with the exact `comparison_type` above (locomotion = `out_of_condition_natural`; matched optogenetic/pharmacological pathway perturbations only labelled `controlled_perturbation_matched` if we actually obtain matched biological perturbation data and match the pathway/readout).

---

## 12. External GCaMP observation model (stays outside the brain)

The brain produces spikes and intracellular calcium proxy channels (`ca`, optional `ca_slow` for slow indicator binding dynamics internal to a cell if needed — kept minimal: spike train -> external indicator forward model is cleanest, with optional endogenous `ca` for Reference calcium-dependent mechanisms).

**Observation model (outside brain):** `S(t) -> Ca_indicator(t)` (convolution with indicator binding kernel or 2-state ODE per CASCADE-style kinetics, with rise `tau_rise` and decay `tau_decay` specific to GCaMP6f/GCaMP6s — parameters from Rupprecht et al. 2021 / Chen et al. 2013 cited in `parameter_provenance.json`) `-> F(t) = F_0 * (1 + dF/F * Ca_norm(t))` sampled/integrated over **30 Hz camera frame exposures** (`33.333... ms` bins, optional frame phase jitter) `+` shot noise (Poisson scaled by photon budget) and read noise (Gaussian) options.

Unit tests verify:
- known synthetic spike train -> expected analytic convolution response and peak `dF/F` within tolerance;
- 30 Hz sampling aliases fast spike timing appropriately (a 10 ms vs 20 ms ISI difference is smoothed into camera bins);
- observation model has **zero write access** to brain state (pure function `spikes -> dF_over_f`).

Comparisons to real 2P `DeltaF/F` traces compare simulated `DeltaF/F` to measured `DeltaF/F` (with standard neuropil subtraction / baseline normalization choices documented and matched to Allen NWB processing fields used).

---

## 13. Three non-blocking scientific lanes + theory track on one shared platform

Shared platform (Instrument layer): persistent `MicrocircuitRuntime`, exact checkpoint/resume, cloning, lazy event-driven channels, input-group masks, interventions, `EventBus` logging, channel registry, provenance/admission ledgers.

Lanes are **scientifically independent**: neither lane's scientific gates block the other. Physically they share one Apple M3 (8 CPU cores — 4 performance + 4 efficiency — 24 GiB unified memory, MPS max working set ~19.07 GB), so heavy jobs are interleaved and multi-seed CPU sweeps use bounded `multiprocessing` workers (`torch.set_num_threads(1)` per worker) launched through `ncalive_brain.microcircuit.pool_context.make_spawn_context()` (macOS `taskpolicy -a` executable wrapper giving spawned workers Mach priority ~46 instead of bare-spawn priority ~31 which was starved to ~0.2 CPU-s/s under desktop load — D39). Package files are never edited during running background multi-Pool scripts (which re-import `.py` files when spawning later-stage Pools), and pytest is never run concurrently with heavy pools.

1. **Discovery lane (emergence — starts right after G1, before real-data calibration):**
   Minimal fixed plant -> `E-strict` functional training -> D1 existence proof -> D2 causal mechanism ID -> D3 staged convergence -> D4 biological relevance (risky perturbation predictions with falsifiers and claim ceilings).
   `N_train` small (`256–512` cells) for meta-learning speed; frozen local rule transfers zero-shot to larger `N` (`1,000–4,000`) for size-transfer tests.
2. **Reference (biological-realism) lane:**
   G0/G1 vertical slice -> R1 stepwise mechanism expansion under admission contracts + laminar V1-like µm slab scaffold -> R2 circuit statistics vs spatial/degree-preserving nulls -> R3 A/B/C measured-benefit comparison -> R4 external GCaMP + public real-data acquisition/calibration (provenance, sensitivity, equifinality, held-out stimuli/natural conditions) -> R5 reference continual learning & lesion recovery/unmasking + viewer/API integration.
3. **Developmental theory lane (off critical path — never blocks D or R):**
   Formalizes relationships between perturbation/selection regimes and developmental/plastic responses using measurements from the platform (e.g. functional recovery vs exact-anatomical reformation scaling laws, compensation vs blueprint restoration under resource constraints, frozen-rule size-transfer scaling laws). Uses `grown` legacy track and microcircuit lesion/reorganization runs as data sources without holding up V1 microcircuit or E milestones.

### Biological scaffold facts used in Reference lane (with verified sources)

- **Conductance/LIF constants (Potjans & Diesmann 2014 Table 5, PMC3920768):** `V_reset = -65 mV`, `theta = -50 mV`, `tau_m = 10 ms`, `tau_ref = 2 ms`, `E_leak ~ -65 mV`, `E_AMPA = E_NMDA = 0 mV`, `E_GABA_A ~ -70 mV`; `d_e = 1.5 +/- 0.75 ms`, `d_i = 0.8 +/- 0.4 ms`; `nu_bg ~ 8 Hz` Poisson external background per synapse (per-neuron external input counts ~1,600–2,900 synapses in full density — scaled to our subsampled fan-in by conductance rescaling so total input drive is preserved, documented in provenance).
- **NMDA Mg²⁺ block (Jahr & Stevens 1990, PMID 1697902):** `m(v) = 1 / (1 + ([Mg]_mM / 3.57) * exp(-0.062 * v_mV))` with `[Mg] ~ 1 mM`, `E_NMDA = 0 mV`.
- **Receptor kinetics:** `tau_AMPA ~ 2 ms` (2–5 ms range), `tau_NMDA ~ 100 ms` decay (~2 ms rise approximated or 2-state rise/decay when admitted; default 1-state decay documented), `tau_GABA_A ~ 5 ms`.
- **Laminar composition (Potjans Table 5):** L2/3 ~34.4% of neurons (E fraction ~0.78), L4 ~35.5% (E ~0.80), L5 ~7.7% (E ~0.82), L6 ~22.5% (E ~0.83); connection probability anchors (L2/3e->L2/3e 0.101, L4e->L2/3e 0.044, L2/3e->L5e 0.100, etc.) used as priors checked against local Gaussian `P(d)` rather than treated as exact on tiny patches.
- **Interneuron taxonomy (Rudy 2011 PMC3556905; Tremblay 2016 PMC4980915):** GABAergic interneurons (~20% of cortical neurons) comprise non-overlapping PV (~40%), SST (~30%), and 5HT3aR (~30%) groups; **VIP is a co-expressed subset of 5HT3aR** (~40% of 5HT3aR, i.e. ~12% of IN / ~2.4% of all neurons — we use `vip_expr` co-expression fraction of 5HT3aR configurable around 0.4). Represented via phenotype/class channels `c_PV, c_SST, c_5HT3aR` and continuous `vip_expr`, **not** a fake disjoint `PV/SST/VIP` partition. PV fast-spiking non-adapting vs pyramidal adapting profiles can be assigned via `adapt` (AdEx-style adaptation conductance only if admitted — in G0/G1 plain conductance-LIF with fixed per-class parameters is used; per-class adaptation parameters enter R1 with provenance).
- **Disinhibition / VIP circuit context:** Fu et al. 2014 (*Cell* 156:1139–1152, PMC4041382) VIP disinhibition gain control; Niell & Stryker 2010 locomotion modulation in visual cortex (URL verified before citing directly). VIP lesions in silico are always tagged `in_silico_model_reliance_only`.
- **Spatial connectivity & motifs:** Gaussian lateral connectivity `P(d)` (Miner & Triesch 2016 LIF-SORN PLOS Comp Biol `10.1371/journal.pcbi.1004759` uses Gaussian half-width ~200 um on 1000x1000 um; Potjans eq. 2/4 area scaling `C ~ 1/(pi r^2)` with lateral Gaussian). Reciprocity and motif enrichment **must** be tested against **spatial/degree-preserving null models** (edge swaps within distance bins preserving in/out degree and spatial distance distribution), because inhomogeneous `P(d)` alone (Jensen's inequality / common-neighbour geometry) boosts reciprocity and clustering above Erdős–Rényi chance (Miner & Triesch 2016; Song et al. 2005 PLOS Biol `10.1371/journal.pbio.0030068`).

---

## 14. Compute and meta-learning plan on Apple M3 (24 GiB)

Measured hardware: Apple M3, 8 CPU cores, 24 GiB unified RAM (`hw.memsize = 25,769,803,776` B), MPS recommended max working set `19,069,665,280` B (~19.07 GB), ~230 GB free disk at start.

- Meta-training bottleneck is sequential BPTT steps and kernel-launch overhead on tiny tensors, not parameter memory.
- **Batched mini-organisms:** tensors `[B, N, C]` with `B = 16–32` organisms per batch. Shared topology per batch (independent initial `s_*` weights, sensory drives, and RNG draws per batch element) avoids ragged tensors. Local rule `f_theta` is shared across all `B` and all edges/cells (`[B, N, C]` flattened to `[B*N, C]` for MLP calls).
- **Meta-training plasticity schedule for BPTT:** during differentiable training, evaluate edge-head impulses on a bounded candidate set per window/interval (e.g. active pre/post touched edges gathered with fixed-cap `K_upd` or padded masked slices per plasticity interval `dt_plast` = 5 ms) so BPTT graph shapes are static and small. Runtime uses exact dynamic-size lazy gathers with frozen `f_theta` (numerical equivalence at fixed `tau` unit-tested on unpadded touched sets).
- **Surrogate spike gradients** (straight-through / sigmoid or atan surrogate on membrane threshold crossing, Neftci et al. 2019 arXiv:1901.09948) only during offline meta-training; at runtime spikes are exact `v >= theta & refractory == 0` with reset.
- **Truncated BPTT:** windows of ~200–400 ms detached between windows (`detach()` on cell and edge tensors and `edge_last_t` treated as integer offsets within window), so credit assignment horizon is explicit and recorded (`bptt_horizon_ms`). Report task reward delays both **inside** the BPTT horizon and **beyond** it (longer delays than BPTT window that still generalize at frozen test time are especially informative about self-organized trace dynamics rather than backprop-through-time memory alone — and we state BPTT horizon explicitly so nobody confuses backprop's temporal credit with emergent runtime credit!). This is an important honesty point: **offline BPTT has its own temporal horizon; emergence claim is about what the *frozen local rule* does at runtime from instantaneous inputs, not about BPTT having no temporal credit.**
- **Device benchmark first (G0d):** microbenchmark CPU vs MPS on the actual batched BPTT step (e.g. `B=16, N=256, E~12k, T_win=50` ticks) before committing meta-training device. Small-op Metal dispatch overhead on MPS often makes CPU faster for tiny per-ms ops. Do not rely on `torch.compile` on MPS unless benchmarked working. Record wall-time per meta-update and peak memory for CPU and MPS in `docs/PERFORMANCE.md` and `docs/data/mc_device_benchmark.json`.
- Multi-seed CPU experiments run via `multiprocessing` with `torch.set_num_threads(1)` per worker (up to ~6 concurrent workers leaving headroom on 8 cores).

---

## 15. Vertical slice (G1) scope — explicit boundary before expansion

Built first and tested before any R1 mechanism expansion:
1. Fixed positions for `N` cells (`N = 1,000–4,000` default slice; `N = 256` supported for tests/meta-training), positions fixed (adult slice, no soma neurogenesis).
2. Sparse excitatory/inhibitory connectivity (~20% inhibitory for generic slice; local Gaussian `P(d)` profile or configured radius without 32-NN truncation; total edges ~`N * 30–60` — subsampled from full cortical density with conductance rescaling documented in provenance).
3. Conductance-based membrane dynamics (`dt_ms = 1.0` default, exact exponential integration; `dt_ms = 2.0` tested against `0.25 ms` reference before optional use).
4. AMPA, NMDA (with Mg²⁺ block), and GABA_A conductances only.
5. Axonal + synaptic delays via ring buffer (per-edge integer ticks).
6. **One local edge-plasticity mechanism** in arm A: mechanistic local pre/post trace-modulated rule gated by local modulator `M_local` (derived from local `M_env` / teaching signal on output-relevant population or global reward `M_env` — exact formula documented), multiplicative/additive bounded updates on transmitter-appropriate `s_*` keeping `0 <= s <= s_max` and Dale's law.
7. Named cell/edge channels (`v`, `g_ampa`, `g_nmda`, `g_gaba`, `refrac`, `ca` optional trace, phenotype `is_exc`/`is_gaba` + class channels; edge `s_ampa`, `s_nmda`, `s_gaba`) plus a **small number of free hidden channels** (`cell_h_0..` and/or unlabelled `e_lat_*` — named and registered, never sent in per-frame viewer deltas).
8. Common `LocalRuleInterface` + `InputDiet` + lazy event-driven materialization.
9. Checkpointing (exact CPU bitwise resume) + `EventBus` event logging + clone/intervention API.
10. **One simple temporal task** selected after Level 0 oracle check: primary candidate `delayed_reward_cue` (brief sensory cue of class A vs B followed after delay `Delta` by outcome/modulator signal `M_env` whose sign/timing depends on cue and required action, testing whether synapses store cue information across the delay and gate plasticity by delayed `M_env`), alternative `delayed_xor` if needed and passing Level 0/1. Selection rationale and Level 0/1 numbers documented in `docs/EXPERIMENTS.md` and `docs/IMPLEMENTATION_LOG.md`.
11. Direct mechanistic baseline **A built and evaluated together with the slice** (per approved plan: build mechanistic baseline and smallest unified vertical slice together; do not distill B before A and the slice run stably).

Gate to leave G1 (must all pass and be committed/pushed):
- plant parameter sweep produces stable asynchronous-irregular-like spontaneous activity (no silence extinction, no global seizure-like synchrony blow-up; target mean excitatory rates ~1–8 Hz and ISI CV ~0.7–1.3 in unforced windows, measured and recorded in `docs/data/mc_g1_plant_sweep.json`);
- Level 0 oracle decoder above chance on held-out streams (ridge sanity check passes `>= 0.99` on synthetic signal);
- Level 1 arm A frozen-clone held-out learning gain above paired no-learning controls across `>= 5` seeds;
- closed-loop stability over long free-running window (no NaN, bounded rates/weights, finite membrane voltages);
- exact bitwise CPU checkpoint resume mid-run and frozen-clone probes leaving canonical state and RNG bit-identical;
- full `pytest` (legacy + new) green.

---

## 16. Non-goals / explicitly out of scope for this track

- Distributed volunteer compute, public prompt interfaces.
- Whole-brain native neuron densities over 1 mm³ (~10^8 synapses) on a 24 GB laptop.
- Multicompartment cable-equation PDE morphology (point neurons with conductance synapses + dendritic delay approximations).
- Poiseuille capillary hemodynamics / vascular flow simulation (vascular dataset columns ignored for microcircuit dynamics).
- Explicit gene-transcription / molecular signalling cascade ODEs (developmental/molecular priors are absorbed into fixed phenotype parameters or latent channels — labelled `free_latent`/`inferred`, never claimed as molecular ground truth).
- Continuous adult cortical neurogenesis in mature microcircuit slices (developmental soma growth remains in legacy track; microcircuit structural plasticity is synapse/spine turnover on fixed soma positions).

---

## 17. Living measured-status and artifact index (updated as lanes finish)

All numbers below are measured outcomes in tracked `docs/data/*.json` and rendered in `docs/EXPERIMENTS.md` with `Claim scope` columns (enforced by `tests/test_mc_markdown_tables.py`). Biological ceiling everywhere is `algorithmic_level_only` (`controlled_perturbation_matched` count `0`).

- **G0 / G1 (vertical slice & lazy physics):** lazy/dense diffs `<1e-13`, materialized rows `<1%` of `E` per tick, `0` dense passes, bitwise CPU checkpoint/clone. G1 vertical slice (`N=1000`) L0 `8/8` and L1 gain `+5.03 Hz` pass. D1 ladder on `N=256, deg=32`: L0 acc `0.8146`, L1 gain `+10.45 Hz` (`perm p=0.00391`), `ladder_pass=True`. (`docs/data/mc_d1_ladder.json`, `MC_G1`, D28–D33.)
- **R1 (8 mechanism admission contracts, official 5 seeds `21–25`):** all 8 mechanically `admitted` on unchanged `threshold_vs_without`/`kill_criterion` (D44 pre-run amendments committed first). **Caveats carried permanently:** `structural_birth` admitted on `False`-arm noise (True `recovery_fraction=0.0` on 5/5 seeds; `metric_validity_caveat` recorded — never cite as functional-recovery evidence); `synaptic_tag` large seed variance (`sd 0.955 Hz` vs mean `0.931 Hz`, only `2/5` seeds >= `0.5 Hz`); `stp` deterministic PP50 facilitation `1.0628` (`std=0`). Base `MicrocircuitConfig` keeps all 8 flags `False`; `reference_profile()` follows `is_admitted` mechanically. (`mechanism_admissions.json`, `mc_r1_admissions_summary.json`, `MC_R1`, D44–D46.)
- **R2 (V1 laminar scaffold circuit statistics vs ER and spatial degree+distance-bin nulls):** AI-like background (laminar E `4.38 Hz`, CV `0.875`); reciprocity enrichment over ER (`2.72×`) collapses to `1.04×` vs spatial nulls (`generic` `2.06×` -> `1.003×`); clustering `1.039×`; Potjans 8-pop rate Pearson r `0.319` (narrow model rate range caveat). (`mc_r2_summary.json`, `MC_R2`, D48.)
- **R3 (A vs B distilled vs C hybrid residual):** B supervised fit excellent (`val norm MSE 0.0039`) but fails closed-loop drift (`final |rate_E diff|` `4.19–91.78 Hz` vs `<2 Hz` gate across 4 regimes), runs slower (`0.73×` A ticks/s), and fails surrogate calibration benefit (`B_calibration_efficiency_benefit=False`). C residual (`bptt_horizon_ms=480 ms` offline BPTT, `f_theta` frozen in life) neutralizes A's local learning (`gain -0.004 Hz` vs A `+10.35 Hz`). **A remains default** (`B_adopted_over_A_default=False`, `C_adopted_over_A=False`). (`mc_r3_summary.json`, `MC_R3`, D49.)
- **R4 (external GCaMP + Allen 2P real-data calibration):** CEM 5-start fit on VISp `three_session_A` primary session (`wkf 516878322`): held-out TF norm MSE `1.065` vs baseline `178.96` (`5/5` starts beat baseline, all 4 held-out TFs improve), cross-session zero-refit norm MSE `1.944` vs `185.79`. Fine `R(ori)` tuning shape NOT reproduced (mean Pearson r `-0.335..+0.229` though amplitude RMSE improved). Equifinality supported (`param CV 0.382 > 0.20`, held-out spread `0.139 < 0.5`, `n_comp=4` — internal parameter non-uniqueness despite matched outputs). Sensitivity dominated by `q_bg_e`/`ext_e_hz`. Locomotion `out_of_condition_natural`: `ΔdF/F` direction matches `6/6` but `Δcorr` direction fails (`+0.009..+0.029` model vs negative real); `start_2` silent subpopulation (`L2/3 sub spike rate=0`) hidden by summary dF/F fit. MICrONS CAVE programmatic access blocked by Google OAuth (`AuthException`/302 login HTML — recorded, never bypassed); public static MICrONS CSVs + Allen `ProjectionStructureUnionize` used for priors. (`mc_r4_calibration.json`, `parameter_provenance.json`, `mc_r4_cem_results.json`, `mc_microns_cave_access_record.json`, `MC_R4`, D47.)
- **R5 (frozen-rule continual learning, L4E->L23E and VIP lesions, API/CLI/viewer):** `A` continual block-reversal relearning supported (`paired late ON−OFF +1.153 ± 0.533 Hz`, one-sided perm `p=0.015625`, `6/6` seeds, `f_theta` bitwise unchanged, monotonic no-reset life, probes on frozen clones); `C` not supported (`-0.085 Hz`, `p=0.719`, low-convergence label). `L4E->L23E` 50% lesion: birth arms exceed `no_learning` (`+0.61..+0.85 Hz`) but NOT beyond `synaptic_plasticity_only` (`birth − plasticity_only` `-0.081..+0.163 Hz`, two-sided `p=0.22–0.75`); exact lost-pair reformation `<0.35%` while gross births scale `150/600/1200`; pre-lesion ridge accuracy `0.344` and acute O-rate deficit `0.122 Hz` explicitly caveat recovery readout as rate drift, not validated function restoration. VIP incoming-excitatory lesion (`in_silico_model_reliance_only`) shows null model reliance on O rate. Microcircuit runtime adapter (`MicrocircuitRuntime`, `serve-mc`/`headless-mc`, viewer `cell_class` mode and named-field inspector, `online_learning` rejected HTTP 400) integrated alongside untouched legacy. (`mc_r5_continual_lesions.json`, `MC_R5`, D45, D50.)
- **Verification & viewer gates:** legacy `check_acceptance.py` **24/24**, legacy browser E2E **15/15**, microcircuit browser E2E **20/20** (`mc_viewer_e2e_summary.json`), full pytest passing with committed-artifact tests (`test_mc_e2e_and_acceptance_artifacts.py` guards acceptance and E2E JSONs). D1 frozen primary & D2–D4 discovery lanes tracked in `DESIGN_DECISIONS.md` D41+ and `EXPERIMENTS.md` `MC_D1`–`MC_D4` blocks as they complete.

### D1 frozen-primary outcome update (measured after section 17 index was first written)

`E-strict` frozen S1 primary on 8 fresh seeds `21–28` is a **bounded negative existence result at this meta-training budget**: `0/8` converged, `above_chance_vs_no_learning_preregistered=False` (`cont−no_learning` `+0.022 Hz` on 777 `p=0.469`, `-0.662 Hz` on ind), verbatim low-convergence label recorded; `E-assisted` and `E-noLatent` also `0/8` (`above_chance=False`). Mechanistic teacher `A` on the exact same plant/task/seeds is positive (`+8.318 Hz` vs `no_learning` `p=0.0039` on 777 and `+7.978 Hz` on ind, `6/8` pass full `<45 Hz` convergence gate, ridge target acc `0.944`) — environment and local interface are learnable, but the meta-learned E rules learned net `s_ampa` depression (`0.798 -> 0.065` mean end `s_ampa`) rather than `M_env`-gated credit assignment. `diagnostic_search` stays `12/20`. All D1–D3 `E` results on `E-strict` primary therefore carry this negative baseline context (no emergence claims unless a separately pre-registered future budget passes gates). Full numbers in `EXPERIMENTS.md` `MC_D1`/`MC_D3` and D54.

### D2 measured outcome update (causal mechanism ID on `E-strict` non-learning primary baseline)

D2 ran on `E-strict` seeds `21–28` (arm pre-declared in D53 before D1 life outcomes). D1 above-chance gate `False` -> `baseline_above_chance_learning_for_trace_claims=False` and `emergent_strict_latent_mechanism_claim_licensed=False` (all trace readouts descriptive/negative only). `tau_emp == tau_base` on all 8 channels (`r²=1.000`, engineered lazy decay consistency, not emergence); `lag` max mean AUC sep10 `0.557–0.583` weak above nulls; scramble target `e_lat_0` `S_sel=0.0` below random null95; menv outcome block drop `+0.095 Hz` (`p=0.469`); pre-registered `scale_latent_decay` (`Delta_50` censored `no_positive_reference_gain` on all conditions, `all_predictions_pass=False`, interpreted uninterpretable per prereg fallback caveat); `tau` prior ablation (5 conditions, seeds `21–24`) all `0/4` and `above_chance=False` with exact `0.0` fixed-`tau` drift (prior/learnability not the bottleneck). `diagnostic_search` remains `12/20`. Full results in `MC_D2`, `MC_D2_TAU_PRIOR`, D55–D57.

### D3 and D4 measured outcome updates (complete)

- **D3 staged convergence (all sub-stages `completed` / `completed_reported_immediately_after_D1` in `mc_d3_convergence.json` and `MC_D3`):** D3a `E-strict` `0/8` (`E-assisted` `0/8`, `E-noLatent` `0/8`, `A` mechanistic `6/8`). D3b `E-strict` `k/5`: baseline `0/5`, narrow `0/5`, wide `0/5`, layers contrast `1/5`, `v1_laminar` `1/5`, sparse `0/5` — every cell `<0.5` verbatim low-convergence label and `uninterpretable_due_to_ladder_failure=False` (all D3b ladders passed and matched `A` refs converged `5/5` on all 3 graph substrates at `p=0.03125` floor). Zero-shot frozen `f_theta` size transfer (`SHA-256` exact, `0` budget runs) `0/5` at `N=1000` and `0/5` at `N=4000` (with L0 target-size oracle `0.53`/`0.525` and A ref attenuation caveats, D60). D3c: clean E negatives on laddered `delay_plus30ms` (`0/5` E vs `5/5` A ref, laddered `cue_amplitude=6.0`) and `stochastic_release_0p7` (`0/5` E vs `5/5` A ref); `delayed_xor` **skipped per rule 8** (`L0` failed `l0_acc=0.550`, `0/8` seeds passing L0, `0` E runs); `background_noise_plus25pct` `0/5` E explicitly **interpretation-limited** in prose because matched `A` reference also failed (`above_chance=False`, `0/5`, mean probe rate `72.06 Hz` all seeds >45 Hz) even though the L0-only oracle gate file passed (`uninterpretable_due_to_ladder_failure=False` reflects L0 JSON field only — distinction documented in D61). Overall D3 result: no `E-strict` condition achieved above-chance local credit assignment at this frozen meta-training budget; `diagnostic_search` remained `12/20` (no rescue tuning). Verbatim label wherever `<0.5`: `"low-convergence / anecdotal — weak evidence for constraint-driven generality"`.
- **D4 biological relevance (`mc_d4_predictions.json`, `MC_D4`):** 6 falsifiable predictions with `alternative_explanation`, `falsifier`, `biological_test_sketch`, validated manifests, and `biological_claim_ceiling="algorithmic_level_only"`, `controlled_perturbation_matched_count=0`. Four model-only predictions (`P1–P3` trace hypotheses on negative `E-strict` baseline, and `P6` R5 anatomy-vs-function scaling) carry biological `passed_falsifier_test=None` (NOT tested on matched biology, never counted as pass) and explicit negative model-side evidence where measured (`P1` `scale` prereg `all_predictions_pass=False`, `P2` target `S_sel` below random null95, `P3` outcome block `p=0.469`). Two real-data summary tests on the teacher-calibrated `A` model survived their stated summary falsifiers (`P4` held-out TFs `[1,4,8,15]` Hz mean norm MSE `1.065` vs `178.96` baseline, 4/4 improved, 5/5 starts better; `P5` zero-refit cross-session `1.944` vs `185.79` tagged `out_of_condition_natural` with `"NOT a clean causal perturbation"` scope), with **post-hoc threshold timing explicitly disclosed** (`test_preregistration_status` starts with `"posthoc..."`). Full details D61–D63.


---

## 18. Minimal plasticity ladder (P0–P3) and `REP-A` measured outcomes (post-freeze section; appended after D1–D4 freeze)

Added after mentor review of D1–D4: freeze baseline & negative results, add no biological features, do not tune full benchmark, build minimal plasticity ladder (P0 one synapse immediate reward, P1 one synapse delayed reward, P2 several competing synapses, P3 minimal recurrent circuit), run representability diagnostic explicitly NOT labelled E, retain `no_learning` / permuted-reward (`shuffled_M_env`) / `zero_modulator` controls, locate first point where functional-only learning fails. Full pre-registration (plus Pre-Run Amendment A1 committed before official gate seeds were touched): [`LADDER_PREREGISTRATION.md`](LADDER_PREREGISTRATION.md). Decisions D64–D72. Frozen baseline tag `baseline/pre-ladder-freeze` (`4bf8575`); machine-enforced hashes in `tests/test_mc_ladder_freeze.py` keep all plant physics, `MechanisticRule`/`LearnedRule`, lazy decay, touch sets, `functional_objective_loss`, `diagnostic_budget.py`, `provenance.py`, `config.py` byte-identical to `4bf8575`, micro `mc_e_diagnostic_budget.json` byte-frozen (`diagnostic_search = 12/20`, total runs `76`, `frozen_primary_sha256 = 235c0104…`), all 8 biological mechanism flags `False` everywhere, and baseline result JSONs unchanged. `DESIGN_DECISIONS.md` and `IMPLEMENTATION_LOG.md` are append-only by byte prefix.

Measured artifact index (all `docs/data/` tracked, all manifests pass `validate_manifest`, `_contains_forbidden` absent everywhere, `comparison_type="unmatched_prediction"`, `biological_claim_ceiling="algorithmic_level_only"`, `controlled_perturbation_matched_count=0`):

| Artifact | Content | Headline measured outcome |
|---|---|---|
| `mc_ladder_baseline_freeze.json` | Baseline commit/tag, protected runtime SHA-256s, immutable result JSON SHAs, append-only doc byte prefixes | Baseline `4bf8575` & micro `12/20` budget frozen; machine-verified |
| `mc_ladder_calib.json` + `mc_ladder_calib_amendment_a1.json` | Two-stage L0 & A `mech_lr` calibration on calib seeds `201–203` only (`0` E runs); Pre-Run Amendment A1 selection | Calib pass: P0 `mech_lr=0.004`, P1 `0.007`, P2 `0.001`. P3 failed extra-strict `3/3` calib filter despite positive mean A gains; A1 advanced P3 `mech_lr=0.0005` to binding fresh-seed official L1 gate (mechanically verified). |
| `mc_ladder_official_gates.json` | Official L0 & L1 on fresh `61–66` (`n=6`), `P3_ff` contextual L0 on P3 | **P0** L0 `1.0`, L1 `+53.33 Hz` (`p=0.015625`, E rate `24.86 Hz`) pass; **P1** L0 `1.0`, L1 `+53.33 Hz` (`p=0.015625`, E rate `14.11 Hz`) pass; **P2** L0 `1.0`, L1 `+19.27 Hz` (`p=0.015625`, E rate `36.54 Hz`, A selectivity pass) -> **`ladder_pass=True` on P0/P1/P2**. **P3** L0 `1.0`, A gain `+47.19 Hz` (`p=0.0156`) BUT failed `<45 Hz` E rate stability (`82.56 Hz` mean, 3 seeds `113.6–145.9 Hz`); `P3_ff` L0 `ro_bins_all` also `1.0` (`full−ff=0`), `ro_bins_q≈0.5` -> `ladder_pass=False`, **P3 E & `REP-A` skipped (`0` runs)**, `uninterpretable_due_to_ladder_failure=True` (D65). |
| `mc_ladder_budget.json` | Separate append-only ladder budget ledger (never touches micro budget) | `ladder_preregistered_primary`: `24/32` entries (8 per rung on P0–P2, `0` on P3); `ladder_representability`: `18/24` entries (`6` per rung on P0–P2, `0` on P3); `ladder_diagnostic_search`: `0/20`. Unique `(purpose, rung, seed)` enforced, pre-registered seed sets enforced, failed/pre-pool abort attempts retained in `attempts` (entries 1–8: attempts 1–2 `failed_or_aborted` before any epoch -> attempt 3 `completed`). Budget git-verified in HEAD & `origin/main` before each rung. |
| `mc_ladder_summary.json` (+ `EXPERIMENTS.md` `MC_LADDER`) | `E-strict` frozen-primary life controls vs paired `A` reference on seeds `41–48`, and `REP-A` distilled life on `41–46` reusing paired A/E records | **`E-strict` `0/8` converged on all three clean rungs** (`above_chance=False`, group existence `False` on all, verbatim low-convergence label on all): **P0** (`delay=0`, `bptt_horizon_ms=180`): `cont q_ro` `0.00 Hz` vs `nl +40.0` (`cont−nl = -40.0 Hz` all seeds), `s_ampa` end `0.058` cont / `0.069` shuf / **`0.088` zero_mod** (modulator-independent depression; A `s_end` `1.323` cont vs `1.000` zm, A `cont−nl` `+34.74 Hz` `p=0.015625`, `6/8` conv). **P1** (`delay=45 ms`, `bptt=320 ms`): `s_ampa` end `0.187` cont / `0.186` shuf / `0.219` zm (`q_ro` all `0` vs `nl +40`), A `s_end` `1.419` cont vs `1.000` zm and A `+40 Hz` (`p=0.015625`). **P2** (`bptt=280 ms`): `cont` ≈ `shuf` (`cont−shuf q_ro = 0.00 Hz`, Δ vectors match to ~0.002), large anti-selective churn on active uncorrelated synapses (`uncorr abs Δs` `1.28` vs small target change, `target` signed `Δs` `-0.33`, `target−other` `-0.11`); A selective (`tgt +0.065`, `oth -0.092`, `uncorr abs` `0.033`, `cont−nl` `+19.17 Hz` `p=0.0039`, `8/8` functional 5-part). |
| `REP-A` blocks in `mc_ladder_summary.json` | Supervised A `s_ampa`/`s_nmda` trajectory distillation into **identical `LearnedRule` architecture/strict `E-strict` config** (`120` updates, `lr=3e-3`, `B=8`); `arm="REP-A"`, `mechanism_origin="distilled_from_teacher"` — **never emergence** | Constructive partial representability of **positive potentiation & above-`no_learning` functional gain**: P0 `REP-A` `s_ampa` `1.0→1.215`, `q_ro cont−nl = +31.23 Hz` (`p=0.03125`, `above_chance=True`, matches A `cont q_ro` within `1.75 Hz`, rate `23.3 Hz`); P1 `s_ampa` `1.0→1.272`, `cont−nl` `+30.88 Hz` (`p=0.03125`, recovers ~77% of A `+40 Hz` gain, rate `13.2 Hz`), val `corr` `0.928`/`0.959`, `Δs` sign agreement `1.0`. **Yet `M_env` gating fails in `REP-A` on all rungs**: `REP-A` potentiates equally/more in `shuffled` & `zero_modulator` on P0/P1 and fails gain/selectivity on P2 (`val nRMSE` `0.75`/`0.56`/`0.73`, `0/6` per-seed converged mechanical label). Pre-registered mechanical `bottleneck_class` strings kept verbatim; `rep_a_*_descriptive` flags reported alongside (D69–D71). |
| `mc_ladder_update_timing.json` | Zero-training read-only tick attribution of exact `s_ampa` impulse `ds` on `M_env≠0` vs `M_env==0` ticks during 40 contingent life trials on frozen rules (seeds `41–46`); A exact-zero `m==0` `ds` positive control passed; conservation `<1e-3` verified | `A` `ds` on `m==0` = **exact `0`** on all rungs. `E-strict` P0 `Δs` `-0.947/edge = -0.202 (m≠0) + -0.745 (m==0)` (`51%` gross `|ds|` on `m==0`; P1 `-0.630` on `m==0`). `REP-A` P0 `Δs` `+0.215 = -0.056 (m≠0) + +0.271 (m==0)` (`81%` gross `|ds|` on `m==0`; P1 `+0.308` on `m==0` and `-0.036` on `m≠0`, `84%` gross `|ds|` on `m==0`) — **both functional `E` and distilled `REP-A` placed dominant impulses on non-modulator touches rather than `M_env`-gated updates**. |

**Ladder conclusion and first failure point:** `first_point_of_failure` = **`P0`** (`E_strict_functional_existence_failure`, measured `E` rungs completed `["P0", "P1", "P2"]`, skipped `["P3"]`). `E-strict` functional-only meta-training at the pre-registered primary budget fails already on one synapse with immediate reward, by modulator-independent AMPA depression, not by delayed trace bridging or selectivity per se. The `LearnedRule` class CAN express positive potentiation and above-no-learning functional gain (`REP-A` constructive proof on P0/P1), so pure potentiation incapacity is refuted; however **neither functional meta-learning nor 120-update supervised distillation learned `M_env` reward gating** within these pre-registered budgets. Per anti-rescue rule 4 and mentor instructions, no `M_env` hard gate/traces/rates were added to `E-strict`, no diagnostic-search runs were spent on tuning (`0/20` ladder search, micro stays `12/20`), and full-microcircuit `E-strict` was never run. Even a future positive `E-strict` would only license *"Hand-specifying an eligibility equation is not necessary for this mechanism to arise in this class of functionally optimized artificial networks"* and *"the network discovered how to use generic multiscale latent state for credit assignment"* (multiscale `tau` prior stated; BPTT horizon stated); biological ceiling remains `algorithmic_level_only` (`comparison_type="unmatched_prediction"`).


---

## 19. Mode reclassification — engineering validation before scientific interpretation (supersedes interpretation stance of §18 while preserving every number and JSON)

Section 18's measured numbers, tables, budget counts, and labels remain verbatim accurate for the exact frozen configs they ran, and all underlying JSONs are byte-pinned during engineering mode (`tests/test_mc_eng_freeze.py`). **What is explicitly superseded is the scientific framing of those 120-update negative runs.** Per user/mentor directive, 120-update results and a frozen diagnostic budget preserve recorded negative measurements for those configs; they are **not** valid grounds to conclude that reward-gated plasticity does not emerge. Until the five engineering definition-of-done gates (`EG-1`..`EG-5` in [`ENGINEERING_VALIDATION.md`](ENGINEERING_VALIDATION.md)) and the end-to-end causal gradient audit pass, **the project scientific status is `engineering_not_validated` ("the engineering is not ready"), not non-emergence and not emergence.** Engineering pre-audit already identified concrete objective misalignment in §18's functional targets (`tgt_high_hz=25 Hz` below untrained `Q` rate `40 Hz` on P0/P1, and `25/0 Hz` targets vs untrained `125 Hz` on P2), explaining why the functional objective rewarded suppression while mechanistic `A` potentiated. Engineering mode consumes `0` experimental-search budget on development seeds only, freezes all prior science ledgers and JSONs byte-for-byte, and only after passing EG1–EG5 freezes implementation and runs a fresh pre-registered immediate-reward scientific evaluation on untouched seeds `7000–7007`.

---

## §20. Engineering validation mode outcome (D73–D92, development seeds only, `is_scientific_result=False`)

**Status at close of this engineering-validation batch:** `engineering_dod_all_pass = False`, `scientific_conclusion = "engineering_not_ready_or_in_progress"` (`docs/data/mc_eng_validation_summary.json`, computed mechanically by `eng_archive.compute_mechanical_dod` as `EG1 and EG2 and EG3 and EG4 and EG5 and audit`). Prior 120-update `E-strict` ladder negatives are reclassified **`engineering_not_validated`** (numbers and labels preserved byte-identically in pinned JSONs; neither evidence of non-emergence nor validated positive). Scientific budgets remain byte-identical (`diagnostic_search` microcircuit E `12/20`, ladder search `0/20`); all `MechanismsConfig` flags remain `False`; `7000–7007` reserved fresh scientific seeds were never run, read, or probed (`tests/test_mc_eng_acceptance.py`).

Gate outcomes (all on development seeds, all gates pre-declared or explicitly pre-amended and committed before the runs they govern — E-N1–E-N13 in `docs/ENGINEERING_VALIDATION.md`):

| Gate | Mechanical result | Key measured evidence (JSON artifacts in `docs/data/`) | Claim scope |
|---|---|---|---|
| EG-1 supervised gate (`ENG-SUP`) | Pass (`EG1_group_pass=True`, `2/3` models on unchanged `EG1_THRESHOLDS`) | `mc_eng_sup_v7_eval.json` (`v7`): `r3120` `R2=0.8956, gate_idx=0.9481, train_R2=0.9179`; `r3122` `R2=0.9381, gate_idx=0.9626, train_R2=0.9441`; `r3121` `R2=0.8847, train_R2=0.8888` (only `train_R2` `<0.90`); `3/3` `converged_stop`. | Supervised teacher-distillation representability diagnostic only (`distilled_from_teacher`), never E emergence |
| EG-2 closed loop `20,000` ms | Pass (`EG2_group_pass=True` `3/3`; `both_groups_pass=True`; 2/3 models pass all individual checks on both gates) | `mc_eng_closed_loop_v7_eval.json`: `corr_A` `0.981–0.991`, `mean s_end E` `3.598–3.820` vs A `3.802` (`|diff|` `0.017–0.204` vs `<=0.25`), `q_ro` gain `+219.0` to `+226.0 Hz` vs A `+226.87 Hz`, `4/4` stable on E-N3 A-consistent pre-amended bounds (paired A self-stable `4/4`; pre-amendment justified by proven contradiction of v1 bounds excluding A on `4/4` seeds, D77). | Engineering closed-loop stability/tracking diagnostic only |
| EG-3 functional only from random init until convergence | Fail on `n_seeds_5part_converged_ge_6` only (`n_seeds_5part=0/8`; `n_meta_converged_stop=8/8`, `above_chance_vs_no_learning=True`, `f_theta` unchanged `8/8`) | `mc_eng_func_eval.json` (`eng_func_official_v1`): `8/8` `converged_stop=True` at `1025–1400` updates (`max=2500`), EMA ratios `0.112–0.184` (`<=0.60`), precondition `0.2684` (`<0.75`), targets `90/0` fixed constants, `cont` `q777` mean `88.42 Hz` vs `nl` `40.00 Hz` (`+48.42 Hz` gain, `>0` on `8/8` on `777` and `ind`), `80`-trial extended life `above_chance=True`. Verbatim low-convergence label preserved: `low-convergence / anecdotal — weak evidence for constraint-driven generality`. | Functional-only meta-learning on dev seeds; `above_chance` mechanical flag is not claimed as emergence |
| EG-4 modulator dependence | Fail (10 of 11 checks fail; only `s_end_cont > s_init_nl` passes) | `mc_eng_func_eval.json`: `cont` `s_delta` `+0.6018` vs `shuf` `+0.6174` and `zm` `+0.6284`; `cont−shuf` `777` `-2.63 Hz` (`p=1.0`), `cont−zm` `777` `-10.53 Hz` (`p=0.906`); `shuf`/`zm` gains over `nl` are `105.4%`/`121.7%` of `cont` gain (require `<30%`). Paired `A` reference `7/8` 5-part and `above_chance=True`. | Functional-only failure of `M_env` gating under this frozen `P0` objective, not a general non-emergence claim |
| EG-5 system integration | Pass (`EG5_pass=True` all checks) | `mc_eng_eg5_official.json`: CPU trial-20 `save_checkpoint_file` / fresh engine+task `load_checkpoint` to trial 40 bitwise state/RNG/probe equality `8/8`, `f_theta` unchanged `8/8`; canonical clone immutability `8/8`; stream gains positive `8/8` and `>=3/5` streams `8/8`; MPS gain positive `8/8` and `mean|gain_mps - gain_cpu| = 0.0 Hz`, `f_theta` bitwise unchanged, finite states and 10-trial plasticity-ON updates execute on MPS `8/8`. | Runtime engineering integration correctness only |
| Causal-path audit | Pass (`audit_end_to_end_causal_path_pass=True`) | `mc_eng_final_audit.json`: 5/5 items pass (`item1` `s`/`e_lat` diff `0.0` on `8/8`; `item2` AST no `tbptt_detach` calls, FD `cos=0.9978` & min rel err `0.00008`; `item3` task grad share `1.0`, `M_env` Jacobian norm `0.0713 > 0`; `item4` `8/8` predicted direction and probe diff; `item5` target timing and cue-0 `loss_task` `2500.0 < 3386.67`). | Engineering gradient/rollout causality verification only |

Scientific interpretation and next decision required:
- The fixed `E-strict` `LearnedRule` interface and lazy plasticity runtime are **sufficient and stable**: they represent A's `M_env`-gated rule (`EG1` supervised) and sustain it in 20,000 ms closed loop (`EG2`, `corr_A` `~0.98–0.99` and matched readout gains), survive integration (`EG5`), and have fully verified gradient and rollout plumbing (`audit`).
- Pure functional-only meta-learning on frozen immediate-reward `P0` **does learn local potentiation** that beats `no_learning` (`8/8` meta-converged and `above_chance` True), but learns **`M_env`-redundant cue/plasticity policies** where `shuf` and `zm` also learn (`cont` not above `shuf`/`zm`). Code-grounded cause (D87): on `fixed_c_plus=0` `P0`, `M_env` is a delayed deterministic function of cue identity arriving after `ro`, so functional `loss_task` is gauge-symmetric across `M_env` vs `m_env==0` touch partitions within inter-`ro` gaps and favors a wide cue-time Hebbian basin.
- Unblocking EG-4 on a functional-only emergence track requires **changing task reward contingency so `M_env` carries non-redundant credit information** (e.g., outcome/effect-contingent reward of the kind described verbally as P0 in mentor's ladder ("reward depends on the appropriate increase or decrease in that connection's effect"), or a multi-cue-synapse plant where rewarded cue identity varies). That is a task/plant design change beyond the governing "freeze the current plant and E-strict interface" instruction. Therefore work stops here before implementation freeze for science, before `POST_ENG_SCI_PREREG.md`, and before any fresh seed `7000–7007` or delayed-reward run — reported back for user/mentor decision with all artifacts, checkpoints (float32 archive `mc_eng_learned_checkpoints.json`), and tests committed and pushed on `main`.

---

## §21. Outcome-feedback (`OF`) Option-1 track on frozen P0 — bounded engineering outcome and close-out (D93)

Opened under mentor's Option-1 directive after D92 to replace redundant `M_env` with post-readout, outcome-contingent signed feedback `M_env` via a separate `LadderTask` subclass (`OutcomeFeedbackTask` in `of_task.py`) while keeping the frozen P0 plant, `E-strict` `LearnedRule` interface (5 strict input groups, `K_latent = 8`, `mech_edge_traces = False`), one-synapse engineering test, probes (`y_target = cue == c_plus`), prior budgets, and `LadderTask` unchanged. All runs were engineering-only (`is_scientific_result = False`, zero experimental-search budget on both scientific ledgers, which remained byte-frozen). Full pre-registrations and amendments `OF-A1`–`OF-A5` are in `docs/OUTCOME_FEEDBACK_TRACK.md` (§8) with pre-run ledger reservations committed and pushed before every pilot batch.

Budget and seed discipline enforced in code (`of_ledger.py`, `of_gates.py`) and verified by tests:
- Hard cap of `20` pilot meta-training runs on pilot seeds `3200–3203` (pre-reserved atomically on disk before training and marked completed only after result JSON written). Ledger finished at exactly `20/20` (`20` completed pilot runs, `0` official dev acceptance runs).
- Dev official acceptance seeds `3300–3307` were never reserved or run (`prepare-official` hard-requires a pilot JSON with `pilot_advance_pass = True` via `load_passing_pilot_hp` and locks `hp` verbatim from that passing pilot).
- Fresh scientific seeds `3700–3707` were never used and no scientific prereg or scientific budget ledger (`OUTCOME_FEEDBACK_SCI_PREREG.md`, `mc_of_sci_*`) was created. Old reserved `7000–7007` were never touched. Candidate block `3600–3607` was retired permanently after one accidental 1-update smoke episode on `3600` in unit testing before any pilot ran (`OF-A1`; artifact SHA-256 recorded and file deleted; `3600–3607` hard-refused by all subsequent OF training guards).

Measured pilot outcomes (all `E-strict` strict 5-group configs, `f_theta` frozen and bitwise unchanged in life on all seeds, `4/4` meta-converged stops per pilot; source JSONs `docs/data/mc_of_func_pilot_ofp_v{1..5}.json` and summary `docs/data/mc_of_track_summary.json`; exact float32 weights for all 20 checkpoints in `docs/data/mc_of_learned_checkpoints.json`):

| Pilot | Feedback / training variant | `cont - nl` `q777` mean Hz (`777` perm `p` at `n=4`) | `cont - shuf` `777` mean Hz | `cont - zm` `777` mean Hz | `shuf` / `zm` gain ratio over `cont` (cap `<0.30`) | `n_5part` (of 4) | Low convergence label | Pilot triage | Claim scope |
|---|---|---|---|---|---|---|---|---|---|
| `ofp_v1` | Calcium target error fixed `c_hi` (`bptt_horizon_ms = 270`) | `+60.0` (`0.0625`) | `-10.0` | `0.0` | `1.167` / `1.000` | `0` | Yes (verbatim) | Fail | Engineering pilot on dev seeds only, not scientific evidence |
| `ofp_v2` | Exogenous `{80,120}` Hz block targets, unbroken `1080` ms BPTT | `+50.0` (`0.0625`) | `-10.0` | `0.0` | `1.200` / `1.000` | `0` | Yes (verbatim) | Fail | Engineering pilot on dev seeds only, not scientific evidence |
| `ofp_v3` | Two-quanta `{40,120}` Hz targets, alternating life blocks | `+35.79` (`0.0625`) | `+15.79` | `+5.79` | `0.559` / `0.838` | `1` | Yes (verbatim) | Fail (partial gating) | Engineering pilot on dev seeds only, not scientific evidence |
| `ofp_v4` | `Q_ema` `alpha=0.5` `M_env`, block `bin_ids`, life `r_lo` on `{0,2,4}` | `+70.0` (`0.0625`) | `+30.0` | `+60.0` | `0.571` / `0.143` | `2` | No (null) | Fail (`shuf` gain ratio and `cont-shuf` `p`) | Engineering pilot on dev seeds only, not scientific evidence |
| `ofp_v5` | Continuous-lifetime carry across updates, 40-trial `val` | `+43.68` (`0.0625`) | `+23.68` | `+3.68` | `0.458` / `0.916` | `1` | Yes (verbatim) | Fail | Engineering pilot on dev seeds only, not scientific evidence |

What this establishes vs what remains open:
- Instrumentation and task contract: `M_env` stayed out of membrane physics (bitwise non-plastic invariance under forced `M_env = +5` vs `-5`), post-readout timing `[40,55)` strictly after `ro` `[15,40)` held, active `M_env` matched normalized target-minus-observed-rate error exactly (`0.0` max error for raw rate variant; exact smoothed identity for `Q_ema`), blank feedback varied across occurrences, `shuf` feedback had zero mean and matched magnitude scale, and mechanistic `A` learned modulator-dependently on OF feedback (confirming L1-style learnability of the feedback channel; paired `A` references also run on every pilot life evaluation).
- Functional-only learning: `E-strict` learned persistent local potentiation beating `no_learning` on all 5 pilots (`cont - nl` mean positive in `5/5` pilots, positive on all 4 seeds in all 5 pilots; `f_theta` unchanged in life), and learned a genuinely `M_env`-coupled plasticity branch by `ofp_v3`–`ofp_v5` (positive `corr(ds, M_env)` around `0.5–0.7` on `M != 0` touches in `ofp_v4`, positive `cont` `m_onset` net `ds` and near-zero/negative `shuf` `m_onset` net `ds`).
- Remaining bottleneck: the `m_env == 0` spike-touch branch was never silenced; it retained net positive `ds` over 40-trial life and gave `shuf` (and `zm` except in `ofp_v4`) enough additional potentiation to exceed the `<30%` relative gain cap and `p < 0.05` / per-seed `5part` requirements. `ofp_v4` is the closest result (every `EG4` direction/relative check passed except `shuf` gain ratio `0.571` and `cont-shuf` `777` perm `p` from two exact ties on 4 seeds). Official `EG3`/`EG4` 8-seed gates, `CL_LONG` official pass gate, `EG5`, audit, and counterfactual gates on official dev seeds were **not run** because official dev acceptance was never reserved.
- Status and interpretation ceiling: **`of_engineering_dod_all_pass = False`**, **`scientific_conclusion = "engineering_not_ready_or_in_progress"`** (computed mechanically by `of_gates.compute_of_dod` in `docs/data/mc_of_track_summary.json`). This means engineering did not reach DoD within the pre-declared bounded pilot budget — it is **not** evidence that modulator-gated plasticity fails to emerge in general, and makes no biological claim (`comparison_type = "unmatched_prediction"`, `biological_claim_ceiling = "algorithmic_level_only"`). Prior scientific and engineering negative numbers remain preserved byte-identically with their D73/D92 `engineering_not_validated` framing.

Candidate directions for a future explicitly user-authorized track (documented only — NOT executed, no budget or seeds reserved):
1. Meta-optimization / credit-assignment for suppressing non-modulator touch updates: since the residual failure is specific `ds` on `m_env == 0` rows, a new pre-registered engineering protocol could test (with user approval for a fresh pilot budget and new dev seeds) training regimes that explicitly expose `m_env == 0` plasticity branches to non-stationary contingencies where pre/post-only rules incur large future `loss_task` (e.g., within-block outcome reversals or target regimes where pre-event-only updates are counterproductive at longer horizons), or meta-objective terms explicitly regularizing non-modulator-touch plasticity magnitude if the mentor is willing to amend "functional objective ONLY" to include a named plasticity-energy/modulator-sparsity regularizer (`loss_energy` currently penalizes `s_*^2`, not `ds` magnitude on `m_env==0` touches — changing that would be an explicit objective design choice, not an emergence claim unless labelled accordingly).
2. Supervised representability check on OF feedback (labelled `REP-A` / `ENG-SUP`, never `E`): distil `A`'s OF plasticity into `E-strict` on OF task to measure closed-loop `cont > shuf/zm` of `E-strict` class on this exact feedback (separates any remaining rule-class/plant question from pure meta-optimization search difficulty), then test whether functional training initialized near or regularized toward such structure finds it — labelled representability/diagnostic, not spontaneous emergence unless from random init with functional objective only.
3. Any fresh scientific evaluation requires its own pre-run preregistration, hard-capped scientific ledger, implementation hash freeze, and fresh untouched seeds (never `3300–3307`, `3700–3707` unless explicitly assigned and still untouched at freeze time — currently `3700–3707` ARE still untouched and available only for a future pre-registered frozen OF protocol if DoD is first passed on fresh dev acceptance seeds under an authorized new budget).


---

## §22. Arm A mainline persistent 3D (`A3D`) engineering program (post-D93 user-directed track — E off critical path)

Started 2026-12-31 by explicit user direction: mechanistic arm A is runtime default; E experiments and E meta-training are completely off the critical path (`0` E runs in this track); one canonical organism per lifetime with no resets between experiences; A shared rule parameters/equations fixed during life (`MechanisticRule` has zero `nn.Parameter`s; local forward-pass state channels `s_*` and mechanistic traces update); plasticity and structural changes local and inspectable; every synapse creation, deletion, and above-threshold weight-change impulse logged; no new biological mechanisms enabled (`MechanismsConfig` flags stay `False` on all A3D configs; A3D uses `K_latent = 0` and the 7 mechanistic groups `A_MECHANISTIC_GROUPS` including `"mod_env"` for M_env onset touches); no real-data expansion, distributed compute, or human-scale targets; viewer developed alongside runtime from Step 2 onward (Step 7 hardens rather than starts it).

Full pre-run charter, freeze boundaries (19 code files, `AGENTS.md`, immutable JSONs, budgets/ledgers, append-only prefixes), minor-issue resolutions M1–M16, seed map (`ORGANISM_SEEDS_ALL` 39 seeds in `[1_000_000, 1_003_000)` and stride-70 stream slots in `[1_006_000, 1_009_000)`, disjoint from all prior JSON integers and protected seed sets), and pre-declared Step 1–7 gates: [`A3D_MAINLINE_PROGRAM.md`](A3D_MAINLINE_PROGRAM.md). Measured step tables: [`A3D_MAINLINE_STEP_RESULTS.md`](A3D_MAINLINE_STEP_RESULTS.md). Decisions: D94– in `DESIGN_DECISIONS.md`.

Claim ceilings unchanged from §1/§9/§12: A is mechanistic (`mechanism_origin = "mechanistic_teacher"`, canonical A/B/C label *"distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"*), never emergent plasticity. Model learning/curriculum analyses use `comparison_type = "unmatched_prediction"`; in-silico lesions/scrambles use `"in_silico_model_reliance_only"`; `biological_claim_ceiling = "algorithmic_level_only"` and `controlled_perturbation_matched` count `0` everywhere.

### A3D Step 1 measured status (complete — advance gate `True`)

`docs/data/mc_a3d_step1_a_reference.json` (`step1_advance_gate_pass = True`, pre-run spec SHA `4e29a050…`, Pool on clean commit `9684e28`, wall `679.21 s`, `0` worker errors):
- P0 (`delay=0`) and P1 (`reward_delay_ms=45 ms`) re-run on committed gate seeds `61–66`: L0 records, per-seed A `life_arms` (all 4 modes, all fields), and recomputed `l1_summary` all reproduce committed values with **`0` mismatches**; A `cont−nl` `q_ro` gain `+53.33 Hz` (`p=0.015625`, `6/6` converged on both rungs). `no_learning` and `zero_modulator` `s_ampa` bitwise unchanged; continuous `tick` exact with zero resets.
- R5 block-reversal A (`seeds 1–6`) reproduces committed `per_seed_full` and `by_arm.A` with **`0` physical/aggregate/scientific-manifest mismatches**: paired late ON−OFF `+1.1526 ± 0.5333 Hz`, `p = 0.015625`, `frozen_rule_continual_learning_supported_preregistered = True`, `plastic_off` weights untouched, monotonic no-reset lifetime, probes leave canonical state untouched.
- Checkpoint/resume and hashes: deterministic `life_init` regeneration hashes matched 18/18 seeds; `.pt` life-init/mid-life/post-life checkpoints saved locally (gitignored, file SHA-256 + physics SHA-256 recorded in JSON); mid-life resume bitwise on 12/12 P0/P1 seeds and 6/6 R5 seeds (R5 resumed mid-trial at `tick = 6123`) with `lifetime_step` restored (never 0).
- 3D bridge (`N=120`, 6 coarse regions, `MechanisticRule` via unchanged `LocalRuleInterface`, `K_latent=0`): A runs on `MicrocircuitEngine` without E meta-training or E module imports (clean subprocess `sys.modules` verified free of `meta`/`ladder*`/`eng_func`/`of_*`/`fastapi`/`server`); `contingent` `s_ampa` delta `+0.157` vs `shuffled` `-0.077` and exact `0` on `no_learning`/`zero_modulator`; `M_env` non-plastic bitwise invariance True.


## §23. A3D Step 2 pre-official-gate calibration and scaffold-prior boundary (Amendment A1 / D96, appended before official Step 2 gates)

- Step 2 runs **arm A only** (`MechanisticRule` via `InstrumentedMechanisticRule`, `K_latent=0`, all `mechanisms` flags `False`, zero BPTT `bptt_horizon_ms=0.0`). E stays completely off the critical path and all E budgets and 19 pinned `.py` files remain byte-untouched. One canonical `A3DOrganism` (`B=1`) lives continuously on fixed off-lattice 4,000-cell somas with `lifetime_step = engine.tick` never reset between trials or manual stage selections.
- Initial topology includes documented local Gaussian radius-ball + regional projection prior **and** a fixed direct sensory-patch-to-readout projection prior (`sensory_readout_direct_per_o=12` uniform from the sensory patch pools) — fixed anatomy prior before tick 0, not experience-grown structure and not label information. Step 3 adds bounded local rewiring as a separate explicit runtime condition with `no_learning` and `weight_only` controls.
- Primary L1 behavioural readout is D1's `o_anticip_diff_hz` (`[58, 90)` pre-outcome contrast `cont - no_learning` on frozen clones) and L0 view is per-cell `o_preout_bins` ridge; `o_ro_diff_hz` is also reported. D1 grid selection and fresh-gate rules (`run_ladder`/`level0_worker`/`level1_worker`) govern `--part calib` and `--part gate`; official gates run once on untouched `A3D_GATE_SEEDS` at pre-committed `frozen_config_sha256` and are never overwritten. Full specification in `docs/A3D_MAINLINE_PROGRAM.md` §7.


## §24. A3D Step 2 fixed 4,000-cell 3D scaffold — official L0 and L1 learning gates passed (D96–D97, algorithmic-level arm A result)

- On fixed off-lattice 4,000-cell 6-region `Topology` (`E = 127937`, conductance-based `MicrocircuitEngine` plant, Dale delivery, distance-dependent delays `1..14` ticks in fixed `ring_L = 24`, lazy local A updates via unchanged `LocalRuleInterface`), mechanistic arm A passes fresh-seed L0 and L1 on frozen `config_sha256` (`cd6b0d3423feaa4f...`):
  - L0 per-cell `o_preout_bins` ridge target acc mean `0.6833` (`4/6` seeds pass D1 per-seed rule on never-plastic clones, `weights_frozen_bitwise` True).
  - L1 continuous non-reset 40-trial life vs paired `no_learning`: frozen-clone `o_anticip` gain `+6.6139` Hz on `777` (`p = 0.015625`) and `+5.6037` Hz on `ind` (`p = 0.015625`), `6/6` seeds positive on both streams, with `shuffled_M_env` and `zero_modulator` contrasts positive and `no_learning`/`zero_modulator` weights bitwise unchanged.
- Interpretation ceiling: A is mechanistic (`MechanisticRule` local traces + `M_env` modulation; zero rule parameters; `bptt_horizon_ms = 0`). This certifies a working mechanistic learning baseline in the 4,000-cell 3D runtime — the prerequisite platform for Step 3 bounded structural rewiring and Steps 4–6 continual life, organization analysis, and lesion/recovery tests. It is **not** an emergent-plasticity claim and **not** a biological-dynamics claim (`comparison_type = unmatched_prediction`, `biological_claim_ceiling = algorithmic_level_only`).



---

## §25. A3D Step 2 lifetime stability, bitwise mid-life resume, and viewer closure; Step 3 local rewiring boundary (D98–D99)

- Fixed 4,000-cell soma positions and scaffold topology remain fixed in Step 2; `weight_only` `100,000`-tick life (`100,000 ms` at `dt=1 ms`, `period=120 ms` trials, `0` resets) stays finite with overall E rate `16.55 Hz` and preserves a learned frozen-clone `o_anticip` discrimination (`+8.47 Hz` on `777`, ridge `o_preout_bins` acc `0.975`) after resuming bitwise from tick `40,000` to `100,000`. Window-local transients (`60.12 Hz` E-rate burst and `s_ampa` mean dip to `0.0034` in window `20k–30k ms` before recovery) are recorded as measured non-stationarity of continuous mechanistic plasticity under fixed contingency — relevant motivation for measuring early-vs-late and stage-by-stage dynamics in Steps 4–5 rather than assuming stationary rates. Claims remain model-only mechanistic A (`comparison_type = unmatched_prediction`, `biological_claim_ceiling = algorithmic_level_only`).
- Step 3 adds experience-dependent synapse birth and pruning on fixed somas ONLY inside explicit `weight_plus_structure` (or explicitly toggled `structural_enabled=True`) runtime conditions (`A3DStructuralOperator` in unpinned `a3d_structural.py`, committed via `A3DOrganism.commit_rewire` and `reassemble_edges`). A rule equations remain byte-pinned `MechanisticRule` (`InstrumentedMechanisticRule` observes impulses without modifying deltas). New synapses start weak (`s_ampa = 0.05` or `s_gaba = 0.05` by transmitter, Dale law preserved, `s_nmda` set by fixed `nmda_ratio_init`), never carry pre-existing weights/traces (all traces `0`, `edge_birth_step = t`), and do not reset `cell_ch`, `spike_ring`, `tick`, `m_env`, or non-structural RNGs. Local candidate balls use `cKDTree.query_ball_point` Gaussian radius weighting (`proj_w > 0` hard gate, never k-NN); cross-region `proj_w == 0` pairs and dead-endpoint edges are hard-pruned and never born; synapse count, in/out degree, total wiring length, per-event candidate evaluations, per-event births, and per-event natural prunes are hard-capped and checked every event.
- Every synapse creation, pruning, and qualifying weight impulse is written to bounded rotating plain-text JSONL and summarized on `EventBus` (`synapse_creation` / `synapse_pruning` per cause with exact `ids.count`), with viewer `created_edges`/`pruned_edges` deltas, `synapses_revision` refresh, and `birth_step` age fields. Checkpoint/resume with rewiring must be bitwise identical on CPU across mid-interval, boundary, and post-rewire save points because operator RNG use is confined to checkpointed `org.rng_struct` and operator per-event state is stateless (all mutable counters/history live in checkpointed `org` fields). Prior R1 `structural_birth` mechanism admission and its control-noise measurements are excluded as evidence (`r1_structural_birth_admission_used_as_evidence = False`). Full pre-run parameter and gate lock is `docs/A3D_MAINLINE_PROGRAM.md` §8 (Amendment A2). No E experiments, E budgets, or biological mechanism flags are enabled.

---

## §26. A3D Step 3 bounded local rewiring outcome and Step 4 lifelong-curriculum boundary (D100–D101)

- Step 3 demonstrated that local synapse birth and pruning on fixed 4,000-cell somas can run continuously with mechanistic arm A under strict mechanical bounds (no duplicates/autapses, `proj_w == 0` cross-region bans enforced, degree/synapse-count/wiring-length/candidate/birth/natural-prune caps inviolable, one canonical `commit_rewire` permutation per structural tick, zero resets of `cell_ch`/`spike_ring`/`tick` across rewire, bitwise CPU checkpoint/resume across mid-interval, exact-boundary, and post-rewire checkpoints, and complete per-edge JSONL plus EventBus summaries). Newborns start weak by transmitter (`0.05`), Dale gating preserved, `K_latent = 0`, all biological `mechanisms` flags `False`. Prior R1 `structural_birth` admission evidence remains excluded (`r1_structural_birth_admission_used_as_evidence = False`).
- Behavioural result is descriptive and mixed: `weight_plus_structure` and `weight_only` both learned `assoc_A` over `no_learning` (`+7.31 Hz` and `+6.55 Hz` `o_anticip` gain, `p_two = 0.03125`), but `weight_plus_structure - weight_only` was small and not significant (`+0.77 Hz` `o_anticip`, `p_two = 0.375`). Over `100,000` ticks on seed `1,000,301`, `weight_only` reproduced Step 2 longrun metrics while `weight_plus_structure` showed a `79.2 Hz` window E-rate burst and degraded final probe discrimination (`o_anticip` `1.53 Hz`, ridge `0.575`) despite bounded rates and caps at life end. Under rule 1 unification != emergence and rule 12 claim ceilings, this is **mechanistic plasticity plus engineered local rewiring** (`algorithmic_level_only`, `unmatched_prediction`) — neither emergent structural computation nor evidence of biological rewiring efficacy. Step 4 tests whether richer non-reset lifelong curricula reveal useful organization or transfer, with equal emphasis on negative, forgetting, and non-reset results.
- Step 4 also enforces full-lifetime inspectability of logs: Step 3 showed that a low per-impulse logging threshold (`0.02`) churns millions of records and loses `~97.5%` to bounded rotation before life end. Step 4 pre-declares `major_weight_ds_threshold = 0.5` with `32` bounded `16 MiB` segments and a zero-drop advance check so every synapse creation, deletion, and qualifying major weight impulse of a life remains on disk. `episodic_reset` in Step 4 is explicitly a control-only cell-activity state reset at fixed trial-block boundaries (never weights, topology, or lifetime clock) tagged `control_only = True` in events; biological soma positions and cell identities never move or reset.


## §27. A3D Step 4 pre-official Amendment A3b boundary — fallback routing, bounded log retention, and rule-9 frozen readout (D102)

- Arm A only (`MechanisticRule` frozen shared parameters, `K_latent=0`, all `mechanisms` flags `False`, `bptt_horizon_ms = 0.0`, no runtime backprop/RLS/decoder writes). Label remains *"distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"* — never emergent biophysics. Step 4 uses `MechanisticRule` mechanistic teacher; no E code or E experiments on critical path or run at all (`e_experiments_run = 0`).
- Sequence experience (`k=6`) uses pre-declared `fallback_routing` (`source_localization` on disjoint `cue_set=3` patches) because sequence L0 ridge decodability on calib seeds was `0.488889 < 0.55` (negative L0 finding reported openly; `AGENTS.md` rule 8 three-level failure ladder respected — never interpret task failure on an L0-undecodable target). User Step 4 explicitly permits sequence or routing.
- Log retention is an instrumentation requirement for full-lifetime inspection: inner-loop flush in `RotatingJsonlLogger` bounds per-segment byte overshoot to one `<= 64 KiB + 1 line` chunk and `event_log_max_files = 96` bounds retained disk per life (`~1.8x` byte headroom over calib `wps`), with zero-drop and exact newline conservation gated per row. Logger never consumes simulation RNG; A shared parameters and all plasticity equations unchanged.
- Behavioral gate #1/#2 unchanged; #3/#4 read learning/adaptation from rule-9 frozen clones (`plasticity=False`, weights bitwise frozen during probes, `canonical_unchanged_all` True) on paired `777` streams versus `no_learning` rather than oscillatory online `last10` windows. Original A3.8 online `last10` diagnostics remain recorded verbatim under `details.original_A3_8_online_last10_diagnostic_NOT_gated`. Forgetting (e.g. `B_map` drop during return-A) is measured and reported, never gated to zero and never hidden. All Step 4 biological claim ceilings remain `algorithmic_level_only`, `comparison_type="unmatched_prediction"` for task/control comparisons (in-silico perturbations only in later Steps 5/6 tagged `in_silico_model_reliance_only`). Full pre-commit pytest: `369 passed, 1 deselected (exit code 0, 256 s wall)`.


## §28. A3D Step 4 Amendment A3c — label-mirror probe prohibition and non-redundant reversal readout boundary (D103)

- Frozen-clone probes with different `probe_c_plus_override` on the same `cue_set` and `stream_seed` share bitwise-identical neural activity (`probe_c_plus_override` alters only `y_target`, never `cue`, `rewarded`, or `m_env`) and produce exactly negated class-mean differences. Treating `probe_c_plus_override = 1 - c_A` as an independent "reversed mapping" probe stream is mathematically invalid (double-counts the same trajectory with inverted sign). Enforced by `test_probe_c_plus_override_is_pure_label_mirror_guard`.
- Reversal learning of the original cue set is measured non-redundantly as difference-in-differences change of the single `A_orig` preference contrast `d(s) = o_ro_diff_hz(c_A)` across each reversal stage (`s-1` end of preceding `k=1` original-A stage to `s` end of `k=2` reversal stage), controlled against `no_learning`: `reversal_drop_vs_nl(s) = g_pre(s) - g_post(s) > 0` at both reversal stage indices (`[1, 7]`). `A_orig` stage-end probes already existed, so `revA_map` removal reduces official stream probe count from `35` back to `33` with no new simulation load and zero physics/schedule changes (`config_sha256` and `curriculum_spec_sha256` unchanged).
- A3b's negative `rev-calib` proceed check result (`s=7` mean `-0.156 Hz`) is preserved verbatim in git history, lock `calib_adjustments`, and `superseded_label_mirror_attempt_1` inside `mc_a3d_step4_rev_calib.json`; A3b's pre-official stop-before-official-run rule was honored. A3c adds a fresh pre-declared non-degenerate calib proceed/stop rule before any `A3D_LIFE_SEEDS` Step 4 life is run. Arm A mechanistic rules, frozen `f_theta` in life, `K_latent=0`, `mechanisms=False`, no E code/experiments, `algorithmic_level_only` ceiling and `unmatched_prediction` task-comparison tags unchanged. Full pre-commit pytest: `370 passed, 1 deselected (exit code 0, 257.61 s wall)`.


## §29. A3D Step 4 Amendment A3d — bounded log capacity sized to worst-seed byte volume (D104)

- Full-lifetime per-edge logging of creations, deletions and major weight changes (`abs(ds_ampa) >= 0.5`) is an inspection invariant; bounded storage is achieved by a hard file-count cap (`max_files`), and that cap must be sized with headroom so `0` segments are dropped across seed variation rather than silently discarding early-life records or shrinking the threshold post-hoc. Inner-loop flush keeps rotated segments tight (`>= 16 MiB`, `< 16 MiB + 64 KiB + max_line`), making actual segment count predictable from `bytes_written / 16 MiB` (`~99.01` nominal segments on worst observed life).
- A3d sets `event_log_max_files = 320` by pre-declared formula `next_multiple_of_32(ceil(3.0 * ceil(max_bytes_written_24_rows / 16 MiB)))` with `~3.23x` byte headroom over the maximum observed life byte volume (`1.661 GB`), changing NO other config leaf (`config_leaf_diff_paths == ["runtime.event_log_max_files"]`), NO `spec_params` / `curriculum_spec_sha256`, NO `ds_threshold`, NO physics/behavioral gate. Logger consumes zero simulation RNG; cross-attempt snapshot tensor SHAs and probe values compared between attempt 1 and attempt 2 to demonstrate logger-capacity independence of physics empirically. Attempt 1 is preserved verbatim on disk and in tracked `mc_a3d_step4_official_attempt1_logger_capacity.json` and embedded in official Step 4 JSON. Arm A mechanistic rules, frozen `f_theta` in life, `K_latent=0`, `mechanisms=False`, no E experiments, `algorithmic_level_only` ceiling unchanged. Full pre-commit pytest: `371 passed, 1 deselected (exit code 0, 256.82 s wall)`.


## §30. A3D Step 4 Amendment A3e — compute-host migration boundary (Vast Linux x86_64) and cross-architecture determinism rule (D105)

- Execution host is an instrumentation/reproducibility parameter, not a model parameter: migrating Arm A lives from local macOS `arm64` to rented Vast Linux `x86_64` changes zero equations, zero shared rule parameters, zero local diets, and zero config leaves (`config_sha256 = 844a81c47ad923dab9c9aeaaa7c5b23c4daaf50be0bb66ee221038a7ac1719c5`, `curriculum_spec_sha256 = a0916d4d5f6892a2dd4190b4936466097fd4221f703f9ed7119406e06bbdb8e4`). Bitwise determinism requirements (checkpoint/resume, clone probes) apply within an execution platform and are enforced on Vast (`all_bitwise_and_extra_equal` in all 12 applicable resume audits plus pre-run duplicate-process state SHA check). Cross-platform (ARM64 vs x86_64) bitwise float equality is neither assumed nor used as a pass gate; cross-attempt tensor/probe comparisons against the ARM64 attempt 1 are reported verbatim as descriptive cross-architecture measurements.
- Single-Pool official provenance invariant is preserved under migration: partial local attempt-2 rows (`10/24`, interrupted by harness/host load) are quarantined in gitignored archives and never spliced into the official `raw_results.jsonl`; official Step 4 requires one fresh native 24-job Pool with `pool_code_versions` length `1` equal to `git_head_at_pool`, `clean_working_tree_at_pool = True`, `HEAD == origin/main` on Vast, and all 72 snapshot file SHAs verified on the machine running zero-simulation assembly. Arm A mechanistic rules, `K_latent = 0`, `mechanisms = False`, `bptt_horizon_ms = 0.0`, `e_experiments_run = 0`, rule-9 frozen-clone behavioral gates, `ds_threshold = 0.5` zero-drop logging, `algorithmic_level_only` ceiling and `unmatched_prediction` comparison tags are all unchanged from A3d.


## §31. A3D Step 4 empirical boundary — one non-reset 3D Arm A organism across 12-stage matched curriculum (D106)

- One canonical organism per life lives `57,600` ticks across `12` stages (`6` experience types in `2` cycles: associate A, reverse A, introduce B with A intermittent, encoding switch `cue_set = 2`, return A, fallback routing on `cue_set = 3`) with NO organism reset on `no_learning`, `weight_only`, or `weight_plus_structure`; `episodic_reset` resets only cell activity state every `1,200` ticks (`47` resets) as a labelled control. A shared rule parameters remain frozen mechanistic `MechanisticRule` (`K_latent = 0`, `mechanisms` all `False`, `bptt_horizon_ms = 0.0`, `f_theta` frozen, no runtime backprop/RLS/decoder writes). Label: *"distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"*.
- Learning/adaptation claims are established only on rule-9 frozen clones (`plasticity = False`, weights bitwise frozen on stream, canonical unchanged) against paired `no_learning` on common seed `777` plus an independent per-seed ridge cross-check, never from online oscillatory `last10` windows alone (original online A3.8 diagnostics retained verbatim and non-gated). Reversal adaptation is measured by non-redundant `A_orig` DiD drop across reversal stages (`probe_c_plus_override` label-mirror probes prohibited by algebraic guard test).
- Sequence L0 failure (`l0_mean_acc = 0.4889 < 0.55` on calib seeds) mandated pre-declared `fallback_routing` under `AGENTS.md` rule 8; negative sequence decodability is part of the Step 4 scientific record. Forgetting (`A_forgetting_drop`, `B_forgetting_drop_peak_to_end`) and adaptation censoring fractions are reported with censoring-imputed values, never gated to zero. Rewiring efficacy (`weight_plus_structure` vs `weight_only`) is a descriptive measurement, not an engineering gate. All Step 4 comparisons are `unmatched_prediction` / `algorithmic_level_only` with `e_experiments_run = 0`. Full combined pytest at Step 4 closeout: `372 passed, 1 skipped, 2 warnings in 332.44s (0:05:32)`. Official artifact SHA-256 `188c95ff8f36fdbbe25a4c82cce3c46b6c497ca7f78335342068846ed7686b41`.


## §32. A3D Step 5 pre-run Amendment A4 boundary — organization analysis without new mechanisms or dense `N × N` (`arm A`)

- Step 5 is analysis and branch-clone perturbation ONLY: no new biological mechanisms, all `mechanisms` flags `False`, `K_latent = 0`, `bptt_horizon_ms = 0.0`, arm A `MechanisticRule` (`0` parameters, local equations unchanged), `e_experiments_run = 0` and zero E imports in workers. Label stays *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization* — never emergent biophysics.
- Canonical Step 4 `.pt` snapshots and official `raw_results.jsonl` are read-only inputs: SHA-256 verified against Step 4 official `assembly_provenance` and `snapshot_index` before Step 5 and re-verified unchanged after Step 5 and at assembly. Frozen probes run only on fresh clones (`plasticity = False`, weights bitwise frozen, canonical engine state SHA unchanged); branch causal tests run only on fresh branch clones from SHA-verified late `wps` snapshots and carry `comparison_type = in_silico_model_reliance_only` (model reliance only, not biological necessity) with `biological_claim_ceiling = algorithmic_level_only`.
- Motif enrichment always against BOTH distance-binned degree-preserving nulls (with exact degree and bin preservation verified) and edge-list ER nulls (`er_nulls_used_alone = False`); sparse CSR motifs proven equivalent to `metrics.structural_network_stats` without dense `4,000 × 4,000` matrices; `assert_no_dense_node_pair_tensors` clean on official summary; fixed `512`-cell panel for co-activity correlations. No `networkx` or new dependency added; deterministic label propagation, modularity and ARI implemented with unit-tested exact formulas.
- Structural rewiring metrics are measured and bounded (caps, zero forbidden projections, no duplicates/autapses verified on all snapshots and recovery checkpoints); R1 `structural_birth` admission noise is NOT used as evidence (`r1_structural_birth_admission_used_as_evidence = False`). Causal comparisons are count-matched (`n_cut` or `n_p` exact integers), stratum/local-pool matched, paired against unperturbed `sham` branches with identical `m_env` streams (`m_env` SHA equal across branches) and plasticity-OFF acute probes before any recovery — controlling online readout illusions per rule 9. Both a reproducible structure–function result and a well-supported negative result (with task learning independently verified on the same organisms) are pre-declared valid advances; no mechanism is added to force an emergence narrative. Full pre-commit pytest: `387 passed, 1 skipped, 1 deselected, 2 warnings in 351.32s (0:05:51)`.


## §33. A3D Step 5 empirical boundary — what organization analysis and branch-clone causal tests established under Arm A (`D108`)

- Analysis-only discipline held end-to-end: zero new biological mechanisms added (`new_biological_mechanisms_added_in_step5 = False`), `mechanisms` flags all `False`, `K_latent = 0`, `bptt_horizon_ms = 0.0`, Arm A `MechanisticRule` (`0` parameters, frozen shared parameters in life), `e_experiments_run = 0` and zero E module imports in worker processes. Canonical Step 4 organisms were never stepped or mutated by Step 5; all frozen probes ran on cloned engines with plasticity off and weights bitwise frozen, and all causal tests ran on fresh branch clones (`in_silico_model_reliance_only` / `algorithmic_level_only`).
- Motif enrichment is never read off Erdos-Renyi chance alone (`er_nulls_used_alone = False`): all 25 pre-locked graphs (`init_topo`, `wps` early/mid/late, `episodic_reset` late) were compared against BOTH distance-binned in/out-degree-preserving double-swap nulls (`n_swap_attempts = 1034272`, exact degree/bin/autapse/duplicate invariants checked per null) and exact edge-count ER `G(N, M)` nulls (`n_null_per_family = 24`, empirical `p` resolution floor `0.0400` reported). Spatial inhomogeneity vs degree/distance-preserving baseline is explicitly separated from topological non-randomness.
- Co-active group recurrence is measured on a fixed `512`-cell panel across task `777`, independent `888` and spontaneous recordings on frozen clones, with cross-snapshot ARI on the same cells; co-active and synaptic communities use deterministic label propagation, exact `O(E)` modularity and `O(n)` ARI (brute-force unit-tested), never dense `N × N` graphs. Community persistence and correlation stability are descriptive (`unmatched_prediction`).
- Causal candidate tests pre-committed count-matched, stratum/local-pool matched, sham-paired perturbations from ONE late `wps` snapshot per seed, measured acute task-specific deficits on plasticity-OFF frozen clones on BOTH common `777` and independent `ind` streams, and required exact sign-flip significance plus `>= 5/6` positive seeds before calling an effect reproducible. Outcome: `branch_A = True`, `branch_B = False`. **Branch A (reproducible structure–function relationship) selected**: hypotheses `['H2_pathway_weight_organization_necessity', 'H3_central_input_synapses_criticality']` passed pre-declared selective causal rules on both `777` and `ind` streams plus exact `777` sign-flip `p` (`passed_hypothesis_names = ['H2_pathway_weight_organization_necessity', 'H3_central_input_synapses_criticality']`). Both outcomes satisfy the user's Step 5 advance criterion without forcing an emergence story or adding mechanisms. Full pytest at closeout: `388 passed, 1 skipped, 2 warnings in 357.96s (0:05:57)`.


## §34. A3D Step 6 pre-run Amendment A5 boundary — valid fixed-soma synaptic lesions and behavioural recovery readouts (`arm A`)

- All Step 6 primary lesions are synaptic-edge cuts on fixed somas (`anatomical_cell_regrowth = 0`, `lost_cells = 0`, `positions` and `alive_mask` bitwise unchanged verified on all rows); they are in-silico perturbations on model clones/canonical test organism only and carry `comparison_type = in_silico_model_reliance_only` and `biological_claim_ceiling = algorithmic_level_only` everywhere (rows and manifests — model reliance, not biological necessity). No biological real-data comparison is claimed. Arm A mechanistic rules unchanged (`0` rule parameters, `K_latent = 0`, `mechanisms` all False, `bptt_horizon_ms = 0.0`, label distilled/hard-coded biophysics not emergent biophysics, `e_experiments_run = 0`).
- Thresholds (`pre_min_*`, per-class `min_acute_deficit_*`, `sustain` floors/fractions, denominator minima) come ONLY from pre-declared pure formula `propose_step6_thresholds_from_calib` applied to committed calib-seed-only JSON (SHA-locked in lock and verified before Pool and at assembly) and Step 4 `no_learning` late references — never tuned on life-seed lesion or recovery outcomes. Exact integer `n_cut` identical across all three classes and all life seeds (`E_imm = E_pre − n_cut` exact); all three pools subsets of common `into O` pool `P` with exact `lesion_keys` SHA-matched across canonical and branches per case.
- Canonical organism continues its own lifetime without checkpoint restore (`lifetime_step` strictly monotonic, `0` checkpoint restores during canonical continuation, monotonic clock verified) while paired branches quantify arm effects from ONE post-lesion snapshot — both required and cross-checked bitwise on `weight_plus_structure`. Recovery readouts use ONLY frozen-clone task behaviour (`o_ro_diff_hz` and ridge accuracy on `777` and `ind` with weights bitwise frozen); raw firing rates reported separately and explicitly excluded from recovery criteria. Censored recovery times reported with censoring counts/fractions (never dropped); pre-invalid or sub-threshold-deficit seeds excluded from recovery-fraction denominators only with explicit per-seed reasons and exact counts (`n_pre_valid`, `n_recovery_denominator`) and denominators meeting locked minimums (`>= 5/6`).
- Anatomical synaptic regrowth (exact lost-pair reformation fraction `|L ∩ E_end|/|L|` and alternative new edge counts, separated cleanly from gross operator births/prunes by cause and from `s_ampa` 4-term partition identity) is reported side-by-side with functional recovery on three orthogonal axes so anatomical regrowth without behavioural recovery, functional recovery via alternative pathways without exact lost-pair reformation, and non-plastic compensation on bitwise-fixed `no_learning` branches are all distinguishable without ambiguous readouts. Advance gate never forces positive recovery or `wps > wo`. Full pre-lock pytest: `401 passed, 1 skipped, 4 deselected, 2 warnings in 424.92s (0:07:04)`.


## §35. A3D Step 6 empirical and methodological boundary — 3-class lesion and recovery validity under Arm A (`D110`)

- Instrument gates establish pre-lesion function well above chance (`pre_min_A_ro_hz = 1.0` Hz on both streams plus ridge/chance-floor rules), measurable acute behavioural deficit (`min_acute_deficit_hz_by_class` per class) and minimum per-class denominators (`>= 5` of 6 seeds) — never requiring that recovery succeeds or that `weight_plus_structure` beats `weight_only`. Negative or partial recovery outcomes pass the recovery-performance criterion when mechanical/validity minimums are met; in this official life run the locked validity/denominator minimums themselves FAILED (`n_pre_valid` 4/6, denominators 2/4/3 < 5), so the overall advance gate is `False` and reported openly as a pre-declared negative validity/power outcome while subset recovery patterns are reported descriptively at small N.
- **Locked negative gate & small-N power honesty (never rescued):** `step6_advance_gate_pass = False` (locked `min_n >= 5` validity/denominator rule failed on life seeds; `20/20` other mechanical checks True). `n_pre_valid = 4/6` because seeds `1000302` and `1000305` have `ridge_ro_bins` acc equal to majority (`0.5417`, margin `0.0` vs locked `0.03`) while passing `A_ro_777` (`2.493`/`2.738` Hz), `A_ro_ind` (`2.890`/`2.819` Hz) and `ridge_acc >= 0.53`; `random_control` 200-synapse random cuts (`~5.7%` of `O` inputs) clear locked acute deficits on `3/6` seeds and both pre+deficit on `2/6`. Achieved `n_denom` per class = `{'random_control': 2, 'targeted_pathway': 4, 'regional_or_assembly': 3}` giving minimum achievable one-sided exact permutation `p = 1/2^n` floors `{2: 0.25, 3: 0.125, 4: 0.0625}` (`n=5` floor `0.03125` explains why `min_n = 5` was pre-locked). **No `p < 0.05` cross-arm recovery claim is made at `n <= 4`; all subset means below are descriptive small-N results.**
- **Descriptive `mean(end − imm)` `A_ro_777` Hz on exact denominator seeds (`in_silico_model_reliance_only`):** {"random_control": {"no_learning": -0.729, "weight_only": 0.731, "weight_plus_structure": 0.488}, "targeted_pathway": {"no_learning": -0.221, "weight_only": 1.26, "weight_plus_structure": 1.339}, "regional_or_assembly": {"no_learning": -0.478, "weight_only": 1.798, "weight_plus_structure": 1.654}}. Non-plastic `no_learning` (weights/topology bitwise fixed) has negative mean change and `no_functional_recovery_above_acute` on all targeted (`4/4`) and regional (`3/3`) denominator rows; its `random_control` `sustained` labels on 2 tiny-deficit seeds occur while mean `end − imm` is negative because scores remain above `max(2.0 Hz, 0.8*pre)` sustain band (explicit proof that sustain labels on tiny deficits must be read with absolute Hz and weight-fixed controls). `weight_only` recovers task behaviour without any new synapses (`net ΔE = 0`, exact lost reformation `0` — surviving-synapse reweighting), whereas `wps` churns balanced births/prunes (`net ΔE = 0`) leaving thousands of surviving alternative new edges with near-zero exact lost reformation and NO functional advantage over `weight_only`.
- **Pairing & integrity-test transparency:** `m_env` bitwise pairing is verified WITHIN each seed across all 12 rows per seed (`m_env_streams_paired_within_each_seed = True`, 6/6 seeds, pure schedule True on all 72 rows); attempt-1 assembly pooled SHAs across seeds and is archived unchanged in gitignored `results/`; final re-assembly ran with zero simulation from unchanged `raw_results.jsonl`. `test_step6_official_artifact_integrity` was updated from asserting `step6_advance_gate_pass is True` to asserting truthful gate consistency, all 20 mechanical checks True, exact pinned negative outcome and counts, unchanged lock/min_n/n_cut/SHA values, manifests and freezes (documented verbatim in `IMPLEMENTATION_LOG.md` — test fails on any silent tampering).
- Canonical organisms NEVER restore checkpoints across lesions or recovery (`n_checkpoint_restores_during_canonical = 0`, strictly monotonic lifetime clock from `57600` to `69600`). Paired comparison branches (`no_learning` weights-fixed, `weight_only`, `weight_plus_structure`) are explicitly labelled branch clones forked from one identical immediate post-lesion `imm` state; equivalence of branch `wps` to non-restored canonical `wps` continuation is proven bitwise by physics SHA on all 18/18 cases (`canonical_wps_nonrestored_matches_branch_wps_physics_bitwise` gate).
- Behavioural recovery is defined solely by frozen-clone held-out task discrimination (`A_ro` stream `o_ro` contrast and ridge accuracy on `777` and independent `ind` streams), never by raw `mean_o_ro_rate_hz` restoration; compensation is isolated via the weights-fixed `no_learning` branch arm and paired difference-in-differences; anatomy (exact lost-edge reformation vs alternative new edges and `s_ampa` partition terms) is reported on orthogonal axes and cross-tabulated against functional outcome. Synaptic lesions cause zero cell death/regrowth (`anatomical_cell_regrowth = 0`). Thresholds are calib-seed-only formula outputs (`A5_calib_threshold_formula_v2_calib_min_based`), locked pre-run. All Step 6 claims are `in_silico_model_reliance_only` / `algorithmic_level_only` (model reliance only, not biological necessity); `arm = A` mechanistic teacher, `K_latent = 0`, `mechanisms` all `False`, `e_experiments_run = 0`, `r1` birth noise excluded. Full pytest at closeout: `404 passed, 1 skipped, 3 deselected, 2 warnings in 422.54s (0:07:02)`.


## §36. A3D Step 7 pre-run Amendment A6 boundary — hardening and device consistency ceilings (`arm A`, Vast Linux CPU + CUDA)

- Hardening changes storage bounds, checkpoint scheduling, command ergonomics and viewer badges — never simulation or plasticity equations (`MechanisticRule` `0` parameters, frozen shared parameters in life, `K_latent = 0`, `bptt_horizon_ms = 0.0`, `mechanisms` all `False`, `e_experiments_run = 0`, `server.py` unmodified, `Runtime3DConfig` unchanged so Step 2/3 frozen YAML SHAs unchanged). Label remains *distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization* (`biological_claim_ceiling = algorithmic_level_only`). Auto-checkpoints and operator `resume_checkpoint` never happen silently on divergence (`checkpoint_auto_restored = False`, clock frozen on `diverged`, `start` refused over HTTP `400`); only an explicit operator command restores state, and explicit-resume bitwise reproducibility is verified on CPU.
- Device scope is an execution-platform fact, not a model claim: on Linux Vast, CPU and CUDA (`RTX 3070`) are empirically tested under locked tolerances/conditions; MPS is unavailable on Linux and recorded `mps_available = False, mps_tested = False` (never claimed tested). Cross-device bitwise float equality is not assumed (reported verbatim as measured); CPU same-platform resume and operator-resume reproducibility ARE asserted bitwise. Engineering checks tag `unmatched_prediction` / `algorithmic_level_only`; injected-divergence and branch lesion checks tag `in_silico_model_reliance_only` / `algorithmic_level_only`. Profile timings are descriptive per measured device and `num_threads` with `cuda.synchronize()` timing on CUDA and explicit cross-host caveat (`N`/`E` sparse state bytes per edge verified constant within `0.01` relative spread). Full pre-A6 pytest: `404 passed, 1 skipped, 3 deselected, 2 warnings in 422.16s (0:07:02)`.


## §37. A3D Step 7 empirical boundary — hardened persistent Arm A research instrument and honest device/testing scope (D112)

- Long-running inspectability and operator control are now verified end-to-end on one live organism: bounded rotating organism per-edge logs and bounded rotating EventBus summary logs (`values` filtered of NaN and nested arrays at sink, closed-guard rejects post-close emissions), periodic reload-verified auto-checkpoints with `.sha256.json` sidecars, pointer file and `keep_last` rotation, bounded `saved_snapshots` / `branch_results` / metrics history / last-probe caches (all caps unit- and stress-tested), background-thread lifecycle joined cleanly on close (`0` leaked open log file handles), non-blocking heavy probes and branch experiments running on fresh clones outside `rt.lock`, explicit `step` command deterministic under pause, and explicit operator `resume_checkpoint` reproducing bitwise continuation from the saved state (`h1 == h2` physics SHA and `torch.equal` on `cell_ch`, `edge_ch`, `spike_ring`, `m_env`). Auto-checkpointing and operator resume are distinct: canonical organism life never auto-restores checkpoints on divergence or lesions (`checkpoint_auto_restored = False` on numerical halt; `0` canonical restores in Step 6).
- Numerical divergence terminates automatically and transparently: `diverged = True`, `running = False`, `numerical_warning` event with `checkpoint_restored = False`, further `step_ticks` returns `0` with clock frozen and `checkpoint_count` unchanged, and HTTP `start` on a diverged organism returns `400` with `ok = False`. Never silent recovery.
- Device consistency claims are exact about what was measured: on this program's final Linux Vast host, CPU same-platform checkpoint resume is bitwise exact and CPU↔CUDA transfers/probes satisfy locked tolerance and nonfinite/bounds checks (CUDA `wps` smoke also verified); CUDA `bitwise_equal_cuda_vs_cpu` is reported as measured (never asserted in general). Apple MPS was not available on the Linux execution host (`mps_tested = False`), so MPS-specific behaviour is left explicitly untested in this closeout rather than claimed from prior environments. Sparse state memory per edge is constant across `N = 1k, 2k, 4k` (`< 1%` `edge_ch` bytes/edge spread), and throughput timings are reported strictly with device and `num_threads` tags and host caveats. Claim ceilings remain `algorithmic_level_only` throughout (`unmatched_prediction` for engineering/model consistency, `in_silico_model_reliance_only` for branch lesions and injected divergence). Full combined pytest: `407 passed, 1 skipped, 2 warnings in 428.02s (0:07:08)`.
