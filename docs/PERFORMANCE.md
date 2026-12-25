# Measured Performance Report (PRD §0.9, §13, §14)

Generated from the exact measured profile JSON committed at `docs/data/profile_latest.json` (raw runs also written to gitignored `results/profiles/`).

## Hardware and environment

- Machine: Apple M3 (arm64, 8 CPU cores), macOS (`macOS-26.2-arm64`).
- PyTorch: 2.16.0 (CPU with `torch.get_num_threads()` default; MPS available, CUDA not available on this machine).
- Correctness tests run on CPU only (per PRD §0.8). On MPS/CUDA `index_add_` float atomics can vary in last-bit order; cross-run bitwise determinism is guaranteed on CPU.
- **Scale-order compliance (PRD §0.9):** 1,000-cell smoke and 10,000-cell default development configurations were profiled first. The 100,000-cell stretch configuration was **not** run by default. `scripts/profile_runtime.py` refuses >10,000-cell configs unless 1k/10k have been profiled (or `--allow-stretch` is explicitly passed).
- **Machine load caveat:** These runs were taken on an actively used workstation (observed system load averages ~8–10 on 8 cores from desktop apps). `pure_sim_steps_per_second_full_runtime` measures wall time of `rt.step(...)` batches without throttle sleeps, but CPU scheduling contention still affects absolute numbers.

## Summary: simulation throughput, memory, edges, and checkpoints

| Device | Config cells | Hidden ch | Final synapses | Mean in-degree | Mean geom neighbours | Full runtime steps/s (plasticity + rewiring ON) | Activity-only steps/s | Forced index rebuild ms | Index rebuilds during steps | Checkpoint save ms | Checkpoint load+restore ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 1,000 | 16 | 29,801 | 29.801 | 8.46 | 361.637 | 580.976 | 0.226 | 0 | 56.857 | 40.076 |
| cpu | 10,000 | 16 | 299,632 | 29.963 | 24.0 | 51.367 | 45.357 | 2.788 | 0 | 174.624 | 304.318 |
| mps | 1,000 | 16 | 29,801 | 29.801 | 8.46 | 95.973 | 174.555 | 0.285 | 0 | 69.781 | 87.28 |
| mps | 10,000 | 16 | 299,632 | 29.963 | 24.0 | 41.785 | 52.149 | 2.783 | 0 | 131.085 | 366.015 |

- `spatial_index_lazy_rebuilds_during_steps` is **0** for fixed scaffold mode (positions and membership fixed, geometry_version constant), satisfying PRD §8.1 rebuild-only-on-change.
- `checkpoint_load_and_restore_ms` constructs a fresh `BrainRuntime` from a saved complete lifetime checkpoint (tensors, model, RLS optimizer/covariance state, task, RNG, events, trace, lesion tracker) and verifies `lifetime_step` is preserved.

## Memory

| Device | Cells | RSS before MB | RSS after MB | ΔRSS MB | Tensor state MB (tracked tensors) | Total wiring length |
|---|---:|---:|---:|---:|---:|---:|
| cpu | 1,000 | 240.08 | 344.16 | 104.08 | 0.4173 | 11,088.36 |
| cpu | 10,000 | 357.78 | 510.14 | 152.36 | 4.192 | 88,880.91 |
| mps | 1,000 | 370.28 | 540.17 | 169.89 | 0.4173 | 11,088.36 |
| mps | 10,000 | 540.64 | 596.66 | 56.02 | 4.192 | 88,880.89 |

RSS delta includes process-level Python/torch allocator growth and reused pools across runtimes in the same process, so RSS deltas slightly overstate per-organism tensor memory; `tensor_state_mb` reports exact tracked state tensor bytes.

## Mean per-step stage timings (ms, amortized over all measured steps including non-tick steps)

| Device | Cells | development update | emit deltas and checkpoints | environment feedback | environment write sensory | fast activity propagate | metrics and events | online parameter update | read output ports | structural rewiring | weight plasticity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu | 1,000 | 0.001 | 0.001 | 0.050 | 0.047 | 1.770 | 0.064 | 0.001 | 0.042 | 0.232 | 0.414 |
| cpu | 10,000 | 0.002 | 0.002 | 0.098 | 0.153 | 14.623 | 0.374 | 0.001 | 0.082 | 1.910 | 1.630 |
| mps | 1,000 | 0.001 | 0.001 | 1.260 | 0.472 | 2.936 | 0.878 | 0.001 | 0.517 | 0.285 | 2.144 |
| mps | 10,000 | 0.002 | 0.002 | 1.488 | 0.671 | 11.872 | 1.219 | 0.002 | 1.403 | 0.908 | 3.525 |

Notes on breakdown:
- `fast activity propagate` dominates at 10,000 cells (sparse synaptic gather + `index_add_` over ~300k synapses and mean pooling over ~8,000 geometric edges/cells + shared MLP on 10,000 cells × 16 channels).
- `weight plasticity` and `structural rewiring` columns are per-step averages amortized over medium (`plasticity_interval=2`) and slow (`structural.interval=100`) cadences.
- MPS at N=1k–10k is comparable to or slower than CPU despite faster raw `fast_activity` compute at 10k: many small kernel dispatches and per-step scalar `.item()` synchronizations (`environment_feedback`, `read_output_ports`, `metrics_and_events`) cost ~1ms each on Apple silicon GPU queues. CPU remains the reference device for small-scale experiments and exact reproducibility.

## Rendered viewer FPS vs simulation FPS (measured separately)

Measured via `scripts/profile_runtime.py --viewer-fps` in real headless Chrome using **SwiftShader software WebGL** (CPU rasterization, not a hardware Metal GPU benchmark), with viewer edge drawing capped at its default 8,000 sampled synapses and simulation running at `default_speed_steps_per_sec` while connected.

| Config | Rendered FPS (SwiftShader software WebGL) | Effective sim steps/s while viewer connected | Viewer FPS cap setting (drawn synapses) |
|---|---:|---:|---:|
| cpu 1,000 cells | 10.566 | 90.112 | 8,000 |
| cpu 10,000 cells | 6.399 | 12.598 | 8,000 |

- Headless Chrome SwiftShader FPS is lower than hardware-accelerated desktop Chrome because software rasterization runs on the same contended CPU cores. On hardware WebGL, Three.js point sprites + capped line buffers are lightweight.
- Decoupling holds: the viewer keeps rendering and responding to controls via `requestAnimationFrame` and WebSocket at its own frame rate without requiring one render per simulation step (`IMPLEMENTATION_LOG.md` and E2E checks confirm interactive picking, commands, and inspector updates while simulation runs).

---

## Microcircuit track (conductance-based spiking graph NCA) — G0d device and lazy hot-path benchmarks

Measured on the same Apple M3 (24 GiB, torch 2.16.0, macOS arm64) with **`caffeinate -i`** active during runs and **no concurrent Python jobs** from us. Power state recorded in JSON: `lowpowermode=1` (macOS Low Power Mode was ON on the machine), `displaysleep=2` prevented during benchmark by `caffeinate` (Safari also holds display assertion). Because this is a shared desktop laptop, individual timed meta-updates still show occasional multi-second OS scheduler/preemption spikes (visible as mean ≫ median on some rows, e.g. CPU-8 B=16 T=50 mean 1861.9 ms vs median **569.7 ms** and min 393.4 ms). Therefore **median, min, and mean are all reported** and comparisons below use **medians**. All data is in `docs/data/mc_device_benchmark.json` (`scripts/benchmark_mc_meta.py`).

### Hot-path changes required to reach this performance

1. **Pair-compaction (`compute_delta_pairs`):** local plasticity evaluates `f_theta` / trace equations only on the `M` actually touched `(batch, edge)` pairs. Earlier cross-batch union `[B, K_union]` evaluation (archived in JSON `pre_pair_compaction_archive` for before/after evidence only, NOT current performance) scaled ~3.2× from `B=16` to `B=32` and touched unrelated edges of other organisms. Pair-compaction restores near-linear batch and window scaling.
2. **Removal of `repeat_interleave` and per-bucket `.item()` from delivery and touch gathers:** PyTorch MPS `repeat_interleave` calls `Tensor::item()` internally on repeat-count tensors, blocking on `MPSStream::copy_and_sync` → `waitUntilCompleted` (captured in `sample` stack traces: 18/32 samples inside that stack). Hot path now uses static padded tables `Topology.group_pad` and `Topology.dst_pad` (`-1` padded), one `nonzero` per source, linear pair ids `b*E + e`, and at most one `torch.unique`. Arrivals are computed once per tick in `step_one` and shared between synaptic delivery and plasticity. AST source audit test enforces no `.item()` / `repeat_interleave` / `torch.arange(E)` in per-tick hot-path functions.
3. **Phasic `M_env` onset consolidation (D31):** global reward touches all `E` edges of an organism **once per phasic `M_env` rising edge**, never on plateau ticks (plateau touches only pre/post-active edges, which still receive `M_env` as head input). Measured in active-task BPTT windows below: edge-head rows evaluated per organism per tick averaged over whole windows including reward pulses is **0.028–0.031** (~3% of `E`, vs ~1.4%–3% spontaneous pre/post touches without reward) — phasic reward pulses do **not** cause sustained dense edge-head bursts.

### BPTT meta-update wall time (no reward task drive, `M_env = 0`, background rate ~4.4–4.95 Hz)

Protocol: `MicrocircuitEngine.step_one(surrogate=True)` for `T_win` ms inside `differentiable_tau_rates` + `functional_objective_loss` + `loss.backward()` + `Adam` step + `tbptt_detach`, `K_latent=8`, `edge_hidden=32`, `edge_layers=2` (1,907 trainable parameters), warmup = 2 meta-updates, timed = 6 meta-updates, `torch.mps.synchronize()` around timed blocks on MPS. Note `M_env = 0` for these baseline points (task-driven windows with reward pulses are measured separately below). "bio-ms/s per organism" = `T_win_ms / median_meta_update_s`.

| Device (threads) | B | N | E | T_win (ms) | Median meta-update (ms) | Min (ms) | Mean (ms) | Bio-ms/s per organism (median) | Mean E/pop rate (Hz) | MPS current alloc (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (4) | 16 | 256 | 7,823 | 50 | 958.0 | 791.0 | 1064.3 | 52.2 | 4.44 | – |
| CPU (4) | 32 | 256 | 7,823 | 50 | 946.8 | 768.2 | 958.3 | 52.8 | 4.62 | – |
| CPU (4) | 16 | 512 | 20,321 | 50 | 1103.5 | 941.6 | 1089.9 | 45.3 | 4.95 | – |
| CPU (4) | 16 | 256 | 7,823 | 100 | 1504.0 | 951.9 | 1339.7 | 66.5 | 4.59 | – |
| CPU (8) | 16 | 256 | 7,823 | 50 | **569.7** | 393.4 | 1861.9 | **87.7** | 4.44 | – |
| CPU (8) | 32 | 256 | 7,823 | 50 | **1058.2** | 881.3 | 1029.8 | **47.3** | 4.62 | – |
| CPU (8) | 16 | 512 | 20,321 | 50 | **1385.0** | 1333.7 | 1443.4 | **36.1** | 4.95 | – |
| CPU (8) | 16 | 256 | 7,823 | 100 | **1088.2** | 722.9 | 1062.1 | **91.9** | 4.59 | – |
| MPS | 16 | 256 | 7,823 | 50 | 1305.2 | 1014.9 | 1267.6 | 38.3 | 4.44 | 7.85 |
| MPS | 32 | 256 | 7,823 | 50 | 2076.4 | 1759.6 | 1997.1 | 24.1 | 4.62 | 14.92 |
| MPS | 16 | 512 | 20,321 | 50 | 2601.7 | 1762.1 | 2801.5 | 19.2 | 4.95 | 20.91 |
| MPS | 16 | 256 | 7,823 | 100 | 3212.6 | 881.6 | 2771.9 | 31.1 | 4.59 | 7.85 |

Key comparisons (medians):
- CPU-8 vs MPS: CPU-8 is **2.29× faster** at B=16 N=256 T=50 (569.7 vs 1305.2 ms), **1.96× faster** at B=32 (1058.2 vs 2076.4 ms), **1.88× faster** at N=512 (1385.0 vs 2601.7 ms), and **2.95× faster** at T=100 (1088.2 vs 3212.6 ms). CPU-4 median at B=16 T=50 was 958.0 ms (noisy due to low-power mode), also faster than MPS 1305.2 ms.
- Scaling on CPU-8 medians: `B=16 → 32` ratio `1058.2 / 569.7 = 1.86×` (linear scaling restored); `T_win 50 → 100 ms` ratio `1088.2 / 569.7 = 1.91×` (linear in horizon).

### BPTT meta-update with active task and real `M_env` reward pulses

Protocol: same loop with `DelayedRewardCueTask` attached (`period_ms = T_win`, `sensory_delay=5 ms`, `cue_duration = 5% T_win`, `reward_delay = 35% T_win`, `reward_duration = 5% T_win`, target from `task.target_and_menv_matrix` at 8 Hz target rate strictly pre-outcome, converted to Hz `target_rate_hz` for `functional_objective_loss` — those benchmark runs predated the Hz² rename but used equivalent per-tick prob target without mask, so tensor shapes and timings are unaffected; timings were measured with per-tick probability MSE scale, loss values differ by constant `(1000/dt_ms)^2`). Warmup = 1, timed = 3. Cue sensory drive elevates network rate to ~13.4–14.35 Hz during these windows.

| Device (threads) | B | N | T_win (ms) | Median (ms) | Min (ms) | Mean (ms) | Bio-ms/s per organism (median) | Mean rate (Hz) | Edge-head rows / (B·E·T) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU (4) | 16 | 256 | 200 | 2416.2 | 2359.3 | 2445.2 | 82.8 | 14.35 | 0.0306 |
| CPU (4) | 16 | 256 | 400 | 11036.2 | 5402.9 | 10919.5 | 36.2 | 13.36 | 0.0282 |
| CPU (8) | 16 | 256 | 200 | **2321.9** | 2102.2 | 2321.2 | **86.1** | 14.35 | 0.0306 |
| CPU (8) | 16 | 256 | 400 | **5078.0** | 4157.1 | 5265.2 | **78.8** | 13.36 | 0.0282 |
| MPS | 16 | 256 | 200 | 9714.4 | 8585.7 | 10155.6 | 20.6 | 14.35 | 0.0306 |
| MPS | 16 | 256 | 400 | 35877.9 | 17939.1 | 30838.1 | 11.2 | 13.36 | 0.0282 |

On task-driven windows CPU-8 is **4.2× faster** than MPS at `T_win=200` (2321.9 vs 9714.4 ms) and **7.1× faster** at `T_win=400` (5078.0 vs 35877.9 ms). At CPU-8 `T_win=200` (one full trial with sensory cue and reward pulse), one meta-update takes ~2.3 s for `B=16` organisms (86.1 bio-ms/s per organism, or ~1,380 simulated biological-ms across the 16-organism batch per wall second). Earlier noisy `M_env=0` benchmark runs before task attachment are superseded by this clean `caffeinate` run; min/mean spread reflects host scheduling.

### Frozen-rule lazy runtime throughput (inference / life rollout, `torch.no_grad()`, plasticity ON, `edge_init_out_std=0.05`)

Protocol: E-strict frozen `f_theta` (`rule.set_frozen(True)`, `plasticity_enabled=True`), `B=1`, warmup 200 ticks, `mean_in_degree=40`, `K_latent=8`, background E rate ~4.75–4.79 Hz, rate accumulation on device with a single `.item()` after the timed loop, MPS synchronized before/after. `dt_ms = 1.0`, so `ticks/s` equals simulated `bio-ms/s` and real-time factor is `ticks_per_sec / 1000`.

| Device (threads) | N | E | Measured ticks | Throughput (ticks/s = bio-ms/s) | Real-time factor | Mean E rate (Hz) | `edge_rows_materialized` / `E` per tick |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU (1) | 1,000 | 39,855 | 1,000 | 781.4 | 0.78× | 4.79 | 0.00930 |
| CPU (1) | 4,000 | 159,582 | 500 | 397.2 | 0.40× | 4.75 | 0.00915 |
| CPU (4) | 1,000 | 39,855 | 1,000 | **935.8** | **0.94×** | 4.79 | 0.00930 |
| CPU (4) | 4,000 | 159,582 | 500 | **418.8** | **0.42×** | 4.75 | 0.00915 |
| MPS | 1,000 | 39,855 | 1,000 | 153.2 | 0.15× | 4.79 | 0.00930 |
| MPS | 4,000 | 159,582 | 500 | 40.2 | 0.04× | 4.75 | 0.00915 |

- CPU-4 is **6.1× faster** than MPS at N=1,000 and **10.4× faster** at N=4,000 (MPS small-op dispatch + host-side CSR indexing dominates per-ms runtime). Increasing `torch` threads from 1 to 4 improves N=1,000 CPU throughput by only ~20% (781 → 936 ticks/s) — per-tick work is launch/indexing bound, not BLAS-bound.
- Average edge materialization work per tick is **~0.9% of `E`** at both N=1,000 and N=4,000 (constant tiny fraction of edges touched per tick as `E` grows 4×), empirically matching the counter-proved non-O(E) lazy update law.

### Device decision (D30)

- **Default microcircuit meta-training (BPTT) and frozen-rule runtime device: CPU** (`cfg.device = "cpu"`). Single-process runs use `torch.set_num_threads(4)` (or 8 for large BPTT batches where uncontended — benchmark shows 8 threads best for B=16 BPTT medians here, 4 threads adequate for runtime; both CPU configs beat MPS). Parallel multi-seed/sweep runs use `multiprocessing.get_context("spawn")` from real `scripts/*.py` files (never `<stdin>`) with `torch.set_num_threads(1)` per worker and bounded worker count (default 4 on this 8-core M3 leaving headroom for OS/UI and avoiding Low Power Mode saturation).
- MPS is not used by default for microcircuit spiking rollouts or BPTT on this machine; revisit only if a future workload-specific benchmark shows an MPS advantage.

---

## Microcircuit track — R3 A/B/C frozen-rule runtime throughput, training walls and admission/calibration sweep costs (measured)

All pools below used `ncalive_brain.microcircuit.pool_context.make_spawn_context()` (`taskpolicy -a` spawn wrapper, Mach PRI `~46` workers) on Apple M3 (4 P-cores + 4 E-cores, 8 total threads) under desktop load with macOS Low Power Mode present. Each worker used `torch.set_num_threads(1)` inside multi-seed `Pool`s except single-process B training/throughput which used 4 threads.

### macOS scheduler wrapper impact (D39 measured context)

- Bare `spawn` workers (`sys.executable` without wrapper) inherited Mach PRI `31` (non-app QoS even after `taskpolicy -B` removed nice BG bit) and were starved by desktop apps to **~0.18–0.29 CPU-s/s** per worker (~1.15 cores total across 4 workers). Empirical identical 2.5 s busy-loop A/B: plain `.venv/bin/python` `0.135 CPU/wall` vs `taskpolicy -a .venv/bin/python` **`0.749 CPU/wall`** (`~5.5×` CPU share difference). Post-fix wrapper workers run at Mach PRI `46` at ~`0.75–1.45 CPU-s/s` per worker (`>90%` process CPU shown in `ps` when 4 workers run on 4 P-cores; ~`5.7` cores aggregate measured in D39 when 4 PRI-46 workers also use E-cores). All heavy microcircuit multi-seed scripts updated to `make_spawn_context()` before their official runs.

### Frozen-rule runtime throughput R3 protocol (A mechanistic vs B distilled vs C hybrid residual)

Protocol: `N=1000`, `E=40,050` (`mean_in_degree=40`), `plasticity_enabled=True`, `f_theta` frozen (`set_frozen(True)`), `torch` threads `4`, `ticks=2000` per measured window (single-process back-to-back measurements, same function `measure_runtime_throughput` for all three rules so internal ratios are apples-to-apples; `dt_ms=1.0` -> `ticks/s = bio-ms/s`). Distinct protocol from G0d frozen E-strict throughput table above (which used `edge_init_out_std=0.05` E-strict MLP and longer warmup and got `935.8 ticks/s` for its arm/rule config) — both reported verbatim, never mixed in ratios.

| Rule (`label`) | N | E | Measured ticks | Wall (s) | Ticks/s (= bio-ms/s) | Ratio vs R3 A | Real-time factor vs 1000 Hz | `edge_rows_materialized / (E·tick)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_mechanistic` | 1,000 | 40,050 | 2,000 | 1.544 | **1,295.4** | 1.00× | 1.30× | 0.00952 (`0.95%` of E) |
| `B_distilled_frozen_f_theta` (`edge_hidden=48`) | 1,000 | 40,050 | 2,000 | 2.124 | **941.6** | 0.73× | 0.94× | 0.00959 (`0.96%` of E) |
| `C_hybrid_residual_frozen` (A base + MLP residual) | 1,000 | 40,050 | 2,000 | 2.232 | **896.1** | 0.69× | 0.90× | 0.00775 (`0.77%` of E) |

- Interpretation: `B` learned MLP head is `0.73×` A runtime speed (`>1.2×` speedup target failed); `C` computes BOTH mechanistic A updates and MLP residual so is slowest (`0.69×` A). Lazy edge touching is confirmed across all three rules (`<1%` of `E` edge rows materialized per tick on average — O(active touches), never O(E) dense pass per ms; dense all-edge pass counter remains 0 in normal runtime).
- Note on short-window R3 A (`1295 ticks/s` over 1.54 s wall) vs earlier G0d A (`935.8 ticks/s` over longer window): short 2000-tick runs without long warmup/cache pressure measure higher burst throughput; adoption speedup comparison used simultaneous R3 A vs R3 B in identical windows (`0.73×`), unaffected by cross-protocol absolute differences.

### Training and calibration walls measured (R3, R1, R2, R4)

| Experiment / stage | Parallelism / threads | Work per item | Measured wall | Notes |
|---|---|---|---:|---|
| R3 transition `collect` | `Pool(4)` wrapper | 6 streams × `B=12, T=3000` ticks with recording wrapper (250k capped samples/stream) | `37.2 s` total | `1.5M` total transitions (1.25M train + 250k val stream) |
| R3 B supervised distillation | single process, `torch` threads 4 | 600 Adam steps, batch 16,384 | `10.26 s` | val norm MSE `0.0039` |
| R3 C residual BPTT `train_c` | `Pool(4)` wrapper, 1 thread/worker | 6 seeds × 60 meta updates × `B=8`, `bptt_horizon_ms=480 ms` (`T_win=480` ticks, `period_ms=240`) | `828.6 s` total pool wall | Per-seed worker walls wave 1 (`s1–s4` running 4-way): `567, 585, 578, 579 s`; wave 2 (`s5–s6` running 2-way, faster per worker with less core contention): `253, 247 s` -> demonstrates multi-worker wall-time contention scales superlinearly on 4 P-cores when 4 heavy BPTT processes run concurrently |
| R3 A/B/C throughput benchmark | sequential single process, threads 4 | 3 × 2000 ticks | `8.65 s` total stage (including engine builds) | Timed windows 1.54–2.23 s per rule |
| R3 D36 calibration comparison | single process (`num_threads` default) | CEM on 3 A scalars (`wall_budget=120 s` target loop budget, wall `262.0 s`) + GD on B surrogate (wall `134.8 s`) + holdout stream evals | `264.7 s` total stage wall | CEM reaches target loss `<0.1` at `34.5 s` wall (`<0.01` at `52.1 s`); GD reaches none (`best == start`) |
| R3 official `eval` (B drift + C life) | Multiple `Pool(4)` stages (4 B regime pools + 1 C pool), 1 thread/worker | 24 B closed-loop runs (`10,000` ticks × 2 engines A&B each) + 6 C functional runs (`3` life arms each + 2 frozen-clone probes per arm) | `375.5 s` total task wall (`<376 s`) | B drift + C vs A functional summary from one complete run |
| R1 admissions (7 fast mechanisms) | `Pool(4)` wrapper per mech loop | 5 seeds each for `adaptation, stp, gabab, neuromod_fields` (batch 1) and `extracellular_k, spine_turnover, structural_birth` (batch 2) | `14.5 s` and `12.7 s` total batch walls | ~`0.3–2.4 s` worker wall per seed-arm |
| R1 `synaptic_tag` admission | `Pool(4)` wrapper | 5 seeds × 2 `level1_worker` calls per seed (`N=600`, `n_acq=50` trials at `period=600 ms` + fit/test probes on two streams each) | `412.5 s` total pool wall | Per-seed walls `262, 258, 258, 262` s (wave 1, 4 workers) and `151.7 s` (wave 2, 1 worker alone — single-worker 2.5× speedup from less contention!) |
| R2 circuit statistics precheck / full | `Pool(4)` wrapper | Precheck 12 bg sims + 1 null; full 10 activity runs (`8 s` run) + 400 null networks (`200` spatial with `10×E` swaps & motif stats, `200` ER) | `31.3 s` precheck; `447.8 s` full | Spatial null one-instance precheck `4.98 s` wall (`~2%` swap acceptance) |
| R4 CEM calibration (5 starts) | `Pool(2)` wrapper, 1 thread/worker | 5 starts × 6 CEM iters × 10 candidates (`N=600` laminar, external GCaMP sims), sequential iters inside each start | `1,820.5 s` total CEM wall (`~30.3 min`) | Iteration walls `~35–136 s` per 10 candidates (`s0` ~`113–136 s` under concurrent wave-2 load, later iters `35–45 s` after wave-2 ended — clean example of CPU contention across pools doubling iter time when 4 pools run) |
| R4 CEM baseline + 5-start best losses | — | CEM losses `0.329–2.740` | baseline loss `179.2` | CEM loss computed on `model_seed=42` |
| R4 `eval` (held-out TFs, cross-session, loco, sensitivity) | `Pool(4)` wrapper, 1 thread/worker | 44 full simulation jobs (`24` held-out stationary + locomotion sims over 6 parameter sets × 2 model seeds, + `20` central-difference sensitivity sims) | `435.2 s` simulation pool wall (`437.1 s` script wall) | `~9.9 s` effective wall per simulation job at 4 workers (`~39.5 s` mean CPU per job) |

### Cross-pool scheduling lesson (measured operational note for future runs)

Per-worker meta-training/CEM/synaptic-tag wall times were roughly **2–3× faster** when fewer than 4 workers ran concurrently (`R3 C` wave 2: `250 s` vs wave 1 `580 s`; `R1 synaptic_tag` wave 2 single worker: `152 s` vs wave 1 `260 s`; `R4 CEM` iters after wave-2 exit: `~36 s` vs concurrent load `~113 s`). Machine has **4 P-cores** (plus 4 slower E-cores); four heavy BPTT processes saturate P-cores and memory bandwidth, so running multiple `Pool(4)` pools simultaneously hurts wall time per job and adds multi-Pool `.py` re-import risk. Keeping ONE heavy `Pool(4)` at a time (or `Pool(2)` when interleaving a light `Pool(2)`) with shell blocking waits is the efficient default policy going forward.

### R5 continual learning, lesion recovery, and verification lanes (measured)

| Stage | Parallelism / threads | Work | Measured wall | Notes |
|---|---|---|---:|---|
| R5 `continual` (`A,C`, seeds `1–6`) | `Pool(4)` wrapper (`make_spawn_context()`), 1 thread/worker | 12 jobs × 2 life branches (`plastic_on` vs `plastic_off`, 60 reversible-block life trials each) + 3 frozen-clone probes per branch on streams `777`/`778` + ridge fit `778` | `196.97 s` (`results/mc_experiments/r5/r5_continual.json` `wall_sec=196.974`) | One monotonic lifetime per arm, no resets; `f_theta` bitwise unchanged |
| R5 `lesions` re-run (post common-pair delta fix, seeds `61–66`) | `Pool(4)` wrapper, 1 thread/worker | 6 seeds × (`24` pre-acq trials + post-lesion snapshot probes + `5` recovery arms × `30` life trials + `plastic_on`/`plastic_off` VIP lesion/unperturbed matched-duration branches + 5 probe sets) on `N=1000, deg=40` laminar | `192.28 s` (`r5_lesions.json` `wall_sec=192.281`) | All 5 recovery arms branched from identical post-lesion snapshot; structural birth intervals `1000` ticks |
| R5 `summarize --write-docs` | single process | Pure JSON aggregation / markdown rendering from saved `r5_*.json` | `<1 s` | Zero simulations |
| Microcircuit viewer browser E2E (`verify_mc_viewer_e2e.py`) | single server + headless Chrome (`free_port()`) | 20 browser/HTTP/WebSocket checks (`N=800`) | `30.46 s` (`mc_viewer_e2e_summary.json` `wall_time_sec`) | 20/20 passed; separate from sim ticks/s throughput (sim server advances at viewer speed slider `200–300` ticks/s real-time budget, benchmark sim-only throughput measured separately above) |
| Legacy `check_acceptance.py` full (incl. internal pytest milestones & browser check) | sequential subprocesses | 24 acceptance checks M0–M6 | Multi-minute sequential suite (ran cleanly before any D1 pools; internal pytest suites e.g. M0 `13 passed in 1.77s`, M1 `11 passed in 4.06s` recorded inside `acceptance_summary.json` per-check evidence strings) | 24/24 passed |
| Legacy `verify_viewer_e2e.py` | single server + headless Chrome (`free_port()`) | 15 browser checks (`N=1000`) | ~tens of seconds wall (script prints pass count, does not persist wall JSON) | 15/15 passed |

### D1 frozen-primary meta-training and life evaluation walls (measured, `Pool(4)` wrapper)

| Stage | Parallelism | Work | Measured wall | Per-job mean wall / notes |
|---|---|---|---:|---|
| D1 `train` (`--part train --workers 4`, commit `a79c2ff` inner work) | `Pool(4)` via `make_spawn_context()`, 1 thread/worker, `torch` threads 1 | 24 meta-training jobs (`120` meta updates each, `B=8`, `K_trials_in_win=3` -> `bptt_horizon_ms=600 ms`, `N=256`, `mean_in_degree=32`): 8 `E-strict`, 8 `E-assisted`, 8 `E-noLatent` | **`10,677.0 s`** total pool wall (`~2.97 h`) | Mean per-job worker wall: `E-assisted` `2,133.0 s` (`35.5 min`), `E-strict` `2,043.0 s` (`34.1 min`), `E-noLatent` `1,148.2 s` (`19.1 min`, ~`1.86×` faster due to `K_latent=0` fewer input/output dims). All `rule_frozen=True` after training, `0` nonfinite losses. First 3 jobs of wave 1 reported `ep 1` wall `~17.4 s` (~`17.5 s` steady per meta update at 4-way concurrency for `K_latent=8`; `~9.2 s` per update for `E-noLatent`). |
| D1 `eval` (`--part eval --workers 4`, all 32 jobs fresh) | `Pool(4)` wrapper, 1 thread/worker | 32 life jobs × 4 life modes (`contingent, no_learning, shuffled_M_env, zero_modulator` = 128 life branches of 40 trials at `200 ms` + 3 frozen-clone probes per branch + ridge probes) | **`1,347.69 s`** stage wall (`~22.5 min`) | Per-job walls mostly `74–256 s` (`E-strict` `~148–175 s`, `A` `~75–136 s`, `E-assisted` `~215–256 s`); incremental JSONL flush per completed job enabled crash-safe resume. `report_d3a` immediately after `<1 s` (pure JSON/markdown merge). |

### D2 causal mechanism identification walls (`E-strict` seeds `21–28`, all `Pool(4)` wrapper, 1 thread/worker)

| D2 stage | Jobs / protocol | Measured wall |
|---|---|---:|
| `lag` (`mc_d2_lag_E-strict.json`) | 8 jobs × (`48` synapses × `8` latent channels × 2 offsets `0/10 ms` × `7` lags × `10` circular nulls, `T_obs=6000` ticks on N=256) | `<100 s` pool stage wall (`5/8` done at `55.1 s`; stage finished before `tau` started within first ~4 min combined with `tau`) |
| `tau` (`mc_d2_tau_E-strict.json`) | 8 jobs × isolated impulse `T_obs=1500 ms` + `R_rew=8` reward delays, `K=8` channels, `n_boot=30` bootstrap exp fits per channel | `<60 s` (`lag` + `tau` together completed within first `<230 s` of stage-1 chain before `scramble` log appeared) |
| `scramble` (`mc_d2_scramble_E-strict.json`) | 8 jobs × (`20` pre-branch life trials + `19` post-branch life segments each `12` life trials + `20` frozen-clone probe trials × 2 metrics, `K=8` permute & zero modes + `s_ampa` control + `no_learning` + `clean`) | `~4 min` pool wall (completed within ~240 s loop between stage logs) |
| `menv` (`mc_d2_menv_E-strict.json`) | 8 jobs × 4 reward shift delays + outcome-window block, paired `pl`/`nl` acquisition `n_life_trials=30` + probes | `~1–2 min` pool wall |
| `prereg` baseline delay curve (`mc_d2_prereg_scale_latent_decay.json`) | 8 jobs × 6 delays × 2 branches (`pl`,`nl`) × (`30` life + `20` probe trials), fixed `period_ms=310 ms` | **`323.7 s`** pool wall |
| `scale_sweep` (`mc_d2_scale_sweep_E-strict.json`) | 16 jobs (`gamma in {0.5, 2.0}` × 8 seeds) × same 6-delay fixed-period curve protocol | **`663.3 s`** pool wall (`point_band_and_direction_all_pass=False`, `all_predictions_pass=False`) |
| D2 stage-1 total CLI chain wall (`lag`+`tau`+`scramble`+`menv`+`prereg` sequential) | 5 sequential `Pool(4)` invocations (never concurrent pools) | **`1,097.0 s`** total chain wall |

### D2 item 6 `tau` prior ablation walls (Case 1 `E-strict`, seeds `21–24`)

| Stage | Work | Measured wall | Per-job walls |
|---|---|---:|---|
| Tau prior `train` (16 new jobs: `uniform_tau_learn`, `random_loguniform_learn`, `log_spaced_fixed`, `uniform_tau_fixed` × 4 seeds; `log_spaced_learn` baseline reused with 0 runs) | `Pool(4)` wrapper, 1 thread/worker, `120` meta updates each, `bptt_horizon_ms=600 ms` | 4 waves × ~`1,090 s` (~`73 min` pool wall; task chain wall `4,364.7 s` including post-pool ledger KeyError abort) | Wave means ~`1,100 s`/job (`uniform_tau_learn` `1,098–1,126 s`; `random_loguniform_learn` `1,070–1,103 s`; fixed waves similar ~`1,060–1,090 s`); ~`9.1–9.4 s` per meta update at 4-way concurrency (faster than D1 wave-1 `~17.5 s` earlier under lower competing desktop load — wall variance dominated by external CPU load, not `tau` prior compute cost) |
| Tau prior post-pool ledger reconcile (`--part train` idempotent skip-existing) | 0 simulations; reads 16 saved `.pt` metadata and updates ledger `status` | `~3 s` | 0 retrained jobs |
| Tau prior `eval` (`20` life jobs = 5 conditions × 4 seeds, D1 life protocol) | `Pool(4)` wrapper, 1 thread/worker | **`398.4 s`** stage wall | Per-job worker walls mostly `52–70 s` (`~15` waves? 5 batches of 4 ≈ `5 × 70 s` + tail ≈ `400 s`) |

### D3 stage walls so far (measured; `Pool(4)` wrapper, 1 thread/worker)

| D3 stage | Jobs / protocol | Measured wall |
|---|---|---:|
| D3 gates batch 1 (`release_0p7_L0`, `bg_plus25_L0`, `laminar_slab`, `sparser_local`) | 4 separate CLI `--part gates` runs (L0 fresh 8 jobs; graph gates L1 calib 6 + L0 fresh 8 + L1 fresh 8 per gate, nested sequential `em.run_pool` pools per gate invocation, 1 gate at a time) | `~360 s` combined wall for all 4 gates (`task bash-hes76i8u` total wall `361.9 s` included `delay_plus30ms` failed first pool ~40 s) |
| D3 gates batch 2 (`delay_plus30ms_ladder`, `delayed_xor_ladder` after A-config fix) | 2 separate CLI `--part gates` runs, each `l0_calib` 6 + `l1_calib` 9 + `l0_fresh` 8 + `l1_fresh` 8 = 31 jobs | `413.97 s` total for both gates combined (both exit 0; `l1_fresh` last pool per gate ~`68–75 s` wall for 8 jobs at `50` acq trials) |
| D3b `train` (`25` meta-trained jobs: 5 conditions × 5 seeds `21–25`, `n_meta_updates=120`, `K_trials_in_win=3`) | ONE `Pool(4)` for all 25 jobs | **`6,343.3 s`** pool wall (`~1.76 h`; per-job walls `287 s` at unthrottled tail single-worker up to `~1,220 s` under 4-way load; `sparse deg=16` jobs `~619 s` each; desktop CPU load variance large) |
| D3b `eval` (`baseline` + 5 D3b conditions: 30 E + 15 matched A = 45 life jobs) | ONE `Pool(4)` (`--part eval --conditions baseline,...`) | `<15 min` (`~65–82 s` mean per job at low desktop load; stage finished between ~4 and ~8 min loops — exact `part_eval` stage wall not separately stored in JSON, bounded by log loop timestamps `<900 s`) |
| D3 `size_transfer` (`N=1000` and `4000`: 10 E frozen-transfer jobs + 10 matched A jobs) | ONE `Pool(4)` (`st_recs` `imap` then `a_recs` `imap` sequentially inside one Pool context) | **`1,004.4 s`** total pool wall (E `N=1000` `101–103 s`/job; E `N=4000` `174–254 s`/job — lazy event-driven touching scales gently with N; A ref jobs remaining portion of `1,004.4 s`) |

### D3c training and evaluation walls (completing D3 measured walls)

| D3 stage | Jobs / protocol | Measured wall |
|---|---|---:|
| D3c `train` (`delay_plus30ms`, `stochastic_release_0p7`, `background_noise_plus25pct`: 15 meta-trained jobs on seeds `21–25`) | ONE `Pool(4)` (ran sequentially after `size_transfer` inside one exit-gated chain with fixed HEAD `8cde44a`/prior `77369c6` — inner runs `train` began before commit `8cde44a` so its budget outcome records inner run HEAD `77369c6` during training and `complete_e_strict_run` after pool) | **`4,861.9 s`** pool wall (`~81 min` for 15 jobs: `delay_plus30ms`/`release_0p7` jobs `~983–1,126 s` each at ~`8.8–9.5 s`/update; `background_noise_plus25pct` jobs ~`1,500–1,850 s` at 4-way contention due to higher network firing rates `~37.6 Hz` -> more active spike touches, dropping to `~8.8 s`/update for the final solo tail job) |
| D3c `eval` (`3` conditions × (`5` E + `5` matched A) = `30` life jobs, `--resume-eval`) | ONE `Pool(4)` (30 new jobs; 45 D3b records loaded from `d3_eval_records.jsonl` for lookup only) | **`~580 s`** task wall (`578.5 s` background task wall measured by harness; worker life-job walls mostly `62–107 s` and `bg` E jobs `~77 s`) — D3c incremental merge into `mc_d3_convergence.json` and `MC_D3` completed and `d3c.status="completed"` |

### Microcircuit live viewer FPS vs sim steps/s measured SEPARATELY (real headless Chrome + `serve-mc`)

- Script: `scripts/measure_mc_viewer_perf.py` (reproducible; writes `docs/data/mc_viewer_perf.json`, total script wall `37.52 s`). Server: `python -m ncalive_brain.cli serve-mc --config configs/microcircuit/v1_laminar.yaml --n-cells 1000` on its own `free_port()` and process group (killed cleanly in `finally`, no leftover processes; user's separate legacy server untouched). Browser: real `headless=new` Chrome with software WebGL SwiftShader flags (`--use-gl=angle --use-angle=swiftshader --enable-unsafe-swiftshader --disable-background-timer-throttling --disable-renderer-backgrounding --disable-backgrounding-occluded-windows`, window `1440×920`) — **software CPU rasterization, not hardware GPU FPS**.
- Distinct quantities measured (never conflated):
  - `viewer_rAF_fps_measured`: independent browser `requestAnimationFrame` frame count over a timed ~`3.02–3.16 s` window via CDP `Runtime.evaluate` (`awaitPromise=True`).
  - `viewer_dom_kpi_fps`: viewer's own displayed `#kpi-fps` value (`currentFps` computed inside `frameLoop` after each `scene.render()` over ~1 s windows, read after rAF window).
  - `server_viewer_fps_reported_by_client`: server `metrics.viewer_fps` (updated via viewer's WS `report_viewer_metrics` messages — depends on WS message arrival timing, so snapshot may reflect an earlier 1 s FPS window).
  - `sim_steps_per_sec_delta_over_wall`: exact lifetime step difference `(step_b - step_a)` from two `/api/status` reads divided by `perf_counter` elapsed (`3.001 s` window) — ground-truth server lifetime tick rate over that window.
  - `server_sim_steps_per_second_ema`: server runtime's internal EMA `metrics.sim_steps_per_second` (smoothed over its own metric refresh window — can read higher than the 3 s HTTP interval delta right after warmup or a render burst).

| Speed dropdown setting (`#sel-speed`) | rAF FPS measured (frames / window s) | Viewer DOM `#kpi-fps` | Server `viewer_fps` (client-reported) | Sim ticks/s `Δstep/Δwall` (`Δstep` / `s`) | Server `sim_steps_per_second` EMA | DOM `#kpi-sps` sample | Lifetime advancing (`running`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `200` (`200 ticks/s target`) | **`5.22`** (`16` frames / `3.065 s`) | `5.4` | `6.5` | **`135.29`** (`406` steps / `3.001 s`) | `208.57` | `199` | True (`step` `808 -> 1214` across rAF + HTTP windows) |
| `1000` (`1000 ticks/s target`) | **`4.11`** (`13` frames / `3.160 s`) | `6.8` | `6.6` | **`157.95`** (`474` steps / `3.001 s`) | `165.72` | `166` | True (`step` `1867 -> 2341`) |
| `0` (`Max (unthrottled)`) | **`6.95`** (`21` frames / `3.023 s`) | `5.6` | `5.6` | **`159.61`** (`479` steps / `3.001 s`) | `165.44` | `170` | True (`step` `3273 -> 3752`) |

- Zero uncaught JS exceptions and zero `console.error` messages during measurement (`zero_uncaught_js_exceptions=True`, `zero_console_errors=True`); guarded by `tests/test_mc_viewer_perf.py`.
- Interpretation (all three rates are genuinely different things and reported separately):
  1. **Software-WebGL render cost bottlenecks browser FPS (~`4–7` FPS), NOT the sim lifetime clock:** SwiftShader CPU rasterization of the 3D point-cloud/synapse scene costs ~`150–250 ms` per rendered frame on CPU (competing with server CPU work on the same machine), so browser `requestAnimationFrame` only ticks ~`4–7` times/s. Even at `Max (unthrottled)` sim target, browser render FPS is `6.95 FPS` (software rasterization bound, not sim tick cap).
  2. **Server sim lifetime advances independently at ~`135–160` ticks/s** over clean 3 s intervals (`sim_steps_per_sec_delta_over_wall` rises from `135.3` at `200` target to `~158–160` at `1000` and `unthrottled` targets) — lifetime never stalls or resets when browser FPS is low. Rate budget below `200` target (`135 Hz` measured over HTTP interval vs EMA `208`) reflects server loop wall between status polls including snapshot/broadcast serialization and CPU sharing with SwiftShader rendering; the server's EMA metric over its own internal window reads `165–209` ticks/s. Neither is misreported as pure offline kernel throughput.
  3. **Offline uncapped sim throughput is a different protocol and much higher:** R3 measured mechanistic A at `N=1000, deg=40` (`f_theta` frozen, threads `4`, tight benchmark loop with no browser/WebGL/WS broadcast overhead) at **`1,295.4 ticks/s`** (`~8×` the live viewer server loop's `~159` ticks/s unthrottled interval rate). Difference comes from viewer runtime per-step broadcast/metrics/HTTP/WS server loop overhead and CPU contention with software rendering — both numbers reported verbatim with their distinct protocols, never swapped.
- Fresh browser E2E re-verification on final code (immediately after perf measurement, same runtime code): legacy `verify_viewer_e2e.py` **`15/15 checks passed`** (exit 0) and microcircuit `verify_mc_viewer_e2e.py` **`20/20 checks passed`** (exit 0, `docs/data/mc_viewer_e2e_summary.json` rewritten fresh).
