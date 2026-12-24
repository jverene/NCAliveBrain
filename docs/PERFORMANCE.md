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
