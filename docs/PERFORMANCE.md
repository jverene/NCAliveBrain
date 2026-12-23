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
