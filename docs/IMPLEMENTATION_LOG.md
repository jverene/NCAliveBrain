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
