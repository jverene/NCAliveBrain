"""Locked A3D seed allocation and per-organism disjoint slot mapping (charter M14)."""

from __future__ import annotations

from ncalive_brain.microcircuit.a3d_common import PROTECTED_SEED_SETS
from ncalive_brain.microcircuit.tasks import seed_for_c_plus

A3D_DEFAULT_SCAFFOLD_SEED = 1_000_010
A3D_SCAFFOLD_VARIANT_SEEDS = [1_000_010 + k for k in range(20)]
A3D_CALIB_SEEDS = [1_000_101, 1_000_102, 1_000_103]
A3D_GATE_SEEDS = list(range(1_000_201, 1_000_207))
A3D_LIFE_SEEDS = list(range(1_000_301, 1_000_307))
A3D_EXTRA_LIFE_SEEDS = list(range(1_000_401, 1_000_405))

ORGANISM_SEEDS_ALL = sorted(
    set(
        A3D_SCAFFOLD_VARIANT_SEEDS
        + A3D_CALIB_SEEDS
        + A3D_GATE_SEEDS
        + A3D_LIFE_SEEDS
        + A3D_EXTRA_LIFE_SEEDS
    )
)

A3D_ORG_SEED_BLOCK = (1_000_000, 1_003_000)
A3D_STREAM_SEED_BLOCK = (1_006_000, 1_009_000)
A3D_SLOT_STRIDE = 70
FIXED_SUBSET_SEED = 1_006_001
COMMON_PROBE_STREAM_SEED = 777
COMMON_RIDGE_FIT_STREAM_SEED = 778


def organism_slot_base(seed: int) -> int:
    s = int(seed)
    if s not in ORGANISM_SEEDS_ALL:
        raise ValueError(f"seed {s} is not in locked ORGANISM_SEEDS_ALL ({len(ORGANISM_SEEDS_ALL)} seeds)")
    idx = ORGANISM_SEEDS_ALL.index(s)
    return A3D_STREAM_SEED_BLOCK[0] + A3D_SLOT_STRIDE * idx


def life_stream_seed(seed: int) -> int:
    return organism_slot_base(seed) + 0


def contingency_seed(seed: int, target_c_plus: int | None = None) -> int:
    base = organism_slot_base(seed)
    if target_c_plus is None:
        return base + 2
    cs = int(seed_for_c_plus(int(target_c_plus), base + 2))
    if not (base + 2 <= cs < base + 10):
        raise RuntimeError(f"contingency seed {cs} escaped reserved [base+2, base+10) window for seed {seed}")
    return cs


def ind_probe_stream_seed(seed: int) -> int:
    return organism_slot_base(seed) + 10


def structural_rng_seed(seed: int) -> int:
    return organism_slot_base(seed) + 20


def scaffold_rng_seed(scaffold_seed: int) -> int:
    return organism_slot_base(scaffold_seed) + 30


def all_a3d_slot_integers() -> list[int]:
    vals: list[int] = [int(FIXED_SUBSET_SEED)]
    for s in ORGANISM_SEEDS_ALL:
        base = organism_slot_base(s)
        vals.extend([base + 0, base + 1, base + 10, base + 20, base + 30])
        vals.extend(range(base + 2, base + 10))
        vals.append(contingency_seed(s, 0))
        vals.append(contingency_seed(s, 1))
    return sorted(set(int(v) for v in vals))


def validate_a3d_seed_plan() -> dict[str, object]:
    if len(ORGANISM_SEEDS_ALL) != 39 or len(set(ORGANISM_SEEDS_ALL)) != 39:
        raise ValueError("ORGANISM_SEEDS_ALL must contain exactly 39 distinct seeds")
    protected_flat = {int(v) for vals in PROTECTED_SEED_SETS.values() for v in vals}
    org_lo, org_hi = A3D_ORG_SEED_BLOCK
    st_lo, st_hi = A3D_STREAM_SEED_BLOCK
    for s in ORGANISM_SEEDS_ALL:
        if not (org_lo <= s < org_hi):
            raise ValueError(f"organism seed {s} outside {A3D_ORG_SEED_BLOCK}")
        if s in protected_flat:
            raise ValueError(f"organism seed {s} collides with protected seed set")
    slots = all_a3d_slot_integers()
    for v in slots:
        if not (st_lo <= v < st_hi):
            raise ValueError(f"slot integer {v} outside stream block {A3D_STREAM_SEED_BLOCK}")
        if v in protected_flat:
            raise ValueError(f"slot integer {v} collides with protected seed set")
    if len(slots) != 507:
        raise ValueError(f"expected 507 distinct slot integers, got {len(slots)}")
    return {
        "n_organism_seeds": len(ORGANISM_SEEDS_ALL),
        "n_slot_integers": len(slots),
        "org_seed_block": list(A3D_ORG_SEED_BLOCK),
        "stream_seed_block": list(A3D_STREAM_SEED_BLOCK),
        "slot_stride": A3D_SLOT_STRIDE,
        "max_slot_integer": max(slots),
        "protected_seed_disjoint": True,
    }
