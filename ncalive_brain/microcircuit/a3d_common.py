"""Shared pure constants for the Arm A persistent 3D (`A3D`) mainline program.

No engine, E-training, FastAPI, or viewer imports live here.
"""

from __future__ import annotations

A_MECHANISTIC_GROUPS = [
    "edge_strength",
    "pre_event",
    "post_event",
    "mod_env",
    "pre_trace",
    "post_trace",
    "elig",
]

A3D_REGION_NAMES = ["sens", "assc", "outp", "vis2", "subc", "cerb"]

A3D_MECHANISM_FLAGS_ALL_FALSE = {
    "stp": False,
    "gabab": False,
    "neuromod_fields": False,
    "extracellular_k": False,
    "synaptic_tag": False,
    "spine_turnover": False,
    "structural_birth": False,
    "adaptation": False,
}

CANONICAL_ABC_LABEL = (
    "distilled and hard-coded microscopic biophysics, potentially producing emergent collective computation and organization"
)

LOW_CONVERGENCE_LABEL_VERBATIM = "low-convergence / anecdotal — weak evidence for constraint-driven generality"

PROTECTED_SEED_SETS = {
    "eng_old_reserved_7000_7007": list(range(7000, 7008)),
    "of_dev_accept_3300_3307": list(range(3300, 3308)),
    "of_fresh_sci_3700_3707": list(range(3700, 3708)),
    "of_retired_3600_3607": list(range(3600, 3608)),
    "eng_prior_dev_3100_3133": list(range(3100, 3134)),
    "of_pilot_3200_3203": list(range(3200, 3204)),
}


def default_projection_weights_6x6() -> list[list[float]]:
    """Row = source region, column = target region (charter M8 orientation [src][dst]).

    Off-diagonal zeros are hard cross-region prohibitions.
    """
    return [
        [1.5, 2.5, 2.5, 1.0, 0.8, 0.0],
        [0.6, 1.5, 2.5, 1.5, 1.5, 0.5],
        [0.0, 1.0, 1.5, 0.8, 1.0, 0.0],
        [0.8, 2.0, 1.5, 1.5, 0.5, 0.0],
        [0.2, 1.5, 1.5, 0.5, 1.2, 1.5],
        [0.0, 0.5, 0.0, 0.2, 1.5, 1.2],
    ]


def forbidden_region_pairs(proj_w: list[list[float]]) -> list[tuple[int, int]]:
    r = len(proj_w)
    return [(i, j) for i in range(r) for j in range(r) if i != j and float(proj_w[i][j]) == 0.0]


def build_phenotype_dict(
    n: int,
    e_fraction: float,
    rng_np,
    region_idx,
    pv_fraction_of_in: float = 0.4,
    sst_fraction_of_in: float = 0.3,
    vip_fraction_of_5ht3ar: float = 0.4,
) -> dict:
    """Pure numpy phenotype metadata: PV/SST/5HT3aR non-overlapping, VIP subset of 5HT3aR (rule 14)."""
    import numpy as np

    n = int(n)
    perm = rng_np.permutation(n)
    n_exc = min(max(int(round(n * float(e_fraction))), 1), n - 1)
    is_exc = np.zeros(n, dtype=np.float64)
    is_exc[perm[:n_exc]] = 1.0
    is_gaba = 1.0 - is_exc

    gaba_ids = np.where(is_gaba > 0.5)[0]
    gaba_shuf = rng_np.permutation(gaba_ids)
    n_in = len(gaba_ids)
    n_pv = int(round(n_in * float(pv_fraction_of_in)))
    n_sst = min(int(round(n_in * float(sst_fraction_of_in))), max(0, n_in - n_pv))
    n_pv = min(n_pv, max(0, n_in - n_sst))
    c_pv = np.zeros(n, dtype=np.float64)
    c_sst = np.zeros(n, dtype=np.float64)
    c_5ht = np.zeros(n, dtype=np.float64)
    c_pv[gaba_shuf[:n_pv]] = 1.0
    c_sst[gaba_shuf[n_pv : n_pv + n_sst]] = 1.0
    rest5 = gaba_shuf[n_pv + n_sst :]
    c_5ht[rest5] = 1.0

    vip_expr = np.zeros(n, dtype=np.float64)
    n_vip = int(round(len(rest5) * float(vip_fraction_of_5ht3ar)))
    if n_vip > 0 and len(rest5) > 0:
        vip_ids = rng_np.permutation(rest5)[:n_vip]
        vip_expr[vip_ids] = 1.0
    vip_expr[c_5ht < 0.5] = 0.0

    r_idx = np.asarray(region_idx, dtype=np.int64).reshape(-1)
    if r_idx.shape[0] != n:
        raise ValueError("region_idx length must equal n")
    return {
        "is_exc": is_exc,
        "is_gaba": is_gaba,
        "c_PV": c_pv,
        "c_SST": c_sst,
        "c_5HT3aR": c_5ht,
        "vip_expr": vip_expr,
        "layer_idx": np.zeros(n, dtype=np.int64),
        "pop8_idx": np.where(is_exc > 0.5, 0, 1).astype(np.int64),
        "region_idx": r_idx.copy(),
    }
