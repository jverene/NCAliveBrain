"""Verified Potjans & Diesmann (2014) reference structural constants (potjans_data.py).

Primary source (fetched and inspected 2026-12-24):
https://github.com/INM-6/microcircuit-PD14-model/blob/main/PyNEST/src/microcircuit/parameter_definitions.py
https://github.com/INM-6/microcircuit-PD14-model/blob/main/PyNEST/src/microcircuit/model.py
https://github.com/INM-6/microcircuit-PD14-model/blob/main/PyNEST/src/microcircuit/helpers.py
Paper: Potjans & Diesmann 2014, Cerebral Cortex 24:785-806 (https://pmc.ncbi.nlm.nih.gov/articles/PMC3920768/).

Index convention verified from model.py and helpers.py:
- populations order = (L23E, L23I, L4E, L4I, L5E, L5I, L6E, L6I).
- CONN_PROBS[target_idx][source_idx] (matrix row = target population y, column = source population x,
  matching model.py `for i, target_pop ... for j, source_pop ...` indexing matrix[i][j] and
  `get_exc_inh_matrix` columns = presynaptic populations and `PSC_matrix_mean[0, 2]` doubling L4E->L23E).
- conn_probs_th is a length-8 vector indexed by cortical TARGET population (thalamic source is population 0
  in num_th_synapses_from_conn_probs); nonzero at L4E (0.0983), L4I (0.0619), L6E (0.0512), L6I (0.0196).

Note: PD14 reference uses current-based exponential PSC synapses (iaf_psc_exp). Our microcircuit track uses
conductance-based AMPA/NMDA(Mg2+)/GABA_A (+optional GABA_B) per blueprint, so PD14 PSC weights are NOT copied
as conductance quanta; only connectivity, laminar composition, delays, and background structure are borrowed,
and conductance quanta are calibrated on our plant with provenance ledger entries.
"""

from __future__ import annotations

import numpy as np

POTJANS_PARAM_URL = (
    "https://github.com/INM-6/microcircuit-PD14-model/blob/main/PyNEST/src/microcircuit/parameter_definitions.py"
)
POTJANS_MODEL_URL = (
    "https://github.com/INM-6/microcircuit-PD14-model/blob/main/PyNEST/src/microcircuit/model.py"
)
POTJANS_PAPER_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC3920768/"

POPULATIONS = ("L23E", "L23I", "L4E", "L4I", "L5E", "L5I", "L6E", "L6I")
LAYER_NAMES = ("L23", "L4", "L5", "L6")

FULL_NUM_NEURONS = np.array([20683, 5834, 21915, 5479, 4850, 1065, 14395, 2948], dtype=np.float64)

# [target_pop][source_pop]
CONN_PROBS = np.array(
    [
        (0.1009, 0.1689, 0.0437, 0.0818, 0.0323, 0.0, 0.0076, 0.0),
        (0.1346, 0.1371, 0.0316, 0.0515, 0.0755, 0.0, 0.0042, 0.0),
        (0.0077, 0.0059, 0.0497, 0.135, 0.0067, 0.0003, 0.0453, 0.0),
        (0.0691, 0.0029, 0.0794, 0.1597, 0.0033, 0.0, 0.1057, 0.0),
        (0.1004, 0.0622, 0.0505, 0.0057, 0.0831, 0.3726, 0.0204, 0.0),
        (0.0548, 0.0269, 0.0257, 0.0022, 0.06, 0.3158, 0.0086, 0.0),
        (0.0156, 0.0066, 0.0211, 0.0166, 0.0572, 0.0197, 0.0396, 0.2252),
        (0.0364, 0.001, 0.0034, 0.0005, 0.0277, 0.008, 0.0658, 0.1443),
    ],
    dtype=np.float64,
)

# Per cortical target population index 0..7 (L23E, L23I, L4E, L4I, L5E, L5I, L6E, L6I)
CONN_PROBS_TH = np.array([0.0, 0.0, 0.0983, 0.0619, 0.0, 0.0, 0.0512, 0.0196], dtype=np.float64)
K_CC_FULL = np.array([1600, 1500, 2100, 1900, 2000, 1900, 2900, 2100], dtype=np.float64)
RATE_CC_HZ = 8.0
TH_RATE_HZ = 120.0
NUM_TH_NEURONS = 902

# PD14 reference delay parameters (ms): excitatory sources delay_exc_mean = 1.5, inhibitory sources delay_inh_mean = 0.75
DELAY_EXC_MEAN_MS = 1.5
DELAY_INH_MEAN_MS = 0.75
DELAY_CV = 0.5

# PD14 reference mean firing rates in Hz (order POPULATIONS) from parameter_definitions full_mean_rates
PD14_REFERENCE_MEAN_RATES_HZ = np.array([0.903, 2.965, 4.414, 5.876, 7.569, 8.633, 1.105, 7.829], dtype=np.float64)

# GABA_B constants: Erev literature from gabab.mod / PMC4906029; effective tail decay computed by exact ODE fit
GABAB_EREV_MV = -95.0
GABAB_TAU_EFF_MS = 192.6
GABAB_PEAK_TIME_MS = 102.1
GABAB_SOURCE_URL = "https://github.com/ModelDBRepository/189154/blob/master/gabab.mod"
GABAB_PAPER_PMC = "https://pmc.ncbi.nlm.nih.gov/articles/PMC4906029/"


def layer_neuron_fractions() -> np.ndarray:
    out = np.empty(4, dtype=np.float64)
    total = float(FULL_NUM_NEURONS.sum())
    for li, (e, i) in enumerate(((0, 1), (2, 3), (4, 5), (6, 7))):
        out[li] = float(FULL_NUM_NEURONS[e] + FULL_NUM_NEURONS[i]) / total
    return out


def layer_exc_fractions() -> np.ndarray:
    out = np.empty(4, dtype=np.float64)
    for li, (e, i) in enumerate(((0, 1), (2, 3), (4, 5), (6, 7))):
        out[li] = float(FULL_NUM_NEURONS[e]) / float(FULL_NUM_NEURONS[e] + FULL_NUM_NEURONS[i])
    return out


def potjans_mean_indegree_by_pop() -> np.ndarray:
    """Expected full-density mean in-degree per population: sum_source p(target, source) * N_source."""
    return (CONN_PROBS * FULL_NUM_NEURONS[None, :]).sum(axis=1)


def pop8_index(is_exc: np.ndarray, layer_idx: np.ndarray) -> np.ndarray:
    """Map (is_exc, layer_idx in 0..3) to Potjans 8-population index (layer*2 + (0 E / 1 I))."""
    is_exc_i = (np.asarray(is_exc) > 0.5).astype(np.int64)
    lay = np.asarray(layer_idx, dtype=np.int64)
    return lay * 2 + (1 - is_exc_i)
