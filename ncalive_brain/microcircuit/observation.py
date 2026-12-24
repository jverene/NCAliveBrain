"""External GCaMP observation model (outside the brain, pure function of spikes).

AGENTS.md rule 13 / UNIFIED_MICROCIRCUIT.md section 12: the brain emits spikes; this module
maps recorded spikes to simulated 30 Hz camera dF/F traces via 2-state indicator kinetics
and camera exposure integration, plus optional Poisson shot noise and Gaussian read noise.
It never reads or writes brain state, never touches organism/global RNGs (uses its own
local numpy Generator seeded explicitly), and is never used as a training target for spikes.

Kinetics model: linear 2-state cascade
    dx/dt = r(t) - x / tau_rise,     dy/dt = x / tau_rise - y / tau_decay,
which produces the standard bi-exponential kernel h(t) ~ exp(-t/tau_decay) - exp(-t/tau_rise).
Exact ZOH uniform-in-bin discrete step response is convolved with spike counts via FFT and
integrated over camera exposures with exact piecewise-linear cumulative trapezoid integration.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

CHEN2013_PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/23868258/"
KIM2014_GCAMP6F_REVIEW_URL = (
    "https://neuronline.sfn.org/-/media/Project/Neuronline/PDFs/2015/"
    "Engineering-Fluorescent-Calcium-Sensor-Proteins-for-Imaging-Neural-Activity_with_logo.pdf"
)
LI2019_GCAMP6F_DECAY_URL = (
    "https://www.frontiersin.org/journals/cellular-neuroscience/articles/10.3389/fncel.2019.00274/full"
)

GCAMP6F_LITERATURE_LANDMARKS: dict[str, Any] = {
    "time_to_peak_1ap_ms": 50.0,
    "half_decay_1ap_ms": 140.0,
    "time_to_peak_origin": "literature (Kim et al. 2014 Neuron review of GCaMP6: ~50 ms time-to-peak after 1 AP)",
    "half_decay_origin": "literature (Kim et al. 2014 review: GCaMP6f half decay t_1/2 after 1 AP ~140 ms; Li et al. 2019 cites ~200 ms decay time constant = 140/ln(2) ~ 202 ms)",
    "time_to_peak_source_url": KIM2014_GCAMP6F_REVIEW_URL,
    "half_decay_source_url": KIM2014_GCAMP6F_REVIEW_URL,
    "decay_crosscheck_source_url": LI2019_GCAMP6F_DECAY_URL,
    "chen2013_pubmed_url": CHEN2013_PUBMED_URL,
}


def indicator_unit_peak_continuous(t_ms: np.ndarray | float, tau_rise_ms: float, tau_decay_ms: float) -> np.ndarray:
    t = np.asarray(t_ms, dtype=np.float64)
    tau_r = float(tau_rise_ms)
    tau_d = float(tau_decay_ms)
    if tau_r <= 0 or tau_d <= 0 or tau_r >= tau_d:
        raise ValueError("require 0 < tau_rise_ms < tau_decay_ms")
    a = 1.0 / tau_r
    b = 1.0 / tau_d
    t_peak = math.log(tau_d / tau_r) / (a - b)
    h = np.exp(-t * b) - np.exp(-t * a)
    h = np.where(t >= 0.0, h, 0.0)
    h_peak = math.exp(-t_peak * b) - math.exp(-t_peak * a)
    return h / h_peak


def derive_gcamp6f_effective_taus(
    time_to_peak_ms: float = 50.0, half_decay_ms: float = 140.0
) -> dict[str, float]:
    """Derive 2-state ODE (tau_rise_ms, tau_decay_ms) matching measured 1-AP t_peak and t_1/2 landmarks.

    tau_decay_ms is initialized from t_1/2 / ln(2) and both (tau_rise, tau_decay) are refined jointly by
    Newton so exact kernel time-to-peak and kernel half-decay AFTER PEAK (t_50% - t_peak) match the
    measured 1-AP landmarks (`t_peak_ms` and `half_decay_ms`) to <0.05 ms. Note t_1/2 is measured from
    peak to half-peak, not from stimulus onset.
    Origin of derived taus: `inferred` from the two `literature` landmarks above.
    """
    t_pk_target = float(time_to_peak_ms)
    t_half_target = float(half_decay_ms)
    tau_d = t_half_target / math.log(2.0)

    def t_peak_of(tr: float, td: float) -> float:
        a = 1.0 / tr
        b = 1.0 / td
        return math.log(a / b) / (a - b)

    lo, hi = 0.1, tau_d * 0.8
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if t_peak_of(mid, tau_d) < t_pk_target:
            lo = mid
        else:
            hi = mid
    tau_r = 0.5 * (lo + hi)

    for _ in range(40):
        tr, td = tau_r, tau_d
        pk = t_peak_of(tr, td)

        def t_half_of(tr_: float, td_: float) -> float:
            a = 1.0 / tr_
            b = 1.0 / td_
            tp = math.log(a / b) / (a - b)
            hp = math.exp(-tp * b) - math.exp(-tp * a)
            lo_t, hi_t = tp, tp * 20.0 + 10.0 * td_
            for _b in range(60):
                mid_t = 0.5 * (lo_t + hi_t)
                hv = math.exp(-mid_t * b) - math.exp(-mid_t * a)
                if hv > 0.5 * hp:
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            return 0.5 * (lo_t + hi_t) - tp

        th = t_half_of(tr, td)
        err_pk = pk - t_pk_target
        err_th = th - t_half_target
        if abs(err_pk) < 1e-4 and abs(err_th) < 1e-4:
            break
        eps = 1e-4
        j_pk_tr = (t_peak_of(tr + eps, td) - pk) / eps
        j_pk_td = (t_peak_of(tr, td + eps) - pk) / eps
        j_th_tr = (t_half_of(tr + eps, td) - th) / eps
        j_th_td = (t_half_of(tr, td + eps) - th) / eps
        det = j_pk_tr * j_th_td - j_pk_td * j_th_tr
        if abs(det) < 1e-12:
            break
        dtr = (-err_pk * j_th_td + err_th * j_pk_td) / det
        dtd = (-err_th * j_pk_tr + err_pk * j_th_tr) / det
        tau_r = max(0.05, tr + dtr)
        tau_d = max(tau_r * 1.1, td + dtd)

    return {
        "tau_rise_ms": float(tau_r),
        "tau_decay_ms": float(tau_d),
        "kernel_time_to_peak_ms": float(t_peak_of(tau_r, tau_d)),
        "target_time_to_peak_ms": t_pk_target,
        "half_decay_definition": "time from kernel peak to half-peak (t_1/2 after peak)",
        "target_half_decay_ms": t_half_target,
        "origin": "inferred_from_literature_landmarks",
    }


def exact_discrete_kernel_unit_peak(
    tau_rise_ms: float, tau_decay_ms: float, dt_ms: float, kernel_max_ms: float | None = None
) -> np.ndarray:
    """Exact ZOH step-response kernel of 2-state cascade for unit spike per arrival bin, unit max."""
    tau_r = float(tau_rise_ms)
    tau_d = float(tau_decay_ms)
    dt = float(dt_ms)
    if dt <= 0:
        raise ValueError("dt_ms must be > 0")
    if tau_r <= 0 or tau_d <= tau_r:
        raise ValueError("require 0 < tau_rise_ms < tau_decay_ms")
    a = 1.0 / tau_r
    b = 1.0 / tau_d
    kmax = float(kernel_max_ms) if kernel_max_ms is not None else max(3000.0, 15.0 * tau_d)
    n_k = max(8, int(math.ceil(kmax / dt)) + 1)
    m = np.arange(n_k, dtype=np.float64)
    e_am = np.exp(-a * m * dt)
    e_bm = np.exp(-b * m * dt)
    e_a_dt = math.exp(-a * dt)
    e_b_dt = math.exp(-b * dt)
    m10 = (a / (a - b)) * (e_b_dt - e_a_dt)
    x1 = (1.0 - e_a_dt) / (a * dt)
    y1 = ((1.0 - e_b_dt) / b - m10 / a) / dt
    y_seq = x1 * (a / (a - b)) * (e_bm - e_am) + y1 * e_bm
    peak = float(y_seq.max())
    if peak <= 0:
        raise ValueError("non-positive kernel peak; check parameters")
    return y_seq / peak


def _convolve_along_time(spikes: np.ndarray, kernel: np.ndarray, max_fft_elems: int = 2_000_000) -> np.ndarray:
    T, N = spikes.shape
    K = int(kernel.shape[0])
    nfft = 1 << int(math.ceil(math.log2(max(8, T + K - 1))))
    # Cap neurons per chunk so rfft complex128 temporary stays modest (~32 MB).
    n_chunk = max(1, min(N, int(max_fft_elems // max(1, nfft))))
    out = np.empty((T, N), dtype=np.float64)
    kf = np.fft.rfft(kernel, n=nfft)
    for s0 in range(0, N, n_chunk):
        s1 = min(N, s0 + n_chunk)
        sf = np.fft.rfft(spikes[:, s0:s1], n=nfft, axis=0)
        conv = np.fft.irfft(sf * kf[:, None], n=nfft, axis=0)[:T]
        out[:, s0:s1] = conv
    return out


def _piecewise_linear_cumulative_trapezoid(y_anchors: np.ndarray, t_anchors_ms: np.ndarray) -> np.ndarray:
    dt_seg = np.diff(t_anchors_ms)
    areas = 0.5 * (y_anchors[:-1] + y_anchors[1:]) * dt_seg[:, None]
    c = np.zeros((y_anchors.shape[0], y_anchors.shape[1]), dtype=np.float64)
    c[1:] = np.cumsum(areas, axis=0)
    return c


def simulate_gcamp_dff(
    spikes: np.ndarray | Any,
    dt_ms: float = 1.0,
    tau_rise_ms: float | None = None,
    tau_decay_ms: float | None = None,
    peak_dff_per_spike: float = 0.2,
    frame_hz: float = 30.0,
    exposure_fraction: float = 1.0,
    frame_phase_jitter_ms: float = 0.0,
    frame_start_ms: float = 0.0,
    f0_photons: float | None = None,
    read_noise_dff: float = 0.0,
    seed: int = 0,
    kernel_max_ms: float | None = None,
) -> np.ndarray:
    """Pure mapping spikes [T, N] (or [T]) at bin width dt_ms -> simulated dF/F [n_frames, N].

    Returns numpy float64 array. Does not mutate `spikes`, any brain state, or global RNGs.
    """
    if hasattr(spikes, "detach") and hasattr(spikes, "cpu"):
        sp_arr = spikes.detach().cpu().numpy()
    else:
        sp_arr = np.asarray(spikes)
    if sp_arr.ndim == 1:
        sp_arr = sp_arr[:, None]
    if sp_arr.ndim != 2:
        raise ValueError(f"spikes must be 1D or 2D [T, N], got shape {sp_arr.shape}")
    sp_f = np.array(sp_arr, dtype=np.float64, copy=True)  # copy so input is never aliased/mutated
    T, N = sp_f.shape
    dt = float(dt_ms)
    if dt <= 0 or frame_hz <= 0 or peak_dff_per_spike < 0:
        raise ValueError("require dt_ms > 0, frame_hz > 0, peak_dff_per_spike >= 0")
    if not (0.0 < float(exposure_fraction) <= 1.0):
        raise ValueError("exposure_fraction must be in (0, 1]")
    if f0_photons is not None and float(f0_photons) <= 0:
        raise ValueError("f0_photons must be positive if provided")

    if tau_rise_ms is None or tau_decay_ms is None:
        der = derive_gcamp6f_effective_taus()
        tr = float(der["tau_rise_ms"] if tau_rise_ms is None else tau_rise_ms)
        td = float(der["tau_decay_ms"] if tau_decay_ms is None else tau_decay_ms)
    else:
        tr, td = float(tau_rise_ms), float(tau_decay_ms)

    if T == 0:
        return np.zeros((0, N), dtype=np.float64)

    kernel = exact_discrete_kernel_unit_peak(tr, td, dt, kernel_max_ms=kernel_max_ms)
    u = _convolve_along_time(sp_f, kernel)  # u[k] at bin-end time (k+1)*dt

    # Piecewise-linear anchors at t=0 (u=0) and bin-end times (k+1)*dt.
    t_anchors = np.arange(0, T + 1, dtype=np.float64) * dt
    u_anchors = np.zeros((T + 1, N), dtype=np.float64)
    u_anchors[1:] = u
    c_anchors = _piecewise_linear_cumulative_trapezoid(u_anchors, t_anchors)

    period_ms = 1000.0 / float(frame_hz)
    exp_ms = period_ms * float(exposure_fraction)
    t_total_ms = T * dt
    rng = np.random.default_rng(int(seed))
    # Frame i center nominal at frame_start_ms + (i + 0.5)*period_ms; exposure centered on center.
    n_frames = max(0, int(math.floor((t_total_ms - float(frame_start_ms) - exp_ms) / period_ms + 1e-9)) + 1)
    if n_frames == 0:
        return np.zeros((0, N), dtype=np.float64)

    idx_f = np.arange(n_frames, dtype=np.float64)
    centers_ms = float(frame_start_ms) + (idx_f + 0.5) * period_ms
    if frame_phase_jitter_ms > 0:
        centers_ms = centers_ms + rng.uniform(-0.5, 0.5, size=n_frames) * float(frame_phase_jitter_ms)
    t_st = centers_ms - 0.5 * exp_ms
    t_en = centers_ms + 0.5 * exp_ms
    t_st_c = np.clip(t_st, 0.0, t_total_ms)
    t_en_c = np.clip(t_en, 0.0, t_total_ms)

    def eval_cum_exact(tq: np.ndarray) -> np.ndarray:
        pos = tq / dt
        i0 = np.clip(np.floor(pos).astype(np.int64), 0, T - 1)
        y0 = u_anchors[i0]
        y1 = u_anchors[i0 + 1]
        s = np.clip(tq - t_anchors[i0], 0.0, dt)[:, None]
        seg_area = y0 * s + 0.5 * (y1 - y0) * (s ** 2) / dt
        return c_anchors[i0] + seg_area

    int_u = (eval_cum_exact(t_en_c) - eval_cum_exact(t_st_c)) / exp_ms
    dff_clean = float(peak_dff_per_spike) * int_u

    if f0_photons is None and read_noise_dff <= 0:
        return dff_clean

    out = dff_clean.copy()
    if f0_photons is not None:
        mean_photons = float(f0_photons) * np.maximum(1e-6, 1.0 + out)
        photons = rng.poisson(mean_photons).astype(np.float64)
        out = (photons - float(f0_photons)) / float(f0_photons)
    if read_noise_dff > 0:
        out = out + rng.normal(0.0, float(read_noise_dff), size=out.shape)
    return out
