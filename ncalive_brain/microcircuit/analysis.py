"""D2 causal mechanism identification analysis: lag decoding, timescale fitting,
scramble selectivity, and Delta_50 curve estimation (numpy only, no sklearn/scipy needed).

All functions here are pure analysis on recorded arrays; none write into an organism.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ncalive_brain.microcircuit.tasks import RidgeProbe


def auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Rank-based Mann-Whitney AUC with average ranks for ties (handles 1-class case as 0.5)."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    s_sorted = s[order]
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_ranks_pos = float(ranks[y == 1].sum())
    return (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def blocked_split_indices(n: int, block_size: int = 200, test_fraction: float = 0.4, guard: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Interleaved contiguous blocks (train block then test block) with guard bands around test blocks."""
    if block_size < 10 or n < 4 * block_size:
        raise ValueError(f"n={n} too small for blocked split with block_size={block_size}")
    cycle = max(int(round(block_size / max(1e-6, 1.0 - test_fraction))), block_size + 2 * guard + 10)
    test_len = max(block_size, cycle - block_size - 2 * guard)
    tr_idx: list[int] = []
    te_idx: list[int] = []
    start = 0
    while start < n:
        tr_end = min(n, start + block_size)
        te_start = min(n, tr_end + guard)
        te_end = min(n, te_start + test_len)
        next_start = min(n, te_end + guard)
        if tr_end > start:
            tr_idx.extend(range(start, tr_end))
        if te_end > te_start:
            te_idx.extend(range(te_start, te_end))
        start = next_start
    return np.array(tr_idx, dtype=np.int64), np.array(te_idx, dtype=np.int64)


def coincidence_target(pre: np.ndarray, post: np.ndarray, lag_ticks: int, pair_sep_ticks: int = 0, mode: str = "and") -> np.ndarray:
    """Causal pair indicator strictly in the past of tick t.

    Anchor = post spike at `t - lag`; pre spike at `t - lag - pair_sep` (`pair_sep >= 0` is the
    pre->post separation, so pre precedes post). For `lag >= 1` both event indices are <= t-1
    (never reads future events relative to current tick t). Full-length [T] array.
    """
    pre_a = np.asarray(pre, dtype=np.float64).reshape(-1)
    post_a = np.asarray(post, dtype=np.float64).reshape(-1)
    T = len(pre_a)
    out = np.zeros(T, dtype=np.float64)
    lag = int(lag_ticks)
    sep = int(pair_sep_ticks)
    if lag < 1 or sep < 0:
        raise ValueError("coincidence_target requires lag_ticks >= 1 and pair_sep_ticks >= 0")
    t_idx = np.arange(T, dtype=np.int64)
    t_post = t_idx - lag
    t_pre = t_idx - lag - sep
    valid = (t_pre >= 0) & (t_post >= 0) & (t_post < T)
    tp = t_pre[valid]
    tq = t_post[valid]
    if mode == "and":
        out[valid] = ((pre_a[tp] > 0.5) & (post_a[tq] > 0.5)).astype(np.float64)
    elif mode == "product":
        out[valid] = pre_a[tp] * post_a[tq]
    else:
        raise ValueError(f"unknown coincidence mode {mode!r}")
    return out


def blind_lag_decode(
    r_lat: np.ndarray,
    pre: np.ndarray,
    post: np.ndarray,
    lags_ms: list[float] | tuple[float, ...] = (1, 5, 20, 50, 100, 200, 500),
    dt_ms: float = 1.0,
    offset_ms: float = 0.0,
    n_null: int = 20,
    seed: int = 0,
    alpha: float = 1.0,
    block_ms: float = 200.0,
) -> dict[str, Any]:
    """Decode past pre-post coincidence at each lag from ONE latent trace channel alone.

    Uses blocked train/test split with guard bands and circularly shifted target nulls
    (shifts drawn in middle half of series, preserving autocorrelation and marginal rate).
    """
    r = np.asarray(r_lat, dtype=np.float64).reshape(-1)
    pre_a = np.asarray(pre, dtype=np.float64).reshape(-1)
    post_a = np.asarray(post, dtype=np.float64).reshape(-1)
    T = len(r)
    pair_sep_ticks = max(0, int(round(offset_ms / dt_ms)))
    max_lag_ticks = max(int(round(l * float(dt_ms))) for l in lags_ms)
    # Common valid interior slice for all lags (t_pre = t - lag - pair_sep >= 0 for all lags)
    t0 = max_lag_ticks + pair_sep_ticks + 2
    t1 = T - 2
    if t1 - t0 < 4 * block_ms * dt_ms:
        raise ValueError(f"series too short ({T} ticks) for blind lag decoding")
    r_seg = r[t0:t1]
    pre_seg = pre_a[t0:t1]
    post_seg = post_a[t0:t1]
    tr_idx, te_idx = blocked_split_indices(
        len(r_seg), block_size=max(20, int(round(block_ms / dt_ms))), test_fraction=0.4, guard=max(5, int(round(10.0 / dt_ms)))
    )
    rng = np.random.default_rng(int(seed))
    n_seg = len(r_seg)
    min_shift = max(10, n_seg // 10)
    max_shift = max(min_shift + 1, n_seg - n_seg // 10)

    per_lag: list[dict[str, Any]] = []
    for lag_ms in lags_ms:
        lag_ticks = max(1, int(round(float(lag_ms) / float(dt_ms))))
        off_ticks = int(round(float(offset_ms) / float(dt_ms)))
        y_full = coincidence_target(pre_seg, post_seg, lag_ticks, pair_sep_ticks=off_ticks, mode="and")
        X_tr = r_seg[tr_idx].reshape(-1, 1)
        X_te = r_seg[te_idx].reshape(-1, 1)
        y_tr = y_full[tr_idx]
        y_te = y_full[te_idx]
        probe = RidgeProbe(alpha=float(alpha)).fit(X_tr, y_tr)
        pred_te = probe.predict(X_te)
        r2 = float(probe.r2(X_te, y_te))
        auc = auc_score(y_te, pred_te)

        null_r2: list[float] = []
        null_auc: list[float] = []
        for _ in range(int(n_null)):
            sh = int(rng.integers(min_shift, max_shift))
            y_sh = np.roll(y_full, sh)
            ysh_tr = y_sh[tr_idx]
            ysh_te = y_sh[te_idx]
            pr_n = RidgeProbe(alpha=float(alpha)).fit(X_tr, ysh_tr)
            pred_n = pr_n.predict(X_te)
            null_r2.append(float(pr_n.r2(X_te, ysh_te)))
            null_auc.append(auc_score(ysh_te, pred_n))
        nr2_95 = float(np.percentile(null_r2, 95)) if null_r2 else 0.0
        nauc_95 = float(np.percentile(null_auc, 95)) if null_auc else 0.5
        per_lag.append(
            {
                "lag_ms": float(lag_ms),
                "r2": r2,
                "auc": auc,
                "null95_r2": nr2_95,
                "null95_auc": nauc_95,
                "above_null95": bool(r2 > nr2_95 and auc > nauc_95 and auc > 0.5),
                "base_rate": float(np.mean(y_full)),
            }
        )
    best = max(per_lag, key=lambda d: (d["auc"] - d["null95_auc"]))
    return {
        "lags_ms": [float(x) for x in lags_ms],
        "offset_ms": float(offset_ms),
        "offset_convention": "pair_separation_ms (post at t - lag, pre at t - lag - offset; both strictly past for lag >= dt)",
        "n_null": int(n_null),
        "n_valid_ticks": int(n_seg),
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "per_lag": per_lag,
        "best_lag_ms": float(best["lag_ms"]),
        "any_lag_above_null95": any(d["above_null95"] for d in per_lag),
    }


def fit_exp_decay(times_ms: np.ndarray, values: np.ndarray, tau_search_ms: tuple[float, float] = (1.0, 20000.0)) -> dict[str, float]:
    """Fit v(t) = a * exp(-t / tau) + b by exact linear least squares on (a, b) at each candidate tau.

    Deterministic log-grid search + local golden refinement; reports R^2 goodness of fit.
    Never claims a single-exponential trace when R^2 is poor (caller checks r2).
    """
    t = np.asarray(times_ms, dtype=np.float64).reshape(-1)
    y = np.asarray(values, dtype=np.float64).reshape(-1)
    if len(t) != len(y) or len(t) < 4:
        raise ValueError("fit_exp_decay requires >=4 matched (t, v) points")
    lo, hi = float(tau_search_ms[0]), float(tau_search_ms[1])
    grid = np.geomspace(lo, hi, 240)

    def loss_and_params(log_tau: float) -> tuple[float, float, float, float]:
        tau = float(np.exp(log_tau))
        e = np.exp(-t / tau)
        A = np.column_stack([e, np.ones_like(e)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        pred = A @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        return ss_res, float(coef[0]), float(coef[1]), tau

    ss_grid = np.array([loss_and_params(np.log(tau))[0] for tau in grid])
    best_i = int(np.argmin(ss_grid))
    l_best = float(np.log(grid[best_i]))
    step = float(np.log(grid[1]) - np.log(grid[0]))
    a, b = l_best - step, l_best + step
    inv_phi = (np.sqrt(5.0) - 1.0) / 2.0
    x1 = b - inv_phi * (b - a)
    x2 = a + inv_phi * (b - a)
    f1 = loss_and_params(x1)[0]
    f2 = loss_and_params(x2)[0]
    for _ in range(60):
        if f1 < f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - inv_phi * (b - a)
            f1 = loss_and_params(x1)[0]
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + inv_phi * (b - a)
            f2 = loss_and_params(x2)[0]
    log_tau_best = 0.5 * (a + b)
    ss_res, amp, base, tau_ms = loss_and_params(log_tau_best)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-30 else 1.0
    return {
        "tau_ms": float(tau_ms),
        "amplitude": float(amp),
        "baseline": float(base),
        "r2": float(r2),
        "n_points": int(len(t)),
        "single_exp_fit_good": bool(r2 >= 0.8),
    }


def pava_non_increasing(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Weighted pool-adjacent-violators isotonic regression for a non-increasing sequence."""
    vals = np.asarray(y, dtype=np.float64).reshape(-1).tolist()
    n = len(vals)
    weights = [1.0] * n if w is None else np.asarray(w, dtype=np.float64).reshape(-1).tolist()
    v_stack: list[float] = []
    w_stack: list[float] = []
    c_stack: list[int] = []
    for i in range(n):
        v, wt, cnt = vals[i], weights[i], 1
        while v_stack and v_stack[-1] < v - 1e-15:
            pv, pw, pc = v_stack.pop(), w_stack.pop(), c_stack.pop()
            new_w = pw + wt
            v = (pw * pv + wt * v) / new_w if new_w > 0 else 0.0
            wt = new_w
            cnt += pc
        v_stack.append(v)
        w_stack.append(wt)
        c_stack.append(cnt)
    out: list[float] = []
    for v, cnt in zip(v_stack, c_stack):
        out.extend([v] * cnt)
    return np.asarray(out, dtype=np.float64)


def delta_50_from_curve(
    delays_ms: list[float] | np.ndarray,
    gains: list[float] | np.ndarray,
    reference_delay_count: int = 2,
) -> dict[str, Any]:
    """Estimate reward-delay half-effect point Delta_50 from a delayed-learning gain curve.

    Applies non-increasing isotonic regression (PAVA) on gains sorted by delay so a noisy
    empirical curve cannot create multiple artificial crossings. g_ref is the mean of the
    fitted values on the lowest `reference_delay_count` delays (low-delay reference gain).
    Delta_50 is linearly interpolated in log(delay) at gain = g_ref / 2.
    Right censoring (curve never drops to half of low-delay reference within tested range)
    reported explicitly as Delta_50_ms=None, censoring='right' rather than fake extrapolated
    numbers; g_ref <= 0 reported as 'no_positive_reference_gain'. Note 'left' censoring is
    mathematically unreachable under g_ref = mean(lowest-k isotonic gains) because iso[0] >= g_ref.
    """
    d = np.asarray(delays_ms, dtype=np.float64).reshape(-1)
    g = np.asarray(gains, dtype=np.float64).reshape(-1)
    if len(d) != len(g) or len(d) < 3:
        raise ValueError("delta_50_from_curve requires >=3 matched (delay, gain) points")
    if np.any(d <= 0):
        raise ValueError("delays_ms must be > 0 for log-delay interpolation")
    order = np.argsort(d, kind="mergesort")
    d_s = d[order]
    g_s = g[order]
    u_d, inv = np.unique(d_s, return_inverse=True)
    u_g = np.array([g_s[inv == i].mean() for i in range(len(u_d))], dtype=np.float64)
    if len(u_d) < 3:
        raise ValueError("need >=3 unique delays")
    iso = pava_non_increasing(u_g)
    k_ref = min(int(reference_delay_count), len(iso))
    g_ref = float(np.mean(iso[:k_ref]))
    g_half = 0.5 * g_ref
    out = {
        "delays_ms_sorted": u_d.tolist(),
        "raw_gains_sorted": u_g.tolist(),
        "isotonic_gains": iso.tolist(),
        "g_ref": g_ref,
        "g_half": g_half,
        "Delta_50_ms": None,
        "censoring": None,
    }
    if g_ref <= 0:
        out["censoring"] = "no_positive_reference_gain"
        return out
    if iso[-1] > g_half:
        out["censoring"] = "right"
        return out
    for i in range(len(iso) - 1):
        if iso[i] >= g_half >= iso[i + 1]:
            if iso[i] - iso[i + 1] < 1e-15:
                x_cross = float(np.log(u_d[i + 1]))
            else:
                frac = (iso[i] - g_half) / (iso[i] - iso[i + 1])
                x_cross = float(np.log(u_d[i]) + frac * (np.log(u_d[i + 1]) - np.log(u_d[i])))
            out["Delta_50_ms"] = float(np.exp(x_cross))
            return out
    out["censoring"] = "right"
    return out


def scale_latent_decay_prediction(
    gamma: float,
    reference_Delta50_ms: float | None = None,
    tol_exponent_low: float = 0.5,
    tol_exponent_high: float = 1.5,
) -> dict[str, Any]:
    """Pre-registered prediction for multiplying latent trace tau by gamma.

    Zero-order model: half-effect delay scales proportionally to trace timescale (Delta_50 ~ tau).
    Magnitude band uses [gamma^tol_exponent_low, gamma^tol_exponent_high] with endpoints sorted.
    """
    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    direction = "decrease" if gamma < 1.0 else ("increase" if gamma > 1.0 else "unchanged")
    b1 = gamma ** float(tol_exponent_low)
    b2 = gamma ** float(tol_exponent_high)
    lo, hi = min(b1, b2), max(b1, b2)
    pred_d50 = (float(reference_Delta50_ms) * gamma) if reference_Delta50_ms is not None else None
    band_d50 = (
        [float(reference_Delta50_ms) * lo, float(reference_Delta50_ms) * hi]
        if reference_Delta50_ms is not None
        else None
    )
    return {
        "gamma": gamma,
        "reference_Delta50_ms": float(reference_Delta50_ms) if reference_Delta50_ms is not None else None,
        "model_assumption": "half-effect reward delay Delta_50 scales proportionally to effective trace time constant tau_eff",
        "predicted_direction": direction,
        "predicted_ratio_central": gamma,
        "predicted_ratio_band": [lo, hi],
        "predicted_Delta50_ms_central": pred_d50,
        "predicted_Delta50_ms_band": band_d50,
        "tol_exponents": [float(tol_exponent_low), float(tol_exponent_high)],
    }


def evaluate_scale_latent_decay_prediction(pred: dict[str, Any], observed_Delta50_ms: float | None) -> dict[str, Any]:
    if observed_Delta50_ms is None or pred.get("predicted_Delta50_ms_central") is None:
        return {"evaluable": False, "direction_match": False, "ratio_in_band": False, "pass": False}
    ref_d50 = float(pred["reference_Delta50_ms"])
    obs_ratio = float(observed_Delta50_ms) / ref_d50 if ref_d50 > 0 else float("nan")
    d = str(pred["predicted_direction"])
    dir_ok = (d == "increase" and obs_ratio > 1.0) or (d == "decrease" and obs_ratio < 1.0) or (d == "unchanged" and abs(obs_ratio - 1.0) < 0.05)
    lo, hi = pred["predicted_ratio_band"]
    band_ok = bool(lo <= obs_ratio <= hi)
    return {
        "evaluable": True,
        "observed_Delta50_ms": float(observed_Delta50_ms),
        "reference_Delta50_ms": ref_d50,
        "observed_ratio": float(obs_ratio),
        "direction_match": bool(dir_ok),
        "ratio_in_band": band_ok,
        "pass": bool(dir_ok and band_ok),
    }


def scramble_selectivity(
    clean_perf: dict[str, float],
    scrambled_perf: dict[str, float],
    control_channel_perf: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """S_sel = L_delay - L_imm where L_c = Perf_clean_c - Perf_scrambled_c (per UNIFIED_MICROCIRCUIT sec 7).

    Positive S_sel means scrambling hurts delayed condition more than immediate condition.
    """
    for k in ("delayed", "immediate"):
        if k not in clean_perf or k not in scrambled_perf:
            raise ValueError("clean_perf and scrambled_perf must both contain 'delayed' and 'immediate'")
    l_delay = float(clean_perf["delayed"]) - float(scrambled_perf["delayed"])
    l_imm = float(clean_perf["immediate"]) - float(scrambled_perf["immediate"])
    s_sel = l_delay - l_imm
    out: dict[str, Any] = {
        "L_delay": l_delay,
        "L_imm": l_imm,
        "S_sel": s_sel,
        "clean_perf": dict(clean_perf),
        "scrambled_perf": dict(scrambled_perf),
    }
    if control_channel_perf:
        ctrl_s = []
        for _, sc in control_channel_perf.items():
            sd = float(clean_perf["delayed"]) - float(sc["delayed"])
            si = float(clean_perf["immediate"]) - float(sc["immediate"])
            ctrl_s.append(sd - si)
        arr = np.asarray(ctrl_s, dtype=np.float64)
        mean_c = float(arr.mean())
        std_c = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        out["control_S_sel_values"] = ctrl_s
        out["control_S_sel_mean"] = mean_c
        out["control_S_sel_std"] = std_c
        out["S_sel_minus_control_mean"] = s_sel - mean_c
        out["S_sel_z_vs_controls"] = (s_sel - mean_c) / (std_c + 1e-12)
    return out
