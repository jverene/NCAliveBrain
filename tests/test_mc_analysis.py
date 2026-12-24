"""Analytic ground-truth unit tests for D2 analysis functions."""

from __future__ import annotations

import numpy as np
import pytest

from ncalive_brain.microcircuit.analysis import (
    auc_score,
    blind_lag_decode,
    blocked_split_indices,
    coincidence_target,
    delta_50_from_curve,
    evaluate_scale_latent_decay_prediction,
    fit_exp_decay,
    pava_non_increasing,
    scale_latent_decay_prediction,
    scramble_selectivity,
)


def test_fit_exp_decay_recovers_analytic_tau_and_r2():
    t = np.linspace(0.0, 1000.0, 201)
    y = 2.5 * np.exp(-t / 80.0) + 0.1
    fit = fit_exp_decay(t, y)
    assert fit["tau_ms"] == pytest.approx(80.0, rel=1e-3)
    assert fit["amplitude"] == pytest.approx(2.5, rel=1e-3)
    assert fit["r2"] > 0.999999
    assert fit["single_exp_fit_good"] is True

    # Multi-timescale curve fit still returns finite result and does not fake R^2=1
    y2 = np.exp(-t / 10.0) + np.exp(-t / 300.0)
    fit2 = fit_exp_decay(t, y2)
    assert np.isfinite(fit2["tau_ms"]) and fit2["r2"] < 0.999


def test_delta_50_exact_crossing_censoring_and_pava():
    d = [10.0, 20.0, 100.0, 200.0, 500.0]
    g = [1.0, 1.0, 0.5, 0.0, 0.0]
    res = delta_50_from_curve(d, g, reference_delay_count=2)
    assert res["g_ref"] == pytest.approx(1.0)
    assert res["g_half"] == pytest.approx(0.5)
    assert res["Delta_50_ms"] == pytest.approx(100.0, rel=1e-9)
    assert res["censoring"] is None

    right = delta_50_from_curve(d, [1.0, 1.0, 1.0, 0.9, 0.8])
    assert right["Delta_50_ms"] is None and right["censoring"] == "right"
    no_gain = delta_50_from_curve(d, [0.0, 0.0, 0.0, 0.0, 0.0])
    assert no_gain["Delta_50_ms"] is None and no_gain["censoring"] == "no_positive_reference_gain"

    noisy_g = np.array([1.0, 0.7, 0.9, 0.4, 0.55, 0.2])
    iso = pava_non_increasing(noisy_g)
    assert np.all(np.diff(iso) <= 1e-12)
    assert np.isclose(iso.mean(), noisy_g.mean(), rtol=1e-12)


def test_scale_latent_decay_prediction_and_evaluation():
    p = scale_latent_decay_prediction(0.5, reference_Delta50_ms=100.0)
    assert p["predicted_direction"] == "decrease"
    assert p["predicted_Delta50_ms_central"] == pytest.approx(50.0)
    ev_ok = evaluate_scale_latent_decay_prediction(p, 48.0)
    assert ev_ok["pass"] is True and ev_ok["direction_match"] and ev_ok["ratio_in_band"]
    ev_bad_dir = evaluate_scale_latent_decay_prediction(p, 130.0)
    assert ev_bad_dir["pass"] is False and not ev_bad_dir["direction_match"]
    ev_uncensored = evaluate_scale_latent_decay_prediction(p, None)
    assert ev_uncensored["pass"] is False and ev_uncensored["evaluable"] is False

    p2 = scale_latent_decay_prediction(2.0, reference_Delta50_ms=100.0)
    assert p2["predicted_direction"] == "increase"
    assert evaluate_scale_latent_decay_prediction(p2, 190.0)["pass"] is True


def test_scramble_selectivity_definition_and_controls():
    res = scramble_selectivity(
        {"delayed": 0.8, "immediate": 0.75},
        {"delayed": 0.45, "immediate": 0.70},
        control_channel_perf={"e_lat_1": {"delayed": 0.77, "immediate": 0.73}},
    )
    assert res["L_delay"] == pytest.approx(0.35)
    assert res["L_imm"] == pytest.approx(0.05)
    assert res["S_sel"] == pytest.approx(0.30)
    assert res["S_sel_minus_control_mean"] > 0.25


def test_auc_and_blocked_split_invariants():
    assert auc_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert auc_score([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert auc_score([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    tr, te = blocked_split_indices(5000, block_size=200, test_fraction=0.4, guard=20)
    assert len(set(tr.tolist()) & set(te.tolist())) == 0
    min_gap = np.min(np.abs(tr[:, None] - te[None, :]))
    assert min_gap > 20


def test_blind_lag_decode_finds_planted_coincidence_trace_and_never_reads_future():
    # Future-leakage guard: coincidence_target at tick t must not change when pre/post at ticks >= t change
    pre0 = np.zeros(200)
    post0 = np.zeros(200)
    c0 = coincidence_target(pre0, post0, lag_ticks=10, pair_sep_ticks=20)
    pre1 = pre0.copy()
    pre1[190:] = 1.0
    post1 = post0.copy()
    post1[190:] = 1.0
    c1 = coincidence_target(pre1, post1, lag_ticks=10, pair_sep_ticks=20)
    assert np.array_equal(c0[:190], c1[:190])

    rng = np.random.default_rng(7)
    T = 10000
    pre = (rng.random(T) < 0.015).astype(np.float64)
    post = np.zeros(T, dtype=np.float64)
    post[40:] += pre[:-40]  # post occurs 40 ms after pre
    post = np.maximum(post, (rng.random(T) < 0.008).astype(np.float64))

    # Coincidence for lag=40 (post at t-40), pair_sep=40 (pre at t-80 -> pre 40 ms before post):
    # c[t] = pre[t-80] & post[t-40], and r_lat is that trace decayed with tau = 8 ms
    coinc = coincidence_target(pre, post, lag_ticks=40, pair_sep_ticks=40, mode="and")
    r_lat = np.zeros(T, dtype=np.float64)
    v = 0.0
    decay = np.exp(-1.0 / 8.0)
    for t in range(T):
        v = v * decay + coinc[t]
        r_lat[t] = v

    out = blind_lag_decode(
        r_lat, pre, post, lags_ms=[10, 40, 80], dt_ms=1.0, offset_ms=40.0, n_null=12, seed=123, block_ms=150.0
    )
    p40 = [d for d in out["per_lag"] if d["lag_ms"] == 40][0]
    assert p40["auc"] > 0.75
    assert p40["above_null95"] is True
    assert out["any_lag_above_null95"] is True
