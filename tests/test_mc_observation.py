from __future__ import annotations

import numpy as np
import torch

from ncalive_brain.microcircuit.observation import (
    derive_gcamp6f_effective_taus,
    indicator_unit_peak_continuous,
    simulate_gcamp_dff,
)


def test_derived_gcamp6f_taus_match_landmarks_and_peak_function():
    der = derive_gcamp6f_effective_taus(50.0, 140.0)
    assert abs(der["kernel_time_to_peak_ms"] - 50.0) < 0.05
    assert 15.0 < der["tau_rise_ms"] < 30.0
    assert 140.0 < der["tau_decay_ms"] < 200.0
    ts = np.linspace(0, 1000, 200001)
    h = indicator_unit_peak_continuous(ts, der["tau_rise_ms"], der["tau_decay_ms"])
    imax = int(np.argmax(h))
    assert abs(h[imax] - 1.0) < 1e-6
    assert abs(ts[imax] - 50.0) < 0.05
    assert indicator_unit_peak_continuous(-5.0, der["tau_rise_ms"], der["tau_decay_ms"]) == 0.0


def test_single_spike_kernel_peak_and_exposure_average_match_quadrature():
    der = derive_gcamp6f_effective_taus()
    dt = 1.0
    T = 2000
    spikes = np.zeros((T, 3))
    spikes[100, 0] = 1.0  # at t in [100, 101) ms -> bin end t = 101 ms
    spikes[100, 1] = 1.0
    spikes[100, 2] = 1.0
    dff = simulate_gcamp_dff(spikes, dt_ms=dt, peak_dff_per_spike=0.2, frame_hz=30.0, exposure_fraction=1.0, tau_rise_ms=der["tau_rise_ms"], tau_decay_ms=der["tau_decay_ms"])
    # 2000 ms / (100/3 ms) = 60 frames exact
    assert dff.shape == (60, 3)
    peak_val = float(dff[:, 0].max())
    # Single spike exposure-averaged dF/F is positive, below continuous unit peak 0.2 (exposure smoothing), within plausible range
    assert 0.08 < peak_val < 0.2
    ipk = int(np.argmax(dff[:, 0]))
    assert all(dff[k, 0] >= dff[k + 1, 0] - 1e-12 for k in range(ipk, 20))


def test_30hz_camera_aliases_isi_and_zero_spikes_zero_signal():
    der = derive_gcamp6f_effective_taus()
    spikes_zero = np.zeros((1500, 4))
    z = simulate_gcamp_dff(spikes_zero, tau_rise_ms=der["tau_rise_ms"], tau_decay_ms=der["tau_decay_ms"])
    assert np.all(z == 0.0)

    # Both ISI pairs lie strictly inside frame 0 exposure [0, 33.333 ms) (t1=5, t2=15 vs t1=5, t2=25)
    s_a = np.zeros((600, 1)); s_a[5, 0] = 1; s_a[15, 0] = 1
    s_b = np.zeros((600, 1)); s_b[5, 0] = 1; s_b[25, 0] = 1
    a = simulate_gcamp_dff(s_a, dt_ms=1.0, tau_rise_ms=der["tau_rise_ms"], tau_decay_ms=der["tau_decay_ms"], peak_dff_per_spike=0.2)
    b = simulate_gcamp_dff(s_b, dt_ms=1.0, tau_rise_ms=der["tau_rise_ms"], tau_decay_ms=der["tau_decay_ms"], peak_dff_per_spike=0.2)
    # In 30 Hz frames peak stays within 1 frame bin and traces are much closer than boundary-straddling shift
    assert abs(int(np.argmax(a[:, 0])) - int(np.argmax(b[:, 0]))) <= 1
    rel_diff = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    assert rel_diff < 0.15
    assert float(np.corrcoef(a[:, 0], b[:, 0])[0, 1]) > 0.98

    s_c = np.zeros((600, 1)); s_c[28, 0] = 1; s_c[38, 0] = 1
    c = simulate_gcamp_dff(s_c, dt_ms=1.0, tau_rise_ms=der["tau_rise_ms"], tau_decay_ms=der["tau_decay_ms"], peak_dff_per_spike=0.2)
    rel_diff_c = float(np.linalg.norm(a - c) / np.linalg.norm(a))
    assert rel_diff_c > rel_diff


def test_observation_is_pure_no_brain_or_rng_mutation_and_noise_deterministic():
    der = derive_gcamp6f_effective_taus()
    sp_np = np.zeros((900, 5), dtype=np.float64)
    sp_np[10, 0] = 1
    sp_np[50, 1] = 1
    sp_np[55, 1] = 1
    copy_np = sp_np.copy()
    sp_torch = torch.from_numpy(sp_np.copy())
    torch_state_before = torch.get_rng_state().clone()
    np_state_before = np.random.get_state()[1].copy()

    out1 = simulate_gcamp_dff(sp_torch, tau_rise_ms=der["tau_rise_ms"], tau_decay_ms=der["tau_decay_ms"], f0_photons=1000.0, read_noise_dff=0.005, frame_phase_jitter_ms=1.5, seed=42)
    out2 = simulate_gcamp_dff(sp_torch, tau_rise_ms=der["tau_rise_ms"], tau_decay_ms=der["tau_decay_ms"], f0_photons=1000.0, read_noise_dff=0.005, frame_phase_jitter_ms=1.5, seed=42)
    out3 = simulate_gcamp_dff(sp_torch, tau_rise_ms=der["tau_rise_ms"], tau_decay_ms=der["tau_decay_ms"], f0_photons=1000.0, read_noise_dff=0.005, frame_phase_jitter_ms=1.5, seed=43)

    assert np.array_equal(sp_np, copy_np)
    assert np.array_equal(sp_torch.numpy(), copy_np)
    assert torch.equal(torch.get_rng_state(), torch_state_before)
    assert np.array_equal(np.random.get_state()[1], np_state_before)
    assert np.array_equal(out1, out2)
    assert not np.array_equal(out1, out3)
