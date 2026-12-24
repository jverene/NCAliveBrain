"""Unit tests for R1 stepwise mechanisms (all behind flags, default off) and structural turnover."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from ncalive_brain.microcircuit.config import STRICT_E_GROUPS, MicrocircuitConfig
from ncalive_brain.microcircuit.delivery import (
    apply_stp_plant_at_tick,
    compute_arriving_pairs,
    compute_extended_delivery,
)
from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.mechanisms_r1 import neighbor_mean_field
from ncalive_brain.microcircuit.plasticity import apply_plasticity_at_tick
from ncalive_brain.microcircuit.plant import membrane_substep
from ncalive_brain.microcircuit.state import MicrocircuitState
from ncalive_brain.microcircuit.structural import run_structural_rewire


def _force_stream(st: MicrocircuitState, t: int, pre_spk: torch.Tensor, post_spk: torch.Tensor, m_env: torch.Tensor) -> None:
    st.spike_now = post_spk.clone()
    st.m_env = m_env.clone()
    L = st.spike_ring.shape[1]
    st.spike_ring[:, t % L, :] = pre_spk


def _lazy_vs_dense_forced(arm: str, mech_flags: dict[str, bool], T: int = 600, plast_flags: dict | None = None) -> float:
    ov: dict = {
        "graph": {"num_cells": 60, "mean_in_degree": 10},
        "plasticity": {"plasticity_interval_ticks": 5},
        "mechanisms": mech_flags,
        "params": {"edge_init_out_std": 0.03},
    }
    if plast_flags:
        ov["plasticity"].update(plast_flags)
    cfg = MicrocircuitConfig.for_arm(arm, seed=23, overrides=ov)
    B = 1 if mech_flags.get("spine_turnover") else 2
    el = MicrocircuitEngine(cfg, B=B, device="cpu", dtype=torch.float64)
    ed = el.clone()
    ed.dense_reference = True
    # Enable flags-appropriate plasticity update
    el.plasticity_enabled = True
    ed.plasticity_enabled = True
    touch_m_local = cfg.plasticity.mech_mod_source in ("m_local", "DA")
    local_ch = "DA" if cfg.plasticity.mech_mod_source == "DA" else "m_local"
    touch_m_env = "mod_env" in el.reg.allowed_groups
    g = torch.Generator().manual_seed(321)
    mx = 0.0

    for t in range(T):
        pre = (torch.rand((B, el.N), generator=g) < 0.06).to(torch.float64)
        post = (torch.rand((B, el.N), generator=g) < 0.05).to(torch.float64)
        m = (torch.rand((B,), generator=g) < 0.05).to(torch.float64)
        # Execute STP plant on arrivals then plasticity on forced streams (same as engine.step_one order)
        for eng in (el, ed):
            st = eng.state
            st.spike_now = post.clone()
            st.m_env = m.clone()
            st.spike_ring[:, t % st.spike_ring.shape[1], :] = pre
            b_arr, e_arr = compute_arriving_pairs(st, tick=t)
            if cfg.mechanisms.stp:
                # For dense reference keep edge_last_t semantics consistent: apply STP via lazy touch on both
                # (then dense plasticity materializes all rows to t from edge_last_t).
                apply_stp_plant_at_tick(st, t, b_arr, e_arr, dense_in_place=False)
            apply_plasticity_at_tick(
                st,
                eng.rule,
                tick=t,
                modulator_gain=1.0,
                touch_m_local=touch_m_local,
                touch_m_env=touch_m_env,
                plasticity_enabled=True,
                dense_reference=eng.dense_reference,
                arrival_pairs=(b_arr, e_arr),
                local_mod_channel=local_ch,
            )
            st.tick = t + 1
        err = float((el.materialized_edge_ch(t=t) - ed.state.edge_ch).abs().max().item())
        mx = max(mx, err)
    assert el.state.counters["dense_all_edge_passes"] == 0
    assert ed.state.counters["dense_all_edge_passes"] == T
    return mx


@pytest.mark.parametrize("flags", [
    {"stp": True},
    {"spine_turnover": True},
    {"gabab": True},
    {"stp": True, "gabab": True, "adaptation": True},
])
def test_r1_mechanisms_lazy_vs_dense_equivalence_float64(flags):
    mx = _lazy_vs_dense_forced("A", flags, T=500)
    assert mx < 1e-12, f"lazy/dense diff {mx} with flags {flags}"


def test_stp_tm_equations_and_release_factor_exact():
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=4,
        overrides={
            "graph": {"num_cells": 30, "mean_in_degree": 5},
            "mechanisms": {"stp": True},
            "mech": {"stp_U0": 0.3, "stp_tau_facil_ms": 100.0, "stp_tau_rec_ms": 300.0},
            "plasticity": {"plasticity_enabled": False},
        },
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float64)
    st = eng.state
    E = st.E
    u_idx = eng.reg.e_idx("stp_u")
    x_idx = eng.reg.e_idx("stp_x")
    s_idx = eng.reg.e_idx("s_ampa")

    # First isolated arrival from rest: u_prev=0, x_prev=1 -> u_new=U0, rel_norm=1.0 exact, x_new=1-U0
    e0 = torch.tensor([0, 1, 2], dtype=torch.long)
    b0 = torch.zeros(3, dtype=torch.long)
    s_before = st.edge_ch[0, e0, s_idx].clone()
    rel1 = apply_stp_plant_at_tick(st, 0, b0, e0)
    assert torch.allclose(rel1, torch.ones_like(rel1), atol=1e-14, rtol=0)
    u_after1 = float(st.edge_ch[0, 0, u_idx].item())
    x_after1 = float(st.edge_ch[0, 0, x_idx].item())
    assert abs(u_after1 - 0.3) < 1e-14
    assert abs(x_after1 - (1.0 - 0.3 * 1.0)) < 1e-14
    # Non-transmitter/other channels s_* preserved bitwise by whole-row lazy touch
    assert torch.equal(st.edge_ch[0, e0, s_idx], s_before)

    # Second arrival after elapsed dt = 50 ms: u_prev = u_after1*exp(-50/100), x_prev = 1 + (x_after1-1)*exp(-50/300)
    dt_ms = 50.0
    u_prev2 = 0.3 * math.exp(-dt_ms / 100.0)
    x_prev2 = 1.0 + ((1.0 - 0.3) - 1.0) * math.exp(-dt_ms / 300.0)
    u_new2 = u_prev2 + 0.3 * (1.0 - u_prev2)
    rel2_exp = (u_new2 * x_prev2) / 0.3
    rel2 = apply_stp_plant_at_tick(st, 50, b0, e0)
    assert torch.allclose(rel2, torch.full_like(rel2, rel2_exp), atol=1e-13, rtol=0)
    # Facilitation on rapid 2nd spike -> rel_norm above baseline 1? At U=0.3 tau_f=100: u_new2=0.3*exp(-0.5)+0.3*(1-u_prev2) ~0.486 -> u_new2*x_prev2/0.3 > 1
    assert float(rel2[0].item()) > 1.0

    # Stochastic-free conductance delivery respects STP release_factor via compute_extended_delivery
    d_a1, d_n1, d_g1, _ = compute_extended_delivery(st, 100, None, 1.0, (b0, e0))
    assert torch.isfinite(d_a1).all()


def test_stp_active_even_when_plasticity_disabled_in_engine_step():
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=5,
        overrides={"graph": {"num_cells": 60, "mean_in_degree": 10}, "mechanisms": {"stp": True}, "plasticity": {"plasticity_enabled": False}},
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    eng.plasticity_enabled = False
    with torch.no_grad():
        for t in range(80):
            eng.state.spike_ring[:, t % eng.state.spike_ring.shape[1], :] = (torch.rand(eng.N) < 0.2).float()
            eng.state.spike_now = (torch.rand(eng.N) < 0.2).float()
            # Run plant only (engine.step_one overwrites spike_ring during plant so directly call STP + plasticity)
            b_arr, e_arr = compute_arriving_pairs(eng.state, tick=t)
            apply_stp_plant_at_tick(eng.state, t, b_arr, e_arr)
    assert eng.state.counters["stp_release_updates"] > 0
    assert eng.state.counters["edge_rows_materialized"] < eng.E * 80  # sparse arrivals only


def test_gabab_reversal_and_dale_law_and_noninterference_in_e():
    # Reversal hyperpolarizing toward -95 mV from -65 mV
    cfg = MicrocircuitConfig.for_arm(
        "E-strict", seed=2, overrides={"graph": {"num_cells": 40, "mean_in_degree": 8}, "mechanisms": {"gabab": True}}
    )
    z = torch.zeros((1, 40), dtype=torch.float64)
    v_neg65 = torch.full((1, 40), -65.0, dtype=torch.float64)
    v1, *_ = membrane_substep(cfg, v_neg65, z, z, z, z, g_gabab=torch.full((1, 40), 0.5, dtype=torch.float64), e_gabab=-95.0)
    assert torch.all(v1 < -65.0) and torch.all(v1 > -95.0)

    # Dale's law: set s_gabab high on excitatory sources, zero on inhibitory -> GABA_B delivery must be zero
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    st = eng.state
    gb_idx = eng.reg.e_idx("s_gabab")
    st.edge_ch[:, :, gb_idx] = 5.0
    is_exc = st.topo.edge_src_is_exc > 0.5
    e_exc_only = torch.nonzero(is_exc, as_tuple=True)[0][:10]
    b_exc = torch.zeros(len(e_exc_only), dtype=torch.long)
    _, _, _, dgb_e = compute_extended_delivery(st, 1, None, 1.0, (b_exc, e_exc_only))
    assert float(dgb_e.abs().sum().item()) == 0.0
    st.edge_ch[:, :, gb_idx] = torch.where(is_exc.unsqueeze(0), torch.tensor(0.0), st.edge_ch[:, :, gb_idx])
    # Put positive s_gabab on GABA sources and check nonzero delivery on their targets
    gaba_eids = torch.nonzero(~is_exc, as_tuple=True)[0][:10]
    st.edge_ch[0, gaba_eids, gb_idx] = 2.0
    _, _, _, dgb_g = compute_extended_delivery(st, 1, None, 1.0, (torch.zeros(len(gaba_eids), dtype=torch.long), gaba_eids))
    assert float(dgb_g.abs().sum().item()) > 0.0

    # E-strict edge head cannot read STP u/x channels even when stp=True
    cfg_stp_e = MicrocircuitConfig.for_arm(
        "E-strict", seed=3, overrides={"graph": {"num_cells": 40, "mean_in_degree": 8}, "mechanisms": {"stp": True}, "params": {"edge_init_out_std": 0.2}}
    )
    eng_e = MicrocircuitEngine(cfg_stp_e, B=1, device="cpu")
    assert set(eng_e.reg.allowed_groups) == set(STRICT_E_GROUPS)
    assert "stp_u" not in eng_e.reg.edge_input_features and "stp_x" not in eng_e.reg.edge_input_features
    eids = torch.arange(15)
    b_idx = torch.zeros(15, dtype=torch.long)
    mat = eng_e.state.materialize_rows(eids)[0]
    pre_ev = torch.ones(15) * 0.5
    post_ev = torch.ones(15) * 0.5
    eng_e.state.m_env = torch.tensor([0.3])
    d1 = eng_e.rule.compute_delta_pairs(eng_e.state, b_idx, eids, mat, pre_ev, post_ev, 0, 1.0)
    mat2 = mat.clone()
    u_i, x_i = eng_e.reg.e_idx("stp_u"), eng_e.reg.e_idx("stp_x")
    mat2[:, u_i] += 500.0
    mat2[:, x_i] -= 300.0
    d2 = eng_e.rule.compute_delta_pairs(eng_e.state, b_idx, eids, mat2, pre_ev, post_ev, 0, 1.0)
    assert torch.equal(d1, d2), "E-strict head reacted to STP u/x channels"


def test_adaptation_reduces_firing_and_gaba_k_ext_weakens_inhibition():
    from ncalive_brain.microcircuit.plant import step_plant_physics

    def run_late_count(delta_a: float) -> float:
        cfg_ad = MicrocircuitConfig.for_arm(
            "A",
            seed=6,
            overrides={
                "graph": {"num_cells": 40, "mean_in_degree": 5},
                "background": {"enabled": False},
                "mechanisms": {"adaptation": True},
                "mech": {"delta_g_adapt_exc": delta_a, "tau_adapt_ms": 120.0},
                "plasticity": {"plasticity_enabled": False},
            },
        )
        eng2 = MicrocircuitEngine(cfg_ad, B=1, device="cpu")
        eng2.plasticity_enabled = False
        z = torch.zeros((1, eng2.N))
        exc_ids = np.where(np.asarray(eng2.topo.phenotype_cell["is_exc"]) > 0.5)[0]
        sens = torch.zeros((1, eng2.N))
        sens[0, torch.tensor(exc_ids, dtype=torch.long)] = 0.4
        s_late = 0.0
        with torch.no_grad():
            for t in range(800):
                spk = step_plant_physics(eng2.state, z, z, z, z, z, z, sensory_d_ampa=sens)
                if t >= 300:
                    s_late += float(spk[0, exc_ids].sum().item())
        return s_late

    s_unadapted = run_late_count(0.0)
    s_adapted = run_late_count(0.1)
    assert s_adapted < 0.75 * s_unadapted, f"paired adaptation failed: unadapted={s_unadapted} adapted={s_adapted}"

    # K_ext depolarizes GABA reversal -> weakens inhibition under identical inhibitory conductance
    cfg_k = MicrocircuitConfig.for_arm("A", seed=7, overrides={"graph": {"num_cells": 10}, "mechanisms": {"extracellular_k": True}})
    z10 = torch.zeros((1, 10), dtype=torch.float32)
    gg = torch.full((1, 10), 0.5, dtype=torch.float32)
    k_idx = MicrocircuitEngine(cfg_k, B=1, device="cpu").reg.c_idx("K_ext")
    from ncalive_brain.microcircuit.plant import step_plant_physics as spp
    e0 = MicrocircuitEngine(cfg_k, B=1, device="cpu")
    e1 = e0.clone()
    e1.state.cell_ch[:, :, k_idx] = 10.0
    with torch.no_grad():
        spp(e0.state, z10, z10, gg, z10, z10, z10)
        spp(e1.state, z10, z10, gg, z10, z10, z10)
    v_lowk = float(e0.state.cell_ch[0, 0, e0.reg.c_idx("v")].item())
    v_hik = float(e1.state.cell_ch[0, 0, e1.reg.c_idx("v")].item())
    assert v_hik > v_lowk + 0.1, f"high K_ext failed to weaken inhibition: lowK v={v_lowk}, highK v={v_hik}"


def test_neuromod_fields_coupling_diffusion_and_e_diet_isolation():
    cfg = MicrocircuitConfig.for_arm(
        "E-strict", seed=8, overrides={"graph": {"num_cells": 200, "mean_in_degree": 20}, "mechanisms": {"neuromod_fields": True}}
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    assert not ({"DA", "ACh", "NE"} & set(eng.reg.edge_input_features))
    assert set(eng.reg.allowed_groups) == set(STRICT_E_GROUPS)

    # Spatial local diffusion: point source spreads to local neighbours, far cells remain zero
    x = torch.zeros((1, 200))
    x[0, 0] = 10.0
    nb = neighbor_mean_field(eng.state, x, radius_um=60.0, sigma_um=30.0)
    assert float(nb[0, 0].item()) == pytest.approx(0.0)  # centre removed from neighbours -> neighbours receive it
    pos = eng.state.topo.positions.numpy()
    d0 = np.linalg.norm(pos - pos[0][None, :], axis=1)
    near = (d0 > 0) & (d0 <= 60.0)
    far = d0 > 150.0
    assert float(nb[0, near].mean().item()) > 0.0
    assert float(nb[0, far].abs().max().item()) == 0.0

    # Noninterference of E head when DA/ACh/NE perturbed
    eids = torch.arange(20)
    b_idx = torch.zeros(20, dtype=torch.long)
    mat = eng.state.materialize_rows(eids)[0]
    d1 = eng.rule.compute_delta_pairs(eng.state, b_idx, eids, mat, torch.ones(20), torch.zeros(20), 0, 1.0)
    for nm in ("DA", "ACh", "NE"):
        eng.state.cell_ch[..., eng.reg.c_idx(nm)] = 123.0
    d2 = eng.rule.compute_delta_pairs(eng.state, b_idx, eids, mat, torch.ones(20), torch.zeros(20), 0, 1.0)
    assert torch.equal(d1, d2)

    # Field rises under external source and decays after duration
    eng.stim_neuromodulator("ACh", amount_per_tick=2.0, duration_ms=40.0)
    with torch.no_grad():
        eng.step(40)
    da_idx = eng.reg.c_idx("ACh")
    f_after = eng.state.cell_ch[..., da_idx]
    assert float(f_after.max().item()) > 0.5
    with torch.no_grad():
        eng.step(200)
    f_decayed = eng.state.cell_ch[..., da_idx]
    assert float(f_decayed.max().item()) < 0.5 * float(f_after.max().item())


def test_arm_A_DA_mod_source_uses_local_DA_concentration():
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=9,
        overrides={
            "graph": {"num_cells": 40, "mean_in_degree": 8},
            "mechanisms": {"neuromod_fields": True},
            "plasticity": {"mech_mod_source": "DA"},
        },
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    st = eng.state
    eids = torch.arange(30)
    b_idx = torch.zeros(30, dtype=torch.long)
    mat = st.materialize_rows(eids)[0]
    elig_idx = eng.reg.mech_trace_indices["elig"]
    # Set elig nonzero on mat copy (materialized values passed to rule)
    mat2 = mat.clone()
    mat2[:, elig_idx] = 1.5
    da_idx = eng.reg.c_idx("DA")
    # Choose eids with pairwise-distinct target neurons so local DA scopes disjoint subsets
    seen_d = set()
    uniq_e = []
    for e in range(st.E):
        d_cell = int(st.topo.edge_dst[e].item())
        if d_cell not in seen_d:
            seen_d.add(d_cell)
            uniq_e.append(e)
        if len(uniq_e) >= 20:
            break
    eids = torch.tensor(uniq_e, dtype=torch.long)
    b_idx = torch.zeros(len(eids), dtype=torch.long)
    mat2 = mat2[uniq_e].contiguous().clone()
    n_sub = len(uniq_e)
    pre_ev = torch.zeros(n_sub)
    post_ev = torch.zeros(n_sub)
    mat2[:, elig_idx] = 1.5
    st.cell_ch[0, :, da_idx] = 0.0
    d0 = eng.rule.compute_delta_pairs(st, b_idx, eids, mat2, pre_ev, post_ev, 1, 1.0)
    assert float(d0.abs().max().item()) == 0.0  # DA=0 -> ds=0
    dsts = st.topo.edge_dst[eids]
    half = n_sub // 2
    st.cell_ch[0, dsts[:half], da_idx] = 2.0  # DA localized to targets of first half synapses
    d1 = eng.rule.compute_delta_pairs(st, b_idx, eids, mat2, pre_ev, post_ev, 1, 1.0)
    assert float(d1[:half].abs().max().item()) > 0.0
    assert float(d1[half:].abs().max().item()) == 0.0


def test_synaptic_tag_lazy_capture_and_gating():
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=10,
        overrides={"graph": {"num_cells": 50, "mean_in_degree": 10}, "mechanisms": {"synaptic_tag": True}, "plasticity": {"mech_lr": 0.02}},
    )
    eng = MicrocircuitEngine(cfg, B=1, device="cpu", dtype=torch.float64)
    assert "tag" in eng.reg.edge_names
    assert "tag" not in eng.reg.edge_input_features
    # Lazy vs dense with tag channel
    mx = _lazy_vs_dense_forced("A", {"synaptic_tag": True}, T=400)
    assert mx < 1e-12

    # Tag extends trace capture vs no-tag A on identical delayed M_env after pre/post pair
    def run_pair(tag_on: bool, delay_ticks: int) -> float:
        m_flag = {"synaptic_tag": True} if tag_on else {}
        c = MicrocircuitConfig.for_arm("A", seed=12, overrides={"graph": {"num_cells": 40, "mean_in_degree": 8}, "mechanisms": m_flag, "plasticity": {"mech_lr": 0.05, "mech_tau_elig_ms": 50.0, "mech_tau_pre_ms": 15.0, "mech_tau_post_ms": 15.0}})
        e = MicrocircuitEngine(c, B=1, device="cpu", dtype=torch.float64)
        st = e.state
        eids = torch.arange(min(20, st.E))
        s0 = float(st.edge_ch[0, eids, e.reg.e_idx("s_ampa")].sum().item())
        for t in range(delay_ticks + 10):
            m = torch.tensor([1.0 if t == delay_ticks else 0.0], dtype=torch.float64)
            st.m_env = m
            mat = st.materialize_rows(eids, t=t)[0]
            pre_ev = torch.ones(len(eids), dtype=torch.float64) if t == 0 else torch.zeros(len(eids), dtype=torch.float64)
            post_ev = torch.ones(len(eids), dtype=torch.float64) if t == 2 else torch.zeros(len(eids), dtype=torch.float64)
            delta = e.rule.compute_delta_pairs(st, torch.zeros(len(eids), dtype=torch.long), eids, mat, pre_ev, post_ev, t, 1.0)
            st.commit_compacted_pairs(eids, mat + delta, t)
            st.tick = t + 1
        return float(st.edge_ch[0, eids, e.reg.e_idx("s_ampa")].sum().item()) - s0

    ds_tag_long = run_pair(True, 250)  # fast elig tau=50 decays to exp(-248/50)~0.007; tag tau=3000 retains ~0.92
    ds_notag_long = run_pair(False, 250)
    assert ds_tag_long > 0.05
    assert ds_tag_long > 3.0 * max(ds_notag_long, 1e-6), f"tag gain {ds_tag_long} vs no-tag {ds_notag_long}"


def test_spine_turnover_structural_rewire_identity_and_bitwise_resume(tmp_path):
    cfg = MicrocircuitConfig.for_arm(
        "A",
        seed=33,
        overrides={
            "graph": {"num_cells": 120, "mean_in_degree": 12},
            "mechanisms": {"spine_turnover": True, "structural_birth": True},
            "mech": {
                "structural_interval_ticks": 40,
                "structural_max_prune_per_event": 25,
                "structural_max_birth_per_event": 25,
                "spine_init": 0.5,
                "spine_rest": 0.0,
                "tau_spine_relax_ms": 15.0,
                "spine_prune_threshold": 0.3,
            },
            "plasticity": {"release_prob": 0.8},
        },
    )
    with pytest.raises(ValueError, match="B=1"):
        MicrocircuitEngine(cfg, B=2, device="cpu")

    eng = MicrocircuitEngine(cfg, B=1, device="cpu")
    L0 = eng.topo.L
    eng.step(45)  # crosses first structural rewire at tick 40

    assert eng.synapses_revision >= 1
    assert eng.state.counters["structural_rewire_events"] >= 1
    assert eng.state.counters["structural_edges_pruned"] > 0 or eng.state.counters["structural_edges_born"] > 0
    assert eng.state.E == eng.topo.E == eng.state.edge_ch.shape[1] == eng.state.edge_last_t.shape[1]
    assert eng.state.edge_ch_init_cpu.shape[1] == eng.state.E
    assert eng.topo.L == L0 and eng.state.spike_ring.shape[1] == L0

    src = eng.topo.edge_src.cpu().numpy()
    dst = eng.topo.edge_dst.cpu().numpy()
    assert len(np.unique(src * eng.N + dst)) == len(src)
    assert np.all(src != dst)
    assert int(eng.topo.edge_delay.max().item()) < L0
    assert bool((eng.state.edge_last_t <= eng.tick).all().item())

    # Test weight identity preservation across an explicit rewire called directly
    pre_map = {}
    mat_before = eng.materialized_edge_ch().clone()
    src_b = src.copy()
    dst_b = dst.copy()
    s_amp_col = eng.reg.e_idx("s_ampa")
    for e in range(len(src_b)):
        pre_map[(int(src_b[e]), int(dst_b[e]))] = float(mat_before[0, e, s_amp_col].item())
    run_structural_rewire(eng, eng.rng_interv.np)
    assert bool((eng.state.edge_last_t == eng.tick).all().item())
    post_src = eng.topo.edge_src.cpu().numpy()
    post_dst = eng.topo.edge_dst.cpu().numpy()
    post_mat = eng.materialized_edge_ch()[0, :, s_amp_col]
    n_checked = 0
    for i in range(len(post_src)):
        key = (int(post_src[i]), int(post_dst[i]))
        if key in pre_map:
            assert abs(float(post_mat[i].item()) - pre_map[key]) < 1e-5
            n_checked += 1
    assert n_checked > 0

    # Continue past more rewires and test bitwise resume mid-reorganized life
    eng.step(20)  # tick 65+ -> cross another rewire at 80
    eng.step(30)  # tick ~95+ -> cross rewire at 120? ensure crosses another structural interval
    ck_path = str(tmp_path / "struct_ck.pt")
    eng.save_checkpoint(ck_path)
    for _ in range(90):
        eng.step_one()  # crosses next structural rewire during continuation

    fresh = MicrocircuitEngine(cfg, B=1, device="cpu")
    fresh.load_checkpoint(ck_path)
    fresh.step(90)
    assert fresh.tick == eng.tick
    assert fresh.synapses_revision == eng.synapses_revision
    assert torch.equal(fresh.state.cell_ch, eng.state.cell_ch)
    assert torch.equal(fresh.state.edge_ch, eng.state.edge_ch)
    assert torch.equal(fresh.state.edge_last_t, eng.state.edge_last_t)
    assert torch.equal(fresh.state.spike_ring, eng.state.spike_ring)
    assert torch.equal(fresh.topo.edge_src, eng.topo.edge_src)
    assert torch.equal(fresh.topo.edge_dst, eng.topo.edge_dst)
    assert torch.equal(fresh.topo.edge_delay, eng.topo.edge_delay)
