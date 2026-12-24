"""Clone state interventions. Run on branch clones; never reset canonical organism."""

from __future__ import annotations

from typing import Any

import torch

from ncalive_brain.microcircuit.engine import MicrocircuitEngine
from ncalive_brain.microcircuit.state import MicrocircuitState, csr_select_data


def _scope_edge_ids(state: MicrocircuitState, cell_ids: list[int] | None) -> torch.Tensor:
    if cell_ids is None:
        return torch.arange(state.E, dtype=torch.long, device=state.device)
    cids = torch.tensor(sorted(set(int(c) for c in cell_ids)), dtype=torch.long, device=state.device)
    if cids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=state.device)
    if bool((cids < 0).any().item()) or bool((cids >= state.N).any().item()):
        raise ValueError("cell_ids out of range in intervention scope")
    eids = csr_select_data(state.topo.dst_offsets, state.topo.dst_order, cids)
    return torch.unique(eids, sorted=True)


def materialize_rows_explicit(state: MicrocircuitState, eids: torch.Tensor) -> None:
    """Materialize ALL channels of selected rows to current tick under current (old) rates.

    Explicit intervention path only: advances shared edge_last_t safely for every lazy
    channel in the row and counts work under explicit_bulk_materializations (never in
    per-tick plasticity counters).
    """
    if eids.numel() == 0:
        return
    t = int(state.tick)
    mat = state.materialize_rows(eids, t=t)
    with torch.no_grad():
        state.edge_ch[:, eids, :] = mat
        state.edge_last_t[:, eids] = t
    state.counters["explicit_bulk_materializations"] += int(state.B * eids.numel())


def _resolve_latent_slot(engine: MicrocircuitEngine, channel: int | str) -> tuple[int, int]:
    reg = engine.reg
    if isinstance(channel, str):
        if channel.startswith("e_lat_"):
            name = channel
        else:
            raise ValueError(f"latent channel must be named e_lat_<k>, got {channel!r}")
        if name not in reg.edge_index or name not in [f"e_lat_{k}" for k in range(len(reg.latent_indices))]:
            raise ValueError(f"unknown latent channel {channel!r}")
        c_idx = reg.e_idx(name)
        k = reg.latent_indices.index(c_idx)
        return k, c_idx
    k = int(channel)
    if k < 0 or k >= len(reg.latent_indices):
        raise ValueError(f"latent slot {k} out of range [0, {len(reg.latent_indices)})")
    return k, reg.latent_indices[k]


def scale_latent_decay(
    engine: MicrocircuitEngine,
    channel: int | str,
    factor: float,
    cell_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Multiply effective tau of latent channel by factor (non-retroactive).

    Convention: tau_eff = tau_base * tau_factor; factor < 1 -> faster decay (shorter tau),
    factor > 1 -> slower decay (longer tau). Materializes affected rows to current tick
    under old tau FIRST, so already-elapsed decay is unchanged.
    """
    factor = float(factor)
    if factor <= 0.0:
        raise ValueError("scale_latent_decay factor must be > 0")
    k, c_idx = _resolve_latent_slot(engine, channel)
    st = engine.state
    t = int(st.tick)

    eids = _scope_edge_ids(st, cell_ids)
    old_factor = float(st.tau_factor[k].item())
    base_tau = float(st.tau_base_ms[k].item())
    old_tau_eff = base_tau * old_factor

    materialize_rows_explicit(st, eids)
    st.tau_factor[k] = st.tau_factor[k] * factor
    new_tau_eff = base_tau * float(st.tau_factor[k].item())

    info = {
        "channel": f"e_lat_{k}",
        "factor": factor,
        "convention": "tau_new = factor * tau_old (factor < 1 faster decay)",
        "tau_old_ms": old_tau_eff,
        "tau_new_ms": new_tau_eff,
        "edge_count": int(eids.numel()),
        "materialized_at_tick": t,
    }
    engine.events.emit(t, "intervention", "scale_latent_decay", values=info)
    return info


def scramble_channel(
    engine: MicrocircuitEngine,
    target: str | int,
    mode: str = "permute",
    cell_ids: list[int] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Scramble a channel on this engine (intended for branch clones): zero | permute | reset_to_init."""
    if mode not in ("zero", "permute", "reset_to_init"):
        raise ValueError(f"scramble mode must be zero|permute|reset_to_init, got {mode!r}")
    st = engine.state
    t = int(st.tick)
    reg = engine.reg

    is_cell = isinstance(target, str) and target.startswith("cell:")
    if is_cell:
        cname = str(target)[5:]
        if cname not in reg.cell_index:
            raise ValueError(f"unknown cell channel {cname!r}")
        cidx = reg.c_idx(cname)
        if cell_ids is None:
            cols_slice = slice(0, st.N)
            n_units = st.N
        else:
            cols_slice = torch.tensor(sorted(set(int(c) for c in cell_ids)), dtype=torch.long, device=st.device)
            n_units = int(cols_slice.numel())
        with torch.no_grad():
            sub = st.cell_ch[:, cols_slice, cidx].clone()
            if mode == "zero":
                new = torch.zeros_like(sub)
            elif mode == "reset_to_init":
                new = torch.full_like(sub, float(_initial_cell_channel_value(st, cname)))
            else:
                new = sub.clone()
                for b in range(st.B):
                    g = torch.Generator(device="cpu")
                    sd_b = (int(seed) + b) if seed is not None else int(engine.rng_interv.py.getrandbits(62))
                    g.manual_seed(sd_b)
                    perm = torch.randperm(n_units, generator=g).to(st.device)
                    new[b] = sub[b][perm]
            st.cell_ch[:, cols_slice, cidx] = new
        info = {"target": f"cell:{cname}", "mode": mode, "unit_count": int(n_units), "scope": "cell", "seed": seed}
        engine.events.emit(t, "intervention", f"scramble_{mode}", values=info)
        return info

    if isinstance(target, int):
        if target < 0 or target >= reg.n_edge:
            raise ValueError(f"edge channel index {target} out of range")
        eidx = int(target)
        ename = reg.edge_names[eidx]
    else:
        if target not in reg.edge_index:
            raise ValueError(f"unknown edge channel {target!r}")
        ename = str(target)
        eidx = reg.e_idx(ename)

    eids = _scope_edge_ids(st, cell_ids)
    materialize_rows_explicit(st, eids)
    n_rows = int(eids.numel())
    if n_rows == 0:
        return {"target": ename, "mode": mode, "unit_count": 0, "scope": "edge", "edge_count": 0}

    with torch.no_grad():
        sub = st.edge_ch[:, eids, eidx].clone()  # [B, n_rows]
        if mode == "zero":
            new = torch.zeros_like(sub)
        elif mode == "reset_to_init":
            init_vals = st.edge_ch_init_cpu[:, eids, eidx].to(device=st.device, dtype=st.dtype)
            new = init_vals
        else:
            new = sub.clone()
            for b in range(st.B):
                sd_b = (int(seed) + b) if seed is not None else int(engine.rng_interv.py.getrandbits(62))
                g = torch.Generator(device="cpu")
                g.manual_seed(sd_b)
                perm = torch.randperm(n_rows, generator=g).to(st.device)
                new[b] = sub[b][perm]
        st.edge_ch[:, eids, eidx] = new

    info = {
        "target": ename,
        "mode": mode,
        "unit_count": n_rows,
        "scope": "edge",
        "seed": seed,
        "materialized_at_tick": t,
    }
    engine.events.emit(t, "intervention", f"scramble_{mode}", values=info)
    return info


def _initial_cell_channel_value(st: MicrocircuitState, cname: str) -> float:
    init_map = {"v": st.cfg.plant.v_reset}
    return float(init_map.get(cname, 0.0))


def set_modulator_gain(engine: MicrocircuitEngine, gain: float) -> dict[str, Any]:
    gain = float(gain)
    old = float(engine.modulator_gain)
    engine.modulator_gain = gain
    info = {"old_gain": old, "new_gain": gain}
    engine.events.emit(engine.tick, "intervention", "set_modulator_gain", values=info)
    return info


def zero_modulator(engine: MicrocircuitEngine) -> dict[str, Any]:
    return set_modulator_gain(engine, 0.0)
