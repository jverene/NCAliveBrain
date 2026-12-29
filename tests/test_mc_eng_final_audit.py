"""Unit tests for final causal audit functions (small deterministic dev checks)."""

from __future__ import annotations

import builtins
import importlib.util
import runpy
import symtable
import sys
from pathlib import Path


def _load_mod():
    spec = importlib.util.spec_from_file_location("run_mc_eng_final_audit_mod", "scripts/run_mc_eng_final_audit.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_symtable_no_undefined_globals() -> None:
    p = Path("scripts/run_mc_eng_final_audit.py")
    st = symtable.symtable(p.read_text(encoding="utf-8"), str(p), "exec")
    mod = _load_mod()
    bg = set(vars(mod).keys()) | set(vars(builtins))

    def walk(tbl):
        for sym in tbl.get_symbols():
            if sym.is_referenced() and sym.is_global():
                assert sym.get_name() in bg, f"undefined global {sym.get_name()}"
        for ch in tbl.get_children():
            walk(ch)

    walk(st)


def test_item1_and_item5_and_item3_small() -> None:
    mod = _load_mod()
    from ncalive_brain.microcircuit import eng_func

    cfg_d = eng_func.build_func_cfg_dict(3100, 1.0, tau_min_ms=25.0, tau_max_ms=250.0, latent_tau_prior="log_spaced")
    hp = eng_func.official_meta_hp()
    r1 = mod.item1_forward_and_frozen(cfg_d, None, n_ticks=100)
    assert r1["pass"] is True, r1

    r5 = mod.item5_timing_and_s_fd(cfg_d, hp, s0=1.0, delta_s=0.2, n_eps=2, B=8)
    assert r5["checks"]["val_target_nonzero_only_on_ytarget_ro_and_ro_lt_menv"] is True
    assert r5["checks"]["train_subwindow_target_nonzero_only_on_ytarget_ro_and_ro_lt_menv"] is True
    assert r5["loss_task_c0_at_s_plus_delta"] < r5["loss_task_c0_at_s_minus_delta"], r5

    r3 = mod.item3_loss_and_input_grads(cfg_d, hp, [None])
    assert r3["checks"]["mean_task_grad_share_weighted_ge_0p5"] is True
    assert set(r3["per_ckpt_term_grads"][0]["first_layer_task_grad_norms_by_input_group_weighted"].keys()) == {
        "edge_strength", "pre_event", "post_event", "edge_latent", "mod_env"
    }
