import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.events import EventBus
from ncalive_brain.learner import OnlineLearner
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state


def _run_learner(ret_lambda: float, lr: float = 0.1, windows: int = 30):
    cfg = BrainConfig.from_dict({"learner": {"lr": lr, "tbptt_steps": 4, "retention_lambda": ret_lambda}})
    rule = torch.nn.Linear(6, 2)
    with torch.no_grad():
        target_w = torch.randn_like(rule.weight)
    learner = OnlineLearner(cfg, rule, torch.device("cpu"))
    st = build_fixed_organism_state(
        BrainConfig.from_dict({"geometry": {"num_cells": 10}}), torch.device("cpu"), torch.float32, RngBundle(1)
    )[0]
    cells, syn = st.cells, st.synapses
    ev = EventBus()

    w0 = rule.weight.detach().clone()
    w_init_err = float((w0 - target_w).pow(2).mean())
    for w_step in range(windows):
        for k in range(1, 5):
            step = w_step * 4 + k
            cells.hidden = cells.hidden + rule.weight[0, 0] * 0.0  # link state graph to parameters
            lt = (rule.weight - target_w).pow(2).mean() + cells.hidden[:10].sum() * 0.0
            learner.step_window(lt, step, cells, syn, ev)
    w_final = rule.weight.detach()
    w_final_err = float((w_final - target_w).pow(2).mean())
    return learner, cells, w_init_err, w_final_err, float((w_final - w0).norm())


def test_tbptt_reduces_parameter_loss_and_detaches_preserving_values():
    learner, cells, err0, err1, moved = _run_learner(0.0, lr=0.1, windows=30)
    assert err1 < err0 * 0.1, (err0, err1)
    assert learner.updates_total == 30
    assert learner.steps_in_window == 0
    assert not cells.hidden.requires_grad
    assert torch.isfinite(cells.hidden).all()

    sd = learner.state_dict()
    l2 = OnlineLearner(learner.cfg, learner.rule, torch.device("cpu"))
    l2.load_state_dict(sd, torch.device("cpu"))
    assert l2.updates_total == learner.updates_total
    assert l2.steps_in_window == 0


def test_retention_regularization_limits_parameter_drift():
    _, _, _, _, moved_free = _run_learner(0.0, lr=0.05, windows=20)
    _, _, _, _, moved_reg = _run_learner(50.0, lr=0.05, windows=20)
    assert moved_reg < moved_free * 0.5, (moved_free, moved_reg)
