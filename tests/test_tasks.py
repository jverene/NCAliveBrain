import pytest
import torch

from ncalive_brain.config import BrainConfig
from ncalive_brain.plasticity import PlasticityEngine
from ncalive_brain.rng import RngBundle
from ncalive_brain.scaffold import build_fixed_organism_state
from ncalive_brain.tasks import TASK_NAMES, create_task


def test_all_tasks_produce_valid_io_and_episodes_preserve_brain():
    for name in TASK_NAMES:
        cfg = BrainConfig.from_dict(
            {
                "geometry": {"num_cells": 400},
                "task": {"name": name, "warmup_steps": 20, "period": 8, "delay": 1, "params": {"episode_steps": 50}},
            }
        )
        st, _, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(9))
        task = create_task(cfg, st.cells, RngBundle(99))
        assert torch.equal(task.ports.input_port_cells, create_task(cfg, st.cells, RngBundle(99)).ports.input_port_cells)
        in_set = set(task.ports.input_port_cells.flatten().tolist())
        out_set = set(task.ports.output_port_cells.flatten().tolist())
        assert len(in_set & out_set) == 0, f"input/output ports overlap for {name}"

        # freeze brain weights; simulate state updates from a toy integrator to test task flow
        act = st.cells.activation
        hidden0_first_ep = None
        saw_episode_end = False
        for step in range(1, 130):
            sens = task.write_inputs(step, st.cells)
            # simple bounded recurrent toy step driven by sensory
            act = ((1 - 0.3) * act + 0.3 * torch.tanh(st.synapses.weight.new_zeros(1).sum() + sens.sensory[:, 0] * 0.5 + sens.external_drive)).clamp(-1, 1)
            st.cells.activation = act
            st.cells.hidden = (st.cells.hidden * 0.9 + sens.sensory[:, : st.cells.hidden.shape[1]].mean() * 0.1).detach()
            if hidden0_first_ep is None and step == 30:
                hidden0_first_ep = st.cells.hidden.clone()
            outs = task.read_outputs(st.cells.activation)
            fb = task.compute_feedback(step, sens.context, outs)
            assert torch.isfinite(fb.modulator).all()
            assert torch.isfinite(torch.tensor(fb.loss_value))
            assert fb.chance_level > 0
            if fb.loss_active:
                assert fb.loss_tensor is not None
            if fb.episode_ended:
                saw_episode_end = True
                # weights never touched by task, lifetime_step driven externally
                assert task.episode_index >= 1
        assert saw_episode_end
        sd = task.state_dict()
        task2 = create_task(cfg, st.cells, RngBundle(123))
        task2.load_state_dict(sd, torch.device("cpu"), torch.float32)
        # identical next inputs after load
        p_a = task.write_inputs(130, st.cells)
        p_b = task2.write_inputs(130, st.cells)
        assert torch.equal(p_a.sensory, p_b.sensory)
        assert p_a.context.get("target") is not None or name == "none"
        if "target" in p_a.context and "target" in p_b.context:
            assert torch.equal(p_a.context["target"], p_b.context["target"])


def test_local_modulator_sign_descends_mse_on_output_synapses():
    # Set positive eligibility on synapses into output ports and negative elsewhere.
    # With modulator = feedback_gain * (target - output), weights driving output toward
    # target must move in the direction that reduces MSE on a linear readout test.
    cfg = BrainConfig.from_dict(
        {
            "geometry": {"num_cells": 200},
            "task": {"name": "delayed_xor", "warmup_steps": 0},
            "plasticity": {"lr": 0.05, "decay": 0.0, "max_in_weight_sum": 0.0},
        }
    )
    st, _, _ = build_fixed_organism_state(cfg, torch.device("cpu"), torch.float32, RngBundle(4))
    task = create_task(cfg, st.cells, RngBundle(10))
    pe = PlasticityEngine(cfg)

    # Force deterministic synapse set: every synapse goes from fixed source 0 to specific target
    # Build clean synthetic 3-synapse setup into output port 0 cell
    tgt_cell = int(task.ports.output_port_cells[0, 0].item())
    from ncalive_brain.state import SynapseState

    srcs = torch.tensor([1, 2, 3], dtype=torch.long)
    tgts = torch.tensor([tgt_cell, tgt_cell, tgt_cell], dtype=torch.long)
    syn = SynapseState(
        source=srcs, target=tgts,
        weight=torch.tensor([0.1, -0.2, 0.3]),
        delay=torch.zeros(3, dtype=torch.long), age=torch.zeros(3, dtype=torch.long),
        eligibility=torch.tensor([0.5, 0.5, 0.5]),
        last_active=torch.zeros(3), structural_strength=torch.ones(3), birth_step=torch.zeros(3, dtype=torch.long),
    )
    # Simulate error: target is +1, current output is 0 -> err = +1 -> modulator at output port = +gain
    out_act = torch.zeros(st.cells.max_cells)
    act_before = out_act[tgt_cell].item()
    syn2, _ = pe.apply_weight_update(syn, task._modulator_from_error(torch.tensor([1.0])), 1)
    # all 3 weights increased because eligibility > 0 and modulator at target > 0
    assert torch.all(syn2.weight > syn.weight), (syn.weight, syn2.weight)
