import pytest
import torch

from core.brain_model import HemisphericDualCortex
from core.cortical_activity_events import ThresholdActivitySpikeEncoder
from core.cortical_plasticity_runtime import CorticalPlasticityRuntime
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.plasticity_engine import LocalPlasticityParameters


def make_cortex():
    torch.manual_seed(55)
    return HemisphericDualCortex(
        hidden_dim=8,
        num_experts=4,
        hcp_adj=torch.eye(4),
        h01_mask=torch.ones(8, 8),
        top_k=2,
    ).eval()


def make_runtime(cortex):
    return CorticalPlasticityRuntime(
        cortex,
        encoder=ThresholdActivitySpikeEncoder(threshold=0.0),
        stdp_parameters=ThreeFactorSTDPParameters(
            tau_plus_ms=20.0,
            tau_minus_ms=20.0,
            tau_eligibility_ms=500.0,
            a_plus=0.2,
            a_minus=0.0,
            learning_rate=1.0,
            weight_min=0.0,
            weight_max=2.0,
        ),
        local_parameters=LocalPlasticityParameters(
            hebbian_learning_rate=0.0,
            hebbian_tau_ms=100.0,
        ),
    )


def run_plastic_cortex(cortex, runtime, x, modulator):
    state = cortex.initial_state(x.shape[0], device=x.device, dtype=x.dtype)
    return cortex(
        x,
        surprise=0.0,
        focus_gain=torch.ones(x.shape[0], 1),
        explore_gain=torch.zeros(x.shape[0], 1),
        state=state,
        update_state=False,
        return_state=True,
        plasticity_runtime=runtime,
        plasticity_stream_ids=("session-a", "session-b"),
        plasticity_dt_ms=1.0,
        plasticity_modulator=modulator,
    )


def test_local_plasticity_is_connected_to_live_hemispheric_expert_path():
    cortex = make_cortex()
    runtime = make_runtime(cortex)
    x = torch.ones(2, 8)
    before = {
        key: expert.w_in.detach().clone()
        for key, expert in (
            [(f"left:{i}", item) for i, item in enumerate(cortex.left_experts)]
            + [(f"right:{i}", item) for i, item in enumerate(cortex.right_experts)]
        )
    }

    with torch.no_grad():
        run_plastic_cortex(cortex, runtime, x, 0.0)
        run_plastic_cortex(cortex, runtime, x, 1.0)

    after = {
        key: expert.w_in.detach().clone()
        for key, expert in (
            [(f"left:{i}", item) for i, item in enumerate(cortex.left_experts)]
            + [(f"right:{i}", item) for i, item in enumerate(cortex.right_experts)]
        )
    }
    assert any(not torch.equal(before[key], after[key]) for key in before)
    assert all(expert.w_in.grad is None for expert in list(cortex.left_experts) + list(cortex.right_experts))
    assert set(runtime.expert_keys) == set(before)


def test_plasticity_is_opt_in_and_requires_explicit_modulator_and_stream_ids():
    cortex = make_cortex()
    x = torch.randn(2, 8)
    state = cortex.initial_state(2)
    with torch.no_grad():
        baseline, _ = cortex(
            x, 0.0, torch.ones(2, 1), torch.zeros(2, 1),
            state=state, return_state=True,
        )
        assert torch.isfinite(baseline).all()
        with pytest.raises(ValueError, match="requires stream IDs"):
            cortex(
                x, 0.0, torch.ones(2, 1), torch.zeros(2, 1),
                state=state,
                plasticity_runtime=make_runtime(cortex),
                plasticity_stream_ids=("a", "b"),
                plasticity_dt_ms=1.0,
            )


def test_local_plasticity_rejects_autograd_and_pending_optimizer_gradients():
    cortex = make_cortex()
    runtime = make_runtime(cortex)
    x = torch.ones(2, 8)
    with pytest.raises(RuntimeError, match="torch.no_grad"):
        run_plastic_cortex(cortex, runtime, x, 0.0)

    cortex.left_experts[0].w_in.grad = torch.ones_like(cortex.left_experts[0].w_in)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="pending gradient"):
            run_plastic_cortex(cortex, runtime, x, 0.0)


def test_runtime_stream_traces_roundtrip_after_model_weights_are_restored():
    cortex = make_cortex()
    runtime = make_runtime(cortex)
    x = torch.ones(2, 8)
    with torch.no_grad():
        run_plastic_cortex(cortex, runtime, x, 0.0)
        run_plastic_cortex(cortex, runtime, x, 1.0)
        sections = runtime.to_sections()

    restored_cortex = make_cortex()
    restored_cortex.load_state_dict(cortex.state_dict())
    restored_runtime = make_runtime(restored_cortex)
    with torch.no_grad():
        restored_runtime.load_sections(sections)
        restored_sections = restored_runtime.to_sections()

    assert set(restored_sections["cortical_plasticity_runtime"]["experts"]) == set(
        sections["cortical_plasticity_runtime"]["experts"]
    )
    for key in runtime.expert_keys:
        assert restored_runtime._banks[key].stream_ids == runtime._banks[key].stream_ids
        for stream_id in runtime._banks[key].stream_ids:
            assert torch.equal(
                restored_runtime._banks[key].get_state(stream_id).three_factor.eligibility,
                runtime._banks[key].get_state(stream_id).three_factor.eligibility,
            )


def test_runtime_rejects_changed_expert_topology_instead_of_misattaching_traces():
    cortex = make_cortex()
    runtime = make_runtime(cortex)
    cortex.left_experts[0] = type(cortex.left_experts[0])(
        8, torch.ones(8, 8)
    )
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="topology changed"):
            runtime.validate_execution()


def test_runtime_rejects_different_cortex_and_encoder_configuration():
    cortex = make_cortex()
    runtime = make_runtime(cortex)
    other_cortex = make_cortex()
    with pytest.raises(ValueError, match="different cortex"):
        runtime.validate_cortex(other_cortex)

    with torch.no_grad():
        payload = runtime.to_sections()
    incompatible = CorticalPlasticityRuntime(
        make_cortex(),
        encoder=ThresholdActivitySpikeEncoder(threshold=0.25),
        stdp_parameters=ThreeFactorSTDPParameters(
            tau_plus_ms=20.0, tau_minus_ms=20.0, tau_eligibility_ms=500.0,
            a_plus=0.2, a_minus=0.0, learning_rate=1.0,
            weight_min=0.0, weight_max=2.0,
        ),
        local_parameters=LocalPlasticityParameters(
            hebbian_learning_rate=0.0, hebbian_tau_ms=100.0,
        ),
    )
    with pytest.raises(ValueError, match="encoder configuration"):
        incompatible.load_sections(payload)
