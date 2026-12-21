import pytest
import torch

from core.connectome_moe import H01MicroExpert
from core.cortical_local_plasticity import CorticalExpertLocalPlasticity
from core.cortical_plasticity_bank import CorticalExpertPlasticityBank
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.plasticity_engine import LocalPlasticityParameters


def make_bank():
    torch.manual_seed(11)
    mask = torch.ones(4, 4)
    mask[0, 3] = 0
    expert = H01MicroExpert(4, mask, use_ternary=False)
    adapter = CorticalExpertLocalPlasticity(
        expert,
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
    return expert, CorticalExpertPlasticityBank(adapter)


def spikes(index):
    value = torch.zeros((1, 4), dtype=torch.bool)
    value[0, index] = True
    return value


def test_stream_updates_accumulate_on_latest_shared_synaptic_weights():
    expert, bank = make_bank()
    initial_weights = expert.w_in.detach().clone()
    bank.initial_state("stream-a")
    bank.initial_state("stream-b")

    # A builds eligibility but does not yet change the shared parameter.
    bank.step("stream-a", spikes(0), torch.zeros((1, 4), dtype=torch.bool),
              dt_ms=1.0, modulator=0.0)

    # B independently builds eligibility and applies its update.
    bank.step("stream-b", spikes(0), torch.zeros((1, 4), dtype=torch.bool),
              dt_ms=1.0, modulator=0.0)
    bank.step("stream-b", torch.zeros((1, 4), dtype=torch.bool), spikes(0),
              dt_ms=1.0, modulator=1.0)
    after_b = expert.w_in.detach().clone()
    assert after_b[0, 0].sign() == initial_weights[0, 0].sign()
    assert after_b[0, 0].abs() > initial_weights[0, 0].abs()

    # A resumes with its own trace, but must start from B's current weights.
    result_a = bank.step(
        "stream-a",
        torch.zeros((1, 4), dtype=torch.bool),
        spikes(0),
        dt_ms=1.0,
        modulator=1.0,
    )
    after_a = expert.w_in.detach().clone()

    assert result_a.updated_synapses > 0
    assert after_a[0, 0].sign() == after_b[0, 0].sign()
    assert after_a[0, 0].abs() > after_b[0, 0].abs()
    assert torch.equal(
        result_a.state.three_factor.weights,
        expert.w_in.detach().abs()[bank.adapter.post_indices, bank.adapter.pre_indices].unsqueeze(0),
    )


def test_stream_traces_are_independent_and_checkpoint_roundtrip():
    _, bank = make_bank()
    bank.initial_state("left")
    bank.initial_state("right")
    bank.step("left", spikes(1), torch.zeros((1, 4), dtype=torch.bool),
              dt_ms=2.0, modulator=0.0)

    left = bank.get_state("left")
    right = bank.get_state("right")
    assert left.three_factor.logical_step == 1
    assert right.three_factor.logical_step == 0
    assert torch.count_nonzero(left.three_factor.pre_trace) > 0
    assert torch.count_nonzero(right.three_factor.pre_trace) == 0

    payload = bank.to_sections()
    _, restored = make_bank()
    restored.load_sections(payload)
    assert restored.stream_ids == ("left", "right")
    assert torch.equal(
        restored.get_state("left").three_factor.pre_trace,
        left.three_factor.pre_trace,
    )
    assert torch.equal(
        restored.get_state("right").three_factor.pre_trace,
        right.three_factor.pre_trace,
    )


def test_bank_rejects_empty_or_duplicate_stream_ids():
    _, bank = make_bank()
    with pytest.raises(ValueError, match="non-empty"):
        bank.initial_state(" ")
    bank.initial_state("session")
    with pytest.raises(ValueError, match="already"):
        bank.initial_state("session")


def test_bank_rejects_unknown_stream_and_incompatible_checkpoint():
    _, bank = make_bank()
    with pytest.raises(KeyError, match="unknown"):
        bank.get_state("missing")

    payload = bank.to_sections()
    payload["cortical_expert_plasticity_bank"]["engine_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="configuration"):
        bank.load_sections(payload)
