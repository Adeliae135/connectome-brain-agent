from dataclasses import replace

import pytest
import torch

from core.adaptive_dynamics import AdExNeuron, AdExParameters, AdExState
from core.heterogeneous_adex import HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron


def config():
    return HeterogeneousAdExConfiguration(
        ("synthetic-a", "synthetic-b", "synthetic-c"),
        (AdExParameters(),
         AdExParameters(capacitance_pF=90., leak_conductance_nS=5., resting_potential_mV=-70.,
                        reset_potential_mV=-67., exponential_threshold_mV=-52.),
         AdExParameters(capacitance_pF=150., leak_conductance_nS=15., spike_adaptation_pA=0.,
                        adaptation_coupling_nS=0.)),
    )


@pytest.mark.parametrize("substeps", [1, 4])
def test_each_neuron_matches_scalar_reference(substeps):
    cfg = config()
    model = HeterogeneousAdExNeuron(cfg)
    current = torch.tensor([[250., 420., 120.], [600., 100., 450.]], dtype=torch.float64).expand(350, -1, -1).clone()
    syn = torch.linspace(0., 30., 350, dtype=current.dtype).view(-1, 1, 1).expand_as(current).clone()
    trace = model.simulate(current, dt_ms=0.2, synaptic_current_pA=syn, substeps=substeps)
    for i, p in enumerate(cfg.parameters):
        ref = AdExNeuron(p).simulate(current[:, :, i], dt_ms=0.2,
                                    synaptic_current_pA=syn[:, :, i], substeps=substeps)
        torch.testing.assert_close(trace.voltage_mV[:, :, i], ref.voltage_mV)
        torch.testing.assert_close(trace.adaptation_pA[:, :, i], ref.adaptation_pA)
        assert torch.equal(trace.spikes[:, :, i], ref.spikes)
    assert trace.spikes.any()
    assert trace.voltage_mV.shape == (350, 2, 3)


def test_chunk_continuation_matches_one_shot():
    model = HeterogeneousAdExNeuron(config())
    current = torch.full((100, 2, 3), 400.)
    full = model.simulate(current, dt_ms=0.2)
    a = model.simulate(current[:37], dt_ms=0.2)
    b = model.simulate(current[37:], dt_ms=0.2, initial_state=a.final_state)
    torch.testing.assert_close(torch.cat((a.voltage_mV, b.voltage_mV)), full.voltage_mV, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat((a.adaptation_pA, b.adaptation_pA)), full.adaptation_pA, rtol=0, atol=0)
    assert torch.equal(torch.cat((a.spikes, b.spikes)), full.spikes)


def test_configuration_immutable_order_sensitive_fingerprint():
    c = config()
    values = list(c.parameters)
    ids = list(c.neuron_ids)
    x = HeterogeneousAdExConfiguration(ids, values)
    ids.reverse()
    values[0] = replace(values[0], capacitance_pF=77.)
    assert x.fingerprint(dt_ms=.2) == c.fingerprint(dt_ms=.2)
    assert x.fingerprint(dt_ms=.1) != c.fingerprint(dt_ms=.2)
    assert HeterogeneousAdExConfiguration(tuple(reversed(c.neuron_ids)), c.parameters).fingerprint(dt_ms=.2) != c.fingerprint(dt_ms=.2)
    assert HeterogeneousAdExConfiguration(c.neuron_ids, values).fingerprint(dt_ms=.2) != c.fingerprint(dt_ms=.2)
    with pytest.raises(ValueError, match="unique"):
        HeterogeneousAdExConfiguration(("a", "a"), c.parameters[:2])
    with pytest.raises(ValueError, match="finite"):
        HeterogeneousAdExConfiguration(("x",), (replace(c.parameters[0], capacitance_pF=float("nan")),))


def test_shape_and_dtype_checks():
    model = HeterogeneousAdExNeuron(config())
    s = model.initial_state(2, dtype=torch.float64)
    torch.testing.assert_close(s.voltage_mV[0], torch.tensor([-65., -70., -65.], dtype=torch.float64))
    with pytest.raises(ValueError, match="shape"):
        model.step(torch.zeros(2, 2, dtype=torch.float64), s, dt_ms=.2)
    with pytest.raises(ValueError, match="dtype"):
        model.step(torch.zeros(2, 3, dtype=torch.float32), s, dt_ms=.2)
    with pytest.raises(ValueError, match="finite"):
        model.simulate(torch.full((1, 2, 3), float("nan")), dt_ms=.2)
    with pytest.raises(ValueError, match="finite"):
        model.simulate(torch.zeros(1, 2, 3), dt_ms=float("nan"))
    trace = model.simulate(torch.zeros(1, 2, 3), dt_ms=.2)
    assert trace.final_state.voltage_mV.dtype == torch.float32
