from dataclasses import replace

import pytest
import torch

from core.adaptive_dynamics import AdExParameters, AdExState
from core.brain_state import BrainStateManager, BrainStateSnapshot
from core.heterogeneous_adex import HeterogeneousAdExConfiguration, HeterogeneousAdExNeuron
from core.heterogeneous_adex_runtime_state import (
    HeterogeneousAdExRuntimeState, SECTION, run_heterogeneous_adex_chunk,
)


def config():
    return HeterogeneousAdExConfiguration(
        ("fixture-a", "fixture-b"),
        (AdExParameters(), AdExParameters(capacitance_pF=95., leak_conductance_nS=4.)),
    )


def test_checkpoint_disk_round_trip_is_exact(tmp_path):
    c = config()
    model = HeterogeneousAdExNeuron(c)
    current = torch.full((100, 2, 2), 400., dtype=torch.float64)
    syn = torch.linspace(0., 10., 100, dtype=current.dtype).view(-1, 1, 1).expand_as(current).clone()
    full, final = run_heterogeneous_adex_chunk(model, current, dt_ms=.2, synaptic_current_pA=syn)
    first, checkpoint = run_heterogeneous_adex_chunk(model, current[:37], dt_ms=.2, synaptic_current_pA=syn[:37])
    mgr = BrainStateManager(tmp_path / "hetero")
    mgr.save(BrainStateSnapshot(sections=checkpoint.to_sections(), logical_step=checkpoint.logical_step, model_version="heterogeneous-adex-v1"))
    snap = mgr.load()
    restored = HeterogeneousAdExRuntimeState.from_sections(
        snap.sections, configuration=c, dt_ms=.2, expected_logical_step=snap.logical_step,
    )
    second, resumed = run_heterogeneous_adex_chunk(
        HeterogeneousAdExNeuron(c), current[37:], dt_ms=.2, synaptic_current_pA=syn[37:], initial_runtime_state=restored
    )
    assert restored.neuron.voltage_mV.dtype == torch.float64
    assert restored.logical_step == 37 and resumed.logical_step == final.logical_step == 100
    assert torch.equal(torch.cat((first.voltage_mV, second.voltage_mV)), full.voltage_mV)
    assert torch.equal(torch.cat((first.adaptation_pA, second.adaptation_pA)), full.adaptation_pA)
    assert torch.equal(torch.cat((first.spikes, second.spikes)), full.spikes)


@pytest.mark.parametrize("change", ["order", "parameters", "dt", "substeps", "identity"])
def test_checkpoint_rejects_same_shape_wrong_configuration(change):
    c = config()
    model = HeterogeneousAdExNeuron(c)
    snap = HeterogeneousAdExRuntimeState.capture(model.initial_state(1), configuration=c, logical_step=3, dt_ms=.2)
    dt, substeps = .2, 4
    if change == "order":
        c = HeterogeneousAdExConfiguration(c.neuron_ids[::-1], c.parameters[::-1])
    elif change == "parameters":
        c = HeterogeneousAdExConfiguration(c.neuron_ids, (replace(c.parameters[0], capacitance_pF=90.), c.parameters[1]))
    elif change == "dt":
        dt = .1
    elif change == "substeps":
        substeps = 1
    else:
        c = HeterogeneousAdExConfiguration(("different", c.neuron_ids[1]), c.parameters)
    with pytest.raises(ValueError, match="configuration"):
        HeterogeneousAdExRuntimeState.from_sections(snap.to_sections(), configuration=c, dt_ms=dt, substeps=substeps)
    with pytest.raises(ValueError, match="configuration"):
        run_heterogeneous_adex_chunk(HeterogeneousAdExNeuron(c), torch.zeros(1,1,2), dt_ms=dt,
                                    substeps=substeps, initial_runtime_state=snap)


def test_snapshot_detached_and_no_aliasing():
    c = config()
    v = torch.zeros(1, 2, requires_grad=True)
    w = torch.zeros_like(v)
    source = AdExState(v, w)
    ck = HeterogeneousAdExRuntimeState.capture(source, configuration=c, logical_step=0, dt_ms=.2)
    assert ck.neuron.voltage_mV.requires_grad is False
    with torch.no_grad():
        v.fill_(7.)
    assert torch.equal(ck.neuron.voltage_mV, torch.zeros(1, 2))
    d = ck.to_sections()
    d[SECTION]["voltage_mV"].fill_(5.)
    assert torch.equal(ck.neuron.voltage_mV, torch.zeros(1, 2))
    restored = HeterogeneousAdExRuntimeState.from_sections(ck.to_sections(), configuration=c, dt_ms=.2, dtype=torch.float64)
    assert restored.neuron.voltage_mV.dtype == torch.float64


def test_corrupted_state_fails_closed():
    c = config()
    ck = HeterogeneousAdExRuntimeState.capture(HeterogeneousAdExNeuron(c).initial_state(1),
                                               configuration=c, logical_step=2, dt_ms=.2)
    for field, value, match in [
        ("schema_version", True, "schema"),
        ("logical_step", True, "logical_step"),
        ("neuron_ids", ["fixture-b", "fixture-a"], "configuration"),
        ("adaptation_pA", torch.zeros(1, 3), "shapes"),
        ("voltage_mV", torch.full((1, 2), float("nan")), "finite"),
        ("voltage_mV", torch.zeros(1, 2, dtype=torch.int64), "floating"),
    ]:
        section = ck.to_sections()
        section[SECTION][field] = value
        with pytest.raises((ValueError, TypeError), match=match):
            HeterogeneousAdExRuntimeState.from_sections(section, configuration=c, dt_ms=.2)
    with pytest.raises(ValueError, match="enclosing"):
        HeterogeneousAdExRuntimeState.from_sections(ck.to_sections(), configuration=c, dt_ms=.2, expected_logical_step=1)
