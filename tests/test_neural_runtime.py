import pytest
import torch

from core.adaptive_dynamics import AdExState
from core.neural_runtime import (
    BackendCapabilities,
    NeuralRuntime,
    SimulationRequest,
    TorchReferenceBackend,
    create_reference_runtime,
)
from evaluation.neural_runtime_benchmark import benchmark_backend, make_request


def test_reference_backend_runs_lif_and_preserves_shape():
    backend = TorchReferenceBackend(device="cpu")
    request = SimulationRequest(
        model="lif", current_pA=torch.zeros((12, 3)), dt_ms=0.1
    )
    result = backend.simulate(request)
    assert result.voltage_mV.shape == (12, 3)
    assert result.spikes.shape == (12, 3)
    assert result.adaptation_pA is None
    assert result.metadata["backend"] == "torch-reference"


def test_reference_backend_runs_adex_and_returns_adaptation():
    backend = TorchReferenceBackend(device="cpu")
    request = SimulationRequest(
        model="adex",
        current_pA=torch.zeros((8, 2)),
        synaptic_current_pA=torch.ones((8, 2)),
        dt_ms=0.1,
    )
    result = backend.simulate(request)
    assert result.voltage_mV.shape == (8, 2)
    assert result.adaptation_pA is not None
    assert result.adaptation_pA.shape == (8, 2)


def test_request_rejects_state_for_wrong_model():
    wrong_state = AdExState(torch.zeros(1), torch.zeros(1))
    with pytest.raises(TypeError, match="LIFState"):
        SimulationRequest(
            model="lif", current_pA=torch.zeros(3), dt_ms=0.1,
            initial_state=wrong_state,
        )


def test_request_rejects_mismatched_synaptic_trace():
    with pytest.raises(ValueError, match="match current"):
        SimulationRequest(
            model="adex", current_pA=torch.zeros((5, 2)), dt_ms=0.1,
            synaptic_current_pA=torch.zeros((4, 2)),
        )


def test_runtime_requires_explicit_backend_and_rejects_duplicates():
    runtime = create_reference_runtime(device="cpu")
    assert runtime.available_backends() == ("torch-reference",)
    with pytest.raises(ValueError, match="already registered"):
        runtime.register(TorchReferenceBackend(device="cpu"))
    with pytest.raises(KeyError, match="Unknown neural backend"):
        runtime.simulate(
            SimulationRequest("lif", torch.zeros(2), 0.1),
            backend_name="missing",
        )


def test_runtime_dispatches_to_named_backend():
    runtime = NeuralRuntime()
    backend = TorchReferenceBackend(device="cpu")
    runtime.register(backend)
    result = runtime.simulate(
        SimulationRequest("lif", torch.zeros(4), 0.1),
        backend_name="torch-reference",
    )
    assert result.model == "lif"


def test_benchmark_is_reproducible_and_reports_workload():
    backend = TorchReferenceBackend(device="cpu")
    request_a = make_request(
        model="lif", time_steps=16, batch_size=4, seed=77, device="cpu"
    )
    request_b = make_request(
        model="lif", time_steps=16, batch_size=4, seed=77, device="cpu"
    )
    assert torch.equal(request_a.current_pA, request_b.current_pA)
    report = benchmark_backend(
        backend, request_a, warmup_runs=0, measured_runs=2
    )
    assert report.time_steps == 16
    assert report.batch_size == 4
    assert report.neuron_steps_per_second > 0
    assert report.median_seconds > 0
    assert report.backend == "torch-reference"


def test_benchmark_rejects_unsupported_device_declaration():
    class CpuOnlyBackend:
        @property
        def capabilities(self):
            return BackendCapabilities(
                name="cpu-only", supported_models=("lif",),
                supported_devices=("cpu",),
            )

        def simulate(self, request):
            raise AssertionError("must not execute")

    request = SimulationRequest(
        "lif", torch.zeros((2, 1), device="meta"), 0.1
    )
    with pytest.raises(NotImplementedError, match="does not declare support"):
        benchmark_backend(CpuOnlyBackend(), request, measured_runs=1)


def test_reference_backend_rejects_implicit_device_transfer():
    backend = TorchReferenceBackend(device="cpu")
    request = SimulationRequest(
        model="lif", current_pA=torch.zeros((2, 1), device="meta"), dt_ms=0.1
    )
    with pytest.raises(ValueError, match="move inputs explicitly"):
        backend.simulate(request)


def test_request_rejects_empty_batch():
    with pytest.raises(ValueError, match="batch dimension"):
        SimulationRequest(
            model="lif", current_pA=torch.zeros((3, 0)), dt_ms=0.1
        )


def test_request_rejects_non_finite_timestep():
    with pytest.raises(ValueError, match="finite and positive"):
        SimulationRequest(
            model="lif", current_pA=torch.zeros(3), dt_ms=float("nan")
        )


def test_lif_runtime_integrates_excitatory_conductance_events():
    backend = TorchReferenceBackend(device="cpu")
    current = torch.zeros((6, 2), dtype=torch.float32)
    excitatory = torch.zeros_like(current)
    excitatory[0] = 2.0
    result = backend.simulate(
        SimulationRequest(
            model="lif",
            current_pA=current,
            dt_ms=0.1,
            excitatory_events_nS=excitatory,
        )
    )
    assert result.synaptic_current_pA is not None
    assert result.excitatory_current_pA is not None
    assert result.inhibitory_current_pA is not None
    assert result.final_synapse_state is not None
    assert result.synaptic_current_pA.shape == current.shape
    assert torch.all(result.excitatory_current_pA[0] > 0)
    assert torch.all(result.inhibitory_current_pA == 0)
    assert torch.all(result.final_synapse_state.excitatory_nS > 0)


def test_adex_runtime_integrates_excitatory_and_inhibitory_events():
    backend = TorchReferenceBackend(device="cpu")
    current = torch.zeros((5, 3), dtype=torch.float32)
    excitatory = torch.zeros_like(current)
    inhibitory = torch.zeros_like(current)
    excitatory[0] = 1.5
    inhibitory[1] = 0.75
    result = backend.simulate(
        SimulationRequest(
            model="adex",
            current_pA=current,
            dt_ms=0.1,
            excitatory_events_nS=excitatory,
            inhibitory_events_nS=inhibitory,
        )
    )
    assert result.adaptation_pA is not None
    assert result.synaptic_current_pA is not None
    assert result.final_synapse_state is not None
    assert torch.all(result.excitatory_current_pA[0] > 0)
    assert torch.all(result.inhibitory_current_pA[1] < 0)


def test_conductance_event_contract_rejects_shape_and_negative_values():
    backend = TorchReferenceBackend(device="cpu")
    current = torch.zeros((4, 2))
    with pytest.raises(ValueError, match="match current_pA shape"):
        SimulationRequest(
            model="lif",
            current_pA=current,
            dt_ms=0.1,
            excitatory_events_nS=torch.zeros((4, 1)),
        )
    negative = torch.zeros_like(current)
    negative[0, 0] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        backend.simulate(
            SimulationRequest(
                model="lif",
                current_pA=current,
                dt_ms=0.1,
                excitatory_events_nS=negative,
            )
        )


def test_runtime_without_conductance_preserves_original_result_contract():
    result = TorchReferenceBackend(device="cpu").simulate(
        SimulationRequest(
            model="lif", current_pA=torch.zeros((4, 2)), dt_ms=0.1
        )
    )
    assert result.synaptic_current_pA is None
    assert result.final_synapse_state is None


def test_current_based_and_conductance_synapse_inputs_are_mutually_exclusive():
    with pytest.raises(ValueError, match="not both"):
        SimulationRequest(
            model="adex",
            current_pA=torch.zeros((4, 2)),
            dt_ms=0.1,
            synaptic_current_pA=torch.zeros((4, 2)),
            excitatory_events_nS=torch.zeros((4, 2)),
        )


def test_conductance_benchmark_workload_is_seed_reproducible():
    from evaluation.neural_runtime_benchmark import make_request

    first = make_request(
        model="lif", time_steps=20, batch_size=5, seed=991,
        device="cpu", conductance_synapses=True,
    )
    second = make_request(
        model="lif", time_steps=20, batch_size=5, seed=991,
        device="cpu", conductance_synapses=True,
    )
    assert torch.equal(first.current_pA, second.current_pA)
    assert torch.equal(first.excitatory_events_nS, second.excitatory_events_nS)
    assert torch.equal(first.inhibitory_events_nS, second.inhibitory_events_nS)


def test_active_lif_benchmark_generates_spikes_and_reports_drive():
    backend = TorchReferenceBackend(device="cpu")
    request = make_request(
        model="lif", time_steps=512, batch_size=16, seed=22, device="cpu"
    )
    report = benchmark_backend(
        backend, request, warmup_runs=0, measured_runs=1
    )
    assert report.drive_current_pA > 150.0
    assert report.spike_count > 0


def test_conductance_state_decays_without_new_events():
    from core.adaptive_dynamics import ConductanceState

    initial = ConductanceState(
        excitatory_nS=torch.tensor([1.0, 0.5]),
        inhibitory_nS=torch.tensor([0.25, 0.75]),
    )
    result = TorchReferenceBackend(device="cpu").simulate(
        SimulationRequest(
            model="lif",
            current_pA=torch.zeros((3, 2)),
            dt_ms=0.1,
            initial_synapse_state=initial,
        )
    )
    assert result.final_synapse_state is not None
    assert torch.all(result.final_synapse_state.excitatory_nS < initial.excitatory_nS)
    assert torch.all(result.final_synapse_state.inhibitory_nS < initial.inhibitory_nS)
