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
