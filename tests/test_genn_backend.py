import sys

import pytest
import torch

from core.neural_runtime import SimulationRequest


def test_importing_genn_adapter_does_not_import_pygenn():
    sys.modules.pop("pygenn", None)
    from core.backends.genn import GeNNLIFBackend

    assert "pygenn" not in sys.modules
    assert GeNNLIFBackend is not None


def test_genn_backend_rejects_non_lif_before_engine_loading():
    from core.backends.genn import _validate_request

    request = SimulationRequest(
        model="adex",
        current_pA=torch.zeros(3, dtype=torch.float32),
        dt_ms=0.1,
    )
    with pytest.raises(NotImplementedError, match="only LIF"):
        _validate_request(request)


def test_genn_backend_rejects_conductance_events():
    from core.backends.genn import _validate_request

    request = SimulationRequest(
        model="lif",
        current_pA=torch.zeros((3, 2), dtype=torch.float32),
        dt_ms=0.1,
        excitatory_events_nS=torch.zeros((3, 2), dtype=torch.float32),
    )
    with pytest.raises(NotImplementedError, match="conductance synapses"):
        _validate_request(request)


def test_genn_backend_rejects_non_float32_input():
    from core.backends.genn import _validate_request

    request = SimulationRequest(
        model="lif",
        current_pA=torch.zeros(3, dtype=torch.float64),
        dt_ms=0.1,
    )
    with pytest.raises(TypeError, match="torch.float32"):
        _validate_request(request)


def test_genn_backend_factory_registration_is_lazy():
    from core.backend_plugins import BackendPluginRegistry
    from core.backends.genn import create_backend

    registry = BackendPluginRegistry()
    registry.register_factory("genn-cuda", lambda: create_backend(backend="cuda"))
    assert registry.plugin_info()[0].loaded is False
    assert "genn-cuda" not in registry.runtime.available_backends()



def test_current_source_uses_preloaded_egp_trace():
    from types import SimpleNamespace

    from core.backends.genn import GeNNLIFBackend

    captured = {}

    def create_current_source_model(name, **kwargs):
        captured["name"] = name
        captured.update(kwargs)
        return object()

    fake_pygenn = SimpleNamespace(
        VarAccess=SimpleNamespace(READ_WRITE="read_write"),
        create_current_source_model=create_current_source_model,
    )
    GeNNLIFBackend._current_source_model(fake_pygenn)

    assert captured["name"] == "ConnectomePreloadedCurrentTrace"
    assert captured["extra_global_params"] == [("currentTrace", "scalar*")]
    assert "stepIndex * num_neurons" in captured["injection_code"]
    assert "traceOffset + id" in captured["injection_code"]
    assert "push_to_device" not in captured["injection_code"]
