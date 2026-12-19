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
