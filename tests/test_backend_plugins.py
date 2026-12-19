import pytest

from core.backend_plugins import BackendPluginError, BackendPluginRegistry
from core.neural_runtime import BackendCapabilities, NeuralRuntime


class FakeBackend:
    def __init__(self, name="fake-backend"):
        self._capabilities = BackendCapabilities(
            name=name,
            supported_models=("lif",),
            supported_devices=("cpu",),
        )

    @property
    def capabilities(self):
        return self._capabilities

    def simulate(self, request):
        raise AssertionError("not used by plugin registry tests")


def test_plugin_factories_are_lazy_until_explicit_load():
    runtime = NeuralRuntime()
    registry = BackendPluginRegistry(runtime)
    calls = []

    def factory():
        calls.append("loaded")
        return FakeBackend()

    registry.register_factory("fake-backend", factory)
    assert calls == []
    assert runtime.available_backends() == ()
    assert registry.plugin_info()[0].loaded is False

    capabilities = registry.load_backend("fake-backend")
    assert capabilities.name == "fake-backend"
    assert calls == ["loaded"]
    assert runtime.available_backends() == ("fake-backend",)
    assert registry.plugin_info()[0].loaded is True


def test_loading_an_already_loaded_plugin_is_idempotent():
    registry = BackendPluginRegistry()
    calls = []
    registry.register_factory(
        "fake-backend",
        lambda: (calls.append("loaded") or FakeBackend()),
    )
    first = registry.load_backend("fake-backend")
    second = registry.load_backend("fake-backend")
    assert first == second
    assert calls == ["loaded"]


def test_plugin_name_must_match_backend_capability_name():
    registry = BackendPluginRegistry()
    registry.register_factory("expected-name", lambda: FakeBackend("other-name"))
    with pytest.raises(BackendPluginError, match="produced backend named"):
        registry.load_backend("expected-name")
    assert registry.runtime.available_backends() == ()


def test_plugin_factory_errors_are_reported_with_plugin_name():
    registry = BackendPluginRegistry()

    def broken_factory():
        raise ImportError("optional simulator is not installed")

    registry.register_factory("optional-engine", broken_factory)
    with pytest.raises(BackendPluginError, match="optional-engine"):
        registry.load_backend("optional-engine")


def test_duplicate_plugin_registration_is_rejected():
    registry = BackendPluginRegistry()
    registry.register_factory("fake-backend", FakeBackend)
    with pytest.raises(ValueError, match="already registered"):
        registry.register_factory("fake-backend", FakeBackend)


def test_unknown_plugin_is_not_silently_fallback_loaded():
    registry = BackendPluginRegistry()
    with pytest.raises(KeyError, match="Unknown neural backend plugin"):
        registry.load_backend("missing-engine")
    assert registry.runtime.available_backends() == ()
