"""Lazy plugin loading for optional neural simulation backends.

The core runtime owns backend instances and dispatch. This module only
registers factories and discovers Python entry points; optional simulator
packages are imported only when a backend is explicitly loaded.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points
from typing import Callable

from core.neural_runtime import (
    BackendCapabilities,
    NeuralRuntime,
    NeuralSimulationBackend,
)


class BackendPluginError(RuntimeError):
    """Raised when an optional backend plugin cannot be loaded."""


BackendFactory = Callable[[], NeuralSimulationBackend]


@dataclass(frozen=True)
class BackendPluginInfo:
    name: str
    source: str
    loaded: bool


class BackendPluginRegistry:
    """Lazy factories layered over the central :class:`NeuralRuntime`.

    Plugins must expose a zero-argument factory returning an object that
    implements NeuralSimulationBackend. Discovery never imports plugin code.
    Loading is explicit; there is no silent backend fallback.
    """

    ENTRY_POINT_GROUP = "connectome_brain_agent.neural_backends"

    def __init__(self, runtime: NeuralRuntime | None = None) -> None:
        self.runtime = runtime if runtime is not None else NeuralRuntime()
        self._factories: dict[str, tuple[BackendFactory, str]] = {}

    def register_factory(
        self,
        name: str,
        factory: BackendFactory,
        *,
        source: str = "manual",
    ) -> None:
        if not name or not name.strip():
            raise ValueError("plugin name must not be empty")
        if not callable(factory):
            raise TypeError("backend factory must be callable")
        if name in self._factories or name in self.runtime.available_backends():
            raise ValueError(f"backend plugin {name!r} is already registered")
        self._factories[name] = (factory, source)

    def discover_entry_points(self) -> tuple[str, ...]:
        """Register installed entry points without importing their modules."""
        discovered: list[str] = []
        candidates = entry_points(group=self.ENTRY_POINT_GROUP)
        for entry_point in candidates:
            if entry_point.name in self._factories:
                continue
            if entry_point.name in self.runtime.available_backends():
                continue
            self.register_factory(
                entry_point.name,
                self._entry_point_factory(entry_point),
                source=f"entry-point:{entry_point.value}",
            )
            discovered.append(entry_point.name)
        return tuple(sorted(discovered))

    @staticmethod
    def _entry_point_factory(entry_point: EntryPoint) -> BackendFactory:
        def factory() -> NeuralSimulationBackend:
            loaded = entry_point.load()
            backend = loaded() if callable(loaded) else loaded
            return backend

        return factory

    def plugin_info(self) -> tuple[BackendPluginInfo, ...]:
        loaded = set(self.runtime.available_backends())
        return tuple(
            BackendPluginInfo(name=name, source=source, loaded=name in loaded)
            for name, (_, source) in sorted(self._factories.items())
        )

    def load_backend(self, name: str) -> BackendCapabilities:
        """Instantiate one plugin and register it in the central runtime."""
        if name in self.runtime.available_backends():
            return self.runtime.capabilities(name)
        try:
            factory, _ = self._factories[name]
        except KeyError as exc:
            raise KeyError(f"Unknown neural backend plugin: {name}") from exc

        try:
            backend = factory()
            capabilities = backend.capabilities
            if capabilities.name != name:
                raise BackendPluginError(
                    f"Plugin {name!r} produced backend named "
                    f"{capabilities.name!r}"
                )
            self.runtime.register(backend)
        except BackendPluginError:
            raise
        except Exception as exc:
            raise BackendPluginError(
                f"Failed to load neural backend plugin {name!r}: {exc}"
            ) from exc
        return capabilities

    def load_all(self) -> tuple[BackendCapabilities, ...]:
        """Explicitly load every discovered/registered plugin."""
        return tuple(self.load_backend(name) for name in sorted(self._factories))
