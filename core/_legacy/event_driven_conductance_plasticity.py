"""Compatibility alias for the historical core.event_driven_conductance_plasticity import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.execution.event_driven_conductance_plasticity")
