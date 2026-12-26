"""Compatibility alias for the historical core.heterogeneous_adex_runtime_state import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.dynamics.heterogeneous_adex_runtime_state")
