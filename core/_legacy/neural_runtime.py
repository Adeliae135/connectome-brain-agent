"""Compatibility alias for the historical core.neural_runtime import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.execution.neural_runtime")
