"""Compatibility alias for the historical core.contextual_recurrent_circuit import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.cognition.contextual_recurrent_circuit")
