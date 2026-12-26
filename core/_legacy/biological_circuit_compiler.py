"""Compatibility alias for the historical core.biological_circuit_compiler import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.anatomy.biological_circuit_compiler")
