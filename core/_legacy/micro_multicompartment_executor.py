"""Compatibility alias for the historical core.micro_multicompartment_executor import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.multiscale.micro_multicompartment_executor")
