"""Compatibility alias for the historical core.cortical_local_plasticity import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.cortical.cortical_local_plasticity")
