"""Compatibility alias for the historical core.meso_recurrent_executor import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.multiscale.meso_recurrent_executor")
