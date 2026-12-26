"""Compatibility alias for the historical core.adaptive_multiscale_runtime import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.multiscale.adaptive_multiscale_runtime")
