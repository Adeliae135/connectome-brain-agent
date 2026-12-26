"""Compatibility alias for the historical core.online_predictive_model import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.cognition.online_predictive_model")
