"""Compatibility alias for the historical core.runtime_state_checkpoint import."""
from importlib import import_module as _import_module
import sys as _sys

_sys.modules[__name__] = _import_module("core.state.runtime_state_checkpoint")
