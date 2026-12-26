"""Core research modules, organized into scoped functional packages.

The private compatibility directory provides historical core.<module> paths
without eagerly importing optional neural backends or changing sys.path.
New code should import from the owning functional package.
"""
from pathlib import Path as _Path

_legacy_dir = str(_Path(__file__).resolve().parent / "_legacy")
if _legacy_dir not in __path__:
    __path__.append(_legacy_dir)
del _Path, _legacy_dir
