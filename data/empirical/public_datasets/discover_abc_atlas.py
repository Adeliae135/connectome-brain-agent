"""Metadata-only discovery for Allen Brain Cell Atlas public releases.

Requires the optional official `abc_atlas_access` package. The scanner reads
release manifests and directory/file inventories only; it never calls methods
that download expression matrices, images, or other scientific payloads.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


LIST_METHODS = {
    "metadata": "list_metadata_files",
    "data": "list_data_files",
    "expression_matrices": "list_expression_matrix_files",
    "image_volumes": "list_image_volume_files",
    "mapmycells": "list_mapmycells_files",
}
SIZE_METHODS = {
    "metadata": "get_directory_metadata_size",
    "expression_matrices": "get_directory_expression_matrix_size",
    "image_volumes": "get_directory_image_volume_size",
    "mapmycells": "get_directory_mapmycells_size",
}


def _safe_inventory_call(cache: Any, method_name: str, directory: str) -> list[str] | str | None:
    method = getattr(cache, method_name, None)
    if not callable(method):
        return None
    try:
        value = method(directory)
    except (KeyError, ValueError, TypeError, AttributeError):
        return None
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    if value is None:
        return None
    return str(value)


def discover_from_cache(cache: Any) -> dict[str, Any]:
    """Summarize release manifests and file inventories without downloading data."""
    manifests = [str(item) for item in getattr(cache, "list_manifest_file_names", [])]
    current_manifest = str(getattr(cache, "current_manifest", "")) or None
    directories = [str(item) for item in getattr(cache, "list_directories", [])]
    records = []
    for directory in directories:
        files = {
            kind: _safe_inventory_call(cache, method, directory)
            for kind, method in LIST_METHODS.items()
        }
        sizes = {
            kind: _safe_inventory_call(cache, method, directory)
            for kind, method in SIZE_METHODS.items()
        }
        records.append({
            "directory": directory,
            "file_inventory": files,
            "reported_directory_sizes": sizes,
        })

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": "Allen Brain Cell Atlas AbcProjectCache",
        "operation": "manifest_and_file_inventory_only_no_scientific_payload_download",
        "current_manifest": current_manifest,
        "available_manifests": manifests,
        "directory_count": len(directories),
        "directories": records,
        "scientific_payloads_downloaded": False,
        "limitations": [
            "The manifest lists available objects; listing them does not establish biological representativeness.",
            "Directory size values are provider-reported estimates and may vary by release.",
            "A file inventory does not imply that the file has been downloaded or validated locally.",
            "Resolve exact release-specific license and reuse terms before acquisition or model training.",
        ],
    }


def discover_abc_atlas(cache_dir: str | Path) -> dict[str, Any]:
    """Initialize the documented public cache and inspect manifests only."""
    try:
        from abc_atlas_access.abc_atlas_cache.abc_project_cache import AbcProjectCache
    except ImportError as exc:
        raise RuntimeError(
            "ABC Atlas discovery requires abc_atlas_access. Install it from "
            "https://github.com/alleninstitute/abc_atlas_access"
        ) from exc

    cache = AbcProjectCache.from_cache_dir(Path(cache_dir))
    return discover_from_cache(cache)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect Allen Brain Cell Atlas manifests and file inventories only."
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/abc_atlas_metadata"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    try:
        report = discover_abc_atlas(args.cache_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
