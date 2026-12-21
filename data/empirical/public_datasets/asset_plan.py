"""Inventory DANDI assets and build a byte-budgeted download plan.

This module never downloads scientific payloads. It only reads paginated
asset metadata and emits a deterministic manifest of assets that fit explicit
per-file and total-byte budgets.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urljoin, urlparse

from .discover import DandiArchiveClient, DandiAPIError

VERSION_RE = re.compile(r"^(draft|0\.\d{6}\.\d{4})$")
PREFERRED_SUFFIXES = (".nwb", ".json", ".yaml", ".yml", ".csv", ".tsv", ".h5", ".hdf5")


def _asset_size(asset: dict[str, Any]) -> int | None:
    value = asset.get("size")
    if isinstance(value, bool):
        return None
    try:
        size = int(value)
    except (TypeError, ValueError):
        return None
    return size if size >= 0 else None


def _asset_path(asset: dict[str, Any]) -> str:
    metadata = asset.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    return str(asset.get("path") or metadata.get("path") or "")


def _asset_id(asset: dict[str, Any]) -> str | None:
    value = asset.get("asset_id") or asset.get("identifier") or asset.get("id")
    return str(value) if value else None


def _preference(asset: dict[str, Any]) -> tuple[int, int, str]:
    path = _asset_path(asset).lower()
    suffix = Path(path).suffix
    try:
        rank = PREFERRED_SUFFIXES.index(suffix)
    except ValueError:
        rank = len(PREFERRED_SUFFIXES)
    return rank, _asset_size(asset) if _asset_size(asset) is not None else 2**63, path


def list_dandiset_assets(
    client: DandiArchiveClient,
    dandiset_id: str,
    version: str,
    *,
    max_pages: int = 10,
    page_size: int = 100,
    include_zarr: bool = False,
) -> dict[str, Any]:
    """Read a bounded number of asset-metadata pages; never fetch payloads."""

    if not re.fullmatch(r"\d{6}", dandiset_id):
        raise ValueError("dandiset_id must be exactly six digits")
    if not VERSION_RE.fullmatch(version):
        raise ValueError("version must be 'draft' or a published DANDI version")
    if max_pages < 1 or page_size < 1 or page_size > 1000:
        raise ValueError("max_pages must be positive and page_size must be between 1 and 1000")

    base = (
        f"{client.base_url}dandisets/{dandiset_id}/versions/{version}/assets/"
    )
    assets: dict[str, dict[str, Any]] = {}
    pages = 0
    has_more = False
    zarr_modes = (False, True) if include_zarr else (False,)
    for zarr_mode in zarr_modes:
        next_url: str | None = base + "?" + urlencode(
            {"page": 1, "page_size": page_size, "metadata": "true", "zarr": str(zarr_mode).lower()}
        )
        mode_pages = 0
        while next_url and mode_pages < max_pages:
            parsed = urlparse(next_url)
            if (
                parsed.scheme != "https"
                or parsed.hostname != "api.dandiarchive.org"
                or parsed.port not in (None, 443)
                or parsed.username is not None
                or parsed.password is not None
            ):
                raise DandiAPIError("DANDI asset pagination returned an untrusted URL")
            payload = client._get_json(next_url)
            if isinstance(payload, list):
                rows = payload
                next_value = None
            elif isinstance(payload, dict):
                rows = payload.get("results", [])
                next_value = payload.get("next")
            else:
                raise DandiAPIError("DANDI asset listing returned an invalid response")
            if not isinstance(rows, list):
                raise DandiAPIError("DANDI asset listing has no results array")
            for row in rows:
                if not isinstance(row, dict):
                    continue
                identifier = _asset_id(row)
                if identifier:
                    item = dict(row)
                    if zarr_mode:
                        item["zarr"] = True
                    assets[identifier] = item
            mode_pages += 1
            pages += 1
            next_url = urljoin(next_url, str(next_value)) if next_value else None
        has_more = has_more or bool(next_url)
    return {
        "dandiset_id": dandiset_id,
        "version": version,
        "pages_read": pages,
        "page_size": page_size,
        "include_zarr": include_zarr,
        "asset_count_seen": len(assets),
        "truncated": has_more,
        "assets": list(assets.values()),
        "operation": "asset_metadata_only_no_payload_download",
    }


def build_download_plan(
    assets: list[dict[str, Any]],
    *,
    max_total_bytes: int,
    max_asset_bytes: int,
    allowed_extensions: tuple[str, ...] = (".nwb",),
    include_zarr: bool = False,
) -> dict[str, Any]:
    """Select deterministic assets under explicit byte and type constraints."""
    if max_total_bytes < 0 or max_asset_bytes < 0:
        raise ValueError("byte budgets cannot be negative")
    normalized_exts = tuple(dict.fromkeys(
        [ext.lower() if ext.startswith(".") else "." + ext.lower() for ext in allowed_extensions]
        + ([".zarr"] if include_zarr else [])
    ))
    candidates: list[tuple[dict[str, Any], int, str]] = []
    skipped: list[dict[str, Any]] = []
    unknown_size_count = 0

    for asset in assets:
        path = _asset_path(asset)
        size = _asset_size(asset)
        identifier = _asset_id(asset)
        is_zarr = bool(asset.get("zarr") or asset.get("zarr_id"))
        suffix = Path(path).suffix.lower()
        reason = None
        if not identifier:
            reason = "missing_asset_id"
        elif is_zarr and not include_zarr:
            reason = "zarr_excluded_by_default"
        elif not normalized_exts or suffix not in normalized_exts:
            reason = "extension_not_allowed"
        elif size is None:
            reason = "unknown_size"
            unknown_size_count += 1
        elif size > max_asset_bytes:
            reason = "asset_exceeds_per_file_budget"
        if reason:
            skipped.append({
                "asset_id": identifier,
                "path": path,
                "size_bytes": size,
                "reason": reason,
            })
            continue
        candidates.append((asset, size, path))

    candidates.sort(key=lambda item: _preference(item[0]))
    selected: list[dict[str, Any]] = []
    total = 0
    for asset, size, path in candidates:
        identifier = _asset_id(asset)
        if total + size > max_total_bytes:
            skipped.append({
                "asset_id": identifier,
                "path": path,
                "size_bytes": size,
                "reason": "total_budget_exceeded",
            })
            continue
        selected.append({
            "asset_id": identifier,
            "path": path,
            "size_bytes": size,
            "download_url": (
                f"https://api.dandiarchive.org/api/dandisets/"
                f"{asset.get('dandiset_id', '')}/"
                f"versions/{asset.get('version', '')}/assets/{identifier}/download/"
                if asset.get("dandiset_id") and asset.get("version") else None
            ),
        })
        total += size

    return {
        "selected_assets": selected,
        "skipped_assets": skipped,
        "selected_count": len(selected),
        "skipped_count": len(skipped),
        "selected_total_bytes": total,
        "max_total_bytes": max_total_bytes,
        "max_asset_bytes": max_asset_bytes,
        "allowed_extensions": list(normalized_exts),
        "include_zarr": include_zarr,
        "unknown_size_count": unknown_size_count,
        "payloads_downloaded": False,
    }


def create_asset_report(
    client: DandiArchiveClient,
    dandiset_id: str,
    version: str,
    *,
    max_pages: int,
    page_size: int,
    max_total_bytes: int,
    max_asset_bytes: int,
    allowed_extensions: tuple[str, ...],
    include_zarr: bool = False,
) -> dict[str, Any]:
    inventory = list_dandiset_assets(
        client, dandiset_id, version, max_pages=max_pages, page_size=page_size,
        include_zarr=include_zarr,
    )
    assets = []
    for row in inventory.pop("assets"):
        item = dict(row)
        item["dandiset_id"] = dandiset_id
        item["version"] = version
        assets.append(item)
    plan = build_download_plan(
        assets,
        max_total_bytes=max_total_bytes,
        max_asset_bytes=max_asset_bytes,
        allowed_extensions=allowed_extensions,
        include_zarr=include_zarr,
    )
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inventory": inventory,
        "plan": plan,
        "safety": {
            "metadata_only": True,
            "no_asset_payload_downloaded": True,
            "requires_manual_review_before_download": True,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dandiset-id", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--max-total-gb", type=float, default=5.0)
    parser.add_argument("--max-asset-gb", type=float, default=2.0)
    parser.add_argument("--extension", action="append", default=None)
    parser.add_argument("--include-zarr", action="store_true")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.max_pages < 1 or args.page_size < 1 or args.timeout <= 0:
        parser.error("--max-pages, --page-size and --timeout must be positive")
    if args.max_total_gb < 0 or args.max_asset_gb < 0:
        parser.error("GB budgets cannot be negative")

    client = DandiArchiveClient(timeout=args.timeout)
    report = create_asset_report(
        client,
        args.dandiset_id,
        args.version,
        max_pages=args.max_pages,
        page_size=args.page_size,
        max_total_bytes=int(args.max_total_gb * 1_000_000_000),
        max_asset_bytes=int(args.max_asset_gb * 1_000_000_000),
        allowed_extensions=tuple(dict.fromkeys(args.extension or [".nwb"])),
        include_zarr=args.include_zarr,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({
        "dandiset_id": args.dandiset_id,
        "version": args.version,
        "assets_seen": report["inventory"]["asset_count_seen"],
        "selected_count": report["plan"]["selected_count"],
        "selected_total_bytes": report["plan"]["selected_total_bytes"],
        "truncated": report["inventory"]["truncated"],
        "payloads_downloaded": False,
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
