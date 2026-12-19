"""Metadata-only discovery of bounded Allen Cell Types mouse pilot candidates.

This module queries specimen and sweep metadata only. It never downloads NWB
recordings or writes derived electrophysiology arrays.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def summarize_specimen(
    cell: dict[str, Any],
    sweep_rows: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Create a deterministic metadata-only summary for one specimen."""
    rows = [dict(row) for row in sweep_rows]
    numbers = [int(row["sweep_number"]) for row in rows if "sweep_number" in row]
    if len(numbers) != len(rows):
        raise ValueError("every sweep row must include sweep_number")
    if len(numbers) != len(set(numbers)):
        raise ValueError("duplicate sweep_number in specimen metadata")

    protocols = Counter(
        str(row.get("stimulus_name") or row.get("stimulus_description") or "unknown")
        for row in rows
    )
    return {
        "specimen_id": int(cell["id"]),
        "specimen_metadata": {
            key: cell.get(key)
            for key in (
                "id", "name", "species", "structure", "structure_name",
                "donor_id", "cell_reporter_status",
            )
            if key in cell
        },
        "sweep_count": len(rows),
        "sweep_numbers": sorted(numbers),
        "protocol_counts": dict(sorted(protocols.items())),
        "has_long_square": any("long square" in name.lower() for name in protocols),
        "has_short_square": any("short square" in name.lower() for name in protocols),
        "has_ramp": any("ramp" in name.lower() for name in protocols),
    }


def discover_pilot_candidates(
    cache: Any,
    mouse_cells: Iterable[dict[str, Any]],
    *,
    limit: int = 25,
    min_sweeps: int = 5,
) -> list[dict[str, Any]]:
    """Inspect sweep metadata for at most limit mouse cells; no NWB fetch."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if min_sweeps < 1:
        raise ValueError("min_sweeps must be at least 1")

    cells = sorted(
        (dict(cell) for cell in mouse_cells),
        key=lambda cell: int(cell["id"]),
    )[:limit]
    candidates = []
    for cell in cells:
        specimen_id = int(cell["id"])
        rows = cache.get_ephys_sweeps(specimen_id)
        if rows is None:
            continue
        summary = summarize_specimen(cell, rows)
        if summary["sweep_count"] >= min_sweeps:
            candidates.append(summary)

    return sorted(
        candidates,
        key=lambda item: (-item["sweep_count"], item["specimen_id"]),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Discover mouse Allen Cell Types pilot candidates using metadata only; "
            "does not download NWB files."
        )
    )
    parser.add_argument("--cache-manifest", type=Path, default=Path("allen_cache/manifest.json"))
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--min-sweeps", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    if args.limit < 1 or args.min_sweeps < 1:
        parser.error("--limit and --min-sweeps must be positive")

    try:
        from .acquire import create_allen_cache
        cache, mouse_cells = create_allen_cache(args.cache_manifest)
        candidates = discover_pilot_candidates(
            cache, mouse_cells, limit=args.limit, min_sweeps=args.min_sweeps
        )
    except RuntimeError as exc:
        parser.error(str(exc))

    payload = {
        "dataset_id": "allen-cell-types",
        "species_filter": "mouse",
        "operation": "metadata_only_no_nwb_download",
        "requested_cell_limit": args.limit,
        "minimum_sweeps": args.min_sweeps,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "selection_note": (
            "Choose specimen IDs explicitly after reviewing protocol coverage. "
            "This report does not establish biological representativeness."
        ),
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
