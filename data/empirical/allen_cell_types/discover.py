"""Metadata-only discovery of bounded Allen Cell Types mouse pilot candidates.

This module queries specimen and sweep metadata only. It never downloads NWB
recordings or writes derived electrophysiology arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
import urllib.error
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable


DEFAULT_SELECTION_SEED = 20261219
RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504}


def retry_transient_call(
    operation: Any,
    *,
    retry_attempts: int = 4,
    retry_backoff_seconds: float = 1.0,
) -> Any:
    """Retry a metadata API operation on bounded transient transport failures."""
    if retry_attempts < 1:
        raise ValueError("retry_attempts must be at least 1")
    if retry_backoff_seconds < 0:
        raise ValueError("retry_backoff_seconds must be non-negative")

    for attempt in range(1, retry_attempts + 1):
        try:
            return operation()
        except urllib.error.HTTPError as exc:
            if exc.code not in RETRYABLE_HTTP_CODES or attempt == retry_attempts:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retry_attempts:
                raise
        time.sleep(retry_backoff_seconds * (2 ** (attempt - 1)))

    raise RuntimeError("retry loop exited unexpectedly")


def _specimen_rank(specimen_id: int, seed: int) -> str:
    """Return a stable pseudo-random rank independent of input ordering."""
    payload = f"allen-cell-types-pilot:{int(seed)}:{int(specimen_id)}".encode()
    return hashlib.sha256(payload).hexdigest()


def select_specimen_metadata(
    mouse_cells: Iterable[dict[str, Any]],
    *,
    limit: int,
    seed: int = DEFAULT_SELECTION_SEED,
) -> list[dict[str, Any]]:
    """Select a reproducible bounded sample, not the lowest specimen IDs.

    Hash ranking avoids systematic selection of the earliest IDs. It is a
    reproducible sampling aid, not a probability sample or a guarantee of
    biological representativeness.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    cells = [dict(cell) for cell in mouse_cells]
    ids = [int(cell["id"]) for cell in cells]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate specimen IDs in mouse specimen metadata")
    return sorted(
        cells,
        key=lambda cell: (
            _specimen_rank(int(cell["id"]), seed),
            int(cell["id"]),
        ),
    )[:limit]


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
    seed: int = DEFAULT_SELECTION_SEED,
    failures: list[dict[str, Any]] | None = None,
    retry_attempts: int = 4,
    retry_backoff_seconds: float = 1.0,
    on_specimen: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Inspect bounded mouse sweep metadata, retry transient API errors, and continue."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if min_sweeps < 1:
        raise ValueError("min_sweeps must be at least 1")
    if retry_attempts < 1:
        raise ValueError("retry_attempts must be at least 1")
    if retry_backoff_seconds < 0:
        raise ValueError("retry_backoff_seconds must be non-negative")

    selected_cells = select_specimen_metadata(
        mouse_cells, limit=limit, seed=seed
    )
    candidates = []
    failures = failures if failures is not None else []
    for cell in selected_cells:
        specimen_id = int(cell["id"])
        try:
            rows = retry_transient_call(
                lambda: cache.get_ephys_sweeps(specimen_id),
                retry_attempts=retry_attempts,
                retry_backoff_seconds=retry_backoff_seconds,
            )
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            failure = {
                "specimen_id": specimen_id,
                "attempts": retry_attempts,
                "error_type": type(exc).__name__,
                "message": str(getattr(exc, "reason", exc)),
            }
            if isinstance(exc, urllib.error.HTTPError):
                failure["status_code"] = exc.code
            failures.append(failure)
            outcome = {"status": "failed", "error": failure}
        else:
            if rows is None:
                failure = {
                    "specimen_id": specimen_id,
                    "attempts": 1,
                    "error_type": "MissingSweepMetadata",
                    "message": "AllenSDK returned no sweep metadata for this specimen",
                }
                failures.append(failure)
                outcome = {"status": "failed", "error": failure}
            else:
                summary = summarize_specimen(cell, rows)
                if summary["sweep_count"] >= min_sweeps:
                    candidates.append(summary)
                    outcome = {"status": "candidate", "summary": summary}
                else:
                    outcome = {"status": "below_minimum", "sweep_count": summary["sweep_count"]}
        if on_specimen is not None:
            on_specimen({"record": "specimen", "specimen_id": specimen_id, **outcome})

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
    parser.add_argument("--seed", type=int, default=DEFAULT_SELECTION_SEED)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--progress-jsonl", type=Path,
        help="Retain partial discovery evidence if interrupted; requires a distinct --output.",
    )
    args = parser.parse_args(argv)

    if args.limit < 1 or args.min_sweeps < 1:
        parser.error("--limit and --min-sweeps must be positive")

    journal = args.progress_jsonl
    if journal is not None and (args.output is None or journal.resolve() == args.output.resolve()):
        parser.error("--progress-jsonl requires a distinct --output path")

    def append_record(record: dict[str, Any]) -> None:
        # Close after each line so completed specimens survive process cancellation.
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    if journal is not None:
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text("", encoding="utf-8")
        append_record({
            "record": "start", "report_status": "partial", "species_filter": "mouse",
            "operation": "metadata_only_no_nwb_download", "selection_seed": args.seed,
            "requested_cell_limit": args.limit, "minimum_sweeps": args.min_sweeps,
        })

    try:
        from .acquire import create_allen_cache
        cache, mouse_cells = retry_transient_call(
            lambda: create_allen_cache(args.cache_manifest),
            retry_attempts=4,
            retry_backoff_seconds=1.0,
        )
        selected = select_specimen_metadata(
            mouse_cells, limit=args.limit, seed=args.seed
        )
        if journal is not None:
            append_record({"record": "selection", "sampled_specimen_ids": [int(c["id"]) for c in selected]})
        failures: list[dict[str, Any]] = []
        candidates = discover_pilot_candidates(
            cache,
            selected,
            limit=args.limit,
            min_sweeps=args.min_sweeps,
            seed=args.seed,
            failures=failures,
            on_specimen=append_record if journal is not None else None,
        )
    except (RuntimeError, urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        parser.error(str(exc))

    payload = {
        "dataset_id": "allen-cell-types",
        "species_filter": "mouse",
        "operation": "metadata_only_no_nwb_download",
        "requested_cell_limit": args.limit,
        "minimum_sweeps": args.min_sweeps,
        "selection_method": "sha256_seeded_specimen_rank",
        "selection_seed": args.seed,
        "sampled_specimen_ids": [int(cell["id"]) for cell in selected],
        "candidate_count": len(candidates),
        "candidates": candidates,
        "failed_specimen_count": len(failures),
        "failed_specimens": failures,
        "selection_note": (
            "Hash-ranked sampling avoids selecting only the lowest specimen IDs, "
            "but is not a probability sample and does not establish biological "
            "representativeness. Review metadata before explicit specimen selection."
        ),
    }
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Publish only a fully rendered report; never upload a truncated final JSON.
        with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
            tmp = Path(staging) / "report.json"
            tmp.write_text(rendered, encoding="utf-8")
            tmp.replace(args.output)
        if journal is not None:
            journal.unlink()
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
