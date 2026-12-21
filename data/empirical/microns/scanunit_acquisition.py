"""Acquire a bounded, scan-specific MICrONS ScanUnit mapping from DataJoint.

Only one explicitly selected (session, scan_idx) is queried. The full
microns_phase3_nda database and the global ScanUnit table are never fetched.
Credentials are read from DJ_HOST, DJ_USER, DJ_PASS and DJ_PORT.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_NAME = "microns_phase3_nda"
TABLE_NAME = "ScanUnit"
REQUIRED_COLUMNS = (
    "session", "scan_idx", "unit_id", "field", "mask_id",
    "um_x", "um_y", "um_z", "px_x", "px_y", "ms_delay",
)
JOIN_KEY = ("session", "scan_idx", "unit_id", "field")
MASK_KEY = ("session", "scan_idx", "field", "mask_id")
DEFAULT_MAX_ROWS = 50_000
HARD_MAX_ROWS = 100_000


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    result = int(text)
    if result <= 0:
        raise ValueError(f"{label} must be positive")
    return result


def _normalize_rows(rows: list[dict[str, Any]], session: int, scan_idx: int) -> list[dict[str, int]]:
    normalized: list[dict[str, int]] = []
    seen_join: set[tuple[int, ...]] = set()
    seen_mask: set[tuple[int, ...]] = set()

    for row_number, row in enumerate(rows, start=1):
        missing = [name for name in REQUIRED_COLUMNS if name not in row]
        if missing:
            raise ValueError(f"ScanUnit row {row_number} missing columns: {missing}")

        clean: dict[str, int] = {}
        for name in REQUIRED_COLUMNS:
            value = row[name]
            if value is None or isinstance(value, bool):
                raise ValueError(f"ScanUnit row {row_number} has invalid {name}: {value!r}")
            try:
                number = int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"ScanUnit row {row_number} has non-integer {name}: {value!r}") from exc
            # Reject lossy float coercion, especially for identifiers.
            if isinstance(value, float) and (not value.is_integer() or abs(value) > 2**53):
                raise ValueError(f"ScanUnit row {row_number} has unsafe floating-point {name}: {value!r}")
            clean[name] = number

        if clean["session"] != session or clean["scan_idx"] != scan_idx:
            raise ValueError(
                f"ScanUnit row {row_number} escaped requested scan "
                f"({session}, {scan_idx}): ({clean['session']}, {clean['scan_idx']})"
            )
        if clean["unit_id"] < 0 or clean["field"] < 1 or clean["mask_id"] < 0:
            raise ValueError(f"ScanUnit row {row_number} has invalid identifiers")
        join_key = tuple(clean[name] for name in JOIN_KEY)
        mask_key = tuple(clean[name] for name in MASK_KEY)
        if join_key in seen_join:
            raise ValueError(f"Duplicate ScanUnit functional-unit key: {join_key}")
        if mask_key in seen_mask:
            raise ValueError(f"Duplicate ScanUnit ROI-mask key: {mask_key}")
        seen_join.add(join_key)
        seen_mask.add(mask_key)
        normalized.append(clean)

    return normalized


def query_scanunit_rows(
    *,
    session: int,
    scan_idx: int,
    max_rows: int,
    datajoint_module: Any | None = None,
) -> list[dict[str, int]]:
    """Query only one scan using DataJoint's server-side restriction and LIMIT."""
    if datajoint_module is None:
        # DataJoint 0.12.x still references collection ABCs removed from
        # collections in Python 3.10+. Restore the compatibility aliases
        # before importing DataJoint; this is isolated to the legacy client.
        import collections
        import collections.abc

        for name in (
            "Mapping",
            "MutableMapping",
            "Sequence",
            "MutableSequence",
            "Iterable",
            "Callable",
            "Set",
            "MutableSet",
        ):
            if not hasattr(collections, name):
                setattr(collections, name, getattr(collections.abc, name))

        import datajoint as datajoint_module  # type: ignore[no-redef]

    host = os.environ.get("DJ_HOST", "").strip()
    user = os.environ.get("DJ_USER", "").strip()
    password = os.environ.get("DJ_PASS", "")
    if not host or not user or not password:
        raise RuntimeError("DJ_HOST, DJ_USER and DJ_PASS must be configured; no credentials are embedded.")

    datajoint_module.config["database.host"] = host
    datajoint_module.config["database.port"] = int(os.environ.get("DJ_PORT", "3306"))
    datajoint_module.config["database.user"] = user
    datajoint_module.config["database.password"] = password

    connection = datajoint_module.conn()
    try:
        schema = datajoint_module.VirtualModule("microns_nda", SCHEMA_NAME)
        relation = schema.ScanUnit & {"session": session, "scan_idx": scan_idx}
        available = set(relation.heading.names)
        missing = sorted(set(REQUIRED_COLUMNS).difference(available))
        if missing:
            raise RuntimeError(f"{TABLE_NAME} schema missing required columns: {missing}")

        # Fetch one extra row to detect truncation. Never silently emit a partial map.
        rows = relation.fetch(as_dict=True, limit=max_rows + 1)
        if len(rows) > max_rows:
            raise RuntimeError(
                f"Selected scan returned more than the configured {max_rows} row cap; "
                "no partial export was written."
            )
        return _normalize_rows(rows, session, scan_idx)
    finally:
        close = getattr(connection, "close", None)
        if callable(close):
            close()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquire(
    *,
    session: int,
    scan_idx: int,
    max_rows: int,
    output_dir: Path,
    query_fn: Any = query_scanunit_rows,
) -> dict[str, Any]:
    session = _positive_int(session, "session")
    scan_idx = _positive_int(scan_idx, "scan_idx")
    max_rows = _positive_int(max_rows, "max_rows")
    if max_rows > HARD_MAX_ROWS:
        raise ValueError(f"max_rows exceeds hard safety ceiling {HARD_MAX_ROWS}")

    rows = query_fn(session=session, scan_idx=scan_idx, max_rows=max_rows)
    if len(rows) > max_rows:
        raise ValueError(
            f"Selected scan returned {len(rows)} rows, exceeding cap {max_rows}; "
            "no partial export was written."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"microns-scanunit-session-{session}-scan-{scan_idx}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "dataset": "MICrONS functional data / microns_phase3_nda",
        "schema": SCHEMA_NAME,
        "table": TABLE_NAME,
        "source_access": "DataJoint read-only hosted instance or explicitly configured compatible instance",
        "query": {
            "restriction": {"session": session, "scan_idx": scan_idx},
            "server_side_limit": max_rows + 1,
            "max_rows": max_rows,
            "returned_rows": len(rows),
        },
        "join_keys": {
            "functional_unit_to_coregistration": list(JOIN_KEY),
            "field_specific_roi_mask": list(MASK_KEY),
        },
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "output": {
            "file": csv_path.name,
            "bytes": csv_path.stat().st_size,
            "sha256": sha256_file(csv_path),
        },
        "provenance": {
            "raw_database_dump_downloaded": False,
            "full_scanunit_table_fetched": False,
            "only_requested_scan_fetched": True,
            "credentials_written_to_output": False,
        },
        "limitations": [
            "This export maps functional unit IDs to field-specific NWB mask IDs; it does not itself contain fluorescence traces.",
            "The session/scan restriction is applied server-side before fetch.",
            "An over-cap result aborts without writing a truncated CSV.",
            "Keep this export paired with its source database release and the CAVE materialization version.",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--scan-idx", type=int, required=True)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    parser.add_argument("--output-dir", type=Path, default=Path("microns-scanunit"))
    args = parser.parse_args()
    try:
        report = acquire(
            session=args.session,
            scan_idx=args.scan_idx,
            max_rows=args.max_rows,
            output_dir=args.output_dir,
        )
    except Exception as exc:
        parser.exit(2, f"MICrONS ScanUnit acquisition failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
