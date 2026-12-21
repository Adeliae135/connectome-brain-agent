"""Acquire bounded MICrONS functional-to-EM coregistration tables.

The manually verified table is the default. The automated table is opt-in and
is always kept separate so it cannot silently become ground truth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASTACK = "minnie65_public"
DEFAULT_VERSION = 1926
TABLES = {
    "manual": "coregistration_manual_v4",
    "automated": "coregistration_auto_phase3_fwd_apl_vess_combined_v2",
}
REQUIRED_COLUMNS = {
    "id", "pt_root_id", "session", "scan_idx", "unit_id", "field",
    "residual", "score",
}
MAX_ROWS_PER_TABLE = 100_000


def _is_zero_root_id(value: Any) -> bool:
    """Return True for the zero sentinel used for an unassigned root ID."""
    import numbers

    if isinstance(value, numbers.Integral):
        return int(value) == 0
    if isinstance(value, numbers.Real):
        return value == 0
    return str(value).strip() in {"0", "0.0"}


def _exact_root_id(value: Any) -> str:
    # CAVE root IDs are ~10^18. A float64 cannot represent them exactly;
    # reject unsafe float coercion rather than silently corrupting identities.
    import math
    import numbers

    if isinstance(value, numbers.Integral):
        result = int(value)
    elif isinstance(value, numbers.Real):
        numeric = float(value)
        if not math.isfinite(numeric) or not numeric.is_integer():
            raise ValueError(f"Invalid pt_root_id value: {value!r}")
        if abs(numeric) > 2**53:
            raise ValueError(
                "pt_root_id arrived as an unsafe floating-point value; "
                "exact 64-bit cell identity cannot be recovered."
            )
        result = int(numeric)
    else:
        text = str(value).strip()
        if not text.isdigit():
            raise ValueError(f"Invalid pt_root_id value: {value!r}")
        result = int(text)
    if result <= 0:
        raise ValueError(f"pt_root_id must be positive: {value!r}")
    return str(result)


def normalize_coregistration_frame(frame: Any, table_name: str) -> tuple[Any, dict[str, int]]:
    import pandas as pd

    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")

    total_rows = int(len(frame))
    clean = frame.copy()
    clean = clean.dropna(subset=["pt_root_id", "session", "scan_idx", "unit_id"])
    rows_missing = total_rows - int(len(clean))

    # The public coregistration table uses pt_root_id=0 for rows without an
    # assigned structural root. It is a sentinel, not a valid CAVE root ID.
    zero_root_mask = clean["pt_root_id"].map(_is_zero_root_id)
    zero_root_rows = int(zero_root_mask.sum())
    clean = clean.loc[~zero_root_mask].copy()

    usable_rows = int(len(clean))
    clean["pt_root_id"] = clean["pt_root_id"].map(_exact_root_id)
    for column in ("id", "session", "scan_idx", "unit_id", "field"):
        if column in clean.columns:
            clean[column] = clean[column].map(
                lambda value: None if pd.isna(value) else int(value)
            )

    counts = {
        "rows_returned": total_rows,
        "rows_with_complete_cell_and_unit_ids": usable_rows,
        "rows_missing_required_mapping_ids": rows_missing,
        "rows_with_zero_root_id_sentinel": zero_root_rows,
        "rows_dropped_invalid_root_id": zero_root_rows,
        "unique_root_ids": int(clean["pt_root_id"].nunique()),
        "unique_functional_units": int(
            clean[["session", "scan_idx", "unit_id"]].drop_duplicates().shape[0]
        ),
        "duplicate_root_unit_pairs": int(
            clean.duplicated(["pt_root_id", "session", "scan_idx", "unit_id"]).sum()
        ),
    }
    return clean, counts


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquire(output_dir: Path, version: int, include_automated: bool) -> dict[str, Any]:
    token = os.environ.get("CAVE_TOKEN", "").strip()
    if not token:
        raise RuntimeError("CAVE_TOKEN is required as a GitHub Actions repository secret.")

    from caveclient import CAVEclient

    client = CAVEclient(DATASTACK, auth_token=token)
    available = sorted(int(value) for value in client.materialize.get_versions())
    if version not in available:
        raise ValueError(
            f"Materialization version {version} unavailable; available versions: {available}"
        )
    client.version = version
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = ["manual"] + (["automated"] if include_automated else [])
    table_reports: dict[str, Any] = {}
    for kind in selected:
        table_name = TABLES[kind]
        frame = client.materialize.query_table(table_name)
        if len(frame) > MAX_ROWS_PER_TABLE:
            raise RuntimeError(
                f"{table_name} returned {len(frame)} rows, exceeding safety cap "
                f"{MAX_ROWS_PER_TABLE}; no output written."
            )
        normalized, counts = normalize_coregistration_frame(frame, table_name)
        output_path = output_dir / f"microns-coregistration-{kind}-v{version}.csv"
        normalized.to_csv(output_path, index=False)
        table_reports[kind] = {
            "table_name": table_name,
            "interpretation": (
                "manually_verified_correspondence"
                if kind == "manual"
                else "automated_correspondence_not_manually_verified"
            ),
            "counts": counts,
            "output": {
                "file": output_path.name,
                "bytes": output_path.stat().st_size,
                "sha256": sha256_file(output_path),
            },
        }

    manifest = {
        "dataset": "MICrONS minnie65_public",
        "datastack": DATASTACK,
        "materialization_version": version,
        "materialization_timestamp": str(client.materialize.get_timestamp(version)),
        "queried_at_utc": datetime.now(timezone.utc).isoformat(),
        "tables": table_reports,
        "join_keys": {
            "functional_unit": ["session", "scan_idx", "unit_id"],
            "structural_cell": ["pt_root_id"],
            "nucleus_id": ["id"],
        },
        "important_constraints": [
            "Manual and automated correspondence tables are kept separate.",
            "Rows with pt_root_id=0 are treated as unassigned-root sentinels and excluded from the usable mapping CSV; their count is recorded.",
            "Manual coregistration can contain repeated root/unit pairs across imaging fields.",
            "The table identifies functional units, not directly the NWB image-mask ROI IDs.",
            "The official DANDI workflow requires the separate ScanUnit.pkl mapping to connect unit_id to field-specific mask_id.",
            "Root IDs are materialization-version-specific; preserve this version with all downstream data.",
            "A coregistration row is a cross-modal match, not a complete functional time series.",
        ],
        "data_governance": {
            "raw_nwb_downloaded": False,
            "em_imagery_downloaded": False,
            "global_synapse_table_downloaded": False,
            "cave_token_written_to_output": False,
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=DEFAULT_VERSION)
    parser.add_argument("--include-automated", action="store_true",
                        help="Also query the larger automated table; never merges it with manual results.")
    parser.add_argument("--output-dir", type=Path, default=Path("microns-coregistration"))
    args = parser.parse_args()
    if args.version <= 0:
        parser.error("--version must be positive")
    try:
        report = acquire(args.output_dir, args.version, args.include_automated)
    except Exception as exc:
        parser.exit(2, f"MICrONS coregistration acquisition failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
