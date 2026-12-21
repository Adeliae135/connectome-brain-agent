"""Join MICrONS CAVE functional units to field-specific NWB ROI masks.

The join is deliberately explicit: (session, scan_idx, unit_id, field) must
match a separately exported ScanUnit mapping row. No ID or spatial inference
is performed. Root IDs are kept as decimal strings to preserve 64-bit identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

JOIN_KEYS = ("session", "scan_idx", "unit_id", "field")
SCANUNIT_REQUIRED = set(JOIN_KEYS) | {"mask_id"}
COREG_REQUIRED = set(JOIN_KEYS) | {"pt_root_id"}
MAX_INPUT_ROWS = 250_000


def _read_csv(path: Path, *, coregistration: bool) -> Any:
    import pandas as pd

    # Never allow pandas to round ~10^18 root IDs through float64.
    dtype = {"pt_root_id": "string"} if coregistration else None
    frame = pd.read_csv(path, dtype=dtype)
    required = COREG_REQUIRED if coregistration else SCANUNIT_REQUIRED
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    if len(frame) > MAX_INPUT_ROWS:
        raise ValueError(f"{path} has {len(frame)} rows; cap is {MAX_INPUT_ROWS}")
    return frame


def _normalize_integer_keys(frame: Any, source: str) -> Any:
    import pandas as pd

    clean = frame.copy()
    for column in JOIN_KEYS:
        values = pd.to_numeric(clean[column], errors="raise")
        if values.isna().any() or ((values % 1) != 0).any():
            raise ValueError(f"{source}.{column} must contain non-null integers")
        clean[column] = values.astype("int64")
    return clean


def _normalize_root_ids(frame: Any) -> Any:
    import re

    clean = frame.copy()
    normalized = []
    for value in clean["pt_root_id"].tolist():
        text = str(value).strip()
        if not re.fullmatch(r"[0-9]+", text) or int(text) <= 0:
            raise ValueError(f"Invalid exact pt_root_id: {value!r}")
        normalized.append(str(int(text)))
    clean["pt_root_id"] = normalized
    return clean


def join_coregistration_to_scanunit(coregistration: Any, scanunit: Any) -> tuple[Any, dict[str, Any]]:
    import pandas as pd

    missing_coreg = sorted(COREG_REQUIRED.difference(coregistration.columns))
    missing_scanunit = sorted(SCANUNIT_REQUIRED.difference(scanunit.columns))
    if missing_coreg:
        raise ValueError(f"coregistration missing columns: {missing_coreg}")
    if missing_scanunit:
        raise ValueError(f"ScanUnit mapping missing columns: {missing_scanunit}")
    if len(coregistration) > MAX_INPUT_ROWS or len(scanunit) > MAX_INPUT_ROWS:
        raise ValueError(f"Input row cap exceeded ({MAX_INPUT_ROWS})")

    coreg = _normalize_integer_keys(_normalize_root_ids(coregistration), "coregistration")
    units = _normalize_integer_keys(scanunit, "ScanUnit")
    mask_ids = pd.to_numeric(units["mask_id"], errors="raise")
    if mask_ids.isna().any() or ((mask_ids % 1) != 0).any():
        raise ValueError("ScanUnit.mask_id must contain non-null integers")
    units["mask_id"] = mask_ids.astype("int64")

    duplicate_keys = units.duplicated(list(JOIN_KEYS), keep=False)
    if duplicate_keys.any():
        conflicting = (
            units.loc[duplicate_keys]
            .groupby(list(JOIN_KEYS), dropna=False)["mask_id"]
            .nunique()
        )
        if (conflicting > 1).any():
            examples = [tuple(map(int, key)) for key in conflicting[conflicting > 1].index.tolist()[:5]]
            raise ValueError(f"Ambiguous ScanUnit keys map to multiple mask_id values: {examples}")
        # Identical duplicate rows are redundant source rows, not extra ROIs.
        units = units.drop_duplicates(list(JOIN_KEYS) + ["mask_id"])

    joined = coreg.merge(
        units[list(JOIN_KEYS) + ["mask_id"]],
        on=list(JOIN_KEYS),
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    joined["mapping_status"] = joined["_merge"].map(
        {"both": "matched", "left_only": "no_scanunit_match"}
    )
    joined = joined.drop(columns=["_merge"])

    matched = joined[joined["mapping_status"] == "matched"]
    report = {
        "coregistration_rows": int(len(coreg)),
        "scanunit_rows_after_identical_duplicate_collapse": int(len(units)),
        "matched_rows": int(len(matched)),
        "unmatched_coregistration_rows": int((joined["mapping_status"] != "matched").sum()),
        "unique_matched_root_ids": int(matched["pt_root_id"].nunique()),
        "unique_matched_functional_units": int(
            matched[list(JOIN_KEYS)].drop_duplicates().shape[0]
        ),
        "unique_matched_roi_masks": int(
            matched[list(JOIN_KEYS) + ["mask_id"]].drop_duplicates().shape[0]
        ),
        "join_keys": list(JOIN_KEYS),
        "root_id_representation": "decimal_string_exact",
        "limitations": [
            "A matched row establishes an explicit ScanUnit key join, not a claim that every ROI has a valid fluorescence trace.",
            "Unmatched rows are retained and must not be silently discarded.",
            "Manual and automated coregistration evidence must be processed in separate runs.",
            "The caller must ensure the ScanUnit export and coregistration table refer to compatible MICrONS releases and versions.",
        ],
    }
    return joined, report


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(coregistration_csv: Path, scanunit_csv: Path, output_dir: Path, evidence: str) -> dict[str, Any]:
    if evidence not in {"manual", "automated"}:
        raise ValueError("evidence must be manual or automated")
    coreg = _read_csv(coregistration_csv, coregistration=True)
    scanunit = _read_csv(scanunit_csv, coregistration=False)
    joined, counts = join_coregistration_to_scanunit(coreg, scanunit)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"microns-{evidence}-coregistration-with-roi-masks.csv"
    joined.to_csv(output, index=False)
    manifest = {
        "dataset": "MICrONS minnie65_public / DANDI:000402 cross-modal mapping",
        "evidence_class": evidence,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "coregistration_csv": {"file": coregistration_csv.name, "sha256": sha256_file(coregistration_csv)},
            "scanunit_csv": {"file": scanunit_csv.name, "sha256": sha256_file(scanunit_csv)},
        },
        "join": counts,
        "output": {"file": output.name, "bytes": output.stat().st_size, "sha256": sha256_file(output)},
        "data_governance": {
            "nwb_payload_downloaded": False,
            "fluorescence_trace_downloaded": False,
            "em_imagery_downloaded": False,
            "source_exports_modified": False,
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coregistration-csv", type=Path, required=True)
    parser.add_argument("--scanunit-csv", type=Path, required=True,
                        help="Explicit export of MICrONS ScanUnit rows including session, scan_idx, unit_id, field, mask_id.")
    parser.add_argument("--evidence", choices=("manual", "automated"), default="manual")
    parser.add_argument("--output-dir", type=Path, default=Path("microns-roi-join"))
    args = parser.parse_args()
    try:
        result = run(args.coregistration_csv, args.scanunit_csv, args.output_dir, args.evidence)
    except Exception as exc:
        parser.exit(2, f"MICrONS ROI mapping failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
