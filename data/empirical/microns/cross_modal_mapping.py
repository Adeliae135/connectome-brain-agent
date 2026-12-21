"""Validate explicit cross-modal cell correspondences without inferring identity.

A mapping is accepted only when a curator supplies source identifiers,
target identifiers, evidence references, provenance, and review status.
This module never matches cells by numeric ID similarity or anatomy alone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = (
    "mapping_id",
    "source_dataset",
    "source_release",
    "source_cell_id",
    "target_datastack",
    "target_materialization_version",
    "target_root_id",
    "evidence_type",
    "evidence_reference",
    "review_status",
)


def _nonempty(value: Any) -> bool:
    return isinstance(value, (str, int)) and str(value).strip() != ""


def validate_mapping(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in row or not _nonempty(row[field]):
            errors.append(f"missing_or_empty:{field}")

    if row.get("review_status") not in {"verified", "candidate", "rejected"}:
        errors.append("invalid:review_status")

    if row.get("evidence_type") not in {
        "published_cross_reference",
        "same_specimen_registered_coordinate",
        "curated_manual_correspondence",
        "other_documented_evidence",
    }:
        errors.append("invalid:evidence_type")

    if "target_root_id" in row:
        try:
            if int(row["target_root_id"]) <= 0:
                errors.append("invalid:target_root_id")
        except (TypeError, ValueError):
            errors.append("invalid:target_root_id")

    version = row.get("target_materialization_version")
    try:
        if int(version) <= 0:
            errors.append("invalid:target_materialization_version")
    except (TypeError, ValueError):
        errors.append("invalid:target_materialization_version")

    # A numeric cell ID is not sufficient evidence of cross-modal identity.
    if row.get("evidence_type") == "other_documented_evidence" and not _nonempty(
        row.get("evidence_description")
    ):
        errors.append("missing_or_empty:evidence_description")

    return errors


def build_mapping_report(payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload.get("mappings")
    if not isinstance(rows, list):
        raise ValueError("Input must contain a 'mappings' array.")

    seen_ids: set[str] = set()
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    duplicate_count = 0

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            rejected.append({"index": index, "errors": ["row_not_object"]})
            continue
        errors = validate_mapping(row)
        mapping_id = str(row.get("mapping_id", ""))
        if mapping_id and mapping_id in seen_ids:
            errors.append("duplicate:mapping_id")
            duplicate_count += 1
        elif mapping_id:
            seen_ids.add(mapping_id)

        item = {"mapping": row, "errors": errors}
        if errors:
            rejected.append(item)
        else:
            accepted.append(item)

    verified = [
        item for item in accepted
        if item["mapping"]["review_status"] == "verified"
    ]
    candidates = [
        item for item in accepted
        if item["mapping"]["review_status"] == "candidate"
    ]
    return {
        "schema_version": 1,
        "mapping_count": len(rows),
        "valid_mapping_count": len(accepted),
        "verified_mapping_count": len(verified),
        "candidate_mapping_count": len(candidates),
        "rejected_mapping_count": len(rejected),
        "duplicate_mapping_id_count": duplicate_count,
        "verified_mappings": [item["mapping"] for item in verified],
        "candidate_mappings": [item["mapping"] for item in candidates],
        "rejected_mappings": rejected,
        "identity_policy": (
            "Only explicitly documented and curator-reviewed correspondences "
            "are accepted. Numeric ID similarity, region similarity, or shared "
            "species does not establish cell identity."
        ),
        "limitations": [
            "A valid record is a provenance-checked assertion, not independent proof.",
            "Candidate mappings must not be used as ground truth for model fitting.",
            "Preserve source release and target materialization version.",
            "One-to-many or many-to-one mappings require explicit biological justification.",
        ],
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    report = build_mapping_report(payload)
    report["input_sha256"] = sha256_file(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({
        "mapping_count": report["mapping_count"],
        "verified_mapping_count": report["verified_mapping_count"],
        "candidate_mapping_count": report["candidate_mapping_count"],
        "rejected_mapping_count": report["rejected_mapping_count"],
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
