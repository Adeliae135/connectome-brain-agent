"""Validated registry for neuroscience datasets used by the brain-inspired model.

The registry describes sources and intended roles. It does not download data,
grant reuse rights, or imply that a dataset has been integrated into a simulator.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_REGISTRY_PATH = Path(__file__).with_name("brain_data_registry.json")
VALID_SCALES = {"micro", "meso", "macro", "mixed"}
VALID_PRIORITIES = {"critical", "high", "medium", "low"}
VALID_INTEGRATION_STATES = {
    "planned",
    "metadata_registered",
    "acquired_verified_not_integrated",
    "catalog_registered_no_dataset_selected",
    "ingested_for_connectome_pipeline",
    "partially_integrated",
    "integrated",
    "blocked",
}
VALID_LICENSE_STATES = {"verified_for_release", "verify_per_release", "verify_per_dataset", "verify_per_record"}
REQUIRED_FIELDS = {
    "dataset_id", "display_name", "source_kind", "species", "brain_regions",
    "spatial_scale", "modalities", "data_types", "temporal_resolution",
    "source_url", "access_mode", "license", "simulator_roles",
    "integration_status", "priority", "limitations",
}


def validate_registry(registry: dict[str, Any]) -> list[str]:
    """Return all registry validation errors; an empty list means valid."""
    errors: list[str] = []
    if not isinstance(registry, dict):
        return ["registry root must be an object"]
    if registry.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")
    datasets = registry.get("datasets")
    if not isinstance(datasets, list):
        return errors + ["datasets must be a list"]

    seen: set[str] = set()
    for index, item in enumerate(datasets):
        prefix = f"datasets[{index}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be an object")
            continue
        missing = sorted(REQUIRED_FIELDS - set(item))
        if missing:
            errors.append(f"{prefix} missing required fields: {', '.join(missing)}")
            continue
        dataset_id = item["dataset_id"]
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            errors.append(f"{prefix}.dataset_id must be a non-empty string")
        elif dataset_id in seen:
            errors.append(f"duplicate dataset_id: {dataset_id}")
        else:
            seen.add(dataset_id)

        if item["spatial_scale"] not in VALID_SCALES:
            errors.append(f"{prefix}.spatial_scale is invalid")
        if item["priority"] not in VALID_PRIORITIES:
            errors.append(f"{prefix}.priority is invalid")
        if item["integration_status"] not in VALID_INTEGRATION_STATES:
            errors.append(f"{prefix}.integration_status is invalid")
        if not isinstance(item["source_url"], str) or not item["source_url"].startswith("https://"):
            errors.append(f"{prefix}.source_url must be an https URL")

        for field in ("species", "brain_regions", "modalities", "data_types", "simulator_roles", "limitations"):
            value = item[field]
            if not isinstance(value, list) or not value or any(not isinstance(x, str) or not x.strip() for x in value):
                errors.append(f"{prefix}.{field} must be a non-empty list of non-empty strings")

        license_info = item["license"]
        if not isinstance(license_info, dict):
            errors.append(f"{prefix}.license must be an object")
        elif license_info.get("status") not in VALID_LICENSE_STATES:
            errors.append(f"{prefix}.license.status is invalid")

        temporal = item["temporal_resolution"]
        if not isinstance(temporal, dict) or not isinstance(temporal.get("available"), bool) or not isinstance(temporal.get("description"), str):
            errors.append(f"{prefix}.temporal_resolution must contain available:boolean and description:string")

    return errors


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """Load and validate a registry JSON file."""
    registry_path = Path(path)
    with registry_path.open("r", encoding="utf-8") as handle:
        registry = json.load(handle)
    errors = validate_registry(registry)
    if errors:
        raise ValueError("Invalid brain data registry:\n- " + "\n- ".join(errors))
    return registry


def filter_datasets(
    registry: dict[str, Any],
    *,
    species: str | None = None,
    modality: str | None = None,
    priority: str | None = None,
    integration_status: str | None = None,
) -> list[dict[str, Any]]:
    """Filter records without merging or mutating source metadata."""
    results = []
    for item in registry["datasets"]:
        if species and species.lower() not in {value.lower() for value in item["species"]}:
            continue
        if modality and modality.lower() not in {value.lower() for value in item["modalities"]}:
            continue
        if priority and item["priority"] != priority:
            continue
        if integration_status and item["integration_status"] != integration_status:
            continue
        results.append(item)
    return results


def summarize_registry(registry: dict[str, Any]) -> dict[str, Any]:
    """Return counts useful for planning data acquisition and integration."""
    datasets = registry["datasets"]
    return {
        "dataset_records": len(datasets),
        "by_spatial_scale": {
            scale: sum(item["spatial_scale"] == scale for item in datasets)
            for scale in sorted(VALID_SCALES)
        },
        "by_priority": {
            priority: sum(item["priority"] == priority for item in datasets)
            for priority in sorted(VALID_PRIORITIES)
        },
        "by_integration_status": {
            status: sum(item["integration_status"] == status for item in datasets)
            for status in sorted({item["integration_status"] for item in datasets})
        },
        "records_requiring_license_review": sum(
            item["license"]["status"] != "verified_for_release" for item in datasets
        ),
        "time_resolved_records": sum(item["temporal_resolution"]["available"] for item in datasets),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the brain neuroscience data registry.")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--species")
    parser.add_argument("--modality")
    parser.add_argument("--priority", choices=sorted(VALID_PRIORITIES))
    parser.add_argument("--integration-status", choices=sorted(VALID_INTEGRATION_STATES))
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)

    try:
        registry = load_registry(args.registry)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))

    if args.validate_only:
        print(f"Valid registry: {args.registry}")
        return 0
    if args.summary:
        print(json.dumps(summarize_registry(registry), ensure_ascii=False, indent=2))
        return 0

    results = filter_datasets(
        registry,
        species=args.species,
        modality=args.modality,
        priority=args.priority,
        integration_status=args.integration_status,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
