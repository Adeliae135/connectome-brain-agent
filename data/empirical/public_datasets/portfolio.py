"""Greedy complementary dataset portfolio selection.

This is a transparent metadata-coverage heuristic. It does not measure
scientific quality or establish that datasets can be biologically integrated.
Species are kept separate, and hard byte budgets require known asset sizes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from data.brain_data_registry import load_registry
from data.empirical.public_datasets.value_rank import TARGETS, WEIGHTS, _hits, _size_bytes


def _evidence(record: dict[str, Any], target: str) -> dict[str, set[str]]:
    profile = TARGETS[target]
    return {
        "modalities": set(_hits(record.get("modalities", []), profile["modalities"])),
        "data_types": set(_hits(record.get("data_types", []), profile["data_types"])),
        "roles": set(_hits(record.get("simulator_roles", []), profile["roles"])),
        "temporal": {"time_resolved"} if (
            target in {"neuron_dynamics", "population_behavior", "multiscale_integration"}
            and record.get("temporal_resolution", {}).get("available") is True
        ) else set(),
    }


def _coverage_score(evidence: dict[str, set[str]]) -> float:
    caps = {"modalities": 3, "data_types": 3, "roles": 2, "temporal": 1}
    return round(sum(
        WEIGHTS[key] * min(1.0, len(evidence[key]) / caps[key])
        for key in WEIGHTS
    ), 2)


def select_complementary_portfolio(
    records: list[dict[str, Any]],
    *,
    target: str,
    species: str,
    max_datasets: int = 5,
    max_total_bytes: int | None = None,
    spatial_scale: str | None = None,
) -> dict[str, Any]:
    """Greedily maximize new evidence coverage within one explicitly chosen species."""
    if target not in TARGETS:
        raise ValueError(f"Unknown target: {target}")
    if not species or not species.strip():
        raise ValueError("An explicit species is required; cross-species pooling is prohibited")
    if max_datasets < 1:
        raise ValueError("max_datasets must be positive")
    if max_total_bytes is not None and max_total_bytes < 0:
        raise ValueError("max_total_bytes cannot be negative")

    candidates = []
    rejected = {"species_mismatch_or_mixed": 0, "spatial_scale_mismatch": 0,
                "unknown_size_under_budget": 0, "missing_dataset_id": 0}
    for record in records:
        species_values = [str(item).lower() for item in record.get("species", [])]
        # A record listing multiple species cannot be assigned to a single
        # species-specific portfolio without specimen-level partition metadata.
        if species_values != [species.lower()]:
            rejected["species_mismatch_or_mixed"] += 1
            continue
        if spatial_scale and record.get("spatial_scale") != spatial_scale:
            rejected["spatial_scale_mismatch"] += 1
            continue
        if not record.get("dataset_id"):
            rejected["missing_dataset_id"] += 1
            continue
        size = _size_bytes(record)
        if max_total_bytes is not None and size is None:
            rejected["unknown_size_under_budget"] += 1
            continue
        candidates.append({
            "record": record,
            "evidence": _evidence(record, target),
            "size_bytes": size,
        })

    covered = {key: set() for key in WEIGHTS}
    chosen = []
    remaining = candidates[:]
    used_bytes = 0
    while remaining and len(chosen) < max_datasets:
        scored = []
        for candidate in remaining:
            new = {
                key: candidate["evidence"][key] - covered[key]
                for key in WEIGHTS
            }
            before = _coverage_score(covered)
            after = _coverage_score({
                key: covered[key] | new[key] for key in WEIGHTS
            })
            gain = round(after - before, 2)
            size = candidate["size_bytes"]
            if max_total_bytes is not None and used_bytes + size > max_total_bytes:
                continue
            scored.append((gain, size, str(candidate["record"]["dataset_id"]), candidate, new))
        if not scored:
            break
        # Prefer largest marginal coverage gain; when equal, prefer smaller
        # known files, then stable dataset ID for deterministic output.
        scored.sort(key=lambda item: (-item[0], item[1] if item[1] is not None else float("inf"), item[2]))
        gain, size, _, candidate, new = scored[0]
        remaining.remove(candidate)
        if gain <= 0:
            break
        record = candidate["record"]
        evidence_labels = {key: sorted(values) for key, values in new.items() if values}
        overlap_count = sum(len(candidate["evidence"][key] - new[key]) for key in WEIGHTS)
        total_count = sum(len(candidate["evidence"][key]) for key in WEIGHTS)
        chosen.append({
            "dataset_id": record["dataset_id"],
            "display_name": record.get("display_name"),
            "species": record.get("species", []),
            "brain_regions": record.get("brain_regions", []),
            "spatial_scale": record.get("spatial_scale"),
            "integration_status": record.get("integration_status"),
            "license_status": (record.get("license") or {}).get("status"),
            "license_review_required": (record.get("license") or {}).get("status") != "verified_for_release",
            "size_bytes": size,
            "marginal_coverage_gain": gain,
            "new_evidence": evidence_labels,
            "overlap_fraction": round(overlap_count / total_count, 3) if total_count else 0.0,
            "limitations": record.get("limitations", []),
        })
        for key in WEIGHTS:
            covered[key].update(candidate["evidence"][key])
        if size is not None:
            used_bytes += size

    return {
        "schema_version": "1.0",
        "target": target,
        "species": species,
        "filters": {"spatial_scale": spatial_scale, "max_datasets": max_datasets,
                    "max_total_bytes": max_total_bytes},
        "selected_count": len(chosen),
        "selected_total_bytes": used_bytes if all(item["size_bytes"] is not None for item in chosen) else None,
        "portfolio_coverage_score": _coverage_score(covered),
        "covered_evidence": {key: sorted(values) for key, values in covered.items()},
        "selection_order": chosen,
        "rejected_counts": rejected,
        "remaining_candidate_count": len(remaining),
        "method": {
            "selection": "greedy maximum marginal metadata coverage; ties prefer smaller known files then dataset ID",
            "weights": WEIGHTS,
            "species_policy": "only records whose species field contains exactly the requested single species are eligible",
            "size_policy": "a hard byte budget excludes assets/records with unknown size; without a hard budget unknown sizes may be considered but total bytes are reported as unknown",
            "interpretation": "metadata complementarity heuristic, not proof of scientific compatibility, data quality, representativeness, or causal validity",
        },
    }





def apply_size_overrides(records: list[dict[str, Any]], overrides: dict[str, int]) -> list[dict[str, Any]]:
    """Apply an explicit, user-verified byte-size map to known registry IDs."""
    if not isinstance(overrides, dict):
        raise ValueError("size overrides must be a JSON object")
    known_ids = {record.get("dataset_id") for record in records}
    unknown_ids = set(overrides) - known_ids
    if unknown_ids:
        raise ValueError(f"unknown dataset IDs in size overrides: {sorted(unknown_ids)}")
    for dataset_id, size in overrides.items():
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"size override for {dataset_id} must be a non-negative integer")
    updated = []
    for record in records:
        # Registry/metadata estimates are not verified asset sizes. Remove
        # them unless this dataset has an explicit, user-verified override.
        clean = {key: value for key, value in record.items() if key != "size_bytes"}
        dataset_id = record.get("dataset_id")
        if dataset_id in overrides:
            clean["size_bytes"] = overrides[dataset_id]
        updated.append(clean)
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--target", choices=sorted(TARGETS), required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--spatial-scale", choices=("micro", "meso", "macro", "mixed"))
    parser.add_argument("--max-datasets", type=int, default=5)
    parser.add_argument("--max-total-gb", type=float)
    parser.add_argument(
        "--size-overrides", type=Path,
        help="JSON object mapping registry dataset_id to verified size_bytes",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.max_total_gb is not None and args.max_total_gb < 0:
        parser.error("--max-total-gb cannot be negative")
    registry = load_registry(args.registry) if args.registry else load_registry()
    records = registry["datasets"]
    if args.size_overrides:
        try:
            overrides = json.loads(args.size_overrides.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read --size-overrides JSON: {exc}")
        if not isinstance(overrides, dict):
            parser.error("--size-overrides must be a JSON object of dataset_id to size_bytes")
        try:
            records = apply_size_overrides(records, overrides)
        except ValueError as exc:
            parser.error(str(exc))
    report = select_complementary_portfolio(
        records,
        target=args.target,
        species=args.species,
        max_datasets=args.max_datasets,
        max_total_bytes=(
            int(args.max_total_gb * 1_000_000_000)
            if args.max_total_gb is not None else None
        ),
        spatial_scale=args.spatial_scale,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
