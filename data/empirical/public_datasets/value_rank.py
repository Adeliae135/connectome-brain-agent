"""Transparent, metadata-derived research-value ranking for brain datasets.

Scores are prioritization heuristics, not scientific quality estimates.
Only explicit registry fields are used; missing metadata is never inferred.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from data.brain_data_registry import load_registry

TARGETS: dict[str, dict[str, tuple[str, ...]]] = {
    "neuron_dynamics": {
        "modalities": ("electrophysiology", "patch clamp", "intracellular", "current clamp", "voltage", "spike"),
        "data_types": ("voltage traces", "spike trains", "firing rate", "membrane", "stimulus protocols", "current injection", "action potential"),
        "roles": ("neuron model parameter fitting", "electrophysiology validation", "neural dynamics calibration", "held-out physiology validation", "cell-type-specific"),
    },
    "connectivity": {
        "modalities": ("electron microscopy", "connectomics", "synaptic", "diffusion mri", "tractography", "connectivity"),
        "data_types": ("synaptic connectivity", "synapse locations", "presynaptic", "postsynaptic", "neuron morphology", "structural connectivity", "macrostructural connectivity"),
        "roles": ("microcircuit topology", "synapse placement", "structural graph validation", "motif discovery", "large-scale brain network"),
    },
    "cell_identity": {
        "modalities": ("patch-seq", "transcriptomics", "single-cell", "single-nucleus", "morphology", "cell characterization"),
        "data_types": ("cell-type taxonomy", "gene-expression", "cell metadata", "morphology", "cell annotations", "ion-channel"),
        "roles": ("cell taxonomy", "cell-type molecular priors", "cell-type-specific morphology", "cellular phenotype", "morphology-informed"),
    },
    "population_behavior": {
        "modalities": ("neuropixels", "extracellular electrophysiology", "calcium imaging", "functional mri", "meg", "behavior", "video", "eeg", "ecog"),
        "data_types": ("population activity", "sorted units", "behavioral observations", "stimulus", "choice", "movement", "reward", "task events", "functional connectivity"),
        "roles": ("population dynamics", "structure-function comparison", "behavior", "functional network dynamics", "stimulus-response"),
    },
    "multiscale_integration": {
        "modalities": ("electrophysiology", "calcium imaging", "connectomics", "transcriptomics", "functional mri", "meg", "behavior"),
        "data_types": ("synaptic connectivity", "voltage traces", "functional calcium activity", "cell-type taxonomy", "population activity", "macrostructural connectivity"),
        "roles": ("structure-function comparison", "macro-to-micro", "cross-scale", "large-scale brain network", "multimodal"),
    },
}

WEIGHTS = {"modalities": 45.0, "data_types": 30.0, "roles": 20.0, "temporal": 5.0}


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _hits(values: list[str], terms: tuple[str, ...]) -> list[str]:
    normalized = [_norm(value) for value in values if isinstance(value, str)]
    return [
        term for term in terms
        if any(_norm(term) in value or value in _norm(term) for value in normalized)
    ]


def _size_bytes(record: dict[str, Any]) -> int | None:
    for key in ("size_bytes", "size"):
        value = record.get(key)
        if isinstance(value, bool):
            continue
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            continue
        if parsed >= 0:
            return parsed
    return None


def score_dataset(record: dict[str, Any], target: str) -> dict[str, Any]:
    """Score explicit metadata coverage for one research target."""
    if target not in TARGETS:
        raise ValueError(f"Unknown target: {target}")
    profile = TARGETS[target]
    fields = {
        "modalities": record.get("modalities", []),
        "data_types": record.get("data_types", []),
        "roles": record.get("simulator_roles", []),
    }
    matched = {key: _hits(fields[key], profile[key]) for key in fields}
    # Each evidence dimension saturates at its own weight; extra synonyms do not
    # inflate scores indefinitely.
    coverage = {
        "modalities": min(1.0, len(matched["modalities"]) / 3.0),
        "data_types": min(1.0, len(matched["data_types"]) / 3.0),
        "roles": min(1.0, len(matched["roles"]) / 2.0),
        "temporal": 1.0 if (
            target in {"neuron_dynamics", "population_behavior", "multiscale_integration"}
            and record.get("temporal_resolution", {}).get("available") is True
        ) else 0.0,
    }
    raw_score = sum(WEIGHTS[key] * coverage[key] for key in WEIGHTS)
    priority = record.get("priority")
    priority_adjustment = {"critical": 5.0, "high": 3.0, "medium": 1.0, "low": 0.0}.get(priority, 0.0)
    license_status = (record.get("license") or {}).get("status")
    # Unverified rights are an acquisition gate/risk, not a claim of poor science.
    license_review_required = license_status != "verified_for_release"
    readiness_penalty = 5.0 if license_review_required else 0.0
    score = round(max(0.0, min(100.0, raw_score + priority_adjustment - readiness_penalty)), 2)
    size = _size_bytes(record)
    return {
        "dataset_id": record.get("dataset_id"),
        "display_name": record.get("display_name"),
        "target": target,
        "score": score,
        "metadata_relevance_score": round(raw_score, 2),
        "registry_priority_adjustment": priority_adjustment,
        "license_review_penalty": readiness_penalty,
        "license_review_required": license_review_required,
        "matched_evidence": matched,
        "coverage": {key: round(value, 3) for key, value in coverage.items()},
        "species": record.get("species", []),
        "brain_regions": record.get("brain_regions", []),
        "spatial_scale": record.get("spatial_scale"),
        "integration_status": record.get("integration_status"),
        "size_bytes": size,
        "value_per_gb": round(score / (size / 1_000_000_000), 4) if size and size > 0 else None,
        "size_unknown": size is None,
        "limitations": record.get("limitations", []),
        "score_interpretation": "metadata heuristic; not a measure of dataset quality, completeness, representativeness, or causal validity",
    }


def rank_datasets(
    records: list[dict[str, Any]],
    *,
    target: str,
    species: str | None = None,
    spatial_scale: str | None = None,
    rank_by: str = "score",
) -> dict[str, Any]:
    """Rank records without combining species, scales, or evidence modalities."""
    if rank_by not in {"score", "value_per_gb"}:
        raise ValueError("rank_by must be 'score' or 'value_per_gb'")
    selected = []
    for record in records:
        if species and species.lower() not in {str(item).lower() for item in record.get("species", [])}:
            continue
        if spatial_scale and record.get("spatial_scale") != spatial_scale:
            continue
        selected.append(score_dataset(record, target))
    selected.sort(
        key=lambda item: (
            item["value_per_gb"] is not None if rank_by == "value_per_gb" else True,
            item["value_per_gb"] if rank_by == "value_per_gb" and item["value_per_gb"] is not None else item["score"],
            item["score"],
            item["dataset_id"] or "",
        ),
        reverse=True,
    )
    return {
        "schema_version": "1.0",
        "target": target,
        "filters": {"species": species, "spatial_scale": spatial_scale},
        "rank_by": rank_by,
        "ranking_count": len(selected),
        "ranking": selected,
        "method": {
            "weights": WEIGHTS,
            "score_range": [0, 100],
            "size_efficiency": "score per decimal GB; omitted when size is unknown",
            "license_handling": "unverified rights receive a small readiness penalty and remain a mandatory pre-acquisition review gate",
            "scientific_guardrail": "scores use registry metadata only and do not establish data quality, representativeness, causality, or cross-species equivalence",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path)
    parser.add_argument("--target", choices=sorted(TARGETS), required=True)
    parser.add_argument("--species")
    parser.add_argument("--spatial-scale", choices=("micro", "meso", "macro", "mixed"))
    parser.add_argument("--rank-by", choices=("score", "value_per_gb"), default="score")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    registry = load_registry(args.registry) if args.registry else load_registry()
    report = rank_datasets(
        registry["datasets"],
        target=args.target,
        species=args.species,
        spatial_scale=args.spatial_scale,
        rank_by=args.rank_by,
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
