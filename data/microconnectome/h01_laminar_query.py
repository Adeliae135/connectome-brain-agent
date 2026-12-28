"""Read-only directed projection queries over the verified H01 layer evidence.

A query returns published aggregate counts, not a graph edge or model rule.
Unknown endpoint coverage stays outside every selected bin.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.anatomy.biological_circuit import CellPolarity, EvidenceClass
from data.microconnectome import h01_laminar_quotient as quotient

FINE_AXIS = quotient.FINE
SCHEMA_AXIS = tuple(layer.value for layer in quotient.COARSE)


def _axis(resolution: str) -> tuple[str, ...]:
    if resolution == "source":
        return FINE_AXIS
    if resolution == "schema":
        return SCHEMA_AXIS
    raise quotient.Refusal("resolution must be source or schema")


def _status(directions: int, pre_segments: int, post_segments: int) -> str:
    if directions:
        return "observed_in_fold_aggregate"
    if not pre_segments or not post_segments:
        return "unrepresented_endpoint_layer"
    return "unobserved_in_fold_aggregate"


def _schema_reference(ledger, pre_layer: str, post_layer: str, observed: bool):
    """Reference the existing evidence-only schema record, never create one."""
    spec = ledger.evidence_spec
    by_layer = {
        population.cortical_layer.value: population
        for population in spec.populations
        if population.cortical_layer is not None
    }
    if len(by_layer) != len(spec.populations):
        raise quotient.Refusal("ambiguous or unassigned schema layer bucket")
    pre, post = by_layer.get(pre_layer), by_layer.get(post_layer)
    if pre is None or post is None:
        if observed:
            raise quotient.Refusal("observed bin lacks its evidence-only layer bucket")
        return None
    matches = [
        edge for edge in spec.connections
        if edge.pre_population_id == pre.population_id
        and edge.post_population_id == post.population_id
    ]
    if len(matches) != int(observed):
        raise quotient.Refusal("aggregate/evidence-only projection mismatch")
    if not observed:
        return None
    edge = matches[0]
    if any(getattr(edge, field) is not None for field in (
        "synapse_count", "connection_probability", "weight_nS", "delay_ms",
        "synapse_class", "receptor_class",
    )) or any(p.polarity != CellPolarity.UNKNOWN or p.cell_class != "unknown"
              for p in (pre, post)):
        raise quotient.Refusal("the selected schema reference has physiological assignments")
    if len(edge.evidence) != 1 or edge.evidence[0].evidence_class != EvidenceClass.DERIVED:
        raise quotient.Refusal("the selected schema reference is not derived aggregate evidence")
    return {
        "circuit_id": spec.circuit_id,
        "connection_id": edge.connection_id,
        "pre_layer_bucket_id": pre.population_id,
        "post_layer_bucket_id": post.population_id,
        "evidence_record_id": edge.evidence[0].record_id,
        "evidence_class": edge.evidence[0].evidence_class.value,
        "evidence_only": True,
    }


def query_verified(repo_root: Path, *, fold: str, resolution: str,
                   pre_layer: str, post_layer: str) -> dict:
    """Select one ordered layer bin from one validated fold.

    source: exact six source soma labels (L2 and L3 stay distinct).
    schema: five existing anatomical schema buckets (L2/3 coarsened).
    Invalid inputs or changed provenance fail closed; no inferred fallback.
    """
    if fold not in ("A", "B"):
        raise quotient.Refusal("exactly one fold A or B is required")
    axis = _axis(resolution)
    if pre_layer not in axis or post_layer not in axis:
        raise quotient.Refusal("layer label does not belong to the selected resolution")
    i, j = axis.index(pre_layer), axis.index(post_layer)
    # Reuse the existing exact source and imported-schema checks. A query can
    # never run against an unverified caller-supplied FoldLedger.
    folds, _ = quotient.build_verified(Path(repo_root))
    ledger = next(ledger for ledger in folds if ledger.fold == fold)

    if resolution == "source":
        directions, records = ledger.fine_directions, ledger.fine_records
        segments = ledger.fine_segments
        pre_indices, post_indices = (i,), (j,)
    else:
        directions, records = ledger.coarse_directions, ledger.coarse_records
        segments = ledger.coarse_segments
        pre_indices = tuple(k for k, b in enumerate(quotient.COARSEN) if b == i)
        post_indices = tuple(k for k, b in enumerate(quotient.COARSEN) if b == j)

    contributions = [
        {
            "pre_source_soma_layer": FINE_AXIS[k],
            "post_source_soma_layer": FINE_AXIS[l],
            "directed_segment_pairs": ledger.fine_directions[k][l],
            "site_pair_annotation_records": ledger.fine_records[k][l],
            "status": _status(ledger.fine_directions[k][l],
                              ledger.fine_segments[k], ledger.fine_segments[l]),
        }
        for k in pre_indices for l in post_indices
    ]
    # Cross-check the selected quotient bin, including zero contributions;
    # no reassignment of unlocalized entries to individual source layers.
    count, annotations = directions[i][j], records[i][j]
    if (sum(x["directed_segment_pairs"] for x in contributions) != count
            or sum(x["site_pair_annotation_records"] for x in contributions) != annotations):
        raise quotient.Refusal("fine contribution counts do not match the selected bin")

    primary_pin = next(pin for pin in quotient.PINS if pin[0] == quotient.LAYER_REPORT)
    coverage = {
        label: {"directed_segment_pairs": n, "site_pair_annotation_records": m}
        for label, n, m in ledger.layer_coverage
    }
    return {
        "kind": "h01_directed_layer_bin_evidence_query_v1",
        "dataset_id": quotient.DATASET,
        "dataset_version": quotient.VERSION,
        "source_provenance": {
            "relative_path": quotient.LAYER_REPORT,
            "git_blob": primary_pin[1],
            "sha256": primary_pin[2],
            "verified_with_existing_quotient": True,
        },
        "fold": fold,
        "resolution": resolution,
        "pre_soma_layer": pre_layer,
        "post_soma_layer": post_layer,
        "status": _status(count, segments[i], segments[j]),
        "directed_segment_pairs": count,
        "site_pair_annotation_records": annotations,
        "pre_layer_participating_segments": segments[i],
        "post_layer_participating_segments": segments[j],
        "fine_bin_contributions": contributions,
        "schema_evidence_reference": (
            _schema_reference(ledger, pre_layer, post_layer, count > 0)
            if resolution == "schema" else None
        ),
        "within_fold_context": {
            "participating_segments": ledger.participating_segments,
            "unassigned_layer_segments": ledger.unassigned_layer_segments,
            "directed_segment_pairs": ledger.total_directions,
            "site_pair_annotation_records": ledger.total_records,
            "layer_coverage": coverage,
            "unlocalized_directed_segment_pairs": sum(
                n for label, n, _ in ledger.layer_coverage if label != "both_known"),
            "unlocalized_site_pair_annotation_records": sum(
                m for label, _, m in ledger.layer_coverage if label != "both_known"),
        },
        "physiology": {
            "synapse_count": None,
            "connection_probability": None,
            "weight_nS": None,
            "delay_ms": None,
            "synapse_class": None,
            "receptor_class": None,
            "presynaptic_polarity": "unknown",
        },
        "qualification": {
            "structural_aggregate_only": True,
            "population_sizes_assigned": False,
            "atlas_region_registered": False,
            "cross_index_confirmed": False,
            "distance_adjusted_layer_excess_established": False,
            "independent_specimen_replication": False,
            "absence_in_zero_bins_established": False,
            "unlocalized_counts_assigned_to_bin": False,
            "activity_validation": False,
            "runtime_activated": False,
            "model_promotion": False,
        },
        "boundary": (
            "Counts are directed segmentation-pair observations and site-pair annotations, "
            "not individual synapses or population sizes. Zero bins are not anatomical absence. "
            "Self-bins do not imply neuronal self-loops, and opposite directions do not prove "
            "neuron-level reciprocity. Unknown-endpoint and excluded/cross-fold observations "
            "are not assigned to this bin."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--fold", required=True, choices=("A", "B"))
    parser.add_argument("--resolution", required=True, choices=("source", "schema"))
    parser.add_argument("--pre", required=True)
    parser.add_argument("--post", required=True)
    args = parser.parse_args()
    try:
        result = query_verified(args.repo_root, fold=args.fold, resolution=args.resolution,
                                pre_layer=args.pre, post_layer=args.post)
    except (quotient.Refusal, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
