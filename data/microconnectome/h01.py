"""Native adapter for the publicly released H01 C3 synapse Avro export.

The adapter is intentionally conservative:
- neuron IDs are read from the observed nested neuron_id fields;
- the source integer synapse type is retained as metadata, never treated as E/I;
- because the observed Avro schema has no top-level synapse identifier, a
  deterministic shard-relative record key is generated for provenance only.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from .pipeline import DatasetMetadata
from .streaming import _avro_files, _get_field, build_connectome_streaming


H01_SOURCE_URL = "https://h01-release.storage.googleapis.com/data.html"
H01_PRE_FIELD = "pre_synaptic_site.neuron_id"
H01_POST_FIELD = "post_synaptic_partner.neuron_id"
H01_METADATA = DatasetMetadata(
    dataset_id="h01-c3-human-cortex",
    species="human",
    modality="ssEM",
    scale="micro",
    source_url=H01_SOURCE_URL,
    license="verify-source-license",
    citation="H01 C3 public connectomics release; verify release-specific citation and license before redistribution.",
    subject_or_sample="H01 human temporal cortex, approximately 1 mm³ tissue sample",
    release="20210729",
    notes="Native H01 C3 synapse-object Avro adapter; source polarity is not inferred.",
)


def iter_h01_records(path: str | Path) -> Iterator[dict]:
    """Yield normalized records from all Avro shards without materializing them."""
    try:
        from fastavro import reader
    except ImportError as exc:
        raise RuntimeError("H01 Avro ingestion requires pip install fastavro") from exc

    root = Path(path)
    shards = _avro_files(root)
    for shard in shards:
        # Include the relative path so generated keys remain unique across shards.
        shard_key = shard.name if root.is_file() else shard.relative_to(root).as_posix()
        with shard.open("rb") as handle:
            for ordinal, source in enumerate(reader(handle), start=1):
                pre = _get_field(source, H01_PRE_FIELD)
                post = _get_field(source, H01_POST_FIELD)
                # Preserve incomplete annotations for the quality audit. Records
                # without both neuron IDs are excluded from the graph below, not
                # silently assigned synthetic neuron identities.
                location = source.get("location") or {}
                yield {
                    "_h01_synapse_key": f"{shard_key}:{ordinal}",
                    "pre_id": None if pre is None else str(pre),
                    "post_id": None if post is None else str(post),
                    "source_synapse_type": source.get("type"),
                    "source_confidence": source.get("confidence"),
                    "location_x": _get_field(location, "x"),
                    "location_y": _get_field(location, "y"),
                    "location_z": _get_field(location, "z"),
                    "pre_object_id": _get_field(source, "pre_synaptic_site.id"),
                    "post_object_id": _get_field(source, "post_synaptic_partner.id"),
                    "pre_class_label": _get_field(source, "pre_synaptic_site.class_label"),
                    "post_class_label": _get_field(source, "post_synaptic_partner.class_label"),
                    "pre_base_neuron_id": _get_field(source, "pre_synaptic_site.base_neuron_id"),
                    "post_base_neuron_id": _get_field(source, "post_synaptic_partner.base_neuron_id"),
                }


def build_h01_connectome(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    batch_size: int = 10000,
) -> dict:
    """Build the H01 SQLite graph plus a lossless, row-aligned annotation sidecar."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    annotation_path = out / "synapse_annotations.csv"
    fields = [
        "synapse_key", "pre_id", "post_id", "source_synapse_type",
        "source_confidence", "location_x", "location_y", "location_z",
        "pre_object_id", "post_object_id", "pre_class_label",
        "post_class_label", "pre_base_neuron_id", "post_base_neuron_id",
    ]

    def records_with_sidecar():
        with annotation_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in iter_h01_records(input_path):
                writer.writerow({
                    "synapse_key": record["_h01_synapse_key"],
                    **{field: record.get(field) for field in fields if field != "synapse_key"},
                })
                # Preserve every source annotation, but only graph records with
                # both neuron IDs can form a valid directed edge.
                if record.get("pre_id") is None or record.get("post_id") is None:
                    continue
                # The source type is deliberately not mapped to polarity.
                yield record

    manifest = build_connectome_streaming(
        records_with_sidecar(),
        H01_METADATA,
        out,
        pre_field="pre_id",
        post_field="post_id",
        synapse_id_field="_h01_synapse_key",
        input_path=input_path,
        batch_size=batch_size,
    )
    manifest["source_adapter"] = "h01_c3_avro_v1"
    manifest["source_semantics"] = {
        "pre_field": H01_PRE_FIELD,
        "post_field": H01_POST_FIELD,
        "synapse_key": "synthetic shard-relative record ordinal; not a source-provided synapse ID",
        "source_synapse_type": "preserved in synapse_annotations.csv; polarity meaning unverified",
        "source_confidence": "preserved as source annotation",
        "location": "preserved as source coordinate; no atlas transform applied",
    }
    manifest["files"] = [
        "connectome.sqlite", "nodes.csv", "edges.csv", "node_index.json",
        "synapse_annotations.csv", "manifest.json",
    ]
    (out / "manifest.json").write_text(
        __import__("json").dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
