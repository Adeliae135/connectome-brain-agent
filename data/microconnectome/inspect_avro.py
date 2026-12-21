"""Inspect Avro writer schemas and sample records before importing.

Usage:
    python -m data.microconnectome.inspect_avro PATH --samples 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .streaming import _avro_files


def inspect_avro(path: str | Path, samples_per_shard: int = 2) -> dict[str, Any]:
    if samples_per_shard < 0:
        raise ValueError("samples_per_shard must be non-negative")
    try:
        from fastavro import reader
    except ImportError as exc:
        raise RuntimeError("Avro inspection requires pip install fastavro") from exc

    shards = []
    schemas = {}
    for shard in _avro_files(path):
        with shard.open("rb") as handle:
            avro_reader = reader(handle)
            schema = avro_reader.writer_schema
            schema_key = json.dumps(schema, sort_keys=True, separators=(",", ":"))
            schemas.setdefault(schema_key, schema)
            samples = []
            for index, record in enumerate(avro_reader):
                if index < samples_per_shard:
                    samples.append(record)
                if index + 1 >= samples_per_shard:
                    break
            shards.append({
                "file": str(shard),
                "schema": schema,
                "top_level_fields": [field["name"] for field in schema.get("fields", [])],
                "sample_records": samples,
            })
    return {
        "shard_count": len(shards),
        "schema_variant_count": len(schemas),
        "schemas": list(schemas.values()),
        "shards": shards,
        "warning": (
            "Verify field paths and polarity semantics from this output. "
            "Do not infer polarity from a generic type/class field."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect Avro writer schemas and a few records without loading full shards."
    )
    parser.add_argument("path", help="One Avro file or a directory containing Avro shards")
    parser.add_argument("--samples", type=int, default=2,
                        help="Maximum sample records to read from each shard (default: 2)")
    args = parser.parse_args()
    print(json.dumps(inspect_avro(args.path, args.samples), indent=2, default=str))


if __name__ == "__main__":
    main()
