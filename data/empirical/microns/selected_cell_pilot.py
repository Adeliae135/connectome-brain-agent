"""Bounded MICrONS CAVE connectivity pilot for explicitly selected root IDs.

This tool queries only the supplied cells. It never downloads EM imagery,
segmentation volumes, meshes, or the global synapse table.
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
MAX_ALLOWED_ROOT_IDS = 10
MAX_ALLOWED_ROWS_PER_DIRECTION = 100_000


def parse_root_ids(raw: str, max_ids: int) -> list[int]:
    values: list[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if not item.isdigit():
            raise ValueError(f"Invalid root ID: {item!r}")
        value = int(item)
        if value <= 0:
            raise ValueError("Root IDs must be positive integers.")
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("At least one explicit --root-ids value is required.")
    if len(values) > max_ids:
        raise ValueError(f"{len(values)} root IDs exceeds the configured cap ({max_ids}).")
    return values


def dataframe_records(frame: Any) -> list[dict[str, Any]]:
    # pandas nullable values and numpy scalars are normalized for JSON.
    clean = frame.astype(object).where(frame.notna(), None)
    return json.loads(clean.to_json(orient="records", date_format="iso"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_pilot(root_ids: list[int], output_dir: Path, version: int,
              max_rows_per_direction: int) -> dict[str, Any]:
    token = os.environ.get("CAVE_TOKEN", "").strip()
    if not token:
        raise RuntimeError("CAVE_TOKEN is required; create a CAVE token and provide it as an environment secret.")

    from caveclient import CAVEclient

    client = CAVEclient(DATASTACK, auth_token=token)
    available = sorted(int(v) for v in client.materialize.get_versions())
    if version not in available:
        raise ValueError(f"Materialization version {version} unavailable; available versions: {available}")
    client.version = version

    output_dir.mkdir(parents=True, exist_ok=True)
    combined = []
    per_cell = []
    for root_id in root_ids:
        incoming = client.materialize.synapse_query(post_ids=root_id, remove_autapses=True)
        outgoing = client.materialize.synapse_query(pre_ids=root_id, remove_autapses=True)

        if len(incoming) > max_rows_per_direction or len(outgoing) > max_rows_per_direction:
            raise RuntimeError(
                f"Root {root_id} exceeds row cap: incoming={len(incoming)}, "
                f"outgoing={len(outgoing)}, cap={max_rows_per_direction}. "
                "No truncated result was written; narrow the pilot."
            )

        incoming = incoming.copy()
        incoming["query_root_id"] = str(root_id)
        incoming["query_direction"] = "incoming"
        outgoing = outgoing.copy()
        outgoing["query_root_id"] = str(root_id)
        outgoing["query_direction"] = "outgoing"
        combined.extend([incoming, outgoing])
        per_cell.append({
            "root_id": str(root_id),
            "incoming_synapse_rows": int(len(incoming)),
            "outgoing_synapse_rows": int(len(outgoing)),
        })

    import pandas as pd

    frames = [frame for frame in combined if len(frame)]
    if frames:
        all_synapses = pd.concat(frames, ignore_index=True)
        # A synapse can be returned as incoming for one selected cell and
        # outgoing for another. Preserve query provenance but deduplicate the
        # biological synapse row by its stable annotation ID.
        all_synapses = all_synapses.drop_duplicates(
            subset=["id", "query_root_id", "query_direction"], keep="first"
        )
    else:
        all_synapses = pd.DataFrame()

    csv_path = output_dir / "microns-selected-cell-synapses.csv"
    all_synapses.to_csv(csv_path, index=False)

    timestamp = datetime.now(timezone.utc).isoformat()
    manifest = {
        "dataset": "MICrONS minnie65_public",
        "datastack": DATASTACK,
        "materialization_version": version,
        "materialization_timestamp": str(client.materialize.get_timestamp(version)),
        "queried_at_utc": timestamp,
        "query_scope": "explicit_root_ids_only",
        "root_ids": [str(value) for value in root_ids],
        "per_cell": per_cell,
        "synapse_rows_written": int(len(all_synapses)),
        "max_rows_per_direction": max_rows_per_direction,
        "output": {
            "file": csv_path.name,
            "bytes": csv_path.stat().st_size,
            "sha256": sha256_file(csv_path),
        },
        "data_governance": {
            "em_imagery_downloaded": False,
            "segmentation_volume_downloaded": False,
            "global_synapse_table_downloaded": False,
            "only_selected_cell_synapses_queried": True,
            "token_written_to_output": False,
        },
        "limitations": [
            "This is a selected-cell connectivity sample, not a representative connectome.",
            "Root IDs are materialization-version-specific and may change after proofreading.",
            "Synapse annotations and proofreading state are versioned; preserve this manifest.",
            "Functional correspondence is not inferred from root IDs unless an explicit cross-reference is separately validated.",
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-ids", required=True,
                        help="Comma-separated, explicitly selected MICrONS pt_root_id values.")
    parser.add_argument("--version", type=int, default=DEFAULT_VERSION)
    parser.add_argument("--max-root-ids", type=int, default=5)
    parser.add_argument("--max-rows-per-direction", type=int, default=20_000)
    parser.add_argument("--output-dir", type=Path, default=Path("microns-pilot"))
    args = parser.parse_args()
    if not 1 <= args.max_root_ids <= MAX_ALLOWED_ROOT_IDS:
        parser.error(f"--max-root-ids must be between 1 and {MAX_ALLOWED_ROOT_IDS}")
    if not 1 <= args.max_rows_per_direction <= MAX_ALLOWED_ROWS_PER_DIRECTION:
        parser.error(f"--max-rows-per-direction must be between 1 and {MAX_ALLOWED_ROWS_PER_DIRECTION}")
    try:
        root_ids = parse_root_ids(args.root_ids, args.max_root_ids)
        report = run_pilot(root_ids, args.output_dir, args.version, args.max_rows_per_direction)
    except Exception as exc:
        parser.exit(2, f"MICrONS pilot failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
