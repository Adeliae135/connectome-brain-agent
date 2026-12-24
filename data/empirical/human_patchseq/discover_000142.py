"""Metadata-only prospective human Patch-seq DANDI 000142 cohort.

Pin the published release and select bounded distinct path groups before
any raw NWB access. Report only asset IDs, sizes and SHA-256 digests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .acquire import API, HUMAN_SPECIES_ID, _is_open, _read_json, _require
from .discover_000636 import UUID, SHA
from .discover_future_human_cohort import (
    MAX_ASSET_BYTES, MAX_TOTAL_BYTES, MAX_ASSETS, validate_next,
)
from .discover_l1_count_distribution import previous_assets as preceding_assets

DATASET = "000142"
VERSION = "0.211007.1926"
DOI = f"10.48324/dandi.{DATASET}/{VERSION}"
LICENSE = "spdx:CC-BY-4.0"
SEED = "20261224-human-patchseq-000142-prospective"
SOURCE_FILES = 717
SOURCE_SUBJECTS = 68


def previous_assets():
    ids, hashes = preceding_assets()
    manifest = json.loads(Path(__file__).with_name(
        "l1_count_distribution_cohort.json"
    ).read_text(encoding="utf-8"))
    _require(manifest["dataset_id"] == "000630"
             and manifest["version"] == "0.230915.2257"
             and len(manifest["assets"]) == 6, "previous cohort scope changed")
    for a in manifest["assets"]:
        aid, digest = a["asset_id"], a["sha256"]
        _require(UUID.fullmatch(aid) and SHA.fullmatch(digest)
                 and aid not in ids and digest not in hashes, "invalid prior source pin")
        ids.add(aid)
        hashes.add(digest)
    _require(len(ids) == len(hashes) == 45, "prior asset scope changed")
    return ids, hashes


def release_inventory():
    root = f"{API}/dandisets/{DATASET}/versions/{VERSION}"
    meta = _read_json(root + "/")
    _require(meta.get("identifier") == "DANDI:" + DATASET
             and meta.get("version") == VERSION and meta.get("doi") == DOI
             and meta.get("publishedBy") and _is_open(meta)
             and meta.get("license") == [LICENSE], "release identity/access/license mismatch")
    summary = meta["assetsSummary"]
    _require({x.get("identifier") for x in summary["species"]} == {HUMAN_SPECIES_ID}
             and summary["numberOfFiles"] == SOURCE_FILES
             and summary["numberOfSubjects"] == SOURCE_SUBJECTS, "unexpected release summary")
    rows = []
    pages = (SOURCE_FILES + 99) // 100
    for n in range(1, pages + 1):
        page = _read_json(root + f"/assets/?page={n}&page_size=100")
        _require(page.get("count") == SOURCE_FILES if n == 1 else
                 page.get("count") in (None, SOURCE_FILES), "release count differs")
        _require(len(page["results"]) == min(100, SOURCE_FILES - 100 * (n - 1)),
                 "incomplete asset inventory")
        if n < pages:
            validate_next(page["next"], root, n + 1)
        else:
            _require(page.get("next") is None, "uninspected pages")
        rows.extend(page["results"])
    _require(len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows})
             == len(rows) == SOURCE_FILES, "duplicate release inventory")
    return rows


def rank_assets(rows, excluded_ids):
    _require(len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows})
             == len(rows), "duplicate inventory")
    groups = {}
    excluded_groups = {r["path"].split("/", 1)[0] for r in rows
                       if r["asset_id"] in excluded_ids}
    for r in rows:
        path, size = r["path"], r["size"]
        if not path.endswith(".nwb") or type(size) is not int or not 0 < size <= MAX_ASSET_BYTES:
            continue
        group = path.split("/", 1)[0]
        _require(group.startswith("sub-") and "/" in path, "invalid subject path")
        if group not in excluded_groups:
            groups.setdefault(group, []).append(r)
    selected, total = [], 0
    for group in sorted(groups, key=lambda g: hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest()):
        row = min(groups[group], key=lambda r: (-r["size"], r["path"]))
        if total + row["size"] <= MAX_TOTAL_BYTES:
            selected.append(row)
            total += row["size"]
        if len(selected) == MAX_ASSETS:
            break
    return selected, len(groups), len(excluded_groups)


def verify_pins(rows, prior_ids, prior_hashes):
    ids, hashes = set(prior_ids), set(prior_hashes)
    pins, overlaps = [], 0
    for row in rows:
        aid = row["asset_id"]
        _require(UUID.fullmatch(aid), "invalid selected asset ID")
        meta = _read_json(f"{API}/assets/{aid}/")
        digest = meta.get("digest", {}).get("dandi:sha2-256")
        _require(_is_open(meta) and meta.get("path") == row["path"]
                 and meta.get("contentSize") == row["size"]
                 and meta.get("encodingFormat") == "application/x-nwb"
                 and isinstance(digest, str) and SHA.fullmatch(digest),
                 "selected asset metadata/digest mismatch")
        if aid in ids or digest in hashes:
            overlaps += 1
            continue
        pins.append({"asset_id": aid, "bytes": row["size"], "sha256": digest})
        ids.add(aid)
        hashes.add(digest)
    return pins, overlaps


def discover():
    rows = release_inventory()
    ids, hashes = previous_assets()
    selected, eligible, excluded = rank_assets(rows, ids)
    pins, overlaps = verify_pins(selected, ids, hashes)
    return {
        "dataset_id": DATASET, "version": VERSION, "doi": DOI, "license": LICENSE,
        "selection_seed": SEED, "source_files": SOURCE_FILES,
        "source_subjects_reported": SOURCE_SUBJECTS,
        "eligible_bounded_path_groups": eligible, "excluded_id_matched_path_groups": excluded,
        "excluded_prior_assets_across_releases": len(ids),
        "ranked_candidates": len(selected), "overlap_rejections": overlaps,
        "selected_groups": len(pins), "max_asset_bytes": MAX_ASSET_BYTES,
        "max_total_bytes": MAX_TOTAL_BYTES, "planned_bytes": sum(a["bytes"] for a in pins),
        "assets": pins, "raw_bytes_downloaded": 0,
        "status": "metadata_pins_ready" if len(pins) >= 3 else "insufficient_disjoint_metadata",
        "role": "metadata_only_before_trace_access",
        "limitations": [
            "Distinct source path groups, not proof of distinct cross-release donors.",
            "No waveforms inspected; file size is only a selection proxy.",
            "No clinical, demographic, sequence, or raw signal content in this report.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = discover()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
