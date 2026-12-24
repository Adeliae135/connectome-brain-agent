"""Read only published metadata for two human functional recording sources.

No NWB download, remote decoding, participant fields or raw signal access.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from data.empirical.human_patchseq.acquire import API, HUMAN_SPECIES_ID, _is_open, _read_json, _require
from data.empirical.human_patchseq.discover_000636 import UUID, SHA

SOURCES = (
    ("000055", "0.261123.1703", 55, 12, "naturalistic_ecog_pose"),
    ("000469", "0.240123.1806", 41, 21, "working_memory_single_units"),
)
LICENSE = "spdx:CC-BY-4.0"
SEED = "20261224-human-functional-source-metadata"
MAX_FULL_ASSET_BYTES = 120_000_000
MAX_FULL_TOTAL_BYTES = 240_000_000
MAX_PINS = 2


def select_assets(rows, dataset):
    _require(len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows})
             == len(rows), "duplicate inventory")
    groups = {}
    for r in rows:
        _require(type(r["size"]) is int and r["size"] > 0, "invalid asset size")
        if not r["path"].endswith(".nwb"):
            continue
        group = r["path"].split("/", 1)[0]
        _require(group.startswith("sub-") and "/" in r["path"], "unrecognized NWB path group")
        groups.setdefault(group, []).append(r)
    ranked = sorted(groups, key=lambda g: hashlib.sha256(f"{SEED}:{dataset}:{g}".encode()).hexdigest())
    smallest = {g: min(groups[g], key=lambda r: (r["size"], r["path"])) for g in ranked}
    chosen, used = [], set()
    full_total = 0
    for g in ranked:
        r = smallest[g]
        if r["size"] <= MAX_FULL_ASSET_BYTES and full_total + r["size"] <= MAX_FULL_TOTAL_BYTES:
            chosen.append((r, "bounded_full_file_candidate"))
            used.add(g)
            full_total += r["size"]
        if len(chosen) >= MAX_PINS:
            break
    for g in ranked:
        if len(chosen) >= MAX_PINS:
            break
        if g not in used:
            chosen.append((smallest[g], "range_only_candidate"))
            used.add(g)
    return chosen, len(groups), sum(r["size"] <= MAX_FULL_ASSET_BYTES for r in smallest.values())


def verify_pins(chosen):
    pins, ids, hashes = [], set(), set()
    for r, strategy in chosen:
        aid = r["asset_id"]
        _require(UUID.fullmatch(aid), "invalid asset identity")
        meta = _read_json(f"{API}/assets/{aid}/")
        digest = meta.get("digest", {}).get("dandi:sha2-256")
        _require(_is_open(meta) and meta.get("contentSize") == r["size"]
                 and meta.get("path") == r["path"] and meta.get("encodingFormat") == "application/x-nwb"
                 and isinstance(digest, str) and SHA.fullmatch(digest)
                 and aid not in ids and digest not in hashes, "asset metadata/digest mismatch or duplicate")
        ids.add(aid)
        hashes.add(digest)
        pins.append({"asset_id": aid, "bytes": r["size"], "sha256": digest, "candidate_access": strategy})
    return pins


def discover_source(spec):
    dataset, version, files, subjects, role = spec
    root = f"{API}/dandisets/{dataset}/versions/{version}"
    doi = f"10.48324/dandi.{dataset}/{version}"
    meta = _read_json(root + "/")
    _require(meta.get("identifier") == "DANDI:" + dataset and meta.get("version") == version
             and meta.get("doi") == doi and meta.get("publishedBy") and _is_open(meta)
             and meta.get("license") == [LICENSE], "published identity/access/license mismatch")
    summary = meta["assetsSummary"]
    _require({s.get("identifier") for s in summary["species"]} == {HUMAN_SPECIES_ID}
             and summary["numberOfFiles"] == files and summary["numberOfSubjects"] == subjects,
             "unexpected release inventory/species")
    listing = _read_json(root + "/assets/?page=1&page_size=100")
    rows = listing["results"]
    _require(listing.get("count") == len(rows) == files and listing.get("next") is None,
             "incomplete release inventory")
    chosen, groups, full_eligible = select_assets(rows, dataset)
    pins = verify_pins(chosen)
    nwb = [r for r in rows if r["path"].endswith(".nwb")]
    return {
        "dataset_id": dataset, "version": version, "doi": doi, "license": LICENSE,
        "role": role, "source_files": files, "source_subjects_reported": subjects,
        "source_total_bytes": sum(r["size"] for r in rows), "nwb_files": len(nwb),
        "nwb_smallest_bytes": min((r["size"] for r in nwb), default=None),
        "nwb_largest_bytes": max((r["size"] for r in nwb), default=None),
        "distinct_nwb_path_groups": groups,
        "bounded_full_file_eligible_groups": full_eligible,
        "pins": pins, "raw_bytes_downloaded": 0,
        "full_file_candidate_bytes": sum(p["bytes"] for p in pins
                                         if p["candidate_access"] == "bounded_full_file_candidate"),
        "status": "metadata_pins_ready" if pins else "no_eligible_nwb_metadata",
    }


def discover():
    return {
        "selection_seed": SEED, "max_full_asset_bytes": MAX_FULL_ASSET_BYTES,
        "max_full_total_bytes_per_source": MAX_FULL_TOTAL_BYTES,
        "max_pins_per_source": MAX_PINS, "raw_bytes_downloaded": 0,
        "sources": [discover_source(s) for s in SOURCES],
        "limitations": [
            "Metadata only; no consent inference, subject characteristics, raw recordings, behavior, or pose read.",
            "Separate human studies; not a common task or donor comparison.",
            "Range-only pins are not authorization for whole-file downloads; a separate byte-limited range reader is required.",
            "Provider SHA is metadata, not a verified file checksum until full bytes are checked.",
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
