"""Freeze independent bounded Sternberg metadata, without reading recordings."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from . import discover_sources as source
from data.empirical.human_patchseq.acquire import API, HUMAN_SPECIES_ID, _is_open, _read_json, _require
from data.empirical.human_patchseq.discover_000636 import UUID, SHA
from data.empirical.human_patchseq import discover_000142 as clamp

DATASET = "000469"
VERSION = "0.240123.1806"
DOI = f"10.48324/dandi.{DATASET}/{VERSION}"
SEED = "20261224-sternberg-local-history-independent"
MAX_ASSET = 120_000_000
MAX_TOTAL = 240_000_000
MAX_PINS = 2
SOURCE_FILES = 41
SOURCE_GROUPS = 21
SOURCE_BYTES = 9_788_560_252


def previous_assets():
    ids, hashes = clamp.previous_assets()
    cohort = json.loads(Path(clamp.__file__).with_name("000142_cohort.json").read_text(encoding="utf-8"))
    _require(cohort["dataset_id"] == "000142" and len(cohort["assets"]) == 5, "unexpected clamp cohort")
    prior = json.loads(Path(__file__).with_name("functional_source_manifest.json").read_text(encoding="utf-8"))
    _require(len(prior["sources"]) == 2, "unexpected functional sources")
    old = next(s for s in prior["sources"] if s["dataset_id"] == DATASET)
    _require(old["version"] == VERSION and len(old["pins"]) == 2, "unexpected prior Sternberg pins")
    all_pins = cohort["assets"] + [p for s in prior["sources"] for p in s["pins"]]
    for pin in all_pins:
        aid, digest = pin["asset_id"], pin["sha256"]
        _require(UUID.fullmatch(aid) and SHA.fullmatch(digest)
                 and aid not in ids and digest not in hashes, "duplicate or invalid prior pin")
        ids.add(aid)
        hashes.add(digest)
    _require(len(ids) == len(hashes) == 54, "unexpected exclusion scope")
    return ids, hashes, old["pins"]


def release_inventory():
    root = f"{API}/dandisets/{DATASET}/versions/{VERSION}"
    meta = _read_json(root + "/")
    _require(meta.get("identifier") == f"DANDI:{DATASET}" and meta.get("version") == VERSION
             and meta.get("doi") == DOI and meta.get("publishedBy") and _is_open(meta)
             and meta.get("license") == [source.LICENSE], "published release/access/license mismatch")
    summary = meta["assetsSummary"]
    _require({x.get("identifier") for x in summary["species"]} == {HUMAN_SPECIES_ID}
             and summary["numberOfFiles"] == SOURCE_FILES
             and summary["numberOfSubjects"] == SOURCE_GROUPS, "release summary mismatch")
    listing = _read_json(root + "/assets/?page=1&page_size=100")
    rows = listing["results"]
    _require(listing.get("count") == len(rows) == SOURCE_FILES and listing.get("next") is None,
             "incomplete published inventory")
    _require(sum(r["size"] for r in rows) == SOURCE_BYTES, "release byte inventory changed")
    return rows


def path_group(path):
    group, sep, _ = path.partition("/")
    _require(sep and group.startswith("sub-") and path.endswith(".nwb"), "invalid source path group")
    return group


def task(path):
    match = re.search(r"(?:^|[_/.-])ses-([12])(?:[_/.-]|$)", path)
    return {"1": "screening", "2": "sternberg"}.get(match.group(1), "unknown") if match else "unknown"


def rank_assets(rows, prior_ids, old_ids):
    _require(len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows}) == len(rows),
             "duplicate source inventory")
    by_id = {r["asset_id"]: r for r in rows}
    _require(len(old_ids) == 2 and old_ids <= prior_ids and old_ids <= by_id.keys()
             and all(task(by_id[aid]["path"]) == "sternberg" for aid in old_ids), "prior task pins missing")
    excluded = {path_group(r["path"]) for r in rows if r["asset_id"] in prior_ids}
    _require(len({path_group(by_id[aid]["path"]) for aid in old_ids}) == 2, "prior groups not distinct")
    groups = {}
    for row in rows:
        group = path_group(row["path"])
        _require(type(row["size"]) is int and row["size"] > 0 and UUID.fullmatch(row["asset_id"]),
                 "invalid size or asset identity")
        if group not in excluded and task(row["path"]) == "sternberg" and row["size"] <= MAX_ASSET:
            groups.setdefault(group, []).append(row)
    selected, total = [], 0
    for group in sorted(groups, key=lambda g: hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest()):
        row = min(groups[group], key=lambda r: (r["size"], r["path"]))
        if total + row["size"] <= MAX_TOTAL:
            selected.append(row)
            total += row["size"]
        if len(selected) == MAX_PINS:
            break
    return selected, len(groups), len(excluded)


def discover():
    ids, hashes, old = previous_assets()
    rows = release_inventory()
    _require(len({path_group(r["path"]) for r in rows}) == SOURCE_GROUPS, "path group count changed")
    old_ids = {p["asset_id"] for p in old}
    old_rows = [r for r in rows if r["asset_id"] in old_ids]
    verified_old = source.verify_pins([(r, "bounded_full_file_candidate") for r in old_rows])
    _require({p["asset_id"]: p for p in verified_old} == {p["asset_id"]: p for p in old},
             "prior metadata pins not reproduced")
    selected, eligible, excluded = rank_assets(rows, ids, old_ids)
    candidates = source.verify_pins([(r, "bounded_full_file_candidate") for r in selected])
    pins, overlaps = [], 0
    for pin in candidates:
        if pin["asset_id"] in ids or pin["sha256"] in hashes:
            overlaps += 1
            continue
        pins.append(pin)
        ids.add(pin["asset_id"])
        hashes.add(pin["sha256"])
    return {
        "dataset_id": DATASET, "version": VERSION, "doi": DOI, "license": source.LICENSE,
        "selection_seed": SEED, "source_files": SOURCE_FILES, "source_bytes": SOURCE_BYTES,
        "source_path_groups": SOURCE_GROUPS, "excluded_prior_pin_count": 54,
        "excluded_path_groups": excluded, "eligible_independent_sternberg_groups": eligible,
        "ranked_candidates": len(selected), "overlap_rejections": overlaps,
        "max_asset_bytes": MAX_ASSET, "max_total_bytes": MAX_TOTAL, "max_pins": MAX_PINS,
        "assets": pins, "planned_bytes": sum(p["bytes"] for p in pins), "raw_bytes_downloaded": 0,
        "status": "metadata_pins_ready" if len(pins) == MAX_PINS else "insufficient_independent_metadata",
        "limitations": [
            "Session type inferred from published author naming; verify task-specific neural fields before evaluation.",
            "Distinct source path groups, not a cross-study donor census. No subject paths or demographics output.",
            "Selection fixed before raw access; no replacement for low quality or poor scores.",
            "No whole-file access at this stage; metadata SHA is not byte verification.",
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
