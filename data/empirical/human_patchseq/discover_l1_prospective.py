"""Predeclare unused DANDI 000630 path groups without reading any NWB."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .acquire import API, HUMAN_SPECIES_ID, _is_open, _read_json, _require
from .discover_future_human_cohort import MAX_ASSET_BYTES, MAX_TOTAL_BYTES, MAX_ASSETS, validate_next
from .discover_000636 import UUID, SHA, previous_assets

DATASET = "000630"
VERSION = "0.230915.2257"
DOI = f"10.48324/dandi.{DATASET}/{VERSION}"
LICENSE = "spdx:CC-BY-4.0"
SEED = "20261223-human-l1-000630-prospective-inward-unseen"
SOURCE_FILES = 210
SOURCE_GROUPS = 53
EXCLUDED_COHORTS = ("l1_raw_cohort.json", "l1_voltage_cohort.json")


def prior_l1_assets():
    ids = set()
    for filename in EXCLUDED_COHORTS:
        c = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
        _require(c["dataset_id"] == DATASET and c["version"] == VERSION and len(c["assets"]) == 6,
                 "prior L1 release mismatch")
        for a in c["assets"]:
            _require(UUID.fullmatch(a["asset_id"]) and a["asset_id"] not in ids, "invalid/duplicate L1 prior asset")
            ids.add(a["asset_id"])
    return ids


def path_group(path):
    group, sep, leaf = path.partition("/")
    _require(group.startswith("sub-") and len(group) > 4 and sep and leaf, "invalid source path group")
    return group


def rank_assets(rows, excluded_ids):
    by_id = {r["asset_id"]: r for r in rows}
    _require(len(by_id) == len(rows) and len({r["path"] for r in rows}) == len(rows), "duplicate inventory")
    _require(excluded_ids <= by_id.keys(), "prior L1 asset missing from release")
    excluded = {path_group(by_id[aid]["path"]) for aid in excluded_ids}
    _require(len(excluded) == len(excluded_ids), "prior L1 path groups not distinct")
    groups = {}
    for r in rows:
        if not r["path"].endswith(".nwb") or type(r["size"]) is not int or not 0 < r["size"] <= MAX_ASSET_BYTES:
            continue
        g = path_group(r["path"])
        if g not in excluded:
            groups.setdefault(g, []).append(r)
    total, result = 0, []
    for group in sorted(groups, key=lambda g: hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest()):
        r = min(groups[group], key=lambda x: (-x["size"], x["path"]))
        if total + r["size"] <= MAX_TOTAL_BYTES:
            total += r["size"]
            result.append(r)
        if len(result) == MAX_ASSETS:
            break
    return result, len(excluded), len(groups)


def release_inventory():
    root = f"{API}/dandisets/{DATASET}/versions/{VERSION}"
    version = _read_json(root + "/")
    _require(version.get("identifier") == f"DANDI:{DATASET}" and version.get("version") == VERSION
             and version.get("doi") == DOI and version.get("publishedBy") and _is_open(version)
             and version.get("license") == [LICENSE], "release identity/access/license mismatch")
    summary = version["assetsSummary"]
    _require(summary["numberOfFiles"] == SOURCE_FILES and summary["numberOfSubjects"] == SOURCE_GROUPS
             and {s.get("identifier") for s in summary["species"]} == {HUMAN_SPECIES_ID}, "release inventory/species mismatch")
    rows = []
    for page, count in ((1,100),(2,100),(3,10)):
        data = _read_json(root+f"/assets/?page={page}&page_size=100")
        _require(data.get("count") == SOURCE_FILES if page == 1 else data.get("count") in (None, SOURCE_FILES),
                 "release count differs")
        _require(len(data["results"]) == count, "incomplete asset page")
        if page < 3:
            validate_next(data["next"], root, page+1)
        else:
            _require(data.get("next") is None, "extra asset pages")
        rows.extend(data["results"])
    _require(len(rows) == len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows}) == SOURCE_FILES,
             "duplicate source inventory")
    return version, rows


def discover():
    _, rows = release_inventory()
    prior_ids, prior_hashes = previous_assets()
    excluded = prior_l1_assets()
    _require(len(excluded) == 12 and excluded <= prior_ids, "prior exclusion scope differs")
    selected, excluded_count, eligible_groups = rank_assets(rows, excluded)
    pins, overlap = [], 0
    for r in selected:
        aid = r["asset_id"]
        _require(UUID.fullmatch(aid), "invalid selected asset")
        meta = _read_json(f"{API}/assets/{aid}/")
        digest = meta.get("digest", {}).get("dandi:sha2-256")
        _require(_is_open(meta) and meta.get("path") == r["path"] and meta.get("contentSize") == r["size"]
                 and meta.get("encodingFormat") == "application/x-nwb"
                 and isinstance(digest, str) and SHA.fullmatch(digest), "provider metadata/digest mismatch")
        if aid in prior_ids or digest in prior_hashes:
            overlap += 1
            continue
        pins.append({"asset_id": aid, "bytes": r["size"], "sha256": digest})
        prior_ids.add(aid)
        prior_hashes.add(digest)
    _require(len(pins)+overlap == len(selected), "overlap accounting mismatch")
    return {"dataset_id": DATASET, "version": VERSION, "doi": DOI, "license": LICENSE,
            "selection_seed": SEED, "source_files": SOURCE_FILES, "source_subject_groups": SOURCE_GROUPS,
            "excluded_prior_cohorts": list(EXCLUDED_COHORTS), "excluded_prior_path_groups": excluded_count,
            "excluded_prior_assets_across_releases": 29, "eligible_unused_bounded_path_groups": eligible_groups,
            "ranked_candidates": len(selected), "overlap_rejections": overlap, "selected_groups": len(pins),
            "max_asset_bytes": MAX_ASSET_BYTES, "max_total_bytes": MAX_TOTAL_BYTES,
            "planned_bytes": sum(a["bytes"] for a in pins), "assets": pins,
            "status": "metadata_pins_ready" if len(pins) >= 3 else "insufficient_disjoint_metadata",
            "raw_bytes_downloaded": 0, "role": "metadata_only_before_trace_access",
            "limitations": ["Distinct path groups from both prior 000630 cohorts; no cross-release donor identity claim.",
                            "Size proxy only; positive and negative waveform eligibility untested.",
                            "No raw data, private subject data, fitted parameters or model promotion."]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = discover()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
