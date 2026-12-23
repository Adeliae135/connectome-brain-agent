"""Prospective count-distribution metadata selection; no waveform access."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .acquire import API, _is_open, _read_json, _require
from .discover_future_human_cohort import MAX_ASSET_BYTES, MAX_TOTAL_BYTES, MAX_ASSETS
from .discover_000636 import UUID, SHA
from .discover_l1_dual_adaptation import previous_assets as original_previous_assets
from .discover_l1_prospective import release_inventory, path_group

DATASET = "000630"
VERSION = "0.230915.2257"
DOI = f"10.48324/dandi.{DATASET}/{VERSION}"
LICENSE = "spdx:CC-BY-4.0"
SEED = "20261223-human-l1-000630-count-distribution-unseen"
SOURCE_FILES = 210
SOURCE_GROUPS = 53
EXCLUDED_COHORTS = ("l1_raw_cohort.json", "l1_voltage_cohort.json", "l1_prospective_inward_cohort.json", "l1_dual_adaptation_cohort.json")


def prior_l1_assets():
    ids = set()
    for filename,count in zip(EXCLUDED_COHORTS,(6,6,5,5)):
        c = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
        _require(c["dataset_id"] == DATASET and c["version"] == VERSION and len(c["assets"]) == count,
                 "prior L1 release mismatch")
        for a in c["assets"]:
            _require(UUID.fullmatch(a["asset_id"]) and a["asset_id"] not in ids, "invalid/duplicate L1 prior asset")
            ids.add(a["asset_id"])
    return ids


def previous_assets():
    ids,hashes=original_previous_assets()
    last=json.loads(Path(__file__).with_name(EXCLUDED_COHORTS[-1]).read_text(encoding="utf-8"))
    for a in last["assets"]:
        _require(UUID.fullmatch(a["asset_id"]) and SHA.fullmatch(a["sha256"])
                 and a["asset_id"] not in ids and a["sha256"] not in hashes,"prior source pin overlap")
        ids.add(a["asset_id"]);hashes.add(a["sha256"])
    _require(len(ids)==len(hashes)==39,"prior source scope differs")
    return ids,hashes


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


def discover():
    _, rows = release_inventory()
    prior_ids, prior_hashes = previous_assets()
    excluded = prior_l1_assets()
    _require(len(excluded) == 22 and excluded <= prior_ids, "prior exclusion scope differs")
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
            "excluded_prior_assets_across_releases": 39, "eligible_unused_bounded_path_groups": eligible_groups,
            "ranked_candidates": len(selected), "overlap_rejections": overlap, "selected_groups": len(pins),
            "max_asset_bytes": MAX_ASSET_BYTES, "max_total_bytes": MAX_TOTAL_BYTES,
            "planned_bytes": sum(a["bytes"] for a in pins), "assets": pins,
            "status": "metadata_pins_ready" if len(pins) >= 3 else "insufficient_disjoint_metadata",
            "raw_bytes_downloaded": 0, "role": "metadata_only_before_trace_access",
            "limitations": ["Distinct path groups from all four prior 000630 cohorts; no cross-release donor identity claim.",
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
