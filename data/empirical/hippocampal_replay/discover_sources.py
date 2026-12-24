"""Metadata-only bounded selection for rat dorsal CA1 replay recordings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.empirical.human_activity import discover_sources as shared
from data.empirical.human_activity import discover_sternberg_replication as sternberg
from data.empirical.human_patchseq.acquire import API, _is_open, _read_json, _require
from data.empirical.human_patchseq.discover_000636 import UUID, SHA
from data.empirical.human_patchseq.discover_future_human_cohort import validate_next

SOURCES = (
    ("000115", "0.210914.1732", 57, 4, "replay_control_cohort"),
    ("000629", "0.240627.0646", 114, 4, "replay_neurofeedback_cohort"),
)
RAT_SPECIES_ID = "http://purl.obolibrary.org/obo/NCBITaxon_10116"
SEED = "20261224-rat-ca1-replay-metadata"
MAX_ASSET = 120_000_000
MAX_TOTAL = 240_000_000
MAX_PINS = 2


def previous_assets():
    ids, hashes, _ = sternberg.previous_assets()
    manifest = json.loads(Path(sternberg.__file__).with_name("sternberg_replication_manifest.json").read_text(encoding="utf-8"))
    _require(manifest["dataset_id"] == "000469" and len(manifest["assets"]) == 2,
             "unexpected independent Sternberg cohort")
    for p in manifest["assets"]:
        aid, digest = p["asset_id"], p["sha256"]
        _require(UUID.fullmatch(aid) and SHA.fullmatch(digest)
                 and aid not in ids and digest not in hashes, "prior pin overlap")
        ids.add(aid)
        hashes.add(digest)
    _require(len(ids) == len(hashes) == 56, "prior pin scope changed")
    return ids, hashes


def rank_assets(rows, dataset, prior_ids):
    import hashlib

    _require(len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows}) == len(rows),
             "duplicate source inventory")
    groups = {}
    excluded = {r["path"].split("/", 1)[0] for r in rows if r["asset_id"] in prior_ids}
    for row in rows:
        _require(type(row["size"]) is int and row["size"] > 0 and UUID.fullmatch(row["asset_id"]),
                 "invalid size or identity")
        if not row["path"].endswith(".nwb"):
            continue
        group, sep, _ = row["path"].partition("/")
        _require(group.startswith("sub-") and sep, "unexpected NWB path group")
        if group not in excluded:
            groups.setdefault(group, []).append(row)
    ranking = sorted(groups, key=lambda g: hashlib.sha256(f"{SEED}:{dataset}:{g}".encode()).hexdigest())
    smallest = {g: min(groups[g], key=lambda r: (r["size"], r["path"])) for g in ranking}
    selected, used, full_bytes = [], set(), 0
    for group in ranking:
        r = smallest[group]
        if r["size"] <= MAX_ASSET and full_bytes + r["size"] <= MAX_TOTAL:
            selected.append((r, "bounded_full_file_candidate"))
            used.add(group)
            full_bytes += r["size"]
        if len(selected) == MAX_PINS:
            break
    for group in ranking:
        if len(selected) == MAX_PINS:
            break
        if group not in used:
            selected.append((smallest[group], "range_only_candidate"))
    return selected, len(groups), sum(r["size"] <= MAX_ASSET for r in smallest.values()), len(excluded)


def discover_source(spec, ids, hashes):
    dataset, version, files, subjects, role = spec
    root = f"{API}/dandisets/{dataset}/versions/{version}"
    doi = f"10.48324/dandi.{dataset}/{version}"
    meta = _read_json(root + "/")
    report = {"dataset_id": dataset, "version": version, "doi": doi, "role": role,
              "raw_bytes_downloaded": 0, "pins": []}
    if not (meta.get("identifier") == "DANDI:" + dataset and meta.get("version") == version
            and meta.get("doi") == doi and meta.get("publishedBy")
            and meta.get("license") == [shared.LICENSE] and _is_open(meta)):
        return {**report, "status": "release_identity_license_or_access_unverified"}
    summary = meta["assetsSummary"]
    if not ({x.get("identifier") for x in summary["species"]} == {RAT_SPECIES_ID}
            and summary["numberOfFiles"] == files and summary["numberOfSubjects"] == subjects):
        return {**report, "status": "release_inventory_or_species_unverified"}
    rows = []
    pages = (files + 99) // 100
    for n in range(1, pages+1):
        page = _read_json(root + f"/assets/?page={n}&page_size=100")
        _require(page.get("count") == files if n == 1 else page.get("count") in (None, files),
                 "release count differs")
        _require(len(page["results"]) == min(100, files-100*(n-1)), "incomplete inventory page")
        if n < pages:
            validate_next(page["next"], root, n+1)
        else:
            _require(page.get("next") is None, "uninspected inventory pages")
        rows.extend(page["results"])
    chosen, groups, eligible, excluded = rank_assets(rows, dataset, ids)
    candidates = shared.verify_pins(chosen)
    pins, overlaps = [], 0
    for pin in candidates:
        if pin["asset_id"] in ids or pin["sha256"] in hashes:
            overlaps += 1
            continue
        pins.append(pin)
        ids.add(pin["asset_id"])
        hashes.add(pin["sha256"])
    nwbs = [r for r in rows if r["path"].endswith(".nwb")]
    return {**report, "license": shared.LICENSE, "species": "Rattus norvegicus",
            "source_files": files, "source_subjects_reported": subjects,
            "source_total_bytes": sum(r["size"] for r in rows), "nwb_files": len(nwbs),
            "nwb_min_bytes": min((r["size"] for r in nwbs), default=None),
            "nwb_max_bytes": max((r["size"] for r in nwbs), default=None),
            "distinct_eligible_path_groups": groups, "excluded_prior_path_groups": excluded,
            "bounded_full_file_eligible_groups": eligible, "overlap_rejections": overlaps,
            "pins": pins, "full_file_candidate_bytes": sum(p["bytes"] for p in pins
                  if p["candidate_access"] == "bounded_full_file_candidate"),
            "status": "metadata_pins_ready" if pins else "no_eligible_verified_pins"}


def discover():
    ids, hashes = previous_assets()
    results = [discover_source(s, ids, hashes) for s in SOURCES]
    return {"selection_seed": SEED, "prior_excluded_pin_count": 56,
            "max_asset_bytes": MAX_ASSET, "max_total_bytes_per_source": MAX_TOTAL,
            "max_pins_per_source": MAX_PINS, "raw_bytes_downloaded": 0,
            "sources": results, "limitations": [
                "Rat dorsal CA1 release metadata, not human data or validated replay events.",
                "A source can remain unverified if its published license, access, species or inventory differs.",
                "Cohort labels from source release descriptions, not inferred causal effects.",
                "Range-only pins require a separately verified byte-limited reader; no full download.",
                "Metadata SHA is not verified file integrity. No behavioral or raw signal content read.",
            ]}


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
