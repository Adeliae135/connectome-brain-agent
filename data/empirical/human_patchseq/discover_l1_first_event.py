"""Metadata-only, unseen human L1 cohort for prospective first-spike forecasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .acquire import _require
from .discover_000142 import verify_pins
from .discover_cortical_long_square import prior_assets
from .discover_l1_count_distribution import prior_l1_assets
from .discover_l1_prospective import (
    DATASET, DOI, LICENSE, SOURCE_FILES, SOURCE_GROUPS, VERSION, path_group, release_inventory,
)

SEED = "20261226-human-l1-first-event-bracket-v1"
MAX_ASSETS = 6
MAX_ASSET_BYTES = 80_000_000
MAX_TOTAL_BYTES = 240_000_000


def prior_groups():
    old = prior_l1_assets()
    m = json.loads(Path(__file__).with_name("l1_count_distribution_cohort.json").read_text(encoding="utf-8"))
    _require(m["dataset_id"] == DATASET and m["version"] == VERSION and len(m["assets"]) == 6,
             "unexpected previous release")
    ids = old | {a["asset_id"] for a in m["assets"]}
    _require(len(ids) == 28, "prior L1 cohort scope differs")
    return ids


def rank(rows, exclude):
    byid = {r["asset_id"]: r for r in rows}
    _require(len(rows) == len(byid) == len({r["path"] for r in rows}), "duplicate inventory")
    _require(exclude <= set(byid), "missing prior release identity")
    excluded = {path_group(byid[i]["path"]) for i in exclude}
    _require(len(excluded) == len(exclude), "non-distinct prior source groups")
    groups = {}
    for r in rows:
        if not r["path"].endswith(".nwb") or type(r["size"]) is not int or not 0 < r["size"] <= MAX_ASSET_BYTES:
            continue
        g = path_group(r["path"])
        if g not in excluded:
            groups.setdefault(g, []).append(r)
    selected, size = [], 0
    for g in sorted(groups, key=lambda x:hashlib.sha256(f"{SEED}:{x}".encode()).hexdigest()):
        r = min(groups[g], key=lambda x:(-x["size"],x["path"]))
        if size+r["size"] <= MAX_TOTAL_BYTES:
            selected.append(r)
            size += r["size"]
        if len(selected) == MAX_ASSETS:
            break
    return selected, len(groups)


def discover():
    _, rows = release_inventory()  # existing immutable species/license/QC metadata contract
    prior_ids, prior_hashes = prior_assets()
    excluded = prior_groups()
    _require(len(prior_ids)==len(prior_hashes)==50 and excluded <= prior_ids,
             "prior human recording scope differs")
    _require(len({path_group(r["path"]) for r in rows})==SOURCE_GROUPS, "release grouping differs")
    ranked, eligible = rank(rows, excluded)
    # Reuse the previously verified public metadata reader; no NWB download.
    pins, overlaps = verify_pins(ranked, prior_ids, prior_hashes)
    _require(len(pins)+overlaps==len(ranked), "pin accounting differs")
    ready = len(pins)>=3
    return {"dataset_id":DATASET, "version":VERSION, "doi":DOI, "license":LICENSE,
            "selection_seed":SEED, "source_files":SOURCE_FILES, "source_groups":SOURCE_GROUPS,
            "excluded_prior_assets":50, "excluded_prior_path_groups":28,
            "eligible_unused_groups":eligible, "ranked":len(ranked), "overlap_rejections":overlaps,
            "verified_metadata":len(pins), "assets":pins if ready else [],
            "planned_bytes":sum(a["bytes"] for a in pins) if ready else 0,
            "raw_bytes_downloaded":0, "status":"metadata_pins_ready" if ready else "insufficient_disjoint_metadata",
            "scope":"Public metadata only; no trace, physiological fit, or donor independence claim."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("refuse overwrite")
    result = discover()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
