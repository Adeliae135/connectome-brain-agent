"""Metadata-only independent human cortical long-square cohort (not L1)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

from .acquire import API, HUMAN_SPECIES_ID, _is_open, _read_json, _require
from .discover_000636 import UUID, SHA, previous_assets
from .discover_future_human_cohort import validate_next

DATASET = "000293"
VERSION = "0.220708.1652"
DOI = f"10.48324/dandi.{DATASET}/{VERSION}"
LICENSES = {"spdx:CC0-1.0", "spdx:CC-BY-4.0"}
SEED = "20261224-human-cortical-long-square-000293"
MAX_FILES = 300
MAX_ASSETS = 6
MAX_ASSET_BYTES = 30_000_000
MAX_TOTAL_BYTES = 60_000_000
EXTRA_PRIOR = ("000142_cohort.json", "l1_prospective_inward_cohort.json",
               "l1_dual_adaptation_cohort.json", "l1_count_distribution_cohort.json")


def prior_assets():
    ids, hashes = previous_assets()
    for filename in EXTRA_PRIOR:
        manifest = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
        for a in manifest["assets"]:
            aid, digest = a["asset_id"], a["sha256"]
            _require(UUID.fullmatch(aid) and SHA.fullmatch(digest) and aid not in ids
                     and digest not in hashes, "prior cohort duplicate or malformed")
            ids.add(aid)
            hashes.add(digest)
    _require(len(ids) == len(hashes) == 50, "prior raw human cohort scope differs")
    return ids, hashes


class InventoryMismatch(ValueError):
    def __init__(self, files, groups, species):
        super().__init__("release inventory/species mismatch")
        self.summary={"source_files_reported":files if type(files) is int else None,
                      "source_groups_reported":groups if type(groups) is int else None,
                      "species_entries":len(species) if isinstance(species,list) else None,
                      "exact_human_species_entries":sum(isinstance(s,dict) and s.get("identifier")==HUMAN_SPECIES_ID for s in species) if isinstance(species,list) else None,
                      "species_name_human_entries":sum(isinstance(s,dict) and s.get("name") in {"Homo sapiens", "Homo sapiens - Human"} for s in species) if isinstance(species,list) else None}


def release_inventory():
    root = f"{API}/dandisets/{DATASET}/versions/{VERSION}"
    meta = _read_json(root + "/")
    licenses = meta.get("license", [])
    _require(meta.get("identifier") == f"DANDI:{DATASET}" and meta.get("version") == VERSION
             and meta.get("doi") == DOI and meta.get("publishedBy") and _is_open(meta),
             "release identity/publication/access mismatch")
    _require(isinstance(licenses, list) and len(licenses) == 1 and licenses[0] in LICENSES,
             "release license not verified for research")
    summary = meta["assetsSummary"]
    files,groups,species=summary.get("numberOfFiles"),summary.get("numberOfSubjects"),summary.get("species")
    if not (type(files) is int and 3<=files<=MAX_FILES and type(groups) is int and 3<=groups<=files
            and isinstance(species,list) and all(isinstance(s,dict) for s in species)
            and {s.get("identifier") for s in species}=={HUMAN_SPECIES_ID}):
        raise InventoryMismatch(files,groups,species)
    rows = []
    for page in range(1, (files+99)//100+1):
        data = _read_json(root + f"/assets/?page={page}&page_size=100")
        _require(data.get("count") == files if page == 1 else data.get("count") in (None,files),
                 "release count mismatch")
        _require(len(data["results"]) == min(100,files-100*(page-1)), "incomplete asset page")
        if page < (files+99)//100:
            validate_next(data["next"], root, page+1)
        else:
            _require(data.get("next") is None, "extra asset page")
        rows.extend({"asset_id":r["asset_id"],"path":r["path"],"size":r["size"]} for r in data["results"])
    _require(len(rows) == len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows}) == files,
             "duplicate inventory")
    return licenses[0], groups, rows


def rank_assets(rows, excluded_ids):
    _require(len(rows) == len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows}),
             "duplicate inventory")
    # Do not export public grouping tokens; they do not establish donor identity.
    def group(r):
        g, sep, name = r["path"].partition("/")
        _require(g.startswith("sub-") and len(g)>4 and sep and name and "/" not in name,
                 "unexpected asset grouping")
        return g
    groups, excluded_groups = {}, set()
    for r in rows:
        if r["asset_id"] in excluded_ids and r["path"].endswith(".nwb"):
            excluded_groups.add(group(r))
    for r in rows:
        if not r["path"].endswith(".nwb") or type(r["size"]) is not int or not 0 < r["size"] <= MAX_ASSET_BYTES:
            continue
        _require(UUID.fullmatch(r["asset_id"]), "invalid asset identity")
        g = group(r)
        if g not in excluded_groups:
            groups.setdefault(g, []).append(r)
    chosen, total = [], 0
    for g in sorted(groups, key=lambda g: hashlib.sha256(f"{SEED}:{g}".encode()).hexdigest()):
        # Size is solely a bound; prefer smaller files to reduce transfer.
        r = min(groups[g], key=lambda r: (r["size"],r["path"]))
        if total+r["size"]<=MAX_TOTAL_BYTES:
            chosen.append(r)
            total += r["size"]
        if len(chosen)==MAX_ASSETS:
            break
    return chosen,len(groups),len(excluded_groups)


def discover():
    ids, hashes = prior_assets()
    base = {"dataset_id":DATASET,"version":VERSION,"doi":DOI,"selection_seed":SEED,
            "role":"metadata_only_non_l1_human_cortex","raw_bytes_downloaded":0,"model_promotion":False,
            "prior_human_raw_assets":len(ids),"max_assets":MAX_ASSETS,"max_asset_bytes":MAX_ASSET_BYTES,
            "max_total_bytes":MAX_TOTAL_BYTES}
    try:
        license_label,reported_groups,rows=release_inventory()
        chosen,eligible,excluded=rank_assets(rows,ids)
        pins,overlap= [],0
        for r in chosen:
            aid=r["asset_id"]
            meta=_read_json(f"{API}/assets/{aid}/")
            digest=meta.get("digest",{}).get("dandi:sha2-256")
            _require(_is_open(meta) and meta.get("path")==r["path"] and meta.get("contentSize")==r["size"]
                     and meta.get("encodingFormat")=="application/x-nwb"
                     and isinstance(digest,str) and SHA.fullmatch(digest),"asset identity/access/size/digest mismatch")
            if aid in ids or digest in hashes:
                overlap+=1
                continue
            pins.append({"asset_id":aid,"bytes":r["size"],"sha256":digest})
            ids.add(aid)
            hashes.add(digest)
        accepted=len(pins)>=3
        return {**base,"license":license_label,"source_files":len(rows),"source_groups_reported":reported_groups,
                "eligible_bounded_path_groups":eligible,"excluded_prior_path_groups":excluded,
                "ranked_candidates":len(chosen),"overlap_rejections":overlap,
                "verified_metadata_candidates":len(pins),"selected_groups":len(pins) if accepted else 0,
                "assets":pins if accepted else [],"planned_bytes":sum(a["bytes"] for a in pins) if accepted else 0,
                "status":"metadata_pins_ready" if accepted else "insufficient_disjoint_metadata",
                "limitations":["Source paper describes layers 2/3, 3c, 5, not L1; per-file layer unverified.",
                               "Protocol duration 600-1000 ms at study level; per-file waveform/units/QC not inspected.",
                               "No donor identity or cross-release donor-independence claim; no clinical/demographic metadata exported."]}
    except InventoryMismatch as e:
        return {**base,"status":"source_metadata_unavailable_or_unverified","failure_type":"InventoryMismatch",
                "failure_reason":str(e),"http_status":None,"release_summary":e.summary,
                "assets":[],"selected_groups":0,"planned_bytes":0}
    except (HTTPError,URLError,TimeoutError,ValueError,KeyError,TypeError) as e:
        # Fail closed, no partial pins or raw requests; avoid logging provider response bodies.
        return {**base,"status":"source_metadata_unavailable_or_unverified","failure_type":type(e).__name__,
                "http_status":getattr(e,"code",None),
                "failure_reason":str(e) if type(e) is ValueError and str(e) in {
                    "release identity/publication/access mismatch", "release license not verified for research",
                    "release inventory/species mismatch", "release count mismatch", "incomplete asset page",
                    "extra asset page", "duplicate inventory", "unexpected asset grouping",
                    "invalid asset identity", "asset identity/access/size/digest mismatch",
                    "unexpected asset pagination", "metadata response exceeds byte limit"} else None,
                "assets":[],"selected_groups":0,"planned_bytes":0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=discover()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
