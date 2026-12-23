"""Metadata-only acute upper-layer human interneuron cohort selection.

No traces, donor attributes, or source table are saved in the report.
Exact author specimen/asset session join must be corroborated by DANDI
session metadata. A missing join is a selection limitation, not a model failure.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import build_opener, HTTPRedirectHandler

from .acquire import API, HUMAN_SPECIES_ID, _is_open, _read_json, _require, _safe_url
from .discover_future_human_cohort import validate_next, MAX_ASSET_BYTES, MAX_TOTAL_BYTES, MAX_ASSETS

DATASET = "000636"
VERSION = "0.241120.0510"
DOI = f"10.48324/dandi.{DATASET}/{VERSION}"
LICENSE = "spdx:CC-BY-4.0"
SEED = "20261223-human-acute-upper-layer-000636"
SOURCE_FILES = 706
SOURCE_SUBJECTS = 109
COMMIT = "5eb357a1cea246c7c847b5608a8fc7e87ea95b58"
BLOB = "92d1ec49b10b9e41ad21b34e01b0fda4f4eb2dfc"
TABLE_URL = f"https://raw.githubusercontent.com/AllenInstitute/human_patchseq_gaba/{COMMIT}/data/LeeDalley_manuscript_metadata.csv"
TABLE_LIMIT = 500_000
PATH = re.compile(r"sub-([0-9]+)/sub-\1_ses-([0-9]+)_icephys\.nwb")
UUID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
SHA = re.compile(r"[0-9a-f]{64}")
PRIOR = ("cohort.json", "independent_cohort.json", "additional_cohort.json",
         "l1_raw_cohort.json", "l1_voltage_cohort.json", "prospective_001625_cohort.json")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("unexpected author table redirect")


def read_table():
    with build_opener(NoRedirect()).open(_safe_url(TABLE_URL, {"raw.githubusercontent.com"}), timeout=60) as response:
        _require(response.geturl() == TABLE_URL, "unexpected author table URL")
        data = response.read(TABLE_LIMIT + 1)
    _require(len(data) <= TABLE_LIMIT, "author table exceeds bound")
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    _require(blob == BLOB, "author metadata Git blob differs")
    return parse_table(data)


def parse_table(data):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    needed = {"specimen_id", "condition", "Has_ephys", "Cortical_layer"}
    _require(needed <= set(reader.fieldnames or []), "author columns differ")
    labels, seen, count = {}, set(), 0
    for row in reader:
        count += 1
        sid = row["specimen_id"]
        if row["condition"] != "acute" or row["Has_ephys"] != "TRUE" or row["Cortical_layer"] not in {"1", "2", "2_3"}:
            continue
        _require(re.fullmatch(r"[0-9]+", sid) and sid not in seen, "ambiguous acute specimen")
        seen.add(sid)
        labels[sid] = row["Cortical_layer"]
    return labels, count


def match_rows(rows, labels):
    """Unique exact numeric session match, no fuzzy/clinical field joins."""
    matches, seen_sessions, unmatched_paths = [], Counter(), 0
    for r in rows:
        match = PATH.fullmatch(r["path"])
        if not match:
            unmatched_paths += 1
            continue
        group, specimen = match.groups()
        if specimen in labels:
            seen_sessions[specimen] += 1
            matches.append((r, group, specimen, labels[specimen]))
    ambiguous = sum(n > 1 for n in seen_sessions.values())
    return [x for x in matches if seen_sessions[x[2]] == 1], unmatched_paths, ambiguous


def rank_matches(matched):
    """L1 first, then L2/L2_3; seeded group order, largest bounded file."""
    groups = {}
    for r, group, specimen, layer in matched:
        size = r["size"]
        if type(size) is int and 0 < size <= MAX_ASSET_BYTES:
            groups.setdefault(group, []).append((r, group, specimen, layer))
    best = [min(v, key=lambda x: (x[3] != "1", -x[0]["size"], x[0]["path"])) for v in groups.values()]
    result, total = [], 0
    for x in sorted(best, key=lambda x: (x[3] != "1", hashlib.sha256(f"{SEED}:{x[1]}".encode()).hexdigest())):
        size = x[0]["size"]
        if total + size <= MAX_TOTAL_BYTES:
            result.append(x)
            total += size
        if len(result) == MAX_ASSETS:
            break
    return result


def corroborate(meta, row, specimen):
    _require(meta.get("path") == row["path"] and _is_open(meta)
             and meta.get("contentSize") == row["size"]
             and meta.get("encodingFormat") == "application/x-nwb", "asset path/size/access/format mismatch")
    digest = meta.get("digest", {}).get("dandi:sha2-256")
    _require(isinstance(digest, str) and SHA.fullmatch(digest), "asset digest missing")
    # Only explicitly typed Session identifier; no fuzzy string or subject join.
    sessions = [x for x in meta.get("wasGeneratedBy", []) if x.get("schemaKey") == "Session"]
    ids = [str(x.get("identifier")) for x in sessions if x.get("identifier") is not None]
    return digest, len(ids) == 1 and ids[0] == specimen


def previous_assets():
    hashes, ids = set(), set()
    for filename in PRIOR:
        data = json.loads(Path(__file__).with_name(filename).read_text(encoding="utf-8"))
        for a in data["assets"]:
            _require(UUID.fullmatch(a["asset_id"]) and SHA.fullmatch(a["sha256"]), "invalid prior source manifest")
            ids.add(a["asset_id"])
            hashes.add(a["sha256"])
    _require(len(ids) == len(hashes) == 29, "prior manifest scope differs")
    return ids, hashes


def discover():
    labels, count = read_table()
    layers = dict(Counter(labels.values()))
    _require(count == 778 and layers == {"1": 1, "2": 52}, "pinned author cohort counts differ")
    root = f"{API}/dandisets/{DATASET}/versions/{VERSION}"
    meta = _read_json(root + "/")
    _require(meta.get("identifier") == f"DANDI:{DATASET}" and meta.get("version") == VERSION
             and meta.get("doi") == DOI and meta.get("publishedBy") and _is_open(meta)
             and meta.get("license") == [LICENSE], "release identity/publication/access/license mismatch")
    summary = meta["assetsSummary"]
    _require(summary["numberOfFiles"] == SOURCE_FILES and summary["numberOfSubjects"] == SOURCE_SUBJECTS
             and {x.get("identifier") for x in summary["species"]} == {HUMAN_SPECIES_ID}, "source inventory/species mismatch")
    rows = []
    pages = (SOURCE_FILES + 99) // 100
    for i in range(1, pages + 1):
        page = _read_json(root + f"/assets/?page={i}&page_size=100")
        _require(page.get("count") == SOURCE_FILES if i == 1 else page.get("count") in (None, SOURCE_FILES), "release count differs")
        _require(len(page["results"]) == min(100, SOURCE_FILES - 100*(i-1)), "incomplete asset page")
        if i < pages:
            validate_next(page["next"], root, i+1)
        else:
            _require(page.get("next") is None, "extra asset pages")
        rows.extend(page["results"])
    _require(len({r["asset_id"] for r in rows}) == len({r["path"] for r in rows}) == SOURCE_FILES, "duplicate release inventory")
    matched, unmatched_paths, ambiguous = match_rows(rows, labels)
    selected = rank_matches(matched)
    prior_ids, prior_hashes = previous_assets()
    pins, reasons, schemas = [], Counter(), Counter()
    for r, group, specimen, layer in selected:
        aid = r["asset_id"]
        _require(UUID.fullmatch(aid), "invalid asset identity")
        am = _read_json(f"{API}/assets/{aid}/")
        # Aggregate metadata schema only, never source path or donor information.
        schemas.update(str(x.get("schemaKey", "missing")) for x in am.get("wasGeneratedBy", []))
        digest, confirmed = corroborate(am, r, specimen)
        if not confirmed:
            reasons["session_identifier_not_corroborated"] += 1
            continue
        if aid in prior_ids or digest in prior_hashes:
            reasons["overlap_with_prior_manifest"] += 1
            continue
        prior_ids.add(aid)
        prior_hashes.add(digest)
        pins.append({"asset_id": aid, "bytes": r["size"], "sha256": digest, "preparation": "acute", "cortical_layer": layer})
    return {
        "dataset_id": DATASET, "version": VERSION, "doi": DOI, "license": LICENSE,
        "author_commit": COMMIT, "author_blob": BLOB, "author_rows": count,
        "author_eligible_layers": layers, "source_files": SOURCE_FILES, "source_subject_groups": SOURCE_SUBJECTS,
        "path_pattern_unmatched": unmatched_paths, "ambiguous_session_matches": ambiguous,
        "unique_path_matches_by_layer": dict(Counter(x[3] for x in matched)),
        "bounded_ranked_candidates": len(selected), "candidate_generated_schema_counts": dict(schemas),
        "rejected_ranked_candidates": dict(reasons), "selected_groups": len(pins),
        "selected_layers": dict(Counter(x["cortical_layer"] for x in pins)),
        "selection_seed": SEED, "max_asset_bytes": MAX_ASSET_BYTES, "max_total_bytes": MAX_TOTAL_BYTES,
        "planned_bytes": sum(x["bytes"] for x in pins), "assets": pins,
        "status": "metadata_pins_ready" if len(pins) >= 3 else "insufficient_corroborated_metadata",
        "raw_bytes_downloaded": 0, "role": "metadata_only_before_trace_access",
        "limitations": ["Exact author specimen to unique path session and typed session identifier; mapping is not proof of donor independence.",
                        "Acute L1 priority; L2 and L2_3 stay separate. No physiological eligibility inferred.",
                        "No raw NWB, RNA, source table or donor attributes exported. No model integration."]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = discover()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
