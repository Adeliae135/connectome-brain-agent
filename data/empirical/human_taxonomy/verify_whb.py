"""Verify the Allen WHB taxonomy for noncommercial research only.

Use only four explicitly pinned cluster-level CSVs. Do not download expression
matrices, donor records, or the unrelated MapMyCells files. Report aggregates;
never embed the source taxonomy in the model or public artifact.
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

BASE = "https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com/"
RELEASE = "20261201"
TAXONOMY_VERSION = "20240330"
PINS = Path(__file__).with_name("whb_pins.json")
LEVELS = ("supercluster", "cluster", "subcluster", "neurotransmitter")
EXPECTED_COUNTS = dict(zip(LEVELS, (31, 461, 3313, 20)))
NAMES = ("cluster", "cluster_annotation_term", "cluster_annotation_term_set",
         "cluster_to_cluster_annotation_membership")
MAX_TOTAL_BYTES = 2_000_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("unexpected redirect from pinned dataset source")


def fetch(relative_path, size):
    require(relative_path == f"releases/{RELEASE}/manifest.json" or
            relative_path in {f"metadata/WHB-taxonomy/{TAXONOMY_VERSION}/{n}.csv" for n in NAMES},
            "unsupported source path")
    require(type(size) is int and 0 < size <= MAX_TOTAL_BYTES, "invalid download bound")
    url = BASE + relative_path
    with build_opener(NoRedirect()).open(url, timeout=60) as response:
        require(response.geturl() == url, "unexpected source URL")
        data = response.read(size + 1)
    require(len(data) == size, "source size mismatch")
    return data


def verify_bytes(data, pin):
    require(len(data) == pin["size"], "pinned file size mismatch")
    require(hashlib.md5(data, usedforsecurity=False).hexdigest() == pin["md5"],
            "provider manifest hash mismatch")
    require(hashlib.sha256(data).hexdigest() == pin["sha256"], "pinned SHA-256 mismatch")


def validate_manifest(raw, pins):
    require(pins["release"] == RELEASE and pins["taxonomy_version"] == TAXONOMY_VERSION
            and pins["license"] == "CC-BY-NC-4.0", "unexpected release/license")
    require(len(raw) == pins["manifest_size"] and
            hashlib.sha256(raw).hexdigest() == pins["manifest_sha256"], "manifest pin mismatch")
    source = json.loads(raw)
    require(source["version"] == RELEASE, "manifest version mismatch")
    files = pins["files"]
    metadata = source["file_listing"]["WHB-taxonomy"]["metadata"]
    require(set(files) == set(metadata) == set(NAMES), "taxonomy inventory differs")
    for name, pin in files.items():
        expected = f"metadata/WHB-taxonomy/{TAXONOMY_VERSION}/{name}.csv"
        item = metadata[name]["files"]["csv"]
        require(item["version"] == TAXONOMY_VERSION and item["relative_path"] == expected
                and item["url"] == BASE + expected and item["size"] == pin["size"]
                and item["file_hash"] == pin["md5"], "manifest entry differs")
        require(type(pin["size"]) is int and 0 < pin["size"] <= MAX_TOTAL_BYTES
                and re.fullmatch(r"[0-9a-f]{32}", pin["md5"])
                and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]), "invalid file pin")
    require(sum(x["size"] for x in files.values()) <= MAX_TOTAL_BYTES, "taxonomy byte cap exceeded")


def parse_csv(raw):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
            "missing or duplicate CSV headers")
    rows = list(reader)
    require(len(rows) <= 20_000 and all(None not in r and None not in r.values() for r in rows),
            "invalid CSV rows")
    return rows


def unique(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        require(bool(key) and key not in result, f"empty or duplicate {field}")
        result[key] = row
    return result


def positive_int(value):
    require(isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value) is not None,
            "expected positive integer cell count")
    return int(value)


def validate_tables(tables, expected_counts=EXPECTED_COUNTS):
    """Check referential integrity, full nesting, and exact population accounting.

    Membership count is the aggregate term total repeated on each child row.
    The only additive leaf counts are the source cluster.csv cell counts.
    """
    clusters = unique(tables["cluster"], "cluster_alias")
    unique(clusters.values(), "label")
    terms = unique(tables["cluster_annotation_term"], "label")
    sets = unique(tables["cluster_annotation_term_set"], "label")
    set_by_name = unique(sets.values(), "name")
    require(set(set_by_name) == set(LEVELS), "unexpected annotation levels")
    require(all(set_by_name[level]["order"] == str(order) for order, level in enumerate(LEVELS)),
            "unexpected term-set order")
    term_level = {}
    for key, term in terms.items():
        level = term["cluster_annotation_term_set_name"]
        require(level in set_by_name and term["cluster_annotation_term_set_label"]
                == set_by_name[level]["label"], "term belongs to wrong annotation set")
        require(term["term_set_order"] == set_by_name[level]["order"], "wrong term set order")
        positive_int(term["number_of_cells"])
        term_level[key] = level
    require(dict(Counter(term_level.values())) == expected_counts, "term counts differ")
    require(len(clusters) == expected_counts["subcluster"], "leaf inventory differs")
    require(set(clusters) == {str(i) for i in range(len(clusters))}, "cluster aliases incomplete")
    parent_level = {"subcluster": "cluster", "cluster": "supercluster"}
    for key, term in terms.items():
        parent = term["parent_term_label"]
        level = term_level[key]
        if level in parent_level:
            require(term_level.get(parent) == parent_level[level] and term["parent_term_set_label"]
                    == terms[parent]["cluster_annotation_term_set_label"], "invalid hierarchy parent")
        else:
            require(not parent and not term["parent_term_set_label"], "unexpected root parent")
    memberships = {}
    totals = Counter()
    for row in tables["cluster_to_cluster_annotation_membership"]:
        alias, key = row["cluster_alias"], row["cluster_annotation_term_label"]
        require(alias in clusters and key in terms, "unknown membership reference")
        term = terms[key]
        level = term_level[key]
        require(row["cluster_annotation_term_set_name"] == level
                and row["cluster_annotation_term_set_label"] == term["cluster_annotation_term_set_label"]
                and row["cluster_annotation_term_name"] == term["name"]
                and row["number_of_cells"] == term["number_of_cells"], "membership metadata differs")
        require((alias, level) not in memberships, "duplicate membership per leaf and level")
        memberships[(alias, level)] = key
        totals[key] += positive_int(clusters[alias]["number_of_cells"])
    require(len(memberships) == len(clusters) * len(LEVELS), "incomplete membership")
    for alias, row in clusters.items():
        sub, cluster, sup = [memberships[(alias, level)] for level in
                             ("subcluster", "cluster", "supercluster")]
        require(sub == row["label"], "leaf alias/label mismatch")
        require(terms[sub]["parent_term_label"] == cluster
                and terms[cluster]["parent_term_label"] == sup, "membership conflicts with hierarchy")
    require(set(totals) == set(terms) and all(totals[k] == positive_int(t["number_of_cells"])
            for k, t in terms.items()), "population roll-up mismatch")
    cells = sum(positive_int(c["number_of_cells"]) for c in clusters.values())
    by_level = {level: sum(totals[k] for k in terms if term_level[k] == level) for level in LEVELS}
    require(all(total == cells for total in by_level.values()), "level population mismatch")
    return {"annotation_levels": expected_counts, "membership_rows": len(memberships),
            "term_rows": len(terms), "leaf_cell_count": cells,
            "level_population_totals": by_level,
            "validated_hierarchy_edges": sum(bool(x["parent_term_label"]) for x in terms.values()),
            "validated_population_rollups": len(totals)}


def run(*, noncommercial_research=False):
    require(noncommercial_research is True, "CC-BY-NC-4.0: explicit noncommercial research scope required")
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    manifest = fetch(f"releases/{RELEASE}/manifest.json", pins["manifest_size"])
    validate_manifest(manifest, pins)
    tables = {}
    for name in NAMES:
        pin = pins["files"][name]
        data = fetch(f"metadata/WHB-taxonomy/{TAXONOMY_VERSION}/{name}.csv", pin["size"])
        verify_bytes(data, pin)
        tables[name] = parse_csv(data)
    return {"atlas_manifest_release": RELEASE, "taxonomy_version": TAXONOMY_VERSION,
            "license": "CC-BY-NC-4.0", "files_verified": len(tables),
            "taxonomy_bytes": sum(p["size"] for p in pins["files"].values()),
            **validate_tables(tables),
            "limitations": ["Counts are source-assigned sampled nuclei, not anatomical population proportions.",
                            "No individual gene expression, donor data, morphology, or connectivity acquired.",
                            "No transfer to Patch-seq cells or simulator assignment verified.",
                            "Noncommercial research only; do not promote into a general-use model."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noncommercial-research", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(noncommercial_research=args.noncommercial_research)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
