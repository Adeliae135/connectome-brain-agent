"""Bounded human neuron morphology inspection using NeuroMorpho.Org CNG SWC.

The source archive's current metadata is rechecked by immutable public
reconstruction IDs; SHA-256 pins are locally established, not provider claims.
No raw coordinates, donor records or cross-dataset specimen joins in reports.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, build_opener, HTTPRedirectHandler

BASE = "https://neuromorpho.org"
AGENT = "ConnectomeBrainAgent scientific morphology verification (bounded public API)"
COHORT = Path(__file__).with_name("nmo_cohort.json")
IDS = (102399, 102400, 102401, 102402)
MAX_FILE = 2_000_000
MAX_TOTAL = 4_000_000
MAX_NODES = 100_000
NAMES = {1: "soma", 2: "axon", 3: "basal_dendrite", 4: "apical_dendrite"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("unexpected redirect from NeuroMorpho.Org")


def fetch(path, bound):
    require(path.startswith("/api/neuron/id/") or path.startswith("/dableFiles/allen%20cell%20types/CNG%20version/"),
            "unsupported source endpoint")
    require(type(bound) is int and 0 < bound <= MAX_FILE, "invalid fetch bound")
    url = BASE + path
    req = Request(url, headers={"User-Agent": AGENT})
    with build_opener(NoRedirect()).open(req, timeout=45) as response:
        require(response.geturl() == url, "unexpected source URL")
        data = response.read(bound + 1)
    require(0 < len(data) <= bound, "response exceeds byte bound")
    return data


def validate_cohort(cohort):
    require(cohort.get("source") == "NeuroMorpho.Org"
            and cohort.get("license") == "CC-BY-4.0"
            and cohort.get("release_observed") == "8.8 (2026-11-20)"
            and cohort.get("cohort_role") == "noncommercial_morphology_inspection_only",
            "unexpected cohort scope")
    assets = cohort["assets"]
    require(tuple(a["neuron_id"] for a in assets) == IDS, "cohort selection changed")
    for a in assets:
        require(a["species"] == "human" and a["archive"] == "Allen Cell Types"
                and a["reference_doi"] == ["10.1016/j.neuron.2016.10.019"], "invalid source identity")
        require(type(a["bytes"]) is int and 0 < a["bytes"] <= MAX_FILE
                and re.fullmatch(r"[0-9a-f]{64}", a["sha256"]), "invalid byte/hash pin")
    require(sum(a["bytes"] for a in assets) <= MAX_TOTAL, "cohort byte limit exceeded")


def source_path(metadata, asset):
    require(metadata["neuron_id"] == asset["neuron_id"]
            and metadata["species"] == asset["species"] == "human"
            and metadata["scientific_name"] in (None, "Homo sapiens")
            and metadata["archive"] == asset["archive"] == "Allen Cell Types"
            and "neocortex" in metadata["brain_region"]
            and metadata["reference_doi"] == asset["reference_doi"]
            and metadata["physical_Integrity"] == asset["physical_integrity"],
            "record provenance changed")
    name = metadata["neuron_name"]
    require(re.fullmatch(r"[A-Za-z0-9_-]+", name) is not None, "invalid morphology name")
    return ("/dableFiles/" + quote(metadata["archive"].lower(), safe="") +
            "/CNG%20version/" + quote(name, safe="") + ".CNG.swc")


def verify_bytes(raw, asset):
    require(len(raw) == asset["bytes"] and hashlib.sha256(raw).hexdigest() == asset["sha256"],
            "pinned SWC bytes differ")


def inspect_swc(raw):
    """Strict CNG tree validation; use native micrometre coordinates.

    Every non-root parent must exist and have a lower node ID. This
    implies a cycle-free rooted tree when exactly one root exists.
    """
    require(0 < len(raw) <= MAX_FILE, "invalid SWC size")
    nodes = {}
    scale_seen = False
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line[1:].strip().split()[:1] == ["SCALE"]:
                require(not scale_seen, "duplicate scale declaration")
                require([float(x) for x in line[1:].strip().split()[1:]] == [1.0, 1.0, 1.0],
                        "unsupported coordinate scale")
                scale_seen = True
            continue
        fields = line.split()
        require(len(fields) == 7 and len(nodes) < MAX_NODES, "invalid SWC row or node count")
        key, kind, parent = int(fields[0]), int(fields[1]), int(fields[6])
        position = tuple(map(float, fields[2:5]))
        radius = float(fields[5])
        require(key > 0 and key not in nodes and kind in NAMES, "invalid node ID or type")
        require(all(math.isfinite(x) for x in (*position, radius)) and radius > 0,
                "invalid coordinate or radius")
        nodes[key] = (kind, position, radius, parent)
    require(scale_seen and len(nodes) > 1, "missing scale declaration or empty arbor")
    roots = [k for k, n in nodes.items() if n[3] == -1]
    require(len(roots) == 1 and nodes[roots[0]][0] == 1, "expected one soma root")
    children = Counter()
    lengths = defaultdict(list)
    zero_edges = 0
    transitions = 0
    for key, (kind, position, radius, parent) in sorted(nodes.items()):
        if parent == -1:
            continue
        require(parent in nodes and parent < key, "missing, forward, or cyclic parent")
        parent_kind, parent_pos, _, _ = nodes[parent]
        require(kind != 1 or parent_kind == 1, "soma not connected to soma")
        children[parent] += 1
        length = math.dist(position, parent_pos)
        require(math.isfinite(length), "nonfinite edge length")
        if not length:
            zero_edges += 1
        if kind != 1:
            lengths[NAMES[kind]].append(length)
            if parent_kind != 1 and parent_kind != kind:
                transitions += 1
    by_type = {NAMES[k]: v for k, v in sorted(Counter(n[0] for n in nodes.values()).items())}
    require(any(k != "soma" for k in by_type), "no traced neurites")
    length_by_type = {k: round(math.fsum(v), 6) for k, v in sorted(lengths.items())}
    return {"nodes": len(nodes), "edges": len(nodes)-1, "nodes_by_type": by_type,
            "neurite_terminal_nodes": sum(n[0] != 1 and children[k] == 0 for k, n in nodes.items()),
            "neurite_branch_nodes": sum(n[0] != 1 and children[k] >= 2 for k, n in nodes.items()),
            "zero_length_edges": zero_edges, "neurite_type_transitions": transitions,
            "neurite_length_um": round(math.fsum(length_by_type.values()), 6),
            "length_by_child_type_um": length_by_type}


def run(*, noncommercial_research=False):
    require(noncommercial_research is True, "noncommercial research scope required for Allen source")
    cohort = json.loads(COHORT.read_text(encoding="utf-8"))
    validate_cohort(cohort)
    files = []
    for asset in cohort["assets"]:
        metadata = json.loads(fetch(f"/api/neuron/id/{asset['neuron_id']}", 500_000))
        path = source_path(metadata, asset)
        raw = fetch(path, asset["bytes"])
        verify_bytes(raw, asset)
        files.append({**asset, **inspect_swc(raw)})
    keys = ("bytes", "nodes", "edges", "neurite_terminal_nodes", "neurite_branch_nodes",
            "zero_length_edges", "neurite_type_transitions")
    return {"source": cohort["source"], "release_observed": cohort["release_observed"],
            "license": cohort["license"], "files_verified": len(files),
            "files": files,
            "totals": {**{k: sum(x[k] for x in files) for k in keys},
                       "neurite_length_um": round(math.fsum(x["neurite_length_um"] for x in files), 6)},
            "limitations": ["CNG standardization, not original cell orientation or microscopy.",
                            "Provider physical integrity labels indicate incomplete or moderate arbors.",
                            "Hash pins are locally established, not provider-issued digests.",
                            "No biological synapses, electrical parameters, or cross-source donor matching.",
                            "No raw SWC or demographic details redistributed."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noncommercial-research", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run(noncommercial_research=args.noncommercial_research)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"files_verified": report["files_verified"], **report["totals"]}, indent=2))


if __name__ == "__main__":
    main()
