"""Offline same-type cable-path contraction of pinned human CNG SWC trees.

This is a geometric/topological research representation only. Original
sample coordinates and radii are not reconstructible from arc summaries.
No synapses, biological conductance/delay, electrical equivalence, runtime
integration, training, raw publication or acquisition.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from data.empirical.human_morphology import verify_swc as verifier

BASE = "769079b1b17ce27b69c729f49a86e4fc30f02a69"
PARSER_BLOB = "b6f941b17012c8cc55364a6722b4d7c527e9916a"
PARSER_SHA256 = "60ca41eca717eb6f791e0c21cfc2324068e8b7530cb4eec4fe51a9d228db774b"
COHORT_BLOB = "167c7551167679399628a4f083a3121af0bcbce1"
COHORT_SHA256 = "86ffa0508f69fe9454b11bbb07200f17fc453a2e426c36b8be5adc81e399d9cd"
PILOT_DOC_BLOB = "705b87630ea17db35fbb89dd4c926a044c20b446"
PILOT_DOC_SHA256 = "e9ec439b5ca814ae6dcd7e421e0a411f16760cb8225e00d3cf88b4492dd1c720"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COHORT = ROOT / "data/empirical/human_morphology/nmo_cohort.json"
DEFAULT_PILOT = ROOT / "docs/HUMAN_MORPHOLOGY_PILOT.md"
# Prior measured source QC in the pinned pilot table, before this protocol.
PILOT_ROWS = (
    (1498, 1497, 15, 18, 1674.334519),
    (10451, 10450, 69, 79, 13121.273445),
    (17992, 17991, 105, 113, 21365.381528),
    (17159, 17158, 120, 125, 20480.675672),
)
MAX_METADATA = 64*1024
REL_TOL = 1e-12
ABS_TOL_UM = 1e-8


@dataclass(frozen=True)
class Node:
    kind: int
    position: tuple[float, float, float]
    radius: float
    parent: int


@dataclass(frozen=True)
class Chain:
    parent: int
    child: int
    child_kind: int
    # Private ordered source child IDs for the traversed edges. They are
    # never part of public output. This permits exact partition checking.
    source_edge_children: tuple[int, ...]
    arc_um: float
    chord_um: float


@dataclass
class Contracted:
    kept: tuple[int, ...]
    root: int
    chains: tuple[Chain, ...]
    reasons: dict


def require(value, reason):
    if not value:
        raise ValueError(reason)


def close(a, b):
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL_UM)


def git_blob(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()


def exact(raw, blob, sha256):
    require(git_blob(raw) == blob and hashlib.sha256(raw).hexdigest() == sha256,
            "source metadata/parser pin changed")


def read_metadata(path, blob, sha256):
    with path.open("rb") as stream:
        raw = stream.read(MAX_METADATA + 1)
    require(len(raw) <= MAX_METADATA, "metadata cap")
    exact(raw, blob, sha256)
    return raw


def load_cohort(cohort_path, pilot_path):
    exact(Path(verifier.__file__).read_bytes(), PARSER_BLOB, PARSER_SHA256)
    raw = read_metadata(cohort_path, COHORT_BLOB, COHORT_SHA256)
    read_metadata(pilot_path, PILOT_DOC_BLOB, PILOT_DOC_SHA256)
    cohort = json.loads(raw)
    verifier.validate_cohort(cohort)
    return cohort


def read_originals(paths, cohort):
    # No endpoint or filename discovery. Four explicit local paths ordered
    # according to the immutable cohort manifest; pins before parsing.
    assets = cohort["assets"]
    require(len(paths) == len(assets) == 4, "four explicitly ordered local SWC files required")
    seen = set()
    result = []
    for path, asset in zip(paths, assets, strict=True):
        path = Path(path).absolute()
        resolved = path.resolve(strict=True)
        require(resolved == path and resolved not in seen, "symlink or duplicate path refused")
        seen.add(resolved)
        with path.open("rb") as f:
            raw = f.read(asset["bytes"]+1)
        verifier.verify_bytes(raw, asset)
        result.append(raw)
    return tuple(result)


def parse_tree(raw):
    # Run the existing exact source QC contract first, without any of
    # that module's network acquisition functions.
    summary = verifier.inspect_swc(raw)
    nodes = {}
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        values = line.split()
        key, kind, parent = int(values[0]), int(values[1]), int(values[6])
        require(key not in nodes, "duplicate node")
        nodes[key] = Node(kind, tuple(map(float, values[2:5])), float(values[5]), parent)
    require(len(nodes) == summary["nodes"], "parsed node count changed")
    validate_tree(nodes)
    return nodes, summary


def validate_tree(nodes):
    """Defend the in-memory API as well as the source parser."""
    require(1 < len(nodes) <= verifier.MAX_NODES, "tree extent")
    roots = []
    children = {key: [] for key in nodes}
    lengths = {}
    for key in sorted(nodes):
        node = nodes[key]
        require(type(key) is int and key > 0 and isinstance(node, Node)
                and type(node.kind) is int and node.kind in verifier.NAMES
                and type(node.parent) is int and len(node.position) == 3
                and all(math.isfinite(v) for v in (*node.position, node.radius))
                and node.radius > 0, "invalid in-memory SWC node")
        if node.parent == -1:
            roots.append(key)
            require(node.kind == 1, "non-soma root")
            continue
        require(node.parent in nodes and node.parent < key, "missing/forward/cyclic parent")
        p = nodes[node.parent]
        require(node.kind != 1 or p.kind == 1, "soma attached through non-soma")
        children[node.parent].append(key)
        length = math.dist(p.position, node.position)
        require(math.isfinite(length), "nonfinite original cable length")
        lengths[key] = length
    require(len(roots) == 1 and len(lengths) == len(nodes)-1, "not a singly rooted tree")
    require(any(node.kind != 1 for node in nodes.values()), "no traced neurites")
    return roots[0], children, lengths


def retained_vertices(nodes, root, children):
    soma = {key for key, n in nodes.items() if n.kind == 1}
    branch = {key for key, n in nodes.items() if n.kind != 1 and len(children[key]) >= 2}
    terminal = {key for key, n in nodes.items() if n.kind != 1 and not children[key]}
    transitions = set()
    transition_edges = 0
    for key, node in nodes.items():
        parent = node.parent
        if parent != -1 and nodes[parent].kind != node.kind:
            # Preserve BOTH sides, including soma-to-neurite entry.
            transitions.update((parent, key))
            transition_edges += 1
    keep = soma | branch | terminal | transitions | {root}
    for key, node in nodes.items():
        if key not in keep:
            require(node.kind != 1 and len(children[key]) == 1
                    and nodes[node.parent].kind == node.kind
                    and nodes[children[key][0]].kind == node.kind,
                    "only same-type degree-one interior nodes may contract")
    reasons = {"soma_nodes_retained": len(soma), "neurite_branch_nodes_retained": len(branch),
               "neurite_terminal_nodes_retained": len(terminal),
               "type_boundary_vertices_retained": len(transitions),
               "type_changed_edges_including_soma_exit": transition_edges,
               "retention_sets_may_overlap": True}
    return keep, reasons


def contract(nodes):
    root, children, lengths = validate_tree(nodes)
    keep, reasons = retained_vertices(nodes, root, children)
    chains = []
    for child in sorted(keep):
        if child == root:
            continue
        cursor = child
        reversed_edges = []
        while cursor != root:
            reversed_edges.append(cursor)
            parent = nodes[cursor].parent
            if parent in keep:
                break
            cursor = parent
        require(parent in keep and reversed_edges, "chain has no retained parent")
        edge_children = tuple(reversed(reversed_edges))
        kinds = {nodes[k].kind for k in edge_children}
        require(len(kinds) == 1, "chain crosses a source child type boundary")
        arc = math.fsum(lengths[k] for k in edge_children)
        chord = math.dist(nodes[parent].position, nodes[child].position)
        require(math.isfinite(arc) and math.isfinite(chord)
                and (chord <= arc or close(chord, arc)), "path/chord triangle relation")
        chains.append(Chain(parent, child, nodes[child].kind, edge_children, arc, chord))
    result = Contracted(tuple(sorted(keep)), root, tuple(chains), reasons)
    verify_contraction(nodes, result)
    return result


def root_distances(nodes, root, lengths):
    result = {root: 0.0}
    for key in sorted(nodes):
        if key == root:
            continue
        value = result[nodes[key].parent]+lengths[key]
        require(math.isfinite(value), "nonfinite source root path")
        result[key] = value
    return result


def verify_contraction(nodes, reduced):
    root, children, lengths = validate_tree(nodes)
    keep, reasons = retained_vertices(nodes, root, children)
    require(reduced.root == root and set(reduced.kept) == keep
            and tuple(sorted(set(reduced.kept))) == reduced.kept,
            "retained boundary identity changed")
    require(reduced.reasons == reasons and len(reduced.chains) == len(keep)-1,
            "contracted tree shape changed")
    used = set()
    endpoints = set()
    out_degree = Counter()
    arcs_by_type = defaultdict(list)
    chord_by_type = defaultdict(list)
    rdist = {root: 0.0}
    max_path_error = 0.0
    sd = root_distances(nodes, root, lengths)
    # Source parent IDs smaller than child IDs; exact endpoint order.
    for chain in sorted(reduced.chains, key=lambda c: c.child):
        require(chain.parent in keep and chain.child in keep
                and chain.child != root and chain.child not in endpoints
                and chain.parent in rdist and chain.parent < chain.child,
                "invalid reduced endpoint/parent order")
        endpoints.add(chain.child)
        out_degree[chain.parent] += 1
        ids = chain.source_edge_children
        require(bool(ids) and ids[-1] == chain.child, "chain endpoint identity")
        cursor = chain.parent
        for i, edge_child in enumerate(ids):
            require(edge_child not in used and edge_child in lengths
                    and nodes[edge_child].parent == cursor, "duplicate or noncontiguous source edge")
            require(nodes[edge_child].kind == chain.child_kind, "chain child type changed")
            if i < len(ids)-1:
                require(edge_child not in keep, "chain skipped a retained boundary")
            used.add(edge_child)
            cursor = edge_child
        expected = math.fsum(lengths[k] for k in ids)
        expected_chord = math.dist(nodes[chain.parent].position, nodes[chain.child].position)
        require(close(chain.arc_um, expected) and close(chain.chord_um, expected_chord)
                and (chain.chord_um <= chain.arc_um or close(chain.chord_um, chain.arc_um)),
                "source cable arc/chord changed")
        arcs_by_type[chain.child_kind].append(chain.arc_um)
        chord_by_type[chain.child_kind].append(chain.chord_um)
        distance = rdist[chain.parent]+chain.arc_um
        require(math.isfinite(distance) and close(distance, sd[chain.child]),
                "root-to-retained arc path changed beyond tolerance")
        rdist[chain.child] = distance
        max_path_error = max(max_path_error, abs(distance-sd[chain.child]))
    require(used == set(lengths) and endpoints == keep-{root},
            "source edge partition or retained endpoint coverage incomplete")
    for key in keep:
        require(out_degree[key] == len(children[key]), "retained branch/terminal degree changed")
    original_by_type = defaultdict(list)
    for child, length in lengths.items():
        original_by_type[nodes[child].kind].append(length)
    require(set(original_by_type) == set(arcs_by_type) == set(chord_by_type),
            "source type partitions changed")
    type_lengths = {}
    for kind, items in sorted(original_by_type.items()):
        orig, arc = math.fsum(items), math.fsum(arcs_by_type[kind])
        require(close(orig, arc), "aggregate source child-type arc length changed")
        type_lengths[verifier.NAMES[kind]] = {"original_edges": len(items),
                                             "reduced_edges": len(arcs_by_type[kind]),
                                             "original_arc_um": orig, "reduced_arc_um": arc,
                                             "reduced_endpoint_chord_um": math.fsum(chord_by_type[kind])}
    return {"source_edges_partitioned_exactly_once": len(used),
            "retained_branch_terminal_and_soma_degrees_exact": True,
            "type_arc_lengths_within_tolerance": True,
            "root_to_retained_paths_within_tolerance": True,
            "max_root_to_retained_path_absolute_error_um": max_path_error,
            "length_by_source_child_type": type_lengths}


def summarize(nodes, prior):
    reduced = contract(nodes)
    parity = verify_contraction(nodes, reduced)
    neurite_chains = [c for c in reduced.chains if c.child_kind != 1]
    contracted = [c for c in neurite_chains if len(c.source_edge_children) > 1]
    positive = [c for c in contracted if c.arc_um > 0]
    # Chord deficit is a diagnostic; never replace source path length
    # with endpoint straight-line distance as a physical cable.
    deficits = [max(0.0, c.arc_um-c.chord_um) for c in positive]
    return {
        "original_nodes": len(nodes), "original_edges": len(nodes)-1,
        "reduced_topological_vertices": len(reduced.kept),
        "reduced_topological_edges": len(reduced.chains),
        "removed_degree_one_sample_vertices": len(nodes)-len(reduced.kept),
        "reduced_vertex_fraction": len(reduced.kept)/len(nodes),
        "retention": reduced.reasons,
        "source_neurite_branch_nodes": prior["neurite_branch_nodes"],
        "source_neurite_terminal_nodes": prior["neurite_terminal_nodes"],
        "source_zero_length_edges": prior["zero_length_edges"],
        "source_neurite_type_transitions": prior["neurite_type_transitions"],
        "contracted_neurite_chains_with_multiple_edges": len(contracted),
        "contracted_max_source_edge_count": max((len(c.source_edge_children) for c in contracted), default=0),
        "zero_arc_contracted_neurite_chains": len(contracted)-len(positive),
        "contracted_chains_with_chord_deficit_above_tolerance":
            sum(not close(c.arc_um,c.chord_um) and c.arc_um > c.chord_um for c in positive),
        "contracted_neurite_arc_um": math.fsum(c.arc_um for c in contracted),
        "contracted_neurite_endpoint_chord_um": math.fsum(c.chord_um for c in contracted),
        "max_contracted_chain_arc_minus_chord_um": max(deficits, default=None),
        "max_contracted_chain_relative_chord_deficit":
            max((d/c.arc_um for d,c in zip(deficits,positive,strict=True)), default=None),
        "original_raw_geometry_reconstructible_from_summary": False,
        "electrical_or_neuronal_equivalence_established": False,
        **parity,
    }


def check_pilot(summary, slot):
    n, e, b, t, length = PILOT_ROWS[slot-1]
    require((summary["nodes"], summary["edges"], summary["neurite_branch_nodes"],
             summary["neurite_terminal_nodes"]) == (n,e,b,t)
            and close(summary["neurite_length_um"], length)
            and summary["zero_length_edges"] == 0
            and summary["neurite_type_transitions"] == 0,
            "source morphology QC differs from pinned prior pilot")


def run(paths, *, cohort_path, pilot_path, noncommercial_research=False):
    require(noncommercial_research is True, "noncommercial research scope required")
    cohort = load_cohort(cohort_path, pilot_path)
    originals = read_originals(paths, cohort)
    reports = []
    for i, raw in enumerate(originals, 1):
        nodes, prior = parse_tree(raw)
        check_pilot(prior, i)
        reports.append({"cohort_slot": i, **summarize(nodes, prior)})
    n = sum(r["original_nodes"] for r in reports)
    kept = sum(r["reduced_topological_vertices"] for r in reports)
    return {"kind": "human_cng_same_type_cable_path_contraction_v1",
            "base_commit": BASE,
            "parser_blob": PARSER_BLOB, "parser_sha256": PARSER_SHA256,
            "cohort_blob": COHORT_BLOB, "cohort_sha256": COHORT_SHA256,
            "pilot_doc_blob": PILOT_DOC_BLOB, "pilot_doc_sha256": PILOT_DOC_SHA256,
            "scope": "noncommercial within-cell traced geometry only",
            "coordinates_and_radii_units": "micrometres in source standardized CNG",
            "verified_local_files": len(reports),
            "verified_bytes": sum(len(raw) for raw in originals),
            "cohort_source_qc_exact": True,
            "length_tolerances": {"relative": REL_TOL, "absolute_um": ABS_TOL_UM},
            "cohort_aggregate": {"original_nodes": n, "original_edges": n-len(reports),
                                 "reduced_topological_vertices": kept,
                                 "reduced_topological_edges": kept-len(reports),
                                 "removed_degree_one_sample_vertices": n-kept,
                                 "reduced_vertex_fraction": kept/n},
            "reconstruction_slot_results": reports,
            "cross_cell_or_synapse_graph_created": False,
            "raw_geometry_losslessly_compressed": False,
            "electrical_or_neuronal_equivalence_established": False,
            "physiological_weights_sign_delay_inferred": False,
            "runtime_or_model_default_changed": False,
            "biological_validation": "not_established",
            "no_model_training": True, "no_raw_publication": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--swc", type=Path, action="append", required=True,
                   help="exact local SWC path in frozen cohort order (repeat four times)")
    p.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    p.add_argument("--pilot-doc", type=Path, default=DEFAULT_PILOT)
    p.add_argument("--noncommercial-research", action="store_true")
    args = p.parse_args()
    try:
        report = run(args.swc, cohort_path=args.cohort, pilot_path=args.pilot_doc,
                     noncommercial_research=args.noncommercial_research)
    except Exception as exc:
        print(json.dumps({"status": "refused", "reason_type": type(exc).__name__},
                         sort_keys=True))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
