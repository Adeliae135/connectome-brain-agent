"""Bounded Fish1 HMI output-only observed topology, with unsigned transport.

No network or raw publication. The workbook's output tuples constrain
observed directed ID-to-ID contact multiplicity, not full neurons,
physiological signs, synaptic efficacy, delay, or biological dynamics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.sparse import csr_matrix

from scripts import fish1_static_qc as qc
from data.microconnectome import h01_unsigned_proof as unsigned

BASE = "2dc318cd81f06cde391dfac84fad8d7531a6f7c9"
SOURCE_QC_BLOB = "ff36f144397c5ea3ae4878fd1d4b25e945af3a68"
SOURCE_QC_SHA256 = "8a3b0c2a1b5ccf99de599424ba61374fd022ce9f16a09869ca22db899f539421"
UNSIGNED_BLOB = "a3717f90ad22f2b95611f7d6bdbe42cdc8d84056"
UNSIGNED_SHA256 = "6f92dfb59375860ba8e3f60d2eee068770cb03232b073a319fe1cc089e72b9f2"
QC_REPORT_SHA256 = "bf604d139fbbd1f52a735876494eaadad2735fd597a61d459979720c1bfb8b3b"
QC_REPORT_BLOB = "ff87dd8a75ee0f41ade746c8d396b50fcabfb633"
WORKBOOK = "HMI_analysis/data/em_zfish1_dataframe.xlsx"
NODE_LIMIT = 64
TRANSPORT_STEPS = 8
MAX_QUERY_ROWS = 4096
MAX_OUTPUT_CONTACTS = 100_000
MAX_GRAPH_VERTICES = 100_000
REPORT_LIMIT = 64 * 1024
DEFAULT_QC_REPORT = (Path(__file__).resolve().parents[1] /
                     "data/empirical/fish1_static/actual_structural_qc.json")

WORKBOOK_COUNTERS = ("rows", "unique_query_ids", "invalid_query_rows",
                    "duplicate_query_rows")
OUTPUT_COUNTERS = ("complete_rows", "missing_rows", "malformed_rows",
                   "empty_complete_rows", "contacts", "identified_contacts",
                   "unknown_contacts", "malformed_contacts", "self_contacts",
                   "distinct_identified_directed_pairs")


@dataclass(frozen=True)
class OutputRow:
    """One exact workbook query identifier's output row state.

    Complete means the literal sequence parsed; not exhaustive biological
    coverage. Unknown and malformed tuple entries do not become edges.
    """
    status: str
    contacts: int
    identified: int
    unknown: int
    malformed: int


@dataclass(frozen=True)
class ObservedTopology:
    """In-memory ID mapping and integer observed contact counts; never export IDs."""
    ids: np.ndarray
    counts: csr_matrix
    query_rows: dict[int, OutputRow]
    workbook_counters: dict
    output_counters: dict


@dataclass(frozen=True)
class InducedTopology:
    """In-memory induced graph and source-ID index mapping, not a weighted model."""
    chosen: np.ndarray
    source_ids: np.ndarray
    counts: csr_matrix
    root: int


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def verify_exact_blob(data: bytes, expected: str):
    if git_blob(data) != expected:
        raise qc.Refusal("pinned implementation/report blob changed")


def verify_source_pins():
    # Exact text bytes, not normalized hashes. Keep the named source files
    # byte-exact in cross-platform checkouts.
    for module, blob, sha256 in ((qc, SOURCE_QC_BLOB, SOURCE_QC_SHA256),
                                 (unsigned, UNSIGNED_BLOB, UNSIGNED_SHA256)):
        data = Path(module.__file__).read_bytes()
        verify_exact_blob(data, blob)
        if hashlib.sha256(data).hexdigest() != sha256:
            raise qc.Refusal("pinned implementation SHA256 changed")


def load_qc_report(path: Path):
    with path.open("rb") as source:
        raw = source.read(REPORT_LIMIT + 1)
    if len(raw) > REPORT_LIMIT or hashlib.sha256(raw).hexdigest() != QC_REPORT_SHA256:
        raise qc.Refusal("actual QC report SHA256/size mismatch")
    verify_exact_blob(raw, QC_REPORT_BLOB)
    try:
        report = json.loads(raw)
        hmi = report["HMI"]
        if hmi["pins"] != qc.PINS["HMI"]:
            raise qc.Refusal("QC report is not bound to this HMI pin")
        contacts = hmi["contacts"]
        if contacts["directions_not_summed"] is not True:
            raise qc.Refusal("QC report direction contract differs")
        expected = {}
        for group, keys in (("workbook", WORKBOOK_COUNTERS), ("outputs", OUTPUT_COUNTERS)):
            expected[group] = {}
            for key in keys:
                value = contacts[group][key]
                if type(value) is not int or value < 0:
                    raise qc.Refusal("invalid pinned QC counter")
                expected[group][key] = value
        return expected
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, qc.Refusal):
            raise
        raise qc.Refusal("actual QC report schema mismatch") from exc


def read_observed_outputs(path: Path):
    """Reuse exact generation/size/digest, ZIP, XLSX and literal validators."""
    verify_source_pins()
    blob = qc.read_pinned(path, "HMI")
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            files = qc.safe_zip(archive)
            member = qc.resolve_member(files, WORKBOOK)
            # The QC parser sees the workbook; the graph collector consumes
            # only two columns. No TEN, CAVE, input tuple or cached-soma join.
            return build_graph(qc.hmi_workbook_rows(archive.read(member)))
    except zipfile.BadZipFile as exc:
        raise qc.Refusal("HMI ZIP parse refused") from exc


def build_graph(rows) -> ObservedTopology:
    """Retain exactly the identified endpoint entries of output tuples.

    A duplicate query row is refused because concatenating repeated query
    exports could silently double-count contacts. Repeated entries inside an
    admitted output tuple list, in contrast, remain separate contacts.
    """
    workbook = Counter({k: 0 for k in WORKBOOK_COUNTERS})
    output = Counter({k: 0 for k in OUTPUT_COUNTERS})
    query_rows = {}
    pre = []
    post = []
    for row in rows:
        workbook["rows"] += 1
        if workbook["rows"] > MAX_QUERY_ROWS:
            raise qc.Refusal("output source row cap")
        try:
            value = row["Cell ID"]
            if type(value) is int and value > (1 << 53) - 1:
                raise qc.Refusal("unsafe Excel numeric query ID")
            query = qc.exact_id(value)
        except qc.Refusal:
            workbook["invalid_query_rows"] += 1
            continue
        if query in query_rows:
            raise qc.Refusal("duplicate query row; possible repeated export")
        seq = qc.contact_sequence(row["outputs"])
        output[seq.status + "_rows"] += 1
        per = Counter()
        if seq.status == "complete":
            output["empty_complete_rows"] += not seq.records
            output["contacts"] += len(seq.records)
            if output["contacts"] > MAX_OUTPUT_CONTACTS:
                raise qc.Refusal("output contact cap")
            for record in seq.records:
                status, other = qc.contact_endpoint(record)
                per[status] += 1
                output[status + "_contacts"] += 1
                if status == "identified":
                    # Origin is the query row; destination is the first
                    # endpoint field, exactly as the provider graph builder.
                    # Do not read row["inputs"] or reverse this direction.
                    pre.append(query)
                    post.append(other)
                    output["self_contacts"] += other == query
        query_rows[query] = OutputRow(seq.status, len(seq.records),
                                     per["identified"], per["unknown"], per["malformed"])
    workbook["unique_query_ids"] = len(query_rows)
    if workbook["rows"] != workbook["unique_query_ids"] + workbook["invalid_query_rows"]:
        raise qc.Refusal("query row accounting mismatch")
    if len(query_rows) != sum(output[k] for k in ("complete_rows", "missing_rows", "malformed_rows")):
        raise qc.Refusal("output row accounting mismatch")
    if output["contacts"] != sum(output[k] for k in ("identified_contacts", "unknown_contacts",
                                                   "malformed_contacts")):
        raise qc.Refusal("output contact accounting mismatch")
    if len(pre) != output["identified_contacts"] or len(pre) != len(post) or not pre:
        raise qc.Refusal("no usable or inconsistent output contacts")
    if len(set(pre) | set(post)) > MAX_GRAPH_VERTICES:
        raise qc.Refusal("observed vertex cap")
    # The existing unsigned H01 helper preserves pair multiplicities. Supply
    # unsigned 64-bit IDs so labels beyond signed int64 stay exact.
    ids, counts = unsigned.graph(np.asarray(pre, dtype=np.uint64),
                                 np.asarray(post, dtype=np.uint64))
    coo = counts.tocoo()
    expected = Counter(zip(pre, post))
    actual = {(int(ids[i]), int(ids[j])): int(c)
              for i, j, c in zip(coo.row, coo.col, coo.data)}
    if ids.dtype != np.uint64 or actual != expected or int(counts.sum()) != len(pre):
        raise qc.Refusal("directed pair identity or multiplicity not conserved")
    output["distinct_identified_directed_pairs"] = int(counts.nnz)
    return ObservedTopology(ids, counts, query_rows, dict(workbook), dict(output))


def check_qc_counters(topology: ObservedTopology, expected: dict):
    # Prior descriptive QC is an integrity cross-check, never a fitting
    # target nor a source of weights. Input counts are not used.
    if (topology.workbook_counters != expected["workbook"] or
            topology.output_counters != expected["outputs"]):
        raise qc.Refusal("recomputed output-only accounting differs from pinned QC")


def select_induced(topology: ObservedTopology) -> InducedTopology:
    # Existing unsigned helper: largest unique directed outdegree, smallest
    # exact ID on tie (ids sorted), FIFO forward BFS in sorted ID order.
    # Do not pad exhausted reachable sets, tune after results, or reverse.
    chosen, counts, root = unsigned.bounded_subset(topology.counts, limit=NODE_LIMIT)
    if not 1 <= len(chosen) <= NODE_LIMIT or not 0 <= root < len(chosen):
        raise qc.Refusal("induced subset bound")
    expected = topology.counts[chosen, :][:, chosen].tocsr()
    expected.sort_indices()
    if (counts != expected).nnz or int(counts.sum()) != int(expected.sum()):
        raise qc.Refusal("induction did not conserve observed pair counts")
    return InducedTopology(chosen, topology.ids[chosen].copy(), counts, root)


def coverage(topology: ObservedTopology, source_ids):
    states = Counter({key: 0 for key in ("complete", "missing", "malformed", "unlisted")})
    fields = Counter({key: 0 for key in ("contacts", "identified", "unknown", "malformed")})
    incomplete_rows = 0
    for source_id in source_ids:
        row = topology.query_rows.get(int(source_id))
        if row is None:
            states["unlisted"] += 1
            continue
        states[row.status] += 1
        for key in fields:
            fields[key] += getattr(row, key)
        incomplete_rows += row.status == "complete" and bool(row.unknown or row.malformed)
    if sum(states.values()) != len(source_ids):
        raise qc.Refusal("vertex output availability accounting mismatch")
    return {"vertex_output_row_states": dict(states),
            "exported_output_entries_from_these_ids_all_destinations": dict(fields),
            "parsed_rows_with_unknown_or_malformed_contacts": incomplete_rows,
            "interpretation": "complete means parsed, not anatomically exhaustive"}


def matrix_summary(counts: csr_matrix):
    n = counts.shape[0]
    return {"observed_id_vertices": n,
            "observed_directed_pairs": int(counts.nnz),
            "observed_identified_contact_multiplicity": int(counts.sum()),
            "observed_self_pairs": int(np.count_nonzero(counts.diagonal())),
            "observed_self_contact_multiplicity": int(counts.diagonal().sum()),
            "ordered_pairs_without_observed_positive_contact": n*n - counts.nnz,
            "absence_interpretation": "unobserved, not proven disconnected biologically"}


def boundary_counts(topology: ObservedTopology, induced: InducedTopology):
    mask = np.zeros(len(topology.ids), dtype=bool)
    mask[induced.chosen] = True
    coo = topology.counts.tocoo()
    src_in, dst_in = mask[coo.row], mask[coo.col]
    result = {}
    for name, selected in (
        ("inside", src_in & dst_in),
        ("from_inside_to_outside", src_in & ~dst_in),
        ("from_outside_to_inside", ~src_in & dst_in),
        ("outside", ~src_in & ~dst_in),
    ):
        result[name] = {"observed_directed_pairs": int(selected.sum()),
                        "observed_identified_contact_multiplicity": int(coo.data[selected].sum())}
    if sum(x["observed_directed_pairs"] for x in result.values()) != topology.counts.nnz:
        raise qc.Refusal("partition pair conservation mismatch")
    if sum(x["observed_identified_contact_multiplicity"] for x in result.values()) != int(topology.counts.sum()):
        raise qc.Refusal("partition count conservation mismatch")
    if result["inside"]["observed_directed_pairs"] != induced.counts.nnz:
        raise qc.Refusal("induced pair count mismatch")
    if result["inside"]["observed_identified_contact_multiplicity"] != int(induced.counts.sum()):
        raise qc.Refusal("induced contact count mismatch")
    return result


def private_subset_digest(induced: InducedTopology):
    # Commit only the digest, never the source IDs or local edge table. Decimal
    # text keeps uint64 identities unambiguous across JSON runtimes.
    coo = induced.counts.tocoo()
    material = {"source_ids_decimal": [str(int(value)) for value in induced.source_ids],
                "directed_pairs_and_contact_counts": sorted(
                    (int(i), int(j), int(c)) for i, j, c in zip(coo.row, coo.col, coo.data)),
                "root_local_index": induced.root}
    raw = json.dumps(material, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def transport_control(induced: InducedTopology):
    # Engineering message reachability only: binary adjacency, separate from
    # the immutable observed multiplicity matrix. Synthetic unit presence is
    # NOT an excitatory sign, conductance, efficacy or learned model weight.
    raw_before = private_subset_digest(induced)
    present = induced.counts.copy()
    present.data.fill(1)
    row = present.getrow(induced.root)
    distinct_downstream = sum(int(j) != induced.root for j in row.indices)
    forward = unsigned.reach(present, induced.root, steps=TRANSPORT_STEPS)
    disconnected = unsigned.reach(csr_matrix(present.shape, dtype=np.int64),
                                  induced.root, steps=TRANSPORT_STEPS)
    if not all(x["active_vertices"] == 0 and x["cumulative_vertices"] == 1
               for x in disconnected):
        raise qc.Refusal("disconnected control leaked a message")
    if forward[0]["active_vertices"] != row.nnz:
        raise qc.Refusal("first-step directed neighborhood mismatch")
    if private_subset_digest(induced) != raw_before:
        raise qc.Refusal("observed contact counts mutated by transport")
    return {"kind": "synthetic_binary_unsigned_message_transport",
            "dense_sparse_exact": True,
            "disconnection_control_passed": True,
            "nonvacuous_distinct_downstream": distinct_downstream > 0,
            "transport_qualification": ("nonvacuous_engineering_control_passed"
                                        if distinct_downstream else
                                        "vacuous_no_distinct_downstream"),
            "root_observed_distinct_other_targets": distinct_downstream,
            "forward": forward, "no_edges": disconnected,
            "observed_counts_unmodified": True,
            "not_neuronal_activity": True}


def summarize(topology: ObservedTopology):
    induced = select_induced(topology)
    return {"kind": "fish1_hmi_output_only_induced_topology_v1",
            "source_hmi_pin": dict(qc.PINS["HMI"]),
            "implementation_base": BASE,
            "source_validator_blob": SOURCE_QC_BLOB,
            "source_validator_sha256": SOURCE_QC_SHA256,
            "unsigned_structural_helper_blob": UNSIGNED_BLOB,
            "unsigned_structural_helper_sha256": UNSIGNED_SHA256,
            "prior_qc_report_blob": QC_REPORT_BLOB,
            "prior_qc_report_sha256": QC_REPORT_SHA256,
            "selection": {"cap": NODE_LIMIT, "method": "fixed_max_unique_outdegree_directed_bfs",
                          "tie_break": "smallest exact exporter ID",
                          "transport_steps": TRANSPORT_STEPS,
                          "no_padding_unreachable_vertices": True},
            "workbook": topology.workbook_counters,
            "outputs": topology.output_counters,
            "full_observed_graph": matrix_summary(topology.counts),
            "full_graph_coverage": coverage(topology, topology.ids),
            "induced_observed_graph": matrix_summary(induced.counts),
            "induced_graph_coverage": coverage(topology, induced.source_ids),
            "graph_boundary_accounting": boundary_counts(topology, induced),
            "private_induced_graph_sha256": private_subset_digest(induced),
            "transport": transport_control(induced),
            "outputs_only": True, "inputs_not_summed_or_joined": True,
            "ten_hmi_cross_join": False,
            "id_scope": "exact workbook-referenced identifiers, not verified neurons",
            "segmentation_materialization": "not established by archive generation",
            "unknown_or_malformed_entries_never_edges": True,
            "functional_integration_ready": False,
            "biological_validation": "not_established",
            "physiological_ei_sign_delay_efficacy": "not inferred"}


def run(hmi: Path, qc_report: Path):
    expected = load_qc_report(qc_report)
    topology = read_observed_outputs(hmi)
    check_qc_counters(topology, expected)
    result = summarize(topology)
    result["prior_output_only_qc_counters_exact"] = True
    result["status"] = "bounded_observed_structural_transport_checked"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hmi", type=Path, required=True)
    parser.add_argument("--qc-report", type=Path, default=DEFAULT_QC_REPORT)
    args = parser.parse_args()
    try:
        result = run(args.hmi, args.qc_report)
    except Exception as exc:
        # No rows/identifiers in public output, even on unknown errors.
        reason = str(exc) if isinstance(exc, qc.Refusal) else type(exc).__name__
        print(json.dumps({"status": "refused", "reason": reason}, sort_keys=True))
        return 1
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
