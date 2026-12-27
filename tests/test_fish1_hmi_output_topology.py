"""Raw-data-free tests of the Fish1 HMI output-only structural adapter."""
from __future__ import annotations

from collections import Counter
import hashlib
import io
import json
import unittest
from unittest.mock import patch
import zipfile
from xml.sax.saxutils import escape

import numpy as np

from scripts import fish1_hmi_output_topology as topology
from scripts import fish1_static_qc as qc


def row(query, outputs, inputs="[(999,0,1,2,'')]"):
    return {"Cell ID": query, "outputs": outputs, "inputs": inputs}


def contacts(*destinations):
    return repr([(d, "0", "2", "3", "aux") for d in destinations])


def raw_pairs(graph):
    coo = graph.counts.tocoo()
    mapping = graph.ids if hasattr(graph, "ids") else graph.source_ids
    return {(int(mapping[i]), int(mapping[j])): int(count)
            for i, j, count in zip(coo.row, coo.col, coo.data)}


def bytes_path(data):
    class Input:
        def open(self, mode):
            assert mode == "rb"
            return io.BytesIO(data)
    return Input()


def fixture_zip(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in entries:
            zf.writestr(name, content)
    return buf.getvalue()


def xlsx_fixture():
    """Minimal OOXML with a directed output, conflicting input and missing row."""
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
    ct = "http://schemas.openxmlformats.org/package/2006/content-types"

    def xml_row(index, vals):
        cells = []
        for col, val in enumerate(vals):
            coord = chr(ord("A") + col) + str(index)
            cells.append(f'<c r="{coord}" t="inlineStr"><is><t>{escape(val)}</t></is></c>')
        return f'<row r="{index}">' + "".join(cells) + "</row>"

    return fixture_zip([
        ("[Content_Types].xml", f'<Types xmlns="{ct}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
         '<Default Extension="xml" ContentType="application/xml"/>'
         '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
         '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>'),
        ("_rels/.rels", f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>'),
        ("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'),
        ("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{pkg}"><Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'),
        ("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><dimension ref="A1:H3"/><sheetData>'
         + xml_row(1, qc.EXPECTED_HMI_HEADER)
         + xml_row(2, ("11", "a", "", contacts("99"), contacts("12", "12", "-"), "", "", ""))
         + xml_row(3, ("12", "b", "", contacts("11"), "n/a", "", "", ""))
         + "</sheetData></worksheet>"),
    ])


class FishHMIOutputTopologyTest(unittest.TestCase):
    def test_output_only_direction_uint64_multiplicity(self):
        high = (1 << 64) - 1
        class NoInput(dict):
            def __getitem__(self, key):
                if key == "inputs":
                    raise AssertionError("input field accessed")
                return super().__getitem__(key)
        rows = [NoInput(row(str(high), contacts(7, 7, 9, "-", 9.0))),
                NoInput(row("7", "n/a")),
                NoInput(row("9", contacts(7, 9)))]
        g = topology.build_graph(rows)
        self.assertEqual(g.ids.dtype, np.uint64)
        self.assertEqual(raw_pairs(g), {(high, 7): 2, (high, 9): 1, (9, 7): 1, (9, 9): 1})
        self.assertEqual(g.output_counters["contacts"], 7)
        self.assertEqual(g.output_counters["identified_contacts"], 5)
        self.assertEqual(g.output_counters["unknown_contacts"], 1)
        self.assertEqual(g.output_counters["malformed_contacts"], 1)
        self.assertEqual(g.output_counters["self_contacts"], 1)
        self.assertEqual(g.output_counters["missing_rows"], 1)
        self.assertNotIn(999, g.ids.tolist())

    def test_missing_unlisted_and_invalid_rows(self):
        g = topology.build_graph([
            row("1", contacts("2", "3", "-", 4.0)),
            row("2", "n/a"), row("4", "[]"), row("5", "[(bad)]"),
            row(1.0, contacts("2")), row(1 << 53, contacts("2")),
        ])
        r = topology.coverage(g, g.ids)
        self.assertEqual(r["vertex_output_row_states"],
                         {"complete": 1, "missing": 1, "malformed": 0, "unlisted": 1})
        self.assertEqual(r["parsed_rows_with_unknown_or_malformed_contacts"], 1)
        self.assertEqual(g.workbook_counters["invalid_query_rows"], 2)
        self.assertEqual(g.output_counters["empty_complete_rows"], 1)
        self.assertEqual(g.output_counters["malformed_rows"], 1)
        self.assertEqual(topology.matrix_summary(g.counts)["ordered_pairs_without_observed_positive_contact"], 7)

    def test_duplicate_query_refused_and_empty_graph(self):
        with self.assertRaises(qc.Refusal):
            topology.build_graph([row(1, contacts(2)), row("1", "n/a")])
        for rows in ([], [row(1, "n/a")], [row(1, contacts("-", 2.0))]):
            with self.assertRaises(qc.Refusal):
                topology.build_graph(rows)

    def test_deterministic_bounded_directed_induction(self):
        rows = [row(100, contacts(*range(1, 81))),
                row(1, contacts(2, 2, 100)), row(2, contacts(100)),
                row(1000, contacts(100)), row(1001, contacts(1002))]
        g = topology.build_graph(rows)
        selected = topology.select_induced(g)
        self.assertEqual(len(selected.source_ids), topology.NODE_LIMIT)
        self.assertEqual(int(selected.source_ids[selected.root]), 100)
        self.assertEqual(selected.source_ids.tolist(), list(range(1, 64)) + [100])
        self.assertEqual(raw_pairs(selected)[(1, 2)], 2)
        self.assertNotIn(1000, selected.source_ids.tolist())
        counts = topology.boundary_counts(g, selected)
        self.assertEqual(counts["from_inside_to_outside"]["observed_directed_pairs"], 17)
        self.assertEqual(counts["from_outside_to_inside"]["observed_directed_pairs"], 1)
        self.assertEqual(sum(v["observed_identified_contact_multiplicity"] for v in counts.values()),
                         g.output_counters["identified_contacts"])
        # Input row order and contact order cannot change frozen ID ordering,
        # selected vertices or canonical observed-subgraph digest.
        reversed_rows = list(reversed(rows))
        reversed_rows[-1] = row(100, contacts(*reversed(range(1, 81))))
        other = topology.select_induced(topology.build_graph(reversed_rows))
        self.assertEqual(topology.private_subset_digest(selected),
                         topology.private_subset_digest(other))

    def test_directed_tie_and_no_padding(self):
        g = topology.build_graph([row("50", contacts("51")),
                                  row("1", contacts("2")),
                                  row("3", contacts("1"))])
        selected = topology.select_induced(g)
        self.assertEqual(selected.source_ids.tolist(), [1, 2])
        self.assertEqual(int(selected.source_ids[selected.root]), 1)
        self.assertEqual(raw_pairs(selected), {(1, 2): 1})

    def test_binary_transport_and_disconnected_control(self):
        g = topology.build_graph([row(1, contacts(2, 2, 2)),
                                  row(2, contacts(3)), row(3, "n/a")])
        s = topology.select_induced(g)
        before = raw_pairs(s)
        result = topology.transport_control(s)
        self.assertTrue(result["dense_sparse_exact"])
        self.assertTrue(result["disconnection_control_passed"])
        self.assertTrue(result["nonvacuous_distinct_downstream"])
        self.assertEqual(result["forward"][0]["active_vertices"], 1)
        self.assertEqual(result["forward"][1]["active_vertices"], 1)
        self.assertEqual(result["forward"][2]["active_vertices"], 0)
        self.assertTrue(all(r["active_vertices"] == 0 for r in result["no_edges"]))
        self.assertEqual(raw_pairs(s), before)
        self.assertNotIn((2, 1), before)
        self.assertTrue(result["not_neuronal_activity"])

    def test_self_only_not_nonvacuous(self):
        s = topology.select_induced(topology.build_graph([row(1, contacts(1, 1))]))
        self.assertEqual(raw_pairs(s), {(1, 1): 2})
        self.assertFalse(topology.transport_control(s)["nonvacuous_distinct_downstream"])

    def test_limits_and_exact_qc_accounting(self):
        rows = [row(1, contacts(2, 3)), row(2, "n/a")]
        for key, limit in (("MAX_QUERY_ROWS", 1), ("MAX_OUTPUT_CONTACTS", 1),
                           ("MAX_GRAPH_VERTICES", 2)):
            with patch.object(topology, key, limit):
                with self.assertRaises(qc.Refusal):
                    topology.build_graph(rows)
        g = topology.build_graph(rows)
        good = {"workbook": dict(g.workbook_counters), "outputs": dict(g.output_counters)}
        topology.check_qc_counters(g, good)
        good["outputs"]["identified_contacts"] += 1
        with self.assertRaises(qc.Refusal):
            topology.check_qc_counters(g, good)

    def test_pinned_report_and_archive_end_to_end_synthetic(self):
        archive = fixture_zip([(topology.WORKBOOK, xlsx_fixture()),
                               ("HMI_analysis/src/unsafe.py", b"raise Exception('never execute')")])
        pin = {"size": len(archive), "generation": "synthetic",
               "md5": hashlib.md5(archive, usedforsecurity=False).hexdigest(),
               "sha256": hashlib.sha256(archive).hexdigest()}
        records = [row("11", contacts("12", "12", "-")), row("12", "n/a")]
        g = topology.build_graph(records)
        hmi_report = {"HMI": {"pins": pin, "contacts": {
            "directions_not_summed": True, "outputs": g.output_counters,
            "workbook": g.workbook_counters, "inputs": "must not be used"}}}
        raw_report = json.dumps(hmi_report).encode()
        with patch.dict(qc.PINS, {"HMI": pin}), \
             patch.object(topology, "QC_REPORT_SHA256", hashlib.sha256(raw_report).hexdigest()), \
             patch.object(topology, "QC_REPORT_BLOB", topology.git_blob(raw_report)), \
             patch.object(topology, "verify_source_pins") as verify:
            result = topology.run(bytes_path(archive), bytes_path(raw_report))
            verify.assert_called_once()
            self.assertTrue(result["prior_output_only_qc_counters_exact"])
            self.assertEqual(result["outputs"]["identified_contacts"], 2)
            self.assertEqual(result["outputs"]["unknown_contacts"], 1)
            self.assertEqual(result["induced_observed_graph"]["observed_directed_pairs"], 1)
            self.assertFalse(result["functional_integration_ready"])
            self.assertTrue(result["inputs_not_summed_or_joined"])
            self.assertNotIn("source_ids", result)
            # The public CLI output must serialize aggregate-only native values.
            self.assertEqual(json.loads(json.dumps(result))["outputs"],
                             result["outputs"])
            with self.assertRaises(qc.Refusal):
                topology.run(bytes_path(archive + b"x"), bytes_path(raw_report))
            with self.assertRaises(qc.Refusal):
                topology.load_qc_report(bytes_path(raw_report + b"x"))

    def test_blob_binding(self):
        data = b"abc\n"
        topology.verify_exact_blob(data, topology.git_blob(data))
        with self.assertRaises(qc.Refusal):
            topology.verify_exact_blob(data.replace(b"\n", b"\r\n"), topology.git_blob(data))


if __name__ == "__main__":
    unittest.main()
