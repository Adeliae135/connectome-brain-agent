"""Synthetic, raw-data-free tests for the bounded Fish1 static QC contract."""
from __future__ import annotations

import hashlib
import io
import stat
import unittest
from unittest.mock import patch
import warnings
import zipfile

from scripts import fish1_static_qc as qc


def archive(entries, *, compression=zipfile.ZIP_STORED):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", compression=compression) as zf:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for name, value in entries:
                zf.writestr(name, value)
    return data.getvalue()


def inspect(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        return qc.safe_zip(zf)


def contact_row(query, inputs=None, outputs=None):
    return {"Cell ID": query, "inputs": inputs, "outputs": outputs}


def ten_row(query, syn, soma):
    return {"query_neuron": query, "incoming_synapses": syn,
            "incoming_with_soma": soma}


from xml.sax.saxutils import escape

# Minimal OOXML fixture generated in memory, no temporary files.
def workbook_fixture(value, header=qc.EXPECTED_HMI_HEADER):
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkgrel = "http://schemas.openxmlformats.org/package/2006/relationships"
    ctype = "http://schemas.openxmlformats.org/package/2006/content-types"
    def row_xml(index, vals):
        cells = []
        for col, val in enumerate(vals):
            coord = chr(ord("A") + col) + str(index)
            if val is None:
                cells.append(f'<c r="{coord}"/>')
            elif val.startswith("="):
                cells.append(f'<c r="{coord}"><f>{escape(val[1:])}</f><v>2</v></c>')
            else:
                cells.append(f'<c r="{coord}" t="inlineStr"><is><t>{escape(val)}</t></is></c>')
        return f'<row r="{index}">' + "".join(cells) + "</row>"
    return archive([
        ("[Content_Types].xml",
         f'<Types xmlns="{ctype}"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
         '<Default Extension="xml" ContentType="application/xml"/>'
         '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
         '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>'),
        ("_rels/.rels",
         f'<Relationships xmlns="{pkgrel}"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>'),
        ("xl/workbook.xml",
         f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'),
        ("xl/_rels/workbook.xml.rels",
         f'<Relationships xmlns="{pkgrel}"><Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>'),
        ("xl/worksheets/sheet1.xml",
         f'<worksheet xmlns="{ns}"><dimension ref="A1:H2"/><sheetData>'
         + row_xml(1, header)
         + row_xml(2, ("101", "x", None, value, "[]", None, None, None))
         + "</sheetData></worksheet>"),
    ])


class FishStaticQCTest(unittest.TestCase):
    def test_archive_crc_and_paths(self):
        blob = archive([("dir/", b""), ("dir/a.csv", b"abc")])
        self.assertEqual(set(inspect(blob)), {"dir/a.csv"})
        for name in ("/abs", "../escape", "x/../y", "x//y", "C:/a",
                     "x/./z", "x. /a", "x/trailing."):
            with self.subTest(name=name):
                with self.assertRaises(qc.Refusal):
                    inspect(archive([(name, b"data")]))
        # ZipFile writing normalizes native Windows separators. Mutate the
        # valid fixture's equal-length filename bytes in both ZIP headers.
        data = bytearray(archive([("x/y", b"data")]))
        local = data.index(b"PK\x03\x04") + 30
        central = data.index(b"PK\x01\x02") + 46
        for offset in (local, central):
            self.assertEqual(data[offset:offset + 3], b"x/y")
            data[offset:offset + 3] = b"x\\y"
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            self.assertEqual(zf.infolist()[0].orig_filename, "x\\y")
        with self.assertRaises(qc.Refusal):
            inspect(bytes(data))
        for items in ([("x", b"a"), ("x", b"b")],
                      [("X", b"a"), ("x", b"b")],
                      [("é", b"a"), ("e\u0301", b"b")],
                      [("x", b"a"), ("x/y", b"b")]):
            with self.subTest(items=items):
                with self.assertRaises(qc.Refusal):
                    inspect(archive(items))
        with self.assertRaises(qc.Refusal):
            qc._safe_member_name("nul\0hidden", False)

    def test_archive_links_caps_and_encryption(self):
        link = zipfile.ZipInfo("link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        with self.assertRaises(qc.Refusal):
            inspect(archive([(link, b"target")]))
        with patch.object(qc, "MAX_ENTRIES", 1):
            with self.assertRaises(qc.Refusal):
                inspect(archive([("a", b"a"), ("b", b"b")]))
        with patch.object(qc, "MAX_MEMBER", 3):
            with self.assertRaises(qc.Refusal):
                inspect(archive([("a", b"1234")]))
        with patch.object(qc, "MAX_EXPANDED", 3):
            with self.assertRaises(qc.Refusal):
                inspect(archive([("a", b"12"), ("b", b"34")]))
        with patch.object(qc, "MAX_RATIO", 2):
            with self.assertRaises(qc.Refusal):
                inspect(archive([("a", b"0" * 10000)], compression=zipfile.ZIP_DEFLATED))
        # Tamper encryption flag in both local and central headers.
        data = bytearray(archive([("a", b"hello")]))
        local = data.index(b"PK\x03\x04")
        central = data.index(b"PK\x01\x02")
        data[local + 6] |= 1
        data[central + 8] |= 1
        with self.assertRaises(qc.Refusal):
            inspect(bytes(data))

    def test_crc_tamper(self):
        data = bytearray(archive([("a", b"SYNTHTEST")]))
        data[data.index(b"SYNTHTEST")] ^= 1
        with self.assertRaises(qc.Refusal):
            inspect(bytes(data))

    def test_exact_pins(self):
        class Input:
            def __init__(self, data):
                self.data = data
            def open(self, mode):
                self.assert_mode = mode
                return io.BytesIO(self.data)
        body = b"sample archive"
        pin = {"size": len(body),
               "md5": hashlib.md5(body, usedforsecurity=False).hexdigest(),
               "sha256": hashlib.sha256(body).hexdigest()}
        with patch.dict(qc.PINS, {"TEN": pin}):
            self.assertEqual(qc.read_pinned(Input(body), "TEN"), body)
            for bad in (body[:-1], body+b"x", b"X"+body[1:]):
                with self.assertRaises(qc.Refusal):
                    qc.read_pinned(Input(bad), "TEN")
        with patch.dict(qc.PINS, {"TEN": {**pin, "sha256": "0"*64}}):
            with self.assertRaises(qc.Refusal):
                qc.read_pinned(Input(body), "TEN")

    def test_exact_id(self):
        self.assertEqual(qc.exact_id("18446744073709551615"), (1<<64)-1)
        self.assertEqual(qc.exact_id(0, allow_zero=True), 0)
        for bad in (True, 1.0, "1.0", "1e3", "-1", " 1", "0", 0, -1,
                    "18446744073709551616", "１２", "1_000", None):
            with self.subTest(bad=bad), self.assertRaises(qc.Refusal):
                qc.exact_id(bad)

    def test_numpy_sequence(self):
        self.assertEqual(qc.numpy_int_sequence("[1  2\n2]").values, (1, 2, 2))
        self.assertEqual(qc.numpy_int_sequence("1 2").values, (1, 2))
        self.assertEqual(qc.numpy_int_sequence("[]").status, "complete")
        self.assertEqual(qc.numpy_int_sequence("").status, "missing")
        self.assertEqual(qc.numpy_int_sequence("  ").status, "missing")
        for value in ("[1 ... 9]", "1 ... 9"):
            self.assertEqual(qc.numpy_int_sequence(value).status, "truncated")
            self.assertEqual(qc.numpy_int_sequence(value).values, ())
        for value in ("[1,2]", "[1 -2]", "[1 0]", "[1 2.0]",
                      "[[1]]", "[1", "1]", "True", "1E3", "1 .... 2", "\ud800"):
            self.assertEqual(qc.numpy_int_sequence(value).status, "malformed")
        with patch.object(qc, "MAX_LIST_ITEMS", 1):
            self.assertEqual(qc.numpy_int_sequence("1 2").status, "malformed")
        with patch.object(qc, "MAX_LIST_BYTES", 2):
            self.assertEqual(qc.numpy_int_sequence("[1]").status, "malformed")

    def test_ten_rows_truncation_missing_and_multiplicity(self):
        rows = [
            ten_row("1", "[8 8 9]", "[8 8]"),
            ten_row("2", "[1 1 ... 9]", "[1]"),
            ten_row("3", "[4 5]", ""),
            ten_row("4", "[4]", "[]"),
            ten_row("5", "[7]", "[7 7]"),
            ten_row("6", "[1.0]", "[1]"),
            ten_row("0", "[2]", "[2]"),
        ]
        x = qc.ten_direction(rows, "incoming")
        self.assertEqual(x["rows"], 7)
        self.assertEqual(x["unique_query_ids"], 6)
        self.assertEqual(x["truncated_rows"], 1)
        self.assertEqual(x["missing_rows"], 1)
        self.assertEqual(x["malformed_rows"], 1)
        self.assertEqual(x["invalid_query"], 1)
        self.assertEqual(x["complete_rows"], 3)
        self.assertEqual(x["synapse_entries"], 7)
        self.assertEqual(x["with_soma_entries"], 4)
        self.assertEqual(x["with_soma_list_missing_rows"], 1)
        self.assertEqual(x["with_soma_explicit_empty_rows"], 1)
        self.assertEqual(x["with_soma_non_subset_rows"], 1)
        self.assertEqual(x["with_soma_not_in_synapse_entries"], 1)

    def test_mapping_no_bijective_guess(self):
        rows = [{"lores_id": str(a), "hires_id_agglo": str(b)}
                for a, b in [(1, 4), (2, 4), (1, 5), (1, 4), (3, 0)]]
        x = qc.id_mapping(rows)
        self.assertEqual(x["valid_rows"], 4)
        self.assertEqual(x["invalid_rows"], 1)
        self.assertEqual(x["duplicate_valid_pairs"], 1)
        self.assertEqual(x["hires_with_multiple_lores"], 1)
        self.assertEqual(x["lores_with_multiple_hires"], 1)

    def test_contact_grammar_and_types(self):
        text = "[(123, '0', '8', 9, 'size'), ('-', 1, 2, 3, 'size'),]"
        seq = qc.contact_sequence(text)
        self.assertEqual(seq.status, "complete")
        self.assertEqual(qc.contact_endpoint(seq.records[0]), ("identified", 123))
        self.assertEqual(qc.contact_endpoint(seq.records[1]), ("unknown", None))
        for text in ("[(1.0, 2, 3, 4, '')]", "[(0,2,3,4,'')]",
                     "[('1e3',2,3,4,'')]", "[(1,2.0,3,4,'')]",
                     "[(1,'2.0',3,4,'')]", "[(1,-2,3,4,'')]",
                     "[('-', 'bad', 2, 3, '')]", "[(18446744073709551616,2,3,4,'')]"):
            seq = qc.contact_sequence(text)
            self.assertEqual(seq.status, "complete", text)
            self.assertEqual(qc.contact_endpoint(seq.records[0]), ("malformed", None), text)
        self.assertEqual(qc.contact_sequence("[]").records, ())
        self.assertEqual(qc.contact_sequence("").status, "missing")
        self.assertEqual(qc.contact_sequence(None).status, "missing")
        self.assertEqual(qc.contact_sequence("n/a").status, "missing")
        self.assertEqual(qc.contact_sequence(" N/A ").status, "missing")

    def test_contact_invalid_grammar_and_caps(self):
        for value in (
            "[(True,2,3,4,'')]", "[(1,2,3,4)]", "[(1,2,3,4,'',6)]",
            "[[1,2,3,4,'']]", "((1,2,3,4,''),)", "[(1+2,2,3,4,'')]",
            "[(1,2,3,4,'a' 'b')]", "[(f'x',2,3,4,'')]",
            "[(1,2,3,4, __import__('os'))]", "[(1,2,{3},4,'')]",
            "[(0x1,2,3,4,'')]", "[(+1,2,3,4,'')]", "[...]", "nan",
            "[[(1,2,3,4,'')]]", "(" * 10000, "\ud800",
        ):
            with self.subTest(value=value[:60]):
                self.assertEqual(qc.contact_sequence(value).status, "malformed")
        with patch.object(qc, "MAX_LIST_BYTES", 3):
            self.assertEqual(qc.contact_sequence("[(1,2,3,4,'')]").status, "malformed")
        with patch.object(qc, "MAX_CONTACTS", 1):
            self.assertEqual(qc.contact_sequence("[(1,2,3,4,''),(2,3,4,5,'')]").status, "malformed")
        with patch.object(qc, "MAX_LITERAL_CHARS", 3):
            self.assertEqual(qc.contact_sequence("[(1,2,3,4,'long')]").status, "malformed")

    def test_hmi_directions_separate(self):
        rows = [
            contact_row("101", "[(102,0,2,3,''),(102,0,2,3,''),('-',0,2,3,'')]", "[]"),
            contact_row(102, None, "[(101,1,2,3,''),(1.0,1,2,3,''),('-',1,2,3,'')]"),
            contact_row(103, None, None),
            contact_row(1<<53, "[(1,2,3,4,'')]", None),
        ]
        x = qc.hmi_descriptive(rows)
        self.assertEqual(x["workbook"]["unique_query_ids"], 3)
        self.assertEqual(x["workbook"]["invalid_query_rows"], 1)
        self.assertEqual(x["inputs"]["contacts"], 3)
        self.assertEqual(x["inputs"]["identified_contacts"], 2)
        self.assertEqual(x["inputs"]["unknown_contacts"], 1)
        self.assertEqual(x["inputs"]["distinct_identified_directed_pairs"], 1)
        self.assertEqual(x["outputs"]["contacts"], 3)
        self.assertEqual(x["outputs"]["identified_contacts"], 1)
        self.assertEqual(x["outputs"]["unknown_contacts"], 1)
        self.assertEqual(x["outputs"]["malformed_contacts"], 1)
        self.assertEqual(x["outputs"]["empty_complete_rows"], 1)
        self.assertEqual(x["identified_pair_overlap_between_direction_tables"], 1)
        self.assertTrue(x["directions_not_summed"])
        self.assertNotIn("contacts", x)

    def test_csv_strict_and_headerless(self):
        data = archive([("a.csv", b"a,b\n1,2\n"), ("ids.csv", b"12\n13\n0\n")])
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            self.assertEqual(list(qc.csv_rows(zf, "a.csv", ("a",))), [{"a": "1", "b": "2"}])
            ids = qc.headerless_ids(zf, "ids.csv")
            self.assertEqual(ids["rows"], 3)
            self.assertEqual(ids["unique_valid_ids"], 2)
            self.assertEqual(ids["invalid_rows"], 1)
        for content in (b"a,a\n1,2\n", b"a,b\n1\n", b"a,b\n1,2,3\n", b"a,b\n\"1,2\n"):
            with zipfile.ZipFile(io.BytesIO(archive([("a.csv", content)]))) as zf:
                with self.assertRaises(qc.Refusal):
                    list(qc.csv_rows(zf, "a.csv", ("a",)))

    def test_workbook_read_only_and_formula_refusal(self):
        rows = list(qc.hmi_workbook_rows(workbook_fixture("[(99,0,2,3,'')]")))
        self.assertEqual(len(rows), 1)
        self.assertEqual(qc.hmi_descriptive(rows)["inputs"]["identified_contacts"], 1)
        with self.assertRaises(qc.Refusal):
            list(qc.hmi_workbook_rows(workbook_fixture("=1+1")))
        with self.assertRaises(qc.Refusal):
            list(qc.hmi_workbook_rows(workbook_fixture("[]", tuple("FAIL" for _ in range(8)))))
        with self.assertRaises(qc.Refusal):
            list(qc.hmi_workbook_rows(archive([("x.xml", b"<!DOCTYPE x [<!ENTITY a 'x'>]><x/>")])))
        with self.assertRaises(qc.Refusal):
            list(qc.hmi_workbook_rows(archive([("x.rels", b'<Relationship TargetMode="Ext&#101;rnal"/>')])))


    def test_full_archive_summary_with_synthetic_pins(self):
        ten = archive([
            ("TEN_analysis/incoming_synapses.csv",
             b'query_neuron,incoming_synapses,incoming_with_soma\n1,[8 9],\n2,[8 ... 9],[8]\n'),
            ("TEN_analysis/outgoing_synapses.csv",
             b'query_neuron,outgoing_synapses,outgoing_with_soma\n3,5 5,[5]\n'),
            ("TEN_analysis/agglomerated_segments_and_soma_ids.csv",
             b'lores_id,hires_id_agglo\n1,5\n2,5\n3,0\n'),
            ("TEN_analysis/synapse_sizes.csv",
             b'pre_neuron_id,bbx,bby,bbz,post_id\n1,2,3,4,5\n'),
            ("TEN_analysis/DMVIDs.csv", b'1\n2\n'),
            ("TEN_analysis/DMV_InputsIDs.csv", b'3\n'),
            ("TEN_analysis/TEN_cats.csv", b'category\nx\n'),
            ("TEN_analysis/README.txt", b'No code executed.'),
        ])
        hmi = archive([
            ("HMI_analysis/data/em_zfish1_dataframe.xlsx",
             workbook_fixture("[(99,0,2,3,'')]")),
            ("HMI_analysis/data/cave_somas_in_big_box.csv",
             b'id,created,superceded_id,valid,classification_system,cell_type,pt_supervoxel_id,pt_root_id,pt_position,_x,_y,_z,_cell_id\n'
             b'1,,,,,,,,,,,,\n'),
            ("HMI_analysis/src/zfish/graph/build.py", b'raise RuntimeError("must not run")'),
        ])

        class Input:
            def __init__(self, data):
                self.data = data
            def open(self, mode):
                return io.BytesIO(self.data)

        def pin(blob):
            return {"size": len(blob), "generation": "synthetic",
                    "md5": hashlib.md5(blob, usedforsecurity=False).hexdigest(),
                    "sha256": hashlib.sha256(blob).hexdigest()}

        with patch.dict(qc.PINS, {"TEN": pin(ten), "HMI": pin(hmi)}):
            x = qc.run(Input(ten), Input(hmi))
        self.assertEqual(x["TEN"]["incoming"]["truncated_rows"], 1)
        self.assertEqual(x["TEN"]["incoming"]["synapse_entries"], 2)
        self.assertEqual(x["TEN"]["incoming"]["with_soma_list_missing_rows"], 1)
        self.assertEqual(x["TEN"]["mapping"]["valid_rows"], 2)
        self.assertEqual(x["TEN"]["synapse_sizes"]["rows"], 1)
        self.assertEqual(x["HMI"]["contacts"]["inputs"]["identified_contacts"], 1)
        self.assertEqual(x["HMI"]["cached_soma"]["rows"], 1)
        self.assertFalse(x["functional_integration_ready"])
        self.assertEqual(x["biological_validation"], "not_established")


if __name__ == "__main__":
    unittest.main()
