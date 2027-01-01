"""Fabricated schema fixtures; raw human data is not a CI dependency."""
import csv
import io
import unittest
from dataclasses import replace

from data import human_receptor_summary as s


def fabricated_lines():
    lines = [list(s.FIELDS)]
    for assay in s.ASSAYS:
        for area in s.AREAS:
            for stratum in s.STRATA:
                values = (["", "", "", "not_available"]
                          if area == "24" and stratum == "granular"
                          else ["2", "0", "0.000", "compatible_after_rounding"])
                lines.append(["1", assay, area, stratum, *values])
    return lines


def encode(lines):
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerows(lines)
    return stream.getvalue()


class HumanReceptorSchemaTests(unittest.TestCase):
    def test_exact_dimensions_and_explicit_null_roundtrip(self):
        text = encode(fabricated_lines())
        rows = s.parse_s2_schema(text)
        self.assertEqual((len(s.ASSAYS), len(s.AREAS), len(s.STRATA)), (15, 44, 4))
        self.assertEqual(len(rows), 2640)
        missing = [r for r in rows if r.mean_fmol_per_mg_protein is None]
        self.assertEqual(len(missing), 15)
        self.assertTrue(all(r.cytoarchitectonic_area == "24"
                            and r.stratum == "granular"
                            and r.sd_fmol_per_mg_protein is None
                            and r.cv_as_printed is None for r in missing))
        self.assertEqual(len(rows) - len(missing), 2625)
        self.assertEqual(s.serialize_s2_schema(rows), text)

    def test_zero_is_not_missing_and_cv_flag_is_not_recomputed(self):
        lines = fabricated_lines()
        # This fixture is not an empirical value and flags are retained, not
        # interpreted as independently validated arithmetic.
        lines[1][4:] = ["0", "0", "0.123",
                        "not_explained_by_simple_rounded_sd_over_mean"]
        text = encode(lines)
        row = s.parse_s2_schema(text)[0]
        self.assertEqual((row.mean_fmol_per_mg_protein, row.sd_fmol_per_mg_protein,
                          row.cv_as_printed, row.descriptive_cv_ratio_check),
                         (0, 0, "0.123", "not_explained_by_simple_rounded_sd_over_mean"))
        self.assertEqual(s.serialize_s2_schema(s.parse_s2_schema(text)), text)

    def test_missing_triple_cannot_be_filled_or_partially_absent(self):
        for replacement in (["0", "0", "0.000", "compatible_after_rounding"],
                            ["", "", "0.000", "not_available"],
                            ["", "", "", "compatible_after_rounding"]):
            with self.subTest(replacement=replacement):
                lines = fabricated_lines()
                target = next(row for row in lines if row[2:4] == ["24", "granular"])
                target[4:] = replacement
                with self.assertRaises(ValueError):
                    s.parse_s2_schema(encode(lines))

    def test_other_rows_cannot_be_missing_or_have_bad_numeric_text_or_flag(self):
        for replacement in (["", "", "", "not_available"], ["2", "0", "", "compatible_after_rounding"],
                            ["NaN", "0", "0.000", "compatible_after_rounding"],
                            ["02", "0", "0.000", "compatible_after_rounding"],
                            ["-2", "0", "0.000", "compatible_after_rounding"],
                            ["2", "-1", "0.000", "compatible_after_rounding"],
                            ["2", "0", "0.0", "compatible_after_rounding"],
                            ["2", "0", "1e-3", "compatible_after_rounding"],
                            ["2", "0", "0.000", "not_available"]):
            with self.subTest(replacement=replacement):
                lines = fabricated_lines()
                lines[1][4:] = replacement
                with self.assertRaises(ValueError):
                    s.parse_s2_schema(encode(lines))

    def test_reject_duplicate_removed_wrong_case_and_unknown_keys(self):
        for variant in ("duplicate", "short", "wrong_assay", "wrong_area",
                        "wrong_stratum"):
            with self.subTest(variant=variant):
                lines = fabricated_lines()
                if variant == "duplicate":
                    lines[-1] = lines[1][:]
                elif variant == "short":
                    lines.pop()
                elif variant == "wrong_assay":
                    lines[1][1] = "ampa"
                elif variant == "wrong_area":
                    lines[1][2] = "unknown"
                else:
                    lines[1][3] = "layer_4"
                with self.assertRaises(ValueError):
                    s.parse_s2_schema(encode(lines))

    def test_page_bounds_group_consistency_and_row_width(self):
        for variant in ("bad_page", "noncanonical_page", "group_split",
                        "short_row", "extra_column", "wrong_header"):
            with self.subTest(variant=variant):
                lines = fabricated_lines()
                if variant == "bad_page":
                    lines[1][0] = "25"
                elif variant == "noncanonical_page":
                    lines[1][0] = "01"
                elif variant == "group_split":
                    lines[1][0] = "2"
                elif variant == "short_row":
                    lines[1].pop()
                elif variant == "extra_column":
                    lines[1].append("x")
                else:
                    lines[0][4] = "mean_conductance"
                with self.assertRaises(ValueError):
                    s.parse_s2_schema(encode(lines))

    def test_serializer_revalidates_and_refuses_invalid_or_partial_rows(self):
        rows = s.parse_s2_schema(encode(fabricated_lines()))
        with self.assertRaises(ValueError):
            s.serialize_s2_schema(rows[:-1])
        with self.assertRaises(ValueError):
            s.serialize_s2_schema((replace(rows[0], sd_fmol_per_mg_protein=-1), *rows[1:]))
        with self.assertRaises(TypeError):
            s.serialize_s2_schema((dict(), *rows[1:]))

    def test_fabricated_schema_pass_does_not_admit_pinned_source(self):
        text = encode(fabricated_lines())
        self.assertEqual(len(s.parse_s2_schema(text)), 2640)
        with self.assertRaises(ValueError):
            s.load_pinned_s2_csv(text.encode("utf-8"))
        # A same-length unrelated payload must also fail the byte pin.
        with self.assertRaises(ValueError):
            s.load_pinned_s2_csv(b"x" * s.EXTRACTION_SIZE)
        with self.assertRaises(TypeError):
            s.load_pinned_s2_csv(text)

    def test_pinned_loader_refuses_bytes_subclass_before_decode(self):
        class OverriddenDecode(bytes):
            def decode(self, *args, **kwargs):
                raise AssertionError("untrusted decode must not run")

        with self.assertRaises(TypeError):
            s.load_pinned_s2_csv(OverriddenDecode(b"x" * s.EXTRACTION_SIZE))

    def test_csv_syntax_error_refused(self):
        with self.assertRaises(ValueError):
            s.parse_s2_schema(encode([s.FIELDS]) + '"unfinished')


if __name__ == "__main__":
    unittest.main()
