"""Portable receipt-only regression for the Fish1 TEN annotation coverage audit.

No raw ZIP read, archived code execution, source-derived identity or biological
inference. Check historical bytes and aggregate arithmetic independently.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = "data/empirical/fish1_static/"
RESEARCH = DATA + "ten_annotation_coverage_research_archive/"
REPORT = DATA + "ten_annotation_coverage_actual.json"
REPORT_PIN = (3945, "b96ca2d7873a9c5154682da024c22f4d00981b6ec93c6c7ca93838728eef9877")
PAIR_PIN = (5148, "166cb0b9705673fc4a9ce993e08cc5cacf51b5c94a67f7f395ea36c61167a72d")
QC_PIN = (4777, "bf604d139fbbd1f52a735876494eaadad2735fd597a61d459979720c1bfb8b3b")
HELPERS = {
    "static_qc": "8a3b0c2a1b5ccf99de599424ba61374fd022ce9f16a09869ca22db899f539421",
    "pair_crosscheck": "6d1a4bf3fd64526301647744e69c4072ec54c6c6ebcbb8d414b0ec39f4fa5405",
}
RESEARCH_PINS = {
    "PROTOCOL.json": (7941, "b68b444e39dff208c1461b4e98c4058ee20b55d2edb4678cbc74a74d4e926e32"),
    "fish1_ten_annotation_coverage.py.txt": (21167, "ccd0be4f38874634ac08e1b432eebee1f17c950bb26620ef4c11aee44af45e56"),
    "test_fish1_ten_annotation_coverage.py.txt": (10328, "4acf55a64a78a8b5f682d81f697aecd75e32555555aaace852408cb089fabf72"),
}
ARCHIVE = {"generation": "1777086199106112", "size": 3487626,
           "md5": "d7a4e02a30f9ea60edb809cc2ed730b6",
           "sha256": "fa18e512cdf4eaceb195ae0ee4b9812ec0c85b3a0a20969a085ac38b2da4fe92"}
MEMBERS = {
    "DMVIDs.csv": (5339, "0352765665ebd3ed9d7b8906548a4ddae93960def7e79cef78d12567f34780eb"),
    "DMV_InputsIDs.csv": (1606, "5d206a120b53785f3f07ea15c2747b46fbe59ca63da2709e5f54550e0294729b"),
    "README.txt": (522, "f3a33500569aed5bdf8236ca291eb2750b4c81ef3cb5808f904c8197576c5043"),
    "TEN_cats.csv": (1505, "bd7c22fd00e0021a56017ac7424ee57f63614dc0cb3476246723fa6d14c40287"),
    "TENanalysisScript_colab.ipynb": (53561, "1a3dfae41ea0344e16aabf9b4df4966405a47d3f5a17dfaa4f1605d8ee3351dd"),
    "outgoing_synapses.csv": (742386, "d3df6c35140a12252d8f3e3a5caa10c00c1bf9e19daeb99e1d8bd4ff7ccd123b"),
    "synapse_sizes.csv": (2711012, "1ecb28d33addf70d0949802dc5de86f6c4d47e6adcf605c1a0f6da76bb141c72"),
}
GROUP_COUNTS = {
    "category_columns": 4, "category_rows": 44, "cross_group_extra_assignments": 3,
    "distinct_exactly_listed_ids": 634, "distinct_id_group_assignments": 637,
    "documented_category_columns_used": 4, "group_slots": 765,
    "ids_with_multiple_declared_groups": 3, "invalid_slots": 0, "missing_slots": 62,
    "valid_occurrences": 703, "within_group_duplicate_excess_occurrences": 66,
}
MASS = {
    "matched_outgoing_entries": 17720, "matched_positive_pairs": 12169,
    "matched_size_rows": 17904, "outgoing_entries": 17720,
    "outgoing_positive_pairs": 12169, "size_positive_pairs": 69029, "size_rows": 83323,
}
FIELDS = ("matched_positive_pairs", "matched_outgoing_entries", "matched_size_rows")
BROAD = {
    "both_endpoints_exactly_listed": (1355, 1925, 1959),
    "neither_endpoint_exactly_listed": (7195, 10704, 10801),
    "source_only_exactly_listed": (3442, 4824, 4874),
    "target_only_exactly_listed": (177, 267, 270),
}
STATUS = {
    "base_commit": "725dfa2fdefd958b51e2630dfdbe554e96524eff",
    "status": "source_declared_annotation_coverage_completed",
    "source": "https://fish1-release.storage.googleapis.com/paper.html",
    "policy": "https://fish1-release.storage.googleapis.com/data_policy.html",
    "paper": "https://doi.org/10.1101/2025.06.10.658982",
    "scope": "Exact source-declared label memberships only, same archive; unlisted is unknown. No biological cell/region classification, absent edges, signs, efficacy, or independent replication.",
    "prior_pair_report_sha256": PAIR_PIN[1], "prior_static_qc_sha256": QC_PIN[1],
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(relative):
    return (ROOT / relative).read_bytes()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pin(raw, expected):
    need(len(raw) == expected[0] and digest(raw) == expected[1], "historical byte pin mismatch")


def unique(pairs):
    result = {}
    for k, v in pairs:
        need(k not in result, "duplicate JSON field")
        result[k] = v
    return result


def parse(raw):
    def reject(_):
        raise ValueError("nonfinite JSON")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject)


def keys(got, expected):
    need(type(got) is dict and set(got) == set(expected), "unexpected or missing receipt field")


def count_dict(got, expected):
    keys(got, expected)
    need(all(type(got[k]) is int and got[k] == v for k, v in expected.items()),
         "nonintegral or changed count")


def validate_report(r, old_pair, old_qc):
    top = set(STATUS) | {"archive", "functional_integration_ready", "group_quality",
                         "helper_source_sha256", "independent_parser_and_mask_parity",
                         "matched_coverage", "model_promotion", "positive_observation_totals",
                         "schema_version", "selected_members"}
    keys(r, top)
    need(all(r[k] == v for k, v in STATUS.items()), "receipt scope/source pin")
    need(type(r["schema_version"]) is int and r["schema_version"] == 1
         and r["functional_integration_ready"] is False and r["model_promotion"] is False
         and r["independent_parser_and_mask_parity"] is True, "qualification flags")
    need(r["archive"] == ARCHIVE and r["helper_source_sha256"] == HELPERS, "source/helper pin")
    members = {"TEN_analysis/" + k: {"size": n, "sha256": sha}
               for k, (n, sha) in MEMBERS.items()}
    need(r["selected_members"] == members, "selected source bytes/allowlist")
    # No category/mask/pair rows or identity digest, only exact schema above.
    g = r["group_quality"]
    keys(g, set(GROUP_COUNTS) | {"membership_status"})
    count_dict({k: g[k] for k in GROUP_COUNTS}, GROUP_COUNTS)
    need(g["membership_status"] == "exact_parseable_entries_only", "assignment qualification")
    need(g["group_slots"] == g["missing_slots"] + g["invalid_slots"] + g["valid_occurrences"]
         and g["valid_occurrences"] == g["distinct_id_group_assignments"] + g["within_group_duplicate_excess_occurrences"]
         and g["distinct_id_group_assignments"] == g["distinct_exactly_listed_ids"] + g["cross_group_extra_assignments"],
         "group accounting")
    ten = old_qc["TEN"]
    need(ten["pins"] == ARCHIVE and g["category_rows"] == ten["TEN_categories"]["rows"]
         and g["group_slots"] == 4 * g["category_rows"] + ten["DMV_ids"]["rows"]
         + ten["DMV_input_ids"]["rows"], "old static-QC denominator")
    mass = r["positive_observation_totals"]
    count_dict(mass, MASS)
    scoped = old_pair["eligible_query_source_scope"]
    need((mass["outgoing_positive_pairs"], mass["outgoing_entries"], mass["size_positive_pairs"], mass["size_rows"])
         == (old_pair["outgoing"]["positive_pairs"], old_pair["outgoing"]["eligible_soma_entries"],
             old_pair["sizes"]["positive_pairs"], old_pair["sizes"]["valid_rows"]),
         "original outgoing/size mass")
    need(tuple(mass[k] for k in FIELDS) ==
         (scoped["both_positive_pairs"], scoped["outgoing_entries_both_positive"], scoped["size_rows_both_positive"]),
         "original matched scope")
    need(mass["matched_positive_pairs"] == mass["outgoing_positive_pairs"]
         and mass["matched_outgoing_entries"] == mass["outgoing_entries"]
         and mass["size_positive_pairs"] - mass["matched_positive_pairs"] == 56860
         and mass["size_rows"] - mass["matched_size_rows"] == 65419, "positive observation partition")
    cov = r["matched_coverage"]
    keys(cov, {"status", "minimum_distinct_sources_and_targets_per_cell", "partition"})
    need(cov["status"] == "released_broad_disjoint_partition"
         and type(cov["minimum_distinct_sources_and_targets_per_cell"]) is int
         and cov["minimum_distinct_sources_and_targets_per_cell"] == 20,
         "frozen disclosure rule")
    # Actual private support counts are not exported. The receipt guard
    # confirms the reported rule, not an independent rederivation of k.
    parts = cov["partition"]
    keys(parts, BROAD)
    for label, expected in BROAD.items():
        count_dict(parts[label], dict(zip(FIELDS, expected)))
    need(all(sum(part[k] for part in parts.values()) == mass[k] for k in FIELDS),
         "broad disjoint coverage accounting")


class TestFish1TenAnnotationActual(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = read(REPORT)
        cls.report = parse(cls.raw)
        cls.old_pair = parse(read(DATA + "ten_pair_crosscheck_actual.json"))
        cls.old_qc = parse(read(DATA + "actual_structural_qc.json"))

    def test_exact_public_receipt_and_inert_archive(self):
        pin(self.raw, REPORT_PIN)
        pin(read(DATA + "ten_pair_crosscheck_actual.json"), PAIR_PIN)
        pin(read(DATA + "actual_structural_qc.json"), QC_PIN)
        for filename, expected in RESEARCH_PINS.items():
            pin(read(RESEARCH + filename), expected)
        self.assertEqual(digest(read("scripts/fish1_static_qc.py")), HELPERS["static_qc"])
        self.assertEqual(digest(read("scripts/fish1_ten_pair_crosscheck.py")), HELPERS["pair_crosscheck"])
        # Historical code/test fixtures are text only, never imported here.
        protocol = parse(read(RESEARCH + "PROTOCOL.json"))
        self.assertIsNone(protocol["actual_result"])
        self.assertEqual(protocol["status"], "prospectively_frozen_before_any_annotation_numeric_source_read")
        self.assertEqual(protocol["fabricated_test_result"]["passed"], 15)
        self.assertEqual(protocol["resources"]["run_count"], 1)
        self.assertIs(protocol["resources"]["network"], False)

    def test_actual_aggregate_scope_and_conservation(self):
        validate_report(self.report, self.old_pair, self.old_qc)

    def test_changed_counts_and_scope_refused(self):
        for group, key, value in (
            ("group_quality", "valid_occurrences", 704),
            ("group_quality", "invalid_slots", False),
            ("positive_observation_totals", "matched_size_rows", 17720),
            ("matched_coverage", "minimum_distinct_sources_and_targets_per_cell", 19),
        ):
            report = deepcopy(self.report)
            report[group][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_report(report, self.old_pair, self.old_qc)
        for key in ("model_promotion", "functional_integration_ready"):
            report = deepcopy(self.report)
            report[key] = True
            with self.assertRaises(ValueError):
                validate_report(report, self.old_pair, self.old_qc)
        report = deepcopy(self.report)
        report["matched_coverage"]["partition"]["target_only_exactly_listed"]["matched_positive_pairs"] += 1
        with self.assertRaises(ValueError):
            validate_report(report, self.old_pair, self.old_qc)

    def test_extra_identity_field_and_byte_mutations_refused(self):
        report = deepcopy(self.report)
        report["source_ids"] = [1, 2]
        with self.assertRaises(ValueError):
            validate_report(report, self.old_pair, self.old_qc)
        report = deepcopy(self.report)
        report["matched_coverage"]["partition"]["raw_group_1"] = {}
        with self.assertRaises(ValueError):
            validate_report(report, self.old_pair, self.old_qc)
        with self.assertRaises(ValueError):
            pin(self.raw + b"\n", REPORT_PIN)
        with self.assertRaises(ValueError):
            parse(b'{"a": 1, "a": 2}')
        with self.assertRaises(ValueError):
            parse(b'{"a": NaN}')


if __name__ == "__main__":
    unittest.main()
