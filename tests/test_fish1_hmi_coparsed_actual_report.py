"""Exact actual Fish1 HMI same-workbook reconciliation receipt guard."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest

REPORT_PATH = (Path(__file__).resolve().parents[1] /
               "data/empirical/fish1_static/hmi_coparsed_reconciliation_actual.json")
SIZE = 5785
SHA256 = "69a9016938a4ab37281f48becd7c2b19ae7cd82c031628fcd37f93964c5cf6fa"
BLOB = "fc987643c3938605d7bb258e11a87efec756d861"
CATEGORIES = {"both_positive_equal": 2, "both_positive_unequal": 0,
              "input_positive_only": 1, "output_positive_only": 2,
              "neither_positive_observed": 259}
SOURCE_PIN = {"generation": "1778524806228774", "size": 1467376,
              "md5": "d7949e9619c0dec09b334f7962945daa",
              "sha256": "5507d2d32e0a111faf8a07ab69edb33f8325f4a1bbc3c74ddd5fb33f6383feca"}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def parse_receipt(raw):
    require(len(raw) == SIZE, "exact receipt size")
    require(hashlib.sha256(raw).hexdigest() == SHA256, "exact receipt SHA256")
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode()+b"\0"+raw).hexdigest()
    require(blob == BLOB, "exact Git blob")
    return json.loads(raw)


def validate_receipt(doc):
    require(doc["kind"] == "fish1_hmi_coparsed_directional_reconciliation_v1",
            "wrong diagnostic kind")
    require(doc["base_commit"] == "b20c9e3d1e28b6145e0bda395a5dcc54a616acf9",
            "pinned base")
    require(doc["source_hmi_pin"] == SOURCE_PIN, "source archive pin")
    require(doc["source_validator_blob"] == "ff36f144397c5ea3ae4878fd1d4b25e945af3a68"
            and doc["source_validator_sha256"] == "8a3b0c2a1b5ccf99de599424ba61374fd022ce9f16a09869ca22db899f539421",
            "validator pins")
    require(doc["prior_qc_report_blob"] == "ff87dd8a75ee0f41ade746c8d396b50fcabfb633"
            and doc["prior_qc_report_sha256"] == "bf604d139fbbd1f52a735876494eaadad2735fd597a61d459979720c1bfb8b3b",
            "prior aggregate QC pins")
    require(doc["same_workbook_diagnostic_not_independent_replication"] is True
            and doc["direction_contact_multiplicities_never_summed_or_unioned"] is True
            and doc["output_only_model_graph_unchanged"] is True
            and doc["prior_qc_counters_exact"] is True
            and doc["ten_hmi_cross_join"] is False, "diagnostic scope")
    require(doc["biological_validation"] == "not_established"
            and doc["functional_integration_ready"] is False
            and doc["physiological_sign_delay_weight_inferred"] is False
            and doc["individual_synapse_identity_or_coordinate_match"] == "not established",
            "no physiological or anatomical promotion")
    q = doc["source_qc"]
    require(q["workbook"] == {"rows": 999, "unique_query_ids": 999,
                              "invalid_query_rows": 0, "duplicate_query_rows": 0},
            "exact workbook accounting")
    require(q["directions_not_summed"] is True and q["identified_pair_overlap_between_direction_tables"] == 2,
            "known overlap preserved")
    for name, parsed, missing, contacts, identified, unknown, malformed, pairs in (
        ("inputs", 6, 993, 542, 137, 405, 0, 104),
        ("outputs", 44, 955, 2471, 1509, 849, 113, 1212),
    ):
        x = q[name]
        require(x["complete_rows"] == parsed and x["missing_rows"] == missing
                and x["malformed_rows"] == 0 and x["empty_complete_rows"] == 0
                and parsed+missing == 999, "no row availability inflation")
        require((x["contacts"], x["identified_contacts"], x["unknown_contacts"],
                 x["malformed_contacts"], x["distinct_identified_directed_pairs"])
                == (contacts, identified, unknown, malformed, pairs)
                and contacts == identified+unknown+malformed, "exact contact grain")
    full = doc["all_coparsed"]
    require(full["strict_literal_only"] is False
            and full["eligible_output_source_rows"] == 44 == q["outputs"]["complete_rows"]
            and full["eligible_input_target_rows"] == 6 == q["inputs"]["complete_rows"]
            and full["coparsed_ordered_pairs_including_self"] == 44*6 == 264,
            "full parsed-row denominator")
    require(full["self_ordered_pairs"] == 4 and full["self_with_positive_observation"] == 0,
            "self pair accounting")
    require(full["ordered_pair_categories"] == CATEGORIES and sum(CATEGORIES.values()) == 264,
            "exact observed-positive categories")
    require(full["both_positive_pairs"] == 2 == doc["already_disclosed_pair_overlap"]
            and full["absolute_contact_count_difference_only_both_positive"] == 0,
            "both-positive pairs/count disagreement")
    m = full["multiplicity_by_category_kept_separate"]
    require(m == {
        "both_positive_equal": {"input_observed_contacts": 3, "output_observed_contacts": 3},
        "both_positive_unequal": {"input_observed_contacts": 0, "output_observed_contacts": 0},
        "input_positive_only": {"input_observed_contacts": 1, "output_observed_contacts": 0},
        "output_positive_only": {"input_observed_contacts": 0, "output_observed_contacts": 2},
        "neither_positive_observed": {"input_observed_contacts": 0, "output_observed_contacts": 0}},
        "direction multiplicities are separate")
    strict = doc["strict_all_tuples_identified"]
    require(strict["strict_literal_only"] is True
            and strict["eligible_input_target_rows"] == 0
            and strict["eligible_output_source_rows"] == 0
            and strict["coparsed_ordered_pairs_including_self"] == 0
            and strict["both_positive_pairs"] == 0
            and strict["self_ordered_pairs"] == 0
            and strict["self_with_positive_observation"] == 0
            and strict["absolute_contact_count_difference_only_both_positive"] == 0,
            "strict stratum is EMPTY, not a passed validation")
    require(set(strict["ordered_pair_categories"]) == set(CATEGORIES)
            and all(v == 0 for v in strict["ordered_pair_categories"].values())
            and all(v == 0 for cell in strict["multiplicity_by_category_kept_separate"].values()
                    for v in cell.values()), "no strict data to qualify")
    availability = doc["positive_pair_counterpart_row_availability"]
    for name, complete_pairs, complete_contacts, missing_pairs, missing_contacts in (
        ("inputs", 3, 4, 101, 133), ("outputs", 4, 5, 1208, 1504),
    ):
        v = availability[name]
        require(v == {
            "complete": {"positive_directed_pairs": complete_pairs, "observed_contact_multiplicity": complete_contacts},
            "missing": {"positive_directed_pairs": missing_pairs, "observed_contact_multiplicity": missing_contacts},
            "malformed": {"positive_directed_pairs": 0, "observed_contact_multiplicity": 0},
            "unlisted": {"positive_directed_pairs": 0, "observed_contact_multiplicity": 0}},
            "opposite row availability remains explicit")
        require(sum(x["positive_directed_pairs"] for x in v.values())
                == q[name]["distinct_identified_directed_pairs"], "pair partition conservation")
        require(sum(x["observed_contact_multiplicity"] for x in v.values())
                == q[name]["identified_contacts"], "contact partition conservation")
        key = "input_observed_contacts" if name == "inputs" else "output_observed_contacts"
        require(sum(x[key] for x in m.values()) == complete_contacts, "co-parsed contact conservation")
    require(full["absence_interpretation"] == strict["absence_interpretation"] ==
            "not positively observed in that export; not anatomical absence", "no biological negatives")


class FishHmiCoparsedActualReceiptTest(unittest.TestCase):
    def test_exact_actual_receipt(self):
        validate_receipt(parse_receipt(REPORT_PATH.read_bytes()))

    def test_mutated_bytes_refused(self):
        raw = REPORT_PATH.read_bytes()
        with self.assertRaises(AssertionError):
            parse_receipt(raw+b" ")
        with self.assertRaises(AssertionError):
            parse_receipt(raw[:-1]+b" ")

    def test_strict_denominator_and_missingness_cannot_be_promoted(self):
        raw = parse_receipt(REPORT_PATH.read_bytes())
        changed = deepcopy(raw)
        changed["strict_all_tuples_identified"]["eligible_input_target_rows"] = 6
        with self.assertRaises(AssertionError):
            validate_receipt(changed)
        changed = deepcopy(raw)
        changed["positive_pair_counterpart_row_availability"]["outputs"]["missing"]["positive_directed_pairs"] = 0
        with self.assertRaises(AssertionError):
            validate_receipt(changed)
        changed = deepcopy(raw)
        changed["functional_integration_ready"] = True
        with self.assertRaises(AssertionError):
            validate_receipt(changed)


if __name__ == "__main__":
    unittest.main()
