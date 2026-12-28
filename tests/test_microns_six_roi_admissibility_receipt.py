"""Receipt-only checks. No original data, provider requests or model execution."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import unittest

REPORT = Path(__file__).resolve().parents[1] / "data/empirical/microns/six_roi_admissibility_receipt.json"
REPORT_LEN = 6053
REPORT_SHA256 = "c1ac13f063c0623b515431b91b6b9e991c9b5788e0a8e8b36d40307d2d39834c"
SOURCE_BLOBS = {
    "roadmap": "2ba726c57f39d0952227d389085db6a20f782f43",
    "cortical_foundation": "7499d67b19f75125f431bac46de823919a2bc433",
    "registry_snapshot": "f169d4d21ffcb91226ed69e029c64dfb44580361",
    "source_overview": "ff29dfb5f3cc22ef15e3d9e84c5bd8321f91d156",
    "coregistration_method": "e93eeb53db21b11d4df0c4ed3dafe8f68dd8aaf2",
    "scanunit_method": "e1699d2f4b65e044fdbd5579a9df1be51f3134a4",
    "cross_modal_mapping_method": "5f0165f9be1307eb21c3f760fddd67088c5c3ee3",
    "cohort_candidates": "8633a397eb3391cd5e6193cce40f70269dd622d1",
    "acquisition_initial": "4fea29aeb195c61e77fd22a99efc3fd579dd802e",
    "acquisition_second": "51b63c3f66496d6a1d89bcba7c59ae537323fceb",
    "acquisition_third": "296ce69a1c7b9a44331c6cdc55fe937e651efce9",
    "acquisition_batch": "42cc522d591d12a87683d780be420b729e5f008e",
    "six_roi_qc": "701f923d466b0fe2ad3ade8c56284bb9456314c3"
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pin(data):
    need(len(data) == REPORT_LEN and hashlib.sha256(data).hexdigest() == REPORT_SHA256,
         "receipt byte pin")


def no_duplicates(pairs):
    result = {}
    for k, v in pairs:
        need(k not in result, "duplicate receipt key")
        result[k] = v
    return result


def parse(data):
    def nonfinite(_):
        raise ValueError("nonfinite receipt")
    return json.loads(data, object_pairs_hook=no_duplicates, parse_constant=nonfinite)


def same(got, expected):
    # Exact recursive schema and scalar types: booleans are not counts.
    need(type(got) is type(expected), "receipt type mismatch")
    if type(expected) is dict:
        need(set(got) == set(expected), "unexpected or missing receipt field")
        for key, value in expected.items():
            same(got[key], value)
    else:
        need(got == expected, "receipt value mismatch")


def validate(r):
    base = {
        "schema_version": 1, "status": "documentary_admissibility_incomplete",
        "audited_base_commit": "1c67e182d15a371e0573d0d7ec51956d20c50f7a",
        "evidence_kind": "public_repository_documentary_audit_only",
    }
    need(type(r) is dict and set(r) == (set(base) | {
        "source_pins", "provider_context", "registry_snapshot", "cohort",
        "fluorescence", "structural", "qualification"}), "top-level receipt schema")
    same({k: r[k] for k in base}, base)
    sources = r["source_pins"]
    need(type(sources) is dict and set(sources) == set(SOURCE_BLOBS), "historical source roles")
    for role, blob in SOURCE_BLOBS.items():
        value = sources[role]
        need(type(value) is dict and set(value) == {"bytes", "sha256", "git_blob"}
             and type(value["bytes"]) is int and value["bytes"] > 0
             and type(value["sha256"]) is str and re.fullmatch(r"[0-9a-f]{64}", value["sha256"])
             and value["git_blob"] == blob, "historical public document pin")
    same(r["provider_context"], {
        "organism": "mouse", "source_modality": "calcium_fluorescence_and_em_coregistration",
        "dandiset": "000402", "explicitly_documented_release": "0.230307.2132",
        "documented_coregistration_materialization": 1926,
        "exact_area_layer_age_not_qualified": True,
        "provider_documentation_linked_but_not_requeried": True,
        "original_source_or_terms_reverified": False,
    })
    # Historical registry labels, not checked as current source permissions.
    same(r["registry_snapshot"], {
        "microns-cortical-mm3": {"integration_status": "metadata_registered",
                                 "license_status": "verify_per_release"},
        "microns-two-photon-dandi-000402": {"integration_status": "metadata_registered",
                                           "license_status": "verify_per_release"},
    })
    c = r["cohort"]
    same(c, {
        "documented_subject_session_cohorts": 1, "documented_scanunit_rows": 8395,
        "documented_manual_coregistration_source_rows": 19175, "documented_matched_rows": 1322,
        "documented_matched_unique_roots": 1322, "documented_selected_field_matched_rows": 566,
        "documented_candidate_rois": 6, "distinct_documented_candidate_root_strings": 6,
        "raw_identity_reverified": False, "representative_sample_or_independent_animals_qualified": False,
    })
    n = c["documented_candidate_rois"]
    f = r["fluorescence"]
    scalars = {
        "documented_qc_rois": n, "documented_sample_positions_per_roi": 40000,
        "documented_sample_positions_total": n * 40000,
        "documented_finite_strictly_increasing_trace_axis_rois": n,
        "documented_qc_artifact_digest_count": n, "distinct_documented_qc_artifact_digests": n,
        "reported_distinct_dtr_row_count": 5, "reported_dtr_row_and_column_equal_count": 5,
        "complete_common_immutable_asset_crosswalk_qualified": False,
        "quantitative_spike_or_coupling_qualified": False,
    }
    coverage = {
        "acquisition_note_digest_agreement_with_qc": 5,
        "acquisition_note_explicit_dandi_release": 4,
        "acquisition_note_explicit_dtr_row_and_column": 5,
        "acquisition_note_explicit_sample_interval": 5,
    }
    same(f, {**scalars, **{key: {"documented": count, "missing": n-count}
                            for key, count in coverage.items()},
             "pairwise_exact_timestamp_alignment": {
                 "unordered_roi_pairs": n*(n-1)//2, "qualified_pairs_from_reviewed_documents": 0,
                 "unqualified_pairs": n*(n-1)//2,
             }})
    for key in coverage:
        need(f[key]["documented"] + f[key]["missing"] == n, "coverage denominator")
    same(r["structural"], {
        "ordered_nonself_cohort_pairs": n*(n-1),
        "directed_pairs_with_qualified_same_materialization_observation_receipt": 0,
        "directed_pairs_without_qualified_observation_receipt": n*(n-1),
        "positive_observed_edge_count": None, "observed_absent_edge_count": None,
        "interpretation": "No qualified selected-cohort directional observation receipt in reviewed documents. Unqualified is not absent anatomy.",
    })
    same(r["qualification"], {
        "document_pin_verification": True, "independent_document_count_reconciliation": True,
        "independent_biological_identity_confirmation": False, "original_raw_sources_reopened": False,
        "provider_requests_made": False, "new_acquisition": False, "source_circuit_ready": False,
        "physiological_parameterization_ready": False, "functional_coupling_ready": False,
        "model_or_prediction_run": False, "model_promotion": False,
    })


class TestMicronsSixRoiAdmissibilityReceipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = REPORT.read_bytes()
        cls.receipt = parse(cls.raw)

    def test_exact_receipt_and_complete_scope(self):
        pin(self.raw)
        validate(self.receipt)

    def test_missing_or_unobserved_cannot_be_promoted(self):
        for group, key, value in (
            ("structural", "positive_observed_edge_count", 0),
            ("structural", "observed_absent_edge_count", 30),
            ("structural", "directed_pairs_with_qualified_same_materialization_observation_receipt", 1),
            ("qualification", "source_circuit_ready", True),
            ("qualification", "functional_coupling_ready", True),
            ("qualification", "model_promotion", True),
            ("cohort", "raw_identity_reverified", True),
            ("provider_context", "organism", "human"),
        ):
            r = deepcopy(self.receipt)
            r[group][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                validate(r)

    def test_denominators_and_unknown_fields_fail_closed(self):
        for key in ("acquisition_note_explicit_dandi_release",
                    "acquisition_note_explicit_dtr_row_and_column"):
            r = deepcopy(self.receipt)
            r["fluorescence"][key]["missing"] = 0
            with self.assertRaises(ValueError):
                validate(r)
        r = deepcopy(self.receipt)
        r["fluorescence"]["pairwise_exact_timestamp_alignment"]["qualified_pairs_from_reviewed_documents"] = 1
        with self.assertRaises(ValueError):
            validate(r)
        r = deepcopy(self.receipt)
        r["cohort"]["raw_ids"] = [1, 2]  # fabricated negative control only
        with self.assertRaises(ValueError):
            validate(r)
        r = deepcopy(self.receipt)
        r["source_pins"]["cohort_candidates"]["git_blob"] = "0" * 40
        with self.assertRaises(ValueError):
            validate(r)

    def test_byte_and_json_tampering_rejected(self):
        with self.assertRaises(ValueError):
            pin(self.raw + b"\n")
        with self.assertRaises(ValueError):
            parse(b'{"x":1,"x":2}')
        with self.assertRaises(ValueError):
            parse(b'{"x":NaN}')


if __name__ == "__main__":
    unittest.main()
