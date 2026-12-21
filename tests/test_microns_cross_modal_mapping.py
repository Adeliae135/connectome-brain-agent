from data.empirical.microns.cross_modal_mapping import build_mapping_report


def valid_row(**updates):
    row = {
        "mapping_id": "map-001",
        "source_dataset": "dandi:000402",
        "source_release": "0.230307.2132",
        "source_cell_id": "functional-cell-17",
        "target_datastack": "minnie65_public",
        "target_materialization_version": 1926,
        "target_root_id": "864691136968109774",
        "evidence_type": "published_cross_reference",
        "evidence_reference": "https://example.org/paper-or-table",
        "review_status": "verified",
    }
    row.update(updates)
    return row


def test_verified_mapping_is_reported_separately_from_candidates():
    report = build_mapping_report({
        "mappings": [
            valid_row(),
            valid_row(mapping_id="map-002", review_status="candidate"),
        ]
    })
    assert report["verified_mapping_count"] == 1
    assert report["candidate_mapping_count"] == 1
    assert report["rejected_mapping_count"] == 0


def test_numeric_similarity_does_not_replace_required_evidence():
    row = valid_row(evidence_type="other_documented_evidence")
    report = build_mapping_report({"mappings": [row]})
    assert report["rejected_mapping_count"] == 1
    assert "missing_or_empty:evidence_description" in report["rejected_mappings"][0]["errors"]


def test_duplicate_mapping_ids_are_rejected():
    report = build_mapping_report({
        "mappings": [valid_row(), valid_row(source_cell_id="different-cell")]
    })
    assert report["verified_mapping_count"] == 1
    assert report["rejected_mapping_count"] == 1
    assert report["duplicate_mapping_id_count"] == 1


def test_invalid_root_ids_and_materialization_versions_are_rejected():
    report = build_mapping_report({
        "mappings": [valid_row(target_root_id="0", target_materialization_version=-1)]
    })
    assert report["rejected_mapping_count"] == 1
    errors = report["rejected_mappings"][0]["errors"]
    assert "invalid:target_root_id" in errors
    assert "invalid:target_materialization_version" in errors


def test_candidate_is_never_counted_as_verified_ground_truth():
    report = build_mapping_report({
        "mappings": [valid_row(review_status="candidate")]
    })
    assert report["verified_mapping_count"] == 0
    assert report["candidate_mapping_count"] == 1


def test_non_object_mapping_is_reported_not_crashing():
    report = build_mapping_report({"mappings": ["not-a-record"]})
    assert report["rejected_mapping_count"] == 1
    assert report["rejected_mappings"][0]["errors"] == ["row_not_object"]
