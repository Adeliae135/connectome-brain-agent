"""Discover the bounded OSF source-schema fixtures without raw downloads."""
import json
from pathlib import Path

from scripts.osf_aal_qc_actual import SyntheticQC as TestOSFAALSchema


def test_actual_osf_evidence_preserves_failed_count_gate():
    root = Path(__file__).resolve().parents[1]
    path = root / "data/empirical/osf_human_aal/actual_acquisition_qc_report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["actual_source_integrity_pass"] is True
    assert report["download_verified_files"] == 11
    assert report["download_verified_bytes"] == 721570
    assert report["frozen_semantic_qc_pass"] is False
    assert report["raw_count_equivalence_established"] is False
    assert report["biological_validation_established"] is False
    assert sum(row["fractional"] for row in report["rawcounts_descriptive"]["matrices"]) == 29043
    normalized = report["normalized_only_descriptive"]
    assert normalized["all_diagonals_zero"] is True
    assert len(normalized["normalized_matrices"]) == 5
    assert all(row["dimension"] == 90 for row in normalized["normalized_matrices"])
