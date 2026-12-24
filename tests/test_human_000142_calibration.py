import copy
import json

import pytest

from data.empirical.human_patchseq import calibrate_000142 as c


def fixtures():
    pins = json.loads(c.source.COHORT.read_text(encoding="utf-8"))
    qc = json.loads(c.QC.read_text(encoding="utf-8"))
    return pins, qc


def test_exact_actual_raw_qc_pins():
    pins, qc = fixtures()
    assert c.validate_qc(pins, qc) == qc["files"]
    changed = copy.deepcopy(qc)
    changed["files"][0]["bytes"] += 1
    with pytest.raises(ValueError, match="pins"):
        c.validate_qc(pins, changed)


def test_mismatch_pair_counts_and_classification_fail_closed():
    _, qc = fixtures()
    a = qc["files"][0]["source_inventory"]
    c.verify_source_inventory(a, copy.deepcopy(a))
    changed = copy.deepcopy(a)
    changed["paired_samples"] += 1
    with pytest.raises(ValueError, match="inventory"):
        c.verify_source_inventory(a, changed)
    changed = copy.deepcopy(a)
    changed["waveform_classification_counts"]["candidate"] += 1
    with pytest.raises(ValueError, match="inventory"):
        c.verify_source_inventory(a, changed)


def test_summary_retains_all_insufficient_cells():
    pins, qc = fixtures()
    cells = [{**f, "passive": {"status": "insufficient_distinct_negative_levels"},
              "active_comparison": {"status": "not_eligible_passive_criteria", "parameters_optimized": False}}
             for f in qc["files"]]
    report = c.summarize(pins, qc["files"], cells)
    assert report["summary"]["source_verified_files"] == 5
    assert report["summary"]["passive_statuses"] == {"insufficient_distinct_negative_levels": 5}
    assert report["summary"]["active_compared"] == 0
    assert report["summary"]["deterministic_active_passing"] == 0
    assert report["policy"]["model_promotion"] is False
    with pytest.raises(ValueError, match="pins"):
        c.summarize(pins, qc["files"], cells[:-1])
