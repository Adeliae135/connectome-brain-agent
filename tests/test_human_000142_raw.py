import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from data.empirical.human_patchseq import raw_000142 as raw


def series(kind, num, electrode, data, rate=1000):
    obj = type(kind, (), {})()
    obj.sweep_number = num
    obj.electrode = electrode
    obj.stimulus_description = "synthetic"
    obj.rate = rate
    obj.starting_time = 0.
    obj.unit = "volts" if kind == "CurrentClampSeries" else "amperes"
    obj.data = data
    obj.conversion = 1.
    obj.offset = 0.
    return obj


def nwb():
    return SimpleNamespace(subject=SimpleNamespace(species="Homo sapiens"),
                           acquisition={}, stimulus={})


def add_pair(obj, num, step, length, *, invalid=False):
    electrode = object()
    stimulus = np.zeros(1400)
    stimulus[200:200+length] = step * 1e-12
    obj.acquisition[str(num)] = series("CurrentClampSeries", num, electrode,
                                       np.zeros(1399 if invalid else 1400))
    obj.stimulus[str(num)] = series("CurrentClampStimulusSeries", num, electrode, stimulus)


def test_duration_sign_and_rejection_counts():
    obj = nwb()
    add_pair(obj, 1, 30, 1000)
    add_pair(obj, 2, -30, 500)
    add_pair(obj, 3, 30, 1000, invalid=True)
    result = raw.inspect_nwb(obj)
    assert result["clamp_pair_inventory"] == 3
    assert result["current_clamp_pairs"] == 2
    assert sum(result["rejected_pair_counts"].values()) == 1
    assert result["paired_samples"] == 2800
    assert result["candidate_duration_sign_counts"] == {"nominal_1s_positive": 1, "other_duration_negative": 1}
    assert result["candidate_count"] == 2


def test_all_invalid_is_visible_in_inventory():
    obj = nwb()
    add_pair(obj, 1, 30, 1000, invalid=True)
    result = raw.inspect_nwb(obj)
    assert result["current_clamp_pairs"] == result["paired_samples"] == 0
    assert sum(result["rejected_pair_counts"].values()) == 1


def test_unpaired_or_nonhuman_fails_closed():
    obj = nwb()
    add_pair(obj, 1, 30, 1000)
    obj.stimulus.clear()
    with pytest.raises(ValueError, match="unpaired"):
        raw.inspect_nwb(obj)
    obj.subject.species = "Mus musculus"
    with pytest.raises(ValueError, match="human"):
        raw.inspect_nwb(obj)


def test_frozen_manifest_exact_reproduction():
    pins = json.loads(raw.COHORT.read_text(encoding="utf-8"))
    with patch.object(raw.discovery, "discover", return_value=pins):
        assert raw.resolve_manifest() == pins
    with patch.object(raw.discovery, "discover", return_value={**pins, "planned_bytes": 0}):
        with pytest.raises(ValueError, match="immutable"):
            raw.resolve_manifest()


def test_integrity_and_source_validity_separate_in_summary():
    pins = json.loads(raw.COHORT.read_text(encoding="utf-8"))
    obj = nwb()
    add_pair(obj, 1, 30, 1000)
    files = [{**a, "source_status": "invalid_source_inventory"} for a in pins["assets"]]
    files[0] = {**pins["assets"][0], "source_status": "verified", "source_inventory": raw.inspect_nwb(obj)}
    result = raw.summarize(pins, files)
    assert result["totals"]["integrity_verified_files"] == 5
    assert result["totals"]["verified_waveform_files"] == 1
    assert result["totals"]["invalid_source_inventory_files"] == 4
    assert result["totals"]["candidate_count"] == 1
    assert result["model_fitted"] is result["model_promotion"] is False
    with pytest.raises(ValueError, match="pins"):
        raw.summarize(pins, files[:-1])
