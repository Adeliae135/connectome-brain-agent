import json
from unittest.mock import patch

import numpy as np
import pytest

from data.empirical.human_activity import sternberg_raw as r


def test_spike_units_keep_invalid_order_and_empty_visible():
    times = np.array([.1, .2, .201, .5, .4])
    result, valid = r.inspect_units(times, np.array([3, 3, 5]))
    assert result["declared_units"] == 3
    assert result["unit_status_counts"] == {"valid": 1, "empty": 1, "nonincreasing": 1}
    assert result["valid_spike_timestamps"] == 3 and result["isi_under_3ms_count"] == 1
    assert len(valid) == 1
    with pytest.raises(ValueError, match="coverage"):
        r.inspect_units(times, np.array([3, 4]))


def test_maintenance_half_open_by_load_exposure():
    start = np.array([0., 4., 8.])
    stop = np.array([3., 7., 11.])
    valid = r.inspect_trials(start, stop)
    result = r.maintenance_stats(start, stop, valid, np.array([1, 2, 1]),
                                 np.array([1., 5., 9.]), np.array([2., 6., 10.]),
                                 [np.array([1., 1.5, 2., 5.5, 9.])])
    assert result["valid_maintenance_trials"] == 3
    assert result["by_load"]["1"]["spike_count"] == 3
    assert result["by_load"]["1"]["pooled_rate_hz"] == 1.5
    assert result["by_load"]["2"]["spike_count"] == 1
    assert result["by_load"]["3"]["pooled_rate_hz"] is None


def test_invalid_trial_order_and_task_load():
    s = np.array([0., 1., 5.])
    e = np.array([2., 4., 6.])
    valid = r.inspect_trials(s, e)
    assert valid.tolist() == [True, False, True]
    a = r.maintenance_stats(s, e, valid, np.array([1, 2, 8]),
                            s+.1, e-.1, [])
    assert a["valid_maintenance_trials"] == 1 and a["rejected_maintenance_trials"] == 2


def test_allowlist_no_private_or_external_link_read(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("general/subject/age", data=[30])
        f.create_dataset("units/spike_times", data=[.5])
        f["units/spike_times_index"] = h5py.ExternalLink("outside.h5", "/otherwise")
        with pytest.raises(ValueError, match="allowlist"):
            r.read_numeric(f, "/general/subject/age", 10, "i")
        with pytest.raises(ValueError, match="nonlocal"):
            r.read_numeric(f, r.SPIKE_INDEX, 10, "i")
        assert r.read_numeric(f, r.SPIKE_TIMES, 10, "f").tolist() == [.5]


def test_frozen_manifest_requires_exact_provider_report():
    manifest = json.loads(r.MANIFEST.read_text())
    with patch.object(r.discovery, "discover", return_value=manifest):
        assert r.resolve_manifest()["full_file_candidate_bytes"] == r.TOTAL_BYTES
    with patch.object(r.discovery, "discover", return_value={}):
        with pytest.raises(ValueError, match="frozen"):
            r.resolve_manifest()
