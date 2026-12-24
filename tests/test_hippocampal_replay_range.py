import numpy as np
import pytest

from data.empirical.hippocampal_replay import replay_range_probe as p


def test_typed_midpoint_window_without_raw_publication(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "fixture.h5", "w") as h5:
        group = h5.create_group("acquisition/series")
        group.attrs["neurodata_type"] = "ElectricalSeries"
        d = group.create_dataset("data", data=np.ones((1000, 8), dtype=np.int16))
        d.attrs["unit"] = "volts"
        d.attrs["conversion"] = 1.e-6
        t = group.create_dataset("starting_time", data=0.)
        t.attrs["rate"] = 1000.
        h5.create_group("acquisition/other").attrs["neurodata_type"] = "TimeSeries"
        result = p.inspect(h5)
        assert result["status"] == "partial_electrical_window_verified"
        assert result["electrical_series_candidates"] == 1
        assert result["window"]["start_sample"] == 450
        assert result["window"]["sample_positions"] == result["window"]["finite_positions"] == 400
        assert np.isclose(result["window"]["rms_volts"], 1.e-6)
        assert "series" not in result and "data" not in result["window"]


def test_missing_voltage_metadata_reports_insufficient(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "fixture.h5", "w") as h5:
        group = h5.create_group("acquisition/series")
        group.attrs["neurodata_type"] = "ElectricalSeries"
        group.create_dataset("data", data=np.zeros((100, 1)))
        group.create_dataset("starting_time", data=0.).attrs["rate"] = 1000.
        assert p.inspect(h5)["status"] == "unverified_rate_or_voltage_conversion"


def test_diagnostic_never_authorizes_data(monkeypatch):
    monkeypatch.setattr(p.processed, "read_json", lambda _: {"id": p.processed.ARTICLE})
    r = p.figshare_metadata_diagnostic()
    assert r["checks"]["article_id_matches"] and not r["all_original_checks_pass"]
    assert r["raw_bytes_downloaded"] == 0 and not r["file_access_attempted"]
