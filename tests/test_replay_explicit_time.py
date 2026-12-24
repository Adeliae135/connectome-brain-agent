import numpy as np
import pytest
from data.empirical.hippocampal_replay import explicit_time_probe as p
from data.empirical.hippocampal_replay import replay_range_probe as prior


def test_local_timestamp_window_regular_and_irregular():
    t = np.arange(1001, dtype=float)/1000
    r = p.local_time_window(t)
    assert r["status"] == "ready" and r["samples"] == 100
    assert np.isclose(r["local_rate_hz"], 1000)
    assert np.isclose(r["window_interval_duration_seconds"], .1)
    t[500] += .0001
    assert p.local_time_window(t)["status"] == "irregular_or_unbounded_local_clock"
    t[500] = t[499]
    assert p.local_time_window(t)["status"] == "nonincreasing_local_timestamps"


def test_explicit_window_requires_source_schema_and_units(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path/"fixture.h5","w") as h5:
        group=h5.create_group("acquisition/series")
        group.attrs["neurodata_type"]="ElectricalSeries"
        d=group.create_dataset("data",data=np.ones((1001,8),dtype=np.int16))
        d.attrs["conversion"]=1.e-6
        d.attrs["unit"]="volts"
        ts=group.create_dataset("timestamps",data=np.arange(1001)/1000.)
        ts.attrs["unit"]="seconds"
        previous=prior.inspect(h5)
        assert previous["status"] == "unsupported_or_explicit_timestamp_axis"
        r=p.inspect_explicit(h5,previous)
        assert r["status"]=="partial_explicit_time_window_verified"
        assert r["window"]["sample_positions"]==400
        assert np.isclose(r["window"]["rms_volts"],1.e-6)
        del ts.attrs["unit"]
        assert p.inspect_explicit(h5,previous)["status"]=="timestamp_unit_not_verified"
