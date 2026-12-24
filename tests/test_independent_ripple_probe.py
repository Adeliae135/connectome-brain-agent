import numpy as np
import pytest
from data.empirical.hippocampal_replay import independent_ripple_probe as p


def test_independent_explicit_path_reports_matching_projection(tmp_path):
    h5py=pytest.importorskip("h5py")
    t=np.arange(3001,dtype=float)/10000
    values=np.round(100*np.sin(2*np.pi*190*t)).astype(np.int16)
    with h5py.File(tmp_path/"source.h5","w") as h5:
        g=h5.create_group("acquisition/series")
        g.attrs["neurodata_type"]="ElectricalSeries"
        d=g.create_dataset("data",data=values[:,None])
        d.attrs["unit"]="volts"
        d.attrs["conversion"]=1.e-6
        g.create_dataset("timestamps",data=t).attrs["unit"]="seconds"
        r=p.evaluate(h5)
        assert r["status"]=="descriptive_projection_verified"
        assert r["signal"]["window"]["samples"]==1000
        assert r["projection"]["bands"]["ripple"]["mean_explained_variance_fraction"]>.99


def test_independent_missing_series_is_retained(tmp_path):
    h5py=pytest.importorskip("h5py")
    with h5py.File(tmp_path/"source.h5","w") as h5:
        h5.create_group("acquisition")
        r=p.evaluate(h5)
        assert r["status"]=="insufficient_matching_explicit_schema"
        assert r["schema"]["status"]=="no_supported_electrical_series"
