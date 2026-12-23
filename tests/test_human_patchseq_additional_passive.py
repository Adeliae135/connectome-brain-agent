from types import SimpleNamespace
import numpy as np
import pytest
from data.empirical.human_patchseq import additional_passive as p
from data.empirical.human_patchseq.calibrate_passive import evaluate_cell


def series(kind, number, electrode, data):
    obj=type(kind,(),{})()
    obj.sweep_number=number
    obj.electrode=electrode
    obj.stimulus_description="test"
    obj.rate=1000.
    obj.starting_time=0.
    obj.unit="volts" if kind=="CurrentClampSeries" else "amperes"
    obj.data=data
    obj.conversion=1.
    obj.offset=0.
    return obj


def cell():
    electrode=object()
    acq={}
    stim={}
    for i,level in enumerate((-50.,-30.,-10.,20.)):
        current=np.zeros(1300)
        current[150:1150]=level*1e-12
        voltage=np.full(1300,-.065)
        time=np.arange(1000)
        step=level/10*(1-np.exp(-time/20))*1e-3
        voltage[150:1150]+=step
        voltage[1150:]+=step[-1]*np.exp(-np.arange(150)/20)
        acq[str(i)]=series("CurrentClampSeries",i,electrode,voltage)
        stim[str(i)]=series("CurrentClampStimulusSeries",i,electrode,current)
    acq["bad"]=series("CurrentClampSeries",5,electrode,np.full(500,np.nan))
    stim["bad"]=series("CurrentClampStimulusSeries",5,electrode,np.zeros(500))
    stim["aux"]=type("TimeSeries",(),{})()
    return SimpleNamespace(subject=SimpleNamespace(species="Homo sapiens"),
                           acquisition=acq,stimulus=stim)


def test_rejected_pairs_do_not_enter_passive_split():
    inv,n,pos=p.inspect_nwb(cell())
    assert inv["clamp_pair_inventory"]==5 and inv["current_clamp_pairs"]==4
    assert inv["rejected_pairs"]==1 and inv["rejected_pair_counts"]=={"ValueError: nonfinite sweep":1}
    assert inv["stimulus_auxiliary"]=={"TimeSeries":1}
    assert len(n)==3 and len(pos)==1 and all(o.level_key<0 for o,_ in n)
    assert all(r=="accepted" for _,r in n)
    assert pos[0]["step_pA"]==20.


def test_native_negative_amplitude_split_and_positive_reservation():
    _,n,pos=p.inspect_nwb(cell())
    # Use no optimizer in this test; the existing shared fit/score tests
    # exercise it. Locked level split is independent of response rejection.
    o,_=n[1]
    n[1]=(o,"unstable_voltage_baseline")
    r=evaluate_cell({"asset_id":"synthetic"},n,pos)
    assert r["split_levels_pA"]["heldout"]==[-30.]
    assert r["heldout_sweeps"]==0
    assert r["status"]=="insufficient_quality_after_locked_split"
    assert len(r["positive_sweep_characterization"])==1


def test_unpaired_inventory_fails_closed():
    nwb=cell()
    del nwb.stimulus["0"]
    with pytest.raises(ValueError,match="unpaired"):
        p.inspect_nwb(nwb)


def test_fixed_acquisition_inventory_is_not_fit_outcome():
    assert sum(v[0] for v in p.EXPECTED.values())==393
    assert sum(v[3] for v in p.EXPECTED.values())==134
    assert sum(v[-1] for v in p.EXPECTED.values())==107
