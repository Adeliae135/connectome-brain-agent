import numpy as np
from data.empirical.hippocampal_replay import ripple_band_projection as p


def test_projection_recovers_fixed_ripple_sinusoid_with_timestamp_jitter():
    t=np.arange(3000)/30000.
    t=t+1.e-7*np.sin(np.arange(len(t)))
    x=np.stack([np.sin(2*np.pi*190*t),np.cos(2*np.pi*190*t)],axis=1)*1.e-4
    r=p.band_summary(t,x)
    assert r["status"]=="descriptive_projection_verified"
    assert r["bands"]["ripple"]["mean_explained_variance_fraction"] > .999
    assert r["bands"]["lower_flank"]["mean_explained_variance_fraction"] < .01
    assert r["bands"]["upper_flank"]["mean_explained_variance_fraction"] < .01
    assert r["bands"]["ripple"]["max_shuffled_explained_variance_fraction"] < .1


def test_projection_preserves_constant_and_missing_counts():
    t=np.arange(3000)/30000.
    x=np.stack([np.ones_like(t),np.full_like(t,np.nan),np.sin(2*np.pi*90*t)],axis=1)
    r=p.band_summary(t,x)
    assert r["finite_channels"]==2 and r["nonfinite_channels"]==1
    assert r["zero_variance_channels"]==1 and r["analyzed_channels"]==1
    assert r["bands"]["lower_flank"]["mean_explained_variance_fraction"] > .999
