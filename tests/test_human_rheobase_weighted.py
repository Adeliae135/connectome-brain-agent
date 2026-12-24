from types import SimpleNamespace
import numpy as np
import pytest
from data.empirical.human_patchseq import rheobase_weighted as r

def obs(k,n): return SimpleNamespace(level_key=k,spikes_ms=np.arange(n))

def test_bracket_train_only_and_conflicts():
    rows=[obs(10,0),obs(10,0),obs(40,13),obs(60,20),obs(80,27)]
    assert r.bracket_weights(rows,(10,40,60,80))==(10,40,{10:4.,40:4.,60:1.,80:1.})
    assert r.bracket_weights([obs(10,1),obs(40,0)],(10,40)) is None
    with pytest.raises(ValueError): r.bracket_weights(rows,(10,40,60))

def test_weighted_mean_preserves_per_group_weight():
    values=np.array([[0.,2.,3.,5.]])
    levels=[10,10,40,60]
    out=r.h.v.weighted_level_mean(values,levels,{10:4.,40:4.,60:1.})
    assert out[0]==21./9.
    assert np.allclose(r.h.v.weighted_level_mean(values,levels,{10:1.,40:1.,60:1.}),
                       r.h.m.level_balanced_mean(values,levels))
    with pytest.raises(ValueError): r.h.v.weighted_level_mean(values,levels,{10:4.,40:0.,60:1.})
