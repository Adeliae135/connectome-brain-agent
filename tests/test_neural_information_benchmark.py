import numpy as np
import pytest
import torch

from evaluation import neural_information_benchmark as m


def test_binary_entropy_bounds():
    assert m.binary_entropy([0.,.5,1.]).tolist()==[0.,1.,0.]
    with pytest.raises(ValueError):
        m.binary_entropy([1.1])


def test_perfect_and_chance_decoder_bound():
    bits=np.array([[0,0],[0,1],[1,0],[1,1]]*32,dtype=np.uint8)
    exact=m.information_bound(bits,bits,comparisons=4)
    assert exact["point_fano_bits"]==2.
    assert 0<exact["confidence_lower_bits"]<2.
    chance=m.information_bound(np.zeros_like(bits),bits,comparisons=4)
    assert chance["mean_bit_accuracy"]==.5
    assert chance["confidence_lower_bits"]==chance["point_fano_bits"]==0.


def test_nearest_centroid_training_and_independent_prediction():
    rng=np.random.default_rng(9)
    train=rng.integers(0,2,size=(64,4),dtype=np.uint8)
    test=rng.integers(0,2,size=(32,4),dtype=np.uint8)
    model=m.decoder_fit(train,train)
    assert (m.decoder_predict(test,model)==test).mean()>.9


def test_layout_equal_charge_and_no_label_dependent_downstream_drive():
    neurons=256
    layout=m.stimulus_layout(neurons,4)
    assert layout.size==neurons//4 and len(np.unique(layout))==layout.size
    base=torch.zeros((4,1,neurons))
    a=m.stimulate(base,np.zeros((1,4),dtype=np.uint8),layout,111,torch.device("cpu"))
    b=m.stimulate(base,np.ones((1,4),dtype=np.uint8),layout,111,torch.device("cpu"))
    assert (a==m.PULSE_PA).sum()==(b==m.PULSE_PA).sum()==2*layout.size//2
    assert torch.equal(a[:,:,layout.size:],b[:,:,layout.size:])


def test_small_real_circuit_information_report():
    torch.set_num_threads(2)
    r=m.run(torch.device("cpu"),neurons=256,steps=4,bits=4,train_trials=16,test_trials=16,batch=4)
    assert r["input_bits_per_trial"]==4 and r["direct_input_cells"]==64 and r["unstimulated_readout_cells"]==192
    assert len(r["empirical_marginal_entropy_bits_by_step"])==4
    for key in ("direct_input_readout","unstimulated_readout"):
        assert len(r[key])==5 and r[key][-1]["kind"]=="whole_window_count"
        assert all(0<=x["confidence_lower_bits"]<=x["point_fano_bits"]<=4 for x in r[key])
