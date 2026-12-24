import torch
from evaluation.compiled_projection_probe import make_group_projection, reference, comparison


def test_projection_duplicate_edges_and_emission_weights():
    # Duplicate paths to neuron 1, with separate delay/polarity groups.
    rows=torch.tensor([0,2,3])
    pre=torch.tensor([0,0,1])
    post=torch.tensor([1,1,1])
    rows2=torch.tensor([1])
    groups=((1,False,rows,pre,post,torch.tensor([1.,3.,4.])),
            (2,True,rows2,torch.tensor([1]),torch.tensor([0]),torch.tensor([2.])))
    project=make_group_projection(groups,2)
    spikes=torch.tensor([[True,False],[False,True]])
    weights=torch.tensor([[1.,2.,3.,4.],[5.,6.,7.,8.]])
    old=weights.clone()
    got=project(spikes,weights)
    assert torch.equal(got[0],torch.tensor([[0.,4.],[0.,8.]]))
    assert torch.equal(got[1],torch.tensor([[0.,0.],[6.,0.]]))
    assert comparison(reference(groups,2,spikes,weights),got)["passed"]
    assert torch.equal(weights,old)
    changed=project(spikes,weights*2)
    assert torch.equal(changed[0],got[0]*2) and torch.equal(changed[1],got[1]*2)
    fixed=project(spikes,weights[0])
    assert comparison(reference(groups,2,spikes,weights[0]),fixed)["passed"]
    bad=(got[0].clone().fill_(float("nan")),got[1])
    assert not comparison(got,bad)["passed"]
    bad=(got[0]+100,got[1])
    assert not comparison(got,bad)["passed"]


def test_empty_groups():
    project=make_group_projection((),2)
    x=project(torch.zeros(1,2,dtype=torch.bool),torch.empty(0))
    assert x==()
    assert comparison((),())["passed"]
