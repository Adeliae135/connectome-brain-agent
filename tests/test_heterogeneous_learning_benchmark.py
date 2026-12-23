import torch
from evaluation.heterogeneous_learning_benchmark import MODES,learning_workload,run


def test_learning_workload_is_matched_and_deterministic():
    a,x,r,b=learning_workload(32,16,torch.device("cpu"))
    c,y,s,d=learning_workload(32,16,torch.device("cpu"))
    assert a.fingerprint()==c.fingerprint()
    assert torch.equal(x,y) and torch.equal(r,s) and b==d
    assert r[5,0]==1 and r[13,0]==-1
    assert a.connectivity.edge_count==32*16


def test_quick_learning_benchmark_reports_real_updates_and_complete_checkpoint():
    report=run(torch.device("cpu"),warmup=0,runs=1,quick=True)
    assert [r["mode"] for r in report["results"]]==list(MODES)
    for r in report["results"]:
        assert r["checkpoint_continuation"]=="passed"
        assert r["neuron_steps_per_second"]>0
        assert r["edges"]==512
        if r["mode"]=="fixed":
            assert r["learning"] is None and r["relative_to_fixed"]==1.
        else:
            assert r["learning"]["changed_batch_edges"]>0
            assert r["learning"]["plasticity_checkpoint_tensor_bytes"]>0
