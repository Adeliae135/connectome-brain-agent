import pytest
import torch
from core.prepared_heterogeneous_circuit import _projection_index_dtype
from evaluation.fused_active_projection_benchmark import prepare,layout_bytes
from evaluation.heterogeneous_learning_benchmark import condition,learning_workload
from evaluation.heterogeneous_learning_scaling import _ref
from evaluation.heterogeneous_realtime_profile import parity
from evaluation.compact_global_projection_benchmark import run

def test_domain_bounds_before_int32_cast():
    limit=torch.iinfo(torch.int32).max
    assert _projection_index_dtype(65536,8,1048576,65536)==torch.int32
    assert _projection_index_dtype(1,1,limit,limit)==torch.int32
    for args in [(limit,2,1,1),(1,1,limit+1,1),(1,1,1,limit+1)]:
        with pytest.raises(ValueError): _projection_index_dtype(*args)

@pytest.mark.parametrize("name",["cpu","mps"])
@pytest.mark.parametrize("rule",["fixed","pair","reward","competitive"])
def test_compact_native_exact_multibatch(name,rule):
    if name=="mps" and not torch.backends.mps.is_available(): pytest.skip("actual MPS unavailable")
    device=torch.device(name)
    base,drive,reward,budget=learning_workload(32,16,device)
    cfg,signal=condition(base,reward,budget,rule)
    drive=drive.repeat(1,2,1)
    if signal is not None: signal=torch.cat((signal,-signal),dim=1)
    ref=_ref(cfg)(drive,modulator=signal)
    native,ncall=prepare(cfg,"fused_active_csr")
    compact,ccall=prepare(cfg,"fused_active_csr_i32")
    assert 2*layout_bytes(compact)==layout_bytes(native)
    for n,c in zip((native._fused_index,native._global_order,native._global_ptr),
                   (compact._fused_index,compact._global_order,compact._global_ptr),strict=True):
        assert c.dtype==torch.int32 and torch.equal(n,c.to(torch.int64))
    assert compact._config.connectivity.pre_indices.dtype==cfg.connectivity.pre_indices.dtype
    for call in (ncall,ccall):
        p=parity(cfg,ref,call,drive,signal,8)
        assert p["spike_mismatches"]==0 and p["restored_continuation"]=="passed"

def test_small_compact_benchmark():
    r=run(torch.device("cpu"),sizes=(128,),rules=("fixed",),runs=1)
    assert len(r["rows"])==2
    for x in r["rows"]:
        a=x["variants"]["fused_active_csr"]
        b=x["variants"]["fused_active_csr_i32"]
        assert b["layout_bytes"]*2==a["layout_bytes"]
        assert b["parity"]["spike_mismatches"]==0
