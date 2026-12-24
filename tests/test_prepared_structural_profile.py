import pytest
import torch

from evaluation.prepared_structural_profile import run


def test_structural_profile_checks_both_timed_and_instrumented_paths():
    r=run(torch.device("cpu"),sizes=(32,),modes=("fixed","competitive"),runs=1)
    assert len(r["results"])==2
    for row in r["results"]:
        p=row["structural"]
        for check in (row["parity"],p["instrumented_parity"]):
            assert check["spike_mismatches"]==0
            assert check["full_trace_and_final_checkpoint"]=="passed"
            assert check["restored_continuation"]=="passed"
        scopes=p["scopes"]
        assert scopes["transaction"]["calls"]==2
        assert scopes["tensor_chunk"]["calls"]==2
        assert scopes["adex"]["calls"]==scopes["conductance"]["calls"]==16
        assert p["scope_exclusive_sum_seconds"]==pytest.approx(
            p["synchronized_transaction_seconds"],abs=1e-6)
        assert all(s["inclusive_seconds"]>=s["exclusive_seconds"]>=0 for s in scopes.values())
        assert row["timing"]["median_seconds"]>0
        assert row["realtime"]["target_steps_per_second"]==5000
        if row["mode"]=="competitive":
            assert scopes["local_delta"]["calls"]==16
            assert scopes["reward_update"]["calls"]==2
            assert scopes["zero_reward_update"]["calls"]==14
            assert scopes["budget"]["calls"]==2
            assert scopes["plasticity_validation"]["calls"]==16
        else:
            assert scopes["local_delta"]["calls"]==scopes["budget"]["calls"]==0


@pytest.mark.parametrize("kwargs",[{"sizes":(0,)},{"sizes":(32,32)},{"modes":("bad",)},{"runs":0}])
def test_bounds(kwargs):
    with pytest.raises(ValueError):
        run(torch.device("cpu"),**kwargs)
