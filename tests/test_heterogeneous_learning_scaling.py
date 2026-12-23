import pytest
import torch

from evaluation.heterogeneous_learning_scaling import run, _bounds


def test_bounded_streaming_scale_report():
    report = run(torch.device("cpu"), sizes=(32,), steps=16, chunk_steps=7, runs=1)
    assert len(report["results"]) == 2
    for result in report["results"]:
        assert result["chunks"] == 3
        assert result["edges"] == 512
        assert result["spike_mismatches"] == 0
        assert result["checkpoint_restore_continuation"] == "passed"
        assert result["full_checkpoint_parity"] == "passed"
        assert result["checkpoint_tensor_bytes"] > 0
        assert result["max_chunk_trace_tensor_bytes"] == 7*32*17
        assert result["reference"]["median_seconds"] > 0
        assert result["prepared"]["median_seconds"] > 0
        assert result["single_fingerprint_seconds"] > 0
        assert result["preparation_seconds"] > 0
        if result["mode"] == "competitive":
            assert result["changed_batch_edges"] > 0
        else:
            assert result["changed_batch_edges"] is None


@pytest.mark.parametrize("sizes,steps,chunk,runs,modes", [
    ((65537,),16,8,1,("competitive",)), ((32,32),16,8,1,("fixed",)),
    ((32,),16,16,1,("fixed",)), ((32,),65,8,1,("fixed",)),
    ((32,),16,8,0,("fixed",)), ((32,),16,8,1,("unknown",)),
])
def test_reject_unbounded_or_invalid_workloads(sizes,steps,chunk,runs,modes):
    with pytest.raises(ValueError):
        _bounds(sizes,steps,chunk,runs,modes)


def test_streaming_uneven_chunk_state_matches_uninterrupted_reference():
    from evaluation.heterogeneous_learning_benchmark import learning_workload, condition
    from evaluation.heterogeneous_circuit_benchmark import _assert_sections
    from evaluation.heterogeneous_learning_scaling import _prepare, _ref, _stream

    base, drive, rewards, budget = learning_workload(32, 16, torch.device("cpu"))
    cfg, signal = condition(base, rewards, budget, "competitive")
    full = _ref(cfg)(drive, modulator=signal)
    state = _stream(_prepare(cfg), drive, signal, 7)
    _assert_sections(state.to_sections(cfg), full.final_state.to_sections(cfg))


def test_bound_validation_ablation_profiles_fingerprints():
    report = run(torch.device("cpu"), sizes=(32,), steps=16, chunk_steps=8,
                 modes=("competitive",), compare_rehash=True)
    ablation = report["results"][0]["full_rehash_comparison"]
    assert ablation["complete_parity"] == "passed"
    old = ablation["rehash_fingerprint_profile"]
    new = ablation["bound_fingerprint_profile"]
    assert old["circuit"]["calls"] == 3
    assert old["neuron"]["calls"] == 8
    assert new["circuit"]["calls"] == new["neuron"]["calls"] == 0
