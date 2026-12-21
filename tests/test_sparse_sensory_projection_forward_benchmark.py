import pytest
import torch

from evaluation.sparse_sensory_projection_forward_benchmark import (
    _make_case,
    active_feature_projection,
    csr_projection,
    dense_projection,
    run_benchmark,
    FULL_DIMENSIONS,
)


def test_dense_csr_and_active_feature_paths_match_exact_projection():
    x, weight, bias, mask = _make_case(
        31, 23, 0.25, 0.2, device=torch.device("cpu"), seed=17
    )
    dense = dense_projection(x, weight, bias)
    active = active_feature_projection(x, weight, bias)
    csr = csr_projection(x, weight.to_sparse_csr(), bias)

    assert mask.sum().item() == round(31 * 23 * 0.25)
    assert torch.allclose(active, dense, atol=1e-5, rtol=1e-5)
    assert torch.allclose(csr, dense, atol=1e-5, rtol=1e-5)


def test_case_generation_is_reproducible_and_uses_requested_edge_count():
    first = _make_case(
        20, 10, 0.3, 0.1, device=torch.device("cpu"), seed=99
    )
    second = _make_case(
        20, 10, 0.3, 0.1, device=torch.device("cpu"), seed=99
    )

    assert torch.equal(first[1], second[1])
    assert torch.equal(first[2], second[2])
    assert torch.equal(first[3], second[3])
    assert int(first[3].sum()) == 60
    assert int(torch.count_nonzero(first[0])) == 2


def test_active_feature_path_requires_single_item_batch():
    with pytest.raises(ValueError, match="batch size 1"):
        active_feature_projection(
            torch.ones(2, 3), torch.ones(4, 3), torch.zeros(4)
        )


def test_quick_benchmark_reports_matched_forward_paths():
    report = run_benchmark(device_name="cpu", warmup=0, runs=1, quick=True)

    assert report["benchmark"] == "sparse_sensory_projection_forward"
    assert len(report["cases"]) == 4
    for case in report["cases"]:
        assert case["dense"]["max_abs_error"] == 0.0
        assert case["active_feature_gather"]["max_abs_error"] <= 1e-5
        assert case["anatomical_synapses"] > 0
        assert case["input_active_features"] > 0
        if case["csr"]["status"] == "available":
            assert case["csr"]["max_abs_error"] <= 1e-5
            assert case["csr"]["nnz"] == case["anatomical_synapses"]


def test_full_benchmark_includes_default_sensory_projection_shape():
    assert (256, 256) in FULL_DIMENSIONS
