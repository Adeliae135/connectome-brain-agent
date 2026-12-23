import torch

from evaluation.heterogeneous_circuit_benchmark import run, workload


def test_workload_reproducibility():
    device = torch.device("cpu")
    left, a = workload(32, 8, device)
    right, b = workload(32, 8, device)
    assert left.fingerprint() == right.fingerprint()
    assert torch.equal(a, b)


def test_quick_report_has_measured_values():
    report = run(torch.device("cpu"), warmup=0, runs=1, quick=True)
    result, = report["results"]
    assert result["neurons"] == 32
    assert result["neuron_steps_per_second"] > 0
    if result["host_rss_baseline_bytes"] is not None:
        assert result["host_rss_sampled_peak_bytes"] >= result["host_rss_baseline_bytes"] > 0
    else:
        assert result["host_rss_sampled_peak_bytes"] is None
    assert result["checkpoint_continuation"] == "passed"
    assert report["accelerator_parity"]["status"] == "cpu_reference"
