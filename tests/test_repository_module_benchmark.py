import torch

from evaluation.repository_module_benchmark import run_benchmarks


def test_quick_benchmark_executes_repository_modules_on_cpu():
    report = run_benchmarks(
        device=torch.device("cpu"),
        warmup=0,
        runs=1,
        quick=True,
    )

    assert report["benchmark_kind"] == "repository_module_direct_execution"
    names = {item["name"] for item in report["results"]}
    assert "SparseEventProjector.project" in names
    assert "PairSTDP.step" in names
    assert "TorchRecurrentPopulationBackend.simulate" in names
    assert "TorchThreeFactorRecurrentPopulationBackend.simulate" in names
    assert any(name.startswith("MultiCompartmentDendriticNeuron.simulate") for name in names)
    assert any(name.startswith("AdaptiveResolutionScheduler.plan") for name in names)
    assert all(item["median_seconds"] > 0 for item in report["results"])
    assert all(item["throughput_per_second"] > 0 for item in report["results"])
