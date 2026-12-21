from evaluation.sensory_projection_plasticity_benchmark import run_benchmark


def test_sensory_projection_plasticity_benchmark_smoke():
    report = run_benchmark(device_name="cpu", warmup=0, runs=1, quick=True)
    assert report["benchmark"] == "sensory_projection_local_plasticity"
    assert len(report["cases"]) == 8
    for case in report["cases"]:
        assert case["initial_forward_max_abs_error"] == 0.0
        assert case["streams_initialized"] == case["streams_configured"]
        assert case["plastic_synapses"] <= case["synapses"]
        assert 0.0 <= case["connectivity_density"] <= 1.0
        assert case["out_degree_min"] <= case["out_degree_max"]
        assert case["in_degree_min"] <= case["in_degree_max"]
        assert case["out_degree_max"] > 0
        assert case["in_degree_max"] > 0
        assert case["plasticity_state_tensor_bytes"] >= 0
        assert case["baseline_forward_ms"]["median"] >= 0.0
        assert case["forward_plus_local_plasticity_ms"]["median"] >= 0.0
