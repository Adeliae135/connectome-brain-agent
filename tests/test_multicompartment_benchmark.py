import pytest
import torch

from evaluation.multicompartment_benchmark import (
    benchmark_morphology,
    make_chain_morphology,
)


def test_chain_morphology_has_expected_compartment_and_edge_counts():
    morphology = make_chain_morphology(4)
    assert len(morphology.compartments) == 4
    assert len(morphology.connections) == 3
    assert morphology.compartments[morphology.soma_index].is_soma


def test_benchmark_reports_measured_throughput():
    result = benchmark_morphology(
        compartment_count=2,
        time_steps=3,
        batch_size=2,
        dt_ms=0.001,
        warmup_runs=0,
        measured_runs=1,
    )
    assert result.median_seconds > 0
    assert result.neuron_steps_per_second > 0
    assert result.compartment_updates_per_second > 0
    assert result.compartment_updates_per_second == pytest.approx(
        result.neuron_steps_per_second * 2
    )
    assert result.peak_device_memory_bytes is None


def test_benchmark_rejects_invalid_dimensions_and_unstable_dt():
    with pytest.raises(ValueError, match="positive"):
        make_chain_morphology(0)
    with pytest.raises(ValueError, match="stability limit"):
        benchmark_morphology(
            compartment_count=4,
            time_steps=2,
            batch_size=1,
            dt_ms=20.0,
            warmup_runs=0,
            measured_runs=1,
        )


def test_benchmark_supports_cpu_float64():
    result = benchmark_morphology(
        compartment_count=1,
        time_steps=2,
        batch_size=1,
        dt_ms=0.001,
        dtype=torch.float64,
        warmup_runs=0,
        measured_runs=1,
    )
    assert result.dtype == "torch.float64"
