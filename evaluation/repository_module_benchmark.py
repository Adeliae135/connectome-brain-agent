"""Benchmark the repository's real neural modules on the selected PyTorch device.

This is a throughput benchmark, not a biological-validity benchmark. Each result
names the exact module workload and counts the corresponding logical work units.
CPU peak tensor memory is not reported because PyTorch does not expose a reliable
per-operation CPU allocator peak through a stable public API.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from core.adaptive_dynamics import AdExParameters
from core.adaptive_resolution import AdaptiveResolutionScheduler, CircuitDemand
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.multicompartment import (
    MorphologyCompartment,
    MorphologyConnection,
    MultiCompartmentDendriticNeuron,
    NeuronMorphology,
)
from core.neural_population_runtime import (
    PopulationSimulationRequest,
    TorchRecurrentPopulationBackend,
)
from core.sparse_connectivity import (
    SparseConnectivity,
    SparseEventProjector,
)
from core.synaptic_plasticity import PairSTDP, PairSTDPParameters
from core.three_factor_population_runtime import (
    ThreeFactorPopulationSimulationRequest,
    TorchThreeFactorRecurrentPopulationBackend,
)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _runtime_metadata(device: torch.device) -> dict[str, object]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "device": str(device),
        "device_type": device.type,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
    }


def _measure(
    name: str,
    fn: Callable[[], object],
    *,
    work_units: int,
    unit_name: str,
    device: torch.device,
    warmup: int,
    runs: int,
) -> dict[str, object]:
    for _ in range(warmup):
        fn()
    _synchronize(device)

    samples: list[float] = []
    for _ in range(runs):
        _synchronize(device)
        started = time.perf_counter()
        fn()
        _synchronize(device)
        samples.append(time.perf_counter() - started)

    median_seconds = statistics.median(samples)
    result: dict[str, object] = {
        "name": name,
        "work_units": work_units,
        "work_unit": unit_name,
        "warmup_runs": warmup,
        "measured_runs": runs,
        "median_seconds": median_seconds,
        "min_seconds": min(samples),
        "max_seconds": max(samples),
        "throughput_per_second": work_units / median_seconds if median_seconds else None,
        "samples_seconds": samples,
    }
    if device.type == "cuda":
        result["peak_device_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    elif device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        result["current_device_memory_bytes"] = torch.mps.current_allocated_memory()
    return result


def _make_graph(
    neuron_count: int,
    edge_count: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> SparseConnectivity:
    # Deterministic directed edges, including recurrent self-connections only
    # where the modular construction naturally yields them. This is a synthetic
    # performance graph, not an anatomical reconstruction.
    edge = torch.arange(edge_count, device=device, dtype=torch.int64)
    pre = (edge * 17 + 3) % neuron_count
    post = (edge * 29 + 11) % neuron_count
    weights = torch.full((edge_count,), 0.05, device=device, dtype=dtype)
    inhibitory = (edge % 5) == 0
    return SparseConnectivity(
        pre_indices=pre,
        post_indices=post,
        weights_nS=weights,
        is_inhibitory=inhibitory,
        n_pre=neuron_count,
        n_post=neuron_count,
    )


def _make_morphology(compartment_count: int) -> NeuronMorphology:
    soma = AdExParameters()
    compartments = [
        MorphologyCompartment(
            "soma",
            soma.capacitance_pF,
            soma.leak_conductance_nS,
            soma.resting_potential_mV,
            True,
        )
    ]
    connections: list[MorphologyConnection] = []
    for index in range(1, compartment_count):
        compartments.append(
            MorphologyCompartment(
                f"dendrite-{index}",
                100.0,
                2.0,
                soma.resting_potential_mV,
            )
        )
        connections.append(
            MorphologyConnection(
                "soma" if index == 1 else f"dendrite-{index - 1}",
                f"dendrite-{index}",
                1.0,
            )
        )
    return NeuronMorphology(
        morphology_id=f"synthetic-chain-{compartment_count}",
        compartments=tuple(compartments),
        connections=tuple(connections),
    )


def run_benchmarks(
    *,
    device: torch.device,
    warmup: int = 2,
    runs: int = 5,
    quick: bool = False,
) -> dict[str, object]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(20261219)
    dtype = torch.float32
    results: list[dict[str, object]] = []

    neuron_count = 64 if quick else 256
    batch_size = 2
    time_steps = 16 if quick else 64
    edge_count = neuron_count * (4 if quick else 8)
    dt_ms = 0.1

    graph = _make_graph(neuron_count, edge_count, device=device, dtype=dtype)
    projector = SparseEventProjector(graph)
    spikes = torch.rand((batch_size, neuron_count), device=device) < 0.05
    projection_repeats = time_steps

    def project_workload() -> None:
        for _ in range(projection_repeats):
            projector.project(spikes)

    results.append(
        _measure(
            "SparseEventProjector.project",
            project_workload,
            work_units=batch_size * edge_count * projection_repeats,
            unit_name="batch_edge_steps",
            device=device,
            warmup=warmup,
            runs=runs,
        )
    )

    pre = graph.pre_indices
    post = graph.post_indices
    pair_rule = PairSTDP(pre, post, PairSTDPParameters())
    pair_state = pair_rule.initial_state(
        batch_size,
        neuron_count,
        neuron_count,
        device=device,
        dtype=dtype,
        initial_weights=graph.weights_nS,
    )
    pre_spikes = torch.rand((batch_size, neuron_count), device=device) < 0.03
    post_spikes = torch.rand((batch_size, neuron_count), device=device) < 0.03

    def pair_stdp_workload() -> None:
        state = pair_state
        for _ in range(projection_repeats):
            state, _ = pair_rule.step(pre_spikes, post_spikes, state, dt_ms=dt_ms)

    results.append(
        _measure(
            "PairSTDP.step",
            pair_stdp_workload,
            work_units=batch_size * edge_count * projection_repeats,
            unit_name="batch_edge_steps",
            device=device,
            warmup=warmup,
            runs=runs,
        )
    )

    current = torch.full(
        (time_steps, batch_size, neuron_count),
        220.0,
        device=device,
        dtype=dtype,
    )
    recurrent_request = PopulationSimulationRequest(
        current_pA=current,
        dt_ms=dt_ms,
        connectivity=graph,
    )
    recurrent_backend = TorchRecurrentPopulationBackend()
    results.append(
        _measure(
            "TorchRecurrentPopulationBackend.simulate",
            lambda: recurrent_backend.simulate(recurrent_request),
            work_units=time_steps * batch_size * (neuron_count + edge_count),
            unit_name="neuron_and_edge_steps",
            device=device,
            warmup=warmup,
            runs=runs,
        )
    )

    three_factor_request = ThreeFactorPopulationSimulationRequest(
        current_pA=current,
        dt_ms=dt_ms,
        connectivity=graph,
        reward_modulators=torch.ones(time_steps, device=device, dtype=dtype) * 0.1,
        plasticity_parameters=ThreeFactorSTDPParameters(),
    )
    three_factor_backend = TorchThreeFactorRecurrentPopulationBackend()
    results.append(
        _measure(
            "TorchThreeFactorRecurrentPopulationBackend.simulate",
            lambda: three_factor_backend.simulate(three_factor_request),
            work_units=time_steps * batch_size * (neuron_count + edge_count),
            unit_name="neuron_and_edge_steps",
            device=device,
            warmup=warmup,
            runs=runs,
        )
    )

    compartment_counts = (3, 9) if quick else (3, 9, 33)
    for count in compartment_counts:
        neuron = MultiCompartmentDendriticNeuron(_make_morphology(count))
        injected = torch.zeros(
            (time_steps, batch_size, count), device=device, dtype=dtype
        )
        if count > 1:
            injected[:, :, -1] = 20.0
        results.append(
            _measure(
                f"MultiCompartmentDendriticNeuron.simulate[{count}_compartments]",
                lambda neuron=neuron, injected=injected: neuron.simulate(
                    injected, dt_ms=0.01
                ),
                work_units=time_steps * batch_size * count,
                unit_name="compartment_steps",
                device=device,
                warmup=warmup,
                runs=runs,
            )
        )

    scheduler = AdaptiveResolutionScheduler()
    circuit_counts = (100, 1000) if quick else (100, 1000, 5000)
    for count in circuit_counts:
        demands = [
            CircuitDemand(
                circuit_id=f"circuit-{index:05d}",
                salience=(index % 10) / 9,
                prediction_error=((index * 3) % 10) / 9,
                uncertainty=((index * 7) % 10) / 9,
                task_criticality=((index * 5) % 10) / 9,
            )
            for index in range(count)
        ]
        results.append(
            _measure(
                f"AdaptiveResolutionScheduler.plan[{count}_circuits]",
                lambda demands=demands: scheduler.plan(
                    demands, budget=float(count * 5)
                ),
                work_units=count,
                unit_name="circuits",
                device=device,
                warmup=warmup,
                runs=runs,
            )
        )

    return {
        "schema_version": 1,
        "benchmark_kind": "repository_module_direct_execution",
        "scientific_scope": (
            "Synthetic performance workloads executing repository modules. "
            "Not biological validation or an anatomical reconstruction."
        ),
        "environment": _runtime_metadata(device),
        "configuration": {
            "quick": quick,
            "warmup_runs": warmup,
            "measured_runs": runs,
            "dtype": str(dtype),
            "neuron_count": neuron_count,
            "batch_size": batch_size,
            "time_steps": time_steps,
            "edge_count": edge_count,
            "dt_ms": dt_ms,
            "seed": 20261219,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark actual Connectome Brain Agent modules."
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cpu", "cuda", "mps"),
        help="Execution device; auto prefers CUDA, then MPS, then CPU.",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/repository_module_benchmark.json"),
    )
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 1:
        parser.error("--warmup must be >= 0 and --runs must be >= 1")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA was requested but is unavailable")
        if device.type == "mps" and not (
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        ):
            parser.error("MPS was requested but is unavailable")

    report = run_benchmarks(
        device=device,
        warmup=args.warmup,
        runs=args.runs,
        quick=args.quick,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nWrote benchmark report: {args.output}")


if __name__ == "__main__":
    main()
