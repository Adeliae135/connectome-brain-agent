"""Benchmark morphology-aware multi-compartment neuron execution.

Reports measured wall time and update throughput. Results are hardware- and
workload-specific; they must not be treated as universal tier costs.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import statistics
import time
from typing import Iterable

import torch

from core.runtime import runtime_info
from core.multicompartment import (
    MorphologyCompartment,
    MorphologyConnection,
    MultiCompartmentDendriticNeuron,
    NeuronMorphology,
)


@dataclass(frozen=True)
class MorphologyBenchmarkResult:
    device: str
    dtype: str
    time_steps: int
    batch_size: int
    compartment_count: int
    dt_ms: float
    warmup_runs: int
    measured_runs: int
    median_seconds: float
    minimum_seconds: float
    neuron_steps_per_second: float
    compartment_updates_per_second: float
    peak_device_memory_bytes: int | None
    spike_count: int
    runtime: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        synchronize = getattr(getattr(torch, "mps", None), "synchronize", None)
        if callable(synchronize):
            synchronize()


def make_chain_morphology(compartment_count: int) -> NeuronMorphology:
    if isinstance(compartment_count, bool) or not isinstance(compartment_count, int):
        raise TypeError("compartment_count must be an integer")
    if compartment_count < 1:
        raise ValueError("compartment_count must be positive")
    compartments = [
        MorphologyCompartment(
            "soma", 200.0, 10.0, -65.0, True
        )
    ]
    connections = []
    previous = "soma"
    for index in range(1, compartment_count):
        current = f"dendrite-{index:04d}"
        compartments.append(
            MorphologyCompartment(current, 100.0, 2.0, -65.0, False)
        )
        connections.append(MorphologyConnection(previous, current, 1.0))
        previous = current
    return NeuronMorphology(
        f"synthetic-chain-{compartment_count}",
        tuple(compartments),
        tuple(connections),
    )


def benchmark_morphology(
    *,
    compartment_count: int = 8,
    time_steps: int = 100,
    batch_size: int = 16,
    dt_ms: float = 0.01,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    warmup_runs: int = 1,
    measured_runs: int = 3,
) -> MorphologyBenchmarkResult:
    if time_steps < 1 or batch_size < 1:
        raise ValueError("time_steps and batch_size must be positive")
    if warmup_runs < 0 or measured_runs < 1:
        raise ValueError("warmup_runs must be non-negative and measured_runs positive")
    if not dtype.is_floating_point:
        raise TypeError("dtype must be floating-point")

    target = torch.device(device)
    morphology = make_chain_morphology(compartment_count)
    neuron = MultiCompartmentDendriticNeuron(morphology)
    if dt_ms > neuron.max_stable_dt_ms:
        raise ValueError(
            f"dt_ms={dt_ms} exceeds morphology stability limit "
            f"{neuron.max_stable_dt_ms:.6g}"
        )

    generator = torch.Generator(device="cpu").manual_seed(20261219)
    current = torch.randn(
        (time_steps, batch_size, compartment_count),
        generator=generator,
        dtype=dtype,
    ).mul_(5.0)
    current[:, :, 0].add_(180.0)
    current = current.to(device=target)
    state = neuron.initial_state(batch_size, device=target, dtype=dtype)

    if target.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target)

    def execute():
        with torch.inference_mode():
            return neuron.simulate(
                current,
                dt_ms=dt_ms,
                initial_state=state,
            )

    for _ in range(warmup_runs):
        execute()
    _synchronize(target)

    durations = []
    last_trace = None
    for _ in range(measured_runs):
        _synchronize(target)
        started = time.perf_counter()
        last_trace = execute()
        _synchronize(target)
        durations.append(time.perf_counter() - started)

    assert last_trace is not None
    median = statistics.median(durations)
    neuron_steps = time_steps * batch_size
    compartment_updates = neuron_steps * compartment_count
    peak_memory = (
        int(torch.cuda.max_memory_allocated(target))
        if target.type == "cuda"
        else None
    )
    return MorphologyBenchmarkResult(
        device=str(target),
        dtype=str(dtype),
        time_steps=time_steps,
        batch_size=batch_size,
        compartment_count=compartment_count,
        dt_ms=float(dt_ms),
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        median_seconds=median,
        minimum_seconds=min(durations),
        neuron_steps_per_second=neuron_steps / median,
        compartment_updates_per_second=compartment_updates / median,
        peak_device_memory_bytes=peak_memory,
        spike_count=int(last_trace.spikes.sum().item()),
        runtime=runtime_info(target).to_dict(),
    )


def benchmark_sweep(
    compartment_counts: Iterable[int],
    *,
    time_steps: int = 100,
    batch_size: int = 16,
    dt_ms: float = 0.01,
    device: str = "cpu",
    warmup_runs: int = 1,
    measured_runs: int = 3,
) -> list[MorphologyBenchmarkResult]:
    return [
        benchmark_morphology(
            compartment_count=count,
            time_steps=time_steps,
            batch_size=batch_size,
            dt_ms=dt_ms,
            device=device,
            warmup_runs=warmup_runs,
            measured_runs=measured_runs,
        )
        for count in compartment_counts
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compartments", default="1,2,4,8,16")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dt-ms", type=float, default=0.01)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    counts = [int(value) for value in args.compartments.split(",")]
    reports = benchmark_sweep(
        counts,
        time_steps=args.steps,
        batch_size=args.batch_size,
        dt_ms=args.dt_ms,
        device=args.device,
        warmup_runs=args.warmup,
        measured_runs=args.runs,
    )
    print(json.dumps([item.to_dict() for item in reports], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
