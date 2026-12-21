"""Reproducible benchmark utilities for Neural Runtime backends."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from core.neural_runtime import (
    NeuralSimulationBackend,
    SimulationRequest,
    TorchReferenceBackend,
)


@dataclass(frozen=True)
class BenchmarkReport:
    backend: str
    model: str
    device: str
    time_steps: int
    batch_size: int
    dt_ms: float
    drive_current_pA: float
    warmup_runs: int
    measured_runs: int
    median_seconds: float
    minimum_seconds: float
    steps_per_second: float
    neuron_steps_per_second: float
    spike_count: int
    peak_device_memory_bytes: int | None
    conductance_synapses: bool
    runtime: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        mps = getattr(torch, "mps", None)
        synchronize = getattr(mps, "synchronize", None)
        if callable(synchronize):
            synchronize()


def make_request(
    *,
    model: str = "lif",
    time_steps: int = 1000,
    batch_size: int = 128,
    dt_ms: float = 0.1,
    seed: int = 1234,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    conductance_synapses: bool = False,
    drive_current_pA: float = 200.0,
    noise_std_pA: float = 30.0,
) -> SimulationRequest:
    """Create a deterministic workload shared by all candidate backends."""
    if time_steps < 1 or batch_size < 1:
        raise ValueError("time_steps and batch_size must be positive")
    if model not in ("lif", "adex"):
        raise ValueError("model must be 'lif' or 'adex'")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    if noise_std_pA < 0:
        raise ValueError("noise_std_pA must be non-negative")
    current = (
        torch.randn(
            (time_steps, batch_size), generator=generator, dtype=dtype
        ) * noise_std_pA
        + drive_current_pA
    )
    current = current.to(device=device)
    synaptic = None
    excitatory_events = None
    inhibitory_events = None
    if conductance_synapses:
        excitatory_events = (
            (torch.rand((time_steps, batch_size), generator=generator) < 0.01)
            .to(dtype=dtype) * 0.5
        ).to(device=device)
        inhibitory_events = (
            (torch.rand((time_steps, batch_size), generator=generator) < 0.005)
            .to(dtype=dtype) * 0.5
        ).to(device=device)
    elif model == "adex":
        synaptic = torch.zeros_like(current)
    return SimulationRequest(
        model=model, current_pA=current, dt_ms=dt_ms,
        synaptic_current_pA=synaptic,
        excitatory_events_nS=excitatory_events,
        inhibitory_events_nS=inhibitory_events,
    )


def benchmark_backend(
    backend: NeuralSimulationBackend,
    request: SimulationRequest,
    *,
    warmup_runs: int = 1,
    measured_runs: int = 5,
) -> BenchmarkReport:
    if warmup_runs < 0 or measured_runs < 1:
        raise ValueError("warmup_runs must be >= 0 and measured_runs must be >= 1")
    if request.model not in backend.capabilities.supported_models:
        raise NotImplementedError(
            f"{backend.capabilities.name} does not support {request.model}"
        )

    device = request.current_pA.device
    if device.type not in backend.capabilities.supported_devices:
        raise NotImplementedError(
            f"{backend.capabilities.name} does not declare support for {device.type}"
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup_runs):
        backend.simulate(request)
    _synchronize(device)

    durations: list[float] = []
    last_result = None
    for _ in range(measured_runs):
        _synchronize(device)
        started = time.perf_counter()
        last_result = backend.simulate(request)
        _synchronize(device)
        durations.append(time.perf_counter() - started)

    assert last_result is not None
    median_seconds = statistics.median(durations)
    time_steps = int(request.current_pA.shape[0])
    batch_size = 1 if request.current_pA.ndim == 1 else int(request.current_pA.shape[1])
    total_neuron_steps = time_steps * batch_size
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda" else None
    )
    runtime_metadata = dict(last_result.metadata.get("runtime", {}))

    return BenchmarkReport(
        backend=backend.capabilities.name,
        model=request.model,
        device=str(device),
        time_steps=time_steps,
        batch_size=batch_size,
        dt_ms=request.dt_ms,
        drive_current_pA=float(request.current_pA.mean().item()),
        warmup_runs=warmup_runs,
        measured_runs=measured_runs,
        median_seconds=median_seconds,
        minimum_seconds=min(durations),
        steps_per_second=time_steps / median_seconds,
        neuron_steps_per_second=total_neuron_steps / median_seconds,
        spike_count=int(last_result.spikes.sum().item()),
        peak_device_memory_bytes=peak_memory,
        conductance_synapses=(
            request.excitatory_events_nS is not None
            or request.inhibitory_events_nS is not None
        ),
        runtime=runtime_metadata,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lif", "adex"), default="lif")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dt-ms", type=float, default=0.1)
    parser.add_argument("--drive-pA", type=float, default=200.0)
    parser.add_argument("--noise-std-pA", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--conductance-synapses", action="store_true",
        help="include deterministic excitatory/inhibitory conductance events",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    backend = TorchReferenceBackend(device=args.device)
    request = make_request(
        model=args.model, time_steps=args.steps, batch_size=args.batch_size,
        dt_ms=args.dt_ms, seed=args.seed, device=backend.device,
        conductance_synapses=args.conductance_synapses,
        drive_current_pA=args.drive_pA,
        noise_std_pA=args.noise_std_pA,
    )
    report = benchmark_backend(
        backend, request, warmup_runs=args.warmup, measured_runs=args.runs
    )
    serialized = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
