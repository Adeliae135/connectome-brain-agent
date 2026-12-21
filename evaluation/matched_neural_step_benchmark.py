"""Matched Dense/Sparse projection + conductance + LIF benchmark.

Both paths consume identical pre-generated presynaptic masks and perform the
same synaptic decay, E/I conductance accumulation, membrane integration,
refractory handling, and conductance cutoff. Sparse event extraction is timed
inside the sparse path. Input-mask generation and graph construction are
excluded from both paths.

This is a synthetic engineering benchmark, not biological validation. It does
not include recurrent feedback, plasticity, predictive routing, or sensor I/O.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from core.adaptive_dynamics import ConductanceSynapseParameters
from core.event_driven_conductance import EventDrivenConductanceLIF
from core.event_driven_runtime import ActiveEventProjector, SparseConductanceEvents
from core.neuron_dynamics import LIFNeuron, LIFParameters, LIFState
from core.sparse_connectivity import SparseConnectivity, SparseEventProjector


SEED = 20261220
DT_MS = 0.5
CUTOFF_NS = 1e-3
ACTIVE_RATIOS = (0.0, 0.01, 0.05, 0.10, 0.20, 0.50, 1.0)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _metadata(device: torch.device) -> dict[str, object]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pytorch": str(torch.__version__),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "logical_cpu_count": __import__("os").cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "device": str(device),
        "device_type": device.type,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ),
        "github_sha": __import__("os").environ.get("GITHUB_SHA"),
        "github_run_id": __import__("os").environ.get("GITHUB_RUN_ID"),
    }


def _graph(
    n_pre: int,
    n_post: int,
    edge_count: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> SparseConnectivity:
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    pre = torch.randint(n_pre, (edge_count,), generator=generator, dtype=torch.int64)
    post = torch.randint(n_post, (edge_count,), generator=generator, dtype=torch.int64)
    weights = torch.full((edge_count,), 0.05, dtype=dtype)
    inhibitory = torch.arange(edge_count, dtype=torch.int64).remainder(5).eq(0)
    return SparseConnectivity(
        pre.to(device), post.to(device), weights.to(device), inhibitory.to(device),
        n_pre=n_pre, n_post=n_post,
    )


def _masks(
    batch_size: int,
    n_pre: int,
    active_ratio: float,
    steps: int,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cpu").manual_seed(SEED + int(active_ratio * 1000))
    total = batch_size * n_pre
    active_count = min(total, int(torch.ceil(torch.tensor(total * active_ratio)).item()))
    result = []
    for _ in range(steps):
        selected = torch.randperm(total, generator=generator)[:active_count]
        mask = torch.zeros(total, dtype=torch.bool)
        mask[selected] = True
        result.append(mask.reshape(batch_size, n_pre).to(device))
    return tuple(result)


def _dense_run(
    graph: SparseConnectivity,
    masks: tuple[torch.Tensor, ...],
    *,
    lif_parameters: LIFParameters,
    synapse_parameters: ConductanceSynapseParameters,
) -> dict[str, int]:
    batch_size = masks[0].shape[0]
    device, dtype = graph.device, graph.dtype
    projector = SparseEventProjector(graph)
    neuron = LIFNeuron(lif_parameters)
    state = neuron.initial_state(
        batch_size * graph.n_post, device=device, dtype=dtype
    )
    shape = (batch_size, graph.n_post)
    g_exc = torch.zeros(shape, device=device, dtype=dtype)
    g_inh = torch.zeros_like(g_exc)
    decay_exc = torch.exp(torch.tensor(-DT_MS / synapse_parameters.excitatory_decay_ms, device=device, dtype=dtype))
    decay_inh = torch.exp(torch.tensor(-DT_MS / synapse_parameters.inhibitory_decay_ms, device=device, dtype=dtype))
    total_edges_visited = 0
    total_spikes = 0
    active_neuron_steps = 0

    for mask in masks:
        projected = projector.project(mask)
        total_edges_visited += graph.edge_count * batch_size
        g_exc = g_exc * decay_exc + projected.excitatory_nS
        g_inh = g_inh * decay_inh + projected.inhibitory_nS
        current = (
            g_exc * (synapse_parameters.excitatory_reversal_mV - state.voltage_mV.reshape(shape))
            + g_inh * (synapse_parameters.inhibitory_reversal_mV - state.voltage_mV.reshape(shape))
        ).reshape(-1)
        state, spikes = neuron.step(current, state, dt_ms=DT_MS)
        g_exc = torch.where(g_exc <= CUTOFF_NS, torch.zeros_like(g_exc), g_exc)
        g_inh = torch.where(g_inh <= CUTOFF_NS, torch.zeros_like(g_inh), g_inh)
        total_spikes += int(spikes.sum().item())
        active_neuron_steps += batch_size * graph.n_post

    return {
        "steps": len(masks),
        "dense_edge_visits": total_edges_visited,
        "neuron_steps": active_neuron_steps,
        "spikes": total_spikes,
    }


def _sparse_run(
    graph: SparseConnectivity,
    masks: tuple[torch.Tensor, ...],
    *,
    lif_parameters: LIFParameters,
    synapse_parameters: ConductanceSynapseParameters,
) -> dict[str, int]:
    batch_size = masks[0].shape[0]
    projector = ActiveEventProjector(graph)
    runtime = EventDrivenConductanceLIF(
        lif_parameters,
        synapse_parameters,
        conductance_cutoff_nS=CUTOFF_NS,
    )
    state = runtime.initial_state(
        batch_size, graph.n_post, device=graph.device, dtype=graph.dtype
    )
    total_active_edges = 0
    total_neuron_steps = 0
    total_spikes = 0
    total_input_events = 0

    for step_index, mask in enumerate(masks):
        # nonzero/index materialization is intentionally inside the timed path.
        input_events = mask.nonzero(as_tuple=False).to(dtype=torch.int64)
        total_input_events += int(input_events.shape[0])
        projected = projector.project(input_events, batch_size=batch_size)
        total_active_edges += projected.event_count
        state, result = runtime.step(
            projected, state, step_index=step_index, dt_ms=DT_MS
        )
        total_neuron_steps += int(result.event_indices.shape[0])
        total_spikes += int(result.spikes.sum().item())

    return {
        "steps": len(masks),
        "active_edge_events": total_active_edges,
        "integrated_neuron_steps": total_neuron_steps,
        "input_events": total_input_events,
        "spikes": total_spikes,
    }


def _measure(
    fn: Callable[[], dict[str, int]],
    *,
    device: torch.device,
    warmup: int,
    runs: int,
) -> dict[str, object]:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples: list[float] = []
    counters: dict[str, int] = {}
    for _ in range(runs):
        _sync(device)
        started = time.perf_counter()
        counters = fn()
        _sync(device)
        samples.append(time.perf_counter() - started)
    return {
        "warmup_runs": warmup,
        "measured_runs": runs,
        "median_seconds": statistics.median(samples),
        "min_seconds": min(samples),
        "max_seconds": max(samples),
        "samples_seconds": samples,
        "counters": counters,
    }


def _assert_equivalent(
    graph: SparseConnectivity,
    masks: tuple[torch.Tensor, ...],
    *,
    lif_parameters: LIFParameters,
    synapse_parameters: ConductanceSynapseParameters,
) -> dict[str, object]:
    """Check dense and sparse neuron/synapse state and spike equivalence."""
    batch_size = masks[0].shape[0]
    device, dtype = graph.device, graph.dtype
    dense_projector = SparseEventProjector(graph)
    sparse_projector = ActiveEventProjector(graph)
    neuron = LIFNeuron(lif_parameters)
    dense_state = neuron.initial_state(batch_size * graph.n_post, device=device, dtype=dtype)
    shape = (batch_size, graph.n_post)
    dense_exc = torch.zeros(shape, device=device, dtype=dtype)
    dense_inh = torch.zeros_like(dense_exc)
    sparse_runtime = EventDrivenConductanceLIF(
        lif_parameters, synapse_parameters, conductance_cutoff_nS=CUTOFF_NS
    )
    sparse_state = sparse_runtime.initial_state(
        batch_size, graph.n_post, device=device, dtype=dtype
    )
    decay_exc = torch.exp(torch.tensor(-DT_MS / synapse_parameters.excitatory_decay_ms, device=device, dtype=dtype))
    decay_inh = torch.exp(torch.tensor(-DT_MS / synapse_parameters.inhibitory_decay_ms, device=device, dtype=dtype))
    max_voltage_error = 0.0
    max_refractory_error = 0.0
    max_exc_error = 0.0
    max_inh_error = 0.0
    spike_mismatches = 0

    for step_index, mask in enumerate(masks):
        dense_events = dense_projector.project(mask)
        dense_exc = dense_exc * decay_exc + dense_events.excitatory_nS
        dense_inh = dense_inh * decay_inh + dense_events.inhibitory_nS
        voltage = dense_state.voltage_mV.reshape(shape)
        current = (
            dense_exc * (synapse_parameters.excitatory_reversal_mV - voltage)
            + dense_inh * (synapse_parameters.inhibitory_reversal_mV - voltage)
        ).reshape(-1)
        dense_state, dense_spikes = neuron.step(current, dense_state, dt_ms=DT_MS)
        dense_exc = torch.where(dense_exc <= CUTOFF_NS, torch.zeros_like(dense_exc), dense_exc)
        dense_inh = torch.where(dense_inh <= CUTOFF_NS, torch.zeros_like(dense_inh), dense_inh)

        input_events = mask.nonzero(as_tuple=False).to(dtype=torch.int64)
        sparse_events = sparse_projector.project(input_events, batch_size=batch_size)
        sparse_state, sparse_result = sparse_runtime.step(
            sparse_events, sparse_state, step_index=step_index, dt_ms=DT_MS
        )
        sparse_snapshot = sparse_runtime.materialize(sparse_state)
        sparse_spikes = torch.zeros_like(dense_spikes.reshape(shape))
        if sparse_result.event_indices.numel():
            sparse_spikes[
                sparse_result.event_indices[:, 0], sparse_result.event_indices[:, 1]
            ] = sparse_result.spikes
        spike_mismatches += int(
            torch.count_nonzero(sparse_spikes.reshape(-1) != dense_spikes).item()
        )
        max_voltage_error = max(
            max_voltage_error,
            float(torch.max(torch.abs(sparse_snapshot.voltage_mV - dense_state.voltage_mV.reshape(shape))).item()),
        )
        max_refractory_error = max(
            max_refractory_error,
            float(torch.max(torch.abs(
                sparse_snapshot.refractory_remaining_ms
                - dense_state.refractory_remaining_ms.reshape(shape)
            )).item()),
        )
        max_exc_error = max(
            max_exc_error,
            float(torch.max(torch.abs(sparse_snapshot.excitatory_nS - dense_exc)).item()),
        )
        max_inh_error = max(
            max_inh_error,
            float(torch.max(torch.abs(sparse_snapshot.inhibitory_nS - dense_inh)).item()),
        )

    return {
        "max_voltage_error_mV": max_voltage_error,
        "max_refractory_error_ms": max_refractory_error,
        "max_excitatory_conductance_error_nS": max_exc_error,
        "max_inhibitory_conductance_error_nS": max_inh_error,
        "spike_mismatches": spike_mismatches,
        "equivalent": (
            max_voltage_error <= 2e-4
            and max_refractory_error <= 2e-5
            and max_exc_error <= 2e-5
            and max_inh_error <= 2e-5
            and spike_mismatches == 0
        ),
    }


def run_benchmarks(
    *,
    device: torch.device,
    warmup: int = 1,
    runs: int = 3,
    quick: bool = False,
) -> dict[str, object]:
    if warmup < 0 or runs < 1:
        raise ValueError("warmup must be non-negative and runs must be positive")
    if quick:
        batch_size, n_pre, n_post, edge_count, steps = 2, 64, 96, 768, 8
        ratios = (0.0, 0.05, 0.20, 1.0)
    else:
        batch_size, n_pre, n_post, edge_count, steps = 2, 512, 1024, 16384, 32
        ratios = ACTIVE_RATIOS

    dtype = torch.float32
    graph = _graph(n_pre, n_post, edge_count, device=device, dtype=dtype)
    lif_parameters = LIFParameters()
    synapse_parameters = ConductanceSynapseParameters()
    results: list[dict[str, object]] = []

    for ratio in ratios:
        masks = _masks(batch_size, n_pre, ratio, steps, device=device)
        equivalence = _assert_equivalent(
            graph, masks, lif_parameters=lif_parameters,
            synapse_parameters=synapse_parameters,
        )
        if not equivalence["equivalent"]:
            raise AssertionError(f"Dense/Sparse neural-step mismatch at active ratio {ratio}: {equivalence}")

        dense = _measure(
            lambda masks=masks: _dense_run(
                graph, masks, lif_parameters=lif_parameters,
                synapse_parameters=synapse_parameters,
            ),
            device=device, warmup=warmup, runs=runs,
        )
        sparse = _measure(
            lambda masks=masks: _sparse_run(
                graph, masks, lif_parameters=lif_parameters,
                synapse_parameters=synapse_parameters,
            ),
            device=device, warmup=warmup, runs=runs,
        )
        results.extend((
            {
                "name": f"matched_dense_neural_step[active_ratio={ratio:.3f}]",
                "active_ratio": ratio,
                "median_seconds": dense["median_seconds"],
                "min_seconds": dense["min_seconds"],
                "max_seconds": dense["max_seconds"],
                "samples_seconds": dense["samples_seconds"],
                "counters": dense["counters"],
                "equivalence": equivalence,
            },
            {
                "name": f"matched_sparse_neural_step[active_ratio={ratio:.3f}]",
                "active_ratio": ratio,
                "median_seconds": sparse["median_seconds"],
                "min_seconds": sparse["min_seconds"],
                "max_seconds": sparse["max_seconds"],
                "samples_seconds": sparse["samples_seconds"],
                "counters": sparse["counters"],
                "equivalence": equivalence,
            },
        ))

    return {
        "benchmark_kind": "matched_dense_sparse_projection_conductance_lif",
        "limitations": [
            "Synthetic fixed graph and deterministic input masks; not a biological validation.",
            "Includes projection, event extraction on Sparse, conductance decay, E/I current, LIF integration, refractory handling, and cutoff.",
            "Excludes graph construction, input-mask generation, recurrent feedback, plasticity, predictive routing, sensor I/O, and energy measurement.",
            "Dense and Sparse state paths are checked step-by-step for voltage, conductance, and spike equivalence before timing.",
            "Sparse runtime retains dense backing state tensors; this benchmark measures update work, not minimum resident memory.",
            "Variable event sizes and scalar counters can synchronize accelerators; inspect timings per backend.",
            "Do not transfer CPU crossover points to MPS or CUDA; calibrate each device and workload separately.",
        ],
        "environment": _metadata(device),
        "configuration": {
            "batch_size": batch_size,
            "n_pre": n_pre,
            "n_post": n_post,
            "edge_count": edge_count,
            "steps": steps,
            "dt_ms": DT_MS,
            "conductance_cutoff_nS": CUTOFF_NS,
            "active_ratios": list(ratios),
            "warmup_runs": warmup,
            "measured_runs": runs,
            "dtype": str(dtype),
            "seed": SEED,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Matched Dense/Sparse projection, conductance, and LIF benchmark."
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/matched_neural_step_benchmark.json"),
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
        device=device, warmup=args.warmup, runs=args.runs, quick=args.quick
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nWrote benchmark report: {args.output}")


if __name__ == "__main__":
    main()
