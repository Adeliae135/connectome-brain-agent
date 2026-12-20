"""Direct benchmarks for sparse event-driven conductance and recurrent circuits.

These are synthetic engineering workloads, not biological validation. Dense and
sparse projection timings are reported separately because event extraction,
accelerator synchronization, and variable-length outputs can dominate sparse
execution. No speedup is assumed from operation counts alone.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import torch

from core.event_driven_conductance import EventDrivenConductanceLIF
from core.event_driven_conductance_plasticity import EventDrivenConductancePlasticity
from core.event_driven_runtime import ActiveEventProjector
from core.eligibility_traces import ThreeFactorSTDPParameters
from core.neuron_dynamics import LIFParameters
from core.predictive_sparse_runtime import PredictiveSparseConfig
from core.recurrent_predictive_conductance_circuit import RecurrentPredictiveConductanceCircuit
from core.online_predictive_model import OnlinePredictiveConfig
from core.sparse_connectivity import SparseConnectivity, SparseEventProjector


SEED = 20261220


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
        "logical_cpu_count": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "device": str(device),
        "device_type": device.type,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ),
        "github_sha": os.environ.get("GITHUB_SHA"),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
    }


def _measure(
    name: str,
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
    median = statistics.median(samples)
    result: dict[str, object] = {
        "name": name,
        "warmup_runs": warmup,
        "measured_runs": runs,
        "median_seconds": median,
        "min_seconds": min(samples),
        "max_seconds": max(samples),
        "samples_seconds": samples,
        "counters": counters,
    }
    if device.type == "cuda":
        result["peak_device_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    elif device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        result["current_device_memory_bytes"] = torch.mps.current_allocated_memory()
    return result


def _graph(
    n_pre: int,
    n_post: int,
    edge_count: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> SparseConnectivity:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    pre = torch.randint(n_pre, (edge_count,), generator=generator, dtype=torch.int64)
    post = torch.randint(n_post, (edge_count,), generator=generator, dtype=torch.int64)
    weights = torch.full((edge_count,), 0.05, dtype=dtype)
    inhibitory = torch.arange(edge_count, dtype=torch.int64).remainder(5).eq(0)
    return SparseConnectivity(
        pre.to(device), post.to(device), weights.to(device), inhibitory.to(device),
        n_pre=n_pre, n_post=n_post,
    )


def _spike_events(
    batch_size: int,
    neuron_count: int,
    active_ratio: float,
    *,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    mask = torch.rand((batch_size, neuron_count), generator=generator) < active_ratio
    mask = mask.to(device)
    return mask, mask.nonzero(as_tuple=False).to(dtype=torch.int64)

def _spike_events_exact(
    batch_size: int,
    neuron_count: int,
    active_ratio: float,
    *,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a deterministic mask with an exact requested event cardinality."""
    if not 0.0 < active_ratio <= 1.0:
        raise ValueError("active_ratio must be in (0, 1]")
    total = batch_size * neuron_count
    active_count = min(total, max(1, int(torch.ceil(torch.tensor(total * active_ratio)).item())))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    selected = torch.randperm(total, generator=generator)[:active_count]
    mask = torch.zeros(total, dtype=torch.bool)
    mask[selected] = True
    mask = mask.reshape(batch_size, neuron_count).to(device)
    return mask, mask.nonzero(as_tuple=False).to(dtype=torch.int64)


def _projection_sweep(
    graph: SparseConnectivity,
    *,
    device: torch.device,
    batch_size: int,
    active_ratios: tuple[float, ...],
    warmup: int,
    runs: int,
) -> list[dict[str, object]]:
    dense = SparseEventProjector(graph)
    sparse = ActiveEventProjector(graph)
    results: list[dict[str, object]] = []
    for ratio_index, ratio in enumerate(active_ratios):
        mask, events = _spike_events_exact(
            batch_size, graph.n_pre, ratio, device=device, seed=SEED + ratio_index
        )
        dense_result = _measure(
            f"dense_projection[active_ratio={ratio:.3f}]",
            lambda mask=mask: _count_dense(dense.project(mask)),
            device=device, warmup=warmup, runs=runs,
        )
        sparse_result = _measure(
            f"active_event_projection[active_ratio={ratio:.3f}]",
            lambda events=events: _count_sparse(
                sparse.project(events, batch_size=batch_size)
            ),
            device=device, warmup=warmup, runs=runs,
        )

        # End-to-end projection comparison from the same already-available
        # dense spike mask. Dense consumes the mask directly; sparse must pay
        # the nonzero/index materialization cost on every measured iteration.
        dense_pipeline_result = _measure(
            f"dense_projection_pipeline[active_ratio={ratio:.3f}]",
            lambda mask=mask: _count_dense(dense.project(mask)),
            device=device, warmup=warmup, runs=runs,
        )
        sparse_pipeline_result = _measure(
            f"sparse_extraction_plus_projection[active_ratio={ratio:.3f}]",
            lambda mask=mask: _count_sparse(
                sparse.project(
                    mask.nonzero(as_tuple=False).to(dtype=torch.int64),
                    batch_size=batch_size,
                )
            ),
            device=device, warmup=warmup, runs=runs,
        )
        dense_result["active_ratio"] = ratio
        sparse_result["active_ratio"] = ratio
        dense_pipeline_result["active_ratio"] = ratio
        sparse_pipeline_result["active_ratio"] = ratio
        dense_result["input_spike_count"] = int(events.shape[0])
        sparse_result["input_spike_count"] = int(events.shape[0])
        dense_pipeline_result["input_spike_count"] = int(events.shape[0])
        sparse_pipeline_result["input_spike_count"] = int(events.shape[0])
        results.extend((
            dense_result, sparse_result,
            dense_pipeline_result, sparse_pipeline_result,
        ))
    return results


def _count_dense(result: object) -> dict[str, int]:
    return {"dense_output_elements": int(result.excitatory_nS.numel() * 2)}


def _count_sparse(result: object) -> dict[str, int]:
    return {"projected_edge_events": int(result.event_count)}


def _conductance_workload(
    graph: SparseConnectivity,
    *,
    device: torch.device,
    batch_size: int,
    steps: int,
    active_ratio: float,
    seed: int,
) -> dict[str, int]:
    projector = ActiveEventProjector(graph)
    runtime = EventDrivenConductanceLIF(
        LIFParameters(), conductance_cutoff_nS=1e-4
    )
    state = runtime.initial_state(batch_size, graph.n_post, device=device, dtype=graph.dtype)
    total_events = 0
    total_active_neurons = 0
    total_spikes = 0
    for step in range(steps):
        _, indices = _spike_events(
            batch_size, graph.n_pre, active_ratio, device=device,
            seed=seed + step,
        )
        events = projector.project(indices, batch_size=batch_size)
        state, output = runtime.step(
            events, state, step_index=step, dt_ms=0.1
        )
        total_events += events.event_count
        total_active_neurons += int(output.active_indices.numel())
        total_spikes += int(output.spikes.sum().item())
    return {
        "input_spike_events": total_events,
        "integrated_active_neuron_steps": total_active_neurons,
        "output_spikes": total_spikes,
        "population_neuron_steps": batch_size * graph.n_post * steps,
    }


def _plasticity_workload(
    graph: SparseConnectivity,
    *,
    device: torch.device,
    batch_size: int,
    steps: int,
    active_ratio: float,
    seed: int,
) -> dict[str, int]:
    rule = EventDrivenConductancePlasticity(
        graph,
        ThreeFactorSTDPParameters(weight_max=1.0),
    )
    state = rule.initial_state(batch_size)
    total_pre = 0
    total_post = 0
    total_touched = 0
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for step in range(steps):
        pre_mask = torch.rand((batch_size, graph.n_pre), generator=generator) < active_ratio
        post_mask = torch.rand((batch_size, graph.n_post), generator=generator) < active_ratio
        pre = pre_mask.to(device).nonzero(as_tuple=False).to(dtype=torch.int64)
        post = post_mask.to(device).nonzero(as_tuple=False).to(dtype=torch.int64)
        result = rule.step(
            pre, post, state, step_index=step, dt_ms=0.1,
            modulator=0.05 if step % 8 == 7 else 0.0,
        )
        total_pre += int(pre.shape[0])
        total_post += int(post.shape[0])
        total_touched += int(result.touched_edge_indices.numel())
    return {
        "pre_spike_events": total_pre,
        "post_spike_events": total_post,
        "touched_edge_steps": total_touched,
        "configured_batch_edge_steps": batch_size * graph.edge_count * steps,
    }


def _recurrent_circuit_workload(
    sensory_graph: SparseConnectivity,
    recurrent_graph: SparseConnectivity,
    *,
    device: torch.device,
    batch_size: int,
    steps: int,
    feature_count: int,
    seed: int,
) -> dict[str, int]:
    circuit = RecurrentPredictiveConductanceCircuit(
        sensory_graph,
        recurrent_graph,
        recurrent_delay_steps=1,
        predictor_config=OnlinePredictiveConfig(),
        routing_config=PredictiveSparseConfig(
            threshold=0.35, hysteresis_ratio=0.8,
            ema_decay=0.1, max_active_features_per_batch=feature_count,
        ),
    )
    state = circuit.initial_state(batch_size)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    initial_input = torch.rand((batch_size, feature_count), generator=generator)
    # First observation is intentionally novel; stable follow-up inputs should
    # allow predictive routing to suppress redundant sensory traffic.
    inputs = initial_input.unsqueeze(0).expand(steps, -1, -1).contiguous()
    inputs = inputs.to(device=device, dtype=sensory_graph.dtype)
    active_features = 0
    output_spikes = 0
    recurrent_events = 0
    pending_deliveries = 0
    for step in range(steps):
        state, result = circuit.step(
            inputs[step], state, step_index=step, dt_ms=0.1,
            sensory_modulator=0.01 if step % 8 == 7 else 0.0,
            recurrent_modulator=0.01 if step % 8 == 7 else 0.0,
        )
        active_features += int(result.routing.active_indices.shape[0])
        output_spikes += int(result.neural.spikes.sum().item())
        recurrent_events += result.scheduled_recurrent_event_count
        pending_deliveries += len(state.queue.pending)
    return {
        "routed_feature_events": active_features,
        "output_spikes": output_spikes,
        "scheduled_recurrent_events": recurrent_events,
        "pending_recurrent_batches_observed": pending_deliveries,
        "dense_input_feature_steps": batch_size * feature_count * steps,
        "logical_steps": steps,
    }


def run_benchmarks(
    *,
    device: torch.device,
    warmup: int = 1,
    runs: int = 3,
    quick: bool = False,
) -> dict[str, object]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(SEED)
    dtype = torch.float32
    neuron_count = 48 if quick else 256
    feature_count = 48 if quick else 256
    batch_size = 2
    steps = 6 if quick else 32
    edge_multiplier = 3 if quick else 8
    edge_count = neuron_count * edge_multiplier
    # Dense sweep around the observed 5%-20% crossover. Exact event counts
    # make adjacent points comparable instead of relying on Bernoulli variance.
    active_ratios = (
        0.01, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175,
        0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 1.0,
    )
    sensory_graph = _graph(
        feature_count, neuron_count, edge_count, device=device,
        dtype=dtype, seed=SEED + 1,
    )
    recurrent_graph = _graph(
        neuron_count, neuron_count, edge_count, device=device,
        dtype=dtype, seed=SEED + 2,
    )

    results = _projection_sweep(
        sensory_graph, device=device, batch_size=batch_size,
        active_ratios=active_ratios, warmup=warmup, runs=runs,
    )
    for ratio in (0.01, 0.05, 0.20):
        results.append(_measure(
            f"event_driven_conductance_lif[active_ratio={ratio:.3f}]",
            lambda ratio=ratio: _conductance_workload(
                sensory_graph, device=device, batch_size=batch_size,
                steps=steps, active_ratio=ratio, seed=SEED + 100,
            ),
            device=device, warmup=warmup, runs=runs,
        ))
        results.append(_measure(
            f"event_local_three_factor_plasticity[active_ratio={ratio:.3f}]",
            lambda ratio=ratio: _plasticity_workload(
                sensory_graph, device=device, batch_size=batch_size,
                steps=steps, active_ratio=ratio, seed=SEED + 200,
            ),
            device=device, warmup=warmup, runs=runs,
        ))

    results.append(_measure(
        "recurrent_predictive_conductance_circuit",
        lambda: _recurrent_circuit_workload(
            sensory_graph, recurrent_graph, device=device,
            batch_size=batch_size, steps=steps,
            feature_count=feature_count, seed=SEED + 300,
        ),
        device=device, warmup=warmup, runs=runs,
    ))
    return {
        "schema_version": 1,
        "benchmark_kind": "event_driven_runtime_direct_execution",
        "scientific_scope": (
            "Synthetic direct module workloads. Timing includes Python orchestration "
            "and tensor operations; it is not biological validation or a claim of "
            "superior performance against a matched trained AI system."
        ),
        "measurement_notes": {
            "sparse_projection": (
                "Projection-only timings use a pre-extracted sparse event list. "
                "The paired dense_projection_pipeline and "
                "sparse_extraction_plus_projection timings start from the same "
                "pre-existing dense boolean spike mask; sparse timing includes "
                "nonzero event extraction and index materialization. Input mask "
                "generation is excluded equally from both pipeline timings."
            ),
            "operation_counts": (
                "Counters describe logical events or active neuron steps, not FLOPs."
            ),
            "memory": (
                "CUDA peak allocation and MPS current allocation are backend-specific; "
                "CPU peak tensor memory is not reported."
            ),
            "accelerator_caveat": (
                "Variable-length events and scalar counters may synchronize accelerators."
            ),
        },
        "environment": _metadata(device),
        "configuration": {
            "quick": quick,
            "warmup_runs": warmup,
            "measured_runs": runs,
            "dtype": str(dtype),
            "neuron_count": neuron_count,
            "feature_count": feature_count,
            "batch_size": batch_size,
            "steps": steps,
            "sensory_edge_count": sensory_graph.edge_count,
            "recurrent_edge_count": recurrent_graph.edge_count,
            "active_ratios": list(active_ratios),
            "seed": SEED,
        },
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark sparse event-driven conductance and recurrent circuits."
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/event_driven_runtime_benchmark.json"),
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
        device=device, warmup=args.warmup, runs=args.runs, quick=args.quick,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nWrote benchmark report: {args.output}")


if __name__ == "__main__":
    main()