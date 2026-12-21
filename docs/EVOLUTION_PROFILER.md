# Evolution Profiler (E1)

## Purpose

E1 adds a reusable measurement layer for evolutionary experiments. It records
latency distributions, explicit operation counts when supplied by a benchmark,
Python allocation peaks, accelerator allocation peaks when supported, runtime
metadata, workload configuration, and a deterministic environment fingerprint.

It also ingests the repository's matched Dense/Sparse neural-step benchmark so
measured crossover behavior can be inspected by active input ratio.

## API

- `profile_callable(...)`: warmups, synchronized repeated timings, median,
  mean, nearest-rank p95, min/max, optional explicit operation count, optional
  Python `tracemalloc` peak, CUDA peak tensor allocation, environment metadata.
- `load_matched_neural_step_report(report)`: validates report kind, workload
  identity, Dense/Sparse pairing, positive timing samples, and equivalence
  records; returns one observation per active ratio.
- `measurement_to_dict(measurement)`: JSON-serializable cost record.

## Measurement semantics

- Operation counts are never inferred from elapsed time. The caller must
  provide a defensible count or leave it null.
- Python tracemalloc measures Python-managed allocations, not total process
  RSS, PyTorch CPU tensor storage, or total system memory.
- CUDA peak allocation uses PyTorch's allocator statistics. MPS peak memory
  is not reported because a comparable per-run peak counter is not available
  in this implementation.
- Timings are workload-, device-, backend-, precision-, and environment-
  specific. Do not transfer CPU results to Apple MPS or CUDA.
- Benchmark reports are accepted only when both paths explicitly report
  equivalent results. This validates the supplied report's assertion; it does
  not independently rerun the numerical comparison.

## Evolution integration boundary

This profiler produces cost evidence only. It does not fabricate cognitive
scores, biological-fidelity scores, or stability scores. Those must come from
separate, versioned evaluators before a complete EvolutionCandidate can be
created and considered for selection.

A matched neural-step observation is also workload-specific: batch size,
pre/post population sizes, edge count, steps, timestep, cutoff, dtype, backend,
and device must remain attached to the observation. A calibration for one
workload must not be silently reused for another.
