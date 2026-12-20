# Event-driven runtime benchmarks

Run a short CPU smoke benchmark:

```bash
python -m evaluation.event_driven_runtime_benchmark --device cpu --quick --warmup 0 --runs 1
```

Run a fuller benchmark on the selected local backend:

```bash
python -m evaluation.event_driven_runtime_benchmark --device auto --warmup 2 --runs 5
```

The command writes a JSON report to
`artifacts/event_driven_runtime_benchmark.json` by default. Use
`--output PATH` to select another location.

## Workloads

- Dense boolean-mask projection versus active-event projection across a 17-point
  activity sweep (0%, 1%, 2.5%, 5%, 7.5%, 10%, 12.5%, 15%, 17.5%, 20%,
  25%, 30%, 40%, 50%, 65%, 80%, 100%), with both projection-only and
  end-to-end extraction-plus-projection timings.
- Projection sweep masks use exact event cardinalities (ceil of requested
  ratio times batch/population size, including an exact zero-event case), not
  Bernoulli samples. This removes
  random active-count variation between adjacent sweep points. The seed still
  determines which input neurons are active.
- Active-set conductance LIF integration.
- Event-local three-factor plasticity, including periodic non-zero modulatory
  updates.
- End-to-end predictive sensory routing with delayed recurrent conductance
  feedback.

The report records Python/PyTorch/platform/device metadata, warmup and measured
samples, median/min/max wall time, backend-specific memory observations, and
logical event/active-step counters.

## Interpretation limits

- Synthetic graph topologies and inputs are used; these are not anatomical
  reconstructions or biological-validity tests.
- Logical event counts are not FLOP counts.
- The projection-only pair excludes sparse event extraction. A second paired
  comparison starts from the same pre-existing dense boolean mask: dense
  projection consumes it directly, while sparse projection includes
  `nonzero` extraction and event-index materialization. Mask generation is
  excluded equally from both. Use the second pair to estimate the
  extraction-inclusive break-even region; it still does not include upstream
  sensor acquisition or predictive routing.
- Dense projection materializes two dense conductance tensors
  `[batch, n_post]`; active-event projection returns sparse per-edge event
  records. These encode equivalent conductance increments (covered by the
  dense-reference equivalence test) but have different output representations.
  The extraction-inclusive timing is therefore a projection-representation
  comparison, not yet a matched full neural-step benchmark with equivalent
  downstream consumers. Do not treat its crossover as a production policy
  until Dense and Sparse consumer paths are benchmarked end to end.
- The activity sweep is a measurement grid, not a hard-coded runtime policy.
  A crossover observed on one CPU/device and graph size must not be assumed
  to transfer to another backend, connectivity density, batch size, or
  population size. Runtime switching requires separate calibration and
  hysteresis to avoid oscillation near the boundary.
- Variable-length events, `.item()`, and dynamic indexing can synchronize
  accelerators. GPU/MPS performance must be measured on the actual device.
- CPU peak tensor memory is not reported because there is no stable public
  PyTorch API for per-operation CPU allocator peak memory.
- No speedup, energy reduction, or superiority over a trained AI baseline is
  asserted. Such claims require matched tasks, quality targets, and hardware.

See [ADAPTIVE_EXECUTION.md](ADAPTIVE_EXECUTION.md) for constructing a
workload-specific latency profile and using the hysteretic Dense/Sparse
execution controller.
