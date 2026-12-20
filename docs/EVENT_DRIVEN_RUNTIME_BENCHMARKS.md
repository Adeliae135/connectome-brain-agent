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

- Dense boolean-mask projection versus active-event projection at several
  presynaptic activity ratios.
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
- Dense projection receives a dense boolean mask. Sparse projection receives
  an already extracted event-index list; event extraction is intentionally
  outside the timed projector call. Compare this microbenchmark with the
  end-to-end recurrent circuit result rather than treating it as total pipeline
  speed.
- Variable-length events, `.item()`, and dynamic indexing can synchronize
  accelerators. GPU/MPS performance must be measured on the actual device.
- CPU peak tensor memory is not reported because there is no stable public
  PyTorch API for per-operation CPU allocator peak memory.
- No speedup, energy reduction, or superiority over a trained AI baseline is
  asserted. Such claims require matched tasks, quality targets, and hardware.
