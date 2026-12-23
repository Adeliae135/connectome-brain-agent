# Real-time execution: bottleneck baseline

The existing [free hardware benchmarks](FREE_HARDWARE_BENCHMARKS.md)
report the 65,536-neuron, 1,048,576-edge competitive prepared workload
at 312.6 ms on actual Apple M1 MPS for 16 outer steps, 3.2 ms simulated
time. That corresponds to about 51.18 steps/s, not real time. At fixed
0.2 ms outer step, the target is 5,000 steps/s (3.2 ms wall time for
the same 16 steps); interim targets 250 and 1,000 steps/s are engineering
milestones, not promised accelerations.

First profile, rather than assuming a particular bottleneck:
- Same synthetic pulsed workload and reference dynamics, 4,096 and
  65,536 neurons, 16 directed edges per neuron, batch one, float32,
  16 outer steps, two substeps. Fixed, pair STDP, reward, competitive.
- Chunk sizes 1, 4, 8 and 16, each with warm timings and preparation
  cost separate. In every case compare full traces with the uninterrupted
  reference, require zero spike mismatches and final checkpoint parity.
  Serialize/restore one internal chunk boundary whenever one exists.
  No production changes to checks, accuracy, precision or step size.
- Report wall time/step, steps/s, neuron-steps/s, realtime fraction,
  speedup required, separate host RSS and accelerator allocation,
  actual spike activity and potential outgoing edge-event fraction.
  Potential event fraction is not actual skipped computational work.
- Separate instrumented chunk-eight run with inclusive host method
  wall times for static graph guards, checkpoint checks, neuron
  checkpoint capture and plasticity validation. Separate CPU operator
  profiler for scalar reads, index operations, copies/stacks and
  reductions. Host times are not attributable GPU kernel times,
  overlapping categories are not additive, instrumentation is not
  used to report steady-state latency.
- Free standard Linux x64 CPU and Apple ARM64 actual MPS runners;
  no CPU fallback when MPS is requested. CUDA later on a genuinely
  available free device. The same model must retain output and state
  parity before an optimized backend can replace the reference.

Synthetic stress is not equivalent to cognitive throughput, biological
accuracy or energy use. Investigate the measured cost before choosing
kernel fusion/dispatch rework, checkpoint boundary cost, trace
materialization or activity-sparse synapse work. Do not simply drop
validity checks, reduce precision or count batched independent trials
as single-stream real-time latency.

```sh
python -m evaluation.heterogeneous_realtime_profile --device cpu --output artifacts/realtime.json
```

## Profile measured on PR #351 (baseline)

Exact PR head `e8dd26d7559217763f7ea58ddd43bbaa41eebba7`, main merge `9f27c9a952a410911efee1f46e42178999fd446b`, run [51406364603](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51406364603). Linux CPU and actual Apple MPS, PyTorch 2.16.0, 32 conditions each, no spike mismatches; all full trace and checkpoint comparisons passed, and 24/24 internal continuation tests per device passed (8 single-chunk cases not applicable).

65,536 neurons, 1,048,576 edges; batch 1; 16 outer steps at 0.2 ms with two substeps; steps/s by chunk:

| Device / mode | 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| CPU fixed | 10.19 | 33.70 | 55.39 | 79.14 |
| CPU pair | 6.59 | 16.71 | 22.52 | 27.24 |
| CPU reward | 6.31 | 16.29 | 22.16 | 26.87 |
| CPU competitive | 6.04 | 15.70 | 21.49 | 26.01 |
| MPS fixed | 9.23 | 35.64 | 77.45 | 145.06 |
| MPS pair | 6.60 | 25.70 | 49.26 | 69.63 |
| MPS reward | 5.47 | 24.86 | 40.64 | 56.17 |
| MPS competitive | 7.22 | 26.09 | 42.42 | 65.83 |

Potential outgoing event fraction: 12.5%, not a claim of skipped work. CPU competitive chunk8: 290 index_select calls, 172.3 ms host self time; checkpoint 148.3 ms inclusive, plasticity validation 105.1 ms inclusive. MPS competitive chunk8: 111 scalar reads, 221.7 ms host self time; checkpoint 151.4 ms inclusive. Host timings may contain device waits; neither additive nor GPU kernel timings. Real-time target remains 5,000 outer steps/s.

## Checkpoint predicate aggregation experiment

Keep shape/device/dtype/identity/step/history/inhibition/bounds/budget and numeric checks. Combine the scalar finite and nonnegative predicates on the same device before reading a result on the host (no concatenation of large state tensors; no deferred invalid checkpoint acceptance). Multiple concurrent malformed fields may now report metadata mismatch before a numeric error; single-field rejects retain their reason. No plasticity update, projection order, trace, state format, fingerprint, or time step changes. Compare unchanged base SHA and candidate in the same runner using the full 32-condition profile, without asserting a wall-time win from noisy samples. Require fewer host scalar reads where the profiler is available, parity and identical activity; report actual wall-time speedups and regressions. Baseline first, candidate second; timing variability remains.
