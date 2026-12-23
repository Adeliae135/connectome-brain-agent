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
