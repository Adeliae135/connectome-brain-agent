# Matched Dense/Sparse Neural-Step Benchmark

Run:

\`\`\`bash
python -m evaluation.matched_neural_step_benchmark --device cpu --warmup 1 --runs 3
\`\`\`

For a small correctness/CI smoke test:

\`\`\`bash
python -m evaluation.matched_neural_step_benchmark --device cpu --quick --warmup 0 --runs 1
\`\`\`

The benchmark compares two paths over the same pre-generated presynaptic
spike masks and fixed graph:

1. **Dense:** dense mask → dense conductance projection → conductance decay and
   E/I current → full-population LIF integration → refractory handling and
   conductance cutoff.
2. **Sparse:** timed mask-to-event extraction → active-edge projection →
   active-set conductance decay and E/I current → selected-neuron LIF
   integration → refractory handling and conductance cutoff.

Input-mask generation and graph construction are excluded equally. Sparse
event extraction is included in the Sparse timing. Both paths use the same
LIF and synapse parameters, timestep, graph, masks, and conductance cutoff.

Before timing each activity ratio, a step-by-step reference pass checks
voltage, refractory state, excitatory conductance, inhibitory conductance, and spike equivalence.
A ratio is not benchmarked if this check fails.

## Interpretation

This is the first matched downstream-consumer comparison for the current
conductance/LIF path. It includes projection and neuron/synapse updates, unlike
the earlier projection-only crossover sweep.

It is still not the complete cognitive runtime. It excludes recurrent
feedback, event-local plasticity, predictive routing, sensory acquisition,
memory, and energy measurement. Sparse state uses dense backing tensors, so
this benchmark measures update-path work and latency, not a compact-memory
implementation.

The workload is synthetic and fixed-size. Reported results must be tied to the
actual backend, device, graph size, batch size, dtype, and run configuration.
Do not transfer a CPU crossover to Apple MPS or NVIDIA CUDA. Run the benchmark
on each target device before building a calibration profile for that device.

No speedup or energy reduction is assumed. Compare medians and sample spread,
inspect equivalence results, and repeat on physical target hardware.
