# Repository Module Benchmarks

Run the actual repository implementations rather than standalone re-creations:

```bash
python -m evaluation.repository_module_benchmark --device auto
```

Quick smoke workload:

```bash
python -m evaluation.repository_module_benchmark --device cpu --quick --warmup 1 --runs 3
```

The runner directly executes:

- `SparseEventProjector.project`
- `PairSTDP.step`
- `TorchRecurrentPopulationBackend.simulate` (LIF + conductance + sparse projection + pair-STDP)
- `TorchThreeFactorRecurrentPopulationBackend.simulate`
- `MultiCompartmentDendriticNeuron.simulate` at multiple compartment counts
- `AdaptiveResolutionScheduler.plan`

The JSON report records environment, exact workload configuration, warmups,
per-run timings, median/min/max, and throughput in workload-specific units.
Different workload unit types are intentionally not treated as directly
comparable scores.

The GitHub Actions workflow runs the same modules on a Linux CPU runner and
uploads the JSON report as an artifact. This is a reproducible CI-host baseline,
not an M1 Max or CUDA measurement. Run with `--device mps` on Apple Silicon
or `--device cuda` on a supported NVIDIA host for device-specific results.

CPU tensor peak memory and energy are not reported: this runner does not claim
a reliable per-operation measurement for them. The synthetic graph and
morphologies are throughput probes, not empirical connectome reconstructions.
