# Neural Runtime reference benchmark

This first implementation establishes the common contract and a PyTorch reference
adapter. It does not install or invoke GeNN, Arbor, MLX, Brian 2, NEST, or NEURON.

## Run

```bash
python -m evaluation.neural_runtime_benchmark --model lif --steps 1000 --batch-size 128 --device cpu
python -m evaluation.neural_runtime_benchmark --model adex --steps 1000 --batch-size 128 --device mps
```

Use `--output report.json` to save a machine-readable report. Use the same
seed, workload dimensions, model parameters, precision, and timestep when
comparing future adapters.

## Current contract

- `SimulationRequest`: model, current trace, timestep, optional initial state,
  and optional AdEx synaptic-current trace.
- `BackendCapabilities`: declared supported models/devices and execution traits.
- `SimulationResult`: voltage, spikes, optional adaptation, final state, and
  runtime metadata.
- `NeuralRuntime`: explicit backend registration and named dispatch.
- `TorchReferenceBackend`: wraps the existing LIF and AdEx implementations.

No automatic backend fallback occurs. Unsupported models/devices fail explicitly.
Conductance synapse event scheduling, delays, STDP, morphology, and distributed
execution are not yet part of the runtime contract.

## Benchmark interpretation

The current report measures elapsed simulation time, steps/second,
neuron-steps/second, spike count, runtime metadata, and CUDA peak allocated
memory when applicable. It separates warm-up from measured runs and synchronizes
accelerators around timing.

This is an initial engineering benchmark, not yet a cross-framework scientific
equivalence suite. It does not currently measure energy, host RSS, synaptic
events/second, spike-time error, or model fidelity. Those must be added before
selecting a production default backend.
