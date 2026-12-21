# Neural runtime backend plugins

## Design

The core `NeuralRuntime` remains the single owner of instantiated simulation
backends and the explicit dispatch path. Optional simulator integrations are
registered as zero-argument factories through
`BackendPluginRegistry`.

The plugin registry provides:

- Lazy factory registration: registering a plugin does not import its engine.
- Optional Python entry-point discovery under
  `connectome_brain_agent.neural_backends`.
- Explicit per-plugin loading; no implicit fallback or automatic engine switch.
- Capability-name validation before a backend enters the runtime.
- Clear errors when an optional dependency is absent or plugin construction fails.

A plugin entry point must resolve to a zero-argument callable that returns an
object implementing `NeuralSimulationBackend`. Its
`BackendCapabilities.name` must exactly match the entry-point name.

## Example

```python
from core.backend_plugins import BackendPluginRegistry
from core.neural_runtime import SimulationRequest, create_reference_runtime

runtime = create_reference_runtime(device="cpu")
plugins = BackendPluginRegistry(runtime)
plugins.discover_entry_points()

# Loading is explicit and may import an optional dependency.
plugins.load_backend("genn-cuda")

result = runtime.simulate(request, backend_name="genn-cuda")
```

A plugin package can declare an entry point in its package metadata:

```toml
[project.entry-points."connectome_brain_agent.neural_backends"]
genn-cuda = "connectome_genn.plugin:create_backend"
```

## Planned integrations

- **GeNN**: first candidate for CUDA point-neuron and sparse SNN workloads.
  The adapter must preserve the repository's event timing and plasticity
  semantics or explicitly reject unsupported request features.
- **Arbor**: morphology-aware cable-cell and multi-compartment workloads.
  It is a different simulation abstraction, not a drop-in replacement for
  homogeneous LIF tensor stepping.
- **MLX**: Apple Silicon tensor compute path; not classified as a dedicated
  biological SNN simulator.
- **Brian2, NEST, NEURON/CoreNEURON**: optional specialized engines selected by
  workload and model fidelity.

## Compatibility policy

Backend selection remains explicit. A backend must declare supported models
and devices. Future adapters will add capability declarations for synapse
types, plasticity rules, morphology, precision, batching, and deterministic
reductions. Unsupported features must fail clearly rather than be approximated
silently.

The PyTorch reference remains the golden correctness implementation. Every
accelerated backend must pass shared conformance fixtures before it is used in
production experiments.
