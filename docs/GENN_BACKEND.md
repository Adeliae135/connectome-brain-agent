# GeNN LIF backend

## Scope

This is the first concrete optional simulator adapter. It targets PyGeNN 5 and
implements only the repository's current-driven LIF request path.

Supported:
- LIF requests with current input shaped [time] or [time, batch].
- Independent batch elements mapped to neurons in one GeNN population.
- Float32 execution on GeNN CUDA or single-threaded CPU targets.
- Optional initial voltage and refractory state.
- Voltage and boolean spike traces plus final LIF state.

Explicitly unsupported (rejected, not ignored):
- AdEx.
- Current-based synaptic-current traces.
- Conductance event inputs and initial conductance state.
- Plastic synapses and recurrent sparse connectivity.

## Numerical contract

The adapter uses the same parameter values and exact passive-membrane
integration used by the core LIF reference:

    tau = C / gL
    V_inf = Vrest + I / gL
    V_next = V_inf + (V - V_inf) * exp(-active_dt / tau)

Refractory handling preserves the reference rule: if the remaining refractory
time is greater than the step, voltage is held at reset and the counter is
decremented; if it ends within the step, only the remaining active fraction is
integrated. Threshold and reset remain discrete at the end of the step.

Units are kept consistent with the reference implementation: voltage mV,
current pA, capacitance pF, conductance nS, and time ms.

## Data movement and performance caveat

The input current trace is flattened in time-major, neuron-minor order and
preloaded once into a pointer-typed Extra Global Parameter (EGP) before
`build()`/`load()`. Each current-source neuron owns a device-side step cursor
and indexes `currentTrace[stepIndex * num_neurons + id]`, avoiding host-to-device
input transfers inside the timestep loop. Voltage and spike traces are still
pulled to the host every timestep to preserve the existing trace contract;
that output synchronization is the next optimization target. No GPU speedup
is claimed until an actual GeNN-equipped runner executes conformance and
throughput benchmarks.

## Installation and selection

PyGeNN is not a core dependency. Install a compatible GeNN 5 + PyGeNN
environment separately, then explicitly register the adapter:

    from core.backends.genn import create_backend
    from core.backend_plugins import BackendPluginRegistry

    registry = BackendPluginRegistry()
    registry.register_factory("genn-cuda", lambda: create_backend(backend="cuda"))
    registry.load_backend("genn-cuda")

For a CPU-only GeNN build, use create_backend(backend="single_threaded_cpu")
and register it under genn-cpu.

## Validation status

The regular cross-platform CI validates import isolation and request rejection
without requiring GeNN. Actual PyGeNN code generation, CUDA execution,
numerical conformance, and throughput benchmarks require an environment with
GeNN installed and are reported separately from ordinary CI.
