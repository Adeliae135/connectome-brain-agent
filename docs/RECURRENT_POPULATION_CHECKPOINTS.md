# Resumable Recurrent Population State

The recurrent LIF reference runtime can now pause and resume without losing
its dynamic neural, synaptic, plasticity, or delayed-event state.

## What is preserved

`PopulationRuntimeState` captures:

- LIF membrane voltage and remaining refractory time.
- Excitatory and inhibitory conductance state.
- Pair-STDP pre- and post-synaptic traces.
- Batch-specific synaptic weights.
- Pending excitatory and inhibitory events that must be consumed on the next
  integration step.
- The logical simulation step.

Pending events are essential: spikes emitted at the end of a chunk are queued
for the next step. Omitting them would make a split simulation differ from an
uninterrupted simulation.

## Save a checkpoint

```python
from core.brain_state import BrainStateManager, BrainStateSnapshot

result = backend.simulate(request)
runtime_state = result.final_runtime_state

snapshot = BrainStateSnapshot(
    sections=runtime_state.to_sections(),
    logical_step=runtime_state.logical_step,
    model_version="recurrent-lif-v1",
    metadata={
        "backend": "torch-reference",
        "dt_ms": request.dt_ms,
        "batch_size": request.current_pA.shape[1],
        "neuron_count": request.current_pA.shape[2],
        "edge_count": request.connectivity.edge_count,
    },
)
BrainStateManager("checkpoints/brain").save(snapshot)
```

## Restore and resume

```python
from core.brain_state import BrainStateManager
from core.neural_population_runtime import (
    PopulationRuntimeState,
    PopulationSimulationRequest,
)

snapshot = BrainStateManager("checkpoints/brain").load(map_location="cpu")
runtime_state = PopulationRuntimeState.from_sections(
    snapshot.sections, device=selected_device, dtype=selected_dtype
)

resumed = backend.simulate(
    PopulationSimulationRequest(
        current_pA=next_input_chunk,
        dt_ms=dt_ms,
        connectivity=connectivity,
        stdp_parameters=stdp_parameters,
        conductance_parameters=conductance_parameters,
        initial_runtime_state=runtime_state,
    )
)
```

The connectivity topology and dynamics configuration are fingerprinted into the
runtime state. Resume rejects a changed edge ordering, excitatory/inhibitory
assignment, timestep, STDP configuration, or conductance configuration. The
fingerprint deliberately excludes initial edge weights because evolving weights
are already part of the saved plasticity state. The resumed request must still
use the same batch size, neuron count, tensor dtype, and a compatible device.
The runtime validates these conditions before continuing.

## Correctness guarantee and limits

The test suite compares an uninterrupted simulation with a simulation split
into two chunks, serialized through `BrainStateManager`, restored, and resumed.
It checks voltage and spike traces, evolving weights, final neuron and synapse
state, STDP traces, pending events, and logical step.

This establishes deterministic CPU reference continuation for the tested
configuration. It does not yet prove bit-identical continuation across CUDA,
MPS, or MLX. Cross-backend migration requires numerical conformance tests and
must preserve topology and parameter identity.
