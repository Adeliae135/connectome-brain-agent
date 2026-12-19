# Portable Brain State

## Goal

Brain State checkpoints preserve the logical state of the agent independently
of the machine and accelerator that execute it. A checkpoint is not a GPU
memory dump and must never contain CUDA/MPS contexts, backend objects, open
handles, or device-specific compiled kernels.

The first implementation provides a versioned, integrity-checked foundation.
Subsystems explicitly export their state into named sections; backend adapters
restore tensors onto their selected device.

## State sections

Recommended section names:

- `connectome`: neuron IDs, region IDs, sparse edge indices, topology version.
- `neurons`: membrane voltage, adaptation, refractory state, firing/activity state.
- `synapses`: weights, excitatory/inhibitory identity, plasticity traces and bounds.
- `memory`: short-term, long-term, associative memory and retrieval metadata.
- `cognition`: attention, active goals, plans and working state.
- `learning`: optimizer state, learning schedules, reward/modulator state.
- `rng`: Python/NumPy/PyTorch generator states and counters.
- `event_queue`: pending events, timestamps and deterministic ordering metadata.

A section may contain tensors and nested dictionaries/lists of primitive values.
Tensor values are detached and copied to CPU during snapshot construction.
Mapping keys must be strings. Arbitrary Python objects are rejected.

## On-disk format

A checkpoint directory contains:

- `manifest.json`: schema version, model version, logical step, section names,
  payload filename, byte length, SHA-256 digest and JSON metadata.
- `state-<generation>.pt`: a CPU-normalized tensor/primitive payload.

The payload is written to a temporary file and atomically renamed to an immutable
generation filename. Only after it is complete is `manifest.json` atomically
replaced. An interrupted save before the manifest replacement leaves the
previous committed generation loadable. Orphaned generations may be cleaned up
by a later maintenance operation.

The loader verifies file size and SHA-256 before decoding with
`torch.load(weights_only=True)`. Manifest payload paths are restricted to local
filenames to prevent path traversal.

## Minimal use

```python
import torch
from core.brain_state import BrainStateManager, BrainStateSnapshot

manager = BrainStateManager("checkpoints/brain")
snapshot = BrainStateSnapshot(
    logical_step=1200,
    model_version="connectome-agent-v1",
    sections={
        "neurons": {
            "voltage_mV": torch.zeros(128),
            "refractory_ms": torch.zeros(128),
        },
        "synapses": {"weights": torch.ones(512)},
        "memory": {"working_items": ["current task"]},
        "rng": {"seed": 1234, "step": 1200},
    },
    metadata={"backend_at_save": "cuda", "precision": "float32"},
)
manager.save(snapshot)

# Restore on another machine; backend code moves tensors to its device.
restored = manager.load(map_location="cpu")
voltage = restored.sections["neurons"]["voltage_mV"].to("mps")
```

## Portability and compatibility

- The logical state format is backend-neutral; runtime adapters choose the
  destination device and may recompile backend-specific artifacts.
- Tensor dtype and shape are preserved. Changing precision, neuron equations,
  topology, or timestep semantics requires an explicit migration or
  compatibility check; it must not happen silently.
- Schema version 1 is strict. Unknown schema versions are rejected.
- A checkpoint captures a consistent logical instant only if the caller
  quiesces state mutation or uses a runtime snapshot barrier first.
- This foundation does not yet automatically extract every subsystem's state,
  serialize live Python objects, guarantee bit-identical CUDA/MPS execution,
  or migrate legacy `BrainPersistenceManager` checkpoints.

## Next integration work

1. Add state export/import methods to connectome, population, plasticity,
   memory and agent subsystems.
2. Include optimizer and all learning-controller state.
3. Add runtime snapshot barriers and event-queue capture.
4. Add explicit schema migrations and cross-backend conformance tests.
5. Add incremental snapshots and a write-ahead log after full snapshots are
   correct and measured.
