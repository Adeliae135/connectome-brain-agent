# Versioned runtime checkpoints

`RuntimeCheckpointStore` is the canonical persistence path for a running
`BrainDaemon`. It complements, rather than silently changes, the older
`BrainPersistenceManager` used by evolution/skill-library workflows.

## Contents

Schema version 1 stores:

- Model `state_dict`.
- Optimizer moments keyed by model parameter name, allowing safe restoration
  after the optimizer is reconstructed.
- Optional `BrainSessionState`, including cortical, SSM, sensory, prediction,
  and text-context state, session ID, timestamps, and turn count.
- PyTorch CPU RNG state and Python RNG state; CUDA RNG states when available.
- JSON-compatible experiment metadata and a save timestamp.
- SHA-256 integrity digest over the serialized payload content.

Writes use a temporary file in the destination directory, flush/fsync, and
atomic replacement. Loads use `weights_only=True`, verify schema and digest
before mutating the model, and accept an explicit `map_location`.

## Usage

```python
import torch

from runtime import BrainDaemon, BrainSessionState, RuntimeCheckpointStore

store = RuntimeCheckpointStore("checkpoints/runtime.pt")
session = BrainSessionState()

# On shutdown, BrainDaemon calls store.save(agent, session=session, ...)
daemon = BrainDaemon(
    agent=agent,
    sensors=sensors,
    executor=executor,
    session=session,
    checkpoint_store=store,
    optimizer=optimizer,
    checkpoint_metadata={
        "data_mode": "empirical",
        "dataset_id": "replace-with-verified-dataset-id",
        "manifest_sha256": "replace-with-actual-manifest-hash",
        "config_sha256": "replace-with-actual-config-hash",
    },
)

# Restore after constructing the same model topology and optimizer:
report = store.load(
    agent,
    optimizer=optimizer,
    map_location="cuda" if torch.cuda.is_available() else "cpu",
)
session = report["session"]
```

The metadata example uses placeholders deliberately. Dataset IDs and hashes
must come from the actual input manifest/configuration; they are never inferred
or fabricated by the persistence layer.

## Restore contract and limitations

- Model topology must already match the saved checkpoint. Dynamic expert
  topology reconstruction remains the responsibility of the model/evolution
  layer and must occur before `load`.
- Optimizer moments are restored only when parameter names and tensor shapes
  match. The report exposes the number of restored parameter states.
- Session values are restricted to tensors and primitive values nested in
  lists, tuples, and string-keyed dictionaries. Arbitrary Python objects,
  modules, callables, and custom classes are rejected.
- RNG restoration is opt-in (`restore_rng=True`) because it changes process
  global random streams.
- CUDA RNG state is restored only when the saved and current CUDA device counts
  match. MPS currently uses the PyTorch CPU RNG state; backend-specific exact
  reproducibility is not promised.
- This is a trusted local checkpoint integrity check, not an authenticity
  signature or protection against a malicious party able to rewrite both the
  checkpoint and its digest.
- Schema migrations are explicit: unsupported versions fail closed. No
  automatic lossy migration is attempted.

The legacy `BrainPersistenceManager` remains for backward compatibility and
skill-library persistence. New daemon deployments should use
`RuntimeCheckpointStore` for canonical model/session checkpoints.
