# Versioned runtime checkpoints

`RuntimeCheckpointStore` is the canonical persistence path for a running
`BrainDaemon`. It complements, rather than silently changes, the older
`BrainPersistenceManager` used by evolution/skill-library workflows.

## Contents

Schema version 2 stores:

- Model `state_dict`.
- Explicit topology descriptor and SHA-256 topology fingerprint.
- Optimizer moments keyed by model parameter name.
- Optional `BrainSessionState`, including cortical, SSM, sensory, prediction,
  and text-context state, session ID, timestamps, and turn count.
- PyTorch CPU RNG state and Python RNG state; CUDA RNG states when available.
- Finite JSON-compatible experiment metadata and a save timestamp.
- SHA-256 integrity digest over the serialized payload content.

Writes use a temporary file in the destination directory, flush/fsync, and
atomic replacement. Loads use `weights_only=True`, verify integrity and
topology metadata, and validate state-dict keys/shapes before copying weights.

## Dynamic topology restore

The built-in `hemispheric_dual_cortex` adapter records the left/right expert
counts, router output sizes, top-k values, and hidden dimension. During restore,
it rebuilds expert ModuleLists and router projection/buffer dimensions before
loading the saved tensors. The saved state_dict then supplies the actual
weights and adjacency values; newly allocated modules are not treated as
biological reconstructions.

Unknown adapters, invalid dimensions, fingerprint mismatches, and incompatible
state-dict shapes fail closed. Static models use a descriptor of state-dict
keys and shapes. No topology is inferred from tensor names or guessed from
missing weights.

Schema v1 checkpoints are migrated explicitly to v2 as legacy static-topology
checkpoints. They can only load when the constructed model's state-dict keys and
shapes already match. The migration does not infer dynamic topology.

## Usage

Construct the model with its baseline topology, then restore. If the checkpoint
changes expert counts, create the optimizer *after* topology restoration:

```python
from runtime import RuntimeCheckpointStore

store = RuntimeCheckpointStore("checkpoints/runtime.pt")
report = store.load(agent, map_location=device)
session = report["session"]

# Build optimizer only after topology restoration, then restore its moments.
optimizer = torch.optim.AdamW(agent.parameters(), lr=1e-4)
report = store.load(agent, optimizer=optimizer, map_location=device)
```

If an optimizer created before topology reconstruction is supplied, optimizer
restoration is skipped and the report says
`optimizer_status="skipped_stale_parameter_references"`. Recreate it from
`agent.parameters()` and call `load` again.

Dataset IDs and hashes in metadata must come from the actual input
manifest/configuration; they are never inferred or fabricated by persistence.

## Restore contract and limitations

- The built-in topology adapter currently supports
  `HemisphericDualCortex` expert growth/pruning only. Other dynamic architectures
  require a separately registered, tested adapter; unsupported topologies fail
  closed.
- Optimizer moments are restored by parameter name and compatible tensor shape.
  Optimizer hyperparameters/groups are not reconstructed; instantiate the
  intended optimizer configuration first.
- Session values are restricted to tensors and primitive values nested in
  lists, tuples, and string-keyed dictionaries. Arbitrary Python objects,
  modules, callables, and custom classes are rejected.
- RNG restoration is opt-in (`restore_rng=True`) because it changes process
  global random streams.
- CUDA RNG state is restored only when saved and current CUDA device counts
  match. MPS currently uses the PyTorch CPU RNG state; backend-specific exact
  reproducibility is not promised.
- The digest detects accidental payload changes but is not an authenticity
  signature against an attacker who can rewrite both the payload and digest.
- Schema migrations are explicit. Unsupported versions and missing migration
  paths fail closed.

The legacy `BrainPersistenceManager` remains for backward compatibility and
skill-library persistence.
