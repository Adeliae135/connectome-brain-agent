# Resumable AdEx Runtime State

`core.adex_runtime_state.AdExRuntimeState` stores the dynamic state required to
continue the current AdEx model: membrane voltage and adaptation current. The
state can be embedded in the generic `BrainStateSnapshot` and persisted by
`BrainStateManager`.

## Compatibility contract

A SHA-256 fingerprint covers:
- AdEx parameter values;
- outer integration timestep (`dt_ms`);
- explicit-Euler integration substeps;
- the versioned AdEx integration identifier.

Restoration rejects a different fingerprint rather than silently continuing
with altered dynamics. The logical step is stored separately from the model
configuration. Tensors are moved to the requested device and dtype on restore;
the checkpoint itself remains backend-neutral.

## Scope and limitations

This checkpoint covers the standalone AdEx neuron's voltage and adaptation
state. It does not yet capture external input cursors, random-number generator
state, conductance-synapse state, recurrent event queues, or optimizer state.
Callers must resume with the correct subsequent input segment. The current AdEx
model has no explicit refractory-state variable; if that model changes, the
checkpoint schema and fingerprint must be revised.

The regression test compares an uninterrupted run with a save/load/resume run
and verifies that timestep, substep, and parameter changes are rejected.
