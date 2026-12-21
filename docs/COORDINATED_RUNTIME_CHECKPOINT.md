# Coordinated multi-subsystem runtime checkpoints

The module core.coordinated_runtime_checkpoint provides a consistency boundary
above the model-neutral checkpoint API.

## Capture contract

Each participant exposes a stable checkpoint_name and returns a portable
runtime state from capture_runtime_state(). The caller must supply a
quiescence context manager to save_coordinated_runtime_checkpoint. While that
context is active, all participants and any state they depend on must stop
advancing. The coordinator does not guess at thread ownership, acquire hidden
locks, or assume that pausing one subsystem pauses another.

The coordinator then:

1. Captures every participant while the quiescence context is active.
2. Rejects duplicate names, invalid state envelopes, and differing logical steps.
3. Places each participant's model-specific sections under one namespaced root.
4. Writes one BrainStateSnapshot through BrainStateManager.

If capture or validation fails, the manager is not called and the previous
manifest remains the active checkpoint. The underlying manager commits the
single combined payload through its existing atomic manifest replacement.

## Restore contract

load_coordinated_runtime_checkpoint checks the model version, exact
participant-name set, participant state types, logical step, and each
configuration fingerprint. It constructs all restored state objects in a
temporary mapping and returns only after every participant validates.

It does not mutate live subsystems. The application must install the returned
states together at its own quiescent boundary. If any participant fails to
restore, no partial state set is returned.

## Important limitations

- The supplied quiescence context is the synchronization mechanism; an
  ineffective context cannot guarantee consistency.
- Participants must expose complete state, including pending events and any
  random/input cursors needed for deterministic continuation.
- This API does not yet provide write-ahead logging, incremental checkpoints,
  distributed barriers, or crash recovery during live state installation.
- The current implementation is a generic coordination layer; existing
  neuron and synapse runtimes are not automatically registered with it.
