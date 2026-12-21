# Unified Runtime-State Checkpoint API

`core.runtime_state_checkpoint` defines the model-neutral
`PortableRuntimeState` structural contract and two persistence helpers:

- `save_runtime_state(manager, state, model_version=...)` exports a model's
  own sections and writes them through `BrainStateManager`.
- `load_runtime_state(manager, StateType, restore_kwargs=...)` loads the
  portable snapshot and delegates tensor placement and model-configuration
  validation to the model-specific `from_sections` implementation.

AdEx and recurrent LIF population state already expose the required
`logical_step`, `config_fingerprint`, `to_sections`, and
`from_sections` members. They can therefore share the persistence path
without forcing their internal neuron, synapse, or plasticity schemas into one
artificial representation.

The generic layer verifies the checkpoint model version, logical-step envelope,
and configuration fingerprint. Model-specific classes remain responsible for
validating their own tensor shapes, numerical state, and dynamics fingerprint.
This keeps the checkpoint portable across CPU/CUDA/MPS while avoiding silent
cross-model or cross-configuration restores.
