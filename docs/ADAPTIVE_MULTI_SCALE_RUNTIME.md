# Adaptive Multi-Scale Neural Runtime

`core/multiscale/adaptive_multiscale_runtime.py` connects the adaptive resolution planner
to explicit circuit execution adapters.

## Execution flow

1. Each request supplies a `CircuitDemand`, an opaque tier-specific payload,
   and optionally a caller-owned `CircuitRuntimeState`.
2. `AdaptiveResolutionScheduler` selects Macro, Meso, or Micro under the
   supplied abstract compute budget.
3. The runtime dispatches the request to the executor registered for that
   exact tier.
4. If a live circuit changes tiers, a specifically registered state adapter
   must convert its state representation.
5. The runtime validates circuit identity, tier identity, and exact logical-step
   continuity before dispatch.
6. The caller receives the outputs and new state envelopes only after every
   requested circuit has completed successfully.

## Explicit contracts

- There is no implicit Macro/Meso/Micro fallback.
- A missing executor or state adapter is an error.
- A state adapter must preserve `logical_step` exactly. It may return a
  target-tier configuration fingerprint because the target representation
  can have a different model configuration.
- Executors must return a non-decreasing logical step and a non-empty
  configuration fingerprint.
- Executors and adapters are required not to mutate caller-owned input state.
  The runtime does not own persistent state; the caller commits the returned
  state mapping after successful completion.
- Payloads and state objects are opaque to the orchestration layer. Their
  shapes, physical meaning, and numerical fidelity are validated by the
  tier-specific adapters.

## Current integration boundary

This change establishes the runtime orchestration and migration contracts; it
does not yet register production Macro, Meso, or Micro executors. Existing
implementations are not interchangeable automatically:

- `TorchRecurrentPopulationBackend` and the three-factor population backend
  represent network-level LIF dynamics.
- `MultiCompartmentDendriticNeuron` represents one morphology-aware neuron
  with passive dendritic compartments and an AdEx soma.

A scientifically meaningful bridge between these representations still needs
explicit mapping rules, calibration, and conformance tests. In particular,
the runtime must not claim that converting a population-rate state into
individual membrane voltages, synaptic traces, or dendritic voltages is
lossless.

## Validation still required before production use

For each supported transition, evaluate uninterrupted execution against
execution with a tier transition at the same logical point. Compare firing
rates, E/I balance, spike timing, temporal responses, synaptic weights,
eligibility traces, and task-level outcomes within declared tolerances.
Include timestep-convergence and compute/memory-cost measurements per
backend, device, and workload.

The scheduler's costs remain abstract estimates. The runtime does not perform
live migration, distributed execution, or biological equivalence by itself.
