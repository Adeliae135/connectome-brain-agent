# Event-local conductance three-factor STDP

## Purpose

`EventDrivenConductancePlasticity` applies the existing pair-STDP eligibility
rule to the active-event conductance runtime without scanning all neurons or
all edges on every timestep. It is a sparse execution of the existing local
learning rule, not a new claim about biological dopamine computation.

## Learning rule

For each directed edge (i \to j), the local pair-STDP eligibility increment
uses the prior decayed traces:

`delta_e = A_plus * pre_trace[i] * post_spike[j] - A_minus * post_trace[j] * pre_spike[i]`

Eligibility decays exponentially and accumulates local updates:

`e(t) = e(t-dt) * exp(-dt/tau_e) + delta_e`

A caller-supplied third factor changes the weight:

`delta_w = learning_rate * modulator * e(t)`

Positive modulators potentiate eligible edges and negative modulators depress
them. The modulator is an explicit input; the runtime does not infer reward,
dopamine, novelty, or reward-prediction error.

## Sparse execution

- Outgoing and incoming CSR-like edge indexes are built once.
- Presynaptic spikes gather only outgoing edges; postsynaptic spikes gather
  only incoming edges.
- Pre/post traces are stored in dense backing tensors but lazily decayed and
  written only for spiking neurons.
- Eligibility is stored in dense backing tensors but lazily decayed and written
  only for touched edges.
- When a non-zero modulator arrives, previously eligible edges are included
  in the update set even if no new spikes occurred.
- Weight changes are returned as a sparse vector aligned with
  `touched_edge_indices`; the step does not allocate a dense [batch, edge]
  delta tensor.
- The resulting `weights_nS` has shape [batch, edge] and can be passed directly
  to `ActiveEventProjector.project(..., weights_nS=state.weights_nS)`.

The active eligibility index is a superset between modulatory updates. A
non-zero modulator refreshes and prunes the active set based on current
eligibility values. No arbitrary eligibility cutoff is applied in this
correctness-first version.

## State and checkpointing

State contains pre/post traces, per-neuron last-update steps, edge eligibility,
per-edge last-update steps, dynamic conductance magnitudes, active edge IDs,
logical step, timestep, and a topology/configuration fingerprint. The
`materialize()` operation explicitly creates a time-aligned dense snapshot;
it is O(batch × neurons + batch × edges) and is intended for tests, analysis,
and checkpoints rather than the event-step hot path.

## Scope and limitations

- The rule is pair-STDP eligibility plus an explicit scalar or per-batch
  third-factor signal.
- Inhibitory polarity remains fixed anatomical metadata; the learned weight is
  a non-negative magnitude.
- The graph topology is fixed; structural plasticity is not included.
- No homeostatic normalization, heterosynaptic competition, short-term
  plasticity, receptor-specific kinetics, or dopamine model is included.
- Sparse index construction uses dynamic event lengths and may synchronize
  accelerators. No CUDA/MPS speedup is claimed.
- The implementation is compared step-by-step against the dense
  `ThreeFactorSTDP` reference before any performance claims are made.
