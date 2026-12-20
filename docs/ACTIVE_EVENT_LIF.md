# Active-event LIF state updater

## Scope

`ActiveEventLIF` implements a current-based, single-compartment LIF
population with lazy per-neuron state advancement. Each simulation step
updates only neurons named by explicit event indices. Inactive neurons are
advanced analytically when next touched.

The implementation is intentionally narrower than the complete neural runtime:

- Supports current-based LIF only.
- Assumes zero external current and no synaptic input for omitted neurons
  during skipped steps.
- Requires resting potential below threshold and subthreshold initial voltage.
- Does not yet integrate conductance-based synaptic event kinetics.
- Does not implement AdEx adaptation, dendritic compartments, or STDP.
- A dense snapshot via `materialize()` is O(batch × neurons) and should not be
  included in sparse-throughput measurements.

## State update and memory behavior

`step_events()` mutates the supplied `EventDrivenLIFState` in place. It uses
contiguous backing tensors and indexed writes only for event-addressed neurons.
It does not clone full population tensors or run tensor-wide value validation
on inactive neurons during each step. Structural metadata is checked globally;
numeric state checks are limited to selected event entries.

This runtime state is therefore mutable and must not be concurrently shared
without synchronization. Callers that need a historical snapshot must clone
the state explicitly. `materialize()` remains an explicit full-population
operation and returns a new state.

This PR is stacked on PR #90. Its final validation must run against the latest
PR #90 head so the combined LIF and active-event routing changes are tested
together, not only against the historical base commit.

## Discrete equivalence

For an inactive neuron, repeated zero-current updates are collapsed into one
closed-form passive-membrane update. The updater preserves the discrete
refractory branch used by `LIFNeuron.step`: a step beginning with
`refractory_remaining_ms > dt_ms` forces reset voltage; a refractory interval
ending inside a step integrates only the remaining active fraction.

When an event arrives at step t, the updater first advances that neuron's
state through all omitted zero-current steps after its previous update, then
executes the ordinary `LIFNeuron.step` for the event current at t. Coincident
events targeting one neuron are summed.

The correctness tests compare emitted spikes and final voltage/refractory
state against the dense `LIFNeuron.simulate` reference over randomized sparse
input and several time steps.

## Performance boundary

This removes full-population tensor copies and tensor-wide value scans from
the per-step event path. It still uses dense backing storage, so initialization
and explicit materialization are O(batch × neurons). Dynamic event extraction,
unique/index operations, and accelerator synchronization can dominate at high
event rates. Benchmarks must compare sparse and dense execution over multiple
firing rates and include event construction costs. A direct sparse spike
producer is required; converting dense spikes with `torch.nonzero` still
scans the dense population.

Conductance events from `ActiveEventProjector` are not directly interpreted as
current pulses. Their postsynaptic effect depends on conductance decay and
voltage-dependent driving force, so that integration is a separate milestone.
