# Active-event LIF state updater

## Scope

`ActiveEventLIF` is the first event-driven state updater in the repository.
It implements a current-based, single-compartment LIF population with lazy
per-neuron state advancement. Its state arrays are dense, but each simulation
step gathers and updates only neurons named by the event list. Inactive neurons
are advanced analytically when next touched.

The implementation is intentionally narrower than the complete neural runtime:

- Supports current-based LIF only.
- Assumes zero external current and no synaptic input for omitted neurons
  during skipped steps.
- Requires resting potential below threshold and subthreshold initial voltage.
- Does not yet integrate conductance-based synaptic event kinetics.
- Does not implement AdEx adaptation, dendritic compartments, or STDP.
- A dense snapshot via `materialize()` is O(batch × neurons) and should not be
  included in sparse-throughput measurements.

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

This removes per-step neuron-state arithmetic for inactive neurons, but it is
not yet proof of a wall-clock speedup. Dynamic event extraction, unique/index
operations, dense state storage, and accelerator synchronization can dominate
at high event rates. Benchmarks must compare sparse and dense execution over
multiple firing rates and include event construction costs. A direct sparse
spike producer is required; converting dense spikes with `torch.nonzero`
still scans the dense population.

Conductance events from `ActiveEventProjector` are not directly interpreted as
current pulses. Their postsynaptic effect depends on conductance decay and
voltage-dependent driving force, so that integration is a separate milestone.


## Integration dependency

This LIF updater is stacked on the active-event routing and delayed-delivery
foundation in PR #89. The PR's final integration must be tested against the
latest #89 base, not only against the historical base commit used when this
branch was created. Conductance-based event integration remains a separate
follow-up: a conductance increment decays over time and its current depends on
the postsynaptic membrane voltage, so it cannot be substituted with a one-step
current pulse.
