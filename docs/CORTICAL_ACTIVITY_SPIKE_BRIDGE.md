# Cortical Activity-to-Spike Event Bridge

## Purpose

This change exposes the analog pre/post activity of an `H01MicroExpert` and
provides an explicit deterministic threshold encoder that converts those
activities into boolean event tensors. It prepares a measurable bridge between
the current cortical expert and the local-plasticity adapter.

## Data path

1. `H01MicroExpert.forward_with_activity(x)` returns the ordinary expert
   output, the presynaptic analog input, and the postsynaptic hidden activity.
2. `ThresholdActivitySpikeEncoder` converts both activity tensors into
   boolean events using a configurable absolute-magnitude threshold.
3. The resulting `CorticalActivityEvents` can be passed to the existing
   `CorticalExpertLocalPlasticity` adapter when its one-stream constraints
   are satisfied.

The ordinary `forward(x)` API and output are preserved.

## Scientific and runtime boundaries

- An ANN activation is not intrinsically a biological action potential.
- This threshold encoder is an explicit engineering approximation, not a
  replacement for LIF/AdEx membrane dynamics or a calibrated firing-rate model.
- Magnitude coding discards activity sign. Signed channels require a separately
  modeled population rather than silently interpreting sign as a spike.
- The bridge does not update weights, infer reward/dopamine, or mutate runtime
  state. The caller remains responsible for learning cadence and modulation.
- This PR does not yet connect events to the default hemispheric forward loop
  or persist plasticity traces in session/lifecycle checkpoints.
- The local-plasticity adapter currently supports one independent stream per
  expert instance; batched routing requires a deliberate shared-weight and
  per-stream eligibility policy.

## Next integration boundary

The next step is to collect selected-expert activity in the hemispheric
runtime, define how per-stream eligibility traces interact with globally shared
expert parameters, and persist that state through the lifecycle checkpoint.
