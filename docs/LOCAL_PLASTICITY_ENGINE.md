# Local Plasticity Engine Foundation

## Purpose

`core/plasticity/plasticity_engine.py` provides a shared state-transition interface for
local synaptic learning. It currently composes the repository's existing
three-factor STDP rule with an optional Hebbian co-activity trace.

The engine updates sparse edge weights directly from presynaptic and
postsynaptic spike events, local eligibility, and a caller-supplied third
factor. It does not construct an autograd graph or use a global loss or
optimizer.

## State

- Existing three-factor state: pre/post traces, eligibility, edge weights,
  logical step, and rule/topology fingerprint.
- Hebbian state: one decaying co-activity trace per batch and edge.
- Both are exported through checkpoint sections and validated on restore.

## Update sequence

1. Apply the existing three-factor STDP eligibility and modulator update.
2. Compute per-edge co-activity from current pre/post spikes.
3. Decay and update the local Hebbian trace.
4. Apply the configured Hebbian increment.
5. Clamp the combined weight to the existing rule's configured bounds.
6. Return a new state; the caller owns persistence and circuit integration.

Set `hebbian_learning_rate=0` to disable the Hebbian component and retain
three-factor behavior. The modulator remains signed and caller-defined; the
engine does not conflate sensory prediction error with reward.

## Current boundaries

This is an orchestration foundation, not yet a replacement for every
optimizer-backed training path. In particular, the current hippocampal-to-
cortical transfer runner still uses gradient-based representation distillation.
The engine is not yet wired into `HemisphericDualCortex`, every recurrent
population, or the full sleep lifecycle.

The current Hebbian term is a simple pairwise co-activity rule. It is a
research baseline, not a complete model of biological Hebbian plasticity,
homeostatic regulation, inhibitory plasticity, metaplasticity, or dendritic
learning.

## Validation goals

Tests cover local weight updates, eligibility-driven three-factor updates,
Hebbian trace decay, checkpoint round-trip, bounds, and rejection of
autograd-managed plasticity state. Further work must test integration into
real recurrent neural populations and compare learning/data/compute efficiency
against a matched gradient-based baseline.


## Recurrent LIF integration

The opt-in `local_plasticity_parameters` field on
`ThreeFactorPopulationSimulationRequest` connects this engine to the existing
conductance-based recurrent LIF loop. When enabled, each emitted population
spike vector updates the edge-local Hebbian trace and the same recurrent edge
weights used by the next transmission step. The existing three-factor rule
continues to receive only the explicitly supplied signed modulator.

The recurrent runtime checkpoint stores the Hebbian trace and engine
fingerprint alongside the existing neuron, conductance, and three-factor
state. Resuming requires the same local-plasticity configuration. Omitting
`local_plasticity_parameters` preserves the prior three-factor-only execution
path and checkpoint layout.

This is an opt-in integration for the Torch reference backend. It does not
yet connect every recurrent population backend, cortical expert, or sleep
lifecycle, and the Hebbian term remains a simple co-activity baseline.
