# Cortical Local Plasticity Adapter

## Purpose

This adapter connects the existing local STDP, eligibility-trace, and Hebbian
engine to the actual input synapses of an H01MicroExpert. It is an explicit
online learning path that does not use loss.backward() or a global optimizer.

## Update path

1. The caller supplies boolean presynaptic and postsynaptic spike events.
2. Pair-STDP updates a local eligibility trace on anatomically permitted edges.
3. A caller-supplied signed third-factor signal modulates eligible updates.
4. An optional decaying Hebbian co-activity trace contributes local updates.
5. Updated magnitudes are written directly into the expert's w_in parameter.
6. The anatomical mask remains authoritative; forbidden edges are untouched.

The adapter expects w_in in Linear layout [post, pre]. It deliberately supports
one independent stream per expert instance. A shared expert parameter cannot
represent divergent per-stream synaptic weights without an explicit
population/replica policy, so the first version rejects batch sizes greater
than one rather than silently averaging them.

## Boundaries

- The caller owns spike extraction and the meaning/timing of the third factor.
- This does not yet infer dopamine, reward, or prediction error.
- It updates the expert's input synapses only; w_out, router weights,
  callosal weights, and other cortical modules remain unchanged.
- It is not yet wired into the default HemisphericDualCortex.forward loop.
  Runtime integration needs an explicit per-stream plasticity state and a
  biologically meaningful spike/event source.
- Existing gradient-based training remains available. Do not update the same
  parameter concurrently through an optimizer and this adapter.
- This is an engineering learning rule, not a claim of biological equivalence.

## State persistence

LocalPlasticityState.to_sections() and from_sections() persist eligibility,
pre/post traces, synaptic weights, and Hebbian trace with configuration
fingerprints. The caller should store these sections alongside the relevant
runtime stream checkpoint.
