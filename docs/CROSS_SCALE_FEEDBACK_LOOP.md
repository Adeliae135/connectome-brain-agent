# Macro–Meso–Micro Feedback Loop

## Scope

This module adds a deterministic, signal-level closed-loop coordinator:

`MACRO → MESO → MICRO → MESO → MACRO`

The caller supplies the three tier processors and four directional
`CrossScaleProjection` mappings. The same Meso processor is invoked once for
the descending input and once for the ascending feedback.

## Temporal contract

Every processor must preserve:
- sample interval (`dt_ms`),
- logical start step,
- number of time samples,
- batch size.

A processor may change feature count and semantic labels, provided its
subsequent projection declares the matching source contract. A mismatch raises
an error instead of silently interpolating or dropping samples.

## Important limitations

- This is a signal-level coordinator, not a simulator-state converter.
- The projections are caller-provided engineering mappings, not empirically
  reconstructed anatomical pathways.
- The current baseline requires all tiers to share the same sample grid.
  Different tier time steps require a separately validated resampling and
  clock-alignment design.
- It does not yet adaptively schedule substeps, model synaptic delays, or
  execute the concrete Macro/Meso/Micro simulator classes automatically.
- A successful cycle demonstrates software feedback connectivity only; it is
  not evidence of biological fidelity or consciousness.

## Validation

Tests cover the complete route, returned tier sequence, preserved temporal
metadata, required directional projections, and rejection of time-grid changes.

## Bounded iterative convergence

`CrossScaleFeedbackLoop.run_until_converged` can repeat complete feedback
cycles as a numerical fixed-point iteration. After each cycle it compares the
new Macro output with the current Macro iterate using either RMS or maximum
absolute residual. The caller sets a finite iteration limit and tolerance;
optional under-relaxation controls the update between cycles.

The iterative solver requires the final Macro output to match the initial
Macro feature shape, semantics, units, sample interval, logical start, dtype,
and device. It rejects incompatible feature spaces rather than guessing a
mapping. The result reports the final signal, last cycle, iteration count,
residual, and whether the tolerance was actually met.

This convergence loop is an engineering numerical method. It is not a model
of neuronal time evolution, does not advance biological simulator state, and
does not establish neural stability or consciousness. A non-converged result
is explicitly reported when the iteration budget is exhausted.
