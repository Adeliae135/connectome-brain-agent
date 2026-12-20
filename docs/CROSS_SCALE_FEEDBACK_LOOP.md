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
