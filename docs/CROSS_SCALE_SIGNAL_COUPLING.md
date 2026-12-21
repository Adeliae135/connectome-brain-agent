# Cross-scale Signal Coupling

## Purpose

Macro, Meso, and Micro now have executable model adapters, but their state
representations are not interchangeable. This module adds an explicit
signal-level coupling contract without inventing state conversion.

## Contracts

- A `CrossScaleSignal` carries a floating tensor shaped
  `[time, batch, features]`, source tier, semantic label, units, sample
  interval, and logical start step.
- A `CrossScaleProjection` is a caller-supplied matrix with explicit source
  and target semantics/units. It checks tier, feature count, dtype, device,
  and metadata before applying the mapping.
- `spikes_to_rate` aggregates binary spike samples into fixed-width bins and
  reports rates in Hz. Trace length must divide evenly into bins; sub-bin
  timing is intentionally discarded.

## Scientific and engineering boundaries

- Projection weights are engineering parameters until calibrated against
  biological measurements or a validated reference model.
- A linear projection is not claimed to reproduce anatomical connectivity,
  synaptic kinetics, dendritic integration, or neuromodulation.
- Rate aggregation loses precise spike timing and cannot reconstruct spikes.
- Signal coupling does not convert or mutate Macro/Meso/Micro runtime state.
- Temporal alignment is preserved only when callers provide matching sample
  intervals and logical start steps. This module does not infer clock drift,
  interpolate signals, or silently resample them.
- Units are explicit labels, not a full dimensional-analysis system.
