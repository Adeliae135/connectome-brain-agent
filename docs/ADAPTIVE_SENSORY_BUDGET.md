# Adaptive sensory compute budget

## Purpose

The controller allocates expensive encoding/processing opportunities based on
per-modality prediction error and novelty. Stable inputs progressively receive
longer processing intervals; surprising inputs shorten the interval. Very high
urgency can force an immediate processing opportunity.

The queue bounds transient memory use and makes overload behavior explicit.

## Scope and limitations

- The controller gates processing of observations that have already been
  captured. It does not currently alter camera, microphone, or system-audio
  hardware capture rates.
- `recommended_interval_ns` is exposed so a future capture scheduler can
  coordinate acquisition cadence with processing cadence.
- Prediction error, novelty, and quality are assumed calibrated to [0, 1].
  They are not automatically estimated by this module.
- Each modality maintains independent monotonic timestamp state; timestamps
  from different devices are never directly compared.
- The bounded queue is thread-confined and synchronous. It is not an async
  queue and does not silently hide overflow: dropped/rejected counts and the
  dropped item are observable.
- Queue overflow policies intentionally trade freshness against completeness.
  Use the persistent sensory archive before this queue when raw observations
  must be retained.

## Efficiency interpretation

This is a compute-allocation policy, not proof of brain-like efficiency. Its
benefit must be measured against an always-process baseline using matched
task quality, latency, throughput, memory, and energy metrics.
