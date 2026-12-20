# Hardware-calibrated resolution costs

`evaluation/hardware_cost_profile.py` converts benchmark samples into a
backend-, device-, and workload-specific Macro/Meso/Micro cost table.

## Measurement contract

Each `TierBenchmarkSample` records:
- resolution tier;
- backend and device identity;
- stable workload identifier;
- number of completed work units;
- median elapsed seconds and measured run count;
- optional peak device memory.

A profile requires samples for all three tiers and requires every sample to
share the same backend, device, and workload identifier. Repeated samples are
aggregated using the median of seconds per work unit.

## Non-monotonic measurements

The profile preserves raw per-tier measurements even when their cost order is
not Macro <= Meso <= Micro. This is intentional: kernel fusion, vectorization,
cache behavior, launch overhead, and implementation maturity can make a finer
tier cheaper than a coarser implementation.

The profile exposes:
- `is_monotonic`: whether per-unit latency follows nominal tier order;
- `measured_cost_order`: actual tiers sorted from cheapest to most expensive.

These are diagnostics, not automatic corrections. Never smooth, clamp, or
reorder measured costs to make them appear monotonic. Investigate workload
equivalence and repeat noisy measurements before production scheduling.

## Scheduler integration

Call `profile.scheduler_costs(work_units)` and pass the returned
`macro_cost`, `meso_cost`, and `micro_cost` values to `CircuitDemand`.
The scheduler uses measured costs as actual tier costs and can select a more
detailed tier when it is cheaper, subject to the declared minimum/maximum tier
and global budget.

## Scientific and operational boundaries

- Do not compare profiles across different devices, backends, or workload IDs.
- Work-unit definitions must represent equivalent useful work across tiers;
  otherwise seconds per unit are not comparable.
- Peak memory is reported per tier but is not yet enforced as a second
  scheduler budget.
- This calibration layer does not perform live resolution conversion or
  guarantee preservation of firing rates, E/I balance, spike timing, or
  plasticity. Those remain separate conformance requirements.
