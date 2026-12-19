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

## Scheduler integration

Call `profile.scheduler_costs(work_units)` and pass the returned
`macro_cost`, `meso_cost`, and `micro_cost` values to `CircuitDemand`.
The values are estimated seconds for the requested work-unit count, not
abstract FLOPs or universal costs.

## Scientific and operational boundaries

- Do not compare profiles across different devices, backends, or workload IDs.
- The profile rejects non-monotonic measured per-unit costs rather than
  silently smoothing or fabricating them.
- A non-monotonic result may indicate measurement noise, non-equivalent tier
  workloads, caching, launch overhead, or an implementation issue. Investigate
  and remeasure before using it for scheduling.
- Peak memory is reported per tier but is not yet enforced as a second
  scheduler budget.
- This first calibration layer does not perform live resolution conversion or
  guarantee preservation of firing rates, E/I balance, spike timing, or
  plasticity. Those remain separate conformance requirements.
