# Adaptive multi-resolution execution policy

`core/multiscale/adaptive_resolution.py` provides a deterministic, budget-aware policy
for selecting Macro, Meso, and Micro simulation tiers for named circuits.

## Policy

- Every circuit receives its declared minimum tier first.
- Remaining abstract compute budget is allocated to upgrades in descending
  priority order.
- Priority is a transparent configurable-input heuristic combining salience,
  prediction error, uncertainty, and task criticality.
- Equal priorities are resolved by circuit ID for deterministic output.
- Tier costs are caller-supplied estimates, not universal hardware timings.
- Costs must be positive and finite, but need not increase with nominal
  resolution. The planner considers every higher tier and may skip an
  intermediate tier when the more detailed tier is cheaper or fits the budget.

## Important boundaries

This is a planning policy only. It does not yet migrate live neuron states,
convert circuit dynamics, or execute different tiers. The default tier costs
are illustrative units, not measured FLOPs, latency, energy, or memory.
Before connecting it to Neural Runtime, calibrate costs per backend and
validate that Macro/Meso/Micro transitions preserve firing rates, E/I balance,
temporal responses, and plasticity outcomes within declared tolerances.
