# Calibrated adaptive execution

The adaptive execution controller selects between Dense and Sparse projection
using a measured, workload-specific latency profile. It does not assume that
Sparse execution is universally faster and does not hard-code a global
activity-ratio threshold.

## Calibration

Generate a benchmark report on the target backend and workload:

```bash
python -m evaluation.event_driven_runtime_benchmark --device auto --warmup 2 --runs 5
```

Build a profile from the JSON report:

```python
import json
from pathlib import Path

from core.adaptive_execution import (
    AdaptiveExecutionController,
    ExecutionCostProfile,
)

report = json.loads(
    Path("artifacts/event_driven_runtime_benchmark.json").read_text()
)
profile = ExecutionCostProfile.from_benchmark_report(
    report,
    calibration_id="m1max-mps-sensory-256x2048-v1",
)
controller = AdaptiveExecutionController(
    profile,
    minimum_relative_gain=0.05,
    minimum_dwell_steps=3,
)
```

The caller must choose a calibration ID that identifies the device and
workload. The profile stores backend, device, feature count, batch size,
connectivity edge count, dtype, and source commit so applications can audit
which calibration they loaded.

## Runtime selection

```python
from core.adaptive_execution import AdaptiveExecutionState

state = AdaptiveExecutionState()
decision, state = controller.select(
    active_event_count=12,
    total_input_count=512,
    step_index=0,
    state=state,
)
if decision.mode.value == "sparse":
    # Call the active-event projection implementation.
    ...
else:
    # Call the dense reference/optimized implementation.
    ...
```

The controller returns a new immutable state; the caller owns and commits it.
Step indices must increase strictly. A state cannot be reused with a different
calibration ID.

## Decision safeguards

- Latencies are interpolated only within the calibrated activity range.
  Profiles must cover 0% through 100% activity; no extrapolation is performed.
- A mode switch requires the candidate to beat the current mode by the
  configured relative gain.
- A minimum dwell interval prevents rapid switching near the crossover.
- The controller initially supports Dense and Sparse only. Hybrid execution is
  intentionally deferred until a measured hybrid implementation exists.
- The selector is not yet wired into every neural runtime path. Callers must
  explicitly route work using the returned mode.

The current profile measures the projection path only. Dense projection emits
dense conductance tensors, whereas Sparse projection emits per-edge events.
The representations are numerically convertible and covered by a dense
reference test, but their downstream consumer costs are not included in this
profile. Treat decisions as experimental routing guidance until matched
Dense/Sparse neural-step benchmarks establish task-equivalent end-to-end cost.

## Evidence limitations

The GitHub Actions CPU profile is a synthetic workload on a hosted Linux
runner. It is useful for exercising calibration and selection mechanics, not
for setting thresholds on Apple MPS, NVIDIA CUDA, or other CPU models.
Calibrate separately for each backend, topology, population size, batch size,
and relevant dtype. Re-evaluate task quality and numerical equivalence before
using the selector in a production cognitive loop.


## Matched neural-step calibration

For Dense/Sparse decisions that include conductance and LIF updates, use the
matched neural-step report rather than the older projection-only report:

```bash
python -m evaluation.matched_neural_step_benchmark --device auto --warmup 2 --runs 7
```

```python
import json
from pathlib import Path

from core.adaptive_execution import AdaptiveExecutionController, ExecutionCostProfile

report = json.loads(
    Path("artifacts/matched_neural_step_benchmark.json").read_text()
)
profile = ExecutionCostProfile.from_matched_neural_step_report(
    report, calibration_id="device-and-workload-specific-v1"
)
controller = AdaptiveExecutionController(profile, minimum_relative_gain=0.05)
decision, state = controller.select(
    active_event_count=12,
    total_input_count=profile.feature_count * profile.batch_size,
    step_index=0,
    post_count=profile.post_count,
    simulation_steps=profile.simulation_steps,
    dt_ms=profile.dt_ms,
    conductance_cutoff_nS=profile.conductance_cutoff_nS,
    pre_count=profile.feature_count,
    batch_size=profile.batch_size,
    edge_count=profile.edge_count,
    dtype=profile.dtype,
    backend=profile.backend,
    device=profile.device,
)
```

Matched profiles reject reports with missing Dense/Sparse pairs, failed
numerical/spike equivalence, invalid timings, or incomplete activity coverage.
They bind the controller to pre/post population sizes, edge count, batch size,
simulation steps, timestep, conductance cutoff, dtype, backend, and device.
Every selection must repeat the pre/post population sizes, batch size, edge count,
simulation settings, dtype, backend, and device; mismatched or omitted workload
identity is rejected. The selector still uses
the measured input-activity latency curve: it does not yet model runtime
residual-conductance occupancy or active-postsynaptic ratio. It is therefore
a calibrated Dense/Sparse selector for this benchmark workload, not a
complete neural scheduler.

The matched benchmark currently uses fixed default LIF and synapse parameters.
If those parameters become configurable, they must also be added to the report
and profile identity before profiles can safely be shared across configurations.
