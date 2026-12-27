# Bounded actual CPU quiet-span opportunity and overhead screen

## Status and scope

This is one **predeclared measurement protocol**, not another kernel,
an adoption, a runtime default, a biological workload, or a claim
about model/GPU speed. It follows the exact #549 actual reference
correctness proof (merged commit
`af92402934592ad0995d7656acdf199f09664594`,
`scripts/quiet_span_actual_cpu.py` blob
`d8a9edaae643e5eae632fb8df8f3157aa014d491`).
The original proof, engine, reference, checkpoint and validation
functions remain unchanged. All 21 original source pins still match
at #549, with existing raw-byte checkout attributes. A minimal
attributes append protects the prior proof and new experiment code
against Windows CRLF mutation; no other checkout or source behavior
changes. No runtime method or test skip is introduced.

Local CPU has no Torch. Both proposed Python files compile and the
source pins were checked against exact repository source. **No local
actual opportunity, timings, dynamic pytest discovery or resulting
performance qualification is reported.** Run the single small test
on the existing legitimate CPU CI environment.

## Frozen case plan and bounds

Exactly ten independent engineering cases, each run at FP32 and FP64.
They use actual default AdEx parameters (unchanged, uncalibrated) or a
deliberately engineered stationary positive control. Fixed explicit
cyclic graph: each neuron connects to offsets 1, 2, 3; source last
quarter inhibitory; weights 0.5/0.75/0.25; delays 1..4; batch one,
0.2 ms integration, 4 substeps. An actual five-step zero-drive
reference prefix generates the initial checkpoint. These small
fixtures are not claimed to represent biology or realistic whole-brain
activity distributions.

| Scenario (each dtype) | Neurons/edges | Steps | Fixed zero-drive windows | Purpose |
|---|---:|---:|---:|---|
| Default rest | 8/24 | 48 | 3 of 3 | Unaltered default rest, observe actual numerical stationarity rather than assume |
| Default displaced | 8/24 | 48 | 3 of 3 | Explicitly set one voltage to -55 mV after prefix; require actual silent first-step drift |
| Default sparse | 16/48 | 64 | 2 of 4 | Two forced pulse spikes, at t=2 excitatory and t=34 inhibitory, two zero-drive windows |
| Default active | 16/48 | 48 | 0 of 3 | Pulse every 8 steps alternating source E/I, all windows contain some drive |
| Engineered stationary | 16/48 | 48 | 3 of 3 | Extreme capacitance 1e9 pF FP32 or 1e20 pF FP64, zero adaptation coupling, heterogeneous rest -65/-63/-62 mV; require all windows certify |

Pulse amplitude is 1000 times the explicit capacitance, solely to make
the E/I controls non-vacuous. None of these amplitudes/parameter fixtures
is a calibrated experimental physiology proposal. For every case,
window partition is fixed at 16 chronological steps, not selected
after looking at activity. All ten cases are independent; there is
no extrapolation to long silent windows, per-neuron skipping, larger
models, learning or alternate backends.

Predeclared totals: 32 windows / 512 workload steps, including
26 representative (non-engineered) windows / 416 steps and 14
specifically driven (sparse + active) windows / 224 steps. Excluding
the common five-step prefix and separate 12-step re-entry from the
opportunity denominator is intentional. Counts are **planned**,
not observed. Successful witness logical replay is not a measured
operation saving on failed attempts; those failed-attempt costs
remain fully timed.

## Actual oracle and non-vacuity

From the same full initial checkpoint and exact chronological drive,
the baseline executes ordinary actual reference for each requested
window. The evaluated candidate invokes the unchanged #549
`attempt_quiet_span` on each window; on a known ordinary refusal
it runs the same actual reference normally, with the failed attempt
included in elapsed time. No fallback on unexpected exceptions.

Compare **both** independent windowed executions with a separate
uninterrupted same-engine per-step reference trajectory, exact raw
all voltage, adaptation, E/I currents and spike bits and all final
checkpoint fields. Every phase/order, baseline and candidate
observable window facts must match; compare all timed pairs too.
For each case perform actual `BrainStateManager` disk save/verify/load,
actual canonical from_sections, and resume 12 actual chronological
steps with forced E and I spikes. The complete workload + checkpoint
re-entry output and final state must match independent reference
without a checkpoint or replay; require actual re-entry spike at each
pulse and nonzero E and I currents in both paths. No synthetic oracle,
NumPy mirror, or omitted validity checks.

Require actual silent (first step) default displacement drift; every
scheduled pulse in sparse/active cases actually spikes, with nonzero
both E/I currents. All active windows must be refused. Engineered
controls must certify every window and replay positive logical steps.
Measure actual default-rest behavior separately per dtype without
preassuming a positive or negative outcome. Re-use the source-pinned
#549 test's strict learning/uncertain/backend rejection; this screen
does not attempt a learning optimization.

Report per window: absolute start, length, entire-drive canonical zero,
stored E/I canonical zero, pending-ring canonical empty, actual emitted
spikes, whether there were nonzero E/I currents, boundary state identity,
certification/refusal reason, witnessed/replayed logical counts.
For each scenario count all refusals and silent-but-refused windows,
actual no-spike windows, certified fraction and replayed logical-step
fraction. Aggregate denominators separately for representative and
driven workloads. Boundary identity alone is not used as admission.

## Complete timing and stop rules

One warm full pair per scenario measures from checkpoint reconstitution
through requested windows, trace/state assembly, actual disk
save/verify/load, canonical restore and active continuation. The pair
also computes identical window diagnostic observations on both
paths. Record both elapsed times and both payload bytes and checksums,
not a disk speedup statistic from a single pair. Serializer payload
hashes need not match (timestamp/serialization framing can differ);
the decoded canonical state and continuation must match bitwise.

Then five alternating AB/BA (case-index counterbalanced) pairs time
complete **in-memory requested workload boundary**: initial canonical
state reconstitution, every actual chronological reference invocation
or every complete certificate attempt + refusal fallback, all source
hash reads performed by the candidate, configuration/state validity,
snapshot, witness, replay and final validation, full trace concatenation
and result/outcome assembly. Exact independent reference and parity
checks are outside both timing windows. The common initial preflight
source-pin validation is outside individual timers; per-attempt source
hash reads are never removed. There is **no stripped-I/O diagnostic**
or misleading artificial extra reference cost. No device allocation,
no new accelerator, no dependency install.

Record every raw paired duration, ratio of medians, median of paired
ratios and win count; in-memory timing qualification requires >=1.05
for both ratios and >=4/5 faster pairs. No assertion of performance
on any other system, scale, engine or model. One single full-disk
pair is explicitly an observation only, not an end-to-end speed
qualification or a substitute for five equivalent disk trials.

Limit to ordinary existing CPU CI. A 25-second soft suite deadline,
checked before every independent case and pair, stops additional
work; the current tiny bounded operation may finish (target <30 s).
All missing or unfinished cases are recorded as budget-not-run or
budget-incomplete. Completed/failed case observations and raw timings
(including elapsed failed attempted path) are retained; exceptions and
actual numerical/non-vacuity failures fail closed. A budget-incomplete
screen does not qualify, must be reported as incomplete and is not
repeated opportunistically. The test itself does not fail merely
because a hardware-specific timing target was missed.

Predeclared success interpretation:

- Zero representative certified windows: no representative opportunity,
  stop.
- Only rest or displaced opportunities, none in the sparse/active
  driven fixtures: no measured driven-workload opportunity, stop.
- Driven opportunities but no complete driven timing group meeting
  the 5% / 4-of-5 criterion: negative speed qualification, stop.
- Even a positive bounded CI CPU group is a result for that exact
  workload and hardware only, not production adoption or larger
  model speed. No default change or new kernel/variant.

Run the single normal existing CPU pytest test:

```sh
python -m pytest -q tests/test_quiet_span_opportunity_cpu.py
```

The normal full `pytest -q` discovery will also run it; pytest's
`capsys.disabled()` emits one machine-readable JSON line per case
and one summary in quiet logs. This does not modify the workflow,
download hardware, or write external files. An independently
authorized CPU checkout may alternatively run
`python -m scripts.quiet_span_opportunity_cpu --output local-report.json`
to retain one full report; don't repeat merely to improve timing.
All reports disclose actual checkout/run IDs when CI supplies them,
the exact source pins, platform, Python and Torch version.
