# Synthetic bi-exponential conductance fixture: numerical abstention

This report records one frozen CPU-only numerical experiment. It is a
negative engineering result, not an empirical synaptic fit or validation
of the live simulation. All exploratory source and test files are preserved
as inert text in the accompanying historical archive. They are not imported,
dispatched, installed, or executed by the repository's test suite.

## One-shot result

The prospective protocol fixed synthetic rise/decay constants of (0.5,4),
(1,10), (2,20) ms; step sizes of 0.2, 0.1 and 0.05 ms; independent
float64 and float32 arithmetic arms; and exact acceptance tolerances
(float64 rtol 1e-10, atol 1e-12; float32 rtol 1e-5, atol 1e-6).
The candidate used a positive two-state recurrence and peak-normalized
arrival markers. The independent reference summed continuous analytical
responses at every sampled tick.

Five of seven test methods completed successfully. The two failures arose
in the same configuration: float32, rise constant 2 ms, decay constant
20 ms, time step 0.05 ms. In each of those two methods, 17 other arms
completed successfully.

- Overlapping-event convolution: 966/3202 conductance elements in the
  failed arm violated the frozen tolerance. Among those violations, the
  largest absolute difference was 1.35912079e-05 nS and the largest
  relative difference was 2.98796847e-05. The later current assertion for
  that arm was not reached.
- Isolated impulse: 1003/1601 checked conductance elements in the failed
  arm violated the frozen tolerance. Among those violations, the largest
  absolute difference was 7.92489075e-06 nS and the largest relative
  difference was 3.38430516e-05. Later assertions in the failed arm were
  not reached.

The full suite exited with failure; qualification is withheld. No scope,
tolerance, or acceptance criterion was changed, and no rerun was performed.
The numerical failures are not claims that physical conductances failed.

Python 3.12.16 and NumPy 2.3.5, one CPU, 1.171 s unittest wall time,
1.2990116530000932 s runner elapsed time, and 30,879,744 bytes maximum
resident memory were reported. The 30 s and 512 MiB caps were satisfied.
Resource qualification is distinct from numerical qualification. These
times are not benchmarks of any live neural runtime.

## Interpretation and prospective remedy (not executed)

The failed candidate stored both its recurrence coefficients and state in
the declared arithmetic dtype. Long sequences with a slow-decay coefficient
near one can accumulate rounding error from coefficient representation and
every update. A static scale estimate for exp(-0.05/20) and approximately
1600 float32 updates is consistent with the observed error scale, but does
not isolate or prove the cause.

An explicitly separate mixed-precision candidate could keep coefficients
and state in float64 and cast sampled conductance/current to the requested
output dtype. It would be a float32-output, float64-state method, **not**
true float32 recurrence. It doubles the storage for two float32 state
scalars from 8 to 16 bytes per channel and also increases coefficient
storage; actual runtime costs are unmeasured. No such candidate was
executed here. A future separately frozen comparison must keep the full
original arms and tolerances, the same input/arrival conventions and
failure gates, and identify both state and output precision. Any numerical
qualification must remain separate from a biological validation claim.

The original immediate-jump response was distinguished mathematically;
the live Torch default was not executed by these isolated tests, and the
live implementation and delay contract were unchanged. No biological
parameter fitting, provider data, waveform reading, or physiological
identification occurred.

## Audit trail

The adjacent archive contains exact frozen protocol, source, tests and
runner as historical text, their original freeze manifest, the exact
machine receipt, and a nonidentifying failure summary transcribed from
the one-shot test results. The complete original stdout/stderr and tool
receipt are retained privately. The historical archive is not an
executable or promoted implementation and should not be used to suppress
a failing test or relax accuracy criteria.
