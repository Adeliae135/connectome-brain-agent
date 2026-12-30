# Synthetic short-pulse support diagnostic

This arithmetic fixture implements **only the descriptive numerical support
accounting** proposed in [the short-pulse protocol](HUMAN_SHORT_PULSE_VALIDATION_PROTOCOL.md).
It does not fit a model, access recordings, run a solver, certify a reference,
or qualify a candidate. Do not apply it to existing held or historical trials.
An unchanged legacy failure remains a failure.

## Inputs and boundaries

`evaluation.short_pulse_support.diagnose(coarse, reference, masks, coarse_step_us=...)`
takes two complete fabricated paths on the same frozen native grid and three
**caller-supplied retained masks**, all immutable tuples. Times are integer
nanoseconds on a zero-origin axis; voltages are finite mV. The two profiles,
20/5 or 10/5 microseconds, are descriptive labels, not measured solver
provenance. Protocol, command, initial state, finer reference and the original
legacy exclusion procedure are inputs by contract: arithmetic cannot establish
their scientific identity or correctness. The fixture label must begin with
`fabricated/`; a label is not a provenance verifier.

There are three 8 ms pulse windows, intervening gaps, positive prebaseline and
positive recovery. Every event belongs to exactly one part. All intervals are
half-open except that the last endpoint optionally belongs to recovery. Pulse
ends/onsets are native-grid boundaries; events may occur between samples,
including at a shared boundary. Explicit terminal ownership is shared between
sample and event axes. A zero-length gap is structural N/A; a complete empty
trace is silence; incomplete, nonfinite or unordered inputs are refused.

Each nonempty part reports both paths' event count, presence and uncensored
first latency when present. A pulse also reports eight one-millisecond bins.
The optional `PulseGrid.joint_window_plan()` exports **only nonempty parts** to
the existing #621 rank-vector helper. It does not implement #626's proposed
pulse/count/bin score or relabel the old score.

## What the report means

* `AA`, `BB` and `AB` are original retained supports. `AB` must be exactly
  `AA and BB`; inconsistent masks are rejected. For every nonempty part,
  report all three retained sample counts, fractions of the **original**
  number of native samples, same-time cross-trace RMSE and maximum error,
  and excluded native sample-index runs `[i,j)`. Runs are not continuous
  exclusion times. Coverage below half for either self mask is distinct
  from cross-only loss (both self masks meet half yet the intersection does
  not). These labels describe coverage alone, not old gate outcomes.
* `full`, `ref_only` and `ref_and_owner` use all samples, finer-reference
  voltage <= -40 mV, and the latter intersected with equal cumulative event
  count, respectively. Counts are right-continuous, including events at the
  current tick. Coarse voltage is never used to select samples; no temporal
  shift, interpolation, reset or event deletion is allowed. Empty support
  yields no RMSE, not zero. `full_grid` additionally describes the entire
  observation including discontinuities.
* An owner difference occupies exact intervals on the physical event clock;
  the report distinguishes longest contiguous discord from largest individual
  ordered-pair error. Equal-size event sequences must agree with the union
  of the paired half-open event intervals. An included final unmatched event
  can create a single discordant endpoint without any positive duration.
  Equal count, ordered partition ownership and maximum rank-time error are
  separate outcomes. Without paired event times the timing comparison is N/A.
* The **proposed** voltage comparison is separately reportable per nonempty
  part only for at least 20 native samples on `ref_and_owner` and at least
  half the original part. The reference-relative limits are 0.1 mV and
  0.5 ms for 20/5; 0.05 mV and 0.1 ms for 10/5. A voltage comparison does
  not imply matching count, ownership, timing or qualified source. No global
  pass, legacy reclassification or model-admission field exists. For example,
  an 8 ms pulse at 1 kHz has eight samples: even 100% coverage is insufficient.

The helper operates only on bounded toy arrays (100,000 native samples, 64
events per nonzero part, 2,048 excluded runs per mask per part). These are
fixture safety limits, not biological cutoffs. It contains no data reader or
fitting pipeline integration.

## Repeatable check

Run `python -m unittest discover -s tests -p test_short_pulse_support.py` using
the same Python environment supported by #621. Fixtures are generated in
memory, with no recordings, downloads, third-party dependencies or measurements.
Coverage includes strict bin/endpoint ownership, structural zero gaps,
conditional support, legacy-mask intersections, retained coarse excursions,
dropout refusal, ordered-event disagreement, overlapping rank intervals and
a 100-pair independent sample-grid oracle. This is ordinary arithmetic testing;
it is not independent solver convergence or biological evidence.
