# Event-localized native stochastic numerics: two implementation abstentions

## Scope

This is historical artificial-only numerical evidence, not a human
recording, a fit, a resource benchmark of a full workload, or a model
promotion. The prior [finer-streamed synthetic result](FINER_STREAMED_STOCHASTIC_SYNTHETIC_NUMERICS.md)
passed the strict paired numerical guard on only 5/8 paths. That result and
the original human repeated-noise pointwise failures remain unchanged.
The two subsequent experimental event-localized implementations stopped
at their predeclared tiny-test gates. Neither reached full resource stress
or the complete numerical guard, and neither qualified. No source or
held-out values were read.

The [immutable aggregate and exact inert historical receipts](../data/empirical/human_patchseq/archive/event_localized_native_abstentions/aggregate.json)
are separate for the two attempts and the intervening diagnostic.

| Attempt | Tests defined | Executed | Passed | Failed/error | Not executed | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Absolute-voltage event-localized | 10 | 5 | 4 | 1 | 5 | status 2; abstain |
| Separate instrumented observation | 1 copied failing method | 1 | not a qualification | reproduced status 2 | not applicable | observation only |
| Threshold-relative event-localized | 13 | 6 | 5 | 1 | 7 | status 5; abstain |

The diagnostic method is not an extra pass and must not be added to the
original tiny-test denominator. The threshold-relative result is 5/13,
not 5/6 qualification, and cannot be pooled with the earlier attempt.
The unexecuted tests remain unexecuted.

## Observed absolute-voltage diagnostic

The original absolute-voltage tiny test failed with status 2 in the
independent scalar/compiled continuous state/event comparison. The original
code had multiple status-2 exits; its initial trace did not localize a branch.

A separately frozen, single-method instrumentation-only run subsequently
reproduced status 2. Its exact synthetic first-failure witness was tagged
no_hit_endpoint_nonfinite_or_at_above_cut, zero-based synthetic lane 3,
base step 400, segment 2. The prior state was strictly below cutoff; the
stage and reconstructed no-hit endpoint rounded to the cutoff, while the
evaluated dense polynomial endpoint remained negative and no hit was
reported. In the captured hexadecimal values, P(1) was -0x1.dp-87 and the
reconstructed endpoint and cutoff were both -0x1.9p+5. The full named
synthetic values and branch tag are retained exactly in the accompanying
observation receipt.

The separately instrumented copy's watchdog exit 0 means the observation
successfully completed within its bounds, **not** that a simulation or
numerical qualification succeeded. The worker took 0.2046 s wall and
0.2645 s CPU; watchdog wall 0.2917 s, physical peak RSS 31,396 KiB.
No overflow, correction, whole-suite execution, or resource stress was
reported. The instrumented copy is not proof of the exact original
unrecorded branch or machine-code execution. The observed witness does
establish a representational conflict in that copied artificial test:
negative polynomial margin versus a rounded absolute endpoint at cutoff.
It does not establish a biological firing mechanism or validate a fix.

## Later threshold-relative attempt

The separate proposal introduced threshold-relative state, exact dyadic
predicate arithmetic, strict remaining-time accounting and endpoint
certification. Its first five predeclared tiny methods passed, including
the synthetic witness check. The sixth method, covering relative drift
and an analytic constant-forcing/reset toy, raised status 5. Seven later
methods were not run. The one-shot watchdog exit was 1, with no watchdog
termination reason and no fallback or rerun. The worker took 0.2107 s wall
and 0.2528 s CPU; watchdog wall 0.2862 s and physical peak RSS 33,348 KiB,
within 120 s/120 CPU seconds/131,072 KiB caps. These are only bounded
tiny-attempt resource measurements, not full-workload resource feasibility.

The failing synthetic test declares a negative margin, constant drift,
reset and a 0.01 ms interval. In ideal rational arithmetic its contact
times are 0.002, 0.006 and 0.010 ms. These are pre-existing analytic
expectations, **not observed accepted events**. Inspection of the frozen
source suggests a possible boundary mismatch: an exact dyadic stage sign
can be positive rather than exactly zero when a rounded contact duration
consumes the represented remainder. A nonendpoint path refuses a
nonpositive remainder after subtracting the proposed duration, returning
status 5. This is a static hypothesis only; other status-5 returns exist.
No branch, lane, intermediate values or accepted output for this later
failure were captured. No diagnostic of status 5 or correction was
performed for this archived attempt. Neither an epsilon nor a forced
endpoint is an acceptable retrospective remedy.

## Auditability and limits

The archive retains exact deidentified artificial-only aggregate receipts,
the safe prospective protocol texts, and relevant historical source/test
bytes as inert text. The original private path-bearing freeze files,
tracebacks, wrappers and compiled libraries remain in the original private
backups; only nonidentifying digest provenance is recorded for omitted
items. The relative failure code/method and timing come from the original
private fail-fast transcript, without copying its local paths.
There is no executable candidate in this packet, no imports from archived
sources, and no Core, default-runtime, threshold, workflow or dispatch
change.

The CPU archive guard checks byte hashes, failure denominators,
observation-only watchdog/result linkage, hexadecimal witness consistency,
the distinct unlocalized later error, negative claim flags and resource
bounds. It does not execute the experimental candidates or diagnostics.
Any future numerical remedy requires its own prospective verification;
these failures cannot justify changing the biological validation criteria.
