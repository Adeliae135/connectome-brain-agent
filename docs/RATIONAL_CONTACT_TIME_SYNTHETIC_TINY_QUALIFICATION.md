# Rational contact-time numerical fixture: 17/17 artificial tiny tests

## Scope

This is a bounded, one-attempt synthetic tiny-test qualification of a
separately frozen rational contact-time research candidate. It contains
no observed human response, fitting result, actual model change, full
resource stress, complete numerical guard, or performance/throughput
qualification. The prior [two event-localized implementation abstentions](EVENT_LOCALIZED_NATIVE_SYNTHETIC_ABSTENTIONS.md)
remain intact: absolute-voltage status 2, 4/10 passed; relative-state
status 5, 5/13 passed, with the later failure branch unobserved. The previous
finer-grid full paired numerical guard remained 5/8, not qualified.
Nothing in this tiny result changes those outcomes.

The [exact historical artificial-only archive and aggregate](../data/empirical/human_patchseq/archive/rational_contact_time_tiny_qualification/aggregate.json)
record all 17 predeclared test methods, every pass, and the one-shot
resource and result receipts. Executable candidate files are not installed
or imported; the historical source/test files are preserved as inert text.

## Bounded numerical result

| Metric | Rational contact-time tiny attempt |
|---|---:|
| Tests defined/executed/passed | 17 / 17 / 17 |
| Failures/errors/skips/unexecuted | 0 / 0 / 0 / 0 |
| Unittest elapsed | 1.919 s |
| Worker wall | 2.1659 s |
| Worker CPU | 2.2469 s |
| Watchdog wall | 2.2929 s |
| Watchdog physical peak RSS | 37,016 KiB |

The historical watchdog exit was 0 with all tiny-test assertions satisfied;
the one CPU, 120 s wall/CPU and 131,072 KiB bounds were respected. These
measurements apply only to the small artificial unit tests. Neither the
tiny resource-stress workload nor the full workload ran in this attempt,
so it cannot establish full resource feasibility or throughput.

The tiny tests include bounded rational and dyadic arithmetic, rounding,
subnormal and overflow refusal, independent Fraction/Decimal references,
relative-state and timestamp invariants, small scalar/compiled traces,
matching/masking and strict-gate logic. The method that checks all-eight
gate logic is a small test of the evaluation contract: it is **not** a new
complete eight-path numerical guard run.

## Meaning of the rational contact-time change

The candidate retains threshold-relative voltage state and binary64 drift,
but represents accepted contact durations and remaining numerical time as
bounded exact rationals within a base step. The unchanged numerical model
still uses approximate dense Heun coefficients and approximate affine
Brownian increments; this is not exact physical first-passage or SDE
integration. It preserves the 0.01/0.005 ms step pair, four-event and
eight-segment caps, precise endpoint and chronological integer-timestamp
requirements. No epsilon, fabricated hit or threshold relaxation is
introduced.

In the frozen synthetic constant-forcing toy, the passing tests asserted
three accepted events at integer ticks 2,000,000, 6,000,000 and 10,000,000
(on the 10^9 ticks/ms clock), representing 0.002, 0.006 and 0.010 ms at the
displayed precision. The third exact rational contact is actually interior:
the represented binary64 0.01 ms base interval exceeds the exact rational
1/100 ms by 3/14,411,518,807,585,587,200 ms. Although its timestamp rounds
to the base endpoint tick, the positive remainder must still be
integrated. The new test asserted four accepted segments, rather than three,
and the assertion passed. The related rational sequence test separately
checked a positive remainder and endpoint distinction. The evidence is
the exact frozen source assertions together with their passed-test output,
not a separately logged full trajectory or empirical event record.

This success in the different artificial candidate does not
retrospectively localize the old relative status-5 failure. The proposed
old boundary conflict remains a static hypothesis, with no observed
status-5 branch. The prior failure has not been rerun or qualified.

## Audit trail and limitations

The immutable archive retains exact safe historical receipts, complete
nonidentifying synthetic test stdout, the prospective protocol and
relevant code/header/scalar/test bytes as inert text. Private workspace
paths, path-bearing configuration/wrappers, compiled binaries, operational
prefreeze notes and raw records are not included; safe digest provenance
records the frozen identity. The archive guard reads only text/JSON,
recomputes exact hashes and checks test accounting, resource bounds,
assertion provenance, rational remainder arithmetic, prior negative
results and all nonqualification flags. It does not call any candidate
or diagnostic.

A separate resource check and full pointwise/paired numerical stress
would require independent results under unchanged eligibility criteria.
No such outcome is claimed here; no biological inference, fitting,
model promotion, live runtime/default change, or scientific superiority
follows from this tiny result.
