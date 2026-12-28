# Certified and hardware-exact synthetic candidates: tiny passes, short-probe time abstentions

## Scope and method identities

This is an inert, artificial-only evidence archive. The previous
[event-localized implementation abstentions](EVENT_LOCALIZED_NATIVE_SYNTHETIC_ABSTENTIONS.md)
and [rational contact-time 17/17 tiny qualification](RATIONAL_CONTACT_TIME_SYNTHETIC_TINY_QUALIFICATION.md)
remain unchanged. The two later research variants are distinct.

- **Certified exact no-event fast path:** explicitly correctly rounded
  FMA and bounded TwoSum tests certify a strictly negative no-event
  endpoint and noise residual in the ordinary branch; ambiguous proofs
  defer to the original rational/event algorithm. Its old exact
  event-step source was pinned. The same-new-binary forced-exact mode
  was used for tiny comparisons. No biological threshold or time/event
  cap was changed.
- **Hardware-exact variant:** preserves the certified C source prefix
  and scorer tail, introduces explicitly guarded scalar hardware FMA
  under CPU/OS and floating-point mode requirements, and reuses
  grouped sigma/draw noise arithmetic with conservative original
  exact fallback. Tiny comparisons retained software and forced-exact
  modes in the same separate binary. It does not imply availability
  on an arbitrary platform, true physical first-passage accuracy or
  live runtime integration.

The [exact historical receipts and aggregate](../data/empirical/human_patchseq/archive/certified_hardware_exact_short_resource_evidence/aggregate.json)
document one tiny suite and one separate bounded short resource probe
for each variant. No native code is installed, imported or executed by
this archive. Neither variant has full numerical or biological qualification.

## Separate tiny-test results

| Metric | Certified exact fast path | Hardware exact |
|---|---:|---:|
| Tests defined/executed/passed | 24 / 24 / 24 | 32 / 32 / 32 |
| Failures/errors/skips/unexecuted | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Unittest elapsed | 1.920 s | 1.959 s |
| Worker CPU | 2.166850 s | 2.173804 s |
| Watchdog wall | 2.217237 s | 2.209505 s |
| Watchdog peak RSS | 36,992 KiB | 37,564 KiB |

The caps were 120 s CPU/wall and 131,072 KiB physical RSS, on one CPU.
All predeclared tiny methods passed in their respective frozen suites,
including small arithmetic, event, guard and same-binary comparison
tests. This is **tiny-test qualification only**. Tests of eight-path
strict-gate logic do not constitute execution of the full eight-path
numerical guard, and the counts cannot be pooled as 56 tests of one method.

## Same fixed short resource surrogate, sequential observations

Each later resource-only run used the same artificial 1,363,500-native-
sample fixture digests, five fixed 4,096-sample windows (Q, A1, A2, A3, H;
H near-cut initialization was purely artificial resource stress), eight
stages per arm and 12,779,520 lane-base updates. All 40/40 phases completed
in each run; no source or held-out response was read. The full
850,824,000-lane-base-update workload was not run.

| Metric | Certified | Hardware exact |
|---|---:|---:|
| Completed short phases | 40/40 | 40/40 |
| Worker CPU | 2.238132 s | 1.795107 s |
| Worker wall | 2.178867 s | 1.769204 s |
| Watchdog wall | 2.403298 s | 1.890647 s |
| Watchdog peak RSS | 57,644 KiB | 58,152 KiB |
| Conservative planning wall | 347.684 s | 231.184 s |
| Conservative planning CPU | 342.505 s | 227.958 s |
| RSS with 32,768 KiB reserve | 90,412 KiB | 90,920 KiB |
| Admission to separate full-workload review | **false** | **false** |

The actual short probes stayed inside 30 s CPU/wall and 131,072 KiB
physical RSS. Both estimates exceeded the unchanged **100 s** wall and CPU
planning admission limits; memory reserve estimates fit the cap. No full
execution was authorized. An external watchdog exit 0 means the short
resource-only probe completed, not that its projected full workload
was admitted.

The original planning calculation uses, for each of the eight stages,
the maximum of the five arm timings, scaled by the unchanged
1,363,500/4,096 = 332.8857421875 ratio, applies factor two with measured
outside overhead, then adds 5 s. The historical formula is:

    planning = 2 * (ratio * sum(stage_maxima) + outside_overhead) + 5

This is a conservative admission estimate from short runs, not a proved
upper bound, measured full runtime or scientific qualification.
The later observed watchdog wall ratio (hardware/certified) was 0.786688,
and worker CPU ratio 0.802056. These were single **sequential** runs of
the same fixed artificial surrogate, not a hardware-controlled multi-run
comparison, GPU/CPU benchmark, speed distribution or measured full
workload speedup.

## Narrow aggregate parity

The five artificial arm-slice receipt records are identical across the
two variants. After removing only CPU seconds, wall seconds and peak RSS
fields, all 40/40 aligned stage-arm phase records compare equal; these
include the recorded work counts and descriptive short aggregate event/
guard summaries. That is equality of the **recorded nonresource
aggregates only**, not bitwise full waveform, state-trajectory, full
paired-event-guard or learning equivalence. The short points/paired
descriptive counters are not substitutes for the complete scientific
gate. A resource-only probe never selects a candidate.

## Audit and limitations

The archive retains 16 exact safe historical receipt members: each tiny
start/result/watchdog/complete synthetic test stdout and each short
start/aggregate result/planning estimate/watchdog, plus a derived summary.
Private path-bearing freezes, sources, wrappers, compiled libraries and
redundant phase stdout are excluded. Nonidentifying digest provenance
links each of the 40 original historical phase records in each attempt to the exact
aggregate result. All inputs and outputs described here are artificial;
no raw data or identifying medical records are present.

The independent standard-library archive guard checks exact byte hashes,
one-shot links, tiny method counts, all 40 stage-arm rows, common fixture
and lane counts, unchanged admission arithmetic and nonresource aggregate
equality. It never imports native solvers or reruns probes. No full
resource feasibility, full numerical qualification, scientific superiority,
actual fitting, biological validation, model promotion or default/runtime
change follows from this evidence.
