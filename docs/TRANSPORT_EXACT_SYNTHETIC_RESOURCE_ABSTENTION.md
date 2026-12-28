# Exact waveform transport: tiny pass and short-resource time abstention

## Separate research candidate

This is an inert, synthetic-only archive. The earlier
[event-localized implementation abstentions](EVENT_LOCALIZED_NATIVE_SYNTHETIC_ABSTENTIONS.md),
[rational contact-time 17/17 tiny qualification](RATIONAL_CONTACT_TIME_SYNTHETIC_TINY_QUALIFICATION.md)
and [certified/hardware-exact tiny passes and resource abstentions](CERTIFIED_HARDWARE_EXACT_SYNTHETIC_RESOURCE_ABSTENTIONS.md)
are unchanged. The exact waveform transport variant is a separate
experimental candidate, not an accepted or default runtime.

The candidate retains the hardware-exact one-lane solver and adds
bounded path-local transport (at most eight independent paths, each
primary chunk at most 4,094 steps). It transports the original
one-lane native chunk calls and retains each original scorer, mask,
matcher, seed stream and per-path reduction order. Its conditional
exact-reduction argument depends on the pinned NumPy/OpenBLAS objects,
the reviewed loaded BLAS core and exactly one thread. The observed short
receipt records SkylakeX and one thread, without forcing a core.
The intended status order is deterministic and lexicographic by path
and action when resource-eligible, with private partial results and
atomic group failure. This does not establish portability to a
different BLAS build, CPU or floating-point environment.

The [aggregate and exact archived receipts](../data/empirical/human_patchseq/archive/transport_exact_short_resource_evidence/aggregate.json)
preserve the frozen candidate and data-free test identities through
digest provenance. Neither candidate source nor binary is published
or executed by the archive guard.

## Tiny qualification only

| Metric | Exact transport |
|---|---:|
| Defined / executed / passed | 40 / 40 / 40 |
| Failed / errors / skipped / not executed | 0 / 0 / 0 / 0 |
| Unittest elapsed | 4.135 s |
| Worker CPU | 4.368611 s |
| Watchdog wall | 4.411538 s |
| Watchdog peak RSS | 44,396 KiB |

All 32 predecessor hardware test method names and eight additional
transport method names occur in the successful tiny transcript. The
additional tests cover the loaded-library guard; small reduction bit
parity with varied alignment; one-lane chunk state, trace and receipt
parity; original/group waveform metrics and chunk-local scorer/matcher
state; and artificial native/scorer/finalization failures and ordering.
These are finite tests of the new candidate, not a new execution of the
old implementation or a full waveform proof. The one-attempt tiny run
used 120 s CPU/wall and 131,072 KiB physical RSS caps. Full numerical
guard execution, actual human fitting, learning and scientific
qualification were not performed. The test count is not pooled with
earlier suites.

## Fixed short resource probe: completed, admission false

All three historical separate observations used the same fixed
artificial fixture (1,363,500 native samples, pinned artificial
current/reference digests), the same five 4,096-sample arm slices Q/A1/A2/A3/H
and eight stages, with 12,779,520 lane-base updates each. H near-cut
initialization is artificial resource stress only. The transport
change affects only the short waveform-32 stage, in original fold
and path order; the other seven roles are unchanged in the prospective
protocol. All 40/40 phases completed in the transport attempt. No
original source values or held-out responses were read, and the
full 850,824,000-lane-base-update workload was not executed.

| Historical observation | Rational contact | Hardware exact | Exact transport |
|---|---:|---:|---:|
| Short phases | 40/40 | 40/40 | 40/40 |
| Worker CPU (s) | 9.951576 | 1.795107 | 1.754472 |
| Watchdog wall (s) | 10.076188 | 1.890647 | 1.855906 |
| Watchdog peak RSS (KiB) | 58,112 | 58,152 | 59,360 |
| Planning wall (s) | 1,510.561 | 231.184 | 229.161 |
| Planning CPU (s) | 1,499.122 | 227.958 | 220.936 |
| RSS with 32,768 KiB reserve (KiB) | 90,880 | 90,920 | 92,128 |
| Admission to separate full review | **false** | **false** | **false** |

The transport short probe stayed within the 30 s CPU/wall and
131,072 KiB physical RSS caps. Both projected time values exceeded
the unchanged **100 s** planning admission threshold. A watchdog exit
of zero records completion of this bounded short probe, not full
resource feasibility. No full run was authorized; memory reserve
estimates passed but time admission failed. The frozen planning rule
uses the maximum of five arm times for each of eight stages, scales
them by 1,363,500/4,096 = 332.8857421875, includes observed outside
overhead and applies factor two plus five seconds:

    planning = 2 * (ratio * sum(stage_maxima) + outside_overhead) + 5

The output is a conservative planning estimate, neither a proved
upper bound nor a measurement of the full workload.

The respective predecessor-to-transport watchdog wall ratios are
1.018719x (hardware exact) and 5.429255x (rational contact). These
are single sequential artificial short-probe observations, not
controlled repeated hardware measurements, a speed distribution,
a GPU benchmark or measured full-workload speedups. The small
hardware comparison does not establish a reliable performance
improvement. The full time gate is still negative.

## Aggregate parity, not trajectory equivalence

Against **each** of the hardware and rational historical short
results, all five artificial arm-slice records agree exactly, and all
40/40 aligned phase records agree after removing only CPU seconds,
wall seconds and peak RSS fields. Thus the observed work counts and
recorded descriptive event/guard aggregate fields match. There is no
claim of bitwise equality of full waveform/state trajectories,
full paired-event guard, physiological response, scientific
superiority or learning equivalence. A short resource result cannot
select a candidate or replace the scientific gate.

Twelve safe original members are retained byte-for-byte: the
transport tiny start/result/watchdog/plain synthetic test transcript;
the transport short start/aggregate result/estimate/watchdog; and
the older rational short start/aggregate result/estimate/watchdog
for the new comparison only. The existing hardware archive is
referenced without alteration, using exact receipt paths and hashes.
The independent standard-library archive guard checks byte/digest
provenance (including reconstruction of the 40 original phase
members for each newly archived short attempt), one-shot links,
test denominators, common workload, all phase/slice parity and
admission arithmetic. No compiler, native solver, scaffold candidate,
raw data, or private paths are included. No source or full model was
executed to create this archive. Prior abstentions, live/default
runtime and promotion status remain unchanged.
