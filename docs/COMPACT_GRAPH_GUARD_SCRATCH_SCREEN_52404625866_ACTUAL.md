# Compact CPU scratch guard screen: actual run 52404625866

**Status: completed, exact same-mode numerical gates passed; no clear
whole-continuation speed gain and no default promotion.** The
multi-tile candidate performed fewer source-level widening backing
requests in the separately instrumented guard. The four-category
retained backing remained identical to #588. The result does not
establish a reduction in allocator calls, physical memory traffic,
whole-model RAM, RSS or preparation peak.

## Historical source and actual scope

The [reviewed screen protocol](COMPACT_GRAPH_GUARD_SCRATCH_MEASUREMENT.md)
was merged in #595 and the separate manual-only route in #596.
Actual [GitHub Actions run 52404625866](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52404625866)
(run number 1, workflow id 472212336), workflow_dispatch on public main,
attempt 1, completed successfully on 2026-12-28 UTC. The only completed
job, [162101415828](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52404625866/job/162101415828),
was compact-guard-scratch-screen. Run artifacts listing returned zero.
No historical #225 run or other benchmark job was invoked by this
workflow. Workflow commit e22a9d06b9d80010049047f67fd1d785618d4570,
source Git blob 5303e029185c51a13cac64a99bb575de9d7d0ca8.
Exact reviewed measurement checkout
732ddff3d9739aaaa582eba84fa7473d333e8894, tree
f71c149122e145315a2d8b72e787faf4557a8944. Frozen historical source base
1c67e182d15a371e0573d0d7ec51956d20c50f7a, tree
d0128a796e17fe79acaca7b211fca89db5ae7d38. The raw receipt records 55
specified source Git blobs and three measurement file SHA-256 values;
the derived provenance records the pinned checkout separately from the
workflow commit. These are file-byte pins, not a total transitive
environment proof.

Standard public Ubuntu runner (ubuntu-latest workflow label), Linux
x86_64, Python 3.12.16, PyTorch 2.16.0+cpu, NumPy 2.6.0, FP32, one
intraop thread and two interop threads. CPU model unknown. CUDA and
HIP build metadata are null; no GPU was requested. This is a standard
public CPU route, not a billing statement or provider-signed
attestation.

Only exact #588 CompactGraphGuardLearningCPU baseline versus #593
ReusedScratchGraphGuardLearningCPU, both fused_active_csr_i32, eager
competitive three-factor learning and reference validation.
No #587 group-copy combination, native/GPU, default switch or
uncompacted comparison. Synthetic 128/1,024-neuron circuits have
2,048/16,384 directed edges (16 per cell), batch one, two substeps per
0.2 ms outer step. Each row shares the same exact original 8-step prefix
checkpoint; measure the following 16 steps as two 8-step public
chunks. Each size has stress and sparse drive, two discarded warmup
pairs and six retained alternating AB/BA pairs. All 1,376 predeclared
outer steps completed within the 180-second internal/240-second
external command caps. Four independent rows, 24 retained pairs
(48 durations), no sample selection, pooling, or repeated screen.

## Actual untimed guard path and modeled source-level requests

Dedicated untimed guard instances verified the exact helper path,
comparison operand widths, backing bytes, candidate explicit scratch
empty requests, per-endpoint same-backing reuse and scratch
weak-reference release. No pointers are serialized. The original
compact comparator's one explicit int32-to-int64 conversion per
observed same-dtype tile equality is counted from its pinned source and
actual executed path, not via allocator instrumentation.

| Edges | Actual one-guard old/candidate source conversion requests | Actual one-guard explicit scratch empty requests old/candidate | Modeled two-chunk source-level widening backing requests old/candidate | Modeled two-chunk logical conversion payload, either arm |
|---:|---:|---:|---:|---:|
| 2,048 | 2 → 2 | 0 → 0 | 8 → 8 | 131,072 B |
| 16,384 | 8 → 0 | 0 → 2 | 32 → 8 | 1,048,576 B |

Actual observations were identical for stress and sparse at each
size. The 2,048-edge candidate took the original fallback and
compared one width-2,048 tile per endpoint; no scratch empty request.
At 16,384 edges, each endpoint had four actual width-4,096 equality
comparisons, all right-operand backing sizes 32,768 bytes. The
candidate made exactly two local scratch requests, each 32 KiB,
one per endpoint; both were reused across their endpoint's four
comparisons and both scratch tensor objects were released. The
untimed measurements observed one guard invocation per arm; four
guards per two-chunk continuation derive from the unchanged entry and
exit guard calls. Hence 32→8 is a 75% reduction in *modeled
source-level widening backing requests*, not measured allocator calls.
Converted logical payload remains unchanged, and no claim about
underlying allocator pointer reuse/released pages, physical memory
traffic, guard-only elapsed time, energy or peak memory is made.

The separate untimed full/split/cross parity runs on the measured
arms also established each baseline's 12 original endpoint helper
calls; candidate had 12 original fallback and zero scratch at 128,
or 12 scratch and zero original fallback at 1,024. Thus actual
multi-tile qualification was not vacuous. All instrumentation was
removed before warmups and retained whole-continuation timing.

## Actual retained backing storage

Four independently inventoried categories match between both actual
compact arms, before and after the timed streams:

| Neurons | Edges | Group/outgoing projection | Global projection | Guard & sign | Owned canonical graph | Four-category subtotal, either arm | Additional removed bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 2,048 | 0 B | 16,900 B | 28,672 B | 43,008 B | 88,580 B | 0 |
| 1,024 | 16,384 | 0 B | 135,172 B | 229,376 B | 344,064 B | 708,612 B | 0 |

Both pre-existing compact guard receipts and original endpoint-copy
release checks passed. The #588 retained guard saving relative to the
old uncompact guard is not an additional saving from this scratch
candidate. The measured subtotal excludes other circuit/learning
state, caches, Python/OS, allocator and memory peaks. No added
retained scratch backing was observed in the separately scoped
scratch release checks. Do not add these results to any other mode or
extrapolate to a large or 64 GB circuit.

## Actual small CPU elapsed distributions

Each timed sample covers both full public learning-chunk calls,
state continuation, static graph guards and trace construction.
Preparation single samples, input prefix/reference generation,
initial checkpoint decoding, untimed instrumentation, post-timing
exact checks and receipt serialization are excluded. Baseline and
candidate throughput is 16 / median elapsed seconds for that arm.
Paired median ratio is median(baseline duration / candidate duration)
over the six predeclared pairs, not a ratio of separate medians; a
ratio above 1 favors the candidate in that paired statistic.

| Neurons | Stimulus | Baseline median steps/s | Candidate median steps/s | Paired median ratio | Candidate wins (of 6) |
|---:|---|---:|---:|---:|---:|
| 128 | stress | 2,413.47 | 2,382.18 | 0.98519049 | 2 |
| 128 | sparse | 2,431.52 | 2,427.62 | 1.00184971 | 4 |
| 1,024 | stress | 853.34 | 847.63 | 0.99983972 | 3 |
| 1,024 | sparse | 902.22 | 891.70 | 0.99567480 | 3 |

The whole-continuation speed result does **not** establish a clear
improvement: both real scratch-path paired medians were near unity
but below 1; each won 3/6. At 128 the candidate was intentionally a
fallback control, not a multi-tile speed measurement; sparse paired
median was slightly above 1 despite lower separate median
throughput. All four candidate separate median rates were below
the corresponding baseline. The six samples per arm per row,
min/max/MAD, ratios, wins/slower/ties and exact schedules remain
in the raw receipt. No statistical significance, pooled median
or cross-run #225 timing comparison is claimed.

Preparation was recorded in a separate single sample per arm/row
(not a distribution): 128 stress 4.835→4.893 ms; 128 sparse
4.908→4.930 ms; 1,024 stress 33.229→33.638 ms; 1,024 sparse
33.269→33.385 ms. These samples do not establish a preparation
overhead distribution or guard-stage latency. Preserve the scratch
experiment separately; no default promotion or threshold adjustment
from this evidence.

## Exact numerical and learning parity

All four rows passed full same-mode bitwise trace and complete
checkpoint parity, split and cross-restored continuation, unchanged
start/final checkpoint comparison for every warmup and retained
stream, fixed inhibitory weights, and independent chronological
reference with existing float tolerances/exact nonfloating values.
There were 36,864 spike and 147,456 analog comparisons, counting one
full same-mode trace per row only, not multiplying by repeated
streams or independent reference/cross-restore checks.

| Neurons | Stimulus | Emitted spikes | Changed learned batch edges | Nonzero arrival/post/eligibility at final | Actual configured budget nS |
|---:|---|---:|---:|---:|---:|
| 128 | stress | 214 | 1,615 | 2,048 / 128 / 1,615 | 5.5 |
| 128 | sparse | 10 | 22 | 232 / 16 / 24 | 5.5 |
| 1,024 | stress | 1,707 | 13,148 | 16,384 / 1,024 / 13,148 | 6.75 |
| 1,024 | sparse | 55 | 88 | 1,307 / 88 / 99 | 6.75 |

Two nonzero reward pulses per row. Stress learning was nonvacuous
and sparse actual emitted spikes lower at each size. Exact input
and checkpoint hashes, same-size configuration/reward equality
and configured budget floats passed the strict receipt validator.
This is synthetic CPU correctness, not human-cell firing, biological
fidelity, cognitive capacity, or LLM-equivalent performance.

## Immutable public evidence

The [exact raw receipt](../evaluation/results/compact_graph_guard_scratch_screen_52404625866.json)
is 45,078 bytes, SHA-256
75aa62c799d33239925ff2c9ecbc24452d98f3af6068cee1410685b8f60fe23a.
19 ordered marker chunks (9,544 base64 characters) independently
decoded to 7,157 gzip bytes, SHA-256
383d300c0faaa60d7be918a2390416312eeb365d749d5afa3b501604f0affe73,
and decompressed to those exact raw bytes. The marker excerpt
and gzip are preserved separately; no full logs, pointer values
or raw internal checkpoints are published. The [public provenance](../evaluation/results/compact_graph_guard_scratch_screen_52404625866_provenance.json)
contains the exact marker/hash metadata and directly verified public
run/job identity, not a provider-signed attestation. Both result JSON
files have path-specific raw-byte preservation. The exact typed
receipt validator passed in an isolated pure namespace, and the
archive's stdlib-only tests additionally recompute independent storage,
source-path, activity, timing and immutable-byte gates. No new actual
run, dependency installation, provider operation, GPU, or runtime
change occurred while preparing this archive.
