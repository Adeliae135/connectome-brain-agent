# Prospective small CPU compact-guard scratch measurement

**Status: screen not run.** The #593 scratch prototype passed actual
three-platform correctness CI; it has no measured speed improvement.
This separate screen compares exactly the original #588 compact guard
to #593 scratch. It does not rerun #225, compare either arm to the
uncompacted engine, combine #587 group-copy changes, or change any
default, kernel, state layout or resource/biological qualification gate.

## Frozen comparison and source

Reviewed source base commit 1c67e182d15a371e0573d0d7ec51956d20c50f7a,
tree d0128a796e17fe79acaca7b211fca89db5ae7d38, completed #593 main.
Both arms independently prepare the identical synthetic learned CPU
configuration, exact same fused_active_csr_i32, FP32 eager dynamics
and learning, reference validation, batch 1, competitive three-factor
rule, original guard tile 4096. The baseline is only
CompactGraphGuardLearningCPU (#588); the candidate is only
ReusedScratchGraphGuardLearningCPU (#593). No GPU/native or group-copy
path, and no altered numerical precision, connectivity or learning rule.

Reuse the exact #590 source and helpers from
evaluation/compact_cpu_storage_measurement.py (Git blob
1fa2a840cc8d5ea9aea930e582a481ef89ea0e46) and its pure plan (blob
1e28dfe515aa0d0938b143e2dd860e4f62eab50d), not their old run, case,
prepare or storage-delta comparison. All 51 old source pins were
unchanged from f3be3255ca226292880d81f9d44a09de18045c69 through the
reviewed main; the new 55-file source pin map adds those two measurement
modules and the #593 scratch source/plan (5a47c2804301cddcc410e1ee8c102ad4ee93f37c,
2efc4aa9f1c87d91d2ca4dfe7c97b671ca6793b1). The unchanged #588 compact
module is 9cec894afecec2a665cebf1c33641a59f448bc61. Exact relevant
test blobs in the reviewed base are #588 5afb878b8d76a4eaab1a2f1f017b76fc4c025c19
and #593 1b32d2c6234730bcc2d98db50d1bedd75cc4c3b7. The receipt
records these exact runtime source pins and the three new measurement
file SHA-256 values; this is file-byte provenance, not a proof of
complete transitive import or executable environment identity.

Only scoped raw-byte preservation entries are appended to the existing
.gitattributes (original blob 324b0fdf88a8bb70f9692e173c7f9652404d2a2a)
for the four newly pinned dependencies and three measurement modules.
Original source bytes and workflow unchanged.

## Workload and hard bounds

The source-generated stress and deterministic sparse-drive workloads
are the exact prior #590 workload recipe (seed 20261223 + cell count,
16 edges per cell, 0.2 ms outer step, two substeps, four delay bins).

### Exact configured budget admission

The unchanged pinned heterogeneous_circuit_benchmark workload
(Git blob 13702ea72861458b448cb37d8a41f476b9314a1e) draws the
16n pre endpoint IDs, then the 16n post IDs from the same seeded
CPU generator, gives each edge 0.25 nS, and marks pre ID modulo
5 equal to zero as inhibitory. The pinned learning workload
(fc1a4f0192377a49c6b5b6a6ea555e819ad825e1) computes per-target
excitatory incoming weight totals using scatter_add, then the
competitive budget as the Python float of the maximum. Incoming
quarter-nS increments at these counts are exactly representable
in float32. No stimulation or current activity changes that
configuration-level budget.

The four frozen budget expectations were derived without Torch:
the tagged v2.16.0 CPU random kernel consumes one MT19937 uint32
word for each uniform integer draw at these small ranges, using
modulo n. Exact primary source files (tag v2.16.0):

- aten/src/ATen/native/cpu/DistributionTemplates.h a1ec35f926b387b78ea58068a37b9feb1cfdb5a2
- aten/src/ATen/core/DistributionsHelper.h a73bb8857f9106d78b0262c346d5f86c89da4afb
- aten/src/ATen/core/TransformationHelper.h fc276ba0d5e9061e8c45431838a08a42de490d03
- aten/src/ATen/core/MT19937RNGEngine.h 5bcc4c0c15d967aedc4841052c89d0a18abe6fcd
- aten/src/ATen/CPUGeneratorImpl.cpp 2c902ba5862cd4945419ef68004d0db62183d183

An independent standard MT19937 reference implementation checks
the seed-5489 reference words, then counts incoming excitatory
edges exactly with seed 20261223+n. These are fixed admission
expectations (the #225 public raw receipt Git blob
75ebc0d14cb35f53bead7422a3900f08b33e9d7b independently confirms
the two screen-size values, not a new measured result):

| Neurons | Edges | Excitatory edges | Max incoming excitatory count | Budget nS (float) |
|---:|---:|---:|---:|---:|
| 32 | 512 | 397 | 19 | 4.75 |
| 128 | 2,048 | 1,615 | 22 | 5.5 |
| 257 | 4,112 | 3,264 | 24 | 6.0 |
| 1,024 | 16,384 | 13,148 | 27 | 6.75 |

Actual smoke values remain unmeasured. Any future version/workload
difference fails closed, not a new budget inferred after results.
After bounded reference generation, before preparing either arm,
require the workload budget bit-exact as the expected Python float;
then verify the same emitted actual float in untimed parity and
the typed receipt, including stress/sparse equality at a fixed
size. Integral 6 instead of 6.0 is rejected by the typed contract.
No merely positive value, tampered budget, or contradictory
regime is admitted.
A shared original chronological reference produces an 8-step prefix
checkpoint and independent 16-step continuation. Per row the two
prepared arms share all input, reward and initial checkpoint bits.
Only the following 16 steps in two 8-step public chunks are timed.

| Profile | Neurons / edges | Stimulus | Discarded pairs | Retained pairs per row | Total outer steps |
|---|---:|---|---:|---:|---:|
| smoke | 32 / 512; 257 / 4,112 | stress | 2 | 2 | 432 |
| screen | 128 / 2,048; 1,024 / 16,384 | stress and sparse | 2 | 6 | 1,376 |

Below 4097 edges the candidate must take original compact fallback,
even if caller tile sizes were smaller. The smoke N257/E4112 case
actually reaches two default tiles (4096,16), not a zero-work test.
The screen N128/E2048 is a distinct negative control for the candidate
wrapper; N1024/E16384 tests four full tiles. There are four screen rows
and 24 retained pairs (48 raw nanosecond durations, not pooled).
Smoke is tiny orchestration and correctness only, never timing evidence.

Exact row work: 8 prefix + 16 independent reference steps; two
16-step public exact traces + two split/cross restorations totaling
32 further steps; 2 discarded pairs × 2 arms × 16 steps; 6 retained
pairs × 2 arms × 16 steps (2 retained pairs for smoke).
Screen 344 outer steps/row × 4 = 1,376, smoke 216 × 2 = 432.
One CPU intraop thread, restore original thread count after use;
record interop threads, Torch/Python version, machine and CPU build.
No Torch/circuit execution or dependency installation on the Dot for this stage.
The screen admits only Linux x86_64, Python 3.12, Torch 2.16.0+cpu
with no CUDA or HIP build. The actual smoke accepts the reviewed
#593 platform builds (Linux +cu132 with CUDA 13.2 build metadata
is still CPU-only for all actual tensors; Linux/Windows +cpu and
macOS plain 2.16.0 have no CUDA build metadata). HIP build metadata,
contradictory platform/wheel/build combinations and unknown builds
are rejected. Metadata does not assert a live accelerator.
The 90s internal smoke and 110s child-process deadline are mandatory;
the 180s screen internal and future 240s external TERM/KILL deadline
remain the historical small-screen bounds. Internal work limit is
exact; timeout, nonzero exit, missing row, failed parity, unsupported
source/runtime or partial receipt is no result, never retune or retry.

## Untimed attribution; no timed instrumentation

A separate prepared instance per arm, built in matched order and
discarded before measured pair preparation, runs one actual
_check_static_graph call under scoped pass-through instrumentation.
Observe exact original/alternate helper path and actual canonical
int64 comparison widths, right operand backing bytes, candidate
explicit torch.empty requests, per-endpoint backing reuse and scratch
weak-reference release. Guard input canonical offsets, pre/post order,
nonoverlap, unchanged graph/guard bytes and retained receipts are
verified. Private memory addresses are internal and never serialized.

The original pinned _compare_widened has one .to(int64) before
each observed same-dtype endpoint equality. Thus the reported original
conversion requests are source-level counts backed by the observed
actual selected path and equal widths; not measured allocator calls.
For the eligible scratch path the exact explicit torch.empty requests
are directly counted and the right operand is checked against the
corresponding scratch backing per comparison. Do not infer unique
baseline backing pointers (the allocator may recycle addresses).
No guard-stage timing, actual physical traffic, peak/RSS, OS pages,
or energy measurement occurs.

Predeclared expected counts (actual receipt must establish them):

| Edges | One guard, old to / candidate to | One guard scratch empty old / candidate | Modeled two-chunk widening backing requests old / candidate | Logical converted bytes over two chunks, either arm |
|---:|---:|---:|---:|---:|
| 2,048 | 2 / 2 | 0 / 0 | 8 / 8 | 131,072 |
| 16,384 | 8 / 0 | 0 / 2 | 32 / 8 | 1,048,576 |

The two-chunk count derives from the unchanged public entry + exit
guard on each chunk; it is not another separately instrumented timing
run. Maximum one explicit widening tile is unchanged (32 KiB at
default tile4096); scratch is local and released. The independent
untimed full/split/cross parity checks on the fresh actual measured
arms also count every endpoint helper call: three public calls per
arm, six guard checks, twelve endpoint comparisons. The candidate
must show twelve scratch helper calls (zero original fallback) for
N1024 and N257, zero scratch and twelve old fallback calls for N128
and N32; baseline original twelve in every row. All helper spies and
torch operation patches are removed before any warmup, measured
public chunk or preparation comparison. No instrumentation in timers.

## Exact parity, retained backing and timing

Use the existing independent reference and parity helper unchanged.
Full analog traces and complete checkpoint tensor/metadata bytes
match within the pair (including signed-zero bits); independent
chronological reference uses existing float tolerances and exact
nonfloating values/spikes. Full versus two-chunk continuation and
cross-restored checkpoints are exact, supplied checkpoints unchanged;
fixed inhibitory weights unchanged. Stress must emit spikes and
change learned weights from the prefix, have nonzero arrival/post
traces and eligibility. Sparse actual emitted spikes must be lower
than matched stress; configuration and reward pins equal within size,
stimulus pins distinct. The timed reward contains two nonzero pulses.
All measured and warmup streams reproduce the entire final checkpoint
and preserve the start checkpoint exactly. Counts for one full exact
same-mode trace per screen row are 36,864 spike comparisons and
147,456 analog comparisons overall, not repeated sample counts.

The compact retained storage is expected equal (not an additional
memory optimization). Four independently inventoried categories:
group/outgoing projection, global projection, graph guard/sign and
owned canonical graph. Verify no backing alias/byte-range overlap
inside them using the existing storage helper, both original compact
receipts equal, released original endpoint copies and exact guard and
graph values, before and after timing.

| Neurons | Group bytes | Global projection bytes | Guard & sign bytes | Canonical bytes | Four-category subtotal, either arm |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 16,900 | 28,672 | 43,008 | 88,580 |
| 1,024 | 0 | 135,172 | 229,376 | 344,064 | 708,612 |

These are predeclared expected retained logical bytes, not another
observed storage result. No extra saved backing bytes over #588;
no claim about all live model RAM, RSS, peak, allocator statistics
or extrapolation to large/64GB circuits. No hidden allocation measure.

Each row alternates AB/BA in the two discarded warmup and six
retained pairs (row offsets alternate, same order for construction).
Timing begins only inside the original uninstrumented full public
stream helper after restoring the same start; includes both chunk
calls, state continuation and trace construction. Preparation single
sample is separate; prefix/reference, initial checkpoint decoding,
instrumentation, post-timing parity and receipt serialization excluded.
Return every positive duration, computed median/min/max/MAD,
median outer steps/s, paired ratios (baseline time/candidate time),
paired median ratio, candidate wins/slower/ties. No sample selection,
pooling medians, significance claim, promotion threshold or default
switch. No subtracting the negative-control time from the multi-tile
row, and no cross-run performance comparison with #225.

## Receipt and verification

The exact new receipt schema requires all rows, exact typed fields,
source/config/stimulus/reward/start/mid/final hashes, independent
parity gates, activity, retained storage and dedicated guard receipts,
public path counts, pair schedule and recomputed distributions.
Strict JSON rejects duplicate keys, nonfinite numbers, malformed
or oversized receipts (256 KiB maximum), unknown keys, missing gates,
bool-as-int, int-as-float budget, wrong exact configured budget and
wrong runtime/profile/platform-wheel-build combinations. No output receipt until all
work and validation complete. Actual smoke child receives profile
smoke only and every gate including actual multi-tile path is required.
Smoke raw timing is descriptive implementation validation only.

Pure modules contain stdlib logic. Normal repository evaluation
package initialization may transitively import Torch; for offline
pure verification use an isolated namespace root with only the
existing exact compact_cpu_storage_measurement_plan.py and
compact_graph_guard_plan.py, new scratch_measurement_plan.py and
scratch_measurement_receipt.py (full names in stage), and new pure
test (no evaluation/__init__.py, no core, no Torch). The local
pure test is fabricated arithmetic and receipt-rejection coverage,
not actual tensor behavior. The actual child smoke is mandatory in
normal 3OS CI and has not been run locally.

The original workflow has an exact historical #225 source pin and
schema. It is not modified here. A future separately reviewed
manual-only standard public Ubuntu CPU profile must pin the newly
merged measurement commit/tree and exact source SHA, prove public
repository, first attempt, CPU-only standard free route and apply
the same bounded receipt/log integrity pattern with this new strict
validator. No automatic screen on PR/push, no duplicate run, no paid
or shared resource, no artifact upload or GPU. Until that separate
authorized route is completed there is no new screen and no speed
claim. A failed admission/receipt is an explicit stop.
