# Independent matched CPU live-storage measurement (small screen)

**Status: prospective isolated measurement protocol.** No timing or actual
storage result is supplied by this preparation. Source reviewed on main
2a043b0dfacc6fdaedbf4d11f4bf13fd9993fa38, tree
5275b2bb8c0910653ecee6d274f54fb69ef3a895. The existing #587 and #588
small CPU correctness tests passed, not this measurement. Both experiments
remain opt-in and are deliberately NOT stacked. No engine/workflow/default,
resource admission, biological gate, source precision, external provider
or production checkpoint change.

## Two separate paired comparisons

| Comparison | Original baseline | Opt-in candidate | Retained difference |
|---|---|---|---|
| #587 | PreparedLearningCircuit, active_csr | CompactActiveLearningGroups | 12 bytes/edge in private group/outgoing layout |
| #588 | PreparedLearningCircuit, fused_active_csr_i32 | CompactGraphGuardLearningCPU (tile 4096) | 8 bytes/edge in endpoint guard backing copies |

Both use actual original CPU FP32 eager competitive learning, reference
validation and original flags, not fixed-weight inference or a native GPU
engine. Never compare either candidate to the other's baseline to infer
its improvement; there is no combined variant, no sum of the savings or
ratios, and no change to the default.

## Frozen workload and source

Reuse existing pinned heterogeneous_learning_benchmark.learning_workload
and condition, built on the original heterogeneous_circuit_benchmark
(seed 20261223 plus neuron count, complete deterministic graph and
stimulus/reward/heterogeneous neuron parameters). Reuse existing
heterogeneous_learning_scaling._stream, which invokes the original
full public circuit transaction for each chunk. Its initial-state
argument is bound to a frozen supplied checkpoint; subsequent chunks
receive exactly its own previously returned state. The sparse profile
is the exact existing fused_active_projection_benchmark sparse_drive
recipe: 50 pA background and every third step stride-101 deterministic
100,000 pA pulses. Stress is the original workload's own deterministic
pulsed drive. Stimulus labels do not assert activity: actual emitted
spike fractions, actual changed learned edges relative to the starting
checkpoint, final arrival/post/eligibility counts, unchanged inhibition,
reward activity and configured budget are recorded. Stress must exhibit
actual emitted spikes, nonzero changed weights and traces; sparse must
produce fewer actual spikes than stress for each separate comparison
and size. Sparse need not change any weights; if not, it is an exact
whole-learning execution path with no observed learned weight change,
not evidence of faster learning. Budget configuration does not prove
that competitive rescaling fired in that specific screen.

For each size/profile generate all 24 steps, simulate original independent
reference prefix of 8 outer steps, collect canonical sections, restore
their exact state at logical step 8. Freeze that same actual starting
checkpoint for both comparisons and every timed continuation. Record
actual SHA-256 typed structural/raw CPU-byte receipts for entire stimulus,
reward, timed inputs and original start checkpoint and the original
configuration fingerprint. This pins the realized inputs across arms in
a run, not a premeasured numerical receipt across unspecified Torch
versions. Fresh copied state per timed call, exact check of the start
and final state immediately afterward. Check stimulus/reward/configuration
and original saved start-section hashes after each paired comparison; no
output report if they differ. Source map verifies 51 specified raw file
Git blobs from the named base (both merged implementations, plans,
direct reused measurement/workload helpers, original engine and known
relevant core/compatibility modules); it is not a proof of every
transitive import or installed environment identity.

Actual measured continuations: 16 steps, chunks 8+8, dt=0.2ms,
2 substeps, batch 1, FP32, 16 edges/cell (uniform synthetic mean degree,
not structural brain data). Original canonical state and all its fields
are used, with no compression, cache or precision change in the learning
state. Original input/graph validation remains active.

- **screen**: 128 and 1024 neurons (2048 and 16384 edges), two stimulus
  profiles, two disjoint comparison pairs, eight rows. 2 warmups per arm,
  6 paired samples per arm, balanced AB/BA within each row. No chosen
  "best run", no outlier deletion or adaptive iteration count.
- **smoke**: 32 neurons / 512 edges, stress, two comparison pairs, two
  warmups and two paired repetitions. Tiny correctness/orchestration
  only; never present its timings as performance evidence.

Total maximum actual simulated outer steps including original prefix,
independent reference, full/split/restore validation, warmup and measured
streams: screen 2656 / smoke 408. Fixed one CPU Torch intraop thread,
restore previous setting in finally; report actual Torch interop thread
count (not changed). No parallel workers, GPU, shared or paid compute.
Internal monotonic budget 180s screen / 90s smoke; check before/after
each numerical invocation and preparation, fail rather than silently
reduce work. It cannot interrupt a hung native CPU call; separately
enforce an outer hard process time limit of 240s screen on the authorized
execution environment. For normal CI smoke, the unittest parent uses
a direct platform-neutral subprocess (current Python executable,
no shell) with a 110s wait timeout, below 120s; a timeout kills and
waits for that child and fails the test. The child executes exactly
the reviewed runner CLI smoke, not pytest or the screen. Its result
is written to a fresh temporary JSON file only after run completion
and explicit intraop thread restoration verification. No result
until all rows pass.

## Correctness before ranking timing

An independent reference continuation from the same original checkpoint
validates both own-mode one-shot runs (existing float tolerance
rtol=1e-4, atol=2e-3; exact spikes, nonfloating tensors and metadata).
Each exact candidate compares to its own prepared baseline in every
trace field, signed-zero-preserving tensor bytes and all canonical
checkpoint fields/metadata, both full and split. First chunk results
and all checkpoint sections are independent and exact. Restore each
opposing arm's first chunk canonical checkpoint in memory and prove
its tail, concatenated traces, full final checkpoint exact to its own
one-shot run. Neither supplied initial or first chunk states may be
altered. Warmup and every measured original chunk stream must return the
same complete canonical final checkpoint and leave its independently
restored starting state bit-equal, checked outside timing. No approximate
tolerance between candidate and same-mode original, no tolerance
relaxation or automatic fallback. A nonfinite, mismatch, absent stress
learning or missing activity contrast is a failed/inconclusive screen;
do not tune the workload after observing it. The parity assertions
cover every field; recorded comparison counts refer to one full
same-mode trace only (not all checks combined).

## Measurement and exclusions

Actual retained tight CPU backing storage is measured on independently
prepared baseline and candidate, by untyped_storage().nbytes() with
device/pointer/length deduplication and byte-range/alias rejection
across the following **four distinct categories**, cross-checked against
existing receipt helpers:

- private group/outgoing layout (rows, pre, post, fixed weights, stable
  order and CSR pointers if present);
- private global projection indices/order/pointers (if present);
- graph guard and signed-zero weight-sign copy;
- owned canonical pre/post/weight/polarity graph.

Record categories and their nonoverlapping subtotal, not a total model
RAM figure. Require exactly the predicted retained difference in the
one intended category, all others unchanged, and verify it again
after every measurement row. Existing preparation creates the full
layout before compacting; retained reduction is **not** preparation
or live peak reduction, nor measured RSS or allocator returned pages.
No Python objects, state/cache/trace tensors, allocator/OS overhead,
SSD transfer, process RSS or peak estimate is included. Both arms
are held prepared on the same CPU and measured sequentially.

Illustrative arithmetic (not executed): at the screen's 16384 edges,
#587 expects 196608 retained group bytes removed, #588 expects 131072
guard bytes removed; these are distinct modes, not additive. Canonical
21E bytes unchanged per arm. This fixture does not extend either
candidate's existing 4096-neuron/65536-edge bounds, nor an engine
admission limit. No large GitHub benchmark or 64 GB capacity claim.

CPU wall timing uses perf_counter_ns around the existing two full
public chunk calls _stream, both full trace allocation and original
graph/learning validation/state continuation and monotonic deadline checks included. The earlier
reference prefix, creation/verification of the supplied initial
checkpoint, preparation, output serialization and after-timer full
checkpoint checks are excluded. No separate I/O, GPU or memory sampling
thread. Record **one** separately timed preparation per arm (not a
distribution), balanced construction order, two discarded warmups and
all measured nanosecond samples, median/min/max/MAD, paired
baseline/candidate ratios, paired median ratio, wins/losses/ties and
reported CPU wall steps/s. This is small warmed CPU full-learning
continuation timing, not kernel-only or token throughput. No required
speed threshold, no automatic adoption or statistical significance
claim. Shared CI-host timing noise or fabricated data must not be
treated as a speed result. A later larger benchmark requires
independently confirmed free web capacity and own exact gates.

## Prepared entry points (not executed in this stage)

```sh
python -m unittest discover -s tests -p test_compact_cpu_storage_measurement_plan.py -v
python -m unittest discover -s tests -p test_compact_cpu_storage_measurement_smoke.py -v

# Only after separate authorization, on eligible free CPU with outer deadline:
python -m evaluation.compact_cpu_storage_measurement --profile screen --output cpu-live-storage-screen.json
```

The pure tests only verify fabricated schedule, count and distribution
behaviour. The mandatory small smoke is normal-discoverable, no skip,
checks both independent modes and exact receipt/state orchestration.
The parent is standard-library only and verifies successful child exit,
the exact completion stdout, bounded new JSON, schema/profile, source
and plan hashes, configuration, both row identities, all exactness
flags, storage receipts, nonvacuity, paired orders and every retained
sample's recomputed distribution. Duplicate keys, nonfinite JSON
constants, missing or invalid reports and child timeout/nonzero
fail; warnings on stderr alone are not performance evidence. The
thread restoration assertion is made in the CLI before report
serialization, while the parent never imports Torch. This smoke
does not assert any timing benefit or permit a timing claim. No screen in CI by default, no
workflow change. CLI exclusively creates a new output path after all
validation; no partial speed report. In this V2 preparation the three pure stdlib plan tests passed;
actual Torch smoke and the screen have not been executed. The
subprocess smoke wrapper has been reviewed as source only.
