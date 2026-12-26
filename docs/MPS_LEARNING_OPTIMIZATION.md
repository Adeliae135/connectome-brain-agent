# Native Metal recurrent learning throughput

The experiments here are opt-in full circuit FP32 learning, not fixed-weight
inference, neuron-only arithmetic, or evidence of biological fidelity or
semantic cognition. The AdEx timestep, delayed emission-time mutable weights,
local arrival-timed plasticity, validity predicates, trace and checkpoint
contracts are retained. No production default was changed.

## Initial actual MPS experiment (#438)

Public standard macOS-15 arm64 runner, PyTorch 2.16.0, actual MPS with CPU
fallback and fast math disabled. Tested exact PR head
`5b138dcf5971428626eeee14ac221a7b70fecfc6` and synthetic merge
`77199483aa7479fb7702747ad955a8de2a35dacc`, [workflow 51753584525](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51753584525).
11 actual tests passed (8.11 s, no skips). Raw artifact 17835714593 ZIP
SHA256 `1500b5617ed6b0235189865746dea3f776e33dd06dc758a1d382eb304651f62f`;
[raw report](../evaluation/results/native_metal_learning_65k64_qc.json)
4744 bytes SHA256 `9c6578bca2e24dcc09e4be2030ad7762fcd5f08e5f4df4e1fcc84d897cb08b0e`.

65,536 neurons / 1,048,576 synapses, competitive stress, horizon64,
chunk32, FP32 full analog trace and batch one.

| Method | Median steps/s |
|---|---:|
| Prepared dense eager | 80.5905 |
| Prepared compact active eager | 87.4154 |
| Native Metal learning | 198.4726 |

Native median paired ratios 2.4627 vs dense and 2.3422 vs compact; all three
pairs faster against both. 480,598 identical spikes, 839,325 changed edges,
no inhibitory changes, full reference checkpoint and restored continuation
passed. Max native voltage error 3.8147e-6 mV; threshold 29,126 spikes exact
and zero voltage difference. Native 256 warm/measured steps in eight
chunks, last 101 dispatches. Native 13.007M neuron-steps/s. This is a
matched result, not a cross-hardware speed comparison or universal default.

## Longer recurrent chunks

Hold 65,536 neurons, 1,048,576 synapses and 256 outer steps constant.
Direct native Metal chunks 32, 64 and 128, and a compact eager control
with chunk128. Measure five paired warm repetitions, same full stress
and signed reward, direct reference for each chunk plus serialized
checkpoint restoration. No change to shader or numerical bounds.
Preflight measured unified-memory headroom; the 10M learner-state
limit is unchanged. Actual MPS result #439: tested HEAD `9bd81f97a24752ffa5e680489fcc5bfd88ae043e`,
synthetic merge `22b82b1ab3a8dc063a85b1283d5eb47cfcde0c2f`, [workflow
51755062326](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51755062326).
Actual two tests passed (51.20s, no skips). Raw artifact 17837125184 ZIP SHA256
`7253c2e2e4bf230e18326a0fc4204958d51d1d5c4091833eb02c1b853a0268b6`;
[raw report](../evaluation/results/native_metal_learning_65k256_qc.json)
7375 bytes SHA256 `b0a5db9af839d3514e7fa2b78b0a2cb38a0cacfbfc50e8ced0ea1766a919434b`.

| Method | Median steps/s |
|---|---:|
| compact128 | 96.4828 |
| native32 | 201.9689 |
| native64 | 286.9954 |
| native128 | 367.3887 |

Paired medians native64/native32 1.4010, native128/native64 1.2709,
native128/native32 1.7469, native128/compact128 3.7785; all 5/5 faster.
Full reference/restore, 1,878,699 identical spikes and 839,325 changed
edges, threshold 29,126 exact with zero voltage error. All 4 paths retained
full trace and canonical checkpoints; no default changed.

### 512-step extension

Explicit `--steps 512` compares compact256 and native128/256 with
identical 512-step workload and signed reward. Existing 256-step default
remains selectable. The conservative unified-memory headroom estimate is
at least 3 GiB; failed preflight is a blocked measurement, not a performance result.
No changes to native kernel, precision, timestep, or checkpoint limits.
Five paired samples and restored checkpoint gates retained.

Actual result #440: public standard macOS-15 arm64, exact HEAD
`1b269ffd822ecf19bd32650ee5cba88c2f492bd8`, synthetic merge
`f6b24c7ef2b3b3b019f1e65c45f8dedd26de85c7`, [workflow
51756744412](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51756744412).
Two extended tests passed, two prior tests deselected, no skips, 85.39 s.
Raw artifact 17837561203 ZIP SHA256
`d148ed8b6ddf862d89278e6661cc2766d1e089a8ecda4bd1b08ca98b5804f959`;
[raw report](../evaluation/results/native_metal_learning_65k512_qc.json)
5589 bytes SHA256 `29d65dbfe980b01cd9ce83bd665b71ff58b5b01b97db17784dfaf55986afe729`.

| Method | Median steps/s |
|---|---:|
| compact256 | 75.5447 |
| native128 | 295.2749 |
| native256 | 340.5108 |

Paired native256/native128 1.1873, native256/compact256 4.5074, all 5/5
faster. Median throughput ratio 1.1532/4.5074. 3,735,552 identical spikes,
839,325 changed edges, all three full checkpoints and restored continuation,
threshold 29,126 exact zero voltage error. Historical #439 367.3887 remains
the maximum across separate runs; different horizons/runner load make
cross-run comparisons non-paired. Prioritize structural memory/kernel
optimization over indefinite chunk extension; no default promotion.

### Packed learning edge index loads

Opt-in private nonnegative int32 encoding holds the canonical source (20
bits), delay minus one (10 bits), and inhibitory flag (one bit); target
remains a checked int32. Retain the original graph, immutable layout,
budget views, full trace/checkpoint and all validity checks. Update-edge
logical index loads decrease from 13 to 8 bytes per edge; one packed
4-byte word per edge and its guard are additional storage, not a total
memory reduction. No claim of measured bandwidth from logical byte counts.
Matched 65,536/1,048,576 full competitive stress, identical 256-step
horizon and 128-step chunks, five paired timing samples. Exact same-native
tests cover pair/reward/competition, empty graph, restored ring and
corrupted packed indices; independent reference and actual MPS full
validation required.

Actual #441 MPS result: exact HEAD `caf270aec4a80bb58f1f87ee7abc96936bc3b28c`,
synthetic `22a805c76dcb802c771e5487fc3ed32d987622c6`, [workflow
51758683318](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51758683318).
All 20 actual tests passed (16.69s), default regression workflow also passed.
Raw artifact 17838401654 ZIP SHA256
`720156336574702eb1920288e272bb17408493340be945bd4dd9730a16195efc`;
[raw report](../evaluation/results/native_metal_packed_learning_65k256_qc.json)
4447 bytes SHA256 `e15043fb76be76bace8ece70d8f90eb549fde9f80a565f39e7b6d7ca6a0980fd`.
65K/1.048M competitive stress horizon256/chunk128: plain 358.9922,
packed 368.5084 steps/s. Five paired runs, 3/5 faster, paired median
+3.47% and median throughput +2.65%. Logical read footprint
13,631,488→8,388,608 bytes, plus 4,194,304 new packed bytes and same guard bytes.
1,878,699 exact spikes and 839,325 changed edges; both threshold 29,126
exact zero voltage, full native exact checkpoint and independent full
reference/restored continuation. Marginal improvement, not promoted.

### Single-pass dynamic emission projection

Opt-in only: scan each incoming packed key once instead of reading the
first row of a future group again at every skipped/finished group.
Preserve ascending delay/polarity groups and canonical within-group order,
each globally present +0 ring add for an empty target/group, all key/row
bounds and intermediate finite checks, and weight at emission. Do not
change learning arithmetic, checkpoint, layout, or packed-edge default.
Benchmark identical 65K FP32 competitive learning horizon256/chunk128
against native plain projection, five paired samples and full independent
reference/restore plus exact native checkpoint. Count logical key visits
from the checked layout, not actual memory bandwidth.

Actual #442 MPS result: exact HEAD `96d774f8a763657b8a230717937a442e4538de6d`,
synthetic `056b8c5a160b9a2eb121a2302d028a93143aeee2`, [workflow
51760232857](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51760232857).
34 actual tests passed in 16.80s, no skips; baseline full learning workflow
also passed. Raw artifact 17838678124 ZIP SHA256
`ccd155da498889c5c575f64dbb0772efd21784d8ef7d359451bfa10bae5a49e0`;
[raw report](../evaluation/results/native_metal_single_pass_learning_65k256_qc.json)
4397 bytes SHA256 `a4062f1b430da3d432c9f22a4e5ab454637c7460c2fb04ee60b9f1a6dce1a421`.
65K/1.048M FP32, full competitive stress horizon256/chunk128 plain
354.2757→single 377.3106 steps/s (24.727M neuron-steps/s).
Paired median +4.85% (4/5 faster), throughput +6.50%. Logical key visits
1,476,148→1,048,576 per step (-28.96%). Exact native checkpoint,
1,878,699 spikes each, 839,325 changed edges, both threshold29,126
exact zero voltage difference; independent full reference/restore.
Default unchanged.

### Measured stage diagnosis and combined candidate

Measure warm full learning separately for plain, single-pass and
combined single-pass+packed, same 256-step workload and 128-step chunk.
In a separate 32-step probe with a restored checkpoint, wrap only one
actual shader dispatch type at a time. Use [PyTorch 2.16 MPS Event
timing](https://docs.pytorch.org/docs/2.16/generated/torch.mps.event.Event.html)
after a real capability check, or explicitly synchronized wall intervals
when events are unavailable. Repeat each stage three times, compare each
instrumented result against exact uninstrumented output, report marker
control and complete chunk wall times. Markers and synchronization can
perturb scheduling: stage sums are not uninstrumented wall decomposition
or direct bandwidth measurements, and control latency is not blindly
subtracted. Preserve full independent reference/threshold/checkpoint
gates, no underlying runtime, default or precision change.

Actual #443: macos-15 arm64, 65K/1.048M full competitive stress 256/128,
plain 369.1522, single 422.8235, combined 432.0397 steps/s.
Combined vs plain +17.04% (5/5 faster); vs single +2.18% median
throughput, +4.19% paired (5/5). All 1,878,699 spikes exact, 839,325
changed edges; full independent reference/checkpoint/restore; threshold
29,126 exact zero voltage error. Two dedicated tests passed. Separate
combined MPS event probes: update_edge 23.717ms/32 calls,
emit_project 16.594ms/32, apply_budget 15.546ms/4, integrate 5.277ms/32,
finish 0.0174ms/1, marker median 0.00833ms. Instrumented stage intervals
are not additive or uninstrumented kernel times. Raw archived report
`evaluation/results/native_metal_learning_stage_profile_65k256_qc.json`
(45,217 bytes, SHA256 `6f71392dfcc06917a119b3003c1541c5b82b8888b296178cdc9bbd2db5ea0170`).

### Shared per-target depression factor

Use an opt-in extra transient per-neuron FP32 buffer populated in
integrate after the old post trace update: `c[9]*(post[i]*c[6])`.
Each edge uses the exact same multiplication order, then multiplies by
the delayed event. No approximation, no change to history, post update,
learning modes, validity checks, learned emission weights, budget or
canonical checkpoint. Both packed and unpacked edge indices are supported.
65K/1.048M logical depression-coefficient multiplications per step
2,097,152 to 131,072 (-93.75%), 262,144 bytes extra transient scratch;
not a measured GPU FLOP or bandwidth claim. Test modes, empty graph,
1-step/restore and invalid layout; same full reference and threshold;
five paired warm measurements combined vs combined+factor.
Do not promote as default without measured speed and numerical integrity.

Actual #444: 65K/1.048M competitive 256/128, combined 399.2677 to
factor 420.3344 steps/s (+5.28% throughput, +4.86% paired, 3/5 faster).
Previous independently measured 432.0397 is still the peak. 48 actual
tests passed, both full reference/checkpoint/restore, 1,878,699 spikes
exact and 839,325 changed edges, threshold 29,126 exact zero voltage;
native final state bit-exact. Raw archived report
`evaluation/results/native_metal_learning_post_factor_65k256_qc.json`
(4,494 bytes, SHA256 `bd4dd270e1a9ae4f1a8b08450a4eaac33872efac4b37088454d91cfce356d85c`).
No default promotion.

### Budget identity fast path

Optional `budget_identity` checks each identity weight during the first
ordered total reduction. If the computed factor is exactly +1, multiplying
a finite FP32 weight by it is bit exact (including negative zero) and
the resulting ordered total is unchanged. Skip only redundant second
traversal and writes, keeping the original inhibitory, bounds, finite,
metadata, cumulative validity and budget tolerance checks. If factor
differs, use the original scaling and scaled-weight validation; validity
of unscaled weights is not imposed in that case. No canonical state
change, no approximation and no published row-hit rate. Compare same
full competitive 65K/1.048M 256/128 with packed/single/factor flags for
both candidates. Direct identity/clipped/invalid/empty fixtures, all
rule modes, threshold, independent reference/restore, full exact native
state and five paired warm timings required.

Actual #445: combined+factor 371.0816 to identity 398.8472 steps/s
(+7.48% median throughput, +5.04% paired, 4/5 faster). All 65
actual tests passed, 1,878,699 identical spikes, 839,325 changed edges,
exact native final state, both full reference/checkpoint/restore, and
threshold 29,126 exact zero voltage error. Prior peak 432.0397 unchanged.
Raw archived report `evaluation/results/native_metal_learning_budget_identity_65k256_qc.json`
(4,335 bytes, SHA256 `171af45ac49166927baf3db55f861d881c00cd468686d30191f0b868ade8f27b`).
No default change.

### Shared ring slot

Opt-in host-constructed int32 table stores the current cyclic slot with
each existing chunk step index. For delays in [1,d], delayed read
`now+d-delay` and emission `now+delay` need only one wrap correction;
previous history slot is `now-1` or `d-1`. No power-of-two assumption.
Preserve all edge, group, shape/validity checks and exact learning/emission
ordering. Check table domain and each shader slot before use; finish
history unchanged. Extra time table 4 bytes per step (512 per 128-step
chunk); no measured instruction-count or bandwidth claim. Compare prior
packed+single+factor+identity vs candidate, full matched 65K/1.048M
competitive 256/128, exact native final, independent full reference/restore,
threshold, five pairs; additional non-power-of-two rings and restored
offsets as actual tests.

Actual #446: combined 425.6068 to slot 425.4207 steps/s (-0.044% median
throughput, -1.72% paired, 2/5 faster). No material benefit; not used as
the next baseline. All 88 actual tests passed, 1,878,699 identical
spikes, 839,325 changed edges, full reference/checkpoint/restore and
exact native state; threshold 29,126 exact. Raw archived report
`evaluation/results/native_metal_learning_ring_slot_65k256_qc.json`
(4,358 bytes, SHA256 `d7c859d48f00e2856c3d06e97e749b07f87174b1f51b03a32243c20c81e9d06b`).
Previous peak 432.0397 unchanged.

### Stable private target-major edge order

The stress graph's canonical edges have random source/target order.
Opt-in `target_major` stably sorts private edge arrays by target while
preserving original within-target order. Both projection and budget
row IDs are remapped in place, preserving each traversal position.
The canonical adjacency, config and checkpoints are unchanged. Gather
arrival, weights and eligibility into the private order at chunk entry;
inverse gather at exit; original inhibitory weights and metadata follow
the same permutation. Explicit bijection, stable sorting, domain and
row remap validation on CPU; private tensor guards checked before
device gathers, with a synchronized decision for this candidate only.
Shader math unchanged. 20 bytes extra per edge for two int64 maps and
FP32 originals, another 20 bytes per edge for their guard clones.
Six edge-value reorders per competitive chunk plus temporary buffers;
adjacent-equal-target fraction is a locality proxy, not GPU cache or
bandwidth measurement. Compare previous packed/single/factor/identity
flags (without slot) vs target-major on same 65K/1.048M 256/128; 128 MiB
extra memory headroom preflight; actual parity, full reference, restored
checkpoint and five paired warm timings. Default remains unchanged.

Actual #447: combined 337.5632 to target-major 384.4982 steps/s
(+13.90% median throughput, +7.75% paired, 5/5 faster), 103 actual
tests, 1,878,699 spikes exact, 839,325 changed edges, independent full
reference/checkpoint/restore and exact native final state. Threshold
29,126 exact zero voltage error. Adjacent-equal-target fraction
0.00124% to 93.75009%, not cache hit rate. Extra static and guard
20,971,520 bytes each and 6,291,456 values reordered per chunk.
Previous independently measured 432.0397 remains peak. Raw archived
`evaluation/results/native_metal_learning_target_major_65k256_qc.json`
(4,641 bytes, SHA256 `eac307788e28b19931f81d2eeb72062d7c98e04e94d4b6c5ff16699463b8c20e`).

### Shared source/delay arrival trace

Opt-in dense (delay-1)*n+source groups, bounded by the state element
limit, reuse identical arrival values only if the incoming canonical
checkpoint is exactly factorable (including signed zero); fail closed
for arbitrary nonfactorable checkpoints, as the existing compiled
factored variant does. At integration, a source thread owns its previous
history write and its delay-group updates. Store the decayed and new
trace per group before the edge rule reads them. Edge delta and all
finite, nonnegative, weight, eligibility, graph and budget checks stay
unchanged. Canonical traces are expanded at each chunk boundary and
target-major inverse mapping restores original order. All other
shader stages unchanged. At 65K x 4 delays, group update count
262,144 instead of 1,048,576 per step, two FP32 group buffers total
2,097,152 bytes instead of 4,194,304 native trace bytes; added signed
exact boundary checks, static maps/guards and gather cost, not a total
memory or bandwidth claim. Full prior packed/single/factor/identity/
target-major baseline (slot disabled) vs shared arrival, same
65K/1.048M competitive 256/128, 256 MiB additional preflight headroom.
Test odd ring sizes, nonfactorable and signed zero checkpoint refusal,
all rule modes, empty graph, restored state, threshold and full reference
and exact native checkpoint, five paired warm timings.

Actual #448: target-major combined 438.5118 steps/s (new verified
peak, 28.738M neuron-steps/s), shared arrival 340.8593 steps/s
(-22.27%, 0/5 faster). 129 actual tests passed, all 1,878,699 spikes
exact, 839,325 changed edges, independent reference and checkpoint/restore,
native exact state, threshold 29,126 exact zero voltage error. 257,316 used
of 262,144 dense groups. Group trace buffers halved, but added maps and
boundary checks do not provide a throughput gain. Raw archived
`evaluation/results/native_metal_learning_shared_arrival_65k256_qc.json`
(4,660 bytes, SHA256 `253d379e2d597a04136a9ec904daa84b0793b2bfc3c09c6179e62e2e539f44f2`).
Not included in subsequent performance baseline.

### Fused target-owned emission and edge learning

Optional `fused_emit_learning` requires verified stable target-major,
packed indices, single pass, shared post factor and identity budget,
with shared ring and shared arrival disabled. Existing synchronized
private guard and projection row bijection guarantee each edge is
owned exactly once by its target. For each visited row, accumulate
the old learned weight before calling the unchanged edge rule helper
on that row; preserve stable group sum order and every global group
+0 addition. No other target reads the row weight. Separate budget and
last history flush stay unchanged; all validity predicates retained.
Pair and reward modes supported, including zero-reward skipping on/off.
Empty graph uses existing path. Same 65K/1.048M competitive 256/128,
401 to 273 dispatches per 128-step chunk (128 fewer); measure actual
whole-circuit throughput, including boundary checks. A single target
thread now performs several edge updates, so lower launch count does
not guarantee higher speed. Full ref/restore, native exact final,
threshold and 5 matched samples required. No default change.

Actual #449: combined 415.5301 to fused 210.1909 steps/s
(-49.42% throughput, 0/5 faster), despite verified dispatch 401 to 273.
143 actual tests passed, all 1,878,699 spikes exact and 839,325 changed
edges; exact native final, both independent full reference/checkpoint/
restore, threshold 29,126 exact zero voltage error. Prior 438.5118
remains the recorded peak. Raw archived report
`evaluation/results/native_metal_learning_fused_emit_65k256_qc.json`
(4,453 bytes, SHA256 `8bc28e986e81aacc8ca06a3bb9b8900c6538a0200e6298f2d12f3627262bec97`).
Excluded from subsequent baseline.

### Failure-only atomic edge-validity latch

Optional `aggregate_edge_validity` replaces the existing per-edge int32
cumulative flags with one int32 atomic flag initialized to 1 per chunk.
Every original domain, delayed arrival, finite, weight, eligibility and
inhibitory predicate still evaluates each step; invalid early exits and
failed predicates atomically store 0 (relaxed, monotonic, no resets).
The same final all-valid condition rejects the whole chunk. Neuron
validity, budget and private configuration guards unchanged. No edge
location was exposed by the existing all-reduction. No correctness
predicate is removed or deferred. Logical edge-flag storage 4,194,304
to 4 bytes at 1.048M edges, and no per-edge success-flag read/write;
not measured total memory or bandwidth. Keep separate edge dispatch
(fused variant excluded), compare prior packed/single/factor/identity/
target-major (ring, arrival and fused off) vs atomic latch. Direct
actual shader faulty-domain, nonfinite arrival, invalid eligibility,
inhibitory weight and invalid mode tests, and later valid step cannot
reset; all modes/packed/empty, independent reference/restore/threshold,
exact native state and five matched warm timings. No default change.

Actual #450: combined 451.5768 to aggregate 471.3103 steps/s
(+4.37% median throughput, +5.16% paired, 4/5 faster). New measured
peak 471.3103 (30.888M neuron-steps/s). All 169 actual tests passed
including direct GPU failure latch tests; 1,878,699 spikes exact,
839,325 changed edges; native exact final, independent reference/
checkpoint/restore and threshold 29,126 exact zero voltage error.
Raw archived `evaluation/results/native_metal_learning_aggregate_edge_65k256_qc.json`
(4,507 bytes, SHA256 `0d29127ecd24465fd807c93df32a3642ce6d02e605ac224e822e73c526ab8080`).
No default change.

### Target-major block metadata compression

Optional `target_block` uses the exact stable target-major layout:
for each contiguous 256-edge block, keep a shared int32 base target.
Encode source, delay minus one, polarity and target offset in a
nonnegative 31-bit word, with bit counts derived from n and max delay.
Verify domain, monotonic target order, offset capacity and exact
roundtrip of every field on CPU; reject unsupported layouts (not
approximate or truncate). The shader uses compile-time masks and
checks the base and reconstructed target; original full endpoint
table retained for budget/canonical graph, private packed word and
base guarded before dispatch. Supports edge latch, excludes slow
fused/ring/arrival paths. At 65K/1.048M, logical distinct edge metadata
footprint 8,388,608 to 4,210,688 bytes (one word per edge and one base
per block), extra static base and guard 16,384 bytes each. Not an
actual bandwidth or total-memory claim. Same 65K256/128 prior
packed/single/factor/identity/target-major/edge-latch vs target block;
full reference/restore, threshold, exact native final, five paired
samples and invalid-base fault tests. Default remains unchanged.

Actual #451: same 65K/1.048M competitive 256/128 combined
381.8753 to block 433.8524 steps/s (+13.61% median throughput,
+12.84% paired, 4/5 faster). Previous independent peak 471.3103
unchanged. All 186 actual tests passed, 1,878,699 identical spikes,
839,325 changed edges, threshold 29,126 exact zero voltage error,
independent full reference/checkpoint/restore and exact native final.
Raw archived `evaluation/results/native_metal_learning_target_block_65k256_qc.json`
(4,520 bytes, SHA256 `c365e6539b100a9c44a0a23b50025a5d75e9e94f907684b49356658ffaee8b28`).

### Combined MPS scale and long chunk

Using the verified optimized path (packed, single-pass, post-factor,
identity budget, target-major, aggregate edge validity), compare
with/without target-block metadata at 65,536 and 131,072 neurons,
same 16 edges/neuron and 128-step horizon, 64-step chunks.
Separately compare 65,536 neurons at horizon512/chunk128 versus
chunk256 on the same target-block circuit instance. Standard free
macos-15 arm64 per-case matrix, conservative per-case memory preflight
with the existing 10M native state limit and extra static/guard
headroom. A blocked case is expressly not a result. Each condition
requires independent reference/restore, exact native final state,
threshold and five paired samples, actual dispatch/step counts.
Report steps/s and neuron-steps/s, and distinguish within-run paired
ratios from cross-run scale observations. No runtime/default change.
This is synthetic full FP32 learning, not cognitive or biological
performance.

First actual #452 matrix (head `f159cae7a75bf79996e961558925f881d9df907b`,
synthetic checkout `fad05f94a336046ab5bfc854bdf4c96da0d570bc`,
run 51776616794): all three actual MPS jobs and artifact verification
succeeded; architecture collection separately failed due to importing
optional psutil at module level (now imported only by memory preflight).
These original results remain labeled with the original checkout; the
corrected PR must still pass all its checks.

- 65K 128/64: combined 248.2006 to block 222.3798 steps/s
  (-10.40%, 1/5); target block is not beneficial in this condition.
- 131K 128/64: combined 160.1879 to block 175.5559 steps/s
  (+9.59%, 5/5; 23.010M neuron-steps/s with block).
- 65K 512-step horizon: chunk128 430.3682 to chunk256 556.8272
  steps/s (+29.38%, 5/5), 36.492M neuron-steps/s, a new measured MPS
  full-learning peak for this stress workload. Chunk trace buffer
  doubled 142606336 to 285212672 bytes; memory preflight passed.
- All six independent full reference/restore checks and all three native
  exact checkpoint comparisons passed, zero spike mismatches and exact
  thresholds (29,126 at 65K, 58,252 at 131K). No default promotion.

Original immutable results under `evaluation/results/`:
`native_metal_combined_scale_65k_qc_original.json`,
`native_metal_combined_scale_131k_qc_original.json`,
`native_metal_combined_long_65k_qc_original.json`.
Different scale jobs use separate free runners, so cross-run ratios
are descriptive, not causal. Longer chunks are a promising next step,
subject to full trace memory and independent checkpoint validation.

Corrected #452 matrix (head `f991e5f3b29553f1572512dc67f8c6e658e79400`,
synthetic checkout `53ec6da455c0a92493282a883b24667574a4d3d8`,
run 51777881695): actual MPS, PR and push architecture (Linux,
Windows, macOS) and safe audit all passed. No runtime changes.
65K 128/64 combined 298.1721 to block 342.3792 (+14.83%, 4/5),
131K 128/64 199.8636 to 206.4071 (+3.27%, 5/5, 27.054M
neuron-steps/s); 65K 512 horizon chunk128 414.1869 to chunk256
536.6479 (+29.57%, 5/5). Both long-chunk experiments thus reproduced
~29% within-run improvement; earlier 556.8272 remains the independent
peak. The shorter 65K target-block benefit is inconsistent across runs,
so no automatic selection or default change is warranted.
All three exact native final and six reference/restore checks passed,
zero spike mismatches and 29,126/58,252 threshold spikes exact.
Corrected immutable outputs are archived as
`evaluation/results/native_metal_combined_scale_65k_qc.json`,
`evaluation/results/native_metal_combined_scale_131k_qc.json`,
`evaluation/results/native_metal_combined_long_65k_qc.json`.

### Grouped native static layout guard

Longer chunks reduce repeated static guard and private-layout preparation
overhead; investigate the guard portion without dropping any checks.
Optional target-major-only `native_guard=True` directly compares all
immutable guard pairs on MPS in groups of up to eight pairs with an
atomic failure-only latch; synchronous pre-gather rejection remains.
Compare original dtype, shape, device, contiguity and all element values.
FP32 equality plus identical bit patterns preserve both signs of zero
and reject NaN; int64 compares both words; uint8/int32 compare exactly.
No cached validity, no new persistent tensor storage, no default change.
Full competitive FP32 learning 65K/1.048M horizon256/chunk128 same
target-block configuration in both methods; 18 guarded tensors,
expected three grouped guard dispatches per chunk in addition to unchanged
401 runtime dispatches. Independent reference/restore, exact native
state, threshold, five paired samples and faults in all owned tensors
required before interpreting measured speed.

Actual #453: 65K/1.048M full competitive 256/128, original guard
494.2182 vs grouped 491.7095 steps/s (-0.51%, 1/5 faster).
All 199 actual tests passed; 18 static tensors (59,180,108 bytes per
snapshot), three additional explicit grouped guard dispatches, same
runtime counters, 1,878,699 identical spikes and 839,325 changed edges,
threshold 29,126 exact zero voltage error, independent full reference and
restore and bit-exact native state. No measured speed advantage or
default promotion; leave the validated experimental path disabled.
Raw `evaluation/results/native_metal_layout_guard_65k256_qc.json`
(4,576 bytes, SHA256 `2c7f60228ec0605a84369d595349b59c4729967efaa5c73b5fb78f471797deee`).

### Longer chunk at 32K, horizon1024

The actual 65K horizon512 experiment reproduced ~29% gain from chunk128
to chunk256. For horizon1024 with chunk512, the existing conservative
memory estimate at 65K is 4,496,293,888 bytes, exceeding the free macOS
runner's previously observed available ~3.3 GB. Do not lower the gate.
Measure 32,768 neurons, 524,288 synapses, horizon1024, chunks256 vs512
on the same target-block circuit, with all previously validated flags
and native grouped guard disabled. The unchanged preflight requires
3,288,334,336 bytes and state 1,736,704 elements (limit 10M); if
unavailable, record blocked_memory and do not report a rate. Both
methods retain full analog outputs, independent reference/restore and
exact native final, positive exact threshold spikes, signed rewards128/64,
five paired samples, expected 6,144 steps with 24/12 chunks and
801/1,601 last actual runtime dispatches. Compare within the same runner
only; 32K is a smaller circuit than the 65K benchmark. No runtime or
default change.

Actual #454: 32K/524288 horizon1024, chunk256 899.0204 to chunk512
1,114.0459 steps/s (+23.92%, 5/5; 36.505M neuron-steps/s).
This is a smaller circuit, not a new 65K speed record. All four actual
tests, 3,735,552 identical spikes, 419,454 changed edges, threshold
14,563 exact zero voltage error, both full independent reference/restore
and native exact checkpoint passed. Trace per chunk doubled from
142,606,336 to 285,212,672 bytes; memory gate passed without change.
Raw `evaluation/results/native_metal_horizon1024_32k_qc.json`
(4,559 bytes SHA256 `e01977df85dced9925542e80684951544ed2c07af22c64f6da9a387e8cd7d42c`).
65K previous peak 556.8272 steps/s; no default or scale claim.

### Tiled full-reference validation memory

Larger native chunks retain the complete four analog traces and spikes.
Validation previously simultaneously retained an equally large independent
reference trace and compared the tensors at each chunk boundary.
Compare native chunk256 at 65K/1.048M horizon512 to independent reference
tiles256 vs64, advancing the reference only through its own prior
checkpoint. Check every original analog/spike position, native checkpoint
restore, reference state at each native boundary, exact native endpoints
and unchanged inhibition. Same full native result in both paths; never
drop or reduce precision of outputs. The current conservative preflight
is unchanged (3,288,334,336 bytes); no bigger circuit is admitted by
this experiment. Logical simultaneous trace bytes expected 570,425,344
to 356,515,840 (-37.5%); actual synchronized boundary host RSS, MPS live
and driver allocation sampled for evidence (not true peak or speed).
No CPU fallback or runtime/default change. A successful result supports
revising an evidence-based memory budget, not bypassing it.

Actual #455: all four tests passed. At 65K horizon512/native chunk256,
whole reference vs 64-step reference tiles retained 570,425,344 vs
356,515,840 logical trace bytes (-37.5%). Synchronized sampled MPS live
989,298,176 to 775,388,672 bytes, driver 2,635,087,872 to
1,267,744,768 bytes. Host RSS sampled peak 884,195,328 to 913,244,160
bytes (higher; second baseline also higher). Instrumented validation
65.28 to 99.19s, not a throughput comparison. All 33,554,432 spike
and 134,217,728 analog positions compared, 3,735,552 spikes exactly,
839,325 changed edges, threshold 29,126 zero error, both full
reference/restore and identical native final state. Memory samples
are boundary observations, not true peaks. Raw
`evaluation/results/native_metal_tiled_validation_65k_qc.json`
(3,977 bytes SHA256 `fbc9d3efcd0c9ca1b4858cbe0e1c802e56593e80326b6aaa7c9fbfbad925d10d`).

### Tiled-reference 65K horizon768, chunk192 vs384

The validated tile path no longer retains a full-size independent
reference trace. Use a path-specific conservative allocation ledger:
two complete native trace copies plus four complete reference tile
copies (reference list/stack and comparison scratch allowances).
Retain original full-drive 12 bytes/position, graph 256 bytes/edge,
1 GiB fixed reserve, 3 GiB minimum and 64 MiB extra headroom; unchanged
10M state bound. For 65K horizon768/native maxchunk384/reference tile64
the ledger totals 3,087,007,744 bytes before floor (exact values from code:
603,979,776 + 855,638,016 + 285,212,672 + 268,435,456 +
1,073,741,824 = 3,087,007,744); floor plus headroom requires the same
3,288,334,336 bytes as the validated #455 condition. Previous full-reference
estimate 3,724,541,952 bytes stays in force for that original path.
This is an algorithm-specific bounded benchmark only, not removal of
preflight. 65K horizon1024/chunk512 still needs 3,640,655,872 bytes
under tiled ledger, not admitted to previously observed free runner.
Retain all native outputs and compare every spike and analog position
against the independent 64-step reference tiles; checkpoint restored at
native boundary. Same circuit for both chunks, actual MPS, exact native
final, threshold and five paired timing samples. Boundary memory sampled
only during validation, not during timing. No default changes, no
wider admission, no claims until actual pass.

Actual #456: 65K/1.048M horizon768, native chunk192 503.4113 to
384 576.4497 steps/s (+14.51%, 5/5), 37.778M neuron-steps/s, new
65K full-learning peak. All five actual tests passed, 5,592,406
identical spikes, 839,325 changed edges, 50,331,648 spike positions
and 201,326,592 analog positions compared, threshold29,126 exact
zero voltage error, both full reference/restore and native exact final.
Tiled preflight3,288,334,336 passed. Sampled MPS driver 1,267,744,768
for both; live 771,195,392 to 986,022,400 bytes, not true peaks.
Raw `evaluation/results/native_metal_tiled_horizon768_65k_qc.json`
(5,587 bytes SHA256 `7c372686e4d042027f9fb0e257a24340e7e7aca0170f0e44f2357d9c00ad6b77`).
No default promotion.

### Exact streamed synthetic drive

The synthetic learning workload has a fixed deterministic CPU base row and
global periodic pulses/rewards. Generate each current chunk from the
identical base row (50/900 pA), assign 100,000 pA pulses at the original
global modulo-9 phase, and construct original signed reward schedule.
Compare all original positions exactly, including arbitrary chunk
boundaries, and compare the graph/config fingerprint. Reuse the same
native circuit, full tiled independent ref/restore and native exact final.
At 65K horizon768/chunk384, complete drive 201,326,592 bytes vs one
generated drive chunk 100,663,296 bytes plus CPU base262,144 bytes.
Measure paired end-to-end learning throughput including CPU generation
and MPS transfer, and separate boundary memory after freeing materialized
drive. Materialized drive remains resident during paired timing for a
common baseline. No memory-admission change yet: same validated tiled
preflight. The separate memory pass determines whether streaming can
support a later 65K horizon1024 experiment without lowering the
conservative floor. This generator is only for the exact synthetic
benchmark workload, not a generic biological input compression method.

Actual #457: 9 tests and existing tiled regression (4 tests) passed.
65K/768/chunk384, 50,331,648 current and 768 reward positions exact,
same configuration fingerprint, 5,592,406 matched spikes,
839,325 changed edges, full reference/restore and exact native final,
threshold29,126 zero error. Logical simultaneous drive201,326,592 to
100,663,296 bytes plus CPU base262,144. Boundary MPS live985,760,256
to884,836,352 bytes; driver1,267,744,768 to1,276,133,376 bytes, RSS
750,665,728 to854,671,360 bytes. Timed materialized579.4117 to
CPU-generated525.5784 steps/s (-9.29%,0/5), generation and transfer
included. New materialized peak 579.4117; generated path not promoted.
Raw `evaluation/results/native_metal_streamed_drive_65k_qc.json`
(5,780 bytes SHA256 `f38c80ef57dfcfb3087853ed3e2de08426b3b9f0ba58fdf6524559ca72c82428`);
existing tiled regression also archived
`evaluation/results/native_metal_tiled_validation_65k_regression_457.json`
(3,979 bytes SHA256 `a5f3a3113b5e055bdf17b0f0b32cfc404fe0c4112b8a3068e1ed737fd01ad204`).

### Direct GPU exact synthetic drive

CPU chunk generation reduced logical drive memory but incurred overhead.
An opt-in benchmark kernel generates the identical periodic current and
reward directly on Metal from a 262,144-byte FP32 GPU basis. Checked
integer domain and original global phases; a single GPU dispatch per
chunk, no full CPU drive copy/transfer in the generated path. Exact
original drive/reward comparison over all positions, graph fingerprint,
independent reference/restore, native exact state, five matched
samples with generation included. Same 65K horizon768/chunk384/tile64
and unchanged tiled preflight; measure separate boundary memory. CPU
generation and existing full/tiled reference workflow remain intact,
no new default or admission change. Synthetic workload only; not a
generalized biological encoding. Only if validated use a conservative
streaming-specific memory ledger in the subsequent 65K/1024 experiment.

Actual #458: 14 actual tests and 9 CPU-generation regression tests
passed; all exact input/learning positions, complete reference/restore,
threshold29,126 and native endpoint parity passed. Matched GPU generator
535.2870 to 557.1913 steps/s (+4.09%, 4/5); prior CPU-gen regression
605.8407 to 572.1852 (-5.55%,0/5) on a separate runner. Materialized
605.8407 is new measured 65K peak, not a causal cross-run improvement.
Input logical footprint halved, GPU basis262,144 bytes. GPU-generated
boundary MPS live986,022,400 to885,098,496, driver1,267,744,768 to
1,259,356,160; RSS705,773,568 to751,632,384. Samples not true peaks.
Raw `evaluation/results/native_metal_gpu_drive_65k_qc.json`
(5,825 bytes SHA256 `2b6a4c3bcf9445513fde084275d494c29c27f1e3f8cbf26be0641cde8e0e1dc9`),
CPU regression `evaluation/results/native_metal_streamed_drive_65k_regression_458.json`
(5,842 bytes SHA256 `de0b0ca581b764357f287d395c3fc8ddfa40f12c84295be4cbe390cc7bdae8f1`).

### GPU-streamed 65K horizon1024, chunk256 vs512

Use the verified GPU generator only, never a full-horizon drive in the
actual MPS benchmark. Independent isolated CPU test compares every
original 1024-step input to the CPU streamed generator; actual MPS
compares generated chunks to exact CPU chunks at each boundary, both
chunk sizes. Retain full native analog and spike outputs with independent
reference tiles64, checkpoint restore and exact final parity, fixed
inhibition and threshold. Streamed-only ledger reserves three FP32
current-chunk copies for CPU+GPU input verification, basis and rewards
(403,448,832 bytes); all other reserves from tiled path, 3 GiB floor,
64 MiB headroom and 10M state limit remain. Required3,288,334,336
bytes, same previously validated free runner gate. Full-drive tiled
estimate3,640,655,872 and original estimate4,496,293,888 remain
unchanged for their paths; no broad admission change. Exact GPU input
generation cost included in five paired timing samples; separate
boundary memory diagnostics, not actual allocator peak. This is an
isolated synthetic benchmark, no runtime or default changes.

Actual #459: all seven dedicated tests, full independent tiled reference and
native checkpoint/restore passed, including zero spike mismatches across
67,108,864 spike and 268,435,456 analog positions per method, 7,471,104
identical emitted spikes and 839,325 changed synapses. Threshold29,126
exact, full native final bitwise exact, no default change.
65K whole competitive learning 565.9955→613.5312 steps/s (+8.40% median
throughput), all 5 matched pairs faster; 40.208M neuron-steps/s.
This is the highest measured 65K full learning MPS rate so far, not a
fixed-weight inference or biological/cognitive measurement. Direct GPU
generation included. 512-step trace still larger than 256; boundary MPS
live708,540,928→1,060,863,488 and driver1,267,744,768→1,804,615,680 bytes,
not allocator peaks. Verified raw report
`evaluation/results/native_metal_gpu_horizon1024_65k_qc.json` (6,036 bytes,
SHA256 `47fa5c9fe87163d299307248c5ad783d60baf019de06ad2cd0bf93357142c8b0`).

### Target-local packed projection word

Reduce repeated synapse-delivery metadata reads, not the workload or
precision. Stable target-major row IDs lie in a contiguous target range.
Pack source, delay/polarity group and target-local weight offset into a
single nonnegative int32 word for each SELL slot. Retrieve the row base
from the existing target budget pointer. Validate every live slot,
round-trip source/group/row, bijection and domain; reject unsupported
bit widths rather than truncate. Preserve ordered single-pass sums,
globally-present zero additions, range checks, finite checks, guards,
all checkpoint contracts. Opt-in only. Same GPU-generated 65K/1024/
512-step chunks and 64-step independent reference, compare five paired
full learning timings, full native outputs, restore and threshold.
Keep the 3 GiB floor and 10M state cap, the existing same-chunk 128 MiB
headroom, and reserve an additional 128 MiB for two prepared layouts
(required 3,440,124,928 bytes). Existing baseline regression
workflow must pass; no default change until measured.

Initial #460 actual job: all 11 dedicated tests passed (10.72s), including
actual Metal exact outputs and injected faults. Full 512-step chunk
benchmark correctly refused execution: required 3,440,124,928 bytes,
available 3,419,602,944 (20,521,984 short), no timing or large parity
claim. Exact blocked report
`evaluation/results/native_metal_projection_word_512_blocked_qc.json`
(1,939 bytes, SHA256 `a0eb479c5c5e2c1743e4a6a7797cd2e35d6d0a01caf2977ac0392ba63f66ecee`).
Retain the original 512-step admission exactly; do not blindly retry.
For the same 1024-step whole learning workload, compare both methods at
256-step chunks, independent 64-step tiles. Halve actual current/trace
buffer maxima, keeping 3 GiB floor, same 128 MiB headroom, state cap and
additional 128 MiB for the second layout. Required 3,355,443,200 bytes.
Measure the changed condition separately, not as a 512-step result.

Actual #460 256-step matched run passed all 12 dedicated tests and 11
legacy full learning regression tests. Plain 585.4953→packed625.8621
steps/s (+6.894%, five matched pairs all faster), new 65K MPS full
learning peak41.016M neuron-steps/s. Projection key+row logical bytes
13,018,112→6,771,204 including shared target pointer (unique word
6,509,056, exactly half old key+row); no claim of whole-process memory
halving. Boundary MPS live/driver identical with both methods resident.
All 67,108,864 input/spike positions, 268,435,456 analog positions,
7,471,104 exact emitted spikes, 839,325 changed edges, threshold29,126
and exact native final/restore passed. Default unchanged. Actual raw
`evaluation/results/native_metal_projection_word_65k_qc.json` (6,410 bytes,
SHA256 `faba2a524d247dff83519aea20e46d09ee74aee4b75afa6b823782ae15bf5bea`),
legacy `evaluation/results/native_metal_learning_regression_460.json`
(4,729 bytes, SHA256 `79f17c0e65f78b8ae7738268319971e964e3ca54720bc40e53932267835e5a62`).

### Exact power-of-two delay ring mask

Use compile-time mask d-1 for modulo indexing only on verified power-of-two
ring depths <=1024. Host checks configured and actual ring size before
dispatch, rejects unsupported depth and shared/fused ring paths. The
previous history index is only evaluated for t>0, arrival index always
nonnegative since 1<=delay<=d; step/ring bounds protect int32. Preserve
the same chronological summation, learning, precision, state and gates.
No extra per-edge metadata, no extra dispatch, no default change.
Test all power-of-two depths through 1024 arithmetically and real MPS
d=1,2,4,8 across pair/reward/competitive and restored state. Matched
65K1024/256 GPU-generated full learning uses packed projection for both,
same existing 3,355,443,200B preflight. Five paired timings, independent
full tiled reference, exact native final/threshold and prior regression.

Actual #461: 13 dedicated tests and 11 legacy regression tests passed.
Mask vs modulo at 65K1024/256 did not materially accelerate the circuit:
577.9060→578.6842 steps/s (+0.135%, four of five pairs faster).
Both exact 7,471,104 spikes, 839,325 changed edges, threshold29,126
and all full input/analog/checkpoint gates. Same MPS boundary memory,
default modulo retained; #460 peak625.8621 remains the reference.
Raw `evaluation/results/native_metal_ring_mask_65k_qc.json` (6,344 bytes,
SHA256 `a278b0caaaac73232929a94fb3ac1db1862e44d76d02028a5f9de47626a602cb`),
legacy `evaluation/results/native_metal_learning_regression_461.json`
(4,777 bytes, SHA256 `732a6e739437e958dc85eaa6bea876376119c7412ecd6357861e9f5a038a401e`).

### Paired FP32 arrival and eligibility state

Opt-in reward/competitive learning, separate shared-post target-major edge
kernel only. Interleave private arrival/eligibility as contiguous float2
per edge, one vector load/store, both FP32 operations unchanged. This is
not parameter quantization or fewer state positions. Canonical checkpoint
still exposes separate tensors, exact restore in both directions.
Pair-only learning rejected; empty graph and both skip-zero-reward modes
tested. Keep prior verified packed projection, original modulo baseline,
independent reference, full state, threshold, five matched timing pairs at
65K1024/256 GPU-generated inputs. Add 32 MiB transient reserve for
interleaving and unpacking while retaining existing 3 GiB floor,
128 MiB headroom, additional static layout reserve and 10M state cap;
required still 3,355,443,200 bytes. No default change.

Actual #462: 10 dedicated actual tests and 11 legacy full-learning
regression tests passed. Same 65K1024/256 scalar599.1683→paired590.4528
steps/s (-1.4546%, one of five matched pairs faster). Full input,
67,108,864 spike positions and 268,435,456 analog positions compared,
7,471,104 emitted spikes/839,325 changed edges, threshold29,126
exact, native final/restore exact. Same 8,388,608 bytes private
state; MPS boundary live identical, driver1,276,133,376→1,284,521,984.
Do not promote default or claim speed improvement. Verified reports
`evaluation/results/native_metal_trace_pair_65k_qc.json` (6,431 bytes,
SHA256 `7b0f5096a44cc5e11ae151538a4fa3ab03f6a9a472ca9b05ab7c1f9c6d89f7e0`)
and `evaluation/results/native_metal_learning_regression_462.json`
(4,750 bytes, SHA256 `1805d9c721f546588482d5564fa3ae3ad405a9f9d2a819a22fde2f96174ceaba`).

### CircleCI free M4 Pro virtual 65K/1024/512 projection

CircleCI project pipeline #284, job4 d5fcd03d-9537-4720-9f7e-e028950b360a
completed 2026-12-25, actual Apple M4 Pro (Virtual), 6 logical CPUs,
28 GiB system RAM, macOS 15.3.2 ARM64, Python3.13.3, PyTorch2.16,
actual MPS. Source `0c2e6a7e034666f46a0ba9d9c8ba70dc1fac0e34`,
tree `8908b192f2ddbce1ca62f61d4d54784be0481c2f`; isolated config
`dbf8d93d183db84d6e181686d4c0fa1e293eaf85` not merged. Previous
65K/512 projection comparison refused on free GitHub MPS memory
admission; same 3,440,124,928-byte gate now allowed (24,348,393,472
host available, 20,043,186,176 recommended MPS). Plain2,453.0001→
packed2,473.9835 steps/s (+0.8554%, four of five paired samples faster).
162.135M neuron-steps/s, 7,471,104 identical spikes, 839,325 changed,
29126 exact threshold, full independent reference, native restore and
checkpoint exact, all input/trace positions and 6144/12/1601 counters.
Both boundary sampled MPS live1,246,688,512 and driver1,821,392,896
bytes; not true peaks. This is a distinct virtual hardware test;
do not attribute the ~3.95x difference vs GitHub MPS peak625.8621
to the algorithm or claim physical M4 Pro/M1 Max performance.
Free credits 897→1,605/30,000 (708 used; 28,395 remaining), no paid usage.
Artifact text copies observed in job UI with original displayed length,
locally SHA256 verified:
`evaluation/results/circleci_m4pro_projection_512_manifest.json` (359 bytes,
SHA256 `b80e07833d3c44f7cf723a7d67b3ab0182a3ce3b59635e237a3bfe87d8178229`),
`evaluation/results/circleci_m4pro_projection_512_qc.json` (6,386 bytes,
SHA256 `8259567008a8d59660be906257b14eaa6c9d877eaa08469e1299eb20b0472740`).
Source: [CircleCI #284](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/284/details?useNewPipelines=true&workflowId=044b7d3f-5f0d-49bf-8b8a-7025cdc0b526).

### Bounded 131K full learning scale

Generalize only the existing projection-word benchmark (default 65K
unchanged), bounded 131,072 neurons/2,097,152 edges, horizon1024,
same 512-step chunk, 64-step independent tiles and canonical full
learning, compare plain/packed with five paired samples. Native-state
6,946,816 of 10M cap, same 3 GiB floor, existing 131K same-chunk 256 MiB
headroom, conservatively scale the added static layout reserve to 256 MiB.
Required 5,806,498,816 bytes; never lower an old gate (65K512 still
3,440,124,928). Dedicated isolated CPU test proves all 134,217,728 original
current positions and reward/fingerprint for 131K, only on the larger
free M4 environment. Actual MPS admission, independent whole traces,
native exact checkpoint/restore and zero spike mismatch required. No
paid usage, no default change, no biological or cognitive claim.

Actual CircleCI #288: source `1fa4420f769afda7714b226450f80b9abef83dd6`,
tree `bfae19befbf4101c66c1cafd335f9dd82bfa3c03`, job5
9908d024-99f0-42ed-9020-edcc304c80a8, actual Apple M4 Pro (Virtual),
6 logical CPUs, 28 GiB RAM, macOS15.3.2 ARM64, Torch2.16 MPS.
Independent original CPU proof passed (1 passed, 13 deselected, 7.66s).
At 131K/1024/512, plain1,239.5437→packed1,265.1241 steps/s
(+2.0637%, five of five pairs faster), 165.822M neuron-steps/s. This
is close to the distinct 65K M4 test's 162.135M neuron-steps/s, not a
same-run hardware comparison. 134,217,728 drive and spike positions,
536,870,912 analog positions, 14,942,208 spikes and 1,678,500 changed
batch edges, threshold58,252 with zero mismatch and zero threshold voltage
error; exact native checkpoint and restore, independent trace voltage
max 1.90735e-5 mV within unchanged tolerance. Native counters6144/12/1601.
Packed projection26,062,848→13,555,716 bytes including shared pointer.
Boundary MPS live2,487,151,360 and packed driver3,465,560,064 bytes,
not allocator peaks. Required5,806,498,816, host24,515,067,904 and
recommended MPS20,043,186,176. Free credits1,605→2,831/30,000
(1,226 used, 27,169 remaining), no paid usage. No default change.
Source [CircleCI #288](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/288/details?useNewPipelines=true).
Exact displayed artifact text copies, locally hashed:
`evaluation/results/circleci_m4pro_projection_131k_manifest.json` (360 bytes,
SHA256 `ff9e37ef9e6627081c0e85b13a6bb8e9be530b2604adfbaaf087fffed1f870b5`),
`evaluation/results/circleci_m4pro_projection_131k_qc.json` (6,401 bytes,
SHA256 `92827f7661858d6f40c775fdcf3df9f84ed6edbfd791cc898c251ef0f452003c`).
GitHub MPS 65K/1024/256 regression #463 separately passed 13 tests,
one intentional skip; plain593.6642→packed625.4663 steps/s (+5.357%,
5/5 faster) with full parity. Archive
`evaluation/results/native_metal_projection_regression_463.json` (6,412 bytes,
SHA256 `124776389a8c39f18c9f2056c75b9d016c3756caa0468c05552a75448ec46ee0`).

### Packed projection longer-chunk experiment

Compare exactly the existing packed full FP32 competitive learning
backend at a common 2,048-step horizon, chunks 512 and 1,024,
with identical inputs/learning, full independent 64-step reference
tiles, restored continuation and exact native final checkpoints.
Potential gain comes from amortizing chunk validation, state permutation,
packing and host submission; this is never an accuracy shortcut.
5 paired alternating timings and one warmup each, all spike and analog
positions, 128 positives/128 negatives and identical changed weights.
New benchmark only: existing runtime, projection-word default and
prior conditions remain unchanged. Dedicated actual GitHub MPS at
4,096 neurons precedes any 65K full M4 Pro run. Large 65K case
requires 4,983,636,992 bytes; small 4K requires unchanged 3 GiB floor
plus 128 MiB headroom (3,355,443,200). Equal-chunk headroom and added
128 MiB static-layout reserve retained, 10M state cap unchanged,
no use of physical M4 Pro or biological equivalence claim. A large
independent CPU original-input proof must pass before the large run.
Do not promote or repeat resource usage without measured gain.

Initial #464 GitHub actual 4K attempt: 9 tests passed and one intentional
large CPU proof skip. The actual benchmark refused memory admission:
3,355,443,200 required, 3,327,197,184 host available (28,246,016 bytes
short), so no timings or circuit parity were produced. Unchanged gate.
The updated workflow recognizes and explicitly marks only verified
admission refusal, not a runtime failure or incomplete report; required
actual 4K and 65K comparisons must both pass on an admitted free M4 Pro
virtual resource before acceptance. Do not repeatedly rerun the limited
GitHub host. Raw blocked report
`evaluation/results/native_metal_packed_long2048_464_blocked.json`
(1,972 bytes, SHA256 `22846c6704a37aa2667018dd1e9eed00cce30647007357739748c75f9cedfd14`).

Actual #294 matched CircleCI M4 Pro virtual: exact source
`ee1db1e6ce90ef268add5be9463286dbc1cd86ae`, tree
`f76853b0645582223bacba5b8a1b17dbea60fc3c`, job6
1b4df001-77b4-4568-a572-cd1cba78a526, Apple M4 Pro (Virtual),
6 logical CPU, 28 GiB RAM, macOS15.3.2 arm64, Python3.13.3, Torch2.16,
actual MPS. Independent original proof 1 passed, 10 deselected in 3.97s.
Common 2,048-step full competitive learning with the same packed kernel,
512→1,024 chunk: 4K15,265.0561→19,532.3164 steps/s (+27.9544%);
65K2,449.0572→2,844.7353 (+16.1563%), five of five paired samples faster
at both sizes. 80.004M and 186.433M neuron-steps/s, respectively. New
65K MPS full-learning peak under this workload; previous 65K2,473.9835
used a distinct 1,024-step horizon, 131K1,265.1241 distinct size and run.
Both full native final exact and restore, threshold zero mismatch/voltage
error, independent trace within unchanged tolerances. 4K compares
8,388,608 input/spike, 33,554,432 analog positions, 932,523 spikes and
52,392 changed batch edges, threshold1,820. 65K compares 134,217,728
input/spike, 536,870,912 analog, 14,920,363 spikes and 839,325 changed
batch edges, threshold29,126. Each 128 positive/128 negative rewards,
4/2 native chunks, 32 reference tiles and counters12288/24/1601 vs
12288/12/3201. 65K boundary live memory1,049,460,480→1,754,105,600 and
driver2,341,486,592 bytes both; not peak. No numerical, default,
or biological cognition claim.

Free CircleCI credits 2,831→4,403 used of 30,000 (1,572 free used;
25,597 remaining), no added cost. Exact displayed reports locally hashed:
`evaluation/results/circleci_m4pro_packed_long2048_manifest.json` (360 bytes,
SHA256 `1bebe33aac335772f286a414a73ac4eaea668da6943050b455b95a42441463ca`),
`evaluation/results/circleci_m4pro_packed_long2048_4k_qc.json` (6,059 bytes,
SHA256 `bbe2ef9ee4e9b324680864fceeb44648074724e66087f282cc0642587d6f0e71`),
`evaluation/results/circleci_m4pro_packed_long2048_65k_qc.json` (6,093 bytes,
SHA256 `80c70b401df69bc732f037e4909083cafe1df299c14ef4821ef6bb3136aaf604`).
Source [CircleCI #294](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/294/details?useNewPipelines=true).
Second GitHub blocked report (10 tests passed, 1 intentional skip;
required3,355,443,200 vs host3,329,523,712, no actual timing)
`evaluation/results/native_metal_packed_long2048_464_refused.json`
(1,972 bytes, SHA256 `5e296541abb0db62f6785f193daccb124d6db6cd3b7a6c250dd4576a14bf9b3d`).

### Opt-in chunk-boundary diagnosis

A two-point fixed-chunk overhead hypothesis at 65K suggests diminishing
returns (not a measured ceiling). Before increasing horizon/chunk again,
measure the existing matched 512/1024 packed route on a common 2048
horizon. Use the unchanged full-reference uninstrumented paired benchmark
as a separate fresh baseline. A benchmark-only subclass brackets public
setup, native guard and packing, dispatch submission, residual GPU wait,
native unpack/validity, and public finish with six fixed chunk boundaries
(one unsynchronized submission marker, no per-step waits). Input-generation
wall time is separately recorded. Optional MPS timing events are capability
checked; they describe the observed stream interval including scheduling,
not exclusive hardware/kernel or command-buffer timing. Wall phases
partition only instrumented public latency; CPU/GPU overlap and driver
backpressure preclude treating submission as pure CPU or residual wait
as total GPU work. No bandwidth inference or overhead subtraction.
Each instrumented native result is compared exactly with an ordinary
unprofiled native run on identical inputs and checkpoint, preserving
full analog and spike outputs and exact canonical state; no replacement
of the independent full-reference baseline. Use unchanged 4,983,636,992
byte 65K admission, opt-in actual small MPS regression first. Do not
adopt any runtime/default change or claim a speed improvement from
instrumentation alone.

Actual CircleCI #299: source `6b7c670da649338cc912c74491669a991352d66c`,
tree `28540e0a0ad85a95c02c58b9f3e0252120ba747e`, job7
ffa83410-9587-416e-8d14-b81168a65c37, Apple M4 Pro (Virtual), 6 logical
CPUs, 28 GiB RAM, macOS15.3.2 ARM64, Torch2.16 MPS. Original 65K CPU
proof 1 passed, 10 deselected, 3.94s. Fresh independent-reference
2048-step warm baseline 2,408.3638→2,786.5304 steps/s (+15.7022%,
5/5 faster), consistent with the prior 2,844.7353 peak, not a new record.
Both full 134,217,728 input/spike, 536,870,912 analog, 14,920,363
spikes, 839,325 changed batch edges, threshold29,126 exact, restored
checkpoint and native final exact. Separate full diagnostic exact native
outputs and checkpoints at each chunk; same baseline SHA commitment.
Instrumented public-wall totals (ms), excluding generated inputs:

| Phase | 512 chunk | 1,024 chunk |
| -- | --: | --: |
| public setup | 159.162 | 77.712 |
| native guard/pack | 11.567 | 6.214 |
| submission | 20.506 | 14.457 |
| residual tail wait | 736.682 | 703.788 |
| native unpack/validity | 6.949 | 4.383 |
| public finish | 96.803 | 46.581 |
| total | 1,031.669 | 853.135 |

MPS event stream (not exclusive GPU kernel time) 756.222→717.727 ms,
valid 4/4 and 2/2 chunk intervals; separate generated drive wall
129.232→32.615 ms (first short generation 93.747 cold). Long chunk
residual wait 82.49% of instrumented public wall, public setup/finish
14.57%; no bandwidth or pure GPU timing attribution. Prioritize actual
GPU learning operations/scheduling over blind longer chunks.
Free credits 4,403→5,759 (1,356 free used, 24,241 remaining), no paid.
Exact displayed artifacts locally hashed, baseline matches commitment:
`evaluation/results/circleci_m4pro_chunk_boundary_manifest.json`
(367 bytes, SHA256 `d3b5ec976a5689865d1bec37ff83787ea33f0e31be3cfbcae978d96857177e2c`),
`evaluation/results/circleci_m4pro_chunk_boundary_baseline.json`
(6,105 bytes, SHA256 `de185dae94d902f511417ef21f2362df09baad1a16431cfe9d53f3c78af4c9b2`),
`evaluation/results/circleci_m4pro_chunk_boundary_profile.json`
(8,963 bytes, SHA256 `2c8e6e74a1ce17a91110cf5298f345863eab7597bfb505c787d11a476e872cbc`).
Source [CircleCI #299](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/299/details?useNewPipelines=true).

### Matched GPU launch geometry screen

Keep the exact packed FP32 learning shader, topology, reward/input,
state and checkpoint schema unchanged. A checked benchmark-only
proxy changes only supported threadgroup widths: baseline neuron128
edge256, edge128, edge512, neuron64 or neuron256, one axis at a time.
All variants including control use the same proxy overhead. First
compare every full output and each checkpoint against direct native at
every chunk, including exact state immutability. Warm each geometry
and sample five rotating matched rounds at 65K, 2,048 steps, 1,024
native chunk, 64-step independent reference tiles; the same control
sample anchors every paired comparison. Require both paired median
ratio and throughput ratio at least 1.05 with at least 4/5 faster,
otherwise no winner. Independently validate full output, threshold and
restore for control and any selected winner; no change to 4,983,636,992
byte admission or numeric limits. Dedicated actual small GPU tests
include non-divisible grid, restored state and unchanged dispatch
count for every variant. No runtime/default change even if promising;
a future promotion needs broader checks. No claim about physical M4
device, general cognition, or speed without measured results.

### Measured geometry winner: CircleCI #304

Apple M4 Pro (Virtual), actual MPS, 65,536 neurons / 1,048,576
synapses, full competitive FP32 learning 2,048 steps with 1,024-step
chunks. Same checked proxy across all five candidates:

| Geometry | Steps/s | Paired wins |
| --- | ---: | ---: |
| baseline edge256 | 2,829.2208 | — |
| edge128 | 2,846.8954 | 3/5 |
| edge512 | 3,077.8030 | 5/5 |
| neuron64 | 2,847.7988 | 3/5 |
| neuron256 | 2,815.9631 | 1/5 |

Only edge512 qualifies (+8.7862% paired median and throughput;
201.707M neuron-steps/s). All five native output and checkpoint checks
exact; independent tiled control and edge512 each had zero mismatched
spikes, 14,920,363 spikes, 839,325 changed edges, exact threshold
29,126 spikes, exact native canonical final and checkpoint restore.
Full 134,217,728 spike and 536,870,912 analog positions. Independent
analog differences remain within the existing numeric tolerance.
No production default change or comparison to nonproxy peak.
CPU original proof 1 passed, 10 deselected; free used 1,365,
22,876 remaining. Exact displayed JSON reconstructed, matching
UI text length, local SHA256:
`evaluation/results/circleci_m4pro_launch_geometry_manifest.json`
(360 bytes, `17629c1857e0694f771fe2158d325c597fe2f2d2b23b48da7161f12047b91a1d`),
`evaluation/results/circleci_m4pro_launch_geometry.json`
(9,498 bytes, `60806ed505eb4b9babaccc72999794133f10c272269ff5248f885b42e50d5a03`).
[CircleCI #304](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/304/details?useNewPipelines=true).

### Bounded cross-scale geometry verification

Compare only base and edge512 with identical proxy overhead, five
alternating paired trials, at 4K/2,048/1,024 and 131K/1,024/512.
Use existing 3,355,443,200 and 5,806,498,816 byte admission ledgers
respectively, including original reserves and 10M native state cap.
Both routes independently validate whole analog/spike traces, threshold,
restore and canonical final even if the candidate is slower. No
default promotion in this screen. Prior 65K comparison remains
separate; do not infer same-horizon scale scaling from different chunks.

### Measured cross-scale result: CircleCI #310

Apple M4 Pro (Virtual), actual MPS, same checked proxy geometry for each
matched pair, complete competitive FP32 learning:

| Scale (neurons / synapses) | Horizon / chunk | Base edge256 | Edge512 | Throughput gain | Qualification |
| --- | --- | ---: | ---: | ---: | --- |
| 4,096 / 65,536 | 2,048 / 1,024 | 19,350.2747 | 20,513.2914 | +6.0103% | pass (paired +5.9278%, 5/5) |
| 131,072 / 2,097,152 | 1,024 / 512 | 1,269.7894 | 1,321.3120 | +4.0576% | below 5% gate (paired +3.9908%, 5/5) |

Units are full-circuit steps/s, not neuron-only performance. 4K output
8,388,608 spike and 33,554,432 analog positions, 932,523 spikes,
52,392 changed batch edges; 131K output 134,217,728 spike and
536,870,912 analog positions, 14,942,208 spikes, 1,678,500 changed
edges. Both variants at both scales have exact native traces and
canonical final state, independent tiled reference and restore,
zero spike mismatches, exact threshold 1,820 and 58,252 spikes,
respectively. CPU original proof passed at each scale. Preserve
the 131K base because it misses the predeclared gain threshold;
no runtime default change for either scale in the screen.
Free credits 7,124→8,686 (1,562 free used; 21,314 remaining).
Exact displayed JSON reconstruction with matching text length and local SHA256:
`evaluation/results/circleci_m4pro_geometry_scale_manifest.json`
(359 bytes, `759cf96a885e3ac9c7075e59a1d385c3a5ffde63222f51149df72106a2d2d265`),
`evaluation/results/circleci_m4pro_geometry_scale_4k.json`
(6,071 bytes, `047fe76be96926f26279257ebe5de778812b8125eed91be02f81691cb6b46c78`),
`evaluation/results/circleci_m4pro_geometry_scale_131k.json`
(6,106 bytes, `62ff485a1c7ce460e50c78ef50ad3203b0d897f3dedef73061088960cdaaf450`).
Exact-path Git attributes preserve SHA-pinned bytes on Windows.
[CircleCI #310](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/310/details?useNewPipelines=true).

### Conditional identical-bit arrival store

An opt-in packed scalar separate learning kernel keeps the original
arrival multiplication/addition, eligibility, all validity checks and
memory layout. It retains the original FP32 arrival load in a local
register and only writes when the computed arrival bits differ, not
when floating-point values merely compare unequal. This includes signed
zero, which may need a write. Do not skip the decay or assume that
an inactive edge is zero. No shared arrival, fused emission, ring
experiment or paired trace combination; default remains unchanged.
Test pair/reward/competitive, empty/nonempty, zero reward skip on/off,
signed-zero restored state, corrupt packed metadata, independent
reference and exact continuation. Benchmark two full native layouts
under the existing packed-long admission reserve (including second
layout), same checked edge512 geometry for both; 65K, 2,048-step
horizon, 1,024-step chunk. Five alternating matched trials and
independent full reference/threshold/restore on both, even if slower.
A possible write reduction is not a measured bandwidth claim;
actual throughput must improve by at least 5% in both paired median
and throughput with at least 4/5 faster before further adoption.

### Conditional arrival-store result: CircleCI #315

Actual Apple M4 Pro (Virtual) MPS, 65,536 neurons / 1,048,576
synapses, complete competitive FP32 learning 2,048 steps, 1,024
native chunk, identical checked edge512 geometry. Base
3,127.2758 versus conditional 3,114.0492 steps/s (-0.4229%
throughput, -0.6598% paired median, 2/5 faster): **not qualified**.
Both passed exact native full trace/checkpoint, independent tiled
reference and restore, zero mismatched spikes; 134,217,728 spike and
536,870,912 analog positions, 14,920,363 spikes, 839,325 changed
edges, exact threshold 29,126. CPU original proof passed. Preserve
the base, no new default and no bandwidth claim. Free credits
8,686→9,975 (1,289 free used; 20,025 remaining).
Exact displayed JSON reconstruction and local SHA256:
`evaluation/results/circleci_m4pro_conditional_store_manifest.json`
(363 bytes, `b8db985fb8633eb3be96074fcb901bba017f9ff2c09dd83737bd50f95fbc10e7`),
`evaluation/results/circleci_m4pro_conditional_store.json`
(5,916 bytes, `8d196b97d91ccca266b339c415abf52244f421c6aba922f487cb1bb196708555`).
[CircleCI #315](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/315/details?useNewPipelines=true).

### Direct edge512 option and vector analog output

Expose the measured edge512 geometry as an explicit native
`edge_group_size=512` option (default 256, only the verified packed
separate path). This avoids the Python benchmark proxy in a native
execution while retaining grid, arguments and FP32 operations.
The opt-in `vector_output=True` changes only the integrate shader
output from four planar scalar stores to one FP32 float4 per
neuron-step. The public HeterogeneousCircuitTrace fields are tensors
of unchanged shape/dtype and sequence; the explicit vector option
returns strided lane views (last stride 4) rather than materializing
four new contiguous tensors. Default outputs remain contiguous.
PreparedLearningCircuit's public trace contract contains fields but
no mandatory strides; do not assume contiguous views in opt-in mode.
Test reshape, concatenation, per-lane storage offsets, canonical state,
signed bits, pair/reward/competitive, empty/nonempty and skip-zero modes.
Verify direct edge512 matches prior checked proxy's exact outputs.
Compare planar versus interleaved with **direct edge512 both routes**,
unchanged full FP32 spike/analog output, same memory ledger and state cap,
strict native and independent tiled reference/threshold/restore, five
paired runs on 65K/2,048/1,024. No default or memory-bandwidth claim,
and no omission of analog outputs. Preserve the baseline unless both
5% qualification ratios and 4/5 wins hold.

### Vector analog output result: CircleCI #320

Matched direct edge512 on actual M4 Pro (Virtual), 65K neurons,
1,048,576 edges; 2,048 steps, 1,024 native chunk. Planar 3,116.0575
versus vector 3,075.9759 steps/s (-1.2863% throughput; -1.4508%
paired median, 1/5 faster). **Not qualified**, no default promotion.
Both retained full independent/reference and exact native parity and
canonical restore: 134,217,728 spike / 536,870,912 analog positions,
14,920,363 emitted spikes, 839,325 changed edges, threshold 29,126,
zero mismatches. Original CPU proof passed. Free balance 18,736.
Pinned displayed JSON reconstruction:
`evaluation/results/circleci_m4pro_vector_output.json`
(5,976 bytes, `39060acb6e66854a7c9b84ac9370f528c1f4a994b6520b0ec4642ce5c7b6557c`),
`evaluation/results/circleci_m4pro_vector_output_manifest.json`
(359 bytes, `0334a81a94323b64432fa3bfdedabf5c050aebda6b7b76fc3a8f66ef000b97a7`).
[CircleCI #320](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/320/details?useNewPipelines=true).

### Explicit public prepared-learning execution profiles

Use the same prepared circuit trace and checkpoint API:

```python
from core.learning_execution import prepare_learning_circuit

circuit = prepare_learning_circuit(config, profile="metal-measured")
trace = circuit.simulate(current_pA, initial_state=checkpoint, modulator=reward)
```

The default `reference` is unchanged. `metal-packed` selects the
checked scalar planar packed native implementation with edge256.
Explicit `metal-measured` additionally selects edge512 for competitive
learning at 4,096 or 65,536 neurons and exactly 16 edges per neuron
in aggregate, as in validated matched workloads. Other sizes, including
131K, or pair/reward-only modes keep 256. This is a bounded opt-in
policy, not a general speed guarantee or automatic default. Both Metal
profiles require actual precise MPS, FP32, compatible packed layout;
they fail closed, never silently switch to CPU. All analog traces,
canonical state and original numerical checks remain. No vector or
conditional-store candidate is enabled. The native kernel still lives
in the evaluation package and is imported only on explicit selection;
library extraction remains a separate future task.

### Bounded 262K synthetic sparse learning

The existing reference eligibility state guard is 10,000,000 elements.
At 262,144 neurons, delay depth four and 16 edges/neuron, the canonical
state requires 13,893,632 elements and **must remain refused**. Instead
construct a new synthetic eight-edge-average graph (2,097,152 total
synapses); its three edge fields, post trace and spike history require
7,602,176 elements, and two pending rings require 2,097,152. Neither
cap is raised, no real brain graph is pruned, no FP32 state compressed.
The lower average connectivity is intentionally a different workload,
not a claim of equivalent expressiveness to 16 edges/neuron.

Compare 128 and 256 step chunks at a common 512-step horizon, same
packed planar edge256 MPS runtime and generated exact inputs, signed
rewards, independent tiled reference of ALL analog/spike outputs,
exact checkpoint/restore, threshold and actual changed synapses.
Both cases run five alternating matched trials after warmup, using
the same circuit; no automatic promotion for unqualified speed.
A separate conservative resource ledger retains previous reserves
and scale-aware headroom; admission fails before allocating the
workload. CPU proof builds and validates the actual 262K initial
state; actual Metal CI validates smaller 4K density/continuation.
Full finite 262K speed results require a real adequately sized
free M4 run and must not be inferred from passing smaller tests.

### 262K sparse learning result: CircleCI #329

Actual M4 Pro (Virtual), 262,144 neurons / 2,097,152 synthetic edges
(average eight), FP32 complete competitive learning 512 steps.
Matched 128→256 native chunk: 633.8597→888.2031 steps/s
(+40.1261% throughput, +40.3429% paired median, 5/5 faster).
Qualified; 232.84M neuron-steps/s. Both all 134,217,728 spike /
536,870,912 analog positions, 14,942,208 spikes, 1,678,378 changed
edges, 116,508 threshold spikes, zero mismatch, independent complete
state/restore and native exact final checkpoint. CPU 262K canonical
state passed; unchanged 10M cap (7,602,176) and admission ledger
6,915,363,840 bytes. This does not establish an equivalent 16-edge
network or biological fidelity. Free 1,040 credits, 17,696 remaining.
Pinned JSON reconstruction:
`evaluation/results/circleci_m4pro_large_sparse.json`
(5,529 bytes, `3f80463f48e4e61f114aa026757ddaa24bd261294937c746438497d3702e28a4`),
`evaluation/results/circleci_m4pro_large_sparse_manifest.json`
(358 bytes, `7a889653ff100d8f2bf1c92be3d0d84b7e9d89d9370bf1a2427caa39c7a0abf0`).
[CircleCI #329](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/329/details?useNewPipelines=true).

### Larger matched temporal chunks

The significant 128→256 improvement supports testing one longer
matched horizon at the same synthetic graph density. Explicit
`--long-horizon` uses 1,024 steps, 256 versus 512 native chunk;
the previous 512/128/256 experiment and strict decoder are unchanged.
The new report kind is separate. Admission recomputes the full
larger native-trace and bounded drive reserves, retains all state
caps, four reference tiles, topology, static reserve and headroom;
no omitted analog traces, no reduced precision, same reference
comparison/restore and five alternating pairs. No speed claim
before actual admitted MPS measurement. If not qualified retain 256.
After the temporal gain plateaus, use the separate large stage
diagnostic to determine the real computational bottleneck.

### 262K long-horizon result: CircleCI #334

Actual M4 Pro (Virtual), 262,144 neurons / 2,097,152 synthetic edges
(average eight), FP32 complete competitive learning, 1,024 steps.
Matched 256→512 native chunk: 862.2000→1068.0735 steps/s
(+23.8777% throughput, +24.0944% paired median, 5/5 faster).
Qualified; 279.99M neuron-steps/s. Both full 268,435,456 spike /
1,073,741,824 analog positions, 29,884,416 spikes, 1,678,378 changed
edges, threshold 116,508 exact, zero spike mismatch, independent
reference and restore passed. Canonical state remained 7,602,176
elements with the original 10M guard and resource admission
10,002,375,680 bytes. The numerical analog errors remain within
the existing checked tolerance; no claim of biological fidelity.
Pinned JSON reconstructions:
`evaluation/results/circleci_m4pro_large_long.json`
(5,544 bytes, `90838dd36d38cb8bcf0da507da611239d4242650740ab614e0ad120cbd64d65a`),
`evaluation/results/circleci_m4pro_large_long_manifest.json`
(356 bytes, `5d9afe4878cbb8f4a290b513c372bf772e404847820daf3b751d23e5b82e5183`).
[CircleCI #334](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/334/details?useNewPipelines=true).

### Controlled large-circuit stage diagnostic

The larger chunk gained throughput, but its output reserve grows with
horizon. Before further tuning, compare the equal-edge 131K/16 and
262K/8 synthetic structures (2,097,152 edges each): packed planar FP32
edge256, identical competitive learning protocol, independent 128-step
warm and 32-step probe reference, canonical restored checkpoint and
actual changed weights. Both retain the original state and memory guards.
A bounded actual-MPS diagnostic collects separately instrumented stage
intervals (real event capability checked, synchronized wall fallback
explicitly labeled), three repetitions per stage, marker control,
and three uninstrumented probes. The stage probes are not additive
and must not be equated with uninstrumented throughput or biological
performance. Only equal-mode stage ratios are interpretable; no change
to default kernel, precision, or topology.

### Equal-edge stage diagnostic: CircleCI #339

Actual M4 Pro (Virtual), real MPS Event capability passed. Compare
131,072 neurons × average 16 edges with 262,144 × average 8 edges,
both 2,097,152 synthetic edges. Warm128/probe32; three instrumented
runs per single stage and three separate uninstrumented probes.
Independent references, native exact canonical continuation, restored
checkpoint and instrumented output all passed; changed edges
1,678,500 and 1,678,378 respectively. Measured median stage-marker
interval sums (ms per 32-step probe):

| Stage | 131K16 | 262K8 |
| --- | ---: | ---: |
| Integrate neuron state | 2.4183 | 5.3885 |
| Emit / synapse delivery | 9.4772 | 12.9130 |
| Update edge | 9.9042 | 9.6238 |
| Apply budget | 2.4222 | 0.8685 |
| Final post/history | 0.00442 | 0.00413 |

The two separate uninstrumented probe medians were 138.284 and
190.269ms. The intervals are not additive and cannot be divided by
the uninstrumented wall to claim a GPU-stage share. The larger
synthetic graph has the same edge count but different density and
topology; it is not capability-equivalent. Signal delivery is the
largest observed marker interval at 262K; neuron integration
increases 2.23×, while edge update remains close. Prioritize signal
delivery and integration rather than another small update-edge tweak.
Pinned exact visible-text reconstructions:
`evaluation/results/circleci_m4pro_large_stage.json`
(30,910 bytes, `86820619e83af086b5ca470758b95c506fe2dbb47e68da77fb2150cb810615ed`),
`evaluation/results/circleci_m4pro_large_stage_manifest.json`
(357 bytes, `8110db3d713cbbf5519415b2dd945d054ba9ab7fccf62c3142e973045158e035`).
[CircleCI #339](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/339/details?useNewPipelines=true).

### Exact target/group-parallel signal delivery candidate

Opt-in packed Metal experiment, restricted to the four-delay recurrent
scalar FP32 profile. Instead of one serial incoming-edge scan per
target, launch one thread per (delay/polarity group, target), in
group-major order. Two int32 words (eight cumulative uint8 rank
boundaries) per target retain the checked original stable row ordering;
degree above 255 is refused rather than truncated. Each group writes
its own ring cell. Preserve the original serial FP32 sum order within
the group, +0 additions including local gaps, signed-zero behavior,
all pointer/row/group validity checks, and existing failure-only
semantics with a relaxed atomic zero store to the per-neuron validity
buffer. Group metadata is protected by the same native guard.
No new public execution profile or default. The extra metadata and
guard cost 4,194,304 bytes at 262K; conservative total admission
10,006,569,984 bytes. Benchmark same 262K/2.097M synthetic full
competitive 1,024/512 FP32, five alternating paired timings, full
native exact outputs and checkpoints, independent tiled reference,
restore, threshold and actual learned edge checks. Do not promote
or claim performance until actual hardware qualifies.

### Target/group-parallel result: CircleCI #344

Actual M4 Pro (Virtual), 262,144 neurons and 2,097,152 synthetic
edges (mean eight), matched FP32 competitive 1,024/512 learning:
serial 1,069.8920 vs group-parallel 1,002.5379 steps/s (-6.2954%;
paired median -6.3317%, 0/5 faster). NOT qualified; keep the original
serial default and explicitly opt-in experiment only. Both full
268,435,456 spike / 1,073,741,824 analog positions, 29,884,416 spikes,
1,678,378 learned edges, 116,508 exact threshold events, zero spike
mismatch, independent reference/restore and exact native checkpoints
passed. Metadata/guard adds 4,194,304 bytes. Pinned reconstructions:
`evaluation/results/circleci_m4pro_group_parallel.json` (6,136 bytes,
`1cf64da9a3044d0262d27b78373cf5129c2e83a7bef32abd3dd794e36610605d`),
`evaluation/results/circleci_m4pro_group_parallel_manifest.json` (360 bytes,
`ac1dcd21913cb69a9f29e43449fd09d394c47f70b9763e5fbc41952d6b9d9b75`).
[CircleCI #344](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/344/details?useNewPipelines=true).

### Exact repeated intrinsic parameter dictionary

The large-stage diagnosis measured the integration marker interval
increasing 2.23x with twice the neurons at equal edge count. This
candidate reduces repeated intrinsic parameter reads instead of
altering arithmetic. An explicit separate FP32 scalar edge256 mode
constructs exact unique ten-field FP32 rows by their int32 bits, with
index reconstruction validated, finite/size limits, signed zeros
retained, original full table and guard preserved. Only compile-time
intrinsic table stride and per-neuron ID lookup change; all state
equations, FP operations, checkpoints and failure predicates remain.
Tables without reduced representation or above 4,096 unique rows
are refused. In the synthetic workload of five unique parameter rows,
the lookup representation is 1,048,776 bytes vs 10,485,760 original
at 262K, about 90% smaller. The original table remains resident, so
this is representation bytes, not measured physical bandwidth or
total memory savings. Reserve both extra dictionary and guard;
matched actual full 1024/512 reference and timing gate required.
No default change and no biological equivalence claim.

**Actual M4 Pro (Virtual) matched screen** ([CircleCI #349](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/349/details?useNewPipelines=true)):
262,144 neurons, 2,097,152 edges, FP32 competitive 1024/512,
base 1,088.58 versus dictionary 1,159.26 steps/s (+6.49%, 5/5
paired wins), 303.89M neuron-steps/s. Full 268,435,456 spike and
1,073,741,824 analog positions per variant, 0 spike mismatches,
exact native outputs/checkpoint, independent reference parity and
restoration, 116,508 threshold spikes with zero mismatch. Source,
report and manifest pinned in `evaluation/results/circleci_m4pro_intrinsic_dictionary*.json`.
The candidate qualified only in this measured condition, and remains
explicit opt-in; no claim for other scales, activity, or biology.

### Longer matched dictionary learning chunks

The qualifying intrinsic-table path is held fixed for both sides of
the next explicit 2048-step screen, comparing 512 vs 1024 step chunks
on the same 262K/2.097M synthetic degree-eight circuit, FP32 full
competitive learning and original full intrinsic table/guard retained.
The prior 512- and 1024-step non-dictionary report schemas remain
unchanged. New distinct schema records the actual dictionary layout and
reserves both compact table and guard; memory admission is checked
before allocating. Both paths must pass all 536,870,912 spike and
2,147,483,648 analog positions against the independent tiled reference,
threshold, exact final canonical state, restore and signed inputs,
five alternating timing pairs. The actual speed and memory feasibility
of the longer chunk must be measured before qualification. No default promotion.

**Actual M4 Pro (Virtual) matched screen** ([CircleCI #354](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/354/details?useNewPipelines=true)):
262,144 neurons, 2,097,152 synthetic edges, FP32 full competitive
learning, 2048-step horizon, dictionary in both. Chunk 512: 1,080.55
steps/s; chunk 1024: 1,258.34 steps/s (+16.45% throughput, +16.65%
paired median, all five pairs improved), 329.87M neuron-steps/s.
Both independently validate 536,870,912 spike and 2,147,483,648
analog positions, zero spike mismatches, exactly identical canonical
final state and restored continuation, 116,508 threshold spikes.
Conservative required memory was 16,178,496,912 bytes, admission
passed on the measured virtual runner. The measured configuration
qualifies; no inference/general cognition equivalence, no default
promotion and no claim for other hardware. Exact report and source
manifest pinned in `evaluation/results/circleci_m4pro_large_xlong_dictionary*.json`.

### Conditional projection ring store

A targeted opt-in to the already qualified exact intrinsic dictionary
packed scalar edge256 path. In the single-pass ordered emission kernel,
both existing globally-present group flush sites still compute the
same FP32 addition and finite/nonnegative checks. Store only when
the old and new FP32 bit patterns differ; this preserves signed-zero
canonicalization and every validity predicate, including for empty
local groups. No altered weight rule, arithmetic, index encoding,
dispatch, output, guard or checkpoint, no unsafe sparse skips.
The matched screen compares both dictionary paths at the prior
262K/2.097M synthetic 1024/512 FP32 competitive learning condition,
with full exact native comparison, independent tiled reference,
checkpoint restore, threshold, five paired timings and unchanged cap.
Both compact parameter guards are included in the conservative
10,006,570,784-byte preflight. Potential avoided writes are a candidate
for measured speed improvement, not a bandwidth or speed claim;
the longer chunk and conditional store gains are not assumed additive.
No default changes.

**Actual M4 Pro (Virtual) matched screen** ([CircleCI #359](https://app.circleci.com/pipelines/gh/Adeliae135/connectome-brain-agent/359/details?useNewPipelines=true)):
262,144 neurons, 2,097,152 synthetic edges, 1024/512 full FP32
competitive learning, dictionary in both configurations. Original
stores 1,138.05 vs conditional stores 1,134.88 steps/s (-0.28%),
only one of five pairs faster. The candidate is numerically valid
(zero spike mismatches across 268,435,456 spike and 1,073,741,824
analog positions each, exact native outputs and canonical state,
independent reference and restoration, threshold 116,508).
It fails the speed gate: retain original store path. No combined
1024-chunk gain is inferred. Exact raw report and source manifest
pinned in `evaluation/results/circleci_m4pro_conditional_projection_store*.json`.

### Explicit public dictionary learning profile

`core.learning_execution.prepare_learning_circuit(config, profile="metal-dictionary")`
selects the existing checked exact intrinsic dictionary Metal backend
for competitive learning with a recurrent square circuit and supported
FP32 MPS layout. It uses scalar edge256 and original projection stores,
not the slower conditional store. The constructor still checks finite
parameters, exact bit reconstruction, beneficial table representation
and layout/state integrity. Unavailable or unsuitable configurations
fail rather than silently switching to CPU or a lower-precision path.
The default reference and previous packed/measured profiles are unchanged.
Consumers retain the same trace/state/checkpoint API and are responsible
for chunk sizing/memory admission. The measured 1,258.34 steps/s is the
synthetic 262K/2.097M FP32 2048-step/1024-chunk M4 Pro Virtual result,
not a public-API speed measurement or a promise for other circuits.
Actual MPS correctness and checkpoint equivalence are tested separately
through the public entry point.

### Future reusable kernel library

After CUDA and Metal learning kernels stabilize and their exact numerical
contracts are established on real hardware, consider extracting shared
neuron/synapse kernels into an independent library with a versioned backend
interface, feature detection, pinned dependency in Connectome Brain Agent,
cross-backend checkpoint/reference tests, reproducible benchmarks, and
license/attribution review. Do not migrate or create a new repository until
the runtime interface is stable; this is a later architectural direction,
not part of the current performance experiment.
