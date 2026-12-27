# CUDA full-learning single-pass dynamic projection

**Status:** independent opt-in implementation with CPU host-equivalent
regression, source checks and a qualifying **actual free Tesla T4** measurement.
The candidate remains opt-in; no default promotion is performed.
**Do not stack this experiment with budget identity or other projection
specializations.** The validated #522/#527 source paths remain byte-identical.

## Source and prior evidence

Based on main `de278dfef81711be1d571b42aade9f3db267d06f` (#532), with
the same checked CUDA source blobs at #531, #534 and #527:

- `native_cuda_learning_chunk.py`: `230c1a831b5d4b47cf229a6de1998c5031e1eba5`
- `native_cuda_dynamic_projection.py`: `df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0`
- `native_incoming_circuit.py`: `fe49bb4cab64e69d5923f1805d45e8f528f743fd`
- `native_cuda_budget_long_benchmark.py`: `29e2d81ec827c01a2f20efaf929c83bed31afaa0`
- `native_cuda_budget_long_plan.py`: `7d4758793108f40f1a9bb249226fd6bc7ce4301a`

Changing the original learning wrapper just to add a new flag would
invalidate source pins used by previous validated experiments. Instead,
a distinct subclass runs the unchanged generic-active constructor, then
replaces only its own compiled module with the new single-pass extension.
The CUDA ABI, flags, layouts, table guards, checkpoint state and native
dispatch path remain those of the original. There is no stackable option
and no existing-source edit. The compiled C++/CUDA inputs were checked
against the original active builder and differ only in the emission
kernel and extension name.

#520's actual 65K T4 profile attributed 34.4086% of the profiled native
window to emission. #521's four-delay addressing specialization was
not qualified (+0.15%). The separate #522 budget identity candidate
qualified at 65K/256/128 (+5.98% median throughput); its longer #527
65K/1024/512 result measured 1,172.58 vs 1,114.53 steps/s (+5.208%
median throughput, +5.021% paired median, 5/5 faster). A subsequent
independent 131K/512/256 budget identity run measured 455.90 vs 414.13
steps/s (+10.086% median throughput, +10.492% paired median, 5/5 faster).
These prior results are **budget-stage** measurements, distinct from
the actual single-pass emission result below. In particular, the 65K long-screen paired
margin was only 0.021 percentage points over its gate. Do not infer
combined gains or change defaults. Earlier unqualified Metal
register-bin and group-parallel candidates must not be repeated here.

## Concrete change and arithmetic audit

The existing ordered target-owned SELL emitter uses an outer loop
over delay and polarity groups and an inner loop over edges. It reads
the next live key again at each preceding group boundary, including
locally empty groups. A nonempty valid sorted row with m edges and final
local group g causes m+g logical key reads; empty rows perform zero.
The new cursor reads every live key once and keeps the key while
flushing earlier groups, then finishes all remaining globally-present
groups after its last edge.

The scalar FP32 addition order is unchanged within each group.
Every globally-present group updates its ring position exactly once,
including local gaps with +0. The signed-zero behavior, wide
pointer/end checks, bounds, group monotonicity, source and row
validity, inactive-source learned-weight skip, nonnegative/finite
sum/ring checks and cumulative validity are preserved. No additional
metadata, state, allocation, dispatch, narrower address, reordered
reduction or learning rule is introduced. The original outer
checkpoint/state validation is authoritative. Invalid state does
not commit or qualify.

## CPU verification and interpretation

Actual before/after generated emission functions compiled as host C++
with floating-point contraction disabled. The seeded 1,000-case
randomized regression covered ragged/partial warps, empty targets,
delay depths 1/2/4/7, signed zeros and rounding-sensitive weights:

- 58,700 targets and 425,100 bitwise-identical pending-ring values.
- 58,700 overflowing degree fixtures rejected; corrupt row indices
  rejected; nine additional adversarial inactive/group/nonfinite/prior
  invalid flag cases gated correctly.
- Host fixture logical key reads: 801,047 nested versus 556,647
  single-pass, 244,400 fewer (30.51%). The independent per-row count
  matched every fixture.

Seven CPU tests executed and passed; one genuine CUDA correctness
test skipped locally. The same CPU coverage and counts were reproduced
after restoring the exact five experimental source blobs:

- Benchmark: `c7499415e15db3736e82d7a361690f0cafb6d055`
- Builder: `6bdf07181d4aec96247b28dd8e683baef9f087ba`
- Circuit: `b5c28149a7fb48be285314ca2b7bc837dcef5330`
- Evidence plan: `2b6de744106abbe87ff32987a3b9ba69cc8fbd2f`
- Projection transformation: `1dc9885d28dba4fd0b2588c65893159083b58c04`

These logical source reads are not hardware memory transactions or
throughput. CUDA compiler caching or additional control divergence
may alter performance; the actual matched-condition result is reported separately below.

```sh
python -m unittest discover -s tests -p 'test_native_cuda_single_pass_learning_*.py'
```

## Actual single bounded Tesla T4 measurement

Measured source commit `6de5af867758fd8b578c420a4c4796f957f18a55`,
tree `631473336e19d1a09a55ba337da8f9e91b3b5db3`. The frozen
capture manifest records all 12 measured executable/test Git blob IDs,
including the five unchanged pre-existing CUDA sources. All five older
sources are identical on integration base
`b20c9e3d1e28b6145e0bda395a5dcc54a616acf9`; the seven candidate
source/test files are added with their measured bytes intact. The
integration diff introduced no modifications to pre-existing core or
evaluation implementation code. No budget-identity variant was stacked.

| Native variant | Median elapsed (s) | Steps/s |
|---|---:|---:|
| Generic active baseline | 0.99125712 | 1,033.03167 |
| Isolated single-pass emitter | 0.933349718 | 1,097.12360 |

Both runs use the same Tesla T4, full competitive FP32 65,536 neurons /
1,048,576 edges / 1,024 steps / 512-step native chunks. The median
throughput and paired-median gains are both **6.2043%**, 4/5 candidate
wins, exceeding the original +5% paired and four-win qualification.
One pair was slower; no universal speedup is implied. The timing
is warm, synchronized, full native learning (not fixed-weight inference),
with prebuilt matching input and all original validity checks.

Both native paths exactly match signed outputs and canonical checkpoints,
and both restored continuations agree; the chronological independent
reference matches every 67,108,864 spike position (zero mismatches),
with 268,435,456 analog positions checked at the unchanged tolerance.
The threshold case produced 29,126 spikes and zero mismatch/voltage error;
full trajectories produced 7,471,104 spikes and 839,325 changed edges.
The strict memory gate retained the 10M state limit; measured available
host memory was 11,215,200,256 B and free CUDA memory 15,527,116,800 B
against unchanged 5,876,219,904 B and 5,540,675,584 B requirements.
The logical key reads per step were 1,476,148 vs 1,048,576
(427,572 fewer, 28.97%); this is not measured physical bandwidth.

The independently reviewed capture used PyTorch 2.14.1+cu130, CUDA 13.0
and a Tesla T4. The original three plan tests and five projection tests
(including genuine CUDA, without skips) completed, the memory preflight,
bounded run and original report gates all exited 0. The allocation
was free and externally stopped; raw metadata/log hashes are evidence
of the observed run, not a provider-signed attestation.

Raw report: [actual T4 JSON](../evaluation/results/native_cuda_single_pass_learning_long_t4_qc.json)
(4,903 bytes, SHA-256 `9199d90685a8382ed3abc9974aa6e427e5766f6e926b5de649047ac1002eb3bc`).
Original [capture manifest](../evaluation/results/native_cuda_single_pass_learning_long_t4_provenance.json)
(3,300 bytes, SHA-256 `25c4b4ed20c286be4e6e12c668a04a53460536a4c86a131a8df149d10ff48dcd`).
The mandatory CPU archive regression checks both exact byte hashes, all
12 pinned source/test bytes, original strict report validator, real T4
metadata, early admission, completed prerequisites, thresholds, exact/
reference/restore status, and qualified five-pair timings. Existing
Windows/Linux/macOS architecture CI runs the regression without
requiring a GPU. No rerun or fresh accelerator is needed to check the
archived result. The exact source/JSON paths are marked `-text` so
automatic Windows CRLF conversion cannot invalidate their byte pins.

## Reproduction contract (only if independently approved)

Only when an already independently confirmed **free** NVIDIA CUDA
allocation has adequate time and memory, with compatible build tools.
Do not automatically provision, repeat, or use a paid/shared fallback.
Run the dedicated actual-CUDA correctness tests (no skip on hardware),
then one selected benchmark with an independent external hard timeout.

```sh
python -m unittest discover -s tests -p 'test_native_cuda_single_pass_learning_projection.py'
python -m evaluation.native_cuda_single_pass_learning_benchmark --output learned-single-pass-t4.json
```

The only benchmark condition is **65,536 neurons, 1,048,576 edges,
1,024 steps / 512-step chunks**, competitive FP32, matching the measured
#527 horizon. Both arms use the generic active CUDA path without budget
identity; the candidate changes only emission. There is no shorter
or larger fallback in this harness. Source blobs, drive/reward schedule,
original 10M state cap, and #527's strict actual-free host/CUDA memory
reservations remain unchanged. The deadline defaults to 900 s and
may only be lowered (60-900 s). Native/compiler calls also require
an independent hard external timeout.

Use two-native signed exact comparison in 64-step tiles, both checkpoint
restores, one chronological independent reference path at unchanged
tolerances, and original threshold, learning and native dispatch checks.
The logical graph-derived count verifies final SELL group positions
against canonical edges outside timing. Five alternating uninstrumented
warm pairs must meet the predeclared >=5% paired median and >=4/5 wins.
Partial, failed, blocked or unexpected-source reports cannot qualify.
No default promotion or extrapolation to other scales, hardware or
models follows a qualifying bounded result.

The separate 131K/512/256 #527 identity screen was also measured
successfully; neither that result nor this single-pass result should
be repeated solely to accumulate samples. A future combined emitter and budget candidate would
require a separate isolated source, predeclared gates, and actual
hardware qualification. Never pool independent timing pairs.
