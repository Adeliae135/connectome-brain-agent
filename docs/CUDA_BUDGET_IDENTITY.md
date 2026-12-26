# Exact CUDA identity-budget learning candidate

**Status:** independent opt-in actual Tesla T4 screen qualified.
Exact accuracy and diagnostic replay passed; default remains unchanged.

## Actual measured motivation

The #520 Tesla T4 CUPTI profile on 65,536 neurons, 1,048,576 synapses
and 32 FP32 competitive-learning steps (three validated 132-kernel
captures) measured a median native stream window of 29,345.288 us.
Median stage fractions were 35.423% edge update, 34.4086% emission,
**24.6868% application of the competitive budget**, 4.118% integration,
0.806% history and approximately 0.56% inter-kernel gaps. Those are
profiled native-stage fractions, not end-to-end wall time.

The existing CUDA budget kernel performs an ordered per-target
reduction, computes a scale factor, and **always** traverses its incoming
edges again, including all identity multiplications, writes and the
second ordered sum. The related #445 Metal experiment independently
qualified at 65K full learning over 256 steps/128-step chunks:
371.0816 to 398.8472 steps/s, +7.48% median throughput, +5.04% paired
median and 4/5 wins. That hardware result supports investigation but
is not a CUDA speed prediction.

## Exact fast path

The opt-in CUDA kernel retains the entire original first traversal
and its pointer, row, target ownership and finite checks. It checks
unscaled weights there (including inhibitory original identity and
bounds). When the actual computed FP32 factor equals **exactly +1.0**,
the original second sum and product are bit identical for finite
values, including signed zero and subnormals. Use the validated total
in the same final budget-tolerance comparison and preserve the
cumulative per-target validity flag. Omit only the redundant second
traversal and identity writes. For every nonidentity factor, retain
the original scaling loop unchanged and do **not** apply the
identity-only unscaled bounds to that path. Invalid data still fails;
any intermediate invalid-weight writes are not externally committed.
No new checkpoint fields, metadata arrays, reordering, learning-rule
changes, precision reduction, tolerance relaxation or dispatch removal.

The constructor accepts only active, noncompact native full
competitive learning. The separate extension name and fail-closed
source anchors prevent silent reuse of a mismatched binary. Rebased on exact #521 native wrapper blob
`a8303371ae4f4316e54930de69b80bc1db1d309c`. #521's four-delay
projection measured 763.557 to 764.693 steps/s (+0.15%, 4/5 wins)
at 65K/256/128, exact parity but below its 5% threshold. Retain that
option with unchanged defaults. The new budget screen explicitly
uses generic active emission, and both constructor and builder
refuse stacking budget and four-delay experiments.

## Separate untimed identity fraction diagnostic

The optional diagnostic compiles a third separate extension, never
used for a reported timing interval. For each budget application it
writes a single byte per target indicating whether the computed
factor is actually +1 (1), scaled (2), or absent (0). Maximum 32 steps
per diagnostic chunk and explicit host/device memory checks.
The diagnostic rejects missing or unknown counts against the
independently computed reward schedule, neuron count and total edge
count. The degree-weighted count reports logical edge visits avoided
by the identity fast path, not physical memory bandwidth. Report both
identity-target fraction (identity target applications divided by
all budgeted target applications) and identity-edge fraction
(all edges owned by identity targets divided by all budgeted edges).
There may be empty targets, correlated factors in warps or
nonidentity-heavy conditions. Do not assume either hit rate from
initial budget, CPU fixtures or previous Metal measurements.

The separate diagnostic replays the entire matched horizon in eight
32-step chunks against the existing uninstrumented baseline.
Compare all full signed FP32/spike outputs, canonical checkpoint and
restored continuation exactly. It does not alter budget arithmetic or
add synchronization inside the kernel. It cannot supply a speed
measurement.

## Validation and allowed resource scope

Host-equivalent C++ tests mechanically compiled the original,
candidate and instrumented stage with FP contraction disabled in
1,000 randomized trials (64,000 target applications). Coverage:
34,587 identity and 29,413 nonidentity fixture factors, 45,920 valid
and 18,080 rejected applications, 56,024 identical negative-zero
weights. Includes malformed rows, prior invalid flags, nonfinite,
negative, out-of-bound/unscaled, inhibitory, exact identity and
scaled cases. **These artificial fixture proportions are not the
actual network's identity fraction.**

Only run the following on an already-confirmed free NVIDIA CUDA
environment; no automatic dispatch, paid fallback or allocation.
The command builds the existing base and separate candidate
extensions. The optional profile requires one additional distinct
compilation, so include it only if the verified resource supports it.

```sh
python -m evaluation.native_cuda_budget_identity_benchmark --output identity-budget-t4.json
# Optionally include the additional untimed diagnostic in ONE selected run:
python -m evaluation.native_cuda_budget_identity_benchmark --profile --output identity-budget-profile-t4.json
```

One matched 65K/1.05M 256-step/128-step-chunk full competitive FP32
screen: unchanged conservative memory admission plus second-layout
reserve, independent full reference for both paths, threshold checks,
all four analog channels/spikes and signed checkpoint exactly matched,
restored continuation, identical launch counts and five alternating
warm timing samples. A ≥5% paired median gain and at least 4/5 faster
pairs qualify this bounded experiment only. Neither timing nor
diagnostic proves a longer-horizon or other-hardware default.

## Actual result (free Tesla T4, 2026-12-26)

Exact tested head `1c9e17882e09e722e31d9ef6e32b4698cab028a6`, tree
`e8826020887d24cbe068b974cdd88511a25731b7`, native wrapper blob
`230c1a831b5d4b47cf229a6de1998c5031e1eba5`, PyTorch 2.14.1+cu130,
CUDA 13.0. All five dedicated tests ran and passed (200.764 seconds,
no skips). The exact 9,733-byte raw report is
`evaluation/results/native_cuda_budget_identity_t4_qc.json` (SHA256
`1a125c2b908ea50dae83c1cfec5b7a1e76cc64793ef5004d22f8007ce616b98b`).

| 65,536 neurons / 1,048,576 edges, 256/128 full learning | steps/s |
| --- | ---: |
| Generic active baseline | 762.378 |
| Exact identity-budget candidate | 808.003 |

Median throughput increased 5.98%; paired median gain was 5.65% and
all five pairs were faster. This qualifies the specified bounded
experiment, not a general default or a cross-horizon speed claim.
The native compared 16,777,216 spike positions and 67,108,864 analog
positions with exact output and checkpoint, including signed values
and restored continuation; independent reference emitted 1,878,699
spikes and 839,325 changed edges for both methods, zero spike mismatch.
Both threshold tests returned 29,126 spikes with zero mismatch.

The separate untimed diagnostic observed 32 budget applications.
Of 2,097,152 target applications, 1,725,736 (82.2895%) were exactly
+1. Of 33,554,432 logical second-pass edge visits, 26,935,111
(80.2729%) belonged to identity targets and could be omitted.
The remaining 6,619,321 logical edge visits must retain original
scaling. These are logical visits, not a physical bandwidth or
whole-model compute-reduction measurement. Identity fractions vary
by reward and step, including substantial late scaling; do not
extrapolate to other horizons. Diagnostic full-output and restored
checkpoint replay was bitwise exact and excluded from timing.
Retain existing default; evaluate larger/longer workloads before any
promotion.
