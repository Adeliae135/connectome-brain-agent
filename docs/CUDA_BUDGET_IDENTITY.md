# Exact CUDA identity-budget learning candidate

**Status:** independent opt-in CPU-verified experiment. No GPU
throughput, identity-hit-rate claim, or default promotion.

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
