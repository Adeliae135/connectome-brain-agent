# CUDA rewarded budget stable polarity partition

**Status:** isolated opt-in candidate. Actual CUDA and even the
PyTorch-backed layout test remain unrun locally. Seven executed
CPU/host-equivalent tests passed, not a GPU result. Do not promote
defaults or combine with identity-budget, edge-phase, zero-reward
specialization, or single-pass emission.

## Motivation and precise change

The actual T4 #520 instrumented 65K competitive-learning profile
attributed about 24.69% of its native window to `apply_budget`, the
rewarded-only target competition. The original kernel performs two
ordered row traversals:

1. Validate row/target ownership and sum non-inhibitory weights.
2. Use the exact scaling factor, check finite and bounded excitation
   and inhibitory immutability, store weights and sum the result.

The separate #522/#527 exact identity candidate can avoid the entire
second traversal when its factor is exactly +1. This experiment
**does not** use that fast path and does not skip the excitatory
multiply when factor is +1. Instead, it stable-partitions each
guarded budget row into the original-order excitatory prefix and
original-order inhibitory suffix. The first pass still checks
every edge, including the exact original inhibitory finite and
immutability predicates moved from the second traversal. It also
rejects an excitatory row after an inhibitory row. The second
traversal scales **every excitatory** row, with original factor,
FP32 order, bounds, store and result checks; it omits only the
already-checked immutable inhibitory suffix and its redundant
same-value stores.

The prefix order is identical to the original excitatory subsequence.
The original ordered sums start at +0 and add +0 for inhibitory
rows. For valid finite nonnegative weights (including signed zeros
and subnormals) moving those zero terms to the end of the first
sum or omitting them from the second does not change either sum
under the existing FP32 rules. Excitatory scaling is unchanged. The
current inhibitory weight's original bit pattern is retained.
Nonfinite, invalid, malformed and prior-invalid states must
still be rejected; they never commit. No relaxed finite, target,
edge-bound, budget, precision or validity condition.

The alternate layout is not a new graph. A stable sort of canonical
row IDs by (target, polarity) gives a bijection. Vectorized
construction checks original target bounds, pointer, canonical
target-major and within-target row order, exact equality of both
polarity subsequences, target counts and int32 representation before
replacing the candidate's private row tensor. The independently
verified row tensor receives a new private guard clone; all other
layout guards and state remain unchanged. No persistent metadata
tensor or altered dispatch/API signature. Temporary sort and guard
memory is conservatively admitted separately before execution.

The workload assigns inhibitory membership by presynaptic class
(pre-index mod 5); the exact graph inhibitory count, not a guessed
20%, will be recorded. If I of E edges are inhibitory, original
first/second visits E/E become E/(E-I) on every rewarded step.
Over the 128 rewarded steps of the matched 1,024-step workload,
128*I logical second-pass visits are avoided. These are logical
row visits, not measured hardware traffic, latency or speed.

## Source and independent verification

Based on main `d32d374525afc0d0d204d3ac016943aed24d6cfe`, unchanged
CUDA source blobs:

- native_cuda_learning_chunk.py: `230c1a831b5d4b47cf229a6de1998c5031e1eba5`
- native_cuda_dynamic_projection.py: `df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0`
- native_incoming_circuit.py: `fe49bb4cab64e69d5923f1805d45e8f528f743fd`
- native_cuda_budget_long_benchmark.py: `29e2d81ec827c01a2f20efaf929c83bed31afaa0`
- native_cuda_budget_long_plan.py: `7d4758793108f40f1a9bb249226fd6bc7ce4301a`

Original CUDA wrapper/source/ABI and defaults are untouched. Only
the independent native budget function and candidate-private layout
differ; source checks verify all bytes outside the budget kernel,
the original ABI and compiler flags. The independent constructor
does not accept other optimization flags. Explicit per-file
`-text` attributes preserve Git-blob-pinned source on Windows; retain
unrelated existing attributes when rebasing.

The actual generated original and partitioned CUDA budget kernels
were compiled as host C++ with FP contraction and fast math disabled.
The seeded 1,200 graph cases covered empty rows, all excitation,
all inhibition, mixed signs, signed zero, finite subnormal and
scaled weights, positive/negative/signed-zero rewards, invalid
nonfinite and negative states, and prior invalid flags.

- 47,305 target rows and 219,459 edge-weight fixture positions.
  137,428 accepted FP32 weight positions were bitwise equal;
  12,544 prior/invalid flags matched. The rejected-state results
  are not claimed as valid outputs.
- 37,328 identity and 9,977 nonidentity pre-corruption fixture
  factors. Both branches were covered independently of any
  identity shortcut.
- 1,089 corrupt row-index cases rejected before mutation; additional
  corrupt partition order and wrong-target cases rejected.
  Inhibitory weight bits matched even on rejected rows.
- Exactly 219,459 first-pass visits in both variants; 219,459
  original versus 165,396 candidate second-pass visits, 54,063
  inhibitory re-visits avoided. Those proportions are artificial
  fixture results, not measured actual CUDA workload activity or
  bandwidth.

Seven CPU tests passed. Two PyTorch-dependent tests (actual CPU
tensor layout and actual CUDA full learning) were skipped because
the local environment has no PyTorch. Do not claim real PyTorch
layout execution or GPU validation from host tests.

```sh
python -m unittest discover -s tests -p 'test_native_cuda_budget_partition_learning*.py'
```

## One future bounded matched actual-free screen

Only with independently confirmed existing **free** NVIDIA CUDA
resources, adequate remaining memory/time and supported compiler.
No paid/shared fallback, automatic provisioning, blind retry,
or GPU request in CI.

Run all nine dedicated tests before the real screen, requiring no
skips (including actual CPU-tensor layout checks and actual CUDA
reference/restore test). Then select exactly one 65,536
neurons/1,048,576 edges/1,024 steps/512 native chunks competitive
FP32 comparison, generic active baseline vs isolated polarity
partition (identity disabled).

```sh
python -m evaluation.native_cuda_budget_partition_learning_benchmark --deadline-seconds 900 --output budget-partition-t4.json
```

Use the unchanged 10M state-element cap (3,473,408 required),
#527 measured-free reservations (5,876,219,904 host and
5,540,675,584 CUDA bytes), plus an explicitly conservative
additional 268,435,456 free host AND free CUDA bytes for alternate
partition construction (256 bytes per edge), giving minimum
6,144,655,360 and 5,809,111,040 measured available bytes respectively.
These are reservations, not actual peaks; missing or insufficient
memory rejects without relaxing the original gate. The in-harness
deadline is <=900 s; an independent hard timeout is also needed.

Retain the original deterministic drive/reward schedule and
threshold, native dispatch accounting, unchanged exact signed
trace/checkpoint comparison and both restores, one chronological
64-step tiled independent reference, inhibitory immutability and
actual changed-edge count. Record exact canonical inhibitory and
excitatory counts separately from timing. Five alternating warm
uninstrumented matched pairs require >=5% paired median and >=4/5
wins. Blocked, incomplete or failing reports never qualify. Even
a qualifying bounded result would not prove the combined effect
of other unvalidated candidates or warrant a default change.
