# Isolated CUDA zero-reward edge specialization

**Status:** opt-in source/host-equivalent verified experiment. Actual
CUDA correctness and throughput are unmeasured. No default, existing
runtime change, or composition with edge-phase, single-pass emission,
budget identity, compact indices, or four-delay projection.

## Motivation and scope

The actual #520 T4 65K/1.05M competitive learning profile attributed
about 35.42% of its native window to `update_edge` over 32 steps.
That instrumented condition is not a speed measurement of this
candidate. On the existing matched 1,024-step competitive workload
one of every eight steps carries a nonzero reward: mode 1 occurs on
896 steps, mode 2 on 128. The original dynamic kernel correctly
branches on mode. Mode 1 already ignores weight and budget updates,
but the same CUDA kernel contains the code and parameters for all
three modes.

Separate the common mode-1 path into its own native kernel with
the exact same operations and only the arguments that mode reads.
This might reduce register pressure or uniform control overhead.
Because the original mode branches are uniform and already avoid
weight reads/writes in mode 1, **do not claim eliminated actual
memory transfers or arithmetic**. Compiler simplification may
already be sufficient, or the additional compiled kernel can
regress. No real hardware instruction/register/occupancy or speed
measurements have been made.

The existing generic `update_edge` function is retained **byte for
byte** for both mode 0 (non-reward local rule) and mode 2 (rewarded
three-factor). Only the already checked host mode `==1` dispatch
uses the specialized function. The surrounding one-edge-kernel
per nonempty step and launch-check accounting remain identical.
The internal kernel omits unused `weights`, `original`, `reward`
and dynamic `mode` arguments; no extra allocation or new external
extension ABI is introduced. All valid edge-domain checks and FP32
order in the mode-1 path stay literal, including arrival update,
finite delta, inhibitory `+0` eligibility, existing cumulative
validity and the inherited prior checked weight/budget state.

At 65K/1,048,576 edges/1,024 steps, the existing schedule selects
896 zero-reward steps (939,524,096 logical edge-update opportunities).
This is a schedule count only. No branches, launches, arithmetic,
learning semantics, or checkpoints are skipped. Do not interpret
it as measured physical work avoided.

## Exact independent source

Based on original CUDA source still present on main
`d32d374525afc0d0d204d3ac016943aed24d6cfe`:

- native_cuda_learning_chunk.py: `230c1a831b5d4b47cf229a6de1998c5031e1eba5`
- native_cuda_dynamic_projection.py: `df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0`
- native_incoming_circuit.py: `fe49bb4cab64e69d5923f1805d45e8f528f743fd`
- native_cuda_budget_long_benchmark.py: `29e2d81ec827c01a2f20efaf929c83bed31afaa0`
- native_cuda_budget_long_plan.py: `7d4758793108f40f1a9bb249226fd6bc7ce4301a`

The independent builder creates its own extension using the
unchanged active path's flags, ABI, and validated layout. No other
prototype is enabled. The original wrapper is untouched, preserving
earlier #522/#527 source pins. Explicit checkout `-text` paths keep
the actual source bytes fixed across platforms.

## Executed CPU verification

Mechanical host compilation used the actual generated original
edge function and specialized branch, with FP32 contraction and
fast math disabled. 1,200 seeded batches yielded 58,450 zero-reward
edge cases and 175,350 bitwise-equal FP32 positions (arrival,
weight, eligibility) plus exact cumulative validity. 4,800 corrupt
endpoint/delay cases were rejected before mutating either state.
Fixtures exercise zero/negative-zero reward, signed zeros, prior
invalid flags, inherited inhibitory weights, nonfinite traces and
eligibility, and ring sizes 1/2/3/4/7/16/33/97/1024.

Source checks compare the full generic original function,
exact remaining mode-1 FP32 expressions and guards, unused-argument
absence, retained single edge launch + check, and explicit mode-1
host selection. Refuse experimental stacking, source drift,
failed or partial evidence and malformed timing summaries.
Seven CPU tests passed and the genuine actual-CUDA test skipped
locally. No GPU was booked.

```sh
python -m unittest discover -s tests -p 'test_native_cuda_zero_reward_learning*.py'
```

## Future one-screen actual-free qualification

Only after independently confirming an existing free compatible
NVIDIA CUDA runtime with adequate available time and memory, and
with no paid/shared fallback or automatic retries:

```sh
python -m unittest discover -s tests -p 'test_native_cuda_zero_reward_learning*.py'
python -m evaluation.native_cuda_zero_reward_learning_benchmark --deadline-seconds 900 --output zero-reward-edge-t4.json
```

Require all eight tests to execute successfully on a CUDA runtime
(three CPU report tests, four host/source/isolation checks, one
actual-CUDA reference/restore regression). Then choose exactly
one 65,536 neuron/1,048,576 edge/1,024 step/512-native-chunk
competitive FP32 benchmark, generic-active noncompact baseline
versus the isolated zero-reward variant. No profile and no
identity, emitter, phase, compact-index or other stacking. Use the
same #527 10M state cap (3,473,408 elements), strict measured actual
free host/CUDA memory gate (5,876,219,904/5,540,675,584 bytes),
independent external hard deadline in addition to the in-harness
900 seconds, full signed native parity, both independent restores,
one chronological 64-step-tiled reference, unchanged tolerances,
inhibitory and checkpoint checks, and actual dispatch accounting.

Five alternating warm, uninstrumented matched timing pairs;
require at least 5% paired median improvement and four of five
faster. Missing, partial, failed, source-shifted or resource-blocked
runs cannot qualify. Even passing this bounded comparison cannot
promote defaults or infer gain after combining experiments.
