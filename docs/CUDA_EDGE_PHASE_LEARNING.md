# Isolated CUDA edge phase wrap for full local learning

**Status: opt-in CPU-verified candidate; no actual CUDA timing and no
default or production changes.** This is unrelated to budget identity
or the pending single-pass emission experiment. Do not compose them
before separate validation and a newly predeclared combined benchmark.

## Motivation and exact source

The actual native #520 Tesla T4 attribution at 65,536 neurons and
1,048,576 edges profiled 32 steps of full competitive learning.
Median stage fractions were about 35.42% for `update_edge`, 34.41%
for emission, and 24.69% for budget. Those stage fractions came from
an instrumented screen, not this candidate's latency. The prior
address-specialized emitter (#521) did not qualify and is not repeated.
Existing #522/#527 identity-budget and isolated single-pass emitter
sources are not combined with or edited by this candidate. #446
previously explored shared cyclic slots on **Metal**; it is not a CUDA
edge-update result. No CUDA edge-phase ablation was found in inspected
PR history.

The exact main source at `f3734e103cba0e71e4047dbbb5cdfd5043b2485b`
retains the following Git blobs:

| Unchanged source | Git blob |
| --- | --- |
| native_cuda_learning_chunk.py | 230c1a831b5d4b47cf229a6de1998c5031e1eba5 |
| native_cuda_dynamic_projection.py | df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0 |
| native_incoming_circuit.py | fe49bb4cab64e69d5923f1805d45e8f528f743fd |
| native_cuda_budget_long_benchmark.py | 29e2d81ec827c01a2f20efaf929c83bed31afaa0 |
| native_cuda_budget_long_plan.py | 7d4758793108f40f1a9bb249226fd6bc7ce4301a |

The five new evaluation files are pinned independently. The isolated
constructor fixes the generic active, noncompact, unprofiled,
non-budget-identity baseline options and replaces only its own
compiled native module. No baseline file, default, tensor layout,
extension ABI, learning schedule, learning arithmetic, or existing
validity/checkpoint guard is modified. The new internal CUDA kernel
parameter is the checked host phase, not a new externally supplied
tensor or API argument.

## Exact integer transformation

The original `update_edge` first validates pre/post indices and edge
delay dl, then computes `(s.start+t+s.d-dl)%s.d` for each edge. For
validated d in [1,1024], delay dl in [1,d], start in [0,d), and
step in [0,1,000,000), the host already computes phase
`(start+step)%d` when constructing the current emission shape.
Pass exactly that phase to the edge kernel. After the original
endpoint and delay checks, compute:

```cpp
int64_t slot=phase-dl;
if(slot<0)slot+=d;
```

The temporary lies in [-d,d-2]. At most one wrap gives exactly the
old nonnegative modulo result. All event loads, FP32 multiplications,
additions, subtracts, eligibility and weight updates, clipping, and
validity checks occur in the same order. No mode, zero handling,
precision, compiler flag or launch count is changed.

At 65K/1,048,576 edges and 1,024 steps, there are 1,073,741,824
source-level delay-modulo opportunities in the original edge path.
The candidate removes this expression from that path (not from the
rest of the circuit). This is **not** measured instructions, GPU
traffic, latency or guaranteed gain. The compiler may already
optimize some arithmetic or the new parameter can alter scheduling.

## Executed CPU verification

The tests read the actual pinned native CUDA source and compile the
generated original and transformed `update_edge` functions as host
C++ with FP contraction and fast-math disabled. The fixtures cover
all small phase/delay domains, every delay at selected phases for
all depths 1..1024, maximum legal step values, modes 0/1/2, zero and
nonzero/negative rewards, signed zeros, invalid/nonfinite state
and inhibitory weights.

- 3,157,072 exact bounded integer ring arithmetic cases.
- 58,450 edge updates across 1,200 randomized whole-kernel fixtures;
  175,350 bitwise-identical FP32 arrival/weight/eligibility positions
  and matching validity flags.
- 4,800 malformed endpoint/delay cases rejected before mutation.
- Actual generated baseline vs candidate source differs only in the
  checked internal kernel parameter, slot expression and passing
  the existing host phase. Other CUDA/C++ bytes, ABI and compiler
  options are identical. Tests also refuse stacking, source anchor
  changes and forged/partial benchmark reports.

Seven CPU tests passed; the dedicated actual-CUDA regression was
skipped (no GPU allocated).

```sh
python -m unittest discover -s tests -p 'test_native_cuda_edge_phase_learning*.py'
```

The byte pins must remain exact on all checkouts. Explicit source
paths have `-text` attributes; retain existing unrelated rules and
apply only any missing exact paths when rebasing onto a newer main.

## One future actual-free qualification

Only on an independently confirmed existing **free** NVIDIA CUDA
allocation and compatible compiler, with enough remaining runtime:
run the dedicated actual-CUDA correctness/restore regression with no
skips (plus three CPU gate tests), then choose one fixed comparison
using an independent external hard timeout.

```sh
python -m unittest discover -s tests -p 'test_native_cuda_edge_phase_learning*.py'
python -m evaluation.native_cuda_edge_phase_learning_benchmark --deadline-seconds 900 --output edge-phase-t4.json
```

Generic active baseline versus isolated edge-phase, **65,536
neurons/1,048,576 edges/1,024 steps/512-native-chunk** full
competitive FP32, no identity/other emitter or ABI composition.
Reuse #527's exact two-native trace and signed checkpoint comparison,
both independent restores, one tiled chronological reference at
64-step tiles, original threshold, inhibitory invariance and learned
edge activity, original state cap (3,473,408 required, 10,000,000
limit), measured free host/CUDA admission (5,876,219,904 and
5,540,675,584 required bytes), and exact dispatch accounting.
Retain 5 alternating warm timing samples and require at least 5%
paired median improvement and 4/5 faster; median throughput is
reported separately. A 900-s maximum in-harness budget plus bounded
external timeout is required. No provision, retry or paid fallback
is automatic. Blocked and partial reports do not qualify.

Even a positive bounded result only establishes the measured condition,
not a production default, gains combined with the pending emitter or
identity budget, other hardware or larger model scales.
