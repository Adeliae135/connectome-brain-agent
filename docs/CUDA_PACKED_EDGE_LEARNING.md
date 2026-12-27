# CUDA packed canonical edge metadata for local learning

**Status:** independent opt-in source/CPU host-equivalent proof.
No actual CUDA or PyTorch tensor execution was available locally.
Do not combine with compact indices, phase-wrap, zero-reward,
budget partition, identity budget, or single-pass emission before a
new separately qualified combined candidate. No production default
or existing baseline change.

## Motivation and exact resource scope

The actual #520 Tesla T4 65K/1,048,576-edge profile attributed roughly
35.42% of its instrumented native window to `update_edge`.
The existing generic active noncompact CUDA kernel directly loads
canonical int64 source, target, and delay plus bool inhibitory
metadata per edge update: 25 logical bytes per edge. Existing
CUDA compact indices and the separate #441 Metal source/delay/
polarity packing are different variants; this independent CUDA
experiment does not use either.

For the checked native dimensions n<=1,048,576 and delay
depth<=1,024, encode the canonical source (20 bits), target
(20 bits), delay-1 (10 bits) and inhibitory flag (1 bit) into
one nonnegative int64 word, leaving all upper 13 bits zero.
The local update kernel reads that **one word** in the existing
private int64 delay argument and decodes exactly those fields.
Negative, reserved-bit and decoded range violations reject before
mutation. The original endpoint and delay domain checks, history
addressing, FP32 equations and operation order, rule modes,
weight/eligibility/trace updates and cumulative validity
remain unchanged. The budget kernel still reads original canonical
target and inhibitory metadata. The emitter and all other source
bytes, compiler flags, ABI, per-step dispatch and state cap are
unchanged.

Reuse the private delay tensor and its same-size guard clone,
**not** another retained packed metadata tensor. Construction
checks exact shapes, dtypes and domains of canonical static graph
and original private delay input, exact packed roundtrip of all
four fields, reserved bits, device/dtype/shape, and intact prior
delay guard. The original prepared static graph guard checks
canonical pre/post/weights/is_inhibitory every simulation; its
source is explicitly pinned. Only the candidate's independently
validated replacement delay slot and corresponding guard clone
change; canonical graph tensors, all other private layout guards,
and canonical checkpoint semantics remain unchanged.
No persistent extra metadata bytes is not a claim of less total
memory or module/runtime memory.

Logical local-update metadata width: **25 to 8 bytes** per edge,
a 17-byte (68%) descriptor-width difference before compiler
caching or transactions; for 1,048,576 edges over 1,024 steps,
18,253,611,008 logical byte-width opportunities. This is not actual
hardware traffic, bandwidth, latency, FLOPs, or proven speed.

## Exact source and CPU proof

Based on unchanged main
`b20c9e3d1e28b6145e0bda395a5dcc54a616acf9` sources:

- native_cuda_learning_chunk.py: `230c1a831b5d4b47cf229a6de1998c5031e1eba5`
- native_cuda_dynamic_projection.py: `df753f9e6bfd3d5e6603d36e1eea8bcd553c1bb0`
- native_incoming_circuit.py: `fe49bb4cab64e69d5923f1805d45e8f528f743fd`
- native_cuda_budget_long_benchmark.py: `29e2d81ec827c01a2f20efaf929c83bed31afaa0`
- native_cuda_budget_long_plan.py: `7d4758793108f40f1a9bb249226fd6bc7ce4301a`
- core/execution/prepared_heterogeneous_circuit.py:
  `8445756e0846bda7d20be29759bc52af1ca4f2ed`

Separate extension uses the same generic active noncompact
learning wrapper as the baseline, identical ABI and flags, and
no other optimization. Source proof checks canonical delay has
no independent usage outside the local rule and shape validation.
The expected original source and exact private metadata-byte pins
remain protected; explicit `-text` checkout rules are limited to
those necessary paths.

Executed seeded host C++ proof compiled actual generated original
and packed `update_edge` functions with contraction and fast math
disabled. Candidate host fixture passes null pointers for the three
unused canonical metadata arguments within this kernel (the
native outer ABI continues to validate and pass all canonical
tensors). Results:

- 100,000 randomized scalar 51-bit roundtrips plus 1,024 boundary
  combinations (eight pre indices, eight post indices, eight delays,
  both polarities); invalid scalar field and reserved-word cases
  rejected.
- 1,200 randomized whole-kernel fixtures, 58,450 edge updates,
  175,350 bitwise-equal FP32 arrival/weight/eligibility positions
  plus identical validity. All rule modes, varying depth through
  1,024, signed zeros, prior-invalid and nonfinite fixtures covered.
- 4,800 malformed source/target/delay pairs rejected before
  mutation, plus 3,600 independent packed sign/reserved/decoded
  source cases rejected without mutation.
- Byte-exact surrounding CUDA source, same compiler interface,
  isolation constraints and original canonical/static guard
  verified.

Seven CPU tests passed. Two tests requiring PyTorch (actual CPU
tensor encode and actual CUDA full learning/reference/restore/
valid-but-corrupted metadata rejection) skipped locally. No claim
of actual tensor layout execution or GPU evidence.

```sh
python -m unittest discover -s tests -p 'test_native_cuda_packed_edge_learning*.py'
```

## One future verified-free qualification

Only after independently confirming an **existing free** compatible
NVIDIA CUDA allocation with sufficient time and actual free memory.
No automatic provisioning, retry, paid/shared path or CI GPU
booking. Run all nine dedicated tests without skips on such an
environment, then one selected comparison:

```sh
python -m evaluation.native_cuda_packed_edge_learning_benchmark --deadline-seconds 900 --output packed-edge-t4.json
```

65,536 neurons/1,048,576 edges, 1,024 steps / 512-step chunks,
competitive FP32, both generic active noncompact except for
candidate's packed private metadata. No profile or combined
experiment. Keep original #527 state cap (3,473,408 elements
required, 10,000,000 limit), strict actual-free host and CUDA
reservations (5,876,219,904 / 5,540,675,584 bytes), plus
conservatively reserve 268,435,456 extra free bytes on EACH
for temporary vectorized metadata encoding, roundtrip and guard
construction. Minimum measured available host/CUDA:
6,144,655,360 / 5,809,111,040 bytes. These are reservations, not
observed actual peaks. Keep the independent external hard deadline
as well as the <=900-s in-harness limit.

Use original #527 exact native signed full output/checkpoint parity,
both restores, 64-step chronological independent reference at
unchanged tolerances, threshold, inhibitory immutability,
actual changed-edge learning validation and exact dispatch count.
Record the logical descriptor width in isolation, and compare five
alternating uninstrumented warm timing pairs; require >=5% paired
median and >=4/5 wins. Partial, resource-blocked, failed or
source-mismatched reports never qualify. A positive bounded screen
would still not prove stacked gain, other-scale performance or
default promotion.
