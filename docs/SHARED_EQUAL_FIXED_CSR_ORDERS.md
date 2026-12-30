# Exact duplicate CSR order sharing: fixed CPU candidate

**Status:** opt-in, bounded evaluation-only experimental wrapper. Design and
fabricated unit controls only until actual tiny CPU Torch correctness tests
and independent review pass. No default engine modification, runtime promotion,
new benchmark, biological data or measured RAM/throughput claim.

## Current pinned evidence and nonduplication

Current main reads of `core/execution/prepared_heterogeneous_circuit.py`
(blob `8445756e0846bda7d20be29759bc52af1ca4f2ed`), inventory
`4c5296d11cbfda19066c5764eb42d4608bd0bf4c`, configuration and connectivity
remain the same as exact #633 sources. The candidate pins 35 source files
from that verified complete project import closure, excluding the unrelated
scaling entry point. No installed-environment attestation.

#633 actual named virtual storage baseline is 79E+72N+40 bytes
(+64N for its batch-two delay-two checkpoint); 3/3 comparisons exact.
Four original groups contribute one 8E-byte int64 CSR **order** vector
subtotal and 32(N+1)-byte int64 pointer subtotal; graph indices 16E,
full endpoint guard copies 16E, group row/pre/post IDs 24E, independent
weight/flag/sign/parameter/decay categories remain unchanged.
#633's whole-process RSS is not any of these tensor sums. Its one shot
is consumed, do not run it again.

Historical #401 compact int32 global projection and #587 learning-only
unused pre/weight-copy removal were separately evaluated; #588 narrowed
private endpoint guards and was separately screened. None are reused,
stacked or repeated. #460 changes Metal target-local metadata, not this
ordinary CPU group-local order representation. Read-only GitHub PR
searches for CSR pointer, deduplication, sharing and group index storage
returned those distinct items, not a duplicate fixed CPU order-sharing PR.
This is also not the proposed affine FP32 weight view: weight copies and
all original logical values remain unchanged.

## New representation

Original stable group rows are indexed by
`order = torch.argsort(graph.pre_indices[rows].cpu(), stable=True)`.
Pointers are prefix counts and remain original separate objects.
`_active_group_rows` reads order/ptr and sorts selected group-local row
IDs; it never writes order. If two complete int64 local order permutations
have exactly equal values and length, they can use the **same** retained
tensor object. This neither mixes their row IDs (separate original groups)
nor their source counts (separate original pointers). Sharing is conditional
and exact, not a truncated digest or approximate data representation.
The group tuple is six elements; weight is slot 5 and unchanged.

The exact-original engine is privately constructed first. Restrict CPU
FP32 eager fixed active_csr to N<=4096, E<=65536, at most 32 groups,
max delay<=16; wrapper simulation max 64 steps and four batch rows.
Verify original complete graph guard including sign-bit copy, true full
stable group coverage, canonical pre/post and exact FP32 weight/sign
values, each CSR order with independent Python stable sorting, and each
pointer using independent prefix counts. Shape, type, contiguity, offset,
storage extent are checked. Removed order arrays must have independent
nonoverlapping backing compared with every named retained tensor,
including all graph and sign guards. Choose the first exactly equal
order per group and replace only this private new engine's outgoing
order references; leave pointers untouched. No external/caller-owned
engine or graph mutation. No-gain and malformed cases refuse instead of
silently falling back.

Only surviving tensor references and exact metadata bindings are retained.
Weak references require eliminated tensor objects no longer held.
Compare actual original/after named inventory before returning the new
candidate: total union and same-name order backing must fall by exactly
the predicted amount; all logical bytes, slots, cross-name overlap and
other labels invariant. This checks actual virtual retention if/when
the candidate is run, not system memory reclamation.

Before and after each ordinary public `simulate` or `inventory`, verify
full original graph guard, exact rows/weights/sign/order/pointer values,
and every named tensor object/storage descriptor binding. A private
equal-value storage rebind therefore refuses even if original graph
value/sign equality would hold. A mutated shared order is rejected instead
of silently affecting multiple groups. Never remove or narrow any
graph guard; original checkpoint validation and arithmetic/replay run
unchanged. A postcheck failure does not return a result. Concurrent
private mutation, direct access to underlying private engine internals,
other modes/classes, training and compiled/GPU execution are unsupported.
The added verification uses temporary bounded arrays/Python allocations;
whole-transaction overhead is unmeasured and may dominate any savings.

## Conditional backing prediction

If all g groups have equal order length E/g and exactly equal order
permutation, sharing all orders removes 8E(1-1/g) bytes, not all CSR
storage. For #633's known four source-sorted equal-size groups, the
*static conditional arithmetic* is 6E; the original cases would imply
3,072/12,288/49,152 bytes, approximately 6.18%/6.18%/7.19% of their
historical engine-only backing. This neither replays #633 nor proves
those reductions in a real candidate. Irregular groups and different
local permutations may yield zero; no-gain case refuses. The new tiny
synthetic correctness fixture has four exact length-two orders: starting
64 bytes, conditional retained16 bytes, difference48 bytes. Pointer
tables, cross-name overlap, signed-zero guards and checkpoint backing
are unchanged.

Since aliases are within the same `csr.order` label, its logical slot
count/bytes remain unchanged and unique backing drops; global union
drops by same amount. A cross-name alias into graph, guard, pointer or
other storage is inadmissible and the inventory comparison must refuse.
This distinction matters: process RSS and lifetime high-water mark
include many unrelated allocations and may not decrease. No peak-RSS,
latency, throughput or memory-saving claim until a separate new
prospective qualified measurement.

## Verification gates

Run only the new unit file on authorized pinned CPU Torch when available:
`python -m unittest discover -s tests -p test_shared_equal_fixed_csr_orders.py`.
Dependency-free fabricated cases verify exact stable equivalence,
no-equality/permutation rejection, same-label alias accounting and
cross-label/guard change refusal, fake identity and storage-rebind detection,
and original order overlap rejection. Four CPU Torch integration cases check
actual original vs candidate storage, every trace and checkpoint tensor
including signed zero, cross-path split continuation, copied caller ownership,
foreign checkpoint rejection, private order tamper, equal-value object
replacement and canonical storage rebind refusal, plus distinct orders
with no gain. These tests are not a throughput benchmark and no #633
workload or historical measurement is repeated. If Torch is missing,
explicit skips are not evidence of integration or backing reduction.
