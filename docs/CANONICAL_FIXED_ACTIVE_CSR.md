# Canonical-row fixed CPU active CSR

**Status:** isolated non-default core execution candidate. No benchmark run,
hardware allocation, real-data access or runtime promotion. Actual tiny CPU
Torch correctness must be qualified by ordinary existing three-platform CI
after independent review. No prior real outcomes are rerun.

## Source baseline and change

The exact reviewed #646 main is `4cb642b3b854703aeb7c7517910d570d0a85c99f`.
The existing prepared engine blob is
`8445756e0846bda7d20be29759bc52af1ca4f2ed`. The existing graph and
configuration blobs are `00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6` and
`fb3f43d84ffed2abf0539391c293c72ab313eea0`. The #644 35-file exact
dependency closure was independently read at this base with 35/35 matching
blob IDs. All existing files, workflows, and historical pins stay unchanged.
The new unit file carries these existing pins and an AST equality witness:
the new direct preparation method copies exactly the original setup statements
through partitioning and initialization of projection fields, with one extra
active-CSR/eager profile guard. It does not call the original group builder.
Avoid a source refactor here because that would invalidate existing exact-source
historical tests. This narrow direct preparation subclass is a deliberate
portability compromise and must be re-reviewed if the original changes.

The existing fixed CPU FP32 active CSR path retains, for each group, aligned
canonical row IDs, source IDs, target IDs, FP32 weights, a stable group-local
CSR order, and a per-source pointer. The exact row-list generation in original
preparation is monotonically ascending in canonical edge order. In the
active fixed path the source and row arrays are not used for projection, the
target and weight arrays are redundant copies, and the CSR expansion only
needs the source intervals and a way to recover the selected edge IDs.

This candidate's `CanonicalActiveCSRFixedCircuit` builds each group directly:
store **canonical global edge IDs** instead of local IDs in the CSR order,
keep the same int64 pointer, and leave four old group tensor slots as None.
The common setup still owns the canonical graph, complete graph guards
(including the distinct signed-zero weight guard), neurons and conductance
configuration and exact fingerprints. No caller-owned graph is reused or
changed. Direct preparation does not first allocate a full original set of
group tensor copies and then drop them. One-group row/source/sort/pointer
temporaries, the original Python group partition and canonical fingerprint
temporaries remain; no preparation high-water reduction is asserted.

For each emitting batch lane, the inherited exact CSR expansion now sorts
selected canonical IDs. This is identical to sorting the old local IDs and
mapping through the strictly ascending original group rows. Reading canonical
target and FP32 weight with the selected IDs therefore gives exactly the
same values and reduction order, including duplicate pairs and signed zeros.
The unchanged inherited numerical loop still creates one fresh group sum,
adds it to the same delay/polarity ring in the same group order, and leaves
all dynamics, state/checkpoint/fingerprint validation and scheduling intact.
No dense, fused, compiled, learning, GPU, default or old evaluator path is
changed or stacked.

Distinction: #401 globally compact i32 CSR narrows private indices and uses
a global fused reduction; #587 only releases unused learning group pre/weight
copies; #588 changes endpoint guard representation; #644 shares equal local
orders while leaving the four group tensor arrays intact. This candidate does
not narrow any original index or guard, require identical orders, or reuse
those candidates. It removes all four redundant fixed-CSR group payloads
while retaining the same per-group projection/reduction. #624's cold exact
weight page reader remains a different storage/offload prototype. No #633
or any old negative workload is replayed.

## Exact retained payload prediction, not empirical scaling

#633's prior measured named tensor backing for its four-group fixed active CPU
workload was `79E + 72N + 40` bytes before its optional checkpoint; its
process RSS/HWM were separate from that tensor quantity. The candidate retains
all canonical, guard, parameter, decay, pointer and order payloads but removes
three int64 group fields and one FP32 group weight field, exactly 28E bytes,
where E is edges. Conditional new same-domain named total is
`51E + 72N + 40`. Extra Python objects/descriptor bookkeeping, allocator
rounding and temporary tensors are not included; no whole RAM, RSS, peak,
latency or throughput conclusion follows.

Static arithmetic against the *historical* named #633 counts (not a replay):

| N | E | Original named bytes | Removed bytes | Conditional remaining bytes |
|---:|---:|---:|---:|---:|
|128|512|49,704|14,336|35,368|
|512|2,048|198,696|57,344|141,352|
|512|8,192|684,072|229,376|454,696|

This is 35.44% of the edge-scaled 79E term, not the whole model. At precisely
1,048,576 edges the **arithmetic** removed group payload is 29,360,128 bytes
(28 MiB); no such model was run here. The candidate is explicitly bounded to
65,536 neurons, 1,048,576 edges, 32 groups, delay 16, batch four and
64 steps per call. Nothing implies a 10B-edge or real-time result.

## Validation and ownership

The full original static graph guard and exact signed-zero predicate run
before and after inherited computation. Additionally, all surviving tensor
bindings and storage descriptors are captured without retaining copies, and
CSR tensors must have disjoint standalone backing. Check that no old group
array or other execution mode is used. At both transaction boundaries verify
lexicographically sorted unique positive-delay/boolean-polarity keys, exact
pointer shape/endpoints/monotonicity, every canonical row's real source
interval and delay/polarity membership, strict increasing row order within
a source (including across tile boundaries), valid row domain and total edge
coverage. Since each canonical edge belongs to only one group and source,
strict order forbids duplicates; exact total E then forbids missing rows.
No full additional expected order, guard copy or per-edge map is retained.
A 4,096-ID tile uses `searchsorted(pointer[1:], position, right=True)` to
recover source intervals including empty/repeated pointer boundaries, gathers
exact canonical sources/polarities and checks delay values. The independent
fabricated oracle enumerates half-open intervals rather than using searchsorted.
Per-boundary exact checks incur extra CPU work and tile/Python scratch;
pointer monotonicity additionally uses an N-length temporary per group.
Concurrent private mutation, subclassing and deliberate corruption of private
guard bookkeeping are unsupported; malformed observed state refuses, never
publishes partial results. No security or numerical guard is removed.

## Prospective correctness and review

Run only the new file with existing ordinary repository CPU Torch support:
`python -m unittest discover -s tests -p test_canonical_active_csr.py`.
The test file contains six pure structural/static methods and seven actual tiny
CPU Torch methods: exact 16 complementary activity masks over interleaved
groups and duplicate pairs, real named-storage and alias deltas, full analog
and spike trace parity with cross-path continuation, explicit empty graph
and unchanged default, signed-zero/caller ownership, group pointer/order/
equal-value rebind rejection, and post-chunk tamper plus unsupported-profile
refusal. The original engine and all #633/#644 baseline files remain exact.
A test-only tile size of two exercises cross-tile order checks. These are
not throughput measurements. Require actual tiny CPU tests (not missing-Torch
skips), ordinary existing CI, source pin parity and independent review before
any PR merge or further separate prospective performance screen. No default
adoption or production scale claim.

Pre-review development evidence: all three candidate Python files compiled
without importing Torch; five dependency-free fabricated test methods passed
in memory. Independent connector byte reads matched 35/35 raw Git blob IDs
(176,390 source bytes), and a separate in-memory AST audit matched all 32
shared preparation statements. The file-based source-pin test itself and
all seven actual tiny CPU Torch methods remain unexecuted here. No scratch
files, package installs, cloud allocations, or repository writes were made.

