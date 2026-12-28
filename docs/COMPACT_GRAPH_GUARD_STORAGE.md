# Exact compact live endpoint-guard copies (isolated CPU experiment)

**Status:** local opt-in experimental prototype. Three bounded stdlib
fabricated buffer/domain tests actually executed; nine mandatory actual
CPU Torch test methods are normal-discoverable and have **not** run in the
local preparation environment (Torch absent). No default, original engine
source, native CUDA/MPS, resource cap, biological gate, production
checkpoint, large benchmark, provider access or remote change. Independent
review and actual CPU gates must pass before any PR/adoption decision.

## Source and exact reason the guard can be narrower

Reviewed main `725dfa2fdefd958b51e2630dfdbe554e96524eff`, tree
`053071d704f088153cf1eaf2d5e1ae2c82097fd8` (#587). Its prior verified
isolated active_csr group-copy experiment is not stacked or used here.
The #586 neuron compact checkpoint proof is separate (not live analog
state compression). Base original `core/execution/prepared_heterogeneous_circuit.py`
Git blob `8445756e0846bda7d20be29759bc52af1ca4f2ed` unchanged;
`core/connectivity/sparse_connectivity.py` blob
`00e0a046ca188e1f0fa1ac3db8c90cb02c7e17b6` requires canonical int64
endpoint vectors, correct shape/device and nonnegative indices strictly
below each population bound. Original preparation owns a verified
canonical detached graph and independently clones pre indices,
post indices, weights and polarity into `_graph_guard`. It separately
retains `_weight_sign_guard` for signed-zero distinction.

In the original CPU nonaggregate path `_check_static_graph` compares the
owned bound configuration identity, dimensions, then pre, post, weights,
inhibition (shape/dtype/device and exact `torch.equal`), then weight sign.
A change, including private `.data` writes not reflected by a version
counter, refuses before/after the original numerical transaction. The
guard endpoint arrays are used here as exact comparison references, not
projection/gather/update inputs. Keep their full logical numbers, not a
hash approximation. A copy of a known nonnegative endpoint ID <= INT32_MAX
can be represented exactly in signed int32. This does not authorize
changing canonical edge indices or using int32 for a current modified
value; those must remain the original int64.

Current project independently implements/tests private compact global
projection indices `fused_active_csr_i32`, separate from the canonical
graph. Use that original existing CPU eager learned mode as the exact
baseline (not the #587 subclass). Original global projection arrays,
canonical graph, parameter caches, weight/polarity/sign guards, actual
learner and every mutable state field remain unchanged. All specified 29
existing core source **file bytes** verified on this main and pinned
before creating the actual original engine. This is not a proof of the
complete transitive import identity, installed Torch build or environment
authenticity.

## Candidate contract and ownership

The isolated `CompactGraphGuardLearningCPU` subclass requires exact
original CPU FP32 learned configuration, existing original
fused_active_csr_i32, eager dynamics/eager learning, reference validation,
no flat-history experiment, actual pair or three-factor learner and
valid original flag booleans. Existing optional recheck/zero-reward
flags supported. Unsupported fixed, dense, active CSR, other fused mode,
compiled, range, non-CPU, FP64, changed source or missing learner refuse.
Do not automatically fallback or silently narrow domains. A caller may
explicitly choose the unchanged ordinary engine separately. Extra small
test-only bounds N<=4096 and E<=65536, tile<=4096, not a change to original
native state/learning/recurrent or biological caps.

1. Complete original prepared constructor and original full static graph
   guard, giving original protected canonical graph and its independent
   guard copies. Measure original unique tight backing bytes for guard
   and canonical graph separately. Verify original guard metadata.
2. Verify each endpoint guard originally int64 CPU vector and all words
   nonnegative, <= signed INT32_MAX and < its actual population BEFORE
   any narrowing. Pure mathematical population bound is <= INT32_MAX+1;
   the actual small fixture is stricter, original projector bounds stay
   intact. Narrow the **guard only** into new owned int32 storage, then
   independently compare every original int64 word with the int32 guard
   widened in bounded tiles; reject any discrepancy.
3. Verify dropped endpoint backing stores neither overlap surviving
   canonical graph/weight/sign/polarity guards, original global indices,
   parameter/decay arrays, learner delay tensor or non-None three-factor
   budget nor overlap compact new copies. Guard storage independence and
   exact original/target byte count are required. Drop only original
   int64 endpoint guard copies after successful check, preserve original
   expected metadata and remaining original guard tensors, weak references
   (not strong) to dropped tensors. No original source rewrite.
4. Subsequent original numerical transaction invokes opt-in check:
   same original bound config -> dims -> pre -> post -> weight ->
   polarity -> weight-sign order/error labels. Check actual current
   original shape/dtype/device before endpoint values. Compare the
   **current int64** slice directly with the compact int32 slice widened
   to int64, never narrow the current graph. Thus +2^32 or -2^32
   modulo aliases, a different valid endpoint, invalid shape/dtype,
   normal weight change, polarity change or -0/+0 sign remain detectable.
   Empty arrays still require original metadata. Original weight,
   polarity and sign predicates exactly unchanged. Additional mode and
   private guard identity assertions fail unsupported cases after
   ordinary guard checks. Original public transaction, graph/config
   fingerprints, canonical graph validation, full learning, input and
   output validation, checkpoint and failure atomicity remain original.
   Do not use a version counter or checksum alone as equality proof.

Supported use is validated original public `simulate` with intact private
arrays, not hostile mutation of the compact guard itself or an
adversarial security mechanism. This preserves the existing ordinary
canonical graph mutation rejection contract and does not claim exhaustive
private mutation detection.

## Storage measurement versus peak/latency limits

Original logical guard payload for E FP32 edges:
- two int64 endpoints: 16E bytes;
- original FP32 base weight, bool polarity, bool weight sign: 6E bytes.
Total 22E; candidate 14E after replacing only endpoint guard copies.
Original canonical owned graph arrays 21E unaffected. In the **subtotal**
of canonical graph + guard, 43E -> 35E bytes. No overlap with trimmed
private group layout in #587, because this mode already uses global fused
active CSR and this experiment is unstacked.

Three actual local pure stdlib tests passed. A fabricated E=5 independent
array buffer has measured guard lengths 110 -> 70 bytes, 40 bytes
difference. Separate canonical array buffer 105 bytes unchanged. Exact
roundtrip signed int32 endpoint maximum and strict domain/cap tests.
This is actual fabricated buffer length, not Torch storage or actual
runtime. Prospective CPU test independently counts unique
`untyped_storage().nbytes()` backing of actual guard+sign and canonical
graph sets, deduplicated by device/data pointer/length, and requires real
110 -> 70 and unchanged canonical 105 bytes in the tiny E=5 fixture.
Reject unexpected aliases or non-tight backing. Weak references establish
removed Python tensor objects are not retained, not that allocator pages
have been returned to OS.

Illustrative arithmetic outside the small probe cap, **not executed**:
- 65,536 degree16 / E=1,048,576: 22 MiB -> 14 MiB guard, 8 MiB removed.
- 131,072 degree16 / E=2,097,152: 44 MiB -> 28 MiB, 16 MiB removed.
- 100M edges: 0.8 decimal GB guard bytes removed (128 bytes/neuron at
  degree16). Canonical owned graph alone still 21 B/edge.
  The previous 64GB arithmetic subtotal of canonical graph and logical
  mutable state excluded these private duplicate guards. Do not subtract
  the saving from that subtotal or treat the guard-only ratio as entire
  machine capacity. Real 64GB live model still requires full actual
  graph/state, projector/cache, compiler, allocator/trace, OS and transfer
  accounting and sequential validated scale tests on permitted resources.

**Preparation peak not reduced.** The original constructor first allocates
both int64 guards, then int32 copies coexist temporarily. Original guard
22E plus new endpoint copies 8E = 30E logical guard coexistence before
release, excluding canonical graph and all other allocations. Per guard
check, at most one explicit widened int64 tile of 8*min(E,tile) bytes
(32 KiB at tile4096), excluding allocator internals. For short arrays this
transient can offset the retained saving at comparison peak. More tiles
and conversions may increase CPU latency. No runtime, I/O, power,
preparation peak, live peak, allocator RSS, GPU memory or throughput
measurement/claim. Adoption only after separately reviewed matched actual
whole-run benchmark and exact gates; if cost outweighs savings, retain
ordinary guard. This does not change the existing 10M native monolithic
state or any memory admission cap and does not authorize large GitHub work.

## Executed and required tests

Executed local, no Torch/actual engine:

`python -m unittest discover -s tests -p test_compact_graph_guard_plan.py -v`

3/3 small stdlib tests passed, actual buffer length as above, no actual CPU
tensor/runtime test. All new Python source AST parsed. Required actual
small CPU tests, no conditional skip or substitute:

`python -m unittest discover -s tests -p test_compact_graph_guard_cpu.py -v`

Nine methods: (1) exact actual signed-int32 domain and positive/negative
wrap refusal, (2) actual unique storage and full bitwise original same-mode
paired three-rule learning simulation, separate independent reference with
unchanged original tolerance (rtol=1e-4, atol=2e-3 float/exact spike and
nonfloating), five predeclared splits, original real disk restore, cross
restore, exact complete trace and all canonical state, actually changed
neuronal/learned state, pending E/I, learning history and competitive
budget exercise, (3) private valid or +/-2^32 endpoint mutation at both
tile boundaries and final short tile, (4) dtype, shape and metadata-only
meta-device changes, ordinary weight/polarity/signed-zero mutations and
original config/dimension/pre failure ordering against intentionally
malformed later field, (5) unexpected original guard alias to canonical
graph refusal, (6) caller mutation isolation and original
recheck/zero-reward flags, (7) empty (including dtype, shape, meta-device
mismatch) and strict unsupported modes/domain, (8) malformed checkpoint
and actual intermediate overflow rejection without changing provided
checkpoint, (9) after the original valid chunk returns, inject a +2^32
canonical endpoint change in the last short tile; original inherited
public transaction must reject before publishing a trace and the supplied
checkpoint must remain byte-equal to its separate saved copy. The same
initial checkpoint is shown valid by an unmodified continuation first.
Meta-device tests allocate no GPU and never evaluate meta tensor values.
Original thread count restored. Budget test is frozen before actual run:
first positive reward follows two parallel fast E arrivals/post; compare
actual uncapped target total >1.0 and capped within its original tolerance
before any speed/storage result is considered validated. If inconclusive
fail/abstain, never retune to measured outcomes.

Actual CPU tests unexecuted locally (Torch unavailable); no new speed or
capacity claim from fabricated results alone. First independent review and
small ordinary CPU validation only. Bigger matched data or provider
benchmark may be considered later only with explicit free resource
eligibility and existing gates. No native/fused claim beyond this exact
CPU probe, no changes to current #583 or #587 evidence, no default or
production state migration.
