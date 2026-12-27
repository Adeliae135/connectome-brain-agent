# Experimental serial split-key dynamic Metal projection

**Review-only candidate. Host-equivalent correctness passed; actual Metal
compilation, MPS throughput and actual engine continuation remain untested
for this candidate. No runtime or default change. No GPU allocation.**

## Why one further emission experiment is justified

The prior actual M4 Pro large-stage diagnosis (CircleCI #339, 131K
degree16 and 262K degree8, both 2,097,152 edges) found emission marker
sums 9.48/12.91 ms and edge-update sums 9.90/9.62 ms for a 32-step probe.
These are separately instrumented, nonadditive intervals, **not**
fractions of uninstrumented execution time. Emission is a material
observed stage; no predicted speedup follows from a byte count.

This experiment does not repeat group-parallel #474 (-6.3%, 8x thread
grid), conditional ring store #477 (-0.28%), increased chunk #480
(+3.65%, below gate), direct Boolean output #481/#526 (not qualified),
or four-delay register-bin #526 (+4.6%, below gate). The fixed-inference
variants #483/#484/#485/#487/#494/#496 concern emission activity flags,
group ends, bitset flags, static weight-palette IDs or sparse group
visits. Their actual gains/regressions depend on activity and do not
establish dynamic-learning performance. The new candidate uses
**serial group ends with a split dynamic learned-row key**, not an
immutable weight palette, sparse group flags, alternate dispatch
geometry, group-parallel learning, or register bins. Both paths use the
same previously qualified #535 contiguous-budget profile; no speed
effects from other optimizations are stacked or inferred.

Exact source base `4f78e24ab5b1486b4835484d6ea2ac7ea219ce86`,
tree `c79e3d18da0b0e4111d080cd55039cbea20ce046` (post-#554).
The existing Metal wrapper, contiguous-budget wrapper and helper are
SHA-256 checked before constructing a candidate. The optional
actual benchmark pins its original helper and engine inputs as well.

## Isolated storage and arithmetic contract

Use the original target-major learned-weight mapping, SELL32 pointer
and degree, grouped incoming-edge order, and original canonical graph,
output/checkpoint and native-state guards. Admit only little-endian
four-delay FP32, square recurrent N<=65,536, 1<=E<=1,048,576, actual
padded SELL slots E<=P<=2E, each target degree <=255 and exact checked
original source/group/offset bit domains. Reject everything else.

The original live key packs source, delay/polarity group and relative
learned row. Prove that each live slot appears exactly once, all
target-local offsets are valid, and every learned row occurs exactly
once. Derive eight cumulative monotone byte group-end ranks per target
and roundtrip their two uint32 words. Pack source IDs into a uint16
plane, target-local learned-row offsets into a uint8 plane, both
contiguous in one uint8 allocation. Decode group solely from the
rank boundaries and reconstruct the *entire original live key*
exactly, including signed int32 word storage; demand zero padding on
the original and new representations. Actual device roundtrip and
the original per-chunk immutable guard compare both new buffers and
retain the original packed key and its guard.

Only the pinned `emit_project` function is changed. A single
existing target thread remains the only owner of its ring cells.
It loops over eight exact groups and their original stable serial
edge intervals, reads current learned weights from the original
target-major row, accumulates active source weights in the original
FP32 order, and retains every global-present ring addition including
locally empty +0 groups, signed zero, all finite/nonnegative tests
and failure latches. Source/row/pointer bounds remain checked. The
original group/order predicates are enforced by the full static
bijection and guarded group-end layout; the kernel also validates
monotone ends, extent, global presence and row/source bounds.
Integrate, update-edge, reward mode, contiguous budget, final
post/history, state permutations, canonical restore and all other
shader text remain unchanged. No new state/checkpoint representation;
no untrusted input can select this profile implicitly.

## Memory and logical work (not measured physical bandwidth)

For E=1,048,576 and N=65,536 the per-step source/group/row-key bytes
read logically change from 4E = 4,194,304 to 3E+8N = 3,670,016
(-12.5%); pointer/degree, spike, dynamic weight, ring and other
traffic are not included, and physical cache/bandwidth not measured.
The original 4P key and its full guard remain resident, so this is
**not total memory savings**. New key planes 3P and group ends 8N
plus exact clones add 2*(3P+8N) bytes. At cap P=2E this is
13,631,488 additional resident bytes; expected actual P is measured
and reported, never assumed.

The prospective 1024/512 full-analog benchmark retains the original
state bound (3E+5N = 3,473,408 <= 10,000,000), all full and tiled
baseline reserves including conservative full-drive, reference
and old full-trace requirement. At 65K the old full required
memory is 4,563,402,752 bytes. The candidate reserves an additional
13,631,488 bytes for new buffers/guards and 339,738,624 bytes
(256E+32Pmax+64N) for CPU pack/reconstruction/transfer coexistence.
The conservative admission is **4,916,772,864 bytes** before
allocating benchmark graphs; require host available and MPS
recommended minus driver allocated each >= required, not a
measured allocator peak. Unchanged geometry 128/256 and original
four-delay state caps; refuse rather than reduce workload or
allocate unchecked buffers.

## Frozen CPU host-equivalent proof

The first frozen suite completed four of five tests; its random
uneven fixture refused the exact P<=2E condition at zero-based
trial 17 (96 neurons, E=1,145, P=2,304, limit 2,290).
The reconstructed exact rejected arrays and first test source
are preserved separately in the review packet, raw fixture
SHA-256 `5eafafb1421ced2e50f60acfb1b749e2f63f839e00221388978091888cbf37dc`.
This is an intended memory-domain refusal, not an observed numeric
failure; full initial randomized proof was incomplete.

After explicit independent review approval, the **fixture only**
was prospectively corrected. Four fixed 32-target degree
multisets each sum exactly 512 (average 16), max 32, including
empty rows and complementary degree32. Pattern is selected by
(trial+block)%4 then seeded within-block shuffle; no redraw,
post-hoc selection, source, kernel, cap or guard change.
Predeclaration SHA-256
`f725810098a7e13690fcbe1a1cfc8cb7c3211797e0c3fd85f3cf6e2df61b80e7`.
An independent deterministic uneven fixture also refuses
64N/E64/P2048 > Pmax128.

One bounded local rerun passed **6/6** tests. Extract only the
SHA-pinned source-transform functions for host proof, compare the
two exact compiled emission bodies (C++17, no fast math, FP
contraction off). 200 graphs x five steps=1,000 exact cases,
80,000 target invocations, 640,000 pending ring positions each
with byte equality, signed zeros/subnormal, empty local/global
groups, repeated sources and duplicate targets, padding,
invalidity latches, dynamic learned-row values and independent
canonical/private order roundtrip across split. Separate 65,536
target case exercises uint16 source 65,535 and uint8 end 255
including signed high-bit storage, exact full ring outputs and
valid flags. Malformed static source/group/offset/bijection,
pointer/degree, padding, dtype and cap controls refused; malformed
runtime end/source/offset and invalid numerical values latch
failure. Original shader text outside emission is identical.
This is not an actual Metal compilation, engine/STDP measurement,
or hardware performance result. Local compiler availability is a
requirement for the host-equivalent proof; actual MPS validation
is separate. No benchmark timing was taken.

## Locked prospective actual validation, not executed

Only with separately approved free real Metal resource and source
review. First run the **4K correctness-only** report, then if
successfully qualified on actual Metal, a single matched 65K
run. No paid resources, no GPU reservation made by this review.

```sh
python -m evaluation.native_metal_serial_split_projection_benchmark --neurons 4096 --output results/serial-split-4k.json
python -m evaluation.native_metal_serial_split_projection_benchmark --neurons 65536 --output results/serial-split-65k.json
```

Both use original synthetic stress competitive FP32 degree16,
1,024 steps / 512 chunk / independent reference tile64, exact
same generated current and 64 positive/64 negative reward values,
old contiguous-budget profile versus isolated split projection.
Require actual Metal/MPS, no fallback/fast math, original source
hashes, conservative admission, explicit corruption refusal of
each new metadata guard prior to native dispatch, full signed
native spikes and all analog fields, exact native canonical
checkpoints, unchanged input state, independent chronological
tiled tolerance and each restored continuation, unchanged
inhibitory weights, nonzero learned changes, original threshold
counts 1,820 / 29,126, zero mismatch, exact voltage threshold.

65K only: synchronize whole 1024-step stream with all analog
output/state boundaries/guarding/input generation included;
equal warmup, five alternating paired trials. No report
overwrite, incomplete evidence cannot qualify. Require median
throughput ratio >=1.05, paired median ratio >=1.05 and >=4/5
faster pairs plus every numerical and memory gate. Report actual
raw timing and resident bytes even if unqualified; no default
promotion. 4K is correctness-only and not a speed claim.
