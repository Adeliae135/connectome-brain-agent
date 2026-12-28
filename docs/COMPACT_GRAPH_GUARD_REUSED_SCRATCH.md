# Opt-in reused widening scratch for the compact CPU endpoint guard

**Status: separate prospective CPU prototype.** No runtime or throughput
result. The [actual #225 small screen archive](COMPACT_CPU_STORAGE_SCREEN_225_ACTUAL.md) establishes retained
storage differences, not a guard-stage bottleneck. The existing #588
compact endpoint guard stays unchanged. No production/default switch,
native/fused kernel rewrite, group-copy (#587) stacking, numerical
precision or resource/biological gate change.

## Preserved V2 failure and V3 compatibility repair

PR #593 V2 at head 943e3ca344beabbaedbbd1c768215e6e4d60657f failed
push/PR CI; no result or promotion. Independently inspected push run
[52387018907](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/52387018907):
Linux job 162041747119 (Torch 2.16.0+cu132; 3058 passed/542 skipped),
Windows 162041747538 (2.16.0+cpu; 3046/554) and macOS 162041747549
(2.16.0; 3131/469) each reported 14 failed and 663 subtests passed.
The failures were missing named-tensor methods in the new comparator
and named-tensor test fixture, not a measured numerical or timing
failure. V3 retains all prior mandatory tests and the original code;
it repairs this API compatibility issue only and has not run actual
Torch validation locally.

Upstream [PyTorch 2.13 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.13.0)
and [upstream change #173895](https://github.com/pytorch/pytorch/pull/173895)
document the removal of named-tensor functionality, including
Python APIs, named factory arguments and underlying C++ metadata.
This is not merely an absent has_names method. The exact v2.16.0
tagged sources were checked:

- torch/_tensor.py blob ee8c8b146112eda1f332edd443759c6901b1d228
- torch/csrc/autograd/python_variable.cpp blob fe627c18c6291d0d22a4ac3252235d44445de171
- torch/functional.py blob cf633e91787d136b1a94ef039e634179c2f66218
- c10/core/TensorImpl.h blob e5b2ab2bc71efcf997d9842fc88951a27051b7aa
- aten/src/ATen/native/native_functions.yaml blob 504c8fb829b4beecc270fddf897b76b62d66c18c

These tagged sources no longer expose the named-tensor methods or
named metadata infrastructure examined here. Actual CI version
strings above match the reviewed official release builds. On an exact
ordinary CPU Tensor pair, callable class has_names metadata is used
when available. Otherwise only the three reviewed 2.16.0 version
strings with all checked named API attributes absent allow the
nameless ordinary path. Missing one method on an unknown build,
unreviewed build suffix, or partial name capability is never treated
as absence of named state; it delegates to the original comparator.
No general claim about arbitrary forks or future builds; re-review
other name-incapable versions before using this candidate. The
extra capability checks have unmeasured overhead.

## Exact source and reason for this experiment

Initial read-only assessment on 29b90ff23591d304e9fb92ca3fcfa9619a9fc227,
then all 32 relevant existing pins revalidated on archive-only #592
main c1022ad9a72ffbaa37921257b42575f1ac6a86a1,
tree 2f25c4d9d991767402a432a3d56ab6b46311bdae.
Existing compact graph guard source Git blob
9cec894afecec2a665cebf1c33641a59f448bc61 and plan blob
801f0beae8b50244bf54fd2d84a2bc8e334d0581 remain exact; the compact
module itself authenticates its 29 specified core source blobs before
engine import. The original nine actual CPU tests (blob
5afb878b8d76a4eaab1a2f1f017b76fc4c025c19) are untouched, remain normally
discoverable, and must pass. 32 relevant historical file blobs verified
on the reviewed base; these are file-byte checks, not complete import
or executable environment identity. Revalidate on any later PR base.

The old compact comparator (_compare_widened in
evaluation/compact_graph_guard_storage.py, lines 119–132) converts
each bounded int32 endpoint guard tile to a fresh int64 tensor before
exact torch.equal against the original int64 canonical vector. The
public graph guard (lines 242–264) is invoked at original prepared
transaction entry and before publishing a valid output
(core/execution/prepared_heterogeneous_circuit.py blob
8445756e0846bda7d20be29759bc52af1ca4f2ed, lines 393 and 462).
Do not remove either check, compare a hash or a version counter alone,
cache a widened full edge vector, or narrow the current canonical
endpoint (a private +2^32 mutation would alias under truncation).
The independent #225 test timing does not identify the guard as a
measured hotspot.

Tagged PyTorch v2.16.0 source provides a concrete reason to test
allocation reuse, rather than an unmeasured speed claim:

- [TensorConversions.cpp](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/TensorConversions.cpp)
  blob 94db4611ca93b1921671de6e8d37f86aecb971e8:
  normal dtype-changing conversion obtains output storage before copying.
- [Copy.cpp](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/Copy.cpp)
  blob 289bb9f9a753c3bc04c81e4772f99cd4dc5259c3 and
  [CPU CopyKernel.cpp](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/cpu/CopyKernel.cpp)
  blob 8bf42c4cdff33f6dd3ebdaa4ad8f083e946779e5:
  the regular CPU copy path accepts a supplied destination, with
  mixed integer conversion into its output.
- Direct mixed-dtype torch.equal is not taken as a guaranteed allocation
  removal. Tagged
  [ReduceOps.cpp](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/native/ReduceOps.cpp)
  blob c1612756949c084521397e97e405df0b90b8d9d1 promotes common CPU
  operand dtype for equality, while
  [TensorIterator.cpp](https://github.com/pytorch/pytorch/blob/v2.16.0/aten/src/ATen/TensorIterator.cpp)
  blob dc4a900fb6696d07fb4c0c52e70e7e672782cb4d can materialize a temporary
  for a promoted CPU input. The source supports our prospective
  scratch strategy but does not attest to all builds' allocation,
  traffic or timing behavior.

## Candidate and retained contract

The separate ReusedScratchGraphGuardLearningCPU subclass constructs
using the original #588 constructor, domain/narrowing/roundtrip and
original final constructor check. Only after construction is complete
does the optional runtime comparator become enabled. Its static guard
retains exact original configuration identity, dimensions, private
guard identity, pre/post metadata and values, weight, polarity,
weight signbit and mode/learner check order/error labels. The inherited
original public simulation and transaction checks are unchanged.

All public endpoint checks at E<=4096 (including small caller-selected
tile sizes, empty and malformed cases) delegate the original comparator.
For E>4096, the helper validates the exact original CPU signed int64
current vector and signed int32 compact reference, same shape/rank and
device. Both exact Tensor types are checked before any virtual tensor
operation, including numel. Named, unknown or partial named
capabilities, non-CPU, nested, non-strided and subclass inputs
delegate directly to the original comparator (not a new refusal),
which preserves its own tile/metadata/error ordering. This also
avoids copying named data into unnamed scratch with different
dispatch semantics. Plain noncontiguous or neg/conj views also use
the original comparator. For normal eligible multi-tile endpoints:

1. Allocate one independent local int64 CPU scratch of tile entries.
   Original maximum tile 4096, same explicit temporary bound 32 KiB.
2. Per tile take just the correctly sized scratch slice and copy the
   compact int32 signed values to int64 (exact widening). Every
   compared element is written, including the last partial tile
   without reading uninitialized padding.
3. Compare the original current int64 slice and scratch slice via
   the original exact same-dtype torch.equal. Reject the first failed
   tile using the original guard error. Neither guard nor canonical
   endpoint is written. Do not share scratch across endpoints or calls.
4. Discard local scratch on completion/rejection. No added retained
   tensor or full widened guard, and all canonical graph, weight,
   polarity/sign, global projector, learner and state storage remain
   the original #588 layout. No adversarial private mutation beyond
   the original supported guard contract is claimed.

For E=16,384 and tile4096 from #225, the prior source requests four
fresh widening tensors per endpoint per guard check. The prospective
normal path requests one scratch per endpoint: two endpoint checks
times four guard calls over the two 8-step chunks implies **32 to 8**
explicit widening backing allocation requests. The logical converted
payload remains 2 endpoints × 4 checks × 8E = 1,048,576 bytes per
16-step continuation. No physical traffic, allocator call count,
preparation/live peak, RSS, speed or energy advantage is measured.
At default tile4096, E2048 is unchanged. Retained endpoint-guard
storage still 22E→14E versus the ordinary original fused i32 mode
from #588, canonical 21E unchanged. Comparing the candidate to
the compact #588 baseline itself should have equal retained bytes,
not additional saved bytes over #588.

Keep original constructor/state admission/test bounds (4096 neurons,
65,536 edges, tile4096) and FP32 CPU eager learned fused_active_csr_i32
ONLY. No group-copy combination, no altered guard permission, no
native/GPU, no inference that an allocator returns scratch pages.

## Verification and boundaries

Three pure stdlib arithmetic/domain tests locally executed: source-level
allocation request model only, not actual tensor storage or performance.
All eight new actual CPU methods are mandatory and normal-discoverable,
not skipped, not locally executed. Actual CI must verify these gates
as well as the existing nine #588 tests (separate existing coverage,
not counted as new coverage; no dynamic test loading).

- Direct helper exact equality vs original, tiles 1, 2, 4, 4096,
  tail lengths and independent scratch request/pointer reuse, fully
  written buffers, released scratch tensor object, unchanged inputs;
  INT32_MAX, ±2^32 alias, negative and both INT64 extrema; no narrowing
  of current values. Empty, noncontiguous normal vectors, metadata-only
  meta/wrong dtype/shape/rank and small original fallback.
- Tensor subclass fallback through both runtime dispatch and direct
  helper is mandatory on every build, exact original return/exception
  type/message, malformed tile/metadata precedence and observable
  subclass numel trap. On named-capable builds, the same six actual
  named fallback cases run; named equality behavior is taken from the
  original comparator. On reviewed name-incapable builds, explicitly
  verify named attributes and named factory keyword are absent,
  actual ordinary multi-tile scratch executes, and unknown/partial
  capability simulations delegate the actual tensors to the exact
  original equality/error path. Neither branch is skipped and all
  seven other actual tests remain mandatory.
- Actual 4097-edge three-neuron padded fixture (5 original tiny
  parallel/delayed learning edges plus zero-weight fixed inhibitory
  padding). This is a deterministic fixture to force two actual
  default-4096 tiles and a singleton final word, not a workload-scale,
  speed or biological claim. Verify constructor never calls the new
  runtime comparator; actual public guard requests exactly one
  explicit local scratch per large endpoint, observes same backing
  across that endpoint's two comparisons and releases tensor objects;
  same retained canonical and guard bytes/receipts as #588.
- Actual three learning rules, independently prepared original
  compact #588 baseline vs candidate, full bitwise original fields,
  independent original chronological reference with existing float
  tolerances, exact spikes/nonfloating. Require new helper called four
  times in a single valid padded public chunk (both endpoints before
  and after execution), fail if not. Five fixed splits, original
  canonical disk restore, cross restores, unchanged supplied and
  partial checkpoints; actual learned weights, arrival/post/spike
  history, eligibility and both pending E/I nonvacuity. Competitive
  budget comparison frozen at first positive reward as in earlier
  fixture, no result tuning.
- Actual large last-tile pre/post wrap refusal, dtype/shape corruption,
  malformed later field and original config/dimensions/prior-endpoint
  failure order, weight/polarity/signed-zero guard checks, exact
  supplied checkpoint preservation. After original valid numerical
  chunk returns, inject canonical +2^32 in last short tile, require
  inherited final guard before result publication. Malformed
  checkpoint and intermediate nonfinite corruption still fail without
  publishing or mutating supplied state.

Future separate reviewed profiling/measurement would compare the new
candidate only to original #588 compact mode at matched conditions,
with explicit guard-only allocation/operator attribution in a separate
untimed diagnostic and full exact learning parity before any timing
comparison. Do not treat #225 as profiling evidence or rerun that
historic screen. No timing threshold, automatic promotion, large
GitHub test or new toolchain action is included.

Local pure test from the complete pinned checkout (with the existing
evaluation/compact_graph_guard_plan.py dependency):
```sh
python -B -m unittest discover -s tests -p test_compact_graph_guard_scratch_plan.py -v
```
For a five-new-file delta rather than the full checkout, copy only the
existing pinned pure plan (Git blob 801f0beae8b50244bf54fd2d84a2bc8e334d0581),
the new evaluation/compact_graph_guard_scratch_plan.py and new
tests/test_compact_graph_guard_scratch_plan.py into corresponding
paths in an isolated temporary root, first verifying exact bytes.
Run the same command in that root; neither core nor Torch is needed.
The existing plan remains a dependency, not a new PR file.

Prospective mandatory actual CPU test after review:
```sh
python -m unittest discover -s tests -p test_compact_graph_guard_reused_scratch_cpu.py -v
```
