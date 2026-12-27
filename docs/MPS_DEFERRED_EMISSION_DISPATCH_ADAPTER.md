# Isolated deferred-emission native dispatch adapter (prospective)

Scope: #562 exact source-level candidate, current merged source
`31350105a895a392f6fc937a6ab5c7f950bae0ee`. The original native
wrapper, contiguous-budget implementation, public profiles, numerical
validation/guard/cap, checkpoint format and all defaults remain
byte-identical. No live Torch/MPS, actual hardware compilation,
performance, or whole-circuit validation has occurred in this packet.

## Explicit isolated binding

`NativeMetalDeferredZeroRewardCircuit` inherits the pinned
`NativeMetalContiguousBudgetCircuit` and delegates its original private
`_run_tensor_chunk` exactly once. It only replaces **this instance's**
library object with a strict adapter around a separately compiled
#562 shader (original source prefix unchanged). No copied production
numerical loop, global monkeypatch, class mutation, alternate
precision or fallback. Scope deliberately narrower than #562 host
shader proof: 4,096 or 65,536 neurons, exactly degree16 edge count,
square four-delay FP32 competitive circuit, five unique intrinsic
rows, batch1 and 1–256 steps per chunk. Existing prepared graph
checks, identity map, static guards and source pins still run before
original private gathers or device dispatch.

The adapter consumes exact original 15-buffer integrate, 12-buffer
emit, 15-buffer edge, 11-buffer budget and 6-buffer finish calls.
Per-instance, nonreentrant, same-thread session checks order, geometry,
static layout identities and all common/private tensor identity
relationships. For non-final mode1 only, it records the original
emission arguments without submission; after verifying actual mode
table and zero signal, next integration gets exactly the original
15 buffers followed by weight, ptr, degree, key, target_ptr, present,
actual modes table (22 buffers in reviewed ABI order). Previous
mode1 leaves that exact weight buffer unchanged. For all other
calls, arguments pass through verbatim. Last emission always
immediate before original finish; each session drops all pending
references on success or any exception. A new restored chunk has
no previous pending operation, no session crosses boundaries.

The original host time tensor is checked once for exact 0..steps-1
content and subsequent step slices for contiguous int32 shape,
same base identity and storage offset; actual private mode table
and exact reward signal checked once before first edge submission,
later by same-object identity. There are no per-step CPU transfers.
Actual Torch MPS view/base behavior and 22-buffer binding are
fail-closed checks that still require real device validation; the
local mocks are not proof of actual device API compatibility.
All extra CPU guard transfers and dispatch overhead must be included
in future full-boundary timing, not removed from reported speed.

The parent still counts original logical dispatch calls internally;
the adapter checks that count and the unchanged parent cumulative
chunk/step counters before returning the exact original result. The
candidate's `last_native_dispatches` instead records successful
returns from actual native submission calls, not measured GPU
completion. `last_deferred_submission` separates logical count,
accepted calls, skipped and fused counts and complete/incomplete
submission. On exception no result returns, acknowledged partial count preserved,
private parent cumulative chunk/step counters rolled back, session
released, and the circuit instance permanently poisoned. A native
call can raise after possible enqueue: attempted native calls,
acknowledged successful returns and unknown calls are separate.
Unknown calls are never counted among successful returns. The
candidate public wrapper invokes the exact original public
`simulate` entrypoint; only its successful final trace/state
validation and complete submission receipt permit
`public_validation_passed=True` and a returned checkpoint. A
failure even after all submissions permanently poisons the instance,
and a complete submission alone is not validation. If a failure
happens after the parent already counted submitted chunks, those
native-work counts still describe submitted work, not valid
checkpoints. No failed circuit or potentially mutated input/checkpoint
may be retried; use a newly constructed circuit from an independently
verified last-good external snapshot or fresh state. There is no
automatic retry or fallback.

## Admission and prospective actual gate

Keep original full 512/256 contiguous-budget preflight (3 GiB floor,
all original ledger/headroom, 10M native state elements), add 1 MiB
conservative host reserve for bounded private scheduling and time,
mode/reward CPU copies. An original refusal can never be made
allowed. Call preflight **before** benchmark allocation, and actual
candidate construction conservatively rechecks it with observed
current headroom; a second refusal is a refusal, not a lower cap.
Actual Metal assertions, full validation, source provenance, and
all existing independent reference/restore and 4K/65K matched
qualification gates remain required. No actual benchmark or
default adoption intended now.

## Host validation protocol before outcomes

Execute the original parent dispatch-loop AST only in a CPU fake
library/buffer test harness from exact pinned #562 parent bytes;
the runtime itself never uses AST execution. Observe every submitted
method, arg identity/ordering, geometry, final flush, exact counters,
and returned sentinel through the actual adapter and counter
transaction. Exercise all competitive mode strings of length1–8,
both 256-step chunks of original 512-step schedule and no-zero-skip,
restored fresh sessions, original checkpoint-return sentinel,
bad mode/step tables and reward signal, static/common/private
identities, wrong 22/15/12/11/6-ABI/order/geometry, final missing
flush, parent counter mismatch, injected native failures at each
stage, post-finish parent failure and same/off-thread reentrancy.
All must refuse without stale pending state or successful partial
return. No actual MPS allocation, no timings. Preserve exact tests,
source hashes and structured host results. Actual source/gate
integration must be independently reviewed before publication or
real hardware use.


## Local result and exact scope

Eight local CPU/mock tests passed against the exact pinned parent AST
and the actual adapter logic, including the isolated subclass AST
with mock compiled library, original public validation sentinel and
source rechecks. The first fixture attempt omitted the original
empty `_projection_group_tensors`; correcting only that mock
fixture restored exact expected binding. No real numerical source or
gate was altered. All 510 competitive schedules of length1–8
(3,586 mock steps), 13,061 original logical calls, 11,523 fake native
submissions, 1,538 deferrals; original 512/256 mock schedule
1,602→1,156, all-active 1,025 unchanged. These are call-count checks,
not actual submitted GPU calls or measured speed. Injected six
native-stage faults each left one unknown attempted call outside
acknowledged counts; all fault/partial/final-validation failures
poisoned the affected instance and no stale session or state return
was accepted. Public/inner reentry and missing final flush refused.
Only fresh independent mock circuits run after failure. Three
one-time private table/signal CPU reads per successful mock chunk.

Pure extraction of exact original admission builders gives
3,355,443,200 bytes at both 4K and 65K/512/256 and the unchanged 10M
state cap; candidate additionally requires 1 MiB, hence
3,356,491,776 bytes. This is deterministic plan arithmetic, not a
resource probe. Current main #563 source
`ffdee5683089ace0ac4177526945ae1cf05b381c` directly matches all
39 #562 source pins; scoped raw-byte attributes retain every #563
addition and append only six exact paths for these source/evidence
pins. No production or actual GPU execution, default change,
hardware qualification, or large benchmark.
