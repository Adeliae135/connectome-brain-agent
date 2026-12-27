# Prospective 4K-only actual deferred-emission correctness gate

No actual MPS execution, allocation, performance measurement, default
promotion, or 65K result exists in this packet. Research adapter #564
reviewed exact source commit `0150e2f424b2d748f2605df4772581e9174687bd`
and original parent runtime/guard preserved. This is an isolated actual
runner design, not a GitHub benchmark/workflow.

## Frozen execution and qualification scope

Only 4,096 neurons, 65,536 synthetic directed edges, 4-delay FP32
competitive learning, batch1, exact original learning workload 128
steps, two native chunks of 64, independent chronological reference
tiles of 32, precise MPS/no fallback. No large model or timing.
Both actual native circuits use the same original contiguous-budget
profile; candidate explicit deferred adapter. Main valid profile uses
the same native_guard=False as the original matched baseline. A
fresh sacrificial candidate with native_guard=True tests private
layout mutation refusal only (not valid fused performance in that
guard mode). Preserve original cap/floor/headroom and adapter 1 MiB
reserve: original 3,355,443,200 bytes, adapter 3,356,491,776 bytes,
217,088 native state elements, unchanged 10M cap. Initial preflight
before allocation and constructor fresh checks; any genuine refusal
ends qualification (no retry with lower cap, no resource purchase).
A separate initial preflight for the sacrificial phase is required.

Compare baseline and candidate's all spike positions, all four
analog fields and every canonical state/ring field by exact values
and signed bits; independent reference uses untouched chronological
simulator with original rtol=1e-4/atol=2e-3 and exact spikes. Both native
checkpoints are saved/verified/loaded using existing BrainStateManager
at logical step64, canonical decoded state exact, continuation
compared to the original independent evolving reference; candidate
restored second chunk also compared against native continuation
from its own untouched first-chunk state. Do not substitute native
state into independent reference. Nonzero learned weights and both
late E/I rings and currents required, unchanged inhibitory weights.

Additional 8+8 step odd logical offset adversarial case from a
validated synthetic checkpoint containing signed negative zero in
pending rings. First reward signal (0,+1,0,0,-1,+1,0,0), last zero
step forced high-current pulse, second (0,0,+1,-1,0,0,0,+1), final
rewarded flush. Compare exact native traces/states and independent
4-step chronological tiles. Require last-step spikes, pending E/I
and E/I activity in first four continuation steps. Existing one-step
threshold proof 1,820 spikes, no spike or voltage error, no deferral.
These cases exercise previous mode1 helper, transitions in both
directions, last-step immediate projection and restored offset.
No fabricated actual result if nonvacuity fails.

Each successful actual candidate call must record exact acknowledged
vs attempted/unknown/fused/logical counters, public validation and
explicit MPS synchronize completion. Full 64-step chunk original
201 calls vs candidate expected 146, both zero unknown; adversarial
expected 28→24 and 28→23, one-step original/candidate 4. A fresh
candidate's original guarded budget row map is corrupted only for
a fault test; require rejection before any native learning dispatch,
zero acknowledged/attempted/unknown, permanent poison, refusal of
same-instance retry without work. Never return or reuse a failed
checkpoint or a possibly mutated circuit. No direct unsafe shader
call or monkeypatch. Host mock proofs are not actual device evidence.

## Provenance

Require explicitly reviewed expected commit/tree, exact clean git
status before and after, ancestor #564 reviewed commit, all exact
source pins, actual MPS environment and explicit environment variables
PYTORCH_MPS_FAST_MATH=0/PYTORCH_ENABLE_MPS_FALLBACK=0 and no Python -O.
Report written to a fresh path outside checkout, with temporary
synthetic checkpoints outside checkout; never upload raw checkpoint
data. Record actual hardware/system metadata, source digest and
per-case receipts, no elapsed timings. A blocked/failure/incomplete
report never qualifies. Root's independent external capture review
must still confirm observed provider/hardware/clean source/exit status.
Only successful complete 4K correctness status is eligible, never
default adoption or 65K speed qualification; later 65K full matched
reference/restore and independent 5%/5-pair evidence separate.

Local tests before publication are pure CPU source/plan/provenance/
receipt-gate and mock checks only. No Torch install or actual runner
execution. All source changes and attrs remain local for review.

## Prospective entrypoint and local test status

The source anchors include exact #564 merge
`ab96882583715d6a64ab287bed8bf6e92ebd5933`, all original adapter pins,
and the actual threshold-input source (not only its re-export). Exact
reviewed #564 head **and** merge must be ancestors of the actual clean
checkout. The expected commit and tree must be supplied from the
independently reviewed future runner checkout:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTORCH_MPS_FAST_MATH=0 PYTORCH_ENABLE_MPS_FALLBACK=0 \
python -m evaluation.native_metal_deferred_4k_qualification \
  --expected-commit <reviewed-runner-commit> \
  --expected-tree <reviewed-runner-tree> \
  --output /tmp/native-metal-deferred-4k-qualification.json
```

These are placeholders, not an execution or capture. Exit 0 requires
the complete actual 4K report, exit 2 is genuine memory refusal,
all other failures are nonqualifying. Actual constructor refusal
after an earlier successful probe has its own stage; no unavailable
failed-constructor numeric receipt is invented. Output is outside
the checkout; temporary portable CPU checkpoints use its directory
and are deleted after verification. Input tensor digests must remain
unchanged through both native calls, existing original state and
trace checks retained. The report includes separate actual disk
payload hashes, signed decoded state checks and replay of both
native continuations from untouched in-memory first states. The
threshold fixture reconstructs original threshold inputs and
compares both actual native traces against independent chronological
reference. The original 4K memory floor and reserves already cover
this much smaller 128/64 trace/disk validation, with the adapter's
additional unchanged conservative 1 MiB reserve.

Eight local CPU plan/guard tests passed against 53 exact #564
dependency blobs. Only syntax/argparse help, exact pure original
memory math, fixed schedule arithmetic, rejected nonactual/incomplete
receipts, in-memory schema-only artificial fixture corruption,
checkout expectation/ancestry mocks, fresh external output and
explicit environment, and blocked-memory mock (which proves the
graph is not allocated) were exercised. No complete actual report
has been manufactured or persisted; actual source, hardware and exit
status must be independently observed. No actual Torch import,
Metal compilation, GPU allocation, or runtime benchmark has been run.

All 53 dependency blob IDs were directly rechecked against #564 main;
the exact raw-byte attribute patch appends only missing pinned source
paths and the new plan/runner/test paths, preserving the existing
attribute file. No dependency source was edited. The local source
snapshot is for rollback/reproducibility only, not a proposed repo
change or external data upload.
