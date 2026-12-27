# Prospective durable native-boundary adaptive checkpoint prototype

**Synthetic development only, no completed long experiment or real
calibration.** The prior independent 19s attempt remains transport-lost,
candidate-only (210 events; no finer result). Do not retry that attempt
or infer its outcome. The original one-second adaptive module and
numerical event/threshold/tolerance gates remain unchanged.
This prototype admits at most 5000 native bins of fresh synthetic input;
no authorized human source reader, no new optimizer, no runtime change.

## Exact state and deterministic chunk boundaries

The pinned original short adaptive implementation SHA256
277c909d509e6698db114eb23181bf7e51bf22823b68ab738cc01fbea987a024
integrates each known native constant-current bin separately. A complete
native boundary is a valid restart point: retain absolute next bin,
membrane voltage V, adaptation w, full ordered event prefix and exact
common .1-ms voltage prefix; recompute no completed bin. Encode IEEE
float values by exact Python float.hex/fromhex, not rounded decimal
precision. Freeze command bytes SHA256, fixture SHA256, solver pin,
active/passive/initial state and both fixed error-control profiles in
canonical manifest. External trusted checkpoint head and generation
must match; missing, wrong hash/pin, nonmonotonic generation or malformed
state/budget refuse. No partial bin checkpoint. Copy of original
continuous DOP853 RHS, event root/ambiguity checks and errors retains
unchanged event/voltage time criteria; this is tested for exact split
parity, not claimed as a new numerical scheme.

## Lease, budget, and phase protocol

Reserve cumulative RHS and wall allowance in a compare-and-swap
checkpoint BEFORE a chunk is started. Atomically claim reserved lease
before doing numerical work; a second claimant or a stale generation
fails before any computation. Run only the pending absolute bin range,
check shared original wall deadline and local reserved work. Commit
exact state and actual elapsed monotonic wall time, process CPU time,
and RHS charges after successful chunk. Never reinitialize the global
RHS cap, absolute original deadline, or prior charges for a new worker
or profile. Wall deadline counts downtime as well as computation;
reject clock rollback rather than give extra time. Future long runner
must also have an independent hard wall timeout; per-RHS/per-bin checks
cannot preempt arbitrary blocked native/library calls.

A crash with pending reserved/running lease and unknown numerical work
is TERMINAL: charge the full reserved RHS and wall, record unknown CPU
lease rather than invent actual CPU, preserve latest completed state,
never replay uncertain work. Only a planned clean stop at a committed
boundary with no pending lease is resumable. Do not declare lease lost
while a surviving original worker is confirmed running; inspect
liveness/status only. A known solver/guard error also aborts and charges
conservatively, preserving reason. This avoids hidden duplicated work,
not a way around an old one-shot transport loss.

After candidate completes, atomically commit full private synthetic
candidate state and aggregate receipt (manifest, candidate count, RHS,
wall/CPU, state hash; no traces in aggregate receipt). Verify receipt
readback before phase switches to finer; no candidate recomputation or
budget reset. Finer independent initial state is the predeclared same
starting state, not a continuation of candidate V/w. The final comparison
is available only after both complete and the candidate receipt/state
hash still agrees. Preserve original numerical comparison gates and
abstain on incomplete work.

## Local durability is not provider durability

The POSIX journal implementation requires a private mode-0700
directory and regular mode-0600 state/receipt/lock files, no-follow
file opens, exclusive lock and compare-and-swap head, uniquely created
temp file, file fsync, atomic same-directory replace, directory fsync
and exact readback. Generation must increment exactly once. Expected
head is supplied externally; checksum detects accidental tamper and
stale head, not a malicious actor with permission to rewrite both file
and trusted anchor. The in-memory mock models this protocol but is
not durable.

**A surviving local filesystem is an assumption.** Atomic rename and
fsync cannot guarantee that a managed cloud provider persists the VM
snapshot, disk or recently written files after disconnection/replacement.
This is a separate observed infrastructure risk. A future long run
requires independently durable authorized storage of checkpoint state,
manifest, trusted head/generation and candidate aggregate receipt,
with verified exact hash readback outside the volatile VM BEFORE
continuation/finer transition. For raw or human data, do not use any
external storage without explicit authorization and data-use review.
This synthetic prototype has no external storage connector and does
not demonstrate provider durability; its local-only phase transition
must not be used to authorize a long production run.

On reconnection, compare the independently retained latest head against
the local journal. Missing expected journal, wrong generation, older
snapshot, unresolved lease, missing candidate receipt or failed durable
readback means abstain, no resume/restart. Do not infer that an
interrupted experiment failed biologically or numerically. Do not
overwrite the historical transport-lost receipt.

## Actual bounded synthetic tests

Fresh development-only 5ms synthetic fixture (250 bins), no previous
heldout or human source. Planned stops/restores at absolute bin
1,7,26,69,250 for BOTH candidate/finer; restore exact serialized journal
and receipt from expected head, preserving global deadline/caps.
Compare with original fixed adaptive solver (test-only instrumentation
of its unchanged return to expose final V/w; exact inverse source
check). Both produced one event per profile, 50 common-grid voltage
samples each; checkpointed and original event arrays, common voltage,
final V/w all bitwise identical. Candidate 8,543 RHS, finer 16,352,
total 24,895 exactly equal original. No numerical qualification of
new stimulus/model is asserted: this tests split execution parity.

Six discoverable tests, 5 passed, 1 filesystem test skipped in
child read-only environment, total 0.555s. Verified claims include
wrong-generation and missing expected journal refusal, wrong manifest/
hash, stale/duplicate lease claim rejected before computation,
lost in-flight lease charged and terminal, over-cap reservation
and clock rollback refusal, aggregate candidate receipt before finer,
and final receipt tamper rejection. Filesystem fixture must be run
by root on actual authorized writable private directory; it checks
file modes, persisted CAS/head readback and short candidate/finer
transition. Even a passing local filesystem test does NOT verify
provider snapshot persistence. External durable storage, hard-process
timeout/recovery semantics, and extension to 19s arrays require
separate review and authorization. No long execution or data fitting.

## Independent root platform/refusal check

The initial synthetic receipt is retained byte-exact. A separate root review
ran all six original tests on a writable Linux Dot filesystem and observed
6/6 pass, including the local CAS/fsync test. The POSIX adapter now explicitly
refuses non-POSIX access, validates the canonical private directory and owner,
and refuses multiply linked or wrong-owner checkpoint/lock files. The POSIX
fixture canonicalizes the trusted temporary directory and is explicitly
platform-skipped on Windows; in-memory numerical/parity tests remain portable.
New tests cover directory alias and hard-link refusal and non-POSIX refusal.
This does not verify provider rollback resistance or authorize a long or real
experiment.
