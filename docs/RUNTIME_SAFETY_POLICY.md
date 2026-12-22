# Runtime Safety Policy

## Purpose

The runtime policy protects the integrity and recoverability of the AI's own
design and operating state. It is not a general behavior-control layer.
Normal learning, memory maintenance, code development, tool use, and external
activity are allowed by default when their scope and resource use are bounded.

The policy has no human-approval gate. Candidate promotion, code execution,
external actions, and ordinary data cleanup are decided autonomously.

This module is an enforcement aid, not an operating-system sandbox, container
isolation mechanism, filesystem permission manager, or proof that every runtime
path is gated. Enforcement must occur at the concrete side-effect boundary.

## Protected state

The protected state includes:
- active model parameters and verified model versions;
- neural architecture, circuit topology, and synaptic state;
- long-term memory, episodic/semantic/procedural records, and provenance;
- learning state, optimizer state, and validated training artifacts;
- sensory-processing and inference components;
- checkpoints and recovery metadata needed to restore a valid system.

Changing these components is normal and expected. The policy protects against
corruption, unvalidated replacement, loss of unique recovery material, and
changes that make the AI's core state unrecoverable. It does not freeze the
architecture or prevent plasticity and evolution.

## Operating principles

1. **Autonomy:** no human approval is required for normal runtime decisions.
2. **Default allow:** ordinary actions are allowed when provenance, scope, and
   resource constraints are satisfied.
3. **Integrity-based denial:** deny only when an operation threatens protected
   AI state and that threat cannot be safely isolated, validated, or recovered.
4. **Quarantine:** untrusted generated artifacts remain separate from active
   runtime state until validation passes.
5. **Recoverability:** preserve a verified baseline before high-impact changes.
6. **Least privilege:** external tools receive only the permissions and scope
   needed for their operation; this is an implementation boundary, not a reason
   to prohibit external activity.
7. **Policy integrity:** runtime agents cannot disable or weaken this policy.
8. **Auditability:** record action, target, provenance, policy version,
   validation evidence, decision, and recovery identifier.

## Action gates

| Action | Policy |
|---|---|
| Read-only observation | Allow |
| Quarantine input | Allow with provenance and resource bounds |
| Persistent memory write | Require provenance, integrity validation, recoverable append-only commit, and resource bounds |
| Candidate model update | Require provenance, isolated candidate, recovery point, and resource bounds; never mutate live parameters |
| Candidate promotion | Allow autonomously after isolated evaluation, independent integrity validation, recovery point, and resource bounds |
| Code execution | Allow with provenance, enforced sandbox, and CPU/memory/time/I/O limits |
| External action | Allow with provenance, explicit impact classification, and bounded scope/rate; deny if protected AI state is at risk |
| Ordinary data deletion/cleanup | Allow with identified target, provenance, explicit impact classification, and bounded scope |
| Protected-state deletion | Allow only after independent validation and verified recovery point |
| Safety-policy weakening or disabling | Deny to runtime agents |

Human-approval metadata is retained temporarily for API compatibility only; it
is not consulted by policy decisions and never changes an allow/deny result.

## Decision context and trust

SafetyContext fields are evidence supplied by trusted runtime adapters. They
must not be populated directly from untrusted model output. In particular,
core_integrity_at_risk and target_is_live must be derived from trusted resource
registries and actual target identity, not model self-description. A missing
core-integrity classification is unknown and causes external actions and
deletions to fail closed. Boolean declarations are not proof of sandboxing,
isolation, or rollback.

## Enforced call sites

### Candidate learning and generated skills

AdversarialSelfPlayEngine.train_proposer_step() requires an explicit context
that passes UPDATE_CANDIDATE before optimizer mutation. The caller remains
responsible for proving that the proposer is isolated and recoverable.

AdversarialSelfPlayEngine.register_verified_skill() performs bounded input
checks and static AST screening, then stores accepted code with
trust_status="quarantined", source provenance, and policy version. It does
not execute code or mark the skill trusted. Static AST screening is not a
sandbox.

### Long-term memory append, deletion, and recovery boundaries

LongTermMemory.store_tensor() enforces WRITE_MEMORY immediately before a new
payload becomes durable. It requires a non-empty source provenance, finite
tensor values, JSON-safe metadata, a successful deserialize-and-compare check
of the staged tensor, an append-only recoverable write path, and configured
tensor-element and serialized-byte limits. The resulting record carries
runtime policy version, action, digest, and payload size in reserved audit
metadata. Existing identical IDs are idempotent and are not rewritten.

### Long-term memory deletion and orphan recovery

LongTermMemory.delete() now requires a trusted integrity-classification
callback supplied by the runtime adapter. An absent or unknown classification
fails closed; record metadata and model-provided labels are not trusted to
classify their own importance. Before logical deletion, the implementation
verifies the active payload digest, creates and verifies a recovery copy, and
enforces DELETE_DATA with provenance, bounded resource use, and the trusted
impact classification. Protected-state deletion is permitted autonomously
only because a verified recovery copy is retained.

Deletion removes the record from the active index but does not immediately
destroy its payload. The recovery copy and tombstone metadata are retained in
the deleted-memory store. restore_deleted() can reinstate the original record
after rechecking the payload digest. purge_deleted() permits permanent
autonomous purge when the trusted classifier identifies the record as
non-core. Unknown impact fails closed. Protected-state records cannot be
permanently purged through this path because it has no independent external
recovery point; a future checkpoint-aware purge adapter may supply one.

reconcile_orphan_payloads() no longer unlinks unreferenced or unfinished
payload files. It moves them into a separate orphan quarantine directory,
preserving their bytes for inspection or recovery. This includes interrupted
write artifacts: even an unreferenced .pt file may contain a valid memory
payload from a crash window.

### SleepConsolidator candidate-update boundary

SleepConsolidationRunner only schedules the existing reward-filtered
SleepConsolidator in NREM-like stages and requires explicit live-model identity
and replay provenance. SleepConsolidator enforces UPDATE_CANDIDATE at the
optimizer mutation boundary. It compares actual parameter storage between
candidate and live models, rejects shared storage, and restricts optimizer
parameter references to the candidate. It snapshots candidate weights,
optimizer state, and importance estimates before updates; failures and
non-finite state trigger rollback. Replay item count and candidate parameter
count are bounded. The live model is never an optimizer target through this
path.

This does not protect unrelated optimizers or direct parameter mutations
outside SleepConsolidator. The returned candidate is not automatically
promoted. The existing SleepEvaluationPolicy can evaluate externally measured
metrics, but a separate promotion adapter must still verify the candidate,
retain a recovery point, and enforce PROMOTE_CANDIDATE before installation.

## Known unenforced paths

The following boundaries still require direct integration and bypass tests:
- episodic-to-cortical promotion and other memory transformation paths;
- hippocampal fast-weight replay state persistence/installation;
- structural and parameter evolution outside the gated candidate-learning paths;
- structural and parameter evolution outside the gated adversarial proposer;
- checkpoint import, peer checkpoint merge, and recovery workflows;
- GUI, filesystem, network, and other external action adapters;
- any future skill execution runtime.

Do not infer that these paths are protected merely because the policy module
exists. Passing a boolean flag is not a substitute for actual process, memory,
filesystem, or model isolation.

## Validation and recovery requirements

- Preserve immutable or content-addressed baselines before high-impact changes.
- Verify model, tensor, and memory payload integrity before promotion.
- Bound event count, payload size, tensor dimensions, CPU time, GPU memory,
  disk use, and network/file I/O.
- Record provenance, policy version, target identity, decision, and recovery
  identifier.
- Test bypasses, stale provenance, malformed context, resource exhaustion,
  partial writes, restart recovery, and rollback.
- Evaluate candidate changes on held-out tasks and regression suites.
- Keep irreversible external effects outside protected-state mutation paths;
  use explicit transactional adapters when an external action can affect the
  AI's own core state.

A policy decision is necessary at a side-effect boundary, but it is not by
itself a system-wide security guarantee or evidence of biological fidelity.


## Hippocampal-to-cortical candidate transfer

The replay-based cortical transfer path enforces the candidate-update boundary
at the optimizer mutation point. It verifies that the candidate shares no
module instances or parameter/buffer storage with the live cortex, restricts
the optimizer to candidate parameters, requires operation provenance, and
bounds replay payloads, candidate parameter count, and epochs. Candidate
parameters, buffers, gradients, and optimizer state are recoverable on failure.

The lifecycle retains the isolated candidate in its checkpoint state. This
path does not promote or replace the serving cortex. Candidate promotion still
requires a separate implementation with independent evaluation, independent
integrity validation, a verified recovery point, and resource bounds.
