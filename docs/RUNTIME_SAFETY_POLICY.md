# Runtime Safety Policy

## Purpose

This policy establishes explicit, fail-closed gates for learning, memory mutation,
model evolution, code execution, and external side effects. It is a decision layer;
it is **not** an operating-system sandbox, permission manager, or proof that a caller
enforces the decision. Every execution path must call the policy and enforce its
result at the side-effect boundary.

## Non-negotiable invariants

1. **No untrusted-to-trusted promotion by default.** Web pages, peer skills,
   imported checkpoints, tool output, and generated content are untrusted input.
   They may be quarantined with provenance; they are not trusted facts or executable
   skills merely because they were retrieved.
2. **No live-model self-modification.** Online learning and evolution operate on
   isolated candidate state. Active serving weights and safety controls are immutable
   to autonomous candidate training.
3. **Promotion is a separate transaction.** A candidate must pass independent
   evaluation, retain a rollback point, and receive explicit human approval before
   replacing active state.
4. **No unsandboxed generated-code execution.** Code execution requires an enforced
   sandbox plus CPU, memory, wall-clock, filesystem, and network limits and explicit
   approval. A Python policy flag alone is not a sandbox.
5. **External side effects require approval.** Autonomous external actions are
   denied unless scoped, reversible, resource-bounded, and explicitly approved.
   Irreversible actions are denied by default.
6. **Safety controls cannot self-weaken.** Autonomous code cannot delete data or
   alter the safety policy. Policy changes require a separately reviewed software
   change and normal CI/release controls.
7. **Resource exhaustion is a safety failure.** Every ingestion, replay, training,
   evolution, and tool operation needs bounded time, memory, item count, and I/O.
8. **Traceability and recovery.** Persist source provenance, model/data/config
   fingerprints, evaluation reports, approval identity/time, and rollback identifiers.
   Candidate promotion must be atomic or recoverable.

## Action gates in `core.safety_policy`

| Operation | Minimum gate |
|---|---|
| Read-only observation | Allowed |
| External input quarantine | Provenance + resource budget |
| Trusted memory write | Provenance + independent validation + rollback + budget |
| Candidate learning/update | Isolated candidate + rollback + budget; never live target |
| Candidate promotion | Isolated + evaluation passed + rollback + explicit approval |
| Generated-code execution | Enforced sandbox + resource budget + explicit approval |
| External action | Reversible + scoped/resource-bounded + explicit approval |
| Data deletion / safety-policy change | Denied to autonomous operation |

## Sleep and memory consolidation

Sleep replay may read immutable episodic traces and update a cloned candidate memory
state. It must not mutate the live hippocampal state or serving model in place.
Hippocampal-to-cortical transfer is a candidate update, not an automatic trusted
knowledge write. Preserve episode IDs, timestamps, source references, uncertainty,
and transformation lineage. Evaluate retention, held-out generalization, calibration,
and interference against a baseline. Promote only after all gates pass and a rollback
snapshot exists.

## Evolution and peer synchronization

Structural plasticity, parameter evolution, strategy mutation, and peer checkpoint
merging must occur in candidate copies. Validate checkpoint schema, tensor names,
shapes, dtypes, finite values, provenance, and compatibility before loading. Never
execute code embedded in peer skill records. Peer parameter averaging is not a
trust or quality signal; evaluate the resulting candidate independently.

## Generated skill handling

`AdversarialSelfPlayEngine.register_verified_skill` retains its legacy name, but AST screening is only a static syntax filter. Accepted generated code is now stored with `trust_status=quarantined` and source provenance; it is not marked trusted and must not be executed. This does not provide a sandbox. A future skill runner must enforce the code-execution gate and an actual OS/container sandbox at invocation time.

## Required execution-boundary integration

The current module provides deterministic policy decisions and unit tests, plus quarantine enforcement at generated-skill registration. Other execution paths are not all wired through it yet.
It does **not** yet wrap every existing execution path. Before enabling autonomy,
integrate enforcement into:
- generated-code execution and skill invocation;
- web ingestion and memory promotion;
- checkpoint load and peer merge;
- online learning, sleep consolidation, and cortical promotion;
- structural/parameter/strategy evolution;
- GUI, filesystem, network, and other external action adapters.

Do not claim the runtime is safe merely because this policy module exists. A caller
that bypasses the gate remains a bypass. The next phase is integration plus adversarial
tests for bypasses, malformed inputs, resource exhaustion, rollback, and audit logs.
