# Runtime Safety Policy

## Purpose and limits

`core.safety_policy` provides deterministic, fail-closed decisions for selected
operations that mutate memory, update/promote models, execute code, or cause
external side effects. A caller must invoke `SafetyPolicy.enforce()` at the
actual side-effect boundary before performing the operation.

This module is **not** an operating-system sandbox, container isolation,
permission manager, network policy, or proof that every runtime path is gated.
A policy flag cannot make unsafe code safe. The current implementation must not
be described as a system-wide safety guarantee.

## Non-negotiable invariants

1. Untrusted input may enter a bounded quarantine with source provenance; it is
   not promoted to trusted memory merely because it passed static parsing.
2. Candidate learning must target isolated candidate state, retain a rollback
   baseline, and use explicit resource limits. Live serving parameters cannot
   be mutated by autonomous candidate training.
3. Candidate promotion is a separate transaction requiring independent
   evaluation, rollback, resource limits, and explicit human approval.
4. Generated code is never executed by the skill library. Static AST screening
   is not a sandbox and does not establish correctness.
5. Code execution requires an enforced sandbox, auditable provenance, CPU,
   memory, time, and I/O limits, and explicit human approval.
6. External side effects require provenance, bounded scope, reversibility, and
   explicit human approval. Irreversible external actions are denied by default.
7. Autonomous code cannot delete data or change/disable the safety policy.
8. Memory, replay, ingestion, training, and evolution require bounded item
   counts, memory, compute time, and persistence scope.

## Action gates

| Action | Minimum requirements |
|---|---|
| Read-only observation | Allowed |
| Quarantine input | Source provenance + resource budget |
| Trusted memory write | Provenance + independent validation + rollback + budget |
| Candidate update | Provenance + isolated candidate + rollback + budget; never a live target |
| Candidate promotion | Provenance + isolated candidate + evaluation + rollback + budget + human approval |
| Code execution | Provenance + enforced sandbox + resource budget + human approval |
| External action | Provenance + reversible scope + budget + human approval |
| Data deletion / safety-policy change | Denied to autonomous operation |

The context fields are evidence supplied by the trusted caller. They must not be
populated from untrusted model output or accepted as self-attestation. Boolean
flags are declarations, not cryptographic proof of isolation, evaluation, or
approval.

## Enforced call sites

### Adversarial proposer training

`AdversarialSelfPlayEngine.train_proposer_step()` requires an explicit
`SafetyContext` that passes `UPDATE_CANDIDATE`. Calls without candidate
isolation, rollback availability, and resource limits fail closed before
optimizer mutation. The caller remains responsible for proving that the
proposer is actually an isolated candidate and that the rollback baseline
exists; the method cannot infer those facts from the flags.

### Generated-skill registration

`AdversarialSelfPlayEngine.register_verified_skill()`:
- applies bounded task signature, source, and code-size checks;
- applies static AST screening only;
- enforces the `QUARANTINE_INPUT` policy decision with source provenance and a
  resource budget;
- stores accepted code with `trust_status="quarantined"`, source, and policy
  version;
- does not execute code or mark a skill trusted.

The legacy method name `verify_code_in_sandbox` is retained for compatibility,
but it performs static syntax screening only. Its docstring explicitly states
that no subprocess or sandbox is started.

## Known unenforced paths

The following paths are not yet comprehensively routed through this policy:
- long-term memory writes and promotion of episodic traces into cortical
  associative memory;
- sleep replay and consolidation;
- structural and parameter evolution candidate creation/update/promotion
  outside the gated adversarial proposer method;
- checkpoint import, peer checkpoint merge, and recovery workflows;
- GUI, filesystem, network, and other external action adapters;
- any future skill execution runtime.

Do not infer these paths are protected because `SafetyPolicy` exists. Before
enabling autonomous operation, integrate enforcement at each concrete boundary
and add bypass tests. In particular, the current lifecycle and sleep runtime
must not be described as candidate-isolated merely because a caller passes a
boolean flag.

## Validation requirements before broader autonomy

- Independently validate input and preserve source/event provenance.
- Keep immutable baseline snapshots and verify rollback.
- Bound event count, payload size, tensor dimensions, CPU time, GPU memory,
  disk use, and network/file I/O.
- Record policy version, action, context evidence, decision, caller, and
  rollback identifier in an audit trail.
- Test bypasses, malformed context, stale provenance, resource exhaustion,
  partial writes, restart recovery, and approval replay.
- Evaluate candidate changes against held-out tasks before promotion.

A policy decision is necessary at a side-effect boundary, but it is not
sufficient by itself to establish system security or biological fidelity.
