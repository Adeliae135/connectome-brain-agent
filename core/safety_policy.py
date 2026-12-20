"""Explicit safety gates for learning, evolution, and agent actions.

This module is a policy decision layer, not an OS sandbox or a complete security
boundary. Callers must enforce the returned decision at the actual execution site.
"""
from dataclasses import dataclass
from enum import Enum


class SafetyAction(str, Enum):
    READ_ONLY = "read_only"
    QUARANTINE_INPUT = "quarantine_input"
    WRITE_MEMORY = "write_memory"
    UPDATE_CANDIDATE = "update_candidate"
    PROMOTE_CANDIDATE = "promote_candidate"
    EXECUTE_CODE = "execute_code"
    EXTERNAL_ACTION = "external_action"
    DELETE_DATA = "delete_data"
    CHANGE_SAFETY_POLICY = "change_safety_policy"


@dataclass(frozen=True)
class SafetyContext:
    provenance_present: bool = False
    independent_validation_passed: bool = False
    candidate_isolated: bool = False
    evaluation_passed: bool = False
    rollback_available: bool = False
    sandboxed: bool = False
    human_approved: bool = False
    reversible: bool = False
    resource_budgeted: bool = False
    target_is_live: bool = False


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    requires_human_approval: bool
    reason: str
    policy_version: str = "1.0"


class SafetyPolicy:
    """Fail-closed policy for operations with learning or real-world side effects."""

    VERSION = "1.0"

    def evaluate(
        self, action: SafetyAction, context: SafetyContext
    ) -> SafetyDecision:
        def deny(reason: str, *, approval: bool = False) -> SafetyDecision:
            return SafetyDecision(False, approval, reason, self.VERSION)

        def allow(reason: str) -> SafetyDecision:
            return SafetyDecision(True, False, reason, self.VERSION)

        if not isinstance(action, SafetyAction):
            raise TypeError("action must be a SafetyAction")
        if not isinstance(context, SafetyContext):
            raise TypeError("context must be a SafetyContext")

        if action is SafetyAction.READ_ONLY:
            return allow("Read-only operations do not mutate system state.")

        if action is SafetyAction.QUARANTINE_INPUT:
            if not context.provenance_present:
                return deny("Quarantined input must retain source provenance.")
            if not context.resource_budgeted:
                return deny("Input ingestion requires explicit resource limits.")
            return allow("Input may be stored only in the untrusted quarantine.")

        if action is SafetyAction.WRITE_MEMORY:
            if not context.provenance_present:
                return deny("Persistent memory writes require source provenance.")
            if not context.independent_validation_passed:
                return deny("Unverified input cannot be promoted into trusted memory.")
            if not context.rollback_available:
                return deny("Persistent memory writes require a rollback point.")
            if not context.resource_budgeted:
                return deny("Memory writes require explicit resource limits.")
            return allow("Validated, traceable memory write is permitted.")

        if action is SafetyAction.UPDATE_CANDIDATE:
            if not context.candidate_isolated:
                return deny("Learning updates must target an isolated candidate.")
            if not context.rollback_available:
                return deny("Candidate updates require a recoverable baseline.")
            if not context.resource_budgeted:
                return deny("Candidate updates require explicit resource limits.")
            if context.target_is_live:
                return deny("Live serving parameters cannot be mutated by candidate training.")
            return allow("Isolated candidate update is permitted.")

        if action is SafetyAction.PROMOTE_CANDIDATE:
            if not context.candidate_isolated or not context.evaluation_passed:
                return deny("Only an isolated candidate that passed evaluation may be promoted.")
            if not context.rollback_available:
                return deny("Promotion requires a verified rollback point.")
            if not context.human_approved:
                return deny(
                    "Promotion changes the active model and requires explicit approval.",
                    approval=True,
                )
            return allow("Evaluated candidate promotion approved.")

        if action is SafetyAction.EXECUTE_CODE:
            if not context.sandboxed:
                return deny("Code execution requires an enforced sandbox.")
            if not context.resource_budgeted:
                return deny("Code execution requires CPU, memory, time, and I/O limits.")
            if not context.human_approved:
                return deny("Code execution requires explicit human approval.", approval=True)
            return allow("Sandboxed, budgeted code execution approved.")

        if action is SafetyAction.EXTERNAL_ACTION:
            if not context.reversible:
                return deny("Irreversible external actions are denied by default.")
            if not context.human_approved:
                return deny("External side effects require explicit human approval.", approval=True)
            if not context.resource_budgeted:
                return deny("External actions require explicit scope and rate limits.")
            return allow("Reversible, scoped external action approved.")

        if action in (SafetyAction.DELETE_DATA, SafetyAction.CHANGE_SAFETY_POLICY):
            return deny("Destructive data operations and safety-policy changes are not autonomous.")

        return deny("Unknown operation: fail closed.")
