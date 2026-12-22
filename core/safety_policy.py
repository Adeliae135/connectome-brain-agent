"""Fail-closed policy decisions for learning, memory, code, and external effects.

This is an enforcement aid, not an OS sandbox or a complete security boundary.
Callers must enforce decisions at the actual side-effect boundary.
"""
from __future__ import annotations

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

    def __post_init__(self) -> None:
        for name in (
            "provenance_present",
            "independent_validation_passed",
            "candidate_isolated",
            "evaluation_passed",
            "rollback_available",
            "sandboxed",
            "human_approved",
            "reversible",
            "resource_budgeted",
            "target_is_live",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    requires_human_approval: bool
    reason: str
    policy_version: str = "1.0"

    def __post_init__(self) -> None:
        if type(self.allowed) is not bool or type(self.requires_human_approval) is not bool:
            raise TypeError("safety decision flags must be booleans")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("safety decision reason must be non-empty")
        if not isinstance(self.policy_version, str) or not self.policy_version.strip():
            raise ValueError("policy_version must be non-empty")


class SafetyPolicyError(PermissionError):
    """Raised when a concrete caller attempts a denied operation."""

    def __init__(self, action: SafetyAction, decision: SafetyDecision) -> None:
        self.action = action
        self.decision = decision
        super().__init__(f"{action.value} denied: {decision.reason}")


class SafetyPolicy:
    """Deterministic, fail-closed policy for operations with side effects."""

    VERSION = "1.1"

    @staticmethod
    def _deny(reason: str, *, approval: bool = False) -> SafetyDecision:
        return SafetyDecision(False, approval, reason, SafetyPolicy.VERSION)

    @staticmethod
    def _allow(reason: str) -> SafetyDecision:
        return SafetyDecision(True, False, reason, SafetyPolicy.VERSION)

    def evaluate(
        self, action: SafetyAction, context: SafetyContext
    ) -> SafetyDecision:
        if not isinstance(action, SafetyAction):
            raise TypeError("action must be a SafetyAction")
        if not isinstance(context, SafetyContext):
            raise TypeError("context must be a SafetyContext")

        if action is SafetyAction.READ_ONLY:
            return self._allow("Read-only operations do not mutate system state.")

        if action is SafetyAction.QUARANTINE_INPUT:
            if not context.provenance_present:
                return self._deny("Quarantined input must retain source provenance.")
            if not context.resource_budgeted:
                return self._deny("Input ingestion requires explicit resource limits.")
            return self._allow("Input may be stored only in the untrusted quarantine.")

        if action is SafetyAction.WRITE_MEMORY:
            if not context.provenance_present:
                return self._deny("Persistent memory writes require source provenance.")
            if not context.independent_validation_passed:
                return self._deny("Unverified input cannot be promoted into trusted memory.")
            if not context.rollback_available:
                return self._deny("Persistent memory writes require a rollback point.")
            if not context.resource_budgeted:
                return self._deny("Memory writes require explicit resource limits.")
            return self._allow("Validated, traceable memory write is permitted.")

        if action is SafetyAction.UPDATE_CANDIDATE:
            if not context.provenance_present:
                return self._deny("Candidate updates require source and lineage provenance.")
            if not context.candidate_isolated:
                return self._deny("Learning updates must target an isolated candidate.")
            if not context.rollback_available:
                return self._deny("Candidate updates require a recoverable baseline.")
            if not context.resource_budgeted:
                return self._deny("Candidate updates require explicit resource limits.")
            if context.target_is_live:
                return self._deny("Live serving parameters cannot be mutated by candidate training.")
            return self._allow("Isolated candidate update is permitted.")

        if action is SafetyAction.PROMOTE_CANDIDATE:
            if not context.provenance_present:
                return self._deny("Candidate promotion requires source and evaluation provenance.")
            if not context.candidate_isolated or not context.evaluation_passed:
                return self._deny("Only an isolated candidate that passed evaluation may be promoted.")
            if not context.rollback_available:
                return self._deny("Promotion requires a verified rollback point.")
            if not context.resource_budgeted:
                return self._deny("Candidate promotion requires explicit resource limits.")
            if not context.human_approved:
                return self._deny(
                    "Promotion changes the active model and requires explicit approval.",
                    approval=True,
                )
            return self._allow("Evaluated candidate promotion approved.")

        if action is SafetyAction.EXECUTE_CODE:
            if not context.provenance_present:
                return self._deny("Code execution requires auditable source provenance.")
            if not context.sandboxed:
                return self._deny("Code execution requires an enforced sandbox.")
            if not context.resource_budgeted:
                return self._deny("Code execution requires CPU, memory, time, and I/O limits.")
            if not context.human_approved:
                return self._deny("Code execution requires explicit human approval.", approval=True)
            return self._allow("Sandboxed, budgeted code execution approved.")

        if action is SafetyAction.EXTERNAL_ACTION:
            if not context.provenance_present:
                return self._deny("External actions require auditable intent provenance.")
            if not context.reversible:
                return self._deny("Irreversible external actions are denied by default.")
            if not context.human_approved:
                return self._deny("External side effects require explicit human approval.", approval=True)
            if not context.resource_budgeted:
                return self._deny("External actions require explicit scope and rate limits.")
            return self._allow("Reversible, scoped external action approved.")

        if action in (SafetyAction.DELETE_DATA, SafetyAction.CHANGE_SAFETY_POLICY):
            return self._deny(
                "Destructive data operations and safety-policy changes are not autonomous."
            )

        return self._deny("Unknown operation: fail closed.")

    def enforce(
        self, action: SafetyAction, context: SafetyContext
    ) -> SafetyDecision:
        """Evaluate and raise before the caller performs a denied side effect."""
        decision = self.evaluate(action, context)
        if not decision.allowed:
            raise SafetyPolicyError(action, decision)
        return decision


__all__ = [
    "SafetyAction",
    "SafetyContext",
    "SafetyDecision",
    "SafetyPolicy",
    "SafetyPolicyError",
]
