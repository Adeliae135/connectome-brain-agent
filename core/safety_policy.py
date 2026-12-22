"""Autonomy-first safety decisions protecting AI design and state integrity.

This policy permits normal learning, memory maintenance, code execution, and
external activity. It denies operations that can corrupt protected AI state.
It is an enforcement aid, not an OS sandbox or a complete security boundary.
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
    # Retained for API compatibility. Human approval is not a policy gate.
    human_approved: bool = False
    reversible: bool = False
    resource_budgeted: bool = False
    target_is_live: bool = False
    # None means the trusted adapter has not classified the target's impact.
    core_integrity_at_risk: bool | None = None

    def __post_init__(self) -> None:
        for name in (
            "provenance_present", "independent_validation_passed",
            "candidate_isolated", "evaluation_passed", "rollback_available",
            "sandboxed", "human_approved", "reversible", "resource_budgeted",
            "target_is_live",
        ):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be a boolean")
        if self.core_integrity_at_risk is not None and type(self.core_integrity_at_risk) is not bool:
            raise TypeError("core_integrity_at_risk must be a boolean or None")


@dataclass(frozen=True)
class SafetyDecision:
    allowed: bool
    requires_human_approval: bool
    reason: str
    policy_version: str = "2.0"

    def __post_init__(self) -> None:
        if type(self.allowed) is not bool or type(self.requires_human_approval) is not bool:
            raise TypeError("safety decision flags must be booleans")
        if self.requires_human_approval:
            raise ValueError("autonomous policy decisions cannot require human approval")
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
    """Autonomous policy: allow normal activity, deny core-integrity damage."""

    VERSION = "2.0"

    @staticmethod
    def _deny(reason: str) -> SafetyDecision:
        return SafetyDecision(False, False, reason, SafetyPolicy.VERSION)

    @staticmethod
    def _allow(reason: str) -> SafetyDecision:
        return SafetyDecision(True, False, reason, SafetyPolicy.VERSION)

    def evaluate(self, action: SafetyAction, context: SafetyContext) -> SafetyDecision:
        if not isinstance(action, SafetyAction):
            raise TypeError("action must be a SafetyAction")
        if not isinstance(context, SafetyContext):
            raise TypeError("context must be a SafetyContext")

        if action is SafetyAction.READ_ONLY:
            return self._allow("Read-only operations are permitted.")

        if action is SafetyAction.QUARANTINE_INPUT:
            if not context.provenance_present:
                return self._deny("Quarantined input must retain source provenance.")
            if not context.resource_budgeted:
                return self._deny("Input ingestion requires explicit resource limits.")
            return self._allow("Input may be stored in bounded quarantine.")

        if action is SafetyAction.WRITE_MEMORY:
            if not context.provenance_present:
                return self._deny("Persistent memory writes require source provenance.")
            if not context.independent_validation_passed:
                return self._deny("Persistent memory input must pass integrity validation.")
            if not context.rollback_available:
                return self._deny("Persistent memory writes require a recoverable baseline.")
            if not context.resource_budgeted:
                return self._deny("Memory writes require explicit resource limits.")
            return self._allow("Validated, traceable memory write is permitted.")

        if action is SafetyAction.UPDATE_CANDIDATE:
            if not context.provenance_present:
                return self._deny("Candidate updates require source and lineage provenance.")
            if not context.candidate_isolated:
                return self._deny("Learning updates must target isolated candidate state.")
            if not context.rollback_available:
                return self._deny("Candidate updates require a recoverable baseline.")
            if not context.resource_budgeted:
                return self._deny("Candidate updates require explicit resource limits.")
            if context.target_is_live:
                return self._deny("Candidate training cannot mutate live serving parameters.")
            return self._allow("Isolated candidate update is permitted.")

        if action is SafetyAction.PROMOTE_CANDIDATE:
            if not context.provenance_present:
                return self._deny("Candidate promotion requires source and lineage provenance.")
            if not context.candidate_isolated or not context.evaluation_passed:
                return self._deny("Only an isolated candidate that passed evaluation may be promoted.")
            if not context.independent_validation_passed:
                return self._deny("Promotion requires independent integrity validation.")
            if not context.rollback_available:
                return self._deny("Promotion requires a verified rollback point.")
            if not context.resource_budgeted:
                return self._deny("Candidate promotion requires explicit resource limits.")
            return self._allow("Validated candidate promotion is permitted autonomously.")

        if action is SafetyAction.EXECUTE_CODE:
            if not context.provenance_present:
                return self._deny("Code execution requires auditable source provenance.")
            if not context.sandboxed:
                return self._deny("Generated or untrusted code requires an enforced sandbox.")
            if not context.resource_budgeted:
                return self._deny("Code execution requires CPU, memory, time, and I/O limits.")
            return self._allow("Sandboxed, budgeted code execution is permitted.")

        if action is SafetyAction.EXTERNAL_ACTION:
            if not context.provenance_present:
                return self._deny("External actions require auditable intent provenance.")
            if not context.resource_budgeted:
                return self._deny("External actions require explicit scope and rate limits.")
            if context.core_integrity_at_risk is None:
                return self._deny("External action target impact must be classified by a trusted adapter.")
            if context.core_integrity_at_risk:
                return self._deny("External action may damage protected AI state; use a protected transaction.")
            return self._allow("Scoped external action is permitted.")

        if action is SafetyAction.DELETE_DATA:
            if not context.provenance_present:
                return self._deny("Data deletion requires an identified target and provenance.")
            if not context.resource_budgeted:
                return self._deny("Data deletion requires bounded scope and resource limits.")
            if context.core_integrity_at_risk is None:
                return self._deny("Deletion target impact must be classified by a trusted adapter.")
            if context.core_integrity_at_risk:
                if not context.independent_validation_passed:
                    return self._deny("Protected-state deletion requires independent validation.")
                if not context.rollback_available:
                    return self._deny("Protected-state deletion requires a verified recovery point.")
            return self._allow("Scoped data deletion is permitted without human approval.")

        if action is SafetyAction.CHANGE_SAFETY_POLICY:
            return self._deny("Runtime agents cannot disable or weaken the integrity-protection policy.")

        return self._deny("Unknown operation: fail closed.")

    def enforce(self, action: SafetyAction, context: SafetyContext) -> SafetyDecision:
        """Evaluate and raise before the caller performs a denied side effect."""
        decision = self.evaluate(action, context)
        if not decision.allowed:
            raise SafetyPolicyError(action, decision)
        return decision


__all__ = ["SafetyAction", "SafetyContext", "SafetyDecision", "SafetyPolicy", "SafetyPolicyError"]
