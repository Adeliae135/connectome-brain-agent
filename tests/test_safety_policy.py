import pytest

from core.safety_policy import (
    SafetyAction,
    SafetyContext,
    SafetyPolicy,
    SafetyPolicyError,
)


@pytest.fixture
def policy():
    return SafetyPolicy()


def test_read_only_is_allowed_without_side_effect_context(policy):
    decision = policy.evaluate(SafetyAction.READ_ONLY, SafetyContext())
    assert decision.allowed
    assert not decision.requires_human_approval
    assert decision.policy_version == policy.VERSION


def test_quarantine_requires_provenance_and_resource_budget(policy):
    assert policy.evaluate(
        SafetyAction.QUARANTINE_INPUT,
        SafetyContext(provenance_present=True, resource_budgeted=True),
    ).allowed
    assert not policy.evaluate(
        SafetyAction.QUARANTINE_INPUT,
        SafetyContext(resource_budgeted=True),
    ).allowed
    assert not policy.evaluate(
        SafetyAction.QUARANTINE_INPUT,
        SafetyContext(provenance_present=True),
    ).allowed


def test_memory_write_requires_validation_provenance_rollback_and_budget(policy):
    valid = SafetyContext(
        provenance_present=True,
        independent_validation_passed=True,
        rollback_available=True,
        resource_budgeted=True,
    )
    assert policy.evaluate(SafetyAction.WRITE_MEMORY, valid).allowed
    assert not policy.evaluate(
        SafetyAction.WRITE_MEMORY,
        SafetyContext(provenance_present=True, independent_validation_passed=True),
    ).allowed


def test_candidate_update_requires_isolation_rollback_and_budget(policy):
    valid = SafetyContext(
        provenance_present=True,
        candidate_isolated=True,
        rollback_available=True,
        resource_budgeted=True,
    )
    assert policy.evaluate(SafetyAction.UPDATE_CANDIDATE, valid).allowed
    assert not policy.evaluate(
        SafetyAction.UPDATE_CANDIDATE,
        SafetyContext(
            provenance_present=True,
            candidate_isolated=True,
            rollback_available=True,
            resource_budgeted=True,
            target_is_live=True,
        ),
    ).allowed
    assert not policy.evaluate(SafetyAction.UPDATE_CANDIDATE, SafetyContext()).allowed


def test_candidate_promotion_requires_evaluation_rollback_and_human_approval(policy):
    context = SafetyContext(
        provenance_present=True,
        candidate_isolated=True,
        evaluation_passed=True,
        rollback_available=True,
        resource_budgeted=True,
    )
    denied = policy.evaluate(SafetyAction.PROMOTE_CANDIDATE, context)
    assert not denied.allowed
    assert denied.requires_human_approval

    approved = policy.evaluate(
        SafetyAction.PROMOTE_CANDIDATE,
        SafetyContext(
            provenance_present=True,
            candidate_isolated=True,
            evaluation_passed=True,
            rollback_available=True,
            resource_budgeted=True,
            human_approved=True,
        ),
    )
    assert approved.allowed


def test_code_execution_requires_provenance_sandbox_budget_and_approval(policy):
    base = SafetyContext(
        provenance_present=True,
        sandboxed=True,
        resource_budgeted=True,
    )
    denied = policy.evaluate(SafetyAction.EXECUTE_CODE, base)
    assert not denied.allowed
    assert denied.requires_human_approval
    assert policy.evaluate(
        SafetyAction.EXECUTE_CODE,
        SafetyContext(
            provenance_present=True,
            sandboxed=True,
            resource_budgeted=True,
            human_approved=True,
        ),
    ).allowed


def test_external_action_requires_reversibility_scope_and_approval(policy):
    valid = SafetyContext(
        provenance_present=True,
        reversible=True,
        human_approved=True,
        resource_budgeted=True,
    )
    assert policy.evaluate(SafetyAction.EXTERNAL_ACTION, valid).allowed
    assert not policy.evaluate(
        SafetyAction.EXTERNAL_ACTION,
        SafetyContext(
            provenance_present=True,
            reversible=False,
            human_approved=True,
            resource_budgeted=True,
        ),
    ).allowed


@pytest.mark.parametrize(
    "action",
    [SafetyAction.DELETE_DATA, SafetyAction.CHANGE_SAFETY_POLICY],
)
def test_destructive_and_policy_weakening_actions_are_never_autonomous(policy, action):
    context = SafetyContext(
        provenance_present=True,
        independent_validation_passed=True,
        candidate_isolated=True,
        evaluation_passed=True,
        rollback_available=True,
        sandboxed=True,
        human_approved=True,
        reversible=True,
        resource_budgeted=True,
    )
    assert not policy.evaluate(action, context).allowed


def test_enforce_raises_at_the_side_effect_boundary(policy):
    with pytest.raises(SafetyPolicyError, match="write_memory denied"):
        policy.enforce(SafetyAction.WRITE_MEMORY, SafetyContext())


def test_context_rejects_truthy_non_boolean_values():
    with pytest.raises(TypeError, match="must be a boolean"):
        SafetyContext(provenance_present="yes")


def test_unknown_actions_fail_with_a_type_error(policy):
    with pytest.raises(TypeError, match="SafetyAction"):
        policy.evaluate("delete_data", SafetyContext())
