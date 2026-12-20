import pytest

from core.safety_policy import SafetyAction, SafetyContext, SafetyPolicy


@pytest.fixture
def policy():
    return SafetyPolicy()


def test_read_only_is_allowed(policy):
    decision = policy.evaluate(SafetyAction.READ_ONLY, SafetyContext())
    assert decision.allowed
    assert not decision.requires_human_approval


def test_untrusted_input_can_only_enter_quarantine(policy):
    context = SafetyContext(provenance_present=True, resource_budgeted=True)
    assert policy.evaluate(SafetyAction.QUARANTINE_INPUT, context).allowed
    assert not policy.evaluate(SafetyAction.WRITE_MEMORY, context).allowed


def test_memory_write_requires_validation_provenance_rollback_and_budget(policy):
    context = SafetyContext(
        provenance_present=True,
        independent_validation_passed=True,
        rollback_available=True,
        resource_budgeted=True,
    )
    assert policy.evaluate(SafetyAction.WRITE_MEMORY, context).allowed
    assert not policy.evaluate(
        SafetyAction.WRITE_MEMORY,
        SafetyContext(provenance_present=True, independent_validation_passed=True),
    ).allowed


def test_candidate_learning_must_be_isolated_and_recoverable(policy):
    safe = SafetyContext(
        candidate_isolated=True, rollback_available=True, resource_budgeted=True
    )
    assert policy.evaluate(SafetyAction.UPDATE_CANDIDATE, safe).allowed
    live = SafetyContext(
        candidate_isolated=True,
        rollback_available=True,
        resource_budgeted=True,
        target_is_live=True,
    )
    assert not policy.evaluate(SafetyAction.UPDATE_CANDIDATE, live).allowed


def test_promotion_requires_evaluation_rollback_and_explicit_approval(policy):
    base = dict(
        candidate_isolated=True, evaluation_passed=True, rollback_available=True
    )
    pending = policy.evaluate(SafetyAction.PROMOTE_CANDIDATE, SafetyContext(**base))
    assert not pending.allowed
    assert pending.requires_human_approval
    approved = policy.evaluate(
        SafetyAction.PROMOTE_CANDIDATE,
        SafetyContext(**base, human_approved=True),
    )
    assert approved.allowed


def test_code_execution_requires_sandbox_budget_and_approval(policy):
    context = SafetyContext(
        sandboxed=True, resource_budgeted=True, human_approved=True
    )
    assert policy.evaluate(SafetyAction.EXECUTE_CODE, context).allowed
    assert not policy.evaluate(
        SafetyAction.EXECUTE_CODE,
        SafetyContext(resource_budgeted=True, human_approved=True),
    ).allowed


def test_external_actions_must_be_reversible_scoped_and_approved(policy):
    context = SafetyContext(
        reversible=True, human_approved=True, resource_budgeted=True
    )
    assert policy.evaluate(SafetyAction.EXTERNAL_ACTION, context).allowed
    irreversible = SafetyContext(
        reversible=False, human_approved=True, resource_budgeted=True
    )
    assert not policy.evaluate(SafetyAction.EXTERNAL_ACTION, irreversible).allowed


@pytest.mark.parametrize(
    "action",
    [SafetyAction.DELETE_DATA, SafetyAction.CHANGE_SAFETY_POLICY],
)
def test_destructive_and_safety_policy_changes_are_never_autonomous(policy, action):
    assert not policy.evaluate(
        action,
        SafetyContext(human_approved=True, rollback_available=True),
    ).allowed


def test_invalid_inputs_fail_closed(policy):
    with pytest.raises(TypeError):
        policy.evaluate("execute_code", SafetyContext())
    with pytest.raises(TypeError):
        policy.evaluate(SafetyAction.READ_ONLY, object())
