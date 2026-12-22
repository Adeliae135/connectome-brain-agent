import torch

from core.safety_policy import SafetyContext, SafetyPolicyError
from evolution.adversarial_curriculum import AdversarialSelfPlayEngine


def test_generated_skill_is_quarantined_with_source_and_policy_version():
    engine = AdversarialSelfPlayEngine(hidden_dim=8)
    code = "def add(a, b):\n    return a + b\n"

    assert engine.register_verified_skill("addition", code)

    skill = engine.skill_library[0]
    assert skill["trust_status"] == "quarantined"
    assert skill["source"] == "model_generated"
    assert skill["policy_version"] == engine.safety_policy.VERSION
    assert skill["code"] == code


def test_skill_registration_rejects_missing_or_oversized_metadata():
    engine = AdversarialSelfPlayEngine(hidden_dim=8)
    code = "def add(a, b):\n    return a + b\n"

    assert not engine.register_verified_skill("", code)
    assert not engine.register_verified_skill("addition", code, source="")
    assert not engine.register_verified_skill("addition", code, source="x" * 257)
    assert not engine.register_verified_skill("addition", code * 20_000)


def test_static_ast_screening_is_not_execution_or_trust_promotion():
    engine = AdversarialSelfPlayEngine(hidden_dim=8)
    code = "def safe_name():\n    return 1\n"

    assert engine.verify_code_in_sandbox(code) == 1.0
    assert engine.register_verified_skill("task", code)
    assert engine.skill_library[0]["trust_status"] == "quarantined"
    assert not hasattr(engine, "execute_skill")



def test_proposer_training_requires_an_isolated_candidate_context():
    engine = AdversarialSelfPlayEngine(hidden_dim=8)
    optimizer = torch.optim.AdamW(engine.proposer.parameters(), lr=1e-3)
    seed = torch.ones(2, 8)

    try:
        engine.train_proposer_step(seed, 0.5, optimizer)
    except SafetyPolicyError as exc:
        assert exc.action.value == "update_candidate"
    else:
        raise AssertionError("training without candidate isolation must fail closed")

    reward = engine.train_proposer_step(
        seed,
        0.5,
        optimizer,
        safety_context=SafetyContext(
            provenance_present=True,
            candidate_isolated=True,
            rollback_available=True,
            resource_budgeted=True,
            target_is_live=False,
        ),
    )
    assert reward == 1.0
