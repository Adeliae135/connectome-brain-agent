from evolution.adversarial_curriculum import AdversarialSelfPlayEngine


def test_generated_skill_is_quarantined_not_marked_trusted():
    engine = AdversarialSelfPlayEngine(hidden_dim=8)
    code = "def add(a, b):\n    return a + b\n"
    assert engine.register_verified_skill("addition", code)
    skill = engine.skill_library[0]
    assert skill["trust_status"] == "quarantined"
    assert skill["source"] == "model_generated"


def test_skill_registration_rejects_missing_or_oversized_provenance_payload():
    engine = AdversarialSelfPlayEngine(hidden_dim=8)
    code = "def add(a, b):\n    return a + b\n"
    assert not engine.register_verified_skill("", code)
    assert not engine.register_verified_skill("task", code, source="")
    assert not engine.register_verified_skill("task", code * 20_000)


def test_static_ast_screening_is_not_execution_or_trust_promotion():
    engine = AdversarialSelfPlayEngine(hidden_dim=8)
    code = "def safe_name():\n    return 1\n"
    assert engine.verify_code_in_sandbox(code) == 1.0
    assert engine.register_verified_skill("task", code)
    assert engine.skill_library[0]["trust_status"] != "trusted"
