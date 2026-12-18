import torch

from evaluation.prototype_smoke import run_smoke_evaluation


def test_smoke_evaluation_reports_only_diagnostic_checks():
    report = run_smoke_evaluation(
        seed=7,
        hidden_dim=1024,
        action_dim=8,
        device="cpu",
    )

    assert report["evaluation_type"] == "prototype_smoke_diagnostic"
    assert report["summary"]["all_passed"]
    assert report["summary"]["passed"] == report["summary"]["total"]
    assert report["checks"]["attention_weights_sum_to_one"]
    assert report["checks"]["action_executor_dry_run"]
    assert "general intelligence or AGI" in report["interpretation"]["does_not_measure"]
    assert "synthetic tensors only" in report["interpretation"]["input_policy"]


def test_smoke_evaluation_rejects_dimensions_incompatible_with_example_connectome():
    import pytest

    with pytest.raises(ValueError, match="at least 1024"):
        run_smoke_evaluation(hidden_dim=512, device="cpu")


def test_smoke_evaluation_is_seed_reproducible_for_model_outputs():
    first = run_smoke_evaluation(seed=19, hidden_dim=1024, action_dim=8, device="cpu")
    second = run_smoke_evaluation(seed=19, hidden_dim=1024, action_dim=8, device="cpu")

    assert first["summary"]["attention_weights"] == second["summary"]["attention_weights"]
    assert first["summary"]["world_model_score"] == second["summary"]["world_model_score"]
