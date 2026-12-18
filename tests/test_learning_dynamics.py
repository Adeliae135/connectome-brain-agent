import pytest
import torch
from torch import nn

from evaluation.learning_dynamics import evaluate_learning_dynamics
from evaluation.task_benchmark import TaskExample


class SnapshotAgent(nn.Module):
    def __init__(self, responses):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.responses = responses

    def process_text_sequence(self, prompt, max_new_bytes=128):
        return (self.responses[prompt], None, None)


def test_learning_dynamics_measures_retention_forgetting_and_transfer():
    before = SnapshotAgent({"old-a": "A", "old-b": "B", "new-a": "wrong"})
    after = SnapshotAgent({"old-a": "A", "old-b": "wrong", "new-a": "new"})
    retention = [
        TaskExample("r1", "memory", "old-a", "A", split="test"),
        TaskExample("r2", "memory", "old-b", "B", split="test"),
    ]
    transfer = [TaskExample("x1", "transfer", "new-a", "new", split="transfer")]
    report = evaluate_learning_dynamics(
        before, after, retention, transfer, bootstrap_samples=500, seed=3
    )
    assert report["retention"]["before_accuracy"] == 1.0
    assert report["retention"]["after_accuracy"] == 0.5
    assert report["retention"]["forgetting_amount"] == 0.5
    assert report["retention"]["accuracy_delta"] == -0.5
    assert report["transfer"]["post_learning_accuracy"] == 1.0
    assert report["bootstrap"]["seed"] == 3


def test_learning_dynamics_reports_improvement_without_forgetting():
    before = SnapshotAgent({"old": "wrong", "new": "new"})
    after = SnapshotAgent({"old": "correct", "new": "new"})
    retention = [TaskExample("r", "memory", "old", "correct", split="test")]
    transfer = [TaskExample("x", "transfer", "new", "new", split="transfer")]
    report = evaluate_learning_dynamics(
        before, after, retention, transfer, bootstrap_samples=100
    )
    assert report["retention"]["accuracy_delta"] == 1.0
    assert report["retention"]["forgetting_amount"] == 0.0


def test_learning_dynamics_rejects_split_leakage_and_duplicate_ids():
    model = SnapshotAgent({"p": "a"})
    with pytest.raises(ValueError, match="split"):
        evaluate_learning_dynamics(
            model, model,
            [TaskExample("r", "memory", "p", "a", split="validation")],
            [TaskExample("x", "transfer", "p", "a", split="transfer")],
        )
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_learning_dynamics(
            model, model,
            [TaskExample("same", "memory", "p", "a", split="test")],
            [TaskExample("same", "transfer", "p", "a", split="transfer")],
        )


def test_learning_dynamics_requires_sufficient_bootstrap_samples():
    model = SnapshotAgent({"p": "a"})
    with pytest.raises(ValueError, match="100"):
        evaluate_learning_dynamics(
            model, model,
            [TaskExample("r", "memory", "p", "a", split="test")],
            [TaskExample("x", "transfer", "p", "a", split="transfer")],
            bootstrap_samples=10,
        )
