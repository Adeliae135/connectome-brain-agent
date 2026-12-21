import pytest
import torch
from torch import nn

from evaluation.task_benchmark import TaskExample, evaluate_language_tasks


class StubAgent(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(()))
        self.calls = []

    def process_text_sequence(self, prompt, max_new_bytes=128):
        self.calls.append((prompt, max_new_bytes))
        return ({"sum": "4", "hello": "Hello world"}[prompt], None, None)


def test_heldout_benchmark_reports_exact_match_and_category_metrics():
    model = StubAgent()
    tasks = [
        TaskExample("t1", "arithmetic", "sum", "4", split="test", source="fixture-v1"),
        TaskExample("t2", "language", "hello", "hello world", split="test"),
        TaskExample("train-1", "language", "hello", "not used", split="train"),
    ]
    report = evaluate_language_tasks(model, tasks, split="test", max_new_bytes=12)
    assert report["summary"]["task_count"] == 2
    assert report["summary"]["exact_match_accuracy"] == 1.0
    assert report["by_category"]["arithmetic"]["exact_match_accuracy"] == 1.0
    assert report["dataset_sha256"]
    assert len(model.calls) == 2


def test_benchmark_restores_training_mode():
    model = StubAgent()
    model.train()
    evaluate_language_tasks(
        model,
        [TaskExample("t1", "x", "sum", "4")],
    )
    assert model.training


def test_benchmark_rejects_invalid_or_missing_split():
    with pytest.raises(ValueError, match="unique"):
        evaluate_language_tasks(
            StubAgent(),
            [
                TaskExample("same", "x", "sum", "4"),
                TaskExample("same", "y", "hello", "Hello world"),
            ],
        )
    with pytest.raises(ValueError, match="no tasks"):
        evaluate_language_tasks(
            StubAgent(),
            [TaskExample("train-1", "x", "sum", "4", split="train")],
        )


def test_task_example_validates_split():
    with pytest.raises(ValueError, match="split"):
        TaskExample("x", "cat", "p", "e", split="dev")
