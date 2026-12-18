"""Pre/post-learning retention, forgetting, and transfer measurements."""
from __future__ import annotations

import random
import statistics
from typing import Any, Sequence

from evaluation.task_benchmark import TaskExample, evaluate_language_tasks


def _validate_tasks(tasks: Sequence[TaskExample], expected_split: str) -> None:
    if not tasks:
        raise ValueError(f"{expected_split} tasks must not be empty")
    ids = [task.task_id for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{expected_split} task IDs must be unique")
    if any(task.split != expected_split for task in tasks):
        raise ValueError(f"all tasks must use split={expected_split!r}")


def _bootstrap_mean_interval(values: Sequence[float], *, samples: int, seed: int) -> list[float]:
    """Deterministic percentile interval for the mean of paired task deltas."""
    if not values:
        raise ValueError("bootstrap values must not be empty")
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choices(values, k=len(values))) for _ in range(samples)]
    means.sort()
    return [
        means[max(0, int(0.025 * (samples - 1)))],
        means[min(samples - 1, int(0.975 * (samples - 1)))],
    ]


def evaluate_learning_dynamics(
    model_before: Any,
    model_after: Any,
    retention_tasks: Sequence[TaskExample],
    transfer_tasks: Sequence[TaskExample],
    *,
    max_new_bytes: int = 128,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare snapshots on fixed old-task and separate transfer-task sets.

    This evaluates snapshots; it does not perform training or prove that a
    training event caused any observed change.
    """
    if bootstrap_samples < 100:
        raise ValueError("bootstrap_samples must be at least 100")
    if max_new_bytes < 1:
        raise ValueError("max_new_bytes must be positive")
    _validate_tasks(retention_tasks, "test")
    _validate_tasks(transfer_tasks, "transfer")
    if {task.task_id for task in retention_tasks} & {task.task_id for task in transfer_tasks}:
        raise ValueError("retention and transfer task IDs must be disjoint")

    before = evaluate_language_tasks(
        model_before, retention_tasks, split="test", max_new_bytes=max_new_bytes
    )
    after = evaluate_language_tasks(
        model_after, retention_tasks, split="test", max_new_bytes=max_new_bytes
    )
    transfer = evaluate_language_tasks(
        model_after, transfer_tasks, split="transfer", max_new_bytes=max_new_bytes
    )

    before_by_id = {item["task_id"]: item for item in before["records"]}
    after_by_id = {item["task_id"]: item for item in after["records"]}
    if before_by_id.keys() != after_by_id.keys():
        raise RuntimeError("pre/post retention evaluations returned different task IDs")

    paired_deltas = [
        float(after_by_id[key]["exact_match"]) - float(before_by_id[key]["exact_match"])
        for key in sorted(before_by_id)
    ]
    delta = statistics.fmean(paired_deltas)
    interval = _bootstrap_mean_interval(paired_deltas, samples=bootstrap_samples, seed=seed)
    before_accuracy = before["summary"]["exact_match_accuracy"]
    after_accuracy = after["summary"]["exact_match_accuracy"]

    return {
        "schema_version": "1.0",
        "evaluation_type": "continual_learning_snapshot_comparison",
        "retention": {
            "task_count": len(retention_tasks),
            "before_accuracy": before_accuracy,
            "after_accuracy": after_accuracy,
            "accuracy_delta": delta,
            "forgetting_amount": max(0.0, -delta),
            "paired_delta_ci_95": interval,
            "task_level_deltas": [
                {
                    "task_id": key,
                    "before_exact_match": before_by_id[key]["exact_match"],
                    "after_exact_match": after_by_id[key]["exact_match"],
                    "delta": float(after_by_id[key]["exact_match"])
                    - float(before_by_id[key]["exact_match"]),
                }
                for key in sorted(before_by_id)
            ],
            "dataset_sha256": before["dataset_sha256"],
        },
        "transfer": {
            "task_count": len(transfer_tasks),
            "post_learning_accuracy": transfer["summary"]["exact_match_accuracy"],
            "mean_character_f1": transfer["summary"]["mean_character_f1"],
            "dataset_sha256": transfer["dataset_sha256"],
        },
        "bootstrap": {
            "method": "paired_task_delta_percentile",
            "samples": bootstrap_samples,
            "seed": seed,
            "confidence_level": 0.95,
        },
        "interpretation": {
            "positive_accuracy_delta": "performance improved on previously evaluated tasks",
            "negative_accuracy_delta": "performance regressed on previously evaluated tasks",
            "forgetting_amount": "max(0, before_accuracy - after_accuracy)",
            "transfer": "post-learning performance on the separately labelled transfer set",
            "limitations": [
                "confidence intervals quantify task-sample uncertainty only",
                "results depend on task quality, task count, and split provenance",
                "this comparison does not establish causality without controlled training and baseline runs",
                "transfer accuracy is not proof of broad domain generalization",
                "no biological fidelity or AGI claim follows from these metrics",
            ],
        },
    }
