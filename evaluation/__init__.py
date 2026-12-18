"""Evaluation tools for the brain-inspired research prototype."""

from evaluation.learning_dynamics import evaluate_learning_dynamics
from evaluation.task_benchmark import TaskExample, evaluate_language_tasks

__all__ = [
    "TaskExample",
    "evaluate_language_tasks",
    "evaluate_learning_dynamics",
]
