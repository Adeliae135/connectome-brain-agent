"""Held-out task evaluation for the brain-inspired language model.

This benchmark measures exact response behavior on explicitly labelled tasks.
It is not an AGI, grounding, or biological-fidelity benchmark.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import statistics
import time
import unicodedata
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch


@dataclass(frozen=True)
class TaskExample:
    task_id: str
    category: str
    prompt: str
    expected: str
    split: str = "test"
    source: str = "unspecified"

    def __post_init__(self) -> None:
        for name in ("task_id", "category", "prompt", "expected", "split", "source"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.split not in {"train", "validation", "test", "transfer"}:
            raise ValueError("split must be train, validation, test, or transfer")


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _character_f1(prediction: str, expected: str) -> float:
    pred = list(_normalize(prediction))
    gold = list(_normalize(expected))
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    # Multiset overlap avoids requiring optional third-party NLP packages.
    from collections import Counter

    overlap = sum((Counter(pred) & Counter(gold)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2.0 * precision * recall / (precision + recall)


def _dataset_hash(tasks: Iterable[TaskExample]) -> str:
    payload = [asdict(task) for task in tasks]
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def evaluate_language_tasks(
    model: Any,
    tasks: Iterable[TaskExample],
    *,
    split: str = "test",
    max_new_bytes: int = 128,
) -> dict[str, Any]:
    """Evaluate a model's greedy text interface on one predeclared split.

    The model must implement process_text_sequence(prompt, max_new_bytes=...).
    Its return value must be a tuple whose first item is generated text.
    """
    if split not in {"validation", "test", "transfer"}:
        raise ValueError("evaluation split must be validation, test, or transfer")
    if max_new_bytes < 1:
        raise ValueError("max_new_bytes must be positive")

    all_tasks = list(tasks)
    if not all_tasks:
        raise ValueError("tasks must not be empty")
    ids = [task.task_id for task in all_tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("task_id values must be unique")
    selected = [task for task in all_tasks if task.split == split]
    if not selected:
        raise ValueError(f"no tasks found for split={split!r}")

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()

    records: list[dict[str, Any]] = []
    category_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    try:
        with torch.inference_mode():
            for task in selected:
                started = time.perf_counter()
                result = model.process_text_sequence(
                    task.prompt, max_new_bytes=max_new_bytes
                )
                elapsed = time.perf_counter() - started
                if not isinstance(result, tuple) or not result:
                    raise TypeError("process_text_sequence must return a non-empty tuple")
                prediction = result[0]
                if not isinstance(prediction, str):
                    raise TypeError("the first process_text_sequence result must be text")
                normalized_prediction = _normalize(prediction)
                normalized_expected = _normalize(task.expected)
                record = {
                    "task_id": task.task_id,
                    "category": task.category,
                    "source": task.source,
                    "prediction": prediction,
                    "expected": task.expected,
                    "exact_match": normalized_prediction == normalized_expected,
                    "character_f1": _character_f1(prediction, task.expected),
                    "latency_seconds": elapsed,
                }
                records.append(record)
                category_records[task.category].append(record)
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    latencies = [record["latency_seconds"] for record in records]
    category_metrics = {}
    for category, items in sorted(category_records.items()):
        category_metrics[category] = {
            "count": len(items),
            "exact_match_accuracy": sum(item["exact_match"] for item in items) / len(items),
            "mean_character_f1": statistics.fmean(item["character_f1"] for item in items),
        }

    parameter = next(iter(model.parameters()), None) if hasattr(model, "parameters") else None
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "device": str(parameter.device) if parameter is not None else "unknown",
    }
    exact = sum(record["exact_match"] for record in records)
    return {
        "schema_version": "1.0",
        "evaluation_type": "heldout_language_task_benchmark",
        "split": split,
        "dataset_sha256": _dataset_hash(all_tasks),
        "environment": environment,
        "summary": {
            "task_count": len(records),
            "exact_match_count": exact,
            "exact_match_accuracy": exact / len(records),
            "mean_character_f1": statistics.fmean(r["character_f1"] for r in records),
            "mean_latency_seconds": statistics.fmean(latencies),
            "median_latency_seconds": statistics.median(latencies),
            "all_metrics_finite": all(
                math.isfinite(r["character_f1"]) and math.isfinite(r["latency_seconds"])
                for r in records
            ),
        },
        "by_category": category_metrics,
        "records": records,
        "interpretation": {
            "measures": [
                "greedy response exact match after Unicode normalization",
                "character-level overlap",
                "per-task generation latency",
                "held-out category breakdown",
            ],
            "does_not_measure": [
                "semantic equivalence beyond character overlap",
                "factual grounding or sensory perception",
                "continual-learning retention or transfer unless a separately curated transfer split is supplied",
                "biological fidelity, broad reasoning, autonomy, or AGI",
            ],
        },
    }
