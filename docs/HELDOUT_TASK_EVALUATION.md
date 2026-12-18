# Held-out task evaluation

The `evaluation.task_benchmark` module adds a reproducible task-level
measurement alongside the existing prototype smoke diagnostic.

## Task format

Each `TaskExample` records a unique ID, category, prompt, expected response,
split, and source label. Evaluation is restricted to one predeclared
`validation`, `test`, or `transfer` split. Training examples are never
silently evaluated as held-out examples.

## Metrics

- Unicode-normalized exact-match accuracy.
- Character-level F1 as a lightweight lexical-overlap measure.
- Per-category accuracy and overlap.
- Per-example, mean, and median generation latency.
- SHA-256 fingerprint of the complete task manifest.

Example:

```python
from evaluation.task_benchmark import TaskExample, evaluate_language_tasks

tasks = [
    TaskExample("sum-001", "arithmetic", "2 + 2?", "4", split="test",
                source="curated-v1"),
]
report = evaluate_language_tasks(agent, tasks, split="test")
```

The model must expose `process_text_sequence(prompt, max_new_bytes=...)`.
Evaluation uses the model's existing greedy generation path and restores its
prior train/eval mode after completion.

## Scientific limits and next gates

Character overlap is not semantic equivalence. This benchmark does not establish
reasoning, grounding, perception, biological fidelity, or AGI. It only measures
the task cases actually supplied. The next evaluation increment should add
pre/post-learning task matrices for retention and forgetting, and a separately
curated transfer split with group-level leakage controls and confidence
intervals. Dataset provenance and split policy must be reviewed before results
are used as capability claims.
