# Continual-learning evaluation

`evaluation.learning_dynamics.evaluate_learning_dynamics` compares two model
snapshots around a learning event.

## Inputs

- `model_before`: model snapshot before the learning event.
- `model_after`: model snapshot after the learning event.
- `retention_tasks`: fixed task set labelled `split="test"`, evaluated on
  both snapshots.
- `transfer_tasks`: separate task set labelled `split="transfer"`, evaluated
  only on the post-learning snapshot.

Task IDs must be unique within each set and disjoint between retention and
transfer. The caller is responsible for keeping transfer examples out of
training and for preserving the same task manifest across experiments.

## Outputs

- Before/after exact-match accuracy on retained tasks.
- Paired task-level changes and aggregate accuracy delta.
- Forgetting amount, defined as `max(0, before_accuracy - after_accuracy)`.
- Deterministic percentile bootstrap 95% interval for the paired task delta.
- Post-learning transfer accuracy and dataset fingerprints.

The bootstrap resamples task-level paired outcomes. It quantifies uncertainty
over the supplied task sample; it does not account for model-seed variance,
training-run variance, or dataset construction bias. A single before/after
comparison does not establish that training caused a change. Controlled
multi-seed runs and fixed training budgets are required for that claim.

## Example

```python
from evaluation.learning_dynamics import evaluate_learning_dynamics

report = evaluate_learning_dynamics(
    model_before, model_after, retention_tasks, transfer_tasks
)
```

This is a measurable continual-learning diagnostic, not evidence of biological
plasticity, semantic understanding, or AGI.
