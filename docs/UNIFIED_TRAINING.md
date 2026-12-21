# Unified training engine (PR #28)

## Purpose

`training.engine.train_language_model` is the shared causal-language-model
training path for seed corpora and teacher-generated text. Dataset acquisition,
teacher loading, and model construction remain caller responsibilities.

## Guarantees

- Deterministic example-level train/validation split from an explicit seed.
- At least one training example is retained; a one-example dataset has no
  validation split and is reported as such.
- Variable-length byte-token sequences are padded with the tokenizer's PAD ID.
- PAD target positions are excluded from cross-entropy loss.
- Loss is normalized by the number of non-padding target tokens.
- Finite-loss and finite-gradient checks; gradient clipping.
- Per-epoch training and validation loss, token counts, and gradient norm.
- Dataset SHA-256, split indices, config, and runtime metadata in reports and
  topology-aware checkpoints.
- Uses the canonical CUDA -> MPS -> CPU device selector.

## Usage

```python
from core.tokenizer_io import UniversalByteTokenizer
from training.engine import TrainingConfig, train_language_model

result = train_language_model(
    model,
    examples,
    UniversalByteTokenizer(),
    config=TrainingConfig(epochs=10, batch_size=4, seed=123),
    device="auto",
    checkpoint_path="checkpoints/experiment.pt",
)
print(result.to_dict())
```

The seed and teacher scripts are now thin data/model front ends and call this
same engine. They write separate checkpoint files to avoid silently overwriting
one another.

## Scientific limitations

This is supervised next-token training, not a biologically fitted learning rule.
Teacher text is not independent ground truth. A falling training loss does not
establish language competence. This stage does not yet measure retention,
catastrophic forgetting, transfer, calibration, or task success; those require
held-out task suites and pre/post-learning comparisons in a later evaluation
stage. No real empirical connectome data is created or implied by this engine.

## Current data caveat

The repository's default model configuration is empirical-first. Training still
requires the declared empirical datasets and valid provenance manifests, or an
explicit synthetic-demo configuration for engineering tests. The engine does
not silently switch data modes.
