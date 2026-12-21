import torch
from torch import nn
import pytest

from core.tokenizer_io import UniversalByteTokenizer
from training.engine import TrainingConfig, deterministic_split, train_language_model


class TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size=260, hidden_dim=16):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward_language_logits(self, token_ids):
        return self.output(self.embedding(token_ids))


def test_split_is_deterministic_and_keeps_training_examples():
    examples = ["one", "two", "three", "four", "five"]
    first = deterministic_split(examples, 0.2, 123)
    second = deterministic_split(examples, 0.2, 123)
    assert first == second
    train, validation = first
    assert train and validation
    assert set(train).isdisjoint(validation)
    assert sorted(train + validation) == list(range(len(examples)))


def test_single_example_uses_training_only():
    train, validation = deterministic_split(["only"], 0.2, 1)
    assert train == [0]
    assert validation == []


def test_training_engine_masks_padding_and_returns_metrics():
    torch.manual_seed(7)
    model = TinyLanguageModel()
    examples = ["a", "a much longer example", "another", "short"]
    result = train_language_model(
        model,
        examples,
        UniversalByteTokenizer(),
        config=TrainingConfig(epochs=2, batch_size=2, validation_fraction=0.25, seed=9),
        device="cpu",
    )
    assert len(result.history) == 2
    assert result.validation_indices
    assert all(item.train_tokens > 0 for item in result.history)
    assert all(item.validation_tokens > 0 for item in result.history)
    assert all(item.train_loss >= 0 for item in result.history)
    assert all(item.validation_loss is not None for item in result.history)
    assert result.runtime["backend"] == "cpu"
    assert len(result.dataset_sha256) == 64


def test_invalid_examples_and_config_fail_closed():
    with pytest.raises(ValueError, match="non-empty"):
        train_language_model(TinyLanguageModel(), ["  "], UniversalByteTokenizer(), device="cpu")
    with pytest.raises(ValueError, match="epochs"):
        TrainingConfig(epochs=0)
    with pytest.raises(ValueError, match="validation_fraction"):
        TrainingConfig(validation_fraction=1.0)


def test_checkpoint_contains_training_provenance(tmp_path):
    model = TinyLanguageModel()
    target = tmp_path / "nested" / "trained.pt"
    result = train_language_model(
        model,
        ["alpha", "beta", "gamma"],
        UniversalByteTokenizer(),
        config=TrainingConfig(epochs=1, batch_size=2, validation_fraction=0.33),
        device="cpu",
        checkpoint_path=target,
    )
    assert target.is_file()
    assert result.checkpoint_path == str(target)
    payload = torch.load(target, map_location="cpu", weights_only=True)
    metadata = payload["metadata"]
    assert metadata["purpose"] == "unified_language_model_training"
    assert metadata["dataset_sha256"] == result.dataset_sha256
    assert metadata["train_indices"] == list(result.train_indices)
    assert metadata["validation_indices"] == list(result.validation_indices)
