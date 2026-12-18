"""Deterministic causal-language-model training shared by all data front ends.

This engine deliberately does not create the model or acquire datasets. Callers
must provide a model, tokenizer, and provenance-labelled text examples.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from core.runtime import runtime_info, select_device


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 4
    learning_rate: float = 2e-3
    weight_decay: float = 1e-2
    validation_fraction: float = 0.2
    seed: int = 42
    gradient_clip_norm: float = 1.0

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.learning_rate <= 0 or not math.isfinite(self.learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        if self.weight_decay < 0 or not math.isfinite(self.weight_decay):
            raise ValueError("weight_decay must be finite and non-negative")
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in [0, 1)")
        if self.gradient_clip_norm <= 0 or not math.isfinite(self.gradient_clip_norm):
            raise ValueError("gradient_clip_norm must be finite and positive")


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    validation_loss: float | None
    train_tokens: int
    validation_tokens: int
    gradient_norm: float


@dataclass(frozen=True)
class TrainingResult:
    history: tuple[EpochMetrics, ...]
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    dataset_sha256: str
    runtime: dict[str, Any]
    checkpoint_path: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "history": [asdict(item) for item in self.history],
            "train_indices": list(self.train_indices),
            "validation_indices": list(self.validation_indices),
            "dataset_sha256": self.dataset_sha256,
            "runtime": self.runtime,
            "checkpoint_path": self.checkpoint_path,
        }


def deterministic_split(
    examples: Sequence[str], validation_fraction: float, seed: int
) -> tuple[list[int], list[int]]:
    """Split at example granularity, keeping at least one training example."""
    if not examples:
        raise ValueError("examples must not be empty")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    indices = list(range(len(examples)))
    random.Random(seed).shuffle(indices)
    if len(indices) < 2 or validation_fraction == 0:
        return indices, []
    validation_count = min(len(indices) - 1, max(1, int(round(len(indices) * validation_fraction))))
    validation = sorted(indices[:validation_count])
    train = sorted(indices[validation_count:])
    return train, validation


def _dataset_fingerprint(examples: Sequence[str]) -> str:
    encoded = json.dumps(list(examples), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _encode_examples(examples: Sequence[str], tokenizer: Any) -> list[list[int]]:
    sequences: list[list[int]] = []
    for index, text in enumerate(examples):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"example {index} must be a non-empty string")
        tokens = tokenizer.encode(text, add_special_tokens=True)
        if len(tokens) < 2:
            raise ValueError(f"example {index} must encode to at least two tokens")
        sequences.append([int(token) for token in tokens])
    return sequences


def _make_batch(
    sequences: Sequence[list[int]], indices: Sequence[int], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, int]:
    selected = [sequences[index] for index in indices]
    max_input_length = max(len(sequence) - 1 for sequence in selected)
    inputs = torch.full((len(selected), max_input_length), pad_id, dtype=torch.long)
    targets = torch.full((len(selected), max_input_length), pad_id, dtype=torch.long)
    token_count = 0
    for row, sequence in enumerate(selected):
        input_tokens = sequence[:-1]
        target_tokens = sequence[1:]
        length = len(input_tokens)
        inputs[row, :length] = torch.tensor(input_tokens, dtype=torch.long)
        targets[row, :length] = torch.tensor(target_tokens, dtype=torch.long)
        token_count += length
    return inputs.to(device), targets.to(device), token_count


def _evaluate(
    model: torch.nn.Module,
    sequences: Sequence[list[int]],
    indices: Sequence[int],
    *,
    tokenizer: Any,
    batch_size: int,
    device: torch.device,
) -> tuple[float | None, int]:
    if not indices:
        return None, 0
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            inputs, targets, token_count = _make_batch(
                sequences, batch_indices, tokenizer.PAD_ID, device
            )
            logits = model.forward_language_logits(inputs)
            if logits.shape[:2] != targets.shape:
                raise ValueError("model logits sequence dimensions do not match target tokens")
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=tokenizer.PAD_ID,
                reduction="sum",
            )
            if not torch.isfinite(loss_sum):
                raise FloatingPointError("non-finite validation loss")
            total_loss += float(loss_sum.item())
            total_tokens += token_count
    return total_loss / total_tokens, total_tokens


def train_language_model(
    model: torch.nn.Module,
    examples: Sequence[str],
    tokenizer: Any,
    *,
    config: TrainingConfig | None = None,
    device: str | torch.device | None = "auto",
    checkpoint_path: str | Path | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> TrainingResult:
    """Train a causal LM with deterministic sample splits and PAD-masked loss.

    A checkpoint is written only after all epochs complete successfully. This
    function does not claim retention or transfer: those require separate
    pre/post-task evaluation datasets and are intentionally out of scope here.
    """
    cfg = config or TrainingConfig()
    if not examples:
        raise ValueError("examples must not be empty")
    sequences = _encode_examples(examples, tokenizer)
    train_indices, validation_indices = deterministic_split(
        examples, cfg.validation_fraction, cfg.seed
    )
    selected_device = select_device(device)
    model.to(selected_device)
    active_optimizer = optimizer or torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    if not isinstance(active_optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")

    history: list[EpochMetrics] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = list(train_indices)
        random.Random(cfg.seed + epoch).shuffle(order)
        epoch_loss = 0.0
        epoch_tokens = 0
        max_gradient_norm = 0.0
        for start in range(0, len(order), cfg.batch_size):
            batch_indices = order[start : start + cfg.batch_size]
            inputs, targets, token_count = _make_batch(
                sequences, batch_indices, tokenizer.PAD_ID, selected_device
            )
            active_optimizer.zero_grad(set_to_none=True)
            logits = model.forward_language_logits(inputs)
            if logits.shape[:2] != targets.shape:
                raise ValueError("model logits sequence dimensions do not match target tokens")
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=tokenizer.PAD_ID,
                reduction="sum",
            )
            loss = loss_sum / token_count
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.gradient_clip_norm
            )
            if not torch.isfinite(torch.as_tensor(grad_norm)):
                active_optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("non-finite gradient norm")
            active_optimizer.step()
            epoch_loss += float(loss_sum.detach().item())
            epoch_tokens += token_count
            max_gradient_norm = max(max_gradient_norm, float(grad_norm.detach().item()))

        validation_loss, validation_tokens = _evaluate(
            model, sequences, validation_indices, tokenizer=tokenizer,
            batch_size=cfg.batch_size, device=selected_device,
        )
        history.append(EpochMetrics(
            epoch=epoch,
            train_loss=epoch_loss / epoch_tokens,
            validation_loss=validation_loss,
            train_tokens=epoch_tokens,
            validation_tokens=validation_tokens,
            gradient_norm=max_gradient_norm,
        ))

    saved_path = None
    if checkpoint_path is not None:
        from runtime.persistence import RuntimeCheckpointStore

        target = Path(checkpoint_path).expanduser()
        RuntimeCheckpointStore(target).save(
            model,
            optimizer=active_optimizer,
            metadata={
                "purpose": "unified_language_model_training",
                "training_config": asdict(cfg),
                "dataset_sha256": _dataset_fingerprint(examples),
                "train_indices": train_indices,
                "validation_indices": validation_indices,
            },
        )
        saved_path = str(target)

    return TrainingResult(
        history=tuple(history),
        train_indices=tuple(train_indices),
        validation_indices=tuple(validation_indices),
        dataset_sha256=_dataset_fingerprint(examples),
        runtime=runtime_info(selected_device).to_dict(),
        checkpoint_path=saved_path,
    )
