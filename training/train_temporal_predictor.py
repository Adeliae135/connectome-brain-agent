"""Train temporal predictors from precomputed vision or audio session embeddings.

Input directory: one .pt file per recording/session. Each file contains either
a floating tensor [steps, embedding_dim] or a mapping with an "embeddings"
tensor. Sessions are split before windows are built to prevent temporal leakage.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from perception.temporal_prediction import (
    TemporalEmbeddingPredictor,
    build_temporal_windows,
    persistence_baseline_mse,
    split_session_ids,
    temporal_prediction_loss,
)


def load_embedding_sessions(root: Path) -> dict[str, torch.Tensor]:
    paths = sorted(root.glob("*.pt"))
    if len(paths) < 2:
        raise ValueError("at least two session .pt files are required")
    sessions: dict[str, torch.Tensor] = {}
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, torch.Tensor):
            embeddings = payload
        elif isinstance(payload, Mapping) and isinstance(payload.get("embeddings"), torch.Tensor):
            embeddings = payload["embeddings"]
        else:
            raise TypeError(f"{path} must contain a tensor or a mapping with an embeddings tensor")
        if embeddings.ndim != 2 or not embeddings.is_floating_point():
            raise ValueError(f"{path} embeddings must be floating point [steps, embedding_dim]")
        if not torch.isfinite(embeddings).all():
            raise ValueError(f"{path} contains non-finite embeddings")
        sessions[path.stem] = embeddings.detach().to(dtype=torch.float32).contiguous()
    dimensions = {value.shape[1] for value in sessions.values()}
    if len(dimensions) != 1:
        raise ValueError("all session files must use the same embedding dimension")
    return sessions


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def build_split_windows(
    sessions: dict[str, torch.Tensor], *, context_length: int, horizon: int,
    stride: int, validation_fraction: float, seed: int,
):
    train_ids, validation_ids = split_session_ids(
        tuple(sessions), validation_fraction=validation_fraction, seed=seed
    )
    train = build_temporal_windows(
        {key: sessions[key] for key in train_ids},
        context_length=context_length, horizon=horizon, stride=stride,
    )
    validation = build_temporal_windows(
        {key: sessions[key] for key in validation_ids},
        context_length=context_length, horizon=horizon, stride=stride,
    )
    return train, validation, train_ids, validation_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embedding_dir", type=Path)
    parser.add_argument("--modality", choices=("vision", "audio"), required=True)
    parser.add_argument("--encoder-id", required=True, help="encoder checkpoint/version used to create the embeddings")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/temporal_predictor.pt"))
    parser.add_argument("--context-length", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.context_length, args.horizon, args.stride, args.hidden_dim, args.epochs, args.batch_size) <= 0:
        parser.error("context, horizon, stride, hidden dimension, epochs, and batch size must be positive")
    if args.learning_rate <= 0 or not 0 < args.validation_fraction < 1:
        parser.error("learning rate must be positive and validation fraction must be between 0 and 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    sessions = load_embedding_sessions(args.embedding_dir)
    train, validation, train_ids, validation_ids = build_split_windows(
        sessions, context_length=args.context_length, horizon=args.horizon,
        stride=args.stride, validation_fraction=args.validation_fraction, seed=args.seed,
    )
    device = choose_device(args.device)
    model = TemporalEmbeddingPredictor(
        embedding_dim=train.contexts.shape[-1], hidden_dim=args.hidden_dim, horizon=args.horizon
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_loader = DataLoader(
        TensorDataset(train.contexts, train.targets),
        batch_size=args.batch_size, shuffle=True,
    )
    validation_contexts = validation.contexts.to(device)
    validation_targets = validation.targets.to(device)
    baseline = float(persistence_baseline_mse(validation_contexts, validation_targets))

    best_validation = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        total = count = 0
        for contexts, targets in train_loader:
            contexts, targets = contexts.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = temporal_prediction_loss(model(contexts), targets)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * contexts.shape[0]
            count += contexts.shape[0]
        model.eval()
        with torch.no_grad():
            predictions = model(validation_contexts)
            validation_loss = float(temporal_prediction_loss(predictions, validation_targets))
        if validation_loss < best_validation:
            best_validation = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(
            f"epoch={epoch + 1}/{args.epochs} train_mse={total / count:.6f} "
            f"validation_mse={validation_loss:.6f} persistence_mse={baseline:.6f}"
        )

    if best_state is None:
        raise RuntimeError("training did not produce a finite checkpoint")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema_version": 1,
        "model": best_state,
        "model_config": {
            "embedding_dim": train.contexts.shape[-1],
            "hidden_dim": args.hidden_dim,
            "horizon": args.horizon,
            "context_length": args.context_length,
        },
        "experiment": {
            "modality": args.modality,
            "encoder_id": args.encoder_id,
            "train_sessions": list(train_ids),
            "validation_sessions": list(validation_ids),
            "train_windows": int(train.contexts.shape[0]),
            "validation_windows": int(validation.contexts.shape[0]),
            "best_validation_mse": best_validation,
            "persistence_baseline_mse": baseline,
            "beats_persistence": best_validation < baseline,
            "seed": args.seed,
            "device": str(device),
            "torch_version": torch.__version__,
        },
    }, args.output)
    print(f"saved={args.output} beats_persistence={best_validation < baseline}")


if __name__ == "__main__":
    main()
