"""Train a shared visual/audio embedding space from timestamp-paired sessions.

Each .pt file stores one recording session with visual/audio embeddings and
their Unix-nanosecond timestamps. Session-level splitting prevents recording
leakage. Timestamp coincidence supplies weak, uncertainty-weighted positives.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from perception.cross_modal_association import (
    CrossModalAssociativeEncoder,
    build_cross_modal_pairs,
    cross_modal_retrieval_accuracy,
    symmetric_association_loss,
)
from perception.temporal_prediction import split_session_ids


def load_sessions(root: Path) -> dict[str, Mapping[str, torch.Tensor]]:
    paths = sorted(root.glob("*.pt"))
    if len(paths) < 2:
        raise ValueError("at least two independent session .pt files are required")
    sessions = {}
    required = {"visual_embeddings", "audio_embeddings", "visual_timestamps_ns", "audio_timestamps_ns"}
    optional = {"visual_uncertainty_ns", "audio_uncertainty_ns"}
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, Mapping) or not required.issubset(payload):
            raise TypeError(f"{path} must contain {sorted(required)}")
        if set(payload) - required - optional:
            raise ValueError(f"{path} contains unsupported fields")
        if any(not isinstance(value, torch.Tensor) for value in payload.values()):
            raise TypeError(f"{path} fields must all be tensors")
        sessions[path.stem] = payload
    return sessions


def _concatenate_batches(batches):
    return {
        "visual": torch.cat([batch.visual for batch in batches]),
        "audio": torch.cat([batch.audio for batch in batches]),
        "confidence": torch.cat([batch.confidence for batch in batches]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/cross_modal_association.pt"))
    parser.add_argument("--tolerance-ns", type=int, default=100_000_000)
    parser.add_argument("--shared-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if args.tolerance_ns < 0 or min(args.shared_dim, args.hidden_dim, args.epochs, args.batch_size) <= 0:
        parser.error("tolerance must be non-negative and dimensions/epochs/batch size positive")
    if args.learning_rate <= 0 or args.temperature <= 0 or not 0 < args.validation_fraction < 1:
        parser.error("learning rate and temperature must be positive; validation fraction must be in (0, 1)")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    sessions = load_sessions(args.session_dir)
    train_ids, validation_ids = split_session_ids(
        tuple(sessions), validation_fraction=args.validation_fraction, seed=args.seed
    )
    train_batch = build_cross_modal_pairs(
        {key: sessions[key] for key in train_ids}, tolerance_ns=args.tolerance_ns
    )
    validation_batch = build_cross_modal_pairs(
        {key: sessions[key] for key in validation_ids}, tolerance_ns=args.tolerance_ns
    )
    if train_batch.visual.shape[0] < 2 or validation_batch.visual.shape[0] < 2:
        raise ValueError("training and validation splits must each contain at least two matched pairs")

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"
        )
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested but unavailable")

    model = CrossModalAssociativeEncoder(
        train_batch.visual.shape[1], train_batch.audio.shape[1],
        shared_dim=args.shared_dim, hidden_dim=args.hidden_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_data = TensorDataset(train_batch.visual, train_batch.audio, train_batch.confidence)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, drop_last=False)
    validation_visual = validation_batch.visual.to(device)
    validation_audio = validation_batch.audio.to(device)
    validation_confidence = validation_batch.confidence.to(device)
    best_loss = float("inf")
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        total_loss = total_pairs = 0
        for visual, audio, confidence in loader:
            if visual.shape[0] < 2:
                continue
            visual, audio, confidence = visual.to(device), audio.to(device), confidence.to(device)
            optimizer.zero_grad(set_to_none=True)
            visual_z, audio_z = model(visual, audio)
            loss = symmetric_association_loss(
                visual_z, audio_z, confidence, temperature=args.temperature
            )
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * visual.shape[0]
            total_pairs += visual.shape[0]
        if total_pairs == 0:
            raise ValueError("no training batch contained at least two pairs; increase batch size or data")
        model.eval()
        with torch.no_grad():
            vz, az = model(validation_visual, validation_audio)
            validation_loss = float(symmetric_association_loss(
                vz, az, validation_confidence, temperature=args.temperature
            ))
            retrieval = cross_modal_retrieval_accuracy(vz, az)
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(
            f"epoch={epoch + 1}/{args.epochs} train_loss={total_loss / total_pairs:.6f} "
            f"validation_loss={validation_loss:.6f} "
            f"visual_to_audio_top1={retrieval[0]:.4f} audio_to_visual_top1={retrieval[1]:.4f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema_version": 1,
        "model": best_state,
        "model_config": {
            "visual_dim": train_batch.visual.shape[1],
            "audio_dim": train_batch.audio.shape[1],
            "shared_dim": args.shared_dim,
            "hidden_dim": args.hidden_dim,
        },
        "experiment": {
            "train_sessions": list(train_ids),
            "validation_sessions": list(validation_ids),
            "train_pairs": int(train_batch.visual.shape[0]),
            "validation_pairs": int(validation_batch.visual.shape[0]),
            "timestamp_tolerance_ns": args.tolerance_ns,
            "mean_train_pair_confidence": float(train_batch.confidence.mean()),
            "best_validation_loss": best_loss,
            "seed": args.seed,
            "device": str(device),
            "torch_version": torch.__version__,
        },
    }, args.output)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
