"""Profile real self-supervised sensory embeddings before considering sparse dispatch.

The profiler loads an existing trained checkpoint and measures activation
statistics on user-supplied image or WAV samples. It does not train a model,
modify weights, or change production execution paths.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import torch

from perception.audio import AudioPreprocessor, SelfSupervisedAudioEncoder
from perception.vision import FramePreprocessor, SelfSupervisedVisionEncoder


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
    if device.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable")
    return device


def summarize_embedding_activity(
    embeddings: torch.Tensor,
    *,
    thresholds: tuple[float, ...] = (0.0, 1e-8, 1e-6, 1e-4),
) -> dict[str, Any]:
    """Summarize exact/near-zero activity without assuming a sparsity threshold."""
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise TypeError("embeddings must be a [samples, features] tensor")
    if embeddings.shape[0] < 1 or embeddings.shape[1] < 1:
        raise ValueError("embeddings must contain at least one sample and feature")
    if not embeddings.is_floating_point():
        raise TypeError("embeddings must be floating point")
    values = embeddings.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(values).all():
        raise ValueError("embeddings contain non-finite values")
    if not thresholds or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not torch.isfinite(torch.tensor(float(value))) or value < 0
        for value in thresholds
    ):
        raise ValueError("thresholds must be a non-empty sequence of finite non-negative numbers")

    absolute = values.abs()
    activity = []
    for threshold in thresholds:
        active = absolute > float(threshold)
        counts = active.sum(dim=1).to(torch.float64)
        activity.append({
            "absolute_threshold": float(threshold),
            "active_fraction": float(active.to(torch.float64).mean().item()),
            "mean_active_features_per_sample": float(counts.mean().item()),
            "median_active_features_per_sample": float(counts.median().item()),
            "p95_active_features_per_sample": float(
                torch.quantile(counts, 0.95).item()
            ),
        })

    flattened = absolute.flatten()
    return {
        "sample_count": int(values.shape[0]),
        "feature_count": int(values.shape[1]),
        "element_count": int(values.numel()),
        "mean": float(values.mean().item()),
        "std": float(values.std(unbiased=False).item()),
        "mean_absolute": float(absolute.mean().item()),
        "median_absolute": float(torch.quantile(flattened, 0.5).item()),
        "p90_absolute": float(torch.quantile(flattened, 0.9).item()),
        "p99_absolute": float(torch.quantile(flattened, 0.99).item()),
        "max_absolute": float(absolute.max().item()),
        "activity_by_threshold": activity,
    }


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError as exc:
        raise RuntimeError(
            "this profiler requires a PyTorch version supporting "
            "torch.load(weights_only=True)"
        ) from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("checkpoint must be a schema_version=1 training checkpoint")
    if not isinstance(payload.get("model"), dict):
        raise ValueError("checkpoint must contain a model state_dict")
    if not isinstance(payload.get("model_config"), dict):
        raise ValueError("checkpoint must contain model_config")
    return payload


def _vision_embeddings(
    root: Path,
    checkpoint: dict[str, Any],
    device: torch.device,
    *,
    max_samples: int,
    batch_size: int,
) -> tuple[torch.Tensor, list[str]]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to profile vision samples") from exc

    config = checkpoint["model_config"]
    model = SelfSupervisedVisionEncoder(**config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    preprocess = FramePreprocessor(config["image_size"])
    paths = sorted(
        path for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {
            ".png", ".jpg", ".jpeg", ".bmp", ".webp"
        }
    )[:max_samples]
    if not paths:
        raise ValueError(f"no supported images found under {root}")

    batches: list[torch.Tensor] = []
    used: list[str] = []
    pending: list[torch.Tensor] = []
    with torch.no_grad():
        for path in paths:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise RuntimeError(f"failed to read image: {path}")
            pending.append(preprocess(frame, {"channel_order": "BGR"}).squeeze(0))
            used.append(str(path))
            if len(pending) == batch_size:
                batch = torch.stack(pending).to(device)
                batches.append(model.encode(batch).detach().cpu())
                pending.clear()
        if pending:
            batch = torch.stack(pending).to(device)
            batches.append(model.encode(batch).detach().cpu())
    return torch.cat(batches, dim=0), used


def _audio_embeddings(
    root: Path,
    checkpoint: dict[str, Any],
    device: torch.device,
    *,
    max_samples: int,
    batch_size: int,
) -> tuple[torch.Tensor, list[str]]:
    try:
        from scipy.io import wavfile
    except ImportError as exc:
        raise RuntimeError("SciPy is required to profile WAV samples") from exc

    config = checkpoint["model_config"]
    model = SelfSupervisedAudioEncoder(**config)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    training = checkpoint.get("training", {})
    sample_rate = int(training.get("sample_rate_hz", 16000))
    preprocess = AudioPreprocessor(sample_rate, config["window_samples"])
    paths = sorted(root.rglob("*.wav"))[:max_samples]
    if not paths:
        raise ValueError(f"no WAV files found under {root}")

    batches: list[torch.Tensor] = []
    used: list[str] = []
    pending: list[torch.Tensor] = []
    with torch.no_grad():
        for path in paths:
            rate, samples = wavfile.read(path)
            pending.append(preprocess(samples, {"sample_rate_hz": int(rate)}))
            used.append(str(path))
            if len(pending) == batch_size:
                batch = torch.stack(pending).to(device)
                batches.append(model.encode(batch).detach().cpu())
                pending.clear()
        if pending:
            batch = torch.stack(pending).to(device)
            batches.append(model.encode(batch).detach().cpu())
    return torch.cat(batches, dim=0), used


def profile_checkpoint(
    *,
    modality: str,
    checkpoint_path: Path,
    input_root: Path,
    device_name: str = "auto",
    max_samples: int = 512,
    batch_size: int = 32,
) -> dict[str, Any]:
    if modality not in {"vision", "audio"}:
        raise ValueError("modality must be vision or audio")
    if max_samples < 1 or batch_size < 1:
        raise ValueError("max_samples and batch_size must be positive")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not input_root.is_dir():
        raise NotADirectoryError(input_root)

    checkpoint = _load_checkpoint(checkpoint_path)
    device = choose_device(device_name)
    if modality == "vision":
        embeddings, samples = _vision_embeddings(
            input_root, checkpoint, device,
            max_samples=max_samples, batch_size=batch_size,
        )
    else:
        embeddings, samples = _audio_embeddings(
            input_root, checkpoint, device,
            max_samples=max_samples, batch_size=batch_size,
        )

    return {
        "benchmark": "real_sensory_embedding_activity_profile",
        "schema_version": 1,
        "modality": modality,
        "device": str(device),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
        },
        "checkpoint": str(checkpoint_path),
        "model_config": checkpoint["model_config"],
        "training_metadata": checkpoint.get("training", {}),
        "input_root": str(input_root),
        "samples": samples,
        "activity": summarize_embedding_activity(embeddings),
        "interpretation": (
            "Activity thresholds are descriptive only. They are not a dispatch "
            "policy or evidence that sparse execution is faster."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modality", required=True, choices=("vision", "audio"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--max-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = profile_checkpoint(
        modality=args.modality,
        checkpoint_path=args.checkpoint,
        input_root=args.input_dir,
        device_name=args.device,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
