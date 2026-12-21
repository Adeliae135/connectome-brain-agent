"""Train the raw-waveform self-supervised audio autoencoder on WAV files."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from torch.utils.data import DataLoader, Dataset, Subset

from perception.audio import AudioPreprocessor, SelfSupervisedAudioEncoder, audio_reconstruction_loss


class WavFolderDataset(Dataset):
    def __init__(self, root: Path, sample_rate_hz: int, window_samples: int) -> None:
        self.paths = sorted(root.rglob("*.wav"))
        if len(self.paths) < 2:
            raise ValueError("at least two WAV files are required for train/validation split")
        self.preprocess = AudioPreprocessor(sample_rate_hz, window_samples)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        rate, samples = wavfile.read(self.paths[index])
        return self.preprocess(samples, {"sample_rate_hz": int(rate)})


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/audio_autoencoder.pt"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--window-samples", type=int, default=16000)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.sample_rate, args.window_samples, args.embedding_dim) <= 0:
        parser.error("epochs, batch size, sample rate, window samples, and embedding dimension must be positive")
    if args.window_samples < 256 or not 0 < args.validation_fraction < 1:
        parser.error("window samples must be >= 256 and validation fraction between 0 and 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = WavFolderDataset(args.audio_dir, args.sample_rate, args.window_samples)
    order = list(range(len(dataset)))
    random.Random(args.seed).shuffle(order)
    validation_count = min(len(order) - 1, max(1, round(len(order) * args.validation_fraction)))
    validation_indices, train_indices = order[:validation_count], order[validation_count:]
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(Subset(dataset, validation_indices), batch_size=args.batch_size)

    device = choose_device(args.device)
    model = SelfSupervisedAudioEncoder(args.embedding_dim, args.window_samples).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    for epoch in range(args.epochs):
        model.train()
        train_total = train_count = 0
        for waveforms in train_loader:
            waveforms = waveforms.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = audio_reconstruction_loss(waveforms, model(waveforms))
            loss.backward()
            optimizer.step()
            train_total += float(loss.detach()) * waveforms.shape[0]
            train_count += waveforms.shape[0]
        model.eval()
        validation_total = validation_count_seen = 0
        with torch.no_grad():
            for waveforms in validation_loader:
                waveforms = waveforms.to(device)
                loss = audio_reconstruction_loss(waveforms, model(waveforms))
                validation_total += float(loss) * waveforms.shape[0]
                validation_count_seen += waveforms.shape[0]
        print(
            f"epoch={epoch + 1}/{args.epochs} "
            f"train_loss={train_total / train_count:.6f} "
            f"validation_loss={validation_total / validation_count_seen:.6f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema_version": 1,
        "model": model.cpu().state_dict(),
        "model_config": {"embedding_dim": args.embedding_dim, "window_samples": args.window_samples},
        "training": {
            "epochs": args.epochs, "files": len(dataset), "train_files": len(train_indices),
            "validation_files": len(validation_indices), "seed": args.seed,
            "sample_rate_hz": args.sample_rate,
            "objective": "waveform_mse_plus_multiresolution_log_stft",
            "device": str(device), "torch_version": torch.__version__,
        },
    }, args.output)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
