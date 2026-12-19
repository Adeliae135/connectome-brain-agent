"""Train the self-supervised vision autoencoder on an unlabeled image folder.

Example:
    python -m training.train_vision_autoencoder ./images --epochs 10 --device auto
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from perception.vision import FramePreprocessor, SelfSupervisedVisionEncoder, reconstruction_loss


class ImageFolderDataset(Dataset):
    def __init__(self, root: Path, image_size: int) -> None:
        import cv2
        self.cv2 = cv2
        self.paths = sorted(
            path for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )
        if not self.paths:
            raise ValueError(f"no supported images found under {root}")
        self.preprocess = FramePreprocessor(image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        frame = self.cv2.imread(str(self.paths[index]), self.cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"failed to read image: {self.paths[index]}")
        return self.preprocess(frame, {"channel_order": "BGR"}).squeeze(0)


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
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/vision_autoencoder.pt"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")

    device = choose_device(args.device)
    dataset = ImageFolderDataset(args.image_dir, args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    model = SelfSupervisedVisionEncoder(args.embedding_dim, args.image_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        samples = 0
        for images in loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(images)
            loss = reconstruction_loss(images, output)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * images.shape[0]
            samples += images.shape[0]
        print(f"epoch={epoch + 1}/{args.epochs} loss={total_loss / samples:.6f} samples={samples}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "schema_version": 1,
        "model": model.cpu().state_dict(),
        "model_config": {"embedding_dim": args.embedding_dim, "image_size": args.image_size},
        "training": {"epochs": args.epochs, "samples": len(dataset), "objective": "pixel_mse_reconstruction"},
    }, args.output)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
