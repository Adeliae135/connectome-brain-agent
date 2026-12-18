"""Seed-corpus training entry point backed by the shared training engine."""
from __future__ import annotations

import torch

from core.runtime import select_device
from core.tokenizer_io import UniversalByteTokenizer
from main_agent import FullConnectomeAGIAgent
from training.engine import TrainingConfig, train_language_model

CORPUS = [
    "질문: 파이썬 두 수 덧셈 코드 -> def add(a, b): return a + b",
    "목표: 화면 분석 후 파이썬 코드 생성 -> def solve(x): return x * 2",
    "상태: 정상 확인 완료 -> status = 'OK'",
]


def train_seed(epochs: int = 35, lr: float = 3e-3, device: str = "auto"):
    torch.manual_seed(42)
    selected_device = select_device(device)
    agent = FullConnectomeAGIAgent().to(selected_device)
    result = train_language_model(
        agent,
        CORPUS,
        UniversalByteTokenizer(),
        config=TrainingConfig(epochs=epochs, learning_rate=lr, seed=42),
        device=selected_device,
        checkpoint_path="checkpoints/seed_training.pt",
    )
    agent.eval()
    output, _, _ = agent.process_text_sequence(
        "질문: 파이썬 두 수 덧셈 코드 -> ", max_new_bytes=32
    )
    print(f"[Seed training] device={selected_device} epochs={epochs}")
    for metric in result.history:
        print(
            f"Epoch {metric.epoch:02d} | train={metric.train_loss:.4f} | "
            f"validation={metric.validation_loss}"
        )
    print(f"[Trained output] => {output!r}")
    return result


if __name__ == "__main__":
    train_seed()
