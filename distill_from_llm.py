"""Teacher-text distillation entry point backed by the shared training engine."""
from __future__ import annotations

import os

from core.runtime import select_device
from core.tokenizer_io import UniversalByteTokenizer
from main_agent import FullConnectomeAGIAgent
from training.engine import TrainingConfig, train_language_model


def load_teacher_samples(teacher_name: str | None = None) -> list[str]:
    if teacher_name:
        try:
            from transformers import pipeline

            pipe = pipeline("text-generation", model=teacher_name, device_map="auto")
            prompts = [
                "파이썬 퀵소트 함수 작성:",
                "비동기 파일 읽기 코드:",
                "이진 탐색 구현:",
            ]
            return [
                pipe(prompt, max_new_tokens=64, return_full_text=True)[0]["generated_text"]
                for prompt in prompts
            ]
        except Exception as exc:
            raise RuntimeError(f"Teacher model could not be loaded: {exc}") from exc
    return [
        "질문: 파이썬 두 수 덧셈 코드 -> def add(a, b): return a + b",
        "질문: 리스트 합계 코드 -> def total(arr): return sum(arr)",
        "목표: 화면 분석 후 파이썬 코드 생성 -> def solve(x): return x * 2",
    ]


def run_distillation(
    teacher_name: str | None = None,
    epochs: int = 20,
    lr: float = 2e-3,
    device: str = "auto",
):
    samples = load_teacher_samples(teacher_name)
    selected_device = select_device(device)
    agent = FullConnectomeAGIAgent().to(selected_device)
    result = train_language_model(
        agent,
        samples,
        UniversalByteTokenizer(),
        config=TrainingConfig(epochs=epochs, learning_rate=lr, seed=43),
        device=selected_device,
        checkpoint_path="checkpoints/teacher_distillation.pt",
    )
    print(f"[Distillation] device={selected_device} teacher={teacher_name or 'built-in demo'}")
    for metric in result.history:
        print(
            f"Epoch {metric.epoch:02d} | train={metric.train_loss:.4f} | "
            f"validation={metric.validation_loss}"
        )
    print(f"[Distillation] saved: {result.checkpoint_path}")
    return result


if __name__ == "__main__":
    run_distillation(os.environ.get("TEACHER_LLM"))
