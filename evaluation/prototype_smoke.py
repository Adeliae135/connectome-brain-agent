"""Run a reproducible smoke evaluation of existing prototype components.

This is an engineering/health diagnostic, not a capability benchmark. It does
not capture live sensors, train the model, or measure intelligence/AGI.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import torch

from effectors.action_executor import MotorActionExecutor
from main_agent import FullConnectomeAGIAgent


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_smoke_evaluation(
    *,
    seed: int = 135,
    hidden_dim: int = 1024,
    action_dim: int = 16,
    device: str = "auto",
    config_path: str = "configs/brain_config.yaml",
) -> dict[str, Any]:
    """Exercise model interfaces with synthetic inputs and return JSON-safe metrics."""
    if hidden_dim < 1024 or hidden_dim % 32:
        raise ValueError(
            "hidden_dim must be at least 1024 and divisible by 32 for the bundled 32-block example connectome"
        )
    if action_dim < 1:
        raise ValueError("action_dim must be positive")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    selected_device = _select_device(device)
    started = time.perf_counter()
    agent = FullConnectomeAGIAgent(
        hidden_dim=hidden_dim,
        action_dim=action_dim,
        config_path=config_path,
        data_mode="synthetic_demo",
    ).to(selected_device)
    agent.eval()

    token_ids = agent.tokenizer.encode("prototype diagnostic", add_special_tokens=True)
    tokens = torch.tensor([token_ids], dtype=torch.long, device=selected_device)

    with torch.inference_mode():
        logits = agent.forward_language_logits(tokens[:, :-1])
        screen = torch.zeros(1, hidden_dim, device=selected_device)
        camera = torch.ones(1, hidden_dim, device=selected_device) * 0.1
        audio = torch.ones(1, hidden_dim, device=selected_device) * -0.1
        fused, attention, surprise = agent.thalamus(screen, camera, audio)
        candidate_action = torch.zeros(1, action_dim, device=selected_device)
        predicted_state, value = agent.world_model.simulate_and_evaluate(
            fused, candidate_action
        )

    executor = MotorActionExecutor(dry_run=True)
    action_result = executor.execute(
        torch.zeros(1, action_dim, device=selected_device)
    )

    checks = {
        "language_logits_shape_valid": (
            logits.ndim == 3
            and logits.shape[0] == 1
            and logits.shape[1] == len(token_ids) - 1
            and logits.shape[2] == agent.tokenizer.VOCAB_SIZE
        ),
        "language_logits_finite": bool(torch.isfinite(logits).all().item()),
        "attention_shape_valid": tuple(attention.shape) == (1, 3),
        "attention_weights_sum_to_one": bool(
            torch.allclose(
                attention.sum(dim=-1),
                torch.ones(1, device=selected_device),
                atol=1e-5,
            )
        ),
        "fused_state_finite": bool(torch.isfinite(fused).all().item()),
        "world_model_output_finite": bool(torch.isfinite(predicted_state).all().item()),
        "world_model_score_finite": bool(torch.isfinite(torch.tensor(value)).item()),
        "action_executor_dry_run": action_result.startswith("MOTOR_SIGNAL_QUEUED")
        and "dry_run=True" in action_result,
    }

    elapsed = time.perf_counter() - started
    parameter_count = sum(parameter.numel() for parameter in agent.parameters())
    return {
        "schema_version": "1.0",
        "evaluation_type": "prototype_smoke_diagnostic",
        "seed": seed,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(selected_device),
        },
        "model": {
            "class": "FullConnectomeAGIAgent",
            "hidden_dim": hidden_dim,
            "action_dim": action_dim,
            "parameter_count": parameter_count,
            "config_path": str(Path(config_path)),
        },
        "checks": checks,
        "summary": {
            "passed": sum(bool(value) for value in checks.values()),
            "total": len(checks),
            "all_passed": all(checks.values()),
            "elapsed_seconds": round(elapsed, 6),
            "attention_weights": [
                round(float(value), 8) for value in attention[0].detach().cpu().tolist()
            ],
            "surprise_signal": round(float(surprise), 8),
            "world_model_score": round(float(value), 8),
            "action_result": action_result,
        },
        "interpretation": {
            "measures": [
                "module construction",
                "tensor shapes and finite numerical outputs",
                "attention normalization",
                "dry-run action interface behavior",
            ],
            "does_not_measure": [
                "task competence or language quality",
                "visual or audio recognition accuracy",
                "biological fidelity",
                "learning, memory retention, or transfer",
                "planning success or real-world autonomy",
                "general intelligence or AGI",
            ],
            "input_policy": "synthetic tensors only; no camera, microphone, screen, or system audio is accessed",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a non-AGI diagnostic smoke evaluation of the prototype."
    )
    parser.add_argument("--seed", type=int, default=135)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--action-dim", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--config", default="configs/brain_config.yaml")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)

    report = run_smoke_evaluation(
        seed=args.seed,
        hidden_dim=args.hidden_dim,
        action_dim=args.action_dim,
        device=args.device,
        config_path=args.config,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
