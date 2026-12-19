"""Controlled delayed-reward cue/action learning benchmark.

Compares fixed weights, reward-independent pair STDP, reward-modulated
eligibility-trace STDP, and a policy-gradient (backpropagation) baseline.
The task is a two-cue/two-action deterministic association with stochastic
policy sampling. Reward is +1 for a correct action and -1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from core.eligibility_traces import ThreeFactorSTDP, ThreeFactorSTDPParameters
from core.synaptic_plasticity import PairSTDP, PairSTDPParameters


LEARNERS = ("fixed", "pair_stdp", "three_factor", "policy_gradient")


@dataclass(frozen=True)
class DelayedRewardConfig:
    episodes: int = 1000
    delay_ms: float = 100.0
    dt_ms: float = 10.0
    temperature: float = 0.35
    baseline_rate: float = 0.05
    seed: int = 7

    def __post_init__(self) -> None:
        if isinstance(self.episodes, bool) or not isinstance(self.episodes, int) or self.episodes < 1:
            raise ValueError("episodes must be a positive integer")
        for name in ("delay_ms", "dt_ms", "temperature"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.delay_ms < 0 or self.dt_ms <= 0 or self.temperature <= 0:
            raise ValueError("delay_ms must be non-negative; dt_ms and temperature must be positive")
        if not 0.0 < self.baseline_rate <= 1.0:
            raise ValueError("baseline_rate must be in (0, 1]")


def _sample_action(logits: torch.Tensor, temperature: float, generator: torch.Generator) -> tuple[int, torch.Tensor]:
    log_probs = torch.log_softmax(logits / temperature, dim=0)
    action = int(torch.multinomial(log_probs.exp(), 1, generator=generator).item())
    return action, log_probs


def run_trial(
    learner: str,
    config: DelayedRewardConfig,
    *,
    record_curve: bool = True,
) -> dict[str, Any]:
    """Run one seeded trial and return task and synaptic diagnostics."""
    if learner not in LEARNERS:
        raise ValueError(f"learner must be one of {LEARNERS}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)

    weights = torch.full((2, 2), 0.5, dtype=torch.float32)
    if learner == "policy_gradient":
        policy_weights = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.float32))
        optimizer = torch.optim.SGD([policy_weights], lr=0.08)
    else:
        policy_weights = None
        optimizer = None

    pre_indices = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    post_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    three_factor = ThreeFactorSTDP(
        pre_indices,
        post_indices,
        ThreeFactorSTDPParameters(
            tau_plus_ms=20.0,
            tau_minus_ms=20.0,
            tau_eligibility_ms=500.0,
            a_plus=0.5,
            a_minus=0.5,
            learning_rate=0.15,
            weight_min=0.0,
            weight_max=1.0,
        ),
    )
    pair = PairSTDP(
        pre_indices,
        post_indices,
        PairSTDPParameters(
            tau_plus_ms=20.0,
            tau_minus_ms=20.0,
            a_plus=0.02,
            a_minus=0.02,
            weight_min=0.0,
            weight_max=1.0,
        ),
    )
    baseline = 0.0
    correct_history: list[int] = []
    reward_history: list[float] = []
    delay_steps = int(round(config.delay_ms / config.dt_ms))

    for _ in range(config.episodes):
        cue = int(torch.randint(0, 2, (1,), generator=generator).item())
        logits = policy_weights[cue] if policy_weights is not None else weights[cue]
        action, log_probs = _sample_action(logits, config.temperature, generator)
        reward = 1.0 if action == cue else -1.0
        advantage = reward - baseline
        correct_history.append(int(action == cue))
        reward_history.append(reward)

        if learner == "three_factor":
            state = three_factor.initial_state(
                1, 2, 2, initial_weights=weights.reshape(-1)
            )
            pre = torch.zeros((1, 2), dtype=torch.bool)
            post = torch.zeros((1, 2), dtype=torch.bool)
            pre[0, cue] = True
            post[0, action] = True
            state = three_factor.step(pre, torch.zeros_like(post), state, dt_ms=config.dt_ms).state
            if delay_steps == 0:
                state = three_factor.step(
                    torch.zeros_like(pre), post, state,
                    dt_ms=config.dt_ms, modulator=advantage,
                ).state
            else:
                state = three_factor.step(
                    torch.zeros_like(pre), post, state, dt_ms=config.dt_ms
                ).state
                for _delay in range(delay_steps - 1):
                    state = three_factor.step(
                        torch.zeros_like(pre), torch.zeros_like(post), state,
                        dt_ms=config.dt_ms,
                    ).state
                state = three_factor.step(
                    torch.zeros_like(pre), torch.zeros_like(post), state,
                    dt_ms=config.dt_ms, modulator=advantage,
                ).state
            weights = state.weights.reshape(2, 2).detach().clone()
        elif learner == "pair_stdp":
            state = pair.initial_state(1, 2, 2, initial_weights=weights.reshape(-1))
            pre = torch.zeros((1, 2), dtype=torch.bool)
            post = torch.zeros((1, 2), dtype=torch.bool)
            pre[0, cue] = True
            post[0, action] = True
            state, _ = pair.step(pre, torch.zeros_like(post), state, dt_ms=config.dt_ms)
            state, _ = pair.step(torch.zeros_like(pre), post, state, dt_ms=config.dt_ms)
            weights = state.weights.reshape(2, 2).detach().clone()
        elif learner == "policy_gradient":
            assert policy_weights is not None and optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            loss = -float(advantage) * log_probs[action]
            loss.backward()
            optimizer.step()

        baseline += config.baseline_rate * (reward - baseline)

    accuracy = sum(correct_history) / len(correct_history)
    block_size = max(1, config.episodes // 10)
    curve = [
        sum(correct_history[start : start + block_size])
        / len(correct_history[start : start + block_size])
        for start in range(0, config.episodes, block_size)
    ] if record_curve else []
    final_weights = policy_weights.detach() if policy_weights is not None else weights
    saturation = None if learner == "policy_gradient" else float(
        ((final_weights <= 1e-6) | (final_weights >= 1.0 - 1e-6)).float().mean().item()
    )
    return {
        "learner": learner,
        "config": asdict(config),
        "accuracy": accuracy,
        "mean_reward": sum(reward_history) / len(reward_history),
        "last_100_accuracy": sum(correct_history[-100:]) / len(correct_history[-100:]),
        "learning_curve": curve,
        "final_weights": final_weights.tolist(),
        "weight_min": float(final_weights.min().item()),
        "weight_max": float(final_weights.max().item()),
        "weight_saturation_fraction": saturation,
        "delay_steps": delay_steps,
    }


def run_benchmark(
    *,
    episodes: int = 1000,
    delays_ms: tuple[float, ...] = (0.0, 50.0, 100.0, 250.0, 500.0),
    seeds: tuple[int, ...] = (7, 17, 27),
) -> dict[str, Any]:
    """Run all learner/delay/seed combinations and aggregate results."""
    if not delays_ms or not seeds:
        raise ValueError("delays_ms and seeds must not be empty")
    trials: list[dict[str, Any]] = []
    for delay in delays_ms:
        for seed in seeds:
            for learner in LEARNERS:
                config = DelayedRewardConfig(episodes=episodes, delay_ms=delay, seed=seed)
                trials.append(run_trial(learner, config))

    summaries = []
    for delay in delays_ms:
        for learner in LEARNERS:
            values = [
                trial["last_100_accuracy"]
                for trial in trials
                if trial["config"]["delay_ms"] == delay and trial["learner"] == learner
            ]
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            summaries.append({
                "delay_ms": delay,
                "learner": learner,
                "mean_last_100_accuracy": mean,
                "std_last_100_accuracy": math.sqrt(variance),
                "seeds": len(values),
            })
    return {
        "benchmark": "two_cue_two_action_delayed_reward_v1",
        "task": {
            "description": "Two cues map deterministically to matching actions; reward is +1 for correct and -1 for incorrect.",
            "reward_timing": "Reward is delivered after the selected action and configured delay.",
            "modulator": "reward minus an exponential moving-average reward baseline; this is an engineered prediction-error proxy, not a dopamine model.",
            "limitations": [
                "Small synthetic task; not evidence of biological equivalence or general intelligence.",
                "The policy-gradient baseline is a reward-trained backpropagation reference, not a matched architecture in every detail.",
                "The pair-STDP control receives no reward signal by design.",
            ],
        },
        "trials": trials,
        "summary": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--delays-ms", type=float, nargs="+", default=[0, 50, 100, 250, 500])
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--output", type=Path, default=Path("delayed_reward_benchmark.json"))
    args = parser.parse_args()
    result = run_benchmark(
        episodes=args.episodes,
        delays_ms=tuple(args.delays_ms),
        seeds=tuple(args.seeds),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
