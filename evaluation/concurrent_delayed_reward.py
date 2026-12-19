"""Concurrent trial-ID delayed-reward benchmark for three-factor learning.

Unlike the preceding single-trial benchmark, multiple experiences can be
active at once. Rewards are queued independently and joined to trial-local
eligibility by ID; shared weights are updated at reward-delivery time.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from core.delayed_reward_queue import DelayedRewardQueue
from core.eligibility_traces import ThreeFactorSTDP, ThreeFactorSTDPParameters


@dataclass(frozen=True)
class ConcurrentRewardConfig:
    episodes: int = 500
    delay_steps: int = 5
    inter_episode_steps: int = 1
    dt_ms: float = 10.0
    temperature: float = 0.35
    baseline_rate: float = 0.05
    reward_condition: str = "aligned"
    distractor_probability: float = 0.0
    distractor_gain: float = 0.5
    seed: int = 7

    def __post_init__(self) -> None:
        for name in ("episodes", "inter_episode_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.delay_steps, bool) or not isinstance(self.delay_steps, int) or self.delay_steps < 0:
            raise ValueError("delay_steps must be a non-negative integer")
        for name in ("dt_ms", "temperature", "baseline_rate", "distractor_probability", "distractor_gain"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.dt_ms <= 0 or self.temperature <= 0:
            raise ValueError("dt_ms and temperature must be positive")
        if not 0 < self.baseline_rate <= 1:
            raise ValueError("baseline_rate must be in (0, 1]")
        if self.reward_condition not in ("aligned", "permuted", "omitted"):
            raise ValueError("reward_condition must be aligned, permuted, or omitted")
        if not 0 <= self.distractor_probability <= 1 or self.distractor_gain < 0:
            raise ValueError("invalid distractor settings")


def _deranged_trial_targets(episodes: int, generator: torch.Generator) -> list[int]:
    """Create a seeded randomized cycle with no fixed points when n > 1."""
    if episodes == 1:
        return [0]
    order = torch.randperm(episodes, generator=generator).tolist()
    targets = [0] * episodes
    for index, source in enumerate(order):
        targets[source] = order[(index + 1) % episodes]
    return targets


def _sample_action(logits: torch.Tensor, temperature: float, generator: torch.Generator) -> int:
    probabilities = torch.softmax(logits / temperature, dim=0)
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


def run_concurrent_trial(config: ConcurrentRewardConfig) -> dict[str, Any]:
    """Run overlapping episodes and report queue and learning diagnostics."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)
    weights = torch.full((1, 4), 0.5, dtype=torch.float32)
    queue = DelayedRewardQueue(
        weights,
        learning_rate=0.15,
        tau_eligibility_ms=500.0,
        dt_ms=config.dt_ms,
        weight_min=0.0,
        weight_max=1.0,
        max_pending=max(100, config.episodes * 2),
    )
    pre_indices = torch.tensor([0, 0, 1, 1], dtype=torch.int64)
    post_indices = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
    plasticity = ThreeFactorSTDP(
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
    targets = _deranged_trial_targets(config.episodes, generator)
    events: list[tuple[int, int, int, float]] = []
    event_sequence = 0
    baseline = 0.0
    correct: list[int] = []
    rewards: list[float] = []
    applied = 0
    peak_pending = 0
    pending_statuses = {"awaiting_reward": 0, "awaiting_eligibility": 0}

    def deliver_due(now_step: int) -> None:
        nonlocal applied
        while events and events[0][0] <= now_step:
            due_step, _, target_trial, modulator = heapq.heappop(events)
            result = queue.deliver_reward(
                str(target_trial), modulator, current_step=due_step
            )
            if result.applied:
                applied += 1
            else:
                pending_statuses[result.status] += 1

    for trial_id in range(config.episodes):
        current_step = trial_id * config.inter_episode_steps
        deliver_due(current_step)
        cue = int(torch.randint(0, 2, (1,), generator=generator).item())
        distractor_active = bool(torch.rand((), generator=generator).item() < config.distractor_probability)
        logits = queue.weights.reshape(2, 2)[cue].clone()
        if distractor_active:
            logits = logits + config.distractor_gain * queue.weights.reshape(2, 2)[1 - cue]
        action = _sample_action(logits, config.temperature, generator)
        reward = 1.0 if action == cue else -1.0
        advantage = reward - baseline
        correct.append(int(action == cue))
        rewards.append(reward)

        pre = torch.zeros((1, 2), dtype=torch.bool)
        post = torch.zeros((1, 2), dtype=torch.bool)
        pre[0, cue] = True
        if distractor_active:
            pre[0, 1 - cue] = True
        post[0, action] = True
        local_state = plasticity.initial_state(1, 2, 2, initial_weights=queue.weights.reshape(-1))
        local_state = plasticity.step(pre, torch.zeros_like(post), local_state, dt_ms=config.dt_ms).state
        local_state = plasticity.step(torch.zeros_like(pre), post, local_state, dt_ms=config.dt_ms).state
        trial_eligibility = local_state.eligibility

        if config.reward_condition != "omitted":
            queue.record_eligibility(str(trial_id), trial_eligibility, current_step=current_step)
            target_trial = trial_id if config.reward_condition == "aligned" else targets[trial_id]
            heapq.heappush(
                events,
                (current_step + config.delay_steps, event_sequence, target_trial, advantage),
            )
            event_sequence += 1
        baseline += config.baseline_rate * (reward - baseline)
        peak_pending = max(peak_pending, queue.pending_count + len(events))
        deliver_due(current_step)
        peak_pending = max(peak_pending, queue.pending_count + len(events))

    while events:
        due_step, _, target_trial, modulator = heapq.heappop(events)
        result = queue.deliver_reward(str(target_trial), modulator, current_step=due_step)
        if result.applied:
            applied += 1
        else:
            pending_statuses[result.status] += 1

    accuracy = sum(correct) / len(correct)
    tail = correct[-min(100, len(correct)):]
    return {
        "config": asdict(config),
        "accuracy": accuracy,
        "last_100_accuracy": sum(tail) / len(tail),
        "mean_reward": sum(rewards) / len(rewards),
        "final_weights": queue.weights.reshape(2, 2).tolist(),
        "scheduled_reward_events": config.episodes if config.reward_condition != "omitted" else 0,
        "applied_updates": applied,
        "pending_at_end": queue.pending_count,
        "peak_pending": peak_pending,
        "queue_pending_peak": queue.peak_pending,
        "awaiting_reward_events": pending_statuses["awaiting_reward"],
        "awaiting_eligibility_events": pending_statuses["awaiting_eligibility"],
        "reward_condition": config.reward_condition,
        "trial_id_mapping": "identity" if config.reward_condition == "aligned" else ("seeded_derangement_cycle" if config.reward_condition == "permuted" else "none"),
    }


def run_concurrent_benchmark(
    *,
    episodes: int = 500,
    delays_steps: tuple[int, ...] = (0, 1, 5, 10, 25),
    inter_episode_steps: int = 1,
    seeds: tuple[int, ...] = (7, 17, 27),
    reward_conditions: tuple[str, ...] = ("aligned", "permuted", "omitted"),
    distractor_probabilities: tuple[float, ...] = (0.0, 0.5),
) -> dict[str, Any]:
    if not delays_steps or not seeds or not reward_conditions or not distractor_probabilities:
        raise ValueError("all benchmark sweep dimensions must be non-empty")
    trials: list[dict[str, Any]] = []
    for delay in delays_steps:
        for condition in reward_conditions:
            for distractor in distractor_probabilities:
                for seed in seeds:
                    trials.append(run_concurrent_trial(ConcurrentRewardConfig(
                        episodes=episodes,
                        delay_steps=delay,
                        inter_episode_steps=inter_episode_steps,
                        reward_condition=condition,
                        distractor_probability=distractor,
                        seed=seed,
                    )))
    summaries = []
    for delay in delays_steps:
        for condition in reward_conditions:
            for distractor in distractor_probabilities:
                selected = [t for t in trials if t["config"]["delay_steps"] == delay
                            and t["reward_condition"] == condition
                            and t["config"]["distractor_probability"] == distractor]
                values = [t["last_100_accuracy"] for t in selected]
                mean = sum(values) / len(values)
                variance = sum((value - mean) ** 2 for value in values) / len(values)
                summaries.append({
                    "delay_steps": delay,
                    "reward_condition": condition,
                    "distractor_probability": distractor,
                    "mean_last_100_accuracy": mean,
                    "std_last_100_accuracy": math.sqrt(variance),
                    "seeds": len(values),
                    "mean_applied_updates": sum(t["applied_updates"] for t in selected) / len(selected),
                    "mean_peak_pending": sum(t["peak_pending"] for t in selected) / len(selected),
                })
    return {
        "benchmark": "concurrent_trial_id_delayed_reward_v1",
        "semantics": {
            "eligibility": "Each trial owns an independent eligibility trace derived from its cue/action events.",
            "weights": "All trials share one online weight tensor. A reward update is applied to current weights at delivery; stale per-trial weight snapshots are never restored.",
            "aligned": "Reward event is routed to the same trial ID.",
            "permuted": "Reward events are routed through a seeded randomized cycle (a derangement when there are at least two trials).",
            "omitted": "No reward event is delivered and no eligibility is retained.",
            "limitations": ["Synthetic two-cue/two-action task only.", "The modulator is a reward-minus-running-baseline proxy, not a dopamine model.", "A randomized trial-ID mapping is a controlled misattribution condition, not a model of biological neuromodulator transport."],
        },
        "trials": trials,
        "summary": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--delays-steps", type=int, nargs="+", default=[0, 1, 5, 10, 25])
    parser.add_argument("--inter-episode-steps", type=int, default=1)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 27])
    parser.add_argument("--reward-conditions", nargs="+", default=["aligned", "permuted", "omitted"])
    parser.add_argument("--distractor-probabilities", type=float, nargs="+", default=[0.0, 0.5])
    parser.add_argument("--output", type=Path, default=Path("reports/concurrent_delayed_reward.json"))
    args = parser.parse_args()
    result = run_concurrent_benchmark(
        episodes=args.episodes,
        delays_steps=tuple(args.delays_steps),
        inter_episode_steps=args.inter_episode_steps,
        seeds=tuple(args.seeds),
        reward_conditions=tuple(args.reward_conditions),
        distractor_probabilities=tuple(args.distractor_probabilities),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
