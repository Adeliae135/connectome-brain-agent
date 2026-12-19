# Delayed-reward learning benchmark

## Purpose

This benchmark tests whether an earlier cue/action synaptic eligibility can be
assigned credit when its reward arrives later. It is the first task-level
evaluation of `ThreeFactorSTDP`; the update-rule unit tests alone do not
establish delayed-credit learning.

## Task

- Two sensory cue populations and two action populations.
- Cue 0 maps to action 0; cue 1 maps to action 1.
- The policy samples an action from a softmax over the cue's outgoing weights.
- Correct action yields reward +1; incorrect action yields reward -1.
- Reward is delivered after a configurable delay.
- Each episode begins with fresh traces while learned weights persist.

## Compared learners

1. Fixed weights (no learning).
2. Pair-based STDP without reward modulation.
3. Eligibility-trace + three-factor STDP. Its third factor is the reward minus
   an exponential moving-average reward baseline.
4. A policy-gradient baseline trained with backpropagation and the same
   reward/baseline signal.

The reward-baseline difference is an engineered reward-prediction-error proxy.
It is not a dopamine measurement or a claim of biological equivalence.

## Measurements

- Accuracy and mean reward.
- Last-100-episode accuracy as a simple learning endpoint.
- Accuracy learning curve.
- Final weight range and fraction at bounds.
- Mean and population standard deviation across seeds at each delay.

The default delay sweep is 0, 50, 100, 250, and 500 ms. Use multiple seeds;
increase episodes and seeds for research reports.

## Run

```bash
python -m evaluation.delayed_reward_learning \
  --episodes 1000 \
  --delays-ms 0 50 100 250 500 \
  --seeds 7 17 27 \
  --output reports/delayed_reward_benchmark.json
```

## Interpretation and limitations

The benchmark is deliberately small and synthetic. A successful result would
show only that this implementation can learn this controlled association under
the tested delay conditions. It would not establish biological equivalence,
human-like cognition, consciousness, or general intelligence.

The pair-STDP control is intentionally reward-blind. The policy-gradient
reference is a reward-trained baseline but is not a perfectly matched
architecture; report this limitation alongside results. Follow-up experiments
should add shuffled reward timing, reward omission, distractor cues, variable
inter-episode intervals, parameter sweeps, and a matched feed-forward
backpropagation baseline. Do not tune on held-out seeds.
