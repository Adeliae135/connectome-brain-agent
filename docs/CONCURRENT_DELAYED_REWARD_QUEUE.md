# Concurrent delayed-reward queue

## Why this exists

The earlier delayed-reward benchmark runs one episode to completion before
starting the next. That is useful for a first controlled test but does not
represent overlapping experiences. This module introduces trial-ID keyed
eligibility and reward events that can arrive in either order.

## Runtime semantics

- Each trial owns an independent eligibility tensor and creation step.
- All trials share one live synaptic weight tensor.
- A reward event identifies the trial whose eligibility should receive credit.
- Eligibility decays by `exp(-elapsed_steps * dt_ms / tau_eligibility_ms)`
  between its creation and reward delivery.
- When both events are available, the update is applied to the queue's current
  shared weights. Per-trial weight snapshots are never written back, avoiding
  stale-state overwrite of updates from other trials.
- Reward-before-eligibility is buffered by trial ID and applied when the
  matching eligibility arrives. Eligibility-before-reward is retained until
  its reward arrives.
- Duplicate trial IDs, invalid tensors, non-finite modulators, and excessive
  pending queue growth are rejected explicitly.

## Benchmark conditions

`evaluation.concurrent_delayed_reward` runs a two-cue/two-action association
with one new experience every `inter_episode_steps` simulation steps.

- `aligned`: reward is routed to the originating trial ID.
- `permuted`: rewards are routed through a seeded randomized cycle, with no
  fixed points for runs containing at least two trials.
- `omitted`: no reward events or eligibility records are retained.

The benchmark sweeps reward delay, reward assignment, distractor probability,
and random seeds. It reports accuracy, final weights, applied updates, peak
pending events, and residual queue size.

## Run

```bash
python -m evaluation.concurrent_delayed_reward \
  --episodes 500 \
  --delays-steps 0 1 5 10 25 \
  --inter-episode-steps 1 \
  --seeds 7 17 27 \
  --output reports/concurrent_delayed_reward.json
```

## Scientific limitations and next work

This is a small synthetic task and a software-level credit-assignment test. The
reward-minus-running-baseline signal is an engineered modulator, not a
measurement or mechanistic model of dopamine. A randomized trial-ID mapping is
a deliberately incorrect attribution control, not biological neuromodulator
transport. Passing these tests does not establish biological equivalence,
general intelligence, or consciousness.

Next research steps should add checkpoint/resume for pending queue contents,
variable-duration and multi-step episodes, richer overlapping sensory streams,
multiple reward channels, and comparison against a matched gradient baseline.
