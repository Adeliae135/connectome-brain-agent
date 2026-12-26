# Held-out episode transfer: no established contextual superiority

This is a controlled engineering experiment, not evidence of biological
behavior, general reasoning, or superiority to an LLM. It retains the pinned
33-node source-derived graph from the FlyWire audit and the same LIF parameters.
Only three undriven neurons form output symbols.

Three predeclared four-bin motifs have shared cues. Four complete motif-order
permutations are training-only, two other permutations are test-only. Each
training order has four independent jittered repetitions, each test order six.
Training pulse jitter is drawn deterministically from 0–10 steps; test jitter
from 12–25 steps with a different seed. Circuit state resets between all episodes,
and context history resets while preserving training memory. Scoring excludes
the first two bins of every episode for every model, including baselines.
The observer cannot see current or future stimulus identities; the oracle
baseline intentionally sees the currently scheduled stimulus group. The
phase baseline knows bin index, but is fitted on training data only. Shuffle
control permutes output symbols separately within each training episode,
preserving frequencies but disrupting chronological transitions. Training is
frozen in all test episodes.

Actual source graph: 16 train/12 test episodes, 202/147 undriven spikes,
120 comparable held-out prediction bins. No recurrence: zero undriven
spikes in either split; constant-silence 100% is not an informative result.
All dense/sparse voltage, synaptic state and spike trajectories match exactly.

| Predictor | Correct / 120 | Balanced accuracy | Correct / accepted |
|---|---:|---:|---:|
| Train-only majority | 36 | 33.3% | 0 / 0 |
| Train-only phase | 36 | 31.4% | 24 / 84 |
| Stimulus oracle | 48 | 40.3% | 36 / 96 |
| Depth one | 33 | 26.6% | 0 / 0 |
| Depth two | 63 | 49.8% | 36 / 72 |
| Shuffled depth two | 60 | 52.7% | 0 / 0 |

Depth two exceeds depth one in forced accuracy, but fails to outperform the
shuffled control in balanced accuracy and only half of accepted predictions
are correct. The earlier 87.5% repeated-sequence score does not transfer.
No promotion, confidence improvement, anatomical superiority or
generalization claim. Per-episode accuracy counts are retained; no
confidence intervals treating correlated bins as independent samples.
The experiment uses known stimulus motifs in new ordering and jitter, not
entirely novel stimuli or animal behavior. No source IDs, edge rows,
or raw trace published. Reproduce from the source-pinned local audit:
`python -m evaluation.flywire_episode_transfer --audit <audit.json> --output <new-summary.json>`.
