# Timing-aware context: exploratory improvement with poor confidence transfer

This research-only observer uses the pinned 33-neuron source-derived graph
and earlier held-out episode protocol, with new deterministic seeds and
disjoint jitter: 0–15 train, 16–25 validation, 26–40 test (steps).
It uses 3 training orders (15 episodes), one validation order (6 episodes),
and 2 test orders (12 episodes). Circuit state resets each episode.
The observed target is still the active undriven-neuron set per bin; past
neuron activity is additionally encoded by firing presence in four
quarter-bins. No target-time timing or stimulus identity is used by the
candidate. The context count distributions back off to coarse one/two
symbol context and the train-only unigram prior. The shrinkage coefficient
is selected from 2, 8, 32 and timed/coarse variants by validation Brier
loss; confidence threshold from 0.6–0.9 must meet 20% coverage and 80%
accepted accuracy on validation or else abstain. No training or hyperparameter
selection on held-out test. Same six test comparisons use one trace.

Validation chose timing features with shrinkage 8 and threshold 0.6.
Actual 120 held-out comparable bins:
| Observer | Forced correct | Balanced accuracy | Correct / accepted | Brier |
|---|---:|---:|---:|---:|
| Exact two-symbol | 27 | 27.7% | 12/30 | — |
| Shuffled exact two-symbol | 18 | 24.6% | 6/15 | — |
| Phase baseline | 30 | 27.3% | 6/48 | — |
| Current-stimulus oracle | 18 | 18.9% | 12/84 | — |
| Matched coarse backoff | 30 | 32.7% | 3/6 | 0.80620 |
| Selected timing backoff | 39 | 35.7% | 3/6 | 0.76020 |

The candidate improves over matched coarse in this new engineered test,
but validation-calibrated acceptance fails on test (50% accuracy at
5% coverage, below the chosen qualification criteria). No promotion.
This separate timing challenge differs from the previous test; the
values must not be compared as a matched change from 52.5%.
All source-based sparse/dense trajectories are exactly equal, and
count state stays frozen. Known motif families remain; no claim of
general reasoning, animal behavior, or real-topology advantage.
Reproduce from the exact pinned local audit:
`python -m evaluation.flywire_timing_transfer --audit <audit.json> --output <new-summary.json>`.
