# Human repeated-noise training-only negative result

## Scope and locked decision

This is a training-only analysis of one previously unused adult human cortical cell from the Allen Institute Cell Types Database. Four repeated commands of one noise seed were designated for training, with three active epochs per command. Four other-seed responses and two passive verification responses remain unopened. The six negative-step current levels each have only one repeat; the separate strict repeated-square protocol is not satisfied. No biological validation, independent-donor generalization, or model promotion is claimed.

The passive point calibration passed all four leave-one-training-level-out folds. The active result abstained. Thirty-seven parameter sets were ranked by the frozen training objective; only the selected objective candidate underwent the complete strict training waveform/voltage screening. This is not evidence that all 37 candidates were screened against every strict gate. The native numerical guard and other-seed prediction step were not reached.

## Actual training aggregates

The byte-stable non-identifying [aggregate receipt](../data/empirical/human_patchseq/human_noise_training_negative_aggregate.json) is archived separately from source recordings. Its exact-byte and computational feasibility checks are covered by the CPU archive validator and tests.

| Metric | Default AdEx | Passive LIF | Selected objective candidate |
|---|---:|---:|---:|
| Predicted spikes (observed total 51) | 160 | 596 | 40 |
| Strict epochs passed, out of 12 | 6 | 4 | 7 |
| Strict firing epochs passed, out of 6 | 0 | 0 | 1 |
| Mean absolute count error per epoch | 9.917 | 45.417 | 1.083 |
| Mean F1 across all epochs (silent pairs included) | 0.567 | 0.394 | 0.610 |
| Mean F1 of firing epochs only | 0.134 | 0.121 | 0.221 |
| Micro-F1 across pooled events | 0.199 | 0.124 | 0.308 |
| Conditional first-event absolute error (ms) | 4.540 | 33.950 | 0.920 |
| Firing epochs with first event within 10 ms | 4 | 2 | 4 |
| Mean masked voltage RMSE (mV) | 3.624 | 3.447 | 2.424 |
| Voltage/coverage failures | 4 | 4 | 0 |

The selected candidate reduced the frozen objective from 2.120312 to 0.920752 and count MAE from 9.917 to 1.083. Passive training folds had RMSE below 1.25 mV, with all folds satisfying the predeclared gain and optimizer constraints. However, active acceptance is conjunctive, not an average improvement; only 7/12 epochs passed. Five active epochs failed event-F1, two observed firing epochs were entirely missed, three count gates failed, and no selected-candidate voltage/coverage gates failed. The reported 0.920 ms latency average is conditional on the four observed firing epochs with a predicted first event; the two missed epochs still fail.

## Three-epoch analysis and repeat variability

| Epoch rank | Observed count multiset (four repeats) | Default per repeat | LIF per repeat | Selected per repeat | Selected strict pass |
|---|---|---:|---:|---:|---:|
| 1 | 0, 0, 0, 0 | 0 | 0 | 0 | 4/4 |
| 2 | 0, 0, 2, 3 | 0 | 6 | 0 | 2/4 |
| 3 | 9, 10, 13, 14 | 40 | 143 | 10 | 1/4 |

- Epoch 1: all four repeats were silent, and all models passed the silent condition.
- Epoch 2: two repeats fired and two were silent. The selected candidate and default predicted silence for all four, missing the two observed firing repeats. The LIF comparator predicted firing for all four, falsely firing in the two silent repeats.
- Epoch 3: all four repeats fired. The selected candidate predicted ten events per repeat. Count errors failed two repeats, whereas all four first-event latency errors were below 10 ms (0.08–1.32 ms). Event F1 values were approximately 0.167, 0.348, 0.600 and 0.211; three repeats failed the event-matching criterion despite acceptable first-event onset and voltage. Only one epoch-3 repeat met every gate.
- The anonymous repeat profiles have 1, 1, 2 and 3 strict epoch passes. The selected candidate matches 14 of 51 observed events with 40 total predicted events: pooled micro-F1 is 28/91 ≈ 0.308. It is inappropriate to interpret the 0.610 silent-including mean F1 as firing-time accuracy.

## Deterministic feasibility screen: a stronger explanation than another search

The measured stimulus repeats are identical within the training seed and the fitted architecture uses a deterministic recurrence, the same shared initial state, and no per-repeat latent input. Therefore the predicted spike sequence within an epoch must be identical in every repeat. Two constraints are mutually incompatible with that hypothesis, regardless of parameter count or optimizer:

1. **Epoch-2 presence:** actual counts are 0, 0, 2, 3. A single deterministic prediction either has zero events or has at least one; it cannot match both silent and firing repeats. It can match presence for at most two of four repeats.
2. **Epoch-3 count:** actual counts are 9, 10, 13 and 14. Under the unchanged tolerance absolute_error <= max(2, 0.2 * observed_count), acceptable integer predicted counts are respectively [7,11], [8,12], [11,15], [12,16]. The intersection is empty. The largest possible overlap is three intervals; no fixed predicted count passes all four.

Even if event timing, voltage, and every other criterion were perfect, this shared-state deterministic architecture could pass at most 4 + 2 + 3 = 9 of the 12 strict epoch gates. The actual 7/12 is below that upper bound, but 12/12 is structurally unattainable with these assumptions. A guard-before-loss selection would correctly reject the architecture at feasibility preflight, and repeating or expanding the same parameter search cannot remove the contradiction.

These observations do not prove that the variability is a biological noise floor. Unobserved membrane/adaptation state, recording variability, measurement effects and intrinsic stochasticity remain separate explanations. The aggregate does not contain observed event timestamps, so no repeat-to-repeat latency or event F1 ceiling can be established.

## Proposed distinct next experiment, not approved or executed

1. Preserve the existing point-trajectory gate and its failed status. Add a cheap per-identical-command-group determinism feasibility check: intersect allowed count ranges and require consistent observed firing presence before candidate ranking. On the present evidence this blocks the fixed shared-state architecture without new raw access or another search. If a genuinely different preparation or causal independent input resolves the conflict, rank feasible candidates first by presence, count, first-event and event F1, then by the already frozen objective; evaluate masked voltage only without weakening any gate. Compare against the same frozen default AdEx and LIF.
2. Separately explore a prospectively specified stochastic or hidden-state AdEx mechanism on the existing Noise1 training split. Because these training responses have already been opened, such work is training-only exploratory calibration, not an independent validation. A minimal mechanistic alternative is one additional zero-mean membrane-noise parameter, with its scale/prior set from training-only quiet-baseline residual statistics; fix the random seed schedule, finite number of replicates, time integration, and separate candidate-selection policy before reading any new outcome. Prefer the smallest added degree of freedom. For stochastic forecasts, keep a clean deterministic zero-noise baseline, the frozen LIF baseline and an empirical repeat-count distribution baseline.
3. Use proper distributional calibration measures separately: spike-presence Brier score, count CRPS, and right-censored time-to-first-event CDF scores, with the known repeat structure and explicit all-silent/false-firing rates. Evaluate on leave-one-repeat-out training folds during exploration, and use matched compute budgets. The point model's strict first-event (10 ms), matching window (±5 ms), count, event F1 (0.5), masked voltage (5 mV) and coverage (0.5) gates remain unchanged and cannot be replaced by a better distribution score. A distributional result alone cannot confer a strict point-trajectory pass or model promotion.
4. Causal state-conditioned predictions could be an alternative only if independently measured PRE/hidden-state inputs are permitted and available without outcome leakage; the untouched other-seed voltage is not authorized as an input. Never infer undocumented per-repeat state from its future observed spikes. Freeze any new model and the complete prediction distributions on the other-seed input before independently authorized evaluation; no tuning after observing that held-out seed.
5. Prioritize a small, bounded feasibility/calibration run with a single CPU thread, physical RSS ≤128 MiB, CPU and wall ≤120 s, and early fail-closed preflight. Stream one candidate/seed or fixed batches rather than retaining full candidate-time voltage. Independent numerical guards compare coarse versus native integration with common random numbers for stochastic runs; do not change the approved native accuracy tolerances to meet a compute limit. No retry of the consumed negative deterministic experiment.

No new fitting or raw-response read was performed when producing this analysis. The original one-shot training execution completed within 14.58 s wall, 14.46 s CPU and 122,128 KiB peak RSS. The matching archive contains no source identifiers, donor metadata, native waveform samples, event timestamps, private model code or source digests. The CPU validator checks the aggregate contract and rejects altered holdout counts, fabricated full-candidate screening, false gate promotion, private identifiers, incorrect structural infeasibility claims and resource overrun. Synthetic validator tests are not a second model experiment.

Source attribution: Allen Institute for Brain Science, Allen Cell Types Database (https://alleninstitute.org/legal/terms-of-use and https://alleninstitute.org/legal/citation-policy). Noncommercial research.
