# Dynamic threshold: fresh synthetic held-out evidence

## Decision

**The candidate remains experimental and is not promoted.** A voltage-history
threshold term improved a frozen probabilistic prediction score on the
synthetic dynamic-threshold truth, including previously unused commands.
However, the same restricted selection grid attributed ordinary adaptation to
a nonzero threshold-history term. Mechanistic specificity and the historical
point-composite criterion both failed. No new biological fit or deployment
claim follows.

This is a follow-up to
[the TRAIN event evidence and dynamic-threshold proposal](HUMAN_TRAIN_EVENT_EVIDENCE_AND_DYNAMIC_THRESHOLD_PROPOSAL.md).
The earlier actual human event results and all unfavorable gates remain
unchanged.

## Design and numerical qualification

The experimental cell adds a causal continuous voltage-history state
`h` to original-voltage AdEx:

- `dh/dt = ((V - V_baseline) - h) / tau_h`;
- the exponential current sees effective threshold `VT + kappa*h`;
- the ordinary adaptation current retains its own state and time constant;
- voltage resets, adaptation increments, and history remains continuous.

A candidate RK4 step-doubling implementation was compared with an independent
original-voltage DP5(4) reference at two tolerances. All methods followed the
same native stimulus intervals and exact event ownership. The frozen
numerical gates included equal event counts, F1 = 1, event timing and masked
voltage agreement, minimum waveform coverage, history-state agreement and
bitwise history continuity at each audited reset.

The initial synthetic TRAIN screen completed 660 paths, 1,980 method calls,
and 140,184,000 native method intervals. Its first score-only process stopped
on a nested support-record indexing error; it produced no selection or scores.
The failure and numerical locks were retained. A distinct scoring-only
reconstruction corrected that single lookup, verified the unchanged metrics,
selection logic and locked inputs, and completed without a solver rerun.

The subsequent fresh validation used 14 new commands, with no current-array
hash overlap against the previous synthetic fixtures. It retained the
TRAIN-selected laws, rather than selecting or tuning on validation. Each
command contains a 540-ms baseline, 480-ms conditioning, a 60- or 240-ms
gap, a 300-ms probe and 200-ms recovery. Conditioning currents were -40, 0
and +60 pA; probes used 200/290 pA squares and two ascending-ramp controls.
This is a controlled synthetic generalization challenge, not a new human
experiment.

The four validation laws were the static control, both frozen history
candidates selected in TRAIN, and the ordinary-adaptation oracle. The
fixed symmetric +/-1 mV two-branch predictive law was not refit. Four
synthetic observations per command and truth were indexed by fixed repeat;
the repeat pattern contains two deterministic latent branches, so the
56 observations per truth are not 56 independent biological trials.

Validation completed **168/168** numerical paths, 504 method invocations,
42,408,000 native method intervals and 1,458 audited resets. The forecast
and reference locks were completed before the separate scoring process.
The forecast process measured 33.82 CPU seconds, 33.16 wall seconds, and
50,644 KiB combined peak RSS bound on this CPU environment. These are
experiment costs, not accelerated inference throughput.

## Frozen probability scores

The joint energy score over event-presence, normalized first-event time,
and bounded event-count features for five epochs is lower-is-better.
The nonzero history labels identify gain and history time constant.
The ordinary-adaptation oracle has no dynamic history gain and uses
a 300-ms ordinary adaptation time constant.

| Synthetic truth | TRAIN-selected restricted-grid law | TRAIN static | TRAIN selected | Fresh held-out static | Fresh held-out selected | Held-out ordinary-adaptation oracle |
|---|---|---:|---:|---:|---:|---:|
| Null/static | static | 0.001558710 | 0.001558710 | 0.055346031 | 0.055346031 | 0.077551192 |
| Dynamic history | h010_t100 | 0.010988848 | 0.004813484 | 0.063897200 | 0.036750502 | 0.056723604 |
| Ordinary adaptation | h005_t20 | 0.021580028 | 0.019053806 | 0.057899576 | 0.054371219 | 0.035694415 |

For the dynamic truth, the reduction relative to static was 56.20% in
TRAIN and **42.48% on fresh validation**. The held-out probe count CRPS
improved from 0.642857 to 0.321429, first-event integrated Brier score
from 0.117822 to 0.084311, and event-presence Brier score from 0.107143
to 0.089286.

All history-support checks passed, the null restricted-grid minimum
was uniquely static, and the dynamic minimum uniquely recovered the
known synthetic grid member. Those results do not rescue specificity:
the pure ordinary-adaptation truth selected h005_t20 in TRAIN, while
the ordinary-adaptation oracle was decisively better on both TRAIN
(0.010119503) and fresh validation (0.035694415). That is false
mechanistic attribution even though the selected history model
improved over the static baseline by 6.09% on fresh validation.

## Historical deterministic point gates, separately

These are the event-bearing fresh held-out windows for the selected
center path. Conditional timing excludes windows where either path
is silent; presence mismatch is retained in the denominator.
The complete historical point-composite gate failed for all three truths.

| Synthetic truth | Event-bearing windows | Presence matched | Strict event/composite passes | Conditional first-event MAE (ms) | Mean event F1 |
|---|---:|---:|---:|---:|---:|
| Null/static | 48 | 42 | 0 | 17.0141 | 0.10829 |
| Dynamic history | 42 | 32 | 0 | 16.8563 | 0.11438 |
| Ordinary adaptation | 46 | 32 | 12 | 18.2724 | 0.19183 |

Do not interpret lower probabilistic loss as accurate single-trial spike
timing. The historical point criteria and the independent mechanistic
specificity criterion remain separate from the relative probability
score. None is replaced or relaxed.

## Provenance and next hypothesis

- Separate TRAIN score reconstruction freeze:
  `10de352f607197e716b08eafa3f6c5ca7b0af8f1107fd7d538ef8af11c3ac328`.
- Fresh validation freeze:
  `990d336bfd4a00b5d1fe567c7b1b739ecc35c882c86eb179f25cf6c6369fe253`.
- Fresh numerical forecast receipt:
  `e219bd5d3a254ac835397deff9c673c539f3cf49f7c327f868752d6b9f81c883`.
- Fresh score receipt:
  `41a41827fedb8bac7ef478e85a0f8d3e21a9fbce4934a161e003c3605f1adca8`.
- Fresh aggregate decision:
  `d9b86a558dbc3d5854ba1618d4ce831cffaed2ff31f39551d8b60b080dfd69b5`.

Only aggregate synthetic results are published here. No human raw data,
identifying records, fitted human values or runtime defaults are changed.

A distinct prospective experiment should allow ordinary adaptation as a
genuine competing selection family, not only a retrospective oracle, and
compare history-only, adaptation-only and combined hypotheses. New
conditioning histories and independent validation commands should be
frozen before evaluation. A mechanistic claim must require specificity
under both single-mechanism truths and their controls; a better
predictive score alone is insufficient. The consumed TRAIN and held-out
results above must not be retuned or reused as a fresh holdout.
