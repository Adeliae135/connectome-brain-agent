# Current-Clamp Rheobase and Adaptation Evaluator

## Scope

This module adds trace-level analysis for controlled current-clamp step
experiments. It accepts sampled membrane-voltage traces, injected current
amplitudes, cell/trial identifiers, a common sampling grid, and an explicit
protocol. It reports spike times, firing rates, interspike intervals, an
adaptation index, and an operational rheobase estimate.

## Spike detection

A spike is counted when sampled voltage crosses the configured threshold from
below and the minimum inter-spike detection interval has elapsed. The reported
spike time is the first sample time at or above threshold. This is a transparent
threshold-crossing detector, not a waveform-based action-potential classifier.

## Operational rheobase

The evaluator groups trials by injected current. Rheobase is the lowest tested
current level whose fraction of responsive trials reaches the caller-selected
minimum. The default requires every trial at that current level to respond.
The value is discrete and bounded by tested amplitudes; it is not a continuous
rheobase fit. Use repeated trials and finer current increments when precision
matters.

## Adaptation

For traces with at least three detected spikes, the adaptation index is
(last ISI - first ISI) / first ISI. Positive values indicate lengthening
intervals over the observed response; negative values indicate shortening.
The ISI coefficient of variation is reported when at least two intervals exist.
Neither metric alone identifies the underlying ion-channel mechanism.

## Evidence and limitations

Optional EvidenceProvenance is preserved in the output. A measured or derived
label is a caller assertion supported by required identifiers; this module
does not independently verify the external dataset.

The first version does not fit membrane time constants, input resistance,
sag/rebound, action-potential waveform shape, afterhyperpolarization, or
conductance/channel parameters. It also does not split trials into fitting and
held-out sets. Synthetic tests validate software contracts only, not biology.
