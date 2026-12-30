# Joint whole-sweep latent-trajectory energy score

This evaluation-only diagnostic complements the existing
[human repeatability validation protocol](HUMAN_REPEATABILITY_VALIDATION_PROTOCOL.md)
and [repeat-calibrated passive protocol](REPEAT_CALIBRATED_PASSIVE_PROTOCOL.md).
The existing marginal first-event IBS/Brier and count CRPS/Brier remain
separate, with their existing thresholds and grouping. Nothing here
changes a fitting objective, solver, threshold, validation gate, or
promotion policy.

Prospectively freeze the sweep identity, full protocol window
partition from zero, final-endpoint inclusion policy, declared event
capacity, feature mapping, and complete latent mixture before opening
held observations. All internal boundaries are half-open, assigned to
the window on the right; the final endpoint is explicitly inclusive or
exclusive. Out-of-horizon events are refused, never silently dropped.
The plan permits at most eight contiguous windows, 64 ordered events
per window, 64 atoms and a 60-second horizon. These are engineering
capacity bounds, not scientific thresholds. The observation must extend
through the declared horizon; an incomplete recording is not silence.

Each latent atom has one immutable ID and one mass for its entire
trajectory. Distinct IDs may have identical trajectories. The evaluator
does not combine per-window marginals by Cartesian product, select the
best atom for a realized trial, discard invalid atoms, or renormalize
missing probability mass. Only a rounding-sized total-mass discrepancy
(1e-12) is normalized and the original mass is reported.

The fixed vector for each window is normalized count and rank-wise
presence and within-window timing. All vector components receive the
same positive global scale 1/sqrt(number of dimensions). Presence
distinguishes silence from events exactly at a boundary. The energy
score is the weighted observation distance minus half the weighted
pairwise distance. It is strictly proper for the induced joint
Euclidean feature-vector distribution, not a guarantee of sensitivity to
all dependence differences or of biological validity.

A fabricated counterexample has identical total count, first event, and
all window marginals but different latent coupling. The exact joint
score favors the matching coupled law. Five isolated standard-library
tests passed, including boundary/censoring refusal, complete mass,
identity, capacity, and this dependence example. Repository-wide CI
is still required.

This diagnostic is intended for completed, numerically qualified
latent forecasts only. Previous TRAIN results, including incomplete
numerical verification, are not rescored or admitted. Group-balanced
then cell-balanced reporting and independent held-out locks remain
external requirements. No human recordings or new data were used.
