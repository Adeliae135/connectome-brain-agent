# Ordinary AdEx continuous event-sensitivity witness

This additive manufactured-only diagnostic complements the conditional,
observed-trajectory identifiability diagnostic (#611). It computes derivatives
of continuous threshold-crossing times for an ordinary current-driven AdEx
cell with fixed passive parameters, threshold, reset, cutoff and initial state.
It is not a derivative of discretized spike timestamps, a human-data reader,
optimizer, surrogate biological validation, or default runtime change.

## Method

The sensitivity for theta=(a, tau_w, b), in physical units, obeys
`S'=A S+B` within each constant-current segment. At a transverse cutoff
crossing, `t_theta=-S_V/f_V^-`. The reset jump uses
`S+=DR(S-+f- t_theta)+R_theta-f+ t_theta`, with reset map
`R(V,w)=(V_reset,w+b)` and `DR=diag(0,1)`. Integration includes all
inter-window gaps and carries the post-reset sensitivity into later spikes.
Silent observations have no event-time gradient. Fixed current and window
seams, near-grazing events, non-finite/divergent states, stalled events,
exponential-domain exits and budget exhaustion are refused. The ODE event
solver is not a formal proof that all continuous crossings are found.

## Manufactured verification

Two predeclared complete 180/150 ms piecewise-constant commands use two
non-overlapping scored windows with unscored intervening history. An independent
primal-only DOP853 implementation compares each event's time and topology,
then central finite differences at radii 0.001 and 0.0005 in scaled physical
parameter coordinates (scales 1 nS, 20 ms, 5 pA). The frozen tolerances are
2e-5 ms absolute event time and 2e-4 ms/0.002 relative derivative agreement.
A hand-computed saltation jump, a silent input, and invalid/grazing/stalled
boundary guards supplement the complete-command cases. The maximum is 29
command traversals, 250 ms, 8 segments, 64 events, and 100,000 RHS evaluations
per traversal. Tests do not tune these thresholds on observed results.

Independent Dot CPU diagnostic (Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0):
5/5 test methods passed, wall 12.99 s, peak child RSS 62,564 KiB under a
512 MiB address-space limit. Frozen manifest SHA-256
`cec1e59ca2adb44f8e666c58b05639e97d7d2b212326bedb7d7ae9e2e368ddf5`.
This is not the repository's complete CI result, measured human accuracy,
proof of identifiability, or a measured fitting-speed improvement.

Run `python -m unittest discover -s tests -p test_human_ordinary_adex_event_sensitivity.py -v`.
No human waveform, held-out data, fitted model, existing scorer, or runtime
was read or changed. Further evaluation requires independent prospective
validation with the existing biological and numerical criteria preserved.
