# Exact temporal specialization inspired by continuous-time compute

Liquid time-constant and CfC models motivate avoiding unnecessary integration
overhead (https://doi.org/10.1609/aaai.v35i9.16936 and
https://doi.org/10.1038/s42256-022-00556-7). They describe different dynamics:
Adelie currently uses explicit FP32 AdEx integration, with clipped exponential,
adaptation, reset and delayed synaptic events. Direct CfC replacement or
closed-form decay rearrangement can change the FP32 trajectory, even in a
linear recurrence. Do not replace these updates or skip intermediate states.

This opt-in candidate specializes the common two-substep case by statically
unrolling the *identical* FP32 operation sequence, including both exponential
evaluations, reset and adaptation. Generic substep counts retain the original
loop. No weights, state, events, checkpoint ABI or defaults change.
The goal is to measure the effect of loop specialization and compilation,
not to claim CfC equivalence or a speedup before paired measurements. Small
4K native regression/benchmark only on GitHub; 65K actual benchmark through
a verified authorized free web runtime, with exact commit and report hashes.
No claims for refused or interrupted cases; require both regimes, full
dense precision criteria, exact native signed bits, spikes, flags,
threshold and checkpoint restoration. Five paired timing samples.
