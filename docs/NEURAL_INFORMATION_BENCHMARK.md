# Controlled input information in the synthetic AdEx runtime

A binary spike raster's entropy is not its useful information about an
input. For example, with 65,536 independent binary event channels at
12.5% activity, summed marginal entropy is ~35,623 bits per step; correlated
channels can encode the same bit, deterministic activity gives no new
information, and neither quantity establishes language competence.

## Protocol

Reuse the deterministic 65,536-neuron, 1,048,576-edge heterogeneous AdEx
fixed-weight circuit from the [runtime benchmark](FREE_HARDWARE_BENCHMARKS.md).
At each trial start from fresh state, present 32 independent uniform binary
stimulus values; each chooses one of two equal-size groups of directly
stimulated neurons. Direct pool: 16,384 cells (64 groups of 256).
Other 49,152 cells receive the same label-independent background and
independent trial noise, and can only obtain label-dependent information
by circuit propagation. 100,000 pA engineering stress pulses every three
steps and 100 pA Gaussian current noise; not physiological stimulation.
16 steps at 0.2 ms = 3.2 ms. Fixed weights; no training or reward on the
circuit. 64 decoder-training trials and 128 heldout trials, independent
random input and noise; no exact stimulus-pattern overlap. Batch 4, CPU,
two torch threads. Train a fixed nearest-centroid linear readout for each
bit, each step and separately the total spike-count window. Evaluate heldout
data only; include shuffled heldout-label control.

For independent uniform bits X_i, sum_i I(X_i;Y) <= I(X;Y).
Each binary decoder with error e_i <= 0.5 gives 1-h2(e_i) as a Fano lower
bound on the population information available in its representation.
We report plug-in estimates of that bound, and conservative simultaneous
95% lower bounds using one-sided Clopper-Pearson accuracy intervals with
Bonferroni correction across 32 bits, both readouts, all 16 times and the
whole-window readout. Chance-level or worse lower accuracies contribute
zero. The test is limited to 32 bits per trial; it cannot measure full
channel capacity or establish independent information per step.
The summed empirical binary marginal entropies ignore inter-neuron and
temporal dependence and are an upper-envelope estimate, not a measured
joint entropy. For illustrative symbol conversion use log2(50,000)=15.61
bits; actual LLM token surprisal depends on context and probability.

## Actual Dot cloud CPU run (2026-12-23)

Torch 2.16.0+cpu, Python 3.12.16, 2 threads, 192 trials.
Fixed-model simulation time (excluding preparation and decoder evaluation)
38.407 s, mean 12.502 ms per trial-step (batch 4 throughput, not a
single-item latency). Mean spike fraction 4.902%; empirical summed
marginal entropy 6,390.54 bits/step, not semantic information.

| Neural readout | Time step | Heldout bit accuracy | Plug-in Fano bits | Simultaneous 95% lower bits |
|---|---:|---:|---:|---:|
| directly stimulated | 1 (0.2 ms) | 91.94% | 19.534 | 8.645 |
| not directly stimulated | 12 (2.4 ms) | 48.78% | 0.050 | 0 |
| not directly stimulated | 13 (2.6 ms) | 52.93% | 0.248 | 0 |
| not directly stimulated | 14 (2.8 ms) | 77.83% | 7.902 | 1.495 |
| not directly stimulated | 15 (3.0 ms) | 75.85% | 6.853 | 1.110 |
| not directly stimulated | 16 (3.2 ms) | 81.62% | 10.415 | 2.738 |
| directly stimulated | 16 (3.2 ms) | 91.99% | 19.577 | 8.672 |
| not directly stimulated | whole-window counts | 60.18% | 1.188 | 0.0054 |

No spikes in the unstimulated neurons in the first twelve steps.
At step 16 the shuffled labels yielded 50.90% accuracy and zero
simultaneous information lower bound. All shuffled readouts had zero
confidence lower bound. The mean per-step plug-in bound for unstimulated
cells was 1.626 bits (0.104 illustrative 50k-vocabulary symbols),
mean conservative bound 0.334 bits. These summaries cannot be summed
to obtain new information across time. At step 16, 10.415 bits
(~0.667 illustrative symbols) is the estimated Fano bound, and the
conservative lower bound is 2.738 bits (~0.175 symbols). This is evidence
of propagation of controlled stimulus information, not proof of a
token encoder, naturalistic perception, brain fidelity or general
intelligence. The same circuit may carry more information than this
particular decoder and 32-bit stimulus family can expose.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=2 python -m evaluation.neural_information_benchmark --output artifacts/neural-information.json
```

The bounded public CI independently exercises the same size and verifies
data accounting, heldout transfer and shuffled controls. It publishes
aggregate metrics, not trial rasters or raw inputs.
