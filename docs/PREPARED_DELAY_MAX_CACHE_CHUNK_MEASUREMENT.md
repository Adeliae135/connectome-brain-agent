# Matched 2,048-neuron CPU chunk and preparation measurement

## Scope and result

One prospective, bounded own-cloud Linux CPU run on December 29, 2026
compared the original `PreparedLearningCircuit` against the isolated
`DelayMaxCacheLearningCPU` variant. This extends the earlier small CPU
screen to a different size, continuation horizon and explicit phase timing;
it does not repeat that experiment. Both arms use the same competitive
full-learning, eager, reference-validation, fused-active CSR-i32 projection
mode. No other experimental optimization is stacked.

| Stimulus | Chunk | Warmed original steps/s | Warmed cache steps/s | Change | Fresh original steps/s | Fresh cache steps/s | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stress | 8 | 479.51 | 519.25 | +8.29% | 249.99 | 247.48 | -1.01% |
| Sparse | 32 | 652.44 | 675.94 | +3.60% | 286.71 | 272.44 | -4.98% |
| Stress | 32 | 573.05 | 602.91 | +5.21% | 276.48 | 262.55 | -5.04% |
| Sparse | 8 | 529.26 | 576.60 | +8.95% | 254.26 | 249.95 | -1.70% |

Rates are 64 steps divided by each arm's median paired duration.
Retained paired durations: six pairs per row per metric; two additional
balanced warmup pairs excluded from each distribution. All 24 warmed paired
trials favored the cache; only 2/24 fresh pairs favored it. The median
paired baseline/cache ratios are respectively 1.08159, 1.03237, 1.03147,
1.09934 (warm) and 0.98471, 0.94915, 0.94869, 0.97859 (fresh).
This is a single machine/run, not a universal speedup or statistically
independent population estimate. No default change or promotion.

## What was measured

Each row uses 2,048 synthetic neurons, 32,768 directed edges, 8 reference
prefix steps, 64 measured continuation steps, dt=0.2 ms, two substeps,
one CPU intra-op thread and four inter-op threads. Sparse and stress
drive recipes use the same seeded topology and reward waveform.
Fresh samples include a new prepared circuit constructor, restoring
the common checkpoint, and the entire stream, measured directly;
warm samples start from a restored checkpoint on resident circuits.
Fresh does not mean a cold process, disk read, environment setup or
a standalone memory estimate. Validation, instrumentation and input
generation are outside paired timing. Phase/arm order was balanced
before outcomes; do not sum phase medians.

The exact complete result passed reference tolerance and same-mode full
trace equality, exact chunk boundaries and cross-restoration at offset
32, unchanged inhibitory weights and original graph guards, and exact
start/final checkpoint checks for every timed stream. There were
524,288 same-mode spike and 2,097,152 analog comparison positions,
10,016 outer simulation steps (all measured, warmup and untimed validation).
Stress emitted 14,336 spikes; sparse emitted 441 per row.
No biological connectivity or human-data claim.

Separate untimed diagnostic circuits observed six original configuration
tuple scans per call versus six cache hits, no original scan in the
candidate. Source-level logical entries per stream reduced from 1,572,864
(C8) or 393,216 (C32) to zero. This is not a memory-traffic measurement.
Each arm retained 1,679,364 bytes over the four specified tensor backing
categories; preparation can still cost more. Peak sampled process RSS
331,685,888 bytes, not a per-arm or allocator measurement. The independent
process supervisor observed 75.35s wall, normal exit, no stop reason;
internal receipt elapsed 73.19s. No paid usage, GPU or GitHub benchmark
was used for this measurement.

## Evidence and reproduction

Base main: `e75df528c0aff4bd3f27536afc09725d1eefae4f`.
The standalone module verifies 60 exact existing Git blobs; the
four new files were independently reviewed before execution. Runtime
Python 3.12.16, Torch 2.16.0+cpu, NumPy 2.6.0; seven official wheel hashes
locked, existing dependency metadata reviewed, isolated offline target
installed with `--no-index --no-deps --require-hashes`. No system
package change. Use the matching environment on an explicitly available
free CPU with at least 4GiB available RAM and 1GiB output disk, enforce the
180s internal/240s outer wall limits and 2GiB sampled RSS stop. Do not
automatically rerun a failed/missing result. No ordinary CI invocation of
the actual benchmark.

- [Complete machine receipt](../evaluation/results/prepared_delay_max_cache_chunk_2048_20261229.json):
  66,288 bytes, SHA256 `c4e8bd2373a3f4e2e7409d9b30ed446d71f0051dcf5df421e48ed2de1cce46c6`.
- [External supervisor receipt](../evaluation/results/prepared_delay_max_cache_chunk_2048_20261229_supervisor.json):
  SHA256 `d514305b437de435f95d7d44b87eba4803079eab5a6131b0860f3e8607d7662b`.
- [Wheel lock](../evaluation/results/prepared_delay_max_cache_chunk_2048_20261229_requirements.lock):
  SHA256 `65bb776dd153179c784f7483867c246ef2cc1c7735ccd2a2bb2e2c158068a14f`.

The independent validator rechecked the complete receipt, all pin/phase
and ratio arithmetic, and the strict guards. Eighteen fabricated receipt
tests passed. This archive documents a measured tradeoff: the immutable
cache improves repeated continuation but not the tested fresh startup
case. A subsequent optimization should separate the constructor and
restore burden before considering any broader deployment.
