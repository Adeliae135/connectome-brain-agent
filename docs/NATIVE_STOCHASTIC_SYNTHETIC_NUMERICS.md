# Native-grid stochastic synthetic numerics: resource pass, numerical abstention

## Scope

This CPU-only evidence is based exclusively on a fixed artificial 27.27-second fixture. No human neuronal recording, source file identifier, raw waveform, donor data, or observed voltage was read. It is not biological fitting, an independent validation, or a candidate/model promotion. The earlier human repeated-noise point-trajectory failure remains unchanged. The preceding coarse-grid artificial coupled-path result was 0/8 passes. The new native-grid result is archived in the exact-byte [synthetic aggregate](../data/empirical/human_patchseq/native_stochastic_synthetic_numerics_qc.json).

The full fixed workload used four folds, nine discrete configurations, 52 lanes including the fixed comparator, eight simulated draws per positive-noise candidate, 32 selected-branch waveform paths (96 epoch comparisons), eight independent paired numerical guard paths, and 16/32-draw synthetic forecast workloads. Terminal branches were exercised under a fixed artificial stress configuration solely to test resources, even though zero synthetic candidates passed the pre-ranking eligibility screen. That artificial stress configuration was not a selected model. Neither raw source nor held-out responses were opened.

## Resource measurements

| Measurement | Previous Python coarse grid | New compiled native grid |
|---|---:|---:|
| Primary integration step | 0.1 ms | 0.02 ms |
| Independent paired finer guard step | 0.02 ms | 0.01 ms |
| Wall time | 52.859 s | 19.628 s |
| CPU time | 52.737 s | 19.548 s |
| Peak watchdog RSS | 76,484 KiB | 113,604 KiB |
| Completed fixed workload | yes | yes |

Both artificial workloads used the same fixed fixture and candidate/draw roles, and completed all eight workload stages within the wall/CPU caps of 120 seconds and 128 MiB physical RSS cap. Measured end-to-end wall time ratio was 2.693× (52.859/19.628); measured CPU ratio was 2.698×. These are not same-dt or hardware-only kernel speedup measurements. The new C workload uses a five-times-finer primary integration step and a different paired finer guard. It cannot be compared as an identical execution trace. It is a concrete resource feasibility result for those specific workload definitions on the same class of local cloud CPU, not a general speed or performance claim.

The compiled native drift uses explicit Euler update/reset with binary64 arithmetic, no fast math, and pre-generated Python PCG64 Brownian fine increments summed for common-path coupling. Tiny matched-dt tests established scalar/compiled parity on synthetic examples before the full stress. This is not a proof of pathwise discretization equivalence over long simulations.

## Independent primary/finer numerical guard

The strict guard requires exact event counts, conditional first event error within 0.1 ms, chronological one-to-one event F1 of 1.0 at ±0.1 ms, and masked common-grid voltage RMSE ≤0.5 mV. Every one of eight independently seeded paired Brownian paths must pass. The kernel returned component-level failure reasons; the fixed artificial stress result was:

| Anonymous synthetic path | Native/finer spike count | First event absolute error (ms) | Event F1 (±0.1 ms) | Masked voltage RMSE (mV) | Strict result |
|---:|---:|---:|---:|---:|---|
| 1 | 8/8 | 0.030 | 0.750000 | 0.005195 | event F1 fail |
| 2 | 10/10 | 0.020 | 0.900000 | 0.006362 | event F1 fail |
| 3 | 8/8 | 0.020 | 0.875000 | 0.007211 | event F1 fail |
| 4 | 8/8 | 0.040 | 0.750000 | 0.068634 | event F1 fail |
| 5 | 9/9 | 0.040 | 0.888889 | 0.004479 | event F1 fail |
| 6 | 9/9 | 0.040 | 0.777778 | 0.009340 | event F1 fail |
| 7 | 9/9 | 0.040 | 1.000000 | 0.004547 | pass |
| 8 | 8/8 | 0.040 | 1.000000 | 0.004571 | pass |

All eight paths passed event-count equality, conditional first event, and masked voltage RMSE. Only 2/8 passed exact event F1; the remaining six failed event matching alone. Mean per-path event F1 was 0.8677. The old 0/8 and new 2/8 are two separate synthetic numerical failures, not two actual human fitting experiments. The strict all-eight guard abstained; no tolerance was changed, and no synthetic candidate qualified.

This component-level evidence supports a narrowly scoped numerical interpretation: event chronology after the initial event can be sensitive to stochastic threshold crossing and reset/adaptation timing even when count, onset, and subthreshold voltage agree. It does not establish which mechanism causes any real-cell variability, nor does it prove an absence of implementation errors.

A separate, prospective numerical experiment may investigate finer integration and bounded streaming without changing the event criteria. For stochastic forecasts, a separately predeclared distribution-in-law convergence check can be informative, but cannot substitute for the original strict pointwise or paired-path gate. No repeated stress or actual response analysis was performed in creating this archive.

## Archival verification

The CPU-only validator recomputes integer event-match compatibility, per-path component flags, numerical pass counts, F1 mean/ranges, step counts, wall/CPU ratios and resource ceilings from the sanitized aggregate. The exact historical JSON bytes are locked with a scoped nested -text rule and SHA-256 test. These archival checks do not perform any model experiment. No private freeze IDs, source recording IDs, waveform data, or private executable code appear in the aggregate.
