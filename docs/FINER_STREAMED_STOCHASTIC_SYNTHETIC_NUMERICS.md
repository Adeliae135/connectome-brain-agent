# Finer-grid streaming stochastic numerics: resource pass, numerical abstention

## Scope

This is a new, one-attempt CPU-only synthetic resource and numerical stress receipt on the same artificial 27.27-second current/reference fixture. It does not contain a human waveform, source recording identifier, donor data, fitting output or model promotion. The original human repeated-noise point-trajectory failure remains unchanged. The previous synthetic [native-grid results](NATIVE_STOCHASTIC_SYNTHETIC_NUMERICS.md) are retained without alteration.

The [immutable aggregate receipt](../data/empirical/human_patchseq/finer_streamed_stochastic_synthetic_numerics_qc.json) records the complete fixed workload of four folds, nine configurations, 52 lanes per fold (including a fixed comparator), eight simulated draws per positive-noise configuration, 32 artificial waveform paths (96 epoch comparisons), eight independent paired numerical guard paths, and 16/32-draw artificial forecast workloads. No artificial configuration met the pre-ranking eligibility screen. A predeclared stress configuration exercised all terminal workload branches for resource feasibility; it was not a selected candidate. The artificial waveform branch's all-draw voltage guard also failed. Neither source nor held-out response values were read.

## Resource measurements

| Metric | Previous compiled native grid | New compiled finer streaming grid |
|---|---:|---:|
| Primary integration step | 0.02 ms | 0.01 ms |
| Independent paired finer guard step | 0.01 ms | 0.005 ms |
| Primary steps per 27.27 s path | 1,363,500 | 2,727,000 |
| Finer steps per 27.27 s guard path | 2,727,000 | 5,454,000 |
| Watchdog wall time | 19.628 s | 37.277 s |
| CPU time | 19.548 s | 37.219 s |
| Peak physical watchdog RSS | 113,604 KiB | 58,840 KiB |
| Workload stages complete | 8/8 | 8/8 |

The new workload has twice as many integration steps, 1.899× the end-to-end wall time, 1.904× the CPU time, and 48.206% lower peak RSS (57.461 MiB versus 110.941 MiB). Both complete workloads fit the unchanged 120-second wall/CPU and 128 MiB physical RSS limits. The new worker-only wall time was 37.110 s; the external watchdog wall time is used for the comparison.

The bounded streaming scorer retains common-grid voltage samples only until the inclusive event mask window is resolved and pairs chronologically ordered event queues online. The native C integration retains binary64 explicit Euler arithmetic, end-of-step threshold/reset, and no fast math. Fine Brownian increments are produced by Python PCG64 and summed for the paired coarse path. Tiny same-dt independent scalar parity and bounded chronological matching/masking tests passed before the one-shot stress. This resource comparison is not a same-dt kernel speedup or hardware-only performance comparison. Each paired experiment has internally coupled Brownian increments, but regenerating the finest increments for a different grid changes the underlying discretized Brownian trajectory despite reuse of the seed schedule. Path ordinals are not longitudinally matched across experiments.

## Independent primary/finer numerical guard

The unchanged strict numerical guard requires equal spike counts, first event absolute error ≤0.1 ms, exact chronological one-to-one event F1 = 1.0 at ±0.1 ms, and masked common-grid voltage RMSE ≤0.5 mV. All eight independent paired paths must pass.

| Anonymous path in this experiment | Primary/finer count | Matched events | First abs. error (ms) | Event F1 (±0.1 ms) | Masked voltage RMSE (mV) | Strict result |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 10/10 | 8 | 0.020 | 0.800 | 0.005669 | event F1 fail |
| 2 | 10/10 | 9 | 0.025 | 0.900 | 0.003430 | event F1 fail |
| 3 | 10/10 | 10 | 0.020 | 1.000 | 0.002517 | pass |
| 4 | 9/9 | 9 | 0.020 | 1.000 | 0.003231 | pass |
| 5 | 10/10 | 10 | 0.020 | 1.000 | 0.003393 | pass |
| 6 | 8/8 | 8 | 0.025 | 1.000 | 0.002800 | pass |
| 7 | 8/8 | 7 | 0.025 | 0.875 | 0.002861 | event F1 fail |
| 8 | 8/8 | 8 | 0.020 | 1.000 | 0.002367 | pass |

The aggregate comparison is 0/8 passing paths in the earlier Python coarse-grid stress, 2/8 in the previous compiled native-grid stress, and 5/8 in this separate finer-streamed stress. All eight current paths pass count, first event, and voltage criteria. Only 5/8 pass the event F1 criterion. Current mean per-path event F1 is 0.946875; pooled F1 is 0.945205. The three unmatched-path failures are confined to event timing. This is still strict numerical abstention. No synthetic candidate qualifies, and no additional numerical sweep, threshold relaxation, or actual fitting is implied.

Late event timing may be sensitive to numerical threshold-crossing and reset/adaptation timing even when onset, count, and subthreshold voltage agree. The observed aggregate does not localize the underlying numerical cause or explain biological variability. A distinct prospective event-localized integration method can be assessed on synthetic data under the same unchanged guard, rather than repeatedly refining the fixed grid after a negative outcome. It would require its own predeclared protocol and numerical checks. A separate distribution-in-law convergence analysis, if undertaken prospectively, cannot substitute for the existing strict pointwise or paired-path gate.

## Archival verification

The CPU-only validator independently recomputes integer event-match F1, exact sample mask coverage, per-path numerical component flags, aggregate pass counts, mean/pooled F1, ranges, integration step counts, resource limits, and resource ratios. The exact historical receipt bytes are protected by a single scoped nested Git attributes rule and SHA-256 test. These archival checks do not load data or perform model experiments.
