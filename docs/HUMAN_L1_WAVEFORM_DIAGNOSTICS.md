# Descriptive diagnosis of disclosed L1 waveform failures

The [original active fit](HUMAN_L1_ACTIVE_CALIBRATION.md) and [voltage-aware
comparison](HUMAN_L1_VOLTAGE_CALIBRATION.md) did not meet the joint timing,
count and voltage criteria. This tool diagnoses the already-disclosed
waveforms, rather than adjusting parameters on the failed tests.

## Scope

Seven exact public DANDI 000630 assets from the two existing manifests:
the four fitted cells of the first cohort and three comparable cells of
the second, 169,594,858 bytes. Prior per-file SHA-256 and sizes, exact
release, and declared stimulus identities remain the source contract.
Use all 35 retained training sweeps and 12 heldout sweeps. Do not add,
remove, or reassign levels or repetitions. Reuse the exact stored active
and passive candidate parameter vectors, including the failed outcomes;
no passive or active optimization occurs.

Compute native (not resampled) observed non-event voltage percentiles,
first/last event, median inter-event interval, event peak, and early/late
non-event medians. Exclude the fixed +/-2 ms windows around observed
qualified spikes. Explicitly describe the time fraction and longest
contiguous duration above -40 / -20 mV and below -100 mV outside those
windows. These are descriptive thresholds, not new QC or a diagnosis of
plateau, depolarization block, or recording artifact. Reverify measured
pre-holding and flat command size, initial/pre-pulse voltages, and
post-pulse 25 ms window medians in the original NWBs.

Replay the prior frozen count-only and voltage-aware candidates without
search. Use the original union event mask for residual RMSE and report
signed residual and how much squared error occurs at observed >=-40 mV
or <=-100 mV. Keep all training and heldout roles; no retrospective
acceptance changes or parameter promotion. This can distinguish
candidate hypotheses about strong depolarization, recovery or extreme
voltage excursions, but cannot establish a mechanism or recording
failure without independent evidence.

## Reproduce

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.l1_waveform_diagnostics --output artifacts/human-l1-waveform-diagnostics.json
```

The public CI verifies all seven files, twelve frozen heldout count
predictions and previously reported heldout count-only voltage errors,
and exports aggregate diagnostics only. Initial engineering tests use
synthetic signals; actual waveform results require the real-data run.

## Actual independent results (2026-12-23)

The public standard runner reacquired all seven exact NWBs (169,594,858 bytes), diagnosed all 35 training and 12 heldout sweeps, and reproduced all previous heldout event counts and frozen count-only RMSE. All five unit tests passed. [Run 51358498293](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51358498293), aggregate artifact 17673716314.

One unusual record (e140f25f, 40 pA repeat 1, sweep 16) had two qualified spikes but its non-event median, 95th percentile, and maximum were all 0 mV. It stayed at or above -20 mV for a contiguous 838.64 ms, representing 84.54% of retained non-event samples; median in the final 25 ms of recovery was also 0 mV, versus -67.36 mV before stimulation. The high-voltage region contributed 98.77% of the count-only model squared residual and 99.55% of voltage-aware residual. The other 40 pA repeat returned to -66.20 mV, with median non-event voltage -46.83 mV. This marked discrepancy is consistent with a possible recording dropout/zero padding or clamp failure, not proof of its cause. The old outcome remains unchanged; any future dropout-quality rule must be justified and fixed on new data before fitting.

In the other eleven heldout sweeps, the count-only frozen model mean signed residual was negative in all eleven, ranging from -18.85 to -5.27 mV. No heldout record had a non-event interval below -100 mV. The remaining eleven had no non-event interval at or above -20 mV, but some occupied -40 to -20 mV for appreciable durations (e.g. 08c455ea 50 pA, 19.87% of non-event time and a 47.46 ms contiguous interval; 1c443fec 150 pA, 13.21%). These patterns motivate testing improved subthreshold depolarization dynamics and a prespecified waveform validity check, rather than merely increasing the spike-count search budget. They do not identify a specific ion-channel mechanism. All previous scientific pass/fail outcomes are retained; no data was retrospectively reclassified and no model parameters promoted.
