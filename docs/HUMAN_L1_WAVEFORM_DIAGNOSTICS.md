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
