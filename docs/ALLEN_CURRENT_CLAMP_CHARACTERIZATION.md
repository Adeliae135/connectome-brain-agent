# Allen Cell Types Long Square Characterization

This module consumes the metadata-only provenance manifests and derived NPZ
files emitted by `data.empirical.allen_cell_types.acquire`. It does not
download source data and does not alter the acquired recordings.

## Run

Place the four `specimen_*_derived_sweeps.npz` files and matching
`specimen_*_manifest.json` files from the `allen-mouse-pilot-derived-data`
workflow artifact in one directory, then run:

```bash
python -m data.empirical.allen_cell_types.characterize \
  --input-dir ./allen-mouse-pilot-output \
  --output ./allen-current-clamp-report.json
```

The loader verifies the NPZ SHA-256 against each manifest, enforces the
mouse-only pilot scope, checks sweep IDs, and validates finite paired
stimulus/response arrays.

## Current metrics

Only Allen `Long Square` sweeps are summarized in this first pass. The
analysis uses the recorded stimulus waveform to calculate the injected
current relative to the pre-step baseline. It computes baseline voltage,
stimulus voltage range, upward voltage-threshold crossings, firing rate,
inter-spike intervals, ISI coefficient of variation, and a descriptive
spike-frequency adaptation index.

The default spike detector uses an upward crossing of -20 mV and a 1 ms
refractory interval. These are analysis settings, not universal biological
constants. The threshold can be changed with `--spike-threshold-mv`.

## Interpretation boundaries

- `observed_first_spiking_current_pA` is the lowest positive current step in
  this recording at which at least one spike was detected. It is not a
  continuous rheobase estimate.
- This pilot contains one recorded specimen per selected transgenic-line
  label. It cannot establish line-level population statistics.
- The acquisition split is deterministic by sweep, not by cell. Sweeps from
  one cell can occur in train, validation, and test partitions.
- This report is descriptive and is not yet an AdEx/LIF parameter fit.
- The recordings are mouse visual-cortex data, not human or whole-brain data.
- The current Allen terms recorded in the manifests restrict this workflow to
  noncommercial research unless written permission is obtained.

The next calibration stage should fit only training sweeps, preserve the
validation/test separation, compare against the existing AdEx/LIF baseline,
and report per-specimen errors. Independent-cell generalization requires
additional specimens held out by cell, not merely by sweep.
