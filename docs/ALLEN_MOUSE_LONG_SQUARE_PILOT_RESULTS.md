# Allen Mouse Long Square Pilot Results

## Dataset and provenance

This report summarizes the bounded Allen Cell Types mouse electrophysiology pilot acquired by the repository workflow on 2026-12-21.

- Dataset: Allen Cell Types Database
- Species: *Mus musculus*
- Region: primary visual cortex (VISp)
- Specimens: 4
- Acquired derived sweeps across all protocols: 334
- Long Square sweeps analyzed: 102
- Analysis input: the derived pA/mV NPZ arrays and matching per-specimen JSON manifests from the `allen-mouse-pilot-derived-data` workflow artifact.
- Integrity: the four NPZ SHA-256 values matched their manifests; sweep IDs and paired stimulus/response arrays were checked before analysis.
- Source NWB files were not committed or included in the derived artifact.

## Per-specimen observations

Spike detection used an upward crossing of -20 mV with a 1 ms minimum inter-spike interval. Injected current was calculated from the recorded stimulus waveform relative to the 200 ms immediately preceding the stimulus. The stimulus duration was approximately 1 s.

| Specimen ID | Transgenic-line label | Layer | Long Square sweeps | Train / validation / test | Lowest tested positive current with a detected spike | Maximum observed firing rate |
|---:|---|---:|---:|---:|---:|---:|
| 322536988 | Sst-IRES-Cre | 6a | 15 | 12 / 1 / 2 | 90 pA | 76 Hz |
| 478058328 | Pvalb-IRES-Cre | 6a | 31 | 21 / 4 / 6 | 140 pA | 85 Hz |
| 488380827 | Rbp4-Cre_KL100 | 5 | 34 | 23 / 6 / 5 | 330 pA | 4 Hz |
| 565191603 | Vip-IRES-Cre | 4 | 22 | 16 / 3 / 3 | 40 pA | 3 Hz |
| **Total** | | | **102** | **72 / 14 / 16** | | |

These are observations from four individual specimens, not population estimates for the corresponding transgenic-line labels. The “lowest tested positive current with a detected spike” is a discrete step in the sampled protocol and is **not** a continuous rheobase estimate.

## Interpretation

The pilot confirms that the acquired recordings contain different current-response regimes across these four individual cells. In particular, the Pvalb and Sst recordings show substantially higher observed firing rates than the selected Rbp4 and Vip recordings under this threshold-based summary. This is a useful calibration signal, but it is not enough to conclude that the same ordering generalizes to the cell classes.

The result should constrain the next model-calibration stage in three ways:

1. Fit each specimen independently first; do not average these four cells into one cell-class parameter set.
2. Preserve the sweep-level train/validation/test labels for within-specimen response fitting, while explicitly treating this as same-cell validation rather than independent-cell generalization.
3. Compare voltage traces and spike timing in addition to firing rate. A model that matches only the f-I curve may still have incorrect subthreshold dynamics, latency, reset, or adaptation.

## Analysis limitations

- One specimen per selected transgenic-line label; the selection is a bounded pilot, not a probability sample.
- The deterministic split is by sweep. Sweeps from one specimen can occur in all three partitions.
- The fixed -20 mV threshold and 1 ms refractory setting affect spike counts.
- The analysis covers Long Square sweeps only; other acquired protocols are not summarized here.
- The “maximum observed firing rate” is the highest rate in the selected Long Square sweeps, not a physiological maximum.
- No AdEx/LIF parameters have been fitted or changed by this report.
- These are mouse VISp recordings and must not be treated as human or whole-brain measurements.

## Reproducibility

Run the analysis on the four matching NPZ/manifest pairs from the acquisition artifact:

```bash
python -m data.empirical.allen_cell_types.characterize \
  --input-dir ./allen-mouse-pilot-output \
  --output ./allen-current-clamp-report.json
```

The analysis code verifies the derived NPZ hash recorded in each manifest and rejects mismatched sweep IDs or invalid arrays.

## Licensing

The acquisition manifest records the Allen Institute terms as noncommercial research only unless written permission is obtained. Do not use these recordings or derived parameters in a commercial product or service without obtaining the required written permission and reviewing the applicable terms. Follow the Allen Institute citation policy in any public research output.
