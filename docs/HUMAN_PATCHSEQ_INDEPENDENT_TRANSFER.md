# Independent human passive transfer — 2026-12-23

## Predeclared source and cohort

The exploratory source parameters, arithmetic mean, engineering baseline,
source report SHA-256, target asset IDs, provider checksums and donor-group
selection were frozen in
`data/empirical/human_patchseq/independent_cohort.json` before any of
the three target responses were acquired. See
[exploratory passive calibration](HUMAN_PATCHSEQ_PASSIVE_CALIBRATION.md).
All four exploratory subject-path groups are excluded, including any
other recording files from those groups. Only three remaining groups
in the exact published [DANDI 000288/0.260825.1705 release](https://dandiarchive.org/dandiset/000288/0.260825.1705)
met the 40 MB/file cap. Source DOI and citation are preserved in
the independent machine-readable report; CC BY 4.0 and OpenAccess
are checked again, with [archive terms](https://docs.dandiarchive.org/terms-policies/terms/).
No target parameter fitting, passive refitting, target-based parameter
selection or model promotion. No raw human recordings or unrelated
participant metadata are published.

The evaluation reuses the exact acquisition, command waveform classifier,
quality gate and analytic passive RC forward model from the source study.
Use measured holding current and observed initial voltage as explicit
inputs, not fitting parameters. Evaluate full native main pulse and
100 ms recovery; score every eligible negative current level and report
all rejected, insufficient or unsuccessful donors. The prespecified mean
candidate must improve RMSE >=10% and have RMSE <=5 mV at every eligible
level, with at least three distinct eligible negative levels per donor.
The two individual frozen source estimates are fixed diagnostics only.

```bash
python -m pip install -r requirements-human-patchseq.txt
python -m data.empirical.human_patchseq.independent_transfer --output human-independent-report.json
```

Optional local cache is SHA-verified before reading. The targeted free
verification workflow runs this evaluation and publishes only aggregate
metadata/results; it does not rerun the source optimizer.

## Actual acquisition and zero-shot results

All three new source assets were downloaded and matched the pinned sizes
and SHA-256 values (64,030,346 bytes), confirmed human, with aligned SI
units, timing and complete finite paired sweeps. Python 3.12/PyNWB 4.3.0
on the Dot cloud:

| Independent asset prefix | Current clamp pairs | Voltage clamp pairs | Main pulse candidates | Eligible negative sweeps / levels |
|---|---:|---:|---:|---:|
| d53fdde8 | 35 | 9 | 13 | 3 / 3 |
| f78bc98d | 27 | 7 | 11 | 5 / 5 |
| a7cb9b96 | 57 | 7 | 30 | 9 / 5 |
| Total | 119 | 23 | 54 | 17 / 13 |

24,270,150 paired sample points. Of 33 negative candidate windows, 16
were excluded by the unchanged suprathreshold-voltage criterion
(one in f78bc98d, 15 in a7cb9b96). The 21 positive candidate windows
are characterized separately, not fitted. With the exploratory pilot,
the project now has seven SHA-verified real human-cell files, 336 paired
current/voltage clamp records (286 current, 50 voltage), 63,501,000
paired sample points and 170 main-step candidates from seven subject
path groups. This is a small selected cohort, not a human cell census.

Level-balanced mean native RMSE (mV), fixed candidates (no target fitting):

| Independent asset | Engineering default | Source estimate 1 | Source estimate 2 | Frozen mean | Level criteria pass |
|---|---:|---:|---:|---:|---:|
| d53fdde8 | 4.606 | 5.429 | 6.995 | 5.378 | 0/3 |
| f78bc98d | 3.736 | 8.532 | 7.322 | 6.656 | 0/5 |
| a7cb9b96 | 20.570 | 14.454 | 16.057 | 16.443 | 0/5 |

**0/3 donors and 0/13 eligible donor-current levels met the predeclared
criteria.** The frozen mean worsened two donors and improved mean
error in the third, but absolute errors remained far above threshold.
Neither source estimate establishes a general human passive parameter
set. Retain the cell-specific modeling requirement and treat all source
fits as exploratory. Do not promote any parameter. Future acquisition
should expand human data with explicit cell-type/protocol provenance
and independent donor partitions; any cell-specific adaptation on
these already inspected targets is retrospective, not fresh independent
validation.
