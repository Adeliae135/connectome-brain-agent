# Additional human cortical Patch-seq release: DANDI 000337

## Source and selection

Chartrand, Thomas; Kalmbach, Brian; Mansvelder, Huib; Lein, Ed (2026).
*20220917_AIBS_Patchseq_human*, release 0.260917.2218, DANDI Archive.
[DOI](https://doi.org/10.48324/dandi.000337/0.260917.2218) ·
[Release](https://dandiarchive.org/dandiset/000337/0.260917.2218) ·
[Terms](https://docs.dandiarchive.org/terms-policies/terms/).
The published version metadata identifies Homo sapiens only, CC-BY-4.0,
OpenAccess, 21 NWB files, 12 subject-path groups, and 1,532,057,791 bytes.
This pilot covers public electrophysiology, not patient-level clinical analysis.
No raw files, subject demographics, RNA or morphology are redistributed.

Before opening traces, select at most four distinct public subject-path groups
using SHA-256 ranking of `20261223-human-000337:<group>`, smallest NWB per
group, <=80 MB each and <=240 MB total. Pin exact asset UUID, byte count,
and provider SHA-256. Four files total 170,132,259 bytes, all downloaded and
verified. The cohort is separate from 000288 by release, but we have not
established disjoint subjects or cells across releases; do not treat it as
an independent biological replication or pool it as unique donors.

## Data quality and waveform inspection

Pair only declared current- or voltage-clamp series with a unique matching
sweep number, electrode object and protocol, exact matching SI units,
sample rate, starting time and sample length; require finite converted data
and at most two million samples per series. Generic auxiliary TimeSeries
are counted but not interpreted. Unknown series types, ambiguous inventory
or missing human species fail closed. No trimming, interpolation, or
imputation rescues failed pairs. The earlier 000288 adapter remains unchanged.

| Asset ID prefix | Bytes | Declared pairs | Valid CC | Valid VC | Rejected | Paired samples | Candidate steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1412229e | 15,020,083 | 95 | 17 | 13 | 65 | 2,604,500 | 16 |
| 14a5bb03 | 57,495,097 | 123 | 56 | 14 | 53 | 7,434,925 | 0 |
| 608ca70b | 31,954,512 | 102 | 51 | 40 | 11 | 14,885,000 | 33 |
| a68df04e | 65,662,567 | 73 | 65 | 3 | 5 | 32,782,500 | 58 |
| Total | 170,132,259 | 393 | 189 | 70 | 134 | 57,706,925 | 107 |

Actual run: 118 nonfinite pairs, 11 unequal-length pairs, 5 invalid or
oversized shapes rejected. 28 generic stimulus auxiliary TimeSeries excluded
from clamp pairing. Of 189 valid CC pairs, waveform-only classification
identifies 107 conservative one-second main square steps (36 negative,
71 positive). One file yields no qualifying step; retain it in the
report. These are not provider-assigned Long Square labels and no
parameters are calibrated or promoted. Source 000288 and 000337 together
contain 11 verified files, 595 valid pairs and 121,207,925 paired sample
points, without implying 11 unique cross-release subjects.

## Reproduce

Install the pinned optional NWB requirements, then run:

```sh
python -m pip install -r requirements-human-patchseq.txt
python -m data.empirical.human_patchseq.additional_release --output artifacts/human-patchseq-additional.json
```

The targeted public-repository GitHub Actions job independently reacquires
only the pinned samples and compares the aggregate totals to the registry.
Only the derived report is uploaded. Distinct release does not establish
independence; additional cell-resolved molecular and morphology evidence
and grouped held-out amplitude validation are needed before integration.
