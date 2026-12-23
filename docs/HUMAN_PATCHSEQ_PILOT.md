# Human Patch-seq electrophysiology pilot — 2026-12-23

## Data and governance

[20220630_AIBS_Patchseq_human, DANDI:000288 published version
0.260825.1705](https://dandiarchive.org/dandiset/000288/0.260825.1705)
(DOI [10.48324/dandi.000288/0.260825.1705](https://doi.org/10.48324/dandi.000288/0.260825.1705)).
Mei, Nicholas; Chartrand, Thomas; Kalmbach, Brian; Molnar, Gabor; Tamas,
Gabor; Lein, Ed (2026), DANDI Archive. Version metadata reports 36
recording files/cells, 12 subject groups, 1,049,737,334 bytes, exclusively
human taxonomy, CC BY 4.0, OpenAccess. [Archive terms](https://docs.dandiarchive.org/terms-policies/terms/)
apply; preserve source attribution and consent/privacy restrictions.
Do not infer absent demographics, anatomical detail, RNA or morphology
mapping; only species and numeric electrophysiology are used in this
pilot. No raw recordings or unrelated subject information are uploaded.

Four distinct subject-path groups were ranked by SHA-256 of
`20261223-human-patchseq:<subject group>`. The smallest NWB at most
40,000,000 bytes per group was selected, with a 128 MB total hard limit,
before opening any recording. The exact ID, size and provider SHA-256
are pinned in `data/empirical/human_patchseq/cohort.json`. The adapter
rechecks published version identity/species/license/access, complete
asset inventory and deterministic cohort selection; each asset is
downloaded from the official S3 host and verified before parsing.
It rejects oversized assets, unsupported series, nonfinite data,
duplicate/missing pairs, mismatched time axes, units or electrodes.
The mouse-only Allen Cell Types path is unchanged.

Run:

```bash
python -m pip install -r requirements-human-patchseq.txt
python -m data.empirical.human_patchseq.acquire --output human-patchseq-report.json
```

The default temporary cache is removed after inspection; an explicitly
selected local cache can be reused only if every file matches its
pinned length and SHA. The public CI artifact contains the source
citation/asset IDs, aggregate verification results and candidate
window metadata, not raw human voltage traces. Reacquisition is
reproducible from the public version.

## Actual pilot results

All four source files were downloaded (68,471,663 bytes) and verified
against provider SHA-256, with PyNWB 4.3.0 and Python 3.12 on the Dot
cloud. All 194 matched stimulus/response pairs were finite with equal
sample count and aligned sample rate/start time, including 167 current
clamp and 27 voltage clamp, 39,230,850 paired sample points. Source
current-clamp unit conversion is A -> pA and V -> mV, preserving the
source conversion and offset. No data from the mouse cohort were merged.

The initial strict single-pulse heuristic found only three traces
because the other recordings may include a brief access/test pulse.
Inspecting actual commands revealed 10 ms test pulses starting at 5
or 45 ms and stable baselines before a main one-second current step.
The new waveform classifier allows at most three preceding flat test
pulses <=50 ms, requires a flat main >=200 ms (1 pA tolerance), >=100 ms
quiet baseline before/after, and rejects sustained secondary pulses,
ramps and ambiguous waveforms. Initial 2 ms holding level must agree
with subsequent quiet intervals. Exact candidate indices use native
sampling; no resampling is performed. These are waveform candidates,
not a declaration of provider-certified "Long Square" protocols.

| Asset prefix | Current clamp | Voltage clamp | Candidate 1s steps | Negative / positive | Distinct step levels |
|---|---:|---:|---:|---:|---:|
| 118ba028 | 81 | 7 | 66 | 61 / 5 | 2 |
| eb4ca84b | 17 | 6 | 9 | 3 / 6 | 8 |
| 14ec2338 | 50 | 8 | 31 | 9 / 22 | 23 |
| 6ffde7c8 | 19 | 6 | 10 | 5 / 5 | 10 |
| Total | 167 | 27 | 116 | 78 / 38 | cell-specific |

All 116 selected windows have one-second main steps; the first cell
has many repeats of just two amplitudes and must not dominate or
inflate the independent evidence. The rejected 51 current-clamp
records remain accounted for rather than silently fit; protocol
names and rejection categories are reported in machine-readable form.
No spike-feature acceptance, fitted parameters or independent human
transfer are claimed. The four cells were inspected during classifier
development; they are **exploratory**, not untouched test cells. For
the next stage, lock a current-level split before fitting (all repeats
of a level grouped), measure cell-wise passive properties, and acquire
additional untouched donor groups before independent evaluation.

The existing [mouse VISp replication](ALLEN_INDEPENDENT_VISp_REPLICATION_RESULTS.md)
shows why cross-cell physiological transfer cannot be assumed. Human
H01 connectivity is separate, not a specimen-level pairing.
