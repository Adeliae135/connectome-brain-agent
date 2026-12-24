# Human functional neurophysiology source selection

Single-cell clamp calibration can constrain intrinsic dynamics, but it does
not validate network-level neural activity, memory or task performance.
Start with two human studies and keep them separate:

| Source | Published version | Public archive inventory | Planned research question |
|---|---|---|---|
| [AJILE12, DANDI 000055](https://dandiarchive.org/dandiset/000055) | 0.261123.1703 | 55 files / 12 reported subjects / 845.9 GB | Time-resolved ECoG population statistics |
| [Sternberg working memory, DANDI 000469](https://dandiarchive.org/dandiset/000469) | 0.240123.1806 | 41 files / 21 reported subjects / 9.8 GB | Single-unit memory maintenance activity |

Both published archive pages report CC-BY-4.0 and OpenAccess. The
[AJILE12 data descriptor](https://doi.org/10.1038/s41597-022-01280-y)
describes continuous ECoG and pose estimates from long-term recordings;
the Sternberg archive describes single-unit activity in medial temporal
and frontal regions. These are clinical-monitoring research samples,
not population-wide brain maps. Use only approved open research data,
respect [DANDI terms](https://docs.dandiarchive.org/terms-policies/terms/)
and applicable consent/privacy constraints, and cite exact sources.
Do not access video, pose/behavior, clinical notes, demographics or
electrode localization for this initial metadata-only stage.

Predeclare complete immutable release inventories, human species,
published license/access and SHA-256 metadata verification. Select up to
two distinct source-path groups per dataset by deterministic hashed rank.
Prefer the smallest NWB per group only if each full file is at most
120 MB and total full candidate bytes at most 240 MB per source; fill
the remaining places with range-only metadata candidates. No raw
data, full or partial, will be downloaded in this stage. Store IDs,
sizes, digests and aggregate counts only, not source paths or
subject-level fields. A range-only pin requires a separately verified
strict byte-limited reader, explicit permitted neural field and bounded
sampling window before any data access; it is not a full-file download
plan. Provider-reported digests are not independently verified bytes.

After metadata pins freeze, choose the feasible route: small exact
NWB acquisition or narrowly scoped, hard byte-budget partial neural
array inspection. Do not use raw imagery or identifiable data. For
partial reads, record exact immutable source and per-range checks;
do not claim whole-file SHA-256 verification. Compare population
statistics or working-memory firing activity on appropriately scoped
tasks, without interpreting clinical states, making diagnoses,
or claiming equivalent intelligence.


## Actual metadata inventory (PR #381)

[Workflow 51570626342](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51570626342)
passed 28 tests. AJILE12 55 NWBs, 12 path groups, exactly 845,869,916,389
bytes total; smallest 8,423,948,193 bytes, no bounded full-file group.
Two range-only pins retained. Sternberg 41 NWBs, 21 path groups,
9,788,560,252 bytes total; smallest 25,582,000 bytes and seven groups
qualify for bounded full acquisition. Fixed selection two pins,
25,582,000 and 61,340,496 bytes, total 86,922,496 bytes. No raw bytes
accessed. Full metadata-only report frozen in
`data/empirical/human_activity/functional_source_manifest.json`.

## Bounded whole-file Sternberg neural QC

Use only the two whole-file candidates, never the AJILE12 range-only
pins. Reproduce immutable manifest, verify actual bytes and SHA-256 in a
temporary cache. The [source data descriptor](https://doi.org/10.1038/s41597-024-02943-8)
documents screening versus Sternberg session identifiers, ragged unit
spike timestamps and trial-level timing and load fields. The reader
takes only a fixed allowlist of spike timestamps, ragged indices, trial
start/stop and (for the Sternberg task) maintenance onset, probe onset
and load. Do not read subjects, images, electrode geography, task
responses or raw waveform fields. Reject nonlocal/virtual HDF5 storage
and shape/type errors, invalid jagged bounds and unsorted/nonfinite
units without silently sorting. Quantify empty/rejected units and
valid nonoverlapping trial intervals. Maintenance windows are half-open,
and pooled rates are valid event counts divided by unit-time exposure,
reported only in aggregate per task load and source file. No individual
spike trains or trials published. No fit or claim of working-memory
performance; screening data alone cannot establish delay-period behavior.

```sh
python -m pip install numpy==2.5.5 h5py==3.16.0 pytest
python -m data.empirical.human_activity.sternberg_raw --output artifacts/human-sternberg-raw-qc.json
```


## Actual Sternberg neural records (PR #382)

[Corrected workflow 51573265349](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51573265349)
passed 33 tests; the complete report exactly reproduced the first run.
Both bounded whole NWB files verified by exact bytes and SHA-256.
The author-documented task is Sternberg for both. 27 sorted units,
39,869 strictly increasing finite spike timestamps, 243 valid trials
and maintenance windows, zero unit/trial rejections. Complete aggregate
report in `data/empirical/human_activity/sternberg_raw_qc.json`.

| Asset prefix | Units | Spikes | Trials | Pooled maintenance rate at load 1/2/3 (Hz) |
|---|---:|---:|---:|---:|
| bb415d95 | 5 | 11,259 | 135 | 2.067 / 2.030 / 1.915 |
| 01165f77 | 22 | 28,610 | 108 | 1.539 / 1.622 / 1.528 |

These descriptive rates neither establish working-memory capacity nor
predict behavior. Preserve task-specific validation, unlike clamp paired
sample metrics. Human sources now include 50 clamp NWBs and two functional
NWB files, not 52 unique donors. No model fit or promotion.

## Predeclared AJILE12 strict byte-range probe

The smallest full AJILE12 file exceeds 8 GB. Use only the first
range-only frozen pin; reproduce source metadata, validate source size,
provider digest and public S3 URL. Custom file object permits only
exact validated HTTP 206 ranges, Content-Range/size, stable ETag and
If-Match on subsequent reads; no full-body fallback. Each response
reserves its length against 32 MiB / 128 requests before reading.
Fixed 256 KiB cache blocks, bounded memory, ledger of range checksums
without publishing bytes, source URL or subject fields. A partial ledger
is not whole-file SHA-256 verification.

The [AJILE12 descriptor](https://doi.org/10.1038/s41597-022-01280-y)
and [DANDI streaming guidance](https://docs.dandiarchive.org/example-notebooks/tutorials/bcm_2024/analysis-demo/)
support accessing the neural ElectricalSeries independently. Restrict
HDF5 values to data, starting-time rate attribute and optional per-channel
conversion; no pose, behavior, imagery, demographics or location. Reject
nonlocal/external/virtual storage and oversized decompression. Require
source 500 Hz and physical voltage units. Take three fixed one-second
windows at quarter/middle/three-quarter recording indices, first eight
channels, report finite/NaN/inf/zero counts, mean and RMS only. No
selection on neural outcomes; gaps stay visible. Do not interpret
clinical states or claim biological representativeness.

```sh
python -m pip install numpy==2.5.5 h5py==3.16.0 pytest
python -m data.empirical.human_activity.ajile_range_probe --output artifacts/human-ajile-range-qc.json
```


## Actual first AJILE12 range probe (PR #383)

[Workflow 51575347218](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51575347218)
passed 28 tests. First pinned 14,686,312,402-byte object: 75 exact
HTTP 206 ranges, 19,617,746 reserved transfer bytes (18.71 MiB), below
32 MiB and 128-request hard cap. The provider file SHA remains metadata;
ordered range ledger verified and no whole-file download. Source
array was 43,200,000 time samples by 92 source channels at 500 Hz
(24 hours represented, not acquired). Three fixed 500×8 windows,
12,000 finite sample positions, zero NaN, infinity or zero positions.

| Start index | RMS voltage (µV) | Mean voltage (µV) |
|---:|---:|---:|
| 10,799,875 | 26.591 | −1.452 |
| 21,599,750 | 37.419 | −0.678 |
| 32,399,625 | 42.539 | 3.971 |

Exact aggregate report frozen at
`data/empirical/human_activity/ajile_first_range_qc.json`.
Registry status remains metadata registered with an explicit partial
acquisition record to avoid confusing it with an entire verified file.

## Predeclared second-source spectral summary

Read the same predetermined windows on both previously selected source
objects under independent original byte budgets; first basic voltage
statistics must reproduce exactly. No filtering or interpolation to hide
nonfinite channels: exclude those channels from spectral calculations
and count them, keep finite constant channels visible. Demean each
finite one-second channel, apply a rectangular one-sided periodogram
in V²/Hz, 1-Hz bins, verify power/variance agreement (Parseval).
Aggregate across finite channels and fixed bands [1,4), [4,8), [8,13),
[13,30), [30,80), [80,150), [150,201) Hz including the 200-Hz bin.
Report absolute band power, normalized fractions where nonzero, and
outside-band power. Short rectangular-window leakage and very small
sample support preclude general conclusions about neural rhythms. No
behavioral, clinical or anatomical interpretation, and no model match:
the simulator has not established a validated ECoG observation model.
No whole-file download or raw signal publication.


## Actual dual partial ECoG spectra (PR #384)

[Workflow 51577051733](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51577051733)
passed 32 tests. Exact first source basic statistics and range-ledger
digest reproduced. Second pinned object: 71 exact ranges,
18,612,224 reserved bytes, actual 43,200,000 × 96 at 500 Hz; first
and last 500×8 windows fully finite, middle 4,000 values all NaN.
No interpolation or replacement. Two partial sources total 38,229,970
reserved transfer bytes, 146 ranges, 24,000 sample positions, 20,000
finite and 4,000 missing. Five valid spectral windows, one fully
missing. Neither whole file was verified. Full aggregate report
`data/empirical/human_activity/ajile_dual_spectral_qc.json`.

| Asset prefix | Valid windows | RMS (µV) first/mid/last | 1–3 Hz fraction first/mid/last |
|---|---:|---:|---:|
| 32de40d1 | 3/3 | 26.59 / 37.42 / 42.54 | .623 / .617 / .413 |
| e18a1868 | 2/3 | 70.08 / — / 40.13 | .700 / — / .246 |

Parseval maximum error 3.31×10⁻²⁴ V² across finite windows. Very
short, unmatched source windows and unidentified channels do not
establish a generalizable spectrum or model observation correspondence.

## Predeclared Sternberg held-out count controls

Use the two pinned and independently byte-verified Sternberg files.
Reproduce exact prior neural and trial QC before experimental extraction,
using the same strict HDF5 allowlist. Use the first fixed 1 s of each
valid maintenance interval, with trial order split before observations:
first two-thirds of original trial indices train, remaining indices
held out. Preserve missing or invalid trials; require at least three
train and one heldout trial per load. Use all strictly valid units,
without selecting them by outcomes.

Two simple Poisson controls trained independently per recorded unit:
pooled firing rate from training counts (fixed one count/one second prior),
and load-conditioned rate shrunk toward the pooled rate with five
fixed pseudo-trials. Freeze all predictions before counting heldout
spikes, then score count NLL, event Brier and count MAE, per load and
overall. All predictions have fixed one-second duration; known nominal
task load is an input, not a predicted cognitive state. This is a
within-session statistical baseline, not memory task performance or
biologically faithful circuit learning. No outcome-based tuning,
demographics, individual spike arrays, responses or stimuli read or
published; no model promotion.


## Actual held-out Sternberg count controls (PR #385)

[Workflow 51578887493](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51578887493)
passed 33 tests, exact previous raw QC reproduced in both sessions.
No excluded trials. Five-unit session trained on 90 trials and held out
45 (225 unit-trial predictions, 284 spikes); 22-unit session trained
on 72 and held out 36 (792 predictions, 1,133 spikes). Total 1,017
held-out observations. Exact report:
`data/empirical/human_activity/sternberg_heldout_qc.json`.

| Session | Model | Poisson NLL | Event Brier | Count MAE |
|---|---|---:|---:|---:|
| bb415d95 | pooled | 2.8516 | .44317 | 2.2203 |
| bb415d95 | load-conditioned | 3.0472 | .46020 | 2.2525 |
| 01165f77 | pooled | 1.4937 | .21133 | 1.0981 |
| 01165f77 | load-conditioned | 1.5060 | .21474 | 1.1128 |

Pooled outperformed the load-conditioned control in all three overall
and equal-load metrics for both sessions. This is negative evidence
for this particular predictor, not a general claim about load effects.
No model promotion, cognitive performance claim or tuning.

## Predeclared local history predictor

Repeat the same two exact raw sources, match the earlier chronological
split and both control scores exactly. Predict the same first 1 s of
maintenance from the preceding fixed 1 s of each unit's activity, entirely
inside the trial. If a previously valid trial lacks that history, report
insufficient matched coverage rather than selecting other trials.

Per-unit input is log(1+count), standardized only on training contexts,
standard-deviation floor .25, and tanh bounded. Initialize an intercept
from the pooled training rate, slope zero. Run one chronological training
pass; for each unit independently, normalized error
`clip(observed - predicted_rate, -10, 10)/(1+predicted_rate)`,
intercept update .02 times error, slope update .02 times error times
local history feature, slope bounded ±1.5 and rate [0.001,100] Hz.
Compare an identical intercept-only update control, and both prior
Poisson controls, on exactly the same heldout trials. No layers,
backpropagation, hyperparameter tuning, other-unit target feedback,
or test-time parameter update. Freeze predictions before heldout
maintenance counts are observed; the preceding observed activity is
the explicit inference input. This is a simple local supervised
statistical rule, neither STDP nor a validated recurrent brain circuit;
no cognitive or mechanistic inference and no model promotion.


## Actual local-history predictor (PR #386)

[Workflow 51580667490](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51580667490)
passed 32 tests; exact prior source QC and both baseline scores reproduced.
No exclusions: 81 heldout trials, 1,017 unit-trial predictions and 1,417
spikes; 27 nonzero slopes, none at the bound. The full aggregate report
is pinned at `data/empirical/human_activity/sternberg_local_history_qc.json`.

| Session | Model | Poisson NLL | Event Brier | Count MAE |
|---|---|---:|---:|---:|
| bb415d95 | pooled | 2.85155 | .44317 | 2.22032 |
| bb415d95 | local bias only | 2.63098 | .42446 | 1.99420 |
| bb415d95 | local history | 2.24199 | .37115 | 1.65539 |
| 01165f77 | pooled | 1.49366 | .21133 | 1.09809 |
| 01165f77 | local bias only | 1.48537 | .20946 | 1.08759 |
| 01165f77 | local history | 1.46108 | .20388 | 1.05600 |

History improves all overall and equal-load metrics versus all three
controls in both sessions. Weighted over the 1,017 predictions, pooled
to history NLL drops 8.93%, Brier 8.28%, MAE 11.72%. These observations
are not independent population samples. Previous observed activity may
explain persistence; this does not identify a circuit mechanism or
demonstrate cognition, and the model is not promoted.

## Predeclared independent Sternberg replication

Before reading any new recordings, inspect the exact published 000469
inventory and verify the original two metadata pins again. Exclude
their entire source path groups plus all 54 prior asset IDs and SHA
digests (50 full clamp, two full Sternberg and two partial AJILE).
Rank remaining source groups by fixed SHA-256 seed
`20261224-sternberg-local-history-independent`; only source
`ses-2` Sternberg NWBs qualify, one smallest qualifying file per group,
at most two, 120 MB each and 240 MB total. Freeze metadata pins before
raw access; no screening-session substitutions or outcome-based
replacement. Less than two eligible distinct pins is explicitly
insufficient. Task designation is metadata only until raw verification.

In a separate validation step, verify byte hashes and task/time field QC,
then repeat the exact locked local predictor, chronological split,
controls, prior, scale, rates, learning rule and scores above without
hyperparameter tuning. Preserve all failures and insufficient cases.
Replication requires lower overall NLL and MAE than pooled and
bias-only controls in **each** independently comparable session, plus
report Brier, per-load/equal-load metrics and all QC/exclusions.
Two valid independent sessions are required to call replication
supported; if fewer qualify, report insufficient. No donor generality,
model promotion, clinical, or cognition claim. No raw data publishing.


## Independent metadata selection (PR #387)

[Workflow 51583259721](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51583259721)
passed 30 tests. Four distinct eligible Sternberg source path groups,
excluding both original groups and 54 prior asset/digest pins. Two
new pins, 127,423,640 bytes total, no overlap or raw access.
Exact aggregate selection frozen in
`data/empirical/human_activity/sternberg_replication_manifest.json`.
The independent experiment uses these exact two pins with no
replacement and revalidates metadata and byte integrity.


## Actual independent replication (PR #388)

[Workflow 51584956475](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51584956475)
passed 12 tests. Both selected originals had exact byte size and SHA-256:
127,423,640 bytes, 24 strictly valid sorted units, 59,582 timestamps,
243 valid trials. No outcome-based replacement or dropped trials.
Both sessions compared; 81 heldout trials, 981 unit-trial predictions,
2,593 observed spikes. All 24 history slopes nonzero, none at bound.
Exact aggregate: `data/empirical/human_activity/sternberg_replication_qc.json`.

| Session | Model | Poisson NLL | Event Brier | Count MAE |
|---|---|---:|---:|---:|
| 5d348c68 | pooled | 2.35554 | .17855 | 2.35888 |
| 5d348c68 | local bias only | 2.34906 | .17655 | 2.32890 |
| 5d348c68 | local history | 2.27924 | .16995 | 2.26736 |
| d452ea33 | pooled | 1.40267 | .17893 | .99817 |
| d452ea33 | local bias only | 1.40132 | .17891 | 1.00247 |
| d452ea33 | local history | 1.39592 | .17688 | 1.00152 |

The preregistered two-session replication criterion was **not supported**:
one session passed, the other had slightly worse count MAE than pooled
despite improved overall NLL and Brier. Its equal-load count MAE also
worsened. Weighted pooled-to-history NLL improved 2.45%, Brier 3.33%,
MAE 2.94% across 981 unit-trial predictions. This weighting does not
make observations independent; no significance or generalization claim.
No post-hoc retuning or promotion. Initial and independent cohorts are
separate registry entries within the same dataset record.
