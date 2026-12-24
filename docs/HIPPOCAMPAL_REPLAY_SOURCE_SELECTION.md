# Rat hippocampal replay source selection

Phase 3 needs empirical support for memory replay and consolidation,
separate from within-session human local count prediction and synthetic
STDP/retention experiments. Rat dorsal CA1 data are complementary, not
human connectivity or a mechanism established by recording alone.

Two fixed public source releases, based on the official archive
descriptions:

- [DANDI 000115](https://dandiarchive.org/dandiset/000115),
  0.210914.1732, DOI 10.48324/dandi.000115/0.210914.1732,
  57 files, four rats, archival control-cohort recordings reported by
  the later study. CC-BY-4.0 listed; exact access fields must verify.
- [DANDI 000629](https://dandiarchive.org/dandiset/000629),
  0.240627.0646, DOI 10.48324/dandi.000629/0.240627.0646,
  114 files, four rats, neurofeedback cohort. Archive lists CC-BY-4.0
  and OpenAccess. Not a randomized comparison inferred from metadata.

Metadata-only: verify exact published IDs, DOI, license, OpenAccess,
rat species and complete inventory. Exclude 56 prior known ID/digest
pins (50 human clamp, four full functional, two partial ECoG).
Rank distinct source path groups by fixed SHA-256 seed
`20261224-rat-ca1-replay-metadata`, smallest NWB per group,
up to two per source. Whole-file candidate cap 120 MB/240 MB per
source; larger pins range-only. Unknown source eligibility is explicitly
recorded; no credential workaround or raw signal access. No subjects'
path labels are reported. Actual published hashes must be checked
before bytes are decoded. No assertion that a smallest file contains
valid replay events: neural/time fields need separate source-specific
verification, and replay analysis requires a predeclared event rule
and controls beyond these metadata. No model promotion.


## Actual raw-source metadata audit (PR #389)

[Workflow 51586818041](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51586818041)
passed 30 tests. DANDI 000115's exact release identity/license/access
check did not verify; no pins or raw bytes. Do not bypass the check.
DANDI 000629 published OpenAccess CC-BY-4.0, 114 rat NWBs, 4 source
groups, 16,808,409,955,494 bytes. Smallest NWB 57,723,464,841 bytes;
largest 212,879,819,407 bytes. No whole-file candidate under the cap.
Two independent range-only metadata pins, no overlap, raw zero.
Exact report: `data/empirical/hippocampal_replay/dandi_replay_manifest.json`.

## Author-processed replay data audit

The [primary paper](https://elifesciences.org/articles/90944) identifies
[processed replay analysis data v1](https://doi.org/10.6084/m9.figshare.24919590.v1).
This may directly support replay/retention experiments without downloading
terabytes of continuous raw data. Audit the exact public v1 article and
file inventory through [Figshare API v2](https://docs.figshare.com/v2/).
Confirm DOI, public/nonembargoed access, CC-BY-4.0 or CC0, file size and
provider MD5; no file download or archive extraction until frozen pins.
Select no more than three eligible native MAT/CSV/TSV/JSON/NPZ/HDF5/ZIP
files, 80 MB each/160 MB total, replay-related names first, then smallest
size/file ID, avoiding repeated digest. No indication that these files
actually contain usable replay event fields until checked separately.
Processed results are not novel event detection, raw acquisition, or
biological proof of a simulator's learning mechanism.


## Author-processed audit outcome (PR #390)

[Workflow 51588248739](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51588248739)
passed 31 tests. Exact Figshare article identity/license/access checks
did not all verify; no candidates, no file bytes. The result is retained
in `data/empirical/hippocampal_replay/processed_replay_metadata_qc.json`.
The follow-on public metadata diagnostic reports individual boolean
checks without relaxing the gate or attempting file access.

## Bounded 000629 first-source neural schema/window probe

Use only first immutable range-only pin from the frozen DANDI metadata.
Reverify the source release and asset metadata before range access.
Use the shared strict 206/Content-Range/ETag range reader, 256 KiB
blocks, 32 MiB and 128 requests total; no full-file fallback. Search
immediate hard-linked groups of standard acquisition and ecephys/LFP
containers only, exact ElectricalSeries type. Choose deterministic
hashed path order before any signal data. Record only path hash,
source dimensions/dtype and validated rate. Unit schema presence only,
no spike timestamp values. Accept numeric nonexternal nonvirtual arrays
with at most 32 MiB decompression chunks. Read at most one fixed
midpoint 0.1-second window, first four channels, only with verified
regular time, voltage conversion and finite channel scaling. If
unsupported, report explicit insufficient status; no source switching
or hidden fallback. No subject/behavior/position/electrode field access,
whole-source SHA claim, event detection, or model promotion.


## First raw source schema result (PR #391)

[Workflow 51589698382](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51589698382)
passed seven tests. The first 57.7 GB NWB was sampled only at the HDF5
schema layer: five ranges, 1,310,720 reserved bytes. One typed
ElectricalSeries, 178,063,048 sample positions by 128 channels, int16.
No units group. Explicit timestamp dataset rather than regular
starting-time/rate axis; first attempt retained insufficient signal
scope instead of guessing a rate. No actual voltage values decoded.
Exact aggregate: `data/empirical/hippocampal_replay/first_range_schema_qc.json`.
Figshare diagnostic confirmed identity and access flags, but eligible
license check failed. No file access is authorized in this workflow.

## Explicit local timestamp adaptation

Repeat the exact prior neural schema, then verify aligned 1D timestamp
array with seconds unit, read a centered block of at most 10,001
timestamps, retain only finite strictly increasing local intervals.
Use median interval and maximum absolute deviation, tolerance
max(1 ns, 1% of local median); no uniform sampling-rate assumption
outside this block. Fixed centered 0.1-second window at that local
rate, with actual interval duration checked, first four source
channels, validated conversion and gains. No interpolation or
reselection on failure; no absolute timestamp or signal publication.
Original strict 32 MiB/128-request budget and no whole-file fallback.


## Actual fixed explicit-time window (PR #392)

[Workflow 51591464069](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51591464069)
passed 35 tests. Previously verified schema reproduced. Range traffic
6,815,744 bytes in 26 requests, not a whole-file digest. 10,001 explicit
timestamps, local median interval 33.3786 µs (29,959.31 Hz), maximum
interval deviation 0.2384 µs. Fixed window 0.0998669 seconds, 2,996
samples × four channels = 11,984 finite values, 74 exact zeros.
Mean 3.9975 µV and RMS 131.7239 µV. No absolute timestamps or raw
samples released. Exact aggregate:
`data/empirical/hippocampal_replay/first_explicit_time_qc.json`.
The local clock estimate is not a full-record sampling-rate claim.

## Predeclared timestamp-aware descriptive ripple-band comparison

The [primary study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11221834/)
uses 150–250 Hz for offline SWR analysis, with location-verified CA1
tetrodes, epoch baseline and duration thresholds. Those conditions
are not established here. Use only the exact previously verified
0.1-second four-channel window, including the explicit timestamps.
Reproduce voltage/time summary exactly before projection.

Fixed equal-complexity bands of 10 frequencies (10 Hz multiples):
50–140 Hz, 150–240 Hz and 250–340 Hz. For each, center sine and
cosine basis columns at actual relative timestamps, verify rank and
condition, orthogonally project each demeaned finite nonconstant
channel, and report mean explained variance fraction. Different
bands are not necessarily mutually orthogonal; their fractions are
not additive PSD. Compare 32 fixed-seed time permutations, preserving
marginal amplitudes and cross-channel correspondence, with no
selected windows, threshold tuning, event counts or significance
claim. Unknown electrode location, behavioral epoch and single
window preclude generalization or replay detection. No raw values
or timestamp arrays published, same 32 MiB/128-request limits.


## Actual first-source comparison (PR #393)

[Workflow 51593950462](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51593950462)
passed 35 tests. Exact prior timestamp/voltage QC reproduced, 7,340,032
range bytes/28 requests, four finite nonconstant channels. Each basis
has rank 20 and condition number approximately 1.014. Mean explained
variance fractions are descriptive projections, not PSD.

| Band (Hz) | Actual | Shuffle mean | Shuffle maximum |
|---|---:|---:|---:|
| 50–140 | .292855 | .006591 | .010058 |
| 150–240 | .022971 | .006478 | .010243 |
| 250–340 | .008827 | .007088 | .010552 |

Ripple-band projection exceeds the 32 time permutation scores, but
the lower-frequency flank is substantially stronger. No event-specific,
population-significance or replay conclusion. Exact report:
`data/empirical/hippocampal_replay/first_ripple_projection_qc.json`.

## Independent second frozen-source probe

Use the second metadata pin from a distinct source path group in the
same 000629 release. Same strict 32 MiB/128-range budget, no full
download, same deterministic typed series and explicit local
timestamp validation, fixed midpoint 0.1 seconds/first four channels,
and the exact projection code and 32 time permutations. No new
selection if schema, timing, voltage or basis validity fails; preserve
insufficient status. The first pin is not redownloaded.
No event detection, session-level comparison, behavioral context,
whole-file SHA, or model promotion.


## Actual independent second source (PR #394)

[Workflow 51595637376](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51595637376)
passed 36 tests. 95.06 GB second source, 20,399,213 reserved range
bytes in 78 requests. Schema 293,261,117 × 128 int16, one electrical
series, no units group. Same fixed local clock test: 29,959.31 Hz,
0.0998666 s, 2,996 × four channels = 11,984 finite positions,
159 zero, mean 24.5068 µV and RMS 63.9793 µV.

| Band (Hz) | Actual | Shuffle mean | Shuffle maximum |
|---|---:|---:|---:|
| 50–140 | .218393 | .006375 | .011638 |
| 150–240 | .060991 | .006496 | .012558 |
| 250–340 | .023968 | .006629 | .010306 |

Both fixed windows have ripple-band projection above the 32 time
permutations, with stronger lower flank. No SWR event, population
significance or causal claim; not additive PSD. Both sources together
give 23,968 finite values across two windows, not full recordings.
Exact aggregate: `data/empirical/hippocampal_replay/second_ripple_projection_qc.json`.
No model promotion. Further replay identification would require
location-verified tetrodes, longer baseline and source event labels.
