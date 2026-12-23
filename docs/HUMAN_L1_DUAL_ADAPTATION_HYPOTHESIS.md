# Prospective dual-timescale adaptation hypothesis

The [frozen timing diagnosis](HUMAN_L1_PROSPECTIVE_TIMING_DIAGNOSIS.md)
showed early excess firing and overly long sustained intervals in
some conditions, with heterogeneous signed onset errors. This motivates
testing separation of rapid spike feedback and longer accumulation.
Multi-timescale adaptation has experimental precedent in cortical
neurons (e.g. [Pozzorini et al., 2013](https://doi.org/10.1038/nn.3431)
and [La Camera et al., 2006](https://doi.org/10.1152/jn.00453.2006)).
Those studies are not validation of this specific human L1 model.

Engineering hypothesis, frozen before access to new traces: keep the
existing six-dimensional voltage-aware AdEx control and split its
spike-triggered increment b between slow and fast adaptation state:
- slow state retains the existing voltage-coupled term and learned
  tau_w in [20,400] ms, increment (1-f)b;
- fast state decays at fixed 10 ms, increment f b;
- the membrane equation subtracts both states, initially zero.
- f in [0,1] is the only additional learned parameter. Total increment
  remains b, no other ranges or equations changed.

At f=0 the original AdEx is numerically nested exactly, including spikes.
A stronger short feedback fraction with less long accumulation may correct
early vs sustained firing, but this is not guaranteed; 10 ms is a fixed
engineering choice, not an identified physiological time constant.
Use the existing 0.1 ms Euler step, same training voltage-mask and
count/latency objective, same 256 global and 128 refinement draws for
first six parameters plus independent fraction RNG. Control and candidate
each use the same search count. All prior heldout grouping, prospective
flatline QC, passive fit, accepted spike criteria and no-bound-touch
rules stay unchanged. No model promotion.

Metadata-only fresh source scope: use immutable DANDI 000630 version
0.230915.2257. Exclude all 17 prior L1 path groups across three cohorts
and all 34 acquired human asset IDs and SHA-256 hashes. Among remaining
groups choose the largest NWB within 80 MB, fixed seed
`20261223-human-l1-000630-dual-adaptation-unseen`, max six files and
240 MB total, min three corroborated pins for next stage. Verify
provider path, format, open access and digest. No waveform-dependent or
outcome-dependent selection, no fallback to disclosed data. Source path
separation does not establish cross-release donor identity.
Only metadata acquisition in this step; commit immutable pins before
raw access in a separate prospective PR. Synthetic testing does not
establish biological performance.

## Actual metadata pin and frozen raw experiment

[PR #346, workflow 51392381457](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51392381457),
artifact 17686049342, verified all 210 unique source files in the
published release, 53 source groups and 17 prior groups excluded.
Of 36 unused bounded source groups, five were selected at the fixed
budget, totaling 232,809,924 bytes, with no overlap against all 34
previous asset IDs and hashes; zero raw waveform bytes read.
Seventeen tests passed. The entire metadata report is now committed
as `data/empirical/human_patchseq/l1_dual_adaptation_cohort.json`.

Reproduce the entire pinned metadata report before any raw acquisition.
Use shared earlier source inspection, prospective QC, negative-level
passive fit and positive-level preflight. Fit voltage-aware AdEx and
dual-adaptation AdEx only to identical training levels, then compare
each against identical heldout levels and both default AdEx and frozen
passive LIF. Preserve all source errors and insufficient fit states.
No changes to acceptance, numerical step, optimizer budgets, previous
model or parameters. No promotion or generalization claim.
The first raw validation occurs independently in standard public CI.

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.l1_dual_adaptation_experiment --output artifacts/human-l1-dual-adaptation.json
```

## Actual prospective dual-adaptation results

[PR #347, workflow 51395255206](https://github.com/Adeliae135/connectome-brain-agent/actions/runs/51395255206),
artifact 17688213319, verified all five pinned files (232,809,924 bytes);
29 tests passed. The 411 declared pairs contain 345 CC and 39 VC valid
pairs (384 total, 81,243,749 matched sample positions), 27 invalid/oversized
shape rejections, 129 square pulse candidates and two suspected positive
recording flatlines. Four cells passed passive criteria; one had
insufficient quality in the locked negative split. Of the four, two
lacked usable positive level coverage after locked QC or too few
distinct levels. Two underwent both active fits (9 training and 4 heldout
sweeps).

| Asset prefix | Declared | Valid CC | Valid VC | Rejected | Square candidates |
|---|---:|---:|---:|---:|---:|
| 2d28a5c5 | 88 | 73 | 6 | 9 | 13 |
| ace9396e | 90 | 72 | 9 | 9 | 16 |
| 35f3bcc0 | 39 | 31 | 8 | 0 | 9 |
| 16826259 | 79 | 64 | 6 | 9 | 11 |
| 71aea146 | 115 | 105 | 10 | 0 | 80 |

| Compared cell | Voltage RMSE control → dual (mV) | Mean count error | Mean event F1 |
|---|---:|---:|---:|
| 16826259 | 7.086 → 7.729 | 2.5 → 2.5 | 0 → 0 |
| 71aea146 | 10.381 → 11.224 | 1 → 2 | .067 → .053 |
| Equal-cell mean | 8.733 → 9.477 | 1.75 → 2.25 | .033 → .026 |

Both cells failed the full active acceptance criteria with both models.
All four heldout spiking sweeps failed event F1, latency and voltage.
Both dual candidate fits touched at least one parameter bound, while
one control did. The dual candidate worsened equal-cell voltage RMSE
8.51%; no parameter promotion. This is a small, negative prospective
result, not a general rejection of every multi-timescale model.
Across the four acquired raw human releases, 39 NWBs,
2,188 valid pairs and 416,946,772 paired positions are verified; no
unique donor census claimed. Before adding more model states, quantify
repeat-to-repeat observed variability with the existing disclosed data.
