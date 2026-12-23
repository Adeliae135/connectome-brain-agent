# Human L1 raw Patch-seq: bounded acquisition and calibration

## Source, selection and evaluation

Chartrand, Lee, Dalley, Lein and Kalmbach (2023), *Human L1 patch-seq
electrophysiology*, [DANDI release 0.230915.2257](https://doi.org/10.48324/dandi.000630/0.230915.2257),
CC-BY-4.0, OpenAccess, 210 human NWBs from 53 subject-path groups,
8,073,127,848 bytes. This is the exact version cited in the
[Chartrand et al. Science study](https://doi.org/10.1126/science.adf0805)
that also supplied our [processed multimodal study tables](HUMAN_L1_MULTIMODAL_LINKAGE.md).
That is a publication-level association, not an inferred cell-by-cell
or donor join. Attribution and [DANDI terms](https://docs.dandiarchive.org/terms-policies/terms/)
apply. No controlled sequence data, patient details, or raw traces
redistributed.

Before viewing raw signals, rank the distinct public subject-path groups
by SHA-256 of `20261223-human-l1-000630:<group>`. Choose the smallest
NWB <=80 MB per group, greedily fit up to six groups in 240 MB total.
Exactly six assets selected, 132,214,663 bytes, provider SHA-256 and sizes
verified; complete three-page release inventory pinned. Source older NWBs
use differing capitalization of Homo sapiens. Recognize only explicit
human species-name variants with independently human-only DANDI taxonomy.
No nonhuman specimens, ambiguous sweep identities, nonfinite arrays or
oversized shapes are accepted. Same clamp pair and waveform criteria as
the [000337 acquisition](HUMAN_PATCHSEQ_ADDITIONAL_RELEASE.md).

Use unchanged [negative-current passive calibration](HUMAN_PATCHSEQ_PASSIVE_CALIBRATION.md):
lock distinct negative command levels, held out interior ranks 1,4,...,
all repeats remain in role; exclude inadequate voltage quality without
reassignment. Compare native waveform RMSE to the same fixed engineering
defaults and each held-out level criterion (>=10% gain and <=5 mV).

Active preflight only for passive passes: distinct positive 1 s command
levels in (0,250] pA, at least five levels, held-out interior ranks
1,4,...; use the same locked [active detector and quality criteria](HUMAN_000337_ACTIVE_CALIBRATION.md).
Group all repeats together, require at least one valid sweep for every
train and held-out level, retain every rejected repeat and scope
exclusion. No active optimization in this step.

## Actual results (2026-12-23)

Six verified NWBs, 295 declared clamp pairs, 286 valid (247 CC/39 VC),
9 rejected due to invalid/oversized shapes; 60,279,200 paired native
sample points, 96 conservative square-step candidates (51 negative,
45 positive). Some source reconstructions contain multiple sweeps at
the same amplitude; these do not independently expand the test set.

| Asset prefix | Valid CC / VC | Square candidates | Passive status | Default → held-out fitted level-balanced RMSE, mV |
|---|---:|---:|---|---:|
| 21709aac | 39 / 10 | 21 | Pass | 19.116015 → 3.961756 |
| 08c455ea | 33 / 7 | 10 | Pass | 6.021129 → 0.875732 |
| 12ffcf17 | 36 / 6 | 17 | Insufficient | Missing locked -90 pA |
| 1c443fec | 28 / 7 | 11 | Pass | 16.032489 → 0.833774 |
| 0f28edea | 75 / 3 | 18 | Pass | 10.989702 → 1.925111 |
| e100481a | 36 / 6 | 19 | Insufficient | Missing locked -90 pA |

24 negative responses excluded by the unchanged suprathreshold criterion,
27 quality-eligible negative sweeps (23 train, 4 held); the two
insufficient cells are not discarded. **4/6 exploratory passive passes**
and two insufficient; no population parameter or independent-donor
generalization. Parameter sets retained only in derived report.

Four passing cells also have all locked positive levels available
after conservative detector/quality preflight:

| Asset prefix | Train positive levels (pA) | Held-out positive levels (pA) | Accepted positive sweeps |
|---|---|---|---:|
| 21709aac | 10,14,16,20,48,88 | 12,18,68 | 11 |
| 08c455ea | 40,70,90,110 | 50 | 5 |
| 1c443fec | 20,70,110,190 | 30,150 | 6 |
| 0f28edea | 10,40,60,80 | 20 | 5 |

These 27 positive sweeps cover 18 distinct training levels and 7
held-out cell-specific levels. The other two cells are not eligible
because passive calibration lacked retained locked tests.
No AdEx optimization or parameter promotion yet. The preflight establishes
the data basis for separate training-only active experiments using the
existing locked current groups and QC. These six files are newly inspected,
but not necessarily donor-independent from other published human releases.

## Reproduce

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.l1_raw_calibration --output artifacts/human-l1-raw.json
```

The targeted public CI reacquires only the six exact assets,
reproduces acquisition counts, passive outcomes and active eligibility
including insufficient cells, and uploads only derived metrics.

The subsequent [training-only active calibration](HUMAN_L1_ACTIVE_CALIBRATION.md)
uses the four previously eligible cells, preserving all six source outcomes
and the frozen passive/current-level split. The acquisition-only command
above remains available; the targeted CI now reproduces both stages jointly.
