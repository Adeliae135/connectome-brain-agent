# Prospective inward-current hypothesis on new human Patch-seq recordings

## Predeclared experiment (before raw access)

The previously disclosed [L1 waveform diagnosis](HUMAN_L1_WAVEFORM_DIAGNOSTICS.md)
showed consistent negative voltage residuals in eleven of twelve
heldout sweeps and a possible recording flatline in another. Those
tests will not be reused to optimize the candidate.

The [metadata-only prospective selection](HUMAN_FUTURE_RECORDING_QC.md)
run 51363657373 (artifact 17674773118) selected six public NWBs from
six of eight source path groups of [DANDI 001625 version 0.251020.1639](https://doi.org/10.48324/dandi.001625/0.251020.1639),
87 total files, CC-BY-4.0, explicitly human OpenAccess. Immutable SHA-256,
sizes and version are copied into `prospective_001625_cohort.json`,
214,037,327 planned bytes; metadata stage read zero raw bytes.
No cross-release donor independence or cell-identification inference.
The code validates that pinned published inventory and each provider hash,
not a new latest version. The first actual trace access occurs only
after this protocol and manifest are committed.

All six files remain visible, including a source-invalid file if the
strict paired inventory cannot be interpreted. Use the prior fixed
negative-level passive fit/holdout and positive command-group split.
Apply the prospective narrow recording-flatline signature only to
the new cohort; the command remains in scope if its response fails
QC and a missing required group blocks active fitting. No retroactive
quality reclassification. Both candidates use the same passive fit
estimated solely on negative training currents and the same accepted
positive train/test levels.

## Phenomenological hypothesis

The old voltage-aware AdEx is the matched control. The new candidate
extends its existing Euler equation with one subthreshold
voltage-dependent inward term:

`I_p(V) = g_p * max(0, sigmoid((V + 45)/5) - sigmoid((E_L + 45)/5)) * (50 - V)`

with potentials in mV, conductance nS, current pA; g_p is searched
in [0,2] nS, fixed activation half-potential -45 mV, slope 5 mV,
reversal +50 mV. The term is identically zero at/below the frozen
passive resting potential and the original numerical reference is
nested exactly at g_p=0. This is a falsifiable additional inward
activation hypothesis, not an identified persistent sodium channel,
production runtime implementation, or mechanistic claim. No additional
refractory, reset, time step, or spike detector changes.

Use the existing voltage-aware training objective (same count, binned
count, first-event and fixed observed-mask waveform terms). Both fit
256 global and 128 refinement candidates plus defaults with the same
six-dimensional RNG draws, and an independent fixed RNG stream for
g_p. Fit both only on training levels before looking at any heldout
comparison. Same 0.1 ms Euler reference; same search bounds and
passage thresholds as before, including count improvement over both
default AdEx and LIF and no bound touch. Compare against both controls,
report all failures, count, F1, latency and voltage, no promotion.

## Reproduce

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.prospective_001625 --output artifacts/human-prospective-inward.json
```

Synthetic tests demonstrate exact zero-conductance nesting and objective
parity; the public CI is the first actual waveform run. No empirical
improvement is claimed until that run completes.
