# Human 000337 active AdEx calibration preflight

## Source, locked protocol and outcome

Reuse only the single DANDI 000337 cell whose exploratory passive
model met the [locked held-out test](HUMAN_000337_PASSIVE_CALIBRATION.md),
asset `1412229e-ca1c-43b7-8a89-89c503698fab`, exact published version
0.260917.2218 and provider SHA-256, CC-BY-4.0.
Freeze the previous passive estimate C=33.86237450440851 pF,
gL=2.2164032080180784 nS, EL=-69.76298064607714 mV. There is no
independent donor validation or new empirical promotion.

Before further active waveform review, lock positive current range
0<I<=250 pA and ordered level groups. This is an engineering scope
constraint, not a claim that 3000 pA is biologically invalid.
Reserve the 3000 pA waveform (sweep 46) outside the scope.
Six training levels: 25, 75, 100, 150, 175, 225 pA.
Three held-out levels: 50, 125, 200 pA (interior ranks 1,4,7).
Do not change the groups if individual sweeps fail.
Only source-valid exact matched CC series, 1 s conservative square
candidate, 100 ms pre/post windows, baseline drift <=2 mV, no
pre-step voltage >=-20 mV. Event detector uses native samples:
upward -20 mV crossing, >=10 mV/ms slope, peak >=-10 mV within
1 ms, and minimum interval 1 ms. A non-refractory ambiguous
crossing rejects the sweep rather than counting or ignoring it.
These are conservative engineering detection rules, not ground-truth
action-potential labels.

Actual outcome 2026-12-23:

| Locked role | Accepted levels (pA) | Rejected levels (pA) |
|---|---|---|
| Training | 25, 100, 150 | 75 / 175 (baseline drift), 225 (ambiguous event) |
| Held out | 50, 125 | 200 (ambiguous event) |

Accepted engineering event counts for training 25/100/150 pA:
1/11/8; held-out 50/125 pA: 7/10. Of ten positive candidates,
one reserved outside range and four quality-rejected.
Three of six train levels and two of three held-out levels remain.
**Status: insufficient_quality_after_locked_split. No active
optimizer executed, no active model metrics or fitted parameters.**
The lost 200 pA test condition is not rescued or replaced. This
does not undo the previous passive result.

## Frozen prospective active fit

The isolated float64 NumPy scientific reference uses the same
single-step Euler equation/exponential cap as `core.adaptive_dynamics`
and 0.1 ms steps, observation initial voltage, measured holding current
and initial adaptation zero. Spike cutoff -20 mV as in the existing
empirical replay; compare emitted events rather than pretending to
simulate action-potential shape. Preserve C/gL/EL fixed. Default active
parameters follow core; separate LIF baseline uses threshold -50,
reset -65 with the same frozen passive parameters and no adaptation.
No runtime defaults changed.

For sufficient complete data only, a seeded 256-candidate bounded
search plus one 128-candidate local refinement is trained **only** on
locked training levels. Six parameters: exponential threshold -62..-35
mV, slope 0.5..4 mV, reset -80..-45 mV, adaptation coupling 0..5 nS,
adaptation time constant 20..400 ms, spike adaptation 0..120 pA.
Loss equally weighted per training level: normalized absolute total
count error, half-weighted 100 ms binned count error, half-weighted
first-event latency error capped at twice 50 ms; missing events
explicitly penalized. Compare held-out conditions against fixed
default AdEx and frozen-passive LIF; accept only if every held-out
condition meets count error <=max(2,20%), first-event error <=10 ms,
chronological one-to-one event F1 >=0.5 at 5 ms tolerance, subthreshold
RMSE <=5 mV outside +/-2 ms of observed OR predicted spikes with at least
half the samples retained, and mean count error improves >=10% against
both baselines without hitting fitted bounds. These criteria remain
unused on the inadequate real cohort and are not reduced.

## Reproduction

```sh
python -m pip install -r requirements-human-patchseq.txt scipy==1.18.1
python -m data.empirical.human_patchseq.additional_active --output artifacts/human-337-active.json
```

Targeted free public CI reacquires only the one pinned source, checks
the previously verified pair inventory and exactly reproduces the
insufficient result. Synthetic tests exercise the detector, numerical
reference, bounded training search, and no optimization when a level
is missing. The normal architecture suite additionally checks parity
against core AdEx using torch. No raw trace redistributed.

Next, obtain a sufficiently rich independently selected human waveform
cohort and lock the active experiment in advance. Do not widen this
cohort or reassign held-out levels after seeing the rejection.
