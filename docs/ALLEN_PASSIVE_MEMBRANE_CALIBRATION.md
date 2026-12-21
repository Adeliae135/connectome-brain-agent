# Allen Passive Membrane Calibration

This calibration stage estimates an effective single-compartment passive RC
baseline from hyperpolarizing Allen Cell Types Long Square sweeps. It is an
offline fitting tool: it does not use autograd/backpropagation and does not
modify the live AdEx/LIF model or its defaults.

## Run

Use the matching derived NPZ and manifest files from the
`allen-mouse-pilot-derived-data` acquisition artifact:

```bash
python -m evaluation.allen_passive_calibration \
  --input-dir ./allen-mouse-pilot-output \
  --output ./allen-passive-calibration.json
```

## Estimation

For each specimen:

1. Select hyperpolarizing Long Square sweeps using the recorded stimulus
   waveform, with injected current below -20 pA.
2. Estimate baseline voltage and current from the 200 ms immediately before
   stimulus onset.
3. Fit the first 200 ms of the voltage response with a passive exponential to
   estimate the membrane time constant.
4. Estimate input resistance from the linear slope of steady-state voltage
   deflection against injected current.
5. Derive effective leak conductance as the reciprocal of the slope and
   effective capacitance as (C = g_L \tau_m).
6. Evaluate the fitted passive model on held-out current levels.

Units are mV, pA, nS, pF, and ms. The fitting method uses SciPy nonlinear
least squares for the two-parameter exponential fit and ordinary linear
regression for the current-voltage relation. It does not differentiate through
the AdEx model.

## Task-specific data split

The acquisition manifest's original deterministic sweep split is preserved.
For this passive calibration task, a separate deterministic split is created
by sorted injected-current level. Repeated sweeps at the same rounded current
level are kept together. The repeating pattern is train/train/validation/
train/test/train/train.

This gives three train levels, one validation level, and one test level for
five unique hyperpolarizing current levels; six levels yield four/one/one.
Fourteen levels yield ten/two/two. This is a current-level holdout within the
same recorded cell, not an independent-cell holdout.

## Interpretation

The output status `candidate_fit_not_applied` is intentional. Candidate
parameters are not automatically copied into `AdExParameters`. Before
changing the model, inspect the train fit and held-out steady-state/transient
errors. Hyperpolarizing responses may contain sag and active conductances
that a passive RC approximation cannot represent. Effective parameters can
depend on the selected current range and fitting windows.

The current pilot has only a small number of negative current levels for some
specimens. The estimator refuses to produce a parameter set when fewer than
three distinct training levels are available.

The dataset consists of selected mouse VISp recordings, one specimen per
transgenic-line label. It is not human or whole-brain physiology, and it does
not establish population-level cell-class parameters.

## Licensing

The acquisition manifests record Allen Institute terms as noncommercial
research only unless written permission is obtained. Do not use these data or
derived parameters commercially without the required written permission and
review of applicable terms.
