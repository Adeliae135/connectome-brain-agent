# Synthetic diagnostic: optimizer failure versus reduced-state expressiveness

Status: predeclared synthetic engineering test; no human responses, human fit, changed runtime settings, or model promotion. The actual human calibration failure remains unchanged.

Prior #397/#398 missed five spike-bearing heldout sweeps; human repeated variability alone does not prove an irreducible noise floor. Distinguish an optimizer that fails on a realizable model from an input/state representation that cannot express paired divergent responses. This test does not assert that the synthetic mechanism is present in human cells.

## A. Realizable single-compartment positive control

Use the exact pinned empirical single-compartment AdEx Euler implementation and frozen original voltage-aware optimizer, unchanged parameter bounds/candidate count/seed/masks/loss; use original strict heldout per-sweep acceptance. Freeze passive (C pF, g nS, EL mV)=(50,3,-65), holding=0 pA, initial V=-65 mV, w=0, dt=.1 ms, duration=1000 ms, threshold=-20 mV. Fixed current levels 10,20,...,120 pA, indices 1,4,7,10 (0-based) heldout, remaining levels training. Two fixed interior truth vectors in existing parameter order: standard default (-50,2,-65,2,100,20) and off-grid (-54,1.3,-61,1.1,170,35). Generate training trajectories using truth only, including source-defined event bins/voltage samples. Evaluate the objective at the known truth (oracle) and run original reference optimizer (default+256 global draws; 128 refinement draws, existing seed). Freeze returned parameters and train losses before generating heldout responses, then compare identical heldout inputs using oracle and fitted point parameters through the exact pinned compare and acceptance functions. Include count, first-event, event F1 and voltage/coverage at each current, misses/false firing; summarize spike-bearing sweeps separately to avoid silence credit. Unchanged old exploratory cross-baseline count improvement gate is inapplicable to known-truth self-reproduction because a zero-error default is intentionally possible; report only per-sweep gates, not a new biological pass. All fixed cases reported.

If a true realizable oracle passes all per-sweep gates but optimized parameters do not, this supports a search/objective-identifiability issue on that synthetic case. Compare oracle objective versus optimized loss: a higher selected loss than truth indicates search insufficiency (or candidate bank exclusion); a lower objective despite worse true reconstruction suggests mismatch between fitted objective and desired evaluation. Do not generalize from two cases. If both pass, the positive control succeeds, not proof of optimal fitting in real data. No tuning study or search-budget increase.

## B. Reduced-input collision counterexample

Generate paired synthetic responses with the same fixed observable point-model inputs and different unobserved dendritic initial states. Two compartment ground truth:
- soma C=50 pF, leak 3 nS, EL=-65 mV; original default AdEx active parameters and zero adaptation;
- dendrite C=100 pF, leak 2 nS, EL=-65 mV, passive;
- soma–dendrite coupling conductance 4 nS; symmetric current g_c(V_d−V_s) into soma, its negative into dendrite;
- Euler dt=.1 ms, duration=1000 ms; same somatic cutoff/reset/spike adaptation as the point reference; no direct dendritic current;
- same initial soma V=-65 mV, holding=0, step currents 10,20,...,120 pA; two fixed latent dendritic initial voltages -80 and -50 mV. This is an idealized hidden-state preparation (e.g. different unobserved prepulse history) at one observed soma value, not evidence that naturally occurring human repeats have identical full state. Do not refit parameters, search other command levels or initial voltages, or discard silent pairs.

The existing deterministic reduced replay with identical passive/active parameters, V0, holding, command and w0=0 must produce identical response for these two inputs regardless of optimizer. Demonstrate:
1. Run same reduced point model twice, verify exact event times and recorded somatic voltage trajectory equality (not an independently archived point w trace).
2. For every two-compartment pair, check presence mismatch or both-spiking first-event difference strictly >20 ms. If either, no identical single predicted first event can satisfy the unchanged 10 ms first-event gate on both sweeps. Also check disjoint allowed nonnegative integer count intervals under unchanged absolute count tolerance max(2,20% actual count). Report each pair; no claim of a lower bound on human data.
3. Reproduce two-compartment ground truth twice with respective latent states and compare exact states/events: this is simulation determinism, not a fitted scientific model. A richer state/history point model could also disambiguate; the theorem only applies to the current reduced-input deterministic contract, not all single-compartment models.

No source data or biological interpretation is added. This diagnostic must not weaken count, first latency <=10 ms (both silent marked not applicable), 5ms event F1>=.5, voltage RMSE<=5mV and coverage>=.5 criteria.


## Actual synthetic results

Exact merged base for the source pin check: `769079b1b17ce27b69c729f49a86e4fc30f02a69`.
- `additional_active.py` blob `bb6b15afc97e8516ae1d06f8b1acd501cce7a962`
- `l1_voltage_calibration.py` blob `a8ccdc480a68bb276f49639bf617912c577f79be`
- `l1_active_calibration.py` blob `0a870d761e540c31f684c1557d4f86260b43c62c`
- `docs/HUMAN_RHEOBASE_WEIGHTED.md` blob `22bb2be0f89c65e250bc6f41a030c5ca37fa5e9e`

Python 3.12.16 / NumPy 2.3.5, Dot CPU, no real human waveform available, no network download. Four deterministic synthetic helper tests passed. The exact reference functions were AST-extracted from verified source text in memory to avoid importing any network/data acquisition module.

### A. Realizable positive controls

| Synthetic truth | Oracle train loss | Selected train loss | Oracle strict heldout | Selected strict heldout | Spiking-only oracle / selected |
|---|---:|---:|---:|---:|---:|
| Default | 0 | 0 | 4/4 | 4/4 | 2/2 / 2/2 |
| Off-grid | 0 | .321030274 | 4/4 | 3/4 | 3/3 / 2/3 |

The off-grid default loss was 1.801230490; the unchanged original search improves it, but not to the known achievable zero. All four selected counts exactly matched true counts (0,4,10,15) and all firing first-spike errors were <=.7 ms. At the 80 pA heldout level, event F1 was **.1** versus oracle 1.0; first latency error .7 ms, voltage RMSE 2.797996 mV, coverage .9215. Only the unchanged event gate failed there. The selected parameter vector differs materially from truth. This is direct evidence that the fixed finite search can miss a biologically styled engineering timing criterion even on a noise-free realizable synthetic model. These two controls cannot establish which factor dominates actual human firing failure. The oracle minimizes this objective on these cases, so this run supports search/approximate parameter identification failure, not a demonstrated bad-loss optimum. No revised optimizer was fitted and no search-budget tuning occurred.

### B. Reduced-input collisions

Recorded single-compartment voltage traces and events were exactly identical for all 12 equal-observable input pairs. The two-compartment synthetic states (soma, dendrite, adaptation) and events exactly reproduced on repeat. All seven fixed lower currents (10–70 pA) were silent in both latent-state variants; no lower-current presence mismatch. For the five higher currents:

| Command pA | Count at Vd −80 / −50 mV | First event ms −80 / −50 | Abs difference ms | Any identical prediction can satisfy both 10 ms gates? |
|---:|---:|---:|---:|---|
| 80 | 1 / 1 | 114.6 / 26.0 | 88.6 | No |
| 90 | 1 / 2 | 63.9 / 19.0 | 44.9 | No |
| 100 | 8 / 8 | 48.4 / 15.6 | 32.8 | No |
| 110 | 12 / 12 | 39.0 / 13.4 | 25.6 | No |
| 120 | 15 / 16 | 32.5 / 11.8 | 20.7 | No |

For all five both-fired pairs the first spike tolerance intervals are disjoint. Therefore **5/12** fixed pairs (5/5 spiking pairs) are impossible for any deterministic single identical prediction to satisfy both 10 ms latency gates under the specified reduced-input state contract; this is independent of optimization. None of the 12 pairs had disjoint count acceptance intervals; count agreement cannot substitute first-time accuracy. This is a deliberately designed synthetic counterexample, not proof that human cells have this hidden dendrite mechanism or a measured fraction of inherently unfit human recordings.

The next genuinely informative human experiment requires authoritative complete pre-stimulus history/multiple stimuli with known dendritic state or other controlled perturbations and enough exact repeated trials. For engineering, a separately preregistered comparison could add an identifiable state/history mechanism and compare equally expressive/spike-accuracy controls while preserving biological gates. The present experiment does not authorize a new model, promote parameters or relax acceptance.

## Reproduce

```sh
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -B scripts/human_fitting_mechanistic_diagnostic.py --self-test
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python -B scripts/human_fitting_mechanistic_diagnostic.py --reference-root .
```

The optional source-root audit requires the three exact Git blob pins above and no network. Full [synthetic-only receipt](../evaluation/results/human_fitting_mechanistic_diagnostic.json) contains every fixed case. No human identifiers, source waveform, real model fit, or promotion.
