# Biological Physiology Evaluator (E3 foundation)

## Purpose

This evaluator computes descriptive statistics from explicit spike-time records
and compares them, metric by metric, with a versioned reference record. It is
an evaluation foundation, not a validated biological scoring system.

## Implemented

- Population firing rates in declared baseline, early-response, and late-response windows.
- Mean per-neuron inter-spike-interval coefficient of variation (ISI CV), when enough intervals exist.
- Evoked gain and an early-to-late adaptation index.
- Reference comparisons with absolute tolerances and per-metric normalized errors.
- Provenance requirements for measured and derived evidence.
- Explicit separation of empirical records, population priors, model assumptions, synthetic fixtures, and unknown evidence.
- Coverage reporting for unavailable metrics; no imputation and no aggregate biological-fidelity score.

## API

- `EvidenceProvenance`: evidence class, species, dataset/version/record identifiers, protocol, and derivation.
- `StimulusProtocol`: non-overlapping baseline, early, and late windows.
- `PopulationActivity`: spike times in milliseconds grouped by neuron.
- `PhysiologyReference`: population/cell-class identity, provenance, and metric targets/tolerances.
- `summarize_population_activity` and `evaluate_population_physiology`.

## Scientific interpretation

A `measured` or `derived` label only means the record has the required
provenance fields; the evaluator cannot independently verify the external
dataset or its annotations. `population_prior` is not cell-matched validation.
Synthetic fixtures and engineering assumptions are useful for software tests,
but must never be reported as empirical biological validation.

Reference tolerances must be chosen from the dataset's sampling uncertainty,
protocol variability, species, region, cell class, and recording conditions.
They must not be tuned solely to make a candidate pass.

The evaluator does not yet calculate E/I balance, stimulus-response curves
across multiple intensities, rheobase, adaptation under current-clamp steps,
membrane time constants, spike waveform error, or timestep convergence.
These require additional explicit recording protocols and reference schemas.
No single score is emitted because combining heterogeneous physiological
quantities without a justified model would conceal evidence quality and
trade-offs.

## Next milestones

1. Add cell-matched current-clamp response traces and fit/held-out separation.
2. Add E/I population balance with explicit population-size and sampling semantics.
3. Add multi-intensity stimulus-response curves and adaptation protocols.
4. Add numerical timestep sensitivity with matched initial state and input.
5. Integrate independent physiological and cognitive evaluators into constrained
   Pareto evolution only after reference coverage and uncertainty are explicit.
