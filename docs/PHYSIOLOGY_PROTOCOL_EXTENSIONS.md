# Physiology Protocol Extensions

## Scope

This extension adds two descriptive protocol evaluators to the E3 physiology
foundation:

1. E/I population firing-rate balance for explicitly identified excitatory and
   inhibitory populations.
2. Multi-intensity population stimulus-response curves.

These are measurement/reporting tools. They do not calibrate a neuron, infer
unobserved anatomy, or establish that a circuit is biologically realistic.

## E/I population firing-rate balance

The evaluate_ei_population_balance(excitatory, inhibitory, window="early")
function requires distinct populations with explicit excitatory/inhibitory
polarity and identical stimulus windows. The report includes population sizes,
raw spike counts, rates normalized by each population's neuron count, the E/I
firing-rate ratio, rate difference, and normalized rate imbalance.

**Important:** firing-rate balance is not synaptic-current balance. It does not
account for synaptic weights, conductance, reversal potentials, connectivity,
cell-type composition, or sampling bias. It must not be interpreted as a
measurement of net excitatory/inhibitory current.

## Multi-intensity stimulus-response curve

Construct a StimulusResponseCurve from at least two StimulusResponsePoint
instances. Intensities must be finite, non-negative, strictly increasing, and
share one explicit unit. Every point must use the same population identity,
polarity, and protocol windows.

summarize_stimulus_response_curve reports baseline rate, early response rate,
evoked gain, neuron count, and response-window spike count at each intensity.

No monotonicity constraint is imposed. A non-monotonic curve can arise from
adaptation, inhibition, recruitment, saturation, or experimental conditions.
Repeated trials and uncertainty estimates are still needed for inferential
comparisons; this first version summarizes one observation per intensity.

## Evidence boundaries

The current inputs are spike-time records. This extension does not yet accept
cell-matched membrane-voltage/current traces, fit/held-out trial partitions,
rheobase protocols, membrane time-constant measurements, or timestep-convergence
traces. The caller remains responsible for attaching dataset provenance and
recording metadata. Synthetic unit tests are software tests, not biological
evidence.

## Next E3 milestones

- Cell-matched current-clamp trace schema and fit/held-out separation.
- Rheobase and adaptation under controlled current steps.
- Matched-initial-state timestep convergence reports.
- Repeated-trial uncertainty and reference-coverage accounting.
