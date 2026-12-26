# Context prediction on a source-derived FlyWire induced circuit
Research-only engineering experiment, not animal behaviour, biological plasticity,
whole-brain reconstruction, or human cognition. Uses the exact pinned 33-neuron
induced subgraph from [FlyWire author-model structural proof](FLYWIRE_SHIU_V783.md),
190 ordered model pairs and source-inferred signs. The recurrent simulation and
context observer have separate state; observing does not change weights or spikes.

Predefined structural stimulus strata: all positive-model-sign sources (30),
positive inputs to each of three undriven neurons in local-index order (30,13,29),
and silence. Some groups overlap or coincide; no claim of distinct input classes.
Stimulus sequence 1,0,2,4,3,0,4,4 repeated 10 times for training then 10 times
for frozen testing. Each 100-step (10ms) bin is summarized by the sparse set of
active **three undriven neurons** only (with explicit silence symbol). Predictor
sees only past output symbols and learns local transition counts, then freezes
them. No direct stimulus identity, future samples, or gradient enters memory.

Actual local source graph: 2,640 imposed pulses, 2,820 total spikes, 180 undriven
spikes; 3 distinct held-out output patterns, including 30 silent bins.
Dense/sparse spikes, membrane and synaptic state match exactly.
Disabling all recurrent transmission produces 0 undriven spikes and a single
silent symbol; removing all stimulation produces 0 spikes. Thus the controls'
100% constant-silence accuracy is **not** an informative prediction result.

| Frozen test (80 bins) | Accuracy | Accepted predictions | Correct accepted | Brier loss |
|---|---:|---:|---:|---:|
| Train-only majority | 40/80 | — | — | — |
| One-symbol context | 50/80 | 40/80 | 30/40 | 0.47927 |
| Two-symbol context | 70/80 | 60/80 | 60/60 | 0.12500 |

Both predictors saw identical data, chronological split and immutable counts in
testing. This measures prediction of a **repeated known engineered sequence**;
not novel-sequence generalization or inference capabilities. No raw source
rows or source IDs in published aggregate report. Reproduce locally via:
`python -m evaluation.flywire_context --audit <local structural audit.json> --output <new summary.json>`.
