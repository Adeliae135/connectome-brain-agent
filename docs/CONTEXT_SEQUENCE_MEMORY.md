# Context-specific sparse sequence memory and prediction error

## Existing components, audited at cdb82a6

* `core/cognition/online_predictive_model.py` predicts each feature from recent
  first differences; `core/cognition/recurrent_predictive_conductance_circuit.py`
  routes sensory prediction errors to an event-driven circuit with delayed
  recurrent feedback (#96, #97). These remain unchanged.
* `memory/event_memory.py` stores sequence adjacency and provenance (#141),
  not a trainable conditional successor distribution.
* `core/memory/cortical_memory_retrieval.py` and cortical memory attention retrieve
  associative keys and values with confidence/conflict checks (#164, #165,
  #268). Do not duplicate or overwrite persistent hippocampal/cortical memory.
* `perception/top_down_prediction.py` plus `perception/top_down_learning.py`
  and `perception/sensory_agent.py` already implement versioned sensory
  prediction, source/sequence matching and gradient-based training (#155,
  #173, #174). No replacement or automatic suppression of new senses.

Hawkins and Ahmad's sequence memory proposal
(https://doi.org/10.3389/fncir.2016.00023) motivates context-specific sparse
predictions, and predictive coding (https://doi.org/10.1038/nn0199-79)
motivates a signed residual when observations disagree with predictions.
This prototype uses exact sparse index patterns with an explicit bounded
context and learned conditional transition counts, not biological dendrites.
A two-sample context distinguishes repeated cues with different prior cues.
Model state is caller-owned, immutable and versioned, local updates only
after prediction, explicit episode boundary, frozen evaluation, no
destructive automatic eviction. Uncertain and novel context abstains:
never interpret abstention as zero error or suppress sensory events.
The residual is observed binary activation minus predicted marginal,
not a dopamine signal or semantic prediction error.

The proof uses 16 synthetic known contexts, each with a shared cue and
distinct continuation; train 64 episodes and separately shuffle 128
held-out episodes with learning disabled. Forced top-1 one-context
baseline 6.25%, abstention under confidence threshold; two-context 100%
coverage and accuracy, multiclass Brier 0. This is deliberate
disambiguation of repeated learned patterns, not novel-pattern
generalization, cognition, or evidence of superiority to LLMs. Explicit
bounds reject capacity excess without deletion. Future work: adapter for
actual sparse sensory/circuit activity, noise/novelty and retention tests,
then compare against existing temporal predictors; keep separate from
real connectome mapping and biological validation.

#501 independent CPU run 51961623830, exact synthetic
74dd38a4c9324a03674d5a21e35ab5ef94347a3a, 5 tests passed in 2.40s.
Raw report in evaluation/results/context_sequence_memory_qc.json,
SHA256 80b7c76d10c9e2a4ca83e3adb8d5babddeeab0d593ff95992e810188e63ee408;
deterministic independent rerun matched every metric and state hash.
No live runtime default changed.
