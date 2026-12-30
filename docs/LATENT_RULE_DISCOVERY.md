# Bounded hidden-rule discovery: fabricated byte transformations

This opt-in evaluation measures sample-efficient identification of unknown
deterministic transformations. It is independent of the earlier frozen
factorized goal-planning and feedback experiments, and does not import their
models, results, held data, or source. It is not a neural implementation or
evidence of general intelligence.

## Protocol

The evaluator deterministically chooses four distinct depth-three compositions
from a six-operator grammar and four distinct mappings that require depth four
within the same grammar. A fixed structural hash chooses these maps before
any predictions or outcomes. Semantic duplicates are removed; the candidate
is given only the depth-at-most-three hypothesis library and labeled support
pairs, never the selected mapping or its identity. The provided hypothesis
grammar is a substantial prior: discovery of entirely new primitive operators
and abstractions is not being evaluated.

Each world has 32 disjoint training inputs and 64 held inputs, with 0, 1, 4,
16, and 32 nested observed examples. No training or adaptation consumes held
labels. The candidate scores a uniform vote over all hypotheses consistent
with support evidence. The baselines are nearest observed input in Hamming
distance, marginal outcome frequency, and exact input memory. A tie abstains
for exact accuracy; an empty forecast is scored as uniform over 256 possible
outcomes for the proper multiclass Brier score. Accuracy counts abstention as
incorrect, and coverage is reported separately. An unrepresented target should
not be turned into a claim of successful structural discovery; its distinct
results measure misspecification and coverage.

Run the fabricated unit tests and one bounded, deterministic experiment in
an isolated CPU environment:

```text
python -m unittest discover -s tests -p test_latent_rule_discovery.py
python -m evaluation.latent_rule_discovery
```

The experiment reports all world/budget rows, candidate counts, exact top
outcomes, coverage, and Brier sums. It never modifies default behavior,
operational agent policies, any biological evaluation gate, or model weights.
Future work must replace the supplied operator library with learned
representations and compare on independently constructed problem families;
perfect scores here would not establish broad reasoning capability.

## Isolated fabricated screening result

One bounded CPU run found 121 distinct maps in the supplied hypothesis grammar.
Across four in-grammar worlds (256 held inputs at each budget), exact outcomes
were 11/256 with zero examples, 107/256 with one example, and 256/256 with
four, sixteen, or thirty-two examples. All four hypothesis sets became unique
at the four-example budget. On the four depth-four out-of-grammar worlds,
the candidate achieved 4/256 with zero examples and 14/256 with one example;
all four hypothesis sets became empty at four examples and the model abstained
on all held inputs thereafter. This is a useful negative control, not recovery
of an unseen primitive or rule family. The three intentionally simple baselines
did not solve any held output in these bijection tasks. A stronger baseline
that searches an equally expressive grammar is necessary before attributing
the observed advantage to the algorithm rather than its supplied prior.

Five fabricated unit tests passed. The run took 0.372 seconds internally
(0.415 s subprocess wall, 0.413 s child CPU, 10,368 KiB peak RSS). These are
isolated evaluation timings, not simulator throughput or hardware comparisons.
