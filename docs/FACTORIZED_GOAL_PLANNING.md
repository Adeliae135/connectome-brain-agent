# Bounded goal execution using frozen synthetic primitives

This is an evaluation-only extension of the fabricated predictive
recombination experiment. It does not change core learning, runtime,
external tool actions or model promotion.

Recreate exactly the previous TRAIN-only states from the byte-pinned
prior source and receipt. Verify each world's TRAIN and frozen-state
digests before any plan evaluation; never rescore the previous held
queries or modify a learned state. New goal geometries are chosen by
fixed structural hashes, without predictions or oracle outcome.

Each of four worlds has 24 single-lane familiar goals, 16 joint
one-change goals, 48 unseen joint dual-change goals, 48 counterfactual
coupled goals with **identical** reused non-oracle plans, and 48 goals
requiring untrained actions. A plan may consider only the stated action
alphabet, model-generated accepted edges and a six-step budget. The
graph is frozen before any execution. Oracle BFS is an evaluation upper
bound, never a learned planner input. Output the actual transition
trajectory, not merely predicted success. Counterfactual and unknown
conditions remain separate controls.

The local delta predictor + BFS is compared against the same provided
factorization with count and gradient learning, exact context,
persistence, uniform and shifted-label predictors, greedy model action
selection, uniform blind actions, fixed actions, and oracle BFS.
All non-oracle plans are produced before their own execution, and
the coupled counterfactual reuses identical primary plans without
updating the learned graph. These are tiny synthetic task families and
the factorization is supplied, not discovered.

The fixed isolated run completed all four scope gates. It created 6,176
plans, reused 1,920 plans, executed 8,096 task/candidate pairs, 14,607
actual transitions, 39,386 lookups (10,986 oracle), and 3,360 frozen
model forecasts. Against 192 primary novel joint goals, local delta,
count, gradient and oracle BFS each reached 192/192 with zero mean
success regret and no model-path mismatch for the local candidate.
Greedy reached 69/192, blind uniform 53/192, exact-context BFS 0/192.
Local unknown-action coverage was zero and coupled-world success was
13/192 with byte-identical plans. Runtime was 1.42 s on an isolated
CPU; it is a synthetic evaluation, not a scoring speed comparison.

This establishes bounded compositional goal reachability under the
learned independent factors; it does not show arbitrary problem solving,
causal discovery, closed-loop adaptation, biological fidelity, or
superiority of a local delta rule over the stronger factorized controls.
A next separate experiment should test few-shot feedback and retained
skills in a previously unseen coupled world, with disjoint feedback and
evaluation tasks.

## Reproduction

The fabricated one-step receipt is retained as
`evaluation/results/factorized_predictive_recombination_v1.json`, SHA-256
`c1e591d526f3cfda3cc32ca0599342b03ef04cc9d401cd37017cc208df5d97c8`.
The unchanged prior module SHA-256 is
`83f094904cd5952720c5d6da3dd2762382fac2c71ad41660f650631221abeea5`.
Run from an exact LF checkout with no content modification:

```text
python -m evaluation.factorized_goal_planning --prior-receipt evaluation/results/factorized_predictive_recombination_v1.json --prior-receipt-sha c1e591d526f3cfda3cc32ca0599342b03ef04cc9d401cd37017cc208df5d97c8 --prior-module-sha 83f094904cd5952720c5d6da3dd2762382fac2c71ad41660f650631221abeea5
```

The CLI refuses noncanonical hashes, including a checkout with changed
line endings, rather than accepting unverified input. In a repository,
the regression verifies the exact committed synthetic receipt blob and
accepts its complete CRLF checkout representation only for the pin
test; this does not change the CLI or existing source pins.
