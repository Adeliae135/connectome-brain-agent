# Factorized predictive recombination (fabricated evaluation)

This isolated diagnostic tests the recombination of supplied independent
state/action factors, not discovery of representations, biological validation,
general problem solving, planning, or a new runtime default. Existing
context memory is reused as a baseline; no core learning or serving changes.

Four fixed worlds each supply 192 single-lane TRAIN transitions (24
state/action identities, eight repeats). Both lanes use four states and three
observed primitive actions. Joint two-lane inputs and full joint targets are
absent from TRAIN. The primary zero-shot test is 64 joint dual-action
queries per world. The oracle generates labels after the predictors produce
their forecasts; held forecasts cannot update the learned state. Same-family,
identity, single-action, unseen-primitive and coupled-world controls are
separate. The counterfactual coupled world is identical on all TRAIN
observations, but its held dual-action transitions differ. This deliberately
exposes the limit of the supplied factorization.

The local probability-delta rule is compared with same-structure
factorized categorical count and logit CE-gradient controls, the existing
exact-context predictor, uniform, persistence and shifted-label arms.
The fixed gate requires complete immutable forecasts, ≥90% forced and
accepted accuracy and ≥90% coverage on each primary world, Brier
improvement ≥20% against uniform and exact-context controls, negative
controls, and unchanged lane-0 predictions after unrelated lane-1 training.
These are fabricated engineering criteria, not cognitive population standards.

The isolated Linux stdlib run on the fixed four worlds completed all 8,064
evaluation forecasts and 768 TRAIN transitions, 4/4 scope gates passed.
On 256 held dual-action queries local delta, factorized count, and factorized
gradient each obtained 100% forced accuracy and coverage; exact context
and uniform were 6.25% forced, both abstain (0 coverage); persistence and
shifted-label were 0%. Local Brier was 0.0000399203 vs factorized count 0
and gradient 0.163949, exact/uniform 0.9375. The coupled counterfactual
local accuracy was 0% despite the byte-identical frozen forecast. Unknown
primitive coverage was zero. Training retention is by construction of
disjoint supplied lanes, not a general continual-learning result. The
experiment supports structural reuse only; it does not establish superiority
over strong factorized controls or demonstrate solving arbitrary new tasks.

Next separate experiment: independently frozen unseen goals that require
multi-step execution over novel combinations, no oracle transitions during
planning, regret and success against exact-context, greedy, strong factorized
and oracle controls, coupled/unknown rules as negatives.
