# First-seen cart-layout transfer (fabricated evaluation only)

**Frozen before first execution.** Base: 5ade09d1df37464af1711493b9e304197e818642.
This complements the supplied primitive factorization in #623, not the runtime
or the disabled spiking transfer experiment in #641. This is an isolated
symbolic learner and breadth-first planner; neither the live agent nor any
ANN/SNN is executed. It uses no biological observations.

**Task.** Two distinguished carts occupy different nodes in a supplied undirected
map. A request selects a cart and a target distinct from its origin. The learner
knows that successful moves relocate just that cart and that failed actions leave
the scene unchanged. It does not know which moves succeed. Candidate gates are
all 16 Boolean tables over two supplied relational features: map adjacency and
whether the destination is free of the other cart. Four one-step demonstrations,
from two two-cart arrangements on one four-node line, cover the
four cells. A missing cell is unknown, never assumed allowed; contradictory
training observations must be rejected. Freeze the table before held evaluation.

**Held suite.** Exhaust every ordered pair of *distinct* valid start and goal
states of three independently specified four/five-node maps: four-cycle, five-node
star, and five-node path. Each has an alphabet disjoint from training and from the
other two maps. The path includes impossible order reversals. Count real-world
success only after rolling every action out under a separately coded transition
oracle, with no replanning or held feedback. For optimality compare with separate
ground-truth forward distances. Report reachable successes, shortest successes,
correctly declined impossible goals and unsafe/invalid plans separately, never
as a single accuracy including misses. Defaults, runtime, and source pins unchanged.

**Predeclared controls.** Adjacency alone, vacancy alone, exact demonstration
replay, and three-demo (one accepted feature cell omitted) transfer receive the
same maps, starts and goals. Count illegal proposals as failures even if later
moves would happen to reach the target. Evaluate all controls in the same order.
Tie-breaking is deterministic. In a negative control the test world closes one
edge on the cycle without updating the supplied map. Observe actual failures;
perfect transfer there is *not* expected. No tuning by held outcomes.

**Scope.** Graph, object IDs, move effect, two relational features and model
class are supplied. The table is learned, not the representation. Training has
one world; exhaustive within-map cases are correlated, not independent data.
Neither the small number of demonstrations nor shortest-path solvability here is
evidence of real spatial cognition, route planning outside this rule class,
biological learning, AGI, or improvement in the deployed system.

Run from repository root: `python -m evaluation.relational_cart_transfer`.
