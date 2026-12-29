# Single-owned delay-cache preparation (prospective)

## Scope and motivation

The #604 matched CPU experiment on 2,048 neurons and 32,768 synapses
reported warm continuation gains of 3.60–8.95%, but its fresh
constructor+restore+stream median was slower in every row. All 24 retained
fresh pairs had slower candidate construction; median paired excess was
13.9–16.3 ms. Restore deltas were mixed. These observations identify a new
preparation hypothesis, not a proven causal attribution. They are not new
speed results.

The old opt-in cache constructs a temporary validated delay-bound
configuration before the original prepared circuit makes its detached
configuration. The new evaluation candidate creates only the private
bound type and uses the normal dataclass constructor at the already
required owned snapshot site. It retains the positive integer delay
tuple and the exact original descriptor fallback. It does not reuse
a caller's graph or learner, remove validation, change fingerprints,
modify the production entry point, or change numerical execution.

The copied preparation body has a single constructor-site delta. Source
blob pins and an AST comparison reject unexpected drift. The candidate
inherits the old cache's exact CPU FP32 fixture/mode guards, prepared
learning API, graph guard and checkpoint transaction. Ordinary validation
of the final detached configuration is retained. No production default,
GPU path, or composition with other experimental optimizations is proposed.

## Small correctness tests

The fabricated tests check construction count and detached records,
immutable tuple identity, descriptor fallback, malformed input refusal,
the source pins and AST drift detection. The separate small CPU tests
exercise both pair STDP and competitive three-factor learning, comparing
the original prepared circuit, old cache and new candidate. They include
full trace/checkpoint equality, an independently simulated reference
using existing float tolerances, positive learning, inhibitory weight
invariance, bidirectional cross-restore, graph ownership and mutation
refusal, duplicate and empty graphs, invalid input and disposable
constructor call counts. No performance timing is conducted by these tests.

The prior own-Dot pinned CPU environment is unavailable at preparation
time; the candidate's real CPU tests were not locally executed. Existing
small regression CI must pass before any actual speed measurement or
merge. Constructor and learner counts (1/3 original, 2/4 old, 1/3 new)
are source-based predictions until tests execute.

## Future fresh-only measurement

See [the frozen prospective protocol](../data/empirical/prepared_single_owned_delay_cache_protocol.json).
Compare old cache to new single-owned cache with a separate untimed
original prepared control and independent reference. Use the same
2,048-neuron, 32,768-edge fixture, prefix 8, horizon 64 and four fixed
stress/sparse and chunk-length rows. Two discarded and six retained
fresh paired samples per row, alternating AB/BA with row parity. Record
direct constructor, native restore, public stream and complete total
timestamps. Never sum independently computed phase medians. Validate
outside timing, no warmed repetition and no instrumentation during
timing. All 6,176 outer steps must be accounted for, including untimed
comparisons and diagnostics. The current experiment has not been run.

The exact environment and resource admission in the protocol must be
confirmed before any actual timing run. No paid resource or GPU
allocation. No retry or resizing on failed admission. The protocol is
a separate prospective design, not an assertion that the implementation
is already faster. The untimed original prepared control establishes
numerical parity, not relative speed. An estimated longer-horizon
amortization point is not a measured crossover, and does not permit
altering this protocol. No biological or large-scale inference claim.
