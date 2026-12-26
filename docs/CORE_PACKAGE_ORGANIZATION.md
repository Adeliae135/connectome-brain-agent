# Core package organization

This is a staged, behavior-preserving refactor of the flat core directory.
The first three stages establish eight functional groups:

| Package | Role |
|---|---|
| `core.anatomy` | Biological circuit schema, laminar constraints, compiler, AdEx adapter |
| `core.memory` | Context sequence memory, cortical retrieval/attention, hippocampal consolidation, sleep scheduling |
| `core.dynamics` | LIF/AdEx and multi-compartment reference, heterogeneous/population state and circuits |
| `core.connectivity` | Sparse connectivity representation |
| `core.plasticity` | Eligibility, synapse and local learning, delayed credit assignment |
| `core.execution` | Event-driven, prepared, compiled and fixed/learning execution |
| `core.multiscale` | Adaptive resolution, scale feedback and macro/meso/micro execution |
| `core.state` | Shared state and coordinated checkpoint contracts |

New callers import the canonical package; existing historical
`core.<module>` imports continue through compatibility modules in
`core/_legacy/`. The package search path is extended only within
`core`, not global Python import paths. Each compatibility module
aliases the canonical module object, preserving class identity,
monkeypatch visibility and historical pickle global lookup.
Package initializers do not import PyTorch or optional accelerators.
No learning equations, state schemas, algorithm defaults, numerical
thresholds or biological claims change. Existing historical import
tests remain in place; explicit identity and import-order tests cover
both names. New serialized Python globals use canonical paths; loading
new pickles in a checkout predating the migration is not promised.

Stage 2 preserves the original dynamics and plasticity source blobs byte for
byte, including historical import spellings. Existing callers continue
through compatibility aliases. Path-filtered workflows follow canonical
and legacy locations. Stage 3 similarly relocates execution, multiscale and state code without changing source bytes. The final stage groups remaining cognition, cortical control and runtime-support modules. Keep backend
capability checks, CI path filters, checkpoint schemas, and required
fallback behavior intact. Verify each staged move before proceeding.
