# Human CNG morphology cable-path contraction (offline prospective proof)

## Scientific scope and current blocker

The prior NeuroMorpho.Org human cortical Allen Cell Types pilot recorded
four standardized CNG SWC reconstructions, 47,100 traced samples and
47,096 within-cell tree edges, 309 neurite branches, 335 neurite terminals,
and 56,641.665164 µm of traced neurite length. See the exact
`docs/HUMAN_MORPHOLOGY_PILOT.md`, including source provenance, citations,
incomplete/moderate arbor annotations and noncommercial research terms.

A topology-aware runtime may eventually require a compact
branch/terminal representation, rather than treating every digitized
morphology sample as an independent dynamical compartment. The proposed
operation contracts only same-type degree-one *geometric* paths while
preserving explicit topology and traced arc length. It is not a claim
that such contraction preserves electrical cable dynamics or that those
sample vertices are independent neurons. SWC parent-child segments are
within a traced cell, not actual intercellular synapses or a whole brain.
No conductance, radius averaging, capacitance, E/I signs, synaptic delay
or efficacy is inferred. No training or runtime/default change, original
SWC redistribution or source network acquisition.

The current verified cloud cache did **not** contain the four exact
previously acquired SWC originals. No reacquisition was attempted.
The actual source contraction is therefore **blocked/unrun**. The only
new validation is synthetic/prospective. Do not substitute other
reconstructions, estimate actual reductions from aggregate branch
counts, or claim source geometry or electrical equivalence.

## Fixed offline protocol

- Require explicit noncommercial research scope and four explicit local
  SWC paths in the frozen cohort order. Bind the exact cohort manifest,
  prior pilot document and source parser with Git blob/SHA256. Verify
  the locally established exact byte length/SHA256 for every original
  before parsing; duplicate/symlink inputs refused. The existing source
  QC parser is reused, but its acquisition/network functions are never
  invoked. Require prior per-reconstruction node/edge/branch/terminal/
  neurite-length aggregates unchanged.
- Preserve original unit scale (µm), unique soma root, parent IDs,
  known source types, positive finite radii and finite coordinates.
  Preserve all soma nodes, every neurite branch/terminal, and **both
  sides of every child/parent source type transition**, including soma
  exits. Only non-soma vertices with exactly one child, and identical
  parent/self/child types, may be removed. Never merge reconstructions.
- For each retained nonroot endpoint, track in private the ordered
  original parent→child edge chain from its nearest retained ancestor.
  Verify every original edge belongs to exactly one contiguous chain,
  each retained endpoint appears once, the original retained out-degree
  remains identical, and no chain skips a protected vertex/type boundary.
  These are exact combinatorial identity checks, not numerical
  approximations.
- Each reduced edge records the **sum of original arc lengths**, not
  the endpoint chord. Check per-child-type aggregate arc-length
  conservation, and root-to-every-retained-node path length, using
  explicitly frozen relative tolerance 1e-12 and absolute 1e-8 µm for
  floating geometry. Zero-length source edges are not discarded; zero
  arc chains receive no undefined relative division. Verify the chord
  does not exceed the arc beyond tolerance. Report arc-vs-chord deficit
  and logical topological vertex reduction separately.
- Output aggregate counts, per-ordinal-reconstruction slot summaries,
  type/arc summaries, and parity flags only. Do not publish source IDs,
  individual coordinates, radii, or private chain membership. The
  contracted topology summary is **not** a lossless raw-geometry
  representation; original sampling positions/radii remain separate
  private source material.

No actual speedup follows from topology counts alone. A future
compartmental dynamics experiment would need independent source-backed
electrical parameters, geometry and numerical model qualification;
nothing here supplies or validates those parameters.

## Reproduction (only if exact originals already exist)

```sh
python -m scripts.human_morphology_cable_path --noncommercial-research \
  --swc /private/slot1.CNG.swc --swc /private/slot2.CNG.swc \
  --swc /private/slot3.CNG.swc --swc /private/slot4.CNG.swc
python -m pytest tests/test_human_morphology_cable_path.py -q
```

Use the exact cohort manifest in its declared order. Optional
`--cohort` and `--pilot-doc` point to the exact pinned files. No
downloads, network access, or automatic filename discovery occur.

The nine synthetic CPU tests passed using the exact existing verifier,
including curved paths, soma/type-transition/branch/terminal boundaries,
1000-sample chain, zero-length path, reversed source-row ordering,
cycle/parent/scale/invalid-data refusal, partition/arc/boundary
corruption refusal, offline scope, explicit source pin checks and
aggregate-only output. The synthetic long chain reduces to three
topological vertices because the soma and first neurite entry are
preserved; that is a **synthetic topology check**, not an actual human
cell result or speed measurement.
