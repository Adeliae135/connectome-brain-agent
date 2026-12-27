# Fish1 HMI packed active-frontier CPU structural transport screen

## Purpose and source

This opt-in benchmark investigates **unsigned binary message projection**
on the complete, bounded Fish1 HMI observed-output graph already verified
by the preceding work. The underlying source is the exact 7-dpf larval
zebrafish HMI static workbook archive (not CAVE, raw re-acquisition, a
whole-brain graph, or human data). The source scope and provenance are in
the existing Fish1 archive and output-topology reports. The exact #542
source and topology report digests, workload, bounds and controls are
recorded in `data/empirical/fish1_static/hmi_packed_frontier_protocol.json`.

Existing code already has exact active-frontier CSR and adaptive hybrid
projection in `data/microconnectome/h01_sparse_transport.py` and
`data/microconnectome/h01_hybrid_transport.py`. Do not duplicate those.
Use them as exact comparators alongside a true dense boolean and the
existing full-CSR-transpose projection. The distinct small-graph
candidate is a bounded **packed integer bitset per outgoing source row**.

This is not a neuronal dynamics benchmark. No empirical efficacy, E/I
sign, conductance, propagation delay, firing, learned weights, cognitive
inference or actual brain activation is inferred. The observed counts
remain untouched. A binary 1 means only an observed positive directed
pair in the source export. No inputs are counted, summed, or joined to
outputs; no TEN or CAVE data are accessed.

The source workbook is partial. The prior actual report contains 841
observed IDs, 1,212 observed directed pairs and 1,509 identified contact
entries, but only 42 observed graph vertices have parsed output rows.
Consequently a uniform 1-vertex frontier often has no observed outgoing
pair. A zero observed outdegree is **not biological inactivity**.

## Candidate and accounting

The opt-in plan owns canonical CSR pointer/index copies and immutable
Python integer row masks. At a singleton frontier it returns the
canonical sorted row directly as an owned int64 result; at full activity
it returns an owned precomputed union; otherwise it bitwise-ORs only the
selected row masks and unpacks the exact little-endian bit positions to
sorted unique destination indices. Empty frontiers, zero-degree rows,
convergent edges, repeated source contacts and partial-byte extents are
handled explicitly. Plans and source graph must not mutate.

For n vertices, E observed distinct directed pairs, k active vertices and
D the sum of their unique outdegrees, the full CSR method has O(E+n)
logical opportunity; active CSR visits D selected pairs and uses index
expansion plus a unique-target operation. The existing hybrid uses the
active path through 1% activity, otherwise whole-pair masking, or the
all-source cache. The packed general path uses at most k row-mask OR
operations over ceil(n/W) native bitset words (implementation-dependent
word size), then O(n) unpack and target extraction. Singleton cost is
O(outdegree); cached full-source output costs O(unique destinations).
Its masks have an O(n^2/W) worst-case footprint, plus O(n+E) copied CSR
indices. It is deliberately capped at 2,048 vertices / 200,000 pairs;
no large-graph scaling advantage is assumed. Report exact setup times,
owned array payload and estimated Python integer object bytes rather
than process RSS or hardware traffic.

## Frozen benchmark protocol

- Verify the exact adapter and existing CSR/hybrid implementation
  bytes, plus the prior aggregate actual topology report. Reuse the
  Fish1 pinned archive reader and output-only parser. Recompute the
  prior QC counters and topology report exactly, including its selected
  induced topology digest and prior unsigned controls. Refuse if any
  source identity, coverage or observation count differs.
- Use the **same complete observed graph** for all methods. Freeze four
  uniform active fractions 1/1000, 1/100, 1/10 and 1/1 (round positive
  count half-up, at least one; at n=841, counts 1, 8, 84 and 841).
  For each fraction use PCG64 seed 20261227 plus the fixed regime index,
  and 256 sorted unique active sets. At full activity reuse the complete
  active set. Report actual k/n rather than pretending rounded ratios
  are exact. Separately run the predeclared observed-nonzero-outdegree
  singleton diagnostic, cycling through sorted eligible source indices;
  do not mix it with uniform measurements.
- Five arms: true dense boolean, full prepared CSR transpose, existing
  active CSR, existing hybrid, and packed candidate. Preparation and
  allocations are measured separately from projection timing. Warm up
  and verify every destination array against true dense boolean. Then
  execute exactly 5 paired repetitions over the unchanged schedule with
  cyclic rotation (each method occupies each timing-order position once).
  Time projection plus returned output-list construction; check **every
  output array of every measured repetition** outside its timed interval,
  not just counts. Require sorted unique exact int64 results including
  empty outputs. Run the identical frontiers against a separately built
  all-edge-removed control for all five methods, untimed; all results must
  be empty. Refuse on any parity, timing, source/plan mutation or
  provenance mismatch.
- Report count of nonzero observed-outdegree selections, empty/nonempty
  projections, selected directed pair visits, raw contact multiplicities,
  duplicates above pair counts, convergent pair visits above unique
  targets, full-CSR logical opportunities and dense selected matrix-cell
  opportunities. Report packed OR row operation counts / fixed-width
  byte upper bound / nonempty unpack-bit opportunities and existing
  hybrid branch. These are modeled logical work, not measured hardware
  loads, neural operations, spikes, or energy.
- Report each paired timing, per-method median and projections/second,
  paired candidate-to-baseline speedup and wins. A diagnostic review gate
  requires >=1.05 median paired speedup and 5/5 wins versus the fastest
  baseline by median in that regime. This does **not** adopt the
  candidate automatically. Benchmark results apply only to this graph,
  device/software, selected workload and timing conditions.

All result output is aggregate-only, including a digest of the private
full graph and each private active schedule; no IDs, rows, coordinates,
connections, or individual active selections are published.

## Run

Use original already acquired bytes, not a download:

```sh
python -m scripts.fish1_hmi_packed_frontier --hmi /private/HMI_analysis.zip
python -m pytest tests/test_fish1_hmi_packed_frontier.py -q
```

Optional `--qc-report` and `--topology-report` point at exact already
pinned aggregate files. Keep the existing source modules byte-exact across
checkout platforms: the HMI adapter, Fish validator, unsigned H01 helper,
and reports already have literal attributes; add an exact path `-text`
entry for each of `data/microconnectome/h01_sparse_transport.py` and
`data/microconnectome/h01_hybrid_transport.py`. No workflow, runtime, or
default model change.

## Validation status

Ten synthetic CPU tests passed with exact #542 source dependencies
(Python 3.12, NumPy 2.3.5, SciPy 1.17.0). There are 512 exhaustive small
frontiers, duplicate contacts and convergent targets, mask boundaries,
bad active lists and limits, immutable plan/output ownership, reproducible
synthetic 841-vertex schedule sizes, operation accounting, five paired
timings and all-edge-removed control, same-count wrong-destination
refusal, and exact report pin failure. Timings on these synthetic fixtures
are not performance evidence for actual HMI. The genuine HMI archive
was not accessed by the benchmark author. Actual source-root measurement
must be done separately before recording any speed result.
