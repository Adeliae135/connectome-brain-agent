# Fish1 HMI output-only observed topology

## Purpose and limits

This opt-in adapter turns a bounded, already received Fish1 HMI static
paper-analysis archive into an **in-memory directed graph of observed
workbook ID-to-ID contact multiplicities**. It reuses the existing unsigned
H01 structural graph and transport APIs: `graph`, `bounded_subset`, and
`reach` in `data/microconnectome/h01_unsigned_proof.py`.

The source is the [Fish1 paper-data page](https://fish1-release.storage.googleapis.com/paper.html),
the [data policy](https://fish1-release.storage.googleapis.com/data_policy.html),
and the associated [preprint DOI](https://doi.org/10.1101/2025.06.10.658982).
The archived provider graph-builder source `HMI_analysis/src/zfish/graph/build.py`
describes using the query row and output endpoint field to build direction.
No archived code is executed. The HMI workbook references source identifiers,
not verified whole neurons or an established shared segmentation/materialization.
Static archive generation is a byte pin, not a segmentation-version guarantee.
The program does not access CAVE, TEN, cached soma tables, molecular labels,
or input contact lists; it makes no cross-release identity join.

This is targeted larval zebrafish structure, not a human whole-brain circuit.
No physiological E/I sign, efficacy, conductance, delay, activity, learning,
or biological simulation is inferred. The acquisition policy and data terms
continue to apply; keep the raw archive private. Only an aggregate report
and a digest of the private selected topology may be published.

## Predeclared protocol

- Bind the exact HMI archive generation/length/provider MD5/SHA256 using
  the existing Fish1 validator. The source validator, existing unsigned
  structural helper, and prior actual aggregate QC report are pinned by
  exact Git blob identifiers and SHA-256. The pin manifest is
  `data/empirical/fish1_static/hmi_output_topology_protocol.json`.
- Reuse the exact previously tested bounded ZIP+OOXML parser, strict 5-tuple
  and endpoint grammar. Read only the query ID and **outputs** for graph
  construction. Preserve an identified repeated contact as repeated
  multiplicity; never reverse the direction or add the inputs list.
  Unknown/malformed endpoints and invalid query identities do not create
  edges. Duplicate query rows cause refusal to avoid double-counting export
  rows. Retain explicit missing versus parsed empty and malformed row states.
  Excel numeric identity above 2^53-1 is refused, text uint64 remains exact.
- Fixed admission limits: at most 4,096 query rows, 100,000 parsed output
  contacts, 100,000 observed positive-edge vertices, plus the existing
  archive/parser caps. Refuse empty or inconsistent observed graphs.
  The recomputed workbook and output-only accounting must agree with the
  already pinned QC report. No input counter is used for that graph gate.
  This is an integrity cross-check, not a tuning target.
- In memory, build the observed pair counts with unsigned 64-bit source
  identifier arrays and the existing sparse integer CSR graph builder.
  Verify every directed pair identity and contact multiplicity independently.
  Positive contacts define the observed graph vertex set, not all rows in
  the workbook; isolated/unobserved query rows remain in the source
  accounting, not invented as observed connections.
- Freeze a single induced-subgraph cap of **64 vertices**. Choose the
  maximum unique observed directed-outdegree vertex, break ties by smallest
  exact source ID, then use FIFO directional BFS in ascending target-ID
  order. Stop when the bound is reached or traversal exhausts; never pad
  with unreachable vertices. Induce all observed directed pairs and their
  multiplicities among chosen vertices. Check exact count conservation and
  all four ordered inside/outside boundary partitions. This is a
  structure-selected engineering sample, not random or representative.
- Report parsed/missing/malformed/unlisted output row states for observed
  vertices and count unknown/malformed contacts from those source rows
  across all destinations. A parsed row is not proof of exhaustive anatomy.
  Every absent pair is **unobserved**, not a known physical zero.
- Make a separate **binary synthetic engineering message adjacency**,
  with unit presence only for observed positive pairs. The original
  integer contact matrix is never converted into model weights or
  mutated. Reuse the unsigned 8-step dense/sparse message parity check
  and an all-edge-removed control; require zero propagated vertices in
  the control and exact first-step directed neighborhood size. A
  self-only graph must remain explicitly vacuous for distinct downstream
  message spread. This is not neuronal activity, biological effect,
  or a validation of learned synapses.

The report omits all source IDs, coordinates, and raw/local edge rows, but
retains a canonical SHA-256 digest of the induced private topology (decimal
source IDs, sorted local directed pair/count rows, seed index). This allows
a reproducibility check without publishing those fields. Model integration
readiness remains false and biological validation is not established.

## Reproduction

Use an already acquired original HMI file; there is no downloader:

```sh
python -m scripts.fish1_hmi_output_topology --hmi /private/HMI_analysis.zip
python -m pytest tests/test_fish1_hmi_output_topology.py -q
```

The optional `--qc-report` argument can point to the exact previously pinned
aggregate QC report instead of its standard repository path. Files with
different bytes are refused. NumPy, SciPy and openpyxl are required for the
existing bounded graph/workbook implementation. The adapter does not
change core runtime, default model, data source, or CI workflow.

The checked source files and report must remain byte-exact across checkout
platforms. The existing Fish1 validator and report already have literal
`-text` attributes; the unsigned H01 helper needs the same exact-path
attribute when this packet is integrated. Nothing else should change.

## Test evidence

Ten synthetic CPU tests passed on Python 3.12 with NumPy 2.3.5, SciPy 1.17.0
and openpyxl 3.1.5. They ran the exact pinned source validator and unsigned
helper, including a fully synthetic nested OOXML/ZIP archive with conflicting
inputs, pinned report and archive verification, directed orientation,
uint64 identity, multiplicity, missing/unlisted states, duplicate refusal,
fixed cap/tie ordering, exact boundary accounting, digest order invariance,
binary parity/disconnected control and self-only nonvacuity distinction.
The end-to-end fake archive replaces only the genuine file/source pins with
synthetic pins; separate byte mismatch tests exercise rejection.

No genuine archive was accessed by the adapter author. An actual run on
the private already verified HMI bytes is required before recording real
topology or transport outcomes. No actual performance or cognitive claim.
