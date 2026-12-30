# Hemibrain v1.2: structural intake and KC/MBON transport

Source: [Janelia FlyEM Hemibrain](https://www.janelia.org/project-team/flyem/hemibrain/),
static traced-adjacency export v1.2, generation 1608664696223156.
Attribution: Scheffer et al., *A connectome and analysis of the adult Drosophila
central brain*, eLife 9:e57443 (2020). Janelia identifies Hemibrain as CC-BY.
No raw graph is included here.

## Source integrity and structural QC

The exact 45,872,577-byte [public archive](https://storage.googleapis.com/hemibrain/v1.2/exported-traced-adjacencies-v1.2.tar.gz)
was acquired once after a header-format-only pre-body guard failure was retained.
MD5 ec1e076d15442f368fa5978b00f4a61c, provider CRC32C and SHA-256
07d8946eb0c4e3a5cb23d5769c9817847494f9fcadbc0ca239eed7bbd5555cf7 verified.

- 21,739 non-cropped traced neurons, 3,550,403 distinct directed pairs,
  14,329,229 synaptic contacts.
- 62 primary ROI labels, 4,259,624 ROI rows; sum equals all contacts.
- No duplicate node, pair or ROI keys, self loops or ROI orphans.
- Source type missing/unknown for 2,016 neurons and instance for 416.

## Frozen bounded structural test

A separate offline screen hashes the exact source archive and the prior
validated neuron and total-connection CSVs; only these two CSVs are read
for the new structural test. Prior full structural QC preserves unique-pair
evidence, row totals and ROI checks. The source graph is not modified.

Class membership is case-sensitive source-type prefix KC or MBON. This label
rule does not classify unknown types. For the entire export, the two classes
contain 1,927 and 68 vertices respectively. Of 131,036 possible cross-class
ordered pairs per direction, 30,496 (23.27%) KC→MBON and 3,698 (2.82%)
MBON→KC pairs are present, with 317,567 and 5,307 contact counts respectively.
These are descriptive topology measurements for this source, not population
statistics or physiological directionality beyond annotated adjacency.

Fixed SHA-256 hash-ranking independent of edges selects 64 KC and 16 MBON
vertices. The induced graph has 80 vertices, 757 directed pairs (299 KC→MBON,
16 MBON→KC). No source IDs or raw edge data are published. On this graph, an
independent dense Boolean oracle and sparse traversal agreed at all 52,480
positions including restored continuation, with the same number of exact
comparisons on each reversed and edge-free control. Five fabricated tests
passed. Actual aggregate: [result](../evaluation/results/hemibrain_kc_mbon_20261230.json).
The offline run used the frozen source/test code, 6.725 seconds and peak
14,064 KiB RSS; this is not an engine throughput benchmark.

## Limits and next step

The selected graph and source prefix groups are not a representative whole-fly
or human circuit. Contact counts are not conductance, neurotransmitter sign,
delay, synaptic plasticity, or experimental activity. Boolean traversal is a
synthetic transport and restore check on observed topology only. Neither
biological validation nor runtime model integration/admission is established.
A future separate step may add measured or independently justified cellular
dynamics, retaining unknown physiology and control comparisons.

The test suite operates on fabricated data only; no CI download. The offline
source-screen CLI is research-only, expects the prior validated private local
source directory and a separately frozen execution packet, and is not
called by runtime code.

Portability note: the measured offline screen ran on POSIX using the original
worker blob `091b18fb5df5cf3ef64325548363e6e7c7eee1a2` from the first #615
commit. The portable test-only module no longer imports POSIX `resource` at
import time; the offline CLI fails closed without those resource limits. The
actual screen was not repeated and its recorded source/result is unchanged.
