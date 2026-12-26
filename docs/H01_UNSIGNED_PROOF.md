# H01 C3: source-pinned unsigned structural transport

This human temporal cortex sample is documented by [H01 Released Data](https://h01-release.storage.googleapis.com/data.html)
(CC BY 4.0) and Shapson-Coe et al., *A petavoxel fragment of human cerebral
cortex reconstructed at nanoscale resolution*, Science 384 (2024),
DOI 10.1126/science.adk4858. One arbitrarily sharded C3 20210729 export
was reacquired directly from the official public GCS object, pinned to
generation 1691593249270082, 197,344,616 bytes. SHA256
e6176e0c282a408faa4c804bd63ab50998143f7203d0937cde13746b427123cd,
MD5 FfGidI+1e1Kmfw5+7Ei5Kw==, full local file hash round-trip matched.
This independently repeats the existing repository acquisition's exact
record/endpoint/graph cardinalities (run 50304657125).

- 998,235 source annotations, 962,656 valid directed endpoint records.
  Missing pre ID 13,235; missing post ID 22,344; no both-missing record.
- 1,638,507 unique **segmentation IDs**, 962,391 distinct directed pairs,
  962,656 total multiplicity. These are **not** 1.64 million complete
  identifiable biological neurons. One shard is highly incomplete.
- 676,157 weak components; largest 932. Largest strongly connected
  component 9; reciprocal directed edges 54 (27 pairs of directions).
- 407,495 raw type 1 and 590,740 type 2; preserve source annotation,
  do not map to E/I without verified release-specific semantics.
  Cell-class labels are source predictions; no soma/axon reconstruction.

Using the max-outdegree segment (55 unique outgoing neighbors) as root,
deterministic bounded forward BFS yielded 228 segment IDs with 238
directed edges and 250 synapse annotations. Boolean **unsigned path
reachability** uses only observed directions, not a model of firing,
synaptic strength, or timing. Sparse and dense paths agree exactly for
all eight abstract graph steps, reaching all 228 selected segments
cumulatively. Removing all edges eliminates transport from step one.
The result reflects the selected directed paths, not a learned function,
complete cortical circuit, or biological activity. No raw IDs, source
rows, or coordinates published. The source object is kept local, the
CI uses a tiny synthetic graph and pinned aggregate only.

Reproduce: `python -m data.microconnectome.h01_unsigned_proof --source <pinned-shard> --output <new-summary.json>`.
