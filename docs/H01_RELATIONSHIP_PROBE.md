# Targeted H01 C3 relation-index acquisition

The official H01 annotation release exposes separate relationship indices for
presynaptic and postsynaptic segment identifiers, as described by the
[Neuroglancer precomputed annotation specification](https://github.com/google/neuroglancer/blob/master/src/datasource/precomputed/annotations.md).
Unlike an arbitrary synapse shard, an indexed chunk returns the annotations
linked to a selected segment in that representation. The H01 info file is
SHA-pinned, including the different relationship and by-ID sharding layouts.

A pair is chosen deterministically from the largest named weak component of
the [two-shard graph](H01_TWO_SHARD.md), ranking directed edges by summed
endpoint degree, then multiplicity, then stable local index. Selection depends
on existing topology, not on the new relationship data. This source-labeled
pyramidal-to-interneuron pair had one structural annotation in the two shards.

| Selected segment | Presynaptic index annotations | Postsynaptic index annotations |
|---|---:|---:|
| A | 63 | 1,827 |
| B | 3 | 2,292 |

Intersecting pre-A and post-B annotation IDs revealed 2 distinct annotations,
compared with 1 in the prior two-shard subset; pre-B/post-A intersection was
empty. Both A→B annotations were independently checked through the by-ID
index, with exactly matching geometry, display code and both endpoint IDs.
All retrieved chunks were generation-consistent, range-checked and bounded.
Only 95,063 bytes in 18 range requests were needed in the actual online pilot.
The final reproducible adapter replayed the original cached bytes offline
and reproduced the aggregate byte-for-byte (SHA-256
0b38c6319a22f2bb0aeda9ed6eeee83fdadcd8a7c2f09c9adcfe42b0ea5d8de4).

These are indices for specific source segmentation IDs, not proof of
complete cells, absence of other biological edges, synaptic efficacy or
physiologically measured E/I signs. All source identities, geometry and cache
files remain local. Only aggregate counts and retrieval hashes are published.
The offline report retains the original logical bytes/request counts, not a
claim that the replay made network requests.

Reproduce online from exact sources using the pinned two Avro shards, soma CSV
and annotation info JSON, with a new local cache directory:

`python -m data.microconnectome.h01_relationship_probe --first <shard0> --second <shard1> --somas <somas.csv> --info <info.json> --cache <new-cache> --output <new-summary.json>`.

Add `--offline` to replay the saved cache with the same pinned input files.
Per-chunk compressed/decompressed limits and a global eight-MiB transfer
budget prevent broad acquisition. GitHub CI uses only tiny synthetic tests
and the aggregate report; actual range data was acquired on the free Dot
cloud. This pilot supports targeted graph expansion as a next step before
integrating qualified neural dynamics and plasticity.
